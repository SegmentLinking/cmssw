#include <Eigen/Core>  // before the SoA headers with Eigen columns

#include <algorithm>
#include <cstdint>

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/prefixScan.h"
#include "HeterogeneousCore/AlpakaInterface/interface/warpsize.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"

#include "LSTInputDeviceKernels.h"
#include "LSTInputDeviceTrackFit.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::lstInputDevice {

  using namespace cms::alpakatools;
  using ::lstInputDevice::fitList;

  namespace {

    ALPAKA_FN_ACC inline uint32_t caOTModule(uint32_t const* caModuleStart, uint32_t nModules, uint32_t caIndex) {
      uint32_t low = 0, high = nModules;
      while (high - low > 1) {
        const uint32_t middle = (low + high) / 2;
        if (caModuleStart[middle] <= caIndex)
          low = middle;
        else
          high = middle;
      }
      return low;
    }

    // The hits of one pixel track, inside out: pixel rechits with the beam spot added, or the OT rechits behind the
    // CA's OT hits.
    template <typename TrackHits>
    struct PixelTrackHits {
      TrackHits trackHits;
      uint32_t firstHit;
      ::reco::TrackingRecHitConstView pixelHits;
      uint32_t const* caModuleStart;
      uint32_t const* caRecHitStart;
      ::lst::OTHitCovarianceInputs otHits;
      ::lst::LSTSeedFitModulesConstView pixelModules;
      Settings const& settings;

      ALPAKA_FN_ACC bool isOT(uint32_t k) const { return trackHits[firstHit + k].id() >= settings.nPixelHits; }

      ALPAKA_FN_ACC TrackHit hit(uint32_t k) const {
        const uint32_t caIndex = trackHits[firstHit + k].id();
        TrackHit result;
        if (caIndex < settings.nPixelHits) {
          auto const hit = pixelHits[caIndex];
          result.fit.x = hit.xGlobal() + settings.beamSpotX;
          result.fit.y = hit.yGlobal() + settings.beamSpotY;
          result.fit.z = hit.zGlobal() + settings.beamSpotZ;
          hitCovariance(pixelModules[hit.detectorIndex()].frame(), hit.xerrLocal(), hit.yerrLocal(), result.fit.cov);
          result.index = caIndex;
          result.detId = ::lst::kPixelModuleId;
          result.clusterSize = 1;
        } else {
          const uint32_t caModule = caOTModule(caModuleStart, settings.nCAOTModules, caIndex);
          const uint32_t row = caRecHitStart[caModule] + (caIndex - caModuleStart[caModule]);
          auto const hit = otHits.otRecHits[row];
          result.fit.x = hit.xGlobal();
          result.fit.y = hit.yGlobal();
          result.fit.z = hit.zGlobal();
          otHits.covariance(row, result.fit.cov);
          result.index = row;
          result.detId = otHits.otModules[hit.moduleIndex()].detId();
          result.clusterSize = hit.clusterSize();
        }
        return result;
      }
    };

    struct PrepareTracksKernel {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    ::reco::TrackBlocksConstView tracks,
                                    uint32_t nTracks,
                                    int32_t const* edmIndex,
                                    ::reco::TrackingRecHitConstView pixelHits,
                                    uint32_t const* caModuleStart,
                                    uint32_t const* caRecHitStart,
                                    ::reco::Phase2OTRecHitsConstView otRecHits,
                                    Phase2OTModuleParamsSoA::ConstView otModules,
                                    ::lst::LSTSeedFitModulesConstView pixelModules,
                                    Settings settings,
                                    FitInput* inputs,
                                    PixelSegmentCandidate* candidates,
                                    FittedState* states,
                                    uint32_t* lists,
                                    Counters* counters) const {
        auto const trackView = tracks.tracks();
        auto const trackHits = tracks.trackHits();
        for (uint32_t track : uniform_elements(acc, nTracks)) {
          PixelSegmentCandidate& candidate = candidates[track];
          const uint32_t firstHit = track == 0 ? 0 : trackView[track - 1].hitOffsets();
          const uint32_t nHits = trackView[track].hitOffsets() - firstHit;
          if (edmIndex[track] < 0 || !isFitted(nHits)) {
            candidate.pixelType = ::lst::PixelType::kInvalid;
            candidate.nHits = 0;
            candidate.nSlots = 0;
            setUnfit(states[track], ::lst::kInvalidU32Idx);
            alpaka::atomicAdd(acc, &counters->nNotFitted, 1u, alpaka::hierarchy::Blocks{});
            continue;
          }
          const PixelTrackHits<decltype(trackHits)> hits{trackHits,
                                                         firstHit,
                                                         pixelHits,
                                                         caModuleStart,
                                                         caRecHitStart,
                                                         ::lst::OTHitCovarianceInputs{otRecHits, otModules},
                                                         pixelModules,
                                                         settings};
          const TrackPreparation preparation = prepareTrack(hits, nHits, inputs[track], candidate, states[track]);
          const uint32_t list = fitList(preparation.nFit);
          lists[list * nTracks + alpaka::atomicAdd(acc, &counters->listSize[list], 1u, alpaka::hierarchy::Blocks{})] =
              track;
        }
      }
    };

    struct MakePixelSegmentsKernel {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    ::reco::TrackBlocksConstView tracks,
                                    uint32_t nTracks,
                                    Settings settings,
                                    FittedState const* states,
                                    PixelSegmentCandidate* candidates,
                                    Counters* counters) const {
        auto const trackView = tracks.tracks();
        for (uint32_t track : uniform_elements(acc, nTracks)) {
          FittedState const& state = states[track];
          if (state.status != static_cast<uint8_t>(::lst::SeedStateStatus::kOk))
            continue;
          PixelSegmentCandidate& candidate = candidates[track];
          makePixelSegment(state, trackView, track, settings, candidate);
          if (candidate.pcaStatus == ::lst::PixelSegmentClosestApproach::kNotConverged)
            alpaka::atomicAdd(acc, &counters->nPCANotConverged, 1u, alpaka::hierarchy::Blocks{});
          else if (candidate.pcaStatus == ::lst::PixelSegmentClosestApproach::kNonFinite)
            alpaka::atomicAdd(acc, &counters->nPCANonFinite, 1u, alpaka::hierarchy::Blocks{});
        }
      }
    };

    ALPAKA_FN_ACC inline uint32_t isSeed(FittedState const& state) {
      return state.status == static_cast<uint8_t>(::lst::SeedStateStatus::kOk);
    }
    ALPAKA_FN_ACC inline uint32_t isSegment(PixelSegmentCandidate const& candidate) {
      return candidate.pixelType != ::lst::PixelType::kInvalid;
    }
    ALPAKA_FN_ACC inline uint32_t segmentHits(PixelSegmentCandidate const& candidate) {
      return isSegment(candidate) ? candidate.nSlots : 0;
    }

    struct IndexPixelSegmentsKernel {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    FittedState const* states,
                                    PixelSegmentCandidate const* candidates,
                                    uint32_t nTracks,
                                    uint32_t* seedIndex,
                                    uint32_t* segmentIndex,
                                    uint32_t* hitOffset,
                                    Totals* totals) const {
        auto& workspace = alpaka::declareSharedVar<uint32_t[cms::alpakatools::warpSize], __COUNTER__>(acc);
        auto& carry = alpaka::declareSharedVar<uint32_t[3], __COUNTER__>(acc);
        uint32_t* const sums[3] = {seedIndex, segmentIndex, hitOffset};
        for (uint32_t track : independent_group_elements(acc, nTracks)) {
          seedIndex[track] = isSeed(states[track]);
          segmentIndex[track] = isSegment(candidates[track]);
          hitOffset[track] = segmentHits(candidates[track]);
        }
        if (cms::alpakatools::once_per_block(acc))
          carry[0] = carry[1] = carry[2] = 0;
        alpaka::syncBlockThreads(acc);
        // blockPrefixScan scans up to warpSize^2 elements at a time; with one thread per block, all at once
        const uint32_t chunk = requires_single_thread_per_block_v<Acc1D>
                                   ? nTracks
                                   : cms::alpakatools::warpSize * cms::alpakatools::warpSize;
        for (uint32_t first = 0; first < nTracks; first += chunk) {
          const uint32_t size = nTracks - first < chunk ? nTracks - first : chunk;
          for (int sum = 0; sum < 3; ++sum) {
            blockPrefixScan(acc, sums[sum] + first, static_cast<int32_t>(size), workspace);
            alpaka::syncBlockThreads(acc);
            for (uint32_t track : independent_group_elements(acc, size))
              sums[sum][first + track] += carry[sum];
            alpaka::syncBlockThreads(acc);
            if (cms::alpakatools::once_per_block(acc))
              carry[sum] = sums[sum][first + size - 1];
            alpaka::syncBlockThreads(acc);
          }
        }
        for (uint32_t track : independent_group_elements(acc, nTracks)) {
          seedIndex[track] -= isSeed(states[track]);
          segmentIndex[track] -= isSegment(candidates[track]);
          hitOffset[track] -= segmentHits(candidates[track]);
        }
        if (cms::alpakatools::once_per_block(acc))
          *totals = Totals{carry[0], carry[1], carry[2]};
      }
    };

    // OT row r is OT rechit r, the order of the OT rechit pointers that the producer emits for LSTOutputConverter
    struct FillOTHitsKernel {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    ::lst::LSTInputView input,
                                    ::reco::Phase2OTRecHitsConstView otRecHits,
                                    Phase2OTModuleParamsSoA::ConstView otModules,
                                    uint32_t nOTHits) const {
        auto hits = input.hits();
        if (once_per_grid(acc))
          hits.nHitsOT() = nOTHits;
        for (uint32_t row : uniform_elements(acc, nOTHits)) {
          hits[row].xs() = otRecHits[row].xGlobal();
          hits[row].ys() = otRecHits[row].yGlobal();
          hits[row].zs() = otRecHits[row].zGlobal();
          hits[row].detid() = otModules[otRecHits[row].moduleIndex()].detId();
          hits[row].clustsize() = otRecHits[row].clusterSize();
        }
      }
    };

    // the pLS-hit rows of the hits block carry packed kinematics, the hitsIT rows the original index of each slot hit
    struct FillPixelSegmentsKernel {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    ::lst::LSTInputView input,
                                    uint32_t nOTHits,
                                    PixelSegmentCandidate const* candidates,
                                    uint32_t nTracks,
                                    uint32_t const* seedIndex,
                                    uint32_t const* segmentIndex,
                                    uint32_t const* hitOffset) const {
        auto hits = input.hits();
        auto hitsIT = input.hitsIT();
        auto segments = input.pixelSeeds();
        for (uint32_t track : uniform_elements(acc, nTracks)) {
          PixelSegmentCandidate const& candidate = candidates[track];
          if (candidate.pixelType == ::lst::PixelType::kInvalid)
            continue;
          const uint32_t firstHit = nOTHits + hitOffset[track];
          for (uint32_t slot = 0; slot < candidate.nSlots; ++slot) {
            float x, y, z;
            ::lst::pixelSegmentHitColumns(candidate.kinematics, slot, x, y, z);
            auto hit = hits[firstHit + slot];
            hit.xs() = x;
            hit.ys() = y;
            hit.zs() = z;
            hit.detid() = candidate.slotDetId[slot];
            hit.clustsize() = candidate.slotClusterSize[slot];
            hitsIT[hitOffset[track] + slot].idxs() = candidate.slotHitIndex[slot];
          }
          auto segment = segments[segmentIndex[track]];
          segment.firstHit() = firstHit;
          segment.nHits() = candidate.nHits;
          segment.hitDetBits() = candidate.hitDetBits;
          segment.deltaPhi() = candidate.deltaPhi;
          segment.seedIdx() = seedIndex[track];
          segment.charge() = candidate.charge;
          segment.superbin() = candidate.superbin;
          segment.pixelType() = static_cast<::lst::PixelType>(candidate.pixelType);
          segment.isQuad() = candidate.nHits > 3;
          segment.ptIn() = candidate.ptIn;
          segment.ptErr() = candidate.ptErr;
          segment.px() = candidate.px;
          segment.py() = candidate.py;
          segment.pz() = candidate.pz;
          segment.etaErr() = candidate.etaErr;
          segment.eta() = candidate.eta;
          segment.phi() = candidate.phi;
        }
      }
    };

  }  // namespace

  void prepareTracks(Queue& queue,
                     ::reco::TrackBlocksConstView tracks,
                     uint32_t nTracks,
                     int32_t const* edmIndex,
                     ::reco::TrackingRecHitConstView pixelHits,
                     uint32_t const* caModuleStart,
                     uint32_t const* caRecHitStart,
                     ::reco::Phase2OTRecHitsConstView otRecHits,
                     Phase2OTModuleParamsSoA::ConstView otModules,
                     ::lst::LSTSeedFitModulesConstView pixelModules,
                     Settings const& settings,
                     FitInput* inputs,
                     PixelSegmentCandidate* candidates,
                     FittedState* states,
                     uint32_t* lists,
                     Counters* counters) {
    if (nTracks == 0)
      return;
    constexpr uint32_t kThreads = 64;
    alpaka::exec<Acc1D>(queue,
                        make_workdiv<Acc1D>(divide_up_by(nTracks, kThreads), kThreads),
                        PrepareTracksKernel{},
                        tracks,
                        nTracks,
                        edmIndex,
                        pixelHits,
                        caModuleStart,
                        caRecHitStart,
                        otRecHits,
                        otModules,
                        pixelModules,
                        settings,
                        inputs,
                        candidates,
                        states,
                        lists,
                        counters);
  }

  void fitAllTracks(Queue& queue,
                    uint32_t nTracks,
                    FitInput const* inputs,
                    float bField,
                    uint32_t const* lists,
                    Counters* counters,
                    FittedState* states) {
    fitTracks<4>(queue, nTracks, inputs, bField, lists, counters, states);
    fitTracks<6>(queue, nTracks, inputs, bField, lists, counters, states);
    fitTracks<8>(queue, nTracks, inputs, bField, lists, counters, states);
    fitTracks<10>(queue, nTracks, inputs, bField, lists, counters, states);
    static_assert(::lstInputDevice::kNumFitSizes == 4 && ::lstInputDevice::kMinFitHits == 4 &&
                      ::lstInputDevice::kMaxFitHits == 10,
                  "one fitTracks call and one compilation unit per fit size");
  }

  void makePixelSegments(Queue& queue,
                         ::reco::TrackBlocksConstView tracks,
                         uint32_t nTracks,
                         Settings const& settings,
                         FittedState const* states,
                         PixelSegmentCandidate* candidates,
                         Counters* counters) {
    if (nTracks == 0)
      return;
    constexpr uint32_t kThreads = 64;
    alpaka::exec<Acc1D>(queue,
                        make_workdiv<Acc1D>(divide_up_by(nTracks, kThreads), kThreads),
                        MakePixelSegmentsKernel{},
                        tracks,
                        nTracks,
                        settings,
                        states,
                        candidates,
                        counters);
  }

  void indexPixelSegments(Queue& queue,
                          FittedState const* states,
                          PixelSegmentCandidate const* candidates,
                          uint32_t nTracks,
                          uint32_t* seedIndex,
                          uint32_t* segmentIndex,
                          uint32_t* hitOffset,
                          Totals* totals) {
    const uint32_t threads = requires_single_thread_per_block_v<Acc1D> ? 1 : 1024;
    alpaka::exec<Acc1D>(queue,
                        make_workdiv<Acc1D>(1, threads),
                        IndexPixelSegmentsKernel{},
                        states,
                        candidates,
                        nTracks,
                        seedIndex,
                        segmentIndex,
                        hitOffset,
                        totals);
  }

  void fillLSTInput(Queue& queue,
                    ::lst::LSTInputView input,
                    ::reco::Phase2OTRecHitsConstView otRecHits,
                    Phase2OTModuleParamsSoA::ConstView otModules,
                    uint32_t nOTHits,
                    PixelSegmentCandidate const* candidates,
                    uint32_t nTracks,
                    uint32_t const* seedIndex,
                    uint32_t const* segmentIndex,
                    uint32_t const* hitOffset) {
    constexpr uint32_t kThreads = 256;
    alpaka::exec<Acc1D>(queue,
                        make_workdiv<Acc1D>(std::max(1u, divide_up_by(nOTHits, kThreads)), kThreads),
                        FillOTHitsKernel{},
                        input,
                        otRecHits,
                        otModules,
                        nOTHits);
    if (nTracks > 0)
      alpaka::exec<Acc1D>(queue,
                          make_workdiv<Acc1D>(divide_up_by(nTracks, kThreads), kThreads),
                          FillPixelSegmentsKernel{},
                          input,
                          nOTHits,
                          candidates,
                          nTracks,
                          seedIndex,
                          segmentIndex,
                          hitOffset);
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lstInputDevice
