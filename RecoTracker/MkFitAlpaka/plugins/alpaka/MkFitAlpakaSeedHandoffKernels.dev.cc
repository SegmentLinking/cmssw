// Device seed hand-off kernels.

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "RecoTracker/LSTCore/interface/Common.h"
#include "RecoTracker/MkFitAlpaka/interface/seeds/alpaka/LstSeedFit.h"

#include "MkFitAlpakaSeedHandoffKernels.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::handoff {

  using namespace cms::alpakatools;

  namespace {
    // the working hit list of one TC: the pixel seed list (at most kMaxTrkHits hits), then its IT hits and OT slots
    constexpr int kListCap = ::mkfitdev::kMaxTrkHits;
    struct ListHit {
      ::mkfitdev::HitOnTrack hot;
      int32_t det;  // index in the det table
    };

    struct KernelHandoffRows {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    ::lst::TrackCandidatesBaseConst tcs,
                                    uint32_t tcCapacity,
                                    ::mkfitdev::TrackSoAConstView states,
                                    ::mkfitdev::HitSoAConstView mk,
                                    DetInfo const* dets,
                                    int32_t const* layerBase,
                                    int8_t const* layerIsPixel,
                                    HandoffConfig cfg,
                                    ::mkfitdev::TrackSoAView rows,
                                    RowInfo* info,
                                    HostReq* req,
                                    HandoffCounts* counts,
                                    ::mkfitdev::MkFitStatus* status) const {
        const uint32_t nTC = tcs.nTrackCandidates() < tcCapacity ? tcs.nTrackCandidates() : tcCapacity;
        if (cms::alpakatools::once_per_grid(acc))
          counts->nTC = int32_t(nTC);
        auto errorRow = [&](RowInfo& ri) {
          ri.kind = kError;
          alpaka::atomicAdd(acc, &status->counter[::mkfitdev::kHandoffErrorRows], 1u, alpaka::hierarchy::Blocks{});
        };
        const uint32_t nPixel = mk.nPixel();
        const uint32_t nRows = mk.metadata().size();
        // the pixel-track count: the legacy collection's size, or the pixel seed states' (one row per pixel track)
        const int32_t nPixTracks = cfg.nPixTracks >= 0 ? cfg.nPixTracks : states.nTracks();
        // det table index of the hit (layer, index); -1: no mkFit row / layer / module
        auto detOf = [&](int layer, int index) -> int32_t {
          if (layer < 0 || layer >= cfg.nLayers || index < 0)
            return -1;
          const uint32_t row = layerIsPixel[layer] ? uint32_t(index) : nPixel + uint32_t(index);
          if (row >= nRows || mk[row].layer() != layer)
            return -1;
          const int32_t d = layerBase[layer] + int32_t(::mkfitdev::hitpack::detIDinLayer(mk[row].packed()));
          return d < layerBase[layer + 1] ? d : -1;
        };
        for (uint32_t r : uniform_elements(acc, nTC)) {
          RowInfo& ri = info[r];
          ri.pixTrack = -1;
          ri.nTot = 0;
          ri.kind = kSkip;
          rows[r].nTotalHits() = 0;
          const auto type = tcs.trackCandidateType()[r];
          const bool isT5orT4 = type == ::lst::LSTObjType::T5 || type == ::lst::LSTObjType::T4;
          ListHit list[kListCap];
          int n = 0;
          int nPix = 0;
          int32_t e = -1;
          bool err = false;
          if (!isT5orT4) {
            e = int32_t(tcs.pixelSeedIndex()[r]);
            if (tcs.pixelSeedIndex()[r] >= uint32_t(nPixTracks))
              continue;  // no pixel seed: the TC is skipped (LSTOutputConverter throws)
            const int np = e < cfg.nStates ? states[e].nTotalHits() : 0;
            if (np < 2) {
              errorRow(ri);  // no device pixel seed list for a referenced pixel track
              continue;
            }
            const int nUse = (np > 3 && !cfg.includeFourthHit) ? 3 : np;
            for (int k = 0; k < nUse; ++k) {
              const auto h = states[e].hits().hot[k];
              const int32_t d = detOf(h.layer, h.index);
              err = err || d < 0;
              list[n++] = ListHit{h, d};
            }
            nPix = n;
          }
          if (err) {
            errorRow(ri);
            continue;
          }
          // a host request for this row (slot by atomic counter; the entry carries the row, so the order is irrelevant)
          auto request = [&](int kind, int32_t pe, ListHit const* hs, int nh) {
            const int32_t slot = alpaka::atomicAdd(acc, &counts->nRequests, 1, alpaka::hierarchy::Blocks{});
            if (slot >= cfg.maxHostRequests) {
              alpaka::atomicAdd(
                  acc, &status->counter[::mkfitdev::kHandoffRequestOverflow], 1u, alpaka::hierarchy::Blocks{});
              ri.kind = kError;
              return;
            }
            HostReq& q = req[slot];
            q.tc = int32_t(r);
            q.e = pe;
            q.kind = kind;
            q.nHot = nh;
            for (int k = 0; k < nh; ++k)
              q.hot[k] = hs[k].hot;
            // the last hit's det and position (the pixel placeholder without the legacy pixel tracks)
            q.det = nh > 0 ? hs[nh - 1].det : -1;
            q.pos[0] = q.pos[1] = q.pos[2] = 0.f;
            if (nh > 0) {
              const int layer = hs[nh - 1].hot.layer;
              const uint32_t row =
                  layerIsPixel[layer] ? uint32_t(hs[nh - 1].hot.index) : nPixel + uint32_t(hs[nh - 1].hot.index);
              q.pos[0] = mk[row].x();
              q.pos[1] = mk[row].y();
              q.pos[2] = mk[row].z();
            }
            ri.kind = int8_t(kind);
          };
          auto writeHits = [&](ListHit const* hs, int nh) {
            const int nw = nh < ::mkfitdev::kMaxSeedHits ? nh : ::mkfitdev::kMaxSeedHits;
            for (int k = 0; k < nw; ++k)
              rows[r].hits().hot[k] = hs[k].hot;
            rows[r].nTotalHits() = int16_t(nw);
            ri.nTot = int16_t(nh);
          };
          // the pixel seed's hits and its device state (false: the pixel track has no device state)
          auto pixelSeedRow = [&]() {
            writeHits(list, nPix);
            ri.pixTrack = e;
            if (states[e].charge() == 0)
              return false;
            rows[r].params() = states[e].params();
            rows[r].errors() = states[e].errors();
            rows[r].charge() = states[e].charge();
            return true;
          };
          // the pixel seed itself (pLS, or a pT3 / pT5 without a selected hit): the device pixel state, else the host
          auto pixelSeed = [&]() {
            if (pixelSeedRow())
              ri.kind = kDevice;
            else
              request(kHostPixState, e, list + nPix - 1, 1);
          };
          if (type == ::lst::LSTObjType::pLS) {
            int nIT = 0;
            for (int k = 0; k < nPix; ++k)
              nIT += !dets[list[k].det].isOT;
            const bool drop = cfg.dropOTHitsPurePLS && dets[list[nPix - 1].det].isOT && nIT <= cfg.maxITHitsToDrop;
            if (!drop) {
              pixelSeed();
              continue;
            }
            // the creator refit on the IT hits, which replaces the state and the hits; the pixel seed is
            // LSTOutputConverter's fallback when the refit fails
            ListHit it[kReqHits];
            int ni = 0;
            for (int k = 0; k < nPix && ni < kReqHits; ++k)
              if (!dets[list[k].det].isOT)
                it[ni++] = list[k];
            if (cfg.deviceRefit) {
              if (ni < 2) {
                // no creator seed from fewer than two hits (SeedFromConsecutiveHitsCreator): the pixel seed, if any
                if (pixelSeedRow()) {
                  ri.kind = kDevice;
                } else {
                  ri.pixTrack = -1;
                  alpaka::atomicAdd(
                      acc, &status->counter[::mkfitdev::kHandoffHostDrops], 1u, alpaka::hierarchy::Blocks{});
                }
                continue;
              }
              // the build module's LST seed fit makes the state (its pixel seed as the fallback: pixelTrackOfSeed)
              writeHits(it, ni);
              ri.pixTrack = e;
              for (int k = 0; k < 6; ++k)
                rows[r].params().v[k] = 0.f;
              for (int k = 0; k < 21; ++k)
                rows[r].errors().v[k] = 0.f;
              for (int k = 0; k < 6; ++k)
                rows[r].errors().v[k * (k + 1) / 2 + k] = 1.f;
              rows[r].charge() = ::mkfitdev::lstseeds::kCreatorFitCharge;
              ri.kind = kDevice;
              continue;
            }
            // on the host: the row holds the pixel seed for the fallback
            if (!pixelSeedRow()) {
              writeHits(it, ni);
              ri.pixTrack = -1;
            }
            request(kHostRefit, e, it, ni);
            continue;
          }
          // T5 / T4 / pT3 / pT5 in LSTOutputConverter's hit order: the pixel seed's IT hits (barrel, then endcap), then
          // the OT hits per LST logical layer, ranked within a layer by (subdetector, sensor-plane distance)
          ListHit slotHits[kOTSlots][kSlotCapacity];
          int slotN[kOTSlots];
          for (int b = 0; b < kOTSlots; ++b)
            slotN[b] = 0;
          auto place = [&](ListHit const& h) {
            const int b = dets[h.det].slot;
            if (b <= 0 || b >= kOTSlots || slotN[b] >= kSlotCapacity) {
              err = true;
              return;
            }
            slotHits[b][slotN[b]++] = h;
          };
          auto isDupOT = [&](uint32_t key) {
            for (int b = 1; b < kOTSlots; ++b)
              for (int k = 0; k < slotN[b]; ++k)
                if (uint32_t(slotHits[b][k].hot.index) == key)
                  return true;
            return false;
          };
          {
            ListHit pix[kListCap];
            for (int k = 0; k < nPix; ++k)
              pix[k] = list[k];
            n = 0;
            for (int k = 0; k < nPix; ++k)
              if (!dets[pix[k].det].isOT && dets[pix[k].det].barrel)
                list[n++] = pix[k];
            for (int k = 0; k < nPix; ++k)
              if (!dets[pix[k].det].isOT && !dets[pix[k].det].barrel)
                list[n++] = pix[k];
            for (int k = 0; k < nPix && !err; ++k)
              if (dets[pix[k].det].isOT)
                place(pix[k]);
          }
          for (int slot = ::lst::Params_TC::kPixelLayerSlots; slot < ::lst::Params_TC::kLayers && !err; ++slot) {
            for (int hs = 0; hs < ::lst::Params_TC::kHitsPerLayer && !err; ++hs) {
              const uint32_t key = tcs.hitIndices()[r][slot][hs];
              if (key == ::lst::kTCEmptyHitIdx || isDupOT(key))
                continue;
              const uint32_t row = nPixel + key;
              const int layer = row < nRows ? mk[row].layer() : -1;
              const int32_t d = detOf(layer, int(key));
              if (d < 0) {
                err = true;
                break;
              }
              place(ListHit{::mkfitdev::HitOnTrack{int(key), layer}, d});
            }
          }
          for (int b = 1; b < kOTSlots && !err; ++b) {
            if (n + slotN[b] > kListCap) {
              err = true;
              break;
            }
            // rank of each hit of the slot on (subdetector, sensor-plane distance), equal keys in arrival order as the
            // host's sort of short lists
            for (int k = 0; k < slotN[b]; ++k) {
              DetInfo const& dk = dets[slotHits[b][k].det];
              int rank = 0;
              for (int j = 0; j < slotN[b]; ++j) {
                DetInfo const& dj = dets[slotHits[b][j].det];
                const bool equal = dj.sub == dk.sub && dj.sortKey == dk.sortKey;
                rank += dj.sub < dk.sub || (dj.sub == dk.sub && dj.sortKey < dk.sortKey) || (equal && j < k);
              }
              list[n + rank] = slotHits[b][k];
            }
            n += slotN[b];
          }
          if (err) {
            errorRow(ri);
            continue;
          }
          // LSTOutputConverter's selections, in place (the selected hits keep their order)
          int ns = 0;
          uint32_t firstStack = 0;
          for (int k = 0; k < n; ++k) {
            DetInfo const& di = dets[list[k].det];
            if (isT5orT4 && ns < 2) {
              // the helix starts from two hits on different modules and not on a PS strip sensor (T5 and T4 alike)
              if (di.type == 2 || (ns == 1 && di.stack == firstStack))
                continue;
              if (ns == 0)
                firstStack = di.stack;
            }
            list[ns++] = list[k];
          }
          if (ns == 0) {
            if (!isT5orT4)
              pixelSeed();  // never reached with pixel hits (kept for LSTOutputConverter's structure)
            continue;
          }
          writeHits(list, ns);
          if (ns >= 2) {
            // no state yet: the build module's creator fit makes it; a pT3 / pT5 whose fit fails takes its pixel seed
            // (pixelTrackOfSeed)
            ri.pixTrack = e;
            for (int k = 0; k < 6; ++k)
              rows[r].params().v[k] = 0.f;
            for (int k = 0; k < 21; ++k)
              rows[r].errors().v[k] = 0.f;
            for (int k = 0; k < 6; ++k)
              rows[r].errors().v[k * (k + 1) / 2 + k] = 1.f;
            rows[r].charge() = ::mkfitdev::lstseeds::kCreatorFitCharge;
            ri.kind = kDevice;
            continue;
          }
          // a single hit: the placeholder state on it (host: the OT CPE, or the pixel track's rechit)
          if (dets[list[ns - 1].det].isOT)
            request(kHostOTState, -1, list + ns - 1, 1);
          else
            request(kHostPixState, e, list + ns - 1, 1);
          ri.pixTrack = -1;
        }
      }
    };

    struct KernelHandoffCompact {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    ::mkfitdev::TrackSoAConstView rows,
                                    int32_t const* outIndex,
                                    uint32_t nTC,
                                    ::mkfitdev::TrackSoAView out) const {
        for (uint32_t r : uniform_elements(acc, nTC)) {
          const int32_t o = outIndex[r];
          if (o < 0)
            continue;
          out[o].params() = rows[r].params();
          out[o].errors() = rows[r].errors();
          out[o].charge() = rows[r].charge();
          out[o].chi2() = 0.f;
          out[o].score() = 0.f;
          out[o].label() = o;
          const int nh = rows[r].nTotalHits();
          out[o].nTotalHits() = int16_t(nh);
          out[o].nFoundHits() = int16_t(nh);
          for (int k = 0; k < nh; ++k)
            out[o].hits().hot[k] = rows[r].hits().hot[k];
        }
      }
    };

    struct KernelHandoffHostStates {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    HostState const* hs,
                                    int32_t n,
                                    int32_t nOverflowHits,
                                    int32_t nOut,
                                    ::mkfitdev::TrackSoAView out) const {
        if (cms::alpakatools::once_per_grid(acc)) {
          out.nTracks() = nOut;
          out.nOverflowTracks() = 0;
          out.nOverflowHits() = nOverflowHits;
        }
        for (int32_t i : uniform_elements(acc, n)) {
          const int32_t o = hs[i].row;
          for (int k = 0; k < 6; ++k)
            out[o].params().v[k] = hs[i].par[k];
          for (int k = 0; k < 21; ++k)
            out[o].errors().v[k] = hs[i].err[k];
          out[o].charge() = hs[i].charge;
          if (hs[i].nHot > 0) {
            out[o].nTotalHits() = int16_t(hs[i].nHot);
            out[o].nFoundHits() = int16_t(hs[i].nHot);
            for (int k = 0; k < hs[i].nHot; ++k)
              out[o].hits().hot[k] = hs[i].hot[k];
          }
        }
      }
    };

    struct KernelSeedsFromHandoff {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    ::mkfitdev::TrackSoAConstView in,
                                    int32_t n,
                                    uint32_t status,
                                    ::mkfitdev::SeedSoAView v) const {
        if (cms::alpakatools::once_per_grid(acc)) {
          v.nSeeds() = n;
          v.nKept() = 0;
          for (int k = 0; k < ::mkfitdev::kNSeedRegions; ++k) {
            v.regionEnd().v[k] = 0;
            v.minLastLayer().v[k] = ::mkfitdev::kNoMinLastLayer;  // as packSeeds
            v.maxLastLayer().v[k] = 0;
          }
          v.nOverflowHits() = in.nOverflowHits();
        }
        for (int32_t i : uniform_elements(acc, n)) {
          v[i].params() = in[i].params();
          v[i].errors() = in[i].errors();
          v[i].charge() = in[i].charge();
          v[i].label() = in[i].label();
          v[i].chi2() = in[i].chi2();
          v[i].status() = status;
          const int nh = in[i].nTotalHits();
          v[i].nHits() = int16_t(nh);
          for (int k = 0; k < nh; ++k)
            v[i].hits().hot[k] = in[i].hits().hot[k];
        }
      }
    };
  }  // namespace

  void launchHandoffRows(Queue& queue,
                         ::lst::TrackCandidatesBaseConst tcs,
                         uint32_t tcCapacity,
                         ::mkfitdev::TrackSoAConstView states,
                         ::mkfitdev::HitSoAConstView mk,
                         DetInfo const* dets,
                         int32_t const* layerBase,
                         int8_t const* layerIsPixel,
                         HandoffConfig cfg,
                         ::mkfitdev::TrackSoAView rows,
                         RowInfo* info,
                         HostReq* req,
                         HandoffCounts* counts,
                         ::mkfitdev::MkFitStatus* status) {
    constexpr uint32_t kBlock = 64;  // large per-thread hit lists: small blocks
    const uint32_t blocks = divide_up_by(tcCapacity > 0 ? tcCapacity : 1u, kBlock);
    alpaka::exec<Acc1D>(queue,
                        make_workdiv<Acc1D>(blocks, kBlock),
                        KernelHandoffRows{},
                        tcs,
                        tcCapacity,
                        states,
                        mk,
                        dets,
                        layerBase,
                        layerIsPixel,
                        cfg,
                        rows,
                        info,
                        req,
                        counts,
                        status);
  }

  void launchHandoffCompact(Queue& queue,
                            ::mkfitdev::TrackSoAConstView rows,
                            int32_t const* outIndex,
                            uint32_t nTC,
                            HostState const* hostStates,
                            int32_t nHostStates,
                            int32_t nOverflowHits,
                            int32_t nOut,
                            ::mkfitdev::TrackSoAView out) {
    constexpr uint32_t kBlock = 128;
    if (nTC > 0)
      alpaka::exec<Acc1D>(queue,
                          make_workdiv<Acc1D>(divide_up_by(nTC, kBlock), kBlock),
                          KernelHandoffCompact{},
                          rows,
                          outIndex,
                          nTC,
                          out);
    const uint32_t nh = nHostStates > 0 ? uint32_t(nHostStates) : 1u;
    alpaka::exec<Acc1D>(queue,
                        make_workdiv<Acc1D>(divide_up_by(nh, kBlock), kBlock),
                        KernelHandoffHostStates{},
                        hostStates,
                        nHostStates,
                        nOverflowHits,
                        nOut,
                        out);
  }

  void launchSeedsFromHandoff(
      Queue& queue, ::mkfitdev::TrackSoAConstView in, int32_t n, uint32_t status, ::mkfitdev::SeedSoAView seeds) {
    constexpr uint32_t kBlock = 128;
    const uint32_t nb = n > 0 ? uint32_t(n) : 1u;
    alpaka::exec<Acc1D>(
        queue, make_workdiv<Acc1D>(divide_up_by(nb, kBlock), kBlock), KernelSeedsFromHandoff{}, in, n, status, seeds);
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::handoff
