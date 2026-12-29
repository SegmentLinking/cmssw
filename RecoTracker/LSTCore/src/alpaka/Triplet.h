#ifndef RecoTracker_LSTCore_src_alpaka_Triplet_h
#define RecoTracker_LSTCore_src_alpaka_Triplet_h

#include <limits>

#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"

#include "RecoTracker/LSTCore/interface/alpaka/Common.h"
#include "RecoTracker/LSTCore/interface/ModulesSoA.h"
#include "RecoTracker/LSTCore/interface/ObjectRangesSoA.h"
#include "RecoTracker/LSTCore/interface/MiniDoubletsSoA.h"
#include "RecoTracker/LSTCore/interface/SegmentsSoA.h"
#include "RecoTracker/LSTCore/interface/TripletsSoA.h"
#include "RecoTracker/LSTCore/interface/Circle.h"

#include "MiniDoublet.h"
#include "NeuralNetwork.h"
#include "TrackGeometry.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::lst {

  // Pre-loaded hit coordinates (cm).
  struct T3HitCoords {
    float x1, y1, z1;
    float x2, y2, z2;
    float x3, y3, z3;
  };

  // Triplet charge: the bending direction of the three anchor hits in the transverse plane.
  ALPAKA_FN_ACC ALPAKA_FN_INLINE short tripletCharge(T3HitCoords const& hitCoords) {
    const float cross = (hitCoords.x2 - hitCoords.x1) * (hitCoords.y3 - hitCoords.y1) -
                        (hitCoords.y2 - hitCoords.y1) * (hitCoords.x3 - hitCoords.x1);
    return -1 * ((int)copysignf(1.0f, cross));
  }

  ALPAKA_FN_ACC ALPAKA_FN_INLINE void addTripletToMemory(TripletsBuild triplets,
                                                         unsigned int innerSegmentIndex,
                                                         unsigned int outerSegmentIndex,
                                                         float betaIn,
                                                         float circleRadius,
                                                         float circleCenterX,
                                                         float circleCenterY,
                                                         unsigned int tripletIndex,
                                                         const dnn::t3dnn::ExtraFeatures& t3Feat,
                                                         float (&t3Scores)[dnn::t3dnn::kOutputFeatures],
                                                         short charge) {
    triplets.segmentIndices()[tripletIndex][0] = innerSegmentIndex;
    triplets.segmentIndices()[tripletIndex][1] = outerSegmentIndex;

    triplets.radius()[tripletIndex] = circleRadius;
    triplets.centerX()[tripletIndex] = circleCenterX;
    triplets.centerY()[tripletIndex] = circleCenterY;
    triplets.charge()[tripletIndex] = static_cast<int8_t>(charge);
#ifdef CUT_VALUE_DEBUG
    triplets.betaIn()[tripletIndex] = __F2H(betaIn);
    for (int i = 0; i < Params_T3::kLayers; ++i) {
      triplets.mdDirW()[tripletIndex][i] = t3Feat.mdDirW[i];
      triplets.nMDMod()[tripletIndex][i] = t3Feat.nMDMod[i];
    }
    for (int i = 0; i < Params_T3::kHits; ++i)
      triplets.clustSize()[tripletIndex][i] = t3Feat.clustSize[i];
    triplets.rzResidual()[tripletIndex] = t3Feat.rzResidual;
    triplets.dcaXY()[tripletIndex] = t3Feat.dcaXY;
    triplets.hitSharing()[tripletIndex] = t3Feat.hitSharing;
    triplets.inwardChi2()[tripletIndex] = t3Feat.inwardChi2;
#endif

    triplets.fakeScore()[tripletIndex] = t3Scores[0];
    triplets.promptScore()[tripletIndex] = t3Scores[1];
    triplets.displacedScore()[tripletIndex] = t3Scores[2];
  }

  // The r-z cut of a triplet (loosened by cutScale > 1 for the counting kernel).
  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool passTripletRZCut(TAcc const& acc,
                                                       ModulesConst modules,
                                                       MiniDoubletsConst mds,
                                                       SegmentsConst segments,
                                                       uint16_t innerInnerLowerModuleIndex,
                                                       unsigned int innerSegmentIndex,
                                                       unsigned int outerSegmentIndex,
                                                       const float cutScale) {
    // Triplets that start on a 2S module are kept only from the first 2S barrel layer, none from the layers further out
    // or from the endcap.
    if (modules.moduleType()[innerInnerLowerModuleIndex] == TwoS &&
        !(modules.subdets()[innerInnerLowerModuleIndex] == Barrel && modules.layers()[innerInnerLowerModuleIndex] == 4))
      return false;
    const uint16_t t3Lm[Params_T3::kLayers] = {innerInnerLowerModuleIndex,
                                               segments.outerLowerModuleIndices()[innerSegmentIndex],
                                               segments.outerLowerModuleIndices()[outerSegmentIndex]};
    const unsigned int t3Md[Params_T3::kLayers] = {segments.mdIndices()[innerSegmentIndex][0],
                                                   segments.mdIndices()[outerSegmentIndex][0],
                                                   segments.mdIndices()[outerSegmentIndex][1]};
    return rzLineChi2(modules, anchorPath(acc, mds, t3Md), t3Lm) < kMaxRZLineChi2[Params_T3::kLayers - 3] * cutScale;
  }

  // Segments by outer MD and MDs by hit, for the T3 DNN. They live only while the T3s are built.
  struct T3Surroundings {
    const uint32_t* __restrict__ lastSegByOuterMD;  // LinkSegmentsByOuterMD
    const uint32_t* __restrict__ previousSeg;
    const uint16_t* __restrict__ segInnerLowerModule;
    const uint32_t* __restrict__ nMDsByHit;  // CountMDsByHit
  };

  // Smallest chi2 of the segments that end at the first MD of the T3: does their inner anchor lie on the helix of the T3?
  // The errors are those of the hits and, in the transverse plane, of the scattering in the two layers between them.
  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE float inwardContinuationChi2(TAcc const& acc,
                                                              ModulesConst modules,
                                                              MiniDoubletsConst mds,
                                                              SegmentsConst segments,
                                                              T3Surroundings const& around,
                                                              const T3HitCoords& hits,
                                                              const uint16_t (&lm)[Params_T3::kLayers],
                                                              const unsigned int firstMD,
                                                              const float cx,
                                                              const float cy,
                                                              const float radius) {
    const float dx12 = hits.x2 - hits.x1, dy12 = hits.y2 - hits.y1;
    const float dx23 = hits.x3 - hits.x2, dy23 = hits.y3 - hits.y2;
    const float length12 = alpaka::math::sqrt(acc, dx12 * dx12 + dy12 * dy12);
    const float length23 = alpaka::math::sqrt(acc, dx23 * dx23 + dy23 * dy23);
    const float lengthT3 = length12 + length23;
    const float cotTheta = (hits.z3 - hits.z1) / lengthT3;
    const float varT1 = transverseVariance(modules, lm[0], cy - hits.y1, hits.x1 - cx);
    const float varT2 = transverseVariance(modules, lm[1], cy - hits.y2, hits.x2 - cx);
    const float varT3 = transverseVariance(modules, lm[2], cy - hits.y3, hits.x3 - cx);
    const float varZ1 = zVariance(modules, lm[0], cotTheta * cotTheta);
    const float varZ3 = zVariance(modules, lm[2], cotTheta * cotTheta);
    const float scattering = kScatteringPerCurvature / radius;

    float best = dnn::t3dnn::kMaxInwardChi2;
    for (uint32_t seg = around.lastSegByOuterMD[firstMD]; seg != kInvalidU32Idx; seg = around.previousSeg[seg]) {
      const unsigned int md = segments.mdIndices()[seg][0];
      const uint16_t lowerModule = around.segInnerLowerModule[seg];
      const float dx = mds.anchorX()[md] - hits.x1, dy = mds.anchorY()[md] - hits.y1;
      const float rx = mds.anchorX()[md] - cx, ry = mds.anchorY()[md] - cy;
      const float beyond = alpaka::math::sqrt(acc, dx * dx + dy * dy);
      const float length = lengthT3 + beyond;
      // a shift of one of the three anchors moves the circle at the new hit by this factor
      const float shift1 = length * (length - length23) / (lengthT3 * length12);
      const float shift2 = length * beyond / (length23 * length12);
      const float shift3 = (length - length23) * beyond / (length23 * lengthT3);
      const float kink = shift3 * length23;  // of a scattering in the middle layer
      const float residualT = alpaka::math::sqrt(acc, rx * rx + ry * ry) - radius;
      const float varT = transverseVariance(modules, lowerModule, -ry, rx) + shift1 * shift1 * varT1 +
                         shift2 * shift2 * varT2 + shift3 * shift3 * varT3 +
                         scattering * scattering * (beyond * beyond + kink * kink);
      const float fraction = beyond / lengthT3;
      const float residualZ = mds.anchorZ()[md] - hits.z1 + cotTheta * beyond;
      const float varZ = zVariance(modules, lowerModule, cotTheta * cotTheta) +
                         (1.f + fraction) * (1.f + fraction) * varZ1 + fraction * fraction * varZ3;
      best = alpaka::math::min(acc, best, residualT * residualT / varT + residualZ * residualZ / varZ);
    }
    return best;
  }

  // Largest direction pull that two of the three mini-doublets of a T3 may have.
  HOST_DEVICE_CONSTANT float kMaxSecondDirectionPull = 6.f;

  // Direction test: false if the mini-doublets do not point along the circle through the three anchors. One wrong second
  // hit is allowed, so the second largest pull decides. T3s that pass get the DNN inputs beyond the anchor hits.
  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool passDirectionTestAndFillFeatures(TAcc const& acc,
                                                                       ModulesConst modules,
                                                                       MiniDoubletsConst mds,
                                                                       MiniDoubletsOccupancyConst mdOccupancy,
                                                                       SegmentsConst segments,
                                                                       T3Surroundings const& around,
                                                                       const T3HitCoords& hits,
                                                                       const uint16_t (&lm)[Params_T3::kLayers],
                                                                       const unsigned int (&md)[Params_T3::kLayers],
                                                                       const float cx,
                                                                       const float cy,
                                                                       dnn::t3dnn::ExtraFeatures& feat) {
    const float chx = hits.x3 - hits.x1, chy = hits.y3 - hits.y1;
    const float chord = alpaka::math::sqrt(acc, chx * chx + chy * chy);
    const float chordIn =
        alpaka::math::sqrt(acc, (hits.x2 - hits.x1) * (hits.x2 - hits.x1) + (hits.y2 - hits.y1) * (hits.y2 - hits.y1));
    const float radiusAtFirstAnchor =
        alpaka::math::sqrt(acc, (hits.x1 - cx) * (hits.x1 - cx) + (hits.y1 - cy) * (hits.y1 - cy));
    const float cotTheta = (hits.z3 - hits.z1) / arcLength(acc, chord, radiusAtFirstAnchor);
    const float rzResidual = hits.z2 - hits.z1 - cotTheta * arcLength(acc, chordIn, radiusAtFirstAnchor);

    float pull[Params_T3::kLayers];
    for (int i = 0; i < Params_T3::kLayers; ++i)
      pull[i] = mdDirectionPull(acc, modules, mds, lm[i], md[i], cx, cy, chx, chy, chord, cotTheta);
    const float secondLargest =
        alpaka::math::max(acc,
                          alpaka::math::min(acc, pull[0], pull[1]),
                          alpaka::math::min(acc, alpaka::math::max(acc, pull[0], pull[1]), pull[2]));
    if (!(secondLargest < kMaxSecondDirectionPull))
      return false;

    feat.hitSharing = 1.f;
    for (int i = 0; i < Params_T3::kLayers; ++i) {
      feat.mdDirW[i] = mdDirectionWeight(acc, pull[i]);
      feat.nMDMod[i] = mdOccupancy.nMDs()[lm[i]];
      for (int j = 0; j < Params_MD::kHits; ++j)
        feat.clustSize[Params_MD::kHits * i + j] = mds.clustSize()[md[i]][j];
      feat.hitSharing *= static_cast<float>(around.nMDsByHit[mds.anchorHitIndices()[md[i]]]) *
                         static_cast<float>(around.nMDsByHit[mds.outerHitIndices()[md[i]]]);
    }
    feat.rzResidual = (hits.z1 < 0.f) ? -rzResidual : rzResidual;
    feat.dcaXY = alpaka::math::abs(acc, alpaka::math::sqrt(acc, cx * cx + cy * cy) - radiusAtFirstAnchor);
    feat.inwardChi2 =
        inwardContinuationChi2(acc, modules, mds, segments, around, hits, lm, md[0], cx, cy, radiusAtFirstAnchor);
    return true;
  }

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool runTripletConstraintsAndAlgo(TAcc const& acc,
                                                                   ModulesConst modules,
                                                                   MiniDoubletsConst mds,
                                                                   SegmentsConst segments,
                                                                   MiniDoubletsOccupancyConst mdOccupancy,
                                                                   T3Surroundings const& around,
                                                                   uint16_t innerInnerLowerModuleIndex,
                                                                   unsigned int innerSegmentIndex,
                                                                   unsigned int outerSegmentIndex,
                                                                   float& betaIn,
                                                                   float& circleRadius,
                                                                   float& circleCenterX,
                                                                   float& circleCenterY,
                                                                   dnn::t3dnn::ExtraFeatures& t3Feat,
                                                                   float (&t3Scores)[dnn::t3dnn::kOutputFeatures],
                                                                   short& charge) {
    const unsigned int firstMDIndex = segments.mdIndices()[innerSegmentIndex][0];
    const unsigned int secondMDIndex = segments.mdIndices()[outerSegmentIndex][0];
    const unsigned int thirdMDIndex = segments.mdIndices()[outerSegmentIndex][1];

    T3HitCoords hitCoords;
    hitCoords.x1 = mds.anchorX()[firstMDIndex];
    hitCoords.y1 = mds.anchorY()[firstMDIndex];
    hitCoords.z1 = mds.anchorZ()[firstMDIndex];
    hitCoords.x2 = mds.anchorX()[secondMDIndex];
    hitCoords.y2 = mds.anchorY()[secondMDIndex];
    hitCoords.z2 = mds.anchorZ()[secondMDIndex];
    hitCoords.x3 = mds.anchorX()[thirdMDIndex];
    hitCoords.y3 = mds.anchorY()[thirdMDIndex];
    hitCoords.z3 = mds.anchorZ()[thirdMDIndex];

    std::tie(circleRadius, circleCenterX, circleCenterY) = computeRadiusFromThreeAnchorHits(
        acc, hitCoords.x1, hitCoords.y1, hitCoords.x2, hitCoords.y2, hitCoords.x3, hitCoords.y3);

    // The r-z cut is applied before, in step 1 of CreateTriplets.
    charge = tripletCharge(hitCoords);

    const float sdIn_alpha = __H2F(segments.dPhiChanges()[innerSegmentIndex]);

    betaIn = sdIn_alpha - cms::alpakatools::reducePhiRange(
                              acc,
                              cms::alpakatools::phi(acc, hitCoords.x3 - hitCoords.x1, hitCoords.y3 - hitCoords.y1) -
                                  mds.anchorPhi()[firstMDIndex]);
    const uint16_t lowerModuleIndices[Params_T3::kLayers] = {innerInnerLowerModuleIndex,
                                                             segments.outerLowerModuleIndices()[innerSegmentIndex],
                                                             segments.outerLowerModuleIndices()[outerSegmentIndex]};
    const unsigned int mdIndices[Params_T3::kLayers] = {firstMDIndex, secondMDIndex, thirdMDIndex};
    if (!passDirectionTestAndFillFeatures(acc,
                                          modules,
                                          mds,
                                          mdOccupancy,
                                          segments,
                                          around,
                                          hitCoords,
                                          lowerModuleIndices,
                                          mdIndices,
                                          circleCenterX,
                                          circleCenterY,
                                          t3Feat))
      return false;

    bool inference = lst::t3dnn::runInference(
        acc, mds, firstMDIndex, secondMDIndex, thirdMDIndex, circleRadius, betaIn, t3Feat, t3Scores);
    if (!inference)  // T3-building cut
      return false;

    return true;
  }

  // Segments by inner MD, one block per lower module: those starting at MD m are indexSegByMD[offsetSegByMD[m] + k],
  // k < nSegByMD[m] (zeroed before), in ascending segment index on the serial backend. Optional: the triplet counts
  // list only the segments that start a triplet (outer LS1 candidates of a T5), segInnerLowerModule gets their module.
  struct FillSegmentsByInnerMD {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  ModulesConst modules,
                                  MiniDoubletsOccupancyConst mdOccupancy,
                                  SegmentsConst segments,
                                  SegmentsOccupancyConst segmentsOccupancy,
                                  ObjectRangesConst ranges,
                                  const unsigned int* __restrict__ nTripletsByModule,
                                  const uint32_t* __restrict__ nTripletsBySegment,
                                  uint32_t* __restrict__ nSegByMD,
                                  uint32_t* __restrict__ offsetSegByMD,
                                  uint32_t* __restrict__ indexSegByMD,
                                  uint16_t* __restrict__ segInnerLowerModule) const {
      for (auto module : cms::alpakatools::independent_groups(acc, modules.nLowerModules())) {
        const unsigned int nSegs = segmentsOccupancy.nSegments()[module];
        if (nSegs == 0 || (nTripletsByModule != nullptr && nTripletsByModule[module] == 0))
          continue;
        const unsigned int firstSeg = ranges.segmentModuleIndices()[module];
        for (auto k : cms::alpakatools::independent_group_elements(acc, nSegs)) {
          const unsigned int seg = firstSeg + k;
          if (nTripletsBySegment == nullptr || nTripletsBySegment[seg] > 0)
            alpaka::atomicAdd(acc, &nSegByMD[segments.mdIndices()[seg][0]], 1u, alpaka::hierarchy::Threads{});
        }
        alpaka::syncBlockThreads(acc);
        if (cms::alpakatools::once_per_block(acc)) {
          unsigned int offset = firstSeg;
          const unsigned int firstMD = ranges.mdRanges()[module][0];
          const unsigned int nMDs = mdOccupancy.nMDs()[module];
          for (unsigned int md = firstMD; md < firstMD + nMDs; ++md) {
            offsetSegByMD[md] = offset;
            offset += nSegByMD[md];
            nSegByMD[md] = 0;
          }
        }
        alpaka::syncBlockThreads(acc);
        for (auto k : cms::alpakatools::independent_group_elements(acc, nSegs)) {
          const unsigned int seg = firstSeg + k;
          if (nTripletsBySegment != nullptr && nTripletsBySegment[seg] == 0)
            continue;
          const unsigned int md = segments.mdIndices()[seg][0];
          const unsigned int position = alpaka::atomicAdd(acc, &nSegByMD[md], 1u, alpaka::hierarchy::Threads{});
          indexSegByMD[offsetSegByMD[md] + position] = seg;
          if (segInnerLowerModule != nullptr)
            segInnerLowerModule[seg] = module;
        }
        alpaka::syncBlockThreads(acc);
      }
    }
  };

  // Segments by outer MD as chains: lastSegByOuterMD[m], then previousSeg of each segment, until kInvalidU32Idx (set
  // before).
  struct LinkSegmentsByOuterMD {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  SegmentsConst segments,
                                  const unsigned int nSegments,
                                  uint32_t* __restrict__ lastSegByOuterMD,
                                  uint32_t* __restrict__ previousSeg) const {
      for (uint32_t seg : cms::alpakatools::uniform_elements(acc, nSegments))
        previousSeg[seg] =
            alpaka::atomicExch(acc, &lastSegByOuterMD[segments.mdIndices()[seg][1]], seg, alpaka::hierarchy::Blocks{});
    }
  };

  // nMDsByHit is set to 0 before.
  struct CountMDsByHit {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  ModulesConst modules,
                                  MiniDoubletsConst mds,
                                  MiniDoubletsOccupancyConst mdOccupancy,
                                  ObjectRangesConst ranges,
                                  uint32_t* __restrict__ nMDsByHit) const {
      for (uint16_t module : cms::alpakatools::uniform_elements(acc, modules.nLowerModules())) {
        const unsigned int firstMD = ranges.mdRanges()[module][0];
        for (unsigned int md = firstMD; md < firstMD + mdOccupancy.nMDs()[module]; ++md) {
          alpaka::atomicAdd(acc, &nMDsByHit[mds.anchorHitIndices()[md]], 1u, alpaka::hierarchy::Blocks{});
          alpaka::atomicAdd(acc, &nMDsByHit[mds.outerHitIndices()[md]], 1u, alpaka::hierarchy::Blocks{});
        }
      }
    }
  };

  // Full T3 selection of one segment pair; a passing pair gets the next slot of the inner module's range and is
  // counted per segment and per inner MD (callers run several blocks per module, hence the device-wide atomics).
  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void tryAddTriplet(TAcc const& acc,
                                                    ModulesConst modules,
                                                    MiniDoubletsConst mds,
                                                    SegmentsConst segments,
                                                    MiniDoubletsOccupancyConst mdOccupancy,
                                                    TripletsBuild triplets,
                                                    TripletsOccupancy tripletsOccupancy,
                                                    TripletsRanges tripletsRangesBySegment,
                                                    TripletCounts tripletCountsByMD,
                                                    ObjectRanges ranges,
                                                    T3Surroundings const& around,
                                                    unsigned int innerSegmentIndex,
                                                    unsigned int outerSegmentIndex,
                                                    uint16_t innerInnerLowerModuleIndex) {
    float betaIn, circleRadius, circleCenterX, circleCenterY;
    short charge;
    dnn::t3dnn::ExtraFeatures t3Feat;
    float t3Scores[dnn::t3dnn::kOutputFeatures] = {0.f};

    bool success = runTripletConstraintsAndAlgo(acc,
                                                modules,
                                                mds,
                                                segments,
                                                mdOccupancy,
                                                around,
                                                innerInnerLowerModuleIndex,
                                                innerSegmentIndex,
                                                outerSegmentIndex,
                                                betaIn,
                                                circleRadius,
                                                circleCenterX,
                                                circleCenterY,
                                                t3Feat,
                                                t3Scores,
                                                charge);
    if (!success)
      return;
    unsigned int totOccupancyTriplets = alpaka::atomicAdd(
        acc, &tripletsOccupancy.totOccupancyTriplets()[innerInnerLowerModuleIndex], 1u, alpaka::hierarchy::Blocks{});
    if (static_cast<int>(totOccupancyTriplets) >= ranges.tripletModuleOccupancy()[innerInnerLowerModuleIndex]) {
      alpaka::atomicAdd(acc, &ranges.nTripletOverflows(), 1u, alpaka::hierarchy::Blocks{});
#ifdef WARNINGS
      printf("Triplet excess alert! Module index = %d, Occupancy = %d\n",
             innerInnerLowerModuleIndex,
             totOccupancyTriplets);
#endif
      return;
    }
    const unsigned int tripletModuleIndex = alpaka::atomicAdd(
        acc, &tripletsOccupancy.nTriplets()[innerInnerLowerModuleIndex], 1u, alpaka::hierarchy::Blocks{});
    const unsigned int tripletIndex = ranges.tripletModuleIndices()[innerInnerLowerModuleIndex] + tripletModuleIndex;
    // Only count here: CompactTriplets fills the by-segment lists; the by-MD counts are read by the DNN features.
    alpaka::atomicAdd(acc, &tripletsRangesBySegment.n()[innerSegmentIndex], 1u, alpaka::hierarchy::Blocks{});
    auto const innerMDIndex = segments.mdIndices()[innerSegmentIndex][0];
    alpaka::atomicAdd(acc, &tripletCountsByMD.n()[innerMDIndex], 1u, alpaka::hierarchy::Blocks{});

    addTripletToMemory(triplets,
                       innerSegmentIndex,
                       outerSegmentIndex,
                       betaIn,
                       circleRadius,
                       circleCenterX,
                       circleCenterY,
                       tripletIndex,
                       t3Feat,
                       t3Scores,
                       charge);
  }

  using T3PassMaskType = uint32_t;
  // Max length of outer LS pass bits CountSegmentConnections stores per inner segment (pass mask)
  constexpr unsigned int kT3PassMaskBits = std::numeric_limits<T3PassMaskType>::digits;

  // Step 1 of the triplet creation, flat over the OT segments: the pairs passing the r-z cut are stored
  // per inner module in the creation buffer (in segment order on the serial backends, arrival order on GPU).
  struct CreateTriplets {
    ALPAKA_FN_ACC void operator()(Acc2D const& acc,
                                  ModulesConst modules,
                                  MiniDoubletsConst mds,
                                  SegmentsT3CountsConst segT3Counts,
                                  SegmentsConst segments,
                                  TripletsScratch scratch,
                                  ObjectRanges ranges,
                                  const uint32_t* __restrict__ nSegByMD,
                                  const uint32_t* __restrict__ offsetSegByMD,
                                  const uint32_t* __restrict__ indexSegByMD,
                                  const uint16_t* __restrict__ segInnerLowerModule,
                                  const unsigned int nSegments,
                                  uint32_t* __restrict__ matchCount,  // per-module cursor of the stored pairs
                                  const T3PassMaskType* __restrict__ t3PassMask) const {
      for (unsigned int innerSegmentIndex : cms::alpakatools::uniform_elements_y(acc, nSegments)) {
        if (segT3Counts.connectedMax()[innerSegmentIndex] == 0)
          continue;

        const uint16_t innerInnerLowerModuleIndex = segInnerLowerModule[innerSegmentIndex];
        const unsigned int middleMDIndex = segments.mdIndices()[innerSegmentIndex][1];

        // Only the segments that start at the shared MD (in segment index order on the serial backends).
        const unsigned int nOuterSegments = nSegByMD[middleMDIndex];
        if (nOuterSegments == 0)
          continue;
        const unsigned int outerListOffset = offsetSegByMD[middleMDIndex];

        const T3PassMaskType passBits = t3PassMask[innerSegmentIndex];

        for (unsigned int outerListIndex : cms::alpakatools::uniform_elements_x(acc, nOuterSegments)) {
          const unsigned int outerSegmentIndex = indexSegByMD[outerListOffset + outerListIndex];

          const bool pass = outerListIndex < kT3PassMaskBits ? (passBits >> outerListIndex) & 1u
                                                             : passTripletRZCut(acc,
                                                                                modules,
                                                                                mds,
                                                                                segments,
                                                                                innerInnerLowerModuleIndex,
                                                                                innerSegmentIndex,
                                                                                outerSegmentIndex,
                                                                                1.f);
          if (!pass)
            continue;

          // Match inner Sg and Outer Sg
          const unsigned int mIdx =
              alpaka::atomicAdd(acc, &matchCount[innerInnerLowerModuleIndex], 1u, alpaka::hierarchy::Blocks{});
          if (static_cast<int>(mIdx) >= ranges.tripletModuleOccupancy()[innerInnerLowerModuleIndex]) {
            alpaka::atomicAdd(acc, &ranges.nTripletOverflows(), 1u, alpaka::hierarchy::Blocks{});
            continue;
          }

          const unsigned int tripletIndex = ranges.tripletModuleIndices()[innerInnerLowerModuleIndex] + mIdx;
          scratch.segmentIndices()[tripletIndex][0] = innerSegmentIndex;
          scratch.segmentIndices()[tripletIndex][1] = outerSegmentIndex;
          scratch.isEmpty()[tripletIndex] = 0;
        }
      }
    }
  };

  // Step 2 of the triplet creation: the full selection of every match stored by CreateTriplets, flat over the
  // creation buffer (unused slots stay isEmpty). Slot order = the per-module order of step 1.
  struct CreateTripletsFromMatches {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  ModulesConst modules,
                                  MiniDoubletsConst mds,
                                  SegmentsConst segments,
                                  MiniDoubletsOccupancyConst mdOccupancy,
                                  TripletsBuild triplets,
                                  TripletsOccupancy tripletsOccupancy,
                                  TripletsScratch scratch,
                                  TripletsRanges tripletsRangesBySegment,
                                  TripletCounts tripletCountsByMD,
                                  ObjectRanges ranges,
                                  T3Surroundings const around,
                                  const unsigned int nSlots) const {
      for (unsigned int slot : cms::alpakatools::uniform_elements(acc, nSlots)) {
        if (scratch.isEmpty()[slot])
          continue;
        const unsigned int innerSegmentIndex = scratch.segmentIndices()[slot][0];
        const unsigned int outerSegmentIndex = scratch.segmentIndices()[slot][1];
        tryAddTriplet(acc,
                      modules,
                      mds,
                      segments,
                      mdOccupancy,
                      triplets,
                      tripletsOccupancy,
                      tripletsRangesBySegment,
                      tripletCountsByMD,
                      ranges,
                      around,
                      innerSegmentIndex,
                      outerSegmentIndex,
                      around.segInnerLowerModule[innerSegmentIndex]);
      }
    }
  };

  struct CountSegmentConnections {
    ALPAKA_FN_ACC void operator()(Acc2D const& acc,
                                  ModulesConst modules,
                                  MiniDoubletsConst mds,
                                  SegmentsT3Counts segT3Counts,
                                  Segments segments,
                                  const uint32_t* __restrict__ nSegByMD,
                                  const uint32_t* __restrict__ offsetSegByMD,
                                  const uint32_t* __restrict__ indexSegByMD,
                                  const uint16_t* __restrict__ segInnerLowerModule,
                                  const unsigned int nSegments,
                                  T3PassMaskType* __restrict__ t3PassMask) const {
      // Flat over the OT segments, each one handled by the threads of one block: the atomicAdd below with
      // hierarchy::Threads{} requires one block in x.
      ALPAKA_ASSERT_ACC((alpaka::getWorkDiv<alpaka::Grid, alpaka::Blocks>(acc)[1] == 1));
      const auto& mdIndices = segments.mdIndices();

      for (unsigned int innerSegmentIndex : cms::alpakatools::uniform_elements_y(acc, nSegments)) {
        const uint16_t innerInnerLowerModuleIndex = segInnerLowerModule[innerSegmentIndex];
        const unsigned int middleMDIndex = mdIndices[innerSegmentIndex][1];

        // Only the segments that start at the shared MD.
        const unsigned int nOuterSegments = nSegByMD[middleMDIndex];
        if (nOuterSegments == 0)
          continue;
        const unsigned int outerListOffset = offsetSegByMD[middleMDIndex];

        for (unsigned int outerListIndex : cms::alpakatools::uniform_elements_x(acc, nOuterSegments)) {
          const unsigned int outerSegmentIndex = indexSegByMD[outerListOffset + outerListIndex];

          // Candidates in the pass mask: the exact step-1 decision, stored; the others: a superset of step 1.
          const bool inPassMask = outerListIndex < kT3PassMaskBits;
          const bool passRZ = passTripletRZCut(acc,
                                               modules,
                                               mds,
                                               segments,
                                               innerInnerLowerModuleIndex,
                                               innerSegmentIndex,
                                               outerSegmentIndex,
                                               inPassMask ? 1.f : kCountCutSlack);
          if (passRZ && inPassMask)
            alpaka::atomicOr(
                acc, &t3PassMask[innerSegmentIndex], T3PassMaskType(1) << outerListIndex, alpaka::hierarchy::Threads{});
          if (passRZ) {
            alpaka::atomicAdd(acc, &segT3Counts.connectedMax()[innerSegmentIndex], 1u, alpaka::hierarchy::Threads{});
          }
        }
      }
    }
  };

  struct CreateTripletArrayRanges {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  ModulesConst modules,
                                  ObjectRanges ranges,
                                  SegmentsT3CountsConst segT3Counts,
                                  SegmentsOccupancyConst segOcc) const {
      // 1-block kernel
      ALPAKA_ASSERT_ACC((alpaka::getWorkDiv<alpaka::Grid, alpaka::Blocks>(acc)[0] == 1));

      int& nTotalTriplets = alpaka::declareSharedVar<int, __COUNTER__>(acc);
      if (cms::alpakatools::once_per_block(acc))
        nTotalTriplets = 0;
      alpaka::syncBlockThreads(acc);

      for (uint16_t innerLowerModuleArrayIdx : cms::alpakatools::uniform_elements(acc, modules.nLowerModules())) {
        const unsigned int nInnerSegments = segOcc.nSegments()[innerLowerModuleArrayIdx];
        if (nInnerSegments == 0) {
          ranges.tripletModuleIndices()[innerLowerModuleArrayIdx] = nTotalTriplets;
          ranges.tripletModuleOccupancy()[innerLowerModuleArrayIdx] = 0;
          continue;
        }

        // Sum the connected counts of all segments in this module.
        const unsigned int firstSegIdx = ranges.segmentRanges()[innerLowerModuleArrayIdx][0];
        int dynamicCount = 0;
        for (unsigned int s = 0; s < nInnerSegments; ++s) {
          dynamicCount += segT3Counts.connectedMax()[firstSegIdx + s];
        }

        ranges.tripletModuleOccupancy()[innerLowerModuleArrayIdx] = dynamicCount;
        unsigned int nTotT = alpaka::atomicAdd(acc, &nTotalTriplets, dynamicCount, alpaka::hierarchy::Threads{});
        ranges.tripletModuleIndices()[innerLowerModuleArrayIdx] = nTotT;
      }

      // Wait for all threads to finish before reporting final values
      alpaka::syncBlockThreads(acc);
      if (cms::alpakatools::once_per_block(acc)) {
        ranges.nTotalTrips() = nTotalTriplets;
        ranges.nTripletOverflows() = 0;
      }
    }
  };

  // Lays the created triplets out densely, module by module: module m gets [compact offset, + nTriplets[m]), with
  // the offsets from CompactModuleOffsetsKernel. Saves the creation-time module offsets in looseModuleIndices for
  // CompactTriplets.
  struct SetCompactTripletModuleIndices {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  ModulesConst modules,
                                  TripletsOccupancyConst tripletsOccupancy,
                                  const int* compactModuleIndices,
                                  ObjectRanges ranges,
                                  int* looseModuleIndices) const {
      for (uint16_t i : cms::alpakatools::uniform_elements(acc, modules.nLowerModules())) {
        looseModuleIndices[i] = ranges.tripletModuleIndices()[i];
        ranges.tripletModuleIndices()[i] = compactModuleIndices[i];
        ranges.tripletModuleOccupancy()[i] = tripletsOccupancy.nTriplets()[i];
      }
      if (cms::alpakatools::once_per_grid(acc))
        ranges.nTotalTrips() = compactModuleIndices[modules.nLowerModules()];
    }
  };

  // Exclusive prefix sum of n()[first, first + count) from base into offset() by the threads of the block, one
  // contiguous chunk each (chunkSums: one entry per thread); n() is reset as the fill cursor.
  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void setTripletRangeOffsets(TAcc const& acc,
                                                             TripletsRanges tripletsRanges,
                                                             unsigned int first,
                                                             unsigned int count,
                                                             unsigned int base,
                                                             unsigned int flatThreadIdx,
                                                             unsigned int flatThreadExtent,
                                                             unsigned int* chunkSums) {
    const unsigned int chunk = cms::alpakatools::divide_up_by(count, flatThreadExtent);
    const unsigned int begin = cms::alpakatools::idx_min(flatThreadIdx * chunk, count);
    const unsigned int end = cms::alpakatools::idx_min(begin + chunk, count);
    unsigned int sum = 0;
    for (unsigned int i = begin; i < end; ++i)
      sum += tripletsRanges.n()[first + i];
    chunkSums[flatThreadIdx] = sum;
    alpaka::syncBlockThreads(acc);
    if (cms::alpakatools::once_per_block(acc)) {
      unsigned int total = base;
      // Only the threads with a non-empty chunk.
      const unsigned int nUsedChunks = chunk == 0 ? 0 : cms::alpakatools::divide_up_by(count, chunk);
      for (unsigned int chunkIndex = 0; chunkIndex < nUsedChunks; ++chunkIndex) {
        const unsigned int chunkSum = chunkSums[chunkIndex];
        chunkSums[chunkIndex] = total;
        total += chunkSum;
      }
    }
    alpaka::syncBlockThreads(acc);
    unsigned int offset = chunkSums[flatThreadIdx];
    for (unsigned int i = begin; i < end; ++i) {
      tripletsRanges.offset()[first + i] = offset;
      offset += tripletsRanges.n()[first + i];
      tripletsRanges.n()[first + i] = 0;
    }
    alpaka::syncBlockThreads(acc);
  }

  // Copies the triplets of each module from the creation buffer into the exact-size one (initializing the
  // columns filled by later stages) and fills the by-segment lists, whose counts come from creation.
  struct CompactTriplets {
    ALPAKA_FN_ACC void operator()(Acc3D const& acc,
                                  SegmentsConst segments,
                                  SegmentsOccupancyConst segmentsOccupancy,
                                  TripletsBuildConst looseTriplets,
                                  TripletsOccupancyConst tripletsOccupancy,
                                  Triplets triplets,
                                  TripletsBySegment tripletsBySegment,
                                  TripletsRanges tripletsRangesBySegment,
                                  ObjectRangesConst ranges,
                                  const int* looseModuleIndices,
                                  const uint16_t* index_gpu,
                                  uint16_t nonZeroModules) const {
      ALPAKA_ASSERT_ACC((alpaka::getWorkDiv<alpaka::Grid, alpaka::Blocks>(acc)[1] == 1) &&
                        (alpaka::getWorkDiv<alpaka::Grid, alpaka::Blocks>(acc)[2] == 1));

      const auto threadIdx = alpaka::getIdx<alpaka::Block, alpaka::Threads>(acc);
      const auto blockDim = alpaka::getWorkDiv<alpaka::Block, alpaka::Threads>(acc);
      const int flatThreadIdxXY = threadIdx.y() * blockDim.x() + threadIdx.x();
      const int flatThreadExtent = blockDim.x() * blockDim.y();

      constexpr int kMaxThreads = 1024;
      ALPAKA_ASSERT_ACC(flatThreadExtent <= kMaxThreads);
      auto& chunkSums = alpaka::declareSharedVar<unsigned int[kMaxThreads], __COUNTER__>(acc);

      for (uint16_t innerLowerModuleArrayIdx : cms::alpakatools::uniform_groups_z(acc, nonZeroModules)) {
        const uint16_t lowerModuleIndex = index_gpu[innerLowerModuleArrayIdx];
        const unsigned int compactOffset = ranges.tripletModuleIndices()[lowerModuleIndex];

        setTripletRangeOffsets(acc,
                               tripletsRangesBySegment,
                               ranges.segmentRanges()[lowerModuleIndex][0],
                               segmentsOccupancy.nSegments()[lowerModuleIndex],
                               compactOffset,
                               flatThreadIdxXY,
                               flatThreadExtent,
                               chunkSums);

        const unsigned int looseOffset = looseModuleIndices[lowerModuleIndex];
        const unsigned int nTriplets = tripletsOccupancy.nTriplets()[lowerModuleIndex];
        for (unsigned int i = flatThreadIdxXY; i < nTriplets; i += flatThreadExtent) {
          const unsigned int src = looseOffset + i;
          const unsigned int dst = compactOffset + i;
          const unsigned int innerSegmentIndex = looseTriplets.segmentIndices()[src][0];
          const unsigned int outerSegmentIndex = looseTriplets.segmentIndices()[src][1];
          triplets.segmentIndices()[dst][0] = innerSegmentIndex;
          triplets.segmentIndices()[dst][1] = outerSegmentIndex;
          triplets.lowerModuleIndices()[dst][0] = lowerModuleIndex;
          triplets.lowerModuleIndices()[dst][1] = segments.outerLowerModuleIndices()[innerSegmentIndex];
          triplets.lowerModuleIndices()[dst][2] = segments.outerLowerModuleIndices()[outerSegmentIndex];
          triplets.centerX()[dst] = looseTriplets.centerX()[src];
          triplets.centerY()[dst] = looseTriplets.centerY()[src];
          triplets.radius()[dst] = looseTriplets.radius()[src];
          triplets.fakeScore()[dst] = looseTriplets.fakeScore()[src];
          triplets.promptScore()[dst] = looseTriplets.promptScore()[src];
          triplets.displacedScore()[dst] = looseTriplets.displacedScore()[src];
          triplets.charge()[dst] = looseTriplets.charge()[src];
          triplets.partOfPT5()[dst] = false;
          triplets.partOfT5()[dst] = false;
          triplets.partOfPT3()[dst] = false;
#ifdef CUT_VALUE_DEBUG
          triplets.betaIn()[dst] = looseTriplets.betaIn()[src];
          triplets.mdDirW()[dst] = looseTriplets.mdDirW()[src];
          triplets.rzResidual()[dst] = looseTriplets.rzResidual()[src];
          triplets.dcaXY()[dst] = looseTriplets.dcaXY()[src];
          triplets.nMDMod()[dst] = looseTriplets.nMDMod()[src];
          triplets.clustSize()[dst] = looseTriplets.clustSize()[src];
          triplets.hitSharing()[dst] = looseTriplets.hitSharing()[src];
          triplets.inwardChi2()[dst] = looseTriplets.inwardChi2()[src];
#endif

          const unsigned int bySegmentIndex =
              tripletsRangesBySegment.offset()[innerSegmentIndex] +
              alpaka::atomicAdd(acc, &tripletsRangesBySegment.n()[innerSegmentIndex], 1u, alpaka::hierarchy::Threads{});
          tripletsBySegment.tripletIndex()[bySegmentIndex] = dst;
        }
      }
    }
  };
}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst
#endif
