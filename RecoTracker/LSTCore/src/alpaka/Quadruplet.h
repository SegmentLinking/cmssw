#ifndef RecoTracker_LSTCore_src_alpaka_Quadruplet_h
#define RecoTracker_LSTCore_src_alpaka_Quadruplet_h

#include <limits>

#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"

#include "RecoTracker/LSTCore/interface/ObjectRangesSoA.h"
#include "RecoTracker/LSTCore/interface/MiniDoubletsSoA.h"
#include "RecoTracker/LSTCore/interface/SegmentsSoA.h"
#include "RecoTracker/LSTCore/interface/TripletsSoA.h"
#include "RecoTracker/LSTCore/interface/QuadrupletsSoA.h"
#include "RecoTracker/LSTCore/interface/alpaka/Common.h"
#include "RecoTracker/LSTCore/interface/ModulesSoA.h"
#include "RecoTracker/LSTCore/interface/Circle.h"

#include "NeuralNetwork.h"
#include "Quintuplet.h"
#include "TrackGeometry.h"
#include "TripletAccessors.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::lst {
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void addQuadrupletToMemory(ModulesConst modules,
                                                            MiniDoubletsConst mds,
                                                            SegmentsConst segments,
                                                            TripletsConst triplets,
                                                            Quadruplets quadruplets,
                                                            unsigned int innerTripletIndex,
                                                            unsigned int outerTripletIndex,
                                                            uint16_t lowerModule1,
                                                            uint16_t lowerModule2,
                                                            uint16_t lowerModule3,
                                                            uint16_t lowerModule4,
                                                            float innerRadius,
                                                            float outerRadius,
                                                            float pt,
                                                            float eta,
                                                            float phi,
                                                            unsigned int quadrupletIndex,
                                                            float promptScore,
                                                            float displacedScore,
                                                            float fakeScore,
                                                            float regressionCenterX,
                                                            float regressionCenterY,
                                                            float regressionRadius,
                                                            float nonAnchorRegressionRadius) {
    quadruplets.tripletIndices()[quadrupletIndex][0] = innerTripletIndex;
    quadruplets.tripletIndices()[quadrupletIndex][1] = outerTripletIndex;

    quadruplets.lowerModuleIndices()[quadrupletIndex][0] = lowerModule1;
    quadruplets.lowerModuleIndices()[quadrupletIndex][1] = lowerModule2;
    quadruplets.lowerModuleIndices()[quadrupletIndex][2] = lowerModule3;
    quadruplets.lowerModuleIndices()[quadrupletIndex][3] = lowerModule4;
    quadruplets.eta()[quadrupletIndex] = __F2H(eta);
    quadruplets.phi()[quadrupletIndex] = __F2H(phi);
    quadruplets.isDup()[quadrupletIndex] = 0;
    quadruplets.innerRadius()[quadrupletIndex] = __F2H(innerRadius);
    quadruplets.outerRadius()[quadrupletIndex] = __F2H(outerRadius);
    quadruplets.pt()[quadrupletIndex] = __F2H(pt);
    quadruplets.logicalLayers()[quadrupletIndex][0] =
        getLogicalLayer(modules, triplets.lowerModuleIndices()[innerTripletIndex][0]);
    quadruplets.logicalLayers()[quadrupletIndex][1] =
        getLogicalLayer(modules, triplets.lowerModuleIndices()[innerTripletIndex][1]);
    quadruplets.logicalLayers()[quadrupletIndex][2] =
        getLogicalLayer(modules, triplets.lowerModuleIndices()[innerTripletIndex][2]);
    quadruplets.logicalLayers()[quadrupletIndex][3] =
        getLogicalLayer(modules, triplets.lowerModuleIndices()[outerTripletIndex][2]);

    unsigned int innerT3Hits[Params_T3::kHits];
    getTripletHitIndices(mds, segments, triplets, innerTripletIndex, innerT3Hits);
    // Only the outer triplet's final two hits are kept, so fetch its last
    // mini-doublet rather than gathering all six of its hit indices.
    unsigned int outerLastMD = getTripletLastMDIndex(segments, triplets, outerTripletIndex);

    quadruplets.hitIndices()[quadrupletIndex][0] = innerT3Hits[0];
    quadruplets.hitIndices()[quadrupletIndex][1] = innerT3Hits[1];
    quadruplets.hitIndices()[quadrupletIndex][2] = innerT3Hits[2];
    quadruplets.hitIndices()[quadrupletIndex][3] = innerT3Hits[3];
    quadruplets.hitIndices()[quadrupletIndex][4] = innerT3Hits[4];
    quadruplets.hitIndices()[quadrupletIndex][5] = innerT3Hits[5];
    quadruplets.hitIndices()[quadrupletIndex][6] = mds.anchorHitIndices()[outerLastMD];
    quadruplets.hitIndices()[quadrupletIndex][7] = mds.outerHitIndices()[outerLastMD];

    quadruplets.displacedScore()[quadrupletIndex] = displacedScore;
    quadruplets.fakeScore()[quadrupletIndex] = fakeScore;

    quadruplets.regressionRadius()[quadrupletIndex] = regressionRadius;
#ifdef CUT_VALUE_DEBUG
    quadruplets.promptScore()[quadrupletIndex] = promptScore;
    quadruplets.nonAnchorRegressionRadius()[quadrupletIndex] = nonAnchorRegressionRadius;
#endif
    quadruplets.regressionCenterX()[quadrupletIndex] = regressionCenterX;
    quadruplets.regressionCenterY()[quadrupletIndex] = regressionCenterY;
  };

  // Largest direction pull that a mini-doublet of a T4 may have.
  HOST_DEVICE_CONSTANT float kMaxT4DirectionPull = 6.f;

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool runQuadrupletDefaultAlgo(TAcc const& acc,
                                                               ModulesConst modules,
                                                               MiniDoubletsConst mds,
                                                               SegmentsConst segments,
                                                               TripletsConst triplets,
                                                               MiniDoubletsOccupancyConst mdOccupancy,
                                                               TripletCountsConst tripletCountsByMD,
                                                               uint16_t lowerModuleIndex1,
                                                               uint16_t lowerModuleIndex2,
                                                               uint16_t lowerModuleIndex3,
                                                               uint16_t lowerModuleIndex4,
                                                               unsigned int innerTripletIndex,
                                                               unsigned int outerTripletIndex,
                                                               float& regressionCenterX,
                                                               float& regressionCenterY,
                                                               float& regressionRadius,
                                                               float& nonAnchorRegressionRadius,
                                                               float& promptScore,
                                                               float& displacedScore,
                                                               float& fakeScore) {
    unsigned int firstSegmentIndex = triplets.segmentIndices()[innerTripletIndex][0];
    unsigned int secondSegmentIndex = triplets.segmentIndices()[innerTripletIndex][1];
    unsigned int thirdSegmentIndex = triplets.segmentIndices()[outerTripletIndex][1];

    unsigned int firstMDIndex = segments.mdIndices()[firstSegmentIndex][0];
    unsigned int secondMDIndex = segments.mdIndices()[secondSegmentIndex][0];
    unsigned int thirdMDIndex = segments.mdIndices()[secondSegmentIndex][1];
    unsigned int fourthMDIndex = segments.mdIndices()[thirdSegmentIndex][1];

    float x1 = mds.anchorX()[firstMDIndex];
    float x2 = mds.anchorX()[secondMDIndex];
    float x3 = mds.anchorX()[thirdMDIndex];
    float x4 = mds.anchorX()[fourthMDIndex];

    float y1 = mds.anchorY()[firstMDIndex];
    float y2 = mds.anchorY()[secondMDIndex];
    float y3 = mds.anchorY()[thirdMDIndex];
    float y4 = mds.anchorY()[fourthMDIndex];

    float innerRadius = triplets.radius()[innerTripletIndex];
    float outerRadius = triplets.radius()[outerTripletIndex];

    const uint16_t t4Lm[Params_T4::kLayers] = {
        lowerModuleIndex1, lowerModuleIndex2, lowerModuleIndex3, lowerModuleIndex4};
    const unsigned int t4Md[Params_T4::kLayers] = {firstMDIndex, secondMDIndex, thirdMDIndex, fourthMDIndex};
    const auto path = anchorPath(acc, mds, t4Md);
    if (not passHelixCuts(acc, modules, path, t4Lm, rzLineChi2(modules, path, t4Lm)))
      return false;

    // 4 categories for sigmas
    float delta1[4], delta2[4], slopes[4];
    bool isFlat[4];

    float xVec[] = {x1, x2, x3, x4};
    float yVec[] = {y1, y2, y3, y4};

    computeSigmasForRegression(acc, modules, t4Lm, delta1, delta2, slopes, isFlat, Params_T4::kLayers);
    regressionRadius = computeRadiusUsingRegression(
        acc, Params_T4::kLayers, xVec, yVec, delta1, delta2, slopes, isFlat, regressionCenterX, regressionCenterY);

    // the same with the other hits
    //non anchor is always shifted for tilted and endcap!
    float nonAnchorDelta1[Params_T4::kLayers], nonAnchorDelta2[Params_T4::kLayers], nonAnchorSlopes[Params_T4::kLayers];
    float nonAnchorxs[] = {mds.outerX()[firstMDIndex],
                           mds.outerX()[secondMDIndex],
                           mds.outerX()[thirdMDIndex],
                           mds.outerX()[fourthMDIndex]};
    float nonAnchorys[] = {mds.outerY()[firstMDIndex],
                           mds.outerY()[secondMDIndex],
                           mds.outerY()[thirdMDIndex],
                           mds.outerY()[fourthMDIndex]};

    bool nonAnchorisFlat[4];
    float nonAnchorRegressionG, nonAnchorRegressionF;

    computeSigmasForRegression(acc,
                               modules,
                               t4Lm,
                               nonAnchorDelta1,
                               nonAnchorDelta2,
                               nonAnchorSlopes,
                               nonAnchorisFlat,
                               Params_T4::kLayers,
                               false);

    nonAnchorRegressionRadius = computeRadiusUsingRegression(acc,
                                                             Params_T4::kLayers,
                                                             nonAnchorxs,
                                                             nonAnchorys,
                                                             nonAnchorDelta1,
                                                             nonAnchorDelta2,
                                                             nonAnchorSlopes,
                                                             nonAnchorisFlat,
                                                             nonAnchorRegressionG,
                                                             nonAnchorRegressionF);

    const auto t4Feat = computeDnnFeatures<Params_T4::kLayers, 0, 1, 3, 1>(
        acc, modules, mds, mdOccupancy, tripletCountsByMD, t4Lm, t4Md);
    if (t4Feat.mdDirMaxPull >= kMaxT4DirectionPull)
      return false;

    bool inference = lst::t4dnn::runInference(acc,
                                              mds,
                                              modules,
                                              firstMDIndex,
                                              secondMDIndex,
                                              thirdMDIndex,
                                              fourthMDIndex,
                                              lowerModuleIndex1,
                                              lowerModuleIndex2,
                                              lowerModuleIndex3,
                                              lowerModuleIndex4,
                                              innerRadius,
                                              outerRadius,
                                              promptScore,
                                              displacedScore,
                                              fakeScore,
                                              regressionRadius,
                                              nonAnchorRegressionRadius,
                                              triplets.fakeScore()[innerTripletIndex],
                                              triplets.promptScore()[innerTripletIndex],
                                              triplets.displacedScore()[innerTripletIndex],
                                              triplets.fakeScore()[outerTripletIndex],
                                              triplets.promptScore()[outerTripletIndex],
                                              triplets.displacedScore()[outerTripletIndex],
                                              t4Feat);

    if (!inference) {
      return false;
    }
    return true;
  };

  // Outer-triplet filters, same charge and pT cut (mean radius of both triplets), for the T4 counting and creation kernels
  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool passT4OuterTripletFilters(
      TripletsConst triplets, unsigned int outerTripletIndex, short innerCharge, float innerRadius, const float ptCut) {
    if (triplets.partOfPT5()[outerTripletIndex] || triplets.partOfT5()[outerTripletIndex] ||
        triplets.partOfPT3()[outerTripletIndex])
      return false;
    return triplets.charge()[outerTripletIndex] == innerCharge &&
           (innerRadius + triplets.radius()[outerTripletIndex]) * k2Rinv1GeVf >= ptCut;
  }

  // Full T4 selection of one (inner, outer) triplet pair; a passing pair gets the next slot of lowerModule1's range.
  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void tryAddQuadruplet(TAcc const& acc,
                                                       ModulesConst modules,
                                                       MiniDoubletsConst mds,
                                                       SegmentsConst segments,
                                                       TripletsConst triplets,
                                                       MiniDoubletsOccupancyConst mdOccupancy,
                                                       TripletCountsConst tripletCountsByMD,
                                                       Quadruplets quadruplets,
                                                       QuadrupletsOccupancy quadrupletsOccupancy,
                                                       ObjectRangesConst ranges,
                                                       unsigned int innerTripletIndex,
                                                       unsigned int outerTripletIndex,
                                                       uint16_t lowerModule1,
                                                       uint16_t lowerModule2,
                                                       uint16_t lowerModule3,
                                                       float innerRadius,
                                                       int layer) {
    const auto& mdIndices = segments.mdIndices();
    const auto& segIdx = triplets.segmentIndices();
    const auto& lmIdx = triplets.lowerModuleIndices();
    const uint16_t lowerModule4 = lmIdx[outerTripletIndex][2];

    float outerRadius = triplets.radius()[outerTripletIndex];
    float regressionCenterX, regressionCenterY, regressionRadius, nonAnchorRegressionRadius, promptScore,
        displacedScore, fakeScore;

    float pt = (innerRadius + outerRadius) * k2Rinv1GeVf;

    bool success = runQuadrupletDefaultAlgo(acc,
                                            modules,
                                            mds,
                                            segments,
                                            triplets,
                                            mdOccupancy,
                                            tripletCountsByMD,
                                            lowerModule1,
                                            lowerModule2,
                                            lowerModule3,
                                            lowerModule4,
                                            innerTripletIndex,
                                            outerTripletIndex,
                                            regressionCenterX,
                                            regressionCenterY,
                                            regressionRadius,
                                            nonAnchorRegressionRadius,
                                            promptScore,
                                            displacedScore,
                                            fakeScore);
    if (success) {
      int totOccupancyQuadruplets = alpaka::atomicAdd(
          acc, &quadrupletsOccupancy.totOccupancyQuadruplets()[lowerModule1], 1u, alpaka::hierarchy::Blocks{});
      if (totOccupancyQuadruplets >= ranges.quadrupletModuleOccupancy()[lowerModule1]) {
#ifdef WARNINGS
        printf("Quadruplet excess alert! Module index = %d, Occupancy = %d\n", lowerModule1, totOccupancyQuadruplets);
#endif
      } else {
        int quadrupletModuleIndex =
            alpaka::atomicAdd(acc, &quadrupletsOccupancy.nQuadruplets()[lowerModule1], 1u, alpaka::hierarchy::Blocks{});
        unsigned int quadrupletIndex = ranges.quadrupletModuleIndices()[lowerModule1] + quadrupletModuleIndex;
        // eta and phi of the first inner-triplet MD at layer 3 or beyond: for T4s starting in layer 1 or 2 (endcap only,
        // isValidQuadRegion) the outer MD of the second or the first segment.
        const short md_adjustment = (layer == 1) ? 1 : 0;
        const short layer2_adjustment = (layer == 1 || layer == 2) ? 1 : 0;
        const unsigned int layer3MDIndex = mdIndices[segIdx[innerTripletIndex][md_adjustment]][layer2_adjustment];
        float phi = mds.anchorPhi()[layer3MDIndex];
        float eta = mds.anchorEta()[layer3MDIndex];

        addQuadrupletToMemory(modules,
                              mds,
                              segments,
                              triplets,
                              quadruplets,
                              innerTripletIndex,
                              outerTripletIndex,
                              lowerModule1,
                              lowerModule2,
                              lowerModule3,
                              lowerModule4,
                              innerRadius,
                              outerRadius,
                              pt,
                              eta,
                              phi,
                              quadrupletIndex,
                              promptScore,
                              displacedScore,
                              fakeScore,
                              regressionCenterX,
                              regressionCenterY,
                              regressionRadius,
                              nonAnchorRegressionRadius);
#ifdef CUT_VALUE_DEBUG
        {
          const uint16_t t4Lm[Params_T4::kLayers] = {lowerModule1, lowerModule2, lowerModule3, lowerModule4};
          const unsigned int t4Md[Params_T4::kLayers] = {mdIndices[segIdx[innerTripletIndex][0]][0],
                                                         mdIndices[segIdx[innerTripletIndex][1]][0],
                                                         mdIndices[segIdx[innerTripletIndex][1]][1],
                                                         mdIndices[segIdx[outerTripletIndex][1]][1]};
          const auto t4Feat = computeDnnFeatures<Params_T4::kLayers, 0, 1, 3, 1>(
              acc, modules, mds, mdOccupancy, tripletCountsByMD, t4Lm, t4Md);
          quadruplets.mdDirMeanW()[quadrupletIndex] = t4Feat.mdDirMeanW;
          quadruplets.mdDirMaxW()[quadrupletIndex] = t4Feat.mdDirMaxW;
          quadruplets.nT3OutMid()[quadrupletIndex] = t4Feat.nT3OutMid;
          quadruplets.nT3OutFirst()[quadrupletIndex] = t4Feat.nT3OutFirst;
          quadruplets.nMDFirstMod()[quadrupletIndex] = t4Feat.nMDFirstMod;
          quadruplets.dcaXY()[quadrupletIndex] = t4Feat.dcaXY;
        }
#endif
      }
    }
  }

  using T4PassMaskType = uint32_t;
  // Max length of outer T3 pass bits CountTripletLSConnections stores per inner triplet
  constexpr unsigned int kT4PassMaskBits = std::numeric_limits<T4PassMaskType>::digits;

  // The counting kernel runs the full T4 selection on the pairs of an inner triplet when its module or the middle module
  // holds at least kNTripletThreshold triplets; it only counts the other pairs, which are evaluated at creation.
  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool isDenseT4Pair(TripletsOccupancyConst tripletsOccupancy,
                                                    uint16_t lowerModule1,
                                                    uint16_t lowerModule2) {
    return tripletsOccupancy.nTriplets()[lowerModule1] >= kNTripletThreshold ||
           tripletsOccupancy.nTriplets()[lowerModule2] >= kNTripletThreshold;
  }

  // T4s of all eligible modules, flat over the inner triplets, so a dense module is not left to one block.
  // The outer triplets of dense pairs up to kT4PassMaskBits are preselected using t4PassMask; every kept pair gets the
  // full T4 selection.
  struct CreateQuadruplets {
    ALPAKA_FN_ACC void operator()(Acc2D const& acc,
                                  ModulesConst modules,
                                  MiniDoubletsConst mds,
                                  SegmentsConst segments,
                                  TripletsConst triplets,
                                  TripletsOccupancyConst tripletsOccupancy,
                                  TripletsBySegmentConst tripletsBySegment,
                                  TripletsRangesConst tripletsRangesBySegment,
                                  MiniDoubletsOccupancyConst mdOccupancy,
                                  TripletCountsConst tripletCountsByMD,
                                  Quadruplets quadruplets,
                                  QuadrupletsOccupancy quadrupletsOccupancy,
                                  ObjectRangesConst ranges,
                                  unsigned int const* __restrict__ t3ConnectedLSMax,
                                  T4PassMaskType const* __restrict__ t4PassMask,
                                  const unsigned int nTriplets,
                                  const float ptCut) const {
      const auto& segIdx = triplets.segmentIndices();
      const auto& lmIdx = triplets.lowerModuleIndices();

      for (unsigned int innerTripletIndex : cms::alpakatools::uniform_elements_y(acc, nTriplets)) {
        // A counted triplet lies in an eligible module (valid region, own T4 range) and passed the triplet filters.
        if (t3ConnectedLSMax[innerTripletIndex] == 0)
          continue;
        const uint16_t lowerModule1 = lmIdx[innerTripletIndex][0];
        const uint16_t lowerModule2 = lmIdx[innerTripletIndex][1];
        const bool densePair = isDenseT4Pair(tripletsOccupancy, lowerModule1, lowerModule2);

        const int layer = modules.layers()[lowerModule1];
        const auto innerT3LS2Index = segIdx[innerTripletIndex][1];
        const short innerCharge = triplets.charge()[innerTripletIndex];
        const uint16_t lowerModule3 = lmIdx[innerTripletIndex][2];
        const float innerRadius = triplets.radius()[innerTripletIndex];
        const unsigned int nOuterTripletsByLS = tripletsRangesBySegment.n()[innerT3LS2Index];
        const auto outerOffset = tripletsRangesBySegment.offset()[innerT3LS2Index];

        for (unsigned int outerIndex : cms::alpakatools::uniform_elements_x(acc, nOuterTripletsByLS)) {
          const unsigned int outerTripletIndex = tripletsBySegment.tripletIndex()[outerOffset + outerIndex];
          if (!passT4OuterTripletFilters(triplets, outerTripletIndex, innerCharge, innerRadius, ptCut))
            continue;
          if (densePair && outerIndex < kT4PassMaskBits && !((t4PassMask[innerTripletIndex] >> outerIndex) & 1u))
            continue;

          tryAddQuadruplet(acc,
                           modules,
                           mds,
                           segments,
                           triplets,
                           mdOccupancy,
                           tripletCountsByMD,
                           quadruplets,
                           quadrupletsOccupancy,
                           ranges,
                           innerTripletIndex,
                           outerTripletIndex,
                           lowerModule1,
                           lowerModule2,
                           lowerModule3,
                           innerRadius,
                           layer);
        }
      }
    }
  };

  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool isValidQuadRegion(ModulesConst modules, uint16_t lowerModule) {
    const short layer = modules.layers()[lowerModule];
    const short subdet = modules.subdets()[lowerModule];
    // Quadruplets starting outside these regions are not built.
    return (subdet == Barrel && layer > 2) || (subdet == Endcap);
  }

  struct CountTripletLSConnections {
    ALPAKA_FN_ACC void operator()(Acc2D const& acc,
                                  ModulesConst modules,
                                  MiniDoubletsConst mds,
                                  SegmentsConst segments,
                                  Triplets triplets,
                                  TripletsOccupancyConst tripletsOcc,
                                  TripletsBySegmentConst tripletsBySegment,
                                  TripletsRangesConst tripletsRangesBySegment,
                                  MiniDoubletsOccupancyConst mdOccupancy,
                                  TripletCountsConst tripletCountsByMD,
                                  unsigned int* __restrict__ t3ConnectedLSMax,
                                  unsigned int* __restrict__ moduleT4Max,
                                  T4PassMaskType* __restrict__ t4PassMask,
                                  const unsigned int nTriplets,
                                  const float ptCut) const {
      // Flat over the (densely stored) inner triplets, each one handled by the threads of one block, so the
      // atomicAdd below with hierarchy::Threads{} requires one block in x.
      ALPAKA_ASSERT_ACC((alpaka::getWorkDiv<alpaka::Grid, alpaka::Blocks>(acc)[1] == 1));
      const auto& segIdx = triplets.segmentIndices();
      const auto& lmIdx = triplets.lowerModuleIndices();
      const auto& partOfPT5 = triplets.partOfPT5();
      const auto& partOfPT3 = triplets.partOfPT3();
      const auto& partOfT5 = triplets.partOfT5();

      for (unsigned int innerTripletIndex : cms::alpakatools::uniform_elements_y(acc, nTriplets)) {
        const uint16_t lowerModule1 = lmIdx[innerTripletIndex][0];
        if (!isValidQuadRegion(modules, lowerModule1))
          continue;
        if (partOfPT5[innerTripletIndex])
          continue;  //don't create T4s for T3s accounted in pT5s
        if (partOfT5[innerTripletIndex])
          continue;  //don't create T4s for T3s accounted in T5s
        if (partOfPT3[innerTripletIndex])
          continue;  //don't create T4s for T3s accounted in pT3s
        const short innerCharge = triplets.charge()[innerTripletIndex];
        const float innerRadius = triplets.radius()[innerTripletIndex];

        const uint16_t lowerModule2 = lmIdx[innerTripletIndex][1];
        if (tripletsOcc.nTriplets()[lowerModule2] == 0)
          continue;
        const bool densePair = isDenseT4Pair(tripletsOcc, lowerModule1, lowerModule2);
        const unsigned int secondSegIdx = segIdx[innerTripletIndex][1];
        const unsigned int nOuterTripletsByLS = tripletsRangesBySegment.n()[secondSegIdx];
        if (nOuterTripletsByLS == 0)
          continue;

        const auto outerOffset = tripletsRangesBySegment.offset()[secondSegIdx];
        for (unsigned int outerIndex : cms::alpakatools::uniform_elements_x(acc, nOuterTripletsByLS)) {
          const unsigned int outerTripletIndex = tripletsBySegment.tripletIndex()[outerOffset + outerIndex];
          if (!passT4OuterTripletFilters(triplets, outerTripletIndex, innerCharge, innerRadius, ptCut))
            continue;

          if (!densePair) {
            alpaka::atomicAdd(acc, &t3ConnectedLSMax[innerTripletIndex], 1u, alpaka::hierarchy::Threads{});
            alpaka::atomicAdd(acc, &moduleT4Max[lowerModule1], 1u, alpaka::hierarchy::Blocks{});
          } else {
            const uint16_t lowerModule3 = lmIdx[outerTripletIndex][1];
            const uint16_t lowerModule4 = lmIdx[outerTripletIndex][2];

            float regressionCenterX, regressionCenterY, regressionRadius, nonAnchorRegressionRadius, promptScore,
                displacedScore, fakeScore;

            const bool ok = runQuadrupletDefaultAlgo(acc,
                                                     modules,
                                                     mds,
                                                     segments,
                                                     triplets,
                                                     mdOccupancy,
                                                     tripletCountsByMD,
                                                     lowerModule1,
                                                     lowerModule2,
                                                     lowerModule3,
                                                     lowerModule4,
                                                     innerTripletIndex,
                                                     outerTripletIndex,
                                                     regressionCenterX,
                                                     regressionCenterY,
                                                     regressionRadius,
                                                     nonAnchorRegressionRadius,
                                                     promptScore,
                                                     displacedScore,
                                                     fakeScore);
            if (ok) {
              alpaka::atomicAdd(acc, &t3ConnectedLSMax[innerTripletIndex], 1u, alpaka::hierarchy::Threads{});
              alpaka::atomicAdd(acc, &moduleT4Max[lowerModule1], 1u, alpaka::hierarchy::Blocks{});
              if (outerIndex < kT4PassMaskBits)
                alpaka::atomicOr(
                    acc, &t4PassMask[innerTripletIndex], T4PassMaskType(1) << outerIndex, alpaka::hierarchy::Threads{});
            }
          }
        }
      }
    }
  };

  struct CreateEligibleModulesListForQuadruplets {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  ModulesConst modules,
                                  TripletsOccupancyConst tripletsOcc,
                                  ObjectRanges ranges,
                                  unsigned int const* __restrict__ moduleT4Max) const {
      // Single-block kernel
      ALPAKA_ASSERT_ACC((alpaka::getWorkDiv<alpaka::Grid, alpaka::Blocks>(acc)[0] == 1));

      int& nEligibleT4Modulesx = alpaka::declareSharedVar<int, __COUNTER__>(acc);
      int& nTotalQuadrupletsx = alpaka::declareSharedVar<int, __COUNTER__>(acc);
      if (cms::alpakatools::once_per_block(acc)) {
        nTotalQuadrupletsx = 0;
        nEligibleT4Modulesx = 0;
      }
      alpaka::syncBlockThreads(acc);

      for (uint16_t lowerModule : cms::alpakatools::uniform_elements(acc, modules.nLowerModules())) {
        if (!isValidQuadRegion(modules, lowerModule))
          continue;

        unsigned int nInnerTriplets = tripletsOcc.nTriplets()[lowerModule];
        if (nInnerTriplets == 0)
          continue;

        // Sum of the counts of the triplets in this module, accumulated by the counting kernel
        const int dynamic_count = moduleT4Max[lowerModule];

        if (dynamic_count == 0)
          continue;

        int nEligibleT4Modules = alpaka::atomicAdd(acc, &nEligibleT4Modulesx, 1, alpaka::hierarchy::Threads{});
        int nTotQ = alpaka::atomicAdd(acc, &nTotalQuadrupletsx, dynamic_count, alpaka::hierarchy::Threads{});

        ranges.quadrupletModuleIndices()[lowerModule] = nTotQ;
        ranges.indicesOfEligibleT4Modules()[nEligibleT4Modules] = lowerModule;
        ranges.quadrupletModuleOccupancy()[lowerModule] = dynamic_count;
      }

      // Wait for all threads to finish before reporting final values
      alpaka::syncBlockThreads(acc);
      if (cms::alpakatools::once_per_block(acc)) {
        ranges.nEligibleT4Modules() = static_cast<uint16_t>(nEligibleT4Modulesx);
        ranges.nTotalQuads() = static_cast<unsigned int>(nTotalQuadrupletsx);
      }
    }
  };
}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst
#endif
