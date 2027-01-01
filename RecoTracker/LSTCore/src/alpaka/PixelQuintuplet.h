#ifndef RecoTracker_LSTCore_src_alpaka_PixelQuintuplet_h
#define RecoTracker_LSTCore_src_alpaka_PixelQuintuplet_h

#include "RecoTracker/LSTCore/interface/alpaka/Common.h"
#include "RecoTracker/LSTCore/interface/HitsSoA.h"
#include "RecoTracker/LSTCore/interface/ModulesSoA.h"
#include "RecoTracker/LSTCore/interface/ObjectRangesSoA.h"
#include "RecoTracker/LSTCore/interface/MiniDoubletsSoA.h"
#include "RecoTracker/LSTCore/interface/PixelTripletsSoA.h"
#include "RecoTracker/LSTCore/interface/PixelSegmentsSoA.h"
#include "RecoTracker/LSTCore/interface/QuintupletsSoA.h"
#include "RecoTracker/LSTCore/interface/SegmentsSoA.h"
#include "RecoTracker/LSTCore/interface/TripletsSoA.h"

#include "NeuralNetwork.h"
#include "Quintuplet.h"
#include "PixelTriplet.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::lst {
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void addPixelQuintupletToMemory(ModulesConst modules,
                                                                 SegmentsConst segments,
                                                                 QuintupletsConst quintuplets,
                                                                 PixelQuintuplets pixelQuintuplets,
                                                                 unsigned int pixelIndex,
                                                                 unsigned int t5Index,
                                                                 unsigned int pixelQuintupletIndex,
                                                                 float eta,
                                                                 float phi,
                                                                 float pixelRadius,
                                                                 float quintupletRadius,
                                                                 float centerX,
                                                                 float centerY,
#ifdef CUT_VALUE_DEBUG
                                                                 const float (&linkInputs)[Params_Link::kInputs],
                                                                 float linkLogit,
#endif
                                                                 float score) {
    pixelQuintuplets.pixelSegmentIndices()[pixelQuintupletIndex] = pixelIndex;
    pixelQuintuplets.quintupletIndices()[pixelQuintupletIndex] = t5Index;
    pixelQuintuplets.isDup()[pixelQuintupletIndex] = false;
    pixelQuintuplets.score()[pixelQuintupletIndex] = __F2H(score);
    pixelQuintuplets.eta()[pixelQuintupletIndex] = __F2H(eta);
    pixelQuintuplets.phi()[pixelQuintupletIndex] = __F2H(phi);

    pixelQuintuplets.pixelRadius()[pixelQuintupletIndex] = __F2H(pixelRadius);
    pixelQuintuplets.quintupletRadius()[pixelQuintupletIndex] = __F2H(quintupletRadius);
    pixelQuintuplets.centerX()[pixelQuintupletIndex] = __F2H(centerX);
    pixelQuintuplets.centerY()[pixelQuintupletIndex] = __F2H(centerY);

    // Copy pixel layers (always 2)
    pixelQuintuplets.logicalLayers()[pixelQuintupletIndex][0] = 0;
    pixelQuintuplets.logicalLayers()[pixelQuintupletIndex][1] = 0;
    // A pixel segment's two module indices are both the pixel module index, so
    // one column serves for both ends.
    pixelQuintuplets.lowerModuleIndices()[pixelQuintupletIndex][0] = segments.outerLowerModuleIndices()[pixelIndex];
    pixelQuintuplets.lowerModuleIndices()[pixelQuintupletIndex][1] = segments.outerLowerModuleIndices()[pixelIndex];

    // Copy T5 layers (respects nLayers for extended T5s); fill remaining slots with sentinels.
    unsigned int t5Layers = quintuplets.nLayers()[t5Index];
    auto& dstLayers = pixelQuintuplets.logicalLayers()[pixelQuintupletIndex];
    auto& dstModules = pixelQuintuplets.lowerModuleIndices()[pixelQuintupletIndex];
    auto const& srcLayers = quintuplets.logicalLayers()[t5Index];
    auto const& srcModules = quintuplets.lowerModuleIndices()[t5Index];
    for (unsigned int i = 0; i < Params_T5::kLayers; ++i) {
      const bool inT5 = (i < t5Layers);
      dstLayers[2 + i] = inT5 ? srcLayers[i] : uint8_t{0};
      dstModules[2 + i] = inT5 ? srcModules[i] : lst::kTCEmptyLowerModule;
    }

#ifdef CUT_VALUE_DEBUG
    for (int inputIdx = 0; inputIdx < Params_Link::kInputs; ++inputIdx)
      pixelQuintuplets.linkInputs()[pixelQuintupletIndex][inputIdx] = linkInputs[inputIdx];
    pixelQuintuplets.linkLogit()[pixelQuintupletIndex] = linkLogit;
#endif
  }

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool runPixelQuintupletDefaultAlgo(TAcc const& acc,
                                                                    ModulesConst modules,
                                                                    MiniDoubletsConst mds,
                                                                    SegmentsConst segments,
                                                                    HitsBaseConst hitsBase,
                                                                    const PixelSeedData& pixelData,
                                                                    TripletsConst triplets,
                                                                    QuintupletsConst quintuplets,
                                                                    unsigned int quintupletIndex,
                                                                    float& pixelRadius,
                                                                    float& quintupletRadius,
                                                                    float& centerX,
                                                                    float& centerY,
                                                                    float& logit,
#ifdef CUT_VALUE_DEBUG
                                                                    float (&linkInputs)[Params_Link::kInputs],
#endif
                                                                    const float ptCut) {
    const unsigned int t5InnerT3Index = quintuplets.tripletIndices()[quintupletIndex][0];

    // pre-gate on the T5's inner T3
    float dBetaInner, dBetaOuter;
    if (not runPixelTripletDefaultAlgo(
            acc, modules, mds, segments, pixelData, triplets, t5InnerT3Index, dBetaInner, dBetaOuter, ptCut))
      return false;

    const LinkTargetRecord target = loadLinkTargetT5(quintuplets, quintupletIndex);
    float inputs[dnn::pt3dnn::kInputFeatures];
    const LinkHelixPoint first = linkHelixAtHit(acc, hitsBase, pixelData, target.anchorHits[0]);
    computeLinkTargetInputs(acc, hitsBase, triplets, pixelData, target, first, dBetaInner, dBetaOuter, inputs);
    logit = lst::pt3dnn::runInference(acc, inputs);
    if (not lst::pt3dnn::passWP<dnn::pt3dnn::pT5WP>(acc, logit, pixelData.ptIn, pixelData.eta))
      return false;
#ifdef CUT_VALUE_DEBUG
    for (int inputIdx = 0; inputIdx < Params_Link::kInputs; ++inputIdx)
      linkInputs[inputIdx] = inputs[inputIdx];
#endif

    pixelRadius = pixelData.circleRadius;
    centerX = pixelData.circleCenterX;
    centerY = pixelData.circleCenterY;
    const float T5CenterX = quintuplets.regressionCenterX()[quintupletIndex];
    const float T5CenterY = quintuplets.regressionCenterY()[quintupletIndex];
    quintupletRadius = quintuplets.regressionRadius()[quintupletIndex];

    //trusting the T5 regression center to also be a good estimate..
    centerX = (centerX + T5CenterX) / 2;
    centerY = (centerY + T5CenterY) / 2;

    return true;
  }

  struct CreatePixelQuintupletsFromMap {
    ALPAKA_FN_ACC void operator()(Acc3D const& acc,
                                  ModulesConst modules,
                                  ModulesPixelConst modulesPixel,
                                  MiniDoubletsConst mds,
                                  SegmentsConst segments,
                                  PixelSeedsConst pixelSeeds,
                                  PixelSegmentsConst pixelSegments,
                                  TripletsConst triplets,
                                  QuintupletsConst quintuplets,
                                  QuintupletsOccupancyConst quintupletsOccupancy,
                                  PixelQuintuplets pixelQuintuplets,
                                  unsigned int* connectedPixelSize,
                                  unsigned int* connectedPixelIndex,
                                  unsigned int nPixelSegments,
                                  ObjectRangesConst ranges,
                                  HitsBaseConst hitsBase,
                                  const float ptCut) const {
      for (unsigned int i_pLS : cms::alpakatools::uniform_elements_z(acc, nPixelSegments)) {
        auto iLSModule_max = connectedPixelIndex[i_pLS] + connectedPixelSize[i_pLS];
        if (pixelSegments.isDup()[i_pLS])
          continue;
        const unsigned int pixelSegmentIndex = ranges.segmentModuleIndices()[modules.nLowerModules()] + i_pLS;
        // loaded once per pLS, not per (pLS, T5) pair
        const PixelSeedData pixelData =
            loadPixelSeedData(acc, pixelSeeds, pixelSegments, mds, segments, pixelSegmentIndex, i_pLS);
        for (unsigned int iLSModule :
             cms::alpakatools::uniform_elements_y(acc, connectedPixelIndex[i_pLS], iLSModule_max)) {
          //these are actual module indices
          uint16_t quintupletLowerModuleIndex = modulesPixel.connectedPixels()[iLSModule];
          if (quintupletLowerModuleIndex >= modules.nLowerModules())
            continue;
          if (modules.moduleType()[quintupletLowerModuleIndex] == TwoS)
            continue;
          unsigned int nOuterQuintuplets = quintupletsOccupancy.nQuintuplets()[quintupletLowerModuleIndex];

          if (nOuterQuintuplets == 0)
            continue;

          //fetch the quintuplet
          for (unsigned int outerQuintupletArrayIndex : cms::alpakatools::uniform_elements_x(acc, nOuterQuintuplets)) {
            unsigned int quintupletIndex =
                ranges.quintupletModuleIndices()[quintupletLowerModuleIndex] + outerQuintupletArrayIndex;

            if (quintuplets.isDup()[quintupletIndex])
              continue;

            float pixelRadius, quintupletRadius, centerX, centerY, logit;
#ifdef CUT_VALUE_DEBUG
            float linkInputs[Params_Link::kInputs];
#endif

            bool success = runPixelQuintupletDefaultAlgo(acc,
                                                         modules,
                                                         mds,
                                                         segments,
                                                         hitsBase,
                                                         pixelData,
                                                         triplets,
                                                         quintuplets,
                                                         quintupletIndex,
                                                         pixelRadius,
                                                         quintupletRadius,
                                                         centerX,
                                                         centerY,
                                                         logit,
#ifdef CUT_VALUE_DEBUG
                                                         linkInputs,
#endif
                                                         ptCut);
            if (success) {
              unsigned int totOccupancyPixelQuintuplets = alpaka::atomicAdd(
                  acc, &pixelQuintuplets.totOccupancyPixelQuintuplets(), 1u, alpaka::hierarchy::Blocks{});
              if (totOccupancyPixelQuintuplets >= n_max_pixel_quintuplets) {
#ifdef WARNINGS
                printf("Pixel Quintuplet excess alert!\n");
#endif
              } else {
                unsigned int pixelQuintupletIndex =
                    alpaka::atomicAdd(acc, &pixelQuintuplets.nPixelQuintuplets(), 1u, alpaka::hierarchy::Blocks{});
                float eta = __H2F(quintuplets.eta()[quintupletIndex]);
                float phi = __H2F(quintuplets.phi()[quintupletIndex]);
                // the duplicate removal keeps the lower score, i.e. the more likely link
                float score = -logit;

                addPixelQuintupletToMemory(modules,
                                           segments,
                                           quintuplets,
                                           pixelQuintuplets,
                                           pixelSegmentIndex,
                                           quintupletIndex,
                                           pixelQuintupletIndex,
                                           eta,
                                           phi,
                                           pixelRadius,
                                           quintupletRadius,
                                           centerX,
                                           centerY,
#ifdef CUT_VALUE_DEBUG
                                           linkInputs,
                                           logit,
#endif
                                           score);
              }  // tot occupancy
            }  // end success
          }  // end T5
        }  // end iLS
      }  // end i_pLS
    }
  };
}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst
#endif
