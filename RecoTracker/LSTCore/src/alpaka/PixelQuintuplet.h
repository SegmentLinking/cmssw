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
                                                                 float rzChiSquared,
                                                                 float rPhiChiSquared,
                                                                 float rPhiChiSquaredInwards,
                                                                 float score,
                                                                 float eta,
                                                                 float phi,
                                                                 float pixelRadius,
                                                                 float quintupletRadius,
                                                                 float centerX,
#ifdef CUT_VALUE_DEBUG
                                                                 const float (&linkInputs)[Params_Link::kInputs],
                                                                 float linkLogit,
#endif
                                                                 float centerY) {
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
    pixelQuintuplets.rzChiSquared()[pixelQuintupletIndex] = rzChiSquared;
    pixelQuintuplets.rPhiChiSquared()[pixelQuintupletIndex] = rPhiChiSquared;
    pixelQuintuplets.rPhiChiSquaredInwards()[pixelQuintupletIndex] = rPhiChiSquaredInwards;
    for (int k = 0; k < Params_Link::kInputs; ++k)
      pixelQuintuplets.linkInputs()[pixelQuintupletIndex][k] = linkInputs[k];
    pixelQuintuplets.linkLogit()[pixelQuintupletIndex] = linkLogit;
#endif
  }

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE float computePT5RPhiChiSquared(TAcc const& acc,
                                                                ModulesConst modules,
                                                                uint16_t* lowerModuleIndices,
                                                                float g,
                                                                float f,
                                                                float radius,
                                                                float* xs,
                                                                float* ys) {
    /*
    Compute circle parameters from 3 pixel hits, and then use them to compute the chi squared for the outer hits
    */

    float delta1[5], delta2[5], slopes[5];
    bool isFlat[5];
    float chiSquared = 0;

    computeSigmasForRegression(acc, modules, lowerModuleIndices, delta1, delta2, slopes, isFlat);
    chiSquared = computeChiSquared(acc, 5, xs, ys, delta1, delta2, slopes, isFlat, g, f, radius);

    return chiSquared;
  }

  ALPAKA_FN_ACC ALPAKA_FN_INLINE float computePT5RPhiChiSquaredInwards(
      float g, float f, float r, float* xPix, float* yPix) {
    /*
    Using the computed regression center and radius, compute the chi squared for the pixels
    */

    float chiSquared = 0;
    for (size_t i = 0; i < 2; i++) {
      float residual = (xPix[i] - g) * (xPix[i] - g) + (yPix[i] - f) * (yPix[i] - f) - r * r;
      chiSquared += residual * residual;
    }
    chiSquared *= 0.5f;
    return chiSquared;
  }

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE float computePT5RZChiSquared(TAcc const& acc,
                                                              ModulesConst modules,
                                                              const uint16_t* lowerModuleIndices,
                                                              const float* rtPix,
                                                              const float* xPix,
                                                              const float* yPix,
                                                              const float* zPix,
                                                              const float* rts,
                                                              const float* zs,
                                                              float pixelSegmentPt,
                                                              float pixelSegmentPx,
                                                              float pixelSegmentPy,
                                                              float pixelSegmentPz,
                                                              int pixelSegmentCharge) {
    float residual = 0;
    float error2 = 0;
    float RMSE = 0;

    // the pixel positions are in unit of cm, and need to be divided by 100 to be in consistent with unit mm.
    float Px = pixelSegmentPx, Py = pixelSegmentPy, Pz = pixelSegmentPz;
    int charge = pixelSegmentCharge;
    float x1 = xPix[1] / 100;
    float y1 = yPix[1] / 100;
    float z1 = zPix[1] / 100;
    float r1 = rtPix[1] / 100;

    float a = -100 / kR1GeVf * charge;

    for (size_t i = 0; i < Params_T5::kBaseLayers; i++) {
      float zsi = zs[i] / 100;
      float rtsi = rts[i] / 100;
      uint16_t lowerModuleIndex = lowerModuleIndices[i];
      const int moduleType = modules.moduleType()[lowerModuleIndex];
      const int moduleSide = modules.sides()[lowerModuleIndex];
      const int moduleSubdet = modules.subdets()[lowerModuleIndex];

      // calculation is detailed documented here https://indico.cern.ch/event/1185895/contributions/4982756/attachments/2526561/4345805/helix%20pT3%20summarize.pdf
      float diffr, diffz;
      float p = alpaka::math::sqrt(acc, Px * Px + Py * Py + Pz * Pz);

      float rou = a / p;
      if (moduleSubdet == Endcap) {
        float s = (zsi - z1) * p / Pz;
        float x = x1 + Px / a * alpaka::math::sin(acc, rou * s) - Py / a * (1 - alpaka::math::cos(acc, rou * s));
        float y = y1 + Py / a * alpaka::math::sin(acc, rou * s) + Px / a * (1 - alpaka::math::cos(acc, rou * s));
        diffr = alpaka::math::abs(acc, rtsi - alpaka::math::sqrt(acc, x * x + y * y)) * 100;
        residual = diffr;
      }

      if (moduleSubdet == Barrel) {
        float paraA = r1 * r1 + 2 * (Px * Px + Py * Py) / (a * a) + 2 * (y1 * Px - x1 * Py) / a - rtsi * rtsi;
        float paraB = 2 * (x1 * Px + y1 * Py) / a;
        float paraC = 2 * (y1 * Px - x1 * Py) / a + 2 * (Px * Px + Py * Py) / (a * a);
        float A = paraB * paraB + paraC * paraC;
        float B = 2 * paraA * paraB;
        float C = paraA * paraA - paraC * paraC;
        float sol1 = (-B + alpaka::math::sqrt(acc, B * B - 4 * A * C)) / (2 * A);
        float sol2 = (-B - alpaka::math::sqrt(acc, B * B - 4 * A * C)) / (2 * A);
        float solz1 = alpaka::math::asin(acc, sol1) / rou * Pz / p + z1;
        float solz2 = alpaka::math::asin(acc, sol2) / rou * Pz / p + z1;
        float diffz1 = alpaka::math::abs(acc, solz1 - zsi) * 100;
        float diffz2 = alpaka::math::abs(acc, solz2 - zsi) * 100;
        diffz = alpaka::math::min(acc, diffz1, diffz2);
        residual = diffz;
      }

      //PS Modules
      if (moduleType == 0) {
        error2 = kPixelPSZpitch * kPixelPSZpitch;
      } else  //2S modules
      {
        error2 = kStrip2SZpitch * kStrip2SZpitch;
      }

      //special dispensation to tilted PS modules!
      if (moduleType == 0 and moduleSubdet == Barrel and moduleSide != Center) {
        float drdz = modules.drdzs()[lowerModuleIndex];
        error2 /= (1.f + drdz * drdz);
      }
      RMSE += (residual * residual) / error2;
    }

    RMSE = alpaka::math::sqrt(acc, 0.2f * RMSE);  // Divided by the degree of freedom 5.
    return RMSE;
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
                                                                    float& rzChiSquared,
                                                                    float& rPhiChiSquared,
                                                                    float& rPhiChiSquaredInwards,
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
    const LinkHelixPoint first = linkHelixAtHit(acc, hitsBase, pixelData, target.anchorHits[0]);
    logit = runLinkNetwork(acc, hitsBase, triplets, pixelData, target, first, dBetaInner, dBetaOuter);
    if (not lst::pt3dnn::passWP<dnn::pt3dnn::pT5WP>(acc, logit, pixelData.ptIn, pixelData.eta))
      return false;

    pixelRadius = pixelData.circleRadius;
    centerX = pixelData.circleCenterX;
    centerY = pixelData.circleCenterY;
    const float T5CenterX = quintuplets.regressionCenterX()[quintupletIndex];
    const float T5CenterY = quintuplets.regressionCenterY()[quintupletIndex];
    quintupletRadius = quintuplets.regressionRadius()[quintupletIndex];

    rPhiChiSquared = 0.f;
    rzChiSquared = 0.f;
    rPhiChiSquaredInwards = 0.f;
#ifdef CUT_VALUE_DEBUG
    computeLinkTargetInputs(acc, hitsBase, triplets, pixelData, target, first, dBetaInner, dBetaOuter, linkInputs);
    unsigned int t5OuterT3Index = quintuplets.tripletIndices()[quintupletIndex][1];
    unsigned int firstSegmentIndex = triplets.segmentIndices()[t5InnerT3Index][0];
    unsigned int secondSegmentIndex = triplets.segmentIndices()[t5InnerT3Index][1];
    unsigned int thirdSegmentIndex = triplets.segmentIndices()[t5OuterT3Index][0];
    unsigned int fourthSegmentIndex = triplets.segmentIndices()[t5OuterT3Index][1];
    unsigned int firstMDIndex = segments.mdIndices()[firstSegmentIndex][0];
    unsigned int secondMDIndex = segments.mdIndices()[secondSegmentIndex][0];
    unsigned int thirdMDIndex = segments.mdIndices()[secondSegmentIndex][1];
    unsigned int fourthMDIndex = segments.mdIndices()[thirdSegmentIndex][1];
    unsigned int fifthMDIndex = segments.mdIndices()[fourthSegmentIndex][1];

    uint16_t lowerModuleIndex1 = quintuplets.lowerModuleIndices()[quintupletIndex][0];
    uint16_t lowerModuleIndex2 = quintuplets.lowerModuleIndices()[quintupletIndex][1];
    uint16_t lowerModuleIndex3 = quintuplets.lowerModuleIndices()[quintupletIndex][2];
    uint16_t lowerModuleIndex4 = quintuplets.lowerModuleIndices()[quintupletIndex][3];
    uint16_t lowerModuleIndex5 = quintuplets.lowerModuleIndices()[quintupletIndex][4];

    uint16_t lowerModuleIndices[Params_T5::kBaseLayers] = {
        lowerModuleIndex1, lowerModuleIndex2, lowerModuleIndex3, lowerModuleIndex4, lowerModuleIndex5};

    float rtPix[Params_pLS::kLayers] = {pixelData.rt_InLo, pixelData.rt_InUp};
    float xPix[Params_pLS::kLayers] = {pixelData.x_InLo, pixelData.x_InUp};
    float yPix[Params_pLS::kLayers] = {pixelData.y_InLo, pixelData.y_InUp};
    float zPix[Params_pLS::kLayers] = {pixelData.z_InLo, pixelData.z_InUp};
    float zs[Params_T5::kBaseLayers] = {mds.anchorZ()[firstMDIndex],
                                        mds.anchorZ()[secondMDIndex],
                                        mds.anchorZ()[thirdMDIndex],
                                        mds.anchorZ()[fourthMDIndex],
                                        mds.anchorZ()[fifthMDIndex]};
    float rts[Params_T5::kBaseLayers] = {mds.anchorRt()[firstMDIndex],
                                         mds.anchorRt()[secondMDIndex],
                                         mds.anchorRt()[thirdMDIndex],
                                         mds.anchorRt()[fourthMDIndex],
                                         mds.anchorRt()[fifthMDIndex]};

    rzChiSquared = computePT5RZChiSquared(acc,
                                          modules,
                                          lowerModuleIndices,
                                          rtPix,
                                          xPix,
                                          yPix,
                                          zPix,
                                          rts,
                                          zs,
                                          pixelData.ptIn,
                                          pixelData.px,
                                          pixelData.py,
                                          pixelData.pz,
                                          pixelData.charge);

    //outer T5
    float xs[Params_T5::kBaseLayers] = {mds.anchorX()[firstMDIndex],
                                        mds.anchorX()[secondMDIndex],
                                        mds.anchorX()[thirdMDIndex],
                                        mds.anchorX()[fourthMDIndex],
                                        mds.anchorX()[fifthMDIndex]};
    float ys[Params_T5::kBaseLayers] = {mds.anchorY()[firstMDIndex],
                                        mds.anchorY()[secondMDIndex],
                                        mds.anchorY()[thirdMDIndex],
                                        mds.anchorY()[fourthMDIndex],
                                        mds.anchorY()[fifthMDIndex]};

    rPhiChiSquared = computePT5RPhiChiSquared(acc, modules, lowerModuleIndices, centerX, centerY, pixelRadius, xs, ys);

    rPhiChiSquaredInwards = computePT5RPhiChiSquaredInwards(T5CenterX, T5CenterY, quintupletRadius, xPix, yPix);
#endif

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

            float rzChiSquared, rPhiChiSquared, rPhiChiSquaredInwards, pixelRadius, quintupletRadius, centerX, centerY,
                logit;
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
                                                         rzChiSquared,
                                                         rPhiChiSquared,
                                                         rPhiChiSquaredInwards,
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
                                           rzChiSquared,
                                           rPhiChiSquared,
                                           rPhiChiSquaredInwards,
                                           score,
                                           eta,
                                           phi,
                                           pixelRadius,
                                           quintupletRadius,
                                           centerX,
#ifdef CUT_VALUE_DEBUG
                                           linkInputs,
                                           logit,
#endif
                                           centerY);
              }  // tot occupancy
            }  // end success
          }  // end T5
        }  // end iLS
      }  // end i_pLS
    }
  };
}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst
#endif
