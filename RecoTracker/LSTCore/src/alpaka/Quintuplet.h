#ifndef RecoTracker_LSTCore_src_alpaka_Quintuplet_h
#define RecoTracker_LSTCore_src_alpaka_Quintuplet_h

#include "HeterogeneousCore/AlpakaInterface/interface/prefixScan.h"
#include "HeterogeneousCore/AlpakaInterface/interface/warpsize.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "FWCore/Utilities/interface/isFinite.h"
#include "FWCore/Utilities/interface/CMSUnrollLoop.h"

#include "RecoTracker/LSTCore/interface/ObjectRangesSoA.h"
#include "RecoTracker/LSTCore/interface/MiniDoubletsSoA.h"
#include "RecoTracker/LSTCore/interface/SegmentsSoA.h"
#include "RecoTracker/LSTCore/interface/TripletsSoA.h"
#include "RecoTracker/LSTCore/interface/QuintupletsSoA.h"
#include "RecoTracker/LSTCore/interface/alpaka/Common.h"
#include "RecoTracker/LSTCore/interface/ModulesSoA.h"
#include "RecoTracker/LSTCore/interface/Circle.h"

#include "MiniDoublet.h"
#include "NeuralNetwork.h"
#include "TrackGeometry.h"
#include "TripletAccessors.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::lst {
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void addQuintupletToMemory(ModulesConst modules,
                                                            MiniDoubletsConst mds,
                                                            SegmentsConst segments,
                                                            TripletsConst triplets,
                                                            Quintuplets quintuplets,
                                                            QuintupletsByMD quintupletsByMD0,
                                                            QuintupletsByMD quintupletsByMD1,
                                                            unsigned int innerTripletIndex,
                                                            unsigned int outerTripletIndex,
                                                            uint16_t lowerModule1,
                                                            uint16_t lowerModule2,
                                                            uint16_t lowerModule3,
                                                            uint16_t lowerModule4,
                                                            uint16_t lowerModule5,
                                                            float innerRadius,
                                                            float bridgeRadius,
                                                            float regressionCenterX,
                                                            float regressionCenterY,
                                                            float regressionRadius,
                                                            float eta,
                                                            float phi,
                                                            unsigned int quintupletIndex,
                                                            unsigned int quintupletByMD0Index,
                                                            unsigned int quintupletByMD1Index,
                                                            const float (&t5Embed)[Params_T5::kEmbed],
                                                            float dnnScore) {
    quintuplets.tripletIndices()[quintupletIndex][0] = innerTripletIndex;
    quintuplets.tripletIndices()[quintupletIndex][1] = outerTripletIndex;

    quintuplets.lowerModuleIndices()[quintupletIndex][0] = lowerModule1;
    quintuplets.lowerModuleIndices()[quintupletIndex][1] = lowerModule2;
    quintuplets.lowerModuleIndices()[quintupletIndex][2] = lowerModule3;
    quintuplets.lowerModuleIndices()[quintupletIndex][3] = lowerModule4;
    quintuplets.lowerModuleIndices()[quintupletIndex][4] = lowerModule5;
    quintuplets.innerRadius()[quintupletIndex] = __F2H(innerRadius);
    quintuplets.eta()[quintupletIndex] = __F2H(eta);
    quintuplets.phi()[quintupletIndex] = __F2H(phi);
    quintuplets.isDup()[quintupletIndex] = 0;
    quintuplets.nLayers()[quintupletIndex] = Params_T5::kBaseLayers;
    quintuplets.regressionRadius()[quintupletIndex] = regressionRadius;
    quintuplets.regressionCenterX()[quintupletIndex] = regressionCenterX;
    quintuplets.regressionCenterY()[quintupletIndex] = regressionCenterY;
    quintuplets.logicalLayers()[quintupletIndex][0] =
        getLogicalLayer(modules, triplets.lowerModuleIndices()[innerTripletIndex][0]);
    quintuplets.logicalLayers()[quintupletIndex][1] =
        getLogicalLayer(modules, triplets.lowerModuleIndices()[innerTripletIndex][1]);
    quintuplets.logicalLayers()[quintupletIndex][2] =
        getLogicalLayer(modules, triplets.lowerModuleIndices()[innerTripletIndex][2]);
    quintuplets.logicalLayers()[quintupletIndex][3] =
        getLogicalLayer(modules, triplets.lowerModuleIndices()[outerTripletIndex][1]);
    quintuplets.logicalLayers()[quintupletIndex][4] =
        getLogicalLayer(modules, triplets.lowerModuleIndices()[outerTripletIndex][2]);

    unsigned int innerT3Hits[Params_T3::kHits], outerT3Hits[Params_T3::kHits];
    getTripletHitIndices(mds, segments, triplets, innerTripletIndex, innerT3Hits);
    getTripletHitIndices(mds, segments, triplets, outerTripletIndex, outerT3Hits);

    quintuplets.hitIndices()[quintupletIndex][0] = innerT3Hits[0];
    quintuplets.hitIndices()[quintupletIndex][1] = innerT3Hits[1];
    quintuplets.hitIndices()[quintupletIndex][2] = innerT3Hits[2];
    quintuplets.hitIndices()[quintupletIndex][3] = innerT3Hits[3];
    quintuplets.hitIndices()[quintupletIndex][4] = innerT3Hits[4];
    quintuplets.hitIndices()[quintupletIndex][5] = innerT3Hits[5];
    quintuplets.hitIndices()[quintupletIndex][6] = outerT3Hits[2];
    quintuplets.hitIndices()[quintupletIndex][7] = outerT3Hits[3];
    quintuplets.hitIndices()[quintupletIndex][8] = outerT3Hits[4];
    quintuplets.hitIndices()[quintupletIndex][9] = outerT3Hits[5];
#ifdef CUT_VALUE_DEBUG
    quintuplets.bridgeRadius()[quintupletIndex] = bridgeRadius;
#endif
    quintuplets.dnnScore()[quintupletIndex] = dnnScore;

    CMS_UNROLL_LOOP
    for (unsigned int i = 0; i < Params_T5::kEmbed; ++i) {
      quintuplets.t5Embed()[quintupletIndex][i] = t5Embed[i];
    }

    // Initialize extended layer slots with sentinel values
    for (int i = Params_T5::kBaseLayers; i < Params_T5::kLayers; ++i) {
      quintuplets.logicalLayers()[quintupletIndex][i] = 0;
      quintuplets.lowerModuleIndices()[quintupletIndex][i] = lst::kTCEmptyLowerModule;
      quintuplets.hitIndices()[quintupletIndex][2 * i] = lst::kTCEmptyHitIdx;
      quintuplets.hitIndices()[quintupletIndex][2 * i + 1] = lst::kTCEmptyHitIdx;
    }

    auto const& lsIdx = triplets.segmentIndices();
    auto const& mdIdx = segments.mdIndices();
    const uint32_t md1Bar = mdIdx[lsIdx[innerTripletIndex][1]][0] & kT5ByMDBarCodeMask;
    const uint32_t md2Bar = mdIdx[lsIdx[innerTripletIndex][1]][1] & kT5ByMDBarCodeMask;
    const uint32_t md3Bar = mdIdx[lsIdx[outerTripletIndex][1]][0] & kT5ByMDBarCodeMask;
    const uint32_t md4Bar = mdIdx[lsIdx[outerTripletIndex][1]][1] & kT5ByMDBarCodeMask;
    const uint32_t md1234Bar =
        md1Bar | (md2Bar << kT5ByMDBarOffset) | (md3Bar << (kT5ByMDBarOffset * 2)) | (md4Bar << (kT5ByMDBarOffset * 3));
    if (quintupletByMD0Index != kInvalidU32Idx) {
      quintupletsByMD0.quintupletIndex()[quintupletByMD0Index] = quintupletIndex;
      quintupletsByMD0.mdBarCode()[quintupletByMD0Index] = md1234Bar;
    }
    if (quintupletByMD1Index != kInvalidU32Idx) {
      quintupletsByMD1.quintupletIndex()[quintupletByMD1Index] = quintupletIndex;
      //save the starting logical layer index instead of md1Bar
      quintupletsByMD1.mdBarCode()[quintupletByMD1Index] =
          (quintuplets.logicalLayers()[quintupletIndex][0] & kT5ByMDBarCodeMask) | (md1234Bar & ~kT5ByMDBarCodeMask);
    }
  }

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void computeSigmasForRegression(TAcc const& acc,
                                                                 ModulesConst modules,
                                                                 const uint16_t* lowerModuleIndices,
                                                                 float* delta1,
                                                                 float* delta2,
                                                                 float* slopes,
                                                                 bool* isFlat,
                                                                 unsigned int nPoints = 5,
                                                                 bool anchorHits = true) {
    /*
    Bool anchorHits required to deal with a weird edge case wherein 
    the hits ultimately used in the regression are anchor hits, but the
    lower modules need not all be Pixel Modules (in case of PS). Similarly,
    when we compute the chi squared for the non-anchor hits, the "partner module"
    need not always be a PS strip module, but all non-anchor hits sit on strip 
    modules.
    */

    ModuleType moduleType;
    short moduleSubdet, moduleSide;
    float inv1 = kWidthPS / kWidth2S;
    float inv2 = kPixelPSZpitch / kWidth2S;
    float inv3 = kStripPSZpitch / kWidth2S;
    for (size_t i = 0; i < nPoints; i++) {
      moduleType = modules.moduleType()[lowerModuleIndices[i]];
      moduleSubdet = modules.subdets()[lowerModuleIndices[i]];
      moduleSide = modules.sides()[lowerModuleIndices[i]];
      const float& drdz = modules.drdzs()[lowerModuleIndices[i]];
      slopes[i] = modules.dxdys()[lowerModuleIndices[i]];
      //category 1 - barrel PS flat
      if (moduleSubdet == Barrel and moduleType == PS and moduleSide == Center) {
        delta1[i] = inv1;
        delta2[i] = inv1;
        slopes[i] = -999.f;
        isFlat[i] = true;
      }
      //category 2 - barrel 2S
      else if (moduleSubdet == Barrel and moduleType == TwoS) {
        delta1[i] = 1.f;
        delta2[i] = 1.f;
        slopes[i] = -999.f;
        isFlat[i] = true;
      }
      //category 3 - barrel PS tilted
      else if (moduleSubdet == Barrel and moduleType == PS and moduleSide != Center) {
        delta1[i] = inv1;
        isFlat[i] = false;

        if (anchorHits) {
          delta2[i] = (inv2 * drdz / alpaka::math::sqrt(acc, 1 + drdz * drdz));
        } else {
          delta2[i] = (inv3 * drdz / alpaka::math::sqrt(acc, 1 + drdz * drdz));
        }
      }
      //category 4 - endcap PS
      else if (moduleSubdet == Endcap and moduleType == PS) {
        delta1[i] = inv1;
        isFlat[i] = false;

        /*
        despite the type of the module layer of the lower module index,
        all anchor hits are on the pixel side and all non-anchor hits are
        on the strip side!
        */
        if (anchorHits) {
          delta2[i] = inv2;
        } else {
          delta2[i] = inv3;
        }
      }
      //category 5 - endcap 2S
      else if (moduleSubdet == Endcap and moduleType == TwoS) {
        delta1[i] = 1.f;
        delta2[i] = 500.f * inv1;
        isFlat[i] = false;
      } else {
#ifdef WARNINGS
        printf("ERROR!!!!! I SHOULDN'T BE HERE!!!! subdet = %d, type = %d, side = %d\n",
               moduleSubdet,
               moduleType,
               moduleSide);
#endif
      }
    }
  }

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE float computeRadiusUsingRegression(TAcc const& acc,
                                                                    unsigned int nPoints,
                                                                    float* xs,
                                                                    float* ys,
                                                                    float* delta1,
                                                                    float* delta2,
                                                                    float* slopes,
                                                                    bool* isFlat,
                                                                    float& g,
                                                                    float& f) {
    float radius = 0.f;

    // Some extra variables
    // the two variables will be called x1 and x2, and y (which is x^2 + y^2)

    float sigmaX1Squared = 0.f;
    float sigmaX2Squared = 0.f;
    float sigmaX1X2 = 0.f;
    float sigmaX1y = 0.f;
    float sigmaX2y = 0.f;
    float sigmaY = 0.f;
    float sigmaX1 = 0.f;
    float sigmaX2 = 0.f;
    float sigmaOne = 0.f;

    float xPrime, yPrime, absArctanSlope, angleM;
    for (size_t i = 0; i < nPoints; i++) {
      // Computing sigmas is a very tricky affair
      // if the module is tilted or endcap, we need to use the slopes properly!

      absArctanSlope =
          (edm::isFinite(slopes[i]) ? alpaka::math::abs(acc, alpaka::math::atan(acc, slopes[i])) : kPi / 2.f);

      if (xs[i] > 0 and ys[i] > 0) {
        angleM = kPi / 2.f - absArctanSlope;
      } else if (xs[i] < 0 and ys[i] > 0) {
        angleM = absArctanSlope + kPi / 2.f;
      } else if (xs[i] < 0 and ys[i] < 0) {
        angleM = -(absArctanSlope + kPi / 2.f);
      } else if (xs[i] > 0 and ys[i] < 0) {
        angleM = -(kPi / 2.f - absArctanSlope);
      } else {
        angleM = 0;
      }

      if (not isFlat[i]) {
        xPrime = xs[i] * alpaka::math::cos(acc, angleM) + ys[i] * alpaka::math::sin(acc, angleM);
        yPrime = ys[i] * alpaka::math::cos(acc, angleM) - xs[i] * alpaka::math::sin(acc, angleM);
      } else {
        xPrime = xs[i];
        yPrime = ys[i];
      }
      const float sigma2 =
          4 * ((xPrime * delta1[i]) * (xPrime * delta1[i]) + (yPrime * delta2[i]) * (yPrime * delta2[i]));

      sigmaX1Squared += (xs[i] * xs[i]) / sigma2;
      sigmaX2Squared += (ys[i] * ys[i]) / sigma2;
      sigmaX1X2 += (xs[i] * ys[i]) / sigma2;
      sigmaX1y += (xs[i] * (xs[i] * xs[i] + ys[i] * ys[i])) / sigma2;
      sigmaX2y += (ys[i] * (xs[i] * xs[i] + ys[i] * ys[i])) / sigma2;
      sigmaY += (xs[i] * xs[i] + ys[i] * ys[i]) / sigma2;
      sigmaX1 += xs[i] / sigma2;
      sigmaX2 += ys[i] / sigma2;
      sigmaOne += 1.0f / sigma2;
    }
    float denominator = (sigmaX1X2 - sigmaX1 * sigmaX2) * (sigmaX1X2 - sigmaX1 * sigmaX2) -
                        (sigmaX1Squared - sigmaX1 * sigmaX1) * (sigmaX2Squared - sigmaX2 * sigmaX2);

    float twoG = ((sigmaX2y - sigmaX2 * sigmaY) * (sigmaX1X2 - sigmaX1 * sigmaX2) -
                  (sigmaX1y - sigmaX1 * sigmaY) * (sigmaX2Squared - sigmaX2 * sigmaX2)) /
                 denominator;
    float twoF = ((sigmaX1y - sigmaX1 * sigmaY) * (sigmaX1X2 - sigmaX1 * sigmaX2) -
                  (sigmaX2y - sigmaX2 * sigmaY) * (sigmaX1Squared - sigmaX1 * sigmaX1)) /
                 denominator;

    float c = -(sigmaY - twoG * sigmaX1 - twoF * sigmaX2) / sigmaOne;
    g = 0.5f * twoG;
    f = 0.5f * twoF;
    if (g * g + f * f - c < 0) {
#ifdef WARNINGS
      printf("FATAL! r^2 < 0!\n");
#endif
      return -1;
    }

    radius = alpaka::math::sqrt(acc, g * g + f * f - c);
    return radius;
  }

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE float computeChiSquared(TAcc const& acc,
                                                         unsigned int nPoints,
                                                         float* xs,
                                                         float* ys,
                                                         float* delta1,
                                                         float* delta2,
                                                         float* slopes,
                                                         bool* isFlat,
                                                         float g,
                                                         float f,
                                                         float radius) {
    // given values of (g, f, radius) and a set of points (and its uncertainties)
    // compute chi squared
    float c = g * g + f * f - radius * radius;
    float chiSquared = 0.f;
    float absArctanSlope, angleM, xPrime, yPrime, sigma2;
    for (size_t i = 0; i < nPoints; i++) {
      absArctanSlope =
          (edm::isFinite(slopes[i]) ? alpaka::math::abs(acc, alpaka::math::atan(acc, slopes[i])) : kPi / 2.f);
      if (xs[i] > 0 and ys[i] > 0) {
        angleM = kPi / 2.f - absArctanSlope;
      } else if (xs[i] < 0 and ys[i] > 0) {
        angleM = absArctanSlope + kPi / 2.f;
      } else if (xs[i] < 0 and ys[i] < 0) {
        angleM = -(absArctanSlope + kPi / 2.f);
      } else if (xs[i] > 0 and ys[i] < 0) {
        angleM = -(kPi / 2.f - absArctanSlope);
      } else {
        angleM = 0;
      }

      if (not isFlat[i]) {
        xPrime = xs[i] * alpaka::math::cos(acc, angleM) + ys[i] * alpaka::math::sin(acc, angleM);
        yPrime = ys[i] * alpaka::math::cos(acc, angleM) - xs[i] * alpaka::math::sin(acc, angleM);
      } else {
        xPrime = xs[i];
        yPrime = ys[i];
      }
      sigma2 = 4 * ((xPrime * delta1[i]) * (xPrime * delta1[i]) + (yPrime * delta2[i]) * (yPrime * delta2[i]));
      chiSquared += (xs[i] * xs[i] + ys[i] * ys[i] - 2 * g * xs[i] - 2 * f * ys[i] + c) *
                    (xs[i] * xs[i] + ys[i] * ys[i] - 2 * g * xs[i] - 2 * f * ys[i] + c) / sigma2;
    }
    return chiSquared;
  }

  // A T5 has to pass the r-z and the curvature test twice, with its first four anchors (here) and with all five. The first
  // four depend only on the inner T3 and the outer T3's first segment (outer LS1, thirdSegmentIndex), so the T5 builders
  // apply this cut once per (inner T3, outer LS1).
  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool passInnerT3OuterLS1Cuts(TAcc const& acc,
                                                              ModulesConst modules,
                                                              MiniDoubletsConst mds,
                                                              SegmentsConst segments,
                                                              TripletsConst triplets,
                                                              unsigned int innerTripletIndex,
                                                              unsigned int thirdSegmentIndex) {
    constexpr int kAnchors = 4;
    const auto& innerModules = triplets.lowerModuleIndices()[innerTripletIndex];
    const auto& innerSegments = triplets.segmentIndices()[innerTripletIndex];
    const uint16_t anchorLm[kAnchors] = {
        innerModules[0], innerModules[1], innerModules[2], segments.outerLowerModuleIndices()[thirdSegmentIndex]};
    const unsigned int anchorMd[kAnchors] = {segments.mdIndices()[innerSegments[0]][0],
                                             segments.mdIndices()[innerSegments[1]][0],
                                             segments.mdIndices()[innerSegments[1]][1],
                                             segments.mdIndices()[thirdSegmentIndex][1]};
    const auto path = anchorPath(acc, mds, anchorMd);
    return passHelixCuts(acc, modules, path, anchorLm, rzLineChi2(modules, path, anchorLm));
  }

  // Radius of the circle through the anchor hits of MDs 2, 3, 4 (inner triplet and the outer triplet's first segment).
  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE float computeT5BridgeRadius(TAcc const& acc,
                                                             MiniDoubletsConst mds,
                                                             SegmentsConst segments,
                                                             TripletsConst triplets,
                                                             unsigned int innerTripletIndex,
                                                             unsigned int thirdSegmentIndex) {
    const unsigned int secondSegmentIndex = triplets.segmentIndices()[innerTripletIndex][1];
    const unsigned int secondMDIndex = segments.mdIndices()[secondSegmentIndex][0];
    const unsigned int thirdMDIndex = segments.mdIndices()[secondSegmentIndex][1];
    const unsigned int fourthMDIndex = segments.mdIndices()[thirdSegmentIndex][1];
    return std::get<0>(computeRadiusFromThreeAnchorHits(acc,
                                                        mds.anchorX()[secondMDIndex],
                                                        mds.anchorY()[secondMDIndex],
                                                        mds.anchorX()[thirdMDIndex],
                                                        mds.anchorY()[thirdMDIndex],
                                                        mds.anchorX()[fourthMDIndex],
                                                        mds.anchorY()[fourthMDIndex]));
  }

  // T5/T4 DNN inputs over the N MDs: MD-direction log-likelihood (mean, max; module frame, circle through anchors
  // iA,iB,iC), local density (T3s leaving MD iMid and MD 0, MDs in the first module) and dcaXY of that circle.
  // Not inlined on ROCm: inlining it into the counting kernels crashes the gfx90a register allocator (ROCm 7.2).
#if defined(ALPAKA_ACC_GPU_HIP_ENABLED)
#define LST_DNN_FEATURES_INLINE [[gnu::noinline]]
#else
#define LST_DNN_FEATURES_INLINE ALPAKA_FN_INLINE
#endif
  template <int N, int iA, int iB, int iC, int iMid, alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC LST_DNN_FEATURES_INLINE
      dnn::t5dnn::ExtraFeatures computeDnnFeatures(TAcc const& acc,
                                                   ModulesConst modules,
                                                   MiniDoubletsConst mds,
                                                   MiniDoubletsOccupancyConst mdOccupancy,
                                                   TripletCountsConst tripletCountsByMD,
                                                   const uint16_t (&lm)[N],
                                                   const unsigned int (&md)[N]) {
    float ax[N], ay[N], az[N];
    for (int i = 0; i < N; ++i) {
      ax[i] = mds.anchorX()[md[i]];
      ay[i] = mds.anchorY()[md[i]];
      az[i] = mds.anchorZ()[md[i]];
    }
    const auto circle = computeRadiusFromThreeAnchorHits(acc, ax[iA], ay[iA], ax[iB], ay[iB], ax[iC], ay[iC]);
    const float cr = std::get<0>(circle), cx = std::get<1>(circle), cy = std::get<2>(circle);
    const float chx = ax[iC] - ax[iA], chy = ay[iC] - ay[iA];
    const float chord = alpaka::math::sqrt(acc, chx * chx + chy * chy);
    // Same radius as cr, measured from the first anchor: numerically safer than cr for nearly straight tracks.
    const float radiusAtFirstAnchor =
        alpaka::math::sqrt(acc, (ax[iA] - cx) * (ax[iA] - cx) + (ay[iA] - cy) * (ay[iA] - cy));
    const float cotTheta = (az[iC] - az[iA]) / arcLength(acc, chord, radiusAtFirstAnchor);
    float sumW = 0.f, maxW = 0.f, maxPull = 0.f;
    for (int i = 0; i < N; ++i) {
      const float pull = mdDirectionPull(acc, modules, mds, lm[i], md[i], cx, cy, chx, chy, chord, cotTheta);
      const float mdDirW = mdDirectionWeight(acc, pull);
      sumW += mdDirW;
      maxW = alpaka::math::max(acc, maxW, mdDirW);
      maxPull = alpaka::math::max(acc, maxPull, pull);
    }
    dnn::t5dnn::ExtraFeatures feat;
    feat.mdDirMeanW = sumW / N;
    feat.mdDirMaxW = maxW;
    feat.nT3OutMid = tripletCountsByMD.n()[md[iMid]];
    feat.nT3OutFirst = tripletCountsByMD.n()[md[0]];
    feat.nMDFirstMod = mdOccupancy.nMDs()[lm[0]];
    feat.dcaXY = alpaka::math::abs(acc, alpaka::math::sqrt(acc, cx * cx + cy * cy) - cr);
    feat.mdDirMaxPull = maxPull;
    return feat;
  }

  // The cuts of the T5 algorithm after the outer LS1 cut (bridgeRadius is computed per (inner T3, outer LS1));
  // computeQuintupletExtras adds the embedding and fits of a selected T5.
  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool runQuintupletSelectionOuter(TAcc const& acc,
                                                                  ModulesConst modules,
                                                                  MiniDoubletsConst mds,
                                                                  SegmentsConst segments,
                                                                  TripletsConst triplets,
                                                                  MiniDoubletsOccupancyConst mdOccupancy,
                                                                  TripletCountsConst tripletCountsByMD,
                                                                  uint16_t lowerModuleIndex1,
                                                                  unsigned int innerTripletIndex,
                                                                  unsigned int outerTripletIndex,
                                                                  float bridgeRadius,
                                                                  float& innerRadius,
                                                                  float& outerRadius,
                                                                  float& dnnScore) {
    const uint16_t lowerModuleIndex2 = triplets.lowerModuleIndices()[innerTripletIndex][1];
    const uint16_t lowerModuleIndex3 = triplets.lowerModuleIndices()[innerTripletIndex][2];
    const uint16_t lowerModuleIndex4 = triplets.lowerModuleIndices()[outerTripletIndex][1];
    const uint16_t lowerModuleIndex5 = triplets.lowerModuleIndices()[outerTripletIndex][2];

    unsigned int firstSegmentIndex = triplets.segmentIndices()[innerTripletIndex][0];
    unsigned int secondSegmentIndex = triplets.segmentIndices()[innerTripletIndex][1];
    unsigned int thirdSegmentIndex = triplets.segmentIndices()[outerTripletIndex][0];
    unsigned int fourthSegmentIndex = triplets.segmentIndices()[outerTripletIndex][1];

    unsigned int firstMDIndex = segments.mdIndices()[firstSegmentIndex][0];
    unsigned int secondMDIndex = segments.mdIndices()[secondSegmentIndex][0];
    unsigned int thirdMDIndex = segments.mdIndices()[secondSegmentIndex][1];
    unsigned int fourthMDIndex = segments.mdIndices()[thirdSegmentIndex][1];
    unsigned int fifthMDIndex = segments.mdIndices()[fourthSegmentIndex][1];

    outerRadius = triplets.radius()[outerTripletIndex];
    innerRadius = triplets.radius()[innerTripletIndex];

    const uint16_t t5Lm[Params_T5::kBaseLayers] = {
        lowerModuleIndex1, lowerModuleIndex2, lowerModuleIndex3, lowerModuleIndex4, lowerModuleIndex5};
    const unsigned int t5Md[Params_T5::kBaseLayers] = {
        firstMDIndex, secondMDIndex, thirdMDIndex, fourthMDIndex, fifthMDIndex};
    const auto path = anchorPath(acc, mds, t5Md);
    const float rzChi2 = rzLineChi2(modules, path, t5Lm);
    if (not passHelixCuts(acc, modules, path, t5Lm, rzChi2))
      return false;

    const auto t5Feat = computeDnnFeatures<Params_T5::kBaseLayers, 0, 2, 4, 2>(
        acc, modules, mds, mdOccupancy, tripletCountsByMD, t5Lm, t5Md);
    float dnnOutput[dnn::t5dnn::kOutputFeatures];
    const bool inference = lst::t5dnn::runInference(acc,
                                                    mds,
                                                    firstMDIndex,
                                                    secondMDIndex,
                                                    thirdMDIndex,
                                                    fourthMDIndex,
                                                    fifthMDIndex,
                                                    innerRadius,
                                                    outerRadius,
                                                    bridgeRadius,
                                                    triplets.fakeScore()[innerTripletIndex],
                                                    triplets.promptScore()[innerTripletIndex],
                                                    triplets.displacedScore()[innerTripletIndex],
                                                    triplets.fakeScore()[outerTripletIndex],
                                                    triplets.promptScore()[outerTripletIndex],
                                                    triplets.displacedScore()[outerTripletIndex],
                                                    t5Feat,
                                                    HelixChi2{circleChi2(acc, modules, path, t5Lm), rzChi2},
                                                    dnnOutput);
    dnnScore = 1.f - dnnOutput[0];
    if (!inference)  // T5-building cut
      return false;
    return true;
  }

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void computeQuintupletExtras(TAcc const& acc,
                                                              ModulesConst modules,
                                                              MiniDoubletsConst mds,
                                                              SegmentsConst segments,
                                                              TripletsConst triplets,
                                                              uint16_t lowerModuleIndex1,
                                                              uint16_t lowerModuleIndex2,
                                                              uint16_t lowerModuleIndex3,
                                                              uint16_t lowerModuleIndex4,
                                                              uint16_t lowerModuleIndex5,
                                                              unsigned int innerTripletIndex,
                                                              unsigned int outerTripletIndex,
                                                              float innerRadius,
                                                              float outerRadius,
                                                              float bridgeRadius,
                                                              float& regressionCenterX,
                                                              float& regressionCenterY,
                                                              float& regressionRadius,
                                                              float (&t5Embed)[Params_T5::kEmbed]) {
    unsigned int firstSegmentIndex = triplets.segmentIndices()[innerTripletIndex][0];
    unsigned int secondSegmentIndex = triplets.segmentIndices()[innerTripletIndex][1];
    unsigned int thirdSegmentIndex = triplets.segmentIndices()[outerTripletIndex][0];
    unsigned int fourthSegmentIndex = triplets.segmentIndices()[outerTripletIndex][1];

    unsigned int firstMDIndex = segments.mdIndices()[firstSegmentIndex][0];
    unsigned int secondMDIndex = segments.mdIndices()[secondSegmentIndex][0];
    unsigned int thirdMDIndex = segments.mdIndices()[secondSegmentIndex][1];
    unsigned int fourthMDIndex = segments.mdIndices()[thirdSegmentIndex][1];
    unsigned int fifthMDIndex = segments.mdIndices()[fourthSegmentIndex][1];

    float x1 = mds.anchorX()[firstMDIndex];
    float x2 = mds.anchorX()[secondMDIndex];
    float x3 = mds.anchorX()[thirdMDIndex];
    float x4 = mds.anchorX()[fourthMDIndex];
    float x5 = mds.anchorX()[fifthMDIndex];

    float y1 = mds.anchorY()[firstMDIndex];
    float y2 = mds.anchorY()[secondMDIndex];
    float y3 = mds.anchorY()[thirdMDIndex];
    float y4 = mds.anchorY()[fourthMDIndex];
    float y5 = mds.anchorY()[fifthMDIndex];

    lst::t5embdnn::runEmbed(acc,
                            mds,
                            firstMDIndex,
                            secondMDIndex,
                            thirdMDIndex,
                            fourthMDIndex,
                            fifthMDIndex,
                            innerRadius,
                            outerRadius,
                            bridgeRadius,
                            triplets.fakeScore()[innerTripletIndex],
                            triplets.promptScore()[innerTripletIndex],
                            triplets.displacedScore()[innerTripletIndex],
                            triplets.fakeScore()[outerTripletIndex],
                            triplets.promptScore()[outerTripletIndex],
                            triplets.displacedScore()[outerTripletIndex],
                            t5Embed);

    // 5 categories for sigmas
    float delta1[5], delta2[5], slopes[5];
    bool isFlat[5];

    float xVec[] = {x1, x2, x3, x4, x5};
    float yVec[] = {y1, y2, y3, y4, y5};
    const uint16_t lowerModuleIndices[] = {
        lowerModuleIndex1, lowerModuleIndex2, lowerModuleIndex3, lowerModuleIndex4, lowerModuleIndex5};

    computeSigmasForRegression(acc, modules, lowerModuleIndices, delta1, delta2, slopes, isFlat);
    regressionRadius = computeRadiusUsingRegression(
        acc, Params_T5::kBaseLayers, xVec, yVec, delta1, delta2, slopes, isFlat, regressionCenterX, regressionCenterY);
  }

  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool isValidQuintRegion(ModulesConst modules, uint16_t lowerModule) {
    const short layer = modules.layers()[lowerModule];
    const short subdet = modules.subdets()[lowerModule];
    // Quintuplets starting outside these regions are not built.
    return (subdet == Barrel && layer < 3) || (subdet == Endcap && layer <= 1);
  }

  // AddSelectedQuintuplets writes the pairs of dense modules first, so the T5 order within a module is that of the
  // serial dense-then-sparse creation (unchanged on the serial backend).
  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool isDenseT5Pair(TripletsOccupancyConst tripletsOcc,
                                                    uint16_t lowerModule1,
                                                    uint16_t lowerModule3) {
    return tripletsOcc.nTriplets()[lowerModule1] >= kNTripletThreshold ||
           tripletsOcc.nTriplets()[lowerModule3] >= kNTripletThreshold;
  }

  // Fixed sizes, checked against warpSize in CountTripletConnections: kT5ChunkPairs is the most blockPrefixScan takes
  // with 32-wide warps, not scaled with warpSize, which would make the shared arrays four times larger on 64-wide ones.
  constexpr unsigned int kT5BlockThreads = 256;
  constexpr unsigned int kT5TileInnerT3s = 64;
  constexpr unsigned int kT5ChunkPairs = 1024;

  // Index of the first of the n inclusive prefix sums `ends` that is larger than value (value < ends[n - 1]).
  ALPAKA_FN_ACC ALPAKA_FN_INLINE unsigned int findPrefixSumBin(unsigned int const* ends,
                                                               unsigned int n,
                                                               unsigned int value) {
    unsigned int low = 0, high = n - 1;
    while (low < high) {
      const unsigned int middle = (low + high) / 2;
      if (ends[middle] > value)
        high = middle;
      else
        low = middle + 1;
    }
    return low;
  }

  // The list of the pairs selected by CountTripletConnections (transient, this stage only): the first `capacity` are
  // recorded, `nSelected` counts them all.
  struct SelectedT5Pairs {
    unsigned int* nSelected;
    unsigned int capacity;
    unsigned int* tripletIndices;  // inner and outer triplet of pair i at 2 * i and 2 * i + 1
    float* bridgeRadius;
    float* dnnScore;
  };

  // The remaining cuts of a T5 candidate (inner T3, outer T3) whose outer LS1 passed; a selected one is counted per
  // module and per MD and recorded.
  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void selectT5Candidate(TAcc const& acc,
                                                        ModulesConst modules,
                                                        MiniDoubletsConst mds,
                                                        MiniDoubletsT5Counts mdT5Counts,
                                                        SegmentsConst segments,
                                                        TripletsConst triplets,
                                                        TripletCountsConst tripletCountsByMD,
                                                        MiniDoubletsOccupancyConst mdOccupancy,
                                                        unsigned int* __restrict__ moduleT5Count,
                                                        SelectedT5Pairs selected,
                                                        unsigned int innerTripletIndex,
                                                        unsigned int outerTripletIndex,
                                                        float bridgeRadius) {
    const uint16_t lowerModule1 = triplets.lowerModuleIndices()[innerTripletIndex][0];
    float innerRadius, outerRadius, dnnScore;
    if (!runQuintupletSelectionOuter(acc,
                                     modules,
                                     mds,
                                     segments,
                                     triplets,
                                     mdOccupancy,
                                     tripletCountsByMD,
                                     lowerModule1,
                                     innerTripletIndex,
                                     outerTripletIndex,
                                     bridgeRadius,
                                     innerRadius,
                                     outerRadius,
                                     dnnScore))
      return;
    const unsigned int firstSegmentIndex = triplets.segmentIndices()[innerTripletIndex][0];
    alpaka::atomicAdd(acc, &moduleT5Count[lowerModule1], 1u, alpaka::hierarchy::Blocks{});
    alpaka::atomicAdd(acc,
                      &mdT5Counts.connectedT5s0Max()[segments.mdIndices()[firstSegmentIndex][0]],
                      1u,
                      alpaka::hierarchy::Blocks{});
    alpaka::atomicAdd(acc,
                      &mdT5Counts.connectedT5s1Max()[segments.mdIndices()[firstSegmentIndex][1]],
                      1u,
                      alpaka::hierarchy::Blocks{});
    const unsigned int slot = alpaka::atomicAdd(acc, selected.nSelected, 1u, alpaka::hierarchy::Blocks{});
    if (slot < selected.capacity) {
      selected.tripletIndices[2 * slot] = innerTripletIndex;
      selected.tripletIndices[2 * slot + 1] = outerTripletIndex;
      selected.bridgeRadius[slot] = bridgeRadius;
      selected.dnnScore[slot] = dnnScore;
    }
  }

  // Selects the T5s: counts the selected pairs per module and per MD and records them (createQuintuplets re-runs this
  // kernel with a larger list if more are selected than the list holds).
  // It takes tiles of kT5TileInnerT3s inner T3 slots, one block per tile, and spreads the work of a tile evenly over the
  // threads of the block in two steps, whatever the density:
  // 1. one thread per (inner T3, outer LS1) pair, the outer LS1s of an inner T3 being the LS-on-T3 at its last MD:
  //    the outer LS1 cut, and the pair's number of outer T3s (the T3s on a passing outer LS1);
  // 2. one thread per candidate (inner T3, outer T3): the remaining cuts.
  // The pairs of a tile are taken in chunks of kT5ChunkPairs.
  struct CountTripletConnections {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  ModulesConst modules,
                                  MiniDoubletsConst mds,
                                  MiniDoubletsT5Counts mdT5Counts,
                                  SegmentsConst segments,
                                  TripletsConst triplets,
                                  TripletsBySegmentConst tripletsBySegment,
                                  TripletsRangesConst tripletsRangesBySegment,
                                  TripletCountsConst tripletCountsByMD,
                                  MiniDoubletsOccupancyConst mdOccupancy,
                                  unsigned int const* __restrict__ nLSonT3ByMD,
                                  unsigned int const* __restrict__ offsetLSonT3ByMD,
                                  unsigned int const* __restrict__ indexLSonT3,
                                  const unsigned int nTriplets,
                                  unsigned int* __restrict__ moduleT5Count,
                                  SelectedT5Pairs selected) const {
      const auto& mdIndices = segments.mdIndices();
      const auto& segIdx = triplets.segmentIndices();
      const auto& lmIdx = triplets.lowerModuleIndices();
      const unsigned int nTiles = cms::alpakatools::divide_up_by(nTriplets, kT5TileInnerT3s);

      // Per inner T3 of the tile: its number of outer LS1s and their running sum.
      auto& nOuterLS1s = alpaka::declareSharedVar<unsigned int[kT5TileInnerT3s], __COUNTER__>(acc);
      auto& outerLS1sEnd = alpaka::declareSharedVar<unsigned int[kT5TileInnerT3s], __COUNTER__>(acc);
      // Per (inner T3, outer LS1) pair of the chunk: inner T3, outer LS1, bridge radius, number of outer T3s and their
      // running sum.
      auto& pairInnerT3 = alpaka::declareSharedVar<unsigned int[kT5ChunkPairs], __COUNTER__>(acc);
      auto& pairOuterLS1 = alpaka::declareSharedVar<unsigned int[kT5ChunkPairs], __COUNTER__>(acc);
      auto& pairBridgeRadius = alpaka::declareSharedVar<float[kT5ChunkPairs], __COUNTER__>(acc);
      auto& pairNOuterT3s = alpaka::declareSharedVar<unsigned int[kT5ChunkPairs], __COUNTER__>(acc);
      auto& pairOuterT3sEnd = alpaka::declareSharedVar<unsigned int[kT5ChunkPairs], __COUNTER__>(acc);
      auto& scanWorkspace = alpaka::declareSharedVar<unsigned int[cms::alpakatools::warpSize], __COUNTER__>(acc);
      static_assert(cms::alpakatools::warpSize == 1 ||
                        (kT5ChunkPairs <= cms::alpakatools::warpSize * cms::alpakatools::warpSize &&
                         kT5TileInnerT3s <= cms::alpakatools::warpSize * cms::alpakatools::warpSize &&
                         kT5BlockThreads % cms::alpakatools::warpSize == 0),
                    "blockPrefixScan takes at most warpSize^2 elements and a block of whole warps");

      for (unsigned int tile : cms::alpakatools::independent_groups(acc, nTiles)) {
        const unsigned int firstInnerT3 = tile * kT5TileInnerT3s;
        const unsigned int nInnerT3s =
            nTriplets - firstInnerT3 < kT5TileInnerT3s ? nTriplets - firstInnerT3 : kT5TileInnerT3s;
        for (unsigned int iInnerT3 : cms::alpakatools::independent_group_elements(acc, nInnerT3s)) {
          const unsigned int innerTripletIndex = firstInnerT3 + iInnerT3;
          nOuterLS1s[iInnerT3] = isValidQuintRegion(modules, lmIdx[innerTripletIndex][0])
                                     ? nLSonT3ByMD[mdIndices[segIdx[innerTripletIndex][1]][1]]
                                     : 0;
        }
        alpaka::syncBlockThreads(acc);
        cms::alpakatools::blockPrefixScan(acc, nOuterLS1s, outerLS1sEnd, nInnerT3s, scanWorkspace);
        const unsigned int nPairs = outerLS1sEnd[nInnerT3s - 1];

        for (unsigned int firstPair = 0; firstPair < nPairs; firstPair += kT5ChunkPairs) {
          const unsigned int nChunkPairs = nPairs - firstPair < kT5ChunkPairs ? nPairs - firstPair : kT5ChunkPairs;
          // 1. The outer LS1 cut, once per (inner T3, outer LS1).
          for (unsigned int iPair : cms::alpakatools::independent_group_elements(acc, nChunkPairs)) {
            const unsigned int iInnerT3 = findPrefixSumBin(outerLS1sEnd, nInnerT3s, firstPair + iPair);
            const unsigned int iOuterLS1 = firstPair + iPair - (outerLS1sEnd[iInnerT3] - nOuterLS1s[iInnerT3]);
            const unsigned int innerTripletIndex = firstInnerT3 + iInnerT3;
            const uint16_t lowerModule1 = lmIdx[innerTripletIndex][0];
            const unsigned int outerLS1Index =
                indexLSonT3[offsetLSonT3ByMD[mdIndices[segIdx[innerTripletIndex][1]][1]] + iOuterLS1];
            pairInnerT3[iPair] = innerTripletIndex;
            pairOuterLS1[iPair] = outerLS1Index;
            // The cap check only skips work: the candidates of a full module are not selected below.
            const bool moduleFull = moduleT5Count[lowerModule1] > kNQuintupletThreshold;
            const bool pass =
                !moduleFull &&
                passInnerT3OuterLS1Cuts(acc, modules, mds, segments, triplets, innerTripletIndex, outerLS1Index);
            pairNOuterT3s[iPair] = pass ? tripletsRangesBySegment.n()[outerLS1Index] : 0;
            if (pass)
              pairBridgeRadius[iPair] =
                  computeT5BridgeRadius(acc, mds, segments, triplets, innerTripletIndex, outerLS1Index);
          }
          alpaka::syncBlockThreads(acc);
          cms::alpakatools::blockPrefixScan(acc, pairNOuterT3s, pairOuterT3sEnd, nChunkPairs, scanWorkspace);
          const unsigned int nCandidates = pairOuterT3sEnd[nChunkPairs - 1];

          // 2. The other cuts, once per candidate (inner T3, outer T3).
          for (unsigned int iCandidate : cms::alpakatools::independent_group_elements(acc, nCandidates)) {
            const unsigned int iPair = findPrefixSumBin(pairOuterT3sEnd, nChunkPairs, iCandidate);
            const unsigned int innerTripletIndex = pairInnerT3[iPair];
            //asynchronous stop; exact truncation here is not important
            if (moduleT5Count[lmIdx[innerTripletIndex][0]] > kNQuintupletThreshold)
              continue;
            const unsigned int iOuterT3 = iCandidate - (pairOuterT3sEnd[iPair] - pairNOuterT3s[iPair]);
            selectT5Candidate(
                acc,
                modules,
                mds,
                mdT5Counts,
                segments,
                triplets,
                tripletCountsByMD,
                mdOccupancy,
                moduleT5Count,
                selected,
                innerTripletIndex,
                tripletsBySegment.tripletIndex()[tripletsRangesBySegment.offset()[pairOuterLS1[iPair]] + iOuterT3],
                pairBridgeRadius[iPair]);
          }
          alpaka::syncBlockThreads(acc);
        }
      }
    }
  };

  // Writes the quintuplet of every pair selected by CountTripletConnections at its module's offset, and its by-MD list
  // entries: the dense inner triplets in the first launch, the sparse ones in the second, so that on the serial backend
  // the T5 order within a module is the same as with the creation of dense and sparse modules in two passes.
  struct AddSelectedQuintuplets {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  ModulesConst modules,
                                  MiniDoubletsConst mds,
                                  MiniDoubletsT5CountsConst mdT5Counts,
                                  SegmentsConst segments,
                                  Triplets triplets,
                                  TripletsOccupancyConst tripletsOcc,
                                  Quintuplets quintuplets,
                                  QuintupletsOccupancy quintupletsOccupancy,
                                  QuintupletsByMD quintupletsByMD0,
                                  QuintupletsByMD quintupletsByMD1,
                                  QuintupletsRanges quintupletsRangesByMD0,
                                  QuintupletsRanges quintupletsRangesByMD1,
                                  ObjectRanges ranges,
                                  SelectedT5Pairs selected,
                                  const unsigned int nSelected,
#ifdef CUT_VALUE_DEBUG
                                  MiniDoubletsOccupancyConst mdOccupancy,
                                  TripletCountsConst tripletCountsByMD,
#endif
                                  const bool densePass) const {
      const auto& mdIndices = segments.mdIndices();
      const auto& segIdx = triplets.segmentIndices();
      const auto& lmIdx = triplets.lowerModuleIndices();
      for (unsigned int i : cms::alpakatools::uniform_elements(acc, nSelected)) {
        const unsigned int innerTripletIndex = selected.tripletIndices[2 * i];
        const unsigned int outerTripletIndex = selected.tripletIndices[2 * i + 1];
        const uint16_t lowerModule1 = lmIdx[innerTripletIndex][0];
        const uint16_t lowerModule3 = lmIdx[innerTripletIndex][2];
        if (isDenseT5Pair(tripletsOcc, lowerModule1, lowerModule3) != densePass)
          continue;

        int totOccupancyQuintuplets = alpaka::atomicAdd(
            acc, &quintupletsOccupancy.totOccupancyQuintuplets()[lowerModule1], 1u, alpaka::hierarchy::Blocks{});
        if (totOccupancyQuintuplets >= ranges.quintupletModuleOccupancy()[lowerModule1]) {
          // A module at the fixed cap kNQuintupletThreshold drops by design; anything else is a counting shortfall.
          alpaka::atomicAdd(acc,
                            ranges.quintupletModuleOccupancy()[lowerModule1] == kNQuintupletThreshold
                                ? &ranges.nQuintupletCapDrops()
                                : &ranges.nQuintupletOverflows(),
                            1u,
                            alpaka::hierarchy::Blocks{});
#ifdef WARNINGS
          printf("Quintuplet excess alert! Module index = %d, Occupancy = %d\n", lowerModule1, totOccupancyQuintuplets);
#endif
          continue;
        }
        const unsigned int quintupletIndex =
            ranges.quintupletModuleIndices()[lowerModule1] +
            alpaka::atomicAdd(acc, &quintupletsOccupancy.nQuintuplets()[lowerModule1], 1u, alpaka::hierarchy::Blocks{});

        auto const ls0Index = segIdx[innerTripletIndex][0];
        auto const md0Index = mdIndices[ls0Index][0];
        auto const quintupletByMD0Local =
            alpaka::atomicAdd(acc, &quintupletsRangesByMD0.n()[md0Index], 1u, alpaka::hierarchy::Blocks{});
        auto quintupletByMD0Index = quintupletByMD0Local + quintupletsRangesByMD0.offset()[md0Index];
        if (quintupletByMD0Local >= mdT5Counts.connectedT5s0Max()[md0Index]) {
          alpaka::atomicSub(acc, &quintupletsRangesByMD0.n()[md0Index], 1u, alpaka::hierarchy::Blocks{});
          quintupletByMD0Index = kInvalidU32Idx;
          alpaka::atomicAdd(acc, &ranges.nT5byMDOverflows(), 1u, alpaka::hierarchy::Blocks{});
        }
        auto const md1Index = mdIndices[ls0Index][1];
        auto const quintupletByMD1Local =
            alpaka::atomicAdd(acc, &quintupletsRangesByMD1.n()[md1Index], 1u, alpaka::hierarchy::Blocks{});
        auto quintupletByMD1Index = quintupletByMD1Local + quintupletsRangesByMD1.offset()[md1Index];
        if (quintupletByMD1Local >= mdT5Counts.connectedT5s1Max()[md1Index]) {
          alpaka::atomicSub(acc, &quintupletsRangesByMD1.n()[md1Index], 1u, alpaka::hierarchy::Blocks{});
          quintupletByMD1Index = kInvalidU32Idx;
          alpaka::atomicAdd(acc, &ranges.nT5byMDOverflows(), 1u, alpaka::hierarchy::Blocks{});
        }

        const uint16_t lowerModule2 = lmIdx[innerTripletIndex][1];
        const uint16_t lowerModule4 = lmIdx[outerTripletIndex][1];
        const uint16_t lowerModule5 = lmIdx[outerTripletIndex][2];
        const float innerRadius = triplets.radius()[innerTripletIndex];
        const float outerRadius = triplets.radius()[outerTripletIndex];
        const float bridgeRadius = selected.bridgeRadius[i];
        float regressionCenterX, regressionCenterY, regressionRadius;
        float t5Embed[Params_T5::kEmbed] = {0.f};
        computeQuintupletExtras(acc,
                                modules,
                                mds,
                                segments,
                                triplets,
                                lowerModule1,
                                lowerModule2,
                                lowerModule3,
                                lowerModule4,
                                lowerModule5,
                                innerTripletIndex,
                                outerTripletIndex,
                                innerRadius,
                                outerRadius,
                                bridgeRadius,
                                regressionCenterX,
                                regressionCenterY,
                                regressionRadius,
                                t5Embed);

        const auto layer = modules.layers()[lowerModule1];
        // The anchor MD of eta and phi is in the second layer (only layers 1 and 2 start a T5, see isValidQuintRegion).
        const short layer2_adjustment = layer == 1 ? 1 : 0;
        const float phi = mds.anchorPhi()[mdIndices[ls0Index][layer2_adjustment]];
        const float eta = mds.anchorEta()[mdIndices[ls0Index][layer2_adjustment]];
        addQuintupletToMemory(modules,
                              mds,
                              segments,
                              triplets,
                              quintuplets,
                              quintupletsByMD0,
                              quintupletsByMD1,
                              innerTripletIndex,
                              outerTripletIndex,
                              lowerModule1,
                              lowerModule2,
                              lowerModule3,
                              lowerModule4,
                              lowerModule5,
                              innerRadius,
                              bridgeRadius,
                              regressionCenterX,
                              regressionCenterY,
                              regressionRadius,
                              eta,
                              phi,
                              quintupletIndex,
                              quintupletByMD0Index,
                              quintupletByMD1Index,
                              t5Embed,
                              selected.dnnScore[i]);
        quintuplets.partOfPT5()[quintupletIndex] = false;
#ifdef CUT_VALUE_DEBUG
        {
          const uint16_t t5Lm[Params_T5::kBaseLayers] = {
              lowerModule1, lowerModule2, lowerModule3, lowerModule4, lowerModule5};
          const unsigned int t5Md[Params_T5::kBaseLayers] = {mdIndices[segIdx[innerTripletIndex][0]][0],
                                                             mdIndices[segIdx[innerTripletIndex][0]][1],
                                                             mdIndices[segIdx[innerTripletIndex][1]][1],
                                                             mdIndices[segIdx[outerTripletIndex][0]][1],
                                                             mdIndices[segIdx[outerTripletIndex][1]][1]};
          const auto t5Feat = computeDnnFeatures<Params_T5::kBaseLayers, 0, 2, 4, 2>(
              acc, modules, mds, mdOccupancy, tripletCountsByMD, t5Lm, t5Md);
          quintuplets.mdDirMeanW()[quintupletIndex] = t5Feat.mdDirMeanW;
          quintuplets.mdDirMaxW()[quintupletIndex] = t5Feat.mdDirMaxW;
          quintuplets.nT3OutMid()[quintupletIndex] = t5Feat.nT3OutMid;
          quintuplets.nT3OutFirst()[quintupletIndex] = t5Feat.nT3OutFirst;
          quintuplets.nMDFirstMod()[quintupletIndex] = t5Feat.nMDFirstMod;
          quintuplets.dcaXY()[quintupletIndex] = t5Feat.dcaXY;
          const auto path = anchorPath(acc, mds, t5Md);
          quintuplets.circleChi2()[quintupletIndex] = circleChi2(acc, modules, path, t5Lm);
          quintuplets.rzLineChi2()[quintupletIndex] = rzLineChi2(modules, path, t5Lm);
        }
#endif

        triplets.partOfT5()[innerTripletIndex] = true;
        triplets.partOfT5()[outerTripletIndex] = true;
      }
    }
  };

  // T5 slots of a lower module: its selected T5s up to the per-module cap, 0 if it is not eligible.
  ALPAKA_FN_ACC ALPAKA_FN_INLINE unsigned int eligibleT5Slots(ModulesConst modules,
                                                              TripletsOccupancyConst tripletsOcc,
                                                              unsigned int const* __restrict__ moduleT5Count,
                                                              uint16_t lowerModule) {
    if (!isValidQuintRegion(modules, lowerModule) || tripletsOcc.nTriplets()[lowerModule] == 0)
      return 0;
    const unsigned int count = moduleT5Count[lowerModule];
    return count > static_cast<unsigned int>(kNQuintupletThreshold) ? static_cast<unsigned int>(kNQuintupletThreshold)
                                                                    : count;
  }

  // Single block: the eligible modules and their T5 offsets in module order (each thread sums a contiguous chunk of
  // modules, then an exclusive scan of the per-thread sums), so the T5 layout does not depend on the thread scheduling.
  struct CreateEligibleModulesListForQuintuplets {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  ModulesConst modules,
                                  TripletsOccupancyConst tripletsOcc,
                                  ObjectRanges ranges,
                                  unsigned int const* __restrict__ moduleT5Count) const {
      ALPAKA_ASSERT_ACC((alpaka::getWorkDiv<alpaka::Grid, alpaka::Blocks>(acc)[0] == 1));
      constexpr unsigned int kMaxThreads = 1024;
      auto& partialSlots = alpaka::declareSharedVar<unsigned int[kMaxThreads], __COUNTER__>(acc);
      auto& partialModules = alpaka::declareSharedVar<unsigned int[kMaxThreads], __COUNTER__>(acc);
      const unsigned int nThreads = alpaka::getWorkDiv<alpaka::Block, alpaka::Threads>(acc)[0u];
      const unsigned int tid = alpaka::getIdx<alpaka::Block, alpaka::Threads>(acc)[0u];
      ALPAKA_ASSERT_ACC(nThreads <= kMaxThreads);

      const unsigned int nLowerModules = modules.nLowerModules();
      const unsigned int chunk = cms::alpakatools::divide_up_by(nLowerModules, nThreads);
      const unsigned int begin = cms::alpakatools::idx_min(tid * chunk, nLowerModules);
      const unsigned int end = cms::alpakatools::idx_min(begin + chunk, nLowerModules);
      unsigned int slots = 0, eligible = 0;
      for (unsigned int m = begin; m < end; ++m) {
        const unsigned int moduleSlots = eligibleT5Slots(modules, tripletsOcc, moduleT5Count, m);
        slots += moduleSlots;
        eligible += moduleSlots > 0 ? 1 : 0;
      }
      partialSlots[tid] = slots;
      partialModules[tid] = eligible;
      alpaka::syncBlockThreads(acc);
      if (cms::alpakatools::once_per_block(acc)) {
        unsigned int runningSlots = 0, runningModules = 0;
        for (unsigned int t = 0; t < nThreads; ++t) {
          const unsigned int threadSlots = partialSlots[t];
          const unsigned int threadModules = partialModules[t];
          partialSlots[t] = runningSlots;
          partialModules[t] = runningModules;
          runningSlots += threadSlots;
          runningModules += threadModules;
        }
        ranges.nEligibleT5Modules() = static_cast<uint16_t>(runningModules);
        ranges.nTotalQuints() = runningSlots;
        ranges.nQuintupletOverflows() = 0;
        ranges.nT5byMDOverflows() = 0;
        ranges.nQuintupletCapDrops() = 0;
      }
      alpaka::syncBlockThreads(acc);

      unsigned int offset = partialSlots[tid];
      unsigned int eligibleIndex = partialModules[tid];
      for (unsigned int m = begin; m < end; ++m) {
        const unsigned int moduleSlots = eligibleT5Slots(modules, tripletsOcc, moduleT5Count, m);
        if (moduleSlots == 0)
          continue;
        ranges.quintupletModuleIndices()[m] = static_cast<int>(offset);
        ranges.quintupletModuleOccupancy()[m] = static_cast<int>(moduleSlots);
        ranges.indicesOfEligibleT5Modules()[eligibleIndex] = static_cast<uint16_t>(m);
        offset += moduleSlots;
        ++eligibleIndex;
      }
    }
  };

  // The ranges of the T5-by-MD lists: each MD gets as many slots as T5s were counted for it, one thread per MD (the
  // totals are zeroed before the launch). The slices are taken in arrival order: this is only the layout of transient
  // lookup lists, filled in arrival order anyway, and no result depends on it.
  struct SetQuintupletRangesByMD {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  unsigned int nMDs,
                                  MiniDoubletsT5CountsConst mdT5Counts,
                                  QuintupletsRanges quintupletsRangesByMD0,
                                  QuintupletsRanges quintupletsRangesByMD1,
                                  ObjectRanges ranges) const {
      for (unsigned int mdIndex : cms::alpakatools::uniform_elements(acc, nMDs)) {
        const unsigned int nT5s0 = mdT5Counts.connectedT5s0Max()[mdIndex];
        quintupletsRangesByMD0.offset()[mdIndex] =
            nT5s0 > 0 ? alpaka::atomicAdd(acc, &ranges.nTotalQuintsByMD0(), nT5s0, alpaka::hierarchy::Blocks{}) : 0;
        quintupletsRangesByMD0.n()[mdIndex] = 0;
        const unsigned int nT5s1 = mdT5Counts.connectedT5s1Max()[mdIndex];
        quintupletsRangesByMD1.offset()[mdIndex] =
            nT5s1 > 0 ? alpaka::atomicAdd(acc, &ranges.nTotalQuintsByMD1(), nT5s1, alpaka::hierarchy::Blocks{}) : 0;
        quintupletsRangesByMD1.n()[mdIndex] = 0;
      }
    }
  };
}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst
#endif
