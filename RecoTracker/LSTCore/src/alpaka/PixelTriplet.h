#ifndef RecoTracker_LSTCore_src_alpaka_PixelTriplet_h
#define RecoTracker_LSTCore_src_alpaka_PixelTriplet_h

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
#include "TripletAccessors.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::lst {

  // Pre-gate of the link network: dBeta of each pLS-to-segment pointing check within this multiple of its dBeta cut.
  constexpr float kLinkDBetaScale = 2.f;

  // Offset of the log helix residuals among the link network inputs, in cm; fixed by the training of the network.
  constexpr float kLinkLogOffsetCm = 1e-3f;

  // Outer-tracker object of any length as seen by the length-agnostic link inputs: the anchor hits of its mini-doublets
  // (the base ones first), its circle and its inner T3.
  struct LinkTargetRecord {
    unsigned int nMD;
    unsigned int anchorHits[Params_T5::kLayers];
    float centerX, centerY, radius;
    unsigned int innerT3;
  };

  // Quantities of one pLS-to-segment pointing check; the cuts on them are applied by the caller.
  struct LinkPointing {
    float dBeta = 0.f;  // betaIn - betaOut; stays 0 when the pLS-to-segment axis is too short for beta
    float dBetaCut2 = 0.f;
    bool defined = false;  // false for module combinations the check does not handle
    bool window = false;
    bool pointed = false;
    bool earlyAccept = false;
  };

  // Pre-loaded pixel segment data, invariant across triplets for a given pixel segment.
  // Hoisted to avoid redundant SoA loads through the pT3 function chain.
  struct PixelSeedData {
    float ptIn, px, py, pz, ptErr, etaErr;
    float eta, phi;
    float circleCenterX, circleCenterY, circleRadius;
    float x_InLo, y_InLo, z_InLo, rt_InLo;          // pixel inner MD (pLSMD0)
    float x_InUp, y_InUp, z_InUp, rt_InUp;          // pixel outer MD (pLSMD1)
    float alpha_InLo;                               // pixel segment dPhiChange
    float cosPhiPCA, sinPhiPCA, sinhEtaPCA, z0PCA;  // helix at the beam line: direction and z at closest approach
    int charge;
    uint8_t nHits;
    uint8_t hitDetBits;
    bool isQuad;
  };

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE PixelSeedData loadPixelSeedData(TAcc const& acc,
                                                                 PixelSeedsConst pixelSeeds,
                                                                 PixelSegmentsConst pixelSegments,
                                                                 MiniDoubletsConst mds,
                                                                 SegmentsConst segments,
                                                                 unsigned int pixelSegmentIndex,
                                                                 unsigned int pixelSeedIndex) {
    unsigned int pixelMD0 = segments.mdIndices()[pixelSegmentIndex][0];
    unsigned int pixelMD1 = segments.mdIndices()[pixelSegmentIndex][1];
    PixelSeedData pixelData;
    pixelData.ptIn = pixelSeeds.ptIn()[pixelSeedIndex];
    pixelData.px = pixelSeeds.px()[pixelSeedIndex];
    pixelData.py = pixelSeeds.py()[pixelSeedIndex];
    pixelData.pz = pixelSeeds.pz()[pixelSeedIndex];
    pixelData.ptErr = pixelSeeds.ptErr()[pixelSeedIndex];
    pixelData.etaErr = pixelSeeds.etaErr()[pixelSeedIndex];
    pixelData.eta = pixelSeeds.eta()[pixelSeedIndex];
    pixelData.phi = pixelSeeds.phi()[pixelSeedIndex];
    pixelData.charge = pixelSeeds.charge()[pixelSeedIndex];
    pixelData.nHits = pixelSeeds.nHits()[pixelSeedIndex];
    pixelData.hitDetBits = pixelSeeds.hitDetBits()[pixelSeedIndex];
    pixelData.circleCenterX = pixelSegments.circleCenterX()[pixelSeedIndex];
    pixelData.circleCenterY = pixelSegments.circleCenterY()[pixelSeedIndex];
    pixelData.circleRadius = pixelSegments.circleRadius()[pixelSeedIndex];
    pixelData.x_InLo = mds.anchorX()[pixelMD0];
    pixelData.y_InLo = mds.anchorY()[pixelMD0];
    pixelData.z_InLo = mds.anchorZ()[pixelMD0];
    pixelData.rt_InLo = mds.anchorRt()[pixelMD0];
    pixelData.x_InUp = mds.anchorX()[pixelMD1];
    pixelData.y_InUp = mds.anchorY()[pixelMD1];
    pixelData.z_InUp = mds.anchorZ()[pixelMD1];
    pixelData.rt_InUp = mds.anchorRt()[pixelMD1];
    pixelData.alpha_InLo = __H2F(segments.dPhiChanges()[pixelSegmentIndex]);
    pixelData.isQuad = pixelSeeds.isQuad()[pixelSeedIndex];
    // the inner pLS MD holds the point of closest approach to the beam line (anchor) and eta, phi there (outer y, z)
    const float etaPCA = mds.outerY()[pixelMD0];
    const float phiPCA = mds.outerZ()[pixelMD0];
    pixelData.cosPhiPCA = alpaka::math::cos(acc, phiPCA);
    pixelData.sinPhiPCA = alpaka::math::sin(acc, phiPCA);
    pixelData.sinhEtaPCA = alpaka::math::sinh(acc, etaPCA);
    pixelData.z0PCA =
        pixelData.z_InLo -
        (pixelData.x_InLo * pixelData.cosPhiPCA + pixelData.y_InLo * pixelData.sinPhiPCA) * pixelData.sinhEtaPCA;
    return pixelData;
  }

  ALPAKA_FN_ACC ALPAKA_FN_INLINE LinkTargetRecord loadLinkTargetT3(MiniDoubletsConst mds,
                                                                   SegmentsConst segments,
                                                                   TripletsConst triplets,
                                                                   unsigned int tripletIndex) {
    LinkTargetRecord target;
    target.nMD = Params_T3::kLayers;
    const unsigned int innerSegment = triplets.segmentIndices()[tripletIndex][0];
    const unsigned int outerSegment = triplets.segmentIndices()[tripletIndex][1];
    target.anchorHits[0] = mds.anchorHitIndices()[segments.mdIndices()[innerSegment][0]];
    target.anchorHits[1] = mds.anchorHitIndices()[segments.mdIndices()[innerSegment][1]];
    target.anchorHits[2] = mds.anchorHitIndices()[segments.mdIndices()[outerSegment][1]];
    for (unsigned int k = Params_T3::kLayers; k < Params_T5::kLayers; ++k)
      target.anchorHits[k] = 0;
    target.centerX = triplets.centerX()[tripletIndex];
    target.centerY = triplets.centerY()[tripletIndex];
    target.radius = triplets.radius()[tripletIndex];
    target.innerT3 = tripletIndex;
    return target;
  }

  // Extension mini-doublets of an extended T5 follow the base ones; hit slot 2k is the anchor hit of mini-doublet k.
  ALPAKA_FN_ACC ALPAKA_FN_INLINE LinkTargetRecord loadLinkTargetT5(QuintupletsConst quintuplets,
                                                                   unsigned int quintupletIndex) {
    LinkTargetRecord target;
    target.nMD = quintuplets.nLayers()[quintupletIndex];
    for (unsigned int k = 0; k < Params_T5::kLayers; ++k)
      target.anchorHits[k] = k < target.nMD ? quintuplets.hitIndices()[quintupletIndex][2 * k] : 0;
    target.centerX = quintuplets.regressionCenterX()[quintupletIndex];
    target.centerY = quintuplets.regressionCenterY()[quintupletIndex];
    target.radius = quintuplets.regressionRadius()[quintupletIndex];
    target.innerT3 = quintuplets.tripletIndices()[quintupletIndex][0];
    return target;
  }

  // The pLS helix from its beam-line state at the transverse radius of a hit: the hit's r and z and the phi and z
  // residuals (helix minus hit).
  struct LinkHelixPoint {
    float rtHit, zHit, dPhi, dz;
  };

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE LinkHelixPoint
  linkHelixAtHit(TAcc const& acc, HitsBaseConst hitsBase, const PixelSeedData& pixelData, unsigned int hit) {
    LinkHelixPoint point;
    const float hitX = hitsBase.xs()[hit];
    const float hitY = hitsBase.ys()[hit];
    point.zHit = hitsBase.zs()[hit];
    point.rtHit = alpaka::math::sqrt(acc, hitX * hitX + hitY * hitY);
    const float sinTurn = alpaka::math::min(acc, point.rtHit / (2.f * pixelData.circleRadius), 1.f);
    const float turn = alpaka::math::asin(acc, sinTurn);
    const float cosTurn = alpaka::math::sqrt(acc, 1.f - sinTurn * sinTurn);
    const float charge = static_cast<float>(pixelData.charge);
    // direction of the helix at r: the beam-line direction turned by -charge turn
    const float hx = pixelData.cosPhiPCA * cosTurn + charge * pixelData.sinPhiPCA * sinTurn;
    const float hy = pixelData.sinPhiPCA * cosTurn - charge * pixelData.cosPhiPCA * sinTurn;
    point.dPhi = cms::alpakatools::deltaPhi(acc, hitX, hitY, hx, hy);
    const float zHelix = pixelData.z0PCA + 2.f * pixelData.circleRadius * turn * pixelData.sinhEtaPCA;
    point.dz = zHelix - point.zHit;
    return point;
  }

  // Inputs of the link network for a (pLS, target) pair in the order of the weights header: seed, dBeta to the inner
  // T3, helix residuals (first and largest), target circle vs pLS, r-z slope, target length and start radius.
  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void computeLinkTargetInputs(TAcc const& acc,
                                                              HitsBaseConst hitsBase,
                                                              TripletsConst triplets,
                                                              const PixelSeedData& pixelData,
                                                              LinkTargetRecord const& target,
                                                              LinkHelixPoint const& first,
                                                              float dBetaInner,
                                                              float dBetaOuter,
                                                              float (&inputs)[dnn::pt3dnn::kInputFeatures]) {
    float absRdPhi0 = 0.f, absDz0 = 0.f, maxRdPhi = 0.f, maxDz = 0.f, rt0 = 0.f;
    // running means and centred sums of the least-squares line z = a + b rt over the anchors (stable in float)
    float meanRt = 0.f, meanZ = 0.f, sumDRt2 = 0.f, sumDRtDZ = 0.f;
    for (unsigned int k = 0; k < Params_T5::kLayers; ++k) {
      if (k >= target.nMD)
        break;
      const LinkHelixPoint point = k == 0 ? first : linkHelixAtHit(acc, hitsBase, pixelData, target.anchorHits[k]);
      const float absRdPhi = alpaka::math::abs(acc, point.rtHit * point.dPhi);
      const float absDz = alpaka::math::abs(acc, point.dz);
      if (k == 0) {
        absRdPhi0 = absRdPhi;
        absDz0 = absDz;
        rt0 = point.rtHit;
      }
      maxRdPhi = alpaka::math::max(acc, maxRdPhi, absRdPhi);
      maxDz = alpaka::math::max(acc, maxDz, absDz);
      const float dRt = point.rtHit - meanRt;
      meanRt += dRt / static_cast<float>(k + 1);
      meanZ += (point.zHit - meanZ) / static_cast<float>(k + 1);
      sumDRt2 += dRt * (point.rtHit - meanRt);
      sumDRtDZ += dRt * (point.zHit - meanZ);
    }
    const float slope = sumDRt2 > 0.f ? sumDRtDZ / sumDRt2 : 0.f;

    const int targetCharge = triplets.charge()[target.innerT3];
    const float dxCenter = pixelData.circleCenterX - target.centerX;
    const float dyCenter = pixelData.circleCenterY - target.centerY;
    const float dxTarget = pixelData.x_InLo - target.centerX;
    const float dyTarget = pixelData.y_InLo - target.centerY;

    unsigned int k = 0;
    inputs[k++] = alpaka::math::log10(acc, pixelData.ptIn * kR1GeVf);
    inputs[k++] = alpaka::math::log10(acc, pixelData.ptErr * kR1GeVf);
    inputs[k++] = alpaka::math::abs(acc, pixelData.eta);
    inputs[k++] = pixelData.etaErr;
    inputs[k++] = static_cast<float>(pixelData.isQuad);
    inputs[k++] = dBetaInner;
    inputs[k++] = dBetaOuter;
    inputs[k++] = alpaka::math::log(acc, absRdPhi0 + kLinkLogOffsetCm);
    inputs[k++] = alpaka::math::log(acc, absDz0 + kLinkLogOffsetCm);
    inputs[k++] = alpaka::math::log(acc, maxRdPhi + kLinkLogOffsetCm);
    inputs[k++] = alpaka::math::log(acc, maxDz + kLinkLogOffsetCm);
    inputs[k++] = -pixelData.charge / pixelData.circleRadius + targetCharge / target.radius;
    inputs[k++] = alpaka::math::log10(acc, 1.f + alpaka::math::sqrt(acc, dxCenter * dxCenter + dyCenter * dyCenter));
    inputs[k++] = alpaka::math::sqrt(acc, dxTarget * dxTarget + dyTarget * dyTarget) - target.radius;
    inputs[k++] = alpaka::math::log10(acc, target.radius);
    inputs[k++] = pixelData.pz / pixelData.ptIn - slope;
    inputs[k++] = static_cast<float>(pixelData.charge == targetCharge);
    inputs[k++] = static_cast<float>(target.nMD);
    inputs[k++] = alpaka::math::log10(acc, rt0);
  }

  // Logit of the link network for a (pLS, T5) pair at pT5 building; the helix at the T5's first mini-doublet comes from
  // the caller, which also uses it for the training inputs of the -d build.
  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE float runLinkNetwork(TAcc const& acc,
                                                      HitsBaseConst hitsBase,
                                                      TripletsConst triplets,
                                                      const PixelSeedData& pixelData,
                                                      LinkTargetRecord const& target,
                                                      LinkHelixPoint const& first,
                                                      float dBetaInner,
                                                      float dBetaOuter) {
    float linkInputs[dnn::pt3dnn::kInputFeatures];
    computeLinkTargetInputs(acc, hitsBase, triplets, pixelData, target, first, dBetaInner, dBetaOuter, linkInputs);
    return lst::pt3dnn::runInference(acc, linkInputs);
  }

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE LinkPointing computeLinkPointingPPBB(TAcc const& acc,
                                                                      ModulesConst modules,
                                                                      MiniDoubletsConst mds,
                                                                      SegmentsConst segments,
                                                                      const PixelSeedData& pixelData,
                                                                      uint16_t segmentInnerModuleIndex,
                                                                      uint16_t segmentOuterModuleIndex,
                                                                      unsigned int segmentIndex,
                                                                      unsigned int segmentMD0Index,
                                                                      unsigned int segmentMD1Index,
                                                                      const float ptCut);
  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE LinkPointing computeLinkPointingPPEE(TAcc const& acc,
                                                                      ModulesConst modules,
                                                                      MiniDoubletsConst mds,
                                                                      SegmentsConst segments,
                                                                      const PixelSeedData& pixelData,
                                                                      uint16_t segmentInnerModuleIndex,
                                                                      uint16_t segmentOuterModuleIndex,
                                                                      unsigned int segmentIndex,
                                                                      unsigned int segmentMD0Index,
                                                                      unsigned int segmentMD1Index,
                                                                      const float ptCut);

  ALPAKA_FN_ACC ALPAKA_FN_INLINE void addPixelTripletToMemory(ModulesConst modules,
                                                              MiniDoubletsConst mds,
                                                              SegmentsConst segments,
                                                              TripletsConst triplets,
                                                              PixelTriplets pixelTriplets,
                                                              unsigned int pixelSegmentIndex,
                                                              unsigned int tripletIndex,
                                                              float pixelRadius,
                                                              float tripletRadius,
                                                              float centerX,
                                                              float centerY,
                                                              float rPhiChiSquared,
                                                              float rPhiChiSquaredInwards,
                                                              float rzChiSquared,
                                                              unsigned int pixelTripletIndex,
                                                              float pt,
                                                              float eta,
                                                              float phi,
                                                              float eta_pix,
                                                              float phi_pix,
                                                              float pixelRadiusError,
#ifdef CUT_VALUE_DEBUG
                                                              const float (&linkInputs)[Params_Link::kInputs],
                                                              float linkLogit,
#endif
                                                              float score) {
    pixelTriplets.pixelSegmentIndices()[pixelTripletIndex] = pixelSegmentIndex;
    pixelTriplets.tripletIndices()[pixelTripletIndex] = tripletIndex;
    pixelTriplets.pixelRadius()[pixelTripletIndex] = __F2H(pixelRadius);
    pixelTriplets.tripletRadius()[pixelTripletIndex] = __F2H(tripletRadius);
#ifdef CUT_VALUE_DEBUG
    pixelTriplets.pixelRadiusError()[pixelTripletIndex] = __F2H(pixelRadiusError);
    pixelTriplets.pt()[pixelTripletIndex] = __F2H(pt);
#endif
    pixelTriplets.eta()[pixelTripletIndex] = __F2H(eta);
    pixelTriplets.phi()[pixelTripletIndex] = __F2H(phi);
    pixelTriplets.eta_pix()[pixelTripletIndex] = __F2H(eta_pix);
    pixelTriplets.phi_pix()[pixelTripletIndex] = __F2H(phi_pix);
    pixelTriplets.isDup()[pixelTripletIndex] = false;
    pixelTriplets.score()[pixelTripletIndex] = __F2H(score);

    pixelTriplets.centerX()[pixelTripletIndex] = __F2H(centerX);
    pixelTriplets.centerY()[pixelTripletIndex] = __F2H(centerY);
    pixelTriplets.logicalLayers()[pixelTripletIndex][0] = 0;
    pixelTriplets.logicalLayers()[pixelTripletIndex][1] = 0;
    pixelTriplets.logicalLayers()[pixelTripletIndex][2] =
        getLogicalLayer(modules, triplets.lowerModuleIndices()[tripletIndex][0]);
    pixelTriplets.logicalLayers()[pixelTripletIndex][3] =
        getLogicalLayer(modules, triplets.lowerModuleIndices()[tripletIndex][1]);
    pixelTriplets.logicalLayers()[pixelTripletIndex][4] =
        getLogicalLayer(modules, triplets.lowerModuleIndices()[tripletIndex][2]);

    // A pixel segment's two module indices are both the pixel module index, so
    // one column serves for both ends.
    pixelTriplets.lowerModuleIndices()[pixelTripletIndex][0] = segments.outerLowerModuleIndices()[pixelSegmentIndex];
    pixelTriplets.lowerModuleIndices()[pixelTripletIndex][1] = segments.outerLowerModuleIndices()[pixelSegmentIndex];
    pixelTriplets.lowerModuleIndices()[pixelTripletIndex][2] = triplets.lowerModuleIndices()[tripletIndex][0];
    pixelTriplets.lowerModuleIndices()[pixelTripletIndex][3] = triplets.lowerModuleIndices()[tripletIndex][1];
    pixelTriplets.lowerModuleIndices()[pixelTripletIndex][4] = triplets.lowerModuleIndices()[tripletIndex][2];

    unsigned int pixelInnerMD = segments.mdIndices()[pixelSegmentIndex][0];
    unsigned int pixelOuterMD = segments.mdIndices()[pixelSegmentIndex][1];

    pixelTriplets.hitIndices()[pixelTripletIndex][0] = mds.anchorHitIndices()[pixelInnerMD];
    pixelTriplets.hitIndices()[pixelTripletIndex][1] = mds.outerHitIndices()[pixelInnerMD];
    pixelTriplets.hitIndices()[pixelTripletIndex][2] = mds.anchorHitIndices()[pixelOuterMD];
    pixelTriplets.hitIndices()[pixelTripletIndex][3] = mds.outerHitIndices()[pixelOuterMD];

    unsigned int t3Hits[Params_T3::kHits];
    getTripletHitIndices(mds, segments, triplets, tripletIndex, t3Hits);

    pixelTriplets.hitIndices()[pixelTripletIndex][4] = t3Hits[0];
    pixelTriplets.hitIndices()[pixelTripletIndex][5] = t3Hits[1];
    pixelTriplets.hitIndices()[pixelTripletIndex][6] = t3Hits[2];
    pixelTriplets.hitIndices()[pixelTripletIndex][7] = t3Hits[3];
    pixelTriplets.hitIndices()[pixelTripletIndex][8] = t3Hits[4];
    pixelTriplets.hitIndices()[pixelTripletIndex][9] = t3Hits[5];
#ifdef CUT_VALUE_DEBUG
    pixelTriplets.rPhiChiSquared()[pixelTripletIndex] = rPhiChiSquared;
    pixelTriplets.rPhiChiSquaredInwards()[pixelTripletIndex] = rPhiChiSquaredInwards;
    pixelTriplets.rzChiSquared()[pixelTripletIndex] = rzChiSquared;
    for (int k = 0; k < Params_Link::kInputs; ++k)
      pixelTriplets.linkInputs()[pixelTripletIndex][k] = linkInputs[k];
    pixelTriplets.linkLogit()[pixelTripletIndex] = linkLogit;
#endif
  }

  // One pLS-to-segment pointing check (defined = false for module combinations it does not handle). It returns as soon
  // as a window fails.
  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE LinkPointing computeLinkPointing(TAcc const& acc,
                                                                  ModulesConst modules,
                                                                  MiniDoubletsConst mds,
                                                                  SegmentsConst segments,
                                                                  const PixelSeedData& pixelData,
                                                                  uint16_t lowerModuleIndex,
                                                                  uint16_t outerModuleIndex,
                                                                  unsigned int outerSegmentIndex,
                                                                  const float ptCut) {
    short lowerModuleSubdet = modules.subdets()[lowerModuleIndex];
    short outerModuleSubdet = modules.subdets()[outerModuleIndex];

    unsigned int segmentMD0Index = segments.mdIndices()[outerSegmentIndex][0];
    unsigned int segmentMD1Index = segments.mdIndices()[outerSegmentIndex][1];

    if (lowerModuleSubdet == Barrel and (outerModuleSubdet == Barrel or outerModuleSubdet == Endcap)) {
      return computeLinkPointingPPBB(acc,
                                     modules,
                                     mds,
                                     segments,
                                     pixelData,
                                     lowerModuleIndex,
                                     outerModuleIndex,
                                     outerSegmentIndex,
                                     segmentMD0Index,
                                     segmentMD1Index,
                                     ptCut);
    } else if (lowerModuleSubdet == Endcap and outerModuleSubdet == Endcap) {
      return computeLinkPointingPPEE(acc,
                                     modules,
                                     mds,
                                     segments,
                                     pixelData,
                                     lowerModuleIndex,
                                     outerModuleIndex,
                                     outerSegmentIndex,
                                     segmentMD0Index,
                                     segmentMD1Index,
                                     ptCut);
    }
    return LinkPointing{};
  }

  // The cuts of a pointing check in the link pre-gate: window, pointed window and dBeta within kLinkDBetaScale of its
  // resolution, unless the pLS-to-segment axis is too short for beta.
  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool passLinkPointing(LinkPointing const& pointing) {
    if (not(pointing.defined and pointing.window and pointing.pointed))
      return false;
    return pointing.earlyAccept or
           pointing.dBeta * pointing.dBeta <= kLinkDBetaScale * kLinkDBetaScale * pointing.dBetaCut2;
  }

  //TODO: merge this one and the pT5 function later into a single function
  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE float computePT3RPhiChiSquared(TAcc const& acc,
                                                                ModulesConst modules,
                                                                uint16_t* lowerModuleIndices,
                                                                float g,
                                                                float f,
                                                                float radius,
                                                                float* xs,
                                                                float* ys) {
    float delta1[3]{}, delta2[3]{}, slopes[3]{};
    bool isFlat[3]{};
    float chiSquared = 0;
    float inv1 = kWidthPS / kWidth2S;
    float inv2 = kPixelPSZpitch / kWidth2S;
    for (size_t i = 0; i < 3; i++) {
      ModuleType moduleType = modules.moduleType()[lowerModuleIndices[i]];
      short moduleSubdet = modules.subdets()[lowerModuleIndices[i]];
      short moduleSide = modules.sides()[lowerModuleIndices[i]];
      float drdz = modules.drdzs()[lowerModuleIndices[i]];
      slopes[i] = modules.dxdys()[lowerModuleIndices[i]];
      //category 1 - barrel PS flat
      if (moduleSubdet == Barrel and moduleType == PS and moduleSide == Center) {
        delta1[i] = inv1;
        delta2[i] = inv1;
        slopes[i] = -999;
        isFlat[i] = true;
      }
      //category 2 - barrel 2S
      else if (moduleSubdet == Barrel and moduleType == TwoS) {
        delta1[i] = 1;
        delta2[i] = 1;
        slopes[i] = -999;
        isFlat[i] = true;
      }
      //category 3 - barrel PS tilted
      else if (moduleSubdet == Barrel and moduleType == PS and moduleSide != Center) {
        delta1[i] = inv1;
        isFlat[i] = false;
        delta2[i] = (inv2 * drdz / alpaka::math::sqrt(acc, 1 + drdz * drdz));
      }
      //category 4 - endcap PS
      else if (moduleSubdet == Endcap and moduleType == PS) {
        delta1[i] = inv1;
        isFlat[i] = false;

        /*
        despite the type of the module layer of the lower module index, all anchor
        hits are on the pixel side and all non-anchor hits are on the strip side!
        */
        delta2[i] = inv2;
      }
      //category 5 - endcap 2S
      else if (moduleSubdet == Endcap and moduleType == TwoS) {
        delta1[i] = 1;
        delta2[i] = 500 * inv1;
        isFlat[i] = false;
      }
#ifdef WARNINGS
      else {
        printf("ERROR!!!!! I SHOULDN'T BE HERE!!!! subdet = %d, type = %d, side = %d\n",
               moduleSubdet,
               moduleType,
               moduleSide);
      }
#endif
    }
    chiSquared = computeChiSquared(acc, 3, xs, ys, delta1, delta2, slopes, isFlat, g, f, radius);

    return chiSquared;
  }

  ALPAKA_FN_ACC ALPAKA_FN_INLINE float computePT3RPhiChiSquaredInwards(
      float g, float f, float r, float* xPix, float* yPix) {
    float residual = (xPix[0] - g) * (xPix[0] - g) + (yPix[0] - f) * (yPix[0] - f) - r * r;
    float chiSquared = residual * residual;
    residual = (xPix[1] - g) * (xPix[1] - g) + (yPix[1] - f) * (yPix[1] - f) - r * r;
    chiSquared += residual * residual;

    chiSquared *= 0.5f;
    return chiSquared;
  }

  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool checkIntervalOverlappT3(float firstMin,
                                                              float firstMax,
                                                              float secondMin,
                                                              float secondMax) {
    return ((firstMin <= secondMin) && (secondMin < firstMax)) || ((secondMin < firstMin) && (firstMin < secondMax));
  }

  /*bounds for high Pt taken from : http://uaf-10.t2.ucsd.edu/~bsathian/SDL/T5_efficiency/efficiencies/new_efficiencies/efficiencies_20210513_T5_recovering_high_Pt_efficiencies/highE_radius_matching/highE_bounds.txt */
  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool passRadiusCriterionBBB(TAcc const& acc,
                                                             float pixelRadius,
                                                             float pixelRadiusError,
                                                             float tripletRadius) {
    float tripletInvRadiusErrorBound = 0.15624f;
    float pixelInvRadiusErrorBound = 0.17235f;

    if (pixelRadius > 2.0f * kR1GeVf) {
      pixelInvRadiusErrorBound = 0.6375f;
      tripletInvRadiusErrorBound = 0.6588f;
    }

    float tripletRadiusInvMax = (1 + tripletInvRadiusErrorBound) / tripletRadius;
    float tripletRadiusInvMin = alpaka::math::max(acc, (1 - tripletInvRadiusErrorBound) / tripletRadius, 0.0f);

    float pixelRadiusInvMax =
        alpaka::math::max(acc, (1 + pixelInvRadiusErrorBound) / pixelRadius, 1.f / (pixelRadius - pixelRadiusError));
    float pixelRadiusInvMin =
        alpaka::math::min(acc, (1 - pixelInvRadiusErrorBound) / pixelRadius, 1.f / (pixelRadius + pixelRadiusError));

    return checkIntervalOverlappT3(tripletRadiusInvMin, tripletRadiusInvMax, pixelRadiusInvMin, pixelRadiusInvMax);
  }

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool passRadiusCriterionBBE(TAcc const& acc,
                                                             float pixelRadius,
                                                             float pixelRadiusError,
                                                             float tripletRadius) {
    float tripletInvRadiusErrorBound = 0.45972f;
    float pixelInvRadiusErrorBound = 0.19644f;

    if (pixelRadius > 2.0f * kR1GeVf) {
      pixelInvRadiusErrorBound = 0.6805f;
      tripletInvRadiusErrorBound = 0.8557f;
    }

    float tripletRadiusInvMax = (1 + tripletInvRadiusErrorBound) / tripletRadius;
    float tripletRadiusInvMin = alpaka::math::max(acc, (1 - tripletInvRadiusErrorBound) / tripletRadius, 0.0f);

    float pixelRadiusInvMax =
        alpaka::math::max(acc, (1 + pixelInvRadiusErrorBound) / pixelRadius, 1.f / (pixelRadius - pixelRadiusError));
    float pixelRadiusInvMin =
        alpaka::math::min(acc, (1 - pixelInvRadiusErrorBound) / pixelRadius, 1.f / (pixelRadius + pixelRadiusError));

    return checkIntervalOverlappT3(tripletRadiusInvMin, tripletRadiusInvMax, pixelRadiusInvMin, pixelRadiusInvMax);
  }

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool passRadiusCriterionBEE(TAcc const& acc,
                                                             float pixelRadius,
                                                             float pixelRadiusError,
                                                             float tripletRadius) {
    float tripletInvRadiusErrorBound = 1.59294f;
    float pixelInvRadiusErrorBound = 0.255181f;

    if (pixelRadius > 2.0f * kR1GeVf)  //as good as not having selections
    {
      pixelInvRadiusErrorBound = 2.2091f;
      tripletInvRadiusErrorBound = 2.3548f;
    }

    float tripletRadiusInvMax = (1 + tripletInvRadiusErrorBound) / tripletRadius;
    float tripletRadiusInvMin = alpaka::math::max(acc, (1 - tripletInvRadiusErrorBound) / tripletRadius, 0.0f);

    float pixelRadiusInvMax =
        alpaka::math::max(acc, (1 + pixelInvRadiusErrorBound) / pixelRadius, 1.f / (pixelRadius - pixelRadiusError));
    float pixelRadiusInvMin =
        alpaka::math::min(acc, (1 - pixelInvRadiusErrorBound) / pixelRadius, 1.f / (pixelRadius + pixelRadiusError));
    pixelRadiusInvMin = alpaka::math::max(acc, pixelRadiusInvMin, 0.0f);

    return checkIntervalOverlappT3(tripletRadiusInvMin, tripletRadiusInvMax, pixelRadiusInvMin, pixelRadiusInvMax);
  }

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool passRadiusCriterionEEE(TAcc const& acc,
                                                             float pixelRadius,
                                                             float pixelRadiusError,
                                                             float tripletRadius) {
    float tripletInvRadiusErrorBound = 1.7006f;
    float pixelInvRadiusErrorBound = 0.26367f;

    if (pixelRadius > 2.0f * kR1GeVf)  //as good as not having selections
    {
      pixelInvRadiusErrorBound = 2.286f;
      tripletInvRadiusErrorBound = 2.436f;
    }

    float tripletRadiusInvMax = (1 + tripletInvRadiusErrorBound) / tripletRadius;
    float tripletRadiusInvMin = alpaka::math::max(acc, (1 - tripletInvRadiusErrorBound) / tripletRadius, 0.0f);

    float pixelRadiusInvMax =
        alpaka::math::max(acc, (1 + pixelInvRadiusErrorBound) / pixelRadius, 1.f / (pixelRadius - pixelRadiusError));
    float pixelRadiusInvMin =
        alpaka::math::min(acc, (1 - pixelInvRadiusErrorBound) / pixelRadius, 1.f / (pixelRadius + pixelRadiusError));
    pixelRadiusInvMin = alpaka::math::max(acc, 0.0f, pixelRadiusInvMin);

    return checkIntervalOverlappT3(tripletRadiusInvMin, tripletRadiusInvMax, pixelRadiusInvMin, pixelRadiusInvMax);
  }

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool passRadiusCriterion(TAcc const& acc,
                                                          ModulesConst modules,
                                                          float pixelRadius,
                                                          float pixelRadiusError,
                                                          float tripletRadius,
                                                          int16_t lowerModuleIndex,
                                                          uint16_t middleModuleIndex,
                                                          uint16_t upperModuleIndex) {
    if (modules.subdets()[lowerModuleIndex] == Endcap) {
      return passRadiusCriterionEEE(acc, pixelRadius, pixelRadiusError, tripletRadius);
    } else if (modules.subdets()[middleModuleIndex] == Endcap) {
      return passRadiusCriterionBEE(acc, pixelRadius, pixelRadiusError, tripletRadius);
    } else if (modules.subdets()[upperModuleIndex] == Endcap) {
      return passRadiusCriterionBBE(acc, pixelRadius, pixelRadiusError, tripletRadius);
    } else {
      return passRadiusCriterionBBB(acc, pixelRadius, pixelRadiusError, tripletRadius);
    }
  }

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE float computePT3RZChiSquared(TAcc const& acc,
                                                              ModulesConst modules,
                                                              const uint16_t* lowerModuleIndices,
                                                              const float* rtPix,
                                                              const float* xPix,
                                                              const float* yPix,
                                                              const float* zPix,
                                                              const float* rts,
                                                              const float* xs,
                                                              const float* ys,
                                                              const float* zs,
                                                              float pixelSegmentPt,
                                                              float pixelSegmentPx,
                                                              float pixelSegmentPy,
                                                              float pixelSegmentPz,
                                                              int pixelSegmentCharge) {
    float residual = 0;
    float error2 = 0;
    float RMSE = 0;

    float Px = pixelSegmentPx, Py = pixelSegmentPy, Pz = pixelSegmentPz;
    int charge = pixelSegmentCharge;
    float x1 = xPix[1] / 100;
    float y1 = yPix[1] / 100;
    float z1 = zPix[1] / 100;
    float r1 = rtPix[1] / 100;

    float a = -2.f * k2Rinv1GeVf * 100 * charge;  // multiply by 100 to make the correct length units

    for (size_t i = 0; i < Params_T3::kLayers; i++) {
      float zsi = zs[i] / 100;
      float rtsi = rts[i] / 100;
      uint16_t lowerModuleIndex = lowerModuleIndices[i];
      const int moduleType = modules.moduleType()[lowerModuleIndex];
      const int moduleSide = modules.sides()[lowerModuleIndex];
      const int moduleSubdet = modules.subdets()[lowerModuleIndex];

      // calculation is detailed documented here https://indico.cern.ch/event/1185895/contributions/4982756/attachments/2526561/4345805/helix%20pT3%20summarize.pdf
      float diffr = 0.f;
      float diffz = 0.f;
      float p = alpaka::math::sqrt(acc, Px * Px + Py * Py + Pz * Pz);

      float rou = a / p;
      if (moduleSubdet == Endcap) {
        float s = (zsi - z1) * p / Pz;
        float x = x1 + Px / a * alpaka::math::sin(acc, rou * s) - Py / a * (1 - alpaka::math::cos(acc, rou * s));
        float y = y1 + Py / a * alpaka::math::sin(acc, rou * s) + Px / a * (1 - alpaka::math::cos(acc, rou * s));
        diffr = alpaka::math::abs(acc, rtsi - alpaka::math::sqrt(acc, x * x + y * y)) * 100;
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
      }

      residual = moduleSubdet == Barrel ? diffz : diffr;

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
        error2 /= (1 + drdz * drdz);
      }
      RMSE += (residual * residual) / error2;
    }

    RMSE = alpaka::math::sqrt(acc, 0.2f * RMSE);  // Divided by the degree of freedom 5.

    return RMSE;
  }

  // Pre-gate of a pLS-to-T3 link (the T3 of a pT3, the inner T3 of a pT5): radius criterion and the two pLS-to-segment
  // pointing checks, which return their dBeta.
  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool runPixelTripletDefaultAlgo(TAcc const& acc,
                                                                 ModulesConst modules,
                                                                 MiniDoubletsConst mds,
                                                                 SegmentsConst segments,
                                                                 const PixelSeedData& pixelData,
                                                                 TripletsConst triplets,
                                                                 unsigned int tripletIndex,
                                                                 float& dBetaInner,
                                                                 float& dBetaOuter,
                                                                 const float ptCut) {
    uint16_t lowerModuleIndex = triplets.lowerModuleIndices()[tripletIndex][0];
    uint16_t middleModuleIndex = triplets.lowerModuleIndices()[tripletIndex][1];
    uint16_t upperModuleIndex = triplets.lowerModuleIndices()[tripletIndex][2];

    // Cheap radius check first, before expensive tracklet compatibility checks.
    const float pixelRadius = pixelData.ptIn * kR1GeVf;
    const float pixelRadiusError = pixelData.ptErr * kR1GeVf;
    const float tripletRadius = triplets.radius()[tripletIndex];

    if (not passRadiusCriterion(acc,
                                modules,
                                pixelRadius,
                                pixelRadiusError,
                                tripletRadius,
                                lowerModuleIndex,
                                middleModuleIndex,
                                upperModuleIndex))
      return false;

    const LinkPointing inner = computeLinkPointing(acc,
                                                   modules,
                                                   mds,
                                                   segments,
                                                   pixelData,
                                                   lowerModuleIndex,
                                                   middleModuleIndex,
                                                   triplets.segmentIndices()[tripletIndex][0],
                                                   ptCut);
    dBetaInner = inner.dBeta;
    if (not passLinkPointing(inner))
      return false;

    const LinkPointing outer = computeLinkPointing(acc,
                                                   modules,
                                                   mds,
                                                   segments,
                                                   pixelData,
                                                   middleModuleIndex,
                                                   upperModuleIndex,
                                                   triplets.segmentIndices()[tripletIndex][1],
                                                   ptCut);
    dBetaOuter = outer.dBeta;
    return passLinkPointing(outer);
  }

  // The chi2s of a pLS-to-T3 pair: pLS helix (rz) and circle (rphi) vs the T3 anchors, T3 circle vs the pLS anchors.
  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void computePT3ChiSquareds(TAcc const& acc,
                                                            ModulesConst modules,
                                                            MiniDoubletsConst mds,
                                                            SegmentsConst segments,
                                                            const PixelSeedData& pixelData,
                                                            TripletsConst triplets,
                                                            unsigned int tripletIndex,
                                                            float tripletRadius,
                                                            float& rzChiSquared,
                                                            float& rPhiChiSquared,
                                                            float& rPhiChiSquaredInwards) {
    uint16_t lowerModuleIndex = triplets.lowerModuleIndices()[tripletIndex][0];
    uint16_t middleModuleIndex = triplets.lowerModuleIndices()[tripletIndex][1];
    uint16_t upperModuleIndex = triplets.lowerModuleIndices()[tripletIndex][2];

    unsigned int tripletInnerSegmentIndex = triplets.segmentIndices()[tripletIndex][0];
    unsigned int tripletOuterSegmentIndex = triplets.segmentIndices()[tripletIndex][1];

    unsigned int firstMDIndex = segments.mdIndices()[tripletInnerSegmentIndex][0];
    unsigned int secondMDIndex = segments.mdIndices()[tripletInnerSegmentIndex][1];
    unsigned int thirdMDIndex = segments.mdIndices()[tripletOuterSegmentIndex][1];

    float xs[Params_T3::kLayers] = {
        mds.anchorX()[firstMDIndex], mds.anchorX()[secondMDIndex], mds.anchorX()[thirdMDIndex]};
    float ys[Params_T3::kLayers] = {
        mds.anchorY()[firstMDIndex], mds.anchorY()[secondMDIndex], mds.anchorY()[thirdMDIndex]};

    float g = triplets.centerX()[tripletIndex];
    float f = triplets.centerY()[tripletIndex];

    uint16_t lowerModuleIndices[Params_T3::kLayers] = {lowerModuleIndex, middleModuleIndex, upperModuleIndex};

    float rts[Params_T3::kLayers] = {
        mds.anchorRt()[firstMDIndex], mds.anchorRt()[secondMDIndex], mds.anchorRt()[thirdMDIndex]};
    float zs[Params_T3::kLayers] = {
        mds.anchorZ()[firstMDIndex], mds.anchorZ()[secondMDIndex], mds.anchorZ()[thirdMDIndex]};
    float rtPix[Params_pLS::kLayers] = {pixelData.rt_InLo, pixelData.rt_InUp};
    float xPix[Params_pLS::kLayers] = {pixelData.x_InLo, pixelData.x_InUp};
    float yPix[Params_pLS::kLayers] = {pixelData.y_InLo, pixelData.y_InUp};
    float zPix[Params_pLS::kLayers] = {pixelData.z_InLo, pixelData.z_InUp};

    rzChiSquared = computePT3RZChiSquared(acc,
                                          modules,
                                          lowerModuleIndices,
                                          rtPix,
                                          xPix,
                                          yPix,
                                          zPix,
                                          rts,
                                          xs,
                                          ys,
                                          zs,
                                          pixelData.ptIn,
                                          pixelData.px,
                                          pixelData.py,
                                          pixelData.pz,
                                          pixelData.charge);

    rPhiChiSquared = computePT3RPhiChiSquared(acc,
                                              modules,
                                              lowerModuleIndices,
                                              pixelData.circleCenterX,
                                              pixelData.circleCenterY,
                                              pixelData.circleRadius,
                                              xs,
                                              ys);

    rPhiChiSquaredInwards = computePT3RPhiChiSquaredInwards(g, f, tripletRadius, xPix, yPix);
  }

  // The (pLS, T3) pairs that pass the link pre-gate, with their link network inputs (input k of pair i at
  // k * capacity + i).
  struct SelectedPT3Pairs {
    unsigned int* nSelected;
    unsigned int capacity;
    unsigned int* indices;  // pLS and T3 of pair i at 2 * i and 2 * i + 1
    float* inputs;
  };

  // Records the (pLS, T3) pairs that pass the link pre-gate with their network inputs; AddSelectedPixelTriplets runs
  // the network on them. createPixelTriplets re-runs this kernel with a larger list if more pairs pass than it holds.
  struct SelectPixelTripletsFromMap {
    ALPAKA_FN_ACC void operator()(Acc3D const& acc,
                                  ModulesConst modules,
                                  ModulesPixelConst modulesPixel,
                                  ObjectRangesConst ranges,
                                  MiniDoubletsConst mds,
                                  SegmentsConst segments,
                                  PixelSeedsConst pixelSeeds,
                                  PixelSegmentsConst pixelSegments,
                                  TripletsConst triplets,
                                  TripletsOccupancyConst tripletsOccupancy,
                                  SelectedPT3Pairs selected,
                                  unsigned int* connectedPixelSize,
                                  unsigned int* connectedPixelIndex,
                                  unsigned int nPixelSegments,
                                  HitsBaseConst hitsBase,
                                  const float ptCut) const {
      for (unsigned int i_pLS : cms::alpakatools::uniform_elements_z(acc, nPixelSegments)) {
        auto iLSModule_max = connectedPixelIndex[i_pLS] + connectedPixelSize[i_pLS];

        if (pixelSegments.isDup()[i_pLS])
          continue;
        if (pixelSegments.partOfPT5()[i_pLS])
          continue;

        // Hoist pixel segment data: loaded once per pixel segment instead of
        // redundantly through the runPixelTripletDefaultAlgo call chain.
        uint16_t pixelModuleIndex = modules.nLowerModules();
        unsigned int pixelSegmentIndex = ranges.segmentModuleIndices()[pixelModuleIndex] + i_pLS;

        PixelSeedData pixelData =
            loadPixelSeedData(acc, pixelSeeds, pixelSegments, mds, segments, pixelSegmentIndex, i_pLS);

        for (unsigned int iLSModule :
             cms::alpakatools::uniform_elements_y(acc, connectedPixelIndex[i_pLS], iLSModule_max)) {
          uint16_t tripletLowerModuleIndex =
              modulesPixel.connectedPixels()
                  [iLSModule];  //connected pixels will have the appropriate lower module index by default!
#ifdef WARNINGS
          if (tripletLowerModuleIndex >= modules.nLowerModules()) {
            printf("tripletLowerModuleIndex %d >= modules.nLowerModules %d \n",
                   tripletLowerModuleIndex,
                   modules.nLowerModules());
            continue;  //sanity check
          }
#endif
          //Removes 2S-2S :FIXME: filter these out in the pixel map
          if (modules.moduleType()[tripletLowerModuleIndex] == TwoS)
            continue;

          unsigned int nOuterTriplets = tripletsOccupancy.nTriplets()[tripletLowerModuleIndex];
          if (nOuterTriplets == 0)
            continue;

          // pT3s start from a T3 in the first or second layer
          if (modules.layers()[tripletLowerModuleIndex] != 1 and modules.layers()[tripletLowerModuleIndex] != 2)
            continue;

          //fetch the triplet
          for (unsigned int outerTripletArrayIndex : cms::alpakatools::uniform_elements_x(acc, nOuterTriplets)) {
            unsigned int outerTripletIndex =
                ranges.tripletModuleIndices()[tripletLowerModuleIndex] + outerTripletArrayIndex;
            if (modules.moduleType()[triplets.lowerModuleIndices()[outerTripletIndex][1]] == TwoS)
              continue;  //REMOVES PS-2S

            if (triplets.partOfPT5()[outerTripletIndex])
              continue;  //don't create pT3s for T3s accounted in pT5s

            // Triplets admitted only by the widened pointing bound are used only in quintuplets.
            if (triplets.flags()[outerTripletIndex] & kT3LoosePointing)
              continue;

            float dBetaInner, dBetaOuter;
            if (not runPixelTripletDefaultAlgo(
                    acc, modules, mds, segments, pixelData, triplets, outerTripletIndex, dBetaInner, dBetaOuter, ptCut))
              continue;

            const LinkTargetRecord target = loadLinkTargetT3(mds, segments, triplets, outerTripletIndex);
            const LinkHelixPoint first = linkHelixAtHit(acc, hitsBase, pixelData, target.anchorHits[0]);
            float linkInputs[dnn::pt3dnn::kInputFeatures];
            computeLinkTargetInputs(
                acc, hitsBase, triplets, pixelData, target, first, dBetaInner, dBetaOuter, linkInputs);

            const unsigned int slot = alpaka::atomicAdd(acc, selected.nSelected, 1u, alpaka::hierarchy::Blocks{});
            if (slot < selected.capacity) {
              selected.indices[2 * slot] = i_pLS;
              selected.indices[2 * slot + 1] = outerTripletIndex;
              for (unsigned int k = 0; k < dnn::pt3dnn::kInputFeatures; ++k)
                selected.inputs[k * selected.capacity + slot] = linkInputs[k];
            }
          }  // for outerTripletArrayIndex
        }  // for iLSModule < iLSModule_max
      }  // for i_pLS
    }
  };

  // Runs the link network on the selected (pLS, T3) pairs, one pair per thread, and creates the pT3s that pass the
  // working point.
  struct AddSelectedPixelTriplets {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  ModulesConst modules,
                                  ObjectRangesConst ranges,
                                  MiniDoubletsConst mds,
                                  SegmentsConst segments,
                                  PixelSeedsConst pixelSeeds,
                                  Triplets triplets,
                                  PixelTriplets pixelTriplets,
                                  SelectedPT3Pairs selected,
#ifdef CUT_VALUE_DEBUG
                                  PixelSegmentsConst pixelSegments,
#endif
                                  const unsigned int nSelected) const {
      const unsigned int pixelSegmentOffset = ranges.segmentModuleIndices()[modules.nLowerModules()];
      for (unsigned int i : cms::alpakatools::uniform_elements(acc, nSelected)) {
        const unsigned int i_pLS = selected.indices[2 * i];
        const unsigned int outerTripletIndex = selected.indices[2 * i + 1];
        float linkInputs[dnn::pt3dnn::kInputFeatures];
        for (unsigned int k = 0; k < dnn::pt3dnn::kInputFeatures; ++k)
          linkInputs[k] = selected.inputs[k * selected.capacity + i];
        const float logit = lst::pt3dnn::runInference(acc, linkInputs);

        const float pixelPt = pixelSeeds.ptIn()[i_pLS];
        const float pixelEta = pixelSeeds.eta()[i_pLS];
        if (not lst::pt3dnn::passWP<dnn::pt3dnn::pT3WP>(acc, logit, pixelPt, pixelEta))
          continue;

        const unsigned int pixelSegmentIndex = pixelSegmentOffset + i_pLS;
        const float pixelRadius = pixelPt * kR1GeVf;
        const float pixelRadiusError = pixelSeeds.ptErr()[i_pLS] * kR1GeVf;
        const float tripletRadius = triplets.radius()[outerTripletIndex];
        float rzChiSquared = 0.f, rPhiChiSquared = 0.f, rPhiChiSquaredInwards = 0.f;
#ifdef CUT_VALUE_DEBUG
        const PixelSeedData pixelData =
            loadPixelSeedData(acc, pixelSeeds, pixelSegments, mds, segments, pixelSegmentIndex, i_pLS);
        computePT3ChiSquareds(acc,
                              modules,
                              mds,
                              segments,
                              pixelData,
                              triplets,
                              outerTripletIndex,
                              tripletRadius,
                              rzChiSquared,
                              rPhiChiSquared,
                              rPhiChiSquaredInwards);
#endif
        // eta and phi at the T3 mini-doublet in the second layer (the outer one of its inner segment if it starts in
        // layer 1)
        const short layer2_adjustment =
            modules.layers()[triplets.lowerModuleIndices()[outerTripletIndex][0]] == 1 ? 1 : 0;
        float phi =
            mds.anchorPhi()[segments.mdIndices()[triplets.segmentIndices()[outerTripletIndex][0]][layer2_adjustment]];
        float eta =
            mds.anchorEta()[segments.mdIndices()[triplets.segmentIndices()[outerTripletIndex][0]][layer2_adjustment]];
        // the duplicate removal keeps the lower score, i.e. the more likely link
        float score = -logit;
        unsigned int totOccupancyPixelTriplets =
            alpaka::atomicAdd(acc, &pixelTriplets.totOccupancyPixelTriplets(), 1u, alpaka::hierarchy::Blocks{});
        if (totOccupancyPixelTriplets >= n_max_pixel_triplets) {
#ifdef WARNINGS
          printf("Pixel Triplet excess alert!\n");
#endif
        } else {
          unsigned int pixelTripletIndex =
              alpaka::atomicAdd(acc, &pixelTriplets.nPixelTriplets(), 1u, alpaka::hierarchy::Blocks{});
          addPixelTripletToMemory(modules,
                                  mds,
                                  segments,
                                  triplets,
                                  pixelTriplets,
                                  pixelSegmentIndex,
                                  outerTripletIndex,
                                  pixelRadius,
                                  tripletRadius,
                                  0.f,
                                  0.f,
                                  rPhiChiSquared,
                                  rPhiChiSquaredInwards,
                                  rzChiSquared,
                                  pixelTripletIndex,
                                  pixelPt,
                                  eta,
                                  phi,
                                  pixelEta,
                                  pixelSeeds.phi()[i_pLS],
                                  pixelRadiusError,
#ifdef CUT_VALUE_DEBUG
                                  linkInputs,
                                  logit,
#endif
                                  score);
          triplets.partOfPT3()[outerTripletIndex] = true;
        }
      }  // for i
    }
  };

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE LinkPointing computeLinkPointingPPBB(TAcc const& acc,
                                                                      ModulesConst modules,
                                                                      MiniDoubletsConst mds,
                                                                      SegmentsConst segments,
                                                                      const PixelSeedData& pixelData,
                                                                      uint16_t segmentInnerModuleIndex,
                                                                      uint16_t segmentOuterModuleIndex,
                                                                      unsigned int segmentIndex,
                                                                      unsigned int segmentMD0Index,
                                                                      unsigned int segmentMD1Index,
                                                                      const float ptCut) {
    float dPhi, betaIn, betaOut, pt_beta, zLo, zHi, zLoPointed, zHiPointed;
    LinkPointing pointing;
    pointing.defined = true;

    const float rt_InLo = pixelData.rt_InLo;
    const float rt_InUp = pixelData.rt_InUp;
    float rt_OutLo = mds.anchorRt()[segmentMD0Index];
    float rt_OutUp = mds.anchorRt()[segmentMD1Index];

    const float z_InUp = pixelData.z_InUp;
    float z_OutLo = mds.anchorZ()[segmentMD0Index];

    const float x_InLo = pixelData.x_InLo;
    const float x_InUp = pixelData.x_InUp;
    float x_OutLo = mds.anchorX()[segmentMD0Index];
    float x_OutUp = mds.anchorX()[segmentMD1Index];

    const float y_InLo = pixelData.y_InLo;
    const float y_InUp = pixelData.y_InUp;
    float y_OutLo = mds.anchorY()[segmentMD0Index];
    float y_OutUp = mds.anchorY()[segmentMD1Index];

    float rt_InOut = rt_InUp;

    float ptIn = pixelData.ptIn;
    float ptSLo = ptIn;
    float px = pixelData.px;
    float py = pixelData.py;
    float pz = pixelData.pz;
    float ptErr = pixelData.ptErr;
    float etaErr = pixelData.etaErr;
    ptSLo = alpaka::math::max(acc, ptCut, ptSLo - 10.0f * alpaka::math::max(acc, ptErr, 0.005f * ptSLo));
    ptSLo = alpaka::math::min(acc, 10.0f, ptSLo);
    float alpha1GeV_OutLo =
        alpaka::math::asin(acc, alpaka::math::min(acc, rt_OutLo * k2Rinv1GeVf / ptCut, kSinAlphaMax));
    // Outer segment beginning rt divided by inner segment beginning rt;
    const float rtRelDiff = rt_OutLo / rt_InOut - 1.f;

    // The track can bend in r-z plane slightly
    const float dzDrtScale = alpaka::math::tan(acc, alpha1GeV_OutLo) / alpha1GeV_OutLo;
    // adjust for fwd and bwd to keep zHi > zLo
    const float dzDrtScaleHi = z_InUp * rtRelDiff < 0.f ? 1.f : dzDrtScale;
    const float dzDrtScaleLo = z_InUp * rtRelDiff > 0.f ? 1.f : dzDrtScale;
    const float zpitch_InLo = 0.05f;
    bool isPLSinOT =
        pixelData.hitDetBits &
        (1 << (alpaka::math::min(acc, static_cast<unsigned int>(pixelData.nHits), kMaxPLSHitBitsInHitsSoA) - 1));
    bool isPS_OutLo = (modules.moduleType()[segmentInnerModuleIndex] == PS);
    bool isTilted_OutLo = (modules.sides()[segmentInnerModuleIndex] != Center);
    // same layer pLS is P-size, 50 um otherwise
    const float zpitch_InOut = isPLSinOT ? kPixelPSZpitch : 0.05f;
    const float zpitch_OutLo = (isPS_OutLo ? kPixelPSZpitch : kStrip2SZpitch);  // could reduce using dzdrt for tilted
    const float zGeom = zpitch_InLo + zpitch_OutLo;
    const float rGeom = zpitch_InOut + zpitch_OutLo;  // could reduce using dzdrt for tilted
    const float dLum = alpaka::math::copysign(acc, kDeltaZLum, rtRelDiff);
    // could reduce dR uncertrainty using dzdrt
    const float dRtRelZ = isTilted_OutLo ? alpaka::math::abs(acc, rGeom / rt_InOut * z_InUp) : 0.f;
    // dzDrtScale correction is only on outer end
    zHi = z_InUp + dRtRelZ + (z_InUp + dLum) * rtRelDiff * dzDrtScaleHi + (zpitch_InOut + zpitch_OutLo);
    zLo = z_InUp - dRtRelZ + (z_InUp - dLum) * rtRelDiff * dzDrtScaleLo - (zpitch_InOut + zpitch_OutLo);
    pointing.window = not((z_OutLo < zLo) || (z_OutLo > zHi));
    if (not pointing.window)
      return pointing;

    const float cosh2Eta = 1.f + (pz * pz) / (ptIn * ptIn);

    const float drt_OutLo_InUp = (rt_OutLo - rt_InUp);
    const float drt_OutLo_InUp_abs = alpaka::math::abs(acc, drt_OutLo_InUp);
    const float drt_OutLo_InUp_2 = drt_OutLo_InUp * drt_OutLo_InUp;

    const float r3_InUp = alpaka::math::sqrt(acc, z_InUp * z_InUp + rt_InUp * rt_InUp);

    float drt_InSeg = rt_InOut - rt_InLo;

    const float thetaMuls2 =
        (kMulsInGeV * kMulsInGeV) * (0.1f + 0.2f * drt_OutLo_InUp_abs / 50.f) * (r3_InUp / rt_InUp);
    const float muls2 = thetaMuls2 * 9.f / (ptCut * ptCut) * 16.f;

    const float dzDrIn = pz / ptIn;
    float dzErr = 9.f * drt_OutLo_InUp_2 * (etaErr * etaErr) * cosh2Eta;  // 3 sigma
    dzErr += isTilted_OutLo ? rGeom * rGeom * dzDrIn * dzDrIn : 0.f;      // radius err
    dzErr += muls2 * drt_OutLo_InUp_2 / 3.f * cosh2Eta;                   // multiple scattering
    dzErr += zGeom * zGeom;                                               // z err
    dzErr = alpaka::math::sqrt(acc, dzErr);

    const float dzMean =
        dzDrIn * drt_OutLo_InUp *
        (1.f + drt_OutLo_InUp_2 * k2Rinv1GeVf * k2Rinv1GeVf / ptIn / ptIn / 6.f);  // with curved path correction
    // Constructing upper and lower bound
    zLoPointed = z_InUp + dzMean - dzErr;
    zHiPointed = z_InUp + dzMean + dzErr;
    pointing.pointed = not((z_OutLo < zLoPointed) || (z_OutLo > zHiPointed));
    if (not pointing.pointed)
      return pointing;

    //no dphipos cut
    float midPointX = 0.5f * (x_InLo + x_OutLo);
    float midPointY = 0.5f * (y_InLo + y_OutLo);

    float diffX = x_OutLo - x_InLo;
    float diffY = y_OutLo - y_InLo;

    dPhi = cms::alpakatools::deltaPhi(acc, midPointX, midPointY, diffX, diffY);

    //lots of array accesses below this...

    float alpha_InLo = pixelData.alpha_InLo;
    float alpha_OutLo = __H2F(segments.dPhiChanges()[segmentIndex]);

    bool isEC_lastLayer =
        modules.subdets()[segmentOuterModuleIndex] == Endcap and modules.moduleType()[segmentOuterModuleIndex] == TwoS;

    float alpha_OutUp, alpha_OutUp_highEdge, alpha_OutUp_lowEdge;
    alpha_OutUp = cms::alpakatools::deltaPhi(acc, x_OutUp, y_OutUp, x_OutUp - x_OutLo, y_OutUp - y_OutLo);

    alpha_OutUp_highEdge = alpha_OutUp;
    alpha_OutUp_lowEdge = alpha_OutUp;

    float tl_axis_x = x_OutUp - x_InUp;
    float tl_axis_y = y_OutUp - y_InUp;
    float drt_tl_axis = alpaka::math::sqrt(acc, tl_axis_x * tl_axis_x + tl_axis_y * tl_axis_y);
    if (drt_tl_axis < 0.2f) {  // avoid very uncertain math. Sub-optimal: could change a ref point
      pointing.earlyAccept = true;
      return pointing;
    }

    float tl_axis_highEdge_x = tl_axis_x;
    float tl_axis_highEdge_y = tl_axis_y;

    float tl_axis_lowEdge_x = tl_axis_x;
    float tl_axis_lowEdge_y = tl_axis_y;

    betaIn = -cms::alpakatools::deltaPhi(acc, px, py, tl_axis_x, tl_axis_y);
    betaOut = -alpha_OutUp + cms::alpakatools::deltaPhi(acc, x_OutUp, y_OutUp, tl_axis_x, tl_axis_y);
    const float drt_tli =
        alpaka::math::sqrt(acc, (x_OutLo - x_InUp) * (x_OutLo - x_InUp) + (y_OutLo - y_InUp) * (y_OutLo - y_InUp));
    if (drt_tli < 0.1f && alpaka::math::abs(acc, betaOut) < 1e-3f) {
      // 3-point degeneracy: fix the sign of betaOut
      betaOut = alpaka::math::copysign(acc, betaOut, betaIn);
    }
    float betaOutRHmin = betaOut;
    float betaOutRHmax = betaOut;

    // outer MD strip edges (2S endcap only): anchor xy +- the module's strip half-vector
    float highEdgeX_OutUp = 0.f, highEdgeY_OutUp = 0.f, lowEdgeX_OutUp = 0.f, lowEdgeY_OutUp = 0.f;
    if (isEC_lastLayer) {
      highEdgeX_OutUp = x_OutUp + modules.edgeDx()[segmentOuterModuleIndex];
      highEdgeY_OutUp = y_OutUp + modules.edgeDy()[segmentOuterModuleIndex];
      lowEdgeX_OutUp = x_OutUp - modules.edgeDx()[segmentOuterModuleIndex];
      lowEdgeY_OutUp = y_OutUp - modules.edgeDy()[segmentOuterModuleIndex];
      alpha_OutUp_highEdge = cms::alpakatools::deltaPhi(
          acc, highEdgeX_OutUp, highEdgeY_OutUp, highEdgeX_OutUp - x_OutLo, highEdgeY_OutUp - y_OutLo);
      alpha_OutUp_lowEdge = cms::alpakatools::deltaPhi(
          acc, lowEdgeX_OutUp, lowEdgeY_OutUp, lowEdgeX_OutUp - x_OutLo, lowEdgeY_OutUp - y_OutLo);

      tl_axis_highEdge_x = highEdgeX_OutUp - x_InUp;
      tl_axis_highEdge_y = highEdgeY_OutUp - y_InUp;
      tl_axis_lowEdge_x = lowEdgeX_OutUp - x_InUp;
      tl_axis_lowEdge_y = lowEdgeY_OutUp - y_InUp;

      betaOutRHmin =
          -alpha_OutUp_highEdge +
          cms::alpakatools::deltaPhi(acc, highEdgeX_OutUp, highEdgeY_OutUp, tl_axis_highEdge_x, tl_axis_highEdge_y);
      betaOutRHmax =
          -alpha_OutUp_lowEdge +
          cms::alpakatools::deltaPhi(acc, lowEdgeX_OutUp, lowEdgeY_OutUp, tl_axis_lowEdge_x, tl_axis_lowEdge_y);
    }

    //beta computation
    //innerOuterAnchor - innerInnerAnchor
    const float rt_InSeg =
        alpaka::math::sqrt(acc, (x_InUp - x_InLo) * (x_InUp - x_InLo) + (y_InUp - y_InLo) * (y_InUp - y_InLo));

    //no betaIn cut for the pixels
    pt_beta = ptIn;

    int lIn = 0;
    int lOut = isEC_lastLayer ? 11 : 5;
    float sdOut_dr =
        alpaka::math::sqrt(acc, (x_OutUp - x_OutLo) * (x_OutUp - x_OutLo) + (y_OutUp - y_OutLo) * (y_OutUp - y_OutLo));
    float sdOut_d = rt_OutUp - rt_OutLo;
    bool useBetaInSign = drt_tl_axis < sdOut_dr && drt_tli < sdOut_dr;  // pLS ends inside the LS

    runDeltaBetaIterations(acc, betaIn, betaOut, pt_beta, rt_InSeg, sdOut_dr, drt_tl_axis, lIn, useBetaInSign);
    // wrap around pi (do for all)
    if (alpaka::math::abs(acc, betaIn) > kPi / 2.f || alpaka::math::abs(acc, betaOut) > kPi / 2.f) {
      betaIn = cms::alpakatools::reducePhiRange(acc, kPi - betaIn);
      betaOut = cms::alpakatools::reducePhiRange(acc, kPi - betaOut);
      betaOutRHmin = cms::alpakatools::reducePhiRange(acc, kPi - betaOutRHmin);
      betaOutRHmax = cms::alpakatools::reducePhiRange(acc, kPi - betaOutRHmax);
    }

    const float betaOutMMSF = (alpaka::math::abs(acc, betaOutRHmin + betaOutRHmax) > 0)
                                  ? (2.f * betaOut / alpaka::math::abs(acc, betaOutRHmin + betaOutRHmax))
                                  : 0.;
    betaOutRHmin *= betaOutMMSF;
    betaOutRHmax *= betaOutMMSF;

    float pt_beta_trunc =
        alpaka::math::min(acc, alpaka::math::abs(acc, pt_beta), kPt_betaMax);  // truncated to kPt_betaMax
    const float dBetaMuls2 = thetaMuls2 * 16.f / (pt_beta_trunc * pt_beta_trunc);
    const float alphaInAbsReg =
        alpaka::math::max(acc,
                          alpaka::math::abs(acc, alpha_InLo),
                          alpaka::math::asin(acc, alpaka::math::min(acc, rt_InUp * k2Rinv1GeVf / 3.0f, kSinAlphaMax)));
    const float alphaOutAbsReg =
        alpaka::math::max(acc,
                          alpaka::math::abs(acc, alpha_OutLo),
                          alpaka::math::asin(acc, alpaka::math::min(acc, rt_OutLo * k2Rinv1GeVf / 3.0f, kSinAlphaMax)));
    const float dBetaInLum = lIn < 11 ? 0.0f : alpaka::math::abs(acc, alphaInAbsReg * kDeltaZLum / z_InUp);
    const float dBetaOutLum = lOut < 11 ? 0.0f : alpaka::math::abs(acc, alphaOutAbsReg * kDeltaZLum / z_OutLo);
    const float dBetaLum2 = (dBetaInLum + dBetaOutLum) * (dBetaInLum + dBetaOutLum);

    const float sinDPhi = alpaka::math::sin(acc, dPhi);
    const float dBetaRIn2 = 0;  // TODO-RH

    float dBetaROut = 0;
    if (isEC_lastLayer) {
      dBetaROut = (alpaka::math::sqrt(acc, highEdgeX_OutUp * highEdgeX_OutUp + highEdgeY_OutUp * highEdgeY_OutUp) -
                   alpaka::math::sqrt(acc, lowEdgeX_OutUp * lowEdgeX_OutUp + lowEdgeY_OutUp * lowEdgeY_OutUp)) *
                  sinDPhi / drt_tl_axis;
    }

    const float dBetaROut2 = dBetaROut * dBetaROut;

    const float dBetaRes = 0.02f / alpaka::math::min(acc, alpaka::math::min(acc, sdOut_d, drt_InSeg), drt_tl_axis);
    const float dBetaCut2 = (dBetaRes * dBetaRes * 2.0f + dBetaMuls2 + dBetaLum2 + dBetaRIn2 + dBetaROut2 +
                             0.25f * (betaOutRHmin - betaOutRHmax) * (betaOutRHmin - betaOutRHmax));
    pointing.dBeta = betaIn - betaOut;
    pointing.dBetaCut2 = dBetaCut2;
    return pointing;
  }

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE LinkPointing computeLinkPointingPPEE(TAcc const& acc,
                                                                      ModulesConst modules,
                                                                      MiniDoubletsConst mds,
                                                                      SegmentsConst segments,
                                                                      const PixelSeedData& pixelData,
                                                                      uint16_t segmentInnerModuleIndex,
                                                                      uint16_t segmentOuterModuleIndex,
                                                                      unsigned int segmentIndex,
                                                                      unsigned int segmentMD0Index,
                                                                      unsigned int segmentMD1Index,
                                                                      const float ptCut) {
    float dPhi, betaIn, betaOut, pt_beta, rtLo, rtHi;
    LinkPointing pointing;

    bool isPS_OutLo = (modules.moduleType()[segmentInnerModuleIndex] == PS);

    const float z_InUp = pixelData.z_InUp;
    float z_OutLo = mds.anchorZ()[segmentMD0Index];

    if (z_InUp * z_OutLo <= 0)
      return pointing;
    pointing.defined = true;

    const float rt_InLo = pixelData.rt_InLo;
    const float rt_InUp = pixelData.rt_InUp;
    float rt_OutLo = mds.anchorRt()[segmentMD0Index];
    float rt_OutUp = mds.anchorRt()[segmentMD1Index];

    const float x_InLo = pixelData.x_InLo;
    const float x_InUp = pixelData.x_InUp;
    float x_OutLo = mds.anchorX()[segmentMD0Index];
    float x_OutUp = mds.anchorX()[segmentMD1Index];

    const float y_InLo = pixelData.y_InLo;
    const float y_InUp = pixelData.y_InUp;
    float y_OutLo = mds.anchorY()[segmentMD0Index];
    float y_OutUp = mds.anchorY()[segmentMD1Index];

    float ptIn = pixelData.ptIn;
    float ptSLo = ptIn;
    float px = pixelData.px;
    float py = pixelData.py;
    float pz = pixelData.pz;
    float ptErr = pixelData.ptErr;
    float etaErr = pixelData.etaErr;

    ptSLo = alpaka::math::max(acc, ptCut, ptSLo - 10.0f * alpaka::math::max(acc, ptErr, 0.005f * ptSLo));
    ptSLo = alpaka::math::min(acc, 10.0f, ptSLo);

    const float zpitch_InLo = 0.05f;
    const float zpitch_OutLo = (isPS_OutLo ? kPixelPSZpitch : kStrip2SZpitch);
    const float zGeom = zpitch_InLo + zpitch_OutLo;

    const float slope = alpaka::math::asin(acc, alpaka::math::min(acc, rt_OutLo * k2Rinv1GeVf / ptCut, kSinAlphaMax));
    const float dzDrtScale = slope / alpaka::math::tan(acc, slope);  // account for a bend in r-z
    const bool signZProd = (z_InUp < 0) ^ (z_OutLo < z_InUp);
    const float dzDrtScaleLo = signZProd ? dzDrtScale : 1.f;
    const float dzDrtScaleHi = signZProd ? 1.f : dzDrtScale;

    const float dLum = alpaka::math::copysign(acc, kDeltaZLum + zGeom, z_OutLo - z_InUp);
    bool isInnerMDPS = modules.moduleType()[segmentInnerModuleIndex] == PS;

    //FIXME: make this chosen by configuration for lay11,12 full PS
    const float rtGeom1 = isInnerMDPS ? kPixelPSZpitch : kStrip2SZpitch;
    const float zGeom1 = alpaka::math::copysign(acc, zGeom, z_InUp);  //used in B-E region
    //slope correction only on the lower end
    rtLo = rt_InUp * (1.f + (z_OutLo - z_InUp - zGeom1) / (z_InUp + dLum) * dzDrtScaleLo) - rtGeom1;
    rtHi = rt_InUp * (1.f + (z_OutLo - z_InUp + zGeom1) / (z_InUp - dLum) * dzDrtScaleHi) + rtGeom1;

    pointing.window = not((rt_OutLo < rtLo) || (rt_OutLo > rtHi));
    if (not pointing.window)
      return pointing;

    const float dzOutIn = z_OutLo - z_InUp;
    const float cosh2Eta = 1.f + (pz * pz) / (ptIn * ptIn);
    const float multDzDr2 = (dzOutIn * dzOutIn) * cosh2Eta / ((cosh2Eta - 1.f) * (cosh2Eta - 1.f));
    const float r3_InUp = alpaka::math::sqrt(acc, z_InUp * z_InUp + rt_InUp * rt_InUp);
    const float drt_OutLo_InUp = (rt_OutLo - rt_InUp);  // drOutIn
    const float thetaMuls2 =
        (kMulsInGeV * kMulsInGeV) * (0.1f + 0.2f * alpaka::math::abs(acc, drt_OutLo_InUp) / 50.f) * (r3_InUp / rt_InUp);
    const float muls2 = thetaMuls2 * 9.f / (ptCut * ptCut) * 16.f;

    float drtErr = (etaErr * etaErr) * multDzDr2;
    drtErr += 0.03f * 0.03f;  // Approximately account for IT module size
    drtErr *= 9.f;            // 3 sigma
    drtErr += muls2 * multDzDr2 / 3.f * cosh2Eta;
    drtErr = alpaka::math::sqrt(acc, drtErr);
    const float drtDzIn = ptIn / pz;

    const float rtWindow = drtErr + rtGeom1;
    const float drtMean = drtDzIn * dzOutIn *
                          (1.f - drt_OutLo_InUp * drt_OutLo_InUp * 4 * k2Rinv1GeVf * k2Rinv1GeVf / ptIn / ptIn /
                                     24.f);  // with curved path correction
    const float rtLo_point = rt_InUp + drtMean - rtWindow;
    const float rtHi_point = rt_InUp + drtMean + rtWindow;

    pointing.pointed = not((rt_OutLo < rtLo_point) || (rt_OutLo > rtHi_point));
    if (not pointing.pointed)
      return pointing;

    float midPointX = 0.5f * (x_InLo + x_OutLo);
    float midPointY = 0.5f * (y_InLo + y_OutLo);

    float diffX = x_OutLo - x_InLo;
    float diffY = y_OutLo - y_InLo;

    dPhi = cms::alpakatools::deltaPhi(acc, midPointX, midPointY, diffX, diffY);

    float alpha_InLo = pixelData.alpha_InLo;
    float alpha_OutLo = __H2F(segments.dPhiChanges()[segmentIndex]);

    bool isEC_lastLayer =
        modules.subdets()[segmentOuterModuleIndex] == Endcap and modules.moduleType()[segmentOuterModuleIndex] == TwoS;

    float alpha_OutUp, alpha_OutUp_highEdge, alpha_OutUp_lowEdge;

    alpha_OutUp = cms::alpakatools::deltaPhi(acc, x_OutUp, y_OutUp, x_OutUp - x_OutLo, y_OutUp - y_OutLo);
    alpha_OutUp_highEdge = alpha_OutUp;
    alpha_OutUp_lowEdge = alpha_OutUp;

    float tl_axis_x = x_OutUp - x_InUp;
    float tl_axis_y = y_OutUp - y_InUp;
    float drt_tl_axis = alpaka::math::sqrt(acc, tl_axis_x * tl_axis_x + tl_axis_y * tl_axis_y);
    if (drt_tl_axis < 0.2f) {  // avoid very uncertain math. Sub-optimal: could change a ref point
      pointing.earlyAccept = true;
      return pointing;
    }

    float tl_axis_highEdge_x = tl_axis_x;
    float tl_axis_highEdge_y = tl_axis_y;

    float tl_axis_lowEdge_x = tl_axis_x;
    float tl_axis_lowEdge_y = tl_axis_y;

    betaIn = -cms::alpakatools::deltaPhi(acc, px, py, tl_axis_x, tl_axis_y);
    betaOut = -alpha_OutUp + cms::alpakatools::deltaPhi(acc, x_OutUp, y_OutUp, tl_axis_x, tl_axis_y);
    const float drt_tli =
        alpaka::math::sqrt(acc, (x_OutLo - x_InUp) * (x_OutLo - x_InUp) + (y_OutLo - y_InUp) * (y_OutLo - y_InUp));
    if (drt_tli < 0.1f && alpaka::math::abs(acc, betaOut) < 1e-3f) {
      // 3-point degeneracy: fix the sign of betaOut
      betaOut = alpaka::math::copysign(acc, betaOut, betaIn);
    }
    float betaOutRHmin = betaOut;
    float betaOutRHmax = betaOut;

    // outer MD strip edges (2S endcap only): anchor xy +- the module's strip half-vector
    float highEdgeX_OutUp = 0.f, highEdgeY_OutUp = 0.f, lowEdgeX_OutUp = 0.f, lowEdgeY_OutUp = 0.f;
    if (isEC_lastLayer) {
      highEdgeX_OutUp = x_OutUp + modules.edgeDx()[segmentOuterModuleIndex];
      highEdgeY_OutUp = y_OutUp + modules.edgeDy()[segmentOuterModuleIndex];
      lowEdgeX_OutUp = x_OutUp - modules.edgeDx()[segmentOuterModuleIndex];
      lowEdgeY_OutUp = y_OutUp - modules.edgeDy()[segmentOuterModuleIndex];
      alpha_OutUp_highEdge = cms::alpakatools::deltaPhi(
          acc, highEdgeX_OutUp, highEdgeY_OutUp, highEdgeX_OutUp - x_OutLo, highEdgeY_OutUp - y_OutLo);
      alpha_OutUp_lowEdge = cms::alpakatools::deltaPhi(
          acc, lowEdgeX_OutUp, lowEdgeY_OutUp, lowEdgeX_OutUp - x_OutLo, lowEdgeY_OutUp - y_OutLo);

      tl_axis_highEdge_x = highEdgeX_OutUp - x_InUp;
      tl_axis_highEdge_y = highEdgeY_OutUp - y_InUp;
      tl_axis_lowEdge_x = lowEdgeX_OutUp - x_InUp;
      tl_axis_lowEdge_y = lowEdgeY_OutUp - y_InUp;

      betaOutRHmin =
          -alpha_OutUp_highEdge +
          cms::alpakatools::deltaPhi(acc, highEdgeX_OutUp, highEdgeY_OutUp, tl_axis_highEdge_x, tl_axis_highEdge_y);
      betaOutRHmax =
          -alpha_OutUp_lowEdge +
          cms::alpakatools::deltaPhi(acc, lowEdgeX_OutUp, lowEdgeY_OutUp, tl_axis_lowEdge_x, tl_axis_lowEdge_y);
    }

    //beta computation
    //no betaIn cut for the pixels
    const float rt_InSeg =
        alpaka::math::sqrt(acc, (x_InUp - x_InLo) * (x_InUp - x_InLo) + (y_InUp - y_InLo) * (y_InUp - y_InLo));

    pt_beta = ptIn;

    int lIn = 0;
    int lOut = isEC_lastLayer ? 11 : 5;
    float sdOut_dr =
        alpaka::math::sqrt(acc, (x_OutUp - x_OutLo) * (x_OutUp - x_OutLo) + (y_OutUp - y_OutLo) * (y_OutUp - y_OutLo));
    float sdOut_d = rt_OutUp - rt_OutLo;
    bool useBetaInSign = drt_tl_axis < sdOut_dr && drt_tli < sdOut_dr;  // pLS ends inside the LS

    runDeltaBetaIterations(acc, betaIn, betaOut, pt_beta, rt_InSeg, sdOut_dr, drt_tl_axis, lIn, useBetaInSign);
    // wrap around pi (do for all)
    if (alpaka::math::abs(acc, betaIn) > kPi / 2.f || alpaka::math::abs(acc, betaOut) > kPi / 2.f) {
      betaIn = cms::alpakatools::reducePhiRange(acc, kPi - betaIn);
      betaOut = cms::alpakatools::reducePhiRange(acc, kPi - betaOut);
      betaOutRHmin = cms::alpakatools::reducePhiRange(acc, kPi - betaOutRHmin);
      betaOutRHmax = cms::alpakatools::reducePhiRange(acc, kPi - betaOutRHmax);
    }

    const float betaOutMMSF = (alpaka::math::abs(acc, betaOutRHmin + betaOutRHmax) > 0)
                                  ? (2.f * betaOut / alpaka::math::abs(acc, betaOutRHmin + betaOutRHmax))
                                  : 0.;
    betaOutRHmin *= betaOutMMSF;
    betaOutRHmax *= betaOutMMSF;

    float pt_beta_trunc = alpaka::math::min(
        acc, alpaka::math::abs(acc, pt_beta), kPt_betaMax);  //need to confirm the range-out value of 7 GeV
    const float dBetaMuls2 = thetaMuls2 * 16.f / (pt_beta_trunc * pt_beta_trunc);

    const float alphaInAbsReg =
        alpaka::math::max(acc,
                          alpaka::math::abs(acc, alpha_InLo),
                          alpaka::math::asin(acc, alpaka::math::min(acc, rt_InUp * k2Rinv1GeVf / 3.0f, kSinAlphaMax)));
    const float alphaOutAbsReg =
        alpaka::math::max(acc,
                          alpaka::math::abs(acc, alpha_OutLo),
                          alpaka::math::asin(acc, alpaka::math::min(acc, rt_OutLo * k2Rinv1GeVf / 3.0f, kSinAlphaMax)));
    const float dBetaInLum = lIn < 11 ? 0.0f : alpaka::math::abs(acc, alphaInAbsReg * kDeltaZLum / z_InUp);
    const float dBetaOutLum = lOut < 11 ? 0.0f : alpaka::math::abs(acc, alphaOutAbsReg * kDeltaZLum / z_OutLo);
    const float dBetaLum2 = (dBetaInLum + dBetaOutLum) * (dBetaInLum + dBetaOutLum);

    const float sinDPhi = alpaka::math::sin(acc, dPhi);
    const float dBetaRIn2 = 0;  // TODO-RH

    float dBetaROut = 0;
    if (isEC_lastLayer) {
      dBetaROut = (alpaka::math::sqrt(acc, highEdgeX_OutUp * highEdgeX_OutUp + highEdgeY_OutUp * highEdgeY_OutUp) -
                   alpaka::math::sqrt(acc, lowEdgeX_OutUp * lowEdgeX_OutUp + lowEdgeY_OutUp * lowEdgeY_OutUp)) *
                  sinDPhi / drt_tl_axis;
    }

    const float dBetaROut2 = dBetaROut * dBetaROut;

    float drt_InSeg = rt_InUp - rt_InLo;

    const float dBetaRes = 0.02f / alpaka::math::min(acc, alpaka::math::min(acc, sdOut_d, drt_InSeg), drt_tl_axis);
    const float dBetaCut2 = (dBetaRes * dBetaRes * 2.0f + dBetaMuls2 + dBetaLum2 + dBetaRIn2 + dBetaROut2 +
                             0.25f * (betaOutRHmin - betaOutRHmax) * (betaOutRHmin - betaOutRHmax));
    pointing.dBeta = betaIn - betaOut;
    pointing.dBetaCut2 = dBetaCut2;
    return pointing;
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst
#endif
