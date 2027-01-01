#ifndef RecoTracker_LSTCore_src_alpaka_Segment_h
#define RecoTracker_LSTCore_src_alpaka_Segment_h

#include <limits>
#include <type_traits>

#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "FWCore/Utilities/interface/CMSUnrollLoop.h"

#include "RecoTracker/LSTCore/interface/alpaka/Common.h"
#include "RecoTracker/LSTCore/interface/SegmentsSoA.h"
#include "RecoTracker/LSTCore/interface/alpaka/SegmentsDeviceCollection.h"
#include "RecoTracker/LSTCore/interface/PixelSegmentsSoA.h"
#include "RecoTracker/LSTCore/interface/ModulesSoA.h"
#include "RecoTracker/LSTCore/interface/HitsSoA.h"
#include "RecoTracker/LSTCore/interface/MiniDoubletsSoA.h"
#include "RecoTracker/LSTCore/interface/EndcapGeometry.h"
#include "RecoTracker/LSTCore/interface/ObjectRangesSoA.h"

#include "MiniDoublet.h"
#include "NeuralNetwork.h"
#include "TrackGeometry.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::lst {

  // Largest chi2 of the direction test of a segment, the square of three and a half standard deviations.
  HOST_DEVICE_CONSTANT float kMaxSegmentChi2 = 12.25f;
  // A segment may bend like a track with this fraction of the pT cut.
  HOST_DEVICE_CONSTANT float kSegmentPtMargin = 0.85f;

  // Pre-loaded module data for segment creation, eliminating redundant SoA lookups
  // in inner loops. Populated once per module (outer/middle loop level).
  struct ModuleSegData {
    SensorFrame frame;
    float stripX, stripY, stripZ;  // half of a strip or macro-pixel of the anchor hit, stripZ for z > 0
    float hitVariance;
    float sdMuls;  // kMiniMulsPtScale[layer - 1] * 3 / ptCut

    short subdet;
    short layer;

    bool isTilted;
  };

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE ModuleSegData
  loadModuleSegData(TAcc const& acc, ModulesConst modules, uint16_t moduleIndex, const float ptCut) {
    ModuleSegData mod;
    mod.subdet = modules.subdets()[moduleIndex];
    mod.layer = modules.layers()[moduleIndex];
    mod.isTilted = (mod.subdet == Barrel and modules.sides()[moduleIndex] != Center);
    mod.sdMuls = (mod.subdet == Barrel ? kMiniMulsPtScaleBarrel : kMiniMulsPtScaleEndcap)[mod.layer - 1] * 3.f / ptCut;
    mod.frame = sensorFrame(acc, modules, moduleIndex);
    const bool is2S = modules.moduleType()[moduleIndex] == TwoS;
    mod.hitVariance = cellVariance(is2S ? kWidth2S : kWidthPS);
    mod.stripX = modules.edgeDx()[moduleIndex];
    mod.stripY = modules.edgeDy()[moduleIndex];
    mod.stripZ = 0.f;
    if (mod.subdet == Barrel) {
      const float drdz = mod.frame.nzAbs;
      mod.stripZ = 0.5f * (is2S ? kStrip2SZpitch : kPixelPSZpitch);
      if (mod.isTilted)  // the strips lean towards the beam line with growing |z|
        mod.stripZ /= -alpaka::math::sqrt(acc, 1.f + drdz * drdz);
    }
    return mod;
  }

  // chi2 of the directions of the two mini-doublets of a segment. The tangents of a circle at both ends of a chord turn
  // away from it by the same angle to opposite sides, and the angle is limited by the pT cut. The track direction at a
  // mini-doublet lies in the plane through its two hits along the strips.
  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE float segmentChi2(TAcc const& acc,
                                                   ModuleSegData const& innerMod,
                                                   ModuleSegData const& outerMod,
                                                   MiniDoubletsConst mds,
                                                   MiniDoubletsBuildConst mdsBuild,
                                                   const unsigned int innerMDIndex,
                                                   const unsigned int outerMDIndex,
                                                   const float ptCut) {
    const ModuleSegData* const mods[2] = {&innerMod, &outerMod};
    const unsigned int mdIndices[2] = {innerMDIndex, outerMDIndex};
    float chordX = mds.anchorX()[outerMDIndex] - mds.anchorX()[innerMDIndex];
    float chordY = mds.anchorY()[outerMDIndex] - mds.anchorY()[innerMDIndex];
    const float invLength = 1.f / alpaka::math::sqrt(acc, chordX * chordX + chordY * chordY);
    chordX *= invLength;
    chordY *= invLength;
    const float cotTheta = (mds.anchorZ()[outerMDIndex] - mds.anchorZ()[innerMDIndex]) * invLength;

    // Half of the strip of each anchor along the chord, across it and along z.
    float along[2], across[2], stripZ[2];
    for (int i : {0, 1}) {
      along[i] = chordX * mods[i]->stripX + chordY * mods[i]->stripY;
      across[i] = chordX * mods[i]->stripY - chordY * mods[i]->stripX;
      stripZ[i] = mods[i]->isTilted && mds.anchorZ()[mdIndices[i]] < 0.f ? -mods[i]->stripZ : mods[i]->stripZ;
    }

    float sine[2], variance[2];  // of the angle between the track and the chord at each mini-doublet
    for (int i : {0, 1}) {
      const unsigned int md = mdIndices[i];
      const SensorFrame& frame = mods[i]->frame;
      const float px = mdsBuild.planeX()[md], py = mdsBuild.planeY()[md], pz = mdsBuild.planeZ()[md];
      // The unit tangent t of the track fulfills t * p = tDotP in the transverse plane.
      const float tDotP = -pz * cotTheta;
      const float p2 = px * px + py * py;
      const float root2 = p2 - tDotP * tDotP;
      if (!(root2 > 0.f))  // no direction in the plane fits, or NaN
        return std::numeric_limits<float>::infinity();
      const float cross = chordX * py - chordY * px;
      const float root = cross < 0.f ? alpaka::math::sqrt(acc, root2) : -alpaka::math::sqrt(acc, root2);
      sine[i] = (tDotP * cross + root * (chordX * px + chordY * py)) / p2;
      const float tx = (tDotP * px - root * py) / p2;
      const float ty = (tDotP * py + root * px) / p2;
      const float normal = tx * frame.nx + ty * frame.ny + cotTheta * frame.nz(mds.anchorZ()[md]);
      // Two clusters that differ by more than one strip: one of them is wrong by about half of the difference.
      const int extra = alpaka::math::abs(acc, int(mds.clustSize()[md][0]) - int(mds.clustSize()[md][1]));
      variance[i] = mods[i]->hitVariance * (2.f + (extra > 1 ? 3.f * extra * extra : 0.f)) * normal * normal / root2;
      for (int j : {0, 1}) {  // an anchor that moves along its strip turns the track at the mini-doublet and the chord
        const float shift = ((tDotP * along[j] + pz * stripZ[j]) / root - across[j]) * invLength;
        variance[i] += shift * shift / 3.f;
      }
    }
    const float sum = sine[0] + sine[1];
    const float sumVariance = variance[0] + variance[1];
    const float turn = (variance[0] * sine[1] - variance[1] * sine[0]) / sumVariance;
    const float maxTurn = k2Rinv1GeVf / (invLength * ptCut * kSegmentPtMargin);
    const float excess = alpaka::math::max(acc, alpaka::math::abs(acc, turn) - maxTurn, 0.f);
    return sum * sum / sumVariance + excess * excess * sumVariance / (variance[0] * variance[1]);
  }

  ALPAKA_FN_ACC ALPAKA_FN_INLINE void addSegmentToMemory(Segments segments,
                                                         unsigned int lowerMDIndex,
                                                         unsigned int upperMDIndex,
                                                         uint16_t outerLowerModuleIndex,
                                                         float dPhiChange,
#ifdef CUT_VALUE_DEBUG
                                                         float dPhi,
                                                         float zHi,
                                                         float zLo,
                                                         float rtHi,
                                                         float rtLo,
                                                         float chi2,
#endif
                                                         unsigned int idx) {
    segments.mdIndices()[idx][0] = lowerMDIndex;
    segments.mdIndices()[idx][1] = upperMDIndex;
    segments.outerLowerModuleIndices()[idx] = outerLowerModuleIndex;

    segments.dPhiChanges()[idx] = __F2H(dPhiChange);
#ifdef CUT_VALUE_DEBUG
    segments.dPhis()[idx] = __F2H(dPhi);
    segments.zHis()[idx] = __F2H(zHi);
    segments.zLos()[idx] = __F2H(zLo);
    segments.rtHis()[idx] = __F2H(rtHi);
    segments.rtLos()[idx] = __F2H(rtLo);
    segments.chi2s()[idx] = __F2H(chi2);
#endif
  }

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void addPixelSegmentToMemory(TAcc const& acc,
                                                              Segments segments,
                                                              PixelSegments pixelSegments,
                                                              PixelSeedsConst pixelSeeds,
                                                              MiniDoubletsConst mds,
                                                              unsigned int innerMDIndex,
                                                              unsigned int outerMDIndex,
                                                              uint16_t pixelModuleIndex,
                                                              const Params_pLS::ArrayUxHits& hitIdxs,
                                                              unsigned int idx,
                                                              unsigned int pixelSegmentArrayIndex,
                                                              float score) {
    segments.mdIndices()[idx][0] = innerMDIndex;
    segments.mdIndices()[idx][1] = outerMDIndex;
    segments.outerLowerModuleIndices()[idx] = pixelModuleIndex;

    pixelSegments.isDup()[pixelSegmentArrayIndex] = false;
    pixelSegments.partOfPT5()[pixelSegmentArrayIndex] = false;
    pixelSegments.score()[pixelSegmentArrayIndex] = score;
    pixelSegments.pLSHitsIdxs()[pixelSegmentArrayIndex] = hitIdxs;

    //computing circle parameters
    /*
    The two anchor hits are r3PCA and r3LH. p3PCA pt, eta, phi is hitIndex1 x, y, z
    */
    float circleRadius = mds.outerX()[innerMDIndex] / (2 * k2Rinv1GeVf);
    float circlePhi = mds.outerZ()[innerMDIndex];
    float candidateCenterXs[] = {mds.anchorX()[innerMDIndex] + circleRadius * alpaka::math::sin(acc, circlePhi),
                                 mds.anchorX()[innerMDIndex] - circleRadius * alpaka::math::sin(acc, circlePhi)};
    float candidateCenterYs[] = {mds.anchorY()[innerMDIndex] - circleRadius * alpaka::math::cos(acc, circlePhi),
                                 mds.anchorY()[innerMDIndex] + circleRadius * alpaka::math::cos(acc, circlePhi)};

    //check which of the circles can accommodate r3LH better (we won't get perfect agreement)
    float bestChiSquared = std::numeric_limits<float>::infinity();
    float chiSquared;
    size_t bestIndex;
    for (size_t i = 0; i < 2; i++) {
      chiSquared = alpaka::math::abs(acc,
                                     alpaka::math::sqrt(acc,
                                                        (mds.anchorX()[outerMDIndex] - candidateCenterXs[i]) *
                                                                (mds.anchorX()[outerMDIndex] - candidateCenterXs[i]) +
                                                            (mds.anchorY()[outerMDIndex] - candidateCenterYs[i]) *
                                                                (mds.anchorY()[outerMDIndex] - candidateCenterYs[i])) -
                                         circleRadius);
      if (chiSquared < bestChiSquared) {
        bestChiSquared = chiSquared;
        bestIndex = i;
      }
    }
    pixelSegments.circleCenterX()[pixelSegmentArrayIndex] = candidateCenterXs[bestIndex];
    pixelSegments.circleCenterY()[pixelSegmentArrayIndex] = candidateCenterYs[bestIndex];
    pixelSegments.circleRadius()[pixelSegmentArrayIndex] = circleRadius;

    float plsEmbed[Params_pLS::kEmbed];
    plsembdnn::runEmbed(acc,
                        pixelSeeds.eta()[pixelSegmentArrayIndex],
                        pixelSeeds.etaErr()[pixelSegmentArrayIndex],
                        pixelSeeds.phi()[pixelSegmentArrayIndex],
                        pixelSegments.circleCenterX()[pixelSegmentArrayIndex],
                        pixelSegments.circleCenterY()[pixelSegmentArrayIndex],
                        pixelSegments.circleRadius()[pixelSegmentArrayIndex],
                        pixelSeeds.ptIn()[pixelSegmentArrayIndex],
                        pixelSeeds.ptErr()[pixelSegmentArrayIndex],
                        static_cast<bool>(pixelSeeds.isQuad()[pixelSegmentArrayIndex]),
                        plsEmbed);

    CMS_UNROLL_LOOP for (unsigned k = 0; k < Params_pLS::kEmbed; ++k) {
      pixelSegments.plsEmbed()[pixelSegmentArrayIndex][k] = plsEmbed[k];
    }
  }

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool passDeltaPhiCutsBarrel(TAcc const& acc,
                                                             MiniDoubletsConst mds,
                                                             unsigned int innerMD,
                                                             unsigned int outerMD,
                                                             const float xIn,
                                                             const float yIn,
                                                             const float xOut,
                                                             const float yOut,
                                                             const float rtIn,
                                                             const float rtOut,
                                                             const float sdSlopeSin,
                                                             const float sdMulsAndPVoff,
                                                             const float sdCut,
                                                             float& dPhi) {
    // Loose sin^2-based pre-check for dPhi using x/y coordinates directly,
    // avoiding anchorPhi SoA reads + reducePhiRange for pairs that clearly fail.
    //
    // Check: |sin(dPhi)| < L where L = sdSlopeSin + sdMulsAndPVoff (looseCutDPhi).
    // This is strictly looser than |dPhi| < sdCut because L = s + M >= sin(asin(s) + M)
    // = sin(sdCut), provable via f(M) = s+M - sin(asin(s)+M), f(0)=0, f'(M)=1-cos(...)>=0.
    // Using Lagrange identity (cross^2+dot^2 = rtIn^2*rtOut^2): |cross| >= L*rtIn*rtOut.
    const float crossDPhi = xIn * yOut - xOut * yIn;
    const float dotDPhi = xIn * xOut + yIn * yOut;
    if (dotDPhi <= 0.f)
      return false;
    // Lagrange identity: crossDPhi^2 + dotDPhi^2 = rtIn^2 * rtOut^2
    const float looseCutDPhi = sdSlopeSin + sdMulsAndPVoff;
    if (alpaka::math::abs(acc, crossDPhi) >= looseCutDPhi * rtIn * rtOut)
      return false;

    dPhi = cms::alpakatools::reducePhiRange(acc, mds.anchorPhi()[outerMD] - mds.anchorPhi()[innerMD]);

    return alpaka::math::abs(acc, dPhi) <= sdCut;
  }

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool passDeltaPhiCutsEndcap(TAcc const& acc,
                                                             MiniDoubletsConst mds,
                                                             unsigned int innerMD,
                                                             unsigned int outerMD,
                                                             const float xIn,
                                                             const float yIn,
                                                             const float xOut,
                                                             const float yOut,
                                                             const float rtIn,
                                                             const float rtOut,
                                                             const float sdSlopeSin,
                                                             float& dPhi,
                                                             const float sdSlope) {
    // Phi pre-check: tan^2(dPhi) > tan^2(sdSlope) implies |dPhi| > sdSlope.
    // Using Lagrange identity: cross^2 + dot^2 = rtIn^2 * rtOut^2, so
    // |cross|/sqrt(cross^2+dot^2) > sdSlopeSin simplifies to |cross| > sdSlopeSin * rtIn * rtOut.
    const float crossDPhi = xIn * yOut - xOut * yIn;
    const float dotDPhi = xIn * xOut + yIn * yOut;
    if (dotDPhi <= 0.f || alpaka::math::abs(acc, crossDPhi) > sdSlopeSin * rtIn * rtOut)
      return false;

    dPhi = cms::alpakatools::reducePhiRange(acc, mds.anchorPhi()[outerMD] - mds.anchorPhi()[innerMD]);

    return alpaka::math::abs(acc, dPhi) <= sdSlope;
  }

  // Stored payload of a barrel-barrel segment; shared by the algorithm and FillCompactSegments.
  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE float segmentDPhiChangeBarrel(
      TAcc const& acc, MiniDoubletsConst mds, unsigned int innerMDIndex, float xIn, float yIn, float xOut, float yOut) {
    return cms::alpakatools::reducePhiRange(
        acc, cms::alpakatools::phi(acc, xOut - xIn, yOut - yIn) - mds.anchorPhi()[innerMDIndex]);
  }

  // Stored payload of an endcap segment from its dPhi; shared by the algorithm and FillCompactSegments.
  ALPAKA_FN_ACC ALPAKA_FN_INLINE float segmentDPhiChangeEndcap(float zIn, float zOut, float dPhi) {
    const float dzFrac = (zOut - zIn) / zIn;
    return dPhi / dzFrac * (1.f + dzFrac);
  }

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool runSegmentDefaultAlgoBarrel(TAcc const& acc,
                                                                  ModuleSegData const& innerMod,
                                                                  ModuleSegData const& outerMod,
                                                                  MiniDoubletsConst mds,
                                                                  MiniDoubletsBuildConst mdsBuild,
                                                                  unsigned int innerMDIndex,
                                                                  unsigned int outerMDIndex,
                                                                  float& dPhi,
#ifdef CUT_VALUE_DEBUG
                                                                  float& chi2,
                                                                  float& zLo,
                                                                  float& zHi,
#endif
                                                                  const float ptCut) {
#ifndef CUT_VALUE_DEBUG
    float chi2;
    float zLo, zHi;
#endif
    float xIn, yIn, zIn, rtIn, xOut, yOut, zOut, rtOut;

    xIn = mds.anchorX()[innerMDIndex];
    yIn = mds.anchorY()[innerMDIndex];
    zIn = mds.anchorZ()[innerMDIndex];
    rtIn = mds.anchorRt()[innerMDIndex];

    xOut = mds.anchorX()[outerMDIndex];
    yOut = mds.anchorY()[outerMDIndex];
    zOut = mds.anchorZ()[outerMDIndex];
    rtOut = mds.anchorRt()[outerMDIndex];

    const float sdSlopeSin = alpaka::math::min(acc, rtOut * k2Rinv1GeVf / ptCut, kSinAlphaMax);
    float sdSlope = alpaka::math::asin(acc, sdSlopeSin);
    // Exact: tan(asin(s))/asin(s) = s/(asin(s)*sqrt(1-s^2)), eliminates tan call
    float dzDrtScale = sdSlopeSin / (sdSlope * alpaka::math::sqrt(acc, 1.f - sdSlopeSin * sdSlopeSin));

    const float zGeom = innerMod.layer <= 2 ? 2.f * kPixelPSZpitch : 2.f * kStrip2SZpitch;

    //slope-correction only on outer end
    zLo = zIn + (zIn - kDeltaZLum) * (rtOut / rtIn - 1.f) * (zIn > 0.f ? 1.f : dzDrtScale) - zGeom;
    zHi = zIn + (zIn + kDeltaZLum) * (rtOut / rtIn - 1.f) * (zIn < 0.f ? 1.f : dzDrtScale) + zGeom;

    if ((zOut < zLo) || (zOut > zHi))
      return false;

    const float sdPVoff = 0.1f / rtOut;
    const float sdMulsAndPVoff = alpaka::math::sqrt(acc, innerMod.sdMuls * innerMod.sdMuls + sdPVoff * sdPVoff);
    const float sdCut = sdSlope + sdMulsAndPVoff;

    if (!passDeltaPhiCutsBarrel(acc,
                                mds,
                                innerMDIndex,
                                outerMDIndex,
                                xIn,
                                yIn,
                                xOut,
                                yOut,
                                rtIn,
                                rtOut,
                                sdSlopeSin,
                                sdMulsAndPVoff,
                                sdCut,
                                dPhi))
      return false;

    chi2 = segmentChi2(acc, innerMod, outerMod, mds, mdsBuild, innerMDIndex, outerMDIndex, ptCut);
    return chi2 < kMaxSegmentChi2;
  }

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool runSegmentDefaultAlgoEndcap(TAcc const& acc,
                                                                  ModuleSegData const& innerMod,
                                                                  ModuleSegData const& outerMod,
                                                                  MiniDoubletsConst mds,
                                                                  MiniDoubletsBuildConst mdsBuild,
                                                                  unsigned int innerMDIndex,
                                                                  unsigned int outerMDIndex,
                                                                  float& dPhi,
#ifdef CUT_VALUE_DEBUG
                                                                  float& chi2,
                                                                  float& rtLo,
                                                                  float& rtHi,
#endif
                                                                  const float ptCut) {
#ifndef CUT_VALUE_DEBUG
    float chi2;
    float rtLo, rtHi;
#endif
    float xIn, yIn, zIn, rtIn, xOut, yOut, zOut, rtOut;

    xIn = mds.anchorX()[innerMDIndex];
    yIn = mds.anchorY()[innerMDIndex];
    zIn = mds.anchorZ()[innerMDIndex];
    rtIn = mds.anchorRt()[innerMDIndex];

    xOut = mds.anchorX()[outerMDIndex];
    yOut = mds.anchorY()[outerMDIndex];
    zOut = mds.anchorZ()[outerMDIndex];
    rtOut = mds.anchorRt()[outerMDIndex];

    const float sdSlopeSin = alpaka::math::min(acc, rtOut * k2Rinv1GeVf / ptCut, kSinAlphaMax);
    float rtGeom = ((rtIn < kDisks2SMinRadius && rtOut < kDisks2SMinRadius)
                        ? (2.f * kPixelPSZpitch)
                        : ((rtIn < kDisks2SMinRadius || rtOut < kDisks2SMinRadius) ? (kPixelPSZpitch + kStrip2SZpitch)
                                                                                   : (2.f * kStrip2SZpitch)));

    //cut 0 - z compatibility
    if (zIn * zOut < 0)
      return false;

    float dz = zOut - zIn;
    float dLum = alpaka::math::copysign(acc, kDeltaZLum, zIn);
    float sdSlope = alpaka::math::asin(acc, sdSlopeSin);
    // Exact: asin(s)/tan(asin(s)) = asin(s)*sqrt(1-s^2)/s, eliminates tan call
    float drtDzScale = sdSlope * alpaka::math::sqrt(acc, 1.f - sdSlopeSin * sdSlopeSin) / sdSlopeSin;

    //rt should increase
    rtLo = alpaka::math::max(acc, rtIn * (1.f + dz / (zIn + dLum) * drtDzScale) - rtGeom, rtIn - 0.5f * rtGeom);
    //dLum for luminous; rGeom for measurement size; no tanTheta_loc(pt) correction
    rtHi = rtIn * (zOut - dLum) / (zIn - dLum) + rtGeom;

    // Completeness
    if ((rtOut < rtLo) || (rtOut > rtHi))
      return false;

    if (!passDeltaPhiCutsEndcap(
            acc, mds, innerMDIndex, outerMDIndex, xIn, yIn, xOut, yOut, rtIn, rtOut, sdSlopeSin, dPhi, sdSlope))
      return false;

    chi2 = segmentChi2(acc, innerMod, outerMod, mds, mdsBuild, innerMDIndex, outerMDIndex, ptCut);
    return chi2 < kMaxSegmentChi2;
  }

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool runSegmentDefaultAlgo(TAcc const& acc,
                                                            ModuleSegData const& innerMod,
                                                            ModuleSegData const& outerMod,
                                                            MiniDoubletsConst mds,
                                                            MiniDoubletsBuildConst mdsBuild,
                                                            unsigned int innerMDIndex,
                                                            unsigned int outerMDIndex,
                                                            float& dPhi,
#ifdef CUT_VALUE_DEBUG
                                                            float& chi2,
                                                            float& zLo,
                                                            float& zHi,
                                                            float& rtLo,
                                                            float& rtHi,
#endif
                                                            const float ptCut) {
    if (innerMod.subdet == Barrel and outerMod.subdet == Barrel) {
#ifdef CUT_VALUE_DEBUG
      rtLo = -999.f;
      rtHi = -999.f;
#endif
      return runSegmentDefaultAlgoBarrel(acc,
                                         innerMod,
                                         outerMod,
                                         mds,
                                         mdsBuild,
                                         innerMDIndex,
                                         outerMDIndex,
                                         dPhi,
#ifdef CUT_VALUE_DEBUG
                                         chi2,
                                         zLo,
                                         zHi,
#endif
                                         ptCut);
    } else {
#ifdef CUT_VALUE_DEBUG
      zLo = -999.f;
      zHi = -999.f;
#endif
      return runSegmentDefaultAlgoEndcap(acc,
                                         innerMod,
                                         outerMod,
                                         mds,
                                         mdsBuild,
                                         innerMDIndex,
                                         outerMDIndex,
                                         dPhi,
#ifdef CUT_VALUE_DEBUG
                                         chi2,
                                         rtLo,
                                         rtHi,
#endif
                                         ptCut);
    }
  }

  // The LS selection of one MD pair, decision only.
  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool passSegmentSelection(TAcc const& acc,
                                                           ModuleSegData const& innerMod,
                                                           ModuleSegData const& outerMod,
                                                           MiniDoubletsConst mds,
                                                           MiniDoubletsBuildConst mdsBuild,
                                                           unsigned int innerMDIndex,
                                                           unsigned int outerMDIndex,
                                                           const float ptCut) {
    float dPhi = 0;
#ifdef CUT_VALUE_DEBUG
    float zLo, zHi, rtLo, rtHi, chi2;
#endif
    return runSegmentDefaultAlgo(acc,
                                 innerMod,
                                 outerMod,
                                 mds,
                                 mdsBuild,
                                 innerMDIndex,
                                 outerMDIndex,
                                 dPhi,
#ifdef CUT_VALUE_DEBUG
                                 chi2,
                                 zLo,
                                 zHi,
                                 rtLo,
                                 rtHi,
#endif
                                 ptCut);
  }

  // Pass mask per inner MD, written by CountMiniDoubletConnections: bit j = j-th outer MD of the connected modules.
  // Pairs with j >= kSegPassMaskBits get a slot in the count without the selection and are evaluated at creation.
  using SegPassMaskWordType = uint64_t;
  constexpr unsigned int kSegPassMaskWordBits = std::numeric_limits<SegPassMaskWordType>::digits;
  constexpr unsigned int kSegPassMaskWords = 4;
  constexpr unsigned int kSegPassMaskBits = kSegPassMaskWordBits * kSegPassMaskWords;

  // slotOffsets[s] = first mask bit of the outer MDs of connected module slot s; one inner module per block. Also stored
  // in segSlotOffsets for CreateSegments, capped at kSegPassMaskBits (a slot starting past the mask is evaluated in full).
  static_assert(kSegPassMaskBits <= std::numeric_limits<uint16_t>::max());
  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void fillSegPassMaskSlotOffsets(TAcc const& acc,
                                                                 ModulesConst modules,
                                                                 MiniDoubletsOccupancyConst mdsOccupancy,
                                                                 uint16_t innerLowerModuleIndex,
                                                                 unsigned int nConnectedModules,
                                                                 unsigned int* slotOffsets,
                                                                 uint16_t* segSlotOffsets) {
    alpaka::syncBlockThreads(acc);  // the previous module's readers are done
    if (alpaka::getIdx<alpaka::Block, alpaka::Threads>(acc)[2] == 0) {
      for (unsigned int slot : cms::alpakatools::uniform_elements_y(acc, nConnectedModules))
        slotOffsets[slot] = mdsOccupancy.nMDs()[modules.moduleMap()[innerLowerModuleIndex][slot]];
    }
    alpaka::syncBlockThreads(acc);
    if (cms::alpakatools::once_per_block(acc)) {
      unsigned int offset = 0;
      for (unsigned int slot = 0; slot < nConnectedModules; ++slot) {
        const unsigned int nOuterMDs = slotOffsets[slot];
        slotOffsets[slot] = offset;
        segSlotOffsets[innerLowerModuleIndex * max_connected_modules + slot] =
            alpaka::math::min(acc, offset, static_cast<unsigned int>(kSegPassMaskBits));
        offset += nOuterMDs;
      }
    }
    alpaka::syncBlockThreads(acc);
  }

  // Gives an accepted MD pair the next slot of its inner module's candidate range; only the MD pair and the connected
  // module slot are stored (FillCompactSegments recomputes the payload).
  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void addSegmentCandidate(TAcc const& acc,
                                                          SegmentCandidates candidates,
                                                          SegmentsOccupancy segmentsOccupancy,
                                                          ObjectRanges ranges,
                                                          uint16_t innerLowerModuleIndex,
                                                          unsigned int mdPairIndex,
                                                          unsigned int connectedModuleSlot) {
    unsigned int totOccupancySegments = alpaka::atomicAdd(
        acc, &segmentsOccupancy.totOccupancySegments()[innerLowerModuleIndex], 1u, alpaka::hierarchy::Threads{});
    if (static_cast<int>(totOccupancySegments) >= ranges.segmentModuleOccupancy()[innerLowerModuleIndex]) {
      alpaka::atomicAdd(acc, &ranges.nSegmentOverflows(), 1u, alpaka::hierarchy::Blocks{});
#ifdef WARNINGS
      printf("Segment excess alert! Module index = %d, Occupancy = %d\n", innerLowerModuleIndex, totOccupancySegments);
#endif
    } else {
      unsigned int segmentModuleIdx = alpaka::atomicAdd(
          acc, &segmentsOccupancy.nSegments()[innerLowerModuleIndex], 1u, alpaka::hierarchy::Threads{});
      unsigned int segmentIdx = ranges.segmentModuleIndices()[innerLowerModuleIndex] + segmentModuleIdx;
      candidates.mdPairIndices()[segmentIdx] = mdPairIndex;
      candidates.connectedModuleSlots()[segmentIdx] = static_cast<uint8_t>(connectedModuleSlot);
    }
  }

  // One block per inner module, one item per (connected module slot, inner MD), slot-major.
  // Precomputed segPassMask are used first, followed by full evaluation past the mask size.
  struct CreateSegments {
    ALPAKA_FN_ACC void operator()(Acc2D const& acc,
                                  ModulesConst modules,
                                  MiniDoubletsConst mds,
                                  MiniDoubletsBuildConst mdsBuild,
                                  MiniDoubletsOccupancyConst mdsOccupancy,
                                  SegmentCandidates candidates,
                                  SegmentsOccupancy segmentsOccupancy,
                                  ObjectRanges ranges,
                                  const SegPassMaskWordType* segPassMask,
                                  const uint16_t* segSlotOffsets,
                                  const float ptCut) const {
      ALPAKA_ASSERT_ACC((alpaka::getWorkDiv<alpaka::Grid, alpaka::Blocks>(acc)[1] == 1));
      for (uint16_t innerLowerModuleIndex : cms::alpakatools::uniform_groups_y(acc, modules.nLowerModules())) {
        const unsigned int nInnerMDs = mdsOccupancy.nMDs()[innerLowerModuleIndex];
        if (nInnerMDs == 0)
          continue;
        const unsigned int nConnectedModules = modules.nConnectedModules()[innerLowerModuleIndex];

        for (unsigned int item : cms::alpakatools::uniform_elements_x(acc, nConnectedModules * nInnerMDs)) {
          const unsigned int slot = item / nInnerMDs;
          const unsigned int innerMDArrayIdx = item % nInnerMDs;
          const uint16_t outerLowerModuleIndex = modules.moduleMap()[innerLowerModuleIndex][slot];
          const unsigned int nOuterMDs = mdsOccupancy.nMDs()[outerLowerModuleIndex];
          if (nOuterMDs == 0)
            continue;
          const unsigned int innerMDIndex = ranges.mdRanges()[innerLowerModuleIndex][0] + innerMDArrayIdx;

          // The slot's mask bits are [firstBit, endBit); each word is cut to that range.
          const unsigned int firstBit = segSlotOffsets[innerLowerModuleIndex * max_connected_modules + slot];
          const unsigned int endBit =
              alpaka::math::min(acc, firstBit + nOuterMDs, static_cast<unsigned int>(kSegPassMaskBits));
          for (unsigned int wordFirstBit = firstBit - firstBit % kSegPassMaskWordBits; wordFirstBit < endBit;
               wordFirstBit += kSegPassMaskWordBits) {
            SegPassMaskWordType passBits =
                segPassMask[innerMDIndex * kSegPassMaskWords + wordFirstBit / kSegPassMaskWordBits];
            if (firstBit > wordFirstBit)
              passBits &= ~SegPassMaskWordType(0) << (firstBit - wordFirstBit);
            if (endBit < wordFirstBit + kSegPassMaskWordBits)
              passBits &= (SegPassMaskWordType(1) << (endBit - wordFirstBit)) - 1;
            while (passBits != 0) {
              const unsigned int bit =
                  wordFirstBit + alpaka::ffs(acc, static_cast<std::make_signed_t<SegPassMaskWordType>>(passBits)) - 1;
              passBits &= passBits - 1;  // clear the lowest set bit (found above)
              addSegmentCandidate(acc,
                                  candidates,
                                  segmentsOccupancy,
                                  ranges,
                                  innerLowerModuleIndex,
                                  innerMDArrayIdx * nOuterMDs + (bit - firstBit),
                                  slot);
            }
          }

          // Pairs past the mask were counted without the selection.
          if (firstBit + nOuterMDs <= kSegPassMaskBits || mdsBuild.connectedMax()[innerMDIndex] == 0)
            continue;
          ModuleSegData innerMod = loadModuleSegData(acc, modules, innerLowerModuleIndex, ptCut);
          ModuleSegData outerMod = loadModuleSegData(acc, modules, outerLowerModuleIndex, ptCut);
          for (unsigned int outerMDArrayIdx = kSegPassMaskBits - firstBit; outerMDArrayIdx < nOuterMDs;
               ++outerMDArrayIdx) {
            const unsigned int outerMDIndex = ranges.mdRanges()[outerLowerModuleIndex][0] + outerMDArrayIdx;
            if (!passSegmentSelection(acc, innerMod, outerMod, mds, mdsBuild, innerMDIndex, outerMDIndex, ptCut))
              continue;
            addSegmentCandidate(acc,
                                candidates,
                                segmentsOccupancy,
                                ranges,
                                innerLowerModuleIndex,
                                innerMDArrayIdx * nOuterMDs + outerMDArrayIdx,
                                slot);
          }
        }
      }
    }
  };

  struct CountMiniDoubletConnections {
    ALPAKA_FN_ACC void operator()(Acc3D const& acc,
                                  ModulesConst modules,
                                  MiniDoubletsConst mds,
                                  MiniDoubletsBuild mdsBuild,
                                  MiniDoubletsOccupancyConst mdsOccupancy,
                                  ObjectRangesConst ranges,
                                  SegPassMaskWordType* segPassMask,
                                  uint16_t* segSlotOffsets,
                                  const float ptCut) const {
      // The atomicAdd below with hierarchy::Threads{} requires one block in x, y dimensions.
      ALPAKA_ASSERT_ACC((alpaka::getWorkDiv<alpaka::Grid, alpaka::Blocks>(acc)[1] == 1) &&
                        (alpaka::getWorkDiv<alpaka::Grid, alpaka::Blocks>(acc)[2] == 1));
      const auto& mdRanges = ranges.mdRanges();
      auto& slotOffsets = alpaka::declareSharedVar<unsigned int[max_connected_modules], __COUNTER__>(acc);

      for (uint16_t innerLowerModuleIndex : cms::alpakatools::uniform_groups_z(acc, modules.nLowerModules())) {
        const unsigned int nInnerMDs = mdsOccupancy.nMDs()[innerLowerModuleIndex];
        if (nInnerMDs == 0)
          continue;

        const uint16_t nConnectedModules = modules.nConnectedModules()[innerLowerModuleIndex];
        if (nConnectedModules == 0)
          continue;

        ModuleSegData innerMod = loadModuleSegData(acc, modules, innerLowerModuleIndex, ptCut);
        fillSegPassMaskSlotOffsets(
            acc, modules, mdsOccupancy, innerLowerModuleIndex, nConnectedModules, slotOffsets, segSlotOffsets);

        for (uint16_t outerLowerModuleArrayIdx : cms::alpakatools::uniform_elements_y(acc, nConnectedModules)) {
          const uint16_t outerLowerModuleIndex = modules.moduleMap()[innerLowerModuleIndex][outerLowerModuleArrayIdx];
          const unsigned int nOuterMDs = mdsOccupancy.nMDs()[outerLowerModuleIndex];
          if (nOuterMDs == 0)
            continue;

          ModuleSegData outerMod = loadModuleSegData(acc, modules, outerLowerModuleIndex, ptCut);
          const unsigned int slotOffset = slotOffsets[outerLowerModuleArrayIdx];

          const unsigned int limit = nInnerMDs * nOuterMDs;

          for (unsigned int hitIndex : cms::alpakatools::uniform_elements_x(acc, limit)) {
            const unsigned int innerMDArrayIdx = hitIndex / nOuterMDs;
            const unsigned int outerMDArrayIdx = hitIndex % nOuterMDs;

            const unsigned int innerMDIndex = mdRanges[innerLowerModuleIndex][0] + innerMDArrayIdx;
            const unsigned int outerMDIndex = mdRanges[outerLowerModuleIndex][0] + outerMDArrayIdx;

            // Pairs beyond the mask get a slot without the selection, so the count stays a superset of creation.
            const unsigned int bit = slotOffset + outerMDArrayIdx;
            if (bit >= kSegPassMaskBits) {
              alpaka::atomicAdd(acc, &mdsBuild.connectedMax()[innerMDIndex], 1u, alpaka::hierarchy::Threads{});
              continue;
            }

            if (!passSegmentSelection(acc, innerMod, outerMod, mds, mdsBuild, innerMDIndex, outerMDIndex, ptCut))
              continue;
            alpaka::atomicAdd(acc, &mdsBuild.connectedMax()[innerMDIndex], 1u, alpaka::hierarchy::Threads{});
            alpaka::atomicOr(acc,
                             &segPassMask[innerMDIndex * kSegPassMaskWords + bit / kSegPassMaskWordBits],
                             SegPassMaskWordType(1) << (bit % kSegPassMaskWordBits),
                             alpaka::hierarchy::Threads{});
          }
        }
      }
    }
  };

  struct CreateSegmentArrayRanges {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  ModulesConst modules,
                                  ObjectRanges ranges,
                                  MiniDoubletsBuildConst mdsBuild,
                                  MiniDoubletsOccupancyConst mdsOccupancy) const {
      ALPAKA_ASSERT_ACC((alpaka::getWorkDiv<alpaka::Grid, alpaka::Blocks>(acc)[0] == 1));

      int& nTotalSegments = alpaka::declareSharedVar<int, __COUNTER__>(acc);
      if (cms::alpakatools::once_per_block(acc))
        nTotalSegments = 0;
      alpaka::syncBlockThreads(acc);

      for (uint16_t innerLowerModuleIndex : cms::alpakatools::uniform_elements(acc, modules.nLowerModules())) {
        if (modules.nConnectedModules()[innerLowerModuleIndex] == 0) {
          ranges.segmentModuleIndices()[innerLowerModuleIndex] = nTotalSegments;
          ranges.segmentModuleOccupancy()[innerLowerModuleIndex] = 0;
          continue;
        }

        // Sum the connected counts of all MDs in this module.
        const unsigned int nInnerMDs = mdsOccupancy.nMDs()[innerLowerModuleIndex];
        int occupancy = 0;
        if (nInnerMDs != 0) {
          const unsigned int firstMD = ranges.mdRanges()[innerLowerModuleIndex][0];
          for (unsigned int j = 0; j < nInnerMDs; ++j) {
            occupancy += mdsBuild.connectedMax()[firstMD + j];
          }
        }

        const int nTotSegs = alpaka::atomicAdd(acc, &nTotalSegments, occupancy, alpaka::hierarchy::Threads{});
        ranges.segmentModuleIndices()[innerLowerModuleIndex] = nTotSegs;
        ranges.segmentModuleOccupancy()[innerLowerModuleIndex] = occupancy;
      }

      // Wait for all threads to finish before reporting final values
      alpaka::syncBlockThreads(acc);
      if (cms::alpakatools::once_per_block(acc)) {
        ranges.segmentModuleIndices()[modules.nLowerModules()] = nTotalSegments;
        ranges.nTotalSegs() = nTotalSegments;
        ranges.nSegmentOverflows() = 0;
      }
    }
  };

  struct AddSegmentRangesToEventExplicit {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  ModulesConst modules,
                                  SegmentsOccupancyConst segmentsOccupancy,
                                  ObjectRanges ranges) const {
      // implementation is 1D with a single block
      ALPAKA_ASSERT_ACC((alpaka::getWorkDiv<alpaka::Grid, alpaka::Blocks>(acc)[0] == 1));

      for (uint16_t i : cms::alpakatools::uniform_elements(acc, modules.nLowerModules())) {
        if (segmentsOccupancy.nSegments()[i] == 0) {
          ranges.segmentRanges()[i][0] = -1;
          ranges.segmentRanges()[i][1] = -1;
        } else {
          ranges.segmentRanges()[i][0] = ranges.segmentModuleIndices()[i];
          ranges.segmentRanges()[i][1] = ranges.segmentModuleIndices()[i] + segmentsOccupancy.nSegments()[i] - 1;
        }
      }
    }
  };

  // Compact start of each lower module's segments: exclusive prefix sum of nSegments in module order.
  struct ComputeCompactSegmentOffsets {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  ModulesConst modules,
                                  SegmentsOccupancyConst segmentsOccupancy,
                                  ObjectRanges ranges,
                                  int* compactOffsets) const {
      ALPAKA_ASSERT_ACC((alpaka::getWorkDiv<alpaka::Grid, alpaka::Blocks>(acc)[0] == 1));
      constexpr unsigned int kMaxThreads = 1024;
      const unsigned int nThreads = alpaka::getWorkDiv<alpaka::Block, alpaka::Threads>(acc)[0];
      ALPAKA_ASSERT_ACC(nThreads <= kMaxThreads);
      const unsigned int tid = alpaka::getIdx<alpaka::Block, alpaka::Threads>(acc)[0];
      auto& partial = alpaka::declareSharedVar<int[kMaxThreads], __COUNTER__>(acc);

      // Each thread owns one contiguous chunk of modules, so the offsets follow module order.
      const unsigned int nLowerModules = modules.nLowerModules();
      const unsigned int chunk = cms::alpakatools::divide_up_by(nLowerModules, nThreads);
      const unsigned int begin = cms::alpakatools::idx_min(tid * chunk, nLowerModules);
      const unsigned int end = cms::alpakatools::idx_min(begin + chunk, nLowerModules);

      int sum = 0;
      for (unsigned int m = begin; m < end; ++m)
        sum += segmentsOccupancy.nSegments()[m];
      partial[tid] = sum;
      alpaka::syncBlockThreads(acc);
      if (tid == 0) {
        int total = 0;
        for (unsigned int t = 0; t < nThreads; ++t) {
          const int threadSum = partial[t];
          partial[t] = total;
          total += threadSum;
        }
        compactOffsets[nLowerModules] = total;
        ranges.nTotalSegs() = total;
      }
      alpaka::syncBlockThreads(acc);
      int offset = partial[tid];
      for (unsigned int m = begin; m < end; ++m) {
        compactOffsets[m] = offset;
        offset += segmentsOccupancy.nSegments()[m];
      }
    }
  };

  // Write each module's produced segments at their compact slots. CreateSegments kept only the MD pair and the
  // outer module; the payload is recomputed here with the same algorithm (for the produced segments only).
  struct FillCompactSegments {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  ModulesConst modules,
                                  MiniDoubletsConst mds,
                                  MiniDoubletsOccupancyConst mdsOccupancy,
                                  ObjectRangesConst ranges,
                                  SegmentCandidatesConst candidates,
                                  SegmentsOccupancyConst segmentsOccupancy,
                                  const int* compactOffsets,
#ifdef CUT_VALUE_DEBUG
                                  MiniDoubletsBuildConst mdsBuild,
                                  const float ptCut,
#endif
                                  Segments segments) const {
      for (auto innerLowerModuleIndex : cms::alpakatools::independent_groups(acc, modules.nLowerModules())) {
        const unsigned int nSegs = segmentsOccupancy.nSegments()[innerLowerModuleIndex];
        if (nSegs == 0)
          continue;
        const unsigned int src0 = ranges.segmentModuleIndices()[innerLowerModuleIndex];
        const unsigned int dst0 = compactOffsets[innerLowerModuleIndex];
        const bool innerIsBarrel = modules.subdets()[innerLowerModuleIndex] == Barrel;
#ifdef CUT_VALUE_DEBUG
        ModuleSegData innerMod = loadModuleSegData(acc, modules, innerLowerModuleIndex, ptCut);
#endif

        for (auto k : cms::alpakatools::independent_group_elements(acc, nSegs)) {
          const unsigned int mdPairIndex = candidates.mdPairIndices()[src0 + k];
          const uint16_t outerLowerModuleIndex =
              modules.moduleMap()[innerLowerModuleIndex][candidates.connectedModuleSlots()[src0 + k]];
          const unsigned int nOuterMDs = mdsOccupancy.nMDs()[outerLowerModuleIndex];
          const unsigned int innerMDIndex = ranges.mdRanges()[innerLowerModuleIndex][0] + mdPairIndex / nOuterMDs;
          const unsigned int outerMDIndex = ranges.mdRanges()[outerLowerModuleIndex][0] + mdPairIndex % nOuterMDs;

          const float xOut = mds.anchorX()[outerMDIndex];
          const float yOut = mds.anchorY()[outerMDIndex];
          float dPhi = 0, dPhiChange = 0;
          if (innerIsBarrel and modules.subdets()[outerLowerModuleIndex] == Barrel) {
            dPhiChange = segmentDPhiChangeBarrel(
                acc, mds, innerMDIndex, mds.anchorX()[innerMDIndex], mds.anchorY()[innerMDIndex], xOut, yOut);
          } else {
            dPhi = cms::alpakatools::reducePhiRange(acc, mds.anchorPhi()[outerMDIndex] - mds.anchorPhi()[innerMDIndex]);
            dPhiChange = segmentDPhiChangeEndcap(mds.anchorZ()[innerMDIndex], mds.anchorZ()[outerMDIndex], dPhi);
          }
#ifdef CUT_VALUE_DEBUG
          ModuleSegData outerMod = loadModuleSegData(acc, modules, outerLowerModuleIndex, ptCut);
          float zLo, zHi, rtLo, rtHi, chi2;
          runSegmentDefaultAlgo(acc,
                                innerMod,
                                outerMod,
                                mds,
                                mdsBuild,
                                innerMDIndex,
                                outerMDIndex,
                                dPhi,
                                chi2,
                                zLo,
                                zHi,
                                rtLo,
                                rtHi,
                                ptCut);
#endif

          addSegmentToMemory(segments,
                             innerMDIndex,
                             outerMDIndex,
                             outerLowerModuleIndex,
                             dPhiChange,
#ifdef CUT_VALUE_DEBUG
                             dPhi,
                             zHi,
                             zLo,
                             rtHi,
                             rtLo,
                             chi2,
#endif
                             dst0 + k);
        }
      }
    }
  };

  // Point the segment module indices at the compact layout and copy the occupancy block (incl. the pixel entry).
  struct SetCompactSegmentModuleIndices {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  ModulesConst modules,
                                  SegmentsOccupancyConst looseOccupancy,
                                  const int* compactOffsets,
                                  SegmentsOccupancy segmentsOccupancy,
                                  ObjectRanges ranges) const {
      const unsigned int nLowerModules = modules.nLowerModules();
      for (unsigned int m : cms::alpakatools::uniform_elements(acc, nLowerModules + 1)) {
        segmentsOccupancy.nSegments()[m] = looseOccupancy.nSegments()[m];
        segmentsOccupancy.totOccupancySegments()[m] = looseOccupancy.totOccupancySegments()[m];
        ranges.segmentModuleIndices()[m] = compactOffsets[m];
        if (m < nLowerModules)
          ranges.segmentModuleOccupancy()[m] = looseOccupancy.nSegments()[m];
      }
    }
  };

  // Pixel-MD half of the pLS finalize: runs in the MD stage, the last reader of the Hits collection.
  struct AddPixelMiniDoubletsToEventKernel {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  ModulesConst modules,
                                  ObjectRangesConst ranges,
                                  HitsBaseConst hitsBase,
                                  HitsExtendedConst hitsExtended,
                                  PixelSeedsConst pixelSeeds,
                                  MiniDoublets mds,
                                  MiniDoubletsBuild mdsBuild,
                                  uint16_t pixelModuleIndex,
                                  int size) const {
      for (int tid : cms::alpakatools::uniform_elements(acc, size)) {
        unsigned int innerMDIndex = ranges.miniDoubletModuleIndices()[pixelModuleIndex] + 2 * (tid);
        unsigned int outerMDIndex = ranges.miniDoubletModuleIndices()[pixelModuleIndex] + 2 * (tid) + 1;

        unsigned int firstHit = pixelSeeds.firstHit()[tid];
        unsigned int nHits = pixelSeeds.nHits()[tid];
        unsigned int fourthHit = nHits < 4 ? firstHit + 2 : firstHit + 3;
        addMDToMemory(acc,
                      mds,
                      mdsBuild,
                      hitsBase,
                      hitsExtended,
                      modules,
                      firstHit,
                      firstHit + 1,
                      pixelModuleIndex,
                      0,
                      0,
                      0,
                      0,
                      0,
                      0,
                      0,
                      0,
                      innerMDIndex);
        addMDToMemory(acc,
                      mds,
                      mdsBuild,
                      hitsBase,
                      hitsExtended,
                      modules,
                      firstHit + 2,
                      fourthHit,
                      pixelModuleIndex,
                      0,
                      0,
                      0,
                      0,
                      0,
                      0,
                      0,
                      0,
                      outerMDIndex);
      }
    }
  };

  // Segment half of the pLS finalize; the anchor rt comes from the MD copy (mds.anchorRt), not from Hits.
  struct AddPixelSegmentToEventKernel {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  ObjectRangesConst ranges,
                                  HitsBaseConst hitsBase,
                                  HitsITConst hitsIT,
                                  PixelSeedsConst pixelSeeds,
                                  MiniDoubletsConst mds,
                                  Segments segments,
                                  PixelSegments pixelSegments,
                                  uint16_t pixelModuleIndex,
                                  int size) const {
      for (int tid : cms::alpakatools::uniform_elements(acc, size)) {
        unsigned int innerMDIndex = ranges.miniDoubletModuleIndices()[pixelModuleIndex] + 2 * (tid);
        unsigned int outerMDIndex = ranges.miniDoubletModuleIndices()[pixelModuleIndex] + 2 * (tid) + 1;
        unsigned int pixelSegmentIndex = ranges.segmentModuleIndices()[pixelModuleIndex] + tid;

        //in outer hits - pt, eta, phi
        float slope = alpaka::math::sinh(acc, hitsBase.ys()[mds.outerHitIndices()[innerMDIndex]]);
        float intercept = hitsBase.zs()[mds.anchorHitIndices()[innerMDIndex]] - slope * mds.anchorRt()[innerMDIndex];
        float score_lsq =
            (mds.anchorRt()[outerMDIndex] * slope + intercept) - (hitsBase.zs()[mds.anchorHitIndices()[outerMDIndex]]);
        score_lsq = score_lsq * score_lsq;

        const Params_pLS::ArrayUxHits hits1{{packedHitIdx(mds.anchorHitIndices()[innerMDIndex], hitsBase, hitsIT),
                                             packedHitIdx(mds.anchorHitIndices()[outerMDIndex], hitsBase, hitsIT),
                                             packedHitIdx(mds.outerHitIndices()[innerMDIndex], hitsBase, hitsIT),
                                             packedHitIdx(mds.outerHitIndices()[outerMDIndex], hitsBase, hitsIT)}};

        addPixelSegmentToMemory(acc,
                                segments,
                                pixelSegments,
                                pixelSeeds,
                                mds,
                                innerMDIndex,
                                outerMDIndex,
                                pixelModuleIndex,
                                hits1,
                                pixelSegmentIndex,
                                tid,
                                score_lsq);
      }
    }
  };
}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst

#endif
