#ifndef RecoTracker_LSTCore_src_alpaka_MiniDoublet_h
#define RecoTracker_LSTCore_src_alpaka_MiniDoublet_h

#include <limits>
#include <type_traits>

#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "FWCore/Utilities/interface/isFinite.h"

#include "RecoTracker/LSTCore/interface/alpaka/Common.h"
#include "RecoTracker/LSTCore/interface/HitsSoA.h"
#include "RecoTracker/LSTCore/interface/MiniDoubletsSoA.h"
#include "RecoTracker/LSTCore/interface/alpaka/MiniDoubletsDeviceCollection.h"
#include "RecoTracker/LSTCore/interface/ModulesSoA.h"
#include "RecoTracker/LSTCore/interface/EndcapGeometry.h"
#include "RecoTracker/LSTCore/interface/ObjectRangesSoA.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::lst {

  // Axes of a sensor: u across the strips (transverse), n the normal of the sensor.
  struct SensorFrame {
    float ux, uy;
    float nx, ny, nzAbs;

    // The tilted modules of the two sides are mirror images.
    ALPAKA_FN_ACC ALPAKA_FN_INLINE float nz(const float z) const {
      return nx * nx + ny * ny > 0.f && z < 0.f ? -nzAbs : nzAbs;
    }
  };

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE SensorFrame sensorFrame(TAcc const& acc,
                                                         ModulesConst modules,
                                                         const uint16_t lowerModuleIndex) {
    if (modules.subdets()[lowerModuleIndex] == Barrel) {
      const float cphi = alpaka::math::cos(acc, modules.phi()[lowerModuleIndex]);
      const float sphi = alpaka::math::sin(acc, modules.phi()[lowerModuleIndex]);
      return {-sphi, cphi, cphi, sphi, modules.drdzs()[lowerModuleIndex]};
    }
    const float slope = modules.dxdys()[lowerModuleIndex];
    if (!edm::isFinite(slope))
      return {0.f, 1.f, 0.f, 0.f, 1.f};
    const float ux = 1.f / alpaka::math::sqrt(acc, 1.f + slope * slope);
    return {ux, slope * ux, 0.f, 0.f, 1.f};
  }

  // Pre-computed module-constant data for MiniDoublet kernels.
  // Populated once per module to avoid redundant SoA loads in the inner hit-pair loop.
  struct ModuleMDData {
    float slope;      // dxdys
    float drdz;       // drdzs[lowerModuleIndex]
    float moduleSep;  // moduleGapSize result
    float miniPVoff;
    float miniMuls;
    float miniTilt2;             // 0 for non-tilted and endcap
    float miniMulsAndPVoff;      // miniMuls^2 + miniPVoff^2
    float sqrtMiniMulsAndPVoff;  // sqrt(miniMulsAndPVoff), valid for barrel flat

    SensorFrame frame;

    unsigned int iL;  // layer - 1

    uint16_t lowerModuleIndex;
    short subdet;
    short side;
    short moduleType;
    short moduleLayerType;

    bool isTilted;
    bool isGloballyInner;
  };

  constexpr float kSigmaPerWidth = 0.40824829f;  // 1 / sqrt(6): both hits uniform over the strip width

  // MD direction pull: distance of the outer hit from the tangent of the circle (center cx, cy; slope cotTheta along z)
  // at the anchor hit, across the strips in the sensor plane. The chord replaces the tangent of a degenerate circle.
  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE float mdDirectionPull(TAcc const& acc,
                                                       ModulesConst modules,
                                                       MiniDoubletsConst mds,
                                                       const uint16_t lowerModuleIndex,
                                                       const unsigned int mdIndex,
                                                       const float cx,
                                                       const float cy,
                                                       const float chx,
                                                       const float chy,
                                                       const float chord,
                                                       const float cotTheta) {
    const float ax = mds.anchorX()[mdIndex];
    const float ay = mds.anchorY()[mdIndex];
    const float az = mds.anchorZ()[mdIndex];
    float tx = cy - ay, ty = ax - cx;
    const float tn = alpaka::math::sqrt(acc, tx * tx + ty * ty);
    tx /= tn;
    ty /= tn;
    if (!edm::isFinite(tx) || !edm::isFinite(ty)) {
      tx = chx / chord;
      ty = chy / chord;
    }
    if (tx * chx + ty * chy < 0.f) {
      tx = -tx;
      ty = -ty;
    }
    // t = unit tangent of the circle at the MD anchor, plus cotTheta along z
    const SensorFrame frame = sensorFrame(acc, modules, lowerModuleIndex);
    const float nz = frame.nz(az);
    const float dx = mds.outerX()[mdIndex] - ax;
    const float dy = mds.outerY()[mdIndex] - ay;
    const float dz = mds.outerZ()[mdIndex] - az;
    const float vu = tx * frame.ux + ty * frame.uy;
    const float vn = tx * frame.nx + ty * frame.ny + cotTheta * nz;
    const float residual = (dx * frame.ux + dy * frame.uy) - vu * (dx * frame.nx + dy * frame.ny + dz * nz) / vn;
    const float width = (modules.moduleType()[lowerModuleIndex] == PS) ? kWidthPS : kWidth2S;
    return alpaka::math::abs(acc, residual) / (width * kSigmaPerWidth);
  }

  // MD direction log-likelihood of a pull: uniform hit resolution with a floor for the tails.
  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE float mdDirectionWeight(TAcc const& acc, const float pull) {
    return -alpaka::math::log(acc, alpaka::math::max(acc, 1.f - pull * kSigmaPerWidth, 0.05f));
  }

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void addMDToMemory(TAcc const& acc,
                                                    MiniDoublets mds,
                                                    MiniDoubletsBuild mdsBuild,
                                                    HitsBaseConst hitsBase,
                                                    HitsExtendedConst hitsExtended,
                                                    ModuleMDData const& mod,
                                                    unsigned int lowerHitIdx,
                                                    unsigned int upperHitIdx,
                                                    float dz,
                                                    float dPhi,
                                                    float dPhiChange,
                                                    float shiftedX,
                                                    float shiftedY,
                                                    float shiftedZ,
                                                    float noShiftedDphi,
                                                    float noShiftedDPhiChange,
                                                    unsigned int idx) {
    //the index into which this MD needs to be written will be computed in the kernel
    //nMDs variable will be incremented in the kernel, no need to worry about that here

    unsigned int anchorHitIndex, outerHitIndex;
    if (mod.moduleType == PS and mod.moduleLayerType == Strip) {
      mds.anchorHitIndices()[idx] = upperHitIdx;
      mds.outerHitIndices()[idx] = lowerHitIdx;

      anchorHitIndex = upperHitIdx;
      outerHitIndex = lowerHitIdx;
    } else {
      mds.anchorHitIndices()[idx] = lowerHitIdx;
      mds.outerHitIndices()[idx] = upperHitIdx;

      anchorHitIndex = lowerHitIdx;
      outerHitIndex = upperHitIdx;
    }

#ifdef CUT_VALUE_DEBUG
    mdsBuild.dphichanges()[idx] = dPhiChange;
    mdsBuild.dphis()[idx] = dPhi;
    mdsBuild.dzs()[idx] = dz;
    mds.shiftedXs()[idx] = shiftedX;
    mds.shiftedYs()[idx] = shiftedY;
    mds.shiftedZs()[idx] = shiftedZ;

    mds.noShiftedDphis()[idx] = noShiftedDphi;
    mds.noShiftedDphiChanges()[idx] = noShiftedDPhiChange;
#endif

    mds.anchorX()[idx] = hitsBase.xs()[anchorHitIndex];
    mds.anchorY()[idx] = hitsBase.ys()[anchorHitIndex];
    mds.anchorZ()[idx] = hitsBase.zs()[anchorHitIndex];
    mds.anchorRt()[idx] = hitsExtended.rts()[anchorHitIndex];
    mds.anchorPhi()[idx] = hitsExtended.phis()[anchorHitIndex];
    // hit eta, computed only for the MD anchor hits (the Hits collection does not store it)
    float const anchorX = hitsBase.xs()[anchorHitIndex];
    float const anchorY = hitsBase.ys()[anchorHitIndex];
    float const anchorZ = hitsBase.zs()[anchorHitIndex];
    mds.anchorEta()[idx] =
        ((anchorZ > 0) - (anchorZ < 0)) *
        alpaka::math::acosh(acc,
                            alpaka::math::sqrt(acc, anchorX * anchorX + anchorY * anchorY + anchorZ * anchorZ) /
                                hitsExtended.rts()[anchorHitIndex]);

    mds.outerX()[idx] = hitsBase.xs()[outerHitIndex];
    mds.outerY()[idx] = hitsBase.ys()[outerHitIndex];
    mds.outerZ()[idx] = hitsBase.zs()[outerHitIndex];
    const float dx = mds.outerX()[idx] - anchorX;
    const float dy = mds.outerY()[idx] - anchorY;
    const float nz = mod.frame.nz(anchorZ);
    const float across = dx * mod.frame.ux + dy * mod.frame.uy;
    const float gap = dx * mod.frame.nx + dy * mod.frame.ny + (mds.outerZ()[idx] - anchorZ) * nz;
    mdsBuild.planeX()[idx] = gap * mod.frame.ux - across * mod.frame.nx;
    mdsBuild.planeY()[idx] = gap * mod.frame.uy - across * mod.frame.ny;
    mdsBuild.planeZ()[idx] = -across * nz;
    mds.clustSize()[idx][0] = alpaka::math::min(acc, hitsBase.clustsize()[anchorHitIndex], kMaxClustSize);
    mds.clustSize()[idx][1] = alpaka::math::min(acc, hitsBase.clustsize()[outerHitIndex], kMaxClustSize);
#ifdef CUT_VALUE_DEBUG
    mds.outerRt()[idx] = hitsExtended.rts()[outerHitIndex];
    mds.outerPhi()[idx] = hitsExtended.phis()[outerHitIndex];
    {
      float const outerX = hitsBase.xs()[outerHitIndex];
      float const outerY = hitsBase.ys()[outerHitIndex];
      float const outerZ = hitsBase.zs()[outerHitIndex];
      mds.outerEta()[idx] =
          ((outerZ > 0) - (outerZ < 0)) *
          alpaka::math::acosh(acc,
                              alpaka::math::sqrt(acc, outerX * outerX + outerY * outerY + outerZ * outerZ) /
                                  hitsExtended.rts()[outerHitIndex]);
    }
#endif
  }

  // Overload for callers (Segment.h) that still pass ModulesConst + moduleIndex.
  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void addMDToMemory(TAcc const& acc,
                                                    MiniDoublets mds,
                                                    MiniDoubletsBuild mdsBuild,
                                                    HitsBaseConst hitsBase,
                                                    HitsExtendedConst hitsExtended,
                                                    ModulesConst modules,
                                                    unsigned int lowerHitIdx,
                                                    unsigned int upperHitIdx,
                                                    uint16_t lowerModuleIdx,
                                                    float dz,
                                                    float dPhi,
                                                    float dPhiChange,
                                                    float shiftedX,
                                                    float shiftedY,
                                                    float shiftedZ,
                                                    float noShiftedDphi,
                                                    float noShiftedDPhiChange,
                                                    unsigned int idx) {
    ModuleMDData mod{};  // the directions of pixel mini-doublets are not used, their frame stays zero
    mod.lowerModuleIndex = lowerModuleIdx;
    mod.moduleType = modules.moduleType()[lowerModuleIdx];
    mod.moduleLayerType = modules.moduleLayerType()[lowerModuleIdx];
    mod.subdet = modules.subdets()[lowerModuleIdx];
    addMDToMemory(acc,
                  mds,
                  mdsBuild,
                  hitsBase,
                  hitsExtended,
                  mod,
                  lowerHitIdx,
                  upperHitIdx,
                  dz,
                  dPhi,
                  dPhiChange,
                  shiftedX,
                  shiftedY,
                  shiftedZ,
                  noShiftedDphi,
                  noShiftedDPhiChange,
                  idx);
  }

  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool isTighterTiltedModules(ModulesConst modules, uint16_t moduleIndex) {
    // The "tighter" tilted modules are the subset of tilted modules that have smaller spacing
    // This is the same as what was previously considered as"isNormalTiltedModules"
    // See Figure 9.1 of https://cds.cern.ch/record/2272264/files/CMS-TDR-014.pdf
    short subdet = modules.subdets()[moduleIndex];
    short layer = modules.layers()[moduleIndex];
    short side = modules.sides()[moduleIndex];
    short rod = modules.rods()[moduleIndex];

    if (subdet == Barrel) {
      if ((side != Center and layer == 3) or (side == NegZ and layer == 2 and rod > 5) or
          (side == PosZ and layer == 2 and rod < 8) or (side == NegZ and layer == 1 and rod > 9) or
          (side == PosZ and layer == 1 and rod < 4))
        return true;
      else
        return false;
    } else
      return false;
  }

  ALPAKA_FN_ACC ALPAKA_FN_INLINE float moduleGapSize(ModulesConst modules, uint16_t moduleIndex) {
    unsigned int iL = modules.layers()[moduleIndex] - 1;
    unsigned int iR = modules.rings()[moduleIndex] - 1;
    short subdet = modules.subdets()[moduleIndex];
    short side = modules.sides()[moduleIndex];

    float moduleSeparation = 0;

    if (subdet == Barrel and side == Center) {
      moduleSeparation = kMiniDeltaFlat[iL];
    } else if (isTighterTiltedModules(modules, moduleIndex)) {
      moduleSeparation = kMiniDeltaTilted[iL];
    } else if (subdet == Endcap) {
      moduleSeparation = kMiniDeltaEndcap[iL][iR];
    } else  //Loose tilted modules
    {
      moduleSeparation = kMiniDeltaLooseTilted[iL];
    }

    return moduleSeparation;
  }

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE float dPhiThreshold(
      TAcc const& acc, float rt, ModuleMDData const& mod, const float ptCut, float dPhi = 0, float dz = 0) {
    const float miniSlope = alpaka::math::asin(acc, alpaka::math::min(acc, rt * k2Rinv1GeVf / ptCut, kSinAlphaMax));

    // Barrel flat: no tilt or luminous region correction
    if (mod.subdet == Barrel and mod.side == Center) {
      return miniSlope + mod.sqrtMiniMulsAndPVoff;
    }
    // Barrel tilted
    else if (mod.subdet == Barrel) {
      return miniSlope + alpaka::math::sqrt(acc, mod.miniMulsAndPVoff + mod.miniTilt2 * miniSlope * miniSlope);
    }
    // Endcap: luminous region correction
    else {
      const float miniLum = alpaka::math::abs(acc, dPhi * kDeltaZLum / dz);
      return miniSlope + alpaka::math::sqrt(acc, mod.miniMulsAndPVoff + miniLum * miniLum);
    }
  }

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_INLINE ALPAKA_FN_ACC void shiftStripHits(TAcc const& acc,
                                                     ModuleMDData const& mod,
                                                     float* shiftedCoords,
                                                     float xLower,
                                                     float yLower,
                                                     float zLower,
                                                     float rtLower,
                                                     float xUpper,
                                                     float yUpper,
                                                     float zUpper,
                                                     float rtUpper) {
    // This is the strip shift scheme that is explained in http://uaf-10.t2.ucsd.edu/~phchang/talks/PhilipChang20190607_SDL_Update.pdf (see backup slides)
    // The main feature of this shifting is that the strip hits are shifted to be "aligned" in the line of sight from interaction point to the the pixel hit.
    // (since pixel hit is well defined in 3-d)
    // The strip hit is shifted along the strip detector to be placed in a guessed position where we think they would have actually crossed
    // The size of the radial direction shift due to module separation gap is computed in "radial" size, while the shift is done along the actual strip orientation
    // This means that there may be very very subtle edge effects coming from whether the strip hit is center of the module or the at the edge of the module
    // But this should be relatively minor effect

    float xp;   // pixel x (pixel hit x)
    float yp;   // pixel y (pixel hit y)
    float zp;   // pixel z
    float rtp;  // pixel rt
    float xo;   // old x (before the strip hit is moved up or down)
    float yo;   // old y (before the strip hit is moved up or down)
    bool pHitInverted = false;
    if (mod.moduleType == PS) {
      if (mod.moduleLayerType == Pixel) {
        xo = xUpper;
        yo = yUpper;
        xp = xLower;
        yp = yLower;
        zp = zLower;
        rtp = rtLower;
      } else {
        xo = xLower;
        yo = yLower;
        xp = xUpper;
        yp = yUpper;
        zp = zUpper;
        rtp = rtUpper;
        pHitInverted = true;
      }
    } else {
      xo = xUpper;
      yo = yUpper;
      xp = xLower;
      yp = yLower;
      zp = zLower;
      rtp = rtLower;
    }

    const bool isEndcap = (mod.subdet == Endcap);

    // Algebraic trig: sin(atan(r/z)) = r/hypot, cos(atan(r/z)) = |z|/hypot
    const float hypot_rz = alpaka::math::sqrt(acc, rtp * rtp + zp * zp);
    const float sinA = rtp / hypot_rz;
    const float cosA = alpaka::math::abs(acc, zp) / hypot_rz;

    // sin(A+B) via angle-addition identity; endcap: B=pi/2 so sin(A+pi/2)=cosA
    // The tilt module on the positive z-axis has negative drdz slope in r-z plane and vice versa
    float sinApB;
    if (isEndcap) {
      sinApB = cosA;
    } else {
      const float inv_hypot_drdz = 1.f / alpaka::math::sqrt(acc, 1.f + mod.drdz * mod.drdz);
      sinApB = sinA * inv_hypot_drdz + cosA * mod.drdz * inv_hypot_drdz;
    }

    float moduleSeparation = mod.moduleSep;

    // Sign flips if the pixel is later layer
    if (mod.isGloballyInner == pHitInverted) {
      moduleSeparation *= -1;
    }

    float drprime = moduleSeparation * sinA / sinApB;

    float drprime_x, drprime_y;  // drprime * {sin,cos}(atan(slope))
    // Algebraic: sin(atan(slope)) = |slope|/sqrt(1+slope^2), cos(atan(slope)) = 1/sqrt(1+slope^2)
    const float slope = mod.slope;
    if (edm::isFinite(slope)) {
      const float inv_hypot_slope = 1.f / alpaka::math::sqrt(acc, 1.f + slope * slope);
      drprime_x = drprime * ((xp > 0.f) - (xp < 0.f)) * alpaka::math::abs(acc, slope) * inv_hypot_slope;
      drprime_y = drprime * ((yp > 0.f) - (yp < 0.f)) * inv_hypot_slope;
    } else {
      drprime_x = drprime * ((xp > 0.f) - (xp < 0.f));
      drprime_y = 0.f;
    }

    float xa = xp + drprime_x;  // anchor x (the guessed position on the strip module plane)
    float ya = yp + drprime_y;  // anchor y

    // Compute the new strip hit position (handle slope = infinity and slope = 0 cases)
    float xn, yn;
    if (edm::isNotFinite(slope)) {
      xn = xa;
      yn = yo;
    } else if (slope == 0) {
      xn = xo;
      yn = ya;
    } else {
      xn = (slope * xa + (1.f / slope) * xo - ya + yo) / (slope + (1.f / slope));
      yn = (xn - xa) * slope + ya;
    }

    float absdzprime = alpaka::math::abs(acc, moduleSeparation * cosA / sinApB);

    float abszn;
    if (mod.moduleLayerType == Pixel) {
      abszn = alpaka::math::abs(acc, zp) + absdzprime;
    } else {
      abszn = alpaka::math::abs(acc, zp) - absdzprime;
    }

    float zn = abszn * ((zp > 0) ? 1 : -1);

    shiftedCoords[0] = xn;
    shiftedCoords[1] = yn;
    shiftedCoords[2] = zn;
  }

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool runMiniDoubletDefaultAlgoBarrel(TAcc const& acc,
                                                                      ModuleMDData const& mod,
                                                                      float& dz,
                                                                      float& dPhi,
                                                                      float& dPhiChange,
                                                                      float& shiftedX,
                                                                      float& shiftedY,
                                                                      float& shiftedZ,
                                                                      float& noShiftedDphi,
                                                                      float& noShiftedDphiChange,
                                                                      float xLower,
                                                                      float yLower,
                                                                      float zLower,
                                                                      float rtLower,
                                                                      float xUpper,
                                                                      float yUpper,
                                                                      float zUpper,
                                                                      float rtUpper,
                                                                      const float ptCut) {
    dz = zLower - zUpper;
    const float dzCut = mod.moduleType == PS ? 2.f : 10.f;
    const float sign = ((dz > 0) - (dz < 0)) * ((zLower > 0) - (zLower < 0));
    const float invertedcrossercut = (alpaka::math::abs(acc, dz) > 2) * sign;

    if ((alpaka::math::abs(acc, dz) >= dzCut) || (invertedcrossercut > 0)) {
      return false;
    }

    float miniCut = mod.moduleLayerType == Pixel ? dPhiThreshold(acc, rtLower, mod, ptCut)
                                                 : dPhiThreshold(acc, rtUpper, mod, ptCut);

    float x1, y1, x2, y2, r1sq, r2sq;
    float shiftedRt2 = 0.f;

    if (mod.isTilted) {
      float shiftedCoords[3];
      shiftStripHits(acc, mod, shiftedCoords, xLower, yLower, zLower, rtLower, xUpper, yUpper, zUpper, rtUpper);
      float xn = shiftedCoords[0];
      float yn = shiftedCoords[1];
      shiftedRt2 = xn * xn + yn * yn;

      if (mod.moduleLayerType == Pixel) {
        shiftedX = xn;
        shiftedY = yn;
        shiftedZ = zUpper;
        x1 = xLower;
        y1 = yLower;
        x2 = xn;
        y2 = yn;
        r1sq = rtLower * rtLower;
        r2sq = shiftedRt2;
      } else {
        shiftedX = xn;
        shiftedY = yn;
        shiftedZ = zLower;
        x1 = xn;
        y1 = yn;
        x2 = xUpper;
        y2 = yUpper;
        r1sq = shiftedRt2;
        r2sq = rtUpper * rtUpper;
      }
    } else {
      shiftedX = 0.f;
      shiftedY = 0.f;
      shiftedZ = 0.f;
      x1 = xLower;
      y1 = yLower;
      x2 = xUpper;
      y2 = yUpper;
      r1sq = rtLower * rtLower;
      r2sq = rtUpper * rtUpper;
    }

    // Cross-product pre-checks: Pade [2,2] approximant overestimates tan(miniCut)
    const float crossDPhi = x1 * y2 - x2 * y1;
    const float dotDPhi = x1 * x2 + y1 * y2;
    const float miniCutSq = miniCut * miniCut;
    const float tanMiniCut = alpaka::math::sqrt(acc, miniCutSq / (1.f - (2.f / 3.f) * miniCutSq));
    const float absCrossDPhi = alpaka::math::abs(acc, crossDPhi);
    if (dotDPhi <= 0.f || absCrossDPhi >= tanMiniCut * dotDPhi)
      return false;

    const float rInnerSq = alpaka::math::min(acc, r1sq, r2sq);
    const float dotDPhiChange = dotDPhi - rInnerSq;
    if (dotDPhiChange <= 0.f || absCrossDPhi >= tanMiniCut * dotDPhiChange)
      return false;

    // Cut #2: dphi difference
    // Ref to original code: https://github.com/slava77/cms-tkph2-ntuple/blob/184d2325147e6930030d3d1f780136bc2dd29ce6/doubletAnalysis.C#L3085
    dPhi = alpaka::math::atan2(acc, crossDPhi, dotDPhi);
    noShiftedDphi = mod.isTilted ? cms::alpakatools::deltaPhi(acc, xLower, yLower, xUpper, yUpper) : dPhi;

    if (alpaka::math::abs(acc, dPhi) >= miniCut)
      return false;

    // Cut #3: The dphi change going from lower Hit to upper Hit
    // Ref to original code: https://github.com/slava77/cms-tkph2-ntuple/blob/184d2325147e6930030d3d1f780136bc2dd29ce6/doubletAnalysis.C#L3076
    // dPhiChange should be calculated so that the upper hit has higher rt.
    // The strip hit shifting should guarantee rt ordering, but we check explicitly for safety.
    dPhiChange = alpaka::math::atan2(acc, (r1sq < r2sq) ? crossDPhi : -crossDPhi, dotDPhiChange);
    if (mod.isTilted) {
      noShiftedDphiChange = rtLower < rtUpper ? deltaPhiChange(acc, xLower, yLower, xUpper, yUpper)
                                              : deltaPhiChange(acc, xUpper, yUpper, xLower, yLower);
    } else {
      noShiftedDphiChange = dPhiChange;
    }

    return alpaka::math::abs(acc, dPhiChange) < miniCut;
  }

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool runMiniDoubletDefaultAlgoEndcap(TAcc const& acc,
                                                                      ModuleMDData const& mod,
                                                                      float& drt,
                                                                      float& dPhi,
                                                                      float& dPhiChange,
                                                                      float& shiftedX,
                                                                      float& shiftedY,
                                                                      float& shiftedZ,
                                                                      float& noShiftedDphi,
                                                                      float& noShiftedDphichange,
                                                                      float xLower,
                                                                      float yLower,
                                                                      float zLower,
                                                                      float rtLower,
                                                                      float xUpper,
                                                                      float yUpper,
                                                                      float zUpper,
                                                                      float rtUpper,
                                                                      const float ptCut) {
    // Cut #1: dz cut. The dz difference can't be larger than 1cm. (max separation is 4mm for modules in the endcap)
    // Ref to original code: https://github.com/slava77/cms-tkph2-ntuple/blob/184d2325147e6930030d3d1f780136bc2dd29ce6/doubletAnalysis.C#L3093
    // For PS module in case when it is tilted a different dz (after the strip hit shift) is calculated later.
    float dz = zLower - zUpper;  // Not const since later it might change depending on the type of module

    const float dzCut = 1.f;

    if (alpaka::math::abs(acc, dz) >= dzCut) {
      return false;
    }
    // Cut #2: drt cut. The drt difference can't be larger than 1cm. (max separation is 4mm for modules in the endcap)
    // Ref to original code: https://github.com/slava77/cms-tkph2-ntuple/blob/184d2325147e6930030d3d1f780136bc2dd29ce6/doubletAnalysis.C#L3100
    const float drtCut = mod.moduleType == PS ? 2.f : 10.f;
    drt = rtLower - rtUpper;
    if (alpaka::math::abs(acc, drt) >= drtCut) {
      return false;
    }
    float xn = 0, yn = 0, zn = 0;

    float shiftedCoords[3];
    shiftStripHits(acc, mod, shiftedCoords, xLower, yLower, zLower, rtLower, xUpper, yUpper, zUpper, rtUpper);

    xn = shiftedCoords[0];
    yn = shiftedCoords[1];
    zn = shiftedCoords[2];

    float x1, y1, x2, y2;
    if (mod.moduleType == PS) {
      if (mod.moduleLayerType == Pixel) {
        shiftedX = xn;
        shiftedY = yn;
        shiftedZ = zUpper;
        x1 = xLower;
        y1 = yLower;
        x2 = xn;
        y2 = yn;
      } else {
        shiftedX = xn;
        shiftedY = yn;
        shiftedZ = zLower;
        x1 = xn;
        y1 = yn;
        x2 = xUpper;
        y2 = yUpper;
      }
    } else {
      shiftedX = xn;
      shiftedY = yn;
      shiftedZ = zUpper;
      x1 = xLower;
      y1 = yLower;
      x2 = xn;
      y2 = yn;
    }

    const float crossDPhi = x1 * y2 - x2 * y1;
    const float dotDPhi = x1 * x2 + y1 * y2;

    // |dPhi| < pi/2
    if (dotDPhi <= 0.f)
      return false;

    // |dPhi| < pi/4 (since dotDPhi > 0, equivalent to |tan(dPhi)| < 1)
    if (alpaka::math::abs(acc, crossDPhi) >= dotDPhi)
      return false;

    // dz needs to change if it is a PS module where the strip hits are shifted in order to properly account for the case when a tilted module falls under "endcap logic"
    // if it was an endcap it will have zero effect
    if (mod.moduleType == PS) {
      dz = mod.moduleLayerType == Pixel ? zLower - zn : zUpper - zn;
    }

    const float absDz = alpaka::math::abs(acc, dz);
    const float tanDPhi = alpaka::math::abs(acc, crossDPhi) / dotDPhi;
    const float miniLum = tanDPhi / absDz * kDeltaZLum;

    const float rt = mod.moduleLayerType == Pixel ? rtLower : rtUpper;
    const float sdSlopeSin = alpaka::math::min(acc, rt * k2Rinv1GeVf / ptCut, kSinAlphaMax);
    const float looseCutDPhi = sdSlopeSin + alpaka::math::sqrt(acc, mod.miniMulsAndPVoff + miniLum * miniLum);

    // Algebraic dPhi pre-check: |sin(dPhi)| < looseCutDPhi.
    // looseCutDPhi = sdSlopeSin + sqrt(mulsAndPVoff + miniLum^2) >= sin(exact_cut)
    // via sin(A+B) <= sin(A) + B, with A = asin(sdSlopeSin), B = sqrt(...).
    // Lagrange identity: cross^2 + dot^2 = |r1|^2*|r2|^2, so sin^2(dPhi) = cross^2/(cross^2+dot^2).
    const float crossSq = crossDPhi * crossDPhi;
    const float r1r2sq = crossSq + dotDPhi * dotDPhi;

    if (crossSq >= looseCutDPhi * looseCutDPhi * r1r2sq)
      return false;

    // dPhiChange pre-check: in endcap, dPhiChange = dPhi * (1+dzFrac)/dzFrac.
    // So |dPhiChange| >= cut implies |dPhi| >= cut * dzFrac/(1+dzFrac).
    // Padding looseCutDPhi with 0.5*s^3 gives an upper bound on the exact angle.
    const float dzFrac = absDz / alpaka::math::abs(acc, zLower);
    const float looseCutDPhiChange =
        (looseCutDPhi + 0.5f * sdSlopeSin * sdSlopeSin * sdSlopeSin) * dzFrac / (1.f + dzFrac);

    if (crossSq >= looseCutDPhiChange * looseCutDPhiChange * r1r2sq)
      return false;

    // Cut #3: dphi
    dPhi = alpaka::math::atan2(acc, crossDPhi, dotDPhi);

    float miniCut = mod.moduleLayerType == Pixel ? dPhiThreshold(acc, rtLower, mod, ptCut, dPhi, dz)
                                                 : dPhiThreshold(acc, rtUpper, mod, ptCut, dPhi, dz);

    if (alpaka::math::abs(acc, dPhi) >= miniCut) {
      return false;
    }

    // Cut #4: dPhiChange
    // Ref to original code: https://github.com/slava77/cms-tkph2-ntuple/blob/184d2325147e6930030d3d1f780136bc2dd29ce6/doubletAnalysis.C#L3119-L3124

    // dzFrac already computed above for dPhiChange pre-check
    dPhiChange = dPhi / dzFrac * (1.f + dzFrac);
    noShiftedDphi = cms::alpakatools::deltaPhi(acc, xLower, yLower, xUpper, yUpper);
    noShiftedDphichange = noShiftedDphi / dzFrac * (1.f + dzFrac);

    return alpaka::math::abs(acc, dPhiChange) < miniCut;
  }

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool runMiniDoubletDefaultAlgo(TAcc const& acc,
                                                                ModuleMDData const& mod,
                                                                float& dz,
                                                                float& dPhi,
                                                                float& dPhiChange,
                                                                float& shiftedX,
                                                                float& shiftedY,
                                                                float& shiftedZ,
                                                                float& noShiftedDphi,
                                                                float& noShiftedDphiChange,
                                                                float xLower,
                                                                float yLower,
                                                                float zLower,
                                                                float rtLower,
                                                                float xUpper,
                                                                float yUpper,
                                                                float zUpper,
                                                                float rtUpper,
                                                                const float ptCut,
                                                                uint16_t clustSizeLower,
                                                                uint16_t clustSizeUpper,
                                                                const uint16_t clustSizeCut) {
    if (clustSizeLower > clustSizeCut or clustSizeUpper > clustSizeCut) {
      return false;
    }
    if (mod.subdet == Barrel) {
      return runMiniDoubletDefaultAlgoBarrel(acc,
                                             mod,
                                             dz,
                                             dPhi,
                                             dPhiChange,
                                             shiftedX,
                                             shiftedY,
                                             shiftedZ,
                                             noShiftedDphi,
                                             noShiftedDphiChange,
                                             xLower,
                                             yLower,
                                             zLower,
                                             rtLower,
                                             xUpper,
                                             yUpper,
                                             zUpper,
                                             rtUpper,
                                             ptCut);
    } else {
      return runMiniDoubletDefaultAlgoEndcap(acc,
                                             mod,
                                             dz,
                                             dPhi,
                                             dPhiChange,
                                             shiftedX,
                                             shiftedY,
                                             shiftedZ,
                                             noShiftedDphi,
                                             noShiftedDphiChange,
                                             xLower,
                                             yLower,
                                             zLower,
                                             rtLower,
                                             xUpper,
                                             yUpper,
                                             zUpper,
                                             rtUpper,
                                             ptCut);
    }
  }

  // Hoist module-constant data once per module to avoid redundant SoA loads per hit pair.
  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE ModuleMDData
  loadModuleMDData(TAcc const& acc, ModulesConst modules, uint16_t lowerModuleIndex, const float ptCut) {
    ModuleMDData mod;
    mod.lowerModuleIndex = lowerModuleIndex;
    mod.subdet = modules.subdets()[lowerModuleIndex];
    mod.side = modules.sides()[lowerModuleIndex];
    mod.moduleType = modules.moduleType()[lowerModuleIndex];
    mod.moduleLayerType = modules.moduleLayerType()[lowerModuleIndex];
    mod.iL = modules.layers()[lowerModuleIndex] - 1;
    mod.isTilted = (mod.subdet == Barrel && mod.side != Center);
    mod.isGloballyInner = modules.isGloballyInner()[lowerModuleIndex];
    mod.slope = modules.dxdys()[lowerModuleIndex];
    mod.drdz = modules.drdzs()[lowerModuleIndex];
    mod.moduleSep = moduleGapSize(modules, lowerModuleIndex);
    mod.frame = sensorFrame(acc, modules, lowerModuleIndex);

    // Pre-compute dPhiThreshold module-constant parts
    float rLayNominal = (mod.subdet == Barrel) ? kMiniRminMeanBarrel[mod.iL] : kMiniRminMeanEndcap[mod.iL];
    mod.miniPVoff = 0.1f / rLayNominal;
    mod.miniMuls = (mod.subdet == Barrel) ? kMiniMulsPtScaleBarrel[mod.iL] * 3.f / ptCut
                                          : kMiniMulsPtScaleEndcap[mod.iL] * 3.f / ptCut;
    mod.miniMulsAndPVoff = mod.miniMuls * mod.miniMuls + mod.miniPVoff * mod.miniPVoff;
    mod.sqrtMiniMulsAndPVoff = alpaka::math::sqrt(acc, mod.miniMulsAndPVoff);

    if (mod.isTilted) {
      float drdzThresh;
      if (mod.moduleType == PS and mod.moduleLayerType == Strip) {
        drdzThresh = modules.drdzs()[lowerModuleIndex];
      } else {
        drdzThresh = modules.drdzs()[modules.partnerModuleIndices()[lowerModuleIndex]];
      }
      mod.miniTilt2 = 0.25f * (kPixelPSZpitch * kPixelPSZpitch) * (drdzThresh * drdzThresh) /
                      (1.f + drdzThresh * drdzThresh) / mod.moduleSep;
    } else {
      mod.miniTilt2 = 0.f;
    }
    return mod;
  }

  // CountMiniDoublets writes, per lower hit, the decisions of its pairs with upper hit j < kMDPassMaskBits as a bit
  // mask; CreateMiniDoublets evaluates only the accepted pairs and every pair with a larger j.
  using MDPassMaskType = uint64_t;
  constexpr int kMDPassMaskBits = std::numeric_limits<MDPassMaskType>::digits;

  struct CreateMiniDoublets {
    ALPAKA_FN_ACC void operator()(Acc2D const& acc,
                                  ModulesConst modules,
                                  HitsBaseConst hitsBase,
                                  HitsExtendedConst hitsExtended,
                                  HitsRangesConst hitsRanges,
                                  MiniDoublets mds,
                                  MiniDoubletsBuild mdsBuild,
                                  MiniDoubletsOccupancy mdsOccupancy,
                                  ObjectRangesConst ranges,
                                  const MDPassMaskType* mdPassMask,
                                  const float ptCut,
                                  const uint16_t clustSizeCut) const {
      for (uint16_t lowerModuleIndex : cms::alpakatools::uniform_elements_y(acc, modules.nLowerModules())) {
        int nLowerHits = hitsRanges.hitRangesnLower()[lowerModuleIndex];
        int nUpperHits = hitsRanges.hitRangesnUpper()[lowerModuleIndex];
        if (hitsRanges.hitRangesLower()[lowerModuleIndex] == -1)
          continue;
        unsigned int upHitArrayIndex = hitsRanges.hitRangesUpper()[lowerModuleIndex];
        unsigned int loHitArrayIndex = hitsRanges.hitRangesLower()[lowerModuleIndex];

        ModuleMDData mod = loadModuleMDData(acc, modules, lowerModuleIndex, ptCut);

        for (int lowerHitIndex : cms::alpakatools::uniform_elements_x(acc, nLowerHits)) {
          unsigned int lowerHitArrayIndex = loHitArrayIndex + lowerHitIndex;
          float xLower = hitsBase.xs()[lowerHitArrayIndex];
          float yLower = hitsBase.ys()[lowerHitArrayIndex];
          float zLower = hitsBase.zs()[lowerHitArrayIndex];
          float rtLower = hitsExtended.rts()[lowerHitArrayIndex];
          uint16_t clustSizeLower = hitsBase.clustsize()[lowerHitArrayIndex];

          // Ascending upper hit index, as in the full pair loop: the pairs recorded by CountMiniDoublets, then the
          // pairs past the mask.
          MDPassMaskType passBits = mdPassMask[lowerHitArrayIndex];
          int unrecordedUpperHitIndex = kMDPassMaskBits;
          while (passBits != 0 || unrecordedUpperHitIndex < nUpperHits) {
            int upperHitIndex;
            if (passBits != 0) {
              upperHitIndex = alpaka::ffs(acc, static_cast<std::make_signed_t<MDPassMaskType>>(passBits)) - 1;
              passBits &= passBits - 1;  // clear the lowest set bit (found above)
            } else {
              upperHitIndex = unrecordedUpperHitIndex++;
            }

            unsigned int upperHitArrayIndex = upHitArrayIndex + upperHitIndex;
            float xUpper = hitsBase.xs()[upperHitArrayIndex];
            float yUpper = hitsBase.ys()[upperHitArrayIndex];
            float zUpper = hitsBase.zs()[upperHitArrayIndex];
            float rtUpper = hitsExtended.rts()[upperHitArrayIndex];
            uint16_t clustSizeUpper = hitsBase.clustsize()[upperHitArrayIndex];

            float dz, dphi, dphichange, shiftedX, shiftedY, shiftedZ, noShiftedDphi, noShiftedDphiChange;
            bool success = runMiniDoubletDefaultAlgo(acc,
                                                     mod,
                                                     dz,
                                                     dphi,
                                                     dphichange,
                                                     shiftedX,
                                                     shiftedY,
                                                     shiftedZ,
                                                     noShiftedDphi,
                                                     noShiftedDphiChange,
                                                     xLower,
                                                     yLower,
                                                     zLower,
                                                     rtLower,
                                                     xUpper,
                                                     yUpper,
                                                     zUpper,
                                                     rtUpper,
                                                     ptCut,
                                                     clustSizeLower,
                                                     clustSizeUpper,
                                                     clustSizeCut);
            if (!success)
              continue;
            int totOccupancyMDs = alpaka::atomicAdd(
                acc, &mdsOccupancy.totOccupancyMDs()[lowerModuleIndex], 1u, alpaka::hierarchy::Threads{});
            if (totOccupancyMDs >= (ranges.miniDoubletModuleOccupancy()[lowerModuleIndex])) {
#ifdef WARNINGS
              printf(
                  "Mini-doublet excess alert! Module index = %d, Occupancy = %d\n", lowerModuleIndex, totOccupancyMDs);
#endif
            } else {
              int mdModuleIndex =
                  alpaka::atomicAdd(acc, &mdsOccupancy.nMDs()[lowerModuleIndex], 1u, alpaka::hierarchy::Threads{});
              unsigned int mdIndex = ranges.miniDoubletModuleIndices()[lowerModuleIndex] + mdModuleIndex;

              addMDToMemory(acc,
                            mds,
                            mdsBuild,
                            hitsBase,
                            hitsExtended,
                            mod,
                            lowerHitArrayIndex,
                            upperHitArrayIndex,
                            dz,
                            dphi,
                            dphichange,
                            shiftedX,
                            shiftedY,
                            shiftedZ,
                            noShiftedDphi,
                            noShiftedDphiChange,
                            mdIndex);
            }
          }
        }
      }
    }
  };

  struct CountMiniDoublets {
    ALPAKA_FN_ACC void operator()(Acc2D const& acc,
                                  ModulesConst modules,
                                  HitsBaseConst hitsBase,
                                  HitsExtendedConst hitsExtended,
                                  HitsRangesConst hitsRanges,
                                  ObjectRanges ranges,
                                  MDPassMaskType* mdPassMask,
                                  const float ptCut,
                                  const uint16_t clustSizeCut) const {
      for (uint16_t lowerModuleIndex : cms::alpakatools::uniform_elements_y(acc, modules.nLowerModules())) {
        int nLowerHits = hitsRanges.hitRangesnLower()[lowerModuleIndex];
        int nUpperHits = hitsRanges.hitRangesnUpper()[lowerModuleIndex];
        if (hitsRanges.hitRangesLower()[lowerModuleIndex] == -1)
          continue;
        unsigned int upHitArrayIndex = hitsRanges.hitRangesUpper()[lowerModuleIndex];
        unsigned int loHitArrayIndex = hitsRanges.hitRangesLower()[lowerModuleIndex];

        ModuleMDData mod = loadModuleMDData(acc, modules, lowerModuleIndex, ptCut);

        for (int lowerHitIndex : cms::alpakatools::uniform_elements_x(acc, nLowerHits)) {
          unsigned int lowerHitArrayIndex = loHitArrayIndex + lowerHitIndex;
          float xLower = hitsBase.xs()[lowerHitArrayIndex];
          float yLower = hitsBase.ys()[lowerHitArrayIndex];
          float zLower = hitsBase.zs()[lowerHitArrayIndex];
          float rtLower = hitsExtended.rts()[lowerHitArrayIndex];
          uint16_t clustSizeLower = hitsBase.clustsize()[lowerHitArrayIndex];

          MDPassMaskType passBits = 0;
          int nPass = 0;
          for (int upperHitIndex = 0; upperHitIndex < nUpperHits; ++upperHitIndex) {
            unsigned int upperHitArrayIndex = upHitArrayIndex + upperHitIndex;
            float xUpper = hitsBase.xs()[upperHitArrayIndex];
            float yUpper = hitsBase.ys()[upperHitArrayIndex];
            float zUpper = hitsBase.zs()[upperHitArrayIndex];
            float rtUpper = hitsExtended.rts()[upperHitArrayIndex];
            uint16_t clustSizeUpper = hitsBase.clustsize()[upperHitArrayIndex];

            float dz, dphi, dphichange, shiftedX, shiftedY, shiftedZ, noShiftedDphi, noShiftedDphiChange;
            bool success = runMiniDoubletDefaultAlgo(acc,
                                                     mod,
                                                     dz,
                                                     dphi,
                                                     dphichange,
                                                     shiftedX,
                                                     shiftedY,
                                                     shiftedZ,
                                                     noShiftedDphi,
                                                     noShiftedDphiChange,
                                                     xLower,
                                                     yLower,
                                                     zLower,
                                                     rtLower,
                                                     xUpper,
                                                     yUpper,
                                                     zUpper,
                                                     rtUpper,
                                                     ptCut,
                                                     clustSizeLower,
                                                     clustSizeUpper,
                                                     clustSizeCut);
            if (success) {
              ++nPass;
              if (upperHitIndex < kMDPassMaskBits)
                passBits |= MDPassMaskType(1) << upperHitIndex;
            }
          }
          mdPassMask[lowerHitArrayIndex] = passBits;
          if (nPass > 0)
            alpaka::atomicAdd(
                acc, &ranges.miniDoubletModuleOccupancy()[lowerModuleIndex], nPass, alpaka::hierarchy::Threads{});
        }
      }
    }
  };

  struct CreateMDArrayRangesGPU {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc, ModulesConst modules, ObjectRanges ranges) const {
      // implementation is 1D with a single block
      ALPAKA_ASSERT_ACC((alpaka::getWorkDiv<alpaka::Grid, alpaka::Blocks>(acc)[0] == 1));

      // Declare variables in shared memory and set to 0
      int& nTotalMDs = alpaka::declareSharedVar<int, __COUNTER__>(acc);
      if (cms::alpakatools::once_per_block(acc)) {
        nTotalMDs = 0;
      }
      alpaka::syncBlockThreads(acc);

      for (uint16_t i : cms::alpakatools::uniform_elements(acc, modules.nLowerModules())) {
        const int occupancy = ranges.miniDoubletModuleOccupancy()[i];
        const unsigned int nTotMDs = alpaka::atomicAdd(acc, &nTotalMDs, occupancy, alpaka::hierarchy::Threads{});
        ranges.miniDoubletModuleIndices()[i] = nTotMDs;
      }

      // Wait for all threads to finish before reporting final values
      alpaka::syncBlockThreads(acc);
      if (cms::alpakatools::once_per_block(acc)) {
        ranges.miniDoubletModuleIndices()[modules.nLowerModules()] = nTotalMDs;
        ranges.nTotalMDs() = nTotalMDs;
      }
    }
  };

  struct AddMiniDoubletRangesToEventExplicit {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  ModulesConst modules,
                                  MiniDoubletsOccupancy mdsOccupancy,
                                  ObjectRanges ranges,
                                  HitsRangesConst hitsRanges) const {
      // implementation is 1D with a single block
      ALPAKA_ASSERT_ACC((alpaka::getWorkDiv<alpaka::Grid, alpaka::Blocks>(acc)[0] == 1));

      for (uint16_t i : cms::alpakatools::uniform_elements(acc, modules.nLowerModules())) {
        if (mdsOccupancy.nMDs()[i] == 0 or hitsRanges.hitRanges()[i][0] == -1) {
          ranges.mdRanges()[i][0] = -1;
          ranges.mdRanges()[i][1] = -1;
        } else {
          ranges.mdRanges()[i][0] = ranges.miniDoubletModuleIndices()[i];
          ranges.mdRanges()[i][1] = ranges.miniDoubletModuleIndices()[i] + mdsOccupancy.nMDs()[i] - 1;
        }
      }
    }
  };
}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst

#endif
