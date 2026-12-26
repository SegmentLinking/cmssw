#ifndef RecoTracker_LSTCore_src_alpaka_TrackGeometry_h
#define RecoTracker_LSTCore_src_alpaka_TrackGeometry_h

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"

#include "RecoTracker/LSTCore/interface/alpaka/Common.h"
#include "RecoTracker/LSTCore/interface/Circle.h"
#include "RecoTracker/LSTCore/interface/MiniDoubletsSoA.h"
#include "RecoTracker/LSTCore/interface/ModulesSoA.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::lst {

  // Scattering angle in one layer over the curvature of the track (cm), both go as 1 / pT. The value is the one of a
  // layer with a few percent of a radiation length.
  HOST_DEVICE_CONSTANT float kScatteringPerCurvature = 0.3f;

  // Variance of a position measured by a cell (strip or macro-pixel) of the given size.
  ALPAKA_FN_ACC ALPAKA_FN_INLINE constexpr float cellVariance(float size) { return size * size / 12.f; }

  // Variance of an anchor hit across a track with the direction (dx, dy) in the transverse plane: the width of the strip,
  // and the length of a 2S endcap strip seen under the angle of the track.
  ALPAKA_FN_ACC ALPAKA_FN_INLINE float transverseVariance(ModulesConst modules,
                                                          const uint16_t moduleIndex,
                                                          const float dx,
                                                          const float dy) {
    const float acrossTrack = dx * modules.edgeDy()[moduleIndex] - dy * modules.edgeDx()[moduleIndex];
    const float width = modules.moduleType()[moduleIndex] == TwoS ? kWidth2S : kWidthPS;
    return cellVariance(width) + acrossTrack * acrossTrack / (3.f * (dx * dx + dy * dy));
  }

  // Variance of an anchor hit along z. A strip is long along z in the barrel and along r in the endcap, a macro-pixel is
  // taken as perpendicular to the track.
  ALPAKA_FN_ACC ALPAKA_FN_INLINE float zVariance(ModulesConst modules,
                                                 const uint16_t moduleIndex,
                                                 const float cotTheta2) {
    return modules.moduleType()[moduleIndex] == TwoS
               ? cellVariance(kStrip2SZpitch) * (modules.subdets()[moduleIndex] == Endcap ? cotTheta2 : 1.f)
               : cellVariance(kPixelPSZpitch) * (1.f + cotTheta2);
  }

  constexpr int kT5Anchors = Params_T5::kBaseLayers;

  // Anchor hits of a T5 in track order and the path length to each of them in the transverse plane.
  struct AnchorPath {
    float x[kT5Anchors], y[kT5Anchors], z[kT5Anchors], length[kT5Anchors];
  };

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE AnchorPath anchorPath(TAcc const& acc,
                                                       MiniDoubletsConst mds,
                                                       const unsigned int (&mdIndices)[kT5Anchors]) {
    AnchorPath path;
    for (int i = 0; i < kT5Anchors; ++i) {
      path.x[i] = mds.anchorX()[mdIndices[i]];
      path.y[i] = mds.anchorY()[mdIndices[i]];
      path.z[i] = mds.anchorZ()[mdIndices[i]];
    }
    // The sum of the chords, each with the first-order correction for the curvature: arcLength() would need an asin.
    const float curv = curvature(acc,
                                 path.x[0],
                                 path.y[0],
                                 path.x[kT5Anchors / 2],
                                 path.y[kT5Anchors / 2],
                                 path.x[kT5Anchors - 1],
                                 path.y[kT5Anchors - 1]);
    path.length[0] = 0.f;
    for (int i = 1; i < kT5Anchors; ++i) {
      const float dx = path.x[i] - path.x[i - 1], dy = path.y[i] - path.y[i - 1];
      const float chord2 = dx * dx + dy * dy;
      path.length[i] = path.length[i - 1] + alpaka::math::sqrt(acc, chord2) * (1.f + chord2 * curv * curv / 24.f);
    }
    return path;
  }

  // chi2 of the straight line z(path length) through the anchors.
  ALPAKA_FN_ACC ALPAKA_FN_INLINE float rzLineChi2(ModulesConst modules,
                                                  AnchorPath const& path,
                                                  const uint16_t (&lowerModuleIndices)[kT5Anchors]) {
    const float cotTheta = (path.z[kT5Anchors - 1] - path.z[0]) / path.length[kT5Anchors - 1];
    const float cotTheta2 = cotTheta * cotTheta;
    float weight[kT5Anchors], sumW = 0.f, meanL = 0.f, meanZ = 0.f;
    for (int i = 0; i < kT5Anchors; ++i) {
      weight[i] = 1.f / zVariance(modules, lowerModuleIndices[i], cotTheta2);
      sumW += weight[i];
      meanL += weight[i] * path.length[i];
      meanZ += weight[i] * path.z[i];
    }
    meanL /= sumW;
    meanZ /= sumW;
    float sumLL = 0.f, sumLZ = 0.f;
    for (int i = 0; i < kT5Anchors; ++i) {
      const float dl = path.length[i] - meanL;
      sumLL += weight[i] * dl * dl;
      sumLZ += weight[i] * dl * (path.z[i] - meanZ);
    }
    const float slope = sumLZ / sumLL;
    float chi2 = 0.f;
    for (int i = 0; i < kT5Anchors; ++i) {
      const float residual = path.z[i] - meanZ - slope * (path.length[i] - meanL);
      chi2 += weight[i] * residual * residual;
    }
    return chi2;
  }

  // chi2 of two sets of three anchors having the same curvature, with the hit errors and the scattering in the layers.
  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE float curvatureChi2(TAcc const& acc,
                                                     ModulesConst modules,
                                                     AnchorPath const& path,
                                                     const uint16_t (&lowerModuleIndices)[kT5Anchors],
                                                     const int (&anchors1)[3],
                                                     const int (&anchors2)[3]) {
    // Derivative of the difference with respect to a transverse shift of each anchor.
    float derivative[kT5Anchors] = {0.f};
    float curv[2];
    for (int set : {0, 1}) {
      const int (&anchors)[3] = set == 0 ? anchors1 : anchors2;
      const int in = anchors[0], middle = anchors[1], out = anchors[2];
      const float sign = set == 0 ? 2.f : -2.f;
      const float lengthIn = path.length[middle] - path.length[in];
      const float lengthOut = path.length[out] - path.length[middle];
      derivative[in] += sign / (lengthIn * (lengthIn + lengthOut));
      derivative[middle] -= sign / (lengthIn * lengthOut);
      derivative[out] += sign / (lengthOut * (lengthIn + lengthOut));
      curv[set] = curvature(acc, path.x[in], path.y[in], path.x[middle], path.y[middle], path.x[out], path.y[out]);
    }
    float variance = 0.f, scattering = 0.f;
    for (int i = 0; i < kT5Anchors; ++i) {
      const int before = i == 0 ? 0 : i - 1, after = i == kT5Anchors - 1 ? kT5Anchors - 1 : i + 1;
      const float dx = path.x[after] - path.x[before], dy = path.y[after] - path.y[before];
      variance += derivative[i] * derivative[i] * transverseVariance(modules, lowerModuleIndices[i], dx, dy);
      if (i == 0)
        continue;
      float shift = 0.f;
      for (int j = i + 1; j < kT5Anchors; ++j)
        shift += derivative[j] * (path.length[j] - path.length[i]);
      scattering += shift * shift;
    }
    const float angle = kScatteringPerCurvature *
                        alpaka::math::max(acc, alpaka::math::abs(acc, curv[0]), alpaka::math::abs(acc, curv[1]));
    variance += scattering * angle * angle;
    return (curv[0] - curv[1]) * (curv[0] - curv[1]) / variance;
  }

  // How well the anchors of a T5 fit one helix, inputs of the T5 DNN.
  struct HelixChi2 {
    float circle, rzLine;
  };

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE HelixChi2 helixChi2(TAcc const& acc,
                                                     ModulesConst modules,
                                                     MiniDoubletsConst mds,
                                                     const unsigned int (&mdIndices)[kT5Anchors],
                                                     const uint16_t (&lowerModuleIndices)[kT5Anchors]) {
    const AnchorPath path = anchorPath(acc, mds, mdIndices);
    // Both halves against the whole, taken as independent: the two degrees of freedom of the circle.
    return {curvatureChi2(acc, modules, path, lowerModuleIndices, {0, 1, 2}, {0, 2, 4}) +
                curvatureChi2(acc, modules, path, lowerModuleIndices, {2, 3, 4}, {0, 2, 4}),
            rzLineChi2(modules, path, lowerModuleIndices)};
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst

#endif
