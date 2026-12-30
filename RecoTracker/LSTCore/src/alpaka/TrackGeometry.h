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
  // Largest difference of the curvatures of the first and the last three anchors in units of its error. Wide, because the
  // errors leave out the energy loss of electrons, interactions with the material and clusters shared by two particles.
  HOST_DEVICE_CONSTANT float kMaxCurvaturePull = 5.f;
  // Largest chi2 of the straight line in r-z through 3, 4 and 5 anchors: the same probability as three standard deviations
  // for the one, two and three degrees of freedom that are left. Not wider, because losing energy changes the curvature
  // and not the angle to the beam line.
  HOST_DEVICE_CONSTANT float kMaxRZLineChi2[3] = {9.f, 11.8f, 14.2f};

  // Variance of a position measured by a cell (strip or macro-pixel) of the given size.
  ALPAKA_FN_ACC ALPAKA_FN_INLINE constexpr float cellVariance(float size) { return size * size / 12.f; }

  // Variance of an anchor hit across a track with the direction (dx, dy) in the transverse plane: the width of the strip,
  // and the length of the strip or macro-pixel seen under the angle of the track.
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

  // Anchor hits of N mini-doublets in track order, the path length to each of them in the transverse plane and the
  // curvature of the path.
  template <int N>
  struct AnchorPath {
    float x[N], y[N], z[N], length[N], curvature;
  };

  template <int N, alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE AnchorPath<N> anchorPath(TAcc const& acc,
                                                          MiniDoubletsConst mds,
                                                          const unsigned int (&mdIndices)[N]) {
    AnchorPath<N> path;
    for (int i = 0; i < N; ++i) {
      path.x[i] = mds.anchorX()[mdIndices[i]];
      path.y[i] = mds.anchorY()[mdIndices[i]];
      path.z[i] = mds.anchorZ()[mdIndices[i]];
    }
    // The sum of the chords, each with the first-order correction for the curvature: arcLength() would need an asin.
    const float curv = curvature(acc, path.x[0], path.y[0], path.x[N / 2], path.y[N / 2], path.x[N - 1], path.y[N - 1]);
    path.curvature = curv;
    path.length[0] = 0.f;
    for (int i = 1; i < N; ++i) {
      const float dx = path.x[i] - path.x[i - 1], dy = path.y[i] - path.y[i - 1];
      const float chord2 = dx * dx + dy * dy;
      path.length[i] = path.length[i - 1] + alpaka::math::sqrt(acc, chord2) * (1.f + chord2 * curv * curv / 24.f);
    }
    return path;
  }

  // chi2 of the straight line z(path length) through the anchors, with the hit errors and the scattering in the layers.
  template <int N>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE float rzLineChi2(ModulesConst modules,
                                                  AnchorPath<N> const& path,
                                                  const uint16_t (&lowerModuleIndices)[N]) {
    const float cotTheta = (path.z[N - 1] - path.z[0]) / path.length[N - 1];
    const float cotTheta2 = cotTheta * cotTheta;
    const float angle = kScatteringPerCurvature * path.curvature;
    // Scattering is counted from two neighboring anchors in the middle, this one and the next: each layer between them and
    // an anchor further in or out moves that anchor by the angle times the path length. This is exact for three and four
    // anchors, for five the correlation of the last two is left out.
    constexpr int middle = N / 2 - 1;
    float weight[N], sumW = 0.f, meanL = 0.f, meanZ = 0.f;
    for (int i = 0; i < N; ++i) {
      float lever2 = 0.f;
      for (int j = i + 1; j <= middle; ++j)
        lever2 += (path.length[j] - path.length[i]) * (path.length[j] - path.length[i]);
      for (int j = middle + 1; j < i; ++j)
        lever2 += (path.length[i] - path.length[j]) * (path.length[i] - path.length[j]);
      weight[i] =
          1.f / (zVariance(modules, lowerModuleIndices[i], cotTheta2) + angle * angle * (1.f + cotTheta2) * lever2);
      sumW += weight[i];
      meanL += weight[i] * path.length[i];
      meanZ += weight[i] * path.z[i];
    }
    meanL /= sumW;
    meanZ /= sumW;
    float sumLL = 0.f, sumLZ = 0.f;
    for (int i = 0; i < N; ++i) {
      const float dl = path.length[i] - meanL;
      sumLL += weight[i] * dl * dl;
      sumLZ += weight[i] * dl * (path.z[i] - meanZ);
    }
    const float slope = sumLZ / sumLL;
    float chi2 = 0.f;
    for (int i = 0; i < N; ++i) {
      const float residual = path.z[i] - meanZ - slope * (path.length[i] - meanL);
      chi2 += weight[i] * residual * residual;
    }
    return chi2;
  }

  // chi2 of two sets of three anchors having the same curvature, with the hit errors and the scattering in the layers.
  template <int N, alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE float curvatureChi2(TAcc const& acc,
                                                     ModulesConst modules,
                                                     AnchorPath<N> const& path,
                                                     const uint16_t (&lowerModuleIndices)[N],
                                                     const int (&anchors1)[3],
                                                     const int (&anchors2)[3]) {
    // Derivative of the difference with respect to a transverse shift of each anchor.
    float derivative[N] = {0.f};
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
    for (int i = 0; i < N; ++i) {
      // The direction of the track is the chord between the neighbors, an approximation at the first and the last anchor.
      const int before = i == 0 ? 0 : i - 1, after = i == N - 1 ? N - 1 : i + 1;
      const float dx = path.x[after] - path.x[before], dy = path.y[after] - path.y[before];
      variance += derivative[i] * derivative[i] * transverseVariance(modules, lowerModuleIndices[i], dx, dy);
      if (i == 0)
        continue;
      float shift = 0.f;
      for (int j = i + 1; j < N; ++j)
        shift += derivative[j] * (path.length[j] - path.length[i]);
      scattering += shift * shift;
    }
    const float angle = kScatteringPerCurvature *
                        alpaka::math::max(acc, alpaka::math::abs(acc, curv[0]), alpaka::math::abs(acc, curv[1]));
    variance += scattering * angle * angle;
    return (curv[0] - curv[1]) * (curv[0] - curv[1]) / variance;
  }

  // Can the anchors of N mini-doublets belong to one helix? rzChi2 is their rzLineChi2.
  template <int N, alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool passHelixCuts(TAcc const& acc,
                                                    ModulesConst modules,
                                                    AnchorPath<N> const& path,
                                                    const uint16_t (&lowerModuleIndices)[N],
                                                    const float rzChi2) {
    static_assert(N == 4 || N == 5);
    return rzChi2 < kMaxRZLineChi2[N - 3] &&
           curvatureChi2(acc, modules, path, lowerModuleIndices, {0, 1, 2}, {N - 3, N - 2, N - 1}) <
               kMaxCurvaturePull * kMaxCurvaturePull;
  }

  // How well the anchors of a T4 or T5 fit one helix, inputs of their DNNs.
  struct HelixChi2 {
    float circle, rzLine;
  };

  template <int N, alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE float circleChi2(TAcc const& acc,
                                                  ModulesConst modules,
                                                  AnchorPath<N> const& path,
                                                  const uint16_t (&lowerModuleIndices)[N]) {
    static_assert(N == 4 || N == 5);
    if constexpr (N == 4)
      return curvatureChi2(acc, modules, path, lowerModuleIndices, {0, 1, 2}, {1, 2, 3});
    else  // Both halves against the whole, taken as independent: the two degrees of freedom of the circle.
      return curvatureChi2(acc, modules, path, lowerModuleIndices, {0, 1, 2}, {0, 2, 4}) +
             curvatureChi2(acc, modules, path, lowerModuleIndices, {2, 3, 4}, {0, 2, 4});
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst

#endif
