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

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst

#endif
