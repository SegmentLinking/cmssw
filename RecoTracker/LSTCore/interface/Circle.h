#ifndef RecoTracker_LSTCore_interface_Circle_h
#define RecoTracker_LSTCore_interface_Circle_h

#include <limits>
#include <tuple>

#include <alpaka/alpaka.hpp>

#include "FWCore/Utilities/interface/isFinite.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"

namespace lst {

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE std::tuple<float, float, float> computeRadiusFromThreeAnchorHits(
      TAcc const& acc, float x1, float y1, float x2, float y2, float x3, float y3) {
    float radius = 0.f;

    //first anchor hit - (x1,y1), second anchor hit - (x2,y2), third anchor hit - (x3, y3)

    float denom = (y1 - y3) * (x2 - x3) - (x1 - x3) * (y2 - y3);
    // Three points on a straight line: take the largest circle that a float can tell from the line.
    if (denom == 0.f)
      denom = std::numeric_limits<float>::epsilon() * ((x1 - x3) * (x1 - x3) + (y1 - y3) * (y1 - y3));
    float denomInv = 1.0f / denom;

    float xy1sqr = x1 * x1 + y1 * y1;

    float xy2sqr = x2 * x2 + y2 * y2;

    float xy3sqr = x3 * x3 + y3 * y3;

    float regressionCenterX = 0.5f * ((y3 - y2) * xy1sqr + (y1 - y3) * xy2sqr + (y2 - y1) * xy3sqr) * denomInv;

    float regressionCenterY = 0.5f * ((x2 - x3) * xy1sqr + (x3 - x1) * xy2sqr + (x1 - x2) * xy3sqr) * denomInv;

    float c = ((x2 * y3 - x3 * y2) * xy1sqr + (x3 * y1 - x1 * y3) * xy2sqr + (x1 * y2 - x2 * y1) * xy3sqr) * denomInv;

    if (regressionCenterX * regressionCenterX + regressionCenterY * regressionCenterY - c < 0) {
#ifdef WARNINGS
      printf("FATAL! r^2 < 0!\n");
#endif
      radius = -1.f;
    } else
      radius =
          alpaka::math::sqrt(acc, regressionCenterX * regressionCenterX + regressionCenterY * regressionCenterY - c);

    return std::make_tuple(radius, regressionCenterX, regressionCenterY);
  }

  // Signed curvature of the circle through three points.
  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE float curvature(
      TAcc const& acc, float x1, float y1, float x2, float y2, float x3, float y3) {
    const float dxIn = x2 - x1, dyIn = y2 - y1;
    const float dxOut = x3 - x2, dyOut = y3 - y2;
    const float dx = x3 - x1, dy = y3 - y1;
    return 2.f * (dxIn * dyOut - dyIn * dxOut) /
           alpaka::math::sqrt(acc, (dxIn * dxIn + dyIn * dyIn) * (dxOut * dxOut + dyOut * dyOut) * (dx * dx + dy * dy));
  }

  // Length of the arc over a chord of a circle; the chord itself when the circle is degenerate.
  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE float arcLength(TAcc const& acc, const float chord, const float radius) {
    if (edm::isFinite(radius) && radius > 0.f)
      return 2.f * radius * alpaka::math::asin(acc, alpaka::math::min(acc, chord / (2.f * radius), 1.f));
    return chord;
  }

}  //namespace lst

#endif
