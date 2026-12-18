// The trig-free bounds that decide a cut before its trig must decide only where the exact cut decides the same way.
// Each bound is compared with its exact cut on a dense scan of its inputs around the cut edges, and on edge inputs.
#define CATCH_CONFIG_MAIN
#include <catch2/catch_all.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"

#include "RecoTracker/LSTCore/interface/alpaka/MiniDoubletsDeviceCollection.h"
#include "RecoTracker/LSTCore/interface/alpaka/ModulesDeviceCollection.h"
#include "RecoTracker/LSTCore/interface/alpaka/SegmentsDeviceCollection.h"
#include "RecoTracker/LSTCore/src/alpaka/LSTEvent.h"
#include "RecoTracker/LSTCore/src/alpaka/Hit.h"
#include "RecoTracker/LSTCore/src/alpaka/MiniDoublet.h"
#include "RecoTracker/LSTCore/src/alpaka/Segment.h"
#include "RecoTracker/LSTCore/src/alpaka/Triplet.h"
#include "RecoTracker/LSTCore/src/alpaka/Quintuplet.h"

using namespace ALPAKA_ACCELERATOR_NAMESPACE;
using namespace ALPAKA_ACCELERATOR_NAMESPACE::lst;

namespace {
  constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
  constexpr float kInf = std::numeric_limits<float>::infinity();
  // Edge values added to every scanned input.
  const std::vector<float> kEdgeValues = {0.f, 1e-30f, -1e-30f, -0.5f, kNaN, kInf, -kInf};
  // Factors that place a scanned value just below, at and just above a cut edge.
  const std::vector<double> kEdgeFactors = {0.,
                                            0.5,
                                            0.99,
                                            1. - 1e-4,
                                            1. - 1e-5,
                                            1. - 1e-6,
                                            1. - 1e-7,
                                            1.,
                                            1. + 1e-7,
                                            1. + 1e-6,
                                            1. + 1e-5,
                                            1. + 1e-4,
                                            1.01,
                                            2.};

  struct PointingCase {
    float sinSlope, resCut, sinBetaInSq, r2;
  };
  struct DAlphaCase {
    float sinBfield, resMuls, dAlpha;
  };
  struct ChordCase {
    float xIn, yIn, xOut, yOut, center, halfWidth;
  };
  // Decision of the bound (pointing: 0/1/2, -1 undecided; dAlpha: 1 = rejected; chord: -1/0/1) and of the exact cut.
  struct Decisions {
    int fast, exact;
  };

  struct PointingKernel {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc, PointingCase const* in, Decisions* out, uint32_t n) const {
      for (uint32_t i : cms::alpakatools::uniform_elements(acc, n)) {
        out[i].fast = pointingDecisionBound(in[i].sinSlope, in[i].resCut, in[i].sinBetaInSq, in[i].r2);
        out[i].exact = pointingDecisionExact(acc, in[i].sinSlope, in[i].resCut, in[i].sinBetaInSq, in[i].r2);
      }
    }
  };

  struct DAlphaKernel {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc, DAlphaCase const* in, Decisions* out, uint32_t n) const {
      for (uint32_t i : cms::alpakatools::uniform_elements(acc, n)) {
        const DAlphaTerms terms{.sinBfield = in[i].sinBfield, .res = 0.f, .resMuls = in[i].resMuls};
        out[i].fast = rejectDAlphaByBound(acc, terms, in[i].dAlpha) ? 1 : 0;
        // The MD-MD cut of the segment selection.
        out[i].exact = (alpaka::math::abs(acc, in[i].dAlpha) < dAlphaMDMDThreshold(acc, terms)) ? 0 : 1;
      }
    }
  };

  struct ChordKernel {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc, ChordCase const* in, Decisions* out, uint32_t n) const {
      for (uint32_t i : cms::alpakatools::uniform_elements(acc, n)) {
        const ChordCase c = in[i];
        // The stored anchor phi of the inner MD and the barrel dPhiChange of segmentDPhiChangeBarrel.
        const float phiIn = cms::alpakatools::phi(acc, c.xIn, c.yIn);
        const float angle =
            cms::alpakatools::reducePhiRange(acc, cms::alpakatools::phi(acc, c.xOut - c.xIn, c.yOut - c.yIn) - phiIn);
        out[i].exact = (alpaka::math::abs(acc, c.center - angle) >= c.halfWidth) ? -1 : 1;
        float angleLo, angleHi;
        out[i].fast = chordAngleBounds(acc, c.xIn, c.yIn, c.xOut, c.yOut, angleLo, angleHi)
                          ? chordCutDecision(angleLo, angleHi, c.center, c.halfWidth)
                          : 0;
      }
    }
  };

  // Runs the kernel on every serial device and returns the decisions.
  template <typename TKernel, typename TCase>
  std::vector<Decisions> run(std::vector<TCase> const& cases) {
    auto const& devices = cms::alpakatools::devices<Platform>();
    REQUIRE(not devices.empty());
    Queue queue(devices[0]);
    const uint32_t n = cases.size();
    auto in_h = cms::alpakatools::make_host_buffer<TCase[]>(queue, n);
    std::copy(cases.begin(), cases.end(), in_h.data());
    auto in_d = cms::alpakatools::make_device_buffer<TCase[]>(queue, n);
    alpaka::memcpy(queue, in_d, in_h);
    auto out_d = cms::alpakatools::make_device_buffer<Decisions[]>(queue, n);
    alpaka::exec<Acc1D>(queue, cms::alpakatools::make_workdiv<Acc1D>(1, 256), TKernel{}, in_d.data(), out_d.data(), n);
    auto out_h = cms::alpakatools::make_host_buffer<Decisions[]>(queue, n);
    alpaka::memcpy(queue, out_h, out_d);
    alpaka::wait(queue);
    return std::vector<Decisions>(out_h.data(), out_h.data() + n);
  }

  std::vector<float> scan(float lo, float hi, int n) {
    std::vector<float> v(kEdgeValues);
    for (int i = 0; i <= n; ++i)
      v.push_back(lo + (hi - lo) * i / n);
    return v;
  }
}  // namespace

TEST_CASE("T3 pointing bounds decide as pointingDecisionExact") {
  std::vector<PointingCase> cases;
  for (float s : scan(0.f, kSinAlphaMax, 120)) {
    for (float c : scan(0.f, 0.6f, 60)) {
      for (float r2 : {1.f, 1e4f, 1e-4f, kInf, kNaN}) {
        // sinBetaInSq around both cut edges, sin(x)^2 r2 and sin(k x)^2 r2 for x = asin(s) + c.
        const double x = std::asin(double(s)) + c;
        for (double edge : {std::sin(x), std::sin(kT3PointingWiden * x)})
          for (double f : kEdgeFactors)
            cases.push_back({s, c, float(edge * edge * r2 * f), r2});
        for (float v : kEdgeValues)
          cases.push_back({s, c, v, r2});
      }
    }
  }
  const auto out = run<PointingKernel>(cases);
  std::size_t mismatches = 0, decided = 0;
  for (std::size_t i = 0; i < cases.size(); ++i) {
    decided += out[i].fast >= 0;
    mismatches += out[i].fast >= 0 and out[i].fast != out[i].exact;
  }
  INFO(cases.size() << " cases, " << decided << " decided by the bounds");
  CHECK(decided > 0);
  REQUIRE(mismatches == 0);
}

TEST_CASE("Segment dAlpha bound rejects only what the MD-MD cut rejects") {
  std::vector<DAlphaCase> cases;
  for (float s : scan(0.f, kSinAlphaMax, 400)) {
    for (float resMuls : scan(0.f, 0.5f, 50)) {
      const double edge = std::asin(double(s)) + resMuls;
      for (double f : kEdgeFactors) {
        cases.push_back({s, resMuls, float(edge * f)});
        cases.push_back({s, resMuls, float(-edge * f)});
      }
      for (float v : kEdgeValues)
        cases.push_back({s, resMuls, v});
    }
  }
  const auto out = run<DAlphaKernel>(cases);
  std::size_t wrongRejects = 0, rejects = 0;
  for (std::size_t i = 0; i < cases.size(); ++i) {
    rejects += out[i].fast;
    wrongRejects += out[i].fast == 1 and out[i].exact == 0;
  }
  INFO(cases.size() << " cases, " << rejects << " rejected by the bound");
  CHECK(rejects > 0);
  REQUIRE(wrongRejects == 0);
}

TEST_CASE("Barrel segment chord bounds decide as the atan2 cuts") {
  std::mt19937 rng(12345);
  std::uniform_real_distribution<float> radius(20.f, 120.f), phi(-kPi, kPi), stretch(0.01f, 0.6f), turn(-0.4f, 0.4f);
  std::vector<ChordCase> cases;
  for (int g = 0; g < 20000; ++g) {
    const float rIn = radius(rng), phiIn = phi(rng);
    const float rOut = rIn * (1.f + stretch(rng)), phiOut = phiIn + turn(rng);
    const float xIn = rIn * std::cos(phiIn), yIn = rIn * std::sin(phiIn);
    const float xOut = rOut * std::cos(phiOut), yOut = rOut * std::sin(phiOut);
    // Centers around both edges of the window, from the double-precision chord angle.
    const double angle = std::remainder(
        std::atan2(double(yOut) - yIn, double(xOut) - xIn) - std::atan2(double(yIn), double(xIn)), 2 * M_PI);
    for (float halfWidth : {1e-4f, 1e-3f, 1e-2f, 0.1f, 0.5f}) {
      for (double f : kEdgeFactors) {
        cases.push_back({xIn, yIn, xOut, yOut, float(angle + halfWidth * f), halfWidth});
        cases.push_back({xIn, yIn, xOut, yOut, float(angle - halfWidth * f), halfWidth});
      }
    }
    for (float v : kEdgeValues) {
      cases.push_back({xIn, yIn, xOut, yOut, v, 0.01f});
      cases.push_back({xIn, yIn, xOut, yOut, float(angle), v});
    }
  }
  // Degenerate geometries: hits on top of each other, at the origin, chord pointing inwards.
  cases.push_back({50.f, 0.f, 50.f, 0.f, 0.f, 0.01f});
  cases.push_back({0.f, 0.f, 50.f, 0.f, 0.f, 0.01f});
  cases.push_back({50.f, 0.f, 20.f, 0.f, 0.f, 0.01f});
  cases.push_back({50.f, 0.f, kNaN, 0.f, 0.f, 0.01f});
  cases.push_back({50.f, 0.f, kInf, 0.f, 0.f, 0.01f});
  const auto out = run<ChordKernel>(cases);
  std::size_t mismatches = 0, decided = 0;
  for (std::size_t i = 0; i < cases.size(); ++i) {
    decided += out[i].fast != 0;
    mismatches += out[i].fast != 0 and out[i].fast != out[i].exact;
  }
  INFO(cases.size() << " cases, " << decided << " decided by the bound");
  CHECK(decided > 0);
  REQUIRE(mismatches == 0);
}

namespace {
  // One T5 dBeta case: MDs 4 i .. 4 i + 3 on modules 0, 1, 2 and 3 (the last one barrel or endcap PS), inner segment
  // 2 i (MD 4 i -> 4 i + 1) and outer segment 2 i + 1 (MD 4 i + 2 -> 4 i + 3).
  struct DBetaKernel {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  ModulesConst modules,
                                  MiniDoubletsConst mds,
                                  SegmentsConst segments,
                                  Decisions* out,
                                  uint32_t n) const {
      for (uint32_t i : cms::alpakatools::uniform_elements(acc, n)) {
        const uint16_t lastModule = (i % 2 == 0) ? 3 : 4;
        out[i].fast = rejectDBetaByBound(acc,
                                         modules,
                                         mds,
                                         segments,
                                         0,
                                         1,
                                         2,
                                         lastModule,
                                         2 * i,
                                         2 * i + 1,
                                         4 * i,
                                         4 * i + 1,
                                         4 * i + 2,
                                         4 * i + 3)
                          ? 1
                          : 0;
        float dBeta;
        out[i].exact = runQuintupletdBetaCutBBBB(acc,
                                                 modules,
                                                 mds,
                                                 segments,
                                                 0,
                                                 1,
                                                 2,
                                                 lastModule,
                                                 2 * i,
                                                 2 * i + 1,
                                                 4 * i,
                                                 4 * i + 1,
                                                 4 * i + 2,
                                                 4 * i + 3,
                                                 dBeta,
                                                 0.8f)
                           ? 0
                           : 1;
      }
    }
  };
}  // namespace

TEST_CASE("T5 dBeta bound rejects only what runQuintupletdBetaCutBBBB rejects") {
  auto const& devices = cms::alpakatools::devices<Platform>();
  REQUIRE(not devices.empty());
  Queue queue(devices[0]);
  std::mt19937 rng(54321);
  std::uniform_real_distribution<double> uni(0., 1.);
  constexpr uint32_t kCases = 200000;
  // Modules 0-3 barrel PS (2S for 3), module 4 an endcap PS module: the bound's cases with a non-2S last module.
  ModulesDeviceCollection modulesDC(queue, 5, 1);
  auto mv = modulesDC.view().modules();
  for (int m = 0; m < 5; ++m) {
    mv.subdets()[m] = m < 4 ? Barrel : Endcap;
    mv.moduleType()[m] = m == 3 ? TwoS : PS;
    mv.edgeDx()[m] = 0.f;
    mv.edgeDy()[m] = 0.f;
  }
  MiniDoubletsDeviceCollection mdsDC(queue, 4 * kCases, 1);
  SegmentsDeviceCollection segmentsDC(queue, 2 * kCases, 1);
  auto md = mdsDC.view().miniDoublets();
  auto seg = segmentsDC.view().segments();
  const double radii[4] = {23., 36., 51., 68.};
  for (uint32_t i = 0; i < kCases; ++i) {
    // Hits on a circle of radius R through the origin region, with jitter of the hits and of the segment angles.
    const double pt = 0.8 + 50. * uni(rng) * uni(rng);
    const double radius = pt / (2. * k2Rinv1GeVf), phi0 = 2. * M_PI * uni(rng), charge = uni(rng) < 0.5 ? -1. : 1.;
    const double cotTheta = 4. * (uni(rng) - 0.5), jitter = 0.05 * uni(rng) * uni(rng);
    double x[4], y[4];
    for (int k = 0; k < 4; ++k) {
      const double r = radii[k] * (1. + 0.05 * (uni(rng) - 0.5));
      const double turn = std::asin(std::min(1., r / (2. * radius)));
      x[k] = r * std::cos(phi0 + charge * turn) + jitter * (uni(rng) - 0.5);
      y[k] = r * std::sin(phi0 + charge * turn) + jitter * (uni(rng) - 0.5);
      const uint32_t m = 4 * i + k;
      md.anchorX()[m] = x[k];
      md.anchorY()[m] = y[k];
      md.anchorZ()[m] = r * cotTheta;
      md.anchorRt()[m] = std::hypot(x[k], y[k]);
      md.anchorPhi()[m] = std::atan2(y[k], x[k]);
    }
    // Segment angles: the chord angle at the inner anchor (and at the outer anchor for the outer segment), shifted by
    // up to a few times the angle scale of the cut so that both sides of the cut edge are populated.
    auto chordAngle = [&](int a, int b, int at) {
      return std::remainder(std::atan2(y[b] - y[a], x[b] - x[a]) - std::atan2(y[at], x[at]), 2 * M_PI);
    };
    const double shift = 0.02 * std::pow(10., -2. * uni(rng)) * (uni(rng) - 0.5);
    seg.dPhiChanges()[2 * i] = __F2H(float(chordAngle(0, 1, 0) + shift * (uni(rng) - 0.5)));
    seg.dPhiChanges()[2 * i + 1] = __F2H(float(chordAngle(2, 3, 2) + shift * (uni(rng) - 0.5)));
    seg.dPhiChangeOuts()[2 * i + 1] = chordAngle(2, 3, 3) + shift;
    if (i % 1000 == 0)
      seg.dPhiChangeOuts()[2 * i + 1] = kEdgeValues[(i / 1000) % kEdgeValues.size()];
  }
  auto out_d = cms::alpakatools::make_device_buffer<Decisions[]>(queue, kCases);
  alpaka::exec<Acc1D>(queue,
                      cms::alpakatools::make_workdiv<Acc1D>(1, 256),
                      DBetaKernel{},
                      modulesDC.const_view().modules(),
                      mdsDC.const_view().miniDoublets(),
                      segmentsDC.const_view().segments(),
                      out_d.data(),
                      kCases);
  auto out_h = cms::alpakatools::make_host_buffer<Decisions[]>(queue, kCases);
  alpaka::memcpy(queue, out_h, out_d);
  alpaka::wait(queue);
  std::size_t wrongRejects = 0, rejects = 0, exactRejects = 0;
  for (uint32_t i = 0; i < kCases; ++i) {
    rejects += out_h[i].fast;
    exactRejects += out_h[i].exact;
    wrongRejects += out_h[i].fast == 1 and out_h[i].exact == 0;
  }
  INFO(kCases << " cases, " << exactRejects << " rejected by the cut, " << rejects << " by the bound");
  CHECK(rejects > 0);
  CHECK(exactRejects < kCases);
  REQUIRE(wrongRejects == 0);
}
