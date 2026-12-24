// The two boundary places of the port against CMSSW's trajectory-state classes: the seed state of the build producer
// (plugins/MkFitAlpakaSeedState.h) and the CCS conversions it and the output conversion use
// (interface/tracks/TrackStateConversion.h). No MkFitCore header, so it holds however MkFitCore stores track errors.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#include <catch2/catch_all.hpp>

#include "DataFormats/GeometrySurface/interface/Plane.h"
#include "DataFormats/GeometryVector/interface/GlobalPoint.h"
#include "DataFormats/GeometryVector/interface/GlobalVector.h"
#include "DataFormats/TrajectoryState/interface/PTrajectoryStateOnDet.h"
#include "MagneticField/UniformEngine/interface/UniformMagneticField.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackStateConversion.h"
#include "RecoTracker/MkFitAlpaka/plugins/MkFitAlpakaSeedState.h"
#include "TrackingTools/TrajectoryParametrization/interface/CurvilinearTrajectoryError.h"
#include "TrackingTools/TrajectoryParametrization/interface/GlobalTrajectoryParameters.h"
#include "TrackingTools/TrajectoryState/interface/FreeTrajectoryState.h"
#include "TrackingTools/TrajectoryState/interface/TrajectoryStateOnSurface.h"
#include "TrackingTools/TrajectoryState/interface/TrajectoryStateTransform.h"

namespace {

  using namespace mkfitdev::trackstate;
  using Matrix66 = ROOT::Math::SMatrix<double, 6>;

  // float storage: a few roundings per Jacobian entry and matrix-product sum, well within this many epsilons of |chain|
  constexpr double kTol = 64 * std::numeric_limits<float>::epsilon();

  const UniformMagneticField kField(3.8f);

  struct State {
    GlobalPoint pos;
    GlobalVector mom;
    int charge;
  };

  // both charges, central to forward, several azimuths, pT from near the HLT cut to high; the position on a barrel
  // layer or, forward, on an endcap disk, along the direction of flight
  std::vector<State> states() {
    std::vector<State> out;
    for (int charge : {1, -1})
      for (double eta : {0.3, -1.4, 2.2, -2.9})
        for (double phi : {0.4, 2.9, -1.8})
          for (double pt : {0.9, 7., 60.}) {
            const bool forward = std::abs(eta) > 1.5;
            const double r = forward ? 120. / std::sinh(std::abs(eta)) : 25.;
            const double alpha = phi + 0.05;
            out.push_back({GlobalPoint(r * std::cos(alpha), r * std::sin(alpha), r * std::sinh(eta)),
                           GlobalVector(pt * std::cos(phi), pt * std::sin(phi), pt * std::sinh(eta)),
                           charge});
          }
    return out;
  }

  // a seed-like curvilinear covariance (q/p, lambda, phi, xT, yT) with correlations
  AlgebraicSymMatrix55 curvilinearCov(double qop) {
    const double sigma[5] = {0.03 * std::abs(qop), 2e-3, 1.5e-3, 4e-3, 6e-3};
    AlgebraicSymMatrix55 rho = ROOT::Math::SMatrixIdentity();
    rho(0, 2) = 0.4;
    rho(2, 3) = -0.5;
    rho(1, 4) = -0.6;
    rho(0, 3) = -0.2;
    AlgebraicSymMatrix55 cov;
    for (int i = 0; i < 5; ++i)
      for (int j = i; j < 5; ++j)
        cov(i, j) = rho(i, j) * sigma[i] * sigma[j];
    return cov;
  }

  // the port's input: global parameters, curvilinear errors in the leading 5x5
  void portInput(GlobalTrajectoryParameters const& gtp,
                 AlgebraicSymMatrix55 const& cov,
                 SVector6& par,
                 SMatrixSym66& err) {
    const auto& x = gtp.position();
    const auto& p = gtp.momentum();
    par = SVector6(x.x(), x.y(), x.z(), p.x(), p.y(), p.z());
    err = SMatrixSym66();
    for (int i = 0; i < 5; ++i)
      for (int j = i; j < 5; ++j)
        err(i, j) = cov(i, j);
  }

  template <typename M>
  Matrix66 absOf(M const& m) {
    Matrix66 a;
    for (int i = 0; i < 6; ++i)
      for (int j = 0; j < 6; ++j)
        a(i, j) = std::abs(double(m(i, j)));
    return a;
  }

  // |B| |A| |C| |A|^T |B|^T, element by element the size that float rounding along B A C A^T B^T is measured against
  Matrix66 roundingScale(Matrix66 const& absB, Matrix66 const& absA, AlgebraicSymMatrix55 const& cov) {
    Matrix66 absC;
    for (int i = 0; i < 5; ++i)
      for (int j = 0; j < 5; ++j)
        absC(i, j) = std::abs(cov(i, j));
    const Matrix66 ba = absB * absA;
    return ba * absC * ROOT::Math::Transpose(ba);
  }

  // the port's two Jacobians at its parameters: curvilinear -> CCS at par (global), CCS -> curvilinear at ccs
  Matrix66 absToCCS(SVector6 const& par, int charge) {
    return absOf(jacobianCurvilinearToCCS(par[3], par[4], par[5], charge));
  }
  Matrix66 absFromCCS(SVector6 const& ccs, int charge) {
    return absOf(jacobianCCSToCurvilinear(
        ccs[3], std::cos(ccs[4]), std::sin(ccs[4]), std::cos(ccs[5]), std::sin(ccs[5]), charge));
  }

  // d(x, y, z, px, py, pz) / d(x, y, z, 1/pT, phi, theta), written here from px = cos(phi) / (1/pT),
  // py = sin(phi) / (1/pT), pz = cot(theta) / (1/pT)
  Matrix66 jacobianCCSToCartesian(GlobalVector const& p) {
    const double pt = p.perp();
    Matrix66 jac;
    for (int i = 0; i < 3; ++i)
      jac(i, i) = 1.;
    jac(3, 3) = -pt * p.x();
    jac(3, 4) = -p.y();
    jac(4, 3) = -pt * p.y();
    jac(4, 4) = p.x();
    jac(5, 3) = -pt * p.z();
    jac(5, 5) = -p.mag2() / pt;  // -pT / sin^2(theta)
    return jac;
  }

  // |got - want| <= kTol * scale; keeps the largest |got - want| / (float epsilon * scale) for the summary line
  struct Comparison {
    double worst = 0.;
    void check(double got, double want, double scale, char const* what, int i, int j = -1) {
      const double diff = std::abs(got - want);
      worst = std::max(worst, diff / (std::numeric_limits<float>::epsilon() * scale));
      INFO(what << " (" << i << ", " << j << "): " << got << " vs " << want << ", scale " << scale);
      CHECK(diff <= kTol * scale);
    }
    void summary(char const* name) const {
      std::printf("%s: largest difference %.1f float epsilons of its scale (tolerance %.0f)\n",
                  name,
                  worst,
                  kTol / std::numeric_limits<float>::epsilon());
    }
  };

  // global parameters against x and p, each to the size of its vector
  void checkGlobal(Comparison& cmp, SVector6 const& par, GlobalPoint const& x, GlobalVector const& p) {
    const double want[6] = {x.x(), x.y(), x.z(), p.x(), p.y(), p.z()};
    for (int k = 0; k < 6; ++k)
      cmp.check(par[k], want[k], k < 3 ? x.mag() : p.mag(), "parameter", k);
  }

}  // namespace

TEST_CASE("curvilinear -> CCS -> curvilinear returns the input", "[SeedStateConversion]") {
  Comparison cmp;
  for (auto const& s : states()) {
    const GlobalTrajectoryParameters gtp(s.pos, s.mom, s.charge, &kField);
    const auto cov = curvilinearCov(gtp.signedInverseMomentum());
    SVector6 par;
    SMatrixSym66 err;
    portInput(gtp, cov, par, err);
    const Matrix66 toCCS = absToCCS(par, s.charge);
    convertFromGlbCurvilinearToCCS(par, err, s.charge);
    const Matrix66 scale = roundingScale(absFromCCS(par, s.charge), toCCS, cov);
    convertFromCCSToGlbCurvilinear(par, err, s.charge);
    checkGlobal(cmp, par, gtp.position(), gtp.momentum());
    for (int i = 0; i < 5; ++i)
      for (int j = i; j < 5; ++j)
        cmp.check(err(i, j), cov(i, j), scale(i, j), "curvilinear error", i, j);
  }
  cmp.summary("round trip");
}

TEST_CASE("CCS state against CMSSW's parameters and the Cartesian errors it derives from the curvilinear ones",
          "[SeedStateConversion]") {
  Comparison cmp;
  for (auto const& s : states()) {
    const GlobalTrajectoryParameters gtp(s.pos, s.mom, s.charge, &kField);
    const auto cov = curvilinearCov(gtp.signedInverseMomentum());
    const FreeTrajectoryState fts(gtp, CurvilinearTrajectoryError(cov));
    const AlgebraicSymMatrix66 cartesian = fts.cartesianError().matrix();
    SVector6 par;
    SMatrixSym66 err;
    portInput(gtp, cov, par, err);
    const Matrix66 toCCS = absToCCS(par, s.charge);
    convertFromGlbCurvilinearToCCS(par, err, s.charge);
    const auto& p = gtp.momentum();
    cmp.check(par[3], 1. / p.perp(), 1. / p.perp(), "1/pT", 3);
    cmp.check(par[4], p.phi(), M_PI, "phi", 4);
    cmp.check(par[5], p.theta(), M_PI, "theta", 5);
    const Matrix66 jac = jacobianCCSToCartesian(p);
    Matrix66 ccs;
    for (int i = 0; i < 6; ++i)
      for (int j = 0; j < 6; ++j)
        ccs(i, j) = err(i, j);
    const Matrix66 fromPort = jac * ccs * ROOT::Math::Transpose(jac);
    const Matrix66 scale = roundingScale(absOf(jac), toCCS, cov);
    for (int i = 0; i < 6; ++i)
      for (int j = i; j < 6; ++j)
        cmp.check(fromPort(i, j), cartesian(i, j), scale(i, j), "Cartesian error", i, j);
  }
  cmp.summary("Cartesian reference");
}

TEST_CASE("seed starting state -> seed row -> output unpacking -> curvilinear returns the starting state",
          "[SeedStateConversion]") {
  Comparison cmp;
  for (auto const& s : states()) {
    // a module plane through the position: barrel (normal radial) or endcap (normal along z)
    const bool forward = std::abs(s.mom.eta()) > 1.5;
    const GlobalVector radial(s.pos.x() / s.pos.perp(), s.pos.y() / s.pos.perp(), 0.f);
    const Surface::RotationType rotation =
        forward ? Surface::RotationType(GlobalVector(1.f, 0.f, 0.f), GlobalVector(0.f, 1.f, 0.f))
                : Surface::RotationType(GlobalVector(-radial.y(), radial.x(), 0.f), GlobalVector(0.f, 0.f, 1.f));
    const auto plane = Plane::build(s.pos, rotation);
    const GlobalTrajectoryParameters gtp(s.pos, s.mom, s.charge, &kField);
    const TrajectoryStateOnSurface onPlane(
        gtp, CurvilinearTrajectoryError(curvilinearCov(gtp.signedInverseMomentum())), *plane);
    const PTrajectoryStateOnDet start = trajectoryStateTransform::persistentState(onPlane, 1);
    const auto ref = trajectoryStateTransform::transientState(start, plane.get(), &kField);

    // the seed row: the build producer's function
    mkfitdev::TrackParams params;
    mkfitdev::TrackErrors errors;
    int16_t charge = 0;
    mkfitdev::seedStateInCCS(start, *plane, kField, params, errors, charge);

    // the row unpacked as MkFitAlpakaOutputTrackConverter unpacks it, then its conversion
    SVector6 param;
    for (int k = 0; k < 6; ++k)
      param[k] = params.v[k];
    SMatrixSym66 err;
    std::memcpy(err.Array(), errors.v, sizeof(mkfitdev::TrackErrors::v));
    const Matrix66 fromCCS = absFromCCS(param, charge);
    convertFromCCSToGlbCurvilinear(param, err, charge);

    CHECK(charge == ref.charge());
    const GlobalTrajectoryParameters& refPar = ref.globalParameters();
    const AlgebraicSymMatrix55 refCov = ref.curvilinearError().matrix();
    SVector6 refGlobal;
    SMatrixSym66 unused;
    portInput(refPar, refCov, refGlobal, unused);
    const Matrix66 scale = roundingScale(fromCCS, absToCCS(refGlobal, charge), refCov);
    checkGlobal(cmp, param, refPar.position(), refPar.momentum());
    for (int i = 0; i < 5; ++i)
      for (int j = i; j < 5; ++j)
        cmp.check(err(i, j), refCov(i, j), scale(i, j), "curvilinear error", i, j);
  }
  cmp.summary("seed row");
}
