#ifndef RecoTracker_LSTCore_interface_alpaka_SeedStateFit_h
#define RecoTracker_LSTCore_interface_alpaka_SeedStateFit_h

#include <Eigen/Core>  // Eigen::Matrix; before any SoA header

#include <cmath>
#include <cstdint>
#include <limits>

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaMath/interface/deltaPhi.h"
#include "RecoTracker/LSTCore/interface/SeedStateFitTypes.h"
#include "RecoTracker/LSTCore/interface/SeedStateSoA.h"
#include "RecoTracker/PixelTrackFitting/interface/alpaka/BrokenLine.h"

// The Broken Line Fit of a hit list with its state at the last hit, and the checks of that state.
namespace ALPAKA_ACCELERATOR_NAMESPACE::lst {

  // NaN parameters and covariance, so that a consumer testing only std::isfinite rejects it.
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void setUnfit(::lst::FittedState& state, uint32_t stateHit) {
    constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
    auto& row = state.row;
    row.x = row.y = row.z = row.phi = row.cotTheta = row.kappa = kNaN;
    for (int i = 0; i < 6; ++i)
      row.covCircle[i] = kNaN;
    for (int i = 0; i < 3; ++i)
      row.covLine[i] = kNaN;
    row.charge = 0;
    state.stateHit = stateHit;
    state.status = static_cast<uint8_t>(::lst::SeedStateStatus::kNotFitted);
    state.nFit = 0;
    state.refFallback = 0;
  }

  using ::lst::checkState;

  // Static shared memory per block: 48 KiB on the GPUs, alpaka's block-shared capacity on the CPU backends (47 KiB by
  // default). alpaka checks the latter only by an assertion that a release build may drop, so the fit kernels check
  // against both limits at compile time.
  constexpr uint32_t kFitSharedBytesGPU = 48u << 10;
  constexpr uint32_t kFitSharedBytesCPU = alpaka::BlockSharedDynMemberAllocKiB << 10;

  // The smaller of the two limits
  constexpr uint32_t kFitSharedBytes =
      kFitSharedBytesGPU < kFitSharedBytesCPU ? kFitSharedBytesGPU : kFitSharedBytesCPU;

  // Threads per block of the fit kernels of N hits on the GPUs: the largest multiple of 8, at most 64, whose per-thread
  // scratches (brokenline::kFitScratchDoubles<N> doubles) fit in kFitSharedBytes. Kernels and launches share it.
  template <uint32_t N>
  constexpr uint32_t fitThreadsPerBlock() {
    uint32_t threads = 64;
    while (threads > 8 && threads * brokenline::kFitScratchDoubles<N> * sizeof(double) > kFitSharedBytes)
      threads -= 8;
    return threads;
  }

  // The Broken Line Fit of N hits in the global frame, with the state at the last hit and the fit corrections off.
  // lineFitOuter runs before circleFitOuter, which modifies the data that the line fit reads.
  // The scratch of the lane `lane` is laid out with element stride S (element e at scratch[e * S + lane]).
  template <int N, uint32_t S, typename TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void fitState(TAcc const& acc,
                                               ::lst::FitHit const* fitHits,
                                               float bField,
                                               ::lst::FittedState& state,
                                               double* scratch,
                                               uint32_t lane) {
    ::riemannFit::Matrix3xNd<N> hits;
    Eigen::Matrix<float, 6, N> hitsCov;
    for (int i = 0; i < N; ++i) {
      hits(0, i) = fitHits[i].x;
      hits(1, i) = fitHits[i].y;
      hits(2, i) = fitHits[i].z;
      for (int k = 0; k < 6; ++k)
        hitsCov(k, i) = fitHits[i].cov[k];
    }
    const double field = bField;
    ::riemannFit::Vector4d fastFit;
    brokenline::fastFit(acc, hits, fastFit);
    brokenline::LaneScratch<N, S> laneScratch(scratch, lane);
    auto& data = laneScratch.prepared;
    auto& fitWs = laneScratch.workspace;
    const brokenline::FitContext ctx{false, nullptr, nullptr, 0.};
    brokenline::prepareBrokenLineData(acc, hits, hitsCov, fastFit, field, data, fitWs, ctx);
    brokenline::OuterLineState line;
    brokenline::lineFitOuter(acc, hits, hitsCov, fastFit, field, data, fitWs, line);
    brokenline::OuterCircleState circle;
    brokenline::circleFitOuter(acc, hits, hitsCov, fastFit, field, data, fitWs, circle);

    auto& row = state.row;
    row.x = circle.point(0);
    row.y = circle.point(1);
    row.z = line.par(1);
    row.phi = static_cast<float>(cms::alpakatools::reducePhiRange(acc, circle.par(0)));
    row.cotTheta = line.par(0);
    row.kappa = circle.par(2);
    row.covCircle[0] = circle.cov(0, 0);
    row.covCircle[1] = circle.cov(0, 1);
    row.covCircle[2] = circle.cov(1, 1);
    row.covCircle[3] = circle.cov(0, 2);
    row.covCircle[4] = circle.cov(1, 2);
    row.covCircle[5] = circle.cov(2, 2);
    row.covLine[0] = line.cov(0, 0);
    row.covLine[1] = line.cov(0, 1);
    row.covLine[2] = line.cov(1, 1);
    row.charge = circle.qCharge;
    state.nFit = N;
    state.refFallback = circle.refFallback;
    state.status = static_cast<uint8_t>(checkState(row));
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst

#endif
