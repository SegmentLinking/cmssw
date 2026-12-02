#ifndef RecoTracker_MkFitAlpaka_test_plugins_alpaka_MkFitFieldPcaTestKernels_h
#define RecoTracker_MkFitAlpaka_test_plugins_alpaka_MkFitFieldPcaTestKernels_h

// Device side of MkFitAlpakaFieldPcaTest: the closed-form tracker field and the beam-line PCA of interface/math on the
// device, for given points and track states.

#include <cstdint>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "RecoTracker/MkFitAlpaka/interface/math/PcaToBeamLine.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::fieldpcatest {

  // B (tesla) at the points xyz[3 i ...] into b[3 i ...]
  void fieldOnDevice(Queue& queue, float const* xyz, float* b, uint32_t n);

  // pcaFromFirstHitState of every track state, beam line `bl`
  void pcaOnDevice(Queue& queue,
                   ::mkfitdev::pca::TrackIn const* in,
                   ::mkfitdev::pca::BeamIn bl,
                   ::mkfitdev::pca::PcaOut* out,
                   uint32_t n);

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::fieldpcatest

#endif
