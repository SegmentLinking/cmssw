// Kernels of MkFitAlpakaFieldPcaTest (see MkFitFieldPcaTestKernels.h).
#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "RecoTracker/MkFitAlpaka/interface/math/TkBfield.h"
#include "RecoTracker/MkFitAlpaka/test/plugins/alpaka/MkFitFieldPcaTestKernels.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::fieldpcatest {

  namespace {
    struct KernelField {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc, float const* xyz, float* b, uint32_t n) const {
        for (uint32_t i : cms::alpakatools::uniform_elements(acc, n))
          ::mkfitdev::field::tkBfield(xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2], b[3 * i], b[3 * i + 1], b[3 * i + 2]);
      }
    };

    struct KernelPca {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    ::mkfitdev::pca::TrackIn const* in,
                                    ::mkfitdev::pca::BeamIn bl,
                                    ::mkfitdev::pca::PcaOut* out,
                                    uint32_t n) const {
        for (uint32_t i : cms::alpakatools::uniform_elements(acc, n))
          ::mkfitdev::pca::pcaFromFirstHitState(in[i], bl, out[i]);
      }
    };
  }  // namespace

  void fieldOnDevice(Queue& queue, float const* xyz, float* b, uint32_t n) {
    constexpr uint32_t kBlock = 128;
    alpaka::exec<Acc1D>(queue,
                        cms::alpakatools::make_workdiv<Acc1D>(cms::alpakatools::divide_up_by(n, kBlock), kBlock),
                        KernelField{},
                        xyz,
                        b,
                        n);
  }

  void pcaOnDevice(Queue& queue,
                   ::mkfitdev::pca::TrackIn const* in,
                   ::mkfitdev::pca::BeamIn bl,
                   ::mkfitdev::pca::PcaOut* out,
                   uint32_t n) {
    constexpr uint32_t kBlock = 64;
    alpaka::exec<Acc1D>(queue,
                        cms::alpakatools::make_workdiv<Acc1D>(cms::alpakatools::divide_up_by(n, kBlock), kBlock),
                        KernelPca{},
                        in,
                        bl,
                        out,
                        n);
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::fieldpcatest
