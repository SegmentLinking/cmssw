// See interface/othits/alpaka/OTCAHitsKernels.h.
#include <cmath>

#include <alpaka/alpaka.hpp>

#include "DataFormats/Math/interface/approx_atan2.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "RecoTracker/MkFitAlpaka/interface/othits/alpaka/OTCAHitsKernels.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::othits {

  using namespace cms::alpakatools;

  namespace {
    constexpr uint32_t kThreadsPerBlock = 128;

    struct KernelOTCAHits {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    ::mkfitdev::OTRecHitSoA::ConstView ot,
                                    int32_t const* pOffset,
                                    uint32_t const* hitStart,
                                    uint32_t const* keyStart,
                                    CAHitsParams params,
                                    ::reco::TrackingRecHitView hits) const {
        for (uint32_t k : uniform_elements(acc, params.nOT)) {
          const int32_t offset = pOffset[ot[k].module() - params.firstIndex];
          if (offset < 0)
            continue;
          auto hit = hits[hitStart[offset] + (k - keyStart[offset])];
          hit.xLocal() = ot[k].lx();
          hit.yLocal() = ot[k].ly();
          hit.xerrLocal() = ot[k].exx();
          hit.yerrLocal() = ot[k].eyy();
          // Phase2OTRecHitsSoAConverter: double gx = globalPosition.x() - bs.x0() (stored as float)
          const double gx = double(ot[k].gx()) - params.bsx;
          const double gy = double(ot[k].gy()) - params.bsy;
          const double gz = double(ot[k].gz()) - params.bsz;
          hit.xGlobal() = gx;
          hit.yGlobal() = gy;
          hit.zGlobal() = gz;
          hit.rGlobal() = std::sqrt(gx * gx + gy * gy);
          hit.iphi() = unsafe_atan2s<7>(gy, gx);
          hit.chargeAndStatus().charge = 0;
          hit.chargeAndStatus().status = {false, false, false, false, 0};
          hit.clusterSizeX() = -1;
          hit.clusterSizeY() = -1;
          hit.detectorIndex() = params.modulesInPixel + offset;
        }
      }
    };
  }  // namespace

  void runOTCAHits(Queue& queue,
                   ::mkfitdev::OTRecHitSoA::ConstView ot,
                   int32_t const* pOffset,
                   uint32_t const* hitStart,
                   uint32_t const* keyStart,
                   CAHitsParams const& params,
                   ::reco::TrackingRecHitView hits) {
    if (params.nOT == 0)
      return;
    const auto workDiv = make_workdiv<Acc1D>(divide_up_by(params.nOT, kThreadsPerBlock), kThreadsPerBlock);
    alpaka::exec<Acc1D>(queue, workDiv, KernelOTCAHits{}, ot, pOffset, hitStart, keyStart, params, hits);
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::othits
