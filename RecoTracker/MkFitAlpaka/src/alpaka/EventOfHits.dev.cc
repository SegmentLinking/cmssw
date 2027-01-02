// Host-callable entry points of the device EventOfHits build and the device hit input.
#include <vector>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/EventOfHitsProduct.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/alpaka/DeviceHitsBuild.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/alpaka/EventOfHitsBuild.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/alpaka/EventOfHitsDeviceCollections.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/EventOfHitsSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/HitSoA.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/hits/EventOfHitsKernels.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/inputs/DeviceHitsKernel.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::hits {
  bool runBuildEventOfHits(Queue& queue,
                           uint32_t nHits,
                           EventOfHitsDeviceCollection& product,
                           std::vector<::mkfitdev::DeadRegionDev> const& deads) {
    auto view = product.view();
    return buildEventOfHits(
        queue, nHits, EventOfHitsViews{view.hits(), view.layers(), view.binnedHits(), view.bins()}, deads);
  }

  void runFillHitsFromDeviceInputs(Queue& queue, DeviceHitInputs const& in, ::mkfitdev::HitSoA::View hits) {
    fillHitsFromDeviceInputs(queue, in, hits);
  }
}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::hits
