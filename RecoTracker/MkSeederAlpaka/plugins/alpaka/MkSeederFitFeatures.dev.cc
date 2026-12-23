#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"

#include "MkSeederClean.h"
#include "MkSeederFitFeatureKernels.h"

// The launch of the classifier's fit features (clf_ext; MkSeederFitFeatureKernels.h).

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkseeder {

  void computeFitFeatures(Queue &queue, mkseeder::FitInputs const &fit, mkseeder::PcaInputs const &v) {
    if (v.cap == 0)
      return;
    using namespace cms::alpakatools;
    constexpr uint32_t kThreads = 64;
    alpaka::exec<Acc1D>(queue,
                        make_workdiv<Acc1D>(divide_up_by(fit::laneGroups(v.cap), kThreads), kThreads),
                        fitfeature::KernelComputeFitFeatures{},
                        fit,
                        v);
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkseeder
