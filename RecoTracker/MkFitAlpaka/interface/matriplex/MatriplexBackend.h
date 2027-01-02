#ifndef RecoTracker_MkFitAlpaka_interface_matriplex_MatriplexBackend_h
#define RecoTracker_MkFitAlpaka_interface_matriplex_MatriplexBackend_h

// Per-backend lane width kNN and namespace aliases so that MkFitCore spellings (Matriplex::, vdt::, Config::, MPlexLS)
// work in ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev; include only from Alpaka-compiled sources.

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "RecoTracker/MkFitAlpaka/interface/matriplex/MatriplexCommon.h"
#include "RecoTracker/MkFitAlpaka/interface/matriplex/Matrix.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev {

#if defined(ALPAKA_ACC_GPU_CUDA_ENABLED) || defined(ALPAKA_ACC_GPU_HIP_ENABLED)
  constexpr ::mkfitdev::Matriplex::idx_t kNN = ::mkfitdev::kNNGpu;
#else
  constexpr ::mkfitdev::Matriplex::idx_t kNN = ::mkfitdev::kNNCpu;
#endif

  namespace Matriplex = ::mkfitdev::Matriplex;
  namespace vdt = ::mkfitdev::vdt;
  namespace Config = ::mkfitdev::Config;
  namespace Const = ::mkfitdev::Const;

  using ::mkfitdev::HH;
  using ::mkfitdev::LL;

  using ::mkfitdev::MPlex2H;
  using ::mkfitdev::MPlex2S;
  using ::mkfitdev::MPlex2V;
  using ::mkfitdev::MPlex52;
  using ::mkfitdev::MPlex55;
  using ::mkfitdev::MPlex56;
  using ::mkfitdev::MPlex5S;
  using ::mkfitdev::MPlex5V;
  using ::mkfitdev::MPlex65;
  using ::mkfitdev::MPlexHH;
  using ::mkfitdev::MPlexHS;
  using ::mkfitdev::MPlexHV;
  using ::mkfitdev::MPlexLL;
  using ::mkfitdev::MPlexLS;
  using ::mkfitdev::MPlexLV;
  using ::mkfitdev::MPlexQF;
  using ::mkfitdev::MPlexQI;
  using ::mkfitdev::MPlexQUH;

  using ::mkfitdev::cdist;
  using ::mkfitdev::getEta;
  using ::mkfitdev::getPhi;
  using ::mkfitdev::getTheta;
  using ::mkfitdev::hipo;
  using ::mkfitdev::squashPhiGeneral;
  using ::mkfitdev::squashPhiMinimal;

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev

#endif
