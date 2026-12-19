#ifndef RecoTracker_MkFitAlpaka_interface_outconv_OutConvSoA_h
#define RecoTracker_MkFitAlpaka_interface_outconv_OutConvSoA_h

// Row t = TrackSoA row t: TSCBLBuilderNoMaterial's beam-line state of the first-hit state, for the host converter;
// covariance as float in reco::TrackBase's packed order. pcaStatus = pca::PcaStatus, failed for rows past the tracks.

#include <cstdint>

#include "DataFormats/SoATemplate/interface/SoALayout.h"

namespace mkfitdev {

  struct PcaState {
    float v[6];  // x, y, z, px, py, pz
  };
  struct PcaCov {
    float v[15];
  };

  GENERATE_SOA_LAYOUT(OutConvLayout,
                      SOA_COLUMN(PcaState, pcaState),
                      SOA_COLUMN(PcaCov, pcaCov),
                      SOA_COLUMN(int8_t, pcaStatus))

  using OutConvSoA = OutConvLayout<>;
  using OutConvSoAView = OutConvSoA::View;
  using OutConvSoAConstView = OutConvSoA::ConstView;

}  // namespace mkfitdev

#endif
