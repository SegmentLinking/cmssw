#ifndef RecoTracker_MkFitAlpaka_interface_seeds_LstSuperbin_h
#define RecoTracker_MkFitAlpaka_interface_seeds_LstSuperbin_h

// The pLS superbin of ::lst::prepareInput (LSTPrepareInput.h) with the bins of lstgeometry (RecoTracker/LSTGeometry
// Common.h), callable on the device: the same float expressions and clamps.

#include <cmath>
#include <numbers>

#include <alpaka/core/Common.hpp>

#include "RecoTracker/LSTGeometry/interface/Common.h"

namespace mkfitdev::lstin {

  // lstgeometry::etaBin: not clamped
  ALPAKA_FN_HOST_ACC inline int lstEtaBin(float eta) {
    return static_cast<int>(
        std::floor((eta + lstgeometry::kEtaMax) * (lstgeometry::kNEta / (2.f * lstgeometry::kEtaMax))));
  }

  // lstgeometry::phiBin: phi = pi goes to the last bin
  ALPAKA_FN_HOST_ACC inline int lstPhiBin(float phi) {
    constexpr int kLast = static_cast<int>(lstgeometry::kNPhi) - 1;
    const int bin =
        static_cast<int>((phi + std::numbers::pi_v<float>)*(lstgeometry::kNPhi / (2.f * std::numbers::pi_v<float>)));
    return bin < 0 ? 0 : (bin > kLast ? kLast : bin);
  }

  // lstgeometry::zBin: z beyond kZMax goes to the edge bins
  ALPAKA_FN_HOST_ACC inline int lstZBin(float z) {
    constexpr int kLast = static_cast<int>(lstgeometry::kNZ) - 1;
    const float zc = z < -lstgeometry::kZMax ? -lstgeometry::kZMax : (z > lstgeometry::kZMax ? lstgeometry::kZMax : z);
    const int bin = static_cast<int>((zc + lstgeometry::kZMax) / (2.f * lstgeometry::kZMax / lstgeometry::kNZ));
    return bin < kLast ? bin : kLast;
  }

  // the superbin of a pLS from its PCA eta, phi and dz: the edge eta bins also take the pLS up to one bin beyond the
  // range, further out the pLS is not connected (-1)
  ALPAKA_FN_HOST_ACC inline int lstSuperbin(float eta, float phi, float dz) {
    constexpr int nEta = lstgeometry::kNEta, nPhi = lstgeometry::kNPhi, nZ = lstgeometry::kNZ;
    const int etaBin = lstEtaBin(eta);
    if (etaBin < -1 || etaBin > nEta)
      return -1;
    const int etaClamped = etaBin < 0 ? 0 : (etaBin > nEta - 1 ? nEta - 1 : etaBin);
    return nZ * nPhi * etaClamped + nZ * lstPhiBin(phi) + lstZBin(dz);
  }

}  // namespace mkfitdev::lstin

#endif
