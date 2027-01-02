// The device pLS superbin (interface/seeds/LstSuperbin.h) against the host bins of ::lst::prepareInput (the
// lstgeometry helpers) over a scan of eta, phi and dz that includes the edges of the binning range.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numbers>
#include <vector>

#include <alpaka/alpaka.hpp>

#include "FWCore/Utilities/interface/stringize.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/devices.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "RecoTracker/LSTGeometry/interface/Common.h"
#include "RecoTracker/MkFitAlpaka/interface/seeds/LstSuperbin.h"

using namespace ALPAKA_ACCELERATOR_NAMESPACE;

namespace {
  struct KernelSuperbin {
    ALPAKA_FN_ACC void operator()(
        Acc1D const& acc, float const* eta, float const* phi, float const* dz, int* out, uint32_t n) const {
      for (uint32_t i : cms::alpakatools::uniform_elements(acc, n))
        out[i] = ::mkfitdev::lstin::lstSuperbin(eta[i], phi[i], dz[i]);
    }
  };

  // a copy of the superbin block of ::lst::prepareInput (LSTPrepareInput.h, not callable alone), on the lstgeometry helpers
  int hostSuperbin(float eta, float phi, float dz) {
    constexpr int nEta = lstgeometry::kNEta, nPhi = lstgeometry::kNPhi, nZ = lstgeometry::kNZ;
    const int etabin = lstgeometry::etaBin(eta);
    if (etabin >= -1 && etabin <= nEta)
      return nZ * nPhi * std::clamp(etabin, 0, nEta - 1) + nZ * lstgeometry::phiBin(phi) + lstgeometry::zBin(dz);
    return -1;
  }
}  // namespace

int main() {
  const auto& devices = cms::alpakatools::devices<Platform>();
  if (devices.empty()) {
    std::printf("SKIP %s: no device\n", EDM_STRINGIZE(ALPAKA_ACCELERATOR_NAMESPACE));
    return 0;
  }
  // the scan: a fine grid, the bin edges, their float neighbours and the ends of the ranges
  std::vector<float> etas, phis, dzs;
  constexpr float kPi = std::numbers::pi_v<float>;
  auto withNeighbours = [](std::vector<float>& v, float x) {
    v.push_back(std::nextafter(x, -1e30f));
    v.push_back(x);
    v.push_back(std::nextafter(x, 1e30f));
  };
  const float etaStep = 2.f * lstgeometry::kEtaMax / lstgeometry::kNEta;
  for (int b = -3; b <= int(lstgeometry::kNEta) + 3; ++b)
    withNeighbours(etas, -lstgeometry::kEtaMax + b * etaStep);
  for (float e = -4.f; e <= 4.f; e += 0.0137f)
    etas.push_back(e);
  etas.push_back(0.f);
  const float phiStep = 2.f * kPi / lstgeometry::kNPhi;
  for (int b = 0; b <= int(lstgeometry::kNPhi); ++b)
    withNeighbours(phis, -kPi + b * phiStep);
  const float zStep = 2.f * lstgeometry::kZMax / lstgeometry::kNZ;
  for (int b = -2; b <= int(lstgeometry::kNZ) + 2; ++b)
    withNeighbours(dzs, -lstgeometry::kZMax + b * zStep);
  dzs.push_back(0.f);
  dzs.push_back(100.f);
  dzs.push_back(-100.f);

  std::vector<float> eta, phi, dz;
  for (float e : etas)
    for (float p : phis)
      for (float z : dzs) {
        eta.push_back(e);
        phi.push_back(p);
        dz.push_back(z);
      }
  const uint32_t n = eta.size();
  Queue queue(devices[0]);
  auto hEta = cms::alpakatools::make_host_buffer<float[]>(queue, n);
  auto hPhi = cms::alpakatools::make_host_buffer<float[]>(queue, n);
  auto hDz = cms::alpakatools::make_host_buffer<float[]>(queue, n);
  auto hOut = cms::alpakatools::make_host_buffer<int[]>(queue, n);
  std::copy(eta.begin(), eta.end(), hEta.data());
  std::copy(phi.begin(), phi.end(), hPhi.data());
  std::copy(dz.begin(), dz.end(), hDz.data());
  auto dEta = cms::alpakatools::make_device_buffer<float[]>(queue, n);
  auto dPhi = cms::alpakatools::make_device_buffer<float[]>(queue, n);
  auto dDz = cms::alpakatools::make_device_buffer<float[]>(queue, n);
  auto dOut = cms::alpakatools::make_device_buffer<int[]>(queue, n);
  alpaka::memcpy(queue, dEta, hEta);
  alpaka::memcpy(queue, dPhi, hPhi);
  alpaka::memcpy(queue, dDz, hDz);
  constexpr uint32_t kBlock = 256;
  alpaka::exec<Acc1D>(queue,
                      cms::alpakatools::make_workdiv<Acc1D>(cms::alpakatools::divide_up_by(n, kBlock), kBlock),
                      KernelSuperbin{},
                      dEta.data(),
                      dPhi.data(),
                      dDz.data(),
                      dOut.data(),
                      n);
  alpaka::memcpy(queue, hOut, dOut);
  alpaka::wait(queue);
  int nBad = 0, nEdge = 0, nOff = 0;
  for (uint32_t i = 0; i < n; ++i) {
    const int ref = hostSuperbin(eta[i], phi[i], dz[i]);
    nOff += ref < 0;
    nEdge += ref >= 0 && (lstgeometry::etaBin(eta[i]) < 0 || lstgeometry::etaBin(eta[i]) >= int(lstgeometry::kNEta));
    if (hOut[i] != ref) {
      if (nBad < 10)
        std::printf("FAIL eta %a phi %a dz %a: device %d host %d\n", eta[i], phi[i], dz[i], hOut[i], ref);
      ++nBad;
    }
  }
  std::printf("%s: %u points (%d in the edge eta bins beyond the range, %d not connected), %d mismatches\n",
              EDM_STRINGIZE(ALPAKA_ACCELERATOR_NAMESPACE),
              n,
              nEdge,
              nOff,
              nBad);
  return nBad == 0 && nEdge > 0 && nOff > 0 ? 0 : 1;
}
