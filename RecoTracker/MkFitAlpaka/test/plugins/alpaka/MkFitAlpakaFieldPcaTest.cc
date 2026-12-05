// Test of interface/math/TkBfield.h and PcaToBeamLine.h on the device against the host code they transliterate: the
// field against the menu's parametrised field (OAEParametrizedMagneticField, ParametrizedMagneticFieldProducer) on a
// scan of the tracker volume, the PCA against TSCBLBuilderNoMaterial for barrel, endcap, displaced and low-pT track
// states. Any difference beyond the tolerances below throws (test/fieldpca_cfg.py, test/testFieldPca.sh).
#include <cmath>
#include <cstdint>
#include <vector>

#include "DataFormats/BeamSpot/interface/BeamSpot.h"
#include "DataFormats/GeometryVector/interface/GlobalPoint.h"
#include "DataFormats/GeometryVector/interface/GlobalVector.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/Event.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EventSetup.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/MakerMacros.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/global/EDProducer.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "MagneticField/Engine/interface/MagneticField.h"
#include "MagneticField/Records/interface/IdealMagneticFieldRecord.h"
#include "RecoTracker/MkFitAlpaka/test/plugins/alpaka/MkFitFieldPcaTestKernels.h"
#include "TrackingTools/PatternTools/interface/TSCBLBuilderNoMaterial.h"
#include "TrackingTools/TrajectoryParametrization/interface/CurvilinearTrajectoryError.h"
#include "TrackingTools/TrajectoryParametrization/interface/GlobalTrajectoryParameters.h"
#include "TrackingTools/TrajectoryState/interface/FreeTrajectoryState.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev {

  class MkFitAlpakaFieldPcaTest : public global::EDProducer<> {
    // field: relative to |B|, and absolute (tesla) where |B| is small; PCA: position relative to the distance from the
    // start state to the PCA (the device propagates in float), momentum relative to |p|
    static constexpr float kFieldRelTol = 1e-5f;
    static constexpr float kFieldAbsTol = 1e-6f;
    static constexpr float kPcaPosRelTol = 1e-5f;
    static constexpr float kPcaMomRelTol = 1e-5f;

  public:
    explicit MkFitAlpakaFieldPcaTest(edm::ParameterSet const& ps) : EDProducer<>(ps), mfToken_{esConsumes()} {}

    static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
      edm::ParameterSetDescription desc;
      descriptions.addWithDefaultLabel(desc);
    }

    void produce(edm::StreamID, device::Event& iEvent, device::EventSetup const& iSetup) const override {
      auto& queue = iEvent.queue();
      auto const& mf = iSetup.getData(mfToken_);
      const int nBadField = testField(queue, mf);
      const int nBadPca = testPca(queue, mf);
      if (nBadField || nBadPca)
        throw cms::Exception("MkFitAlpakaFieldPcaTest")
            << "field mismatches " << nBadField << ", PCA mismatches " << nBadPca << " (see the log)";
    }

  private:
    // the closed form of TkBfield.h vs the menu's parametrised field inside its validity volume
    static int testField(Queue& queue, MagneticField const& mf) {
      std::vector<float> xyz;
      for (float r = 0.f; r < 114.f; r += 3.7f)
        for (float z = -279.f; z < 279.f; z += 6.1f)
          for (float phi = -3.1f; phi < 3.1f; phi += 0.9f) {
            xyz.push_back(r * std::cos(phi));
            xyz.push_back(r * std::sin(phi));
            xyz.push_back(z);
          }
      const uint32_t n = xyz.size() / 3;
      auto hIn = cms::alpakatools::make_host_buffer<float[]>(queue, 3 * n);
      auto hOut = cms::alpakatools::make_host_buffer<float[]>(queue, 3 * n);
      std::copy(xyz.begin(), xyz.end(), hIn.data());
      auto dIn = cms::alpakatools::make_device_buffer<float[]>(queue, 3 * n);
      auto dOut = cms::alpakatools::make_device_buffer<float[]>(queue, 3 * n);
      alpaka::memcpy(queue, dIn, hIn);
      fieldpcatest::fieldOnDevice(queue, dIn.data(), dOut.data(), n);
      alpaka::memcpy(queue, hOut, dOut);
      alpaka::wait(queue);
      int nBad = 0;
      float maxRel = 0.f;
      for (uint32_t i = 0; i < n; ++i) {
        const GlobalVector ref = mf.inTesla(GlobalPoint(xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]));
        const float mag = ref.mag();
        const float d = std::hypot(hOut[3 * i] - ref.x(), hOut[3 * i + 1] - ref.y(), hOut[3 * i + 2] - ref.z());
        maxRel = std::max(maxRel, d / std::max(mag, kFieldAbsTol));
        if (d > kFieldRelTol * mag + kFieldAbsTol) {
          if (nBad < 10)
            edm::LogError("MkFitAlpakaFieldPcaTest")
                << "field at (" << xyz[3 * i] << ", " << xyz[3 * i + 1] << ", " << xyz[3 * i + 2] << "): device ("
                << hOut[3 * i] << ", " << hOut[3 * i + 1] << ", " << hOut[3 * i + 2] << ") host " << ref;
          ++nBad;
        }
      }
      edm::LogPrint("MkFitAlpakaFieldPcaTest")
          << "field: " << n << " points, max |dB|/|B| " << maxRel << ", " << nBad << " beyond the tolerance";
      return nBad;
    }

    // the device PCA vs TSCBLBuilderNoMaterial on the same states, field and beam line
    static int testPca(Queue& queue, MagneticField const& mf) {
      namespace pca = ::mkfitdev::pca;
      const reco::BeamSpot::Point bsPos(0.02, -0.03, 0.4);
      const double dxdz = 2e-5, dydz = -3e-5;
      reco::BeamSpot::CovarianceMatrix bsCov;
      for (int i = 0; i < 7; ++i)
        bsCov(i, i) = 1e-8;
      const reco::BeamSpot bs(bsPos, 3.5, dxdz, dydz, 0.001, bsCov);
      const pca::BeamIn bl{pca::F3{float(bsPos.x()), float(bsPos.y()), float(bsPos.z())},
                           pca::F3{float(dxdz), float(dydz), 1.f}};
      std::vector<FreeTrajectoryState> fts;
      std::vector<pca::TrackIn> in;
      AlgebraicSymMatrix55 cov;
      const double diag[5] = {1e-4, 1e-6, 1e-6, 1e-4, 1e-4};
      for (int k = 0; k < 5; ++k)
        cov(k, k) = diag[k];
      // barrel (start radius), endcap (start |z|), displaced (start off the line to the beam), low pT
      for (float pt : {0.5f, 0.9f, 2.f, 10.f, 100.f})
        for (float eta : {-2.8f, -1.7f, -0.6f, 0.f, 0.9f, 1.9f, 2.6f})
          for (float phi : {-2.6f, -0.4f, 1.3f, 2.9f})
            for (int q : {-1, 1})
              for (int kind = 0; kind < 3; ++kind) {
                const GlobalVector p(pt * std::cos(phi), pt * std::sin(phi), pt * std::sinh(eta));
                float r = 30.f, z = r * std::sinh(eta);
                if (kind == 1 || std::abs(z) > 250.f) {
                  z = std::copysign(160.f, eta == 0.f ? 1.f : eta);
                  r = std::min(100.f, std::abs(z / std::sinh(eta == 0.f ? 1.f : eta)));
                }
                float x = r * std::cos(phi), y = r * std::sin(phi);
                if (kind == 2) {  // a transverse offset: the track does not come from the beam line
                  x += -6.f * std::sin(phi);
                  y += 6.f * std::cos(phi);
                }
                const GlobalPoint pos(x, y, z);
                fts.emplace_back(GlobalTrajectoryParameters(pos, p, q, &mf), CurvilinearTrajectoryError(cov));
                pca::TrackIn t;
                t.x = pca::F3{pos.x(), pos.y(), pos.z()};
                t.p = pca::F3{p.x(), p.y(), p.z()};
                t.charge = q;
                for (int a = 0; a < 5; ++a)
                  for (int b = 0; b < 5; ++b)
                    t.C[a][b] = cov(a, b);
                in.push_back(t);
              }
      const uint32_t n = in.size();
      auto hIn = cms::alpakatools::make_host_buffer<pca::TrackIn[]>(queue, n);
      auto hOut = cms::alpakatools::make_host_buffer<pca::PcaOut[]>(queue, n);
      std::copy(in.begin(), in.end(), hIn.data());
      auto dIn = cms::alpakatools::make_device_buffer<pca::TrackIn[]>(queue, n);
      auto dOut = cms::alpakatools::make_device_buffer<pca::PcaOut[]>(queue, n);
      alpaka::memcpy(queue, dIn, hIn);
      fieldpcatest::pcaOnDevice(queue, dIn.data(), bl, dOut.data(), n);
      alpaka::memcpy(queue, hOut, dOut);
      alpaka::wait(queue);
      TSCBLBuilderNoMaterial tscbl;
      int nBad = 0, nValid = 0;
      float maxPos = 0.f, maxPosRel = 0.f, maxMom = 0.f;
      for (uint32_t i = 0; i < n; ++i) {
        const auto ref = tscbl(fts[i], bs);
        pca::PcaOut const& o = hOut[i];
        bool bad = ref.isValid() != (o.status == pca::kPcaOk);
        if (ref.isValid() && o.status == pca::kPcaOk) {
          ++nValid;
          const auto& s = ref.trackStateAtPCA();
          const float dPos = std::hypot(o.x.x - s.position().x(), o.x.y - s.position().y(), o.x.z - s.position().z());
          const float dMom = std::hypot(o.p.x - s.momentum().x(), o.p.y - s.momentum().y(), o.p.z - s.momentum().z()) /
                             s.momentum().mag();
          const float dPosRel = dPos / (fts[i].position() - s.position()).mag();
          maxPos = std::max(maxPos, dPos);
          maxPosRel = std::max(maxPosRel, dPosRel);
          maxMom = std::max(maxMom, dMom);
          bad = dPosRel > kPcaPosRelTol || dMom > kPcaMomRelTol;
        }
        if (bad) {
          if (nBad < 10)
            edm::LogError("MkFitAlpakaFieldPcaTest")
                << "PCA of state " << i << ": host valid " << ref.isValid() << " device status " << o.status
                << " device (" << o.x.x << ", " << o.x.y << ", " << o.x.z << ") host "
                << (ref.isValid() ? ref.trackStateAtPCA().position() : GlobalPoint());
          ++nBad;
        }
      }
      edm::LogPrint("MkFitAlpakaFieldPcaTest")
          << "PCA: " << n << " states, " << nValid << " valid, max |dx| " << maxPos << " cm, max |dx| / distance "
          << maxPosRel << ", max |dp|/|p| " << maxMom << ", " << nBad << " beyond the tolerance";
      return nBad;
    }

    const edm::ESGetToken<MagneticField, IdealMagneticFieldRecord> mfToken_;
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev

DEFINE_FWK_ALPAKA_MODULE(mkfitdev::MkFitAlpakaFieldPcaTest);
