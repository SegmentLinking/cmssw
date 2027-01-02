// Device TSCBLBuilderNoMaterial on the fitted first-hit state of each TrackSoA row, for the host converter (pcaStates);
// no synchronisation (output sized to the TrackSoA capacity), same beam spot product as the converter.

#include <cmath>
#include <utility>

#include <alpaka/alpaka.hpp>

#include "DataFormats/BeamSpot/interface/BeamSpot.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EDGetToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EDPutToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/Event.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EventSetup.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/MakerMacros.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/global/EDProducer.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "MagneticField/Engine/interface/MagneticField.h"
#include "MagneticField/Records/interface/IdealMagneticFieldRecord.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/OutConvProduct.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/outconv/OutConvDeviceCollection.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/tracks/TrackSoADeviceCollection.h"
#include "RecoTracker/MkFitAlpaka/interface/math/PcaToBeamLine.h"
#include "RecoTracker/MkFitAlpaka/interface/math/TkBfield.h"
#include "RecoTracker/MkFitAlpaka/interface/outconv/alpaka/OutConvKernels.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  class MkFitAlpakaOutConvStateProducer : public global::EDProducer<> {
  public:
    explicit MkFitAlpakaOutConvStateProducer(edm::ParameterSet const& iConfig)
        : EDProducer<>(iConfig),
          tracksToken_{consumes(iConfig.getParameter<edm::InputTag>("tracks"))},
          bsToken_{consumes(iConfig.getParameter<edm::InputTag>("beamSpot"))},
          mfToken_{esConsumes()},
          putToken_{produces()} {}

    static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
      edm::ParameterSetDescription desc;
      desc.add<edm::InputTag>("tracks", edm::InputTag("hltInitialStepTrackCandidatesMkFitFitDevice"))
          ->setComment("device TrackSoA of the device final fit (MkFitAlpakaFitDeviceProducer)");
      desc.add<edm::InputTag>("beamSpot", edm::InputTag("offlineBeamSpot"))
          ->setComment("must be the beam spot of the output converter (it uses offlineBeamSpot)");
      descriptions.addWithDefaultLabel(desc);
    }

    void produce(edm::StreamID, device::Event& iEvent, device::EventSetup const& iSetup) const override {
      const int nominalField = iSetup.getData(mfToken_).nominalValue();
      if (nominalField != ::mkfitdev::field::kTkBfieldNominalKGauss)
        throw cms::Exception("Configuration") << "MkFitAlpakaOutConvStateProducer: the device field is TkBfield 3_8T, "
                                              << "the job's field is " << nominalField << " kGauss";
      auto& queue = iEvent.queue();
      auto const& trk = iEvent.get(tracksToken_);
      auto const& bs = iEvent.get(bsToken_);
      const int capacity = trk.const_view().metadata().size();  // 0 for a skipped / seedless event
      mkfitdev::OutConvDeviceCollection out(queue, capacity);
      if (capacity > 0) {
        // TSCBLBuilderNoMaterial: GlobalPoint(beamSpot.position()), GlobalVector(dxdz, dydz, 1.) (float)
        ::mkfitdev::pca::BeamIn bl;
        bl.pos = ::mkfitdev::pca::F3{float(bs.position().x()), float(bs.position().y()), float(bs.position().z())};
        bl.dir = ::mkfitdev::pca::F3{float(bs.dxdz()), float(bs.dydz()), 1.f};
        mkfitdev::outconv::launchOutConvStates(queue, trk.const_view(), capacity, bl, out.view());
      }
      iEvent.emplace(putToken_, std::move(out));
    }

  private:
    const device::EDGetToken<mkfitdev::TrackSoADeviceCollection> tracksToken_;
    const edm::EDGetTokenT<reco::BeamSpot> bsToken_;
    const edm::ESGetToken<MagneticField, IdealMagneticFieldRecord> mfToken_;
    const device::EDPutToken<mkfitdev::OutConvDeviceCollection> putToken_;
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

DEFINE_FWK_ALPAKA_MODULE(MkFitAlpakaOutConvStateProducer);
