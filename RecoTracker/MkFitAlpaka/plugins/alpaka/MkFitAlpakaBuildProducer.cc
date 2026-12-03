// Device track building of one mkFit iteration in place of MkFitProducer, buildingRoutine 'v2p2' (MkFinderV2p2); the
// event path has no host synchronization (device seed count, in-place filters, grids sized from the seed capacity).
// The seeds come from the host (MkFitSeedWrapper) or, with deviceSeeds, from the device rows of MkFitAlpakaSeedHandoff,
// whose states are made here: a device fit of the hits of the LST seeds, pixelSeedStates for the pixel seeds.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <alpaka/alpaka.hpp>

#include "DataFormats/BeamSpot/interface/BeamSpot.h"
#include "DataFormats/Common/interface/DetSetVectorNew.h"
#include "DataFormats/Common/interface/View.h"
#include "DataFormats/Portable/interface/alpaka/PortableCollection.h"
#include "DataFormats/SiPixelCluster/interface/SiPixelCluster.h"
#include "DataFormats/SiPixelClusterSoA/interface/alpaka/SiPixelClustersSoACollection.h"
#include "DataFormats/SiPixelDigiSoA/interface/alpaka/SiPixelDigisSoACollection.h"
#include "DataFormats/TrajectorySeed/interface/TrajectorySeed.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "FWCore/Utilities/interface/ReusableObjectHolder.h"
#include "Geometry/Records/interface/TrackerDigiGeometryRecord.h"
#include "Geometry/TrackerGeometryBuilder/interface/TrackerGeometry.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EDGetToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EDPutToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/ESGetToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/Event.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EventSetup.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/global/EDProducer.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/MakerMacros.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "MagneticField/Engine/interface/MagneticField.h"
#include "MagneticField/Records/interface/IdealMagneticFieldRecord.h"
#include "RecoLocalTracker/Records/interface/PixelCPEFastParamsRecord.h"
#include "RecoTracker/MkFit/interface/MkFitSeedWrapper.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/CandEngineTypes.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/CandsSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/CandTypes.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/DupCleanParams.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESConfig.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESView.h"
#include "RecoTracker/MkFitAlpaka/interface/fit/CpeESData.h"
#include "RecoTracker/MkFitAlpaka/interface/seeds/SeedSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/StatusProduct.h"
#include "RecoTracker/MkFitAlpaka/interface/v2p2/alpaka/V2p2DeviceCollections.h"
#include "RecoTracker/MkFitAlpaka/interface/v2p2/V2p2SoA.h"
#include "RecoTracker/MkFitAlpaka/plugins/MkFitAlpakaSeedState.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/bkfit/BkFitTypes.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/prop/PropagationFlags.h"
#include "RecoTracker/MkFitCore/interface/BeamSpot.h"
#include "RecoTracker/MkFitCore/interface/IterationConfig.h"
#include "RecoTracker/MkFitCore/interface/Track.h"
#include "RecoTracker/Record/interface/TrackerRecoGeometryRecord.h"

#include "RecoTracker/MkFitAlpaka/interface/alpaka/Backend.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/EventOfHitsProduct.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/StatusCollect.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/StatusProduct.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/tracks/TrackSoADeviceCollection.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/alpaka/CandsEngine.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/EngineFromES.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESData.h"
#include "RecoTracker/MkFitAlpaka/interface/seeds/alpaka/LstSeedFit.h"
#include "RecoTracker/MkFitAlpaka/interface/seeds/alpaka/SeedsAlgo.h"
#include "RecoTracker/MkFitAlpaka/interface/seeds/alpaka/SeedsDeviceCollection.h"
#include "RecoTracker/MkFitAlpaka/interface/seeds/alpaka/SeedHandoffKernels.h"
#include "RecoTracker/MkFitAlpaka/interface/seeds/alpaka/SeedsPackDevice.h"
#include "RecoTracker/MkFitAlpaka/interface/seeds/SeedsHostPack.h"
#include "RecoTracker/MkFitAlpaka/interface/SupportedConfig.h"
#include "RecoTracker/MkFitAlpaka/interface/v2p2/alpaka/V2p2Search.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/bkfit/BkFitLaunch.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/PropagationFlagsAdapter.h"

#include "MkFitAlpakaClusterCpe.h"
#include "MkFitAlpakaReleaseOrder.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  namespace {
    // node pool rows per seed row, shared by the seeds of an entry: only the seeds of the entry's layers store nodes,
    // and an entry stores far fewer than one node per seed row; this leaves a wide margin (overflow is counted)
    constexpr int kDefaultV2p2NodesPerSeed = 8;

    // The configuration of the build from the ES product; its tables stay there.
    struct BuildConfig {
      BuildConfig(::mkfitdev::ESDataHost const& esH, ::mkfitdev::ESData<Device> const& esD)
          : limits(::mkfitdev::seedPartitionLimits(esH.layers->const_view())) {
        const ::mkfitdev::ESConfig& cfg = esH.hostConfigValue();
        const ::mkfitdev::ESView esView = esD.view();
        const ::mkfitdev::EnginePlan plan = ::mkfitdev::makeEnginePlan(cfg);
        v2Fwd = {esH.fwdSteps->const_view(), esD.fwdSteps->const_view(), ::mkfitdev::makeEngineRegionPlans(plan, true)};
        v2Bkw = {
            esH.bkwSteps->const_view(), esD.bkwSteps->const_view(), ::mkfitdev::makeEngineRegionPlans(plan, false)};
        pc = mkfitdev::EnginePropConfig{
            cfg.prop_config.finding_inter_layer_pflags, cfg.prop_config.finding_intra_layer_pflags, esView.material};
        bkfitPF = ::mkfitdev::prop::makePropagationFlags(cfg.prop_config.backward_fit_pflags, esView.material);
        ipFwd = ::mkfitdev::makeEngineIterParams(cfg.params);
        ipBkw = ::mkfitdev::makeEngineIterParams(cfg.backward_params);
        minHitsQFPre = cfg.params.minHitsQF;
        minHitsQFPost = cfg.backward_params.minHitsQF;
        dupClean = ::mkfitdev::clean::makeDupCleanParams(cfg);
        bkfitOutliers = ::mkfitdev::bkfit::OutlierParams{
            cfg.backward_fit_outlier_chi2, cfg.backward_fit_max_outliers, cfg.backward_fit_outlier_min_pt};
        bkwGate = ::mkfitdev::BkwSearchGate{
            cfg.backward_search_min_pixel_layers,
            cfg.backward_search_prompt_max_d0,
            {cfg.pixel_layer_mask[0], cfg.pixel_layer_mask[1], cfg.pixel_layer_mask[2], cfg.pixel_layer_mask[3]},
            0.f,
            0.f};
        v2cfg.vp = cfg.v2p2;
        v2cfg.pc = pc;
        v2cfg.ipFwd = ipFwd;
        v2cfg.ipBkw = ipBkw;
        // MkJob::max_max_cands(): the CombCandidate capacity of both searches
        v2cfg.capacity = std::max(cfg.params.maxCandsPerSeed, cfg.backward_params.maxCandsPerSeed);
        v2cfg.nRegions = cfg.n_regions;
        for (int r = 0; r < ::mkfitdev::es::kMaxRegions; ++r) {
          v2cfg.finalPickScorer[r] = cfg.steering_params[r].final_pick_track_scorer;
          v2cfg.searchScorer[r] = cfg.steering_params[r].track_scorer;
        }
      }
      // the lock-step plans of both searches
      mkfitdev::V2p2StepTables v2Fwd, v2Bkw;
      ::mkfitdev::SeedPartitionLimits limits;
      mkfitdev::EnginePropConfig pc;
      ::mkfitdev::prop::PropagationFlags bkfitPF;
      ::mkfitdev::EngineIterParams ipFwd, ipBkw;
      int minHitsQFPre = 0, minHitsQFPost = 0;
      ::mkfitdev::clean::DupCleanParams dupClean{0.f, 0.f, 0.f, 0.f};
      ::mkfitdev::bkfit::OutlierParams bkfitOutliers{};
      ::mkfitdev::BkwSearchGate bkwGate{};
      mkfitdev::V2p2SearchConfig v2cfg{};
    };

    // HoT pool of the build (module parameters hotsPerSeed, hotsHomePerSeed, hotExtensionsPerSeed) for a number of seed
    // rows: their home rows, then hotExtensionsPerSeed extension slots per seed row (hotExtensionSlots)
    struct HotPoolConfig {
      int perSeed;
      int home;
      double extensionsPerSeed;
      ::mkfitdev::HotPoolLayout layout(int seedRows) const {
        return {perSeed, home, home < perSeed ? ::mkfitdev::hotExtensionSlots(seedRows, extensionsPerSeed) : 0};
      }
    };

    // The rows of a pool that the seeds share are indexed with int32_t.
    void checkPoolRows(const char* parameter, int perSeed, int nSeeds, int64_t nRows) {
      if (nRows > std::numeric_limits<int32_t>::max())
        throw cms::Exception("Configuration")
            << parameter << " = " << perSeed << " with " << nSeeds << " seeds exceeds the row range of its pool";
    }

    // Work memory of the build. The CPU backends keep it for later events, because new memory of this size in every event
    // slows down the whole job. Their queues have finished the work when produce() returns.
    struct BuildMemory {
      int seedRows = 0;
      std::optional<mkfitdev::EngineBuffers> buffers;
      std::optional<mkfitdev::V2p2Buffers> v2;

      void prepare(Queue& queue, int nSeeds, HotPoolConfig const& hotPool, int preselStride, int nodesPerSeed) {
        if (v2 && nSeeds <= seedRows && preselStride == v2->preselStride) {  // as new: the seed rows zeroed
          auto seedsBuf = buffers->seeds.buffer();
          alpaka::memset(queue, seedsBuf, 0);
          auto v2SeedsBuf = v2->seeds.buffer();
          alpaka::memset(queue, v2SeedsBuf, 0);
        } else {
          const int rows = mkfitdev::kCpuBackend ? nSeeds + nSeeds / 4 : nSeeds;
          const ::mkfitdev::HotPoolLayout pool = hotPool.layout(rows);
          checkPoolRows("hotsPerSeed",
                        pool.perSeed,
                        rows,
                        int64_t(rows) * pool.home + int64_t(pool.extSlots) * (pool.perSeed - pool.home));
          checkPoolRows("v2p2NodesPerSeed", nodesPerSeed, rows, int64_t(::mkfitdev::poolSeeds(rows)) * nodesPerSeed);
          buffers.emplace(queue, rows, pool);
          v2.emplace(queue, rows, preselStride, nodesPerSeed);
          seedRows = rows;
        }
        // the shares of the pools follow the seeds of the event, as on the GPU
        v2->nodeCapacity = ::mkfitdev::poolSeeds(nSeeds) * nodesPerSeed;
      }
    };

    // The seed states from the TrajectorySeeds, one per mkFit seed, as MkFitSeedConverter makes them (the starting
    // state on the surface of the last hit, its curvilinear errors converted to CCS), not from mkfit::Track. The label
    // of a mkFit seed is the index of its TrajectorySeed: the seed cleaner removes and reorders mkFit seeds.
    std::vector<::mkfitdev::SeedTrackState> seedStates(mkfit::TrackVec const& in,
                                                       edm::View<TrajectorySeed> const& trajectorySeeds,
                                                       TrackerGeometry const& geometry,
                                                       MagneticField const& field) {
      std::vector<::mkfitdev::SeedTrackState> states(in.size());
      for (std::size_t i = 0; i < in.size(); ++i) {
        const int label = in[i].label();
        if (label < 0 || std::size_t(label) >= trajectorySeeds.size())
          throw cms::Exception("Configuration")
              << "MkFitAlpakaBuildProducer: mkFit seed " << i << " has label " << label << " outside the "
              << trajectorySeeds.size()
              << " trajectorySeeds, which must be the TrajectorySeeds the mkFit seeds were made from";
        auto const& seed = trajectorySeeds[label];
        // the surface from the geometry: a hit read from a file has no det (TrackingRecHit::m_det is transient)
        auto const& surface = geometry.idToDet((seed.recHits().end() - 1)->geographicalId())->surface();
        ::mkfitdev::seedStateInCCS(
            seed.startingState(), surface, field, states[i].params, states[i].errors, states[i].charge);
      }
      return states;
    }
  }  // namespace

  class MkFitAlpakaBuildProducer : public global::EDProducer<> {
  public:
    explicit MkFitAlpakaBuildProducer(edm::ParameterSet const& iConfig)
        : EDProducer<>(iConfig),
          eohToken_{consumes(iConfig.getParameter<edm::InputTag>("eventOfHits"))},
          beamSpotToken_{consumes(iConfig.getParameter<edm::InputTag>("beamSpot"))},
          mfToken_{esConsumes()},
          esToken_{esConsumes(iConfig.getParameter<edm::ESInputTag>("esData"))},
          esHostToken_{esConsumes(iConfig.getParameter<edm::ESInputTag>("esData"))},
          tracksToken_{produces()},
          hotPool_{iConfig.getParameter<int>("hotsPerSeed"),
                   iConfig.getParameter<int>("hotsHomePerSeed"),
                   iConfig.getParameter<double>("hotExtensionsPerSeed")},
          removeDuplicates_{iConfig.getParameter<bool>("removeDuplicates")},
          v2p2NodesPerSeed_{iConfig.getParameter<int>("v2p2NodesPerSeed")},
          statusToken_{produces()},
          queueToken_{produces("queue")},
          creatorMinOneOverPtError_{iConfig.getParameter<double>("seedCreatorMinOneOverPtError")},
          creatorOriginTransverseErrorMultiplier_{
              iConfig.getParameter<double>("seedCreatorOriginTransverseErrorMultiplier")},
          propagatorMaxDPhi_{iConfig.getParameter<double>("seedPropagatorMaxDPhi")} {
      if (auto const& tag = iConfig.getParameter<edm::InputTag>("deviceSeeds"); !tag.label().empty()) {
        deviceSeedsToken_ = consumes(tag);  // the seed rows of MkFitAlpakaSeedHandoff (device)
        deviceSeeds_ = true;
      } else {
        seedsToken_ = consumes(iConfig.getParameter<edm::InputTag>("seeds"));
        trajectorySeedsToken_ = consumes(iConfig.getParameter<edm::InputTag>("trajectorySeeds"));
        trackerGeomToken_ = esConsumes();
        if (auto const& tag = iConfig.getParameter<edm::ESInputTag>("iterationConfig"); !tag.data().empty()) {
          iterConfigToken_ = esConsumes(tag);
          moduleCfg_.hostSeedPreparation = true;
        }
      }
      if (deviceSeeds_) {
        // seeds with a pixel track get the device creator's state of it (pT3 / pT5: also its hits when their fit fails)
        auto const& states = iConfig.getParameter<edm::InputTag>("pixelSeedStates");
        auto const& pixelOfSeed = iConfig.getParameter<edm::InputTag>("pixelTrackOfSeed");
        if (states.label().empty() || pixelOfSeed.label().empty())
          throw cms::Exception("Configuration")
              << "MkFitAlpakaBuildProducer: deviceSeeds needs pixelSeedStates and pixelTrackOfSeed (the seed count)";
        pixelStatesToken_ = consumes(states);
        pixelOfSeedToken_ = consumes(pixelOfSeed);
        seedFitCpe_ = iConfig.getParameter<bool>("seedFitCpe");
      }
      if (seedFitCpe_) {
        clusterCollToken_ = consumes(iConfig.getParameter<edm::InputTag>("pixelClusters"));
        const auto src = iConfig.getParameter<std::string>("clusterSource");
        if (src != "auto" && src != "host" && src != "device" && src != "seeds")
          throw cms::Exception("Configuration")
              << "MkFitAlpakaBuildProducer: clusterSource must be auto, device, seeds or host";
        if (src == "seeds" && !mkfitdev::kCpuBackend)
          throw cms::Exception("Configuration") << "MkFitAlpakaBuildProducer: clusterSource seeds is for CPU backends";
        clusSeeds_ = src == "seeds" || (src == "auto" && mkfitdev::kCpuBackend);
        clusDevice_ = src == "device" || (src == "auto" && !mkfitdev::kCpuBackend);
        if (clusDevice_) {
          digisToken_ = consumes(iConfig.getParameter<edm::InputTag>("pixelClustersSoA"));
          clustersSoAToken_ = consumes(iConfig.getParameter<edm::InputTag>("pixelClustersSoA"));
        }
        cpeToken_ = esConsumes(edm::ESInputTag("", iConfig.getParameter<std::string>("cpeTables")));
      }
      for (auto const& tag : iConfig.getParameter<std::vector<edm::InputTag>>("statusInputs"))
        statusInputTokens_.push_back(consumes(tag));
      moduleCfg_.seedCleaning = iConfig.getParameter<bool>("seedCleaning");
      moduleCfg_.removeDuplicates = removeDuplicates_;
      // the int16_t bookkeeping columns of SeedCandsSoA (lastHitIdxBeforeBkw, ...) index the pool
      if (hotPool_.perSeed < 1 || hotPool_.perSeed > std::numeric_limits<int16_t>::max())
        throw cms::Exception("Configuration")
            << "hotsPerSeed = " << hotPool_.perSeed << " is outside [1, " << std::numeric_limits<int16_t>::max() << "]";
      if (hotPool_.home < 1 || hotPool_.home > hotPool_.perSeed)
        throw cms::Exception("Configuration")
            << "hotsHomePerSeed = " << hotPool_.home << " is outside [1, hotsPerSeed = " << hotPool_.perSeed << "]";
      if (!(hotPool_.extensionsPerSeed >= 0. && hotPool_.extensionsPerSeed <= 1.))
        throw cms::Exception("Configuration")
            << "hotExtensionsPerSeed = " << hotPool_.extensionsPerSeed << " is outside [0, 1]";
      if (v2p2NodesPerSeed_ < 1)
        throw cms::Exception("Configuration") << "v2p2NodesPerSeed = " << v2p2NodesPerSeed_ << " must be at least 1";
    }

    static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
      edm::ParameterSetDescription desc;
      desc.add("seeds", edm::InputTag{"hltInitialStepMkFitSeeds"});
      desc.add("trajectorySeeds", edm::InputTag{"hltInitialStepTrajectorySeedsLST"})
          ->setComment("the TrajectorySeeds the mkFit seeds were made from (MkFitSeedConverter): the seed states");
      desc.add("iterationConfig", edm::ESInputTag{"", ""})
          ->setComment(
              "the mkfit::IterationConfig of esData (ComponentName of its ESProducer): its seed cleaner (with "
              "seedCleaning) and seed-hit sorting run on the host before the upload; empty: neither");
      desc.add("deviceSeeds", edm::InputTag{""})
          ->setComment(
              "the device seed rows of MkFitAlpakaSeedHandoff instead of 'seeds' (the seed count = the size of "
              "pixelTrackOfSeed, which must then come from the same module)");
      desc.add("pixelSeedStates", edm::InputTag{""})
          ->setComment("hltInputLSTDevice:pixelSeedStates (device pixel seed hits and states per pixel track)");
      desc.add("pixelTrackOfSeed", edm::InputTag{""})->setComment("pixel track index per seed, -1 = none");
      desc.add("seedCreatorMinOneOverPtError", 1.0)
          ->setComment("deviceSeeds: MinOneOverPtError of the host seed creator the device seed fit emulates");
      desc.add("seedCreatorOriginTransverseErrorMultiplier", 1.0)
          ->setComment("deviceSeeds: OriginTransverseErrorMultiplier of that creator");
      desc.add("seedPropagatorMaxDPhi", 1.6)->setComment("deviceSeeds: MaxDPhi of that creator's propagator");
      desc.add("seedFitCpe", true)
          ->setComment(
              "deviceSeeds: the creator's pixel hit refit with the track angles (TTRHBuilderWithTrackAngle) by the "
              "final fit's device PixelCPEGeneric; false = the EventOfHits pixel hits");
      desc.add<std::string>("cpeTables", "MkFitAlpakaFitCpe")->setComment("seedFitCpe: the device CPE tables");
      desc.add<edm::InputTag>("pixelClusters", edm::InputTag("hltSiPixelClusters"))
          ->setComment("seedFitCpe: the clusters of the pixel rechits (mkFit pixel hit row = cluster key)");
      desc.add<std::string>("clusterSource", "auto")
          ->setComment(
              "seedFitCpe: CPE cluster quantities: auto (device on GPU, seeds on CPU) | device (from the pixel "
              "digi/cluster SoA) | seeds (CPU backends: host, the pixel hits of the fitted seeds only) | host (all "
              "hits)");
      desc.add<edm::InputTag>("pixelClustersSoA", edm::InputTag("hltPhase2SiPixelClustersSoA"))
          ->setComment(
              "seedFitCpe: producer of the pixel digi + cluster SoA (SiPixelDigisSoACollection, "
              "SiPixelClustersSoACollection)");
      desc.add("statusInputs", std::vector<edm::InputTag>{})
          ->setComment("device status products of the modules upstream, added to this module's status product");
      desc.add("eventOfHits", edm::InputTag{"hltMkFitAlpakaEventOfHits"})->setComment("device EventOfHits product");
      desc.add("beamSpot", edm::InputTag{"hltOnlineBeamSpot"})
          ->setComment(
              "beam spot of the MkFitEventOfHitsProducer (backward-search gate, pT-adaptive duplicate cleaner)");
      desc.add("esData", edm::ESInputTag{"", ""})->setComment("MkFitAlpakaESProducer ComponentName");
      desc.add("hotsPerSeed", ::mkfitdev::kDefaultHotsPerSeed)
          ->setComment(
              "HoT nodes a seed can hold: its home rows and an extension slot (overflow: seed failed and counted)");
      desc.add("hotsHomePerSeed", ::mkfitdev::kDefaultHotsHomePerSeed)
          ->setComment("HoT pool home rows per seed; a seed that needs more takes an extension slot");
      desc.add("hotExtensionsPerSeed", ::mkfitdev::kDefaultHotExtensionsPerSeed)
          ->setComment(
              "HoT pool extension slots (hotsPerSeed - hotsHomePerSeed rows each) per seed, rounded up, for at least a "
              "minimum number of seeds; with none left a seed stays at its home rows (overflow: seed failed and "
              "counted)");
      desc.add("seedCleaning", true)->setComment("run the seed cleaner of the iteration config, if it has one");
      desc.add("removeDuplicates", true)->setComment("run the duplicate cleaner of the iteration config");
      desc.add("v2p2NodesPerSeed", kDefaultV2p2NodesPerSeed)
          ->setComment(
              "v2p2 node pool rows per seed, for at least a minimum number of seeds (overflow: nodes lost and "
              "counted)");
      descriptions.addWithDefaultLabel(desc);
    }

    void produce(edm::StreamID, device::Event& iEvent, device::EventSetup const& iSetup) const override {
      // the device EventOfHits first, so this module takes over its queue
      const auto& eohD = iEvent.get(eohToken_);
      auto& queue = iEvent.queue();
      // the TrackSoA is deleted early: its reader orders this queue after its reads
      iEvent.emplace(queueToken_, mkfitdev::queueHandle(queue));
      static const mkfit::TrackVec kNoSeeds;
      const auto& seedsRaw = deviceSeeds_ ? kNoSeeds : iEvent.get(seedsToken_).seeds();
      mkfit::TrackVec seedsPrepared;  // iterationConfig set: the cleaned and sorted copy
      bool seedsPresorted = false;
      if (iterConfigToken_.isInitialized() && !seedsRaw.empty())
        seedsPresorted = prepareHostSeeds(iEvent, iSetup, seedsRaw, seedsPrepared);
      const auto& seedsIn = seedsPresorted || !seedsPrepared.empty() ? seedsPrepared : seedsRaw;
      const auto& esD = iSetup.getData(esToken_);
      const auto& esH = iSetup.getData(esHostToken_);
      const int nSeeds = deviceSeeds_ ? int(iEvent.get(pixelOfSeedToken_).size()) : int(seedsIn.size());
      if (deviceSeeds_ && iEvent.get(deviceSeedsToken_).const_view().metadata().size() < nSeeds)
        throw cms::Exception("LogicError") << "MkFitAlpakaBuildProducer: fewer device seed rows than pixelTrackOfSeed";
      ::mkfitdev::checkSupportedBuildConfig(esH.hostConfigValue(), moduleCfg_);  // no allocation when it passes
      // per-event status product, zeroed here, counters collected after the tail
      mkfitdev::MkFitStatusDeviceObject statusProduct(queue);
      statusProduct.zeroInitialise(queue);
      for (auto const& token : statusInputTokens_) {
        auto const* input = iEvent.get(token).const_data();
        mkfitdev::StatusSources src;
        for (int i = 0; i < ::mkfitdev::kNumStatusCounters; ++i)
          src.addMember<uint32_t>(input, offsetof(::mkfitdev::MkFitStatus, counter) + i * sizeof(uint32_t), i);
        mkfitdev::collectStatus(queue, statusProduct, src);
      }
      // an EventOfHits beyond the device build limits arrives empty (nLayers == 0; host-readable metadata)
      const bool eohSkipped = eohD.const_view().layers().metadata().size() == 0;
      if (eohSkipped)
        mkfitdev::addStatus(queue, statusProduct, ::mkfitdev::kEventSkipped, 1);
      if (nSeeds == 0 || eohSkipped) {
        iEvent.emplace(statusToken_, std::move(statusProduct));
        mkfitdev::TrackSoADeviceCollection empty(queue, 0);
        auto buf = empty.buffer();
        alpaka::memset(queue, buf, 0x00);  // defined scalars (nTracks = 0, overflow counters 0)
        iEvent.emplace(tracksToken_, std::move(empty));
        return;
      }
      const BuildConfig buildConfig(esH, esD);

      // 1. seed import into the engine buffers; the kept-seed count stays on the device
      mkfitdev::SeedsDeviceCollection seedsD =
          deviceSeeds_ ? mkfitdev::SeedsDeviceCollection(queue, nSeeds)
                       : mkfitdev::seeds::packSeedsToDevice(queue,
                                                            seedsIn,
                                                            seedStates(seedsIn,
                                                                       iEvent.get(trajectorySeedsToken_),
                                                                       iSetup.getData(trackerGeomToken_),
                                                                       iSetup.getData(mfToken_)));
      if (deviceSeeds_)  // the device seed rows -> the seed table (as packSeeds; the status is mkfit::Track's default)
        mkfitdev::handoff::launchSeedsFromHandoff(
            queue, iEvent.get(deviceSeedsToken_).const_view(), nSeeds, defaultSeedStatus_, seedsD.view());
      const auto ev = eohD.const_view();
      ::mkfitdev::lstseeds::PixelSeedRows pixelRows;  // the pixel seed of each seed row (pLS, pT3, pT5)
      mkfitdev::cpe::ClusterCpeRows seedClus;         // the CPE cluster quantities of the seed fit (seedFitCpe)
      std::optional<cms::alpakatools::device_buffer<Device, int32_t[]>> pixelOfSeedD;
      if (deviceSeeds_) {
        // before the LST seed fit (pixel+OT seeds are refitted there, pixel-only rows keep this state)
        auto const& pixelOfSeed = iEvent.get(pixelOfSeedToken_);
        if (int(pixelOfSeed.size()) != nSeeds)
          throw cms::Exception("LogicError")
              << "pixelTrackOfSeed size " << pixelOfSeed.size() << " != seeds " << nSeeds;
        auto const& states = iEvent.get(pixelStatesToken_);
        auto pixelOfSeedH = cms::alpakatools::make_host_buffer<int32_t[]>(queue, nSeeds);
        std::copy(pixelOfSeed.begin(), pixelOfSeed.end(), pixelOfSeedH.data());
        pixelOfSeedD.emplace(cms::alpakatools::make_device_buffer<int32_t[]>(queue, nSeeds));
        alpaka::memcpy(queue, *pixelOfSeedD, pixelOfSeedH);
        pixelRows = {pixelOfSeedD->data(), states.const_view(), states.const_view().metadata().size()};
        mkfitdev::lstseeds::applyPixelSeedStates(
            queue, seedsD.view(), nSeeds, pixelRows.pixIdx, pixelRows.states, pixelRows.nStates);
        // the device seed state of the LST seeds with OT hits
        const auto lstSeedCfg = ::mkfitdev::lstseeds::creatorConfig(creatorMinOneOverPtError_,
                                                                    creatorOriginTransverseErrorMultiplier_,
                                                                    propagatorMaxDPhi_,
                                                                    iSetup.getData(mfToken_).nominalValue(),
                                                                    ::mkfitdev::lstseeds::kLstRegionPtMin,
                                                                    ::mkfitdev::lstseeds::kLstRegionOriginRadius,
                                                                    ::mkfitdev::lstseeds::kLstRegionOriginHalfLength);
        // the pixel hit refit of the creator: the cluster quantities of the device CPE
        ::mkfitdev::lstseeds::SeedFitCpe seedCpe;
        if (seedFitCpe_) {
          auto const& cpeES = iSetup.getData(cpeToken_);
          auto const& clusters = iEvent.get(clusterCollToken_);
          const uint32_t nRows = clusters.dataSize();  // pixel hit row = cluster key
          std::vector<uint8_t> need;
          if (clusSeeds_)  // CPU backends: the seed rows above are complete (blocking queue)
            need = neededOnSeeds(esD.view(), seedsD.const_view(), nSeeds, nRows);
          seedClus = mkfitdev::cpe::prepareClusterCpe(queue,
                                                      *cpeES.host,
                                                      clusters,
                                                      nRows,
                                                      clusSeeds_ ? &need : nullptr,
                                                      clusDevice_,
                                                      clusDevice_ ? &iEvent.get(digisToken_) : nullptr,
                                                      clusDevice_ ? &iEvent.get(clustersSoAToken_) : nullptr);
          seedCpe = {cpeES.view(), seedClus.rows};
        }
        mkfitdev::lstseeds::fitLstSeeds(
            queue, esD.view(), ev.hits(), seedsD.view(), nSeeds, lstSeedCfg, pixelRows, seedCpe);
      }
      const auto memory =
          mkfitdev::kCpuBackend ? memory_.makeOrGet([] { return new BuildMemory(); }) : std::make_shared<BuildMemory>();
      memory->prepare(queue, nSeeds, hotPool_, buildConfig.v2cfg.vp.max_presel_hits, v2p2NodesPerSeed_);
      mkfitdev::EngineBuffers& buffers = *memory->buffers;
      mkfitdev::V2p2Buffers& v2 = *memory->v2;
      mkfitdev::seeds::importSeeds(queue,
                                   seedsD.view(),
                                   nSeeds,
                                   buildConfig.limits,
                                   buffers.seeds.view(),
                                   buffers.slots.view(),
                                   buffers.hots.view(),
                                   hotPool_.layout(nSeeds),
                                   ev.hits(),
                                   ev.layers(),
                                   seedsPresorted);
      buffers.nRowsDev = &seedsD.view().nKept();

      // 2. event inputs of the engine kernels
      const auto hv = ev.hits();
      const ::mkfitdev::EngineHitInputs in{hv.metadata().addressOf_x(),
                                           hv.metadata().addressOf_y(),
                                           hv.metadata().addressOf_z(),
                                           hv.metadata().addressOf_e00(),
                                           hv.metadata().addressOf_e10(),
                                           hv.metadata().addressOf_e11(),
                                           hv.metadata().addressOf_e20(),
                                           hv.metadata().addressOf_e21(),
                                           hv.metadata().addressOf_e22(),
                                           hv.metadata().addressOf_packed(),
                                           hv.metadata().addressOf_nPixel(),
                                           esD.engineModules->const_view().metadata().addressOf_plane(),
                                           esD.engineLayers->const_view().metadata().addressOf_params()};

      // the EventOfHits beam spot (MkFitEventOfHitsProducer: mkfit::BeamSpot(bs.x0(), bs.y0(), ...), floats), read by
      // the backward-search gate (MkBuilder::beginBkwSearch) and the pT-adaptive duplicate cleaner
      ::mkfitdev::BkwSearchGate gate = buildConfig.bkwGate;
      ::mkfitdev::clean::DupCleanParams dupClean = buildConfig.dupClean;
      if (gate.minPixelLayers > 0 || dupClean.ptAdaptive) {
        const auto& bs = iEvent.get(beamSpotToken_);
        gate.bsX = bs.x0();
        gate.bsY = bs.y0();
        dupClean.bsX = gate.bsX;
        dupClean.bsY = gate.bsY;
      }

      // 3-4. v2p2 search (findTracksStandardv2p2 both ways) and its backward fit in the same chain, sync-free
      const mkfitdev::V2p2EventInputs v2in{in, ev.layers(), ev.binnedHits(), ev.bins(), esD.layers->const_view()};
      mkfitdev::v2p2ResetCounters(queue, v2);
      const mkfitdev::EngineSearchFn search =
          mkfitdev::makeV2p2SearchFn(v2, buildConfig.v2Fwd, buildConfig.v2Bkw, v2in, buildConfig.v2cfg);
      const mkfitdev::EngineBackwardFitFn bkfit =
          mkfitdev::makeV2p2BackwardFit(in, buildConfig.bkfitPF, buildConfig.bkfitOutliers);
      mkfitdev::engineRunChainAsync(
          queue, buffers, search, search, bkfit, buildConfig.minHitsQFPre, buildConfig.minHitsQFPost, nSeeds, gate);

      // 5. tail: export + duplicate cleaner, NO filter; rows with candidates = the post-filter survivors
      auto brokenChains = cms::alpakatools::make_device_buffer<uint32_t[]>(queue, 1);
      alpaka::memset(queue, brokenChains, 0);
      mkfitdev::TrackSoADeviceCollection exportedD(queue, nSeeds);
      mkfitdev::TrackSoADeviceCollection finalD(queue, nSeeds);
      mkfitdev::seeds::exportAndClean(queue,
                                      buffers.seeds.const_view(),
                                      buffers.slots.const_view(),
                                      buffers.hots.const_view(),
                                      buffers.nRowsDev,
                                      nSeeds,
                                      removeDuplicates_,
                                      dupClean,
                                      exportedD.view(),
                                      finalD.view(),
                                      brokenChains.data());
      {
        mkfitdev::StatusSources src;
        src.add(seedsD.view().metadata().addressOf_nOverflowHits(), ::mkfitdev::kSeedHitsTruncated);
        src.add(seedsD.view().metadata().addressOf_nBadHits(), ::mkfitdev::kSeedsBadHits);
        src.add(seedsD.view().metadata().addressOf_nBadErrors(), ::mkfitdev::kSeedsBadErrors);
        if (seedClus.counters) {
          src.add(&seedClus.counters->data()->nClusterOverflow, ::mkfitdev::kCpeClusterOverflow);
          src.add(&seedClus.counters->data()->nRefOutOfRange, ::mkfitdev::kCpeClusterRefErrors);
        }
        src.add(ev.layers().metadata().addressOf_nOverflowFirst(), ::mkfitdev::kEohOverflowFirst);
        src.add(ev.layers().metadata().addressOf_nOverflowCount(), ::mkfitdev::kEohOverflowCount);
        src.add(buffers.seeds.view().metadata().addressOf_nOverflowHots(), ::mkfitdev::kHotOverflowSeeds);
        // a broken HoT chain at export (exportAndClean)
        src.add(brokenChains.data(), ::mkfitdev::kBrokenHitChains);
        // the cleaner copies the export counters into the final TrackSoA
        src.add(finalD.view().metadata().addressOf_nOverflowTracks(), ::mkfitdev::kTrackOverflow);
        src.add(finalD.view().metadata().addressOf_nOverflowHits(), ::mkfitdev::kTrackHitsOverflow);
        // the v2p2 event counters: members of a device scalar, addressed by offset
        const auto* counters = v2.seeds.const_view().metadata().addressOf_counters();
        src.addMember<uint32_t>(
            counters, offsetof(::mkfitdev::V2p2Counters, nNodeOverflow), ::mkfitdev::kV2p2NodeOverflow);
        src.addMember<uint32_t>(counters, offsetof(::mkfitdev::V2p2Counters, nNanScore), ::mkfitdev::kV2p2NanScore);
        mkfitdev::collectStatus(queue, statusProduct, src);
      }
      iEvent.emplace(statusToken_, std::move(statusProduct));
      iEvent.emplace(tracksToken_, std::move(finalD));
    }

  private:
    // MkFitCore run_OneIteration on the host seeds: the seed cleaner (seedCleaning && m_seed_cleaner; it keeps the
    // seeds in its phi-eta order, so the import takes them as sorted) and the seed-hit sorting. Returns true if the
    // seeds were cleaned (the device import then keeps their order, MkBuilder::import_seeds with seeds_sorted).
    bool prepareHostSeeds(device::Event const& iEvent,
                          device::EventSetup const& iSetup,
                          mkfit::TrackVec const& in,
                          mkfit::TrackVec& out) const {
      const auto& itconf = iSetup.getData(iterConfigToken_);
      const auto& cfg = iSetup.getData(esHostToken_).hostConfigValue();
      // the IterationConfig must be the one of the ES product
      if (itconf.m_requires_seed_hit_sorting != cfg.requires_seed_hit_sorting ||
          bool(itconf.m_seed_cleaner) != (cfg.seed_cleaner != ::mkfitdev::SeedCleaner::None))
        throw cms::Exception("Configuration")
            << "MkFitAlpakaBuildProducer: iterationConfig differs from the IterationConfig of esData (seed cleaner / "
               "seed-hit sorting)";
      const bool clean = moduleCfg_.seedCleaning && bool(itconf.m_seed_cleaner);
      if (!clean && !itconf.m_requires_seed_hit_sorting)
        return false;
      out = in;
      if (clean) {
        const auto& bs = iEvent.get(beamSpotToken_);
        const mkfit::BeamSpot mkfBs(
            bs.x0(), bs.y0(), bs.z0(), bs.sigmaZ(), bs.BeamWidthX(), bs.BeamWidthY(), bs.dxdz(), bs.dydz());
        itconf.m_seed_cleaner(out, itconf, mkfBs);
      }
      if (itconf.m_requires_seed_hit_sorting)
        for (auto& seed : out)
          seed.sortHitsByLayer();
      return clean;
    }

    // CPU backends: the pixel rows of the seeds the device creator fit refits (an OT hit and at least two hits)
    static std::vector<uint8_t> neededOnSeeds(::mkfitdev::ESView const& es,
                                              ::mkfitdev::SeedSoAConstView seeds,
                                              int nSeeds,
                                              uint32_t nPix) {
      std::vector<uint8_t> need(nPix, 0);
      for (int s = 0; s < nSeeds; ++s) {
        const int nh = seeds[s].nHits();
        const auto& hot = seeds[s].hits().hot;
        bool hasOT = false;
        for (int h = 0; h < nh; ++h)
          hasOT = hasOT || (hot[h].index >= 0 && !es.layers[hot[h].layer].is_pixel());
        if (!hasOT || nh < 2)
          continue;
        for (int h = 0; h < nh; ++h)
          if (hot[h].index >= 0 && uint32_t(hot[h].index) < nPix && es.layers[hot[h].layer].is_pixel())
            need[hot[h].index] = 1;
      }
      return need;
    }

    edm::EDGetTokenT<MkFitSeedWrapper> seedsToken_;
    edm::EDGetTokenT<edm::View<TrajectorySeed>> trajectorySeedsToken_;
    edm::ESGetToken<TrackerGeometry, TrackerDigiGeometryRecord> trackerGeomToken_;
    device::EDGetToken<mkfitdev::TrackSoADeviceCollection> deviceSeedsToken_;
    bool deviceSeeds_ = false;
    // mkfit::Track's default status word, the status of the device seed rows (as MkFitSeedConverter's seeds)
    const uint32_t defaultSeedStatus_ = [] {
      const mkfit::Track track;
      const auto status = track.getStatus();
      uint32_t bits;
      std::memcpy(&bits, &status, sizeof(bits));
      return bits;
    }();
    const device::EDGetToken<mkfitdev::EventOfHitsDeviceCollection> eohToken_;
    const edm::EDGetTokenT<reco::BeamSpot> beamSpotToken_;  // EOH beam spot: backward-search gate, duplicate cleaner
    edm::ESGetToken<mkfit::IterationConfig, TrackerRecoGeometryRecord> iterConfigToken_;  // host seed preparation
    const edm::ESGetToken<MagneticField, IdealMagneticFieldRecord> mfToken_;
    const device::ESGetToken<::mkfitdev::ESData<Device>, TrackerRecoGeometryRecord> esToken_;
    const edm::ESGetToken<::mkfitdev::ESDataHost, TrackerRecoGeometryRecord> esHostToken_;
    const device::EDPutToken<mkfitdev::TrackSoADeviceCollection> tracksToken_;
    const HotPoolConfig hotPool_;
    const bool removeDuplicates_;
    const int v2p2NodesPerSeed_;
    const device::EDPutToken<mkfitdev::MkFitStatusDeviceObject> statusToken_;
    const edm::EDPutTokenT<unsigned long long> queueToken_;
    const double creatorMinOneOverPtError_;
    const double creatorOriginTransverseErrorMultiplier_;
    const double propagatorMaxDPhi_;
    device::EDGetToken<mkfitdev::TrackSoADeviceCollection> pixelStatesToken_;
    edm::EDGetTokenT<std::vector<int>> pixelOfSeedToken_;
    bool seedFitCpe_ = false, clusDevice_ = false, clusSeeds_ = false;
    edm::EDGetTokenT<edmNew::DetSetVector<SiPixelCluster>> clusterCollToken_;
    device::ESGetToken<::mkfitdev::cpe::CpeESData<Device>, PixelCPEFastParamsRecord> cpeToken_;
    device::EDGetToken<SiPixelDigisSoACollection> digisToken_;
    device::EDGetToken<SiPixelClustersSoACollection> clustersSoAToken_;
    std::vector<device::EDGetToken<mkfitdev::MkFitStatusDeviceObject>> statusInputTokens_;
    ::mkfitdev::BuildModuleConfig moduleCfg_;
    mutable edm::ReusableObjectHolder<BuildMemory> memory_;
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

DEFINE_FWK_ALPAKA_MODULE(MkFitAlpakaBuildProducer);
