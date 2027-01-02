// Host fill of the MkFitAlpaka ES product from MkFitCore host ES objects.

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>

#include "DataFormats/Portable/interface/PortableHostCollection.h"
#include "DataFormats/Portable/interface/PortableHostObject.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "HeterogeneousCore/AlpakaInterface/interface/host.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESConfig.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESLayouts.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESView.h"
#include "RecoTracker/MkFitAlpaka/interface/v2p2/V2p2Params.h"
#include "RecoTracker/MkFitCore/interface/binnor.h"
#include "RecoTracker/MkFitCore/interface/Hit.h"
#include "RecoTracker/MkFitCore/interface/SteeringParams.h"

#include "RecoTracker/MkFitCore/interface/Config.h"
#include "RecoTracker/MkFitCore/interface/HitStructures.h"
#include "RecoTracker/MkFitCore/interface/IterationConfig.h"
#include "RecoTracker/MkFitCore/interface/PropagationConfig.h"
#include "RecoTracker/MkFitCore/interface/TrackerInfo.h"
#include "RecoTracker/MkFitCore/interface/V2p2Params.h"

#include "RecoTracker/MkFitAlpaka/interface/cands/EngineFromES.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESData.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/EventOfHitsSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/HitSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/math/Config.h"
#include "RecoTracker/MkFitAlpaka/interface/math/HitConstants.h"
#include "RecoTracker/MkFitAlpaka/interface/v2p2/V2p2Plan.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/prop/PropagationFlags.h"

namespace mkfitdev {

  namespace {

    SeedCleaner seedCleanerFromName(std::string const& name) {
      if (name.empty())
        return SeedCleaner::None;
      if (name == "phase1:default")
        return SeedCleaner::Phase1Default;
      throw cms::Exception("MkFitAlpakaES") << "unknown seed cleaner '" << name << "'";
    }

    SeedPartitioner seedPartitionerFromName(std::string const& name) {
      if (name.empty())
        return SeedPartitioner::None;
      if (name == "phase2:1")
        return SeedPartitioner::Phase2_1;
      if (name == "phase2:1:debug")
        return SeedPartitioner::Phase2_1_debug;
      if (name == "phase1:0")
        return SeedPartitioner::Phase1_0;
      if (name == "phase1:1")
        return SeedPartitioner::Phase1_1;
      if (name == "phase1:1:debug")
        return SeedPartitioner::Phase1_1_debug;
      throw cms::Exception("MkFitAlpakaES") << "unknown seed partitioner '" << name << "'";
    }

    CandFilter candFilterFromName(std::string const& name) {
      if (name.empty())
        return CandFilter::None;
      if (name == "phase1:qfilter_n_hits")
        return CandFilter::NHits;
      if (name == "phase1:qfilter_n_hits_pixseed")
        return CandFilter::NHitsPixSeed;
      if (name == "phase1:qfilter_n_layers")
        return CandFilter::NLayers;
      if (name == "phase1:qfilter_pixelLessFwd")
        return CandFilter::PixelLessFwd;
      if (name == "phase1:qfilter_pixelLessBkwd")
        return CandFilter::PixelLessBkwd;
      throw cms::Exception("MkFitAlpakaES") << "unknown candidate filter '" << name << "'";
    }

    DuplicateCleaner duplicateCleanerFromName(std::string const& name) {
      if (name.empty())
        return DuplicateCleaner::None;
      if (name == "phase1:clean_duplicates")
        return DuplicateCleaner::CleanDuplicates;
      if (name == "phase1:clean_duplicates_sharedhits")
        return DuplicateCleaner::SharedHits;
      if (name == "phase1:clean_duplicates_sharedhits_pixelseed")
        return DuplicateCleaner::SharedHitsPixelSeed;
      if (name == "phase2:clean_duplicates_sharedhits_pixelpriority")
        return DuplicateCleaner::SharedHitsPixelPriority;
      if (name == "phase2:clean_duplicates_sharedhits_pixelpriority_ptadaptive")
        return DuplicateCleaner::SharedHitsPixelPriorityPtAdaptive;
      throw cms::Exception("MkFitAlpakaES") << "unknown duplicate cleaner '" << name << "'";
    }

    TrackScorer trackScorerFromName(std::string const& name) {
      if (name.empty())
        return TrackScorer::None;
      if (name == "default" || name == "phase1:default")
        return TrackScorer::Default;
      if (name == "keep")
        return TrackScorer::Keep;
      if (name == "v2p2:llh")
        return TrackScorer::V2p2Llh;
      throw cms::Exception("MkFitAlpakaES") << "unknown track scorer '" << name << "'";
    }

    // the device flags enum keeps MkFitCore's bits for MkFitCore's flags (its int constructor reads MkFitCore masks)
    static_assert(int(prop::PF_none) == int(mkfit::PF_none) &&
                  int(prop::PF_use_param_b_field) == int(mkfit::PF_use_param_b_field) &&
                  int(prop::PF_apply_material) == int(mkfit::PF_apply_material) &&
                  int(prop::PF_copy_input_state_on_fail) == int(mkfit::PF_copy_input_state_on_fail) &&
                  int(prop::PF_use_fit_b_field) == int(mkfit::PF_use_fit_b_field));

    // the device copies of MkFitCore's compile-time constants (interface/math/Config.h)
    static_assert(Const::PI == mkfit::Const::PI && Const::TwoPI == mkfit::Const::TwoPI &&
                  Const::PIOver2 == mkfit::Const::PIOver2 && Const::sol == mkfit::Const::sol &&
                  Const::sol_over_100 == mkfit::Const::sol_over_100);
    static_assert(Config::nMaxTrkHits == mkfit::Config::nMaxTrkHits && Config::Niter == mkfit::Config::Niter &&
                  Config::nSStepsInProp2Plane == mkfit::Config::nSStepsInProp2Plane &&
                  Config::Bfield == mkfit::Config::Bfield);
    static_assert(Config::validHitBonus_ == mkfit::Config::validHitBonus_ &&
                  Config::validHitSlope_ == mkfit::Config::validHitSlope_ &&
                  Config::overlapHitBonus_ == mkfit::Config::overlapHitBonus_ &&
                  Config::missingHitPenalty_ == mkfit::Config::missingHitPenalty_ &&
                  Config::tailMissingHitPenalty_ == mkfit::Config::tailMissingHitPenalty_);

    // the device copies of the V2p2Params limits (the knobs of interface/v2p2/V2p2Config.h: test/testESFill.cpp)
    static_assert(V2p2Params::max_presel_hits_limit == mkfit::V2p2Params::max_presel_hits_limit &&
                  V2p2Params::max_hits_per_layer_limit == mkfit::V2p2Params::max_hits_per_layer_limit &&
                  V2p2ScoreParams::n_hit_eff_grp == mkfit::V2p2ScoreParams::n_hit_eff_grp);

    // the device copies of the Hit constants and of the LayerOfHits binning
    static_assert(kHitMissIdx == mkfit::Hit::kHitMissIdx && kHitStopIdx == mkfit::Hit::kHitStopIdx &&
                  kHitEdgeIdx == mkfit::Hit::kHitEdgeIdx && kHitMaxClusterIdx == mkfit::Hit::kHitMaxClusterIdx &&
                  kHitInGapIdx == mkfit::Hit::kHitInGapIdx && kHitCCCFilterIdx == mkfit::Hit::kHitCCCFilterIdx &&
                  kHitFitOutlierIdx == mkfit::Hit::kHitFitOutlierIdx);
    static_assert(hitpack::kDetIdBits == mkfit::Hit::kDetIdInLayerBits &&
                  hitpack::kChargeBits == mkfit::Hit::kChargePerCMBits &&
                  hitpack::kSpanBits == mkfit::Hit::kClusterSizeBits &&
                  hitpack::kMinChargePerCM == mkfit::Hit::kMinChargePerCM);
    static_assert(std::is_same_v<mkfit::LayerOfHits::binnor_t,
                                 mkfit::binnor<unsigned int,
                                               mkfit::LayerOfHits::axis_phi_t,
                                               mkfit::LayerOfHits::axis_eta_t,
                                               kBinFirstBits,
                                               kBinCountBits>>);

    PropFlags convert(mkfit::PropagationFlags const& flags) {
      return PropFlags{
          flags.use_param_b_field, flags.apply_material, flags.copy_input_state_on_fail, flags.use_fit_b_field};
    }

    IterParams convert(mkfit::IterationParams const& params) {
      IterParams out;
      out.maxCandsPerSeed = params.maxCandsPerSeed;
      out.maxHolesPerCand = params.maxHolesPerCand;
      out.maxConsecHoles = params.maxConsecHoles;
      out.recheckOverlap = params.recheckOverlap;
      out.useHitSelectionV2 = params.useHitSelectionV2;
      out.minHitsQF = params.minHitsQF;
      out.minPtCut = params.minPtCut;
      return out;
    }

    V2p2ScoreParams convert(mkfit::V2p2ScoreParams const& params) {
      V2p2ScoreParams out{};
      out.hit_bonus = params.hit_bonus;
      out.overlap_bonus = params.overlap_bonus;
      out.chi2_weight = params.chi2_weight;
      out.miss_penalty = params.miss_penalty;
      out.edge_penalty = params.edge_penalty;
      out.gap_penalty = params.gap_penalty;
      out.stop_penalty = params.stop_penalty;
      out.hit_eff = params.hit_eff;
      for (int group = 0; group < V2p2ScoreParams::n_hit_eff_grp; ++group)
        out.hit_eff_grp[group] = params.hit_eff_grp[group];
      return out;
    }

    V2p2Params convert(mkfit::V2p2Params const& params) {
      V2p2Params out{};
      out.score_outward = convert(params.score_outward);
      out.score_inward = convert(params.score_inward);
      out.chi2_trk_fac = params.chi2_trk_fac;
      out.hit_chi2_cut = params.hit_chi2_cut;
      out.window_dphi_trk_fac = params.window_dphi_trk_fac;
      out.window_dq_trk_fac = params.window_dq_trk_fac;
      out.outside_hole_max_seed_hits = params.outside_hole_max_seed_hits;
      out.max_presel_hits = params.max_presel_hits;
      out.max_hits_per_layer = params.max_hits_per_layer;
      return out;
    }

    // the plan walk of one search direction (makeV2p2StepTables)
    std::shared_ptr<const PortableHostCollection<V2p2StepSoA>> makeStepTables(alpaka_common::DevHost const& host,
                                                                              EnginePlan const& plan,
                                                                              bool fwd) {
      const EngineStepTablesHost steps = makeV2p2StepTables(plan, fwd).steps;
      const int nRows = steps.layer.size();
      auto tables = std::make_shared<PortableHostCollection<V2p2StepSoA>>(host, nRows);
      auto view = tables->view();
      view.nSteps() = steps.nSteps;
      view.nRegions() = steps.nRegions;
      for (int row = 0; row < nRows; ++row) {
        view[row].layer() = steps.layer[row];
        view[row].prevLayer() = steps.prevLayer[row];
      }
      return tables;
    }

  }  // namespace

  std::unique_ptr<ESDataHost> makeESDataHost(std::shared_ptr<const PortableHostCollection<LayerInfoSoA>> layers,
                                             std::shared_ptr<const PortableHostCollection<ModuleInfoSoA>> modules,
                                             std::shared_ptr<const PortableHostCollection<MaterialSoA>> material,
                                             std::shared_ptr<const PortableHostObject<ESConfig>> config,
                                             ESSizes const& sizes) {
    auto const& host = cms::alpakatools::host();
    auto engineLayers = std::make_shared<PortableHostCollection<EngineLayerSoA>>(host, sizes.nLayers);
    fillEngineLayers(layers->const_view(), engineLayers->view());
    auto engineModules = std::make_shared<PortableHostCollection<EngineModuleSoA>>(host, sizes.nModules);
    fillEngineModules(modules->const_view(), engineModules->view());
    const EnginePlan plan = makeEnginePlan(config->const_value());

    return std::make_unique<ESDataHost>(std::move(layers),
                                        std::move(modules),
                                        std::move(material),
                                        config,
                                        std::move(engineLayers),
                                        std::move(engineModules),
                                        makeStepTables(host, plan, true),
                                        makeStepTables(host, plan, false),
                                        config,
                                        sizes);
  }

  std::unique_ptr<ESDataHost> fillESDataHost(mkfit::TrackerInfo const& ti, mkfit::IterationConfig const& ic) {
    auto const& host = cms::alpakatools::host();

    ESSizes sizes;
    sizes.nLayers = ti.n_layers();
    if (sizes.nLayers > int(kMaxLayers))
      throw cms::Exception("MkFitAlpakaES") << sizes.nLayers << " mkFit layers, more than " << kMaxLayers;
    for (int layer = 0; layer < sizes.nLayers; ++layer)
      sizes.nModules += ti.layer(layer).n_modules();
    sizes.matNBinsZ = ti.mat_nbins_z();
    sizes.matNBinsR = ti.mat_nbins_r();
    // as TrackerInfo::create_material: m_mat_fac_z = nBinZ / m_mat_range_z
    sizes.matFacZ = ti.mat_nbins_z() / ti.mat_range_z();
    sizes.matFacR = ti.mat_nbins_r() / ti.mat_range_r();
    // field constants, set by MkFitGeometryESProducer::produce: mkfit::Config::mag_* (track building, CMSSW's
    // ParabolicMf) and mag_fit_* (the final fit, from bFieldParams)
    sizes.bFieldFit = Config::BFieldParams{
        mkfit::Config::mag_fit_c1, mkfit::Config::mag_fit_b0, mkfit::Config::mag_fit_b1, mkfit::Config::mag_fit_a};
    sizes.bField =
        Config::BFieldParams{mkfit::Config::mag_c1, mkfit::Config::mag_b0, mkfit::Config::mag_b1, mkfit::Config::mag_a};

    if (static_cast<int>(ic.m_layer_configs.size()) != sizes.nLayers)
      throw cms::Exception("MkFitAlpakaES") << "IterationConfig has " << ic.m_layer_configs.size()
                                            << " layer configs, TrackerInfo has " << sizes.nLayers << " layers";

    // ---------------- layers + modules
    auto layers = std::make_shared<PortableHostCollection<LayerInfoSoA>>(host, sizes.nLayers);
    auto modules = std::make_shared<PortableHostCollection<ModuleInfoSoA>>(host, sizes.nModules);
    auto lv = layers->view();
    auto mv = modules->view();
    int moduleBegin = 0;
    for (int layer = 0; layer < sizes.nLayers; ++layer) {
      mkfit::LayerInfo const& li = ti.layer(layer);
      auto row = lv[layer];
      row.layer_type() = static_cast<int>(li.layer_type());
      row.rin() = li.rin();
      row.rout() = li.rout();
      row.zmin() = li.zmin();
      row.zmax() = li.zmax();
      row.propagate_to() = li.propagate_to();
      row.q_bin() = li.q_bin();
      row.has_r_range_hole() = li.has_r_range_hole();
      row.hole_r_min() = li.hole_r_min();
      row.hole_r_max() = li.hole_r_max();
      row.is_pixel() = li.is_pixel();
      row.has_charge() = li.has_charge();
      row.double_layer_partner() = li.double_layer_partner();
      row.module_begin() = moduleBegin;
      // LayerOfHits binning: use the MkFitCore Initializator itself
      mkfit::LayerOfHits::Initializator init(li);
      row.q_min() = init.m_qmin;
      row.q_max() = init.m_qmax;
      row.n_q() = init.m_nq;
      if (init.m_nq > (1u << kQBitsN))  // the q N-bin bits of the device binning (binnor.h only asserts it)
        throw cms::Exception("MkFitAlpakaES")
            << "layer " << layer << " has " << init.m_nq << " q bins, more than " << (1u << kQBitsN);
      // IterationLayerConfig: the dynamic hit-window parameters are not ported
      mkfit::IterationLayerConfig const& lc = ic.m_layer_configs[layer];
      if (lc.m_layer != layer)
        throw cms::Exception("MkFitAlpakaES") << "layer config " << layer << " has m_layer " << lc.m_layer;
      if (!lc.m_winpars_fwd.empty() || !lc.m_winpars_bkw.empty())
        throw cms::Exception("MkFitAlpakaES")
            << "layer " << layer << " has hit-window parameters (m_winpars_*), not supported by MkFitAlpaka ES yet";

      for (int sid = 0; sid < li.n_modules(); ++sid) {
        mkfit::ModuleInfo const& mi = li.module_info(sid);
        auto moduleRow = mv[moduleBegin + sid];
        moduleRow.pos_x() = mi.pos[0];
        moduleRow.pos_y() = mi.pos[1];
        moduleRow.pos_z() = mi.pos[2];
        moduleRow.zdir_x() = mi.zdir[0];
        moduleRow.zdir_y() = mi.zdir[1];
        moduleRow.zdir_z() = mi.zdir[2];
        moduleRow.xdir_x() = mi.xdir[0];
        moduleRow.xdir_y() = mi.xdir[1];
        moduleRow.xdir_z() = mi.xdir[2];
        moduleRow.radl() = mi.radl;
        moduleRow.bbxi() = mi.bbxi;
      }
      moduleBegin += li.n_modules();
    }

    // ---------------- material map
    auto material = std::make_shared<PortableHostCollection<MaterialSoA>>(host, sizes.matNBinsZ * sizes.matNBinsR);
    {
      auto matv = material->view();
      for (int iz = 0; iz < sizes.matNBinsZ; ++iz)
        for (int ir = 0; ir < sizes.matNBinsR; ++ir) {
          matv[iz * sizes.matNBinsR + ir].bbxi() = ti.material_bbxi(iz, ir);
          matv[iz * sizes.matNBinsR + ir].radl() = ti.material_radl(iz, ir);
        }
    }

    // ---------------- scalar configuration
    auto config = std::make_shared<PortableHostObject<ESConfig>>(host);
    ESConfig& cfg = config->value();
    std::memset(&cfg, 0, sizeof(ESConfig));
    cfg.usePropToPlane = mkfit::Config::usePropToPlane;
    cfg.usePtMultScat = mkfit::Config::usePtMultScat;

    mkfit::PropagationConfig const& pc = ti.prop_config();
    cfg.prop_config.backward_fit_to_pca = pc.backward_fit_to_pca;
    cfg.prop_config.finding_requires_propagation_to_hit_pos = pc.finding_requires_propagation_to_hit_pos;
    cfg.prop_config.finding_inter_layer_pflags = convert(pc.finding_inter_layer_pflags);
    cfg.prop_config.finding_intra_layer_pflags = convert(pc.finding_intra_layer_pflags);
    cfg.prop_config.backward_fit_pflags = convert(pc.backward_fit_pflags);
    cfg.prop_config.final_fit_pflags = convert(pc.final_fit_pflags);

    // the final fit's switches (PropagationConfig::final_fit_ffflags), set by MkFitGeometryESProducer::produce
    mkfit::FinalFitFlags const& ff = pc.final_fit_ffflags;
    cfg.refit.bFieldAtMid = ff.b_field_at_mid;
    cfg.refit.radialFieldCorr = ff.radial_field_corr;
    cfg.refit.elossSignFromPass = ff.eloss_sign_from_pass;
    cfg.refit.bkwMsFixedMomentum = ff.bkw_ms_fixed_momentum;
    cfg.refit.bkwSubSteps = ff.bkw_sub_steps;
    cfg.refit.materialPerModule = ff.material_per_module;

    cfg.requires_seed_hit_sorting = ic.m_requires_seed_hit_sorting;
    cfg.backward_search = ic.m_backward_search;
    cfg.backward_drop_seed_hits = ic.m_backward_drop_seed_hits;
    cfg.backward_fit_outlier_chi2 = ic.m_backward_fit_outlier_chi2;
    cfg.backward_fit_max_outliers = ic.m_backward_fit_max_outliers;
    cfg.backward_fit_outlier_min_pt = ic.m_backward_fit_outlier_min_pt;
    cfg.backward_search_min_pixel_layers = ic.m_backward_search_min_pixel_layers;
    cfg.backward_search_prompt_max_d0 = ic.m_backward_search_prompt_max_d0;
    static_assert(kMaxLayers <= 64 * std::extent_v<decltype(cfg.pixel_layer_mask)>);
    for (int layer = 0; layer < ti.n_layers(); ++layer)
      if (ti.layer(layer).is_pixel())
        cfg.pixel_layer_mask[layer >> 6] |= 1ull << (layer & 63);
    cfg.dc_fracSharedHits = ic.dc_fracSharedHits;
    cfg.dc_drth_central = ic.dc_drth_central;
    cfg.dc_drth_obarrel = ic.dc_drth_obarrel;
    cfg.dc_drth_forward = ic.dc_drth_forward;
    cfg.dc_fracSharedHitsLowPt = ic.dc_fracSharedHitsLowPt;
    cfg.dc_lowPtRampStart = ic.dc_lowPtRampStart;
    cfg.dc_lowPtRampEnd = ic.dc_lowPtRampEnd;
    cfg.dc_lowPtMaxRelDiffInvPt = ic.dc_lowPtMaxRelDiffInvPt;
    cfg.dc_lowPtRequireSameCharge = ic.dc_lowPtRequireSameCharge;
    cfg.dc_lowPtMaxD0 = ic.dc_lowPtMaxD0;
    cfg.dc_lowPtMaxDRTimesPt = ic.dc_lowPtMaxDRTimesPt;
    cfg.dc_minUniqueHitsToKeep = ic.dc_minUniqueHitsToKeep;
    cfg.dc_minPtUniqueHitsToKeep = ic.dc_minPtUniqueHitsToKeep;
    cfg.params = convert(ic.m_params);
    cfg.backward_params = convert(ic.m_backward_params);
    cfg.v2p2 = convert(ic.m_v2p2);

    const int nRegions = ic.m_steering_params.size();
    if (nRegions > es::kMaxRegions || ic.m_n_regions != nRegions ||
        static_cast<int>(ic.m_region_order.size()) != nRegions)
      throw cms::Exception("MkFitAlpakaES")
          << "regions: m_n_regions " << ic.m_n_regions << ", steering params " << nRegions << ", region order "
          << ic.m_region_order.size() << ", capacity " << es::kMaxRegions;
    cfg.n_regions = nRegions;

    cfg.seed_cleaner = seedCleanerFromName(ic.m_seed_cleaner_name);
    cfg.seed_partitioner = seedPartitionerFromName(ic.m_seed_partitioner_name);
    cfg.pre_bkfit_filter = candFilterFromName(ic.m_pre_bkfit_filter_name);
    cfg.post_bkfit_filter = candFilterFromName(ic.m_post_bkfit_filter_name);
    cfg.duplicate_cleaner = duplicateCleanerFromName(ic.m_duplicate_cleaner_name);
    cfg.default_track_scorer = trackScorerFromName(ic.m_default_track_scorer_name);
    const TrackScorer finalPickScorer = trackScorerFromName(ic.m_final_pick_track_scorer_name);
    const TrackScorer postBkfitScorer = trackScorerFromName(ic.m_post_bkfit_track_scorer_name);

    for (int region = 0; region < es::kMaxRegions; ++region) {
      SteeringRegion& steering = cfg.steering_params[region];
      for (int i = 0; i < es::kMaxPlanLayers; ++i)
        steering.layer[i] = -1;
      if (region >= nRegions) {
        steering.region = -1;
        steering.bkw_search_pickup = -1;
        continue;
      }
      mkfit::SteeringParams const& sp = ic.m_steering_params[region];
      const int nPlan = sp.m_layer_plan.size();
      if (nPlan > es::kMaxPlanLayers)
        throw cms::Exception("MkFitAlpakaES")
            << "region " << region << " layer plan has " << nPlan << " entries, capacity " << es::kMaxPlanLayers;
      steering.region = sp.m_region;
      steering.n_plan = nPlan;
      steering.fwd_search_pickup = sp.m_fwd_search_pickup;
      steering.bkw_search_pickup = sp.m_bkw_search_pickup;
      // as IterationConfig::setupStandardFunctionsFromNames
      steering.track_scorer =
          sp.m_track_scorer_name.empty() ? cfg.default_track_scorer : trackScorerFromName(sp.m_track_scorer_name);
      steering.final_pick_track_scorer = finalPickScorer != TrackScorer::None ? finalPickScorer : steering.track_scorer;
      steering.post_bkfit_track_scorer = postBkfitScorer != TrackScorer::None ? postBkfitScorer : steering.track_scorer;
      for (int i = 0; i < nPlan; ++i) {
        // the device plan has one layer per entry; MkFitCore's JSON never sets the second one
        if (sp.m_layer_plan[i].has_second_layer())
          throw cms::Exception("MkFitAlpakaES")
              << "region " << region << " layer plan entry " << i << " has a second layer (m_layer_sec "
              << sp.m_layer_plan[i].m_layer_sec << "): paired plan entries are not ported";
        steering.layer[i] = sp.m_layer_plan[i].m_layer;
      }
    }

    cfg.duplicate_cleaner_track_scorer = trackScorerFromName(ic.m_duplicate_cleaner_track_scorer_name);

    return makeESDataHost(std::move(layers), std::move(modules), std::move(material), std::move(config), sizes);
  }

}  // namespace mkfitdev
