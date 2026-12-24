// MkFitCore reference for the per-hit states of the final fit (testMkFitAlpakaHitStates): a synthetic barrel tracker
// with tilted modules, tracks generated with the final fit's own propagation (hits with missing layers and outliers,
// so that hits are removed and tracks refitted), MkBuilder::fittracks with FinalFitHitStates.
// Usage: testMkFitAlpakaHitStatesMkFitCoreRef <out.bin> [ntracks] [seed]

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "RecoTracker/MkFitCore/interface/Config.h"
#include "RecoTracker/MkFitCore/interface/HitStateOnTrack.h"
#include "RecoTracker/MkFitCore/interface/HitStructures.h"
#include "RecoTracker/MkFitCore/interface/IterationConfig.h"
#include "RecoTracker/MkFitCore/interface/MkBuilder.h"
#include "RecoTracker/MkFitCore/interface/MkJob.h"
#include "RecoTracker/MkFitCore/interface/PropagationConfig.h"
#include "RecoTracker/MkFitCore/interface/Track.h"
#include "RecoTracker/MkFitCore/interface/TrackerInfo.h"
// MkFitCore src/ headers on purpose (angle brackets): the generation uses the final fit's own propagation
#include <RecoTracker/MkFitCore/src/FinalFit.h>
#include <RecoTracker/MkFitCore/src/Matrix.h>
#include <RecoTracker/MkFitCore/src/PropagationMPlex.h>

#include "RecoTracker/MkFitAlpaka/interface/es/ESData.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/HitSoA.h"

#include "hitStatesTestIO.h"

using namespace mkfit;
using namespace mkfitdev::hitstatestest;

namespace {

  struct LayerSpec {
    float r, halfZ;
    bool pixel;
    int nPhi;              // modules around phi
    float length;          // module length along z (rings of nPhi modules)
    float maxTilt;         // module normal tilted out of the transverse plane by up to this angle
    float sigmaX, sigmaY;  // hit resolution along the module's x and y
    float radl, bbxi;
  };
  // pixel layers, then outer-tracker layers with short (PS-like) and long (2S-like) strips
  const LayerSpec kLayers[] = {{3.0f, 25.f, true, 12, 6.f, 0.05f, 0.0015f, 0.0025f, 0.012f, 1.2e-4f},
                               {6.8f, 25.f, true, 20, 6.f, 0.05f, 0.0015f, 0.0025f, 0.012f, 1.2e-4f},
                               {10.9f, 25.f, true, 28, 6.f, 0.05f, 0.0015f, 0.0025f, 0.012f, 1.2e-4f},
                               {16.0f, 25.f, true, 40, 6.f, 0.05f, 0.0015f, 0.0025f, 0.012f, 1.2e-4f},
                               {23.f, 120.f, false, 56, 10.f, 0.15f, 0.003f, 0.04f, 0.02f, 2.e-4f},
                               {36.f, 120.f, false, 88, 10.f, 0.15f, 0.003f, 0.04f, 0.02f, 2.e-4f},
                               {51.f, 120.f, false, 120, 10.f, 0.15f, 0.003f, 0.04f, 0.02f, 2.e-4f},
                               {68.f, 120.f, false, 160, 10.f, 0.15f, 0.003f, 1.4f, 0.015f, 1.5e-4f},
                               {86.f, 120.f, false, 200, 10.f, 0.15f, 0.003f, 1.4f, 0.015f, 1.5e-4f},
                               {108.f, 120.f, false, 250, 10.f, 0.15f, 0.003f, 1.4f, 0.015f, 1.5e-4f}};
  constexpr int kNLayers = sizeof(kLayers) / sizeof(kLayers[0]);

  int nRings(int l) { return int(std::ceil(2.f * kLayers[l].halfZ / kLayers[l].length)); }
  float modulePhi(int l, int iphi) { return 2.f * Const::PI * (iphi + 0.5f * (l % 2)) / kLayers[l].nPhi; }
  float moduleZ(int l, int ring) { return (ring + 0.5f - 0.5f * nRings(l)) * kLayers[l].length; }

  void makeTracker(TrackerInfo& ti, std::mt19937& rng) {
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    ti.create_layers(kNLayers, 0, 0);
    ti.create_material(10, 300.f, 10, 120.f);
    for (int iz = 0; iz < 10; ++iz)
      for (int ir = 0; ir < 10; ++ir) {
        ti.material_bbxi(iz, ir) = 1.5e-4f;
        ti.material_radl(iz, ir) = 0.015f;
      }
    unsigned int detid = 0x14000000;
    for (int l = 0; l < kNLayers; ++l) {
      const LayerSpec& spec = kLayers[l];
      LayerInfo& li = ti.layer_nc(l);
      li.set_limits(spec.r - 1.f, spec.r + 1.f, -spec.halfZ, spec.halfZ);
      li.set_propagate_to(spec.r);
      li.set_q_bin(2.f);
      li.set_is_pixel(spec.pixel);
      for (int m = 0; m < nRings(l) * spec.nPhi; ++m) {
        const float phi = modulePhi(l, m % spec.nPhi), t = spec.maxTilt * uni(rng);
        const SVector3 pos(spec.r * std::cos(phi), spec.r * std::sin(phi), moduleZ(l, m / spec.nPhi));
        const SVector3 zdir(std::cos(phi) * std::cos(t), std::sin(phi) * std::cos(t), std::sin(t));
        const SVector3 xdir(-std::sin(phi), std::cos(phi), 0.f);
        li.register_module(ModuleInfo(pos, zdir, xdir, detid += 4, 0, spec.radl, spec.bbxi));
      }
      li.resize_shapes(1);
      ModuleShape ms;
      ms.round_assign(1.f, 0.f, 2.f, 0.01f);
      li.register_shape(ms, 0);
    }
    // the final fit's flags as MkFitGeometryESProducer sets them (FinalFitFlags: the defaults)
    PropagationConfig& pconf = ti.prop_config_nc();
    pconf.finding_inter_layer_pflags = PropagationFlags(PF_use_param_b_field | PF_apply_material);
    pconf.finding_intra_layer_pflags = PropagationFlags(PF_use_param_b_field | PF_apply_material);
    pconf.backward_fit_pflags = PropagationFlags(PF_use_param_b_field | PF_apply_material);
    pconf.final_fit_pflags = PropagationFlags(PF_use_param_b_field | PF_apply_material | PF_use_fit_b_field);
    pconf.apply_tracker_info(&ti);
  }

  void makeConfig(IterationConfig& ic) {
    ic.set_num_regions_layers(1, kNLayers);
    ic.m_region_order[0] = 0;
    ic.m_steering_params[0].fill_plan(0, kNLayers - 1);
    ic.m_steering_params[0].set_iterator_limits(1, 0, 2);
    for (int l = 0; l < kNLayers; ++l)
      ic.m_layer_configs[l].set_selection_limits(0.01f, 0.02f, 1.f, 2.f);
  }

  // the state of lane 0 propagated to the module's plane with the final fit's forward propagation: the mean energy loss
  // in the module as the forward pass applies it, no scattering
  bool propagateToPlane(const TrackerInfo& ti, MPlexLS& err, MPlexLV& par, MPlexQI& chg, const ModuleInfo& mi) {
    MPlexHV plPnt, plNrm;
    for (int n = 0; n < NN; ++n)
      for (int i = 0; i < 3; ++i) {
        plPnt(n, i, 0) = mi.pos[i];
        plNrm(n, i, 0) = mi.zdir[i];
      }
    MPlexLS outErr;
    MPlexLV outPar;
    MPlexQI fail(0), noMat(0);
    MPlexQF radl(mi.radl), bbxi(mi.bbxi);
    const final_fit::ModuleMaterial modMat{radl, bbxi};
    final_fit::propagate(err,
                         par,
                         chg,
                         plPnt,
                         plNrm,
                         outErr,
                         outPar,
                         fail,
                         1,
                         final_fit::Pass{ti.prop_config().final_fit_pflags, ti.prop_config().final_fit_ffflags, true},
                         &noMat,
                         &modMat);
    err = outErr;
    par = outPar;
    return fail(0, 0, 0) == 0;
  }

  // the module of layer l (ring * nPhi + iphi) nearest to (phi, z)
  int nearestModule(int l, float phi, float z) {
    const int np = kLayers[l].nPhi;
    const int iphi = int(std::lround((phi - modulePhi(l, 0)) / (2.f * Const::PI / np)));
    const int ring = std::clamp(int(std::floor(z / kLayers[l].length + 0.5f * nRings(l))), 0, nRings(l) - 1);
    return ring * np + ((iphi % np) + np) % np;
  }

  // the module of layer l the state crosses: the one nearest to its crossing of the layer radius
  int crossedModule(int l, const MPlexLS& err, const MPlexLV& par, const MPlexQI& chg) {
    MPlexQF rad;
    rad.setVal(kLayers[l].r);
    MPlexLS outErr;
    MPlexLV outPar;
    MPlexQI fail(0), noMat(1);
    propagateHelixToRMPlex(err, par, chg, rad, outErr, outPar, fail, 1, PropagationFlags(PF_none), &noMat);
    return nearestModule(l, std::atan2(outPar(0, 1, 0), outPar(0, 0, 0)), outPar(0, 2, 0));
  }

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <out.bin> [ntracks] [seed]\n", argv[0]);
    return 2;
  }
  const int nTracks = argc > 2 ? std::atoi(argv[2]) : 2000;
  std::mt19937 rng(argc > 3 ? std::atoi(argv[3]) : 4242);
  std::uniform_real_distribution<float> uni(0.f, 1.f);
  std::normal_distribution<float> gauss(0.f, 1.f);

  // the Phase-2 settings of MkFitGeometryESProducer, which the device code has as constexpr
  Config::usePropToPlane = true;
  Config::usePtMultScat = true;

  TrackerInfo ti;
  makeTracker(ti, rng);
  IterationConfig ic;
  makeConfig(ic);

  FitEvent ev;
  HitVec wrapper[2];  // pixel, strip
  std::vector<int> wrapperLayer[2];
  TrackVec tracks;
  for (int itrk = 0; itrk < nTracks; ++itrk) {
    const int charge = uni(rng) < 0.5f ? -1 : 1;
    const float pt = 0.9f * std::exp(uni(rng) * std::log(25.f));
    const float eta = 1.8f * uni(rng) - 0.9f;
    const float theta = 2.f * std::atan(std::exp(-eta));
    MPlexLS err(0.f);
    MPlexLV par(0.f);
    MPlexQI chg(charge);
    par(0, 0, 0) = 0.002f * gauss(rng);
    par(0, 1, 0) = 0.002f * gauss(rng);
    par(0, 2, 0) = 3.f * gauss(rng);
    par(0, 3, 0) = 1.f / pt;
    par(0, 4, 0) = Const::PI * (2.f * uni(rng) - 1.f);
    par(0, 5, 0) = theta;
    for (int i = 0; i < 6; ++i)
      err(0, i, i) = 1e-6f;
    // a shorter track (as stopped by the building), missing layers, and outlier hits
    const int nLayers = uni(rng) < 0.2f ? 5 + int(uni(rng) * 3) : kNLayers;
    const int nOutliers = uni(rng) < 0.15f ? (uni(rng) < 0.25f ? 2 : 1) : 0;
    int outlierLayer[2] = {-1, -1};
    for (int k = 0; k < nOutliers; ++k)
      outlierLayer[k] = 1 + int(uni(rng) * (nLayers - 1));
    std::vector<HitOnTrack> hots;
    TrackState first;
    bool ok = true;
    for (int l = 0; l < nLayers && ok; ++l) {
      int m = crossedModule(l, err, par, chg);
      const LayerInfo& li = ti.layer(l);
      MPlexLS errL = err;
      MPlexLV parL = par;
      for (int attempt = 0; attempt < 2; ++attempt) {
        errL = err;
        parL = par;
        ok = propagateToPlane(ti, errL, parL, chg, li.module_info(m));
        // on a neighbour's area: once more onto that module's plane
        const int mOn = nearestModule(l, std::atan2(parL(0, 1, 0), parL(0, 0, 0)), parL(0, 2, 0));
        if (!ok || mOn == m)
          break;
        m = mOn;
      }
      if (!ok || std::abs(parL(0, 2, 0)) > kLayers[l].halfZ) {
        ok = false;
        break;
      }
      err = errL;
      par = parL;
      if (l == 0) {
        for (int i = 0; i < 6; ++i)
          first.parameters[i] = par(0, i, 0);
        first.charge = charge;
      }
      if (l > 0 && uni(rng) < 0.08f) {
        hots.push_back({Hit::kHitMissIdx, l});
        continue;
      }
      const ModuleInfo& mi = li.module_info(m);
      const SVector3 ydir = mi.calc_ydir();
      const bool outlier = l == outlierLayer[0] || l == outlierLayer[1];
      const float du =
          kLayers[l].sigmaX * (outlier ? (15.f + 25.f * uni(rng)) * (uni(rng) < 0.5f ? -1 : 1) : gauss(rng));
      const float dv = kLayers[l].sigmaY * gauss(rng);
      SVector3 pos(par(0, 0, 0), par(0, 1, 0), par(0, 2, 0));
      pos += du * mi.xdir + dv * ydir;
      SMatrixSym33 herr;
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j <= i; ++j)
          herr(i, j) = kLayers[l].sigmaX * kLayers[l].sigmaX * mi.xdir[i] * mi.xdir[j] +
                       kLayers[l].sigmaY * kLayers[l].sigmaY * ydir[i] * ydir[j];
      Hit hit(pos, herr);
      const int w = kLayers[l].pixel ? 0 : 1;
      if (kLayers[l].pixel)
        hit.setupAsPixel(m, 1, 1);
      else
        hit.setupAsStrip(m, 3000, 1);
      hots.push_back({int(wrapper[w].size()), l});
      wrapper[w].push_back(hit);
      wrapperLayer[w].push_back(l);
    }
    if (!ok || hots.size() < 4)
      continue;
    // the start state: the generated state at the first layer, smeared
    TrackState st = first;
    st.parameters[0] += 0.001f * gauss(rng);
    st.parameters[1] += 0.001f * gauss(rng);
    st.parameters[2] += 0.001f * gauss(rng);
    st.parameters[3] *= 1.f + 0.02f * gauss(rng);
    st.parameters[4] += 0.001f * gauss(rng);
    st.parameters[5] += 0.001f * gauss(rng);
    for (int i = 0; i < 6; ++i)
      st.errors(i, i) = i == 3 ? std::pow(0.02f * st.parameters[3], 2) : 1e-6f;
    tracks.emplace_back(st, 0.f, int(tracks.size()), int(hots.size()), hots.data());
  }

  EventOfHits eoh(ti);
  eoh.reset();
  for (int l = 0; l < kNLayers; ++l)
    eoh[l].beginRegistrationOfHits(wrapper[kLayers[l].pixel ? 0 : 1]);
  for (int w = 0; w < 2; ++w)
    for (size_t i = 0; i < wrapper[w].size(); ++i)
      eoh[wrapperLayer[w][i]].registerHit(i);
  for (int l = 0; l < kNLayers; ++l)
    eoh[l].endRegistrationOfHits(false);

  // the inputs of the device fit
  ev.nPixel = wrapper[0].size();
  for (int w = 0; w < 2; ++w)
    for (size_t i = 0; i < wrapper[w].size(); ++i) {
      const Hit& h = wrapper[w][i];
      HitRec rec{h.x(), h.y(), h.z(), {}, mkfitdev::hitpack::pack(h.detIDinLayer(), 0, 0, 0), wrapperLayer[w][i]};
      std::memcpy(rec.err, h.errArray(), sizeof(rec.err));
      ev.hits.push_back(rec);
    }
  auto toRec = [](const Track& t) {
    TrackRec rec{};
    for (int i = 0; i < 6; ++i)
      rec.par[i] = t.parameters()[i];
    std::memcpy(rec.err, t.errArray(), sizeof(rec.err));
    rec.chi2 = t.chi2();
    rec.charge = t.charge();
    rec.label = t.label();
    rec.nTotalHits = t.nTotalHits();
    rec.nFoundHits = t.nFoundHits();
    for (int k = 0; k < t.nTotalHits(); ++k)
      rec.hot[k] = mkfitdev::HitOnTrack{t.getHitOnTrack(k).index, t.getHitOnTrack(k).layer};
    return rec;
  };
  for (auto const& t : tracks)
    ev.in.push_back(toRec(t));

  // the device ES from the same tracker and configuration
  const auto es = mkfitdev::fillESDataHost(ti, ic);
  auto blob = [&ev](auto const& coll) {
    using Layout = typename std::remove_cvref_t<decltype(coll)>::Layout;
    const int32_t rows = coll.const_view().metadata().size();
    const auto* data = reinterpret_cast<const std::byte*>(coll.const_buffer().data());
    ev.esRows.push_back(rows);
    ev.esBlobs.emplace_back(data, data + Layout::computeDataSize(rows));
  };
  blob(*es->layers);
  blob(*es->modules);
  blob(*es->detIdMap);
  blob(*es->material);
  ev.config = es->hostConfigValue();
  ev.sizes = es->sizes;

  // MkFitCore's final fit with the per-hit states and their forward inputs
  MkBuilder::populate();
  auto builder = MkBuilder::make_builder(true);
  FinalFitHitStates hitStates;
  hitStates.perHit = true;
  hitStates.validate = true;
  MkJob job({ti, ic, eoh, eoh.refBeamSpot(), nullptr, nullptr});
  builder->set_hit_states_output(&hitStates);
  builder->begin_event(&job, nullptr, "hitStatesTest");
  builder->import_tracks(tracks);
  builder->fittracks();
  TrackVec fitted;
  builder->export_tracks(fitted);
  builder->end_event();
  builder->set_hit_states_output(nullptr);

  int nRefit = 0;
  for (size_t i = 0; i < fitted.size(); ++i) {
    RefRec ref{};
    ref.out = toRec(fitted[i]);
    nRefit += fitted[i].nFoundHits() < tracks[i].nFoundHits();
    for (int k = 0; k < fitted[i].nTotalHits(); ++k) {
      ref.smoothed[k] = hitStates.smoothed[i][k];
      ref.fwd[k] = hitStates.fwd[i][k];
      ref.bwd[k] = hitStates.bwd[i][k];
    }
    ev.ref.push_back(ref);
  }
  std::printf("MkFitCore final fit: %zu tracks, %zu pixel + %zu strip hits, %d tracks with hits removed\n",
              fitted.size(),
              wrapper[0].size(),
              wrapper[1].size(),
              nRefit);
  if (!writeFile(argv[1], ev)) {
    std::fprintf(stderr, "cannot write %s\n", argv[1]);
    return 2;
  }
  return 0;
}
