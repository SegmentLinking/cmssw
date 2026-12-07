#ifndef write_lst_ntuple_h
#define write_lst_ntuple_h

#include <iostream>
#include <tuple>

#include "lst_math.h"
#include "LSTEvent.h"

#include "AnalysisConfig.h"
#include "trkCore.h"
#include "AccessHelper.h"
#include "TransformerModel.h"

using LSTEvent = ALPAKA_ACCELERATOR_NAMESPACE::lst::LSTEvent;

// Common
void createOutputBranches();
void createJetBranches();
void createT5DNNBranches();
void createT3DNNBranches();
void createT4DNNBranches();
void createSimTrackContainerBranches();
void createTrackCandidateBranches();
void createMiniDoubletBranches();
void createLineSegmentBranches();
void createTripletBranches();
void createQuadrupletBranches();
void createQuintupletBranches();
void createPixelLineSegmentBranches();
void createPixelTripletBranches();
void createPixelQuintupletBranches();
void createOccupancyBranches();
void createOCBranches();

void fillOutputBranches(LSTEvent* event, TransformerOutput const* transformerOutput = nullptr);

// Hits of the transformer's T3 rows, with their sim tracks, for decoders run offline (transformer-oc
// analysis/lst_ball_decoder.py). Call with the tracking ntuple entry of the event loaded. Binary, per event:
//   int32 evt, uint32 nT3s, uint32 nHits, uint32 nSimEntries,
//   int32 hitLocal[nT3s][6]   row of the hit table of every hit of every T3 row (order of getHitsFromT3)
//   int32 hitIdx[nHits]       index in the tracking ntuple's ph2_* (or pix_*) hits, as oc_hitIdxs
//   int32 layer[nHits]        1-6 barrel, 7-11 endcap, as oc_nLayers
//   uint32 simPtr[nHits + 1], int32 sims[nSimEntries]: distinct sim tracks (>= 0) with a sim hit on the hit, as
//                             matchedSimTrkIdxsAndFracsFromCounts counts them
void dumpTransformerHits(LSTEvent* event, TransformerOutput const& out, int evt, std::ofstream& file);
void setOccupancyBranches(LSTEvent* event);
void setGenJetBranches(LSTEvent* event);
unsigned int setSimTrackContainerBranches(LSTEvent* event);
void setTrackCandidateBranches(LSTEvent* event,
                               unsigned int n_accepted_tracks,
                               std::map<unsigned int, unsigned int> t5_idx_map,
                               std::map<unsigned int, unsigned int> pls_idx_map,
                               std::map<unsigned int, unsigned int> pt3_idx_map,
                               std::map<unsigned int, unsigned int> pt5_idx_map,
                               std::map<unsigned int, unsigned int> t4_idx_map,
                               float matchfrac);
std::map<unsigned int, unsigned int> setMiniDoubletBranches(LSTEvent* event,
                                                            unsigned int n_accepted_simtrk,
                                                            float matchfrac);
std::map<unsigned int, unsigned int> setLineSegmentBranches(LSTEvent* event,
                                                            unsigned int n_accepted_simtrk,
                                                            float matchfrac,
                                                            std::map<unsigned int, unsigned int> const& md_idx_map);
std::map<unsigned int, unsigned int> setTripletBranches(LSTEvent* event,
                                                        unsigned int n_accepted_simtrk,
                                                        float matchfrac,
                                                        std::map<unsigned int, unsigned int> const& ls_idx_map);
std::map<unsigned int, unsigned int> setQuadrupletBranches(LSTEvent* event,
                                                           unsigned int n_accepted_simtrk,
                                                           float matchfrac,
                                                           std::map<unsigned int, unsigned int> const& t3_idx_map);
std::map<unsigned int, unsigned int> setQuintupletBranches(LSTEvent* event,
                                                           unsigned int n_accepted_simtrk,
                                                           float matchfrac,
                                                           std::map<unsigned int, unsigned int> const& t3_idx_map);
std::map<unsigned int, unsigned int> setPixelLineSegmentBranches(LSTEvent* event,
                                                                 unsigned int n_accepted_simtrk,
                                                                 float matchfrac,
                                                                 std::map<unsigned int, unsigned int> const& ls_idx_map);
std::map<unsigned int, unsigned int> setPixelTripletBranches(LSTEvent* event,
                                                             unsigned int n_accepted_simtrk,
                                                             float matchfrac,
                                                             std::map<unsigned int, unsigned int> const& pls_idx_map,
                                                             std::map<unsigned int, unsigned int> const& t3_idx_map);
std::map<unsigned int, unsigned int> setPixelQuintupletBranches(LSTEvent* event,
                                                                unsigned int n_accepted_simtrk,
                                                                float matchfrac,
                                                                std::map<unsigned int, unsigned int> const& pls_idx_map,
                                                                std::map<unsigned int, unsigned int> const& t5_idx_map);
void setOCBranches(LSTEvent* event,
                   TransformerOutput const& transformerOutput,
                   unsigned int n_accepted_simtrk,
                   float matchfrac,
                   std::map<unsigned int, unsigned int> const& t3_idx_map);

void fillT5DNNBranches(LSTEvent* event, unsigned int T3);
void fillT3DNNBranches(LSTEvent* event, unsigned int iT3);
void fillT4DNNBranches(LSTEvent* event, unsigned int T4);
void setT5DNNBranches(LSTEvent* event);
void setT3DNNBranches(LSTEvent* event, float matchfrac = 0.75);
void setT4DNNBranches(LSTEvent* event);

std::tuple<int, float, float, float, int, std::vector<int>> parseTrackCandidate(
    LSTEvent* event,
    unsigned int,
    std::vector<float> const& trk_ph2_x,
    std::vector<float> const& trk_ph2_y,
    std::vector<float> const& trk_ph2_z,
    std::vector<int> const& trk_simhit_simTrkIdx,
    std::vector<std::vector<int>> const& trk_ph2_simHitIdx,
    std::vector<std::vector<int>> const& trk_pix_simHitIdx,
    float matchfrac = 0.75);
std::tuple<int, float, float, float, int, std::vector<int>, std::vector<float>> parseTrackCandidateAllMatch(
    LSTEvent* event,
    unsigned int,
    std::vector<float> const& trk_ph2_x,
    std::vector<float> const& trk_ph2_y,
    std::vector<float> const& trk_ph2_z,
    std::vector<int> const& trk_simhit_simTrkIdx,
    std::vector<std::vector<int>> const& trk_ph2_simHitIdx,
    std::vector<std::vector<int>> const& trk_pix_simHitIdx,
    float& percent_matched,
    float matchfrac = 0.75);
std::tuple<float, float, float, std::vector<unsigned int>, std::vector<lst::HitType>> parsepT5(LSTEvent* event,
                                                                                               unsigned int);
std::tuple<float, float, float, std::vector<unsigned int>, std::vector<lst::HitType>> parsepT3(LSTEvent* event,
                                                                                               unsigned int);
std::tuple<float, float, float, std::vector<unsigned int>, std::vector<lst::HitType>> parseT5(
    LSTEvent* event,
    unsigned int,
    std::vector<float> const& trk_ph2_x,
    std::vector<float> const& trk_ph2_y,
    std::vector<float> const& trk_ph2_z);
std::tuple<float, float, float, std::vector<unsigned int>, std::vector<lst::HitType>> parseT4(
    LSTEvent* event,
    unsigned int,
    std::vector<float> const& trk_ph2_x,
    std::vector<float> const& trk_ph2_y,
    std::vector<float> const& trk_ph2_z);
std::tuple<float, float, float, std::vector<unsigned int>, std::vector<lst::HitType>> parsepLS(LSTEvent* event,
                                                                                               unsigned int);

// Print multiplicities
void printMiniDoubletMultiplicities(LSTEvent* event);
void printHitMultiplicities(LSTEvent* event);

// Print objects (GPU)
void printAllObjects(LSTEvent* event);
void printMDs(LSTEvent* event);
void printLSs(LSTEvent* event);
void printpLSs(LSTEvent* event);
void printT3s(LSTEvent* event);

#endif
