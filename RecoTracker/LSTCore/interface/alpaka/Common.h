#ifndef RecoTracker_LSTCore_interface_alpaka_Common_h
#define RecoTracker_LSTCore_interface_alpaka_Common_h

#include <format>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>

#include "FWCore/Utilities/interface/HostDeviceConstant.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#ifndef LST_STANDALONE
#include "FWCore/Utilities/interface/Exception.h"
#endif
#include "RecoTracker/LSTCore/interface/Common.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::lst {

  using namespace ::lst;

  // Format the arguments according to the format string, and log the result as a warning.
  // Defined in LST.cc, which is compiled only by the host compiler: nvcc fails to compile std::vformat in device code
  // with GCC 16 in c++23 mode with --expt-relaxed-constexpr.
  ALPAKA_FN_HOST void lstWarningImpl(std::string_view format, std::format_args args);

  template <typename... Args>
  ALPAKA_FN_HOST ALPAKA_FN_INLINE void lstWarning(std::format_string<Args...> format, Args&&... args) {
    lstWarningImpl(format.get(), std::make_format_args(args...));
  }

  [[noreturn]] ALPAKA_FN_HOST ALPAKA_FN_INLINE void lstLogicError(std::string const& message) {
#ifdef LST_STANDALONE
    throw std::runtime_error(message);
#else
    throw cms::Exception("LogicError") << message;
#endif
  }

  // The constants below are usually used in functions like alpaka::math::min(),
  // expecting a reference (T const&) in the arguments. Hence,
  // HOST_DEVICE_CONSTANT needs to be used instead of constexpr.

  HOST_DEVICE_CONSTANT float kPi = std::numbers::pi_v<float>;
  // 15 MeV constant from the approximate Bethe-Bloch formula
  HOST_DEVICE_CONSTANT float kMulsInGeV = 0.015;
  HOST_DEVICE_CONSTANT float kMiniMulsPtScaleBarrel[6] = {0.0052, 0.0038, 0.0034, 0.0034, 0.0032, 0.0034};
  HOST_DEVICE_CONSTANT float kMiniMulsPtScaleEndcap[5] = {0.006, 0.006, 0.006, 0.006, 0.006};
  HOST_DEVICE_CONSTANT float kMiniRminMeanBarrel[6] = {
      25.007152356, 37.2186993757, 52.3104270826, 68.6658656666, 85.9770373007, 108.301772384};
  HOST_DEVICE_CONSTANT float kMiniRminMeanEndcap[5] = {
      130.992832231, 154.813883559, 185.352604327, 221.635123002, 265.022076742};
  HOST_DEVICE_CONSTANT float k2Rinv1GeVf = (kC * kB) / 2;
  HOST_DEVICE_CONSTANT float kR1GeVf = 1. / (kC * kB);
  HOST_DEVICE_CONSTANT float kSinAlphaMax = 0.95;
  // Relative slack on a creation cut copied into a counting kernel, so that codegen differences can never make the
  // count reject a candidate that creation accepts.
  HOST_DEVICE_CONSTANT float kCountCutSlack = 1.001f;
  HOST_DEVICE_CONSTANT float kDeltaZLum = 15.0;
  HOST_DEVICE_CONSTANT float kStripPSZpitch = 2.4;
  HOST_DEVICE_CONSTANT float kWidth2S = 0.009;
  HOST_DEVICE_CONSTANT float kDisks2SMinRadius = 60.0;
  HOST_DEVICE_CONSTANT float kWidthPS = 0.01;
  HOST_DEVICE_CONSTANT float kPt_betaMax = 7.0;
  HOST_DEVICE_CONSTANT int kNTripletThreshold = 1000;
  HOST_DEVICE_CONSTANT int kNQuintupletThreshold = 100000;
  HOST_DEVICE_CONSTANT int kLogicalOTLayers = 11;  // logical OT layers are 1..11
  // pLS radius of 5 GeV. Below it the pT5 r-z and rPhi chi2 cuts check the pLS-to-T5 pairing; at or above it
  // there are no such cuts, and pT5s whose score exceeds kpT5DemoteScore are written as T5 track candidates.
  HOST_DEVICE_CONSTANT float kpT5HighPtRadius = 5.0f * kR1GeVf;
  // pT5s above 5 GeV whose score (pLS-to-T5 rPhiChiSquared) exceeds this are written as T5 track candidates.
  HOST_DEVICE_CONSTANT float kpT5DemoteScore = 200.f;
  HOST_DEVICE_CONSTANT auto kMaxPLSHitBitsInHitsSoA = ::lst::kMaxPLSHitBitsInHitsSoA;

  // Cluster sizes above this are not told apart, as in the three bits of the outer tracker readout.
  HOST_DEVICE_CONSTANT uint16_t kMaxClustSize = 8;

  HOST_DEVICE_CONSTANT float kMiniDeltaTilted[3] = {0.26f, 0.26f, 0.26f};
  HOST_DEVICE_CONSTANT float kMiniDeltaFlat[6] = {0.26f, 0.16f, 0.16f, 0.18f, 0.18f, 0.18f};
  HOST_DEVICE_CONSTANT float kMiniDeltaLooseTilted[3] = {0.4f, 0.4f, 0.4f};
  HOST_DEVICE_CONSTANT float kMiniDeltaEndcap[5][15] = {
      {0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, /*10*/ 0.18f, 0.18f, 0.18f, 0.18f, 0.18f},
      {0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, /*10*/ 0.18f, 0.18f, 0.18f, 0.18f, 0.18f},
      {0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.18f, 0.18f, /*10*/ 0.18f, 0.18f, 0.18f, 0.18f, 0.18f},
      {0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.18f, 0.18f, /*10*/ 0.18f, 0.18f, 0.18f, 0.18f, 0.18f},
      {0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.18f, /*10*/ 0.18f, 0.18f, 0.18f, 0.18f, 0.18f}};

  namespace dnn {

    // Common constants for both DNNs
    HOST_DEVICE_CONSTANT float kPhi_norm = kPi;
    HOST_DEVICE_CONSTANT float kEtaSize = 0.25f;  // Bin size in eta.
    constexpr unsigned int kPtBins = 2;
    constexpr unsigned int kEtaBins = 10;
    HOST_DEVICE_CONSTANT float kLogDcaMax = 1.4913617f;  // log10(1 + 30 cm)

    namespace t5embdnn {
      // largest squared distance of two T5s of the same particle, written with the weights
      HOST_DEVICE_CONSTANT float kMaxDuplicateD2 = 0.096f;
    }  // namespace t5embdnn

    namespace plsembdnn {
      HOST_DEVICE_CONSTANT float kEta_norm = 4.0f;
      HOST_DEVICE_CONSTANT float kEtaErr_norm = 0.00139f;
      // largest distance of a pixel seed to a T5 of the same particle, written with the weights
      HOST_DEVICE_CONSTANT float kWP[kEtaBins] = {
          0.8020f, 0.7642f, 0.8345f, 0.7931f, 0.8528f, 0.8738f, 0.6627f, 0.4839f, 0.4275f, 0.3932f};
    }  // namespace plsembdnn

    namespace t3dnn {
      HOST_DEVICE_CONSTANT float kEta_norm = 2.5f;
      HOST_DEVICE_CONSTANT float kZ_max = 224.149505f;
      HOST_DEVICE_CONSTANT float kR_max = 98.932365f;
      HOST_DEVICE_CONSTANT float kRzResidual_norm = 0.1f;  // cm, order of the PS z resolution
      HOST_DEVICE_CONSTANT unsigned int kOutputFeatures = 3;
      // Extra DNN inputs computed from the candidate's MDs
      struct ExtraFeatures {
        float mdDirW[Params_T3::kLayers];  // MD direction log-likelihood of each MD
        float rzResidual;  // z of the middle MD relative to the r-z line through the other two (positive: away from 0)
        float nMDMod[Params_T3::kLayers];   // MDs in the module of each MD
        float dcaXY;                        // dcaXY of the circle through the anchors
        float clustSize[Params_T3::kHits];  // strips per cluster, anchor and other hit of each MD
        float hitSharing;                   // MDs that use a hit, product over the six hits
        float inwardChi2;                   // chi2 of the best segment that continues the T3 inwards
      };
      // inwardChi2 without such a segment, and its largest value
      HOST_DEVICE_CONSTANT float kMaxInwardChi2 = 1e4f;
      // smallest prompt + displaced score of a T3
      HOST_DEVICE_CONSTANT float kWp[kPtBins][kEtaBins] = {
          {2.71e-05f, 3.84e-05f, 6.80e-05f, 1.54e-04f, 3.60e-04f, 4.87e-04f, 4.33e-04f, 4.10e-04f, 3.81e-04f, 2.69e-04f},
          {5.47e-05f, 6.17e-05f, 2.65e-04f, 3.56e-04f, 8.43e-04f, 2.05e-03f, 1.55e-02f, 1.09e-02f, 2.47e-03f, 4.08e-04f}};
      // smallest ratio of the displaced and fake scores of a T3 as track candidate
      HOST_DEVICE_CONSTANT float kWpTC = 0.45f;
    }  // namespace t3dnn

    namespace t5dnn {
      HOST_DEVICE_CONSTANT float kEta_norm = 2.5f;
      HOST_DEVICE_CONSTANT float kZ_max = 267.2349854f;
      HOST_DEVICE_CONSTANT float kR_max = 110.1099396f;
      constexpr unsigned int kOutputFeatures = 3;
      // Extra DNN inputs computed from the candidate's MDs
      struct ExtraFeatures {
        float mdDirMeanW;    // MD direction log-likelihood, mean over the MDs
        float mdDirMaxW;     // MD direction log-likelihood, largest
        float nT3OutMid;     // T3s leaving the middle MD
        float nT3OutFirst;   // T3s leaving the first MD
        float nMDFirstMod;   // MDs in the first module
        float dcaXY;         // dcaXY of the circle through the anchors
        float mdDirMaxPull;  // MD direction pull, largest (not a DNN input: used by the T4 cut)
      };
      // smallest prompt + displaced score of a T5, per bin
      HOST_DEVICE_CONSTANT float kWp[kPtBins][kEtaBins] = {
          {0.6602f, 0.6763f, 0.8005f, 0.8220f, 0.7213f, 0.7569f, 0.8616f, 0.9037f, 0.9383f, 0.9442f},
          {0.6835f, 0.6647f, 0.6756f, 0.5549f, 0.4632f, 0.3046f, 0.6880f, 0.9032f, 0.8630f, 0.4608f}};
    }  // namespace t5dnn

    namespace pt3dnn {
      HOST_DEVICE_CONSTANT float kEta_norm = 2.5f;

      // 95% sig-efficiency for abs(eta) <= 1.25, 84% for abs(eta) > 1.25
      HOST_DEVICE_CONSTANT float kWp_pT3[kEtaBins] = {
          0.6288f, 0.8014f, 0.7218f, 0.743f, 0.7519f, 0.8633f, 0.6934f, 0.6983f, 0.6502f, 0.7037f};
      // 95% sig-efficiency for high pT bin
      HOST_DEVICE_CONSTANT float kWpHigh_pT3 = 0.657f;
      // 99.5% sig-efficiency for abs(eta) <= 1.25, 99% for abs(eta) > 1.25
      HOST_DEVICE_CONSTANT float kWp_pT5[kEtaBins] = {
          0.1227f, 0.1901f, 0.218f, 0.3438f, 0.1011f, 0.1502f, 0.0391f, 0.0471f, 0.1444f, 0.1007f};
      // 99.5% signal efficiency for high pT bin
      HOST_DEVICE_CONSTANT float kWpHigh_pT5 = 0.1498f;

      // kWp's must be defined with inline static in the structs to compile.
      struct pT3WP {
        ALPAKA_FN_ACC static inline float wp(unsigned i) { return kWp_pT3[i]; }
        ALPAKA_FN_ACC static inline float wpHigh() { return kWpHigh_pT3; }
      };
      struct pT5WP {
        ALPAKA_FN_ACC static inline float wp(unsigned i) { return kWp_pT5[i]; }
        ALPAKA_FN_ACC static inline float wpHigh() { return kWpHigh_pT5; }
      };
    }  // namespace pt3dnn

    namespace t4dnn {
      HOST_DEVICE_CONSTANT float kZ_max = 267.2349854f;
      HOST_DEVICE_CONSTANT float kR_max = 110.1099396f;
      HOST_DEVICE_CONSTANT float kEta_norm = 2.5f;
      // smallest displaced score of a T4, per bin
      HOST_DEVICE_CONSTANT float kWp[kPtBins][kEtaBins] = {
          {0.0441f, 0.0765f, 0.0982f, 0.1396f, 0.0944f, 0.1342f, 0.2709f, 0.1909f, 0.1267f, 0.0746f},
          {0.0020f, 0.1801f, 0.0761f, 0.0676f, 0.0493f, 0.0443f, 0.1148f, 0.0882f, 0.2694f, 0.0796f}};
    }  // namespace t4dnn

  }  // namespace dnn

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst
#endif
