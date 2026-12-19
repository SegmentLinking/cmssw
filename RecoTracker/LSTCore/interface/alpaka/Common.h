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
  HOST_DEVICE_CONSTANT float kPixelPSZpitch = 0.15;
  HOST_DEVICE_CONSTANT float kStripPSZpitch = 2.4;
  HOST_DEVICE_CONSTANT float kStrip2SZpitch = 5.0;
  HOST_DEVICE_CONSTANT float kWidth2S = 0.009;
  HOST_DEVICE_CONSTANT float kDisks2SMinRadius = 60.0;
  HOST_DEVICE_CONSTANT float kWidthPS = 0.01;
  HOST_DEVICE_CONSTANT float kPt_betaMax = 7.0;
  HOST_DEVICE_CONSTANT int kNTripletThreshold = 1000;
  HOST_DEVICE_CONSTANT int kNQuintupletThreshold = 100000;
  HOST_DEVICE_CONSTANT int kLogicalOTLayers = 11;  // logical OT layers are 1..11
  HOST_DEVICE_CONSTANT auto kMaxPLSHitBitsInHitsSoA = ::lst::kMaxPLSHitBitsInHitsSoA;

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

    namespace t3dnn {
      HOST_DEVICE_CONSTANT float kEta_norm = 2.5f;
      HOST_DEVICE_CONSTANT float kZ_max = 224.149505f;
      HOST_DEVICE_CONSTANT float kR_max = 98.932365f;
      HOST_DEVICE_CONSTANT unsigned int kOutputFeatures = 3;
      HOST_DEVICE_CONSTANT float kWp_prompt[kPtBins][kEtaBins] = {
          {0.4957f, 0.5052f, 0.5201f, 0.5340f, 0.4275f, 0.4708f, 0.4890f, 0.4932f, 0.5400f, 0.5449f},
          {0.0302f, 0.0415f, 0.0994f, 0.1791f, 0.1960f, 0.2467f, 0.3227f, 0.3242f, 0.2367f, 0.2187f}};
      HOST_DEVICE_CONSTANT float kWp_displaced[kPtBins][kEtaBins] = {
          {0.0334f, 0.0504f, 0.0748f, 0.0994f, 0.1128f, 0.1123f, 0.1118f, 0.1525f, 0.1867f, 0.1847f},
          {0.0091f, 0.0075f, 0.0350f, 0.0213f, 0.0435f, 0.0676f, 0.1957f, 0.1649f, 0.1080f, 0.1046f}};
    }  // namespace t3dnn

    namespace t5dnn {
      HOST_DEVICE_CONSTANT float kEta_norm = 2.5f;
      HOST_DEVICE_CONSTANT float kZ_max = 267.2349854f;
      HOST_DEVICE_CONSTANT float kR_max = 110.1099396f;
      HOST_DEVICE_CONSTANT float kLogDcaMax = 1.4913617f;  // log10(1 + 30 cm)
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
      // keeps 0.95 of fully matched T5s per bin
      HOST_DEVICE_CONSTANT float kWp[kPtBins][kEtaBins] = {
          {0.8838f, 0.8933f, 0.9270f, 0.9192f, 0.8223f, 0.8524f, 0.9099f, 0.9383f, 0.9640f, 0.9608f},
          {0.9761f, 0.9744f, 0.9855f, 0.9765f, 0.9327f, 0.8803f, 0.8803f, 0.8978f, 0.9049f, 0.8822f}};
    }  // namespace t5dnn

    namespace pt3dnn {
      // seed pT bin and seed |eta| band edges of the linking working points
      constexpr unsigned int kLinkPtBins = 6;
      constexpr unsigned int kLinkEtaBins = 3;
      HOST_DEVICE_CONSTANT float kLinkPtEdges[kLinkPtBins - 1] = {2.0f, 5.0f, 10.0f, 25.0f, 50.0f};
      HOST_DEVICE_CONSTANT float kLinkEtaEdges[kLinkEtaBins - 1] = {1.1f, 1.7f};
      // logit at the retention quantile of the true prompt links per cell (pT3 and pT5 at their own retentions, the
      // lowest-pT barrel pT3 cell looser), written by standalone/analysis/DNN/wp_pixel_link_DNN.py
      HOST_DEVICE_CONSTANT float kWp_pT3[kLinkPtBins][kLinkEtaBins] = {{2.812997f, 2.520295f, 3.04554f},
                                                                       {3.746452f, 2.818599f, 3.412654f},
                                                                       {3.146371f, 2.56101f, 3.473284f},
                                                                       {2.254482f, 2.095798f, 2.890949f},
                                                                       {2.254482f, 2.095798f, 2.890949f},
                                                                       {2.254482f, 2.095798f, 2.890949f}};
      HOST_DEVICE_CONSTANT float kWp_pT5[kLinkPtBins][kLinkEtaBins] = {{1.86903f, 1.08019f, 0.5799485f},
                                                                       {2.306298f, 1.753147f, 1.318318f},
                                                                       {2.289254f, 0.8579575f, 1.313595f},
                                                                       {1.013094f, 0.5788518f, 1.270412f},
                                                                       {1.013094f, 0.5788518f, 1.270412f},
                                                                       {1.013094f, 0.5788518f, 1.270412f}};

      // kWp's must be defined with inline static in the structs to compile.
      struct pT3WP {
        ALPAKA_FN_ACC static inline float wp(unsigned i, unsigned j) { return kWp_pT3[i][j]; }
      };
      struct pT5WP {
        ALPAKA_FN_ACC static inline float wp(unsigned i, unsigned j) { return kWp_pT5[i][j]; }
      };
    }  // namespace pt3dnn

    namespace t4dnn {
      HOST_DEVICE_CONSTANT float kZ_max = 267.2349854f;
      HOST_DEVICE_CONSTANT float kR_max = 110.1099396f;
      HOST_DEVICE_CONSTANT float kEta_norm = 2.5f;
      // keeps 0.9 of fully matched displaced T4s per bin
      HOST_DEVICE_CONSTANT float kWp[kPtBins][kEtaBins] = {
          {0.0554f, 0.0925f, 0.2298f, 0.3026f, 0.1253f, 0.1596f, 0.3271f, 0.1529f, 0.1166f, 0.0593f},
          {0.0129f, 0.5345f, 0.2326f, 0.3337f, 0.1134f, 0.0325f, 0.1085f, 0.0919f, 0.3781f, 0.0417f}};
    }  // namespace t4dnn

  }  // namespace dnn

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst
#endif
