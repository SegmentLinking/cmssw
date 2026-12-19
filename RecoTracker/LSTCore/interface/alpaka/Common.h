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
      // keeps 0.8 of the true prompt pLS-T3 links per bin, written by standalone/analysis/DNN/wp_pixel_link_DNN.py
      HOST_DEVICE_CONSTANT float kWp_pT3[kPtBins][kEtaBins] = {
          {3.029386f, 3.13592f, 3.187613f, 3.29844f, 3.051039f, 2.325012f, 2.612373f, 2.949147f, 3.395892f, 3.236476f},
          {2.148845f, 2.014569f, 2.58224f, 2.921288f, 2.325455f, 2.108173f, 2.403535f, 3.285137f, 3.521731f, 3.237079f}};
      // keeps 0.98 of the true prompt pLS-T5 links per bin, written by standalone/analysis/DNN/wp_pixel_link_DNN.py
      HOST_DEVICE_CONSTANT float kWp_pT5[kPtBins][kEtaBins] = {{1.983132f,
                                                                2.095839f,
                                                                1.938306f,
                                                                1.867977f,
                                                                1.417264f,
                                                                1.23578f,
                                                                0.9444126f,
                                                                0.6624211f,
                                                                0.7118307f,
                                                                0.5563301f},
                                                               {2.115354f,
                                                                0.13239f,
                                                                2.251064f,
                                                                1.751738f,
                                                                0.5635862f,
                                                                0.7232283f,
                                                                0.6366287f,
                                                                1.003849f,
                                                                1.306537f,
                                                                1.143051f}};

      // kWp's must be defined with inline static in the structs to compile.
      struct pT3WP {
        ALPAKA_FN_ACC static inline float wp(unsigned ptBin, unsigned etaBin) { return kWp_pT3[ptBin][etaBin]; }
      };
      struct pT5WP {
        ALPAKA_FN_ACC static inline float wp(unsigned ptBin, unsigned etaBin) { return kWp_pT5[ptBin][etaBin]; }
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
