#ifndef RecoTracker_LSTCore_src_alpaka_NeuralNetwork_h
#define RecoTracker_LSTCore_src_alpaka_NeuralNetwork_h

#include "FWCore/Utilities/interface/CMSUnrollLoop.h"
#include "HeterogeneousCore/AlpakaMath/interface/deltaPhi.h"

#include "RecoTracker/LSTCore/interface/alpaka/Common.h"
#include "RecoTracker/LSTCore/interface/MiniDoubletsSoA.h"
#include "RecoTracker/LSTCore/interface/TripletsSoA.h"

#include "TrackGeometry.h"
#include "T5NeuralNetworkWeights.h"
#include "T3NeuralNetworkWeights.h"
#include "pT3NeuralNetworkWeights.h"
#include "T5EmbedNetworkWeights.h"
#include "pLSEmbedNetworkWeights.h"
#include "T4NeuralNetworkWeights.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::lst {

  template <int FEATURES, alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void softmax_activation(TAcc const& acc, float (&input)[FEATURES]) {
    float sum = 0.f;
    // Compute exp and sum
    CMS_UNROLL_LOOP
    for (unsigned int i = 0; i < FEATURES; ++i) {
      input[i] = alpaka::math::exp(acc, input[i]);
      sum += input[i];
    }

    // Normalize
    CMS_UNROLL_LOOP
    for (unsigned int i = 0; i < FEATURES; ++i) {
      input[i] /= sum;
    }
  }

  template <int FEATURES>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void relu_activation(float (&input)[FEATURES]) {
    CMS_UNROLL_LOOP
    for (unsigned int col = 0; col < FEATURES; ++col) {
      input[col] = (input[col] > 0.f) ? input[col] : 0.f;
    }
  }

  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE float sigmoid_activation(TAcc const& acc, const float x) {
    const float e = alpaka::math::exp(acc, x);
    return e / (e + 1.f);
  }

  template <int IN_FEATURES, int OUT_FEATURES>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void linear_layer(const float (&input)[IN_FEATURES],
                                                   float (&output)[OUT_FEATURES],
                                                   const float (&weights)[IN_FEATURES][OUT_FEATURES],
                                                   const float (&biases)[OUT_FEATURES]) {
    CMS_UNROLL_LOOP
    for (unsigned int i = 0; i < OUT_FEATURES; ++i) {
      output[i] = biases[i];
      CMS_UNROLL_LOOP
      for (int j = 0; j < IN_FEATURES; ++j) {
        output[i] += input[j] * weights[j][i];
      }
    }
  }

  namespace t3dnn {
    template <alpaka::concepts::Acc TAcc>
    ALPAKA_FN_ACC ALPAKA_FN_INLINE bool runInference(TAcc const& acc,
                                                     MiniDoubletsConst mds,
                                                     const unsigned int mdIndex1,
                                                     const unsigned int mdIndex2,
                                                     const unsigned int mdIndex3,
                                                     const float radius,
                                                     const float betaIn,
                                                     const dnn::t3dnn::ExtraFeatures& extra,
                                                     float (&output)[dnn::t3dnn::kOutputFeatures]) {
      // Constants for T3 DNN
      constexpr unsigned int kInputFeatures = 30;
      constexpr unsigned int kHiddenFeatures = 32;

      // Extract hit information
      float eta1 = alpaka::math::abs(acc, mds.anchorEta()[mdIndex1]);  // inner T3 anchor hit 1 eta
      float eta2 = alpaka::math::abs(acc, mds.anchorEta()[mdIndex2]);  // inner T3 anchor hit 2 eta
      float eta3 = alpaka::math::abs(acc, mds.anchorEta()[mdIndex3]);  // inner T3 anchor hit 3 eta

      float phi1 = mds.anchorPhi()[mdIndex1];  // inner T3 anchor hit 1 phi
      float phi2 = mds.anchorPhi()[mdIndex2];  // inner T3 anchor hit 2 phi
      float phi3 = mds.anchorPhi()[mdIndex3];  // inner T3 anchor hit 3 phi

      float z1 = alpaka::math::abs(acc, mds.anchorZ()[mdIndex1]);  // inner T3 anchor hit 1 z
      float z2 = alpaka::math::abs(acc, mds.anchorZ()[mdIndex2]);  // inner T3 anchor hit 2 z
      float z3 = alpaka::math::abs(acc, mds.anchorZ()[mdIndex3]);  // inner T3 anchor hit 3 z

      float r1 = mds.anchorRt()[mdIndex1];  // inner T3 anchor hit 1 r
      float r2 = mds.anchorRt()[mdIndex2];  // inner T3 anchor hit 2 r
      float r3 = mds.anchorRt()[mdIndex3];  // inner T3 anchor hit 3 r

      // Build input feature vector matching training order
      float x[kInputFeatures] = {
          eta1 / dnn::t3dnn::kEta_norm,                   // First hit eta normalized
          alpaka::math::abs(acc, phi1) / dnn::kPhi_norm,  // First hit phi normalized
          z1 / dnn::t3dnn::kZ_max,                        // First hit z normalized
          r1 / dnn::t3dnn::kR_max,                        // First hit r normalized

          eta2 - eta1,                                                   // Difference in eta between hit 2 and 1
          cms::alpakatools::deltaPhi(acc, phi2, phi1) / dnn::kPhi_norm,  // Difference in phi between hit 2 and 1
          (z2 - z1) / dnn::t3dnn::kZ_max,  // Difference in z between hit 2 and 1 normalized
          (r2 - r1) / dnn::t3dnn::kR_max,  // Difference in r between hit 2 and 1 normalized

          eta3 - eta2,                                                   // Difference in eta between hit 3 and 2
          cms::alpakatools::deltaPhi(acc, phi3, phi2) / dnn::kPhi_norm,  // Difference in phi between hit 3 and 2
          (z3 - z2) / dnn::t3dnn::kZ_max,  // Difference in z between hit 3 and 2 normalized
          (r3 - r2) / dnn::t3dnn::kR_max,  // Difference in r between hit 3 and 2 normalized

          alpaka::math::log10(acc, radius),  // T3's circle radius
          betaIn,                            // Beta angle of inner segment

          // MD direction log-likelihood of the three MDs
          extra.mdDirW[0],
          extra.mdDirW[1],
          extra.mdDirW[2],

          alpaka::math::asinh(acc, extra.rzResidual / dnn::t3dnn::kRzResidual_norm),

          // local density (log10(1 + x))
          alpaka::math::log10(acc, 1.f + extra.nMDMod[0]),
          alpaka::math::log10(acc, 1.f + extra.nMDMod[1]),
          alpaka::math::log10(acc, 1.f + extra.nMDMod[2]),

          alpaka::math::min(acc, alpaka::math::log10(acc, 1.f + extra.dcaXY), dnn::kLogDcaMax),

          // strips per cluster of the six hits
          extra.clustSize[0] / kMaxClustSize,
          extra.clustSize[1] / kMaxClustSize,
          extra.clustSize[2] / kMaxClustSize,
          extra.clustSize[3] / kMaxClustSize,
          extra.clustSize[4] / kMaxClustSize,
          extra.clustSize[5] / kMaxClustSize,

          alpaka::math::log10(acc, extra.hitSharing),
          alpaka::math::log10(acc, 1.f + extra.inwardChi2)};

      float x_1[kHiddenFeatures];  // Layer 1 output
      float x_2[kHiddenFeatures];  // Layer 2 output

      // Layer 1: Linear + Relu
      linear_layer<kInputFeatures, kHiddenFeatures>(x, x_1, dnn::t3dnn::wgtT_layer1, dnn::t3dnn::bias_layer1);
      relu_activation<kHiddenFeatures>(x_1);

      // Layer 2: Linear + Relu
      linear_layer<kHiddenFeatures, kHiddenFeatures>(x_1, x_2, dnn::t3dnn::wgtT_layer2, dnn::t3dnn::bias_layer2);
      relu_activation<kHiddenFeatures>(x_2);

      // Layer 3: Linear + Softmax
      linear_layer<kHiddenFeatures, dnn::t3dnn::kOutputFeatures>(
          x_2, output, dnn::t3dnn::wgtT_output_layer, dnn::t3dnn::bias_output_layer);
      softmax_activation<dnn::t3dnn::kOutputFeatures>(acc, output);

      // Get pt and eta bin indices
      float t3_pt = radius * lst::k2Rinv1GeVf * 2;
      uint8_t pt_index = (t3_pt > 5);
      uint8_t bin_index = (eta1 > 2.5f) ? (dnn::kEtaBins - 1) : static_cast<unsigned int>(eta1 / dnn::kEtaSize);

      return output[1] + output[2] > dnn::t3dnn::kWp[pt_index][bin_index];
    }
  }  // namespace t3dnn

  namespace pt3dnn {

    template <typename WP, alpaka::concepts::Acc TAcc>
    ALPAKA_FN_ACC ALPAKA_FN_INLINE bool runInference(TAcc const& acc,
                                                     const float rPhiChiSquared,
                                                     const float tripletRadius,
                                                     const float pixelRadius,
                                                     const float pixRadiusError,
                                                     const float rzChiSquared,
                                                     const float pixelEta,
                                                     const float pixelPt,
                                                     const int moduleType3) {
      constexpr unsigned int kInputFeatures = 7;
      constexpr unsigned int kHiddenFeatures = 32;
      constexpr unsigned int kOutputFeatures = 1;
      float x[kInputFeatures] = {
          alpaka::math::log10(acc, rPhiChiSquared),
          alpaka::math::log10(acc, tripletRadius),
          alpaka::math::log10(acc, pixelRadius),
          alpaka::math::log10(acc, pixRadiusError),
          alpaka::math::log10(acc, rzChiSquared),
          alpaka::math::abs(acc, pixelEta) / dnn::pt3dnn::kEta_norm,
          static_cast<float>(moduleType3),
      };

      float x1[kHiddenFeatures];
      float x2[kHiddenFeatures];
      float x3[kOutputFeatures];

      linear_layer<kInputFeatures, kHiddenFeatures>(x, x1, dnn::pt3dnn::wgtT_layer1, dnn::pt3dnn::bias_layer1);
      relu_activation<kHiddenFeatures>(x1);

      linear_layer<kHiddenFeatures, kHiddenFeatures>(x1, x2, dnn::pt3dnn::wgtT_layer2, dnn::pt3dnn::bias_layer2);
      relu_activation<kHiddenFeatures>(x2);

      linear_layer<kHiddenFeatures, kOutputFeatures>(
          x2, x3, dnn::pt3dnn::wgtT_output_layer, dnn::pt3dnn::bias_output_layer);
      float output = sigmoid_activation(acc, x3[0]);

      uint8_t bin_index = (alpaka::math::abs(acc, pixelEta) > 2.5f)
                              ? (dnn::kEtaBins - 1)
                              : static_cast<unsigned int>(alpaka::math::abs(acc, pixelEta) / dnn::kEtaSize);

      if (pixelPt > 5.0f)
        return output > WP::wpHigh();

      return output > WP::wp(bin_index);
    }

  }  // namespace pt3dnn

  // The T5 and T4 DNNs have the same inputs, in this order: eta, phi, z and r of the first anchor and their change from
  // one anchor to the next, the radii, the DNN scores of both T3s, the MD directions, the density, the dcaXY and how well
  // the anchors fit one helix.
  template <int N, int kRadii>
  constexpr int kPairInputs = 4 * N + kRadii + 14;

  template <int N, int kRadii, alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void fillPairInputs(TAcc const& acc,
                                                     MiniDoubletsConst mds,
                                                     TripletsConst triplets,
                                                     const unsigned int (&mdIndices)[N],
                                                     const unsigned int innerTripletIndex,
                                                     const unsigned int outerTripletIndex,
                                                     const float (&radii)[kRadii],
                                                     const dnn::t5dnn::ExtraFeatures& extra,
                                                     const HelixChi2& chi2,
                                                     float (&x)[kPairInputs<N, kRadii>]) {
    float eta[N], phi[N], z[N], r[N];
    CMS_UNROLL_LOOP
    for (int i = 0; i < N; ++i) {
      eta[i] = alpaka::math::abs(acc, mds.anchorEta()[mdIndices[i]]);
      phi[i] = mds.anchorPhi()[mdIndices[i]];
      z[i] = alpaka::math::abs(acc, mds.anchorZ()[mdIndices[i]]);
      r[i] = mds.anchorRt()[mdIndices[i]];
    }
    x[0] = eta[0] / dnn::t5dnn::kEta_norm;
    x[1] = alpaka::math::abs(acc, phi[0]) / dnn::kPhi_norm;
    x[2] = z[0] / dnn::t5dnn::kZ_max;
    x[3] = r[0] / dnn::t5dnn::kR_max;
    CMS_UNROLL_LOOP
    for (int i = 1; i < N; ++i) {
      x[4 * i] = eta[i] - eta[i - 1];
      x[4 * i + 1] = cms::alpakatools::deltaPhi(acc, phi[i], phi[i - 1]) / dnn::kPhi_norm;
      x[4 * i + 2] = (z[i] - z[i - 1]) / dnn::t5dnn::kZ_max;
      x[4 * i + 3] = (r[i] - r[i - 1]) / dnn::t5dnn::kR_max;
    }
    float* next = x + 4 * N;
    for (const float radius : radii)
      *next++ = alpaka::math::log10(acc, radius);
    for (const unsigned int t3 : {innerTripletIndex, outerTripletIndex}) {
      *next++ = triplets.fakeScore()[t3];
      *next++ = triplets.promptScore()[t3];
      *next++ = triplets.displacedScore()[t3];
    }
    *next++ = extra.mdDirMeanW;
    *next++ = extra.mdDirMaxW;
    for (const float value : {extra.nT3OutMid, extra.nT3OutFirst, extra.nMDFirstMod})
      *next++ = alpaka::math::log10(acc, 1.f + value);
    *next++ = alpaka::math::min(acc, alpaka::math::log10(acc, 1.f + extra.dcaXY), dnn::kLogDcaMax);
    *next++ = alpaka::math::log10(acc, 1.f + chi2.circle);
    *next++ = alpaka::math::log10(acc, 1.f + chi2.rzLine);
  }

  namespace t5dnn {
    // Fills the softmax outputs (fake, prompt, displaced); returns the creation decision.
    template <alpaka::concepts::Acc TAcc>
    ALPAKA_FN_ACC ALPAKA_FN_INLINE bool runInference(TAcc const& acc,
                                                     MiniDoubletsConst mds,
                                                     TripletsConst triplets,
                                                     const unsigned int (&mdIndices)[Params_T5::kBaseLayers],
                                                     const unsigned int innerTripletIndex,
                                                     const unsigned int outerTripletIndex,
                                                     const float bridgeRadius,
                                                     const dnn::t5dnn::ExtraFeatures& extra,
                                                     const HelixChi2& chi2,
                                                     float (&output)[dnn::t5dnn::kOutputFeatures]) {
      constexpr unsigned int kInputFeatures = kPairInputs<Params_T5::kBaseLayers, 3>;
      constexpr unsigned int kHiddenFeatures = 32;

      const float innerRadius = triplets.radius()[innerTripletIndex];
      float x[kInputFeatures];
      fillPairInputs(acc,
                     mds,
                     triplets,
                     mdIndices,
                     innerTripletIndex,
                     outerTripletIndex,
                     {innerRadius, bridgeRadius, triplets.radius()[outerTripletIndex]},
                     extra,
                     chi2,
                     x);

      float x_1[kHiddenFeatures];
      float x_2[kHiddenFeatures];

      linear_layer<kInputFeatures, kHiddenFeatures>(x, x_1, dnn::t5dnn::wgtT_layer1, dnn::t5dnn::bias_layer1);
      relu_activation<kHiddenFeatures>(x_1);
      linear_layer<kHiddenFeatures, kHiddenFeatures>(x_1, x_2, dnn::t5dnn::wgtT_layer2, dnn::t5dnn::bias_layer2);
      relu_activation<kHiddenFeatures>(x_2);
      linear_layer<kHiddenFeatures, dnn::t5dnn::kOutputFeatures>(
          x_2, output, dnn::t5dnn::wgtT_output_layer, dnn::t5dnn::bias_output_layer);
      softmax_activation<dnn::t5dnn::kOutputFeatures>(acc, output);

      const float eta1 = alpaka::math::abs(acc, mds.anchorEta()[mdIndices[0]]);
      const uint8_t pt_index = (innerRadius * lst::k2Rinv1GeVf * 2 > 5.0f);
      const uint8_t bin_index = (eta1 > 2.5f) ? (dnn::kEtaBins - 1) : static_cast<unsigned int>(eta1 / dnn::kEtaSize);
      return 1.f - output[0] > dnn::t5dnn::kWp[pt_index][bin_index];
    }
  }  // namespace t5dnn

  namespace t5embdnn {
    template <alpaka::concepts::Acc TAcc>
    ALPAKA_FN_ACC ALPAKA_FN_INLINE void runEmbed(TAcc const& acc,
                                                 MiniDoubletsConst mds,
                                                 unsigned int mdIndex1,
                                                 unsigned int mdIndex2,
                                                 unsigned int mdIndex3,
                                                 unsigned int mdIndex4,
                                                 unsigned int mdIndex5,
                                                 float innerRadius,
                                                 float outerRadius,
                                                 float bridgeRadius,
                                                 float fakeScore1,
                                                 float promptScore1,
                                                 float dispScore1,
                                                 float fakeScore2,
                                                 float promptScore2,
                                                 float dispScore2,
                                                 float (&embedding)[Params_T5::kEmbed]) {
      constexpr unsigned int kInputFeatures = 30;
      constexpr unsigned int kHiddenFeatures = 32;

      float eta1 = mds.anchorEta()[mdIndex1];
      float eta2 = alpaka::math::abs(acc, mds.anchorEta()[mdIndex2]);
      float eta3 = alpaka::math::abs(acc, mds.anchorEta()[mdIndex3]);
      float eta4 = alpaka::math::abs(acc, mds.anchorEta()[mdIndex4]);
      float eta5 = alpaka::math::abs(acc, mds.anchorEta()[mdIndex5]);

      float phi1 = mds.anchorPhi()[mdIndex1];
      float phi2 = mds.anchorPhi()[mdIndex2];
      float phi3 = mds.anchorPhi()[mdIndex3];
      float phi4 = mds.anchorPhi()[mdIndex4];
      float phi5 = mds.anchorPhi()[mdIndex5];

      float z1 = alpaka::math::abs(acc, mds.anchorZ()[mdIndex1]);
      float z2 = alpaka::math::abs(acc, mds.anchorZ()[mdIndex2]);
      float z3 = alpaka::math::abs(acc, mds.anchorZ()[mdIndex3]);
      float z4 = alpaka::math::abs(acc, mds.anchorZ()[mdIndex4]);
      float z5 = alpaka::math::abs(acc, mds.anchorZ()[mdIndex5]);

      float r1 = mds.anchorRt()[mdIndex1];
      float r2 = mds.anchorRt()[mdIndex2];
      float r3 = mds.anchorRt()[mdIndex3];
      float r4 = mds.anchorRt()[mdIndex4];
      float r5 = mds.anchorRt()[mdIndex5];

      float x[kInputFeatures] = {eta1 / dnn::t5dnn::kEta_norm,
                                 alpaka::math::cos(acc, phi1),
                                 alpaka::math::sin(acc, phi1),
                                 z1 / dnn::t5dnn::kZ_max,
                                 r1 / dnn::t5dnn::kR_max,

                                 eta2 - alpaka::math::abs(acc, eta1),
                                 cms::alpakatools::deltaPhi(acc, phi2, phi1),
                                 (z2 - z1) / dnn::t5dnn::kZ_max,
                                 (r2 - r1) / dnn::t5dnn::kR_max,

                                 eta3 - eta2,
                                 cms::alpakatools::deltaPhi(acc, phi3, phi2),
                                 (z3 - z2) / dnn::t5dnn::kZ_max,
                                 (r3 - r2) / dnn::t5dnn::kR_max,

                                 eta4 - eta3,
                                 cms::alpakatools::deltaPhi(acc, phi4, phi3),
                                 (z4 - z3) / dnn::t5dnn::kZ_max,
                                 (r4 - r3) / dnn::t5dnn::kR_max,

                                 eta5 - eta4,
                                 cms::alpakatools::deltaPhi(acc, phi5, phi4),
                                 (z5 - z4) / dnn::t5dnn::kZ_max,
                                 (r5 - r4) / dnn::t5dnn::kR_max,

                                 1.0f / innerRadius,
                                 1.0f / bridgeRadius,
                                 1.0f / outerRadius,

                                 fakeScore1,
                                 promptScore1,
                                 dispScore1,
                                 (fakeScore2 - fakeScore1),
                                 (promptScore2 - promptScore1),
                                 (dispScore2 - dispScore1)};

      float h1[kHiddenFeatures];
      float h2[kHiddenFeatures];

      linear_layer<kInputFeatures, kHiddenFeatures>(x, h1, dnn::t5embdnn::wgtT_fc1, dnn::t5embdnn::bias_fc1);
      relu_activation<kHiddenFeatures>(h1);

      linear_layer<kHiddenFeatures, kHiddenFeatures>(h1, h2, dnn::t5embdnn::wgtT_fc2, dnn::t5embdnn::bias_fc2);
      relu_activation<kHiddenFeatures>(h2);

      linear_layer<kHiddenFeatures, Params_T5::kEmbed>(h2, embedding, dnn::t5embdnn::wgtT_fc3, dnn::t5embdnn::bias_fc3);
    }

  }  // namespace t5embdnn

  namespace plsembdnn {
    template <alpaka::concepts::Acc TAcc>
    ALPAKA_FN_ACC ALPAKA_FN_INLINE void runEmbed(TAcc const& acc,
                                                 const float eta,
                                                 const float etaErr,
                                                 const float phi,
                                                 const float circleCenterX,
                                                 const float circleCenterY,
                                                 const float circleRadius,
                                                 const float ptIn,
                                                 const float ptErr,
                                                 const bool isQuad,
                                                 float (&embedding)[Params_pLS::kEmbed]) {
      constexpr unsigned int kInputFeatures = 10;
      constexpr unsigned int kHiddenFeatures = 32;

      float x[kInputFeatures] = {eta / dnn::plsembdnn::kEta_norm,
                                 etaErr / dnn::plsembdnn::kEtaErr_norm,
                                 alpaka::math::cos(acc, phi),
                                 alpaka::math::sin(acc, phi),
                                 1.0f / ptIn,
                                 alpaka::math::log10(acc, ptErr),
                                 isQuad ? 1.0f : 0.0f,
                                 alpaka::math::log10(acc, alpaka::math::abs(acc, circleCenterX)),
                                 alpaka::math::log10(acc, alpaka::math::abs(acc, circleCenterY)),
                                 alpaka::math::log10(acc, circleRadius)};

      float h1[kHiddenFeatures];
      float h2[kHiddenFeatures];

      linear_layer<kInputFeatures, kHiddenFeatures>(x, h1, dnn::plsembdnn::wgtT_fc1, dnn::plsembdnn::bias_fc1);
      relu_activation<kHiddenFeatures>(h1);

      linear_layer<kHiddenFeatures, kHiddenFeatures>(h1, h2, dnn::plsembdnn::wgtT_fc2, dnn::plsembdnn::bias_fc2);
      relu_activation<kHiddenFeatures>(h2);

      linear_layer<kHiddenFeatures, Params_pLS::kEmbed>(
          h2, embedding, dnn::plsembdnn::wgtT_fc3, dnn::plsembdnn::bias_fc3);
    }

  }  // namespace plsembdnn

  namespace t4dnn {
    // Fills the softmax outputs (fake, prompt, displaced); returns the creation decision.
    template <alpaka::concepts::Acc TAcc>
    ALPAKA_FN_ACC ALPAKA_FN_INLINE bool runInference(TAcc const& acc,
                                                     MiniDoubletsConst mds,
                                                     TripletsConst triplets,
                                                     const unsigned int (&mdIndices)[Params_T4::kLayers],
                                                     const unsigned int innerTripletIndex,
                                                     const unsigned int outerTripletIndex,
                                                     const dnn::t5dnn::ExtraFeatures& extra,
                                                     const HelixChi2& chi2,
                                                     float (&output)[dnn::t4dnn::kOutputFeatures]) {
      constexpr unsigned int kInputFeatures = kPairInputs<Params_T4::kLayers, 2>;
      constexpr unsigned int kHiddenFeatures = 32;

      const float innerRadius = triplets.radius()[innerTripletIndex];
      const float outerRadius = triplets.radius()[outerTripletIndex];
      float x[kInputFeatures];
      fillPairInputs(acc,
                     mds,
                     triplets,
                     mdIndices,
                     innerTripletIndex,
                     outerTripletIndex,
                     {innerRadius, outerRadius},
                     extra,
                     chi2,
                     x);

      float x_1[kHiddenFeatures];
      float x_2[kHiddenFeatures];

      linear_layer<kInputFeatures, kHiddenFeatures>(x, x_1, dnn::t4dnn::wgtT_layer1, dnn::t4dnn::bias_layer1);
      relu_activation<kHiddenFeatures>(x_1);
      linear_layer<kHiddenFeatures, kHiddenFeatures>(x_1, x_2, dnn::t4dnn::wgtT_layer2, dnn::t4dnn::bias_layer2);
      relu_activation<kHiddenFeatures>(x_2);
      linear_layer<kHiddenFeatures, dnn::t4dnn::kOutputFeatures>(
          x_2, output, dnn::t4dnn::wgtT_output_layer, dnn::t4dnn::bias_output_layer);
      softmax_activation<dnn::t4dnn::kOutputFeatures>(acc, output);

      const float eta1 = alpaka::math::abs(acc, mds.anchorEta()[mdIndices[0]]);
      const uint8_t pt_index = ((innerRadius + outerRadius) * lst::k2Rinv1GeVf > 5.f);
      const uint8_t bin_index = (eta1 > 2.5f) ? (dnn::kEtaBins - 1) : static_cast<unsigned int>(eta1 / dnn::kEtaSize);
      return output[2] > dnn::t4dnn::kWp[pt_index][bin_index];
    }
  }  //namespace t4dnn

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst

#endif
