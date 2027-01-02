#ifndef RecoTracker_MkFitAlpaka_src_alpaka_seeds_PixSeedKernels_h
#define RecoTracker_MkFitAlpaka_src_alpaka_seeds_PixSeedKernels_h

// The pLS seed state on the device: the creator fit of the pixel-track hits (KernelPixSeedFit), then its state at the
// beam-line PCA and the perigee errors in two kernels (KernelPixSeedPca, KernelPixSeedPerigee) through a scratch.

#include <cmath>
#include <cstdint>

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "RecoTracker/MkFitAlpaka/interface/math/PcaToBeamLine.h"
#include "RecoTracker/MkFitAlpaka/interface/math/TkBfield.h"
#include "RecoTracker/MkFitAlpaka/interface/math/vdtMath.h"
#include "RecoTracker/MkFitAlpaka/interface/matriplex/MatriplexBackend.h"
#include "RecoTracker/MkFitAlpaka/interface/seeds/alpaka/LstSeedFit.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackSoA.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/RowBatches.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/seeds/LstSeedKernels.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::lstseeds {

  using ::mkfitdev::lstseeds::PixSeedBeam;
  using ::mkfitdev::lstseeds::PixSeedIn;
  using ::mkfitdev::lstseeds::PixSeedOut;

  // the creator fit of the pixel tracks in batches of kNN, each with the region of its proto track
  class KernelPixSeedFit {
  public:
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  ESView es,
                                  HitSoAConstView hits,
                                  PixSeedIn const* in,
                                  PixSeedOut* out,
                                  int32_t n,
                                  LstSeedFitConfig cfg) const {
      const auto rows = cms::alpakatools::uniform_elements(acc, n);
      for (int32_t t : rows) {
        out[t].status = ::mkfitdev::lstseeds::kPixNotFitted;
        out[t].pcaStatus = ::mkfitdev::pca::kPcaFailed;
      }
      forRowBatches<kNN, ::mkfitdev::lstseeds::kMaxPixSeedHits + 1>(
          rows,
          [in](int32_t t) { return in[t].nh < 2 ? -1 : in[t].nh; },
          [&acc, &es, &hits, in, out, &cfg](const int (&batch)[kNN], int nBatch, int nh) {
            SeedFitInput seedsIn[kNN];
            for (int i = 0; i < nBatch; ++i) {
              const PixSeedIn& pixIn = in[batch[i]];
              seedsIn[i] = {pixIn.hot, pixIn.vx, pixIn.vy, pixIn.ptMin};
            }
            SeedFitState states[kNN];
            fitSeedBatch(acc, es, hits, hits.nPixel(), seedsIn, nBatch, nh, cfg, states);
            for (int i = 0; i < nBatch; ++i) {
              PixSeedOut& seedOut = out[batch[i]];
              seedOut.status = states[i].status;  // LstHostLikeStatus takes its values from PixSeedStatus
              if (states[i].status != kHLOk)
                continue;
              seedOut.charge = states[i].charge;
              for (int k = 0; k < 6; ++k)
                seedOut.par[k] = states[i].par[k];
              for (int k = 0; k < 21; ++k)
                seedOut.err[k] = states[i].err[k];
            }
          });
    }
  };

  constexpr int kPixPcaCov = 25;  // the 5x5 curvilinear error per pixel track between the two PCA kernels

  class KernelPixSeedPca {
  public:
    ALPAKA_FN_ACC void operator()(Acc1D const& acc, PixSeedOut* out, double* cov, int32_t n, PixSeedBeam beam) const {
      namespace pca = ::mkfitdev::pca;
      for (int32_t t : cms::alpakatools::uniform_elements(acc, n)) {
        PixSeedOut& seedOut = out[t];
        if (seedOut.status != ::mkfitdev::lstseeds::kPixOk)
          continue;
        pca::TrackIn trackIn;
        pca::ccsToCurvilinear(seedOut.par, seedOut.err, seedOut.charge, trackIn);
        const pca::BeamIn bl{pca::F3{beam.x, beam.y, beam.z}, pca::F3{beam.dxdz, beam.dydz, 1.f}};
        pca::PcaOut pcaOut;
        seedOut.pcaStatus = pca::pcaFromFirstHitState(trackIn, bl, pcaOut);
        if (seedOut.pcaStatus != pca::kPcaOk)
          continue;
        seedOut.pcaX = pcaOut.x.x;
        seedOut.pcaY = pcaOut.x.y;
        seedOut.pcaZ = pcaOut.x.z;
        seedOut.pcaPx = pcaOut.p.x;
        seedOut.pcaPy = pcaOut.p.y;
        seedOut.pcaPz = pcaOut.p.z;
        double* c = cov + kPixPcaCov * t;  // the full symmetric matrix, as similarity5 wrote it
        for (int a = 0; a < 5; ++a)
          for (int b = 0; b < 5; ++b)
            c[5 * a + b] = pcaOut.C[a][b];
      }
    }
  };

  class KernelPixSeedPerigee {
  public:
    ALPAKA_FN_ACC void operator()(Acc1D const& acc, PixSeedOut* out, double const* cov, int32_t n) const {
      namespace pca = ::mkfitdev::pca;
      for (int32_t t : cms::alpakatools::uniform_elements(acc, n)) {
        PixSeedOut& seedOut = out[t];
        if (seedOut.status != ::mkfitdev::lstseeds::kPixOk || seedOut.pcaStatus != pca::kPcaOk)
          continue;
        double const* c = cov + kPixPcaCov * t;
        const pca::F3 poX{seedOut.pcaX, seedOut.pcaY, seedOut.pcaZ},
            poP{seedOut.pcaPx, seedOut.pcaPy, seedOut.pcaPz};  // the PCA state (float)
        // PerigeeConversions::jacobianCurvilinear2Perigee rows 0 (transverse curvature) and 1 (theta) on the TSCBL
        // state; the field is the GlobalTrajectoryParameters' cached field at the PCA point, in 1/GeV
        float bxT, byT, bzT;
        ::mkfitdev::field::tkBfield(poX.x, poX.y, poX.z, bxT, byT, bzT);
        constexpr float kCurvF = pca::kCurvPerTeslaGeV;
        const double Bx = kCurvF * bxT, By = kCurvF * byT, Bz = kCurvF * bzT;
        const double px = poP.x, py = poP.y, pz = poP.z;
        const double pt2 = px * px + py * py, pmag = std::sqrt(pt2 + pz * pz), pt = std::sqrt(pt2);
        const double Tx = px / pmag, Ty = py / pmag, Tz = pz / pmag;
        double Ux = -Ty, Uy = Tx;  // Z x T, unit
        {
          const double un = std::sqrt(Ux * Ux + Uy * Uy);
          Ux /= un;
          Uy /= un;
        }
        const double Vx = Ty * 0. - Tz * Uy, Vy = Tz * Ux - Tx * 0., Vz = Tx * Uy - Ty * Ux;  // T x U
        const double Ix = -px / pt, Iy = -py / pt;                                            // I = (-p_T).unit
        const double Bm = std::sqrt(Bx * Bx + By * By + Bz * Bz);
        const double Hx = Bx / Bm, Hy = By / Bm, Hz = Bz / Bm;
        const double HTx = Hy * Tz - Hz * Ty, HTy = Hz * Tx - Hx * Tz, HTz = Hx * Ty - Hy * Tx;
        const double alpha = std::sqrt(HTx * HTx + HTy * HTy + HTz * HTz);
        const double Nx = HTx / alpha, Ny = HTy / alpha, Nz = HTz / alpha;
        const double qbp = double(seedOut.charge) / pmag;
        const double alphaQ = alpha * (-Bm * qbp);
        const double lambda = 0.5 * M_PI - std::atan2(pt, pz);
        double sinl, cosl;
        ::mkfitdev::vdt::fast_sincos(lambda, sinl, cosl);
        const double secl = 1. / cosl;
        const double ITI = 1. / (Tx * Ix + Ty * Iy);
        const double NV = Nx * Vx + Ny * Vy + Nz * Vz;
        const double UI = Ux * Ix + Uy * Iy, VI = Vx * Ix + Vy * Iy;
        double J0[5] = {0., 0., 0., 0., 0.}, J1[5] = {0., -1., 0., 0., 0.};
        const double tc =
            -pca::kCurvPerTeslaGeV * seedOut.charge / pt * bzT;  // GlobalTrajectoryParameters::transverseCurvature
        if (std::fabs(tc) < 1.e-10) {
          J0[0] = secl;
          J0[1] = sinl * secl * secl * std::fabs(qbp);
        } else {
          J0[0] = -Bz * secl;
          J0[1] = -Bz * sinl * secl * secl * qbp;
          J1[3] = alphaQ * NV * UI * ITI;
          J1[4] = alphaQ * NV * VI * ITI;
          J0[3] = -J0[1] * J1[3];
          J0[4] = -J0[1] * J1[4];
        }
        double E00 = 0., E01 = 0., E11 = 0.;
        for (int a = 0; a < 5; ++a)
          for (int b = 0; b < 5; ++b) {
            E00 += J0[a] * c[5 * a + b] * J0[b];
            E01 += J0[a] * c[5 * a + b] * J1[b];
            E11 += J1[a] * c[5 * a + b] * J1[b];
          }
        // LSTInputProducer: reco::TrackBase::ptError2 / etaError on (pt, p, pz, q) of the PCA momentum
        const double ptF = double(pca::perp(poP)), pF = double(pca::mag(poP)), pzF = double(poP.z);
        const double q = double(seedOut.charge);
        const double v = ptF * ptF * pF * pF / (q * q) * E00 + 2.0 * std::sqrt(pF * pF * ptF * ptF) / q * pzF * E01 +
                         pzF * pzF * E11;
        seedOut.ptErr = std::sqrt(v);
        seedOut.etaErr = std::sqrt(E11) * pF / ptF;
      }
    }
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::lstseeds

#endif
