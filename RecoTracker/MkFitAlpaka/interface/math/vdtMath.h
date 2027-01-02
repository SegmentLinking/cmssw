#ifndef RecoTracker_MkFitAlpaka_interface_math_vdtMath_h
#define RecoTracker_MkFitAlpaka_interface_math_vdtMath_h

// Portable (host + Alpaka device) transliteration of the single-precision vdt functions the port calls (vdt/sincos.h,
// tan.h, atan2.h, log.h), whose headers do not compile for a device: same constants, operations and order.
// Namespace mkfitdev::vdt mirrors ::vdt, so MkFitCore "vdt::fast_sincosf(...)" transliterates as is.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include <alpaka/core/Common.hpp>

namespace mkfitdev {
  namespace vdt {
    namespace details {

      // Constants (vdtcore_common.h); M_PI written out.
      constexpr double kPiD = 3.14159265358979323846;
      constexpr float PIF = kPiD;
      constexpr float PIO2F = kPiD / 2.;
      constexpr float PIO4F = kPiD / 4.;
      constexpr float ONEOPIO4F = 4. / kPiD;
      constexpr float MAXNUMF = 3.4028234663852885981170418348451692544e38f;

      ALPAKA_FN_HOST_ACC inline uint32_t sp2uint32(float x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return __float_as_uint(x);
#else
        uint32_t i;
        std::memcpy(&i, &x, sizeof(float));
        return i;
#endif
      }

      ALPAKA_FN_HOST_ACC inline float uint322sp(uint32_t x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return __uint_as_float(x);
#else
        float f;
        std::memcpy(&f, &x, sizeof(float));
        return f;
#endif
      }

      ALPAKA_FN_HOST_ACC inline float spXORuint32(const float x, const uint32_t i) {
        return uint322sp(sp2uint32(x) ^ i);
      }

      ALPAKA_FN_HOST_ACC inline uint32_t getSignMask(const float x) {
        const uint32_t mask = 0x80000000;
        return sp2uint32(x) & mask;
      }

      /// Like frexp but vectorising and the exponent is a float.
      ALPAKA_FN_HOST_ACC inline float getMantExponentf(const float x, float& fe) {
        uint32_t n = sp2uint32(x);
        int32_t e = (n >> 23) - 127;
        fe = e;

        // fractional part
        const uint32_t p05f = 0x3f000000;  // //sp2uint32(0.5);
        n &= 0x807fffff;                   // ~0x7f800000;
        n |= p05f;

        return uint322sp(n);
      }

      // sincos.h (float part)
      constexpr float DP1F = 0.78515625;
      constexpr float DP2F = 2.4187564849853515625e-4;
      constexpr float DP3F = 3.77489497744594108e-8;

      // The octant of x >= 0. Zero where an int cannot hold it (NaN too), since that conversion is undefined.
      ALPAKA_FN_HOST_ACC inline int octant(float x) {
        constexpr float kLimit = 0x1p30f;
        const float octants = ONEOPIO4F * x;
        return int(octants < kLimit ? octants : 0.f);
      }

      ALPAKA_FN_HOST_ACC inline float reduce2quadrant(float x, int& quad) {
        /* make argument positive */
        x = std::fabs(x);

        quad = octant(x); /* integer part of x/PIO4 */

        quad = (quad + 1) & (~1);
        const float y = float(quad);
        // quad &=4;
        // Extended precision modular arithmetic
        return ((x - y * DP1F) - y * DP2F) - y * DP3F;
      }

      ALPAKA_FN_HOST_ACC inline void fast_sincosf_m45_45(const float x, float& s, float& c) {
        float z = x * x;

        s = (((-1.9515295891E-4f * z + 8.3321608736E-3f) * z - 1.6666654611E-1f) * z * x) + x;

        c = ((2.443315711809948E-005f * z - 1.388731625493765E-003f) * z + 4.166664568298827E-002f) * z * z - 0.5f * z +
            1.0f;
      }

      // tan.h (float part)
      constexpr float DP1Ftan = 0.78515625;
      constexpr float DP2Ftan = 2.4187564849853515625e-4;
      constexpr float DP3Ftan = 3.77489497744594108e-8;

      ALPAKA_FN_HOST_ACC inline float reduce2quadranttan(float x, int32_t& quad) {
        x = std::fabs(x);
        quad = octant(x);
        quad = (quad + 1) & (~1);
        const float y = quad;
        // Extended precision modular arithmetic
        return ((x - y * DP1Ftan) - y * DP2Ftan) - y * DP3Ftan;
      }

      // log.h (float part)
      constexpr float LOGF_UPPER_LIMIT = MAXNUMF;
      constexpr float LOGF_LOWER_LIMIT = 0;

      constexpr float PX1logf = 7.0376836292E-2f;
      constexpr float PX2logf = -1.1514610310E-1f;
      constexpr float PX3logf = 1.1676998740E-1f;
      constexpr float PX4logf = -1.2420140846E-1f;
      constexpr float PX5logf = 1.4249322787E-1f;
      constexpr float PX6logf = -1.6668057665E-1f;
      constexpr float PX7logf = 2.0000714765E-1f;
      constexpr float PX8logf = -2.4999993993E-1f;
      constexpr float PX9logf = 3.3333331174E-1f;

      ALPAKA_FN_HOST_ACC inline float get_log_poly(const float x) {
        float y = x * PX1logf;
        y += PX2logf;
        y *= x;
        y += PX3logf;
        y *= x;
        y += PX4logf;
        y *= x;
        y += PX5logf;
        y *= x;
        y += PX6logf;
        y *= x;
        y += PX7logf;
        y *= x;
        y += PX8logf;
        y *= x;
        y += PX9logf;
        return y;
      }

      constexpr float SQRTHF = 0.707106781186547524f;

    }  // namespace details

    //------------------------------------------------------------------------------
    // sincos.h
    ALPAKA_FN_HOST_ACC inline void fast_sincosf(const float xx, float& s, float& c) {
      int j;
      const float x = details::reduce2quadrant(xx, j);
      int signS = (j & 4);

      j -= 2;

      const int signC = (j & 4);
      const int poly = j & 2;

      float ls, lc;
      details::fast_sincosf_m45_45(x, ls, lc);

      //swap
      if (poly == 0) {
        const float tmp = lc;
        lc = ls;
        ls = tmp;
      }

      if (signC == 0)
        lc = -lc;
      if (signS != 0)
        ls = -ls;
      if (xx < 0)
        ls = -ls;
      c = lc;
      s = ls;
    }

    //------------------------------------------------------------------------------
    // tan.h
    ALPAKA_FN_HOST_ACC inline float fast_tanf(float x) {
      const uint32_t sign_mask = details::getSignMask(x);

      int32_t quad = 0;
      const float z = details::reduce2quadranttan(x, quad);

      const float zz = z * z;

      float res = z;

      if (zz > 1.0e-14f) {
        res =
            (((((9.38540185543E-3f * zz + 3.11992232697E-3f) * zz + 2.44301354525E-2f) * zz + 5.34112807005E-2f) * zz +
              1.33387994085E-1f) *
                 zz +
             3.33331568548E-1f) *
                zz * z +
            z;
      }

      // A no branching way to say: if j&2 res = -1/res. You can!!!
      quad &= 2;
      quad >>= 1;
      const int32_t alt = quad ^ 1;

      const float zeroIfXNonZero = (x == 0.f);
      res += zeroIfXNonZero;
      res = quad * (-1.f / res) + alt * res;  // one coeff is one and one is 0!

      // Again, return 0 if the input is 0
      return details::spXORuint32(res, sign_mask) * (1.f - zeroIfXNonZero);
    }

    //------------------------------------------------------------------------------
    // atan2.h
    ALPAKA_FN_HOST_ACC inline float fast_atan2f(float y, float x) {
      // move in first octant
      float xx = std::fabs(x);
      float yy = std::fabs(y);
      float tmp(0.0f);
      if (yy > xx) {
        tmp = yy;
        yy = xx;
        xx = tmp;
        tmp = 1.f;
      }

      // To avoid the fpe, we protect against /0.
      const float oneIfXXZero = (xx == 0.f);

      float t = yy / (xx /*+oneIfXXZero*/);
      float z = t;
      if (t > 0.4142135623730950f)  // * tan pi/8
        z = (t - 1.0f) / (t + 1.0f);

      float z2 = z * z;

      float ret =
          ((((8.05374449538e-2f * z2 - 1.38776856032E-1f) * z2 + 1.99777106478E-1f) * z2 - 3.33329491539E-1f) * z2 * z +
           z);

      // Here we put the result to 0 if xx was 0, if not nothing happens!
      ret *= (1.f - oneIfXXZero);

      // move back in place
      if (y == 0.f)
        ret = 0.f;
      if (t > 0.4142135623730950f)
        ret += details::PIO4F;
      if (tmp != 0)
        ret = details::PIO2F - ret;
      if (x < 0.f)
        ret = details::PIF - ret;
      if (y < 0.f)
        ret = -ret;

      return ret;
    }

    //------------------------------------------------------------------------------
    // log.h
    ALPAKA_FN_HOST_ACC inline float fast_logf(float x) {
      const float original_x = x;

      float fe;
      x = details::getMantExponentf(x, fe);

      x > details::SQRTHF ? fe += 1.f : x += x;
      x -= 1.0f;

      const float x2 = x * x;

      float res = details::get_log_poly(x);
      res *= x2 * x;

      res += -2.12194440e-4f * fe;
      res += -0.5f * x2;

      res = x + res;

      res += 0.693359375f * fe;

      if (original_x > details::LOGF_UPPER_LIMIT)
        res = std::numeric_limits<float>::infinity();
      if (original_x < details::LOGF_LOWER_LIMIT)
        res = -std::numeric_limits<float>::quiet_NaN();

      return res;
    }

    // sincos.h (double part): AnalyticalCurvilinearJacobianEXT calls vdt::fast_sincos(double)
    namespace dsincos {
      ALPAKA_FN_HOST_ACC inline double getSinPx(const double x) {
        double px = 1.58962301576546568060E-10;
        px *= x;
        px += -2.50507477628578072866E-8;
        px *= x;
        px += 2.75573136213857245213E-6;
        px *= x;
        px += -1.98412698295895385996E-4;
        px *= x;
        px += 8.33333333332211858878E-3;
        px *= x;
        px += -1.66666666666666307295E-1;
        return px;
      }
      ALPAKA_FN_HOST_ACC inline double getCosPx(const double x) {
        double px = -1.13585365213876817300E-11;
        px *= x;
        px += 2.08757008419747316778E-9;
        px *= x;
        px += -2.75573141792967388112E-7;
        px *= x;
        px += 2.48015872888517045348E-5;
        px *= x;
        px += -1.38888888888730564116E-3;
        px *= x;
        px += 4.16666666666665929218E-2;
        return px;
      }
      ALPAKA_FN_HOST_ACC inline double reduce2quadrant(double x, int32_t& quad) {
        constexpr double DP1 = 7.853981554508209228515625E-1;
        constexpr double DP2 = 7.94662735614792836714E-9;
        constexpr double DP3 = 3.06161699786838294307E-17;
        constexpr double ONEOPIO4 = 4. / M_PI;
        x = std::fabs(x);
        quad = int(ONEOPIO4 * x);
        quad = (quad + 1) & (~1);
        const double y = double(quad);
        return ((x - y * DP1) - y * DP2) - y * DP3;
      }
    }  // namespace dsincos
    ALPAKA_FN_HOST_ACC inline void fast_sincos(const double xx, double& s, double& c) {
      int j;
      const double x = dsincos::reduce2quadrant(xx, j);
      const double signS = (j & 4);
      j -= 2;
      const double signC = (j & 4);
      const double poly = j & 2;
      const double zz = x * x;
      s = x + x * zz * dsincos::getSinPx(zz);
      c = 1.0 - zz * .5 + zz * zz * dsincos::getCosPx(zz);
      if (poly == 0) {
        const double tmp = c;
        c = s;
        s = tmp;
      }
      if (signC == 0.)
        c = -c;
      if (signS != 0.)
        s = -s;
      if (xx < 0.)
        s = -s;
    }
  }  // namespace vdt
}  // namespace mkfitdev

#endif
