// Host侧Tiling实现 - v19 Hardware-Regime Dispatch
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/fused_prop_step_tiling.h"
#include "../op_kernel/tiling_key_fused_prop_step.h"

namespace optiling {
namespace {

constexpr double PI2 = 6.283185307179586476925286766559;

inline uint32_t FloatToU32(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(float));
  return u;
}

inline uint16_t FloatToFp16Bits(float v) {
  uint32_t x = FloatToU32(v);
  uint32_t sign = (x >> 16U) & 0x8000U;
  int32_t exp = static_cast<int32_t>((x >> 23U) & 0xFFU) - 127 + 15;
  uint32_t mant = x & 0x7FFFFFU;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant = (mant | 0x800000U) >> static_cast<uint32_t>(1 - exp);
    return static_cast<uint16_t>(sign | ((mant + 0x1000U) >> 13U));
  }
  if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7BFFU);
  }
  uint32_t h = sign | (static_cast<uint32_t>(exp) << 10U) | (mant >> 13U);
  uint32_t rem = mant & 0x1FFFU;
  if (rem > 0x1000U || (rem == 0x1000U && (h & 1U))) {
    ++h;
  }
  return static_cast<uint16_t>(h);
}

// =========================================================================
// Regime 1 Payload Builders: UB-Resident Direct Real Contraction (8 <= N,M <= 32)
// =========================================================================
inline uint32_t FillFast8Payload(uint32_t *dst, bool norm) {
  static uint32_t cacheUnnorm[136];
  static uint32_t cacheNorm[136];
  static const bool inited = []() {
    constexpr float unit = 0.7071067811865475f;
    constexpr float w[8] = {unit, 1.f, unit, 0.f, -unit, -1.f, -unit, 0.f};
    constexpr float invSqrt8 = 0.3535533905932738f;
    for (uint32_t u = 0U; u < 8U; ++u) {
      const uint32_t mu = (8U - u) & 7U;
      cacheUnnorm[128U + u] = mu * 32U;
      cacheNorm[128U + u]   = mu * 32U;
      for (uint32_t v = 0U; v < 8U; ++v) {
        const uint32_t mv = (8U - v) & 7U;
        const float wu = w[(u * v) & 7U];
        cacheUnnorm[u * 8U + v] = FloatToU32(wu);
        cacheNorm[u * 8U + v]   = FloatToU32(wu * invSqrt8);
        const uint32_t mir = (mu * 8U + mv) * 4U;
        cacheUnnorm[64U + u * 8U + v] = mir;
        cacheNorm[64U + u * 8U + v]   = mir;
      }
    }
    return true;
  }();
  (void)inited;
  std::memcpy(dst, norm ? cacheNorm : cacheUnnorm, sizeof(cacheUnnorm));
  return sizeof(cacheUnnorm) / sizeof(cacheUnnorm[0]);
}

inline uint32_t FillTinyHartleyPayload(uint32_t *dst, uint32_t N, uint32_t M, bool norm) {
  if (N == 8U && M == 8U) {
    static uint32_t cacheNorm[640];
    static uint32_t cacheUnnorm[640];
    static const bool inited = []() {
      const double invSqrt2 = 1.0 / std::sqrt(2.0);
      for (uint32_t u = 0; u < 8U; ++u) {
        const uint32_t mu = (8U - u) & 7U;
        for (uint32_t v = 0; v < 8U; ++v) {
          const uint32_t mv = (8U - v) & 7U;
          double ang = PI2 * static_cast<double>((u * v) & 7U) / 8.0;
          double cas = std::cos(ang) + std::sin(ang);
          uint32_t wn = FloatToU32(static_cast<float>(0.25 * cas));
          uint32_t wu = FloatToU32(static_cast<float>(invSqrt2 * cas));
          for (uint32_t r = 0U; r < 8U; ++r) {
            cacheNorm[u * 64U + r * 8U + v]   = wn;
            cacheUnnorm[u * 64U + r * 8U + v] = wu;
          }
          const uint32_t mirOff = (mu * 8U + mv) * 4U;
          const uint32_t revOff = (u * 8U + mv) * 4U;
          cacheNorm[512U + u * 8U + v]   = mirOff;
          cacheUnnorm[512U + u * 8U + v] = mirOff;
          cacheNorm[576U + u * 8U + v]   = revOff;
          cacheUnnorm[576U + u * 8U + v] = revOff;
        }
      }
      return true;
    }();
    (void)inited;
    std::memcpy(dst, norm ? cacheNorm : cacheUnnorm, sizeof(cacheNorm));
    return 640U;
  }

  uint32_t *cache = dst;

  const uint32_t mSq = M * M;
  const uint32_t nSq = (N == M) ? 0U : (N * N);
  const uint32_t plane = N * M;
  const uint32_t wTotal = mSq + nSq;
  const double scM = (N == M)
    ? (norm ? (1.0 / std::sqrt(2.0 * static_cast<double>(M))) : (1.0 / std::sqrt(2.0)))
    : (1.0 / std::sqrt(static_cast<double>(M)));

  for (uint32_t k = 0U; k < M; ++k) {
    for (uint32_t c = 0U; c < M; ++c) {
      double ang = PI2 * static_cast<double>((k * c) & (M - 1U)) / static_cast<double>(M);
      cache[k * M + c] = FloatToU32(static_cast<float>((std::cos(ang) + std::sin(ang)) * scM));
    }
  }
  if (N != M) {
    const double scN = norm ? (0.5 / std::sqrt(static_cast<double>(N)))
                : (0.5 * std::sqrt(static_cast<double>(M)));
    for (uint32_t u = 0U; u < N; ++u) {
      for (uint32_t r = 0U; r < N; ++r) {
        double ang = PI2 * static_cast<double>((u * r) & (N - 1U)) / static_cast<double>(N);
        cache[mSq + u * N + r] = FloatToU32(static_cast<float>((std::cos(ang) + std::sin(ang)) * scN));
      }
    }
  }
  for (uint32_t u = 0U; u < N; ++u) {
    const uint32_t mu = (N - u) & (N - 1U);
    for (uint32_t v = 0U; v < M; ++v) {
      const uint32_t mv = (M - v) & (M - 1U);
      cache[wTotal + u * M + v]         = (mu * M + mv) * 4U;
      cache[wTotal + plane + u * M + v] = (u * M + mv) * 4U;
    }
  }
  return wTotal + 2U * plane;
}

inline double Fp16BitsToDouble(uint16_t h) {
  const uint32_t sign = (h >> 15U) & 1U;
  const uint32_t exp  = (h >> 10U) & 0x1FU;
  const uint32_t mant = h & 0x3FFU;
  double val = 0.0;
  if (exp == 0U) {
    if (mant != 0U) {
      val = std::ldexp(static_cast<double>(mant), -24);
    }
  } else {
    val = std::ldexp(static_cast<double>(1024U + mant), static_cast<int>(exp) - 25);
  }
  return sign ? -val : val;
}

// A column frequency 2k+q and a column tap 2j+s select one of four
// 8x8 Hartley matrices. Swapping q and s transposes the matrix.
inline uint32_t FillFloat16x32Payload(uint32_t *dst, bool norm) {
  struct Payload {
    float axis[2][8][64];
    uint32_t high[256], direct[288], mirror[288], rows[32];
  };
  static_assert(sizeof(Payload) == 7552);
  auto makeTable = [](bool normalized) {
    Payload t{};
    // Center columns on 7.5 so each reflected pair contributes through
    // its sum to cosine and its difference to sine. Row weights include
    // half of the Hartley normalization on each pass for the unscaled
    // four-term transfer coefficients.
    const double rowDiv = normalized ? 8.0 : 2.0;
    for (unsigned s = 0; s < 2; ++s) {
      for (unsigned p = 0; p < 2; ++p) {
        for (unsigned k = 0; k < 8; ++k) {
          unsigned v = 2 * k + p;
          if (s == 1 && v == 0) {
            v = 16;
          }
          const double colNorm = std::sqrt(
            normalized ? (v == 0 || v == 16 ? 32.0 : 16.0)
                   : (v == 0 || v == 16 ? 1.0 : 0.5));
          for (unsigned j = 0; j < 8; ++j) {
            const double c = PI2 * v * (j - 7.5) / 32;
            const double r = (s ? -1.0 : 1.0) * PI2 * (2 * k + p) * j / 16;
            const unsigned m = 2 * s + p;
            t.axis[0][m][8 * k + j] = t.axis[1][m][8 * j + k] =
              static_cast<float>((s ? std::sin(c) : std::cos(c)) / colNorm);
            t.axis[0][4 + m][8 * k + j] = t.axis[1][4 + m][8 * j + k] =
              static_cast<float>((std::cos(r) + std::sin(r)) / rowDiv);
          }
        }
      }
    }
    // Store the 256 frequencies with column index below 16, followed by
    // the 16 Nyquist entries. The two padded maps fill nine 64-lane repeats together.
    for (unsigned n = 0; n < 256; ++n) {
      const unsigned q = n / 128, p = n / 64 % 2, i = n / 8 % 8, j = n % 8;
      const unsigned u = 2 * i + p, v = 2 * j + q;
      t.high[n] = 4 * (16 * (n / 8) + 15 - j);
      t.direct[n] = 4 * (32 * u + v);
      t.mirror[n] = 4 * (32 * ((16 - u) % 16) + (32 - v) % 32);
      if (j == 0) {
        t.rows[n / 8] = 4 * (128 * q + 64 * p + 8 * ((16 - u) % 16 / 2));
      }
      if (j == 0 && q == 0) {
        t.direct[256 + 8 * p + i] = 4 * (32 * u + 16);
        t.mirror[256 + 8 * p + i] = 4 * (32 * ((16 - u) % 16) + 16);
      }
    }
    return t;
  };
  static const Payload tableNorm = makeTable(true);
  static const Payload tableUnnorm = makeTable(false);
  std::memcpy(dst, norm ? &tableNorm : &tableUnnorm, sizeof(Payload));
  return sizeof(Payload) / sizeof(uint32_t);
}

inline uint32_t FillFast8C64Payload(uint32_t *dst, bool norm) {
  struct Payload {
    float w[64];
    uint32_t idxDeint[128], idxMir128[128], idxRevCol128[128], idxRevRow16[16], idxInterleave[128];
  };
  static_assert(sizeof(Payload) == 592 * sizeof(uint32_t));
  auto makeTable = [](bool normalized) {
    Payload t{};
    const double sc = normalized ? 0.25 : (1.0 / std::sqrt(2.0));
    for (uint32_t u = 0U; u < 8U; ++u) {
      const uint32_t mu = (8U - u) & 7U;
      t.idxRevRow16[u]      = mu * 32U;
      t.idxRevRow16[8U + u] = mu * 32U + 256U;
      for (uint32_t v = 0U; v < 8U; ++v) {
        const uint32_t mv = (8U - v) & 7U;
        const double ang = PI2 * static_cast<double>((u * v) & 7U) / 8.0;
        const uint32_t idx = u * 8U + v;
        t.w[idx]                    = static_cast<float>((std::cos(ang) + std::sin(ang)) * sc);
        t.idxMir128[idx]            = (mu * 8U + mv) * 4U;
        t.idxMir128[64U + idx]      = (mu * 8U + mv) * 4U + 256U;
        t.idxRevCol128[idx]         = (u * 8U + mv) * 4U;
        t.idxRevCol128[64U + idx]   = (u * 8U + mv) * 4U + 256U;
      }
    }
    for (uint32_t k = 0U; k < 64U; ++k) {
      t.idxDeint[k]                = 8U * k;
      t.idxDeint[64U + k]          = 8U * k + 4U;
      t.idxInterleave[2U * k]      = 4U * k;
      t.idxInterleave[2U * k + 1U] = 4U * (64U + k);
    }
    return t;
  };
  static const Payload tableNorm = makeTable(true);
  static const Payload tableUnnorm = makeTable(false);
  std::memcpy(dst, norm ? &tableNorm : &tableUnnorm, sizeof(Payload));
  return sizeof(Payload) / sizeof(uint32_t);
}

inline uint32_t FillComplex16x32Payload(uint32_t *dst, bool norm, bool broadcastH) {
  struct Payload {
    uint32_t hdr[8];
    float axis0[8][64];
    uint32_t idxLowRe[256], idxHighRe[256], highPlanar[256];
    uint32_t hMap1[256], hMap2[256], idxInterleave[256];
    uint32_t trans8x8[64], rows64[64];
  };
  static_assert(sizeof(Payload) == (8 + 2176) * sizeof(uint32_t));
  auto makeTable = [](bool normalized) {
    Payload t{};
    const double colDiv = normalized ? std::sqrt(32.0) : 2.0;
    const double rowDiv = normalized ? 8.0 : 1.0;
    for (uint32_t s = 0U; s < 2U; ++s) {
      for (uint32_t p = 0U; p < 2U; ++p) {
        for (uint32_t k = 0U; k < 8U; ++k) {
          uint32_t v = 2U * k + p;
          if (s == 1U && v == 0U) {
            v = 16U;
          }
          for (uint32_t j = 0U; j < 8U; ++j) {
            const double c = PI2 * static_cast<double>(v) * (static_cast<double>(j) - 7.5) / 32.0;
            const double r = (s ? -1.0 : 1.0) * PI2 * static_cast<double>(2U * k + p) * static_cast<double>(j) / 16.0;
            const uint32_t m = 2U * s + p;
            t.axis0[m][8U * k + j] =
              static_cast<float>((s ? std::sin(c) : std::cos(c)) / colDiv);
            t.axis0[4U + m][8U * k + j] =
              static_cast<float>((std::cos(r) + std::sin(r)) / rowDiv);
          }
        }
      }
    }
    for (uint32_t n = 0U; n < 256U; ++n) {
      const uint32_t b = n / 8U;
      const uint32_t j = n % 8U;
      const uint32_t q = n / 128U;
      const uint32_t p = (n / 64U) % 2U;
      const uint32_t i = (n / 8U) % 8U;
      const uint32_t u = 2U * i + p;
      const uint32_t v = 2U * j + q;
      t.idxLowRe[n]   = 4U * (32U * b + 2U * j);
      t.idxHighRe[n]  = 4U * (32U * b + 2U * (15U - j));
      t.highPlanar[n] = 4U * (16U * b + (15U - j));
      t.hMap1[n]      = 8U * (32U * u + v);
      t.hMap2[n]      = (j == 0U && q == 0U)
                          ? 8U * (32U * u + 16U)
                          : 8U * (32U * ((16U - u) % 16U) + (32U - v) % 32U);
      if (j == 0U) {
        const uint32_t rOff = 4U * (128U * q + 64U * p + 8U * (((16U - u) % 16U) / 2U));
        t.rows64[b]       = rOff;
        t.rows64[32U + b] = rOff + 1024U;
      }
    }
    for (uint32_t k = 0U; k < 128U; ++k) {
      t.idxInterleave[2U * k]      = 4U * k;
      t.idxInterleave[2U * k + 1U] = 4U * (512U + k);
    }
    for (uint32_t r = 0U; r < 8U; ++r) {
      for (uint32_t c = 0U; c < 8U; ++c) {
        t.trans8x8[8U * r + c] = 4U * (8U * c + r);
      }
    }
    return t;
  };
  static const Payload tableNorm = makeTable(true);
  static const Payload tableUnnorm = makeTable(false);
  std::memcpy(dst, norm ? &tableNorm : &tableUnnorm, sizeof(Payload));
  dst[0] = broadcastH ? 0U : 1024U;
  return sizeof(Payload) / sizeof(uint32_t);
}

// =========================================================================
// Regime 2 Payload Builder: L1 Single-Plane Resident Cube 2D Real Hartley
//   (N, M) in {32, 64, 128}^2, N * M >= 2048
// =========================================================================
// Store V, the stacked cosine/sine right operand, and V^T in L0 traversal order.
inline uint32_t FillSquareFourierPayload(uint32_t *dst, bool dualGroup) {
  constexpr uint32_t side = 128;
  constexpr uint32_t plane = side * side;
  auto store = [dst](const void *table, size_t bytes) -> uint32_t {
    std::memcpy(dst, table, bytes);
    return static_cast<uint32_t>(bytes / sizeof(uint32_t));
  };
  if (dualGroup) {
    constexpr uint32_t tileRow = 16 * side;
    struct Table {
      // V tiles come first, in (frequency block, space block, space, frequency) order.
      // Its cosine and sine rows are also the low-frequency rows of the inner operand.
      uint16_t vertical[plane];
      uint16_t highCos[plane / 2];
      uint16_t highSin[plane / 2];
      uint16_t lowSin[tileRow];
      uint32_t mirror[side];
    };
    static_assert(sizeof(Table) <= sizeof(FusedPropStepTilingData::payload));
    static const Table table = [] {
      Table data{};
      uint16_t cosine[side], sine[side];
      const double scale = 1.0 / std::sqrt(static_cast<double>(side));
      for (uint32_t phase = 0; phase < side; ++phase) {
        const double angle = PI2 * phase / side;
        cosine[phase] = FloatToFp16Bits(static_cast<float>(scale * std::cos(angle)));
        sine[phase] = FloatToFp16Bits(static_cast<float>(scale * std::sin(angle)));
      }
      for (uint32_t r = 0; r < side / 2; ++r) {
        for (uint32_t x = 0; x < side; ++x) {
          const uint32_t i = ((r / 16 * 8 + x / 16) * 16 + x % 16) * 16 + r % 16;
          const uint32_t phase = (r * x) % side;
          const uint32_t high = ((r + 64) * x) % side;
          data.vertical[i] = cosine[phase];
          data.vertical[plane / 2 + i] = r == 0 ? cosine[high] : sine[phase];
          data.highCos[i] = cosine[high];
          data.highSin[i] = sine[high];
          if (r < 16) data.lowSin[i] = sine[phase];
        }
      }
      for (uint32_t v = 0; v < side; ++v) data.mirror[v] = 2 * ((side - v) % side);
      return data;
    }();
    return store(&table, sizeof(table));
  }
  struct Table {
    uint16_t basis[plane];
    uint16_t columns[3 * side];
    int32_t rowOffsets[128];
  };
  static_assert(sizeof(Table) <= sizeof(FusedPropStepTilingData::payload));
  static const Table table = [] {
    Table data{};
    uint16_t cas[side];
    constexpr double scale = 1.0 / 16.0;
    for (uint32_t i = 0; i < side; ++i) {
      const double angle = PI2 * i / side;
      cas[i] = FloatToFp16Bits(static_cast<float>((std::cos(angle) + std::sin(angle)) * scale));
    }
    // Adjacent 16-row tiles contain conjugate frequencies, with the two real endpoints paired.
    for (uint32_t r = 0; r < side; ++r) {
      const uint32_t u = (r / 32) * 16 + r % 16;
      const uint32_t k = (r & 16) ? (u == 0 ? 64 : side - u) : u;
      data.columns[r] = FloatToFp16Bits(static_cast<float>(2 * k));
      data.columns[side + r] = FloatToFp16Bits(static_cast<float>(2 * ((side - k) % side)));
      data.columns[2 * side + r] = FloatToFp16Bits(static_cast<float>(2 * ((side - r) % side)));
      data.rowOffsets[r] = static_cast<int32_t>(2 * side * (r < 64 ? r / 8 : 7 - (r - 64) / 8));
      for (uint32_t x = 0; x < side; ++x) {
        const uint32_t i = ((r / 16 * 8 + x / 16) * 16 + r % 16) * 16 + x % 16;
        data.basis[i] = cas[k * x % side];
      }
    }
    return data;
  }();
  return store(&table, sizeof(table));
}

inline uint32_t FillC64InterleavePayload(uint32_t *dst) {
  static const struct Table {
    uint16_t w[4U * 128U * 128U];
  } table = [] {
    Table t{};
    uint16_t cas[128U];
    const double sc = 1.0 / std::sqrt(128.0);
    for (uint32_t i = 0U; i < 128U; ++i) {
      const double ang = PI2 * static_cast<double>(i) / 128.0;
      cas[i] = FloatToFp16Bits(static_cast<float>((std::cos(ang) + std::sin(ang)) * sc));
    }
    for (uint32_t r = 0U; r < 128U; ++r) {
      const uint32_t m0 = r >> 1U;
      const uint32_t odd = r & 1U;
      for (uint32_t x = 0U; x < 128U; ++x) {
        const uint32_t cf = (x < 64U) ? x : ((x == 64U) ? 64U : (192U - x));
        const uint32_t zz = ((r / 16U) * 8U + (x / 16U)) * 256U + (r % 16U) * 16U + (x % 16U);
        t.w[(odd ? 1U : 0U) * 16384U + zz] = cas[(cf * m0) & 127U];
        t.w[(odd ? 3U : 2U) * 16384U + zz] = cas[(cf * (64U + m0)) & 127U];
      }
    }
    return t;
  }();
  std::memcpy(dst, table.w, sizeof(table.w));
  return sizeof(table.w) / sizeof(uint32_t);
}

inline uint32_t FillCubeHartleyPayload(uint32_t *dst, uint32_t N, uint32_t M, bool dualGroup) {
  if (N == 128U && M == 128U) {
    return FillSquareFourierPayload(dst, dualGroup);
  }
  uint32_t *cache = dst;
  uint16_t *hp = reinterpret_cast<uint16_t *>(cache);
  const double scN = 1.0 / std::sqrt(static_cast<double>(N));
  for (uint32_t r = 0U; r < N; ++r) {
    for (uint32_t c = 0U; c < N; ++c) {
      double ang = PI2 * static_cast<double>((r * c) & (N - 1U)) / static_cast<double>(N);
      hp[r * N + c] = FloatToFp16Bits(static_cast<float>((std::cos(ang) + std::sin(ang)) * scN));
    }
  }
  uint32_t wHalfs = N * N;
  if (M != N) {
    const double scM = 1.0 / std::sqrt(static_cast<double>(M));
    for (uint32_t r = 0U; r < M; ++r) {
      for (uint32_t c = 0U; c < M; ++c) {
        double ang = PI2 * static_cast<double>((r * c) & (M - 1U)) / static_cast<double>(M);
        hp[wHalfs + r * M + c] = FloatToFp16Bits(static_cast<float>((std::cos(ang) + std::sin(ang)) * scM));
      }
    }
    wHalfs += M * M;
  }
  const uint32_t wWords = wHalfs / 2U;
  for (uint32_t c = 0U; c < M; ++c) {
    cache[wWords + c] = ((M - c) & (M - 1U)) * 2U;
  }
  return wWords + M;
}

// =========================================================================
// Regime 3 Payload Builders: L2-Resident 3-Sweep 2D Vector-Radix & Factored Cube
// =========================================================================
inline uint16_t StepFp16Neighbor(uint16_t bits, int dir) {
  if ((bits & 0x7FFFU) == 0U) {
    return dir > 0 ? 0x0001U : 0x8001U;
  }
  const bool neg = (bits & 0x8000U) != 0U;
  const uint16_t step = static_cast<uint16_t>((neg ? -dir : dir) > 0 ? (bits + 1U) : (bits - 1U));
  return (step & 0x7FFFU) == 0U ? 0x0000U : step;
}

// Single-pass O(K) rank-1 1-ULP Stiefel polish so W_fp16^H W_fp16 == I to ~0.1 ULP (zero NPU overhead).
inline void PolishUnitaryHalfMatrix(uint16_t *reBits, uint16_t *imBits,
                  const double *reExact, const double *imExact, uint32_t K, uint32_t sweeps = 1U) {
  double cr[32][32], ci[32][32], gr[32][32], gi[32][32];
  for (uint32_t r = 0U; r < K; ++r) {
    for (uint32_t c = 0U; c < K; ++c) {
      cr[r][c] = Fp16BitsToDouble(reBits[r * K + c]);
      ci[r][c] = Fp16BitsToDouble(imBits[r * K + c]);
    }
  }
  for (uint32_t a = 0U; a < K; ++a) {
    for (uint32_t b = 0U; b < K; ++b) {
      double sr = (a == b) ? -1.0 : 0.0, si = 0.0;
      for (uint32_t r = 0U; r < K; ++r) {
        sr += cr[r][a] * cr[r][b] + ci[r][a] * ci[r][b];
        si += cr[r][a] * ci[r][b] - ci[r][a] * cr[r][b];
      }
      gr[a][b] = sr;
      gi[a][b] = si;
    }
  }
  for (uint32_t sw = 0U; sw < sweeps; ++sw) {
    for (uint32_t r = 0U; r < K; ++r) {
      for (uint32_t c = 0U; c < K; ++c) {
        for (uint32_t part = 0U; part < 2U; ++part) {
          uint16_t &slot = (part == 0U) ? reBits[r * K + c] : imBits[r * K + c];
          const uint16_t origBits = slot;
          const double curR = cr[r][c], curI = ci[r][c];
          const double exR = reExact[r * K + c], exI = imExact[r * K + c];
          const double gcc = gr[c][c];
          double baseOff = 0.0;
          for (uint32_t b = 0U; b < K; ++b) {
            if (b != c) baseOff += gr[c][b] * gr[c][b] + gi[c][b] * gi[c][b];
          }
          const double baseFid = (curR - exR) * (curR - exR) + (curI - exI) * (curI - exI);
          double bestDeltaLoss = 0.0;
          uint16_t bestBits = origBits;
          double bestDR = 0.0, bestDI = 0.0;
          for (int dir = -1; dir <= 1; dir += 2) {
            const uint16_t candBits = StepFp16Neighbor(origBits, dir);
            const double candVal = Fp16BitsToDouble(candBits);
            const double newR = (part == 0U) ? candVal : curR;
            const double newI = (part == 0U) ? curI : candVal;
            const double dR = newR - curR, dI = newI - curI;
            double newOff = 0.0;
            for (uint32_t b = 0U; b < K; ++b) {
              if (b != c) {
                const double ngr = gr[c][b] + dR * cr[r][b] + dI * ci[r][b];
                const double ngi = gi[c][b] + dR * ci[r][b] - dI * cr[r][b];
                newOff += ngr * ngr + ngi * ngi;
              }
            }
            const double newGcc = gcc + 2.0 * (curR * dR + curI * dI) + dR * dR + dI * dI;
            const double newFid = (newR - exR) * (newR - exR) + (newI - exI) * (newI - exI);
            const double dLoss = 2.0 * (newOff - baseOff) + (newGcc * newGcc - gcc * gcc) + 0.25 * (newFid - baseFid);
            if (dLoss < bestDeltaLoss - 1e-18) {
              bestDeltaLoss = dLoss;
              bestBits = candBits;
              bestDR = dR;
              bestDI = dI;
            }
          }
          if (bestBits != origBits) {
            slot = bestBits;
            const double newGcc = gcc + 2.0 * (curR * bestDR + curI * bestDI) + bestDR * bestDR + bestDI * bestDI;
            cr[r][c] = curR + bestDR;
            ci[r][c] = curI + bestDI;
            for (uint32_t b = 0U; b < K; ++b) {
              if (b != c) {
                const double uR = bestDR * cr[r][b] + bestDI * ci[r][b];
                const double uI = bestDR * ci[r][b] - bestDI * cr[r][b];
                gr[c][b] += uR;
                gi[c][b] += uI;
                gr[b][c] = gr[c][b];
                gi[b][c] = -gi[c][b];
              }
            }
            gr[c][c] = newGcc;
            gi[c][c] = 0.0;
          }
        }
      }
    }
  }
}

inline void FillDftHalfTriplet(uint16_t *dst, uint32_t K, double customScale = 0.0) {
  const double invSqrt = (customScale > 0.0) ? customScale : (1.0 / std::sqrt(static_cast<double>(K)));
  const uint32_t KK = K * K;
  uint16_t reB[1024], imB[1024];
  double reEx[1024], imEx[1024];
  for (uint32_t r = 0; r < K; ++r) {
    for (uint32_t c = 0; c < K; ++c) {
      double ang = -PI2 * static_cast<double>(r * c) / static_cast<double>(K);
      reEx[r * K + c] = std::cos(ang) * invSqrt;
      imEx[r * K + c] = std::sin(ang) * invSqrt;
      reB[r * K + c]  = FloatToFp16Bits(static_cast<float>(reEx[r * K + c]));
      imB[r * K + c]  = FloatToFp16Bits(static_cast<float>(imEx[r * K + c]));
    }
  }
  if (customScale == 0.0 && K <= 32U) {
    PolishUnitaryHalfMatrix(reB, imB, reEx, imEx, K, 2U);
  }
  for (uint32_t i = 0; i < KK; ++i) {
    dst[i]           = reB[i];
    dst[KK + i]      = imB[i];
    dst[2U * KK + i] = (imB[i] & 0x7FFFU) == 0U ? 0U : static_cast<uint16_t>(imB[i] ^ 0x8000U);
  }
}

inline uint32_t BuildCubeVecRadixPayload(uint16_t *cache, uint32_t R, uint32_t S1, uint32_t S2, bool bhOne, bool realCenter) {
  uint32_t lastU16 = 0U;

  const uint32_t N = R * S1;
  const uint32_t M = R * S2;
  const bool hasW16 = (R == 16U || S1 == 16U || S2 == 16U);
  const bool hasW32 = (R == 32U || S1 == 32U || S2 == 32U);
  uint32_t cur = 0U;
  if (hasW16) {
    FillDftHalfTriplet(cache + cur, 16U);
    cur += 768U;
  }
  if (hasW32) {
    FillDftHalfTriplet(cache + cur, 32U);
    cur += 3072U;
  }

  // T_M[R, S2] (2 * M u16):
  for (uint32_t r = 0U; r < R; ++r) {
    for (uint32_t b = 0U; b < S2; ++b) {
      double ang = -PI2 * static_cast<double>(r * b) / static_cast<double>(M);
      cache[cur + r * S2 + b]      = FloatToFp16Bits(static_cast<float>(std::cos(ang)));
      cache[cur + M + r * S2 + b]  = FloatToFp16Bits(static_cast<float>(std::sin(ang)));
    }
  }
  cur += 2U * M;

  // T_N[R, S1] (2 * N u16, omitted when N == M since T_N aliases T_M!):
  if (N != M) {
    for (uint32_t p = 0U; p < R; ++p) {
      for (uint32_t a = 0U; a < S1; ++a) {
        double ang = -PI2 * static_cast<double>(p * a) / static_cast<double>(N);
        cache[cur + p * S1 + a]     = FloatToFp16Bits(static_cast<float>(std::cos(ang)));
        cache[cur + N + p * S1 + a] = FloatToFp16Bits(static_cast<float>(std::sin(ang)));
      }
    }
    cur += 2U * N;
  }

  // Conflict-free h neg bases: negNoWrap[Q_FULL * S1] + negWrap0[Q_FULL * S1]
  const uint32_t qFull = (R == 32U && S1 == 32U && S2 == 32U) ? 16U : R;
  const uint32_t negOne = qFull * S1;
  const uint32_t negW   = (M / 2U) + 16U;
  const int32_t rowBytes = static_cast<int32_t>(S1 * 2U);
  int32_t *vr = reinterpret_cast<int32_t *>(cache + cur);
  for (uint32_t q = 0U; q < qFull; ++q) {
    for (uint32_t k = 0U; k < S1; ++k) {
      const uint32_t idx = q * S1 + k;
      vr[0U     + idx] = (-static_cast<int32_t>(q)) * rowBytes + static_cast<int32_t>(k * 2U);
      vr[negOne + idx] = ((q == 0U) ? 0 : (static_cast<int32_t>(negW - q) * rowBytes)) + static_cast<int32_t>(k * 2U);
    }
  }
  uint32_t idxI32 = 2U * negOne;

  if (!bhOne) {
    const uint32_t mirOne = R * S1;
    int32_t *mir = vr + idxI32;
    for (uint32_t q = 0U; q < R; ++q) {
      for (uint32_t k = 0U; k < S1; ++k) {
        const uint32_t idx = q * S1 + k;
        const uint32_t km0 = (S1 - k) & (S1 - 1U);
        const uint32_t kmP = (S1 - 1U) - k;
        if (q == 0U) {
          mir[0U * mirOne + idx] = static_cast<int32_t>((N + km0) * 2U);
          mir[1U * mirOne + idx] = static_cast<int32_t>(km0 * 2U);
          mir[2U * mirOne + idx] = static_cast<int32_t>((N + kmP) * 2U);
          mir[3U * mirOne + idx] = static_cast<int32_t>(kmP * 2U);
        } else {
          const uint32_t qm = (R - q) * S1;
          mir[0U * mirOne + idx] = static_cast<int32_t>((qm + km0) * 2U);
          mir[1U * mirOne + idx] = static_cast<int32_t>(((S2 - 1U) * N + qm + km0) * 2U);
          mir[2U * mirOne + idx] = static_cast<int32_t>((qm + kmP) * 2U);
          mir[3U * mirOne + idx] = static_cast<int32_t>(((S2 - 1U) * N + qm + kmP) * 2U);
        }
      }
    }
    idxI32 += 4U * mirOne;
  }

  const bool packedCenter = S1 == 32U && S2 == 32U && (bhOne || realCenter);
  // The 1024-square packed weights exactly fill the payload. W_0 is the
  // outer DFT and its transpose is the inverse. The AIV constructs its indices.
  lastU16 = packedCenter && R == 32U ? 0U : cur + 2U * idxI32;
  const auto blockOffset = [](uint32_t row, uint32_t col, uint32_t width) {
    return (row / 16U * (width / 16U) + col / 16U) * 256U + row % 16U * 16U + col % 16U;
  };
  uint16_t phaseRe[1024], phaseIm[1024];
  double exactRe[1024], exactIm[1024];
  const double scale = 1.0 / std::sqrt(static_cast<double>(S1));
  for (uint32_t j = 0; j < N; ++j) {
    const double angle = -PI2 * static_cast<double>(j) / N;
    exactRe[j] = scale * std::cos(angle);
    exactIm[j] = scale * std::sin(angle);
    phaseRe[j] = FloatToFp16Bits(static_cast<float>(exactRe[j]));
    phaseIm[j] = FloatToFp16Bits(static_cast<float>(exactIm[j]));
  }
  for (uint32_t p = 0; p < R; ++p) {
    uint16_t *w = cache + lastU16;
    const uint32_t elems = S1 * S1;
    uint16_t wRe[1024], wIm[1024];
    double wExRe[1024], wExIm[1024];
    for (uint32_t k = 0; k < S1; ++k) {
      for (uint32_t a = 0; a < S1; ++a) {
        const uint32_t j = ((p + R * k) * a) & (N - 1U);
        wRe[k * S1 + a] = phaseRe[j];
        wIm[k * S1 + a] = phaseIm[j];
        wExRe[k * S1 + a] = exactRe[j];
        wExIm[k * S1 + a] = exactIm[j];
      }
    }
    PolishUnitaryHalfMatrix(wRe, wIm, wExRe, wExIm, S1, S1 == 16U ? 2U : 1U);
    if (packedCenter) {
      for (uint32_t k = 0; k < S1; ++k) {
        for (uint32_t a = 0; a < S1; ++a) {
          const uint16_t rBits = wRe[k * S1 + a];
          const uint16_t iBits = wIm[k * S1 + a];
          const uint32_t i = blockOffset(k, a, 2U * S1);
          w[i] = rBits;
          w[i + 512U] = iBits ^ 0x8000U;
          w[i + 2048U] = iBits;
          w[i + 2560U] = rBits;
        }
      }
    } else {
      for (uint32_t k = 0; k < S1; ++k) {
        for (uint32_t a = 0; a < S1; ++a) {
          const uint16_t rBits = wRe[k * S1 + a];
          const uint16_t iBits = wIm[k * S1 + a];
          const uint32_t nz = (a / 16U * S1 + k) * 16U + a % 16U;
          w[nz] = rBits;
          w[elems + nz] = iBits;
          w[2U * elems + nz] = iBits ^ 0x8000U;
        }
      }
    }
    lastU16 += (packedCenter ? 4U : 3U) * elems;
  }
  if (R == 16U && S1 == 32U && S2 == 32U) {
    for (uint32_t c = 0; c < R; ++c) {
      const uint32_t p = c < 2U ? c * (R / 2U) : c / 2U;
      for (uint32_t t = 0; t < R; ++t) {
        const double angle = -PI2 * static_cast<double>(p * t) / R;
        const double w = (c >= 2U && (c & 1U) ? std::sin(angle) : std::cos(angle)) / std::sqrt(static_cast<double>(R));
        cache[lastU16 + c * R + t] = FloatToFp16Bits(static_cast<float>(w));
        cache[lastU16 + R * R + t * R + c] = FloatToFp16Bits(static_cast<float>(c < 2U ? w : 2.0 * w));
      }
    }
    lastU16 += 2U * R * R;
  }
  if (realCenter) {
    // Interior X weights emit (0, 8), (1, 15), ..., (7, 9). Each pair
    // shares a center DFT except for the distinct DC and Nyquist weights.
    for (uint32_t edge = 0; edge < 2U; ++edge) {
      for (uint32_t inv = 0; inv < 2U; ++inv) {
        const uint32_t rows = inv && edge ? R : 2U * R;
        const uint32_t cols = !inv && edge ? R : 2U * R;
        for (uint32_t i = 0; i < rows; ++i) {
          for (uint32_t j = 0; j < cols; ++j) {
            const uint32_t slot = inv ? j / 2U : i / 2U;
            const uint32_t pair = slot / 2U;
            const uint32_t q = edge ? slot : ((slot & 1U) ?
              (pair == 0U ? R / 2U : R - pair) : pair);
            const uint32_t x = inv ? i % R : j % R;
            const uint32_t z = inv ? i / R : i % 2U;
            const uint32_t u = inv ? j % 2U : j / R;
            const double phase = (inv ? PI2 : -PI2) * q * x / R;
            const double c = std::cos(phase), v = std::sin(phase);
            double w = z == u ? c : (z ? v : -v);
            if (edge) w = inv ? (u ? -c - v : c - v) : (z ? v - c : c + v);
            const uint32_t off = blockOffset(i, j, cols);
            cache[lastU16 + off] = FloatToFp16Bits(static_cast<float>(w / std::sqrt(static_cast<double>(R))));
          }
        }
        std::fill(cache + lastU16 + rows * cols, cache + lastU16 + 4U * R * R, uint16_t{0});
        lastU16 += 4U * R * R;
      }
    }
    for (uint32_t p = 0; p <= R / 2U; ++p) {
      for (uint32_t i = 0; i < 2U * S1; ++i) {
        for (uint32_t j = 0; j < 2U * S1; ++j) {
          const uint32_t k = i % S1, a = j / 2U;
          const uint32_t phase = ((p + R * k) * a) % N;
          const uint32_t off = blockOffset(i, j, 2U * S1);
          const bool realRow = i < S1, realCol = j % 2U == 0U;
          cache[lastU16 + off] = realRow == realCol ? phaseRe[phase] :
                       (phaseIm[phase] ^ (realRow ? 0x8000U : 0U));
        }
      }
      lastU16 += 4096U;
    }
    // Each transposed x column contains 16 adjacent y values. Gatherb reads
    // a whole column for each entry, with descending x on the paired residue.
    auto *offset = reinterpret_cast<int32_t *>(cache + lastU16);
    for (uint32_t i = 0; i < 512U; ++i) {
      const uint32_t pair = i / 64U;
      const bool high = (i & 32U) != 0;
      const uint32_t x = high ? (31U - i % 32U) * R + (pair ? R - pair : R / 2U)
                  : (i % 32U) * R + pair;
      offset[i] = x * 16U * sizeof(uint16_t);
      offset[512U + i] = (M - x) * 16U * sizeof(uint16_t);
    }
    lastU16 += 2048U;
  }
  if (bhOne && R == 16U && S1 == 32U && S2 == 32U) {
    uint16_t r16Re[256], r16Im[256];
    double r16ExRe[256], r16ExIm[256];
    const double scR = 1.0 / std::sqrt(static_cast<double>(R));
    for (uint32_t r = 0; r < R; ++r) {
      for (uint32_t c = 0; c < R; ++c) {
        const double phase = -PI2 * (r * c) / R;
        r16ExRe[r * R + c] = scR * std::cos(phase);
        r16ExIm[r * R + c] = scR * std::sin(phase);
        r16Re[r * R + c] = FloatToFp16Bits(static_cast<float>(r16ExRe[r * R + c]));
        r16Im[r * R + c] = FloatToFp16Bits(static_cast<float>(r16ExIm[r * R + c]));
      }
    }
    PolishUnitaryHalfMatrix(r16Re, r16Im, r16ExRe, r16ExIm, R);
    for (uint32_t inv = 0; inv < 2U; ++inv) {
      for (uint32_t m = 0; m < 2U * R; ++m) {
        for (uint32_t k = 0; k < 2U * R; ++k) {
          const uint32_t mr = m % R, kr = k % R;
          const bool same = (m < R) == (k < R);
          const uint16_t bits = (inv == 0U)
            ? (same ? r16Re[mr * R + kr] : (r16Im[mr * R + kr] ^ (m < R ? 0x8000U : 0U)))
            : (same ? r16Re[kr * R + mr] : (r16Im[kr * R + mr] ^ (m < R ? 0U : 0x8000U)));
          cache[lastU16 + blockOffset(m, k, 2U * R)] = bits;
        }
      }
      lastU16 += 4U * R * R;
    }
  }
  return lastU16 / 2U;
}

struct CachedVecRadixPayload {
  uint32_t words;
  uint16_t data[131072];
};

inline CachedVecRadixPayload MakeCachedVecRadixPayload(uint32_t R, uint32_t S1, uint32_t S2,
                             bool bhOne, bool realCenter) {
  CachedVecRadixPayload out{};
  out.words = BuildCubeVecRadixPayload(out.data, R, S1, S2, bhOne, realCenter);
  return out;
}

inline uint32_t CopyCachedVecRadix(uint32_t *dst, const CachedVecRadixPayload &c) {
  std::memcpy(dst, c.data, static_cast<size_t>(c.words) * sizeof(uint32_t));
  return c.words;
}

inline uint32_t FillCubeVecRadixPayload(uint32_t *dst, uint32_t R, uint32_t S1, uint32_t S2, bool bhOne, bool realCenter) {
  if (S1 == 32U && S2 == 32U) {
    if (bhOne && !realCenter) {
      if (R == 16U) {
        static const CachedVecRadixPayload c5 = MakeCachedVecRadixPayload(16U, 32U, 32U, true, false);
        return CopyCachedVecRadix(dst, c5);
      }
      if (R == 32U) {
        static const CachedVecRadixPayload c6 = MakeCachedVecRadixPayload(32U, 32U, 32U, true, false);
        return CopyCachedVecRadix(dst, c6);
      }
    }
    if (!bhOne && realCenter && R == 16U) {
      static const CachedVecRadixPayload c4 = MakeCachedVecRadixPayload(16U, 32U, 32U, false, true);
      return CopyCachedVecRadix(dst, c4);
    }
  }
  return BuildCubeVecRadixPayload(reinterpret_cast<uint16_t *>(dst), R, S1, S2, bhOne, realCenter);
}

inline void FillMir8x64(uint32_t *dst) {
  for (uint32_t r = 0U; r < 8U; ++r) {
    const uint32_t rowBase = (7U - r) * 80U;
    for (uint32_t dv = 0U; dv < 64U; ++dv) {
      dst[r * 64U + dv] = (rowBase + (64U - dv)) * 2U;
    }
  }
}

inline void FillNegIdx(uint32_t *dst, uint32_t L) {
  for (uint32_t u = 0U; u < L; ++u) {
    dst[u] = ((L - u) & (L - 1U)) * 2U;
  }
}

inline void FillCubeFactored1024BhBPayload(uint32_t *dst) {
  static uint16_t cache[3U * 1024U + 2U * 1024U + 2048U];
  static const bool inited = []() {
    FillDftHalfTriplet(cache, 32U);
    const uint32_t tBase = 3U * 1024U;
    for (uint32_t k2 = 0U; k2 < 32U; ++k2) {
      for (uint32_t n2 = 0U; n2 < 32U; ++n2) {
        double ang = -PI2 * static_cast<double>(k2 * n2) / 1024.0;
        cache[tBase + k2 * 32U + n2]         = FloatToFp16Bits(static_cast<float>(std::cos(ang)));
        cache[tBase + 1024U + k2 * 32U + n2] = FloatToFp16Bits(static_cast<float>(std::sin(ang)));
      }
    }
    FillNegIdx(reinterpret_cast<uint32_t *>(cache + tBase + 2048U), 1024U);
    return true;
  }();
  (void)inited;
  std::memcpy(dst, cache, sizeof(cache));
}

inline void FillCubeFactored2048Payload(uint32_t *dst, bool bhOne) {
  static uint16_t cacheBh1[4416U + 1024U];
  static uint16_t cacheBhB[4416U + 4096U];
  static const bool inited = []() {
    for (uint32_t k2 = 0U; k2 < 32U; ++k2) {
      for (uint32_t n2 = 0U; n2 < 64U; ++n2) {
        double ang = -PI2 * static_cast<double>(k2 * n2) / 2048.0;
        cacheBh1[k2 * 64U + n2] = FloatToFp16Bits(static_cast<float>(std::cos(ang)));
        cacheBh1[2048U + k2 * 64U + n2] = FloatToFp16Bits(static_cast<float>(std::sin(ang)));
      }
    }
    const double inv64 = 1.0 / std::sqrt(64.0);
    for (uint32_t k = 0U; k < 64U; ++k) {
      double ang = -PI2 * static_cast<double>(k) / 64.0;
      cacheBh1[4096U + k] = FloatToFp16Bits(static_cast<float>(std::cos(ang) * inv64));
      cacheBh1[4160U + k] = FloatToFp16Bits(static_cast<float>(std::sin(ang) * inv64));
    }
    const double inv32 = 1.0 / std::sqrt(32.0);
    for (uint32_t k = 0U; k < 32U; ++k) {
      double ang = -PI2 * static_cast<double>(k) / 32.0;
      cacheBh1[4224U + k] = FloatToFp16Bits(static_cast<float>(std::cos(ang) * inv32));
      cacheBh1[4256U + k] = FloatToFp16Bits(static_cast<float>(std::sin(ang) * inv32));
    }
    uint32_t *row1 = reinterpret_cast<uint32_t *>(cacheBh1 + 4288U);
    for (uint32_t k = 0U; k < 64U; ++k) {
      row1[k] = 2U * k;
    }
    std::memcpy(cacheBhB, cacheBh1, 4416U * sizeof(uint16_t));
    FillMir8x64(reinterpret_cast<uint32_t *>(cacheBh1 + 4416U));
    FillNegIdx(reinterpret_cast<uint32_t *>(cacheBhB + 4416U), 2048U);
    return true;
  }();
  (void)inited;
  if (bhOne) {
    std::memcpy(dst, cacheBh1, sizeof(cacheBh1));
  } else {
    std::memcpy(dst, cacheBhB, sizeof(cacheBhB));
  }
}

// =========================================================================
// Regime 4 Payload Builder: General AIV Pease/Stockham Twiddles
// =========================================================================
inline uint32_t WriteOneGeneralTwiddle(float *fp, uint32_t L) {
  if (L <= 512U) {
    const uint32_t stride = (L < 8U) ? 8U : L;
    float *cDst = fp;
    float *sDst = fp + stride;
    for (uint32_t i = 0U; i < stride; ++i) {
      cDst[i] = 0.0f;
      sDst[i] = 0.0f;
    }
    const uint32_t halfL = L >> 1U;
    for (uint32_t k = 0U; k < halfL; ++k) {
      double ang = PI2 * static_cast<double>(k) / static_cast<double>(L);
      cDst[k] = static_cast<float>(std::cos(ang));
      sDst[k] = static_cast<float>(std::sin(ang));
    }
    if (L >= 16U) {
      uint32_t off = halfL;
      for (uint32_t s = 1U; ; ++s) {
        uint32_t q = L >> (s + 1U);
        if (q < 8U) break;
        uint32_t m = 1U << s;
        for (uint32_t k = 0U; k < q; ++k) {
          cDst[off + k] = cDst[k * m];
          sDst[off + k] = sDst[k * m];
        }
        off += q;
      }
    }
    return 2U * stride;
  }
  const uint32_t oct = L >> 3U;
  const uint32_t stride = oct + 8U;
  float *cDst = fp;
  float *sDst = fp + stride;
  for (uint32_t k = 0U; k <= oct; ++k) {
    double ang = PI2 * static_cast<double>(k) / static_cast<double>(L);
    cDst[k] = static_cast<float>(std::cos(ang));
    sDst[k] = static_cast<float>(std::sin(ang));
  }
  for (uint32_t k = oct + 1U; k < stride; ++k) {
    cDst[k] = 0.0f;
    sDst[k] = 0.0f;
  }
  return 2U * stride;
}

inline uint32_t FillF32_512Payload(uint32_t *dst, bool norm) {
  // Layout (54,272 u32 words = 212.0 KiB << 256 KiB):
  //   [0      .. 1023]   ( 4 KiB): R32_fwd f32 ZZ
  //   [1024   .. 2047]   ( 4 KiB): R32_inv f32 ZZ (= R32_fwd^T, Pass 5 Inv Col-32)
  //   [2048   .. 3071]   ( 4 KiB): R32_fwd_hi/lo f16 ZZ (2K hi + 2K lo, Pass 1)
  //   [3072   .. 4095]   ( 4 KiB): R32_inv_p6 f32 ZZ (= R32_fwd^T, Pass 6 Inv Row-32; scaled x1024 if !norm)
  //   [4096   .. 4607]   ( 2 KiB): -I_32 f16 ZZ
  //   [4608   .. 20991]  (64 KiB): M16_fwd[0..15] f32 ZN
  //   [20992  .. 37375]  (64 KiB): M16_inv[0..15] f32 ZN (= M16_fwd[g]^T)
  //   [37376  .. 53759]  (64 KiB): M16_fwd_hi/lo[0..15] f16 ZZ (hi @+0, lo @+1024 halfs)
  //   [53760  .. 54271]  ( 2 KiB): AIV idxV_all[4][64] + idxNegV_all[4][64] (byte offsets)
  static uint32_t cacheNorm[54272U];
  static uint32_t r32InvP6Unnorm[1024U];
  static const bool inited = []() {
    float *fc = reinterpret_cast<float *>(cacheNorm);
    uint16_t *hc = reinterpret_cast<uint16_t *>(cacheNorm);

    auto packZZ32_f32 = [](float *out, const double mat[32][32]) {
      for (uint32_t r = 0U; r < 32U; ++r) {
        for (uint32_t c = 0U; c < 32U; ++c) {
          const uint32_t zz = ((r / 16U) * 4U + (c / 8U)) * 128U + (r % 16U) * 8U + (c % 8U);
          out[zz] = static_cast<float>(mat[r][c]);
        }
      }
    };
    auto packZN32_f32_T = [](float *out, const double mat[32][32]) {
      // Packs mat^T into L0B FP32 ZN: B[k, n] = mat[n][k]
      for (uint32_t k = 0U; k < 32U; ++k) {
        for (uint32_t n = 0U; n < 32U; ++n) {
          const uint32_t zn = ((k / 8U) * 2U + (n / 16U)) * 128U + (n % 16U) * 8U + (k % 8U);
          out[zn] = static_cast<float>(mat[n][k]);
        }
      }
    };
    auto packZZ32_f16_hilo = [](uint16_t *outHi, uint16_t *outLo, const double mat[32][32], double scale) {
      for (uint32_t r = 0U; r < 32U; ++r) {
        for (uint32_t c = 0U; c < 32U; ++c) {
          const uint32_t zz = ((r / 16U) * 2U + (c / 16U)) * 256U + (r % 16U) * 16U + (c % 16U);
          const double v = mat[r][c] * scale;
          const uint16_t hi = FloatToFp16Bits(static_cast<float>(v));
          const uint16_t lo = FloatToFp16Bits(static_cast<float>(v - Fp16BitsToDouble(hi)));
          outHi[zz] = hi;
          outLo[zz] = lo;
        }
      }
    };

    // 1. Strictly orthogonal R32_fwd & R32_inv = R32_fwd^T
    double r32[32][32], r32T[32][32], r32T_u[32][32];
    std::memset(r32, 0, sizeof(r32));
    const double s32 = 1.0 / std::sqrt(32.0);
    const double s32_2 = 0.25;  // sqrt(2) / sqrt(32)
    for (uint32_t r = 0U; r < 32U; ++r) {
      r32[0][r] = s32;
      r32[1][r] = (r & 1U) ? -s32 : s32;
      for (uint32_t g = 1U; g < 16U; ++g) {
        const double ang = PI2 * static_cast<double>(g * r) / 32.0;
        r32[2U * g][r]      =  s32_2 * std::cos(ang);
        r32[2U * g + 1U][r] = -s32_2 * std::sin(ang);
      }
    }
    for (uint32_t r = 0U; r < 32U; ++r) {
      for (uint32_t c = 0U; c < 32U; ++c) {
        r32T[r][c]   = r32[c][r];
        r32T_u[r][c] = r32[c][r] * 1024.0;
      }
    }
    packZZ32_f32(fc + 0U, r32);
    packZZ32_f32(fc + 1024U, r32T);
    packZZ32_f16_hilo(hc + 4096U, hc + 5120U, r32, 1.0);
    packZZ32_f32(fc + 3072U, r32T);
    packZZ32_f32(reinterpret_cast<float *>(r32InvP6Unnorm), r32T_u);

    // 2. -I_32 in f16 ZZ at word 4096 (half offset 8192)
    uint16_t *negI = hc + 8192U;
    std::memset(negI, 0, 1024U * sizeof(uint16_t));
    const uint16_t negOneBits = FloatToFp16Bits(-1.0f);
    for (uint32_t r = 0U; r < 32U; ++r) {
      const uint32_t zz = ((r / 16U) * 2U + (r / 16U)) * 256U + (r % 16U) * 16U + (r % 16U);
      negI[zz] = negOneBits;
    }

    // 3. Strictly orthogonal M16_fwd[0..15] & M16_inv[0..15] = M16_fwd[g]^T
    double m16[32][32], m16T[32][32];
    const double s16_2 = std::sqrt(2.0) * 0.25;
    for (uint32_t g = 0U; g < 16U; ++g) {
      std::memset(m16, 0, sizeof(m16));
      if (g == 0U) {
        for (uint32_t a = 0U; a < 16U; ++a) {
          m16[0][a]  = 0.25;
          m16[16][a] = (a & 1U) ? -0.25 : 0.25;
          for (uint32_t k = 1U; k < 8U; ++k) {
            const double ang = -PI2 * static_cast<double>(32U * k * a) / 512.0;
            m16[k][a]       = s16_2 * std::cos(ang);
            m16[16U + k][a] = s16_2 * std::sin(ang);
          }
          for (uint32_t l = 0U; l < 8U; ++l) {
            const uint32_t k = 8U + l;
            const double ang = -PI2 * static_cast<double>((32U * l + 16U) * a) / 512.0;
            m16[k][16U + a]       = s16_2 * std::cos(ang);
            m16[16U + k][16U + a] = s16_2 * std::sin(ang);
          }
        }
      } else {
        for (uint32_t k = 0U; k < 16U; ++k) {
          const uint32_t u = 32U * k + g;
          for (uint32_t a = 0U; a < 16U; ++a) {
            const double ang = -PI2 * static_cast<double>(u * a) / 512.0;
            const double c = 0.25 * std::cos(ang);
            const double s = 0.25 * std::sin(ang);
            m16[k][a]             =  c;
            m16[k][16U + a]       = -s;
            m16[16U + k][a]       =  s;
            m16[16U + k][16U + a] =  c;
          }
        }
      }
      for (uint32_t r = 0U; r < 32U; ++r) {
        for (uint32_t c = 0U; c < 32U; ++c) {
          m16T[r][c] = m16[c][r];
        }
      }
      packZN32_f32_T(fc + 4608U + g * 1024U, m16);
      packZN32_f32_T(fc + 20992U + g * 1024U, m16T);
      packZZ32_f16_hilo(hc + 74752U + g * 2048U, hc + 74752U + g * 2048U + 1024U, m16, 1.0);
    }

    // 4. AIV Gather offset tables at word 53760 (512 words = 2 KiB):
    //    idxV_all[4 gv_q][64 (4 gv_loc, 16 kv)] & idxNegV_all[4 gv_q][64]
    uint32_t *au = cacheNorm + 53760U;
    for (uint32_t gv_q = 0U; gv_q < 4U; ++gv_q) {
      for (uint32_t gv_loc = 0U; gv_loc < 4U; ++gv_loc) {
        const uint32_t gv = 4U * gv_q + gv_loc;
        for (uint32_t kv = 0U; kv < 16U; ++kv) {
          uint32_t v = 0U;
          if (gv == 0U) {
            if (kv == 0U) v = 0U;
            else if (kv < 8U) v = 32U * kv;
            else v = 32U * (kv - 8U) + 16U;
          } else {
            v = 32U * kv + gv;
          }
          const uint32_t negV = (512U - v) & 511U;
          const uint32_t pos = gv_q * 64U + gv_loc * 16U + kv;
          au[pos]        = v * 4U;
          au[256U + pos] = negV * 4U;
        }
      }
    }
    return true;
  }();
  (void)inited;
  std::memcpy(dst, cacheNorm, sizeof(cacheNorm));
  if (!norm) {
    std::memcpy(dst + 3072U, r32InvP6Unnorm, sizeof(r32InvP6Unnorm));
  }
  return 54272U;
}

inline uint32_t FillF32_512_3F16Payload(uint32_t *dst) {
  struct Tbl {
    uint16_t h32Fwd[3][1024], h32Inv[3][1024];
    uint16_t mRowFwd[4][3][4][1024], mRowInv[4][3][4][1024];
    uint16_t matScale[1024], matNegI[1024], colC1[512], colC0[512], colS0[512], ones[2048];
    uint32_t idxH[16][32];
  };
  static_assert(sizeof(Tbl) == 55552U * sizeof(uint32_t));
  static_assert(sizeof(Tbl) <= sizeof(FusedPropStepTilingData::payload));
  static const Tbl tbl = []() {
    Tbl t{};
    auto pH = [](uint16_t d[3][1024], uint32_t r, uint32_t c, double v) {
      double rem = v * 1024.0;
      const uint32_t o = (c >> 4U) * 512U + (r >> 4U) * 256U + (r & 15U) * 16U + (c & 15U);
      for (uint32_t s = 0U; s < 3U; ++s) { double q = std::rint(rem); d[s][o] = FloatToFp16Bits(float(q)); rem = (rem - q) * 1024.0; }
    };
    auto pM = [&](uint32_t qg, uint32_t r, uint32_t c, double v) {
      const uint32_t ch = qg >> 2U, j = qg & 3U;
      const uint32_t oF = (c >> 4U) * 512U + (r >> 4U) * 256U + (r & 15U) * 16U + (c & 15U);
      const uint32_t oT = (r >> 4U) * 512U + (c >> 4U) * 256U + (c & 15U) * 16U + (r & 15U);
      double rem = v * 1024.0;
      for (uint32_t s = 0U; s < 3U; ++s) {
        double q = std::rint(rem); uint16_t b = FloatToFp16Bits(float(q));
        t.mRowFwd[ch][s][j][oF] = b; t.mRowInv[ch][s][j][oT] = b; rem = (rem - q) * 1024.0;
      }
    };
    const double i32 = 1.0 / std::sqrt(32.0), i16 = 0.25;
    uint32_t p32[32] = {0U, 16U}, p0[16] = {0U}, p16[16];
    for (uint32_t g = 1U; g < 16U; ++g) { p32[2U * g] = g; p32[2U * g + 1U] = 32U - g; }
    for (uint32_t i = 1U; i < 8U; ++i) { p0[i] = i; p0[8U + i] = 16U - i; }
    p0[8] = 8U;
    for (uint32_t i = 0U; i < 8U; ++i) { p16[i] = i; p16[8U + i] = 15U - i; }
    for (uint32_t r = 0U; r < 32U; ++r)
      for (uint32_t c = 0U; c < 32U; ++c) {
        double aF = PI2 * double((p32[r] * c) & 31U) / 32.0, aI = PI2 * double((r * p32[c]) & 31U) / 32.0;
        pH(t.h32Fwd, r, c, (std::cos(aF) + std::sin(aF)) * i32);
        pH(t.h32Inv, r, c, (std::cos(aI) + std::sin(aI)) * i32);
      }
    for (uint32_t r = 0U; r < 16U; ++r)
      for (uint32_t c = 0U; c < 16U; ++c) {
        double a0 = PI2 * double((p0[r] * c) & 15U) / 16.0, a16 = PI2 * double((32U * p16[r] + 16U) * c) / 512.0;
        pM(0U, r, c, (std::cos(a0) + std::sin(a0)) * i16);
        pM(0U, r + 16U, c + 16U, (std::cos(a16) + std::sin(a16)) * i16);
      }
    for (uint32_t p = 1U; p < 16U; ++p)
      for (uint32_t k = 0U; k < 16U; ++k)
        for (uint32_t a = 0U; a < 16U; ++a) {
          double ang = PI2 * double((32U * k + p) * a) / 512.0, cv = std::cos(ang) * i16, sv = std::sin(ang) * i16;
          pM(p, k, a, cv); pM(p, k, a + 16U, sv); pM(p, k + 16U, a, -sv); pM(p, k + 16U, a + 16U, cv);
        }
    const uint16_t hSc = FloatToFp16Bits(1.0f / 1024.0f), hN1 = FloatToFp16Bits(-1.0f);
    const uint16_t hC1 = FloatToFp16Bits(6144.0f), hC0 = FloatToFp16Bits(3066.0f), hS0 = FloatToFp16Bits(-3.0f), h1 = FloatToFp16Bits(1.0f);
    for (uint32_t r = 0U; r < 32U; ++r) {
      const uint32_t dO = (r >> 4U) * 768U + (r & 15U) * 17U, cO = (r >> 4U) * 256U + (r & 15U) * 16U;
      t.matScale[dO] = hSc; t.matNegI[dO] = hN1; t.colC1[cO] = hC1; t.colC0[cO] = hC0; t.colS0[cO] = hS0;
    }
    for (uint32_t i = 0U; i < 2048U; ++i) t.ones[i] = h1;
    for (uint32_t j = 0U; j < 16U; ++j) { t.idxH[0][j] = (32U * p0[j]) * 4U; t.idxH[0][16U + j] = (32U * p16[j] + 16U) * 4U; }
    for (uint32_t q = 1U; q < 16U; ++q)
      for (uint32_t j = 0U; j < 16U; ++j) { t.idxH[q][j] = (32U * j + q) * 4U; t.idxH[q][16U + j] = (32U * (15U - j) + (32U - q)) * 4U; }
    return t;
  }();
  std::memcpy(dst, &tbl, sizeof(Tbl));
  return 55552U;
}

inline uint32_t FillC64_512F16Payload(uint32_t *dst) {
  // 5-Pass All-Cube 68/96M mSize=4 Payload (131,072 halfs = 256.0 KiB = 65,536 u32 words):
  //   [0..65535]      W32_hi[q_perm[0..15]] (16 x 4096 = 128 KiB; q_perm = {0,2,..,14, 1,3,..,15})
  //   [65536..66559]  W16_fwd_p0     (32x32 = 1024 halfs = 2 KiB, rows 2q/2q+1)
  //   [66560..70655]  W16_fwd_p1     (64x64 = 4096 halfs = 8 KiB, mSize=4 q_even/q_odd)
  //   [70656..71679]  W16_inv_p0     (32x32 = 1024 halfs = 2 KiB, input cols q_perm, rows 2c/2c+1)
  //   [71680..75775]  W16_inv_p1     (64x64 = 4096 halfs = 8 KiB, mSize=4 c_even/c_odd)
  //   [75776..76799]  P_int_nZ       (32x32 = 1024 halfs = 2 KiB, FP16 L0B nZ interleave)
  //   [76800..78847]  P_deint_F32_NZ (32x32 = 2048 halfs = 4 KiB, FP32 NZ deinterleave, 512B-aligned)
  //   [78848..127999] W32_lo[p%4!=0] (12 x 4096 = 49152 halfs = 96 KiB, loIdx = p - (p>>2) - 1)
  static uint16_t cache[131072U];
  static const bool inited = []() {
    std::memset(cache, 0, sizeof(cache));
    auto f16ToDouble = [](uint16_t h) -> double {
      uint32_t sign = (static_cast<uint32_t>(h) >> 15U) & 1U;
      uint32_t exp  = (static_cast<uint32_t>(h) >> 10U) & 0x1FU;
      uint32_t mant = static_cast<uint32_t>(h) & 0x3FFU;
      double val = (exp == 0U)
                     ? std::ldexp(static_cast<double>(mant), -24)
                     : std::ldexp(static_cast<double>(1024U + mant), static_cast<int>(exp) - 25);
      return sign ? -val : val;
    };
    auto negF16 = [](uint16_t b) -> uint16_t {
      return ((b & 0x7FFFU) == 0U) ? 0U : static_cast<uint16_t>(b ^ 0x8000U);
    };
    auto qPerm = [](uint32_t slot) -> uint32_t {
      return (slot < 8U) ? (2U * slot) : (2U * (slot - 8U) + 1U);
    };

    uint16_t phReHi[512], phImHi[512], phReLo[512], phImLo[512];
    for (uint32_t j = 0U; j < 512U; ++j) {
      const double ang = -PI2 * static_cast<double>(j) / 512.0;
      const double cr = 0.25 * std::cos(ang);
      const double ci = 0.25 * std::sin(ang);
      phReHi[j] = FloatToFp16Bits(static_cast<float>(cr));
      phImHi[j] = FloatToFp16Bits(static_cast<float>(ci));
      phReLo[j] = FloatToFp16Bits(static_cast<float>(cr - f16ToDouble(phReHi[j])));
      phImLo[j] = FloatToFp16Bits(static_cast<float>(ci - f16ToDouble(phImHi[j])));
    }
    for (uint32_t slot = 0U; slot < 16U; ++slot) {
      const uint32_t p = qPerm(slot);
      uint16_t *wHi = cache + slot * 4096U;
      uint16_t *wLo = ((p & 3U) != 0U) ? (cache + 78848U + (p - (p >> 2U) - 1U) * 4096U) : nullptr;
      for (uint32_t k = 0U; k < 32U; ++k) {
        for (uint32_t a = 0U; a < 32U; ++a) {
          const uint32_t j = ((p + 16U * k) * a) & 511U;
          const uint32_t off = ((k / 16U) * 4U + (a / 16U)) * 256U + (k % 16U) * 16U + (a % 16U);
          wHi[off]         = phReHi[j];
          wHi[off + 512U]  = negF16(phImHi[j]);
          wHi[off + 2048U] = phImHi[j];
          wHi[off + 2560U] = phReHi[j];
          if (wLo) {
            wLo[off]         = phReLo[j];
            wLo[off + 512U]  = negF16(phImLo[j]);
            wLo[off + 2048U] = phImLo[j];
            wLo[off + 2560U] = phReLo[j];
          }
        }
      }
    }

    auto zz32 = [](uint32_t m, uint32_t k) -> uint32_t {
      return ((m / 16U) * 2U + (k / 16U)) * 256U + (m % 16U) * 16U + (k % 16U);
    };
    auto zz64 = [](uint32_t m, uint32_t k) -> uint32_t {
      return ((m / 16U) * 4U + (k / 16U)) * 256U + (m % 16U) * 16U + (k % 16U);
    };
    for (uint32_t inv = 0U; inv < 2U; ++inv) {
      uint16_t *wP0 = cache + (inv ? 70656U : 65536U);
      uint16_t *wP1 = cache + (inv ? 71680U : 66560U);
      for (uint32_t r = 0U; r < 16U; ++r) {
        for (uint32_t cIdx = 0U; cIdx < 16U; ++cIdx) {
          // For inv Pass 0, input columns are in q_perm order (q = qPerm(cIdx)); output rows are natural c!
          const uint32_t cP0 = inv ? qPerm(cIdx) : cIdx;
          const double ang0 = (inv ? PI2 : -PI2) * static_cast<double>((r * cP0) & 15U) / 16.0;
          const uint16_t rH0  = FloatToFp16Bits(static_cast<float>(0.25 * std::cos(ang0)));
          const uint16_t iH0  = FloatToFp16Bits(static_cast<float>(0.25 * std::sin(ang0)));
          const uint16_t niH0 = negF16(iH0);
          wP0[zz32(2U * r,      cIdx)]       = rH0;
          wP0[zz32(2U * r,      16U + cIdx)] = niH0;
          wP0[zz32(2U * r + 1U, cIdx)]       = iH0;
          wP0[zz32(2U * r + 1U, 16U + cIdx)] = rH0;

          // Pass 1 (64x64): even output in rows 0..31 (from cols 4c+0, 4c+1), odd output in rows 32..63 (from 4c+2, 4c+3)
          const double ang1 = (inv ? PI2 : -PI2) * static_cast<double>((r * cIdx) & 15U) / 16.0;
          const uint16_t rH1  = FloatToFp16Bits(static_cast<float>(0.25 * std::cos(ang1)));
          const uint16_t iH1  = FloatToFp16Bits(static_cast<float>(0.25 * std::sin(ang1)));
          const uint16_t niH1 = negF16(iH1);
          wP1[zz64(r,       4U * cIdx + 0U)] = rH1;
          wP1[zz64(r,       4U * cIdx + 1U)] = niH1;
          wP1[zz64(16U + r, 4U * cIdx + 0U)] = iH1;
          wP1[zz64(16U + r, 4U * cIdx + 1U)] = rH1;
          wP1[zz64(32U + r, 4U * cIdx + 2U)] = rH1;
          wP1[zz64(32U + r, 4U * cIdx + 3U)] = niH1;
          wP1[zz64(48U + r, 4U * cIdx + 2U)] = iH1;
          wP1[zz64(48U + r, 4U * cIdx + 3U)] = rH1;
        }
      }
    }

    // P_int[32, 32] in FP16 L0B nZ format
    uint16_t *pInt = cache + 75776U;
    const uint16_t oneH = FloatToFp16Bits(1.0f);
    for (uint32_t b = 0U; b < 16U; ++b) {
      {
        const uint32_t k = b;
        const uint32_t n = 2U * b;
        pInt[((k / 16U) * 2U + (n / 16U)) * 256U + (n % 16U) * 16U + (k % 16U)] = oneH;
      }
      {
        const uint32_t k = 16U + b;
        const uint32_t n = 2U * b + 1U;
        pInt[((k / 16U) * 2U + (n / 16U)) * 256U + (n % 16U) * 16U + (k % 16U)] = oneH;
      }
    }

    // P_deint_F32[32, 32] in 2x(16x32) FP32 NZ format for LoadBL0B_F32_32x32
    float *pDeint = reinterpret_cast<float *>(cache + 76800U);
    for (uint32_t b = 0U; b < 16U; ++b) {
      {
        const uint32_t k = 2U * b;
        const uint32_t n = b;
        pDeint[(k / 16U) * 512U + (n / 8U) * 128U + (k % 16U) * 8U + (n % 8U)] = 1.0f;
      }
      {
        const uint32_t k = 2U * b + 1U;
        const uint32_t n = 16U + b;
        pDeint[(k / 16U) * 512U + (n / 8U) * 128U + (k % 16U) * 8U + (n % 8U)] = 1.0f;
      }
    }
    return true;
  }();
  (void)inited;
  std::memcpy(dst, cache, sizeof(cache));
  return 131072U / 2U;
}

inline uint32_t FillC64_512_F32Payload(uint32_t *dst, bool norm) {
  // 7-Pass Hybrid All-Cube v12 (Pure-FP32 Outer H64+H32 + Zero-img2colv2 Fused Split Center M32+RX32):
  // 54,784 u32 words = 214 KiB <= 256 KiB, all 2 KiB-aligned.
  struct C64_512F32Tables {
    float    h64[4096];           // OFF 0:     64x64 FP32 zZ (H64_pairPerm * g1), 16 KiB startup!
    float    h32[1024];           // OFF 4096:  32x32 FP32 zZ (H32 * g2, symmetric!), 4 KiB
    uint16_t negI32F16[1024];     // OFF 5120:  32x32 FP16 zZ (-I_32), 2 KiB
    float    m32F32[16][1024];    // OFF 5632:  g=0 diag(H16,W16), g=1..15 M32[g] (32x32 FP32 zZ * g3a), 64 KiB
    uint16_t rx32[32][2][1024];   // OFF 22016: RX32[q][0=hi, 1=lo] 32x32 FP16 NZ * g3b (4 KiB/q), 128 KiB
  };
  static_assert(sizeof(C64_512F32Tables) == 54784U * sizeof(uint32_t));
  static_assert(sizeof(C64_512F32Tables) <= sizeof(FusedPropStepTilingData::payload));

  auto makeTbl = [](bool isNorm) {
    C64_512F32Tables t{};
    auto packZZ_F32_64 = [](float *out, uint32_t r, uint32_t c, float v) {
      out[((r >> 4U) * 8U + (c >> 3U)) * 128U + (r & 15U) * 8U + (c & 7U)] = v;
    };
    auto packZZ_F32_32 = [](float *out, uint32_t r, uint32_t c, float v) {
      out[((r >> 4U) * 4U + (c >> 3U)) * 128U + (r & 15U) * 8U + (c & 7U)] = v;
    };
    auto packZZ_F16 = [](uint16_t *out, uint32_t r, uint32_t c, uint16_t v) {
      out[((r >> 4U) * 2U + (c >> 4U)) * 256U + (r & 15U) * 16U + (c & 15U)] = v;
    };
    auto packNZ_F16 = [](uint16_t *out, uint32_t r, uint32_t c, uint16_t v) {
      out[((c >> 4U) * 2U + (r >> 4U)) * 256U + (r & 15U) * 16U + (c & 15U)] = v;
    };
    auto splitNZ_F16 = [&](uint16_t *outHi, uint16_t *outLo, uint32_t r, uint32_t c, double v64) {
      const uint16_t hi = FloatToFp16Bits(static_cast<float>(v64));
      const uint16_t lo = FloatToFp16Bits(static_cast<float>(v64 - Fp16BitsToDouble(hi)));
      packNZ_F16(outHi, r, c, hi);
      packNZ_F16(outLo, r, c, lo);
    };

    // Exact power-of-2 gain staging:
    //   norm=F: (16 * 16 * (1/64) * 64)^2 * 4 = 262,144; Split rms = 3.3 (Fwd) & 10.7 (Inv) (FP16 sweet spot!)
    //   norm=T: (1 * 0.5 * 1 * 1)^2 * 4 = 1.0;           Split rms = 0.41 (Fwd) & 1.34 (Inv) (100% normal FP16!)
    const double g1  = isNorm ? 1.0  : 16.0;
    const double g2  = isNorm ? 0.5  : 16.0;
    const double g3a = isNorm ? 1.0  : (1.0 / 64.0);
    const double g3b = isNorm ? 1.0  : 64.0;
    const double invSqrt64 = 0.125;
    const double invSqrt32 = 1.0 / std::sqrt(32.0);
    const double invSqrt16 = 0.25;
    const double invSqrt8  = 1.0 / std::sqrt(8.0);

    uint32_t pairPerm[64];
    pairPerm[0] = 0U;
    pairPerm[1] = 32U;
    for (uint32_t q = 1U; q < 32U; ++q) {
      pairPerm[2U * q]      = q;
      pairPerm[2U * q + 1U] = 64U - q;
    }

    for (uint32_t r = 0U; r < 64U; ++r) {
      const uint32_t qp = pairPerm[r];
      for (uint32_t c = 0U; c < 64U; ++c) {
        const double ang = PI2 * static_cast<double>((qp * c) & 63U) / 64.0;
        packZZ_F32_64(t.h64, r, c, static_cast<float>((std::cos(ang) + std::sin(ang)) * invSqrt64 * g1));
      }
    }

    for (uint32_t r = 0U; r < 32U; ++r) {
      for (uint32_t c = 0U; c < 32U; ++c) {
        const double ang = PI2 * static_cast<double>((r * c) & 31U) / 32.0;
        packZZ_F32_32(t.h32, r, c, static_cast<float>((std::cos(ang) + std::sin(ang)) * invSqrt32 * g2));
        packZZ_F16(t.negI32F16, r, c, (r == c) ? FloatToFp16Bits(-1.0f) : 0U);
      }
    }

    for (uint32_t k = 0U; k < 16U; ++k) {
      for (uint32_t n0 = 0U; n0 < 16U; ++n0) {
        const double ang16  = PI2 * static_cast<double>((k * n0) & 15U) / 16.0;
        const double angW16 = PI2 * static_cast<double>((32U * k + 16U) * n0) / 512.0;
        packZZ_F32_32(t.m32F32[0], k,       n0,       static_cast<float>((std::cos(ang16)  + std::sin(ang16))  * invSqrt16 * g3a));
        packZZ_F32_32(t.m32F32[0], 16U + k, 16U + n0, static_cast<float>((std::cos(angW16) + std::sin(angW16)) * invSqrt16 * g3a));
      }
    }
    for (uint32_t g = 1U; g < 16U; ++g) {
      const uint32_t gp = 32U - g;
      for (uint32_t k = 0U; k < 16U; ++k) {
        for (uint32_t n0 = 0U; n0 < 16U; ++n0) {
          const double ap = PI2 * static_cast<double>((32U * k + g) * n0) / 512.0;
          const double am = PI2 * static_cast<double>((32U * k + gp) * n0) / 512.0;
          packZZ_F32_32(t.m32F32[g], k,       n0,       static_cast<float>(std::cos(ap) * invSqrt16 * g3a));
          packZZ_F32_32(t.m32F32[g], k,       16U + n0, static_cast<float>(std::sin(ap) * invSqrt16 * g3a));
          packZZ_F32_32(t.m32F32[g], 16U + k, n0,       static_cast<float>(std::sin(am) * invSqrt16 * g3a));
          packZZ_F32_32(t.m32F32[g], 16U + k, 16U + n0, static_cast<float>(std::cos(am) * invSqrt16 * g3a));
        }
      }
    }

    auto fillDft8 = [&](double D[16][16], uint32_t q) {
      for (uint32_t b = 0U; b < 8U; ++b) {
        for (uint32_t k = 0U; k < 8U; ++k) {
          const double ang = -PI2 * static_cast<double>((64U * k + q) * b) / 512.0;
          const double cr = std::cos(ang) * invSqrt8 * g3b;
          const double ci = std::sin(ang) * invSqrt8 * g3b;
          D[2U * b][2U * k]           =  cr;
          D[2U * b][2U * k + 1U]      =  ci;
          D[2U * b + 1U][2U * k]      = -ci;
          D[2U * b + 1U][2U * k + 1U] =  cr;
        }
      }
    };

    double d0[16][16], d32[16][16];
    fillDft8(d0, 0U);
    fillDft8(d32, 32U);
    for (uint32_t r = 0U; r < 16U; ++r) {
      for (uint32_t c = 0U; c < 16U; ++c) {
        splitNZ_F16(t.rx32[0][0], t.rx32[0][1], r,       c,       d0[r][c]);
        splitNZ_F16(t.rx32[0][0], t.rx32[0][1], 16U + r, 16U + c, d32[r][c]);
      }
    }

    for (uint32_t q = 1U; q < 32U; ++q) {
      double dq[16][16], dqp[16][16];
      fillDft8(dq, q);
      fillDft8(dqp, 64U - q);
      for (uint32_t b = 0U; b < 8U; ++b) {
        for (uint32_t k = 0U; k < 8U; ++k) {
          const double qr = dq[2U * b][2U * k],       qi = dq[2U * b][2U * k + 1U];
          const double pr = dqp[2U * b][2U * k],      pi = dqp[2U * b][2U * k + 1U];
          const double qm_a = 0.5 * (qr + qi), qm_b = 0.5 * (qi - qr);
          const double qp_a = 0.5 * (qr - qi), qp_b = 0.5 * (qr + qi);
          const double pm_a = 0.5 * (pr + pi), pm_b = 0.5 * (pi - pr);
          const double pp_a = 0.5 * (pr - pi), pp_b = 0.5 * (pr + pi);
          splitNZ_F16(t.rx32[q][0], t.rx32[q][1], 2U * b,            2U * k,            qm_a);
          splitNZ_F16(t.rx32[q][0], t.rx32[q][1], 2U * b,            2U * k + 1U,       qm_b);
          splitNZ_F16(t.rx32[q][0], t.rx32[q][1], 2U * b + 1U,       2U * k,           -qm_b);
          splitNZ_F16(t.rx32[q][0], t.rx32[q][1], 2U * b + 1U,       2U * k + 1U,       qm_a);
          splitNZ_F16(t.rx32[q][0], t.rx32[q][1], 2U * b,            16U + 2U * k,      pp_a);
          splitNZ_F16(t.rx32[q][0], t.rx32[q][1], 2U * b,            16U + 2U * k + 1U, pp_b);
          splitNZ_F16(t.rx32[q][0], t.rx32[q][1], 2U * b + 1U,       16U + 2U * k,     -pp_b);
          splitNZ_F16(t.rx32[q][0], t.rx32[q][1], 2U * b + 1U,       16U + 2U * k + 1U, pp_a);
          splitNZ_F16(t.rx32[q][0], t.rx32[q][1], 16U + 2U * b,      2U * k,            qp_a);
          splitNZ_F16(t.rx32[q][0], t.rx32[q][1], 16U + 2U * b,      2U * k + 1U,       qp_b);
          splitNZ_F16(t.rx32[q][0], t.rx32[q][1], 16U + 2U * b + 1U, 2U * k,           -qp_b);
          splitNZ_F16(t.rx32[q][0], t.rx32[q][1], 16U + 2U * b + 1U, 2U * k + 1U,       qp_a);
          splitNZ_F16(t.rx32[q][0], t.rx32[q][1], 16U + 2U * b,      16U + 2U * k,      pm_a);
          splitNZ_F16(t.rx32[q][0], t.rx32[q][1], 16U + 2U * b,      16U + 2U * k + 1U, pm_b);
          splitNZ_F16(t.rx32[q][0], t.rx32[q][1], 16U + 2U * b + 1U, 16U + 2U * k,     -pm_b);
          splitNZ_F16(t.rx32[q][0], t.rx32[q][1], 16U + 2U * b + 1U, 16U + 2U * k + 1U, pm_a);
        }
      }
    }
    return t;
  };
  static const C64_512F32Tables tblUnnorm = makeTbl(false);
  static const C64_512F32Tables tblNorm   = makeTbl(true);
  const C64_512F32Tables &src = norm ? tblNorm : tblUnnorm;
  std::memcpy(dst, &src, sizeof(src));
  return 54784U;
}

inline uint32_t FillC64_1024Payload(uint32_t *dst, bool norm) {
  // 5-Pass All-Cube 32x32 2D-VR Complex64 (On-Chip L0C->L1 2-Split FP16 + P32 Deint/Int):
  //   55,808 u32 words = 218.0 KiB <= 256 KiB.
  struct C64_1024Tables {
    float h32_1aF32[1024];      // OFF 0:     H32_fwd * 64.0 (32x32 FP32 zZ)
    float h32_5aF32[1024];      // OFF 1024:  H32_inv * g5a (32x32 FP32 zZ)
    float m0F32[1024];          // OFF 2048:  M_0 / 64.0 (32x32 FP32 zZ)
    float m16F32[1024];         // OFF 3072:  M_16 / 64.0 (32x32 FP32 zZ)
    float csF32[15][3][1024];   // OFF 4096:  p=1..15, [C_p, S_p, -S_p] / 64.0 (32x32 FP32 zZ)
    uint16_t h32_1bHi[1024];    // OFF 50176: H32_fwd * 64.0 hi (32x32 FP16 zZ)
    uint16_t h32_1bLo[1024];    // OFF 50688: H32_fwd * 64.0 lo (32x32 FP16 zZ)
    float    h32_5bF32[1024];   // OFF 51200: H32_inv * 1.0 (32x32 FP32 zZ)
    float posI32F32[1024];      // OFF 52224: +I_32 * 4096.0 (builds M_q * 64.0 FP16 from M_q / 64.0!)
    uint16_t negI32F16[1024];   // OFF 53248: -I_32 (32x32 FP16 zZ)
    uint16_t p32DeintF16[1024]; // OFF 53760: P_32^T (32x32 FP16 nZ for L0B)
    uint16_t p32IntF16[1024];   // OFF 54272: P_32   (32x32 FP16 nZ for L0B)
    uint32_t idxH[16][64];      // OFF 54784: AIV Gather byte offsets v*8 (complex64!) for each (qg, j)
  };
  static_assert(sizeof(C64_1024Tables) == 55808U * sizeof(uint32_t));
  static_assert(sizeof(C64_1024Tables) <= sizeof(FusedPropStepTilingData::payload));

  auto makeTbl = [](bool isNorm) {
    C64_1024Tables t{};
    auto packZZ_F32 = [](float *out, uint32_t r, uint32_t c, float v) {
      out[((r >> 4U) * 4U + (c >> 3U)) * 128U + (r & 15U) * 8U + (c & 7U)] = v;
    };
    auto packZZ_F16 = [](uint16_t *out, uint32_t r, uint32_t c, uint16_t v) {
      out[((r >> 4U) * 2U + (c >> 4U)) * 256U + (r & 15U) * 16U + (c & 15U)] = v;
    };
    auto packL0B_F16 = [](uint16_t *out, uint32_t k, uint32_t n, uint16_t v) {
      out[((k >> 4U) * 2U + (n >> 4U)) * 256U + (n & 15U) * 16U + (k & 15U)] = v;
    };
    auto splitToZZ_F16 = [&](uint16_t *outHi, uint16_t *outLo, uint32_t r, uint32_t c, double v64) {
      const uint16_t hiBits = FloatToFp16Bits(static_cast<float>(v64));
      const double rem = v64 - Fp16BitsToDouble(hiBits);
      const uint16_t loBits = FloatToFp16Bits(static_cast<float>(rem));
      packZZ_F16(outHi, r, c, hiBits);
      packZZ_F16(outLo, r, c, loBits);
    };

    const double invSqrt32 = 1.0 / std::sqrt(32.0);
    const double g5a = isNorm ? (1.0 / 64.0) : (1.0 / 4.0);
    const uint16_t p32IntScaleBits = FloatToFp16Bits(isNorm ? 1.0f : 256.0f);

    uint32_t perm32[32];
    perm32[0] = 0U;
    perm32[1] = 16U;
    for (uint32_t pg = 1U; pg < 16U; ++pg) {
      perm32[2U * pg]      = pg;
      perm32[2U * pg + 1U] = 32U - pg;
    }

    uint32_t perm0[32];
    perm0[0] = 0U;
    for (uint32_t i = 1U; i < 16U; ++i) perm0[i] = i;
    perm0[16] = 16U;
    for (uint32_t i = 1U; i < 16U; ++i) perm0[16U + i] = 32U - i;

    uint32_t perm16[32];
    for (uint32_t i = 0U; i < 16U; ++i) perm16[i] = i;
    for (uint32_t i = 0U; i < 16U; ++i) perm16[16U + i] = 31U - i;

    for (uint32_t r = 0U; r < 32U; ++r) {
      const uint32_t pr  = perm32[r];
      const uint32_t k0  = perm0[r];
      const uint32_t k16 = perm16[r];
      for (uint32_t c = 0U; c < 32U; ++c) {
        const uint32_t pc = perm32[c];
        const double angF = PI2 * static_cast<double>((pr * c) & 31U) / 32.0;
        const double vFwd = (std::cos(angF) + std::sin(angF)) * invSqrt32;
        packZZ_F32(t.h32_1aF32, r, c, static_cast<float>(vFwd * 64.0));
        splitToZZ_F16(t.h32_1bHi, t.h32_1bLo, r, c, vFwd * 64.0);

        const double angI = PI2 * static_cast<double>((r * pc) & 31U) / 32.0;
        const double vInv = (std::cos(angI) + std::sin(angI)) * invSqrt32;
        packZZ_F32(t.h32_5aF32, r, c, static_cast<float>(vInv * g5a));
        packZZ_F32(t.h32_5bF32, r, c, static_cast<float>(vInv));

        const double ang0 = PI2 * static_cast<double>((k0 * c) & 31U) / 32.0;
        packZZ_F32(t.m0F32, r, c, static_cast<float>((std::cos(ang0) + std::sin(ang0)) * invSqrt32 / 64.0));

        const double ang16 = PI2 * static_cast<double>((32U * k16 + 16U) * c) / 1024.0;
        packZZ_F32(t.m16F32, r, c, static_cast<float>((std::cos(ang16) + std::sin(ang16)) * invSqrt32 / 64.0));

        packZZ_F32(t.posI32F32, r, c, (r == c) ? 4096.0f : 0.0f);
        packZZ_F16(t.negI32F16, r, c, (r == c) ? static_cast<uint16_t>(0xBC00U) : static_cast<uint16_t>(0U));
      }
    }

    for (uint32_t j = 0U; j < 16U; ++j) {
      packL0B_F16(t.p32DeintF16, 2U * j,      j,          static_cast<uint16_t>(0x3C00U));
      packL0B_F16(t.p32DeintF16, 2U * j + 1U, 16U + j,    static_cast<uint16_t>(0x3C00U));
      packL0B_F16(t.p32IntF16,   j,           2U * j,     p32IntScaleBits);
      packL0B_F16(t.p32IntF16,   16U + j,     2U * j + 1U, p32IntScaleBits);
    }

    for (uint32_t p = 1U; p < 16U; ++p) {
      for (uint32_t k = 0U; k < 32U; ++k) {
        for (uint32_t a = 0U; a < 32U; ++a) {
          const double ang = PI2 * static_cast<double>((32U * k + p) * a) / 1024.0;
          const float cv = static_cast<float>(std::cos(ang) * invSqrt32 / 64.0);
          const float sv = static_cast<float>(std::sin(ang) * invSqrt32 / 64.0);
          packZZ_F32(t.csF32[p - 1U][0], k, a, cv);
          packZZ_F32(t.csF32[p - 1U][1], k, a, sv);
          packZZ_F32(t.csF32[p - 1U][2], k, a, -sv);
        }
      }
    }

    for (uint32_t j = 0U; j < 32U; ++j) {
      t.idxH[0][j]       = (32U * perm0[j]) * 8U;
      t.idxH[0][32U + j] = (32U * perm16[j] + 16U) * 8U;
    }
    for (uint32_t qg = 1U; qg < 16U; ++qg) {
      for (uint32_t j = 0U; j < 32U; ++j) {
        t.idxH[qg][j]       = (32U * j + qg) * 8U;
        t.idxH[qg][32U + j] = (32U * (31U - j) + (32U - qg)) * 8U;
      }
    }
    return t;
  };
  static const C64_1024Tables tblNorm = makeTbl(true);
  static const C64_1024Tables tblUnnorm = makeTbl(false);
  std::memcpy(dst, norm ? &tblNorm : &tblUnnorm, sizeof(C64_1024Tables));
  return static_cast<uint32_t>(sizeof(C64_1024Tables) / sizeof(uint32_t));
}

inline uint32_t FillF32_1024Payload(uint32_t *dst) {
  // PATH 22: 4xINT8 (B=192, ex=1, S_w=192) Redundant Signed-Digit Ozaki All-Cube 32x32 payload.
  // Total size: 53,248 u32 words = 208 KiB <= 256 KiB.
  struct F32_1024I8Tables {
    int8_t h32Fwd[4][1024];       // OFF_B 0:      H32_perm * 192 (4 slices, 32x32 NZ)
    int8_t h32Inv[4][1024];       // OFF_B 4096:   H32_perm^T * 192 (4 slices, 32x32 NZ)
    int8_t m0[4][1024];           // OFF_B 8192:   M_0 * 192 (4 slices, 32x32 NZ)
    int8_t m16[4][1024];          // OFF_B 12288:  M_16 * 192 (4 slices, 32x32 NZ)
    int8_t cs[15][3][4][1024];    // OFF_B 16384:  p=1..15, [C_p, S_p, -S_p] * 192 (4 slices, 32x32 NZ)
    int8_t diags[8][1024];        // OFF_B 200704: [+2, +4, +6, +8, +10, -128, -64, +1] * I_32 (32x32 NZ)
    uint32_t idxH[16][64];        // OFF_B 208896: AIV Gather byte offsets v*4 for each (qg, j)
  };
  static_assert(sizeof(F32_1024I8Tables) == 53248U * sizeof(uint32_t));
  static_assert(sizeof(F32_1024I8Tables) <= sizeof(FusedPropStepTilingData::payload));

  auto makeTbl = []() {
    F32_1024I8Tables t{};
    auto packI8_4 = [](int8_t dst4[4][1024], uint32_t r, uint32_t c, double val) {
      double rem = val * 192.0;
      const uint32_t off = (r >> 4U) * 512U + (r & 15U) * 32U + c;
      for (uint32_t s = 0U; s < 4U; ++s) {
        int32_t d = static_cast<int32_t>(std::llrint(rem));
        if (d > 127) d = 127;
        if (d < -128) d = -128;
        dst4[s][off] = static_cast<int8_t>(d);
        rem = (rem - static_cast<double>(d)) * 192.0;
      }
    };

    const double invSqrt32 = 1.0 / std::sqrt(32.0);
    uint32_t perm32[32];
    perm32[0] = 0U;
    perm32[1] = 16U;
    for (uint32_t pg = 1U; pg < 16U; ++pg) {
      perm32[2U * pg]      = pg;
      perm32[2U * pg + 1U] = 32U - pg;
    }

    uint32_t perm0[32];
    perm0[0] = 0U;
    for (uint32_t i = 1U; i < 16U; ++i) perm0[i] = i;
    perm0[16] = 16U;
    for (uint32_t i = 1U; i < 16U; ++i) perm0[16U + i] = 32U - i;

    uint32_t perm16[32];
    for (uint32_t i = 0U; i < 16U; ++i) perm16[i] = i;
    for (uint32_t i = 0U; i < 16U; ++i) perm16[16U + i] = 31U - i;

    const int8_t diagVals[8] = {2, 4, 6, 8, 10, static_cast<int8_t>(-128), static_cast<int8_t>(-64), 1};
    for (uint32_t r = 0U; r < 32U; ++r) {
      const uint32_t pr = perm32[r];
      const uint32_t k0 = perm0[r];
      const uint32_t k16 = perm16[r];
      const uint32_t diagOff = (r >> 4U) * 512U + (r & 15U) * 32U + r;
      for (uint32_t d = 0U; d < 8U; ++d) {
        t.diags[d][diagOff] = diagVals[d];
      }
      for (uint32_t c = 0U; c < 32U; ++c) {
        const uint32_t pc = perm32[c];
        const double angF = PI2 * static_cast<double>((pr * c) & 31U) / 32.0;
        packI8_4(t.h32Fwd, r, c, (std::cos(angF) + std::sin(angF)) * invSqrt32);

        const double angI = PI2 * static_cast<double>((r * pc) & 31U) / 32.0;
        packI8_4(t.h32Inv, r, c, (std::cos(angI) + std::sin(angI)) * invSqrt32);

        const double ang0 = PI2 * static_cast<double>((k0 * c) & 31U) / 32.0;
        packI8_4(t.m0, r, c, (std::cos(ang0) + std::sin(ang0)) * invSqrt32);

        const double ang16 = PI2 * static_cast<double>((32U * k16 + 16U) * c) / 1024.0;
        packI8_4(t.m16, r, c, (std::cos(ang16) + std::sin(ang16)) * invSqrt32);
      }
    }

    for (uint32_t p = 1U; p < 16U; ++p) {
      for (uint32_t k = 0U; k < 32U; ++k) {
        for (uint32_t a = 0U; a < 32U; ++a) {
          const double ang = PI2 * static_cast<double>((32U * k + p) * a) / 1024.0;
          const double cv = std::cos(ang) * invSqrt32;
          const double sv = std::sin(ang) * invSqrt32;
          packI8_4(t.cs[p - 1U][0], k, a, cv);
          packI8_4(t.cs[p - 1U][1], k, a, sv);
          packI8_4(t.cs[p - 1U][2], k, a, -sv);
        }
      }
    }

    for (uint32_t j = 0U; j < 32U; ++j) {
      t.idxH[0][j]       = (32U * perm0[j]) * 4U;
      t.idxH[0][32U + j] = (32U * perm16[j] + 16U) * 4U;
    }
    for (uint32_t qg = 1U; qg < 16U; ++qg) {
      for (uint32_t j = 0U; j < 32U; ++j) {
        t.idxH[qg][j]       = (32U * j + qg) * 4U;
        t.idxH[qg][32U + j] = (32U * (31U - j) + (32U - qg)) * 4U;
      }
    }
    return t;
  };

  static const F32_1024I8Tables tbl = makeTbl();
  std::memcpy(dst, &tbl, sizeof(F32_1024I8Tables));
  return static_cast<uint32_t>(sizeof(F32_1024I8Tables) / sizeof(uint32_t));
}

inline uint32_t FillGeneralPayload(uint32_t *dst, uint32_t N, uint32_t M) {
  float *fp = reinterpret_cast<float *>(dst);
  uint32_t words = WriteOneGeneralTwiddle(fp, M);
  if (N != M) {
    words += WriteOneGeneralTwiddle(fp + words, N);
  }
  return words;
}

inline bool MatchVectorRadixRegime(uint32_t N, uint32_t M, uint32_t &outR, uint32_t &outS1, uint32_t &outS2) {
  // True hardware & algebraic regime boundary:
  //   N = R * S1, M = R * S2 with R in {16, 32} (Cube fractal alignment) and S1, S2 in {16, 32} (L1/L0A resident).
  //   Covers 256x256, 256x512, 512x256, 512x512 (R=16) and 512x1024, 1024x512, 1024x1024 (R=32).
  if ((N == 256U || N == 512U) && (M == 256U || M == 512U) && !(N == 256U && M == 256U)) {
    outR  = 16U;
    outS1 = N / 16U;
    outS2 = M / 16U;
    return true;
  }
  if ((N == 512U || N == 1024U) && (M == 512U || M == 1024U)) {
    outR  = 32U;
    outS1 = N / 32U;
    outS2 = M / 32U;
    return true;
  }
  return false;
}

}  // namespace

static ge::graphStatus TilingFunc(gert::TilingContext *context) {
  auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  uint32_t numCoresAiv = static_cast<uint32_t>(platform.GetCoreNumAiv());
  if (numCoresAiv == 0U) {
    numCoresAiv = 1U;
  }

  const gert::StorageShape *fieldShape = context->GetInputShape(0);
  const gert::StorageShape *hShape = context->GetInputShape(1);
  const gert::Tensor *tensorField = context->GetRequiredInputTensor(0);
  if (fieldShape == nullptr || hShape == nullptr || tensorField == nullptr) {
    return ge::GRAPH_FAILED;
  }

  const auto &fDims = fieldShape->GetStorageShape();
  const auto &hDims = hShape->GetStorageShape();
  if (fDims.GetDimNum() != 3 || hDims.GetDimNum() != 3) {
    return ge::GRAPH_FAILED;
  }

  uint32_t B  = static_cast<uint32_t>(fDims.GetDim(0));
  uint32_t N  = static_cast<uint32_t>(fDims.GetDim(1));
  uint32_t M  = static_cast<uint32_t>(fDims.GetDim(2));
  uint32_t Bh = static_cast<uint32_t>(hDims.GetDim(0));

  ge::DataType dtypeField = tensorField->GetDataType();
  uint32_t DTYPE_MODE = 1U;
  if (dtypeField == ge::DT_FLOAT16) {
    DTYPE_MODE = 0U;
  } else if (dtypeField == ge::DT_FLOAT) {
    DTYPE_MODE = 1U;
  } else if (dtypeField == ge::DT_COMPLEX64) {
    DTYPE_MODE = 2U;
  } else {
    return ge::GRAPH_FAILED;
  }

  const gert::RuntimeAttrs *attrs = context->GetAttrs();
  const bool *attrNorm = (attrs != nullptr) ? attrs->GetBool(0) : nullptr;
  const bool norm = (attrNorm != nullptr) ? (*attrNorm) : false;

  FusedPropStepTilingData *fullTiling = context->GetTilingData<FusedPropStepTilingData>();
  if (fullTiling == nullptr) {
    return ge::GRAPH_FAILED;
  }
  FusedPropStepTilingHeader *tiling = &fullTiling->base;
  tiling->B = B;
  tiling->Bh = Bh;
  tiling->N = N;
  tiling->M = M;
  tiling->norm = norm ? 1U : 0U;
  tiling->mode = 0U;
  tiling->sysWsBytes = 0U;

  size_t *currentWorkspace = context->GetWorkspaceSizes(1);
  const uint64_t plane = static_cast<uint64_t>(N) * static_cast<uint64_t>(M);

  uint32_t KERNEL_PATH = 4U;
  size_t tilingBytes = sizeof(FusedPropStepTilingHeader);
  uint32_t vrR = 0U, vrS1 = 0U, vrS2 = 0U;

  // -----------------------------------------------------------------------
  // Regime 1: UB-Resident Direct Real Contraction (AIV_ONLY, 0 B WS)
  //   Boundary: fp16/fp32 (1e-3 contract), 8 <= N,M <= 32 (32B BlockReduceSum floor, 192 KiB UB ceiling),
  //   all B >= 1, Bh in {1, B}, norm in {False, True}.
  // -----------------------------------------------------------------------
  if (DTYPE_MODE < 2U && N >= 8U && N <= 32U && M >= 8U && M <= 32U) {
    if (!norm && N == 8U && M == 8U && Bh == 1U && B >= 1U && B <= numCoresAiv) {
      KERNEL_PATH = 1U;
      tiling->usedCores = B;
      context->SetBlockDim(B);
    } else if (norm && N == 16U && M == 32U && B >= 1U && B <= numCoresAiv) {
      KERNEL_PATH = Bh == 1U ? 11U : 12U;
      context->SetBlockDim(B);
    } else {
      KERNEL_PATH = 0U;
      const uint32_t words = FillTinyHartleyPayload(fullTiling->payload, N, M, norm);
      tilingBytes = sizeof(FusedPropStepTilingHeader) + static_cast<size_t>(words) * sizeof(uint32_t);
      const uint32_t cores = std::min(B, numCoresAiv);
      tiling->usedCores = cores;
      context->SetBlockDim(cores);
    }
    currentWorkspace[0] = 0;
  }
  // -----------------------------------------------------------------------
  // Regime 1c: Headerless UB-Resident Complex64 8x8 & 16x32 (AIV_ONLY, 0 B WS)
  // -----------------------------------------------------------------------
  else if (DTYPE_MODE == 2U && N == 8U && M == 8U && Bh == 1U && B >= 1U && B <= numCoresAiv) {
    KERNEL_PATH = 16U;
    auto *dst = reinterpret_cast<uint32_t *>(fullTiling);
    const uint32_t words = FillFast8C64Payload(dst, norm);
    tilingBytes = static_cast<size_t>(words) * sizeof(uint32_t);
    context->SetBlockDim(B);
    currentWorkspace[0] = 0;
  } else if (DTYPE_MODE == 2U && norm && Bh == 1U && N == 16U && M == 32U && B >= 1U && B <= numCoresAiv) {
    KERNEL_PATH = 17U;
    context->SetBlockDim(B);
    currentWorkspace[0] = 0;
  }
  // -----------------------------------------------------------------------
  // Regime 2: L1 Single-Plane Resident Cube 2D Real Hartley (MIX_AIC_1_2, 0 B WS)
  //   Boundary: fp16 norm=True (FP16 intermediate precision contract <= 1e-3),
  //   32 <= N,M <= 128, plane >= 2048 (<= 32 KiB plane in L1/L0), all B >= 1, Bh in {1, B}.
  // -----------------------------------------------------------------------
  else if (DTYPE_MODE == 0U && norm && N >= 32U && N <= 128U && M >= 32U && M <= 128U && plane >= 2048ULL && B >= 1U) {
    uint32_t numCoresAic = static_cast<uint32_t>(platform.GetCoreNumAic());
    if (numCoresAic == 0U) numCoresAic = 1U;
    const bool onePlane = N == 128U && M == 128U && B >= 2U && B <= numCoresAic && (Bh == 1U || Bh == B);
    KERNEL_PATH = onePlane ? (Bh == 1U ? 14U : 15U) : 2U;
    // A second group helps a single plane. Batched planes use the shorter local transform.
    const bool dualGroup = N == 128U && M == 128U && B == 1U && numCoresAic >= 2U;
    const uint32_t blocks = dualGroup ? (2U * B) : std::min<uint32_t>(B, numCoresAic);
    tiling->mode = dualGroup ? 1U : 0U;
    tiling->usedCores = blocks;
    if (!onePlane) {
      const uint32_t words = FillCubeHartleyPayload(fullTiling->payload, N, M, dualGroup);
      tilingBytes = sizeof(FusedPropStepTilingHeader) + static_cast<size_t>(words) * sizeof(uint32_t);
    }
    context->SetBlockDim(blocks);
    context->SetScheduleMode(1);
    currentWorkspace[0] = 0;
  }
  // -----------------------------------------------------------------------
  // Regime 2-F32: L1 Single-Plane Resident Native FP32 Cube 2D Real Hartley (MIX_AIC_1_2, 0 B WS)
  //   Boundary: fp32 128x128, B >= 1, Bh in {1, B}, norm in {False, True}.
  // -----------------------------------------------------------------------
  else if (DTYPE_MODE == 1U && N == 128U && M == 128U && B >= 1U && (Bh == 1U || Bh == B)) {
    uint32_t numCoresAic = static_cast<uint32_t>(platform.GetCoreNumAic());
    if (numCoresAic == 0U) numCoresAic = 1U;
    const uint32_t blocks = std::min<uint32_t>(B, numCoresAic);
    KERNEL_PATH = 18U;
    tiling->usedCores = blocks;
    context->SetBlockDim(blocks);
    context->SetScheduleMode(1);
    currentWorkspace[0] = 0;
  }
  // -----------------------------------------------------------------------
  // Regime 2-C64: L1 Single-Plane Resident FP16 Cube 2D Real Hartley (MIX_AIC_1_2, 0 B WS)
  // -----------------------------------------------------------------------
  else if (DTYPE_MODE == 2U && norm && N == 128U && M == 128U && B >= 1U && (Bh == 1U || Bh == B)) {
    uint32_t numCoresAic = static_cast<uint32_t>(platform.GetCoreNumAic());
    if (numCoresAic == 0U) numCoresAic = 1U;
    const uint32_t blocks = std::min<uint32_t>(B, numCoresAic);
    KERNEL_PATH = 19U;
    tiling->mode = (B <= numCoresAic) ? 1U : 0U;
    tiling->usedCores = blocks;
    const uint32_t words = FillC64InterleavePayload(fullTiling->payload);
    tilingBytes = sizeof(FusedPropStepTilingHeader) + static_cast<size_t>(words) * sizeof(uint32_t);
    context->SetBlockDim(blocks);
    context->SetScheduleMode(1);
    currentWorkspace[0] = 0;
  }
  // -----------------------------------------------------------------------
  // Regime 3: L2-Resident 3-Sweep 0-Transpose Vector-Radix & Factored Cube (MIX_AIC_1_2)
  //   Boundary: fp16 norm=True (FP16 intermediate precision contract <= 1e-3),
  //   N = R*S1, M = R*S2 (R,S1,S2 in {16,32}: 256..1024 sq & rect) + 2048x2048, all B >= 1, Bh in {1, B}.
  // -----------------------------------------------------------------------
  else if (DTYPE_MODE == 0U && norm && B >= 1U &&
       (MatchVectorRadixRegime(N, M, vrR, vrS1, vrS2) || (N == 2048U && M == 2048U))) {
    const bool bhOne = (Bh == 1U);
    uint32_t numCoresAic = static_cast<uint32_t>(platform.GetCoreNumAic());
    if (numCoresAic == 0U) numCoresAic = 1U;
    if (N == 2048U && M == 2048U) {
      KERNEL_PATH = bhOne ? 8U : 9U;
      FillCubeFactored2048Payload(fullTiling->payload, bhOne);
      const uint32_t idxU16 = bhOne ? 1024U : 4096U;
      tilingBytes = sizeof(FusedPropStepTilingHeader) + (4416U + idxU16) * sizeof(uint16_t);
    } else if (!bhOne && N == 1024U && M == 1024U) {
      KERNEL_PATH = 7U;
      FillCubeFactored1024BhBPayload(fullTiling->payload);
      tilingBytes = sizeof(FusedPropStepTilingHeader) + (3U * 1024U + 2U * 1024U + 2048U) * sizeof(uint16_t);
    } else {
      KERNEL_PATH = bhOne ? ((vrR == 16U) ? 3U : 5U) : ((vrR == 16U) ? 6U : 7U);
      const bool realCenter = !bhOne && B == 2U && N == 512U && M == 512U &&
                  numCoresAic >= 9U;
      const uint32_t words = FillCubeVecRadixPayload(fullTiling->payload, vrR, vrS1, vrS2, bhOne, realCenter);
      tilingBytes = sizeof(FusedPropStepTilingHeader) + static_cast<size_t>(words) * sizeof(uint32_t);
      if (realCenter) {
        numCoresAic = 9U;
      }
    }
    tiling->usedCores = numCoresAic;
    context->SetBlockDim(numCoresAic);
    context->SetScheduleMode(1);
    if (B == 1U) {
      tiling->sysWsBytes = static_cast<uint32_t>(platform.GetLibApiWorkSpaceSize());
      currentWorkspace[0] = static_cast<size_t>(plane) * sizeof(uint16_t);
    } else {
      currentWorkspace[0] = 0;
    }
  }
  // Regime 3e-F32: 512x512 Real 2D Hartley (PATH 20: norm&Bh==1 Native FP32; PATH 21: 3xFP16 Ozaki UB-Stash, 0 B WS)
  else if (DTYPE_MODE == 1U && norm && Bh == 1U && N == 512U && M == 512U && B >= 1U) {
    KERNEL_PATH = 20U;
    const uint32_t words = FillF32_512Payload(fullTiling->payload, norm);
    tilingBytes = sizeof(FusedPropStepTilingHeader) + static_cast<size_t>(words) * sizeof(uint32_t);
    uint32_t numCoresAic = static_cast<uint32_t>(platform.GetCoreNumAic());
    if (numCoresAic == 0U) numCoresAic = 1U;
    const uint32_t blocks = (B <= 2U && numCoresAic >= 16U) ? 16U : numCoresAic;
    tiling->usedCores = blocks;
    context->SetBlockDim(blocks);
    context->SetScheduleMode(1);
    currentWorkspace[0] = 0;
  } else if (DTYPE_MODE == 1U && N == 512U && M == 512U && B >= 2U && (Bh == 1U || Bh == B) &&
             platform.GetCoreNumAic() >= 16U) {
    KERNEL_PATH = 21U;
    const uint32_t words = FillF32_512_3F16Payload(fullTiling->payload);
    tilingBytes = sizeof(FusedPropStepTilingHeader) + static_cast<size_t>(words) * sizeof(uint32_t);
    tiling->usedCores = 16U;
    context->SetBlockDim(16U);
    context->SetScheduleMode(1);
    currentWorkspace[0] = 0;
  } else if (DTYPE_MODE == 1U && N == 1024U && M == 1024U && B >= 1U && (Bh == 1U || Bh == B) &&
             platform.GetCoreNumAic() >= 12U) {
    KERNEL_PATH = 22U;
    const uint32_t words = FillF32_1024Payload(fullTiling->payload);
    tilingBytes = sizeof(FusedPropStepTilingHeader) + static_cast<size_t>(words) * sizeof(uint32_t);
    uint32_t numCoresAic = static_cast<uint32_t>(platform.GetCoreNumAic());
    if (numCoresAic == 0U) numCoresAic = 1U;
    tiling->usedCores = numCoresAic;
    context->SetBlockDim(numCoresAic);
    context->SetScheduleMode(1);
    currentWorkspace[0] = 0;
  }
  // -----------------------------------------------------------------------
  // Regime 3e-C64: Specialized complex64 512x512 (norm=F FP32 / norm=T FP16) & 1024x1024 (FP32)
  // -----------------------------------------------------------------------
  else if (DTYPE_MODE == 2U && N == 512U && M == 512U && !norm && B >= 1U) {
    KERNEL_PATH = 23U;
    const uint32_t words = FillC64_512_F32Payload(fullTiling->payload, norm);
    tilingBytes = sizeof(FusedPropStepTilingHeader) + static_cast<size_t>(words) * sizeof(uint32_t);
    uint32_t numCoresAic = static_cast<uint32_t>(platform.GetCoreNumAic());
    if (numCoresAic == 0U) numCoresAic = 1U;
    const uint32_t totalSlabs = 16U * B;
    const uint32_t maxPerCore = (totalSlabs + numCoresAic - 1U) / numCoresAic;
    const uint32_t blocks = (totalSlabs + maxPerCore - 1U) / maxPerCore;
    tiling->usedCores = blocks;
    context->SetBlockDim(blocks);
    context->SetScheduleMode(1);
    currentWorkspace[0] = 0;
  } else if (DTYPE_MODE == 2U && norm && N == 512U && M == 512U && B >= 1U &&
             (Bh == 1U || Bh == B) && platform.GetCoreNumAic() >= 16U) {
    KERNEL_PATH = 24U;
    const uint32_t words = FillC64_512F16Payload(fullTiling->payload);
    tilingBytes = sizeof(FusedPropStepTilingHeader) + static_cast<size_t>(words) * sizeof(uint32_t);
    uint32_t numCoresAic = static_cast<uint32_t>(platform.GetCoreNumAic());
    tiling->usedCores = numCoresAic;
    context->SetBlockDim(numCoresAic);
    context->SetScheduleMode(1);
    currentWorkspace[0] = 0;
  } else if (DTYPE_MODE == 2U && N == 1024U && M == 1024U && B >= 1U &&
             (Bh == 1U || Bh == B) && platform.GetCoreNumAic() >= 16U) {
    KERNEL_PATH = 25U;
    const uint32_t words = FillC64_1024Payload(fullTiling->payload, norm);
    tilingBytes = sizeof(FusedPropStepTilingHeader) + static_cast<size_t>(words) * sizeof(uint32_t);
    uint32_t numCoresAic = static_cast<uint32_t>(platform.GetCoreNumAic());
    if (numCoresAic == 0U) numCoresAic = 1U;
    tiling->usedCores = numCoresAic;
    context->SetBlockDim(numCoresAic);
    context->SetScheduleMode(1);
    currentWorkspace[0] = 0;
  }
  // -----------------------------------------------------------------------
  // Regime 4: High-Precision (fp32/complex64 <= 1e-4) & Unaligned/Extreme-Aspect AIV Hierarchy
  // -----------------------------------------------------------------------
  else {
    const uint32_t payloadWords = FillGeneralPayload(fullTiling->payload, N, M);
    tilingBytes = sizeof(FusedPropStepTilingHeader) + static_cast<size_t>(payloadWords) * sizeof(uint32_t);
    if (plane <= 4096ULL) {
      KERNEL_PATH = 13U;
      tiling->mode = 0U;
      const bool peaseEligible = (plane >= 16ULL) && (N == M || (DTYPE_MODE < 2U && plane <= 2048ULL) || plane <= 1024ULL);
      const bool realPack = peaseEligible && (DTYPE_MODE < 2U) && (Bh == 1U);
      const uint32_t numLogical = realPack ? ((B + 1U) >> 1U) : B;
      uint32_t cores = std::min<uint32_t>((numLogical == 0U) ? 1U : numLogical, numCoresAiv);
      tiling->usedCores = cores;
      context->SetBlockDim(cores);
      currentWorkspace[0] = 0;
    } else {
      KERNEL_PATH = 4U;
      const bool realPack = (DTYPE_MODE < 2U && Bh == 1U);
      const uint32_t numLogical = realPack ? ((B + 1U) >> 1U) : B;
      const uint64_t slotBytes = plane * 16ULL;
      uint32_t bSlots = 1U;
      if (slotBytes <= 2ULL * 1024ULL * 1024ULL) {
        bSlots = static_cast<uint32_t>((2ULL * 1024ULL * 1024ULL) / slotBytes);
      }
      if (bSlots > numLogical) bSlots = numLogical;
      if (bSlots > 8U) bSlots = 8U;
      if (bSlots == 0U) bSlots = 1U;
      const bool keepH = (Bh == 1U && numLogical > bSlots && plane <= 262144ULL);
      const uint64_t hPlanes = keepH ? ((DTYPE_MODE == 2U) ? 2ULL : 1ULL) : 0ULL;
      tiling->mode = 1U | (bSlots << 8U) | (keepH ? 256U * 256U : 0U);
      tiling->usedCores = numCoresAiv;
      context->SetBlockDim(numCoresAiv);
      context->SetScheduleMode(1);
      tiling->sysWsBytes = static_cast<uint32_t>(platform.GetLibApiWorkSpaceSize());
      currentWorkspace[0] = static_cast<size_t>((static_cast<uint64_t>(bSlots) * 4ULL + hPlanes) * plane * 4ULL);
    }
  }

  context->GetRawTilingData()->SetDataSize(tilingBytes);
  ASCENDC_TPL_SEL_PARAM(context, DTYPE_MODE, KERNEL_PATH);
  return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context) {
  const gert::Shape *xShape = context->GetInputShape(0);
  gert::Shape *yShape = context->GetOutputShape(0);
  if (xShape != nullptr && yShape != nullptr) {
    *yShape = *xShape;
  }
  return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context) {
  context->SetOutputDataType(0, context->GetInputDataType(0));
  return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class FusedPropStep : public OpDef {
public:
  explicit FusedPropStep(const char *name) : OpDef(name) {
    this->Input("field")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_COMPLEX64})
      .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
    this->Input("h")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_COMPLEX64})
      .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
    this->Output("out")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_COMPLEX64})
      .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
    this->Attr("norm").AttrType(OPTIONAL).Bool();
    this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
    this->AICore()
      .SetTiling(optiling::TilingFunc)
      .AddConfig("ascend910b");
  }
};
OP_ADD(FusedPropStep);
}  // namespace ops
