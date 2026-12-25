// Kernel侧核函数实现 - v17 High-Performance Generalized FusedPropStep
// Supports DTYPE_MODE: 0=float16, 1=float32, 2=complex64; B in [1,256]; N,M in [2,8192] pow2; Bh in {1,B}; norm in {0,1}.
// General KERNEL_PATH == 4 engines:
//   - Mode 0 (plane <= 4096): Pease constant-geometry plane-batched 2D FFT + 2-real-batch H_even packing (0 B WS)
//   - Mode 2 (square complex64, 64 <= N <= 2048): Zero-workspace parallel in-place 2D FFT across all 40 AIVs (0 B WS)
//   - Mode 1 (general > 4096): Multi-batch parallel workspace 2D FFT + real-pair H_even packing + rect 1024-Gather transpose
#include "kernel_operator.h"

namespace matmul {
__aicore__ inline void clearWorkspace(GM_ADDR) {
  AscendC::SetAtomicNone();
  if ASCEND_IS_AIC {
    AscendC::SetMaskNorm();
    AscendC::SetLoadDataBoundary(uint64_t(0));
    AscendC::SetLoadDataPaddingValue(uint64_t(0));
  }
}
}  // namespace matmul

#include "fused_prop_step_tiling.h"
#include "tiling_key_fused_prop_step.h"
#include "fps_tiny.h"
#include "fps_tiny_c64.h"
#include "fps_cube128.h"
#include "fps_cube128_f32.h"
#include "fps_cube128_c64.h"
#include "fps_cube_factored.h"
#include "fps_f32_512.h"
#include "fps_f32_1024.h"
#include "fps_c64_512_f32.h"
#include "fps_c64_512_f16.h"
#include "fps_c64_1024_f32.h"

using namespace AscendC;

namespace {

constexpr uint32_t UB_TOTAL_BYTES = 190 * 1024;
constexpr uint32_t FFT_CHUNK = 256;

__aicore__ inline uint32_t Log2Pow2(uint32_t x) {
  uint32_t p = 0;
  while (x > 1U) {
    x >>= 1U;
    ++p;
  }
  return p;
}

__aicore__ inline uint32_t BitRevDev(uint32_t x, uint32_t bits) {
  uint32_t r = 0;
  for (uint32_t i = 0; i < bits; ++i) {
    r = (r << 1U) | (x & 1U);
    x >>= 1U;
  }
  return r;
}

__aicore__ inline uint32_t PeasePostPos(uint32_t f, uint32_t p) {
  const uint32_t br = BitRevDev(f, p);
  return ((br & 1U) << (p - 1U)) | (br >> 1U);
}

__aicore__ inline void LoadFloatVec(const LocalTensor<float> &dst,
                  const GlobalTensor<float> &src,
                  uint64_t offset, uint32_t len) {
  if (len >= 8U) {
    DataCopy(dst, src[offset], len);
  } else {
    DataCopyExtParams cp{1, static_cast<uint32_t>(len * 4U), 0, 0, 0};
    DataCopyPadExtParams<float> pp{false, 0, 0, 0};
    DataCopyPad(dst, src[offset], cp, pp);
  }
}

__aicore__ inline void StoreFloatVec(const GlobalTensor<float> &dst,
                   uint64_t offset,
                   const LocalTensor<float> &src,
                   uint32_t len) {
  if (len >= 8U) {
    DataCopy(dst[offset], src, len);
  } else {
    DataCopyExtParams cp{1, static_cast<uint32_t>(len * 4U), 0, 0, 0};
    DataCopyPad(dst[offset], src, cp);
  }
}

__aicore__ inline void LoadHalfVec(const LocalTensor<half> &dst,
                   const GlobalTensor<half> &src,
                   uint64_t offset, uint32_t len) {
  if (len >= 16U) {
    DataCopy(dst, src[offset], len);
  } else {
    DataCopyExtParams cp{1, static_cast<uint32_t>(len * 2U), 0, 0, 0};
    DataCopyPadExtParams<half> pp{false, 0, 0, 0};
    DataCopyPad(dst, src[offset], cp, pp);
  }
}

__aicore__ inline void StoreHalfVec(const GlobalTensor<half> &dst,
                  uint64_t offset,
                  const LocalTensor<half> &src,
                  uint32_t len) {
  if (len >= 16U) {
    DataCopy(dst[offset], src, len);
  } else {
    DataCopyExtParams cp{1, static_cast<uint32_t>(len * 2U), 0, 0, 0};
    DataCopyPad(dst[offset], src, cp);
  }
}

// Loads exact IEEE-754 FP64-derived twiddles from host payload (wordOff updated in-place).
__aicore__ inline uint32_t LoadTwiddlesFromPayload(const LocalTensor<float> &twCos,
                           const LocalTensor<float> &twSin,
                           const LocalTensor<float> &stage,
                           const GlobalTensor<float> &tblGm,
                           uint32_t wordOff,
                           uint32_t L,
                           uint32_t maxPackCap) {
  SetFlag<HardEvent::V_MTE2>(0);
  WaitFlag<HardEvent::V_MTE2>(0);
  if (L <= 512U) {
    const uint32_t stride = (L < 8U) ? 8U : L;
    const uint32_t copyLen = (maxPackCap == 0U) ? (((L >> 1U) < 8U) ? 8U : (L >> 1U)) : stride;
    DataCopy(twCos, tblGm[wordOff], copyLen);
    DataCopy(twSin, tblGm[wordOff + stride], copyLen);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    return wordOff + 2U * stride;
  }
  const uint32_t oct = L >> 3U;
  const uint32_t stride = oct + 8U;
  DataCopy(stage[0], tblGm[wordOff], stride);
  DataCopy(stage[stride], tblGm[wordOff + stride], stride);
  SetFlag<HardEvent::MTE2_S>(0);
  WaitFlag<HardEvent::MTE2_S>(0);
  for (uint32_t k = 0U; k <= oct; ++k) {
    const float c = stage.GetValue(k);
    const float s = stage.GetValue(stride + k);
    twCos.SetValue(k, c);
    twSin.SetValue(k, s);
    twCos.SetValue(2U * oct - k, s);
    twSin.SetValue(2U * oct - k, c);
    if (k > 0U) {
      twCos.SetValue(2U * oct + k, -s);
      twSin.SetValue(2U * oct + k, c);
      twCos.SetValue(4U * oct - k, -c);
      twSin.SetValue(4U * oct - k, s);
    }
  }
  if (L <= maxPackCap && L >= 16U) {
    uint32_t off = L >> 1U;
    for (uint32_t s = 1U; ; ++s) {
      uint32_t q = L >> (s + 1U);
      if (q < 8U) break;
      uint32_t m = 1U << s;
      for (uint32_t k = 0U; k < q; ++k) {
        twCos.SetValue(off + k, twCos.GetValue(k * m));
        twSin.SetValue(off + k, twSin.GetValue(k * m));
      }
      off += q;
    }
  }
  PipeBarrier<PIPE_ALL>();
  return wordOff + 2U * stride;
}

struct GatherTables {
  LocalTensor<uint32_t> idxU1, idxV1, idxU2, idxV2, idxU4, idxV4;
  LocalTensor<uint32_t> idxInterleave;
  LocalTensor<float> wC2, wS2, wC4, wS4;
};

__aicore__ inline void InitGatherTables(const LocalTensor<float> &idxBaseF,
                    const LocalTensor<float> &wSmallBase,
                    GatherTables &gt) {
  LocalTensor<uint32_t> idxBase = idxBaseF.ReinterpretCast<uint32_t>();
  gt.idxU1 = idxBase[0 * FFT_CHUNK];
  gt.idxV1 = idxBase[1 * FFT_CHUNK];
  gt.idxU2 = idxBase[2 * FFT_CHUNK];
  gt.idxV2 = idxBase[3 * FFT_CHUNK];
  gt.idxU4 = idxBase[4 * FFT_CHUNK];
  gt.idxV4 = idxBase[5 * FFT_CHUNK];
  gt.idxInterleave = idxBase[6 * FFT_CHUNK];  // 512 uint32

  gt.wC2 = wSmallBase[0 * FFT_CHUNK];
  gt.wS2 = wSmallBase[1 * FFT_CHUNK];
  gt.wC4 = wSmallBase[2 * FFT_CHUNK];
  gt.wS4 = wSmallBase[3 * FFT_CHUNK];

  constexpr float INV_SQRT2 = 0.70710678118654752440f;
  const float c4[4] = {1.0f, INV_SQRT2, 0.0f, -INV_SQRT2};
  const float s4[4] = {0.0f, INV_SQRT2, 1.0f,  INV_SQRT2};

  for (uint32_t i = 0; i < FFT_CHUNK; ++i) {
    gt.idxU1.SetValue(i, (2U * i) * 4U);
    gt.idxV1.SetValue(i, (2U * i + 1U) * 4U);

    uint32_t u2 = ((i >> 1U) * 4U) + (i & 1U);
    gt.idxU2.SetValue(i, u2 * 4U);
    gt.idxV2.SetValue(i, (u2 + 2U) * 4U);

    uint32_t u4 = ((i >> 2U) * 8U) + (i & 3U);
    gt.idxU4.SetValue(i, u4 * 4U);
    gt.idxV4.SetValue(i, (u4 + 4U) * 4U);

    gt.idxInterleave.SetValue(2U * i, i * 4U);
    gt.idxInterleave.SetValue(2U * i + 1U, (FFT_CHUNK + i) * 4U);

    gt.wC2.SetValue(i, (i & 1U) ? 0.0f : 1.0f);
    gt.wS2.SetValue(i, (i & 1U) ? 1.0f : 0.0f);

    gt.wC4.SetValue(i, c4[i & 3U]);
    gt.wS4.SetValue(i, s4[i & 3U]);
  }
  PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void InitPease1DTables(const LocalTensor<float> &idxBaseF,
                     GatherTables &gt,
                     LocalTensor<uint32_t> &idxStepBase,
                     LocalTensor<uint32_t> &idxTwCur) {
  LocalTensor<uint32_t> idxBase = idxBaseF.ReinterpretCast<uint32_t>();
  gt.idxU1 = idxBase[0 * FFT_CHUNK];
  gt.idxV1 = idxBase[1 * FFT_CHUNK];
  gt.idxInterleave = idxBase[2 * FFT_CHUNK];  // 512 uint32
  idxStepBase = idxBase[4 * FFT_CHUNK];       // 256 uint32
  idxTwCur = idxBase[5 * FFT_CHUNK];          // 256 uint32
  for (uint32_t i = 0U; i < FFT_CHUNK; ++i) {
    gt.idxU1.SetValue(i, (2U * i) * 4U);
    gt.idxV1.SetValue(i, (2U * i + 1U) * 4U);
    gt.idxInterleave.SetValue(2U * i, i * 4U);
    gt.idxInterleave.SetValue(2U * i + 1U, (FFT_CHUNK + i) * 4U);
    idxStepBase.SetValue(i, i * 4U);
  }
  PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void BuildPeaseBitRev1024(const LocalTensor<uint32_t> &bitRevIdx, uint32_t L) {
  if (L < 16U) return;
  const uint32_t b = Log2Pow2(L) - 1U;
  const uint32_t halfL = L >> 1U;
  const uint32_t len = (halfL < 1024U) ? halfL : 1024U;
  LocalTensor<int32_t> brI = bitRevIdx.ReinterpretCast<int32_t>();
  if (len <= 64U) {
    for (uint32_t v = 0U; v < len; ++v) {
      brI.SetValue(v, static_cast<int32_t>(BitRevDev(v, b) * 4U));
    }
    PipeBarrier<PIPE_ALL>();
  } else {
    const uint32_t shiftTop = b - 6U;
    for (uint32_t lo = 0U; lo < 64U; ++lo) {
      brI.SetValue(lo, static_cast<int32_t>((BitRevDev(lo, 6U) << shiftTop) * 4U));
    }
    PipeBarrier<PIPE_ALL>();
    const uint32_t numHi = len / 64U;
    for (uint32_t hi = 1U; hi < numHi; ++hi) {
      const int32_t addBytes = static_cast<int32_t>(BitRevDev(hi, shiftTop) * 4U);
      Adds(brI[hi * 64U], brI[0], addBytes, 64U);
    }
    PipeBarrier<PIPE_V>();
  }
}

// Full-SIMD Pease Constant-Geometry 1D FFT for L in [16, 8192]:
// Every stage executes on 256-float chunks (zero short-vector butterflies, zero scalar twiddle loops!).
__aicore__ inline void PeaseFft1D(const LocalTensor<float> &aRe,
                  const LocalTensor<float> &aIm,
                  const LocalTensor<float> &bRe,
                  const LocalTensor<float> &bIm,
                  const LocalTensor<float> &twCos,
                  const LocalTensor<float> &twSin,
                  const LocalTensor<uint32_t> &bitRevIdx,
                  const LocalTensor<float> &sc,
                  const LocalTensor<uint32_t> &idxInterleave,
                  const LocalTensor<uint32_t> &idxStepBase,
                  const LocalTensor<uint32_t> &idxTwCur,
                  uint32_t L,
                  bool inverse) {
  const uint32_t p = Log2Pow2(L);
  const uint32_t halfL = L >> 1U;
  const uint32_t chunkLen = (halfL < FFT_CHUNK) ? halfL : FFT_CHUNK;

  LocalTensor<float> t0Re = sc[0 * FFT_CHUNK];
  LocalTensor<float> t1Re = sc[1 * FFT_CHUNK];
  LocalTensor<float> t0Im = sc[2 * FFT_CHUNK];
  LocalTensor<float> t1Im = sc[3 * FFT_CHUNK];
  LocalTensor<float> u1   = sc[4 * FFT_CHUNK];
  LocalTensor<float> u2   = sc[5 * FFT_CHUNK];
  LocalTensor<float> u3   = sc[6 * FFT_CHUNK];
  LocalTensor<float> u4   = sc[7 * FFT_CHUNK];
  LocalTensor<float> wC   = sc[8 * FFT_CHUNK];
  LocalTensor<float> wS   = sc[9 * FFT_CHUNK];

  bool flip = false;
  for (uint32_t s = 0U; s + 1U < p; ++s) {
    const LocalTensor<float> &inRe  = flip ? bRe : aRe;
    const LocalTensor<float> &inIm  = flip ? bIm : aIm;
    const LocalTensor<float> &outRe = flip ? aRe : bRe;
    const LocalTensor<float> &outIm = flip ? aIm : bIm;

    if (s >= 1U && s < 8U) {
      const uint16_t mask16 = static_cast<uint16_t>(~(((1U << s) - 1U) * 4U));
      LocalTensor<uint16_t> maskU16 = u1.ReinterpretCast<uint16_t>();
      LocalTensor<uint16_t> baseU16 = idxStepBase.ReinterpretCast<uint16_t>();
      LocalTensor<uint16_t> curU16  = idxTwCur.ReinterpretCast<uint16_t>();
      Duplicate(maskU16, mask16, chunkLen * 2U);
      PipeBarrier<PIPE_V>();
      And(curU16, baseU16, maskU16, chunkLen * 2U);
      PipeBarrier<PIPE_V>();
    }

    for (uint32_t k0 = 0U; k0 < halfL; k0 += FFT_CHUNK) {
      Add(t0Re, inRe[k0], inRe[halfL + k0], chunkLen);
      Add(t0Im, inIm[k0], inIm[halfL + k0], chunkLen);
      Sub(t1Re, inRe[k0], inRe[halfL + k0], chunkLen);
      Sub(t1Im, inIm[k0], inIm[halfL + k0], chunkLen);

      if (s < 8U) {
        if (s > 0U) {
          Gather(wC, twCos[k0], idxTwCur, 0U, chunkLen);
          Gather(wS, twSin[k0], idxTwCur, 0U, chunkLen);
        }
        PipeBarrier<PIPE_V>();
        const LocalTensor<float> curWC = (s == 0U) ? twCos[k0] : wC;
        const LocalTensor<float> curWS = (s == 0U) ? twSin[k0] : wS;
        Mul(u1, t1Re, curWC, chunkLen);
        Mul(u2, t1Im, curWS, chunkLen);
        Mul(u3, t1Im, curWC, chunkLen);
        Mul(u4, t1Re, curWS, chunkLen);
      } else {
        const uint32_t twIdx = k0 & ~((1U << s) - 1U);
        const float c  = twCos.GetValue(twIdx);
        const float sn = twSin.GetValue(twIdx);
        PipeBarrier<PIPE_V>();
        Muls(u1, t1Re, c,  chunkLen);
        Muls(u2, t1Im, sn, chunkLen);
        Muls(u3, t1Im, c,  chunkLen);
        Muls(u4, t1Re, sn, chunkLen);
      }
      PipeBarrier<PIPE_V>();
      if (inverse) {
        Sub(t1Re, u1, u2, chunkLen);
        Add(t1Im, u3, u4, chunkLen);
      } else {
        Add(t1Re, u1, u2, chunkLen);
        Sub(t1Im, u3, u4, chunkLen);
      }
      PipeBarrier<PIPE_V>();
      Gather(outRe[2U * k0], t0Re, idxInterleave, 0U, 2U * chunkLen);
      Gather(outIm[2U * k0], t0Im, idxInterleave, 0U, 2U * chunkLen);
      PipeBarrier<PIPE_V>();
    }
    flip = !flip;
  }

  // Final stage s = p - 1 (twiddle == 1) + (p - 1)-bit reversal on [0..halfL-1] and [halfL..L-1]
  if (flip) {
    Add(aRe[0],     bRe[0], bRe[halfL], halfL);
    Add(aIm[0],     bIm[0], bIm[halfL], halfL);
    Sub(aRe[halfL], bRe[0], bRe[halfL], halfL);
    Sub(aIm[halfL], bIm[0], bIm[halfL], halfL);
    PipeBarrier<PIPE_V>();
    DataCopy(bRe, aRe, L);
    DataCopy(bIm, aIm, L);
    PipeBarrier<PIPE_V>();
  } else {
    Add(bRe[0],     aRe[0], aRe[halfL], halfL);
    Add(bIm[0],     aIm[0], aIm[halfL], halfL);
    Sub(bRe[halfL], aRe[0], aRe[halfL], halfL);
    Sub(bIm[halfL], aIm[0], aIm[halfL], halfL);
    PipeBarrier<PIPE_V>();
  }

  if (halfL <= 1024U) {
    Gather(aRe[0],     bRe[0],     bitRevIdx, 0U, halfL);
    Gather(aRe[halfL], bRe[halfL], bitRevIdx, 0U, halfL);
    Gather(aIm[0],     bIm[0],     bitRevIdx, 0U, halfL);
    Gather(aIm[halfL], bIm[halfL], bitRevIdx, 0U, halfL);
    PipeBarrier<PIPE_V>();
  } else {
    const uint32_t numQ = halfL / 1024U;
    const uint32_t qBits = (numQ == 2U) ? 1U : 2U;
    LocalTensor<int32_t> tmpIdxI  = sc[0].ReinterpretCast<int32_t>();
    LocalTensor<uint32_t> tmpIdxU = sc[0].ReinterpretCast<uint32_t>();
    LocalTensor<int32_t> baseIdxI = bitRevIdx.ReinterpretCast<int32_t>();
    Gather(aRe[0],     bRe[0],     bitRevIdx, 0U, 1024U);
    Gather(aRe[halfL], bRe[halfL], bitRevIdx, 0U, 1024U);
    Gather(aIm[0],     bIm[0],     bitRevIdx, 0U, 1024U);
    Gather(aIm[halfL], bIm[halfL], bitRevIdx, 0U, 1024U);
    for (uint32_t q = 1U; q < numQ; ++q) {
      const int32_t qAddBytes = static_cast<int32_t>(BitRevDev(q, qBits) * 4U);
      Adds(tmpIdxI, baseIdxI, qAddBytes, 1024U);
      PipeBarrier<PIPE_V>();
      const uint32_t dstOff = q * 1024U;
      Gather(aRe[dstOff],         bRe[0],     tmpIdxU, 0U, 1024U);
      Gather(aRe[halfL + dstOff], bRe[halfL], tmpIdxU, 0U, 1024U);
      Gather(aIm[dstOff],         bIm[0],     tmpIdxU, 0U, 1024U);
      Gather(aIm[halfL + dstOff], bIm[halfL], tmpIdxU, 0U, 1024U);
      PipeBarrier<PIPE_V>();
    }
  }
}

// Fully vectorized Stockham DIF 1D FFT for L >= 16 (scalar fallback for L = 2, 4, 8 when unbatched).
__aicore__ inline void Fft1D(const LocalTensor<float> &aRe,
               const LocalTensor<float> &aIm,
               const LocalTensor<float> &bRe,
               const LocalTensor<float> &bIm,
               const LocalTensor<float> &twCos,
               const LocalTensor<float> &twSin,
               const LocalTensor<float> &sc,
               const GatherTables &gt,
               uint32_t L,
               uint32_t maxPackCap,
               bool inverse) {
  const uint32_t p = Log2Pow2(L);
  const uint32_t halfL = L >> 1U;
  LocalTensor<float> dRe = sc[0 * FFT_CHUNK];
  LocalTensor<float> dIm = sc[1 * FFT_CHUNK];
  LocalTensor<float> t1  = sc[2 * FFT_CHUNK];
  LocalTensor<float> t2  = sc[3 * FFT_CHUNK];
  LocalTensor<float> t3  = sc[4 * FFT_CHUNK];
  LocalTensor<float> t4  = sc[5 * FFT_CHUNK];
  LocalTensor<float> wC  = sc[6 * FFT_CHUNK];
  LocalTensor<float> wS  = sc[7 * FFT_CHUNK];

  bool flip = false;
  uint32_t packOff = 0U;
  const bool packed = (L <= maxPackCap);

  for (uint32_t s = 0; s < p; ++s) {
    const uint32_t m = 1U << s;
    const uint32_t q = L >> (s + 1U);
    const LocalTensor<float> &inRe  = flip ? bRe : aRe;
    const LocalTensor<float> &inIm  = flip ? bIm : aIm;
    const LocalTensor<float> &outRe = flip ? aRe : bRe;
    const LocalTensor<float> &outIm = flip ? aIm : bIm;

    if (q >= 8U) {
      for (uint32_t k0 = 0; k0 < q; k0 += FFT_CHUNK) {
        uint32_t len = (q - k0 < FFT_CHUNK) ? (q - k0) : FFT_CHUNK;
        bool useDirectTw = (m == 1U || packed);
        uint32_t twBase = (m == 1U) ? k0 : (packOff + k0);
        if (!useDirectTw) {
          PipeBarrier<PIPE_ALL>();
          for (uint32_t t = 0; t < len; ++t) {
            uint32_t idx = (k0 + t) * m;
            wC.SetValue(t, twCos.GetValue(idx));
            wS.SetValue(t, twSin.GetValue(idx));
          }
          PipeBarrier<PIPE_ALL>();
        }
        const LocalTensor<float> curWC = useDirectTw ? twCos[twBase] : wC;
        const LocalTensor<float> curWS = useDirectTw ? twSin[twBase] : wS;

        for (uint32_t j = 0; j < m; ++j) {
          uint32_t offU = 2U * j * q + k0;
          uint32_t offV = (2U * j + 1U) * q + k0;
          uint32_t offO0 = j * q + k0;
          uint32_t offO1 = (j + m) * q + k0;
          Add(outRe[offO0], inRe[offU], inRe[offV], len);
          Add(outIm[offO0], inIm[offU], inIm[offV], len);
          Sub(dRe, inRe[offU], inRe[offV], len);
          Sub(dIm, inIm[offU], inIm[offV], len);
          PipeBarrier<PIPE_V>();
          Mul(t1, dRe, curWC, len);
          Mul(t2, dIm, curWS, len);
          Mul(t3, dIm, curWC, len);
          Mul(t4, dRe, curWS, len);
          PipeBarrier<PIPE_V>();
          if (inverse) {
            Sub(outRe[offO1], t1, t2, len);
            Add(outIm[offO1], t3, t4, len);
          } else {
            Add(outRe[offO1], t1, t2, len);
            Sub(outIm[offO1], t3, t4, len);
          }
          PipeBarrier<PIPE_V>();
        }
      }
      packOff += q;
    } else if (L >= 16U) {
      if (q == 1U) {
        for (uint32_t t0 = 0; t0 < halfL; t0 += FFT_CHUNK) {
          uint32_t len = (halfL - t0 < FFT_CHUNK) ? (halfL - t0) : FFT_CHUNK;
          Gather(t1, inRe[2U * t0], gt.idxU1, 0U, len);
          Gather(t2, inRe[2U * t0], gt.idxV1, 0U, len);
          Gather(t3, inIm[2U * t0], gt.idxU1, 0U, len);
          Gather(t4, inIm[2U * t0], gt.idxV1, 0U, len);
          PipeBarrier<PIPE_V>();
          Add(outRe[t0], t1, t2, len);
          Sub(outRe[halfL + t0], t1, t2, len);
          Add(outIm[t0], t3, t4, len);
          Sub(outIm[halfL + t0], t3, t4, len);
          PipeBarrier<PIPE_V>();
        }
      } else {
        const LocalTensor<uint32_t> &iU = (q == 4U) ? gt.idxU4 : gt.idxU2;
        const LocalTensor<uint32_t> &iV = (q == 4U) ? gt.idxV4 : gt.idxV2;
        const LocalTensor<float> &cW    = (q == 4U) ? gt.wC4 : gt.wC2;
        const LocalTensor<float> &sW    = (q == 4U) ? gt.wS4 : gt.wS2;
        for (uint32_t t0 = 0; t0 < halfL; t0 += FFT_CHUNK) {
          uint32_t len = (halfL - t0 < FFT_CHUNK) ? (halfL - t0) : FFT_CHUNK;
          Gather(t1, inRe[2U * t0], iU, 0U, len);
          Gather(t2, inRe[2U * t0], iV, 0U, len);
          Gather(t3, inIm[2U * t0], iU, 0U, len);
          Gather(t4, inIm[2U * t0], iV, 0U, len);
          PipeBarrier<PIPE_V>();
          Add(outRe[t0], t1, t2, len);
          Add(outIm[t0], t3, t4, len);
          Sub(dRe, t1, t2, len);
          Sub(dIm, t3, t4, len);
          PipeBarrier<PIPE_V>();
          Mul(t1, dRe, cW, len);
          Mul(t2, dIm, sW, len);
          Mul(t3, dIm, cW, len);
          Mul(t4, dRe, sW, len);
          PipeBarrier<PIPE_V>();
          if (inverse) {
            Sub(outRe[halfL + t0], t1, t2, len);
            Add(outIm[halfL + t0], t3, t4, len);
          } else {
            Add(outRe[halfL + t0], t1, t2, len);
            Sub(outIm[halfL + t0], t3, t4, len);
          }
          PipeBarrier<PIPE_V>();
        }
      }
    } else {
      PipeBarrier<PIPE_ALL>();
      for (uint32_t j = 0; j < m; ++j) {
        uint32_t baseU = 2U * j * q;
        uint32_t baseV = (2U * j + 1U) * q;
        uint32_t baseO0 = j * q;
        uint32_t baseO1 = (j + m) * q;
        for (uint32_t k = 0; k < q; ++k) {
          float ur = inRe.GetValue(baseU + k);
          float ui = inIm.GetValue(baseU + k);
          float vr = inRe.GetValue(baseV + k);
          float vi = inIm.GetValue(baseV + k);
          outRe.SetValue(baseO0 + k, ur + vr);
          outIm.SetValue(baseO0 + k, ui + vi);
          float dr = ur - vr;
          float di = ui - vi;
          float c = twCos.GetValue(k * m);
          float sn = twSin.GetValue(k * m);
          if (inverse) {
            outRe.SetValue(baseO1 + k, dr * c - di * sn);
            outIm.SetValue(baseO1 + k, di * c + dr * sn);
          } else {
            outRe.SetValue(baseO1 + k, dr * c + di * sn);
            outIm.SetValue(baseO1 + k, di * c - dr * sn);
          }
        }
      }
      PipeBarrier<PIPE_ALL>();
    }
    flip = !flip;
  }

  if (flip) {
    if (L >= 8U) {
      DataCopy(aRe, bRe, L);
      DataCopy(aIm, bIm, L);
      PipeBarrier<PIPE_V>();
    } else {
      PipeBarrier<PIPE_ALL>();
      for (uint32_t i = 0; i < L; ++i) {
        aRe.SetValue(i, bRe.GetValue(i));
        aIm.SetValue(i, bIm.GetValue(i));
      }
      PipeBarrier<PIPE_ALL>();
    }
  }
}

// Batched small-L (L in {2, 4, 8}) FFT on 256 contiguous elements = (256/L) lines of length L!
__aicore__ inline void FftBatch256Small(const LocalTensor<float> &aRe,
                    const LocalTensor<float> &aIm,
                    const LocalTensor<float> &bRe,
                    const LocalTensor<float> &bIm,
                    const LocalTensor<float> &sc,
                    const LocalTensor<uint32_t> &idxToColMajor,
                    const LocalTensor<uint32_t> &idxToRowMajor,
                    uint32_t L,
                    bool inverse) {
  // Transpose [G, L] -> [L, G] (256 floats)
  Gather(bRe, aRe, idxToColMajor, 0U, 256U);
  Gather(bIm, aIm, idxToColMajor, 0U, 256U);
  PipeBarrier<PIPE_V>();

  if (L == 2U) {
    // [2, 128]
    Add(aRe[0],   bRe[0], bRe[128], 128U);
    Add(aIm[0],   bIm[0], bIm[128], 128U);
    Sub(aRe[128], bRe[0], bRe[128], 128U);
    Sub(aIm[128], bIm[0], bIm[128], 128U);
    PipeBarrier<PIPE_V>();
  } else if (L == 4U) {
    // [4, 64] — zero Muls!
    LocalTensor<float> s0r = sc[0 * 64];
    LocalTensor<float> s0i = sc[1 * 64];
    LocalTensor<float> d0r = sc[2 * 64];
    LocalTensor<float> d0i = sc[3 * 64];
    LocalTensor<float> s1r = sc[4 * 64];
    LocalTensor<float> s1i = sc[5 * 64];
    LocalTensor<float> d1r = sc[6 * 64];
    LocalTensor<float> d1i = sc[7 * 64];
    Add(s0r, bRe[0],  bRe[128], 64U);
    Add(s0i, bIm[0],  bIm[128], 64U);
    Sub(d0r, bRe[0],  bRe[128], 64U);
    Sub(d0i, bIm[0],  bIm[128], 64U);
    Add(s1r, bRe[64], bRe[192], 64U);
    Add(s1i, bIm[64], bIm[192], 64U);
    Sub(d1r, bRe[64], bRe[192], 64U);
    Sub(d1i, bIm[64], bIm[192], 64U);
    PipeBarrier<PIPE_V>();
    Add(aRe[0],   s0r, s1r, 64U);
    Add(aIm[0],   s0i, s1i, 64U);
    Sub(aRe[128], s0r, s1r, 64U);
    Sub(aIm[128], s0i, s1i, 64U);
    if (inverse) {
      Sub(aRe[64],  d0r, d1i, 64U);
      Add(aIm[64],  d0i, d1r, 64U);
      Add(aRe[192], d0r, d1i, 64U);
      Sub(aIm[192], d0i, d1r, 64U);
    } else {
      Add(aRe[64],  d0r, d1i, 64U);
      Sub(aIm[64],  d0i, d1r, 64U);
      Sub(aRe[192], d0r, d1i, 64U);
      Add(aIm[192], d0i, d1r, 64U);
    }
    PipeBarrier<PIPE_V>();
  } else {
    // L == 8: [8, 32] Radix-2 DIT unrolled (32 floats = 128B per row!)
    constexpr float INV_SQRT2 = 0.70710678118654752440f;
    // Bit-reversal of 8: (0, 4, 2, 6, 1, 5, 3, 7)
    const uint32_t br8[8] = {0U, 4U, 2U, 6U, 1U, 5U, 3U, 7U};
    for (uint32_t r = 0U; r < 8U; ++r) {
      DataCopy(aRe[r * 32U], bRe[br8[r] * 32U], 32U);
      DataCopy(aIm[r * 32U], bIm[br8[r] * 32U], 32U);
    }
    PipeBarrier<PIPE_V>();
    // Stage 1 (span 2)
    for (uint32_t g = 0U; g < 4U; ++g) {
      uint32_t u = (2U * g) * 32U, v = (2U * g + 1U) * 32U;
      Add(bRe[u], aRe[u], aRe[v], 32U);
      Add(bIm[u], aIm[u], aIm[v], 32U);
      Sub(bRe[v], aRe[u], aRe[v], 32U);
      Sub(bIm[v], aIm[u], aIm[v], 32U);
    }
    PipeBarrier<PIPE_V>();
    // Stage 2 (span 4)
    for (uint32_t g = 0U; g < 2U; ++g) {
      uint32_t b0 = (4U * g + 0U) * 32U, b1 = (4U * g + 1U) * 32U;
      uint32_t b2 = (4U * g + 2U) * 32U, b3 = (4U * g + 3U) * 32U;
      Add(aRe[b0], bRe[b0], bRe[b2], 32U);
      Add(aIm[b0], bIm[b0], bIm[b2], 32U);
      Sub(aRe[b2], bRe[b0], bRe[b2], 32U);
      Sub(aIm[b2], bIm[b0], bIm[b2], 32U);
      if (inverse) {
        Sub(aRe[b1], bRe[b1], bIm[b3], 32U);
        Add(aIm[b1], bIm[b1], bRe[b3], 32U);
        Add(aRe[b3], bRe[b1], bIm[b3], 32U);
        Sub(aIm[b3], bIm[b1], bRe[b3], 32U);
      } else {
        Add(aRe[b1], bRe[b1], bIm[b3], 32U);
        Sub(aIm[b1], bIm[b1], bRe[b3], 32U);
        Sub(aRe[b3], bRe[b1], bIm[b3], 32U);
        Add(aIm[b3], bIm[b1], bRe[b3], 32U);
      }
    }
    PipeBarrier<PIPE_V>();
    // Stage 3 (span 8): k = 0, 1, 2, 3
    Add(bRe[0 * 32], aRe[0 * 32], aRe[4 * 32], 32U);
    Add(bIm[0 * 32], aIm[0 * 32], aIm[4 * 32], 32U);
    Sub(bRe[4 * 32], aRe[0 * 32], aRe[4 * 32], 32U);
    Sub(bIm[4 * 32], aIm[0 * 32], aIm[4 * 32], 32U);
    if (inverse) {
      Sub(bRe[2 * 32], aRe[2 * 32], aIm[6 * 32], 32U);
      Add(bIm[2 * 32], aIm[2 * 32], aRe[6 * 32], 32U);
      Add(bRe[6 * 32], aRe[2 * 32], aIm[6 * 32], 32U);
      Sub(bIm[6 * 32], aIm[2 * 32], aRe[6 * 32], 32U);

      Sub(sc[0],  aRe[5 * 32], aIm[5 * 32], 32U);
      Add(sc[32], aIm[5 * 32], aRe[5 * 32], 32U);
      Add(sc[64], aRe[7 * 32], aIm[7 * 32], 32U);
      Sub(sc[96], aIm[7 * 32], aRe[7 * 32], 32U);
      PipeBarrier<PIPE_V>();
      Muls(sc[0],  sc[0],  INV_SQRT2, 64U);
      Muls(sc[64], sc[64], -INV_SQRT2, 64U);
    } else {
      Add(bRe[2 * 32], aRe[2 * 32], aIm[6 * 32], 32U);
      Sub(bIm[2 * 32], aIm[2 * 32], aRe[6 * 32], 32U);
      Sub(bRe[6 * 32], aRe[2 * 32], aIm[6 * 32], 32U);
      Add(bIm[6 * 32], aIm[2 * 32], aRe[6 * 32], 32U);

      Add(sc[0],  aRe[5 * 32], aIm[5 * 32], 32U);
      Sub(sc[32], aIm[5 * 32], aRe[5 * 32], 32U);
      Sub(sc[64], aRe[7 * 32], aIm[7 * 32], 32U);
      Add(sc[96], aIm[7 * 32], aRe[7 * 32], 32U);
      PipeBarrier<PIPE_V>();
      Muls(sc[0],  sc[0],  INV_SQRT2, 64U);
      Muls(sc[64], sc[64], -INV_SQRT2, 64U);
    }
    PipeBarrier<PIPE_V>();
    Add(bRe[1 * 32], aRe[1 * 32], sc[0], 32U);
    Add(bIm[1 * 32], aIm[1 * 32], sc[32], 32U);
    Sub(bRe[5 * 32], aRe[1 * 32], sc[0], 32U);
    Sub(bIm[5 * 32], aIm[1 * 32], sc[32], 32U);
    Add(bRe[3 * 32], aRe[3 * 32], sc[64], 32U);
    Add(bIm[3 * 32], aIm[3 * 32], sc[96], 32U);
    Sub(bRe[7 * 32], aRe[3 * 32], sc[64], 32U);
    Sub(bIm[7 * 32], aIm[3 * 32], sc[96], 32U);
    PipeBarrier<PIPE_V>();
    Gather(aRe, bRe, idxToRowMajor, 0U, 256U);
    Gather(aIm, bIm, idxToRowMajor, 0U, 256U);
    PipeBarrier<PIPE_V>();
    return;
  }

  // Transpose [L, G] -> [G, L] (256 floats)
  Gather(bRe, aRe, idxToRowMajor, 0U, 256U);
  Gather(bIm, aIm, idxToRowMajor, 0U, 256U);
  PipeBarrier<PIPE_V>();
  DataCopy(aRe, bRe, 256U);
  DataCopy(aIm, bIm, 256U);
  PipeBarrier<PIPE_V>();
}

// Pease constant-geometry plane-batched 1D FFT on [L, R] (S = L * R <= 4096, halfS = S / 2 >= 8)
// Folds final shuffle + bit-reversal + transpose [L, R] -> [R, L] into a single Gather!
__aicore__ inline void PeaseFftPlane(const LocalTensor<float> &aRe,
                   const LocalTensor<float> &aIm,
                   const LocalTensor<float> &tRe,
                   const LocalTensor<float> &tIm,
                   const LocalTensor<float> &cosBase,
                   const LocalTensor<float> &sinBase,
                   const LocalTensor<uint32_t> &permShuf,
                   const LocalTensor<uint32_t> &idxPostTrans,
                   const LocalTensor<uint32_t> &idxTwBase,
                   const LocalTensor<float> &sc,
                   uint32_t L,
                   uint32_t S,
                   bool inverse) {
  const uint32_t p = Log2Pow2(L);
  const uint32_t halfS = S >> 1U;
  LocalTensor<float> dRe = tRe[halfS];
  LocalTensor<float> dIm = tIm[halfS];
  LocalTensor<uint16_t> maskU16 = sc[0].ReinterpretCast<uint16_t>();
  LocalTensor<uint32_t> curTwU32 = sc[halfS].ReinterpretCast<uint32_t>();
  LocalTensor<uint16_t> curTwU16 = sc[halfS].ReinterpretCast<uint16_t>();
  LocalTensor<uint16_t> baseTwU16 = idxTwBase.ReinterpretCast<uint16_t>();
  LocalTensor<float> wC = sc[2U * halfS];
  LocalTensor<float> wS = sc[3U * halfS];
  LocalTensor<float> u1 = sc[0];
  LocalTensor<float> u2 = sc[halfS];
  LocalTensor<float> u3 = sc[2U * halfS];
  LocalTensor<float> u4 = sc[3U * halfS];

  for (uint32_t s = 0U; s < p; ++s) {
    Add(tRe[0], aRe[0], aRe[halfS], halfS);
    Add(tIm[0], aIm[0], aIm[halfS], halfS);
    Sub(dRe,    aRe[0], aRe[halfS], halfS);
    Sub(dIm,    aIm[0], aIm[halfS], halfS);
    if (s + 1U < p) {
      if (s == 0U) {
        PipeBarrier<PIPE_V>();
        Gather(wC, cosBase, idxTwBase, 0U, halfS);
        Gather(wS, sinBase, idxTwBase, 0U, halfS);
      } else {
        const uint16_t mask16 = static_cast<uint16_t>(~(((1U << s) - 1U) * 4U));
        Duplicate(maskU16, mask16, halfS * 2U);
        PipeBarrier<PIPE_V>();
        And(curTwU16, baseTwU16, maskU16, halfS * 2U);
        PipeBarrier<PIPE_V>();
        Gather(wC, cosBase, curTwU32, 0U, halfS);
        Gather(wS, sinBase, curTwU32, 0U, halfS);
      }
      PipeBarrier<PIPE_V>();
      Mul(u1, dRe, wC, halfS);
      Mul(u2, dIm, wS, halfS);
      PipeBarrier<PIPE_V>();
      Mul(u3, dIm, wC, halfS);
      Mul(u4, dRe, wS, halfS);
      PipeBarrier<PIPE_V>();
      if (inverse) {
        Sub(tRe[halfS], u1, u2, halfS);
        Add(tIm[halfS], u3, u4, halfS);
      } else {
        Add(tRe[halfS], u1, u2, halfS);
        Sub(tIm[halfS], u3, u4, halfS);
      }
      PipeBarrier<PIPE_V>();
      Gather(aRe, tRe, permShuf, 0U, S);
      Gather(aIm, tIm, permShuf, 0U, S);
      PipeBarrier<PIPE_V>();
    } else {
      PipeBarrier<PIPE_V>();
      Gather(aRe, tRe, idxPostTrans, 0U, S);
      Gather(aIm, tIm, idxPostTrans, 0U, S);
      PipeBarrier<PIPE_V>();
    }
  }
}

__aicore__ inline void BuildPeaseNoTrans(uint32_t L, uint32_t R, uint32_t S,
                     const LocalTensor<uint32_t> &permShuf,
                     const LocalTensor<uint32_t> &idxPost,
                     const LocalTensor<uint32_t> &idxTwBase) {
  const uint32_t p = Log2Pow2(L);
  const uint32_t halfL = L >> 1U;
  const uint32_t halfS = S >> 1U;
  if (R >= 8U && L >= 8U) {
    LocalTensor<int32_t> shI = permShuf.ReinterpretCast<int32_t>();
    LocalTensor<int32_t> twI = idxTwBase.ReinterpretCast<int32_t>();
    LocalTensor<int32_t> poI = idxPost.ReinterpretCast<int32_t>();
    for (uint32_t r = 0U; r < R; ++r) {
      shI.SetValue(r, static_cast<int32_t>(r * 4U));
    }
    PipeBarrier<PIPE_ALL>();
    for (uint32_t k = 0U; k < halfL; ++k) {
      if (k > 0U) {
        Adds(shI[(2U * k) * R], shI[0], static_cast<int32_t>((k * R) * 4U), R);
      }
      Adds(shI[(2U * k + 1U) * R], shI[0], static_cast<int32_t>((halfS + k * R) * 4U), R);
      Duplicate(twI[k * R], static_cast<int32_t>(k * 4U), R);
    }
    for (uint32_t f = 0U; f < L; ++f) {
      Adds(poI[f * R], shI[0], static_cast<int32_t>((PeasePostPos(f, p) * R) * 4U), R);
    }
    PipeBarrier<PIPE_V>();
  } else {
    for (uint32_t f = 0U; f < L; ++f) {
      const uint32_t pos = PeasePostPos(f, p);
      for (uint32_t r = 0U; r < R; ++r) {
        idxPost.SetValue(f * R + r, (pos * R + r) * 4U);
        if (f < halfL) {
          permShuf.SetValue((2U * f) * R + r, (f * R + r) * 4U);
          permShuf.SetValue((2U * f + 1U) * R + r, (halfS + f * R + r) * 4U);
          idxTwBase.SetValue(f * R + r, f * 4U);
        }
      }
    }
    PipeBarrier<PIPE_ALL>();
  }
}

}  // namespace

#include "fps_cube_ozaki.h"

namespace {

template <uint32_t DTYPE_MODE, bool HAS_SYNC = true>
class KernelFusedPropStep {
public:
  __aicore__ inline KernelFusedPropStep() {}

  __aicore__ inline void Init(GM_ADDR field, GM_ADDR h, GM_ADDR out, GM_ADDR workspace, GM_ADDR tilingAddr,
                const FusedPropStepTilingHeader &t) {
    B_ = t.B;
    Bh_ = t.Bh;
    N_ = t.N;
    M_ = t.M;
    norm_ = t.norm;
    mode_ = t.mode;
    usedCores_ = t.usedCores;
    coreId_ = static_cast<uint32_t>(GetBlockIdx());
    plane_ = static_cast<uint64_t>(N_) * static_cast<uint64_t>(M_);
    tblGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(tilingAddr) + 8, 3200);

    if constexpr (DTYPE_MODE == 0U) {
      fieldH_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(field), static_cast<uint64_t>(B_) * plane_);
      hH_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(h), static_cast<uint64_t>(Bh_) * plane_);
      outH_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(out), static_cast<uint64_t>(B_) * plane_);
    } else if constexpr (DTYPE_MODE == 1U) {
      fieldF_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(field), static_cast<uint64_t>(B_) * plane_);
      hF_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(h), static_cast<uint64_t>(Bh_) * plane_);
      outF_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(out), static_cast<uint64_t>(B_) * plane_);
    } else {
      fieldF_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(field), static_cast<uint64_t>(B_) * plane_ * 2ULL);
      hF_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(h), static_cast<uint64_t>(Bh_) * plane_ * 2ULL);
      outF_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(out), static_cast<uint64_t>(B_) * plane_ * 2ULL);
    }

    const uint32_t subMode = mode_ & 0xFFU;
    if (subMode == 1U) {
      GM_ADDR rawWs = workspace - t.sysWsBytes;
      wsBase_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rawWs), plane_ * 36ULL);
      wsHalf_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(rawWs), plane_);
    }

    pipe_.InitBuffer(ubBuf_, UB_TOTAL_BYTES);
  }

  __aicore__ inline void Process() {
    if constexpr (!HAS_SYNC) {
      ProcessInUB();
      return;
    } else {
      ProcessWorkspace();
    }
  }

private:
  __aicore__ inline void WaitPipeVBeforeMte2() {
    SetFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(0);
  }

  __aicore__ inline void WaitMte3Done() {
    SetFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_MTE2>(0);
    WaitFlag<HardEvent::MTE3_MTE2>(0);
  }

  __aicore__ inline void LoadRealVecOnly(const LocalTensor<float> &dstRe,
                       const LocalTensor<float> &stage,
                       bool isH,
                       uint64_t elemOffset,
                       uint32_t len) {
    WaitPipeVBeforeMte2();
    if constexpr (DTYPE_MODE == 0U) {
      LocalTensor<half> stageH = stage.ReinterpretCast<half>();
      LoadHalfVec(stageH, isH ? hH_ : fieldH_, elemOffset, len);
      SetFlag<HardEvent::MTE2_V>(0);
      WaitFlag<HardEvent::MTE2_V>(0);
      Cast(dstRe, stageH, RoundMode::CAST_NONE, len);
      PipeBarrier<PIPE_V>();
      WaitPipeVBeforeMte2();
    } else if constexpr (DTYPE_MODE == 1U) {
      LoadFloatVec(dstRe, isH ? hF_ : fieldF_, elemOffset, len);
      SetFlag<HardEvent::MTE2_V>(0);
      WaitFlag<HardEvent::MTE2_V>(0);
    }
  }

  __aicore__ inline void LoadTypedVec(const LocalTensor<float> &dstRe,
                    const LocalTensor<float> &dstIm,
                    const LocalTensor<float> &stage,
                    const GatherTables &gt,
                    bool isH,
                    uint64_t elemOffset,
                    uint32_t len) {
    if constexpr (DTYPE_MODE == 0U) {
      LoadRealVecOnly(dstRe, stage, isH, elemOffset, len);
      Duplicate(dstIm, 0.0f, len);
      PipeBarrier<PIPE_V>();
    } else if constexpr (DTYPE_MODE == 1U) {
      LoadRealVecOnly(dstRe, stage, isH, elemOffset, len);
      Duplicate(dstIm, 0.0f, len);
      PipeBarrier<PIPE_V>();
    } else {
      WaitPipeVBeforeMte2();
      LoadFloatVec(stage, isH ? hF_ : fieldF_, elemOffset * 2ULL, len * 2U);
      if (len >= 8U) {
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        for (uint32_t t0 = 0; t0 < len; t0 += FFT_CHUNK) {
          uint32_t cur = (len - t0 < FFT_CHUNK) ? (len - t0) : FFT_CHUNK;
          Gather(dstRe[t0], stage[2U * t0], gt.idxU1, 0U, cur);
          Gather(dstIm[t0], stage[2U * t0], gt.idxV1, 0U, cur);
        }
        PipeBarrier<PIPE_V>();
        WaitPipeVBeforeMte2();
      } else {
        PipeBarrier<PIPE_ALL>();
        for (uint32_t i = 0; i < len; ++i) {
          dstRe.SetValue(i, stage.GetValue(2U * i));
          dstIm.SetValue(i, stage.GetValue(2U * i + 1U));
        }
        PipeBarrier<PIPE_ALL>();
      }
    }
  }

  __aicore__ inline void StoreRealVecOnly(uint64_t elemOffset,
                      const LocalTensor<float> &srcRe,
                      const LocalTensor<float> &stage,
                      uint32_t len) {
    if constexpr (DTYPE_MODE == 0U) {
      LocalTensor<half> stageH = stage.ReinterpretCast<half>();
      Cast(stageH, srcRe, RoundMode::CAST_NONE, len);
      SetFlag<HardEvent::V_MTE3>(0);
      WaitFlag<HardEvent::V_MTE3>(0);
      StoreHalfVec(outH_, elemOffset, stageH, len);
      WaitMte3Done();
    } else if constexpr (DTYPE_MODE == 1U) {
      SetFlag<HardEvent::V_MTE3>(0);
      WaitFlag<HardEvent::V_MTE3>(0);
      StoreFloatVec(outF_, elemOffset, srcRe, len);
      WaitMte3Done();
    }
  }

  __aicore__ inline void StoreTypedVec(uint64_t elemOffset,
                     const LocalTensor<float> &srcRe,
                     const LocalTensor<float> &srcIm,
                     const LocalTensor<float> &stage,
                     const LocalTensor<float> &interSc,
                     const GatherTables &gt,
                     uint32_t len) {
    if constexpr (DTYPE_MODE < 2U) {
      StoreRealVecOnly(elemOffset, srcRe, stage, len);
    } else {
      if (len >= 8U) {
        for (uint32_t t0 = 0; t0 < len; t0 += FFT_CHUNK) {
          uint32_t cur = (len - t0 < FFT_CHUNK) ? (len - t0) : FFT_CHUNK;
          DataCopy(interSc[0], srcRe[t0], cur);
          DataCopy(interSc[FFT_CHUNK], srcIm[t0], cur);
          PipeBarrier<PIPE_V>();
          Gather(stage[2U * t0], interSc, gt.idxInterleave, 0U, 2U * cur);
        }
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        StoreFloatVec(outF_, elemOffset * 2ULL, stage, len * 2U);
        WaitMte3Done();
      } else {
        PipeBarrier<PIPE_ALL>();
        for (uint32_t i = 0; i < len; ++i) {
          stage.SetValue(2U * i, srcRe.GetValue(i));
          stage.SetValue(2U * i + 1U, srcIm.GetValue(i));
        }
        PipeBarrier<PIPE_ALL>();
        StoreFloatVec(outF_, elemOffset * 2ULL, stage, len * 2U);
        PipeBarrier<PIPE_ALL>();
      }
    }
  }

  __aicore__ inline void BuildPeaseTables1D(uint32_t L, uint32_t R, uint32_t S,
                        const LocalTensor<uint32_t> &idxTransIn,
                        const LocalTensor<uint32_t> &permShuf,
                        const LocalTensor<uint32_t> &idxPostTrans,
                        const LocalTensor<uint32_t> &idxTwBase) {
    const uint32_t p = Log2Pow2(L);
    const uint32_t halfL = L >> 1U;
    const uint32_t halfS = S >> 1U;
    // idxTransIn: [R, L] -> [L, R] => dst[k * R + r] = (r * L + k) * 4
    if (R >= 8U && L >= 8U) {
      LocalTensor<int32_t> trI = idxTransIn.ReinterpretCast<int32_t>();
      for (uint32_t r = 0U; r < R; ++r) {
        trI.SetValue(r, static_cast<int32_t>((r * L) * 4U));
      }
      PipeBarrier<PIPE_ALL>();
      for (uint32_t k = 1U; k < L; ++k) {
        Adds(trI[k * R], trI[0], static_cast<int32_t>(k * 4U), R);
      }

      LocalTensor<int32_t> shI = permShuf.ReinterpretCast<int32_t>();
      for (uint32_t r = 0U; r < R; ++r) {
        shI.SetValue(r, static_cast<int32_t>(r * 4U));
      }
      PipeBarrier<PIPE_ALL>();
      for (uint32_t k = 0U; k < halfL; ++k) {
        if (k > 0U) {
          Adds(shI[(2U * k) * R], shI[0], static_cast<int32_t>((k * R) * 4U), R);
        }
        Adds(shI[(2U * k + 1U) * R], shI[0], static_cast<int32_t>((halfS + k * R) * 4U), R);
      }

      LocalTensor<int32_t> poI = idxPostTrans.ReinterpretCast<int32_t>();
      for (uint32_t f = 0U; f < L; ++f) {
        poI.SetValue(f, static_cast<int32_t>((PeasePostPos(f, p) * R) * 4U));
      }
      PipeBarrier<PIPE_ALL>();
      for (uint32_t r = 1U; r < R; ++r) {
        Adds(poI[r * L], poI[0], static_cast<int32_t>(r * 4U), L);
      }

      LocalTensor<int32_t> twI = idxTwBase.ReinterpretCast<int32_t>();
      for (uint32_t k = 0U; k < halfL; ++k) {
        Duplicate(twI[k * R], static_cast<int32_t>(k * 4U), R);
      }
      PipeBarrier<PIPE_V>();
    } else {
      for (uint32_t k = 0U; k < L; ++k) {
        const uint32_t tPos = PeasePostPos(k, p);
        for (uint32_t r = 0U; r < R; ++r) {
          idxTransIn.SetValue(k * R + r, (r * L + k) * 4U);
          idxPostTrans.SetValue(r * L + k, (tPos * R + r) * 4U);
          if (k < halfL) {
            permShuf.SetValue((2U * k) * R + r, (k * R + r) * 4U);
            permShuf.SetValue((2U * k + 1U) * R + r, (halfS + k * R + r) * 4U);
            idxTwBase.SetValue(k * R + r, k * 4U);
          }
        }
      }
      PipeBarrier<PIPE_ALL>();
    }
  }

  __aicore__ __attribute__((noinline)) void ProcessPeaseInUB() {
    const uint32_t S = static_cast<uint32_t>(plane_);
    const uint32_t halfS = S >> 1U;
    const float invS = 1.0f / static_cast<float>(static_cast<int32_t>(S));
    const bool sameNM = (N_ == M_);
    const bool realPack = (DTYPE_MODE < 2U) && (Bh_ == 1U);

    LocalTensor<float> ub = ubBuf_.Get<float>();
    LocalTensor<float> aRe = ub[0];
    LocalTensor<float> aIm = ub[4096];
    LocalTensor<float> tRe = ub[8192];
    LocalTensor<float> tIm = ub[12288];
    LocalTensor<float> hRe = ub[16384];
    LocalTensor<float> hIm = ub[(DTYPE_MODE == 2U) ? 20480 : 16384];
    uint32_t curOff = (DTYPE_MODE == 2U) ? 24576U : 20480U;

    LocalTensor<float> sc = ub[curOff];
    curOff += 8192U;

    GatherTables gt;
    if constexpr (DTYPE_MODE == 2U) {
      LocalTensor<uint32_t> idxBase = ub[curOff].ReinterpretCast<uint32_t>();
      curOff += 1024U;
      gt.idxU1 = idxBase[0];
      gt.idxV1 = idxBase[256];
      gt.idxInterleave = idxBase[512];
      for (uint32_t i = 0U; i < FFT_CHUNK; ++i) {
        gt.idxU1.SetValue(i, (2U * i) * 4U);
        gt.idxV1.SetValue(i, (2U * i + 1U) * 4U);
        gt.idxInterleave.SetValue(2U * i, i * 4U);
        gt.idxInterleave.SetValue(2U * i + 1U, (FFT_CHUNK + i) * 4U);
      }
      PipeBarrier<PIPE_ALL>();
    }

    const uint32_t capM = (M_ < 8U) ? 8U : M_;
    const uint32_t capN = (N_ < 8U) ? 8U : N_;
    LocalTensor<float> cosM = ub[curOff]; curOff += capM;
    LocalTensor<float> sinM = ub[curOff]; curOff += capM;
    LocalTensor<float> cosN = sameNM ? cosM : ub[curOff]; if (!sameNM) curOff += capN;
    LocalTensor<float> sinN = sameNM ? sinM : ub[curOff]; if (!sameNM) curOff += capN;

    uint32_t wordOff = 0U;
    wordOff = LoadTwiddlesFromPayload(cosM, sinM, tRe, tblGm_, wordOff, M_, 2048U);
    if (!sameNM) {
      wordOff = LoadTwiddlesFromPayload(cosN, sinN, tRe, tblGm_, wordOff, N_, 2048U);
    }

    LocalTensor<uint32_t> idxTransNM   = ub[curOff].ReinterpretCast<uint32_t>(); curOff += S;
    LocalTensor<uint32_t> permShufM    = ub[curOff].ReinterpretCast<uint32_t>(); curOff += S;
    LocalTensor<uint32_t> idxPostTransM = ub[curOff].ReinterpretCast<uint32_t>(); curOff += S;
    LocalTensor<uint32_t> idxTwBaseM   = ub[curOff].ReinterpretCast<uint32_t>(); curOff += halfS;

    LocalTensor<uint32_t> idxTransMN   = sameNM ? idxTransNM    : ub[curOff].ReinterpretCast<uint32_t>(); if (!sameNM) curOff += S;
    LocalTensor<uint32_t> permShufN    = sameNM ? permShufM     : ub[curOff].ReinterpretCast<uint32_t>(); if (!sameNM) curOff += S;
    LocalTensor<uint32_t> idxPostTransN = sameNM ? idxPostTransM : ub[curOff].ReinterpretCast<uint32_t>(); if (!sameNM) curOff += S;
    LocalTensor<uint32_t> idxTwBaseN   = sameNM ? idxTwBaseM    : ub[curOff].ReinterpretCast<uint32_t>(); if (!sameNM) curOff += halfS;

    BuildPeaseTables1D(M_, N_, S, idxTransNM, permShufM, idxPostTransM, idxTwBaseM);
    if (!sameNM) {
      BuildPeaseTables1D(N_, M_, S, idxTransMN, permShufN, idxPostTransN, idxTwBaseN);
    }

    if (realPack) {
      // Load h[0], transpose to [M, N], and compute H_even_T[v, u] = 0.5 * (H_T[v, u] + H_T[-v, -u]) ONCE!
      LoadRealVecOnly(tRe, tIm, true, 0ULL, S);
      Gather(hRe, tRe, idxTransNM, 0U, S);
      PipeBarrier<PIPE_V>();
      // Build mirror of hRe[M_, N_] into tIm
      if (N_ >= 8U) {
        LocalTensor<uint32_t> idxRevN = sc[0].ReinterpretCast<uint32_t>();
        for (uint32_t u = 0U; u < N_; ++u) {
          idxRevN.SetValue(u, ((N_ - u) & (N_ - 1U)) * 4U);
        }
        PipeBarrier<PIPE_ALL>();
        for (uint32_t v = 0U; v < M_; ++v) {
          const uint32_t negV = (M_ - v) & (M_ - 1U);
          Gather(tIm[v * N_], hRe[negV * N_], idxRevN, 0U, N_);
        }
        PipeBarrier<PIPE_V>();
      } else {
        PipeBarrier<PIPE_ALL>();
        for (uint32_t v = 0U; v < M_; ++v) {
          const uint32_t negV = (M_ - v) & (M_ - 1U);
          for (uint32_t u = 0U; u < N_; ++u) {
            const uint32_t negU = (N_ - u) & (N_ - 1U);
            tIm.SetValue(v * N_ + u, hRe.GetValue(negV * N_ + negU));
          }
        }
        PipeBarrier<PIPE_ALL>();
      }
      Add(hRe, hRe, tIm, S);
      PipeBarrier<PIPE_V>();
      Muls(hRe, hRe, 0.5f, S);
      PipeBarrier<PIPE_V>();

      const uint32_t numLogical = (B_ + 1U) >> 1U;
      for (uint32_t lp = coreId_; lp < numLogical; lp += usedCores_) {
        const uint32_t b0 = 2U * lp;
        const uint32_t b1 = b0 + 1U;
        LoadRealVecOnly(tRe, sc, false, static_cast<uint64_t>(b0) * plane_, S);
        if (b1 < B_) {
          LoadRealVecOnly(tIm, sc, false, static_cast<uint64_t>(b1) * plane_, S);
        } else {
          Duplicate(tIm, 0.0f, S);
          PipeBarrier<PIPE_V>();
        }
        Gather(aRe, tRe, idxTransNM, 0U, S);
        Gather(aIm, tIm, idxTransNM, 0U, S);
        PipeBarrier<PIPE_V>();

        PeaseFftPlane(aRe, aIm, tRe, tIm, cosM, sinM, permShufM, idxPostTransM, idxTwBaseM, sc, M_, S, false);
        PeaseFftPlane(aRe, aIm, tRe, tIm, cosN, sinN, permShufN, idxPostTransN, idxTwBaseN, sc, N_, S, false);

        Mul(aRe, aRe, hRe, S);
        Mul(aIm, aIm, hRe, S);
        PipeBarrier<PIPE_V>();

        Gather(tRe, aRe, idxTransMN, 0U, S);
        Gather(tIm, aIm, idxTransMN, 0U, S);
        PipeBarrier<PIPE_V>();
        DataCopy(aRe, tRe, S);
        DataCopy(aIm, tIm, S);
        PipeBarrier<PIPE_V>();

        PeaseFftPlane(aRe, aIm, tRe, tIm, cosN, sinN, permShufN, idxPostTransN, idxTwBaseN, sc, N_, S, true);
        PeaseFftPlane(aRe, aIm, tRe, tIm, cosM, sinM, permShufM, idxPostTransM, idxTwBaseM, sc, M_, S, true);

        if (norm_ != 0U) {
          Muls(aRe, aRe, invS, S);
          if (b1 < B_) {
            Muls(aIm, aIm, invS, S);
          }
          PipeBarrier<PIPE_V>();
        }
        StoreRealVecOnly(static_cast<uint64_t>(b0) * plane_, aRe, sc, S);
        if (b1 < B_) {
          StoreRealVecOnly(static_cast<uint64_t>(b1) * plane_, aIm, sc, S);
        }
      }
      return;
    }

    bool hLoaded = false;
    for (uint32_t b = coreId_; b < B_; b += usedCores_) {
      const uint32_t bh = (Bh_ == 1U) ? 0U : b;
      if (!hLoaded || Bh_ > 1U) {
        LoadTypedVec(aRe, aIm, tRe, gt, true, static_cast<uint64_t>(bh) * plane_, S);
        Gather(hRe, aRe, idxTransNM, 0U, S);
        if constexpr (DTYPE_MODE == 2U) {
          Gather(hIm, aIm, idxTransNM, 0U, S);
        }
        PipeBarrier<PIPE_V>();
        hLoaded = true;
      }

      LoadTypedVec(tRe, tIm, aRe, gt, false, static_cast<uint64_t>(b) * plane_, S);
      Gather(aRe, tRe, idxTransNM, 0U, S);
      Gather(aIm, tIm, idxTransNM, 0U, S);
      PipeBarrier<PIPE_V>();

      PeaseFftPlane(aRe, aIm, tRe, tIm, cosM, sinM, permShufM, idxPostTransM, idxTwBaseM, sc, M_, S, false);
      PeaseFftPlane(aRe, aIm, tRe, tIm, cosN, sinN, permShufN, idxPostTransN, idxTwBaseN, sc, N_, S, false);

      if constexpr (DTYPE_MODE == 2U) {
        Mul(sc[0],    aRe, hRe, S);
        Mul(sc[4096], aIm, hIm, S);
        PipeBarrier<PIPE_V>();
        Sub(tRe, sc[0], sc[4096], S);
        Mul(sc[0],    aRe, hIm, S);
        Mul(sc[4096], aIm, hRe, S);
        PipeBarrier<PIPE_V>();
        Add(tIm, sc[0], sc[4096], S);
        PipeBarrier<PIPE_V>();
        Gather(aRe, tRe, idxTransMN, 0U, S);
        Gather(aIm, tIm, idxTransMN, 0U, S);
        PipeBarrier<PIPE_V>();
      } else {
        Mul(tRe, aRe, hRe, S);
        Mul(tIm, aIm, hRe, S);
        PipeBarrier<PIPE_V>();
        Gather(aRe, tRe, idxTransMN, 0U, S);
        Gather(aIm, tIm, idxTransMN, 0U, S);
        PipeBarrier<PIPE_V>();
      }

      PeaseFftPlane(aRe, aIm, tRe, tIm, cosN, sinN, permShufN, idxPostTransN, idxTwBaseN, sc, N_, S, true);
      PeaseFftPlane(aRe, aIm, tRe, tIm, cosM, sinM, permShufM, idxPostTransM, idxTwBaseM, sc, M_, S, true);

      if (norm_ != 0U) {
        Muls(aRe, aRe, invS, S);
        if constexpr (DTYPE_MODE == 2U) {
          Muls(aIm, aIm, invS, S);
        }
        PipeBarrier<PIPE_V>();
      }
      StoreTypedVec(static_cast<uint64_t>(b) * plane_, aRe, aIm, tRe, sc, gt, S);
    }
  }

  __aicore__ inline void CopyLocal(const LocalTensor<float> &dst, uint32_t dstOff,
                   const LocalTensor<float> &src, uint32_t srcOff,
                   uint32_t len) {
    if (len >= 8U && (dstOff & 7U) == 0U && (srcOff & 7U) == 0U) {
      DataCopy(dst[dstOff], src[srcOff], len);
      PipeBarrier<PIPE_V>();
    } else {
      PipeBarrier<PIPE_ALL>();
      for (uint32_t i = 0; i < len; ++i) {
        dst.SetValue(dstOff + i, src.GetValue(srcOff + i));
      }
      PipeBarrier<PIPE_ALL>();
    }
  }

  __aicore__ __attribute__((noinline)) void ProcessInUB() {
    const uint32_t S = static_cast<uint32_t>(plane_);
    const bool peaseEligible = (S >= 16U) && (N_ == M_ || (DTYPE_MODE < 2U && S <= 2048U) || S <= 1024U);
    if (peaseEligible) {
      ProcessPeaseInUB();
      return;
    }

    // Tiny boundary (S < 16: 2x2, 2x4, 4x2) or rectangular c64 with S in {2048, 4096}
    LocalTensor<float> ub = ubBuf_.Get<float>();
    LocalTensor<float> aRe    = ub[0];
    LocalTensor<float> aIm    = ub[4096];
    LocalTensor<float> bRe    = ub[8192];
    LocalTensor<float> bIm    = ub[12288];
    LocalTensor<float> hRe    = ub[16384];
    LocalTensor<float> hIm    = ub[20480];
    LocalTensor<float> twCosM = ub[24576];
    LocalTensor<float> twSinM = ub[26624];
    LocalTensor<float> twCosN = ub[28672];
    LocalTensor<float> twSinN = ub[30720];
    LocalTensor<float> rARe   = ub[32768];
    LocalTensor<float> rAIm   = ub[34816];
    LocalTensor<float> rBRe   = ub[36864];
    LocalTensor<float> rBIm   = ub[38912];
    LocalTensor<float> sc     = ub[40960];
    LocalTensor<float> idxF   = ub[43008];
    LocalTensor<float> wSm    = ub[45056];

    GatherTables gt;
    if (M_ >= 8U || N_ >= 8U || (S >= 8U && DTYPE_MODE == 2U)) {
      InitGatherTables(idxF, wSm, gt);
    }

    const float invS = 1.0f / static_cast<float>(static_cast<int32_t>(S));
    uint32_t wordOff = 0U;
    wordOff = LoadTwiddlesFromPayload(twCosM, twSinM, bRe, tblGm_, wordOff, M_, 2048U);
    if (N_ == M_) {
      CopyLocal(twCosN, 0, twCosM, 0, (M_ < 8U) ? 8U : M_);
      CopyLocal(twSinN, 0, twSinM, 0, (M_ < 8U) ? 8U : M_);
    } else {
      wordOff = LoadTwiddlesFromPayload(twCosN, twSinN, bRe, tblGm_, wordOff, N_, 2048U);
    }

    bool hLoaded = false;
    for (uint32_t b = coreId_; b < B_; b += usedCores_) {
      const uint32_t bh = (Bh_ == 1U) ? 0U : b;
      if (!hLoaded || Bh_ > 1U) {
        LoadTypedVec(aRe, aIm, bRe, gt, true, static_cast<uint64_t>(bh) * plane_, S);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t r = 0; r < N_; ++r) {
          for (uint32_t c = 0; c < M_; ++c) {
            hRe.SetValue(c * N_ + r, aRe.GetValue(r * M_ + c));
            if constexpr (DTYPE_MODE == 2U) {
              hIm.SetValue(c * N_ + r, aIm.GetValue(r * M_ + c));
            }
          }
        }
        PipeBarrier<PIPE_ALL>();
        hLoaded = true;
      }

      LoadTypedVec(aRe, aIm, bRe, gt, false, static_cast<uint64_t>(b) * plane_, S);
      for (uint32_t r = 0; r < N_; ++r) {
        if (M_ >= 8U) {
          Fft1D(aRe[r * M_], aIm[r * M_], rBRe, rBIm, twCosM, twSinM, sc, gt, M_, 2048U, false);
        } else {
          CopyLocal(rARe, 0, aRe, r * M_, M_);
          CopyLocal(rAIm, 0, aIm, r * M_, M_);
          Fft1D(rARe, rAIm, rBRe, rBIm, twCosM, twSinM, sc, gt, M_, 2048U, false);
          CopyLocal(aRe, r * M_, rARe, 0, M_);
          CopyLocal(aIm, r * M_, rAIm, 0, M_);
        }
      }

      PipeBarrier<PIPE_ALL>();
      for (uint32_t r = 0; r < N_; ++r) {
        for (uint32_t c = 0; c < M_; ++c) {
          bRe.SetValue(c * N_ + r, aRe.GetValue(r * M_ + c));
          bIm.SetValue(c * N_ + r, aIm.GetValue(r * M_ + c));
        }
      }
      PipeBarrier<PIPE_ALL>();

      for (uint32_t c = 0; c < M_; ++c) {
        if (N_ >= 8U) {
          LocalTensor<float> colRe = bRe[c * N_];
          LocalTensor<float> colIm = bIm[c * N_];
          Fft1D(colRe, colIm, rBRe, rBIm, twCosN, twSinN, sc, gt, N_, 2048U, false);
          if constexpr (DTYPE_MODE == 2U) {
            for (uint32_t k0 = 0; k0 < N_; k0 += FFT_CHUNK) {
              uint32_t len = (N_ - k0 < FFT_CHUNK) ? (N_ - k0) : FFT_CHUNK;
              Mul(sc[0 * FFT_CHUNK], colRe[k0], hRe[c * N_ + k0], len);
              Mul(sc[1 * FFT_CHUNK], colIm[k0], hIm[c * N_ + k0], len);
              Mul(sc[2 * FFT_CHUNK], colRe[k0], hIm[c * N_ + k0], len);
              Mul(sc[3 * FFT_CHUNK], colIm[k0], hRe[c * N_ + k0], len);
              PipeBarrier<PIPE_V>();
              Sub(colRe[k0], sc[0 * FFT_CHUNK], sc[1 * FFT_CHUNK], len);
              Add(colIm[k0], sc[2 * FFT_CHUNK], sc[3 * FFT_CHUNK], len);
              PipeBarrier<PIPE_V>();
            }
          } else {
            Mul(colRe, colRe, hRe[c * N_], N_);
            Mul(colIm, colIm, hRe[c * N_], N_);
            PipeBarrier<PIPE_V>();
          }
          Fft1D(colRe, colIm, rBRe, rBIm, twCosN, twSinN, sc, gt, N_, 2048U, true);
        } else {
          CopyLocal(rARe, 0, bRe, c * N_, N_);
          CopyLocal(rAIm, 0, bIm, c * N_, N_);
          Fft1D(rARe, rAIm, rBRe, rBIm, twCosN, twSinN, sc, gt, N_, 2048U, false);
          PipeBarrier<PIPE_ALL>();
          for (uint32_t u = 0; u < N_; ++u) {
            float sr = rARe.GetValue(u);
            float si = rAIm.GetValue(u);
            float hr = hRe.GetValue(c * N_ + u);
            if constexpr (DTYPE_MODE == 2U) {
              float hi = hIm.GetValue(c * N_ + u);
              rARe.SetValue(u, sr * hr - si * hi);
              rAIm.SetValue(u, sr * hi + si * hr);
            } else {
              rARe.SetValue(u, sr * hr);
              rAIm.SetValue(u, si * hr);
            }
          }
          PipeBarrier<PIPE_ALL>();
          Fft1D(rARe, rAIm, rBRe, rBIm, twCosN, twSinN, sc, gt, N_, 2048U, true);
          CopyLocal(bRe, c * N_, rARe, 0, N_);
          CopyLocal(bIm, c * N_, rAIm, 0, N_);
        }
      }

      PipeBarrier<PIPE_ALL>();
      for (uint32_t c = 0; c < M_; ++c) {
        for (uint32_t r = 0; r < N_; ++r) {
          aRe.SetValue(r * M_ + c, bRe.GetValue(c * N_ + r));
          aIm.SetValue(r * M_ + c, bIm.GetValue(c * N_ + r));
        }
      }
      PipeBarrier<PIPE_ALL>();

      for (uint32_t r = 0; r < N_; ++r) {
        if (M_ >= 8U) {
          Fft1D(aRe[r * M_], aIm[r * M_], rBRe, rBIm, twCosM, twSinM, sc, gt, M_, 2048U, true);
        } else {
          CopyLocal(rARe, 0, aRe, r * M_, M_);
          CopyLocal(rAIm, 0, aIm, r * M_, M_);
          Fft1D(rARe, rAIm, rBRe, rBIm, twCosM, twSinM, sc, gt, M_, 2048U, true);
          CopyLocal(aRe, r * M_, rARe, 0, M_);
          CopyLocal(aIm, r * M_, rAIm, 0, M_);
        }
      }

      if (norm_ != 0U) {
        Muls(aRe, aRe, invS, S);
        if constexpr (DTYPE_MODE == 2U) {
          Muls(aIm, aIm, invS, S);
        }
        PipeBarrier<PIPE_V>();
      }
      StoreTypedVec(static_cast<uint64_t>(b) * plane_, aRe, aIm, bRe, sc, gt, S);
    }
  }

  struct Pease512Tables {
    LocalTensor<uint32_t> idxTransIn;   // 512
    LocalTensor<uint32_t> permShuf;     // 512
    LocalTensor<uint32_t> idxPostTrans; // 512
    LocalTensor<uint32_t> idxTwBase;    // 256
  };

  __aicore__ inline void InitPease512Tables(const LocalTensor<float> &buf, uint32_t L, Pease512Tables &pt) {
    LocalTensor<uint32_t> u = buf.ReinterpretCast<uint32_t>();
    pt.idxTransIn   = u[0];
    pt.permShuf     = u[512];
    pt.idxPostTrans = u[1024];
    pt.idxTwBase    = u[1536];
    BuildPeaseTables1D(L, 512U / L, 512U, pt.idxTransIn, pt.permShuf, pt.idxPostTrans, pt.idxTwBase);
  }

  __aicore__ inline void FftBatch512Pease(const LocalTensor<float> &aRe,
                      const LocalTensor<float> &aIm,
                      const LocalTensor<float> &bRe,
                      const LocalTensor<float> &bIm,
                      const LocalTensor<float> &twCos,
                      const LocalTensor<float> &twSin,
                      const Pease512Tables &pt,
                      const LocalTensor<float> &sc,
                      uint32_t L,
                      bool inverse) {
    Gather(bRe, aRe, pt.idxTransIn, 0U, 512U);
    Gather(bIm, aIm, pt.idxTransIn, 0U, 512U);
    PipeBarrier<PIPE_V>();
    PeaseFftPlane(bRe, bIm, aRe, aIm, twCos, twSin,
            pt.permShuf, pt.idxPostTrans, pt.idxTwBase, sc, L, 512U, inverse);
    DataCopy(aRe, bRe, 512U);
    DataCopy(aIm, bIm, 512U);
    PipeBarrier<PIPE_V>();
  }

  // =========================================================================
  // Mode 1: Multi-Batch Parallel Workspace Engine (rect / fp32 / 4096+8192)
  // =========================================================================
  __aicore__ inline void ComputeBlockDims(uint32_t rows, uint32_t cols, uint32_t &btR, uint32_t &btC) {
    if (rows >= 32U && cols >= 32U) {
      btR = 32U;
      btC = 32U;
    } else if (cols < 32U) {
      btC = cols;
      btR = 1024U / cols;
      if (btR > rows) btR = rows;
    } else {
      btR = rows;
      btC = 1024U / rows;
      if (btC > cols) btC = cols;
    }
  }

  __aicore__ inline void BuildRectTransIdx(const LocalTensor<uint32_t> &transIdx, uint32_t btR, uint32_t btC) {
    for (uint32_t r = 0U; r < btR; ++r) {
      for (uint32_t c = 0U; c < btC; ++c) {
        transIdx.SetValue(c * btR + r, (r * btC + c) * 4U);
      }
    }
  }

  __aicore__ inline void TransposePlanesBatch(uint64_t srcReBase, uint64_t srcImBase,
                        uint64_t dstReBase, uint64_t dstImBase,
                        uint32_t numSlots, uint64_t slotStride,
                        uint32_t rows, uint32_t cols,
                        uint32_t btR, uint32_t btC,
                        const LocalTensor<float> &aRe,
                        const LocalTensor<float> &aIm,
                        const LocalTensor<float> &bRe,
                        const LocalTensor<float> &bIm,
                        const LocalTensor<uint32_t> &transIdx) {
    const uint32_t nTileR = rows / btR;
    const uint32_t nTileC = cols / btC;
    const uint32_t tilesPerSlot = nTileR * nTileC;
    const uint32_t totalTiles = numSlots * tilesPerSlot;
    const uint32_t tileElems = btR * btC;

    for (uint32_t task = coreId_; task < totalTiles; task += usedCores_) {
      const uint32_t s  = task / tilesPerSlot;
      const uint32_t t  = task % tilesPerSlot;
      const uint32_t tr = (t / nTileC) * btR;
      const uint32_t tc = (t % nTileC) * btC;
      const uint64_t sRe = srcReBase + static_cast<uint64_t>(s) * slotStride;
      const uint64_t sIm = srcImBase + static_cast<uint64_t>(s) * slotStride;
      const uint64_t dRe = dstReBase + static_cast<uint64_t>(s) * slotStride;
      const uint64_t dIm = dstImBase + static_cast<uint64_t>(s) * slotStride;

      WaitPipeVBeforeMte2();
      if (btC == cols) {
        const uint64_t off = static_cast<uint64_t>(tr) * cols;
        DataCopy(aRe, wsBase_[sRe + off], tileElems);
        DataCopy(aIm, wsBase_[sIm + off], tileElems);
      } else {
        for (uint32_t r = 0U; r < btR; ++r) {
          const uint64_t off = static_cast<uint64_t>(tr + r) * cols + tc;
          LoadFloatVec(aRe[r * btC], wsBase_, sRe + off, btC);
          LoadFloatVec(aIm[r * btC], wsBase_, sIm + off, btC);
        }
      }
      SetFlag<HardEvent::MTE2_V>(0);
      WaitFlag<HardEvent::MTE2_V>(0);

      Gather(bRe, aRe, transIdx, 0U, tileElems);
      Gather(bIm, aIm, transIdx, 0U, tileElems);
      SetFlag<HardEvent::V_MTE3>(0);
      WaitFlag<HardEvent::V_MTE3>(0);

      if (btR == rows) {
        const uint64_t off = static_cast<uint64_t>(tc) * rows;
        DataCopy(wsBase_[dRe + off], bRe, tileElems);
        DataCopy(wsBase_[dIm + off], bIm, tileElems);
      } else {
        for (uint32_t c = 0U; c < btC; ++c) {
          const uint64_t off = static_cast<uint64_t>(tc + c) * rows + tr;
          StoreFloatVec(wsBase_, dRe + off, bRe[c * btR], btR);
          StoreFloatVec(wsBase_, dIm + off, bIm[c * btR], btR);
        }
      }
      WaitMte3Done();
    }
  }

  __aicore__ inline void TransposeSingleRealPlane(uint64_t srcBase, uint64_t dstBase,
                          uint32_t rows, uint32_t cols,
                          uint32_t btR, uint32_t btC,
                          const LocalTensor<float> &aRe,
                          const LocalTensor<float> &bRe,
                          const LocalTensor<uint32_t> &transIdx) {
    const uint32_t nTileR = rows / btR;
    const uint32_t nTileC = cols / btC;
    const uint32_t totalTiles = nTileR * nTileC;
    const uint32_t tileElems = btR * btC;
    for (uint32_t t = coreId_; t < totalTiles; t += usedCores_) {
      const uint32_t tr = (t / nTileC) * btR;
      const uint32_t tc = (t % nTileC) * btC;
      WaitPipeVBeforeMte2();
      if (btC == cols) {
        DataCopy(aRe, wsBase_[srcBase + static_cast<uint64_t>(tr) * cols], tileElems);
      } else {
        for (uint32_t r = 0U; r < btR; ++r) {
          LoadFloatVec(aRe[r * btC], wsBase_, srcBase + static_cast<uint64_t>(tr + r) * cols + tc, btC);
        }
      }
      SetFlag<HardEvent::MTE2_V>(0);
      WaitFlag<HardEvent::MTE2_V>(0);
      Gather(bRe, aRe, transIdx, 0U, tileElems);
      SetFlag<HardEvent::V_MTE3>(0);
      WaitFlag<HardEvent::V_MTE3>(0);
      if (btR == rows) {
        DataCopy(wsBase_[dstBase + static_cast<uint64_t>(tc) * rows], bRe, tileElems);
      } else {
        for (uint32_t c = 0U; c < btC; ++c) {
          StoreFloatVec(wsBase_, dstBase + static_cast<uint64_t>(tc + c) * rows + tr, bRe[c * btR], btR);
        }
      }
      WaitMte3Done();
    }
  }

  // Builds H_even^T[M_, N_] into dstHBase using tempScratchBase (1 plane) — works for ANY N_, M_!
  __aicore__ inline void BuildHEvenTransposedToWs(uint64_t dstHBase, uint64_t tempScratchBase,
                          uint32_t btRNM, uint32_t btCNM,
                          const LocalTensor<float> &aRe,
                          const LocalTensor<float> &aIm,
                          const LocalTensor<float> &bRe,
                          const LocalTensor<float> &sc,
                          const LocalTensor<uint32_t> &transIdxNM) {
    LocalTensor<uint32_t> idxMir = sc[0].ReinterpretCast<uint32_t>();
    if (M_ >= 256U) {
      idxMir.SetValue(0, 256U * 4U);
      for (uint32_t i = 1U; i < 256U; ++i) {
        idxMir.SetValue(i, (256U - i) * 4U);
      }
    } else {
      for (uint32_t c = 0U; c < M_; ++c) {
        idxMir.SetValue(c, ((M_ - c) & (M_ - 1U)) * 4U);
      }
    }
    PipeBarrier<PIPE_ALL>();

    for (uint32_t r = coreId_; r < N_; r += usedCores_) {
      const uint32_t negR = (N_ - r) & (N_ - 1U);
      LoadRealVecOnly(aRe, bRe, true, static_cast<uint64_t>(r) * M_, M_);
      LoadRealVecOnly(bRe, aIm, true, static_cast<uint64_t>(negR) * M_, M_);
      if (M_ >= 256U) {
        for (uint32_t k0 = 0U; k0 < M_; k0 += 256U) {
          Gather(aIm[k0], bRe[M_ - k0 - 256U], idxMir, 0U, 256U);
        }
        PipeBarrier<PIPE_ALL>();
        aIm.SetValue(0, bRe.GetValue(0));
        PipeBarrier<PIPE_ALL>();
      } else if (M_ >= 8U) {
        Gather(aIm, bRe, idxMir, 0U, M_);
        PipeBarrier<PIPE_V>();
      } else {
        PipeBarrier<PIPE_ALL>();
        for (uint32_t c = 0U; c < M_; ++c) {
          aIm.SetValue(c, bRe.GetValue((M_ - c) & (M_ - 1U)));
        }
        PipeBarrier<PIPE_ALL>();
      }
      Add(aRe, aRe, aIm, M_);
      PipeBarrier<PIPE_V>();
      Muls(aRe, aRe, 0.5f, M_);
      SetFlag<HardEvent::V_MTE3>(0);
      WaitFlag<HardEvent::V_MTE3>(0);
      StoreFloatVec(wsBase_, tempScratchBase + static_cast<uint64_t>(r) * M_, aRe, M_);
      WaitMte3Done();
    }
    PipeBarrier<PIPE_ALL>();
    SyncAll();
    TransposeSingleRealPlane(tempScratchBase, dstHBase, N_, M_, btRNM, btCNM, aRe, bRe, transIdxNM);
    PipeBarrier<PIPE_ALL>();
    SyncAll();
  }

  __aicore__ inline void TransposeHBatchToWs(uint32_t bStart, uint32_t curSlots, bool bhOne,
                         uint64_t hReBase, uint64_t hImBase, uint64_t hSlotStride,
                         uint32_t btR, uint32_t btC,
                         const LocalTensor<float> &aRe,
                         const LocalTensor<float> &aIm,
                         const LocalTensor<float> &bRe,
                         const LocalTensor<float> &bIm,
                         const LocalTensor<float> &sc,
                         const GatherTables &gt,
                         const LocalTensor<uint32_t> &transIdx) {
    const uint32_t nTileR = N_ / btR;
    const uint32_t nTileC = M_ / btC;
    const uint32_t tilesPerSlot = nTileR * nTileC;
    const uint32_t hSlots = bhOne ? 1U : curSlots;
    const uint32_t totalTiles = hSlots * tilesPerSlot;
    const uint32_t tileElems = btR * btC;

    for (uint32_t task = coreId_; task < totalTiles; task += usedCores_) {
      const uint32_t s  = task / tilesPerSlot;
      const uint32_t t  = task % tilesPerSlot;
      const uint32_t tr = (t / nTileC) * btR;
      const uint32_t tc = (t % nTileC) * btC;
      const uint32_t bh = bhOne ? 0U : (bStart + s);
      const uint64_t hInBase = static_cast<uint64_t>(bh) * plane_;
      const uint64_t dRe = hReBase + static_cast<uint64_t>(s) * hSlotStride;
      const uint64_t dIm = hImBase + static_cast<uint64_t>(s) * hSlotStride;

      if (btC == M_) {
        LoadTypedVec(aRe, aIm, sc, gt, true, hInBase + static_cast<uint64_t>(tr) * M_, tileElems);
      } else {
        for (uint32_t r = 0U; r < btR; ++r) {
          LoadTypedVec(aRe[r * btC], aIm[r * btC], sc, gt, true,
                 hInBase + static_cast<uint64_t>(tr + r) * M_ + tc, btC);
        }
      }

      Gather(bRe, aRe, transIdx, 0U, tileElems);
      if constexpr (DTYPE_MODE == 2U) {
        Gather(bIm, aIm, transIdx, 0U, tileElems);
      }
      SetFlag<HardEvent::V_MTE3>(0);
      WaitFlag<HardEvent::V_MTE3>(0);

      if (btR == N_) {
        DataCopy(wsBase_[dRe + static_cast<uint64_t>(tc) * N_], bRe, tileElems);
        if constexpr (DTYPE_MODE == 2U) {
          DataCopy(wsBase_[dIm + static_cast<uint64_t>(tc) * N_], bIm, tileElems);
        }
      } else {
        for (uint32_t c = 0U; c < btC; ++c) {
          const uint64_t off = static_cast<uint64_t>(tc + c) * N_ + tr;
          StoreFloatVec(wsBase_, dRe + off, bRe[c * btR], btR);
          if constexpr (DTYPE_MODE == 2U) {
            StoreFloatVec(wsBase_, dIm + off, bIm[c * btR], btR);
          }
        }
      }
      WaitMte3Done();
    }
  }

  __aicore__ __attribute__((noinline)) void ProcessWorkspace() {
    const uint32_t bSlots = (mode_ >> 8U) & 0xFFU;
    const bool keepH = (mode_ >> 16U) != 0U;
    const bool realPack = (DTYPE_MODE < 2U && Bh_ == 1U);
    const uint32_t numLogical = realPack ? ((B_ + 1U) >> 1U) : B_;
    const bool dualTw = (M_ <= 2048U && N_ <= 2048U);

    LocalTensor<float> ub = ubBuf_.Get<float>();
    LocalTensor<float> aRe    = ub[0];
    LocalTensor<float> aIm    = dualTw ? ub[4096]  : ub[8192];
    LocalTensor<float> bRe    = dualTw ? ub[8192]  : ub[16384];
    LocalTensor<float> bIm    = dualTw ? ub[12288] : ub[24576];
    LocalTensor<float> twCosM = ub[32768];   // 1024 (dualTw) or 4096 (!dualTw)
    LocalTensor<float> twSinM = dualTw ? ub[33792] : ub[36864];
    LocalTensor<float> twCosN = dualTw ? ub[34816] : twCosM;
    LocalTensor<float> twSinN = dualTw ? ub[35840] : twSinM;
    LocalTensor<uint32_t> bitRevM = (dualTw ? ub[36864] : ub[45056]).ReinterpretCast<uint32_t>(); // 1024
    LocalTensor<uint32_t> bitRevN = (dualTw ? ub[37888] : ub[45056]).ReinterpretCast<uint32_t>(); // 1024
    LocalTensor<float> sc     = ub[40960];   // 2560 (10 * 256)
    LocalTensor<float> idxF   = ub[43520];   // 1536
    LocalTensor<uint32_t> transIdxNM  = ub[46080].ReinterpretCast<uint32_t>(); // 1024
    LocalTensor<uint32_t> transIdxMN  = ub[47104].ReinterpretCast<uint32_t>(); // 1024
    LocalTensor<uint32_t> smallColIdx = ub[48128].ReinterpretCast<uint32_t>(); // 256
    LocalTensor<uint32_t> smallRowIdx = ub[48384].ReinterpretCast<uint32_t>(); // 256

    const bool batch512M = dualTw && (M_ >= 16U && M_ <= 256U);
    const bool batch512N = dualTw && (N_ >= 16U && N_ <= 256U);
    Pease512Tables ptM, ptN;
    if (batch512M) {
      InitPease512Tables(ub[16384], M_, ptM);
    }
    if (batch512N) {
      if (N_ == M_) {
        ptN = ptM;
      } else {
        InitPease512Tables(ub[18176], N_, ptN);
      }
    }

    GatherTables gt;
    LocalTensor<uint32_t> idxStepBase, idxTwCur;
    InitPease1DTables(idxF, gt, idxStepBase, idxTwCur);

    uint32_t btRNM = 32U, btCNM = 32U, btRMN = 32U, btCMN = 32U;
    ComputeBlockDims(N_, M_, btRNM, btCNM);
    ComputeBlockDims(M_, N_, btRMN, btCMN);
    BuildRectTransIdx(transIdxNM, btRNM, btCNM);
    BuildRectTransIdx(transIdxMN, btRMN, btCMN);

    const uint32_t smallL = (M_ < 16U) ? M_ : ((N_ < 16U) ? N_ : 0U);
    if (smallL > 0U) {
      const uint32_t gLines = 256U / smallL;
      for (uint32_t g = 0U; g < gLines; ++g) {
        for (uint32_t k = 0U; k < smallL; ++k) {
          smallColIdx.SetValue(k * gLines + g, (g * smallL + k) * 4U);
          smallRowIdx.SetValue(g * smallL + k, (k * gLines + g) * 4U);
        }
      }
    }
    PipeBarrier<PIPE_ALL>();

    uint32_t wordOffM = 0U, wordOffN = 0U;
    uint32_t twLen = 0U;
    wordOffN = LoadTwiddlesFromPayload(twCosM, twSinM, bRe, tblGm_, wordOffM, M_, 0U);
    BuildPeaseBitRev1024(bitRevM, M_);
    twLen = M_;
    if (dualTw) {
      if (N_ == M_) {
        const uint32_t cpHalf = ((M_ >> 1U) < 8U) ? 8U : (M_ >> 1U);
        DataCopy(twCosN, twCosM, cpHalf);
        DataCopy(twSinN, twSinM, cpHalf);
        if (M_ >= 16U) {
          DataCopy(bitRevN, bitRevM, cpHalf);
        }
        PipeBarrier<PIPE_V>();
      } else {
        LoadTwiddlesFromPayload(twCosN, twSinN, bRe, tblGm_, wordOffN, N_, 0U);
        BuildPeaseBitRev1024(bitRevN, N_);
      }
    } else if (N_ == M_) {
      wordOffN = 0U;
    } else if (M_ < 16U && N_ >= 16U) {
      LoadTwiddlesFromPayload(twCosN, twSinN, bRe, tblGm_, wordOffN, N_, 0U);
      BuildPeaseBitRev1024(bitRevN, N_);
      twLen = N_;
    }

    // Workspace layout:
    //   Slot s in [0, bSlots): wsRe = 4*s*plane, wsIm = (4*s+1)*plane, wsTRe = (4*s+2)*plane, wsTIm = (4*s+3)*plane
    //   Dedicated H^T (when keepH): hKeepRe = 4*bSlots*plane, hKeepIm = (4*bSlots+1)*plane
    const uint64_t slotStride = plane_ * 4ULL;
    const uint64_t wsReBase  = 0ULL;
    const uint64_t wsImBase  = plane_;
    const uint64_t wsTReBase = plane_ * 2ULL;
    const uint64_t wsTImBase = plane_ * 3ULL;
    const uint64_t hKeepReBase = static_cast<uint64_t>(bSlots) * slotStride;
    const uint64_t hKeepImBase = hKeepReBase + plane_;

    if (keepH) {
      if (realPack) {
        BuildHEvenTransposedToWs(hKeepReBase, wsTReBase, btRNM, btCNM, aRe, aIm, bRe, sc, transIdxNM);
      } else {
        TransposeHBatchToWs(0U, 1U, true, hKeepReBase, hKeepImBase, 0ULL, btRNM, btCNM,
                  aRe, aIm, bRe, bIm, sc, gt, transIdxNM);
        PipeBarrier<PIPE_ALL>();
        SyncAll();
      }
    }

    const float invS = 1.0f / (static_cast<float>(static_cast<int32_t>(N_)) *
                   static_cast<float>(static_cast<int32_t>(M_)));

    for (uint32_t lBase = 0U; lBase < numLogical; lBase += bSlots) {
      const uint32_t curSlots = (numLogical - lBase < bSlots) ? (numLogical - lBase) : bSlots;

      // Phase 1: Parallel Row Forward FFT (length M_) across curSlots * N_ rows
      if (!dualTw && M_ >= 16U && twLen != M_) {
        LoadTwiddlesFromPayload(twCosM, twSinM, bRe, tblGm_, wordOffM, M_, 0U);
        BuildPeaseBitRev1024(bitRevM, M_);
        twLen = M_;
      }
      if (M_ < 16U && N_ >= 256U / M_) {
        const uint32_t gLines = 256U / M_;
        const uint32_t grpsPerSlot = N_ / gLines;
        const uint32_t totalGrps = curSlots * grpsPerSlot;
        for (uint32_t task = coreId_; task < totalGrps; task += usedCores_) {
          const uint32_t s = task / grpsPerSlot;
          const uint32_t r0 = (task % grpsPerSlot) * gLines;
          const uint32_t lb = lBase + s;
          if (realPack) {
            const uint32_t b0 = 2U * lb, b1 = b0 + 1U;
            LoadRealVecOnly(aRe, bRe, false, static_cast<uint64_t>(b0) * plane_ + static_cast<uint64_t>(r0) * M_, 256U);
            if (b1 < B_) {
              LoadRealVecOnly(aIm, bRe, false, static_cast<uint64_t>(b1) * plane_ + static_cast<uint64_t>(r0) * M_, 256U);
            } else {
              Duplicate(aIm, 0.0f, 256U);
              PipeBarrier<PIPE_V>();
            }
          } else {
            LoadTypedVec(aRe, aIm, bRe, gt, false, static_cast<uint64_t>(lb) * plane_ + static_cast<uint64_t>(r0) * M_, 256U);
          }
          FftBatch256Small(aRe, aIm, bRe, bIm, sc, smallColIdx, smallRowIdx, M_, false);
          SetFlag<HardEvent::V_MTE3>(0);
          WaitFlag<HardEvent::V_MTE3>(0);
          const uint64_t wsOff = static_cast<uint64_t>(s) * slotStride + static_cast<uint64_t>(r0) * M_;
          DataCopy(wsBase_[wsReBase + wsOff], aRe, 256U);
          DataCopy(wsBase_[wsImBase + wsOff], aIm, 256U);
          WaitMte3Done();
        }
      } else if (batch512M) {
        const uint32_t gLines = 512U / M_;
        const uint32_t grpsPerSlot = N_ / gLines;
        const uint32_t totalGrps = curSlots * grpsPerSlot;
        for (uint32_t task = coreId_; task < totalGrps; task += usedCores_) {
          const uint32_t s = task / grpsPerSlot;
          const uint32_t r0 = (task % grpsPerSlot) * gLines;
          const uint32_t lb = lBase + s;
          if (realPack) {
            const uint32_t b0 = 2U * lb, b1 = b0 + 1U;
            LoadRealVecOnly(aRe, bRe, false, static_cast<uint64_t>(b0) * plane_ + static_cast<uint64_t>(r0) * M_, 512U);
            if (b1 < B_) {
              LoadRealVecOnly(aIm, bRe, false, static_cast<uint64_t>(b1) * plane_ + static_cast<uint64_t>(r0) * M_, 512U);
            } else {
              Duplicate(aIm, 0.0f, 512U);
              PipeBarrier<PIPE_V>();
            }
          } else {
            LoadTypedVec(aRe, aIm, bRe, gt, false, static_cast<uint64_t>(lb) * plane_ + static_cast<uint64_t>(r0) * M_, 512U);
          }
          FftBatch512Pease(aRe, aIm, bRe, bIm, twCosM, twSinM, ptM, sc, M_, false);
          SetFlag<HardEvent::V_MTE3>(0);
          WaitFlag<HardEvent::V_MTE3>(0);
          const uint64_t wsOff = static_cast<uint64_t>(s) * slotStride + static_cast<uint64_t>(r0) * M_;
          DataCopy(wsBase_[wsReBase + wsOff], aRe, 512U);
          DataCopy(wsBase_[wsImBase + wsOff], aIm, 512U);
          WaitMte3Done();
        }
      } else {
        const uint32_t totalRows = curSlots * N_;
        for (uint32_t task = coreId_; task < totalRows; task += usedCores_) {
          const uint32_t s = task / N_;
          const uint32_t r = task % N_;
          const uint32_t lb = lBase + s;
          if (realPack) {
            const uint32_t b0 = 2U * lb, b1 = b0 + 1U;
            LoadRealVecOnly(aRe, bRe, false, static_cast<uint64_t>(b0) * plane_ + static_cast<uint64_t>(r) * M_, M_);
            if (b1 < B_) {
              LoadRealVecOnly(aIm, bRe, false, static_cast<uint64_t>(b1) * plane_ + static_cast<uint64_t>(r) * M_, M_);
            } else {
              Duplicate(aIm, 0.0f, M_);
              PipeBarrier<PIPE_V>();
            }
          } else {
            LoadTypedVec(aRe, aIm, bRe, gt, false, static_cast<uint64_t>(lb) * plane_ + static_cast<uint64_t>(r) * M_, M_);
          }
          PeaseFft1D(aRe, aIm, bRe, bIm, twCosM, twSinM, bitRevM, sc,
                 gt.idxInterleave, idxStepBase, idxTwCur, M_, false);
          SetFlag<HardEvent::V_MTE3>(0);
          WaitFlag<HardEvent::V_MTE3>(0);
          const uint64_t wsOff = static_cast<uint64_t>(s) * slotStride + static_cast<uint64_t>(r) * M_;
          StoreFloatVec(wsBase_, wsReBase + wsOff, aRe, M_);
          StoreFloatVec(wsBase_, wsImBase + wsOff, aIm, M_);
          WaitMte3Done();
        }
      }
      PipeBarrier<PIPE_ALL>();
      SyncAll();

      // Phase 2: Parallel Transpose ws[N_, M_] -> wsT[M_, N_] across curSlots
      TransposePlanesBatch(wsReBase, wsImBase, wsTReBase, wsTImBase, curSlots, slotStride,
                 N_, M_, btRNM, btCNM, aRe, aIm, bRe, bIm, transIdxNM);
      PipeBarrier<PIPE_ALL>();
      SyncAll();

      // Phase 2b: Prepare H^T (or H_even^T) if not already cached in hKeep
      uint64_t curHReBase = hKeepReBase;
      uint64_t curHImBase = hKeepImBase;
      uint64_t curHStride = 0ULL;
      if (!keepH) {
        curHReBase = wsReBase;
        curHImBase = wsImBase;
        if (realPack) {
          BuildHEvenTransposedToWs(wsReBase, wsImBase, btRNM, btCNM, aRe, aIm, bRe, sc, transIdxNM);
        } else {
          curHStride = (Bh_ == 1U) ? 0ULL : slotStride;
          TransposeHBatchToWs(lBase, curSlots, (Bh_ == 1U), wsReBase, wsImBase, slotStride,
                    btRNM, btCNM, aRe, aIm, bRe, bIm, sc, gt, transIdxNM);
          PipeBarrier<PIPE_ALL>();
          SyncAll();
        }
      }

      // Phase 3: Parallel Col FFT + Mul H^T + Col IFFT (length N_) across curSlots * M_ cols
      if (!dualTw && N_ >= 16U && twLen != N_) {
        LoadTwiddlesFromPayload(twCosN, twSinN, bRe, tblGm_, wordOffN, N_, 0U);
        BuildPeaseBitRev1024(bitRevN, N_);
        twLen = N_;
      }
      if (N_ < 16U && M_ >= 256U / N_) {
        const uint32_t gLines = 256U / N_;
        const uint32_t grpsPerSlot = M_ / gLines;
        const uint32_t totalGrps = curSlots * grpsPerSlot;
        for (uint32_t task = coreId_; task < totalGrps; task += usedCores_) {
          const uint32_t s = task / grpsPerSlot;
          const uint32_t c0 = (task % grpsPerSlot) * gLines;
          const uint64_t wsOff = static_cast<uint64_t>(s) * slotStride + static_cast<uint64_t>(c0) * N_;
          const uint64_t hOff  = static_cast<uint64_t>(s) * curHStride + static_cast<uint64_t>(c0) * N_;
          WaitPipeVBeforeMte2();
          DataCopy(aRe, wsBase_[wsTReBase + wsOff], 256U);
          DataCopy(aIm, wsBase_[wsTImBase + wsOff], 256U);
          SetFlag<HardEvent::MTE2_V>(0);
          WaitFlag<HardEvent::MTE2_V>(0);
          FftBatch256Small(aRe, aIm, bRe, bIm, sc, smallColIdx, smallRowIdx, N_, false);

          WaitPipeVBeforeMte2();
          DataCopy(bRe, wsBase_[curHReBase + hOff], 256U);
          if constexpr (DTYPE_MODE == 2U) {
            DataCopy(bIm, wsBase_[curHImBase + hOff], 256U);
          }
          SetFlag<HardEvent::MTE2_V>(0);
          WaitFlag<HardEvent::MTE2_V>(0);

          if constexpr (DTYPE_MODE == 2U) {
            Mul(sc[0 * FFT_CHUNK], aRe, bRe, 256U);
            Mul(sc[1 * FFT_CHUNK], aIm, bIm, 256U);
            Mul(sc[2 * FFT_CHUNK], aRe, bIm, 256U);
            Mul(sc[3 * FFT_CHUNK], aIm, bRe, 256U);
            PipeBarrier<PIPE_V>();
            Sub(aRe, sc[0 * FFT_CHUNK], sc[1 * FFT_CHUNK], 256U);
            Add(aIm, sc[2 * FFT_CHUNK], sc[3 * FFT_CHUNK], 256U);
            PipeBarrier<PIPE_V>();
          } else {
            Mul(aRe, aRe, bRe, 256U);
            Mul(aIm, aIm, bRe, 256U);
            PipeBarrier<PIPE_V>();
          }

          FftBatch256Small(aRe, aIm, bRe, bIm, sc, smallColIdx, smallRowIdx, N_, true);
          SetFlag<HardEvent::V_MTE3>(0);
          WaitFlag<HardEvent::V_MTE3>(0);
          DataCopy(wsBase_[wsTReBase + wsOff], aRe, 256U);
          DataCopy(wsBase_[wsTImBase + wsOff], aIm, 256U);
          WaitMte3Done();
        }
      } else if (batch512N) {
        const uint32_t gLines = 512U / N_;
        const uint32_t grpsPerSlot = M_ / gLines;
        const uint32_t totalGrps = curSlots * grpsPerSlot;
        for (uint32_t task = coreId_; task < totalGrps; task += usedCores_) {
          const uint32_t s = task / grpsPerSlot;
          const uint32_t c0 = (task % grpsPerSlot) * gLines;
          const uint64_t wsOff = static_cast<uint64_t>(s) * slotStride + static_cast<uint64_t>(c0) * N_;
          const uint64_t hOff  = static_cast<uint64_t>(s) * curHStride + static_cast<uint64_t>(c0) * N_;
          WaitPipeVBeforeMte2();
          DataCopy(aRe, wsBase_[wsTReBase + wsOff], 512U);
          DataCopy(aIm, wsBase_[wsTImBase + wsOff], 512U);
          SetFlag<HardEvent::MTE2_V>(0);
          WaitFlag<HardEvent::MTE2_V>(0);
          FftBatch512Pease(aRe, aIm, bRe, bIm, twCosN, twSinN, ptN, sc, N_, false);

          WaitPipeVBeforeMte2();
          DataCopy(bRe, wsBase_[curHReBase + hOff], 512U);
          if constexpr (DTYPE_MODE == 2U) {
            DataCopy(bIm, wsBase_[curHImBase + hOff], 512U);
          }
          SetFlag<HardEvent::MTE2_V>(0);
          WaitFlag<HardEvent::MTE2_V>(0);

          if constexpr (DTYPE_MODE == 2U) {
            Mul(sc[0],    aRe, bRe, 512U);
            Mul(sc[512],  aIm, bIm, 512U);
            Mul(sc[1024], aRe, bIm, 512U);
            Mul(sc[1536], aIm, bRe, 512U);
            PipeBarrier<PIPE_V>();
            Sub(aRe, sc[0],    sc[512],  512U);
            Add(aIm, sc[1024], sc[1536], 512U);
            PipeBarrier<PIPE_V>();
          } else {
            Mul(aRe, aRe, bRe, 512U);
            Mul(aIm, aIm, bRe, 512U);
            PipeBarrier<PIPE_V>();
          }

          FftBatch512Pease(aRe, aIm, bRe, bIm, twCosN, twSinN, ptN, sc, N_, true);
          SetFlag<HardEvent::V_MTE3>(0);
          WaitFlag<HardEvent::V_MTE3>(0);
          DataCopy(wsBase_[wsTReBase + wsOff], aRe, 512U);
          DataCopy(wsBase_[wsTImBase + wsOff], aIm, 512U);
          WaitMte3Done();
        }
      } else {
        const uint32_t totalCols = curSlots * M_;
        for (uint32_t task = coreId_; task < totalCols; task += usedCores_) {
          const uint32_t s = task / M_;
          const uint32_t c = task % M_;
          const uint64_t wsOff = static_cast<uint64_t>(s) * slotStride + static_cast<uint64_t>(c) * N_;
          const uint64_t hOff  = static_cast<uint64_t>(s) * curHStride + static_cast<uint64_t>(c) * N_;
          WaitPipeVBeforeMte2();
          LoadFloatVec(aRe, wsBase_, wsTReBase + wsOff, N_);
          LoadFloatVec(aIm, wsBase_, wsTImBase + wsOff, N_);
          SetFlag<HardEvent::MTE2_V>(0);
          WaitFlag<HardEvent::MTE2_V>(0);
          PeaseFft1D(aRe, aIm, bRe, bIm, twCosN, twSinN, bitRevN, sc,
                 gt.idxInterleave, idxStepBase, idxTwCur, N_, false);

          WaitPipeVBeforeMte2();
          LoadFloatVec(bRe, wsBase_, curHReBase + hOff, N_);
          if constexpr (DTYPE_MODE == 2U) {
            LoadFloatVec(bIm, wsBase_, curHImBase + hOff, N_);
          }
          SetFlag<HardEvent::MTE2_V>(0);
          WaitFlag<HardEvent::MTE2_V>(0);

          if constexpr (DTYPE_MODE == 2U) {
            for (uint32_t k0 = 0; k0 < N_; k0 += FFT_CHUNK) {
              uint32_t len = (N_ - k0 < FFT_CHUNK) ? (N_ - k0) : FFT_CHUNK;
              Mul(sc[0 * FFT_CHUNK], aRe[k0], bRe[k0], len);
              Mul(sc[1 * FFT_CHUNK], aIm[k0], bIm[k0], len);
              Mul(sc[2 * FFT_CHUNK], aRe[k0], bIm[k0], len);
              Mul(sc[3 * FFT_CHUNK], aIm[k0], bRe[k0], len);
              PipeBarrier<PIPE_V>();
              Sub(aRe[k0], sc[0 * FFT_CHUNK], sc[1 * FFT_CHUNK], len);
              Add(aIm[k0], sc[2 * FFT_CHUNK], sc[3 * FFT_CHUNK], len);
              PipeBarrier<PIPE_V>();
            }
          } else {
            Mul(aRe, aRe, bRe, N_);
            Mul(aIm, aIm, bRe, N_);
            PipeBarrier<PIPE_V>();
          }

          PeaseFft1D(aRe, aIm, bRe, bIm, twCosN, twSinN, bitRevN, sc,
                 gt.idxInterleave, idxStepBase, idxTwCur, N_, true);
          SetFlag<HardEvent::V_MTE3>(0);
          WaitFlag<HardEvent::V_MTE3>(0);
          StoreFloatVec(wsBase_, wsTReBase + wsOff, aRe, N_);
          StoreFloatVec(wsBase_, wsTImBase + wsOff, aIm, N_);
          WaitMte3Done();
        }
      }
      PipeBarrier<PIPE_ALL>();
      SyncAll();

      // Phase 4: Parallel Transpose wsT[M_, N_] -> ws[N_, M_] across curSlots
      TransposePlanesBatch(wsTReBase, wsTImBase, wsReBase, wsImBase, curSlots, slotStride,
                 M_, N_, btRMN, btCMN, aRe, aIm, bRe, bIm, transIdxMN);
      PipeBarrier<PIPE_ALL>();
      SyncAll();

      // Phase 5: Parallel Row IFFT + Scale + Store out
      if (!dualTw && M_ >= 16U && twLen != M_) {
        LoadTwiddlesFromPayload(twCosM, twSinM, bRe, tblGm_, wordOffM, M_, 0U);
        BuildPeaseBitRev1024(bitRevM, M_);
        twLen = M_;
      }
      if (M_ < 16U && N_ >= 256U / M_) {
        const uint32_t gLines = 256U / M_;
        const uint32_t grpsPerSlot = N_ / gLines;
        const uint32_t totalGrps = curSlots * grpsPerSlot;
        for (uint32_t task = coreId_; task < totalGrps; task += usedCores_) {
          const uint32_t s = task / grpsPerSlot;
          const uint32_t r0 = (task % grpsPerSlot) * gLines;
          const uint32_t lb = lBase + s;
          const uint64_t wsOff = static_cast<uint64_t>(s) * slotStride + static_cast<uint64_t>(r0) * M_;
          WaitPipeVBeforeMte2();
          DataCopy(aRe, wsBase_[wsReBase + wsOff], 256U);
          DataCopy(aIm, wsBase_[wsImBase + wsOff], 256U);
          SetFlag<HardEvent::MTE2_V>(0);
          WaitFlag<HardEvent::MTE2_V>(0);
          FftBatch256Small(aRe, aIm, bRe, bIm, sc, smallColIdx, smallRowIdx, M_, true);
          if (norm_ != 0U) {
            Muls(aRe, aRe, invS, 256U);
            if (realPack || DTYPE_MODE == 2U) {
              Muls(aIm, aIm, invS, 256U);
            }
            PipeBarrier<PIPE_V>();
          }
          if (realPack) {
            const uint32_t b0 = 2U * lb, b1 = b0 + 1U;
            StoreRealVecOnly(static_cast<uint64_t>(b0) * plane_ + static_cast<uint64_t>(r0) * M_, aRe, bRe, 256U);
            if (b1 < B_) {
              StoreRealVecOnly(static_cast<uint64_t>(b1) * plane_ + static_cast<uint64_t>(r0) * M_, aIm, bRe, 256U);
            }
          } else {
            StoreTypedVec(static_cast<uint64_t>(lb) * plane_ + static_cast<uint64_t>(r0) * M_, aRe, aIm, bRe, sc, gt, 256U);
          }
        }
      } else if (batch512M) {
        const uint32_t gLines = 512U / M_;
        const uint32_t grpsPerSlot = N_ / gLines;
        const uint32_t totalGrps = curSlots * grpsPerSlot;
        for (uint32_t task = coreId_; task < totalGrps; task += usedCores_) {
          const uint32_t s = task / grpsPerSlot;
          const uint32_t r0 = (task % grpsPerSlot) * gLines;
          const uint32_t lb = lBase + s;
          const uint64_t wsOff = static_cast<uint64_t>(s) * slotStride + static_cast<uint64_t>(r0) * M_;
          WaitPipeVBeforeMte2();
          DataCopy(aRe, wsBase_[wsReBase + wsOff], 512U);
          DataCopy(aIm, wsBase_[wsImBase + wsOff], 512U);
          SetFlag<HardEvent::MTE2_V>(0);
          WaitFlag<HardEvent::MTE2_V>(0);
          FftBatch512Pease(aRe, aIm, bRe, bIm, twCosM, twSinM, ptM, sc, M_, true);
          if (norm_ != 0U) {
            Muls(aRe, aRe, invS, 512U);
            if (realPack || DTYPE_MODE == 2U) {
              Muls(aIm, aIm, invS, 512U);
            }
            PipeBarrier<PIPE_V>();
          }
          if (realPack) {
            const uint32_t b0 = 2U * lb, b1 = b0 + 1U;
            StoreRealVecOnly(static_cast<uint64_t>(b0) * plane_ + static_cast<uint64_t>(r0) * M_, aRe, bRe, 512U);
            if (b1 < B_) {
              StoreRealVecOnly(static_cast<uint64_t>(b1) * plane_ + static_cast<uint64_t>(r0) * M_, aIm, bRe, 512U);
            }
          } else {
            StoreTypedVec(static_cast<uint64_t>(lb) * plane_ + static_cast<uint64_t>(r0) * M_, aRe, aIm, bRe, sc, gt, 512U);
          }
        }
      } else {
        const uint32_t totalRows = curSlots * N_;
        for (uint32_t task = coreId_; task < totalRows; task += usedCores_) {
          const uint32_t s = task / N_;
          const uint32_t r = task % N_;
          const uint32_t lb = lBase + s;
          const uint64_t wsOff = static_cast<uint64_t>(s) * slotStride + static_cast<uint64_t>(r) * M_;
          WaitPipeVBeforeMte2();
          LoadFloatVec(aRe, wsBase_, wsReBase + wsOff, M_);
          LoadFloatVec(aIm, wsBase_, wsImBase + wsOff, M_);
          SetFlag<HardEvent::MTE2_V>(0);
          WaitFlag<HardEvent::MTE2_V>(0);
          PeaseFft1D(aRe, aIm, bRe, bIm, twCosM, twSinM, bitRevM, sc,
                 gt.idxInterleave, idxStepBase, idxTwCur, M_, true);
          if (norm_ != 0U) {
            Muls(aRe, aRe, invS, M_);
            if (realPack || DTYPE_MODE == 2U) {
              Muls(aIm, aIm, invS, M_);
            }
            PipeBarrier<PIPE_V>();
          }
          if (realPack) {
            const uint32_t b0 = 2U * lb, b1 = b0 + 1U;
            StoreRealVecOnly(static_cast<uint64_t>(b0) * plane_ + static_cast<uint64_t>(r) * M_, aRe, bRe, M_);
            if (b1 < B_) {
              StoreRealVecOnly(static_cast<uint64_t>(b1) * plane_ + static_cast<uint64_t>(r) * M_, aIm, bRe, M_);
            }
          } else {
            StoreTypedVec(static_cast<uint64_t>(lb) * plane_ + static_cast<uint64_t>(r) * M_, aRe, aIm, bRe, sc, gt, M_);
          }
        }
      }
      PipeBarrier<PIPE_ALL>();
      SyncAll();
    }
  }

  TPipe pipe_;
  TBuf<TPosition::VECCALC> ubBuf_;

  GlobalTensor<half> fieldH_, hH_, outH_, wsHalf_;
  GlobalTensor<float> fieldF_, hF_, outF_, tblGm_, wsBase_;

  uint32_t B_ = 0, Bh_ = 0, N_ = 0, M_ = 0, norm_ = 0, mode_ = 0, usedCores_ = 1, coreId_ = 0;
  uint64_t plane_ = 0;
};

}  // namespace

template <uint32_t DTYPE_MODE, uint32_t KERNEL_PATH>
__global__ __aicore__ void fused_prop_step(GM_ADDR field, GM_ADDR h, GM_ADDR out,
                       GM_ADDR workspace, GM_ADDR tiling) {
  REGISTER_TILING_DEFAULT(FusedPropStepTilingData);
  if constexpr (KERNEL_PATH == 1U && DTYPE_MODE < 2U) {
    fps_tiny::Fast8<DTYPE_MODE> op;
    op.Run(field, h, out, tiling);
    return;
  }
  if constexpr ((KERNEL_PATH == 11U || KERNEL_PATH == 12U) && DTYPE_MODE < 2U) {
    fps_tiny::Float16x32<DTYPE_MODE, KERNEL_PATH == 11U> op;
    op.Run(field, h, out, tiling);
    return;
  }
  if constexpr (KERNEL_PATH == 16U && DTYPE_MODE == 2U) {
    fps_tiny_c64::Fast8C64 op;
    op.Run(field, h, out, tiling);
    return;
  }
  if constexpr (KERNEL_PATH == 17U && DTYPE_MODE == 2U) {
    fps_tiny_c64::Complex16x32 op;
    op.Run(field, h, out, tiling);
    return;
  }
  if constexpr ((KERNEL_PATH == 14U || KERNEL_PATH == 15U) && DTYPE_MODE == 0U) {
    fps_cube128::KernelCubeHartley<128U, 128U> op;
    op.FixedSquare<KERNEL_PATH == 14U>(field, h, out, tiling);
    return;
  }
  if constexpr (KERNEL_PATH == 18U && DTYPE_MODE == 1U) {
    fps_cube128_f32::KernelCube128F32 op;
    op.Run(field, h, out, tiling);
    return;
  }
  if constexpr (KERNEL_PATH == 19U && DTYPE_MODE == 2U) {
    fps_cube128_c64::KernelCubeHartleyC64 op;
    op.Run(field, h, out, tiling);
    return;
  }
  GET_TILING_DATA_WITH_STRUCT(FusedPropStepTilingHeader, tiling_data, tiling);
  GM_ADDR rawWs = workspace - tiling_data.sysWsBytes;
  const uint32_t N = tiling_data.N;
  const uint32_t M = tiling_data.M;

  if constexpr (KERNEL_PATH == 0U && DTYPE_MODE < 2U) {
    fps_tiny::KernelTinyHartley<DTYPE_MODE> op;
    op.Run(field, h, out, tiling, tiling_data);
  } else if constexpr (KERNEL_PATH == 20U && DTYPE_MODE == 1U) {
    InitSocState();
    fps_f32_512::KernelF32_512<true> op;
    op.Run(field, h, out, tiling, tiling_data);
  } else if constexpr (KERNEL_PATH == 21U && DTYPE_MODE == 1U) {
    InitSocState();
    fps_f32_512_3f16::KernelF32_512_3F16 op;
    op.Run(field, h, out, tiling, tiling_data);
  } else if constexpr (KERNEL_PATH == 22U && DTYPE_MODE == 1U) {
    InitSocState();
    fps_f32_1024::KernelF321024 op;
    op.Run(field, h, out, tiling, tiling_data);
  } else if constexpr (KERNEL_PATH == 23U && DTYPE_MODE == 2U) {
    InitSocState();
    fps_c64_512_f32::KernelC64_512_F32 op;
    op.Run(field, h, out, tiling, tiling_data);
  } else if constexpr (KERNEL_PATH == 24U && DTYPE_MODE == 2U) {
    InitSocState();
    fps_c64_512_f16::KernelC64_512F16 op;
    op.Run(field, h, out, tiling, tiling_data);
  } else if constexpr (KERNEL_PATH == 25U && DTYPE_MODE == 2U) {
    InitSocState();
    fps_c64_1024_f32::KernelC64Cube1024F32 op;
    op.Run(field, h, out, tiling, tiling_data);
  } else if constexpr (KERNEL_PATH == 2U && DTYPE_MODE == 0U) {
    if (N == 128U && M == 128U) {
      fps_cube128::KernelCubeHartley<128U, 128U> op;
      op.Run(field, h, out, tiling, tiling_data);
    } else if (N == 64U && M == 64U) {
      fps_cube128::KernelCubeHartley<64U, 64U> op;
      op.Run(field, h, out, tiling, tiling_data);
    } else if (N == 64U && M == 128U) {
      fps_cube128::KernelCubeHartley<64U, 128U> op;
      op.Run(field, h, out, tiling, tiling_data);
    } else if (N == 128U && M == 64U) {
      fps_cube128::KernelCubeHartley<128U, 64U> op;
      op.Run(field, h, out, tiling, tiling_data);
    } else if (N == 32U && M == 64U) {
      fps_cube128::KernelCubeHartley<32U, 64U> op;
      op.Run(field, h, out, tiling, tiling_data);
    } else if (N == 64U && M == 32U) {
      fps_cube128::KernelCubeHartley<64U, 32U> op;
      op.Run(field, h, out, tiling, tiling_data);
    } else if (N == 32U && M == 128U) {
      fps_cube128::KernelCubeHartley<32U, 128U> op;
      op.Run(field, h, out, tiling, tiling_data);
    } else {
      fps_cube128::KernelCubeHartley<128U, 32U> op;
      op.Run(field, h, out, tiling, tiling_data);
    }
  } else if constexpr (KERNEL_PATH == 3U && DTYPE_MODE == 0U) {
    InitSocState();
    if (N == 512U && M == 512U) {
      fps_cube_factored::KernelCubeVecRadix<16U, 32U, 32U, true> op;
      op.Run(field, h, out, rawWs, tiling, tiling_data);
    } else if (N == 256U && M == 512U) {
      fps_cube_factored::KernelCubeVecRadix<16U, 16U, 32U, true> op;
      op.Run(field, h, out, rawWs, tiling, tiling_data);
    } else {
      fps_cube_factored::KernelCubeVecRadix<16U, 32U, 16U, true> op;
      op.Run(field, h, out, rawWs, tiling, tiling_data);
    }
  } else if constexpr (KERNEL_PATH == 5U && DTYPE_MODE == 0U) {
    InitSocState();
    if (N == 1024U && M == 1024U) {
      fps_cube_factored::KernelCubeVecRadix<32U, 32U, 32U, true> op;
      op.Run(field, h, out, rawWs, tiling, tiling_data);
    } else if (N == 512U && M == 1024U) {
      fps_cube_factored::KernelCubeVecRadix<32U, 16U, 32U, true> op;
      op.Run(field, h, out, rawWs, tiling, tiling_data);
    } else {
      fps_cube_factored::KernelCubeVecRadix<32U, 32U, 16U, true> op;
      op.Run(field, h, out, rawWs, tiling, tiling_data);
    }
  } else if constexpr (KERNEL_PATH == 6U && DTYPE_MODE == 0U) {
    InitSocState();
    if (N == 512U && M == 512U) {
      fps_cube_factored::KernelCubeVecRadix<16U, 32U, 32U, false> op;
      op.Run(field, h, out, rawWs, tiling, tiling_data);
    } else if (N == 256U && M == 512U) {
      fps_cube_factored::KernelCubeVecRadix<16U, 16U, 32U, false> op;
      op.Run(field, h, out, rawWs, tiling, tiling_data);
    } else {
      fps_cube_factored::KernelCubeVecRadix<16U, 32U, 16U, false> op;
      op.Run(field, h, out, rawWs, tiling, tiling_data);
    }
  } else if constexpr (KERNEL_PATH == 7U && DTYPE_MODE == 0U) {
    InitSocState();
    if (N == 1024U && M == 1024U) {
      fps_cube_factored::KernelCubeFactored<1024U, 32U, 32U, false> op;
      op.Run(field, h, out, rawWs, tiling, tiling_data);
    } else if (N == 512U && M == 1024U) {
      fps_cube_factored::KernelCubeVecRadix<32U, 16U, 32U, false> op;
      op.Run(field, h, out, rawWs, tiling, tiling_data);
    } else {
      fps_cube_factored::KernelCubeVecRadix<32U, 32U, 16U, false> op;
      op.Run(field, h, out, rawWs, tiling, tiling_data);
    }
  } else if constexpr (KERNEL_PATH == 8U && DTYPE_MODE == 0U) {
    InitSocState();
    fps_cube_factored::KernelCubeFactored<2048U, 32U, 64U, true> op;
    op.Run(field, h, out, rawWs, tiling, tiling_data);
  } else if constexpr (KERNEL_PATH == 9U && DTYPE_MODE == 0U) {
    InitSocState();
    fps_cube_factored::KernelCubeFactored<2048U, 32U, 64U, false> op;
    op.Run(field, h, out, rawWs, tiling, tiling_data);
  } else if constexpr (KERNEL_PATH == 13U) {
    InitSocState();
    KernelFusedPropStep<DTYPE_MODE, false> op;
    op.Init(field, h, out, workspace, tiling, tiling_data);
    op.Process();
  } else {
    InitSocState();
    KernelFusedPropStep<DTYPE_MODE, true> op;
    op.Init(field, h, out, workspace, tiling, tiling_data);
    op.Process();
  }
}
