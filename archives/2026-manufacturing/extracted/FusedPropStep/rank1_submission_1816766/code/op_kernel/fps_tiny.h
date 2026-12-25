#pragma once
// Real Hartley kernels for Regime 1.
#include <type_traits>

#include "kernel_operator.h"
#include "fused_prop_step_tiling.h"

namespace fps_tiny {
using namespace AscendC;

template <uint32_t DTYPE_MODE>
class KernelTinyHartley {
public:
  __aicore__ inline void Run(GM_ADDR field, GM_ADDR h, GM_ADDR out, GM_ADDR tilingAddr,
                 const FusedPropStepTilingHeader &t) {
    if (t.N == 8U && t.M == 8U) {
      Run8x8(field, h, out, tilingAddr, t);
    } else if (t.N == 16U && t.M == 32U) {
      RunShapeCold<16U, 32U>(field, h, out, tilingAddr, t);
    } else if (t.N == 32U && t.M == 16U) {
      RunShapeCold<32U, 16U>(field, h, out, tilingAddr, t);
    } else if (t.N == 16U && t.M == 16U) {
      RunShapeCold<16U, 16U>(field, h, out, tilingAddr, t);
    } else if (t.N == 32U && t.M == 32U) {
      RunShapeCold<32U, 32U>(field, h, out, tilingAddr, t);
    } else if (t.N == 8U && t.M == 16U) {
      RunShapeCold<8U, 16U>(field, h, out, tilingAddr, t);
    } else if (t.N == 16U && t.M == 8U) {
      RunShapeCold<16U, 8U>(field, h, out, tilingAddr, t);
    } else if (t.N == 8U && t.M == 32U) {
      RunShapeCold<8U, 32U>(field, h, out, tilingAddr, t);
    } else {
      RunShapeCold<32U, 8U>(field, h, out, tilingAddr, t);
    }
  }

private:
  __aicore__ inline void BuildAlphaBeta(const LocalTensor<float> &alpha, const LocalTensor<float> &beta,
                      const LocalTensor<float> &hSrc, const LocalTensor<float> &sMir,
                      const LocalTensor<float> &t1, const LocalTensor<float> &t2,
                      const LocalTensor<uint32_t> &idxMir,
                      const LocalTensor<uint32_t> &idxRev, uint32_t plane) {
    Gather(sMir, hSrc, idxMir, 0U, plane);
    PipeBarrier<PIPE_V>();
    Add(t1, hSrc, sMir, plane);
    PipeBarrier<PIPE_V>();
    Gather(t2, t1, idxRev, 0U, plane);
    PipeBarrier<PIPE_V>();
    Add(alpha, t2, t1, plane);
    Sub(beta, t2, t1, plane);
    PipeBarrier<PIPE_V>();
  }

  // Ultra-compact 8.5 KB UB fast-path for 8x8 (Host pre-expanded w512 + interleaved h/x barriers):
  __aicore__ __attribute__((noinline)) void Run8x8(GM_ADDR field, GM_ADDR h, GM_ADDR out, GM_ADDR tilingAddr,
                           const FusedPropStepTilingHeader &t) {
    const uint32_t coreId = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t B = t.B;
    if (coreId >= B) {
      return;
    }
    const uint32_t Bh = t.Bh;
    const uint32_t usedCores = t.usedCores;

    GlobalTensor<uint32_t> tblGm;
    tblGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(tilingAddr) + 8, 640);

    GlobalTensor<half> fieldH, hH, outH;
    GlobalTensor<float> fieldF, hF, outF;
    if constexpr (DTYPE_MODE == 0U) {
      fieldH.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(field), static_cast<uint64_t>(B) * 64ULL);
      hH.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(h), static_cast<uint64_t>(Bh) * 64ULL);
      outH.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(out), static_cast<uint64_t>(B) * 64ULL);
    } else {
      fieldF.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(field), static_cast<uint64_t>(B) * 64ULL);
      hF.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(h), static_cast<uint64_t>(Bh) * 64ULL);
      outF.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(out), static_cast<uint64_t>(B) * 64ULL);
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 8448);
    LocalTensor<float> ub          = ubBuf.Get<float>();
    LocalTensor<uint32_t> tblU     = ub.ReinterpretCast<uint32_t>();
    LocalTensor<float> w512        = ub[0];
    LocalTensor<uint32_t> idxMir64 = tblU[512];
    LocalTensor<uint32_t> idxRev64 = tblU[576];

    LocalTensor<float> alpha     = ub[640];
    LocalTensor<float> beta      = ub[704];
    LocalTensor<float> inStage0  = ub[768];
    LocalTensor<float> inStage1  = ub[832];
    LocalTensor<float> hStage0   = ub[896];
    LocalTensor<float> hStage1   = ub[960];
    LocalTensor<float> outStage0 = ub[1024];
    LocalTensor<float> outStage1 = ub[1088];
    LocalTensor<float> xBuf      = ub[1152];
    LocalTensor<float> rBuf      = ub[1216];
    LocalTensor<float> sMir      = ub[1280];
    LocalTensor<float> t1        = ub[1344];
    LocalTensor<float> t2        = ub[1408];
    LocalTensor<float> hCastBuf  = ub[1472];
    LocalTensor<float> tmp512    = ub[1536];

    DataCopy(tblU, tblGm, 640);
    SetFlag<HardEvent::MTE2_V>(0);

    const uint32_t bh0 = (Bh == 1U) ? 0U : coreId;
    if constexpr (DTYPE_MODE == 0U) {
      LocalTensor<half> stH0 = inStage0.ReinterpretCast<half>();
      DataCopy(stH0[0],  fieldH[static_cast<uint64_t>(coreId) * 64ULL], 64);
      DataCopy(stH0[64], hH[static_cast<uint64_t>(bh0) * 64ULL], 64);
    } else {
      DataCopy(inStage0, fieldF[static_cast<uint64_t>(coreId) * 64ULL], 64);
      DataCopy(hStage0,  hF[static_cast<uint64_t>(bh0) * 64ULL], 64);
    }
    SetFlag<HardEvent::MTE2_V>(1);
    WaitFlag<HardEvent::MTE2_V>(0);

    uint32_t iter = 0U;
    for (uint32_t b = coreId; b < B; b += usedCores, ++iter) {
      const int32_t slot = static_cast<int32_t>(iter & 1U);
      const int32_t nextSlot = 1 - slot;
      const event_t curMte2Ev  = (slot == 0) ? static_cast<event_t>(1) : static_cast<event_t>(2);
      const event_t nextMte2Ev = (nextSlot == 0) ? static_cast<event_t>(1) : static_cast<event_t>(2);
      const event_t vMte3Ev    = static_cast<event_t>(slot);
      const bool canReleaseNext = (b + 2U * usedCores < B);

      if (b + usedCores < B) {
        if (iter >= 1U) {
          WaitFlag<HardEvent::V_MTE2>(nextSlot);
        }
        const uint32_t bNext = b + usedCores;
        if constexpr (DTYPE_MODE == 0U) {
          LocalTensor<half> stHN = ((nextSlot == 0) ? inStage0 : inStage1).ReinterpretCast<half>();
          DataCopy(stHN[0], fieldH[static_cast<uint64_t>(bNext) * 64ULL], 64);
          if (Bh > 1U) {
            DataCopy(stHN[64], hH[static_cast<uint64_t>(bNext) * 64ULL], 64);
          }
        } else {
          DataCopy((nextSlot == 0) ? inStage0 : inStage1, fieldF[static_cast<uint64_t>(bNext) * 64ULL], 64);
          if (Bh > 1U) {
            DataCopy((nextSlot == 0) ? hStage0 : hStage1, hF[static_cast<uint64_t>(bNext) * 64ULL], 64);
          }
        }
        SetFlag<HardEvent::MTE2_V>(nextMte2Ev);
      }

      WaitFlag<HardEvent::MTE2_V>(curMte2Ev);
      const LocalTensor<float> &curIn = (slot == 0) ? inStage0 : inStage1;
      const bool buildH = (iter == 0U || Bh > 1U);
      if constexpr (DTYPE_MODE == 0U) {
        LocalTensor<half> stHC = curIn.ReinterpretCast<half>();
        Cast(xBuf, stHC[0], RoundMode::CAST_NONE, 64);
        if (buildH) {
          Cast(hCastBuf, stHC[64], RoundMode::CAST_NONE, 64);
        }
        if (canReleaseNext) {
          SetFlag<HardEvent::V_MTE2>(slot);
        }
        PipeBarrier<PIPE_V>();
      }

      const LocalTensor<float> &xSrc = (DTYPE_MODE == 0U) ? xBuf : curIn;
      const LocalTensor<float> &hSrc = (DTYPE_MODE == 0U) ? hCastBuf : ((slot == 0) ? hStage0 : hStage1);
      if (buildH) {
        // Interleave BuildAlphaBeta (4 stages) with Forward 2D Hartley (4 stages) -> saves 4 barriers!
        Gather(sMir, hSrc, idxMir64, 0U, 64);
        Mul(tmp512, w512, xSrc, 64, 8, BinaryRepeatParams{1, 1, 1, 8, 8, 0});
        if constexpr (DTYPE_MODE == 1U) {
          if (canReleaseNext) {
            SetFlag<HardEvent::V_MTE2>(slot);
          }
        }
        PipeBarrier<PIPE_V>();

        Add(t1, hSrc, sMir, 64);
        BlockReduceSum<float>(rBuf, tmp512, 8, 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();

        Gather(t2, t1, idxRev64, 0U, 64);
        Mul(tmp512, w512, rBuf, 64, 8, BinaryRepeatParams{1, 1, 1, 8, 8, 0});
        PipeBarrier<PIPE_V>();

        Add(alpha, t2, t1, 64);
        Sub(beta,  t2, t1, 64);
        BlockReduceSum<float>(xBuf, tmp512, 8, 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
      } else {
        Mul(tmp512, w512, xSrc, 64, 8, BinaryRepeatParams{1, 1, 1, 8, 8, 0});
        if constexpr (DTYPE_MODE == 1U) {
          if (canReleaseNext) {
            SetFlag<HardEvent::V_MTE2>(slot);
          }
        }
        PipeBarrier<PIPE_V>();
        BlockReduceSum<float>(rBuf, tmp512, 8, 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Mul(tmp512, w512, rBuf, 64, 8, BinaryRepeatParams{1, 1, 1, 8, 8, 0});
        PipeBarrier<PIPE_V>();
        BlockReduceSum<float>(xBuf, tmp512, 8, 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
      }

      Gather(sMir, xBuf, idxMir64, 0U, 64);
      Mul(t1, xBuf, alpha, 64);
      PipeBarrier<PIPE_V>();
      Mul(t2, sMir, beta, 64);
      PipeBarrier<PIPE_V>();
      Add(xBuf, t1, t2, 64);
      PipeBarrier<PIPE_V>();

      Mul(tmp512, w512, xBuf, 64, 8, BinaryRepeatParams{1, 1, 1, 8, 8, 0});
      PipeBarrier<PIPE_V>();
      BlockReduceSum<float>(rBuf, tmp512, 8, 64, 1, 1, 8);
      PipeBarrier<PIPE_V>();

      Mul(tmp512, w512, rBuf, 64, 8, BinaryRepeatParams{1, 1, 1, 8, 8, 0});
      PipeBarrier<PIPE_V>();

      if (iter >= 2U) {
        WaitFlag<HardEvent::MTE3_V>(slot);
      }
      const LocalTensor<float> &curOut = (slot == 0) ? outStage0 : outStage1;
      if constexpr (DTYPE_MODE == 0U) {
        BlockReduceSum<float>(xBuf, tmp512, 8, 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        LocalTensor<half> outHC = curOut.ReinterpretCast<half>();
        Cast(outHC, xBuf, RoundMode::CAST_NONE, 64);
        SetFlag<HardEvent::V_MTE3>(vMte3Ev);
        WaitFlag<HardEvent::V_MTE3>(vMte3Ev);
        DataCopy(outH[static_cast<uint64_t>(b) * 64ULL], outHC, 64);
      } else {
        BlockReduceSum<float>(curOut, tmp512, 8, 64, 1, 1, 8);
        SetFlag<HardEvent::V_MTE3>(vMte3Ev);
        WaitFlag<HardEvent::V_MTE3>(vMte3Ev);
        DataCopy(outF[static_cast<uint64_t>(b) * 64ULL], curOut, 64);
      }
      if (canReleaseNext) {
        SetFlag<HardEvent::MTE3_V>(slot);
      }
    }
  }

  template <uint32_t LEN>
  __aicore__ inline void ExpandWDup(const LocalTensor<float> &wDup, const LocalTensor<float> &wSrc) {
    if constexpr (LEN == 8U) {
      const CopyRepeatParams cp8{1, 1, 1, 0};
      for (uint32_t k = 0U; k < 8U; ++k) {
        Copy(wDup[k * 64U], wSrc[k * 8U], 8, 8, cp8);
      }
    } else if constexpr (LEN == 16U) {
      const CopyRepeatParams cp16{1, 1, 8, 2};
      for (uint32_t d = 0U; d < 4U; ++d) {
        Copy(wDup[d * 16U], wSrc[0], 16, 16, cp16);
      }
    } else {
      const CopyRepeatParams cp32{1, 1, 8, 4};
      for (uint32_t d = 0U; d < 2U; ++d) {
        Copy(wDup[d * 32U], wSrc[0], 32, 32, cp32);
      }
    }
  }

  // Compile-time zero-branch contraction src[OTHER, LEN] -> dst[LEN, OTHER] for any LEN, OTHER in {8, 16, 32}!
  template <uint32_t LEN, uint32_t OTHER>
  __aicore__ inline void ContractAxis(const LocalTensor<float> &dst, const LocalTensor<float> &src,
                    const LocalTensor<float> &wDup, const LocalTensor<float> &tmp,
                    const LocalTensor<float> &mid0, const LocalTensor<float> &mid1,
                    bool releaseInSlot, int32_t slotToRelease, bool barrierAfter) {
    if constexpr (LEN == 8U) {
      constexpr uint32_t CHUNKS = OTHER >> 3U;  // 1, 2, or 4
      const BinaryRepeatParams rp8{1, 1, 1, static_cast<uint8_t>(OTHER), 8, 0};
      for (uint32_t ch = 0U; ch < CHUNKS; ++ch) {
        Mul(tmp[ch * 64U], wDup, src[ch * 64U], 64, 8, rp8);
      }
      if (releaseInSlot) {
        SetFlag<HardEvent::V_MTE2>(slotToRelease);
      }
      PipeBarrier<PIPE_V>();
      BlockReduceSum<float>(dst, tmp, static_cast<int32_t>(OTHER), 64, 1, 1, 8);
      if (barrierAfter) {
        PipeBarrier<PIPE_V>();
      }
    } else if constexpr (LEN == 16U) {
      constexpr uint32_t CHUNKS = OTHER >> 2U;  // 2, 4, or 8
      const BinaryRepeatParams rp16{1, 1, 1, static_cast<uint8_t>(OTHER * 2U), 8, 0};
      for (uint32_t ch = 0U; ch < CHUNKS; ++ch) {
        Mul(tmp[ch * 64U], wDup, src[ch * 64U], 64, 16, rp16);
      }
      if (releaseInSlot) {
        SetFlag<HardEvent::V_MTE2>(slotToRelease);
      }
      PipeBarrier<PIPE_V>();
      BlockReduceSum<float>(mid1, tmp, static_cast<int32_t>(OTHER * 4U), 64, 1, 1, 8);
      PipeBarrier<PIPE_V>();
      PairReduceSum<float>(dst, mid1, static_cast<int32_t>(OTHER >> 1U), 64, 1, 1, 8);
      if (barrierAfter) {
        PipeBarrier<PIPE_V>();
      }
    } else {
      if constexpr (OTHER <= 16U) {
        constexpr uint32_t CHUNKS = OTHER >> 1U;  // 4 or 8
        const BinaryRepeatParams rp32{1, 1, 1, static_cast<uint8_t>(OTHER * 4U), 8, 0};
        for (uint32_t ch = 0U; ch < CHUNKS; ++ch) {
          Mul(tmp[ch * 64U], wDup, src[ch * 64U], 64, 32, rp32);
        }
        if (releaseInSlot) {
          SetFlag<HardEvent::V_MTE2>(slotToRelease);
        }
        PipeBarrier<PIPE_V>();
        BlockReduceSum<float>(mid0[0], tmp[0], 128, 64, 1, 1, 8);
        if constexpr (OTHER == 16U) {
          BlockReduceSum<float>(mid0[1024], tmp[8192], 128, 64, 1, 1, 8);
        }
        PipeBarrier<PIPE_V>();
        PairReduceSum<float>(mid1, mid0, static_cast<int32_t>(OTHER * 2U), 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        PairReduceSum<float>(dst, mid1, static_cast<int32_t>(OTHER), 64, 1, 1, 8);
        if (barrierAfter) {
          PipeBarrier<PIPE_V>();
        }
      } else {
        const BinaryRepeatParams rp32Half{1, 1, 1, 128, 8, 0};
        for (uint32_t kh = 0U; kh < 2U; ++kh) {
          for (uint32_t ch = 0U; ch < 16U; ++ch) {
            Mul(tmp[ch * 64U], wDup[kh * 1024U], src[ch * 64U], 64, 16, rp32Half);
          }
          if (kh == 1U && releaseInSlot) {
            SetFlag<HardEvent::V_MTE2>(slotToRelease);
          }
          PipeBarrier<PIPE_V>();
          BlockReduceSum<float>(mid0[0],    tmp[0],    128, 64, 1, 1, 8);
          BlockReduceSum<float>(mid0[1024], tmp[8192], 128, 64, 1, 1, 8);
          PipeBarrier<PIPE_V>();
          PairReduceSum<float>(mid1, mid0, 32, 64, 1, 1, 8);
          PipeBarrier<PIPE_V>();
          PairReduceSum<float>(dst[kh * 512U], mid1, 16, 64, 1, 1, 8);
          if (kh == 0U || barrierAfter) {
            PipeBarrier<PIPE_V>();
          }
        }
      }
    }
  }

  template <uint32_t N, uint32_t M>
  __aicore__ __attribute__((noinline)) void RunShapeCold(GM_ADDR field, GM_ADDR h, GM_ADDR out, GM_ADDR tilingAddr,
                               const FusedPropStepTilingHeader &t) {
    RunShapeHot<N, M>(field, h, out, tilingAddr, t);
  }

  template <uint32_t N, uint32_t M>
  __aicore__ inline void RunShapeHot(GM_ADDR field, GM_ADDR h, GM_ADDR out, GM_ADDR tilingAddr,
                     const FusedPropStepTilingHeader &t) {
    const uint32_t coreId = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t B = t.B;
    if (coreId >= B) {
      return;
    }
    const uint32_t Bh = t.Bh;
    const uint32_t usedCores = t.usedCores;
    constexpr uint32_t plane    = N * M;
    constexpr uint32_t wMWords  = M * M;
    constexpr uint32_t wNWords  = (N == M) ? 0U : (N * N);
    constexpr uint32_t tblWords = wMWords + wNWords + 2U * plane;

    GlobalTensor<uint32_t> tblGm;
    tblGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(tilingAddr) + 8, tblWords);

    GlobalTensor<half> fieldH, hH, outH;
    GlobalTensor<float> fieldF, hF, outF;
    if constexpr (DTYPE_MODE == 0U) {
      fieldH.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(field), static_cast<uint64_t>(B) * plane);
      hH.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(h), static_cast<uint64_t>(Bh) * plane);
      outH.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(out), static_cast<uint64_t>(B) * plane);
    } else {
      fieldF.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(field), static_cast<uint64_t>(B) * plane);
      hF.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(h), static_cast<uint64_t>(Bh) * plane);
      outF.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(out), static_cast<uint64_t>(B) * plane);
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    constexpr uint32_t UB_BYTES = (plane <= 512U) ? (128U * 1024U) : (160U * 1024U);
    pipe.InitBuffer(ubBuf, UB_BYTES);
    LocalTensor<float> ub      = ubBuf.Get<float>();
    LocalTensor<uint32_t> tblU = ub.ReinterpretCast<uint32_t>();

    LocalTensor<float> wMSrc      = ub[0];
    LocalTensor<float> wNSrc      = (N == M) ? ub[0] : ub[wMWords];
    LocalTensor<uint32_t> idxMir  = tblU[wMWords + wNWords];
    LocalTensor<uint32_t> idxRev  = tblU[wMWords + wNWords + plane];

    constexpr uint32_t WM_DUP_SZ = (M == 32U) ? 2048U : ((M == 16U) ? 1024U : 512U);
    constexpr uint32_t WN_DUP_SZ = (N == M) ? 0U : ((N == 32U) ? 2048U : ((N == 16U) ? 1024U : 512U));
    LocalTensor<float> workF    = ub[tblWords];
    LocalTensor<float> wMDup    = workF[0];
    LocalTensor<float> wNDup    = (N == M) ? workF[0] : workF[WM_DUP_SZ];
    constexpr uint32_t BUF_BASE = WM_DUP_SZ + WN_DUP_SZ;
    LocalTensor<float> alphaF   = workF[BUF_BASE + 0U * plane];
    LocalTensor<float> betaF    = workF[BUF_BASE + 1U * plane];
    LocalTensor<float> inBuf0   = workF[BUF_BASE + 2U * plane];
    LocalTensor<float> inBuf1   = workF[BUF_BASE + 3U * plane];
    LocalTensor<float> hBuf0    = workF[BUF_BASE + 4U * plane];
    LocalTensor<float> hBuf1    = workF[BUF_BASE + 5U * plane];
    LocalTensor<float> outBuf0  = workF[BUF_BASE + 6U * plane];
    LocalTensor<float> outBuf1  = workF[BUF_BASE + 7U * plane];
    LocalTensor<float> rBuf     = workF[BUF_BASE + 8U * plane];
    LocalTensor<float> sBuf     = workF[BUF_BASE + 9U * plane];
    LocalTensor<float> sMir     = workF[BUF_BASE + 10U * plane];
    LocalTensor<float> t1       = workF[BUF_BASE + 11U * plane];
    LocalTensor<float> t2       = workF[BUF_BASE + 12U * plane];
    LocalTensor<float> mid0     = workF[BUF_BASE + 13U * plane];
    LocalTensor<float> mid1     = workF[BUF_BASE + 13U * plane + 2048U];
    LocalTensor<float> tmp16384 = workF[BUF_BASE + 13U * plane + 3072U];

    DataCopy(tblU, tblGm, tblWords);
    SetFlag<HardEvent::MTE2_V>(0);

    const uint32_t bh0 = (Bh == 1U) ? 0U : coreId;
    if constexpr (DTYPE_MODE == 0U) {
      LocalTensor<half> s0H = inBuf0.ReinterpretCast<half>();
      DataCopy(s0H[0],     fieldH[static_cast<uint64_t>(coreId) * plane], plane);
      DataCopy(s0H[plane], hH[static_cast<uint64_t>(bh0) * plane], plane);
    } else {
      DataCopy(inBuf0, fieldF[static_cast<uint64_t>(coreId) * plane], plane);
      DataCopy(hBuf0,  hF[static_cast<uint64_t>(bh0) * plane], plane);
    }
    SetFlag<HardEvent::MTE2_V>(1);

    WaitFlag<HardEvent::MTE2_V>(0);
    ExpandWDup<M>(wMDup, wMSrc);
    if constexpr (N != M) {
      ExpandWDup<N>(wNDup, wNSrc);
    }
    PipeBarrier<PIPE_V>();

    uint32_t iter = 0U;
    for (uint32_t b = coreId; b < B; b += usedCores, ++iter) {
      const int32_t slot = static_cast<int32_t>(iter & 1U);
      const int32_t nextSlot = 1 - slot;
      const event_t curMte2Ev  = (slot == 0) ? static_cast<event_t>(1) : static_cast<event_t>(2);
      const event_t nextMte2Ev = (nextSlot == 0) ? static_cast<event_t>(1) : static_cast<event_t>(2);
      const event_t vMte3Ev    = static_cast<event_t>(slot);

      if (b + usedCores < B) {
        if (iter >= 1U) {
          WaitFlag<HardEvent::V_MTE2>(nextSlot);
        }
        const uint32_t bNext = b + usedCores;
        if constexpr (DTYPE_MODE == 0U) {
          LocalTensor<half> sNH = ((nextSlot == 0) ? inBuf0 : inBuf1).ReinterpretCast<half>();
          DataCopy(sNH[0], fieldH[static_cast<uint64_t>(bNext) * plane], plane);
          if (Bh > 1U) {
            DataCopy(sNH[plane], hH[static_cast<uint64_t>(bNext) * plane], plane);
          }
        } else {
          DataCopy((nextSlot == 0) ? inBuf0 : inBuf1, fieldF[static_cast<uint64_t>(bNext) * plane], plane);
          if (Bh > 1U) {
            DataCopy((nextSlot == 0) ? hBuf0 : hBuf1, hF[static_cast<uint64_t>(bNext) * plane], plane);
          }
        }
        SetFlag<HardEvent::MTE2_V>(nextMte2Ev);
      }

      WaitFlag<HardEvent::MTE2_V>(curMte2Ev);
      const bool canReleaseNext = (b + 2U * usedCores < B);
      LocalTensor<float> curIn = sBuf;
      if constexpr (DTYPE_MODE == 0U) {
        LocalTensor<half> sCH = ((slot == 0) ? inBuf0 : inBuf1).ReinterpretCast<half>();
        Cast(sBuf, sCH[0], RoundMode::CAST_NONE, plane);
        if (iter == 0U || Bh > 1U) {
          Cast(hBuf0, sCH[plane], RoundMode::CAST_NONE, plane);
        }
        if (canReleaseNext) {
          SetFlag<HardEvent::V_MTE2>(slot);
        }
        PipeBarrier<PIPE_V>();
        if (iter == 0U || Bh > 1U) {
          BuildAlphaBeta(alphaF, betaF, hBuf0, sMir, t1, t2, idxMir, idxRev, plane);
        }
      } else {
        curIn = (slot == 0) ? inBuf0 : inBuf1;
        if (iter == 0U || Bh > 1U) {
          BuildAlphaBeta(alphaF, betaF, (slot == 0) ? hBuf0 : hBuf1, sMir, t1, t2, idxMir, idxRev, plane);
        }
      }

      ContractAxis<M, N>(rBuf, curIn, wMDup, tmp16384, mid0, mid1,
                 (DTYPE_MODE == 1U) && canReleaseNext, slot, true);
      ContractAxis<N, M>(sBuf, rBuf, wNDup, tmp16384, mid0, mid1, false, 0, true);

      Gather(sMir, sBuf, idxMir, 0U, plane);
      Mul(t1, sBuf, alphaF, plane);
      PipeBarrier<PIPE_V>();
      Mul(t2, sMir, betaF, plane);
      PipeBarrier<PIPE_V>();
      Add(sBuf, t1, t2, plane);
      PipeBarrier<PIPE_V>();

      ContractAxis<M, N>(rBuf, sBuf, wMDup, tmp16384, mid0, mid1, false, 0, true);

      if (iter >= 2U) {
        WaitFlag<HardEvent::MTE3_V>(slot);
      }
      const LocalTensor<float> &curOut = (slot == 0) ? outBuf0 : outBuf1;
      if constexpr (DTYPE_MODE == 0U) {
        ContractAxis<N, M>(sBuf, rBuf, wNDup, tmp16384, mid0, mid1, false, 0, true);
        LocalTensor<half> outStH = curOut.ReinterpretCast<half>();
        Cast(outStH, sBuf, RoundMode::CAST_RINT, plane);
        SetFlag<HardEvent::V_MTE3>(vMte3Ev);
        WaitFlag<HardEvent::V_MTE3>(vMte3Ev);
        DataCopy(outH[static_cast<uint64_t>(b) * plane], outStH, plane);
      } else {
        ContractAxis<N, M>(curOut, rBuf, wNDup, tmp16384, mid0, mid1, false, 0, false);
        SetFlag<HardEvent::V_MTE3>(vMte3Ev);
        WaitFlag<HardEvent::V_MTE3>(vMte3Ev);
        DataCopy(outF[static_cast<uint64_t>(b) * plane], curOut, plane);
      }
      if (canReleaseNext) {
        SetFlag<HardEvent::MTE3_V>(slot);
      }
    }
  }
};

// =========================================================================
// Device-side .rodata constant tables (zero host memcpy / zero GM tiling read)
// =========================================================================
constexpr double kCos64[17] = {
  1.0,
  0.99518472667219688624,
  0.98078528040323044913,
  0.95694033573220886494,
  0.92387953251128675613,
  0.88192126434835502971,
  0.83146961230254523708,
  0.77301045336273696081,
  0.70710678118654752440,
  0.63439328416364549822,
  0.55557023301960222474,
  0.47139673682599764856,
  0.38268343236508977173,
  0.29028467725446236764,
  0.19509032201612826785,
  0.09801714032956060199,
  0.0,
};

constexpr double Cos64(int32_t idx) {
  const uint32_t k = static_cast<uint32_t>(idx) & 63U;
  if (k <= 16U) return kCos64[k];
  if (k <= 32U) return -kCos64[32U - k];
  if (k <= 48U) return -kCos64[k - 32U];
  return kCos64[64U - k];
}

constexpr double Sin64(int32_t idx) {
  return Cos64(idx - 16);
}

struct alignas(32) Fast8Rodata {
  float w[64];
  uint32_t idxMir[64];
  uint32_t idxRev[8];
};

constexpr Fast8Rodata MakeFast8Rodata() {
  Fast8Rodata t{};
  constexpr float unit = 0.7071067811865475f;
  constexpr float w8[8] = {unit, 1.0f, unit, 0.0f, -unit, -1.0f, -unit, 0.0f};
  for (uint32_t u = 0U; u < 8U; ++u) {
    const uint32_t mu = (8U - u) & 7U;
    t.idxRev[u] = mu * 32U;
    for (uint32_t v = 0U; v < 8U; ++v) {
      const uint32_t mv = (8U - v) & 7U;
      t.w[u * 8U + v] = w8[(u * v) & 7U];
      t.idxMir[u * 8U + v] = (mu * 8U + mv) * 4U;
    }
  }
  return t;
}

inline constexpr __gm__ Fast8Rodata fast8Rodata = MakeFast8Rodata();

struct alignas(32) Float16x32Rodata {
  uint32_t high[256];
  uint32_t direct[288];
  uint32_t mirror[288];
  uint32_t rows[32];
  float axis0[8][64];
  float axis1[8][64];
};
static_assert(sizeof(Float16x32Rodata) == 7552);

constexpr Float16x32Rodata MakeFloat16x32Rodata() {
  Float16x32Rodata t{};
  constexpr double invSqrt32 = 0.17677669529663688110;
  constexpr double invSqrt16 = 0.25;
  constexpr double invRowDiv = 0.125;
  for (uint32_t s = 0U; s < 2U; ++s) {
    for (uint32_t p = 0U; p < 2U; ++p) {
      for (uint32_t k = 0U; k < 8U; ++k) {
        uint32_t v = 2U * k + p;
        if (s == 1U && v == 0U) {
          v = 16U;
        }
        const double invColNorm = (v == 0U || v == 16U) ? invSqrt32 : invSqrt16;
        for (uint32_t j = 0U; j < 8U; ++j) {
          const int32_t cIdx = static_cast<int32_t>(v) * (2 * static_cast<int32_t>(j) - 15);
          const int32_t rSign = (s != 0U) ? -1 : 1;
          const int32_t rIdx = rSign * static_cast<int32_t>((2U * k + p) * j * 4U);
          const uint32_t m = 2U * s + p;
          const float cv = static_cast<float>((s != 0U ? Sin64(cIdx) : Cos64(cIdx)) * invColNorm);
          const float rv = static_cast<float>((Cos64(rIdx) + Sin64(rIdx)) * invRowDiv);
          t.axis0[m][8U * k + j] = cv;
          t.axis1[m][8U * j + k] = cv;
          t.axis0[4U + m][8U * k + j] = rv;
          t.axis1[4U + m][8U * j + k] = rv;
        }
      }
    }
  }
  for (uint32_t n = 0U; n < 256U; ++n) {
    const uint32_t q = n / 128U, p = (n / 64U) % 2U, i = (n / 8U) % 8U, j = n % 8U;
    const uint32_t u = 2U * i + p, v = 2U * j + q;
    t.high[n] = 4U * (16U * (n / 8U) + 15U - j);
    t.direct[n] = 4U * (32U * u + v);
    t.mirror[n] = 4U * (32U * ((16U - u) % 16U) + (32U - v) % 32U);
    if (j == 0U) {
      t.rows[n / 8U] = 4U * (128U * q + 64U * p + 8U * (((16U - u) % 16U) / 2U));
    }
    if (j == 0U && q == 0U) {
      t.direct[256U + 8U * p + i] = 4U * (32U * u + 16U);
      t.mirror[256U + 8U * p + i] = 4U * (32U * ((16U - u) % 16U) + 16U);
    }
  }
  return t;
}

inline constexpr __gm__ Float16x32Rodata float16x32Rodata = MakeFloat16x32Rodata();

// Zero-tiling .rodata 8x8 fast path (norm=False, Bh=1), Level-0 V-pipe scheduled.
// Inlined directly into KERNEL_PATH=1 entry (_4/_5) to avoid cross-1MB cold jump penalty.
#pragma begin_pipe(V)
template <uint32_t DType>
class Fast8Transform {
public:
  using F = LocalTensor<float>;
  using IO = typename std::conditional<DType == 0, half, float>::type;

  __aicore__ inline void Compute(F ub) {
    auto tblU = ub.ReinterpretCast<uint32_t>();
    auto y = ub[0], x = ub[64], transfer = ub[128], row = ub[192], spec = ub[256];
    auto alpha = ub[320], beta = ub[384], sMir = ub[448], t1 = ub[512], t2 = ub[576];
    auto filtered = ub[640];
    auto w = ub[832];
    auto idxMir = tblU[896];
    auto idxRev = tblU[960];
    auto scratch = ub[1024];
    auto fieldIo = ub[1600].template ReinterpretCast<IO>();
    auto hIo     = ub[1664].template ReinterpretCast<IO>();
    auto outIo   = ub[1728].template ReinterpretCast<IO>();

    const BinaryRepeatParams transposed{9, 1, 0, 1, 0, 1};
    const BinaryRepeatParams one{1, 1, 1, 8, 8, 8};

    WaitFlag<HardEvent::MTE2_V>(0);
    if constexpr (DType == 0) {
      // Single 2-repeat Cast converts field[0..63] -> x and h[0..63] -> transfer together!
      Cast(x, fieldIo, RoundMode::CAST_NONE, 64, 2, {1, 1, 8, 4});
      WaitFlag<HardEvent::MTE2_V>(1);
      PipeBarrier<PIPE_V>();
      Mul(scratch, w, x, 64, 8, transposed);
      Gather(sMir, transfer, idxMir, 0U, 64, 1, 8);
    } else {
      x = fieldIo.template ReinterpretCast<float>();
      transfer = hIo.template ReinterpretCast<float>();
      // Launch forward Axis 1 Mul immediately while H finishes cold HBM load!
      Mul(scratch, w, x, 64, 8, transposed);
      WaitFlag<HardEvent::MTE2_V>(1);
      Gather(sMir, transfer, idxMir, 0U, 64, 1, 8);
    }
    PipeBarrier<PIPE_V>();
    Add(t1, transfer, sMir, 64, 1, one);
    BlockReduceSum<float>(row, scratch, 8, 64, 1, 1, 9);
    PipeBarrier<PIPE_V>();
    // The symmetrized transfer has the same value at (-u,v) and (u,-v).
    Gatherb(t2.template ReinterpretCast<uint32_t>(), t1.template ReinterpretCast<uint32_t>(), idxRev, 1, {1, 8});
    Mul(scratch, w, row, 64, 8, transposed);
    PipeBarrier<PIPE_V>();
    Add(alpha, t2, t1, 64, 1, one);
    Sub(beta, t2, t1, 64, 1, one);
    BlockReduceSum<float>(spec, scratch, 8, 64, 1, 1, 9);
    PipeBarrier<PIPE_V>();
    Gather(sMir, spec, idxMir, 0U, 64, 1, 8);
    Mul(filtered, spec, alpha, 64, 1, one);
    PipeBarrier<PIPE_V>();
    MulAddDst<float, float>(filtered, sMir, beta, 64, 1, one);
    PipeBarrier<PIPE_V>();
    Mul(scratch, w, filtered, 64, 8, transposed);
    PipeBarrier<PIPE_V>();
    BlockReduceSum<float>(row, scratch, 8, 64, 1, 1, 9);
    PipeBarrier<PIPE_V>();
    Mul(scratch, w, row, 64, 8, transposed);
    PipeBarrier<PIPE_V>();
    if constexpr (DType == 0) {
      BlockReduceSum<float>(y, scratch, 8, 64, 1, 1, 9);
      PipeBarrier<PIPE_V>();
      Cast(outIo, y, RoundMode::CAST_RINT, 64, 1, {1, 1, 4, 8});
    } else {
      BlockReduceSum<float>(outIo, scratch, 8, 64, 1, 1, 9);
    }
  }
};
#pragma end_pipe

template <uint32_t DType>
class Fast8 {
  using IO = typename std::conditional<DType == 0, half, float>::type;

public:
  __aicore__ inline void Run(GM_ADDR field, GM_ADDR h, GM_ADDR out, GM_ADDR) {
    const uint32_t batch = GetBlockIdx();
    GlobalTensor<IO> fieldGm, hGm, outGm;
    fieldGm.SetGlobalBuffer(reinterpret_cast<__gm__ IO *>(field));
    hGm.SetGlobalBuffer(reinterpret_cast<__gm__ IO *>(h));
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ IO *>(out));
    GlobalTensor<uint32_t> tblGm;
    tblGm.SetGlobalBuffer((__gm__ uint32_t *)&fast8Rodata, 136);

    LocalTensor<float> ub(TPosition::VECCALC, 0U, 2048U);
    auto tblU = ub.ReinterpretCast<uint32_t>();
    auto fieldIo = ub[1600].template ReinterpretCast<IO>();
    auto hIo     = ub[1664].template ReinterpretCast<IO>();
    auto outIo   = ub[1728].template ReinterpretCast<IO>();

    if constexpr (DType == 0) {
      // Pack fieldIo[0..63] and hIo[64..127] contiguously for single 2-repeat Cast; overlap rodata load!
      DataCopy(fieldIo, fieldGm[batch * 64], 64);
      DataCopy(fieldIo[64], hGm, 64);
      SetFlag<HardEvent::MTE2_V>(0);
      DataCopy(tblU[832], tblGm, 136);
      SetFlag<HardEvent::MTE2_V>(1);
    } else {
      // Load field + L2-hot rodata first so Mul starts while cold HBM h arrives!
      DataCopy(fieldIo, fieldGm[batch * 64], 64);
      DataCopy(tblU[832], tblGm, 136);
      SetFlag<HardEvent::MTE2_V>(0);
      DataCopy(hIo, hGm, 64);
      SetFlag<HardEvent::MTE2_V>(1);
    }

    Fast8Transform<DType> math;
    math.Compute(ub);

    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(outGm[batch * 64], outIo, 64);
  }
};

// One AIV handles one plane. Column reflection separates cosine and sine
// components. Opposite row-Hartley phases on those two components turn
// multiplication by a real transfer function into a local 2-by-2 filter.
#pragma begin_pipe(V)
template <uint32_t DType>
class Float16x32Transform {
public:
  using F = LocalTensor<float>;
  using IO = typename std::conditional<DType == 0U, half, float>::type;
  static constexpr int RawH = 512, Scratch = 1024, Transfer = Scratch + 4096, Reversed = Transfer + 512,
             Alpha = Reversed + 512, Beta = Alpha + 512;
  static constexpr int FieldIo = DType == 0U ? 6912 : 0, TransferIo = DType == 0U ? 7424 : RawH;
  static constexpr int Table = 7680, HighMap = 0, Direct = 256,
             Mirror = 544, ReversedRows = 832, IdxWords = 864,
             Axis0 = 864, Axis1 = 1376, TableWords = 1888;
private:
  // The two 256-element halves are the upper and lower eight rows.
  __aicore__ inline void Fold(F y, F x) {
    Add(y, x, x[256], 64, 4, {1, 1, 1, 8, 8, 8});
    Sub(y[256], x, x[256], 64, 4, {1, 1, 1, 8, 8, 8});
  }

  // Reduce eight dot products per repeat. Writing each tile transposed
  // makes the other axis contiguous for the next contraction.
  template <bool Row, bool Inverse>
  __aicore__ inline void Axis(F ub, F input) {
    constexpr int axisBase = Table + (Inverse ? Axis1 : Axis0);
#pragma unroll
    for (int tile = 0; tile < 8; ++tile) {
      const int matrix = Row ? 4 + 2 * (tile / 4) + tile % 2 : tile / 2;
      Mul(ub[Scratch + 512 * tile], input[64 * tile],
        ub[axisBase + 64 * matrix], 64, 8, {1, 1, 0, 8, 0, 1});
    }
    PipeBarrier<PIPE_V>();
    BlockReduceSum<float>(ub, ub[Scratch], 64, 64, 1, 1, 8);
    PipeBarrier<PIPE_V>();
  }

public:
  __aicore__ inline void Compute(F ub) {
    auto words = ub.template ReinterpretCast<uint32_t>();
    auto fieldIo = ub[FieldIo].template ReinterpretCast<IO>();
    const BinaryRepeatParams one{1, 1, 1, 8, 8, 8};
    WaitFlag<HardEvent::MTE2_V>(0);
    if constexpr (DType == 0U) {
      auto row = ub[Scratch].template ReinterpretCast<half>();
      auto col = ub[TransferIo - 256].template ReinterpretCast<half>();
      Add(row, fieldIo, fieldIo[256], 128, 2, one);
      Sub(row[256], fieldIo, fieldIo[256], 128, 2, one);
      PipeBarrier<PIPE_V>();
      const BinaryRepeatParams columns{1, 1, 1, 1, 2, 2};
      Add(col, row, row[16], 16, 16, columns);
      Sub(col[256], row, row[16], 16, 16, columns);
      PipeBarrier<PIPE_V>();
      WaitFlag<HardEvent::MTE2_V>(1);
      Cast(ub, col, RoundMode::CAST_NONE, 64, 16, {1, 1, 8, 4});
    } else {
      Fold(ub[Scratch], ub);
      PipeBarrier<PIPE_V>();
      const BinaryRepeatParams columns{1, 1, 1, 2, 4, 4};
      Add(ub, ub[Scratch], ub[Scratch + 16], 16, 16, columns);
      Sub(ub[256], ub[Scratch], ub[Scratch + 16], 16, 16, columns);
    }
    WaitFlag<HardEvent::MTE2_V>(2);
    PipeBarrier<PIPE_V>();
    Gather(ub[Reversed], ub[RawH], words[Table + Direct], 0U, 64, 9, 8);
    Gather(ub[Scratch], ub, words[Table + HighMap], 0U, 64, 4, 8);
    PipeBarrier<PIPE_V>();
    Add(ub[Transfer], ub[Reversed], ub[Reversed + 288], 64, 4, one);
    const BinaryRepeatParams halves{1, 2, 1, 8, 16, 8};
    Add(ub[RawH], ub, ub[Scratch], 64, 4, halves);
    Sub(ub[RawH + 256], ub, ub[Scratch], 64, 4, halves);
    Add(ub[Transfer + 256], ub[Reversed + 256], ub[Reversed + 544], 32, 1, one);
    PipeBarrier<PIPE_V>();
    Gatherb(words[Reversed], words[Transfer], words[Table + ReversedRows], 4, {1, 8});
    Brcb(ub[Beta + 256], ub[Transfer + 256], 2, {1, 8});
    PipeBarrier<PIPE_V>();
    Add(ub[Alpha], ub[Transfer], ub[Reversed], 64, 4, one);
    Add(ub[Alpha + 256], ub[Transfer], ub[Reversed], 64, 4, one);
    Sub(ub[Beta], ub[Transfer], ub[Reversed], 64, 4, one);
    WaitFlag<HardEvent::MTE2_V>(3);
    Axis<false, false>(ub, ub[RawH]);
    // The sine slot paired with DC represents the separate Nyquist bin.
    uint64_t nyquist[2] = {0x0101010101010101ULL, 0};
    Add(ub[Alpha + 256], ub[Beta + 256], ub[Beta + 256], nyquist, 2, one);
    Axis<true, false>(ub, ub);
    Mul(ub[Transfer], ub, ub[Alpha], 64, 8, one);
    PipeBarrier<PIPE_V>();
    MulAddDst<float>(ub[Transfer], ub[256], ub[Beta], 64, 4, one);
    MulAddDst<float>(ub[Transfer + 256], ub, ub[Beta], 64, 4, one);
    PipeBarrier<PIPE_V>();
    WaitFlag<HardEvent::MTE2_V>(4);
    Axis<false, true>(ub, ub[Transfer]);
    Axis<true, true>(ub, ub);
    // Undo reflection, reusing the forward map for the high eight taps.
    const BinaryRepeatParams alternating{2, 1, 1, 16, 8, 8};
    Add(ub[Scratch], ub, ub[256], 64, 4, alternating);
    Sub(ub[Scratch + 520], ub, ub[256], 64, 4, alternating);
    PipeBarrier<PIPE_V>();
    Gather(ub[Transfer], ub[Scratch + 512], words[Table + HighMap], 0U, 64, 4, 8);
    const BinaryRepeatParams low{4, 2, 2, 32, 16, 16};
    Add(ub[RawH], ub[Scratch], ub[Scratch + 256], 64, 2, low);
    Sub(ub[RawH + 16], ub[Scratch], ub[Scratch + 256], 64, 2, low);
    PipeBarrier<PIPE_V>();
    const BinaryRepeatParams high{4, 1, 1, 32, 8, 8};
    Add(ub[RawH + 8], ub[Transfer], ub[Transfer + 128], 64, 2, high);
    Sub(ub[RawH + 24], ub[Transfer], ub[Transfer + 128], 64, 2, high);
    PipeBarrier<PIPE_V>();
    Fold(ub, ub[RawH]);
    if constexpr (DType == 0U) {
      PipeBarrier<PIPE_V>();
      Cast(fieldIo, ub, RoundMode::CAST_RINT, 64, 8, {1, 1, 4, 8});
    }
  }
};
#pragma end_pipe

template <uint32_t DType, bool Broadcast>
class Float16x32 {
  using Transform = Float16x32Transform<DType>;
  using IO = typename Transform::IO;

public:
  __aicore__ inline void Run(GM_ADDR field, GM_ADDR h, GM_ADDR out, GM_ADDR) {
    const uint32_t batch = GetBlockIdx();
    GlobalTensor<IO> fieldGm, hGm, outGm;
    fieldGm.SetGlobalBuffer(reinterpret_cast<__gm__ IO *>(field));
    hGm.SetGlobalBuffer(reinterpret_cast<__gm__ IO *>(h));
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ IO *>(out));
    GlobalTensor<uint32_t> tableGm;
    tableGm.SetGlobalBuffer((__gm__ uint32_t *)&float16x32Rodata);
    LocalTensor<float> ub(TPosition::VECCALC, 0U, Transform::Table + Transform::TableWords);
    auto words = ub.template ReinterpretCast<uint32_t>();
    auto fieldIo = ub[Transform::FieldIo].template ReinterpretCast<IO>();
    auto hIo = ub[Transform::TransferIo].template ReinterpretCast<IO>();
    DataCopy(fieldIo, fieldGm[batch * 512], 512);
    SetFlag<HardEvent::MTE2_V>(0);
    DataCopy(hIo, hGm[(Broadcast ? 0U : batch) * 512], 512);
    if constexpr (DType == 0U) {
      SetFlag<HardEvent::MTE2_V>(1);
    }
    // Split L2-hot .rodata table loads so compute starts after 3.45 KiB idx load and hides 4 KiB axis loads!
    DataCopy(words[Transform::Table], tableGm, Transform::IdxWords);
    SetFlag<HardEvent::MTE2_V>(2);
    DataCopy(words[Transform::Table + Transform::Axis0], tableGm[Transform::Axis0], 512);
    SetFlag<HardEvent::MTE2_V>(3);
    DataCopy(words[Transform::Table + Transform::Axis1], tableGm[Transform::Axis1], 512);
    SetFlag<HardEvent::MTE2_V>(4);
    Transform math;
    math.Compute(ub);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(outGm[batch * 512], fieldIo, 512);
  }
};

}  // namespace fps_tiny
