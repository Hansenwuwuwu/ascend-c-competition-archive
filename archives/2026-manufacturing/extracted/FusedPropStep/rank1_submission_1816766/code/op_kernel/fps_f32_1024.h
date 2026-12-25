#pragma once
// PATH 22 (MIX_AIC_1_2, 0 B WS): Fused 4xINT8 (B=192, ex=1) Redundant Signed-Digit Ozaki All-Cube 32x32
// Real-Hartley Engine for fp32 1024x1024 (B >= 1, Bh in {1, B}, norm in {0, 1}, usedCores >= 12).
// V3:
//   - S_x1 = 32.0 (exact power-of-2), S_x2 = 48.0 (exact 48-bit 0.375 in Pass 3, exact split scaleHi+scaleLo in Pass 6)
//   - Fully Parallel Upward (D4..D0 -> q4..q1 independent) + Carry-Free Parallel Downward (u0..u3 -> y0..y3 in 1 wave!)
//     Eliminates all 10 serial M->FIX->MTE1->M chains per tile and all FP19 drift on r1/r2!
//   - K-Fused Mmad (K=64/96/128 for data diagonals, K=64 [-128,+M] and [-64,+1] for carries) + rotC L0C interleaving
//   - PassRowOuter linear 8 KiB DataCopy + contiguous 8 KiB NZ FixGm_REQ8 + overlapped next-tile l0bX prefetch
//   - PassCenterSlab Stage A (K=64 K-fused -> L1, zero double-write) + Stage B (Mmad 32x64 packed 4-q_grp, zero PipeBarrier<PIPE_M> for chunk>0)
//   - AIV: mask=128 i8<->f16 Cast, 4-op hardware-saturating F32RoundToI8, 1-repeat uint16 Swap32In64_I8,
//     fused Top+Bot FilterTopBotRowsExact, and 2-wave overlap for Pass 0 || Pass 1a and Pass 5b || Pass 6!

#include "kernel_operator.h"
#include "fused_prop_step_tiling.h"

namespace fps_f32_1024 {
using namespace AscendC;

class KernelF321024 {
public:
  static constexpr uint32_t N = 1024U;
  static constexpr uint32_t ROW_B = 1024U;
  static constexpr uint32_t SLICE_B = N * ROW_B;           // 1,048,576 bytes = 1 MiB per int8 slice
  static constexpr uint32_t BATCH_B = 4U * SLICE_B;        // 4,194,304 bytes = 4 MiB per batch
  static constexpr uint32_t PLANE_F = N * N;               // 1,048,576 floats = 4 MiB per batch
  static constexpr uint32_t OUTER_STRIDE_B = 32U * ROW_B;  // 32,768 bytes <= 65,535
  static constexpr uint64_t BPGM_OFFSET = 0x100000000000ULL;

  // Payload byte offsets (208 KiB total <= 256 KiB):
  static constexpr uint32_t OFF_H32_FWD = 0U;        // 4 * 1024 B
  static constexpr uint32_t OFF_H32_INV = 4096U;     // 4 * 1024 B
  static constexpr uint32_t OFF_M0      = 8192U;     // 4 * 1024 B
  static constexpr uint32_t OFF_M16     = 12288U;    // 4 * 1024 B
  static constexpr uint32_t OFF_CS      = 16384U;    // 15 * 3 * 4 * 1024 = 184,320 B
  static constexpr uint32_t OFF_DIAGS   = 200704U;   // 8 * 1024 B: [+2, +4, +6, +8, +10, -128, -64, +1]
  static constexpr uint32_t OFF_AIV_IDX = 208896U;   // 1024 * 4 B = 4096 B
  static constexpr uint32_t AIC_TBL_B   = 208896U;   // 204 KiB loaded once to AIC L1

  static constexpr uint32_t D_P2   = 0U;
  static constexpr uint32_t D_P4   = 1U;
  static constexpr uint32_t D_P6   = 2U;
  static constexpr uint32_t D_P8   = 3U;
  static constexpr uint32_t D_P10  = 4U;
  static constexpr uint32_t D_M128 = 5U;
  static constexpr uint32_t D_M64  = 6U;
  static constexpr uint32_t D_P1   = 7U;

  // K-fused weight set offsets inside a 13 KiB L0A slot:
  static constexpr uint32_t WS_W3 = 0U;       // [W0,W1,W2,W3] K=128 (4096 B)
  static constexpr uint32_t WS_W4 = 4096U;    // [W1,W2,W3]    K=96  (3072 B)
  static constexpr uint32_t WS_W2 = 7168U;    // [W0,W1,W2]    K=96  (3072 B)
  static constexpr uint32_t WS_W1 = 10240U;   // [W0,W1]       K=64  (2048 B)
  static constexpr uint32_t WS_W0 = 12288U;   // [W0]          K=32  (1024 B)
  static constexpr uint32_t WS_SZ = 13312U;   // 13 KiB

  __aicore__ inline void Run(GM_ADDR fieldAddr, GM_ADDR hAddr, GM_ADDR outAddr,
                             GM_ADDR tilingAddr, const FusedPropStepTilingHeader &t) {
    const uint32_t B = t.B;
    const uint32_t Bh = t.Bh;
    const uint32_t norm = t.norm;
    const uint32_t blocks = t.usedCores;
    if ASCEND_IS_AIC {
      RunCube(outAddr, tilingAddr, static_cast<uint32_t>(GetBlockIdx()), B, blocks);
    }
    if ASCEND_IS_AIV {
      const uint32_t ratio = static_cast<uint32_t>(GetTaskRation());
      const uint32_t aivId = static_cast<uint32_t>(GetBlockIdx());
      const uint32_t group = aivId / ratio;
      const uint32_t sub   = static_cast<uint32_t>(GetSubBlockIdx());
      RunVec(fieldAddr, hAddr, outAddr, tilingAddr, aivId, group, sub, blocks, blocks * ratio, B, Bh, norm);
    }
  }

private:
  // Shared Center Schedule: 64 * B slabs (16 pg * 4 chunk of 256 cols), (pg, chunk)-major, b-minor
  __aicore__ inline void GetCenterRange(uint32_t group, uint32_t blocks, uint32_t B,
                                        uint32_t &startOut, uint32_t &countOut) {
    const uint32_t total = 64U * B;
    const uint32_t base  = total / blocks;
    const uint32_t rem   = total % blocks;
    countOut = base + ((group < rem) ? 1U : 0U);
    startOut = group * base + ((group < rem) ? group : rem);
  }

  // =========================================================================
  // AIC Primitives (INT8 x INT8 -> INT32, signed REQ8 with bit46=1)
  // =========================================================================
  __aicore__ inline uint64_t MakeReq8Scalar(float scale) {
    const uint32_t u = *reinterpret_cast<const uint32_t *>(&scale);
    return (1ULL << 46) | static_cast<uint64_t>(u);
  }

  __aicore__ inline void AicBarrier() {
    CrossCoreSetFlag<0, PIPE_FIX>(7U);
    CrossCoreWaitFlag<0>(7U);
  }

  // Load K = 32*nSlices consecutive slices of 32x32 NZ into L0A zZ format!
  __aicore__ inline void LoadWSlices_L0A_zZ(const LocalTensor<int8_t> &dst,
                                            const LocalTensor<int8_t> &srcFirstSlice, uint32_t nSlices) {
    LoadData2DParams ld{};
    ld.repeatTimes = static_cast<uint8_t>(nSlices);
    ld.srcStride = 2;
    LoadData(dst[0U], srcFirstSlice[0U], ld);
    LoadData(dst[nSlices * 512U], srcFirstSlice[512U], ld);
  }

  // Load K = 32*nSlices transposed (W^T) slices of 32x32 NZ into L0A zZ format via dstFracGap!
  __aicore__ inline void LoadWSlicesT_L0A_zZ(const LocalTensor<int8_t> &dst,
                                             const LocalTensor<int8_t> &srcFirstSlice, uint32_t nSlices) {
    LoadData2dTransposeParams tp{};
    tp.repeatTimes = 1; tp.srcStride = 1; tp.dstGap = 0;
    tp.dstFracGap = static_cast<uint16_t>(nSlices - 1U);
    for (uint32_t s = 0U; s < nSlices; ++s) {
      LoadDataWithTranspose(dst[s * 512U], srcFirstSlice[s * 1024U], tp);
    }
  }

  // Load full 13 KiB K-fused weight set (W3, W4, W2, W1, W0) into L0A!
  template <bool TRANSPOSE>
  __aicore__ inline void LoadWSet_L0A(const LocalTensor<int8_t> &dstSet, const LocalTensor<int8_t> &srcL1_4) {
    if constexpr (!TRANSPOSE) {
      LoadWSlices_L0A_zZ(dstSet[WS_W3], srcL1_4[0U],    4U);
      LoadWSlices_L0A_zZ(dstSet[WS_W4], srcL1_4[1024U], 3U);
      LoadWSlices_L0A_zZ(dstSet[WS_W2], srcL1_4[0U],    3U);
      LoadWSlices_L0A_zZ(dstSet[WS_W1], srcL1_4[0U],    2U);
      LoadWSlices_L0A_zZ(dstSet[WS_W0], srcL1_4[0U],    1U);
    } else {
      LoadWSlicesT_L0A_zZ(dstSet[WS_W3], srcL1_4[0U],    4U);
      LoadWSlicesT_L0A_zZ(dstSet[WS_W4], srcL1_4[1024U], 3U);
      LoadWSlicesT_L0A_zZ(dstSet[WS_W2], srcL1_4[0U],    3U);
      LoadWSlicesT_L0A_zZ(dstSet[WS_W1], srcL1_4[0U],    2U);
      LoadWSlicesT_L0A_zZ(dstSet[WS_W0], srcL1_4[0U],    1U);
    }
  }

  // Load 2 diagonal matrices [dA, dB] into L0A zZ K=64 (2048 B)
  __aicore__ inline void LoadDiagPair_L0A_zZ(const LocalTensor<int8_t> &dst,
                                             const LocalTensor<int8_t> &dA, const LocalTensor<int8_t> &dB) {
    LoadData2DParams ld{}; ld.repeatTimes = 1; ld.srcStride = 1;
    LoadData(dst[0U],    dA[0U],   ld);
    LoadData(dst[512U],  dB[0U],   ld);
    LoadData(dst[1024U], dA[512U], ld);
    LoadData(dst[1536U], dB[512U], ld);
  }

  // Load 1 slice (32x32) of W^T or W into L0B nZ (1024 B)
  template <bool TRANSPOSE_W>
  __aicore__ inline void LoadW1_L0B(const LocalTensor<int8_t> &dst, const LocalTensor<int8_t> &src) {
    if constexpr (TRANSPOSE_W) {
      LoadData2DParams ld{}; ld.repeatTimes = 2; ld.srcStride = 1; ld.ifTranspose = false;
      LoadData(dst, src, ld);
    } else {
      LoadData2dTransposeParams tp{}; tp.repeatTimes = 1; tp.srcStride = 1; tp.dstGap = 0; tp.dstFracGap = 0;
      LoadDataWithTranspose(dst, src, tp);
    }
  }

  __aicore__ inline void LoadB32x256_I8(const LocalTensor<int8_t> &dstL0B, const LocalTensor<int8_t> &srcL1) {
    LoadData2dTransposeParams tp{};
    tp.repeatTimes = 8; tp.srcStride = 1; tp.dstGap = 1; tp.dstFracGap = 0;
    LoadDataWithTranspose(dstL0B, srcL1, tp);
  }

  __aicore__ inline void FixL1_REQ8(const LocalTensor<int8_t> &dst, const LocalTensor<int32_t> &src) {
    copy_matrix_cc_to_cbuf((__cbuf__ int8_t *)(dst.GetPhyAddr()),
                           (__cc__ int32_t *)(src.GetPhyAddr()),
                           0, 256U, 32U, 32U, 32U, 0, QuantMode_t::REQ8, 0, false, false);
  }

  __aicore__ inline void FixGm_REQ8(const GlobalTensor<int8_t> &dst, uint64_t dstOff,
                                    const LocalTensor<int32_t> &src,
                                    uint32_t dstStride, bool nz2nd) {
    copy_matrix_cc_to_gm(const_cast<__gm__ int8_t *>(dst.GetPhyAddr()) + dstOff,
                         (__cc__ int32_t *)(src.GetPhyAddr()),
                         0, 256U, 32U, dstStride, 32U, 0, QuantMode_t::REQ8, 0, false, nz2nd);
  }

  __aicore__ inline uint64_t OuterOff(bool isRow, uint32_t bBase, uint32_t ti) {
    const uint32_t b = bBase + (ti >> 7U);
    const uint32_t rem = ti & 127U;
    if (isRow) {
      return static_cast<uint64_t>(b) * BATCH_B + static_cast<uint64_t>(rem * 8U) * ROW_B;
    }
    return static_cast<uint64_t>(b) * BATCH_B + static_cast<uint64_t>(rem >> 2U) * ROW_B + (rem & 3U) * 256U;
  }

  // =========================================================================
  // V4 Outer Pass (PassRowOuter when IS_ROW=true, PassColOuter when IS_ROW=false)
  //   - Reordered Wave 1 (D4->l0c[3], D0->l0c[0], D1->l0c[1], D2->l0c[2], D3->l0c[3])
  //     matching Wave 3's L0C release order for 100% cross-tile Wave 3 FIX || Wave 1 M overlap!
  //   - Early LoadB(u0, u1) + overlapped Wave 3 y1 || FixL1(u2, u3) + next-tile l0bX prefetch during C1..C3!
  //   - Zero PipeBarrier<PIPE_FIX>() around set_quant_pre!
  // =========================================================================
  template <bool IS_ROW>
  __aicore__ inline void PassOuterV3(
    const GlobalTensor<int8_t> &outGm, uint32_t group, uint32_t blocks, uint32_t bStart, uint32_t bEnd,
    const LocalTensor<int8_t> &l0aRes, const LocalTensor<int8_t> &l0aWSet,
    const LocalTensor<int8_t> &l1X0, const LocalTensor<int8_t> &l1X1,
    const LocalTensor<int8_t> &l1U0, const LocalTensor<int8_t> &l1U1,
    const LocalTensor<int8_t> &l1U2, const LocalTensor<int8_t> &l1U3,
    const LocalTensor<int8_t> &l0bX,
    const LocalTensor<int8_t> &l0bU0, const LocalTensor<int8_t> &l0bU1,
    const LocalTensor<int8_t> &l0bU2, const LocalTensor<int8_t> &l0bU3,
    const LocalTensor<int32_t> &l0c) {
    if (bStart >= bEnd) return;
    const uint32_t total = (bEnd - bStart) * 128U;
    const uint32_t tStart = (group * total) / blocks;
    const uint32_t tEnd = ((group + 1U) * total) / blocks;
    if (tStart >= tEnd) return;

    constexpr uint32_t E = 8192U;
    constexpr uint32_t GM_STRIDE = IS_ROW ? 32U : OUTER_STRIDE_B;
    constexpr bool GM_NZ2ND = !IS_ROW;

    Nd2NzParams ndCol{};
    ndCol.ndNum = 1; ndCol.nValue = 32; ndCol.dValue = 256;
    ndCol.srcDValue = static_cast<uint16_t>(OUTER_STRIDE_B);
    ndCol.dstNzC0Stride = 32; ndCol.dstNzNStride = 1;

    LocalTensor<int8_t> l0aD       = l0aRes[0U];
    LocalTensor<int8_t> l0aM128_P4 = l0aRes[8192U];
    LocalTensor<int8_t> l0aM128_P6 = l0aRes[10240U];
    LocalTensor<int8_t> l0aM64_P1  = l0aRes[14336U];
    LocalTensor<int8_t> l0aW3      = l0aWSet[WS_W3];
    LocalTensor<int8_t> l0aW4      = l0aWSet[WS_W4];
    LocalTensor<int8_t> l0aW2      = l0aWSet[WS_W2];
    LocalTensor<int8_t> l0aW1      = l0aWSet[WS_W1];
    LocalTensor<int8_t> l0aW0      = l0aWSet[WS_W0];

    MmadParams m32{};  m32.m = 32;  m32.n = 256; m32.k = 32;  m32.cmatrixInitVal = false;
    MmadParams m64{};  m64.m = 32;  m64.n = 256; m64.k = 64;  m64.cmatrixInitVal = false;
    MmadParams m32i{}; m32i.m = 32; m32i.n = 256; m32i.k = 32; m32i.cmatrixInitVal = true;
    MmadParams m64i{}; m64i.m = 32; m64i.n = 256; m64i.k = 64; m64i.cmatrixInitVal = true;
    MmadParams m96i{}; m96i.m = 32; m96i.n = 256; m96i.k = 96; m96i.cmatrixInitVal = true;
    MmadParams m128i{};m128i.m = 32;m128i.n = 256;m128i.k = 128;m128i.cmatrixInitVal = true;

    const uint64_t q192   = MakeReq8Scalar(1.0f / 192.0f);
    const uint64_t q1     = MakeReq8Scalar(1.0f);
    const uint64_t q4_192 = MakeReq8Scalar(1.0f / (4.0f * 192.0f));
    const uint64_t q6_192 = MakeReq8Scalar(1.0f / (6.0f * 192.0f));

    // Prefetch first tile into l1X0 -> l0bX (reversed [X3,X2,X1,X0])
    uint64_t curOff = OuterOff(IS_ROW, bStart, tStart);
    #pragma unroll
    for (uint32_t s = 0U; s < 4U; ++s) {
      if constexpr (IS_ROW) {
        DataCopy(l1X0[s * E], outGm[curOff + static_cast<uint64_t>(s) * SLICE_B], E);
      } else {
        DataCopy(l1X0[s * E], outGm[curOff + static_cast<uint64_t>(s) * SLICE_B], ndCol);
      }
    }
    SetFlag<HardEvent::MTE2_MTE1>(0);
    WaitFlag<HardEvent::MTE2_MTE1>(0);
    LoadB32x256_I8(l0bX[0U * E], l1X0[3U * E]);
    LoadB32x256_I8(l0bX[1U * E], l1X0[2U * E]);
    LoadB32x256_I8(l0bX[2U * E], l1X0[1U * E]);
    LoadB32x256_I8(l0bX[3U * E], l1X0[0U * E]);
    SetFlag<HardEvent::MTE1_MTE2>(0);
    SetFlag<HardEvent::MTE1_M>(5);
    // Pre-mark all 4 L0C slots and l0bU0..3 free before loop!
    SetFlag<HardEvent::FIX_M>(0); SetFlag<HardEvent::FIX_M>(1);
    SetFlag<HardEvent::FIX_M>(2); SetFlag<HardEvent::FIX_M>(3);
    SetFlag<HardEvent::M_MTE1>(4);
    SetFlag<HardEvent::MTE1_FIX>(4);

    for (uint32_t ti = tStart; ti < tEnd; ++ti) {
      const uint32_t bk = (ti - tStart) & 1U;
      const uint32_t nbk = bk ^ 1U;
      const LocalTensor<int8_t> &nxtL1 = (nbk == 0U) ? l1X0 : l1X1;
      uint64_t nextOff = 0ULL;
      if (ti + 1U < tEnd) {
        nextOff = OuterOff(IS_ROW, bStart, ti + 1U);
        if (ti >= tStart + 1U) WaitFlag<HardEvent::MTE1_MTE2>(nbk);
        #pragma unroll
        for (uint32_t s = 0U; s < 4U; ++s) {
          if constexpr (IS_ROW) {
            DataCopy(nxtL1[s * E], outGm[nextOff + static_cast<uint64_t>(s) * SLICE_B], E);
          } else {
            DataCopy(nxtL1[s * E], outGm[nextOff + static_cast<uint64_t>(s) * SLICE_B], ndCol);
          }
        }
        SetFlag<HardEvent::MTE2_MTE1>(nbk);
      }

      // === WAVE 1: Reordered D4(3) -> D0(0) -> D1(1) -> D2(2) -> D3(3) matching Wave 3 FIX_M release! ===
      WaitFlag<HardEvent::MTE1_M>(5);
      WaitFlag<HardEvent::FIX_M>(3);
      Mmad(l0c[3U * E], l0aW4, l0bX[0U * E], m96i); SetFlag<HardEvent::M_FIX>(3);
      set_quant_pre(q4_192);
      WaitFlag<HardEvent::MTE1_FIX>(4); WaitFlag<HardEvent::M_FIX>(3); FixL1_REQ8(l1U3, l0c[3U * E]); SetFlag<HardEvent::FIX_MTE1>(3); SetFlag<HardEvent::FIX_M>(3);

      WaitFlag<HardEvent::FIX_M>(0);
      Mmad(l0c[0U * E], l0aW0, l0bX[3U * E], m32i);

      WaitFlag<HardEvent::FIX_M>(1);
      Mmad(l0c[1U * E], l0aW1, l0bX[2U * E], m64i); SetFlag<HardEvent::M_FIX>(1);
      WaitFlag<HardEvent::M_FIX>(1); FixL1_REQ8(l1U0, l0c[1U * E]); SetFlag<HardEvent::FIX_MTE1>(0); SetFlag<HardEvent::FIX_M>(1);

      WaitFlag<HardEvent::FIX_M>(2);
      Mmad(l0c[2U * E], l0aW2, l0bX[1U * E], m96i); SetFlag<HardEvent::M_FIX>(2);
      WaitFlag<HardEvent::M_FIX>(2); FixL1_REQ8(l1U1, l0c[2U * E]); SetFlag<HardEvent::FIX_MTE1>(1); SetFlag<HardEvent::FIX_M>(2);

      WaitFlag<HardEvent::FIX_M>(3);
      Mmad(l0c[3U * E], l0aW3, l0bX[0U * E], m128i); SetFlag<HardEvent::M_FIX>(3);
      SetFlag<HardEvent::M_MTE1>(5); // l0bX free!

      // Load q1, q2, q4 into l0bU0, l0bU1, l0bU3 in parallel with FixL1(q3)!
      WaitFlag<HardEvent::M_MTE1>(4);
      WaitFlag<HardEvent::FIX_MTE1>(0); LoadB32x256_I8(l0bU0, l1U0); SetFlag<HardEvent::MTE1_M>(0); SetFlag<HardEvent::MTE1_FIX>(0);
      WaitFlag<HardEvent::FIX_MTE1>(1); LoadB32x256_I8(l0bU1, l1U1); SetFlag<HardEvent::MTE1_M>(1); SetFlag<HardEvent::MTE1_FIX>(1);
      WaitFlag<HardEvent::FIX_MTE1>(3); LoadB32x256_I8(l0bU3, l1U3); SetFlag<HardEvent::MTE1_M>(3); SetFlag<HardEvent::MTE1_FIX>(3);

      set_quant_pre(q6_192);
      WaitFlag<HardEvent::M_FIX>(3); FixL1_REQ8(l1U2, l0c[3U * E]); SetFlag<HardEvent::FIX_MTE1>(2); SetFlag<HardEvent::FIX_M>(3);

      // === WAVE 2: C0..C3 -> u0..u3 & y0 -> GM ===
      set_quant_pre(q192);
      WaitFlag<HardEvent::MTE1_M>(0);
      Mmad(l0c[0U * E], l0aD[D_P4 * 1024U], l0bU0, m32); SetFlag<HardEvent::M_FIX>(0);
      WaitFlag<HardEvent::MTE1_FIX>(0); WaitFlag<HardEvent::M_FIX>(0);
      FixL1_REQ8(l1U0, l0c[0U * E]); SetFlag<HardEvent::FIX_MTE1>(0);
      FixGm_REQ8(outGm, curOff + 0ULL * SLICE_B, l0c[0U * E], GM_STRIDE, GM_NZ2ND); SetFlag<HardEvent::FIX_M>(0);

      WaitFlag<HardEvent::FIX_MTE1>(2); LoadB32x256_I8(l0bU2, l1U2); SetFlag<HardEvent::MTE1_M>(2); SetFlag<HardEvent::MTE1_FIX>(2);

      // Prefetch next tile's l0bX into l0b[0..32K) RIGHT NOW while C1,C2,C3 run on PIPE_M!
      if (ti + 1U < tEnd) {
        WaitFlag<HardEvent::M_MTE1>(5);
        WaitFlag<HardEvent::MTE2_MTE1>(nbk);
        LoadB32x256_I8(l0bX[0U * E], nxtL1[3U * E]);
        LoadB32x256_I8(l0bX[1U * E], nxtL1[2U * E]);
        LoadB32x256_I8(l0bX[2U * E], nxtL1[1U * E]);
        LoadB32x256_I8(l0bX[3U * E], nxtL1[0U * E]);
        SetFlag<HardEvent::MTE1_MTE2>(nbk);
        SetFlag<HardEvent::MTE1_M>(5);
      }

      WaitFlag<HardEvent::FIX_M>(1); WaitFlag<HardEvent::MTE1_M>(1);
      WaitFlag<HardEvent::FIX_M>(2); WaitFlag<HardEvent::MTE1_M>(2);
      WaitFlag<HardEvent::FIX_M>(3); WaitFlag<HardEvent::MTE1_M>(3);
      Mmad(l0c[1U * E], l0aM128_P4, l0bU0, m64);
      Mmad(l0c[2U * E], l0aM128_P6, l0bU1, m64);
      Mmad(l0c[3U * E], l0aM128_P4, l0bU2, m64);
      #pragma unroll
      for (uint32_t c = 0U; c < 5U; ++c) {
        Mmad(l0c[1U * E], l0aD[D_M128 * 1024U], l0bU0, m32);
        Mmad(l0c[2U * E], l0aD[D_M128 * 1024U], l0bU1, m32);
        Mmad(l0c[3U * E], l0aD[D_M128 * 1024U], l0bU2, m32);
      }
      SetFlag<HardEvent::M_FIX>(1); SetFlag<HardEvent::M_FIX>(2);
      SetFlag<HardEvent::M_MTE1>(0); SetFlag<HardEvent::M_MTE1>(1);

      WaitFlag<HardEvent::MTE1_FIX>(1); WaitFlag<HardEvent::M_FIX>(1);
      FixL1_REQ8(l1U1, l0c[1U * E]); SetFlag<HardEvent::FIX_MTE1>(1); SetFlag<HardEvent::FIX_M>(1);
      WaitFlag<HardEvent::MTE1_FIX>(2); WaitFlag<HardEvent::M_FIX>(2);
      FixL1_REQ8(l1U2, l0c[2U * E]); SetFlag<HardEvent::FIX_MTE1>(2); SetFlag<HardEvent::FIX_M>(2);

      // Overlap LoadB(u0, u1) with remaining 3 Mmads of C3 + FixL1(u2, u3)!
      WaitFlag<HardEvent::M_MTE1>(0); WaitFlag<HardEvent::FIX_MTE1>(0); LoadB32x256_I8(l0bU0, l1U0); SetFlag<HardEvent::MTE1_M>(0);
      WaitFlag<HardEvent::M_MTE1>(1); WaitFlag<HardEvent::FIX_MTE1>(1); LoadB32x256_I8(l0bU1, l1U1); SetFlag<HardEvent::MTE1_M>(1);

      #pragma unroll
      for (uint32_t c = 0U; c < 3U; ++c) Mmad(l0c[3U * E], l0aD[D_M128 * 1024U], l0bU2, m32);
      SetFlag<HardEvent::M_FIX>(3); SetFlag<HardEvent::M_MTE1>(3);
      WaitFlag<HardEvent::MTE1_FIX>(3); WaitFlag<HardEvent::M_FIX>(3);
      FixL1_REQ8(l1U3, l0c[3U * E]); SetFlag<HardEvent::FIX_MTE1>(3); SetFlag<HardEvent::FIX_M>(3);

      // Overlap y1 Mmad with LoadB(u2, u3) and FixL1(u3)!
      set_quant_pre(q1);
      WaitFlag<HardEvent::FIX_M>(0); WaitFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::MTE1_M>(1);
      Mmad(l0c[0U * E], l0aD[D_M128 * 1024U], l0bU0, m32);
      Mmad(l0c[0U * E], l0aM64_P1,            l0bU0, m64);
      SetFlag<HardEvent::M_FIX>(0);

      WaitFlag<HardEvent::M_MTE1>(3); WaitFlag<HardEvent::FIX_MTE1>(2); LoadB32x256_I8(l0bU2, l1U2); SetFlag<HardEvent::MTE1_M>(2);
      WaitFlag<HardEvent::FIX_MTE1>(3); LoadB32x256_I8(l0bU3, l1U3); SetFlag<HardEvent::MTE1_M>(3); SetFlag<HardEvent::MTE1_FIX>(4);

      WaitFlag<HardEvent::M_FIX>(0);
      FixGm_REQ8(outGm, curOff + 1ULL * SLICE_B, l0c[0U * E], GM_STRIDE, GM_NZ2ND); SetFlag<HardEvent::FIX_M>(0);

      WaitFlag<HardEvent::FIX_M>(1); WaitFlag<HardEvent::MTE1_M>(2);
      Mmad(l0c[1U * E], l0aD[D_M128 * 1024U], l0bU1, m32);
      Mmad(l0c[1U * E], l0aM64_P1,            l0bU1, m64);
      SetFlag<HardEvent::M_FIX>(1); WaitFlag<HardEvent::M_FIX>(1);
      FixGm_REQ8(outGm, curOff + 2ULL * SLICE_B, l0c[1U * E], GM_STRIDE, GM_NZ2ND); SetFlag<HardEvent::FIX_M>(1);

      WaitFlag<HardEvent::FIX_M>(2); WaitFlag<HardEvent::MTE1_M>(3);
      Mmad(l0c[2U * E], l0aD[D_M128 * 1024U], l0bU2, m32);
      Mmad(l0c[2U * E], l0aM64_P1,            l0bU2, m64);
      SetFlag<HardEvent::M_MTE1>(4); // l0bU0..3 free for next tile!
      SetFlag<HardEvent::M_FIX>(2); WaitFlag<HardEvent::M_FIX>(2);
      FixGm_REQ8(outGm, curOff + 3ULL * SLICE_B, l0c[2U * E], GM_STRIDE, GM_NZ2ND); SetFlag<HardEvent::FIX_M>(2);
      curOff = nextOff;
    }

    const uint32_t cnt = tEnd - tStart;
    if (cnt >= 1U) {
      WaitFlag<HardEvent::FIX_M>(0); WaitFlag<HardEvent::FIX_M>(1);
      WaitFlag<HardEvent::FIX_M>(2); WaitFlag<HardEvent::FIX_M>(3);
      WaitFlag<HardEvent::M_MTE1>(4); WaitFlag<HardEvent::M_MTE1>(5);
      WaitFlag<HardEvent::MTE1_FIX>(4);
      WaitFlag<HardEvent::MTE1_MTE2>((cnt - 1U) & 1U);
    }
    if (cnt >= 2U) WaitFlag<HardEvent::MTE1_MTE2>((cnt - 2U) & 1U);
    PipeBarrier<PIPE_ALL>();
  }

  // =========================================================================
  // V4 Zero-Drain Carry-Free Wave 2 + Wave 3 for Center Stages!
  //   - Overlaps LoadB(q1,q2,q4) with FixL1(q3), LoadB(u0,u1) with C2/C3, y1 with FixL1(u3)+LoadB(u2,u3)!
  //   - Runs NEXT-STAGE MTE1 prefetch (PREFETCH_MODE) during the 600ns C1..C3 PIPE_M window!
  //       PREFETCH_MODE == 0: none (Stage A top)
  //       PREFETCH_MODE == 1: Stage A bot -> Stage B top: LoadRowInnerW64(0..2) + LoadData(l0aX, l1T[0U])!
  //       PREFETCH_MODE == 2: Stage B top -> Stage B bot: LoadData(l0aX, l1T[32768U])!
  //       PREFETCH_MODE == 3: Stage B bot -> next slab: LoadWSet_L0A(nextPg, nextInv) if hasNext!
  //   - Leaves FIX_M(0,1,2,3) and M_MTE1(4) set on exit (ZERO full pipeline drains!)
  //   - If L1T_DONE_FLAG > 0 (Stage A: 5 for top, 6 for bot), sets FIX_MTE1(L1T_DONE_FLAG) after dstL1_4[3]!
  // =========================================================================
  template <bool TO_GM, bool IS_K64, int PREFETCH_MODE, bool PREF_INVERSE, int L1T_DONE_FLAG>
  __aicore__ inline void OzakiCarryFree_Wave23(
    const GlobalTensor<int8_t> &outGm, uint64_t dstBase,
    const LocalTensor<int8_t> &dstL1_4,
    const LocalTensor<int8_t> &l0aRes,
    const LocalTensor<int8_t> &l1U0, const LocalTensor<int8_t> &l1U1,
    const LocalTensor<int8_t> &l1U2, const LocalTensor<int8_t> &l1U3,
    const LocalTensor<int8_t> &l0bU0, const LocalTensor<int8_t> &l0bU1,
    const LocalTensor<int8_t> &l0bU2, const LocalTensor<int8_t> &l0bU3,
    const LocalTensor<int32_t> &l0c,
    // Optional prefetch context (compiled away when unused):
    const LocalTensor<int8_t> &l1Tbl, const LocalTensor<int8_t> &l1T,
    const LocalTensor<int8_t> &l0aW0, const LocalTensor<int8_t> &l0aW1, const LocalTensor<int8_t> &l0aW2,
    const LocalTensor<int8_t> &l0aX, const LocalTensor<int8_t> &l0bW64,
    uint32_t prefChunkOrPg, bool hasNextSlab) {
    constexpr uint32_t E = 8192U;
    LocalTensor<int8_t> l0aD       = l0aRes[0U];
    LocalTensor<int8_t> l0aM128_P4 = l0aRes[8192U];
    LocalTensor<int8_t> l0aM128_P6 = l0aRes[10240U];
    LocalTensor<int8_t> l0aM128_P8 = l0aRes[12288U];
    LocalTensor<int8_t> l0aM64_P1  = l0aRes[14336U];
    MmadParams m32{}; m32.m = 32; m32.n = 256; m32.k = 32; m32.cmatrixInitVal = false;
    MmadParams m64{}; m64.m = 32; m64.n = 256; m64.k = 64; m64.cmatrixInitVal = false;
    const uint64_t q192 = MakeReq8Scalar(1.0f / 192.0f);
    const uint64_t q1   = MakeReq8Scalar(1.0f);

    // Load q1, q2, q4 FIRST (already in L1 while FixL1(q3) runs!) -> immediately start C0!
    WaitFlag<HardEvent::M_MTE1>(4);
    WaitFlag<HardEvent::FIX_MTE1>(0); LoadB32x256_I8(l0bU0, l1U0); SetFlag<HardEvent::MTE1_M>(0); SetFlag<HardEvent::MTE1_FIX>(0);
    WaitFlag<HardEvent::FIX_MTE1>(1); LoadB32x256_I8(l0bU1, l1U1); SetFlag<HardEvent::MTE1_M>(1); SetFlag<HardEvent::MTE1_FIX>(1);
    WaitFlag<HardEvent::FIX_MTE1>(3); LoadB32x256_I8(l0bU3, l1U3); SetFlag<HardEvent::MTE1_M>(3); SetFlag<HardEvent::MTE1_FIX>(3);

    // === WAVE 2: C0 -> u0 (and y0 -> GM or dstL1_4[0]) ===
    set_quant_pre(q192);
    WaitFlag<HardEvent::MTE1_M>(0);
    Mmad(l0c[0U * E], l0aD[D_P4 * 1024U], l0bU0, m32); SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::MTE1_FIX>(0); WaitFlag<HardEvent::M_FIX>(0);
    if constexpr (TO_GM) {
      FixL1_REQ8(l1U0, l0c[0U * E]); SetFlag<HardEvent::FIX_MTE1>(0);
      FixGm_REQ8(outGm, dstBase + 0ULL * SLICE_B, l0c[0U * E], ROW_B, true); SetFlag<HardEvent::FIX_M>(0);
    } else {
      FixL1_REQ8(dstL1_4[0U], l0c[0U * E]); SetFlag<HardEvent::FIX_MTE1>(0); SetFlag<HardEvent::FIX_M>(0);
    }

    // Load q3 (l1U2) after C0 issued!
    WaitFlag<HardEvent::FIX_MTE1>(2); LoadB32x256_I8(l0bU2, l1U2); SetFlag<HardEvent::MTE1_M>(2); SetFlag<HardEvent::MTE1_FIX>(2);

    // === OVERLAPPED MTE1 PREFETCH FOR NEXT STAGE (hidden behind 600ns C1..C3 PIPE_M!) ===
    if constexpr (PREFETCH_MODE == 1) {
      // Stage A bot -> Stage B top: l0b[0..32K) and l0a[16K..55K) are DEAD after Wave 1!
      WaitFlag<HardEvent::M_MTE1>(5);
      LoadRowInnerW64<PREF_INVERSE>(l0bW64, l1Tbl, prefChunkOrPg, 0U, 2U);
      SetFlag<HardEvent::MTE1_M>(5);
      WaitFlag<HardEvent::M_MTE1>(6);
      WaitFlag<HardEvent::FIX_MTE1>(5); // l1T[0..32K) from Stage A top
      LoadData2DParams ldX{}; ldX.repeatTimes = 64; ldX.srcStride = 1;
      LoadData(l0aX, l1T[0U], ldX);
      SetFlag<HardEvent::MTE1_M>(6);
    } else if constexpr (PREFETCH_MODE == 2) {
      // Stage B top -> Stage B bot: l0aX is DEAD after Wave 1!
      WaitFlag<HardEvent::M_MTE1>(6);
      WaitFlag<HardEvent::FIX_MTE1>(6); // l1T[32K..64K) from Stage A bot
      LoadData2DParams ldX{}; ldX.repeatTimes = 64; ldX.srcStride = 1;
      LoadData(l0aX, l1T[32768U], ldX);
      SetFlag<HardEvent::MTE1_M>(6);
    } else if constexpr (PREFETCH_MODE == 3) {
      // Stage B bot -> next slab Stage A: l0aX is DEAD after Wave 1!
      WaitFlag<HardEvent::M_MTE1>(6);
      if (hasNextSlab) {
        if (prefChunkOrPg == 0U) {
          LoadWSet_L0A<PREF_INVERSE>(l0aW0, l1Tbl[OFF_M0]);
          LoadWSet_L0A<PREF_INVERSE>(l0aW1, l1Tbl[OFF_M16]);
        } else {
          const uint32_t wOff = OFF_CS + (prefChunkOrPg - 1U) * 3U * 4096U;
          LoadWSet_L0A<PREF_INVERSE>(l0aW0, l1Tbl[wOff + 0U]);
          LoadWSet_L0A<PREF_INVERSE>(l0aW1, l1Tbl[wOff + 4096U]);
          LoadWSet_L0A<PREF_INVERSE>(l0aW2, l1Tbl[wOff + 8192U]);
        }
        SetFlag<HardEvent::MTE1_M>(6);
      }
    }

    // Interleaved rotC across l0c[1], l0c[2], l0c[3]:
    WaitFlag<HardEvent::FIX_M>(1); WaitFlag<HardEvent::MTE1_M>(1);
    WaitFlag<HardEvent::FIX_M>(2); WaitFlag<HardEvent::MTE1_M>(2);
    WaitFlag<HardEvent::FIX_M>(3); WaitFlag<HardEvent::MTE1_M>(3);
    if constexpr (!IS_K64) {
      Mmad(l0c[1U * E], l0aM128_P4, l0bU0, m64);
      Mmad(l0c[2U * E], l0aM128_P6, l0bU1, m64);
      Mmad(l0c[3U * E], l0aM128_P4, l0bU2, m64);
      #pragma unroll
      for (uint32_t c = 0U; c < 5U; ++c) {
        Mmad(l0c[1U * E], l0aD[D_M128 * 1024U], l0bU0, m32);
        Mmad(l0c[2U * E], l0aD[D_M128 * 1024U], l0bU1, m32);
        Mmad(l0c[3U * E], l0aD[D_M128 * 1024U], l0bU2, m32);
      }
      SetFlag<HardEvent::M_FIX>(1); SetFlag<HardEvent::M_FIX>(2);
      SetFlag<HardEvent::M_MTE1>(0); SetFlag<HardEvent::M_MTE1>(1);
      WaitFlag<HardEvent::MTE1_FIX>(1); WaitFlag<HardEvent::M_FIX>(1);
      FixL1_REQ8(l1U1, l0c[1U * E]); SetFlag<HardEvent::FIX_MTE1>(1); SetFlag<HardEvent::FIX_M>(1);
      WaitFlag<HardEvent::MTE1_FIX>(2); WaitFlag<HardEvent::M_FIX>(2);
      FixL1_REQ8(l1U2, l0c[2U * E]); SetFlag<HardEvent::FIX_MTE1>(2); SetFlag<HardEvent::FIX_M>(2);

      // Early LoadB(u0, u1) overlapped with C3 tail!
      WaitFlag<HardEvent::M_MTE1>(0); WaitFlag<HardEvent::FIX_MTE1>(0);
      if constexpr (TO_GM) { LoadB32x256_I8(l0bU0, l1U0); } else { LoadB32x256_I8(l0bU0, dstL1_4[0U]); }
      SetFlag<HardEvent::MTE1_M>(0);
      WaitFlag<HardEvent::M_MTE1>(1); WaitFlag<HardEvent::FIX_MTE1>(1);
      LoadB32x256_I8(l0bU1, l1U1); SetFlag<HardEvent::MTE1_M>(1);

      #pragma unroll
      for (uint32_t c = 0U; c < 3U; ++c) Mmad(l0c[3U * E], l0aD[D_M128 * 1024U], l0bU2, m32);
      SetFlag<HardEvent::M_FIX>(3); SetFlag<HardEvent::M_MTE1>(3);
      WaitFlag<HardEvent::MTE1_FIX>(3); WaitFlag<HardEvent::M_FIX>(3);
      FixL1_REQ8(l1U3, l0c[3U * E]); SetFlag<HardEvent::FIX_MTE1>(3); SetFlag<HardEvent::FIX_M>(3);
    } else {
      Mmad(l0c[1U * E], l0aM128_P8, l0bU0, m64); // -128*q1 + 8*q2
      Mmad(l0c[2U * E], l0aM128_P8, l0bU1, m64); // -128*q2 + 8*q3
      Mmad(l0c[3U * E], l0aM128_P6, l0bU2, m64); // -128*q3 + 6*q4
      #pragma unroll
      for (uint32_t c = 0U; c < 5U; ++c) {
        Mmad(l0c[1U * E], l0aD[D_M128 * 1024U], l0bU0, m32);
        Mmad(l0c[2U * E], l0aD[D_M128 * 1024U], l0bU1, m32);
        Mmad(l0c[3U * E], l0aD[D_M128 * 1024U], l0bU2, m32);
      }
      SetFlag<HardEvent::M_FIX>(1); SetFlag<HardEvent::M_MTE1>(0);
      WaitFlag<HardEvent::MTE1_FIX>(1); WaitFlag<HardEvent::M_FIX>(1);
      FixL1_REQ8(l1U1, l0c[1U * E]); SetFlag<HardEvent::FIX_MTE1>(1); SetFlag<HardEvent::FIX_M>(1);

      // Early LoadB(u0) overlapped with 6 C2/C3 iterations!
      WaitFlag<HardEvent::M_MTE1>(0); WaitFlag<HardEvent::FIX_MTE1>(0);
      if constexpr (TO_GM) { LoadB32x256_I8(l0bU0, l1U0); } else { LoadB32x256_I8(l0bU0, dstL1_4[0U]); }
      SetFlag<HardEvent::MTE1_M>(0);

      #pragma unroll
      for (uint32_t c = 0U; c < 6U; ++c) {
        Mmad(l0c[2U * E], l0aD[D_M128 * 1024U], l0bU1, m32);
        Mmad(l0c[3U * E], l0aD[D_M128 * 1024U], l0bU2, m32);
      }
      SetFlag<HardEvent::M_FIX>(2); SetFlag<HardEvent::M_FIX>(3);
      SetFlag<HardEvent::M_MTE1>(1); SetFlag<HardEvent::M_MTE1>(3);
      WaitFlag<HardEvent::MTE1_FIX>(2); WaitFlag<HardEvent::M_FIX>(2);
      FixL1_REQ8(l1U2, l0c[2U * E]); SetFlag<HardEvent::FIX_MTE1>(2); SetFlag<HardEvent::FIX_M>(2);
      WaitFlag<HardEvent::MTE1_FIX>(3); WaitFlag<HardEvent::M_FIX>(3);
      FixL1_REQ8(l1U3, l0c[3U * E]); SetFlag<HardEvent::FIX_MTE1>(3); SetFlag<HardEvent::FIX_M>(3);

      // Early LoadB(u1) so y1 starts immediately while FixL1(u2, u3) run!
      WaitFlag<HardEvent::M_MTE1>(1); WaitFlag<HardEvent::FIX_MTE1>(1);
      LoadB32x256_I8(l0bU1, l1U1); SetFlag<HardEvent::MTE1_M>(1);
    }

    // === WAVE 3: Carry-Free y1, y2, y3 (y1 overlapped with LoadB(u2, u3) + FixL1(u3)!) ===
    set_quant_pre(q1);
    WaitFlag<HardEvent::FIX_M>(0); WaitFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::MTE1_M>(1);
    Mmad(l0c[0U * E], l0aD[D_M128 * 1024U], l0bU0, m32);
    Mmad(l0c[0U * E], l0aM64_P1,            l0bU0, m64);
    SetFlag<HardEvent::M_FIX>(0);

    WaitFlag<HardEvent::M_MTE1>(3); WaitFlag<HardEvent::FIX_MTE1>(2); LoadB32x256_I8(l0bU2, l1U2); SetFlag<HardEvent::MTE1_M>(2);
    WaitFlag<HardEvent::FIX_MTE1>(3); LoadB32x256_I8(l0bU3, l1U3); SetFlag<HardEvent::MTE1_M>(3); SetFlag<HardEvent::MTE1_FIX>(4);

    WaitFlag<HardEvent::M_FIX>(0);
    if constexpr (TO_GM) { FixGm_REQ8(outGm, dstBase + 1ULL * SLICE_B, l0c[0U * E], ROW_B, true); }
    else                 { FixL1_REQ8(dstL1_4[1U * E], l0c[0U * E]); }
    SetFlag<HardEvent::FIX_M>(0);

    WaitFlag<HardEvent::FIX_M>(1); WaitFlag<HardEvent::MTE1_M>(2);
    Mmad(l0c[1U * E], l0aD[D_M128 * 1024U], l0bU1, m32);
    Mmad(l0c[1U * E], l0aM64_P1,            l0bU1, m64);
    SetFlag<HardEvent::M_FIX>(1); WaitFlag<HardEvent::M_FIX>(1);
    if constexpr (TO_GM) { FixGm_REQ8(outGm, dstBase + 2ULL * SLICE_B, l0c[1U * E], ROW_B, true); }
    else                 { FixL1_REQ8(dstL1_4[2U * E], l0c[1U * E]); }
    SetFlag<HardEvent::FIX_M>(1);

    WaitFlag<HardEvent::FIX_M>(2); WaitFlag<HardEvent::MTE1_M>(3);
    Mmad(l0c[2U * E], l0aD[D_M128 * 1024U], l0bU2, m32);
    Mmad(l0c[2U * E], l0aM64_P1,            l0bU2, m64);
    SetFlag<HardEvent::M_MTE1>(4); // frees l0b[32K..64K) for next half-tile!
    SetFlag<HardEvent::M_FIX>(2); WaitFlag<HardEvent::M_FIX>(2);
    if constexpr (TO_GM) { FixGm_REQ8(outGm, dstBase + 3ULL * SLICE_B, l0c[2U * E], ROW_B, true); }
    else                 { FixL1_REQ8(dstL1_4[3U * E], l0c[2U * E]); }
    if constexpr (L1T_DONE_FLAG > 0) { SetFlag<HardEvent::FIX_MTE1>(L1T_DONE_FLAG); }
    SetFlag<HardEvent::FIX_M>(2);
  }

  // Stage A K=32 -> L1 (pg == 0), reordered Wave 1 (D4->3, D0->0, D1->1, D2->2, D3->3)
  template <int PREFETCH_MODE, bool PREF_INVERSE, int L1T_DONE_FLAG, bool RELEASE_L0A>
  __aicore__ inline void OzakiLeftK32_ToL1_V3(
    const GlobalTensor<int8_t> &dummyGm, const LocalTensor<int8_t> &dstL1_4,
    const LocalTensor<int8_t> &l0aRes, const LocalTensor<int8_t> &l0aWSet,
    const LocalTensor<int8_t> &l0bX,
    const LocalTensor<int8_t> &l1U0, const LocalTensor<int8_t> &l1U1,
    const LocalTensor<int8_t> &l1U2, const LocalTensor<int8_t> &l1U3,
    const LocalTensor<int8_t> &l0bU0, const LocalTensor<int8_t> &l0bU1,
    const LocalTensor<int8_t> &l0bU2, const LocalTensor<int8_t> &l0bU3,
    const LocalTensor<int32_t> &l0c,
    const LocalTensor<int8_t> &l1Tbl, const LocalTensor<int8_t> &l1T,
    const LocalTensor<int8_t> &l0aW0, const LocalTensor<int8_t> &l0aW1, const LocalTensor<int8_t> &l0aW2,
    const LocalTensor<int8_t> &l0aX, const LocalTensor<int8_t> &l0bW64, uint32_t chunk) {
    constexpr uint32_t E = 8192U;
    MmadParams m32i{}; m32i.m = 32; m32i.n = 256; m32i.k = 32; m32i.cmatrixInitVal = true;
    MmadParams m64i{}; m64i.m = 32; m64i.n = 256; m64i.k = 64; m64i.cmatrixInitVal = true;
    MmadParams m96i{}; m96i.m = 32; m96i.n = 256; m96i.k = 96; m96i.cmatrixInitVal = true;
    MmadParams m128i{};m128i.m = 32;m128i.n = 256;m128i.k = 128;m128i.cmatrixInitVal = true;
    const uint64_t q4_192 = MakeReq8Scalar(1.0f / (4.0f * 192.0f));
    const uint64_t q6_192 = MakeReq8Scalar(1.0f / (6.0f * 192.0f));

    WaitFlag<HardEvent::FIX_M>(3);
    Mmad(l0c[3U * E], l0aWSet[WS_W4], l0bX[0U * E], m96i); SetFlag<HardEvent::M_FIX>(3);
    set_quant_pre(q4_192);
    WaitFlag<HardEvent::MTE1_FIX>(4); WaitFlag<HardEvent::M_FIX>(3); FixL1_REQ8(l1U3, l0c[3U * E]); SetFlag<HardEvent::FIX_MTE1>(3); SetFlag<HardEvent::FIX_M>(3);

    WaitFlag<HardEvent::FIX_M>(0);
    Mmad(l0c[0U * E], l0aWSet[WS_W0], l0bX[3U * E], m32i);

    WaitFlag<HardEvent::FIX_M>(1);
    Mmad(l0c[1U * E], l0aWSet[WS_W1], l0bX[2U * E], m64i); SetFlag<HardEvent::M_FIX>(1);
    WaitFlag<HardEvent::M_FIX>(1); FixL1_REQ8(l1U0, l0c[1U * E]); SetFlag<HardEvent::FIX_MTE1>(0); SetFlag<HardEvent::FIX_M>(1);

    WaitFlag<HardEvent::FIX_M>(2);
    Mmad(l0c[2U * E], l0aWSet[WS_W2], l0bX[1U * E], m96i); SetFlag<HardEvent::M_FIX>(2);
    WaitFlag<HardEvent::M_FIX>(2); FixL1_REQ8(l1U1, l0c[2U * E]); SetFlag<HardEvent::FIX_MTE1>(1); SetFlag<HardEvent::FIX_M>(2);

    WaitFlag<HardEvent::FIX_M>(3);
    Mmad(l0c[3U * E], l0aWSet[WS_W3], l0bX[0U * E], m128i); SetFlag<HardEvent::M_FIX>(3);
    SetFlag<HardEvent::M_MTE1>(5); // l0bX0 free!
    if constexpr (RELEASE_L0A) { SetFlag<HardEvent::M_MTE1>(6); }
    set_quant_pre(q6_192);
    WaitFlag<HardEvent::M_FIX>(3); FixL1_REQ8(l1U2, l0c[3U * E]); SetFlag<HardEvent::FIX_MTE1>(2); SetFlag<HardEvent::FIX_M>(3);

    OzakiCarryFree_Wave23<false, false, PREFETCH_MODE, PREF_INVERSE, L1T_DONE_FLAG>(
      dummyGm, 0ULL, dstL1_4, l0aRes,
      l1U0, l1U1, l1U2, l1U3, l0bU0, l0bU1, l0bU2, l0bU3, l0c,
      l1Tbl, l1T, l0aW0, l0aW1, l0aW2, l0aX, l0bW64, chunk, false);
  }

  // Stage A K=64 -> L1 (pg >= 1, M=[0,4,8,8,6]), reordered Wave 1 (D4->3, D0->0, D1->1, D2->2, D3->3)
  template <int PREFETCH_MODE, bool PREF_INVERSE, int L1T_DONE_FLAG, bool RELEASE_X0_L0A>
  __aicore__ inline void OzakiLeftK64_ToL1_V3(
    const GlobalTensor<int8_t> &dummyGm, const LocalTensor<int8_t> &dstL1_4,
    const LocalTensor<int8_t> &l0aRes,
    const LocalTensor<int8_t> &l0aWA, const LocalTensor<int8_t> &l0aWB,
    const LocalTensor<int8_t> &l0bX0, const LocalTensor<int8_t> &l0bX1,
    const LocalTensor<int8_t> &l1U0, const LocalTensor<int8_t> &l1U1,
    const LocalTensor<int8_t> &l1U2, const LocalTensor<int8_t> &l1U3,
    const LocalTensor<int8_t> &l0bU0, const LocalTensor<int8_t> &l0bU1,
    const LocalTensor<int8_t> &l0bU2, const LocalTensor<int8_t> &l0bU3,
    const LocalTensor<int32_t> &l0c,
    const LocalTensor<int8_t> &l1Tbl, const LocalTensor<int8_t> &l1T,
    const LocalTensor<int8_t> &l0aW0, const LocalTensor<int8_t> &l0aW1, const LocalTensor<int8_t> &l0aW2,
    const LocalTensor<int8_t> &l0aX, const LocalTensor<int8_t> &l0bW64, uint32_t chunk) {
    constexpr uint32_t E = 8192U;
    MmadParams m32{};  m32.m = 32;  m32.n = 256; m32.k = 32;  m32.cmatrixInitVal = false;
    MmadParams m64{};  m64.m = 32;  m64.n = 256; m64.k = 64;  m64.cmatrixInitVal = false;
    MmadParams m96{};  m96.m = 32;  m96.n = 256; m96.k = 96;  m96.cmatrixInitVal = false;
    MmadParams m128{}; m128.m = 32; m128.n = 256; m128.k = 128; m128.cmatrixInitVal = false;
    MmadParams m32i = m32;  m32i.cmatrixInitVal = true;
    MmadParams m64i = m64;  m64i.cmatrixInitVal = true;
    MmadParams m96i = m96;  m96i.cmatrixInitVal = true;
    MmadParams m128i = m128; m128i.cmatrixInitVal = true;
    const uint64_t q4_192 = MakeReq8Scalar(1.0f / (4.0f * 192.0f));
    const uint64_t q6_192 = MakeReq8Scalar(1.0f / (6.0f * 192.0f));
    const uint64_t q8_192 = MakeReq8Scalar(1.0f / (8.0f * 192.0f));

    // D4 -> q4 (M4=6) into l0c[3]
    WaitFlag<HardEvent::FIX_M>(3);
    Mmad(l0c[3U * E], l0aWA[WS_W4], l0bX0[0U * E], m96i);
    Mmad(l0c[3U * E], l0aWB[WS_W4], l0bX1[0U * E], m96);
    SetFlag<HardEvent::M_FIX>(3);
    set_quant_pre(q6_192);
    WaitFlag<HardEvent::MTE1_FIX>(4); WaitFlag<HardEvent::M_FIX>(3); FixL1_REQ8(l1U3, l0c[3U * E]); SetFlag<HardEvent::FIX_MTE1>(3); SetFlag<HardEvent::FIX_M>(3);

    // D0 -> l0c[0]
    WaitFlag<HardEvent::FIX_M>(0);
    Mmad(l0c[0U * E], l0aWA[WS_W0], l0bX0[3U * E], m32i);
    Mmad(l0c[0U * E], l0aWB[WS_W0], l0bX1[3U * E], m32);

    // D1 -> q1 (M1=4) into l0c[1]
    WaitFlag<HardEvent::FIX_M>(1);
    Mmad(l0c[1U * E], l0aWA[WS_W1], l0bX0[2U * E], m64i);
    Mmad(l0c[1U * E], l0aWB[WS_W1], l0bX1[2U * E], m64);
    SetFlag<HardEvent::M_FIX>(1);
    set_quant_pre(q4_192);
    WaitFlag<HardEvent::M_FIX>(1); FixL1_REQ8(l1U0, l0c[1U * E]); SetFlag<HardEvent::FIX_MTE1>(0); SetFlag<HardEvent::FIX_M>(1);

    // D2 -> q2 (M2=8) into l0c[2]
    WaitFlag<HardEvent::FIX_M>(2);
    Mmad(l0c[2U * E], l0aWA[WS_W2], l0bX0[1U * E], m96i);
    Mmad(l0c[2U * E], l0aWB[WS_W2], l0bX1[1U * E], m96);
    SetFlag<HardEvent::M_FIX>(2);
    set_quant_pre(q8_192);
    WaitFlag<HardEvent::M_FIX>(2); FixL1_REQ8(l1U1, l0c[2U * E]); SetFlag<HardEvent::FIX_MTE1>(1); SetFlag<HardEvent::FIX_M>(2);

    // D3 -> q3 (M3=8, SAME q8_192!) into l0c[3]; releases l0bX1 (= l0bU0..3)!
    WaitFlag<HardEvent::FIX_M>(3);
    Mmad(l0c[3U * E], l0aWA[WS_W3], l0bX0[0U * E], m128i);
    Mmad(l0c[3U * E], l0aWB[WS_W3], l0bX1[0U * E], m128);
    SetFlag<HardEvent::M_FIX>(3);
    SetFlag<HardEvent::M_MTE1>(4); // frees l0b[32K..64K)!
    if constexpr (RELEASE_X0_L0A) {
      SetFlag<HardEvent::M_MTE1>(5); // frees l0b[0..32K)!
      SetFlag<HardEvent::M_MTE1>(6); // frees l0a[16K..55K)!
    }
    WaitFlag<HardEvent::M_FIX>(3); FixL1_REQ8(l1U2, l0c[3U * E]); SetFlag<HardEvent::FIX_MTE1>(2); SetFlag<HardEvent::FIX_M>(3);

    OzakiCarryFree_Wave23<false, true, PREFETCH_MODE, PREF_INVERSE, L1T_DONE_FLAG>(
      dummyGm, 0ULL, dstL1_4, l0aRes,
      l1U0, l1U1, l1U2, l1U3, l0bU0, l0bU1, l0bU2, l0bU3, l0c,
      l1Tbl, l1T, l0aW0, l0aW1, l0aW2, l0aX, l0bW64, chunk, false);
  }

  // Stage B: Load Row-Inner 32x64 paired weights into l0bW64 for slices [iStart..iEnd)
  //   Layout: offset = ((i * 2 + pair) * 4 + j) * 2048 B  (i=0..3 -> 0..64 KiB; i=2..3 -> 32..64 KiB!)
  template <bool INVERSE>
  __aicore__ inline void LoadRowInnerW64(
    const LocalTensor<int8_t> &l0bW64, const LocalTensor<int8_t> &l1Tbl,
    uint32_t chunk, uint32_t iStart, uint32_t iEnd) {
    constexpr bool TRANS_B = !INVERSE; // Forward uses M_q^T -> LoadW1_L0B<true>; Inverse uses M_q -> LoadW1_L0B<false>!
    for (uint32_t i = iStart; i < iEnd; ++i) {
      #pragma unroll
      for (uint32_t j = 0U; j < 4U; ++j) {
        const uint32_t qg = chunk * 4U + j;
        const uint32_t dstA = ((i * 2U + 0U) * 4U + j) * 2048U;
        const uint32_t dstB = ((i * 2U + 1U) * 4U + j) * 2048U;
        if (qg == 0U) {
          LoadW1_L0B<TRANS_B>(l0bW64[dstA + 0U],    l1Tbl[OFF_M0  + i * 1024U]);
          LoadW1_L0B<TRANS_B>(l0bW64[dstA + 1024U], l1Tbl[OFF_M16 + i * 1024U]);
        } else {
          const uint32_t wSrc = OFF_CS + (qg - 1U) * 3U * 4096U + i * 1024U;
          // Forward (!INVERSE): cL=xL*C^T + xR*S^T, cR=xL*(-S)^T + xR*C^T => pairA=[w0,w2], pairB=[w1,w0]
          // Inverse ( INVERSE): cL=xL*C + xR*(-S),  cR=xL*S + xR*C         => pairA=[w0,w1], pairB=[w2,w0]
          if constexpr (!INVERSE) {
            LoadW1_L0B<TRANS_B>(l0bW64[dstA + 0U],    l1Tbl[wSrc + 0U]);
            LoadW1_L0B<TRANS_B>(l0bW64[dstA + 1024U], l1Tbl[wSrc + 8192U]);
            LoadW1_L0B<TRANS_B>(l0bW64[dstB + 0U],    l1Tbl[wSrc + 4096U]);
            LoadW1_L0B<TRANS_B>(l0bW64[dstB + 1024U], l1Tbl[wSrc + 0U]);
          } else {
            LoadW1_L0B<TRANS_B>(l0bW64[dstA + 0U],    l1Tbl[wSrc + 0U]);
            LoadW1_L0B<TRANS_B>(l0bW64[dstA + 1024U], l1Tbl[wSrc + 4096U]);
            LoadW1_L0B<TRANS_B>(l0bW64[dstB + 0U],    l1Tbl[wSrc + 8192U]);
            LoadW1_L0B<TRANS_B>(l0bW64[dstB + 1024U], l1Tbl[wSrc + 0U]);
          }
        }
      }
    }
  }

  // Stage B: Accumulate diagonal d across all 4 q_grps using 32x64 Mmads (ZERO PipeBarrier<PIPE_M> for chunk>0!)
  __aicore__ inline void AccumRowInner4Qg_V3(
    const LocalTensor<int32_t> &cSlot, uint32_t d, uint32_t chunk,
    const LocalTensor<int8_t> &l0aX, const LocalTensor<int8_t> &l0bW64) {
    MmadParams m32{}; m32.m = 32; m32.n = 32; m32.k = 32;
    MmadParams m64{}; m64.m = 32; m64.n = 64; m64.k = 32;
    bool initC = true;
    #pragma unroll
    for (uint32_t i = 0U; i < 4U; ++i) {
      if (d >= i && (d - i) < 4U) {
        const uint32_t slX = d - i;
        m32.cmatrixInitVal = initC;
        m64.cmatrixInitVal = initC;
        #pragma unroll
        for (uint32_t j = 0U; j < 4U; ++j) {
          const uint32_t wA = ((i * 2U + 0U) * 4U + j) * 2048U;
          LocalTensor<int8_t> xL = l0aX[slX * 8192U + (2U * j) * 1024U];
          if (chunk == 0U && j == 0U) {
            LocalTensor<int8_t> xR = l0aX[slX * 8192U + (2U * j + 1U) * 1024U];
            Mmad(cSlot[0U],    xL, l0bW64[wA + 0U],    m32);
            Mmad(cSlot[1024U], xR, l0bW64[wA + 1024U], m32);
          } else {
            Mmad(cSlot[j * 2048U], xL, l0bW64[wA], m64);
          }
        }
        if (chunk == 0U) PipeBarrier<PIPE_M>();
        m64.cmatrixInitVal = false;
        #pragma unroll
        for (uint32_t j = 0U; j < 4U; ++j) {
          if (chunk == 0U && j == 0U) continue;
          const uint32_t wB = ((i * 2U + 1U) * 4U + j) * 2048U;
          LocalTensor<int8_t> xR = l0aX[slX * 8192U + (2U * j + 1U) * 1024U];
          Mmad(cSlot[j * 2048U], xR, l0bW64[wB], m64);
        }
        if (chunk == 0U) PipeBarrier<PIPE_M>();
        initC = false;
      }
    }
  }

  template <int PREFETCH_MODE, bool PREF_INVERSE, bool RELEASE_W64>
  __aicore__ inline void OzakiRowInnerV3(
    const GlobalTensor<int8_t> &outGm, uint64_t dstBase, uint32_t chunk,
    const LocalTensor<int8_t> &l0aRes, const LocalTensor<int8_t> &l0aX,
    const LocalTensor<int8_t> &l0bW64,
    const LocalTensor<int8_t> &l1U0, const LocalTensor<int8_t> &l1U1,
    const LocalTensor<int8_t> &l1U2, const LocalTensor<int8_t> &l1U3,
    const LocalTensor<int8_t> &l0bU0, const LocalTensor<int8_t> &l0bU1,
    const LocalTensor<int8_t> &l0bU2, const LocalTensor<int8_t> &l0bU3,
    const LocalTensor<int32_t> &l0c,
    const LocalTensor<int8_t> &l1Tbl, const LocalTensor<int8_t> &l1T,
    const LocalTensor<int8_t> &l0aW0, const LocalTensor<int8_t> &l0aW1, const LocalTensor<int8_t> &l0aW2,
    uint32_t nextPg, bool hasNextSlab) {
    constexpr uint32_t E = 8192U;
    const uint64_t q4_192 = MakeReq8Scalar(1.0f / (4.0f * 192.0f));
    const uint64_t q6_192 = MakeReq8Scalar(1.0f / (6.0f * 192.0f));
    const uint64_t q8_192 = MakeReq8Scalar(1.0f / (8.0f * 192.0f));

    // Reordered Wave 1: D4(3) -> D0(0) -> D1(1) -> D2(2) -> D3(3) matching Wave 3 FIX_M release!
    WaitFlag<HardEvent::FIX_M>(3);
    AccumRowInner4Qg_V3(l0c[3U * E], 4U, chunk, l0aX, l0bW64); SetFlag<HardEvent::M_FIX>(3);
    set_quant_pre(q6_192);
    WaitFlag<HardEvent::MTE1_FIX>(4); WaitFlag<HardEvent::M_FIX>(3); FixL1_REQ8(l1U3, l0c[3U * E]); SetFlag<HardEvent::FIX_MTE1>(3); SetFlag<HardEvent::FIX_M>(3);

    WaitFlag<HardEvent::FIX_M>(0);
    AccumRowInner4Qg_V3(l0c[0U * E], 0U, chunk, l0aX, l0bW64);

    WaitFlag<HardEvent::FIX_M>(1);
    AccumRowInner4Qg_V3(l0c[1U * E], 1U, chunk, l0aX, l0bW64); SetFlag<HardEvent::M_FIX>(1);
    set_quant_pre(q4_192);
    WaitFlag<HardEvent::M_FIX>(1); FixL1_REQ8(l1U0, l0c[1U * E]); SetFlag<HardEvent::FIX_MTE1>(0); SetFlag<HardEvent::FIX_M>(1);

    WaitFlag<HardEvent::FIX_M>(2);
    AccumRowInner4Qg_V3(l0c[2U * E], 2U, chunk, l0aX, l0bW64); SetFlag<HardEvent::M_FIX>(2);
    set_quant_pre(q8_192);
    WaitFlag<HardEvent::M_FIX>(2); FixL1_REQ8(l1U1, l0c[2U * E]); SetFlag<HardEvent::FIX_MTE1>(1); SetFlag<HardEvent::FIX_M>(2);

    WaitFlag<HardEvent::FIX_M>(3);
    AccumRowInner4Qg_V3(l0c[3U * E], 3U, chunk, l0aX, l0bW64); SetFlag<HardEvent::M_FIX>(3);
    SetFlag<HardEvent::M_MTE1>(4); // frees l0bW64[32K..64K) = l0bU0..3!
    SetFlag<HardEvent::M_MTE1>(6); // frees l0aX!
    if constexpr (RELEASE_W64) { SetFlag<HardEvent::M_MTE1>(5); } // frees l0bW64[0..32K)!
    WaitFlag<HardEvent::M_FIX>(3); FixL1_REQ8(l1U2, l0c[3U * E]); SetFlag<HardEvent::FIX_MTE1>(2); SetFlag<HardEvent::FIX_M>(3);

    OzakiCarryFree_Wave23<true, true, PREFETCH_MODE, PREF_INVERSE, 0>(
      outGm, dstBase, l1U0, l0aRes,
      l1U0, l1U1, l1U2, l1U3, l0bU0, l0bU1, l0bU2, l0bU3, l0c,
      l1Tbl, l1T, l0aW0, l0aW1, l0aW2, l0aX, l0bW64, nextPg, hasNextSlab);
  }

  __aicore__ inline void LoadSlabIn_MTE2(
    const GlobalTensor<int8_t> &outGm, const LocalTensor<int8_t> &l1In, uint32_t ti, uint32_t B) {
    constexpr uint32_t E = 8192U;
    const uint32_t pc = ti / B;
    const uint32_t b  = ti - pc * B;
    const uint32_t pg = pc >> 2U;
    const uint32_t chunk = pc & 3U;
    const uint64_t topOff = static_cast<uint64_t>(b) * BATCH_B + static_cast<uint64_t>(pg * 64U) * ROW_B + chunk * 256U;
    const uint64_t botOff = topOff + 32ULL * ROW_B;
    Nd2NzParams nd{};
    nd.ndNum = 1; nd.nValue = 32; nd.dValue = 256;
    nd.srcDValue = ROW_B; nd.dstNzC0Stride = 32; nd.dstNzNStride = 1;
    #pragma unroll
    for (uint32_t s = 0U; s < 4U; ++s) {
      DataCopy(l1In[s * E],          outGm[topOff + static_cast<uint64_t>(s) * SLICE_B], nd);
      DataCopy(l1In[32768U + s * E], outGm[botOff + static_cast<uint64_t>(s) * SLICE_B], nd);
    }
  }

  // =========================================================================
  // V4 Zero-Drain Pipelined Center Slab (64x256):
  //   - Double-buffered l1In0/l1In1 (prefetches next Pass 2 slab during Stage A bot + Stage B!)
  //   - Preloads l0aW0..2 during previous slab's Stage B bot Wave 2!
  //   - Preloads LoadRowInnerW64(0..2) + l0aX(top) during Stage A bot Wave 2!
  //   - Preloads l0aX(bot) during Stage B top Wave 2!
  //   - ZERO full pipeline drains across all 4 half-tiles and across slabs!
  // =========================================================================
  template <bool INVERSE, bool NEXT_INVERSE>
  __aicore__ inline void PassCenterSlabV4(
    const GlobalTensor<int8_t> &outGm, uint32_t ti, uint32_t B, uint32_t curBk,
    bool hasPrefetchP2, uint32_t prefP2Ti, uint32_t nextPg, bool hasNextSlab,
    const LocalTensor<int8_t> &l1Tbl,
    const LocalTensor<int8_t> &l1In0, const LocalTensor<int8_t> &l1In1,
    const LocalTensor<int8_t> &l1T,
    const LocalTensor<int8_t> &l1U0, const LocalTensor<int8_t> &l1U1,
    const LocalTensor<int8_t> &l1U2, const LocalTensor<int8_t> &l1U3,
    const LocalTensor<int8_t> &l0aRes,
    const LocalTensor<int8_t> &l0aW0, const LocalTensor<int8_t> &l0aW1, const LocalTensor<int8_t> &l0aW2,
    const LocalTensor<int8_t> &l0aX,
    const LocalTensor<int8_t> &l0bX0, const LocalTensor<int8_t> &l0bX1, const LocalTensor<int8_t> &l0bW64,
    const LocalTensor<int8_t> &l0bU0, const LocalTensor<int8_t> &l0bU1,
    const LocalTensor<int8_t> &l0bU2, const LocalTensor<int8_t> &l0bU3,
    const LocalTensor<int32_t> &l0c) {
    constexpr uint32_t E = 8192U;
    const uint32_t pc    = ti / B;
    const uint32_t b     = ti - pc * B;
    const uint32_t pg    = pc >> 2U;
    const uint32_t chunk = pc & 3U;
    const uint64_t topOff = static_cast<uint64_t>(b) * BATCH_B + static_cast<uint64_t>(pg * 64U) * ROW_B + chunk * 256U;
    const uint64_t botOff = topOff + 32ULL * ROW_B;
    const uint32_t nxtBk  = curBk ^ 1U;
    const LocalTensor<int8_t> &l1InCur = (curBk == 0U) ? l1In0 : l1In1;
    const LocalTensor<int8_t> &l1InNxt = (nxtBk == 0U) ? l1In0 : l1In1;

    WaitFlag<HardEvent::MTE2_MTE1>(curBk);

    // Stage A: Col-Inner -> l1T[0..32K) top, l1T[32K..64K) bot
    if (pg == 0U) {
      WaitFlag<HardEvent::M_MTE1>(5);
      #pragma unroll
      for (uint32_t s = 0U; s < 4U; ++s) LoadB32x256_I8(l0bX0[s * E], l1InCur[(3U - s) * E]);
      SetFlag<HardEvent::MTE1_M>(5);
      WaitFlag<HardEvent::MTE1_M>(6);
      WaitFlag<HardEvent::MTE1_M>(5);
      OzakiLeftK32_ToL1_V3<0, INVERSE, 5, false>(
        outGm, l1T[0U], l0aRes, l0aW0, l0bX0,
        l1U0, l1U1, l1U2, l1U3, l0bU0, l0bU1, l0bU2, l0bU3, l0c,
        l1Tbl, l1T, l0aW0, l0aW1, l0aW2, l0aX, l0bW64, chunk);

      WaitFlag<HardEvent::M_MTE1>(5);
      #pragma unroll
      for (uint32_t s = 0U; s < 4U; ++s) LoadB32x256_I8(l0bX0[s * E], l1InCur[32768U + (3U - s) * E]);
      SetFlag<HardEvent::MTE1_MTE2>(curBk);
      SetFlag<HardEvent::MTE1_M>(5);
      if (hasPrefetchP2) {
        WaitFlag<HardEvent::MTE1_MTE2>(nxtBk);
        LoadSlabIn_MTE2(outGm, l1InNxt, prefP2Ti, B);
        SetFlag<HardEvent::MTE2_MTE1>(nxtBk);
      }
      WaitFlag<HardEvent::MTE1_M>(5);
      OzakiLeftK32_ToL1_V3<1, INVERSE, 6, true>(
        outGm, l1T[32768U], l0aRes, l0aW1, l0bX0,
        l1U0, l1U1, l1U2, l1U3, l0bU0, l0bU1, l0bU2, l0bU3, l0c,
        l1Tbl, l1T, l0aW0, l0aW1, l0aW2, l0aX, l0bW64, chunk);
    } else {
      WaitFlag<HardEvent::M_MTE1>(5);
      #pragma unroll
      for (uint32_t s = 0U; s < 4U; ++s) LoadB32x256_I8(l0bX0[s * E], l1InCur[(3U - s) * E]);
      SetFlag<HardEvent::MTE1_M>(5);
      WaitFlag<HardEvent::M_MTE1>(4);
      #pragma unroll
      for (uint32_t s = 0U; s < 4U; ++s) LoadB32x256_I8(l0bX1[s * E], l1InCur[32768U + (3U - s) * E]);
      SetFlag<HardEvent::MTE1_M>(4);
      WaitFlag<HardEvent::MTE1_M>(6);
      WaitFlag<HardEvent::MTE1_M>(5);
      WaitFlag<HardEvent::MTE1_M>(4);
      if constexpr (!INVERSE) {
        OzakiLeftK64_ToL1_V3<0, INVERSE, 5, false>(
          outGm, l1T[0U], l0aRes, l0aW0, l0aW1, l0bX0, l0bX1,
          l1U0, l1U1, l1U2, l1U3, l0bU0, l0bU1, l0bU2, l0bU3, l0c,
          l1Tbl, l1T, l0aW0, l0aW1, l0aW2, l0aX, l0bW64, chunk);
      } else {
        OzakiLeftK64_ToL1_V3<0, INVERSE, 5, false>(
          outGm, l1T[0U], l0aRes, l0aW0, l0aW2, l0bX0, l0bX1,
          l1U0, l1U1, l1U2, l1U3, l0bU0, l0bU1, l0bU2, l0bU3, l0c,
          l1Tbl, l1T, l0aW0, l0aW1, l0aW2, l0aX, l0bW64, chunk);
      }

      // l0bX0 is STILL intact; reload only l0bX1!
      WaitFlag<HardEvent::M_MTE1>(4);
      #pragma unroll
      for (uint32_t s = 0U; s < 4U; ++s) LoadB32x256_I8(l0bX1[s * E], l1InCur[32768U + (3U - s) * E]);
      SetFlag<HardEvent::MTE1_MTE2>(curBk);
      SetFlag<HardEvent::MTE1_M>(4);
      if (hasPrefetchP2) {
        WaitFlag<HardEvent::MTE1_MTE2>(nxtBk);
        LoadSlabIn_MTE2(outGm, l1InNxt, prefP2Ti, B);
        SetFlag<HardEvent::MTE2_MTE1>(nxtBk);
      }
      WaitFlag<HardEvent::MTE1_M>(4);
      if constexpr (!INVERSE) {
        OzakiLeftK64_ToL1_V3<1, INVERSE, 6, true>(
          outGm, l1T[32768U], l0aRes, l0aW2, l0aW0, l0bX0, l0bX1,
          l1U0, l1U1, l1U2, l1U3, l0bU0, l0bU1, l0bU2, l0bU3, l0c,
          l1Tbl, l1T, l0aW0, l0aW1, l0aW2, l0aX, l0bW64, chunk);
      } else {
        OzakiLeftK64_ToL1_V3<1, INVERSE, 6, true>(
          outGm, l1T[32768U], l0aRes, l0aW1, l0aW0, l0bX0, l0bX1,
          l1U0, l1U1, l1U2, l1U3, l0bU0, l0bU1, l0bU2, l0bU3, l0c,
          l1Tbl, l1T, l0aW0, l0aW1, l0aW2, l0aX, l0bW64, chunk);
      }
    }

    // Stage B top: l0bW64[0..32K) and l0aX(top) were ALREADY preloaded during Stage A bot Wave 2!
    WaitFlag<HardEvent::M_MTE1>(4);
    LoadRowInnerW64<INVERSE>(l0bW64, l1Tbl, chunk, 2U, 4U);
    SetFlag<HardEvent::MTE1_M>(4);
    WaitFlag<HardEvent::MTE1_M>(5);
    WaitFlag<HardEvent::MTE1_M>(6);
    WaitFlag<HardEvent::MTE1_M>(4);
    OzakiRowInnerV3<2, INVERSE, false>(
      outGm, topOff, chunk, l0aRes, l0aX, l0bW64,
      l1U0, l1U1, l1U2, l1U3, l0bU0, l0bU1, l0bU2, l0bU3, l0c,
      l1Tbl, l1T, l0aW0, l0aW1, l0aW2, 0U, false);

    // Stage B bot: l0bW64[0..32K) is STILL intact and l0aX(bot) was preloaded during Stage B top Wave 2!
    WaitFlag<HardEvent::M_MTE1>(4);
    LoadRowInnerW64<INVERSE>(l0bW64, l1Tbl, chunk, 2U, 4U);
    SetFlag<HardEvent::MTE1_M>(4);
    WaitFlag<HardEvent::MTE1_M>(6);
    WaitFlag<HardEvent::MTE1_M>(4);
    OzakiRowInnerV3<3, NEXT_INVERSE, true>(
      outGm, botOff, chunk, l0aRes, l0aX, l0bW64,
      l1U0, l1U1, l1U2, l1U3, l0bU0, l0bU1, l0bU2, l0bU3, l0c,
      l1Tbl, l1T, l0aW0, l0aW1, l0aW2, nextPg, hasNextSlab);
  }

  // =========================================================================
  // AIC Main Entry
  // =========================================================================
  __aicore__ __attribute__((noinline)) void RunCube(
    GM_ADDR outAddr, GM_ADDR tilingAddr, uint32_t group, uint32_t B, uint32_t blocks) {
    SetLoadDataBoundary(0U);
    set_nd_para(1ULL);

    GlobalTensor<int8_t> outGm, tblGm;
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(outAddr), static_cast<uint64_t>(B) * BATCH_B);
    tblGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(tilingAddr + sizeof(FusedPropStepTilingHeader)), AIC_TBL_B);

    // L1 Map (428 KiB <= 508 KiB)
    LocalTensor<int8_t> l1Tbl(TPosition::A1,  0U,      AIC_TBL_B);
    LocalTensor<int8_t> l1In0(TPosition::A1,  208896U, 65536U);
    LocalTensor<int8_t> l1In1(TPosition::A1,  274432U, 65536U);
    LocalTensor<int8_t> l1T(TPosition::A1,    339968U, 65536U);
    LocalTensor<int8_t> l1U0(TPosition::A1,   405504U, 8192U);
    LocalTensor<int8_t> l1U1(TPosition::A1,   413696U, 8192U);
    LocalTensor<int8_t> l1U2(TPosition::A1,   421888U, 8192U);
    LocalTensor<int8_t> l1U3(TPosition::A1,   430080U, 8192U);

    // L0A Map (55 KiB <= 64 KiB): [0..16K) RESIDENT diags + K=64 carry pairs!
    LocalTensor<int8_t> l0aRes(TPosition::A2, 0U,      16384U);
    LocalTensor<int8_t> l0aW0(TPosition::A2,  16384U,  WS_SZ);
    LocalTensor<int8_t> l0aW1(TPosition::A2,  29696U,  WS_SZ);
    LocalTensor<int8_t> l0aW2(TPosition::A2,  43008U,  WS_SZ);
    LocalTensor<int8_t> l0aX(TPosition::A2,   16384U,  32768U);

    // L0B Map (64 KiB)
    LocalTensor<int8_t> l0bX0(TPosition::B2,  0U,      32768U);
    LocalTensor<int8_t> l0bX1(TPosition::B2,  32768U,  32768U);
    LocalTensor<int8_t> l0bW64(TPosition::B2, 0U,      65536U);
    LocalTensor<int8_t> l0bU0(TPosition::B2,  32768U,  8192U);
    LocalTensor<int8_t> l0bU1(TPosition::B2,  40960U,  8192U);
    LocalTensor<int8_t> l0bU2(TPosition::B2,  49152U,  8192U);
    LocalTensor<int8_t> l0bU3(TPosition::B2,  57344U,  8192U);

    // L0C Map (128 KiB)
    LocalTensor<int32_t> l0c(TPosition::CO1, 0U, 32768U);

    // Preload ALL constant tables to L1 + build resident L0A diags & H32Fwd K-fused set while AIV runs Pass 0!
    DataCopy(l1Tbl, tblGm, AIC_TBL_B);
    SetFlag<HardEvent::MTE2_MTE1>(0); WaitFlag<HardEvent::MTE2_MTE1>(0);

    LoadData2DParams ldDiag{}; ldDiag.repeatTimes = 16; ldDiag.srcStride = 1;
    LoadData(l0aRes[0U], l1Tbl[OFF_DIAGS], ldDiag);
    LoadDiagPair_L0A_zZ(l0aRes[8192U],  l1Tbl[OFF_DIAGS + D_M128 * 1024U], l1Tbl[OFF_DIAGS + D_P4 * 1024U]);
    LoadDiagPair_L0A_zZ(l0aRes[10240U], l1Tbl[OFF_DIAGS + D_M128 * 1024U], l1Tbl[OFF_DIAGS + D_P6 * 1024U]);
    LoadDiagPair_L0A_zZ(l0aRes[12288U], l1Tbl[OFF_DIAGS + D_M128 * 1024U], l1Tbl[OFF_DIAGS + D_P8 * 1024U]);
    LoadDiagPair_L0A_zZ(l0aRes[14336U], l1Tbl[OFF_DIAGS + D_M64  * 1024U], l1Tbl[OFF_DIAGS + D_P1 * 1024U]);
    LoadWSet_L0A<false>(l0aW0, l1Tbl[OFF_H32_FWD]);
    SetFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::MTE1_M>(0);

    // ---- PASS 0 || PASS 1a (uneven 2-wave: 1 batch exposed for B>=3!) ----
    const uint32_t bWave0 = B >> 1U;
    if (bWave0 > 0U) {
      SyncAll<false>(); // AIV finished Pass 0 [0, bWave0)
      PassOuterV3<true>(outGm, group, blocks, 0U, bWave0, l0aRes, l0aW0, l1In0, l1In1, l1U0, l1U1, l1U2, l1U3,
                        l0bX0, l0bU0, l0bU1, l0bU2, l0bU3, l0c);
      SyncAll<false>(); // AIV finished Pass 0 [bWave0, B)
      PassOuterV3<true>(outGm, group, blocks, bWave0, B, l0aRes, l0aW0, l1In0, l1In1, l1U0, l1U1, l1U2, l1U3,
                        l0bX0, l0bU0, l0bU1, l0bU2, l0bU3, l0c);
    } else {
      SyncAll<false>(); // AIV finished Pass 0 [0, 1)
      PassOuterV3<true>(outGm, group, blocks, 0U, B, l0aRes, l0aW0, l1In0, l1In1, l1U0, l1U1, l1U2, l1U3,
                        l0bX0, l0bU0, l0bU1, l0bU2, l0bU3, l0c);
    }
    AicBarrier();

    // ---- PASS 1b: Fwd Col-Outer H32 ----
    PassOuterV3<false>(outGm, group, blocks, 0U, B, l0aRes, l0aW0, l1In0, l1In1, l1U0, l1U1, l1U2, l1U3,
                       l0bX0, l0bU0, l0bU1, l0bU2, l0bU3, l0c);
    AicBarrier();

    // ---- PIPELINED PASS 2 || PASS 3 (AIV) || PASS 4 (V4 ZERO-DRAIN!) ----
    uint32_t myStart = 0U, myCount = 0U;
    GetCenterRange(group, blocks, B, myStart, myCount);
    if (myCount > 0U) {
      // Prime slab 0: l1In0 (MTE2), l0aW0..2 (MTE1), and pipeline invariants!
      const uint32_t pg0 = (myStart / B) >> 2U;
      LoadSlabIn_MTE2(outGm, l1In0, myStart, B);
      SetFlag<HardEvent::MTE2_MTE1>(0);
      if (pg0 == 0U) {
        LoadWSet_L0A<false>(l0aW0, l1Tbl[OFF_M0]);
        LoadWSet_L0A<false>(l0aW1, l1Tbl[OFF_M16]);
      } else {
        const uint32_t wOff = OFF_CS + (pg0 - 1U) * 3U * 4096U;
        LoadWSet_L0A<false>(l0aW0, l1Tbl[wOff + 0U]);
        LoadWSet_L0A<false>(l0aW1, l1Tbl[wOff + 4096U]);
        LoadWSet_L0A<false>(l0aW2, l1Tbl[wOff + 8192U]);
      }
      SetFlag<HardEvent::MTE1_M>(6);
      SetFlag<HardEvent::FIX_M>(0); SetFlag<HardEvent::FIX_M>(1);
      SetFlag<HardEvent::FIX_M>(2); SetFlag<HardEvent::FIX_M>(3);
      SetFlag<HardEvent::M_MTE1>(4); SetFlag<HardEvent::M_MTE1>(5);
      SetFlag<HardEvent::MTE1_FIX>(4);
      SetFlag<HardEvent::MTE1_MTE2>(1); // l1In1 free!

      uint32_t curBk = 0U;
      if (myCount > 1U) {
        const uint32_t nextPg = ((myStart + 1U) / B) >> 2U;
        PassCenterSlabV4<false, false>(
          outGm, myStart, B, curBk, true, myStart + 1U, nextPg, true,
          l1Tbl, l1In0, l1In1, l1T, l1U0, l1U1, l1U2, l1U3,
          l0aRes, l0aW0, l0aW1, l0aW2, l0aX, l0bX0, l0bX1, l0bW64, l0bU0, l0bU1, l0bU2, l0bU3, l0c);
      } else {
        PassCenterSlabV4<false, true>(
          outGm, myStart, B, curBk, false, 0U, pg0, true,
          l1Tbl, l1In0, l1In1, l1T, l1U0, l1U1, l1U2, l1U3,
          l0aRes, l0aW0, l0aW1, l0aW2, l0aX, l0bX0, l0bX1, l0bW64, l0bU0, l0bU1, l0bU2, l0bU3, l0c);
      }
      CrossCoreSetFlag<2, PIPE_FIX>(0U);
      curBk ^= 1U;

      for (uint32_t i = 0U; i < myCount; ++i) {
        const uint32_t tiC = myStart + i;
        const uint32_t pgC = (tiC / B) >> 2U;
        if (i + 1U < myCount) {
          const uint32_t tiN = myStart + i + 1U;
          PassCenterSlabV4<false, true>(
            outGm, tiN, B, curBk, false, 0U, pgC, true,
            l1Tbl, l1In0, l1In1, l1T, l1U0, l1U1, l1U2, l1U3,
            l0aRes, l0aW0, l0aW1, l0aW2, l0aX, l0bX0, l0bX1, l0bW64, l0bU0, l0bU1, l0bU2, l0bU3, l0c);
          CrossCoreSetFlag<2, PIPE_FIX>(static_cast<uint16_t>((i + 1U) & 1U));
          curBk ^= 1U;
        }
        CrossCoreWaitFlag<2>(static_cast<uint16_t>(2U + (i & 1U)));
        WaitFlag<HardEvent::MTE1_MTE2>(curBk);
        LoadSlabIn_MTE2(outGm, (curBk == 0U) ? l1In0 : l1In1, tiC, B);
        SetFlag<HardEvent::MTE2_MTE1>(curBk);

        if (i + 2U < myCount) {
          const uint32_t tiN2 = myStart + i + 2U;
          const uint32_t pgN2 = (tiN2 / B) >> 2U;
          PassCenterSlabV4<true, false>(
            outGm, tiC, B, curBk, true, tiN2, pgN2, true,
            l1Tbl, l1In0, l1In1, l1T, l1U0, l1U1, l1U2, l1U3,
            l0aRes, l0aW0, l0aW1, l0aW2, l0aX, l0bX0, l0bX1, l0bW64, l0bU0, l0bU1, l0bU2, l0bU3, l0c);
        } else if (i + 1U < myCount) {
          const uint32_t pgN1 = ((myStart + i + 1U) / B) >> 2U;
          PassCenterSlabV4<true, true>(
            outGm, tiC, B, curBk, false, 0U, pgN1, true,
            l1Tbl, l1In0, l1In1, l1T, l1U0, l1U1, l1U2, l1U3,
            l0aRes, l0aW0, l0aW1, l0aW2, l0aX, l0bX0, l0bX1, l0bW64, l0bU0, l0bU1, l0bU2, l0bU3, l0c);
        } else {
          PassCenterSlabV4<true, false>(
            outGm, tiC, B, curBk, false, 0U, 0U, false,
            l1Tbl, l1In0, l1In1, l1T, l1U0, l1U1, l1U2, l1U3,
            l0aRes, l0aW0, l0aW1, l0aW2, l0aX, l0bX0, l0bX1, l0bW64, l0bU0, l0bU1, l0bU2, l0bU3, l0c);
        }
        curBk ^= 1U;
      }
      WaitFlag<HardEvent::FIX_M>(0); WaitFlag<HardEvent::FIX_M>(1);
      WaitFlag<HardEvent::FIX_M>(2); WaitFlag<HardEvent::FIX_M>(3);
      WaitFlag<HardEvent::M_MTE1>(4); WaitFlag<HardEvent::M_MTE1>(5);
      WaitFlag<HardEvent::MTE1_FIX>(4);
      WaitFlag<HardEvent::MTE1_MTE2>(0); WaitFlag<HardEvent::MTE1_MTE2>(1);
      PipeBarrier<PIPE_ALL>();
    }
    AicBarrier();

    // ---- PASS 5a: Inv Col-Outer H32^T ----
    LoadWSet_L0A<false>(l0aW0, l1Tbl[OFF_H32_INV]);
    SetFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::MTE1_M>(0);
    PassOuterV3<false>(outGm, group, blocks, 0U, B, l0aRes, l0aW0, l1In0, l1In1, l1U0, l1U1, l1U2, l1U3,
                       l0bX0, l0bU0, l0bU1, l0bU2, l0bU3, l0c);
    AicBarrier();

    // ---- PASS 5b || PASS 6 (uneven 2-wave: only 1 batch exposed at tail for B>=3!) ----
    const uint32_t bWave5 = B >> 1U;
    if (bWave5 > 0U) {
      PassOuterV3<true>(outGm, group, blocks, 0U, bWave5, l0aRes, l0aW0, l1In0, l1In1, l1U0, l1U1, l1U2, l1U3,
                        l0bX0, l0bU0, l0bU1, l0bU2, l0bU3, l0c);
      SyncAll<false>(); // Release AIV Pass 6 [0, bWave5)!
      PassOuterV3<true>(outGm, group, blocks, bWave5, B, l0aRes, l0aW0, l1In0, l1In1, l1U0, l1U1, l1U2, l1U3,
                        l0bX0, l0bU0, l0bU1, l0bU2, l0bU3, l0c);
      SyncAll<false>(); // Release AIV Pass 6 [bWave5, B)!
    } else {
      PassOuterV3<true>(outGm, group, blocks, 0U, B, l0aRes, l0aW0, l1In0, l1In1, l1U0, l1U1, l1U2, l1U3,
                        l0bX0, l0bU0, l0bU1, l0bU2, l0bU3, l0c);
      SyncAll<false>();
    }
    PipeBarrier<PIPE_ALL>();
  }

  // =========================================================================
  // AIV Side: Fast Level-0 Vector Helpers (mask=64 f32, mask=128 f16<->i8!)
  // =========================================================================
  __aicore__ inline void VMask64() {
    set_mask_norm();
    set_vector_mask(0, 0xFFFFFFFFFFFFFFFFULL);
  }
  __aicore__ inline void VMask128() {
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
  }
  __aicore__ inline void VAdd(const LocalTensor<float> &d, const LocalTensor<float> &a, const LocalTensor<float> &b, uint32_t n) {
    Add<float, false>(d, a, b, 64ULL, static_cast<uint8_t>(n >> 6U), BinaryRepeatParams{1, 1, 1, 8, 8, 8});
  }
  __aicore__ inline void VSub(const LocalTensor<float> &d, const LocalTensor<float> &a, const LocalTensor<float> &b, uint32_t n) {
    Sub<float, false>(d, a, b, 64ULL, static_cast<uint8_t>(n >> 6U), BinaryRepeatParams{1, 1, 1, 8, 8, 8});
  }
  __aicore__ inline void VMul(const LocalTensor<float> &d, const LocalTensor<float> &a, const LocalTensor<float> &b, uint32_t n) {
    Mul<float, false>(d, a, b, 64ULL, static_cast<uint8_t>(n >> 6U), BinaryRepeatParams{1, 1, 1, 8, 8, 8});
  }
  __aicore__ inline void VMla(const LocalTensor<float> &d, const LocalTensor<float> &a, const LocalTensor<float> &b, uint32_t n) {
    MulAddDst<float, float, false>(d, a, b, 64ULL, static_cast<uint8_t>(n >> 6U), BinaryRepeatParams{1, 1, 1, 8, 8, 8});
  }
  __aicore__ inline void VMuls(const LocalTensor<float> &d, const LocalTensor<float> &a, float s, uint32_t n) {
    Muls<float, false>(d, a, s, 64ULL, static_cast<uint8_t>(n >> 6U), UnaryRepeatParams{1, 1, 8, 8});
  }

  __aicore__ inline void VTwoSum(const LocalTensor<float> &s, const LocalTensor<float> &e,
                                 const LocalTensor<float> &a, const LocalTensor<float> &b,
                                 const LocalTensor<float> &t0, const LocalTensor<float> &t1, uint32_t n) {
    VAdd(s, a, b, n);
    PipeBarrier<PIPE_V>();
    VSub(t0, s, a, n);
    PipeBarrier<PIPE_V>();
    VSub(t1, s, t0, n);
    VSub(e,  b, t0, n);
    PipeBarrier<PIPE_V>();
    VSub(t1, a, t1, n);
    PipeBarrier<PIPE_V>();
    VAdd(e,  t1, e, n);
    PipeBarrier<PIPE_V>();
  }

  // Fixed mask=64 i8->f16->f32 (ZERO set_vector_mask SPR stalls!)
  __aicore__ inline void I8ToF32_M64(const LocalTensor<float> &dstF, const LocalTensor<int8_t> &srcI8,
                                     const LocalTensor<half> &tmpH, uint32_t n) {
    const uint8_t rep64 = static_cast<uint8_t>(n >> 6U);
    Cast<half, int8_t, false>(tmpH, srcI8, RoundMode::CAST_NONE, 64ULL, rep64, UnaryRepeatParams{1, 1, 4, 2});
    PipeBarrier<PIPE_V>();
    Cast<float, half, false>(dstF, tmpH, RoundMode::CAST_NONE, 64ULL, rep64, UnaryRepeatParams{1, 1, 8, 4});
    PipeBarrier<PIPE_V>();
  }

  // Fixed mask=64 4-op hardware-saturating round to int8 + f32 (ZERO set_vector_mask SPR stalls!)
  __aicore__ inline void F32RoundToI8AndF32_M64(
    const LocalTensor<int8_t> &dstI8, const LocalTensor<float> &zF, const LocalTensor<float> &xF,
    const LocalTensor<half> &tmpH, uint32_t n) {
    const uint8_t rep64 = static_cast<uint8_t>(n >> 6U);
    Cast<half, float, false>(tmpH, xF, RoundMode::CAST_NONE, 64ULL, rep64, UnaryRepeatParams{1, 1, 4, 8});
    PipeBarrier<PIPE_V>();
    Cast<int8_t, half, false>(dstI8, tmpH, RoundMode::CAST_RINT, 64ULL, rep64, UnaryRepeatParams{1, 1, 2, 4});
    PipeBarrier<PIPE_V>();
    Cast<half, int8_t, false>(tmpH, dstI8, RoundMode::CAST_NONE, 64ULL, rep64, UnaryRepeatParams{1, 1, 4, 2});
    PipeBarrier<PIPE_V>();
    Cast<float, half, false>(zF, tmpH, RoundMode::CAST_NONE, 64ULL, rep64, UnaryRepeatParams{1, 1, 8, 4});
    PipeBarrier<PIPE_V>();
  }

  // Fixed mask=64 2-op final digit round (ZERO set_vector_mask SPR stalls!)
  __aicore__ inline void F32RoundToI8Only_M64(
    const LocalTensor<int8_t> &dstI8, const LocalTensor<float> &xF,
    const LocalTensor<half> &tmpH, uint32_t n) {
    const uint8_t rep64 = static_cast<uint8_t>(n >> 6U);
    Cast<half, float, false>(tmpH, xF, RoundMode::CAST_NONE, 64ULL, rep64, UnaryRepeatParams{1, 1, 4, 8});
    PipeBarrier<PIPE_V>();
    Cast<int8_t, half, false>(dstI8, tmpH, RoundMode::CAST_RINT, 64ULL, rep64, UnaryRepeatParams{1, 1, 2, 4});
    PipeBarrier<PIPE_V>();
  }

  // Streamlined exact split of DF32 (inHi + inLo) -> 4 int8 slices (base B=192, ZERO mask toggles, ZERO half-split!)
  //   sc needs 4.5 * n floats (aHi, aLo, zF, t0, tmpH)
  __aicore__ inline void SplitDF32To4I8_Fast(
    const LocalTensor<int8_t> &d0, const LocalTensor<int8_t> &d1,
    const LocalTensor<int8_t> &d2, const LocalTensor<int8_t> &d3,
    const LocalTensor<float> &inHi, const LocalTensor<float> &inLo,
    const LocalTensor<float> &sc, uint32_t n) {
    LocalTensor<float> aHi  = sc[0U * n];
    LocalTensor<float> aLo  = sc[1U * n];
    LocalTensor<float> zF   = sc[2U * n];
    LocalTensor<float> t0   = sc[3U * n];
    LocalTensor<half>  tmpH = sc[4U * n].ReinterpretCast<half>();

    // Only 1 VTwoSum needed to normalize (inHi + inLo) before d0; after d0, |aHi|<=0.5 so FP32 192*aHi+192*aLo is exact to 4e-8!
    VTwoSum(aHi, aLo, inHi, inLo, zF, t0, n);

    F32RoundToI8AndF32_M64(d0, zF, aHi, tmpH, n);
    VSub(t0, aHi, zF, n);
    VMuls(aLo, aLo, 192.0f, n);
    PipeBarrier<PIPE_V>();
    VMuls(t0, t0, 192.0f, n);
    PipeBarrier<PIPE_V>();
    VAdd(aHi, t0, aLo, n);
    PipeBarrier<PIPE_V>();

    F32RoundToI8AndF32_M64(d1, zF, aHi, tmpH, n);
    VSub(t0, aHi, zF, n);
    PipeBarrier<PIPE_V>();
    VMuls(aHi, t0, 192.0f, n);
    PipeBarrier<PIPE_V>();

    F32RoundToI8AndF32_M64(d2, zF, aHi, tmpH, n);
    VSub(t0, aHi, zF, n);
    PipeBarrier<PIPE_V>();
    VMuls(aHi, t0, 192.0f, n);
    PipeBarrier<PIPE_V>();

    F32RoundToI8Only_M64(d3, aHi, tmpH, n);
  }

  // Streamlined exact split of single FP32 (S_x1 = 32.0 exact power-of-2!) -> 4xINT8 for Pass 0!
  //   sc needs 3 * n floats (a, zF, tmpH)
  __aicore__ inline void SplitF32To4I8_Fast(
    const LocalTensor<int8_t> &d0, const LocalTensor<int8_t> &d1,
    const LocalTensor<int8_t> &d2, const LocalTensor<int8_t> &d3,
    const LocalTensor<float> &inF, const LocalTensor<float> &sc, uint32_t n) {
    LocalTensor<float> a    = sc[0U * n];
    LocalTensor<float> zF   = sc[1U * n];
    LocalTensor<half>  tmpH = sc[2U * n].ReinterpretCast<half>();

    VMuls(a, inF, 32.0f, n);
    PipeBarrier<PIPE_V>();
    F32RoundToI8AndF32_M64(d0, zF, a, tmpH, n);
    VSub(a, a, zF, n);
    PipeBarrier<PIPE_V>();
    VMuls(a, a, 192.0f, n);
    PipeBarrier<PIPE_V>();

    F32RoundToI8AndF32_M64(d1, zF, a, tmpH, n);
    VSub(a, a, zF, n);
    PipeBarrier<PIPE_V>();
    VMuls(a, a, 192.0f, n);
    PipeBarrier<PIPE_V>();

    F32RoundToI8AndF32_M64(d2, zF, a, tmpH, n);
    VSub(a, a, zF, n);
    PipeBarrier<PIPE_V>();
    VMuls(a, a, 192.0f, n);
    PipeBarrier<PIPE_V>();

    F32RoundToI8Only_M64(d3, a, tmpH, n);
  }

  // Batch Swap32In64 on half (uint16_t): 128 halfs = 256 B per repeat, swaps [0..31]<->[32..63] and [64..95]<->[96..127]!
  __aicore__ inline void Swap32In64_Half(const LocalTensor<half> &dst, const LocalTensor<half> &src, uint8_t nRep128) {
    set_vector_mask(0x00000000FFFFFFFFULL, 0x00000000FFFFFFFFULL);
    LocalTensor<uint16_t> sU = src.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> dU = dst.ReinterpretCast<uint16_t>();
    Copy<uint16_t, false>(dU[0U],  sU[32U], 128ULL, nRep128, CopyRepeatParams{1, 1, 8, 8});
    Copy<uint16_t, false>(dU[32U], sU[0U],  128ULL, nRep128, CopyRepeatParams{1, 1, 8, 8});
    VMask64();
    PipeBarrier<PIPE_V>();
  }

  __aicore__ inline void Swap32In64_F32(const LocalTensor<float> &dst, const LocalTensor<float> &src, uint8_t blocks64) {
    set_vector_mask(0, 0xFFFFFFFFULL);
    Copy<float, false>(dst[0U],  src[32U], 32ULL, blocks64, CopyRepeatParams{1, 1, 8, 8});
    Copy<float, false>(dst[32U], src[0U],  32ULL, blocks64, CopyRepeatParams{1, 1, 8, 8});
    VMask64();
  }

  // Exact 48-bit multiply by 0.75 * scalePow2 = (0.5*s) + (0.25*s) -> S_x2 = 48.0 (0.375 / 0.75) with ZERO DF32 loss!
  __aicore__ inline void StoreSplit256_Exact34(
    const LocalTensor<half> &dstH, const LocalTensor<float> &dstL,
    const LocalTensor<float> &vHi, const LocalTensor<float> &vLo,
    const LocalTensor<float> &sHi, const LocalTensor<float> &sLo,
    const LocalTensor<float> &hfF, const LocalTensor<float> &t0, float scalePow2) {
    const float p1 = 0.5f * scalePow2;
    const float p2 = 0.25f * scalePow2;
    VMuls(hfF, vHi, p1, 256U);
    VMuls(t0,  vHi, p2, 256U);
    VMuls(sLo, vLo, p1 + p2, 256U);
    PipeBarrier<PIPE_V>();
    VAdd(sHi, hfF, t0, 256U);
    PipeBarrier<PIPE_V>();
    VSub(hfF, sHi, hfF, 256U);
    PipeBarrier<PIPE_V>();
    VSub(t0,  t0,  hfF, 256U);
    PipeBarrier<PIPE_V>();
    VAdd(sLo, sLo, t0, 256U);
    PipeBarrier<PIPE_V>();
    Cast<half, float, false>(dstH, sHi, RoundMode::CAST_NONE, 64ULL, 4U, UnaryRepeatParams{1, 1, 4, 8});
    PipeBarrier<PIPE_V>();
    Cast<float, half, false>(hfF, dstH, RoundMode::CAST_NONE, 64ULL, 4U, UnaryRepeatParams{1, 1, 8, 4});
    PipeBarrier<PIPE_V>();
    VSub(t0, sHi, hfF, 256U);
    PipeBarrier<PIPE_V>();
    VAdd(dstL, t0, sLo, 256U);
    PipeBarrier<PIPE_V>();
  }

  __aicore__ inline void CalcBuildDCU(uint32_t pg, uint32_t sub, uint32_t rl,
                                      uint32_t &uP, uint32_t &uM) {
    const uint32_t r = sub * 16U + rl;
    if (pg >= 1U) {
      uP = 32U * r + pg; uM = 1024U - uP;
    } else if (r == 0U) {
      uP = 0U; uM = 512U;
    } else if (r < 16U) {
      uP = 32U * r; uM = 1024U - uP;
    } else {
      uP = 32U * (r - 16U) + 16U; uM = 1024U - uP;
    }
  }

  __aicore__ inline void LoadSliceHalfToF32(
    const LocalTensor<float> &ya, const LocalTensor<float> &yb,
    const LocalTensor<float> &yaMir, const LocalTensor<float> &ybMir,
    const LocalTensor<half> &hAB, const LocalTensor<half> &hABMir,
    uint32_t s, uint32_t n, uint32_t nRows, uint8_t rep64, bool hasQg0,
    const LocalTensor<uint32_t> &idxMirC0) {
    Cast<float, half, false>(ya,    hAB[(0U + s) * n],    RoundMode::CAST_NONE, 64ULL, rep64, UnaryRepeatParams{1, 1, 8, 4});
    Cast<float, half, false>(yb,    hAB[(4U + s) * n],    RoundMode::CAST_NONE, 64ULL, rep64, UnaryRepeatParams{1, 1, 8, 4});
    Cast<float, half, false>(yaMir, hABMir[(0U + s) * n], RoundMode::CAST_NONE, 64ULL, rep64, UnaryRepeatParams{1, 1, 8, 4});
    Cast<float, half, false>(ybMir, hABMir[(4U + s) * n], RoundMode::CAST_NONE, 64ULL, rep64, UnaryRepeatParams{1, 1, 8, 4});
    PipeBarrier<PIPE_V>();
    if (hasQg0) {
      for (uint32_t r = 0U; r < nRows; ++r) {
        Gather(yaMir[r * 256U], ya[r * 256U], idxMirC0, 0U, 64U);
        Gather(ybMir[r * 256U], yb[r * 256U], idxMirC0, 0U, 64U);
      }
      VMask64(); PipeBarrier<PIPE_V>();
    }
  }

  __aicore__ inline void BuildDCExact16(
    const GlobalTensor<float> &hGm, uint64_t hbOff,
    uint32_t pg, uint32_t chunk, uint32_t sub,
    const LocalTensor<half> &dHiBuf, const LocalTensor<float> &dLoBuf,
    const LocalTensor<half> &cHiBuf, const LocalTensor<float> &cLoBuf,
    const LocalTensor<float> &sc,
    const LocalTensor<uint32_t> &idxSub, const LocalTensor<uint32_t> &idxMirC0) {
    const bool hasQg0 = (chunk == 0U);
    LocalTensor<float> gP    = sc[0U * 256U];
    LocalTensor<float> gM    = sc[1U * 256U];
    LocalTensor<float> gPMir = sc[2U * 256U];
    LocalTensor<float> gMMir = sc[3U * 256U];
    LocalTensor<float> aHi   = sc[4U * 256U];
    LocalTensor<float> aLo   = sc[5U * 256U];
    LocalTensor<float> bHi   = sc[6U * 256U];
    LocalTensor<float> bLo   = sc[7U * 256U];
    LocalTensor<float> sHi   = sc[8U * 256U];
    LocalTensor<float> sLo   = sc[9U * 256U];
    LocalTensor<float> t0    = sc[10U * 256U];
    LocalTensor<float> t1    = sc[11U * 256U];
    LocalTensor<float> negA  = sc[12U * 256U];
    LocalTensor<float> hfF   = sc[13U * 256U];
    // Double-buffered hP/hM inside sc[4096..8192) (16 KiB) for 100% MTE2 || V overlap!
    LocalTensor<float> hP0   = sc[4096U];
    LocalTensor<float> hM0   = sc[5120U];
    LocalTensor<float> hP1   = sc[6144U];
    LocalTensor<float> hM1   = sc[7168U];

    uint32_t uP0 = 0U, uM0 = 0U;
    CalcBuildDCU(pg, sub, 0U, uP0, uM0);
    DataCopy(hP0, hGm[hbOff + static_cast<uint64_t>(uP0) * 1024ULL], 1024U);
    DataCopy(hM0, hGm[hbOff + static_cast<uint64_t>(uM0) * 1024ULL], 1024U);
    SetFlag<HardEvent::MTE2_V>(0);

    for (uint32_t rl = 0U; rl < 16U; ++rl) {
      const uint32_t bk = rl & 1U;
      const uint32_t nbk = bk ^ 1U;
      const LocalTensor<float> &curHP = (bk == 0U) ? hP0 : hP1;
      const LocalTensor<float> &curHM = (bk == 0U) ? hM0 : hM1;
      const LocalTensor<float> &nxtHP = (nbk == 0U) ? hP0 : hP1;
      const LocalTensor<float> &nxtHM = (nbk == 0U) ? hM0 : hM1;

      if (rl + 1U < 16U) {
        if (rl >= 1U) WaitFlag<HardEvent::V_MTE2>(nbk);
        uint32_t nuP = 0U, nuM = 0U;
        CalcBuildDCU(pg, sub, rl + 1U, nuP, nuM);
        DataCopy(nxtHP, hGm[hbOff + static_cast<uint64_t>(nuP) * 1024ULL], 1024U);
        DataCopy(nxtHM, hGm[hbOff + static_cast<uint64_t>(nuM) * 1024ULL], 1024U);
        SetFlag<HardEvent::MTE2_V>(nbk);
      }

      const bool isU0Special = (pg == 0U && sub == 0U && rl == 0U);
      WaitFlag<HardEvent::MTE2_V>(bk);
      Gather(gP, curHP, idxSub, 0U, 256U);
      Gather(gM, curHM, idxSub, 0U, 256U);
      SetFlag<HardEvent::V_MTE2>(bk);
      VMask64();
      PipeBarrier<PIPE_V>();

      Swap32In64_F32(gPMir, gP, 4U);
      Swap32In64_F32(gMMir, gM, 4U);
      if (hasQg0) {
        PipeBarrier<PIPE_V>();
        Gather(gPMir, gP, idxMirC0, 0U, 64U);
        Gather(gMMir, gM, idxMirC0, 0U, 64U);
        VMask64();
      }
      PipeBarrier<PIPE_V>();

      if (!isU0Special) {
        VTwoSum(aHi, aLo, gP, gMMir, t0, t1, 256U);
        VTwoSum(bHi, bLo, gPMir, gM, t0, t1, 256U);
        VTwoSum(sHi, sLo, aHi, bHi, t0, t1, 256U);
        VAdd(t0, aLo, bLo, 256U);
        PipeBarrier<PIPE_V>();
        VAdd(sLo, sLo, t0, 256U);
        PipeBarrier<PIPE_V>();
        StoreSplit256_Exact34(dHiBuf[rl * 256U], dLoBuf[rl * 256U], sHi, sLo, sHi, sLo, hfF, t0, 0.5f);
        VMuls(negA, aHi, -1.0f, 256U);
        PipeBarrier<PIPE_V>();
        VTwoSum(sHi, sLo, bHi, negA, t0, t1, 256U);
        VSub(t0, bLo, aLo, 256U);
        PipeBarrier<PIPE_V>();
        VAdd(sLo, sLo, t0, 256U);
        PipeBarrier<PIPE_V>();
        StoreSplit256_Exact34(cHiBuf[rl * 256U], cLoBuf[rl * 256U], sHi, sLo, sHi, sLo, hfF, t0, 0.5f);
      } else {
        VTwoSum(aHi, aLo, gP, gPMir, t0, t1, 256U);
        StoreSplit256_Exact34(dHiBuf[0U], dLoBuf[0U], aHi, aLo, sHi, sLo, hfF, t0, 1.0f);
        VTwoSum(bHi, bLo, gM, gMMir, t0, t1, 256U);
        StoreSplit256_Exact34(cHiBuf[0U], cLoBuf[0U], bHi, bLo, sHi, sLo, hfF, t0, 1.0f);
      }
    }
    WaitFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(1);
  }

  // Fused Top+Bot Filter for nRows in {3, 4}:
  //   - Batches ALL 8 i8->f16 casts under ONE VMask128() burst (zero per-slice mask stalls!)
  //   - Swaps ALL 8 half slices in ONE Swap32In64_Half burst (eliminates 8 redundant i8->f16 casts!)
  //   - Concatenates Top+Bot (2*n) for ONE SplitDF32To4I8_Fast call!
  //   Output layout in dstBuf: slice s at dstBuf[s * 2*n], Top at +0, Bot at +n.
  __aicore__ inline void FilterTopBotRowsExact(
    const LocalTensor<int8_t> &dstBuf,
    const LocalTensor<int8_t> &sa0, const LocalTensor<int8_t> &sa1,
    const LocalTensor<int8_t> &sa2, const LocalTensor<int8_t> &sa3,
    const LocalTensor<int8_t> &sb0, const LocalTensor<int8_t> &sb1,
    const LocalTensor<int8_t> &sb2, const LocalTensor<int8_t> &sb3,
    const LocalTensor<half> &dHiH, const LocalTensor<float> &dLo,
    const LocalTensor<half> &cHiH, const LocalTensor<float> &cLo,
    bool hasQg0, uint32_t nRows,
    const LocalTensor<uint32_t> &idxMirC0, const LocalTensor<float> &work) {
    const uint32_t n = nRows * 256U;
    const uint8_t rep64  = static_cast<uint8_t>(n >> 6U);
    const uint8_t rep128 = static_cast<uint8_t>(n >> 7U);
    constexpr float INV192 = 1.0f / 192.0f;

    LocalTensor<float> dHi     = work[0U * n];
    LocalTensor<float> dFull   = work[1U * n];
    LocalTensor<float> cHi     = work[2U * n];
    LocalTensor<float> cFull   = work[3U * n];
    LocalTensor<float> ya      = work[4U * n];
    LocalTensor<float> yb      = work[5U * n];
    LocalTensor<float> yaMir   = work[6U * n];
    LocalTensor<float> ybMir   = work[7U * n];
    LocalTensor<float> tailTop = work[8U * n];
    LocalTensor<float> tailBot = work[9U * n];
    LocalTensor<half>  hAB     = work[10U * n].ReinterpretCast<half>(); // 8*n halfs: [sa0..3, sb0..3]
    LocalTensor<half>  hABMir  = work[14U * n].ReinterpretCast<half>(); // 8*n halfs: mirrored!
    LocalTensor<float> scTmp   = work[18U * n];

    // 1. Cast dHi/cHi while still in VMask64!
    Cast<float, half, false>(dHi, dHiH, RoundMode::CAST_NONE, 64ULL, rep64, UnaryRepeatParams{1, 1, 8, 4});
    Cast<float, half, false>(cHi, cHiH, RoundMode::CAST_NONE, 64ULL, rep64, UnaryRepeatParams{1, 1, 8, 4});
    PipeBarrier<PIPE_V>();
    VAdd(dFull, dHi, dLo, n);
    VAdd(cFull, cHi, cLo, n);

    // 2. ONE VMask128 burst for ALL 8 int8 -> half casts (ZERO internal barriers!)
    VMask128();
    Cast<half, int8_t, false>(hAB[0U * n], sa0, RoundMode::CAST_NONE, 128ULL, rep128, UnaryRepeatParams{1, 1, 8, 4});
    Cast<half, int8_t, false>(hAB[1U * n], sa1, RoundMode::CAST_NONE, 128ULL, rep128, UnaryRepeatParams{1, 1, 8, 4});
    Cast<half, int8_t, false>(hAB[2U * n], sa2, RoundMode::CAST_NONE, 128ULL, rep128, UnaryRepeatParams{1, 1, 8, 4});
    Cast<half, int8_t, false>(hAB[3U * n], sa3, RoundMode::CAST_NONE, 128ULL, rep128, UnaryRepeatParams{1, 1, 8, 4});
    Cast<half, int8_t, false>(hAB[4U * n], sb0, RoundMode::CAST_NONE, 128ULL, rep128, UnaryRepeatParams{1, 1, 8, 4});
    Cast<half, int8_t, false>(hAB[5U * n], sb1, RoundMode::CAST_NONE, 128ULL, rep128, UnaryRepeatParams{1, 1, 8, 4});
    Cast<half, int8_t, false>(hAB[6U * n], sb2, RoundMode::CAST_NONE, 128ULL, rep128, UnaryRepeatParams{1, 1, 8, 4});
    Cast<half, int8_t, false>(hAB[7U * n], sb3, RoundMode::CAST_NONE, 128ULL, rep128, UnaryRepeatParams{1, 1, 8, 4});
    PipeBarrier<PIPE_V>();

    // 3. ONE Swap32In64_Half burst for ALL 8 half slices (returns in VMask64!)
    Swap32In64_Half(hABMir, hAB, static_cast<uint8_t>(8U * rep128));

    // Slice 3:
    LoadSliceHalfToF32(ya, yb, yaMir, ybMir, hAB, hABMir, 3U, n, nRows, rep64, hasQg0, idxMirC0);
    VMul(tailTop, dFull, ya, n);
    VMul(tailBot, dFull, yb, n);
    VMul(scTmp,   cFull, yaMir, n);
    PipeBarrier<PIPE_V>();
    VMla(tailTop, cFull, ybMir, n);
    VSub(tailBot, tailBot, scTmp, n);
    PipeBarrier<PIPE_V>();
    VMuls(tailTop, tailTop, INV192, n);
    VMuls(tailBot, tailBot, INV192, n);
    PipeBarrier<PIPE_V>();

    // Slice 2:
    LoadSliceHalfToF32(ya, yb, yaMir, ybMir, hAB, hABMir, 2U, n, nRows, rep64, hasQg0, idxMirC0);
    VMla(tailTop, dFull, ya, n);
    VMla(tailBot, dFull, yb, n);
    VMul(scTmp,   cFull, yaMir, n);
    PipeBarrier<PIPE_V>();
    VMla(tailTop, cFull, ybMir, n);
    VSub(tailBot, tailBot, scTmp, n);
    PipeBarrier<PIPE_V>();
    VMuls(tailTop, tailTop, INV192, n);
    VMuls(tailBot, tailBot, INV192, n);
    PipeBarrier<PIPE_V>();

    // Slice 1:
    LoadSliceHalfToF32(ya, yb, yaMir, ybMir, hAB, hABMir, 1U, n, nRows, rep64, hasQg0, idxMirC0);
    VMla(tailTop, dFull, ya, n);
    VMla(tailBot, dFull, yb, n);
    VMul(scTmp,   cFull, yaMir, n);
    PipeBarrier<PIPE_V>();
    VMla(tailTop, cFull, ybMir, n);
    VSub(tailBot, tailBot, scTmp, n);
    PipeBarrier<PIPE_V>();
    VMuls(tailTop, tailTop, INV192, n);
    VMuls(tailBot, tailBot, INV192, n);
    PipeBarrier<PIPE_V>();

    // Slice 0: load into ya/yb/yaMir/ybMir FIRST, then hAB/hABMir ([10n..18n)) are DEAD!
    LoadSliceHalfToF32(ya, yb, yaMir, ybMir, hAB, hABMir, 0U, n, nRows, rep64, hasQg0, idxMirC0);
    LocalTensor<float> accHi    = work[10U * n]; // 2*n: [accTopHi, accBotHi]
    LocalTensor<float> accTopHi = work[10U * n];
    LocalTensor<float> accBotHi = work[11U * n];
    LocalTensor<float> accLo    = work[12U * n]; // 2*n: [accTopLo, accBotLo]
    LocalTensor<float> accTopLo = work[12U * n];
    LocalTensor<float> accBotLo = work[13U * n];
    LocalTensor<float> s0       = work[14U * n];
    LocalTensor<float> s1       = work[15U * n];
    LocalTensor<float> s2       = work[16U * n];
    LocalTensor<float> s3       = work[17U * n];
    LocalTensor<float> s4       = work[18U * n];

    // Top: dHi*ya + cHi*ybMir + (tailTop + dLo*ya + cLo*ybMir)
    VMul(s0,      dHi, ya, n);
    VMul(s1,      cHi, ybMir, n);
    VMla(tailTop, dLo, ya, n);
    PipeBarrier<PIPE_V>();
    VMla(tailTop, cLo, ybMir, n);
    VTwoSum(accTopHi, accTopLo, s0, s1, s2, s3, n);
    VAdd(accTopLo, accTopLo, tailTop, n);

    // Bot: dHi*yb - cHi*yaMir + (tailBot + dLo*yb - cLo*yaMir)
    VMul(s0,      dHi, yb, n);
    VMul(s1,      cHi, yaMir, n);
    VMla(tailBot, dLo, yb, n);
    VMul(s4,      cLo, yaMir, n);
    PipeBarrier<PIPE_V>();
    VMuls(s1, s1, -1.0f, n);
    VSub(tailBot, tailBot, s4, n);
    PipeBarrier<PIPE_V>();
    VTwoSum(accBotHi, accBotLo, s0, s1, s2, s3, n);
    VAdd(accBotLo, accBotLo, tailBot, n);
    PipeBarrier<PIPE_V>();

    // Single concatenated 2*n SplitDF32To4I8_Fast (reuses dead work[0..9n) as sc!)
    const uint32_t n2 = 2U * n;
    SplitDF32To4I8_Fast(dstBuf[0U], dstBuf[n2], dstBuf[2U * n2], dstBuf[3U * n2],
                        accHi, accLo, work[0U], n2);
  }

  // Self-mirror row (u=0 or u=512, only 1 row per slab for pg==0 && sub==0!)
  __aicore__ inline void FilterSelfMirrorRow(
    const LocalTensor<int8_t> &dst0, const LocalTensor<int8_t> &dst1,
    const LocalTensor<int8_t> &dst2, const LocalTensor<int8_t> &dst3,
    const LocalTensor<int8_t> &sa0, const LocalTensor<int8_t> &sa1,
    const LocalTensor<int8_t> &sa2, const LocalTensor<int8_t> &sa3,
    const LocalTensor<half> &dHiH, const LocalTensor<float> &dLo,
    const LocalTensor<float> &work) {
    constexpr uint32_t n = 256U;
    constexpr float INV192 = 1.0f / 192.0f;
    LocalTensor<float> dHi   = work[0U * n];
    LocalTensor<float> dFull = work[1U * n];
    LocalTensor<float> ya    = work[2U * n];
    LocalTensor<float> accHi = work[3U * n];
    LocalTensor<float> tail  = work[4U * n];
    LocalTensor<float> sc    = work[5U * n];
    LocalTensor<half>  tmpH  = sc[4U * n].ReinterpretCast<half>();

    Cast<float, half, false>(dHi, dHiH, RoundMode::CAST_NONE, 64ULL, 4U, UnaryRepeatParams{1, 1, 8, 4});
    PipeBarrier<PIPE_V>();
    VAdd(dFull, dHi, dLo, n);
    PipeBarrier<PIPE_V>();

    I8ToF32_M64(ya, sa3, tmpH, n);
    VMul(tail, dFull, ya, n); PipeBarrier<PIPE_V>(); VMuls(tail, tail, INV192, n); PipeBarrier<PIPE_V>();
    I8ToF32_M64(ya, sa2, tmpH, n);
    VMla(tail, dFull, ya, n); PipeBarrier<PIPE_V>(); VMuls(tail, tail, INV192, n); PipeBarrier<PIPE_V>();
    I8ToF32_M64(ya, sa1, tmpH, n);
    VMla(tail, dFull, ya, n); PipeBarrier<PIPE_V>(); VMuls(tail, tail, INV192, n); PipeBarrier<PIPE_V>();
    I8ToF32_M64(ya, sa0, tmpH, n);
    VMul(accHi, dHi, ya, n);
    VMla(tail,  dLo, ya, n);
    PipeBarrier<PIPE_V>();
    SplitDF32To4I8_Fast(dst0, dst1, dst2, dst3, accHi, tail, sc, n);
  }

  // Pass 0 helper for batch slice [bStart, bEnd) with CHUNK=4096 & double-buffered MTE2/MTE3!
  __aicore__ inline void RunPass0Range(
    const GlobalTensor<float> &fieldBpGm, const GlobalTensor<int8_t> &outI8Gm,
    const LocalTensor<float> &ub, uint32_t aivId, uint32_t totalAivs, uint32_t bStart, uint32_t bEnd) {
    if (bStart >= bEnd) return;
    constexpr uint32_t CHUNK = 4096U;
    // UB: inF0(16K), inF1(16K), sc(3*16K=48K), dA(4*4K=16K), dB(4*4K=16K) = 112 KiB <= 188 KiB
    LocalTensor<float>  inF0 = ub[0U];
    LocalTensor<float>  inF1 = ub[4096U];
    LocalTensor<float>  sc   = ub[8192U];
    LocalTensor<int8_t> dA   = ub[20480U].ReinterpretCast<int8_t>();
    LocalTensor<int8_t> dB   = ub[24576U].ReinterpretCast<int8_t>();

    const uint32_t chunksPerBatch = PLANE_F / CHUNK; // 256
    const uint32_t totalChunks = (bEnd - bStart) * chunksPerBatch;
    if (aivId >= totalChunks) return;

    uint32_t curCi = aivId;
    {
      const uint32_t b = bStart + curCi / chunksPerBatch;
      const uint32_t off = (curCi % chunksPerBatch) * CHUNK;
      DataCopy(inF0, fieldBpGm[static_cast<uint64_t>(b) * PLANE_F + off], CHUNK);
      SetFlag<HardEvent::MTE2_V>(0);
    }
    uint32_t iter = 0U;
    for (uint32_t ci = aivId; ci < totalChunks; ci += totalAivs, ++iter) {
      const uint32_t bk = iter & 1U;
      const uint32_t nbk = bk ^ 1U;
      const LocalTensor<float>  &curIn = (bk == 0U) ? inF0 : inF1;
      const LocalTensor<float>  &nxtIn = (nbk == 0U) ? inF0 : inF1;
      const LocalTensor<int8_t> &curD  = (bk == 0U) ? dA : dB;

      const uint32_t nextCi = ci + totalAivs;
      if (nextCi < totalChunks) {
        if (iter >= 1U) WaitFlag<HardEvent::V_MTE2>(nbk);
        const uint32_t nb = bStart + nextCi / chunksPerBatch;
        const uint32_t noff = (nextCi % chunksPerBatch) * CHUNK;
        DataCopy(nxtIn, fieldBpGm[static_cast<uint64_t>(nb) * PLANE_F + noff], CHUNK);
        SetFlag<HardEvent::MTE2_V>(nbk);
      }

      if (iter >= 2U) WaitFlag<HardEvent::MTE3_V>(bk);
      WaitFlag<HardEvent::MTE2_V>(bk);
      SplitF32To4I8_Fast(curD[0U], curD[CHUNK], curD[2U * CHUNK], curD[3U * CHUNK], curIn, sc, CHUNK);
      SetFlag<HardEvent::V_MTE2>(bk);
      SetFlag<HardEvent::V_MTE3>(bk);
      WaitFlag<HardEvent::V_MTE3>(bk);

      const uint32_t b = bStart + ci / chunksPerBatch;
      const uint64_t bOff = static_cast<uint64_t>(b) * BATCH_B + static_cast<uint64_t>(ci % chunksPerBatch) * CHUNK;
      DataCopy(outI8Gm[bOff + 0ULL * SLICE_B], curD[0U],         CHUNK);
      DataCopy(outI8Gm[bOff + 1ULL * SLICE_B], curD[CHUNK],      CHUNK);
      DataCopy(outI8Gm[bOff + 2ULL * SLICE_B], curD[2U * CHUNK], CHUNK);
      DataCopy(outI8Gm[bOff + 3ULL * SLICE_B], curD[3U * CHUNK], CHUNK);
      SetFlag<HardEvent::MTE3_V>(bk);
    }
    if (iter >= 1U) {
      WaitFlag<HardEvent::V_MTE2>((iter - 1U) & 1U);
      WaitFlag<HardEvent::MTE3_V>((iter - 1U) & 1U);
    }
    if (iter >= 2U) {
      WaitFlag<HardEvent::V_MTE2>((iter - 2U) & 1U);
      WaitFlag<HardEvent::MTE3_V>((iter - 2U) & 1U);
    }
    PipeBarrier<PIPE_ALL>();
  }

  // Pass 6 helper for batch slice [bStart, bEnd) with batched VMask128 + double-buffered MTE3!
  __aicore__ inline void RunPass6Range(
    const GlobalTensor<int8_t> &outI8Gm, const GlobalTensor<float> &outF32Gm,
    const LocalTensor<float> &ub, uint32_t aivId, uint32_t totalAivs,
    uint32_t bStart, uint32_t bEnd, uint32_t norm) {
    if (bStart >= bEnd) return;
    const uint32_t total128 = PLANE_F >> 7U; // 8192
    const uint32_t base128  = total128 / totalAivs;
    const uint32_t rem128   = total128 % totalAivs;
    const uint32_t myStartU = (aivId * base128 + ((aivId < rem128) ? aivId : rem128)) << 7U;
    const uint32_t myLen    = (base128 + ((aivId < rem128) ? 1U : 0U)) << 7U;
    const uint32_t myCap    = ((base128 + 1U) << 7U);
    const uint32_t blk      = (totalAivs >= 32U) ? 2048U : 512U;

    LocalTensor<int8_t> s0 = ub[0U].ReinterpretCast<int8_t>();
    LocalTensor<int8_t> s1 = s0[1U * myCap];
    LocalTensor<int8_t> s2 = s0[2U * myCap];
    LocalTensor<int8_t> s3 = s0[3U * myCap];
    const uint32_t scratchFOff = myCap;
    LocalTensor<float> fAcc0 = ub[scratchFOff + 0U];
    LocalTensor<float> fAcc1 = ub[scratchFOff + blk];
    LocalTensor<float> fTmp  = ub[scratchFOff + 2U * blk];
    LocalTensor<half>  hAll  = ub[scratchFOff + 3U * blk].ReinterpretCast<half>(); // 4*blk halfs = 2*blk f32

    constexpr float INV192 = 1.0f / 192.0f;
    const float scaleOut = (norm != 0U) ? (1.0f / 48.0f) : (1048576.0f / 48.0f);
    const float scaleHi  = (norm != 0U) ? (1365.0f / 65536.0f) : 21845.0f;
    const float scaleLo  = (norm != 0U) ? (1.0f / (3.0f * 65536.0f)) : (1.0f / 3.0f);

    for (uint32_t b = bStart; b < bEnd; ++b) {
      const uint64_t bOffI8 = static_cast<uint64_t>(b) * BATCH_B + myStartU;
      if (myLen > 0U) {
        DataCopy(s0, outI8Gm[bOffI8 + 0ULL * SLICE_B], myLen);
        DataCopy(s1, outI8Gm[bOffI8 + 1ULL * SLICE_B], myLen);
        DataCopy(s2, outI8Gm[bOffI8 + 2ULL * SLICE_B], myLen);
        DataCopy(s3, outI8Gm[bOffI8 + 3ULL * SLICE_B], myLen);
        SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
      }
      SyncAll<true>();

      const uint64_t bOffF32 = static_cast<uint64_t>(b) * PLANE_F + myStartU;
      uint32_t it = 0U;
      for (uint32_t off = 0U; off < myLen; off += blk, ++it) {
        const uint32_t bk = it & 1U;
        const uint32_t n = (off + blk <= myLen) ? blk : (myLen - off);
        const uint8_t rep64  = static_cast<uint8_t>(n >> 6U);
        const uint8_t rep128 = static_cast<uint8_t>(n >> 7U);
        const LocalTensor<float> &fAcc = (bk == 0U) ? fAcc0 : fAcc1;

        if (it >= 2U) WaitFlag<HardEvent::MTE3_V>(bk);
        // ONE VMask128 burst for ALL 4 slices!
        VMask128();
        Cast<half, int8_t, false>(hAll[0U * blk], s3[off], RoundMode::CAST_NONE, 128ULL, rep128, UnaryRepeatParams{1, 1, 8, 4});
        Cast<half, int8_t, false>(hAll[1U * blk], s2[off], RoundMode::CAST_NONE, 128ULL, rep128, UnaryRepeatParams{1, 1, 8, 4});
        Cast<half, int8_t, false>(hAll[2U * blk], s1[off], RoundMode::CAST_NONE, 128ULL, rep128, UnaryRepeatParams{1, 1, 8, 4});
        Cast<half, int8_t, false>(hAll[3U * blk], s0[off], RoundMode::CAST_NONE, 128ULL, rep128, UnaryRepeatParams{1, 1, 8, 4});
        VMask64();
        PipeBarrier<PIPE_V>();

        Cast<float, half, false>(fAcc, hAll[0U * blk], RoundMode::CAST_NONE, 64ULL, rep64, UnaryRepeatParams{1, 1, 8, 4});
        Cast<float, half, false>(fTmp, hAll[1U * blk], RoundMode::CAST_NONE, 64ULL, rep64, UnaryRepeatParams{1, 1, 8, 4});
        PipeBarrier<PIPE_V>();
        VMuls(fAcc, fAcc, INV192, n);
        PipeBarrier<PIPE_V>();
        VAdd(fAcc, fAcc, fTmp, n);
        Cast<float, half, false>(fTmp, hAll[2U * blk], RoundMode::CAST_NONE, 64ULL, rep64, UnaryRepeatParams{1, 1, 8, 4});
        PipeBarrier<PIPE_V>();
        VMuls(fAcc, fAcc, INV192, n);
        PipeBarrier<PIPE_V>();
        VAdd(fAcc, fAcc, fTmp, n);
        Cast<float, half, false>(fTmp, hAll[3U * blk], RoundMode::CAST_NONE, 64ULL, rep64, UnaryRepeatParams{1, 1, 8, 4});
        PipeBarrier<PIPE_V>();
        VMuls(fAcc, fAcc, INV192 * scaleOut, n);
        PipeBarrier<PIPE_V>();
        Axpy<float, float, false>(fAcc, fTmp, scaleLo, 64ULL, rep64, UnaryRepeatParams{1, 1, 8, 8});
        VMuls(fTmp, fTmp, scaleHi, n);
        PipeBarrier<PIPE_V>();
        VAdd(fAcc, fTmp, fAcc, n);
        SetFlag<HardEvent::V_MTE3>(bk);
        WaitFlag<HardEvent::V_MTE3>(bk);
        DataCopy(outF32Gm[bOffF32 + off], fAcc, n);
        SetFlag<HardEvent::MTE3_V>(bk);
      }
      if (it >= 1U) WaitFlag<HardEvent::MTE3_V>((it - 1U) & 1U);
      if (it >= 2U) WaitFlag<HardEvent::MTE3_V>((it - 2U) & 1U);
      PipeBarrier<PIPE_ALL>();
    }
  }

  // =========================================================================
  // AIV Main Entry: Uneven 2-Wave Pass 0 -> Pipelined Pass 3 -> Uneven 2-Wave Pass 6
  // =========================================================================
  __aicore__ __attribute__((noinline)) void RunVec(
    GM_ADDR fieldAddr, GM_ADDR hAddr, GM_ADDR outAddr, GM_ADDR tilingAddr,
    uint32_t aivId, uint32_t group, uint32_t sub, uint32_t blocks, uint32_t totalAivs,
    uint32_t B, uint32_t Bh, uint32_t norm) {
    GlobalTensor<float> fieldBpGm, hGm, outF32Gm;
    GlobalTensor<int8_t> outI8Gm;
    GlobalTensor<uint32_t> idxAllGm;
    fieldBpGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fieldAddr + BPGM_OFFSET),
                              static_cast<uint64_t>(B) * PLANE_F);
    hGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(hAddr), static_cast<uint64_t>(Bh) * PLANE_F);
    outF32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(outAddr), static_cast<uint64_t>(B) * PLANE_F);
    outI8Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(outAddr), static_cast<uint64_t>(B) * BATCH_B);
    idxAllGm.SetGlobalBuffer(
      reinterpret_cast<__gm__ uint32_t *>(tilingAddr + sizeof(FusedPropStepTilingHeader) + OFF_AIV_IDX), 1024U);

    LocalTensor<float> ub(TPosition::VECCALC, 0U, 48128U); // 188 KiB <= 191 KiB
    VMask64();

    // ---- PASS 0 || PASS 1a (uneven 2-wave: 1 batch exposed for B>=3!) ----
    const uint32_t bWave0 = B >> 1U;
    if (bWave0 > 0U) {
      RunPass0Range(fieldBpGm, outI8Gm, ub, aivId, totalAivs, 0U, bWave0);
      SyncAll<false>(); // AIC starts Pass 1a [0, bWave0) while AIV packs [bWave0, B)!
      RunPass0Range(fieldBpGm, outI8Gm, ub, aivId, totalAivs, bWave0, B);
      SyncAll<false>();
    } else {
      RunPass0Range(fieldBpGm, outI8Gm, ub, aivId, totalAivs, 0U, B);
      SyncAll<false>();
    }

    // ---- PASS 3: Pipelined with AIC Pass 2 || Pass 4 via CrossCoreSetFlag<2>! ----
    // UB Map (184.25 KiB <= 188 KiB):
    //   [0      .. 8K)     dHiBuf (16x256 half)
    //   [8K     .. 16K)    cHiBuf (16x256 half)
    //   [16K    .. 32K)    dLoBuf (16x256 f32)
    //   [32K    .. 48K)    cLoBuf (16x256 f32)
    //   [48K    .. 80K)    sIn (sInTop 16K + sInBot 16K)
    //   [80K    .. 96K)    sOut0 (8K) + sOut1 (8K) double-buffered MTE3!
    //   [96K    .. 180K)   work (21 * 1024 f32 = 84K; also holds BuildDC sc + hP0/hM0/hP1/hM1!)
    //   [180K   .. 184K)   idxAll (1024 u32 = 4K)
    //   [184K   .. 184.25K) idxMirC0 (64 u32 = 256 B)
    LocalTensor<half>     dHiBuf   = ub[0U].ReinterpretCast<half>();
    LocalTensor<half>     cHiBuf   = ub[2048U].ReinterpretCast<half>();
    LocalTensor<float>    dLoBuf   = ub[4096U];
    LocalTensor<float>    cLoBuf   = ub[8192U];
    LocalTensor<int8_t>   sInTop   = ub[12288U].ReinterpretCast<int8_t>();
    LocalTensor<int8_t>   sInBot   = sInTop[16384U];
    LocalTensor<int8_t>   sOut0    = ub[20480U].ReinterpretCast<int8_t>();
    LocalTensor<int8_t>   sOut1    = ub[22528U].ReinterpretCast<int8_t>();
    LocalTensor<float>    work     = ub[24576U];
    LocalTensor<uint32_t> idxAll   = ub[46080U].ReinterpretCast<uint32_t>();
    LocalTensor<uint32_t> idxMirC0 = ub[47104U].ReinterpretCast<uint32_t>();

    DataCopy(idxAll, idxAllGm, 1024U);
    for (uint32_t c = 0U; c < 64U; ++c) {
      const uint32_t mc = (c == 0U || c == 16U) ? c : (c ^ 16U);
      idxMirC0.SetValue(c, mc * 4U);
    }
    SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
    PipeBarrier<PIPE_ALL>();
    VMask64();

    uint32_t myStart = 0U, myCount = 0U;
    GetCenterRange(group, blocks, B, myStart, myCount);
    const DataCopyParams cp16In{16, 8, 24, 0};
    const DataCopyParams cp4Out{4, 8, 0, 24};
    const DataCopyParams cp3Out{3, 8, 0, 24};
    const DataCopyParams cp1Out{1, 8, 0, 0};
    uint32_t loadedPc = 0xFFFFFFFFU;

    for (uint32_t i = 0U; i < myCount; ++i) {
      const uint32_t ti    = myStart + i;
      const uint32_t pc    = ti / B;
      const uint32_t b     = ti - pc * B;
      const uint32_t pg    = pc >> 2U;
      const uint32_t chunk = pc & 3U;
      const bool hasQg0    = (chunk == 0U);

      if (Bh != 1U || pc != loadedPc) {
        const uint64_t hbOff = (Bh == 1U) ? 0ULL : (static_cast<uint64_t>(b) * PLANE_F);
        BuildDCExact16(hGm, hbOff, pg, chunk, sub, dHiBuf, dLoBuf, cHiBuf, cLoBuf,
                       work, idxAll[chunk * 256U], idxMirC0);
        loadedPc = pc;
      }

      CrossCoreWaitFlag<2>(static_cast<uint16_t>(i & 1U));

      const uint64_t slabBase = static_cast<uint64_t>(b) * BATCH_B +
                                static_cast<uint64_t>(pg * 64U) * ROW_B +
                                static_cast<uint64_t>(chunk * 256U);
      const uint32_t rowTop0 = (pg >= 1U) ? (sub * 16U) : (sub * 32U);
      const uint32_t rowBot0 = (pg >= 1U) ? (32U + sub * 16U) : (sub * 32U + 16U);

      #pragma unroll
      for (uint32_t s = 0U; s < 4U; ++s) {
        const uint64_t sOff = slabBase + static_cast<uint64_t>(s) * SLICE_B;
        DataCopy(sInTop[s * 4096U], outI8Gm[sOff + static_cast<uint64_t>(rowTop0) * ROW_B], cp16In);
        DataCopy(sInBot[s * 4096U], outI8Gm[sOff + static_cast<uint64_t>(rowBot0) * ROW_B], cp16In);
      }
      SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);

      if (pg == 0U && sub == 0U) {
        FilterSelfMirrorRow(sOut0[0U], sOut0[1024U], sOut0[2048U], sOut0[3072U],
                            sInTop[0U], sInTop[4096U], sInTop[8192U], sInTop[12288U],
                            dHiBuf[0U], dLoBuf[0U], work);
        FilterSelfMirrorRow(sOut0[4096U], sOut0[5120U], sOut0[6144U], sOut0[7168U],
                            sInBot[0U], sInBot[4096U], sInBot[8192U], sInBot[12288U],
                            cHiBuf[0U], cLoBuf[0U], work);
        SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
        #pragma unroll
        for (uint32_t s = 0U; s < 4U; ++s) {
          const uint64_t sOff = slabBase + static_cast<uint64_t>(s) * SLICE_B;
          DataCopy(outI8Gm[sOff + 0ULL * ROW_B],  sOut0[s * 1024U],          cp1Out);
          DataCopy(outI8Gm[sOff + 16ULL * ROW_B], sOut0[4096U + s * 1024U],  cp1Out);
        }
        SetFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(0);

        uint32_t it = 0U;
        for (uint32_t r = 1U; r < 16U; ++it) {
          const uint32_t bk = it & 1U;
          const uint32_t nr = (r == 1U) ? 3U : 4U;
          const uint32_t rOff = r * 256U;
          const uint32_t n = nr * 256U;
          const uint32_t n2 = 2U * n;
          const LocalTensor<int8_t> &curOut = (bk == 0U) ? sOut0 : sOut1;
          if (it >= 2U) WaitFlag<HardEvent::MTE3_V>(bk);
          FilterTopBotRowsExact(
            curOut,
            sInTop[0U + rOff], sInTop[4096U + rOff], sInTop[8192U + rOff], sInTop[12288U + rOff],
            sInBot[0U + rOff], sInBot[4096U + rOff], sInBot[8192U + rOff], sInBot[12288U + rOff],
            dHiBuf[rOff], dLoBuf[rOff], cHiBuf[rOff], cLoBuf[rOff],
            hasQg0, nr, idxMirC0, work);
          SetFlag<HardEvent::V_MTE3>(bk); WaitFlag<HardEvent::V_MTE3>(bk);
          const DataCopyParams &cpW = (nr == 3U) ? cp3Out : cp4Out;
          #pragma unroll
          for (uint32_t s = 0U; s < 4U; ++s) {
            const uint64_t sOff = slabBase + static_cast<uint64_t>(s) * SLICE_B;
            DataCopy(outI8Gm[sOff + static_cast<uint64_t>(rowTop0 + r) * ROW_B], curOut[s * n2],     cpW);
            DataCopy(outI8Gm[sOff + static_cast<uint64_t>(rowBot0 + r) * ROW_B], curOut[s * n2 + n], cpW);
          }
          SetFlag<HardEvent::MTE3_V>(bk);
          r += nr;
        }
        WaitFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(1);
      } else {
        for (uint32_t it = 0U; it < 4U; ++it) {
          const uint32_t bk = it & 1U;
          const uint32_t r = it * 4U;
          const uint32_t rOff = r * 256U;
          const LocalTensor<int8_t> &curOut = (bk == 0U) ? sOut0 : sOut1;
          if (it >= 2U) WaitFlag<HardEvent::MTE3_V>(bk);
          FilterTopBotRowsExact(
            curOut,
            sInTop[0U + rOff], sInTop[4096U + rOff], sInTop[8192U + rOff], sInTop[12288U + rOff],
            sInBot[0U + rOff], sInBot[4096U + rOff], sInBot[8192U + rOff], sInBot[12288U + rOff],
            dHiBuf[rOff], dLoBuf[rOff], cHiBuf[rOff], cLoBuf[rOff],
            hasQg0, 4U, idxMirC0, work);
          SetFlag<HardEvent::V_MTE3>(bk); WaitFlag<HardEvent::V_MTE3>(bk);
          #pragma unroll
          for (uint32_t s = 0U; s < 4U; ++s) {
            const uint64_t sOff = slabBase + static_cast<uint64_t>(s) * SLICE_B;
            DataCopy(outI8Gm[sOff + static_cast<uint64_t>(rowTop0 + r) * ROW_B], curOut[s * 2048U],          cp4Out);
            DataCopy(outI8Gm[sOff + static_cast<uint64_t>(rowBot0 + r) * ROW_B], curOut[s * 2048U + 1024U],  cp4Out);
          }
          SetFlag<HardEvent::MTE3_V>(bk);
        }
        WaitFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(1);
      }
      CrossCoreSetFlag<2, PIPE_MTE3>(static_cast<uint16_t>(2U + (i & 1U)));
      SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
    }
    PipeBarrier<PIPE_ALL>();

    // ---- PASS 5b || PASS 6 (uneven 2-wave: only 1 batch exposed at tail for B>=3!) ----
    const uint32_t bWave5 = B >> 1U;
    if (bWave5 > 0U) {
      SyncAll<false>(); // AIC finished Pass 5b [0, bWave5)!
      RunPass6Range(outI8Gm, outF32Gm, ub, aivId, totalAivs, 0U, bWave5, norm);
      SyncAll<false>(); // AIC finished Pass 5b [bWave5, B)!
      RunPass6Range(outI8Gm, outF32Gm, ub, aivId, totalAivs, bWave5, B, norm);
    } else {
      SyncAll<false>();
      RunPass6Range(outI8Gm, outF32Gm, ub, aivId, totalAivs, 0U, B, norm);
    }
  }
};

} // namespace fps_f32_1024
