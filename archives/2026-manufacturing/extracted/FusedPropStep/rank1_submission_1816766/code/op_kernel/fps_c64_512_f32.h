#pragma once
// Native-Precision 7-Pass Hybrid All-Cube 2D Engine v12.3:
//   Outer 4 Passes (Pure-FP32, ZERO Split, ZERO img2colv2):
//     - Pass 1 (AIC): CubeRowOuter64 (1-DMA 32 KiB contiguous Nd2Nz + srcStride=4 L0B + CFG_NZ 4 KiB FixGm, unitFlag=3)
//     - Pass 2 (AIC): CubeColOuter32 (32-pt FP32, W_COL=512 2 KiB bursts, unitFlag=3, early RX32 prefetch)
//     - Pass 6 (AIC): CubeColOuter32 (32-pt FP32, symmetric H32 stays resident in L0A!)
//     - Pass 7 (AIC): CubeRowOuter64^T (1-DMA 32 KiB contiguous Nd2Nz + CFG_NZ 4 KiB FixGm, unitFlag=3)
//   Center 3 Passes (ZERO img2colv2, ZERO SyncAll, ZERO FIX_MTE2, M=64 Dual-Batch RX32 Sharing + 1-Shot 8-Row AIV!):
//     - Pass 3 (AIC): Compact noinline CenterDualHalf<false> (M=64 shares RX32 across b0+b1, HALF Mmad/MTE1/scalar!)
//     - Pass 4 (AIV): Compact (<10 KB single-page!) Dual-H UB-Resident 1-Shot 8-Row ProcessVecHalf8 (4096f MulH, cp8In!)
//     - Pass 5 (AIC): Compact noinline CenterDualHalf<true>  (M=64 shares RX32^T across b0+b1!)
// Covers KERNEL_PATH == 23, DTYPE_MODE == 2 (complex64), N == 512, M == 512, B >= 1, Bh in {1, B}, norm in {0, 1}, 0 B WS.

#include "kernel_operator.h"
#include "fused_prop_step_tiling.h"

namespace fps_c64_512_f32 {
using namespace AscendC;

class KernelC64_512_F32 {
public:
  static constexpr uint32_t N = 512U;
  static constexpr uint32_t M = 512U;
  static constexpr uint32_t ROW_F = 1024U;                // 512 complex = 1024 floats per row
  static constexpr uint32_t PLANE_F = N * ROW_F;          // 524,288 floats = 2 MiB
  static constexpr uint32_t OUTER_STRIDE_F = 16U * ROW_F; // 16,384 floats <= 65,535
  static constexpr uint32_t ROW_GRP = 8U;                 // 8 rows -> 64x128 = 8192 floats = 32 KiB
  static constexpr uint32_t W_ROW = ROW_GRP * 16U;        // 128
  static constexpr uint64_t BPGM_OFFSET = 0x100000000000ULL;

  // Payload layout in u32 words (54,784 words = 214 KiB <= 256 KiB, all 2 KiB-aligned):
  static constexpr uint32_t OFF_H64_F32   = 0U;      // 4,096 f32 (16 KiB, Pass 1 startup!)
  static constexpr uint32_t OFF_H32_F32   = 4096U;   // 1,024 f32 (4 KiB)
  static constexpr uint32_t OFF_NEG_I32   = 5120U;   // 1,024 f16 = 512 u32 (2 KiB)
  static constexpr uint32_t OFF_M32_F32   = 5632U;   // 16 x 1,024 f32 (64 KiB)
  static constexpr uint32_t OFF_RX32      = 22016U;  // 32 x [hi(1024 f16), lo(1024 f16)] (128 KiB)
  static constexpr uint32_t PAYLOAD_WORDS = 54784U;  // 214 KiB

  __aicore__ inline void Run(GM_ADDR field, GM_ADDR h, GM_ADDR out, GM_ADDR tilingAddr,
                             const FusedPropStepTilingHeader &t) {
    const uint32_t B = t.B;
    const uint32_t Bh = t.Bh;
    const uint32_t blocks = t.usedCores;
    if ASCEND_IS_AIC {
      RunCube(field, out, tilingAddr, static_cast<uint32_t>(GetBlockIdx()), B, blocks);
    }
    if ASCEND_IS_AIV {
      const uint32_t group = static_cast<uint32_t>(GetBlockIdx()) / static_cast<uint32_t>(GetTaskRation());
      const uint32_t sub = static_cast<uint32_t>(GetSubBlockIdx());
      RunVec(h, out, group, sub, B, Bh, blocks);
    }
  }

private:
  // =========================================================================
  // Shared Slab Schedule: 16 * B slabs, g-major / b-minor (Bh==1 reuses h!)
  // =========================================================================
  __aicore__ inline void GetSlabRange(uint32_t group, uint32_t blocks, uint32_t B,
                                      uint32_t &startOut, uint32_t &countOut) const {
    const uint32_t total = 16U * B;
    const uint32_t base  = total / blocks;
    const uint32_t rem   = total % blocks;
    countOut = base + ((group < rem) ? 1U : 0U);
    startOut = group * base + ((group < rem) ? group : rem);
  }

  // =========================================================================
  // AIC Primitives
  // =========================================================================
  __aicore__ inline void RawFixGm(const GlobalTensor<float> &dst, uint64_t dstOff,
                                  const LocalTensor<float> &src, uint16_t nSize, uint16_t mSize,
                                  uint32_t dstStride, uint16_t srcStride, uint8_t unitFlag) {
    copy_matrix_cc_to_gm(const_cast<__gm__ float *>(dst.GetPhyAddr()) + dstOff,
                         (__cc__ float *)(src.GetPhyAddr()),
                         0, nSize, mSize, dstStride, srcStride, unitFlag,
                         QuantMode_t::NoQuant, 0, false, true);
  }

  // CFG_NZ 4 KiB linear Fixpipe for CubeRowOuter64 (8 rows x 64x16 = 32 KiB contiguous)
  __aicore__ inline void RawFixGmRowNz(const GlobalTensor<float> &dst, uint64_t dstOff,
                                       const LocalTensor<float> &src, uint8_t unitFlag) {
    copy_matrix_cc_to_gm(const_cast<__gm__ float *>(dst.GetPhyAddr()) + dstOff,
                         (__cc__ float *)(src.GetPhyAddr()),
                         0, W_ROW, 64, 128, 64, unitFlag,
                         QuantMode_t::NoQuant, 0, false, false);
  }

  __aicore__ inline void FixL1NzF16(const LocalTensor<half> &dst, const LocalTensor<float> &src,
                                    uint16_t mSize, uint16_t nSize, uint8_t unitFlag = 0) {
    copy_matrix_cc_to_cbuf(reinterpret_cast<__cbuf__ half *>(dst.GetPhyAddr()),
                           (__cc__ float *)(src.GetPhyAddr()),
                           0, nSize, mSize, mSize, mSize, unitFlag,
                           QuantMode_t::F322F16, 0, false, false);
  }

  __aicore__ inline void LoadW32_F32(const LocalTensor<float> &dstL0A, const LocalTensor<float> &srcL1) {
    LoadData2DParams ld{};
    ld.repeatTimes = 8;
    ld.srcStride = 1;
    LoadData(dstL0A, srcL1, ld);
  }

  __aicore__ inline void LoadW32Trans_F32(const LocalTensor<float> &dstL0A, const LocalTensor<float> &srcL1) {
    LoadData2dTransposeParams tp{};
    tp.repeatTimes = 1;
    LoadDataWithTranspose(dstL0A[0U],   srcL1[0U],   tp);
    LoadDataWithTranspose(dstL0A[512U], srcL1[256U], tp);
    LoadDataWithTranspose(dstL0A[256U], srcL1[512U], tp);
    LoadDataWithTranspose(dstL0A[768U], srcL1[768U], tp);
  }

  __aicore__ inline void LoadA64Trans_F32(const LocalTensor<float> &dstL0A, const LocalTensor<float> &srcL1) {
    LoadData2dTransposeParams tp{};
    tp.repeatTimes = 1;
    #pragma unroll
    for (uint32_t kb = 0U; kb < 4U; ++kb) {
      #pragma unroll
      for (uint32_t mb = 0U; mb < 4U; ++mb) {
        LoadDataWithTranspose(dstL0A[kb * 1024U + mb * 256U], srcL1[mb * 1024U + kb * 256U], tp);
      }
    }
  }

  __aicore__ inline void LoadW32_F16_ZZ(const LocalTensor<half> &dstL0A, const LocalTensor<half> &srcL1) {
    LoadData2DParams ld{};
    ld.repeatTimes = 4;
    ld.srcStride = 1;
    LoadData(dstL0A, srcL1, ld);
  }

  template <uint32_t K_ROWS, uint32_t N_COLS>
  __aicore__ inline void LoadBL0B_F32(const LocalTensor<float> &dstL0B, const LocalTensor<float> &srcL1) {
    LoadData2dTransposeParams tp{};
    tp.repeatTimes = static_cast<uint8_t>(N_COLS / 16U);
    tp.srcStride = 1;
    tp.dstFracGap = static_cast<uint16_t>((N_COLS / 16U) - 1U);
    #pragma unroll
    for (uint32_t r1 = 0U; r1 < K_ROWS / 16U; ++r1) {
      LoadDataWithTranspose(dstL0B[r1 * 16U * N_COLS], srcL1[r1 * 16U * N_COLS], tp);
    }
  }

  // Load 64 x 128 FP32 from 1-DMA contiguous [8 rows x 4 r1 x 16x16 NZ] -> L0B nZ (srcStride=4)!
  __aicore__ inline void LoadBRowOuter64_F32(const LocalTensor<float> &dstL0B, const LocalTensor<float> &srcL1) {
    LoadData2dTransposeParams tp{};
    tp.repeatTimes = 8;
    tp.srcStride = 4;
    tp.dstFracGap = 7;
    #pragma unroll
    for (uint32_t r1 = 0U; r1 < 4U; ++r1) {
      LoadDataWithTranspose(dstL0B[r1 * 2048U], srcL1[r1 * 256U], tp);
    }
  }

  __aicore__ inline void LoadB32_F16(const LocalTensor<half> &dstL0B, const LocalTensor<half> &srcL1, uint32_t nCols) {
    LoadData2DParams ld{};
    ld.repeatTimes = static_cast<uint8_t>(nCols / 16U);
    ld.srcStride = 2;
    ld.ifTranspose = true;
    LoadData(dstL0B[0U],          srcL1[0U],   ld);
    LoadData(dstL0B[16U * nCols], srcL1[256U], ld);
  }

  // Load BOTH hi + lo (2 x 32x32 FP16 NZ) -> L0B as [W_hi^T, W_lo^T] in 1 single 4 KiB LoadData2D!
  __aicore__ inline void LoadW32TransL0B_F16_HiLo(const LocalTensor<half> &dstL0B, const LocalTensor<half> &srcL1) {
    LoadData2DParams ld{};
    ld.repeatTimes = 8;
    ld.srcStride = 1;
    ld.ifTranspose = false;
    LoadData(dstL0B, srcL1, ld);
  }

  // Load pair j (32 x 32) from 32 x 512 FP16 NZ l1T -> L0A zZ (2x2 fractals)!
  __aicore__ inline void LoadT2PairL0A(const LocalTensor<half> &dstL0A,
                                       const LocalTensor<half> &l1T, uint32_t j) {
    LoadData2DParams ld{};
    ld.repeatTimes = 2;
    ld.srcStride = 2;
    ld.dstGap = 0;
    const uint32_t sOff = j * 1024U;
    LoadData(dstL0A[0U],   l1T[sOff + 0U],   ld);
    LoadData(dstL0A[512U], l1T[sOff + 256U], ld);
  }

  // Zero-bubble double-buffered 22-bit Split of l0c[0] & l0c[16384] -> l1THi[0/16384], l1TLo[0/16384]!
  __aicore__ inline void SplitDualL0CToL1_32x512(const LocalTensor<half> &l1THi, const LocalTensor<half> &l1TLo,
                                                 const LocalTensor<float> &l0c, const LocalTensor<half> &l0aNegI32,
                                                 const LocalTensor<half> &l0bF16) {
    MmadParams mmSub{};
    mmSub.m = 32; mmSub.n = 512; mmSub.k = 32; mmSub.cmatrixInitVal = false;

    WaitFlag<HardEvent::M_FIX>(1);
    FixL1NzF16(l1THi[16384U], l0c[16384U], 32U, 512U, 0U);
    SetFlag<HardEvent::FIX_MTE1>(1);
    SetFlag<HardEvent::FIX_M>(1);

    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::FIX_MTE1>(0);
    LoadB32_F16(l0bF16[0U], l1THi[0U], 512U);
    SetFlag<HardEvent::MTE1_M>(0);

    WaitFlag<HardEvent::FIX_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    Mmad(l0c[0U], l0aNegI32, l0bF16[0U], mmSub);
    SetFlag<HardEvent::M_FIX>(0);
    SetFlag<HardEvent::M_MTE1>(0);

    WaitFlag<HardEvent::FIX_MTE1>(1);
    LoadB32_F16(l0bF16[16384U], l1THi[16384U], 512U);
    SetFlag<HardEvent::MTE1_M>(1);

    WaitFlag<HardEvent::M_FIX>(0);
    FixL1NzF16(l1TLo[0U], l0c[0U], 32U, 512U, 0U);
    SetFlag<HardEvent::FIX_MTE1>(2);
    SetFlag<HardEvent::FIX_M>(0);

    WaitFlag<HardEvent::FIX_M>(1);
    WaitFlag<HardEvent::MTE1_M>(1);
    Mmad(l0c[16384U], l0aNegI32, l0bF16[16384U], mmSub);
    SetFlag<HardEvent::M_FIX>(1);
    SetFlag<HardEvent::M_MTE1>(1);

    WaitFlag<HardEvent::M_FIX>(1);
    FixL1NzF16(l1TLo[16384U], l0c[16384U], 32U, 512U, 0U);
    SetFlag<HardEvent::FIX_MTE1>(3);
    SetFlag<HardEvent::FIX_M>(1);
  }

  // =========================================================================
  // PASS 1 & PASS 7: Pure-FP32 Row-Outer 64-pt (1-DMA 32 KiB Linear Nd2Nz + CFG_NZ 4 KiB FixGm, unitFlag=3)
  // =========================================================================
  __aicore__ inline void LoadRowOuter64ToL1(const LocalTensor<float> &dstL1, const GlobalTensor<float> &srcGm,
                                            uint64_t rowBaseOff) {
    Nd2NzParams nd{};
    nd.ndNum = 32;
    nd.nValue = 16;
    nd.dValue = 16;
    nd.srcNdMatrixStride = 256;
    nd.srcDValue = 16;
    nd.dstNzC0Stride = 16;
    nd.dstNzNStride = 1;
    nd.dstNzMatrixStride = 256;
    DataCopy(dstL1, srcGm[rowBaseOff], nd);
  }

  __aicore__ inline void IssuePass1Prefetch(const GlobalTensor<float> &tblF32,
                                            const LocalTensor<float> &l1AllF32,
                                            uint32_t B, uint32_t myStart, uint32_t myCount) {
    DataCopy(l1AllF32[OFF_H32_F32], tblF32[OFF_H32_F32], 1536U);
    SetFlag<HardEvent::MTE2_MTE1>(3);
    if (myCount > 0U) {
      const uint32_t gMin = myStart / B;
      const uint32_t gMax = (myStart + myCount - 1U) / B;
      const uint32_t gNum = gMax - gMin + 1U;
      DataCopy(l1AllF32[OFF_M32_F32 + gMin * 1024U], tblF32[OFF_M32_F32 + gMin * 1024U], gNum * 1024U);
    }
    SetFlag<HardEvent::MTE2_MTE1>(4);
  }

  template <bool PREFETCH_P1>
  __aicore__ inline void CubeRowOuter64(const GlobalTensor<float> &srcGm, const GlobalTensor<float> &outGm,
                                        const GlobalTensor<float> &tblF32, const LocalTensor<float> &l1AllF32,
                                        uint32_t B, uint32_t group, uint32_t blocks,
                                        uint32_t myStart, uint32_t myCount,
                                        const LocalTensor<float> &l1Stage, const LocalTensor<float> &l0aH64,
                                        const LocalTensor<float> &l0b, const LocalTensor<float> &l0c) {
    const uint32_t totalTasks = B * (N / ROW_GRP);
    const uint32_t base = totalTasks / blocks;
    const uint32_t rem  = totalTasks % blocks;
    const uint32_t tStart = group * base + ((group < rem) ? group : rem);
    const uint32_t tCount = base + ((group < rem) ? 1U : 0U);
    if (tCount == 0U) {
      if constexpr (PREFETCH_P1) {
        if (myCount > 0U) CrossCoreSetFlag<2, PIPE_MTE2>(5U);
        IssuePass1Prefetch(tblF32, l1AllF32, B, myStart, myCount);
        CrossCoreSetFlag<0, PIPE_FIX>(7U);
      }
      return;
    }

    MmadParams mm{};
    mm.m = 64; mm.n = W_ROW; mm.k = 64; mm.cmatrixInitVal = true; mm.unitFlag = 3;

    constexpr uint32_t TILE_ELEMS = 64U * W_ROW;
    uint64_t curOff = static_cast<uint64_t>(tStart) * ROW_GRP * ROW_F;
    LoadRowOuter64ToL1(l1Stage[0U], srcGm, curOff);
    if constexpr (PREFETCH_P1) {
      if (tCount == 1U && myCount > 0U) CrossCoreSetFlag<2, PIPE_MTE2>(5U);
    }
    SetFlag<HardEvent::MTE2_MTE1>(0);
    if constexpr (PREFETCH_P1) {
      if (tCount == 1U) IssuePass1Prefetch(tblF32, l1AllF32, B, myStart, myCount);
    }

    for (uint32_t i = 0U; i < tCount; ++i) {
      const uint32_t bank = i & 1U;
      const uint32_t nextBank = bank ^ 1U;
      uint64_t nextOff = 0ULL;
      if (i + 1U < tCount) {
        nextOff = static_cast<uint64_t>(tStart + i + 1U) * ROW_GRP * ROW_F;
        if (i >= 1U) WaitFlag<HardEvent::MTE1_MTE2>(nextBank);
        LoadRowOuter64ToL1(l1Stage[nextBank * TILE_ELEMS], srcGm, nextOff);
        if constexpr (PREFETCH_P1) {
          if (i + 2U == tCount && myCount > 0U) CrossCoreSetFlag<2, PIPE_MTE2>(5U);
        }
        SetFlag<HardEvent::MTE2_MTE1>(nextBank);
        if constexpr (PREFETCH_P1) {
          if (i + 2U == tCount) IssuePass1Prefetch(tblF32, l1AllF32, B, myStart, myCount);
        }
      }
      if (i >= 2U) WaitFlag<HardEvent::M_MTE1>(bank);
      WaitFlag<HardEvent::MTE2_MTE1>(bank);
      LoadBRowOuter64_F32(l0b[bank * TILE_ELEMS], l1Stage[bank * TILE_ELEMS]);
      SetFlag<HardEvent::MTE1_MTE2>(bank);
      SetFlag<HardEvent::MTE1_M>(bank);

      if (i >= 2U) WaitFlag<HardEvent::FIX_M>(bank);
      WaitFlag<HardEvent::MTE1_M>(bank);
      Mmad(l0c[bank * TILE_ELEMS], l0aH64, l0b[bank * TILE_ELEMS], mm);
      SetFlag<HardEvent::M_MTE1>(bank);
      RawFixGmRowNz(outGm, curOff, l0c[bank * TILE_ELEMS], 3);
      SetFlag<HardEvent::FIX_M>(bank);
      curOff = nextOff;
    }

    if constexpr (PREFETCH_P1) {
      CrossCoreSetFlag<0, PIPE_FIX>(7U);
    }
    if (tCount >= 1U) {
      const uint32_t b0 = (tCount - 1U) & 1U;
      WaitFlag<HardEvent::MTE1_MTE2>(b0);
      WaitFlag<HardEvent::M_MTE1>(b0);
      WaitFlag<HardEvent::FIX_M>(b0);
    }
    if (tCount >= 2U) {
      const uint32_t b1 = (tCount - 2U) & 1U;
      WaitFlag<HardEvent::MTE1_MTE2>(b1);
      WaitFlag<HardEvent::M_MTE1>(b1);
      WaitFlag<HardEvent::FIX_M>(b1);
    }
  }

  // =========================================================================
  // PASS 2 & PASS 6: Pure-FP32 Col-Outer 32-pt (W_COL=512, 2 KiB bursts, unitFlag=3, early RX32 prefetch!)
  // =========================================================================
  __aicore__ inline uint64_t OuterColTaskOff(uint32_t ti) const {
    const uint32_t bIdx = ti >> 5U;
    const uint32_t rem  = ti & 31U;
    return static_cast<uint64_t>(bIdx) * PLANE_F +
           static_cast<uint64_t>(rem >> 1U) * ROW_F +
           static_cast<uint64_t>(rem & 1U) * 512ULL;
  }

  __aicore__ inline void LoadOuterCol32ToL1(const LocalTensor<float> &dstL1, const GlobalTensor<float> &srcGm,
                                            uint64_t baseOff) {
    Nd2NzParams nd{};
    nd.ndNum = 1;
    nd.nValue = 16;
    nd.dValue = 512;
    nd.srcDValue = static_cast<uint16_t>(OUTER_STRIDE_F);
    nd.dstNzC0Stride = 16;
    nd.dstNzNStride = 1;
    DataCopy(dstL1[0U],    srcGm[baseOff],                            nd);
    DataCopy(dstL1[8192U], srcGm[baseOff + 16ULL * OUTER_STRIDE_F],   nd);
  }

  template <bool PREFETCH_P2>
  __aicore__ inline void CubeColOuter32(const GlobalTensor<float> &outGm,
                                        const GlobalTensor<float> &tblF32, const LocalTensor<float> &l1AllF32,
                                        uint32_t B, uint32_t group, uint32_t blocks, uint32_t myCount,
                                        const LocalTensor<float> &l1Stage, const LocalTensor<float> &l0aH32,
                                        const LocalTensor<float> &l0b, const LocalTensor<float> &l0c) {
    const uint32_t totalTasks = B * 32U;
    const uint32_t base = totalTasks / blocks;
    const uint32_t rem  = totalTasks % blocks;
    const uint32_t tStart = group * base + ((group < rem) ? group : rem);
    const uint32_t tCount = base + ((group < rem) ? 1U : 0U);
    if (tCount == 0U) {
      if constexpr (PREFETCH_P2) {
        if (myCount > 0U) DataCopy(l1AllF32[OFF_RX32], tblF32[OFF_RX32], 32768U);
        SetFlag<HardEvent::MTE2_MTE1>(5);
      }
      CrossCoreSetFlag<0, PIPE_FIX>(7U);
      return;
    }

    MmadParams mm{};
    mm.m = 32; mm.n = 512; mm.k = 32; mm.cmatrixInitVal = true; mm.unitFlag = 3;

    constexpr uint32_t TILE_ELEMS = 32U * 512U;
    uint64_t curOff = OuterColTaskOff(tStart);
    LoadOuterCol32ToL1(l1Stage[0U], outGm, curOff);
    SetFlag<HardEvent::MTE2_MTE1>(0);
    if constexpr (PREFETCH_P2) {
      if (tCount == 1U) {
        if (myCount > 0U) DataCopy(l1AllF32[OFF_RX32], tblF32[OFF_RX32], 32768U);
        SetFlag<HardEvent::MTE2_MTE1>(5);
      }
    }

    for (uint32_t i = 0U; i < tCount; ++i) {
      const uint32_t bank = i & 1U;
      const uint32_t nextBank = bank ^ 1U;
      const uint32_t offBuf = bank * TILE_ELEMS;
      uint64_t nextOff = 0ULL;
      if (i + 1U < tCount) {
        nextOff = OuterColTaskOff(tStart + i + 1U);
        if (i >= 1U) WaitFlag<HardEvent::MTE1_MTE2>(nextBank);
        LoadOuterCol32ToL1(l1Stage[nextBank * TILE_ELEMS], outGm, nextOff);
        SetFlag<HardEvent::MTE2_MTE1>(nextBank);
        if constexpr (PREFETCH_P2) {
          if (i + 2U == tCount) {
            if (myCount > 0U) DataCopy(l1AllF32[OFF_RX32], tblF32[OFF_RX32], 32768U);
            SetFlag<HardEvent::MTE2_MTE1>(5);
          }
        }
      }

      if (i >= 1U) WaitFlag<HardEvent::M_MTE1>(0);
      WaitFlag<HardEvent::MTE2_MTE1>(bank);
      LoadBL0B_F32<32U, 512U>(l0b, l1Stage[offBuf]);
      SetFlag<HardEvent::MTE1_MTE2>(bank);
      SetFlag<HardEvent::MTE1_M>(bank);

      if (i >= 2U) WaitFlag<HardEvent::FIX_M>(bank);
      WaitFlag<HardEvent::MTE1_M>(bank);
      Mmad(l0c[offBuf], l0aH32, l0b, mm);
      SetFlag<HardEvent::M_MTE1>(0);
      RawFixGm(outGm, curOff, l0c[offBuf], 512, 32, OUTER_STRIDE_F, 32, 3);
      SetFlag<HardEvent::FIX_M>(bank);
      curOff = nextOff;
    }

    CrossCoreSetFlag<0, PIPE_FIX>(7U);
    WaitFlag<HardEvent::M_MTE1>(0);
    if (tCount >= 1U) {
      const uint32_t b0 = (tCount - 1U) & 1U;
      WaitFlag<HardEvent::MTE1_MTE2>(b0);
      WaitFlag<HardEvent::FIX_M>(b0);
    }
    if (tCount >= 2U) {
      const uint32_t b1 = (tCount - 2U) & 1U;
      WaitFlag<HardEvent::MTE1_MTE2>(b1);
      WaitFlag<HardEvent::FIX_M>(b1);
    }
  }

  // =========================================================================
  // PASS 3 (INVERSE=false) & PASS 5 (INVERSE=true) FAST PATH:
  //   Compact noinline M=64 Dual-Batch CenterDualHalf (shares RX32 across b0+b1 -> HALF Mmad/MTE1/scalar!)
  // =========================================================================
  template <bool INVERSE>
  __aicore__ __attribute__((noinline)) void CenterDualHalf(GM_ADDR outAddr, uint32_t B,
                                                           uint32_t g, uint32_t b0, uint32_t qh,
                                                           uint32_t &cachedG, uint32_t &stateMask,
                                                           int32_t notifyFlag) {
    GlobalTensor<float> outGm;
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(outAddr), static_cast<uint64_t>(B) * PLANE_F);

    LocalTensor<float> l1M32(TPosition::A1,     OFF_M32_F32 * 4U,    16384U);
    LocalTensor<half>  l1Rx(TPosition::A1,      OFF_RX32 * 4U,       65536U);
    LocalTensor<float> l1In(TPosition::A1,      PAYLOAD_WORDS * 4U,  32768U);
    LocalTensor<half>  l1THi(TPosition::A1,     350208U,             32768U);
    LocalTensor<half>  l1TLo(TPosition::A1,     415744U,             32768U);

    LocalTensor<float> l0aDyn(TPosition::A2,    INVERSE ? 4096U : 0U, 1024U);
    LocalTensor<half>  l0aNegI32(TPosition::A2, 20480U,               1024U);
    LocalTensor<half>  l0aX(TPosition::A2,      24576U,               16384U);
    LocalTensor<float> l0bF32(TPosition::B2,    0U,                   16384U);
    LocalTensor<half>  l0bF16(TPosition::B2,    0U,                   32768U);
    LocalTensor<float> l0c(TPosition::CO1,      0U,                   32768U);

    const uint64_t plane0 = static_cast<uint64_t>(b0) * PLANE_F;
    const uint64_t plane1 = static_cast<uint64_t>(b0 + 1U) * PLANE_F;
    const uint64_t rowOffP = (g == 0U) ? 0ULL : (static_cast<uint64_t>(g * 16U) * ROW_F);
    const uint64_t rowOffM = (g == 0U) ? (256ULL * ROW_F) : (static_cast<uint64_t>((32U - g) * 16U) * ROW_F);
    const uint64_t colOff  = static_cast<uint64_t>(qh) * 512ULL;

    Nd2NzParams nd512{};
    nd512.ndNum = 1; nd512.nValue = 16; nd512.dValue = 512;
    nd512.srcDValue = ROW_F; nd512.dstNzC0Stride = 16; nd512.dstNzNStride = 1;

    DataCopy(l1In[0U],      outGm[plane0 + rowOffP + colOff], nd512);
    DataCopy(l1In[8192U],   outGm[plane0 + rowOffM + colOff], nd512);
    SetFlag<HardEvent::MTE2_MTE1>(0);
    DataCopy(l1In[16384U],  outGm[plane1 + rowOffP + colOff], nd512);
    DataCopy(l1In[24576U],  outGm[plane1 + rowOffM + colOff], nd512);
    SetFlag<HardEvent::MTE2_MTE1>(1);

    if (g != cachedG) {
      if constexpr (!INVERSE) {
        LoadW32_F32(l0aDyn, l1M32[g * 1024U]);
      } else {
        LoadW32Trans_F32(l0aDyn, l1M32[g * 1024U]);
      }
      cachedG = g;
    }

    MmadParams mmCol{};
    mmCol.m = 32; mmCol.n = 512; mmCol.k = 32; mmCol.cmatrixInitVal = true;

    WaitFlag<HardEvent::MTE2_MTE1>(0);
    LoadBL0B_F32<32U, 512U>(l0bF32, l1In[0U]);
    SetFlag<HardEvent::MTE1_MTE2>(0);
    SetFlag<HardEvent::MTE1_M>(0);

    if ((stateMask & 2U) != 0U) {
      WaitFlag<HardEvent::FIX_M>(0);
      stateMask &= ~2U;
    }
    WaitFlag<HardEvent::MTE1_M>(0);
    Mmad(l0c[0U], l0aDyn, l0bF32, mmCol);
    SetFlag<HardEvent::M_FIX>(0);
    SetFlag<HardEvent::M_MTE1>(0);

    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::MTE2_MTE1>(1);
    LoadBL0B_F32<32U, 512U>(l0bF32, l1In[16384U]);
    SetFlag<HardEvent::MTE1_MTE2>(1);
    SetFlag<HardEvent::MTE1_M>(1);

    WaitFlag<HardEvent::M_FIX>(0);
    FixL1NzF16(l1THi[0U], l0c[0U], 32U, 512U, 0U);
    SetFlag<HardEvent::FIX_MTE1>(0);
    SetFlag<HardEvent::FIX_M>(0);

    WaitFlag<HardEvent::MTE1_M>(1);
    Mmad(l0c[16384U], l0aDyn, l0bF32, mmCol);
    SetFlag<HardEvent::M_FIX>(1);
    SetFlag<HardEvent::M_MTE1>(0);

    SplitDualL0CToL1_32x512(l1THi, l1TLo, l0c, l0aNegI32, l0bF16);

    if ((stateMask & 1U) == 0U) {
      WaitFlag<HardEvent::MTE2_MTE1>(5);
      stateMask |= 1U;
    }

    MmadParams mmInit64{}; mmInit64.m = 64; mmInit64.n = 32; mmInit64.k = 32; mmInit64.cmatrixInitVal = true;
    MmadParams mmAcc64{};  mmAcc64.m  = 64; mmAcc64.n  = 32; mmAcc64.k  = 32; mmAcc64.cmatrixInitVal  = false;

    for (uint32_t grp = 0U; grp < 8U; ++grp) {
      const uint32_t bank = grp & 1U;
      LocalTensor<half> aSlot = l0aX[bank * 8192U];
      LocalTensor<half> bSlot = l0bF16[bank * 16384U];

      WaitFlag<HardEvent::M_MTE1>(bank);
      #pragma unroll
      for (uint32_t t = 0U; t < 2U; ++t) {
        const uint32_t j = grp * 2U + t;
        const uint32_t q = qh * 16U + j;
        LoadT2PairL0A(aSlot[t * 4096U + 0U],    l1THi[0U],     j);
        LoadT2PairL0A(aSlot[t * 4096U + 1024U], l1THi[16384U], j);
        if constexpr (!INVERSE) {
          LoadB32_F16(bSlot[t * 2048U],         l1Rx[q * 2048U],         32U);
          LoadB32_F16(bSlot[t * 2048U + 1024U], l1Rx[q * 2048U + 1024U], 32U);
        } else {
          LoadW32TransL0B_F16_HiLo(bSlot[t * 2048U], l1Rx[q * 2048U]);
        }
      }
      if (grp == 0U) WaitFlag<HardEvent::FIX_MTE1>(2);
      #pragma unroll
      for (uint32_t t = 0U; t < 2U; ++t) {
        LoadT2PairL0A(aSlot[t * 4096U + 2048U], l1TLo[0U], grp * 2U + t);
      }
      if (grp == 0U) WaitFlag<HardEvent::FIX_MTE1>(3);
      #pragma unroll
      for (uint32_t t = 0U; t < 2U; ++t) {
        LoadT2PairL0A(aSlot[t * 4096U + 3072U], l1TLo[16384U], grp * 2U + t);
      }
      SetFlag<HardEvent::MTE1_M>(bank);

      if (grp == 0U) {
        WaitFlag<HardEvent::FIX_M>(0);
        WaitFlag<HardEvent::FIX_M>(1);
      }
      WaitFlag<HardEvent::MTE1_M>(bank);
      #pragma unroll
      for (uint32_t t = 0U; t < 2U; ++t) {
        const uint32_t j = grp * 2U + t;
        Mmad(l0c[j * 2048U], aSlot[t * 4096U], bSlot[t * 2048U], mmInit64);
      }
      #pragma unroll
      for (uint32_t t = 0U; t < 2U; ++t) {
        const uint32_t j = grp * 2U + t;
        Mmad(l0c[j * 2048U], aSlot[t * 4096U], bSlot[t * 2048U + 1024U], mmAcc64);
      }
      #pragma unroll
      for (uint32_t t = 0U; t < 2U; ++t) {
        const uint32_t j = grp * 2U + t;
        Mmad(l0c[j * 2048U], aSlot[t * 4096U + 2048U], bSlot[t * 2048U], mmAcc64);
      }
      SetFlag<HardEvent::M_MTE1>(bank);
    }

    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);

    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    RawFixGm(outGm, plane0 + rowOffP + colOff, l0c[0U],   512, 16, ROW_F, 64, 0);
    RawFixGm(outGm, plane0 + rowOffM + colOff, l0c[256U], 512, 16, ROW_F, 64, 0);
    RawFixGm(outGm, plane1 + rowOffP + colOff, l0c[512U], 512, 16, ROW_F, 64, 0);
    RawFixGm(outGm, plane1 + rowOffM + colOff, l0c[768U], 512, 16, ROW_F, 64, 0);
    if (notifyFlag >= 0) {
      CrossCoreSetFlag<2, PIPE_FIX>(static_cast<uint16_t>(notifyFlag));
    }
    SetFlag<HardEvent::FIX_M>(0);
    stateMask |= 2U;

    WaitFlag<HardEvent::MTE1_MTE2>(0);
    WaitFlag<HardEvent::MTE1_MTE2>(1);
  }

  // Fallback for unpaired slab (B==1 or odd-B or g0!=g1)
  template <bool INVERSE>
  __aicore__ __attribute__((noinline)) void CenterSingleSlab(GM_ADDR outAddr, uint32_t B,
                                                             uint32_t g, uint32_t b,
                                                             uint32_t &cachedG, uint32_t &stateMask,
                                                             int32_t notifyFlag) {
    GlobalTensor<float> outGm;
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(outAddr), static_cast<uint64_t>(B) * PLANE_F);

    LocalTensor<float> l1M32(TPosition::A1,     OFF_M32_F32 * 4U,    16384U);
    LocalTensor<half>  l1Rx(TPosition::A1,      OFF_RX32 * 4U,       65536U);
    LocalTensor<float> l1In(TPosition::A1,      PAYLOAD_WORDS * 4U,  32768U);
    LocalTensor<half>  l1THi(TPosition::A1,     350208U,             32768U);
    LocalTensor<half>  l1TLo(TPosition::A1,     415744U,             32768U);

    LocalTensor<float> l0aDyn(TPosition::A2,    INVERSE ? 4096U : 0U, 1024U);
    LocalTensor<half>  l0aNegI32(TPosition::A2, 20480U,               1024U);
    LocalTensor<half>  l0aX(TPosition::A2,      24576U,               16384U);
    LocalTensor<float> l0bF32(TPosition::B2,    0U,                   16384U);
    LocalTensor<half>  l0bF16(TPosition::B2,    0U,                   32768U);
    LocalTensor<float> l0c(TPosition::CO1,      0U,                   32768U);

    const uint64_t planeBase = static_cast<uint64_t>(b) * PLANE_F;
    const uint64_t rowOffP = (g == 0U) ? 0ULL : (static_cast<uint64_t>(g * 16U) * ROW_F);
    const uint64_t rowOffM = (g == 0U) ? (256ULL * ROW_F) : (static_cast<uint64_t>((32U - g) * 16U) * ROW_F);

    Nd2NzParams nd512{};
    nd512.ndNum = 1; nd512.nValue = 16; nd512.dValue = 512;
    nd512.srcDValue = ROW_F; nd512.dstNzC0Stride = 16; nd512.dstNzNStride = 1;

    DataCopy(l1In[0U],      outGm[planeBase + rowOffP + 0ULL],   nd512);
    DataCopy(l1In[8192U],   outGm[planeBase + rowOffM + 0ULL],   nd512);
    SetFlag<HardEvent::MTE2_MTE1>(0);
    DataCopy(l1In[16384U],  outGm[planeBase + rowOffP + 512ULL], nd512);
    DataCopy(l1In[24576U],  outGm[planeBase + rowOffM + 512ULL], nd512);
    SetFlag<HardEvent::MTE2_MTE1>(1);

    if (g != cachedG) {
      if constexpr (!INVERSE) {
        LoadW32_F32(l0aDyn, l1M32[g * 1024U]);
      } else {
        LoadW32Trans_F32(l0aDyn, l1M32[g * 1024U]);
      }
      cachedG = g;
    }

    MmadParams mmCol{}; mmCol.m = 32; mmCol.n = 512; mmCol.k = 32; mmCol.cmatrixInitVal = true;

    WaitFlag<HardEvent::MTE2_MTE1>(0);
    LoadBL0B_F32<32U, 512U>(l0bF32, l1In[0U]);
    SetFlag<HardEvent::MTE1_MTE2>(0);
    SetFlag<HardEvent::MTE1_M>(0);

    if ((stateMask & 2U) != 0U) {
      WaitFlag<HardEvent::FIX_M>(0);
      stateMask &= ~2U;
    }
    WaitFlag<HardEvent::MTE1_M>(0);
    Mmad(l0c[0U], l0aDyn, l0bF32, mmCol);
    SetFlag<HardEvent::M_FIX>(0);
    SetFlag<HardEvent::M_MTE1>(0);

    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::MTE2_MTE1>(1);
    LoadBL0B_F32<32U, 512U>(l0bF32, l1In[16384U]);
    SetFlag<HardEvent::MTE1_MTE2>(1);
    SetFlag<HardEvent::MTE1_M>(1);

    WaitFlag<HardEvent::M_FIX>(0);
    FixL1NzF16(l1THi[0U], l0c[0U], 32U, 512U, 0U);
    SetFlag<HardEvent::FIX_MTE1>(0);
    SetFlag<HardEvent::FIX_M>(0);

    WaitFlag<HardEvent::MTE1_M>(1);
    Mmad(l0c[16384U], l0aDyn, l0bF32, mmCol);
    SetFlag<HardEvent::M_FIX>(1);
    SetFlag<HardEvent::M_MTE1>(0);

    SplitDualL0CToL1_32x512(l1THi, l1TLo, l0c, l0aNegI32, l0bF16);

    if ((stateMask & 1U) == 0U) {
      WaitFlag<HardEvent::MTE2_MTE1>(5);
      stateMask |= 1U;
    }

    MmadParams mmInit{}; mmInit.m = 32; mmInit.n = 32; mmInit.k = 32; mmInit.cmatrixInitVal = true;
    MmadParams mmAcc{};  mmAcc.m  = 32; mmAcc.n  = 32; mmAcc.k  = 32; mmAcc.cmatrixInitVal  = false;

    for (uint32_t grp = 0U; grp < 8U; ++grp) {
      const uint32_t qh    = grp >> 2U;
      const uint32_t bank  = grp & 1U;
      const uint32_t jBase = (grp & 3U) * 4U;
      const uint32_t l1Off = qh * 16384U;
      const uint32_t cBase = qh * 16384U;
      LocalTensor<half> aSlot = l0aX[bank * 8192U];
      LocalTensor<half> bSlot = l0bF16[bank * 16384U];

      WaitFlag<HardEvent::M_MTE1>(bank);
      for (uint32_t t = 0U; t < 4U; ++t) {
        const uint32_t j = jBase + t;
        const uint32_t q = qh * 16U + j;
        LoadT2PairL0A(aSlot[t * 2048U], l1THi[l1Off], j);
        if constexpr (!INVERSE) {
          LoadB32_F16(bSlot[t * 2048U],         l1Rx[q * 2048U],         32U);
          LoadB32_F16(bSlot[t * 2048U + 1024U], l1Rx[q * 2048U + 1024U], 32U);
        } else {
          LoadW32TransL0B_F16_HiLo(bSlot[t * 2048U], l1Rx[q * 2048U]);
        }
      }
      if (grp == 0U) WaitFlag<HardEvent::FIX_MTE1>(2);
      if (grp == 4U) WaitFlag<HardEvent::FIX_MTE1>(3);
      for (uint32_t t = 0U; t < 4U; ++t) {
        LoadT2PairL0A(aSlot[t * 2048U + 1024U], l1TLo[l1Off], jBase + t);
      }
      SetFlag<HardEvent::MTE1_M>(bank);

      if (grp == 0U) WaitFlag<HardEvent::FIX_M>(0);
      if (grp == 4U) WaitFlag<HardEvent::FIX_M>(1);
      WaitFlag<HardEvent::MTE1_M>(bank);
      for (uint32_t t = 0U; t < 4U; ++t) Mmad(l0c[cBase + (jBase + t) * 1024U], aSlot[t * 2048U], bSlot[t * 2048U], mmInit);
      for (uint32_t t = 0U; t < 4U; ++t) Mmad(l0c[cBase + (jBase + t) * 1024U], aSlot[t * 2048U], bSlot[t * 2048U + 1024U], mmAcc);
      for (uint32_t t = 0U; t < 4U; ++t) Mmad(l0c[cBase + (jBase + t) * 1024U], aSlot[t * 2048U + 1024U], bSlot[t * 2048U], mmAcc);
      SetFlag<HardEvent::M_MTE1>(bank);

      if (grp == 3U) {
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        RawFixGm(outGm, planeBase + rowOffP + 0ULL, l0c[0U],   512, 16, ROW_F, 32, 0);
        RawFixGm(outGm, planeBase + rowOffM + 0ULL, l0c[256U], 512, 16, ROW_F, 32, 0);
      } else if (grp == 7U) {
        SetFlag<HardEvent::M_FIX>(1);
        WaitFlag<HardEvent::M_FIX>(1);
        RawFixGm(outGm, planeBase + rowOffP + 512ULL, l0c[16384U],        512, 16, ROW_F, 32, 0);
        RawFixGm(outGm, planeBase + rowOffM + 512ULL, l0c[16384U + 256U], 512, 16, ROW_F, 32, 0);
        if (notifyFlag >= 0) {
          CrossCoreSetFlag<2, PIPE_FIX>(static_cast<uint16_t>(notifyFlag));
        }
        SetFlag<HardEvent::FIX_M>(0);
        stateMask |= 2U;
      }
    }

    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
    WaitFlag<HardEvent::MTE1_MTE2>(0);
    WaitFlag<HardEvent::MTE1_MTE2>(1);
  }

  __aicore__ __attribute__((noinline)) void RunCube(GM_ADDR fieldAddr, GM_ADDR outAddr, GM_ADDR tilingAddr,
                                                    uint32_t group, uint32_t B, uint32_t blocks) {
    SetHF32Mode(false);
    SetLoadDataBoundary(0U);
    SetLoadDataPaddingValue(0.0f);
    set_nd_para(1ULL);

    GlobalTensor<float> fieldBpGm, outGm, tblF32;
    fieldBpGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fieldAddr + BPGM_OFFSET),
                              static_cast<uint64_t>(B) * PLANE_F);
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(outAddr), static_cast<uint64_t>(B) * PLANE_F);
    tblF32.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(tilingAddr) + 8U, PAYLOAD_WORDS);

    LocalTensor<float> l1AllF32(TPosition::A1,  0U,                  PAYLOAD_WORDS);
    LocalTensor<half>  l1NegI32(TPosition::A1,  OFF_NEG_I32 * 4U,    1024U);
    LocalTensor<float> l1M32(TPosition::A1,     OFF_M32_F32 * 4U,    16384U);
    LocalTensor<float> l1In(TPosition::A1,      PAYLOAD_WORDS * 4U,  32768U);

    LocalTensor<float> l0aH64(TPosition::A2,    0U,      4096U);
    LocalTensor<float> l0aDynFwd(TPosition::A2, 0U,      1024U);
    LocalTensor<float> l0aDynInv(TPosition::A2, 4096U,   1024U);
    LocalTensor<float> l0aH32(TPosition::A2,    16384U,  1024U);
    LocalTensor<half>  l0aNegI32(TPosition::A2, 20480U,  1024U);

    LocalTensor<float> l0bF32(TPosition::B2,  0U, 16384U);
    LocalTensor<float> l0c(TPosition::CO1,    0U, 32768U);

    uint32_t myStart = 0U, myCount = 0U;
    GetSlabRange(group, blocks, B, myStart, myCount);

    // Load ONLY 16 KiB H64 so Pass 1 launches immediately!
    DataCopy(l1AllF32[OFF_H64_F32], tblF32[OFF_H64_F32], 4096U);
    SetFlag<HardEvent::MTE2_MTE1>(2);
    WaitFlag<HardEvent::MTE2_MTE1>(2);
    {
      LoadData2DParams ld64{}; ld64.repeatTimes = 32; ld64.srcStride = 1;
      LoadData(l0aH64, l1AllF32[OFF_H64_F32], ld64);
    }
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);

    // ---- PASS 1: Pure-FP32 Row-Outer 64-pt (1-DMA 32 KiB linear Nd2Nz + CFG_NZ 4 KiB bursts!) ----
    CubeRowOuter64<true>(fieldBpGm, outGm, tblF32, l1AllF32, B, group, blocks, myStart, myCount,
                         l1In, l0aH64, l0bF32, l0c);
    WaitFlag<HardEvent::MTE2_MTE1>(3);
    LoadW32_F32(l0aH32, l1AllF32[OFF_H32_F32]);
    LoadW32_F16_ZZ(l0aNegI32, l1NegI32);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    CrossCoreWaitFlag<0>(7U);

    // ---- PASS 2: Pure-FP32 Col-Outer 32-pt (W_COL=512, early RX32 prefetch, fires Barrier #2) ----
    CubeColOuter32<true>(outGm, tblF32, l1AllF32, B, group, blocks, myCount, l1In, l0aH32, l0bF32, l0c);
    WaitFlag<HardEvent::MTE2_MTE1>(4);
    uint32_t cachedFwdG = 0xFFFFFFFFU;
    uint32_t cachedInvG = 0xFFFFFFFFU;
    if (myCount > 0U) {
      const uint32_t g0 = myStart / B;
      LoadW32_F32(l0aDynFwd, l1M32[g0 * 1024U]);
      LoadW32Trans_F32(l0aDynInv, l1M32[g0 * 1024U]);
      cachedFwdG = g0;
      cachedInvG = g0;
      SetFlag<HardEvent::MTE1_M>(0);
      WaitFlag<HardEvent::MTE1_M>(0);
    }
    CrossCoreWaitFlag<0>(7U);

    // ---- CENTER PIPELINE: PASS 3 || PASS 4 (AIV) || PASS 5 (M=64 Dual-Batch RX32 sharing!) ----
    uint32_t stateMask = 0U; // bit0=rxWaited, bit1=l0cOutBusy

    for (uint32_t idx = 0U; idx < myCount; ) {
      const uint32_t ti0 = myStart + idx;
      const uint32_t g0  = ti0 / B;
      const uint32_t b0  = ti0 - g0 * B;
      const bool canPair = (idx + 1U < myCount) && (((ti0 + 1U) / B) == g0);
      if (canPair) {
        CenterDualHalf<false>(outAddr, B, g0, b0, 0U, cachedFwdG, stateMask, 0);
        CenterDualHalf<false>(outAddr, B, g0, b0, 1U, cachedFwdG, stateMask, 1);
        CrossCoreWaitFlag<2>(2U);
        CenterDualHalf<true>(outAddr, B, g0, b0, 0U, cachedInvG, stateMask, -1);
        CrossCoreWaitFlag<2>(3U);
        CenterDualHalf<true>(outAddr, B, g0, b0, 1U, cachedInvG, stateMask, -1);
        idx += 2U;
      } else {
        CenterSingleSlab<false>(outAddr, B, g0, b0, cachedFwdG, stateMask, 0);
        CrossCoreWaitFlag<2>(2U);
        CenterSingleSlab<true>(outAddr, B, g0, b0, cachedInvG, stateMask, -1);
        idx += 1U;
      }
    }
    if ((stateMask & 2U) != 0U) WaitFlag<HardEvent::FIX_M>(0);
    if ((stateMask & 1U) == 0U) WaitFlag<HardEvent::MTE2_MTE1>(5);

    // ---- AicBarrier #3 (l0aH32 stays permanently resident in L0A!) ----
    CrossCoreSetFlag<0, PIPE_FIX>(7U);
    CrossCoreWaitFlag<0>(7U);

    // ---- PASS 6: Pure-FP32 Col-Outer 32-pt Inv (fires Barrier #4) ----
    CubeColOuter32<false>(outGm, tblF32, l1AllF32, B, group, blocks, myCount, l1In, l0aH32, l0bF32, l0c);
    LoadA64Trans_F32(l0aH64, l1AllF32[OFF_H64_F32]);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    CrossCoreWaitFlag<0>(7U);

    // ---- PASS 7: Pure-FP32 Row-Outer 64-pt Inv (1-DMA 32 KiB linear Nd2Nz + CFG_NZ 4 KiB bursts!) ----
    CubeRowOuter64<false>(outGm, outGm, tblF32, l1AllF32, B, group, blocks, myStart, myCount,
                          l1In, l0aH64, l0bF32, l0c);
    PipeBarrier<PIPE_ALL>();
  }

  // =========================================================================
  // AIV Side: Compact (<10 KB single-page!) Dual-H 1-Shot 8-Row ProcessVecHalf8
  // =========================================================================
  __aicore__ inline void VMask64() {
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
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

  static constexpr uint32_t PairSlot(uint32_t q) {
    return (q == 0U) ? 0U : ((q == 32U) ? 1U : ((q < 32U) ? (2U * q) : (2U * (64U - q) + 1U)));
  }

  // Compact noinline batched [4, 8(k), 64(q)] -> TWO half-width [4, 32(pairPerm), 8(k)] buffers!
  __aicore__ __attribute__((noinline)) void Transpose4x8x64SplitQ(const LocalTensor<float> &ub,
                                                                  uint32_t dstQ0Off, uint32_t dstQ1Off,
                                                                  uint32_t srcOff) {
    uint64_t srcL[16], dstL[16];
    const uint64_t base = static_cast<uint64_t>(ub.GetPhyAddr());
    const uint64_t sB  = base + static_cast<uint64_t>(srcOff) * 4ULL;
    const uint64_t d0B = base + static_cast<uint64_t>(dstQ0Off) * 4ULL;
    const uint64_t d1B = base + static_cast<uint64_t>(dstQ1Off) * 4ULL;
    const TransDataTo5HDParams tp{false, false, 4, 32, 64};
    #pragma unroll
    for (uint32_t blk = 0U; blk < 4U; ++blk) {
      const uint32_t qBase = blk * 16U;
      #pragma unroll
      for (uint32_t r = 0U; r < 8U; ++r) {
        srcL[r]      = sB + static_cast<uint64_t>(r) * 256ULL + static_cast<uint64_t>(blk) * 64ULL;
        srcL[8U + r] = sB + static_cast<uint64_t>(r) * 256ULL + static_cast<uint64_t>(blk) * 64ULL + 32ULL;
      }
      #pragma unroll
      for (uint32_t c = 0U; c < 8U; ++c) {
        const uint32_t s0 = PairSlot(qBase + c);
        const uint32_t s1 = PairSlot(qBase + 8U + c);
        dstL[2U * c]      = (s0 < 32U) ? (d0B + static_cast<uint64_t>(s0) * 32ULL)
                                       : (d1B + static_cast<uint64_t>(s0 - 32U) * 32ULL);
        dstL[2U * c + 1U] = (s1 < 32U) ? (d0B + static_cast<uint64_t>(s1) * 32ULL)
                                       : (d1B + static_cast<uint64_t>(s1 - 32U) * 32ULL);
      }
      TransDataTo5HD<float>(dstL, srcL, tp);
    }
  }

  // Compact 1-param noinline in-place Deinterleave: bufA(4096P|4096M) -> bufB(tmp) -> bufA(2048 rP|iP|rM|iM)!
  __aicore__ __attribute__((noinline)) void Deinterleave4InPlace(const LocalTensor<float> &ub) {
    uint64_t srcL[16], dstL[16];
    const TransDataTo5HDParams tp1{false, false, 32, 16, 16};
    const TransDataTo5HDParams tp2{false, false, 32, 8, 16};
    const uint64_t bufAB = static_cast<uint64_t>(ub.GetPhyAddr()) + 32768ULL * 4ULL;
    const uint64_t bufBB = bufAB + 8192ULL * 4ULL;
    const uint64_t rawPB = bufAB;
    const uint64_t rawMB = bufAB + 4096ULL * 4ULL;
    const uint64_t tmpPB = bufBB;
    const uint64_t tmpMB = bufBB + 4096ULL * 4ULL;

    #pragma unroll
    for (uint32_t j = 0U; j < 8U; ++j) {
      srcL[j]      = rawPB + static_cast<uint64_t>(2U * j) * 32ULL;
      srcL[8U + j] = rawPB + static_cast<uint64_t>(2U * j + 1U) * 32ULL;
      dstL[j]      = tmpPB + static_cast<uint64_t>(j) * 32ULL;
      dstL[8U + j] = tmpPB + static_cast<uint64_t>(8U + j) * 32ULL;
    }
    TransDataTo5HD<float>(dstL, srcL, tp1);
    #pragma unroll
    for (uint32_t j = 0U; j < 8U; ++j) {
      srcL[j]      = rawMB + static_cast<uint64_t>(2U * j) * 32ULL;
      srcL[8U + j] = rawMB + static_cast<uint64_t>(2U * j + 1U) * 32ULL;
      dstL[j]      = tmpMB + static_cast<uint64_t>(j) * 32ULL;
      dstL[8U + j] = tmpMB + static_cast<uint64_t>(8U + j) * 32ULL;
    }
    TransDataTo5HD<float>(dstL, srcL, tp1);
    PipeBarrier<PIPE_V>();

    const uint64_t rPB = bufAB;
    const uint64_t iPB = bufAB + 2048ULL * 4ULL;
    const uint64_t rMB = bufAB + 4096ULL * 4ULL;
    const uint64_t iMB = bufAB + 6144ULL * 4ULL;
    #pragma unroll
    for (uint32_t m = 0U; m < 4U; ++m) {
      srcL[m]       = tmpPB + static_cast<uint64_t>(4U * m) * 32ULL;
      srcL[4U + m]  = tmpPB + static_cast<uint64_t>(4U * m + 1U) * 32ULL;
      srcL[8U + m]  = tmpPB + static_cast<uint64_t>(4U * m + 2U) * 32ULL;
      srcL[12U + m] = tmpPB + static_cast<uint64_t>(4U * m + 3U) * 32ULL;
    }
    #pragma unroll
    for (uint32_t j = 0U; j < 8U; ++j) {
      dstL[2U * j]      = rPB + static_cast<uint64_t>(j) * 32ULL;
      dstL[2U * j + 1U] = iPB + static_cast<uint64_t>(j) * 32ULL;
    }
    TransDataTo5HD<float>(dstL, srcL, tp2);
    #pragma unroll
    for (uint32_t m = 0U; m < 4U; ++m) {
      srcL[m]       = tmpMB + static_cast<uint64_t>(4U * m) * 32ULL;
      srcL[4U + m]  = tmpMB + static_cast<uint64_t>(4U * m + 1U) * 32ULL;
      srcL[8U + m]  = tmpMB + static_cast<uint64_t>(4U * m + 2U) * 32ULL;
      srcL[12U + m] = tmpMB + static_cast<uint64_t>(4U * m + 3U) * 32ULL;
    }
    #pragma unroll
    for (uint32_t j = 0U; j < 8U; ++j) {
      dstL[2U * j]      = rMB + static_cast<uint64_t>(j) * 32ULL;
      dstL[2U * j + 1U] = iMB + static_cast<uint64_t>(j) * 32ULL;
    }
    TransDataTo5HD<float>(dstL, srcL, tp2);
    PipeBarrier<PIPE_V>();
  }

  // Compact 1-param noinline in-place Interleave: bufB(2048 oRP|oIP|oRM|oIM) -> bufA(tmp) -> bufB(4096P|4096M)!
  __aicore__ __attribute__((noinline)) void Interleave4InPlace(const LocalTensor<float> &ub) {
    uint64_t srcL[16], dstL[16];
    const TransDataTo5HDParams tp1{false, false, 32, 16, 8};
    const TransDataTo5HDParams tp2{false, false, 32, 16, 16};
    const uint64_t bufAB = static_cast<uint64_t>(ub.GetPhyAddr()) + 32768ULL * 4ULL;
    const uint64_t bufBB = bufAB + 8192ULL * 4ULL;
    const uint64_t rPB   = bufBB;
    const uint64_t iPB   = bufBB + 2048ULL * 4ULL;
    const uint64_t rMB   = bufBB + 4096ULL * 4ULL;
    const uint64_t iMB   = bufBB + 6144ULL * 4ULL;
    const uint64_t tmpPB = bufAB;
    const uint64_t tmpMB = bufAB + 4096ULL * 4ULL;
    const uint64_t rawPB = bufBB;
    const uint64_t rawMB = bufBB + 4096ULL * 4ULL;

    #pragma unroll
    for (uint32_t j = 0U; j < 8U; ++j) {
      srcL[j]      = rPB + static_cast<uint64_t>(j) * 32ULL;
      srcL[8U + j] = iPB + static_cast<uint64_t>(j) * 32ULL;
      dstL[j]      = tmpPB + static_cast<uint64_t>(j) * 32ULL;
      dstL[8U + j] = tmpPB + static_cast<uint64_t>(8U + j) * 32ULL;
    }
    TransDataTo5HD<float>(dstL, srcL, tp1);
    #pragma unroll
    for (uint32_t j = 0U; j < 8U; ++j) {
      srcL[j]      = rMB + static_cast<uint64_t>(j) * 32ULL;
      srcL[8U + j] = iMB + static_cast<uint64_t>(j) * 32ULL;
      dstL[j]      = tmpMB + static_cast<uint64_t>(j) * 32ULL;
      dstL[8U + j] = tmpMB + static_cast<uint64_t>(8U + j) * 32ULL;
    }
    TransDataTo5HD<float>(dstL, srcL, tp1);
    PipeBarrier<PIPE_V>();

    #pragma unroll
    for (uint32_t i = 0U; i < 16U; ++i) {
      srcL[i] = tmpPB + static_cast<uint64_t>(i) * 32ULL;
      dstL[i] = rawPB + static_cast<uint64_t>(i) * 32ULL;
    }
    TransDataTo5HD<float>(dstL, srcL, tp2);
    #pragma unroll
    for (uint32_t i = 0U; i < 16U; ++i) {
      srcL[i] = tmpMB + static_cast<uint64_t>(i) * 32ULL;
      dstL[i] = rawMB + static_cast<uint64_t>(i) * 32ULL;
    }
    TransDataTo5HD<float>(dstL, srcL, tp2);
  }

  // Compact v7-style pre-reversed LoadH8SplitQ: ZERO Transpose<1>, fills contiguous 4096f qh=0 & qh=1!
  __aicore__ __attribute__((noinline)) void LoadH8SplitQ(const GlobalTensor<float> &hGm, uint64_t hbOff,
                                                         uint32_t g, uint32_t sub,
                                                         const LocalTensor<float> &ub, uint32_t hOff) {
    LocalTensor<float> rawP = ub[32768U];
    LocalTensor<float> rawM = ub[36864U];
    const DataCopyParams cpH4{4, 128, 3968, 0};

    for (uint32_t ch = 0U; ch < 2U; ++ch) {
      if (g == 0U && sub == 0U && ch == 0U) {
        DataCopy(rawP,        hGm[hbOff],                  cpH4);
        DataCopy(rawM[0U],    hGm[hbOff + 256ULL * ROW_F], ROW_F);
        DataCopy(rawM[1024U], hGm[hbOff + 480ULL * ROW_F], ROW_F);
        DataCopy(rawM[2048U], hGm[hbOff + 448ULL * ROW_F], ROW_F);
        DataCopy(rawM[3072U], hGm[hbOff + 416ULL * ROW_F], ROW_F);
      } else if (g == 0U && sub == 0U) {
        DataCopy(rawP,        hGm[hbOff + 128ULL * ROW_F], cpH4);
        DataCopy(rawM[0U],    hGm[hbOff + 384ULL * ROW_F], ROW_F);
        DataCopy(rawM[1024U], hGm[hbOff + 352ULL * ROW_F], ROW_F);
        DataCopy(rawM[2048U], hGm[hbOff + 320ULL * ROW_F], ROW_F);
        DataCopy(rawM[3072U], hGm[hbOff + 288ULL * ROW_F], ROW_F);
      } else if (g == 0U && sub == 1U) {
        const uint32_t k0 = ch * 4U;
        DataCopy(rawP, hGm[hbOff + static_cast<uint64_t>(32U * k0 + 16U) * ROW_F], cpH4);
        const uint32_t mBase = 32U * (12U - k0) + 16U;
        for (uint32_t r = 0U; r < 4U; ++r) {
          DataCopy(rawM[r * 1024U], hGm[hbOff + static_cast<uint64_t>(mBase + (3U - r) * 32U) * ROW_F], ROW_F);
        }
      } else {
        const uint32_t k0 = sub * 8U + ch * 4U;
        DataCopy(rawP, hGm[hbOff + static_cast<uint64_t>(32U * k0 + g) * ROW_F], cpH4);
        const uint32_t mBase = 32U * (12U - k0) + (32U - g);
        for (uint32_t r = 0U; r < 4U; ++r) {
          DataCopy(rawM[r * 1024U], hGm[hbOff + static_cast<uint64_t>(mBase + (3U - r) * 32U) * ROW_F], ROW_F);
        }
      }
      SetFlag<HardEvent::MTE2_V>(0);
      WaitFlag<HardEvent::MTE2_V>(0);

      Deinterleave4InPlace(ub);

      const uint32_t reBase = hOff + ch * 1024U;
      const uint32_t imBase = hOff + 8192U + ch * 1024U;
      Transpose4x8x64SplitQ(ub, reBase,         reBase + 4096U, 32768U);
      Transpose4x8x64SplitQ(ub, imBase,         imBase + 4096U, 34816U);
      Transpose4x8x64SplitQ(ub, reBase + 2048U, reBase + 6144U, 36864U);
      Transpose4x8x64SplitQ(ub, imBase + 2048U, imBase + 6144U, 38912U);
      PipeBarrier<PIPE_V>();
      SetFlag<HardEvent::V_MTE2>(0);
      WaitFlag<HardEvent::V_MTE2>(0);
    }
  }

  // 1-Shot 8-Row Half-Width (4096f P + 4096f M) ColHartley + 4096f MulH + InvColHartley! (ZERO ch loop!)
  __aicore__ __attribute__((noinline)) void ProcessVecHalf8(const GlobalTensor<float> &outGm,
                                                            uint32_t g, uint32_t b, uint32_t sub, uint32_t qh,
                                                            const LocalTensor<float> &ub, uint32_t hOff) {
    LocalTensor<float> bufA = ub[32768U];
    LocalTensor<float> bufB = ub[40960U];
    const uint64_t bOff   = static_cast<uint64_t>(b) * PLANE_F;
    const uint64_t colOff = static_cast<uint64_t>(qh) * 512ULL;
    const DataCopyParams cp8In{8, 64, 64, 0};
    const DataCopyParams cp7In{7, 64, 64, 0};
    const DataCopyParams cp8Out{8, 64, 0, 64};
    const DataCopyParams cp7Out{7, 64, 0, 64};

    const bool isSpec00 = (g == 0U && sub == 0U);
    uint64_t offP = 0ULL, offM = 0ULL;
    if (isSpec00) {
      DataCopy(bufA[0U],    outGm[bOff + colOff],                 cp8In);
      DataCopy(bufA[4096U], outGm[bOff + 8ULL * ROW_F + colOff],  512U);
      DataCopy(bufA[4608U], outGm[bOff + 9ULL * ROW_F + colOff],  cp7In);
    } else if (g == 0U && sub == 1U) {
      offP = bOff + 256ULL * ROW_F + colOff;
      offM = bOff + 264ULL * ROW_F + colOff;
      DataCopy(bufA[0U],    outGm[offP], cp8In);
      DataCopy(bufA[4096U], outGm[offM], cp8In);
    } else {
      const uint32_t k0 = sub * 8U;
      const uint32_t gp = 32U - g;
      offP = bOff + static_cast<uint64_t>(g * 16U + k0) * ROW_F + colOff;
      offM = bOff + static_cast<uint64_t>(gp * 16U + (8U - k0)) * ROW_F + colOff;
      DataCopy(bufA[0U],    outGm[offP], cp8In);
      DataCopy(bufA[4096U], outGm[offM], cp8In);
    }
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);

    Deinterleave4InPlace(ub);

    LocalTensor<float> hrP = bufA[0U];
    LocalTensor<float> hiP = bufA[2048U];
    LocalTensor<float> hrM = bufA[4096U];
    LocalTensor<float> hiM = bufA[6144U];
    LocalTensor<float> pp  = bufB[0U];
    LocalTensor<float> pm  = bufB[2048U];
    LocalTensor<float> qp  = bufB[4096U];
    LocalTensor<float> qm  = bufB[6144U];
    LocalTensor<float> aRe = bufA[0U];
    LocalTensor<float> aIm = bufA[4096U];

    if (isSpec00) {
      VAdd(pp[0U],   hrP[0U],   hrP[0U],   256U);
      VAdd(pm[0U],   hiP[0U],   hiP[0U],   256U);
      VAdd(qp[0U],   hrM[0U],   hrM[0U],   256U);
      VAdd(qm[0U],   hiM[0U],   hiM[0U],   256U);
      VAdd(pp[256U], hrP[256U], hiP[256U], 1792U);
      VSub(pm[256U], hrP[256U], hiP[256U], 1792U);
      for (uint32_t r = 1U; r < 8U; ++r) {
        const uint32_t rm = (8U - r) * 256U;
        VAdd(qp[r * 256U], hrM[rm], hiM[rm], 256U);
        VSub(qm[r * 256U], hrM[rm], hiM[rm], 256U);
      }
      PipeBarrier<PIPE_V>();
      DataCopy(aRe[0U],    pp[0U], 256U);
      DataCopy(aIm[0U],    pm[0U], 256U);
      DataCopy(aRe[2048U], qp[0U], 256U);
      DataCopy(aIm[2048U], qm[0U], 256U);
      VAdd(aRe[256U],  pp[256U], qm[256U], 1792U); VSub(aIm[256U],  qp[256U], pm[256U], 1792U);
      VAdd(aRe[2304U], pm[256U], qp[256U], 1792U); VSub(aIm[2304U], pp[256U], qm[256U], 1792U);
    } else {
      VAdd(pp, hrP, hiP, 2048U);
      VSub(pm, hrP, hiP, 2048U);
      for (uint32_t r = 0U; r < 8U; ++r) {
        const uint32_t rm = (7U - r) * 256U;
        VAdd(qp[r * 256U], hrM[rm], hiM[rm], 256U);
        VSub(qm[r * 256U], hrM[rm], hiM[rm], 256U);
      }
      PipeBarrier<PIPE_V>();
      VAdd(aRe[0U],    pp, qm, 2048U); VSub(aIm[0U],    qp, pm, 2048U);
      VAdd(aRe[2048U], pm, qp, 2048U); VSub(aIm[2048U], pp, qm, 2048U);
    }
    PipeBarrier<PIPE_V>();

    LocalTensor<float> hRe = ub[hOff + qh * 4096U];
    LocalTensor<float> hIm = ub[hOff + 8192U + qh * 4096U];
    LocalTensor<float> bRe = bufB[0U];
    LocalTensor<float> bIm = bufB[4096U];
    VMul(bRe, aRe, hRe, 4096U);
    VMul(bIm, aRe, hIm, 4096U);
    PipeBarrier<PIPE_V>();
    VMul(aRe, aIm, hIm, 4096U);
    PipeBarrier<PIPE_V>();
    VSub(bRe, bRe, aRe, 4096U);
    PipeBarrier<PIPE_V>();
    VMul(aRe, aIm, hRe, 4096U);
    PipeBarrier<PIPE_V>();
    VAdd(bIm, bIm, aRe, 4096U);
    PipeBarrier<PIPE_V>();

    LocalTensor<float> ipp = bufA[0U];
    LocalTensor<float> ipm = bufA[2048U];
    LocalTensor<float> iqp = bufA[4096U];
    LocalTensor<float> iqm = bufA[6144U];
    LocalTensor<float> oRP = bufB[0U];
    LocalTensor<float> oIP = bufB[2048U];
    LocalTensor<float> oRM = bufB[4096U];
    LocalTensor<float> oIM = bufB[6144U];

    if (isSpec00) {
      VAdd(ipp[0U],   bRe[0U],    bRe[0U],    256U);
      VAdd(ipm[0U],   bIm[0U],    bIm[0U],    256U);
      VAdd(iqp[0U],   bRe[2048U], bRe[2048U], 256U);
      VAdd(iqm[0U],   bIm[2048U], bIm[2048U], 256U);
      VAdd(ipp[256U], bRe[256U],  bIm[256U],  1792U); VSub(ipm[256U], bRe[256U],  bIm[256U],  1792U);
      VAdd(iqp[256U], bRe[2304U], bIm[2304U], 1792U); VSub(iqm[256U], bRe[2304U], bIm[2304U], 1792U);
      PipeBarrier<PIPE_V>();
      DataCopy(oRP[0U], ipp[0U], 256U);
      DataCopy(oIP[0U], ipm[0U], 256U);
      DataCopy(oRM[0U], iqp[0U], 256U);
      DataCopy(oIM[0U], iqm[0U], 256U);
      VAdd(oRP[256U], ipm[256U], iqp[256U], 1792U);
      VSub(oIP[256U], ipp[256U], iqm[256U], 1792U);
      for (uint32_t r = 1U; r < 8U; ++r) {
        const uint32_t rm = (8U - r) * 256U;
        VAdd(oRM[rm], iqm[r * 256U], ipp[r * 256U], 256U);
        VSub(oIM[rm], iqp[r * 256U], ipm[r * 256U], 256U);
      }
    } else {
      VAdd(ipp, bRe[0U],    bIm[0U],    2048U); VSub(ipm, bRe[0U],    bIm[0U],    2048U);
      VAdd(iqp, bRe[2048U], bIm[2048U], 2048U); VSub(iqm, bRe[2048U], bIm[2048U], 2048U);
      PipeBarrier<PIPE_V>();
      VAdd(oRP, ipm, iqp, 2048U);
      VSub(oIP, ipp, iqm, 2048U);
      for (uint32_t r = 0U; r < 8U; ++r) {
        const uint32_t rm = (7U - r) * 256U;
        VAdd(oRM[rm], iqm[r * 256U], ipp[r * 256U], 256U);
        VSub(oIM[rm], iqp[r * 256U], ipm[r * 256U], 256U);
      }
    }
    PipeBarrier<PIPE_V>();

    Interleave4InPlace(ub);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);

    if (isSpec00) {
      DataCopy(outGm[bOff + colOff],                 bufB[0U],    cp8Out);
      DataCopy(outGm[bOff + 8ULL * ROW_F + colOff],  bufB[4096U], 512U);
      DataCopy(outGm[bOff + 9ULL * ROW_F + colOff],  bufB[4608U], cp7Out);
    } else {
      DataCopy(outGm[offP], bufB[0U],    cp8Out);
      DataCopy(outGm[offM], bufB[4096U], cp8Out);
    }
    SetFlag<HardEvent::MTE3_MTE2>(0);
    WaitFlag<HardEvent::MTE3_MTE2>(0);
  }

  __aicore__ __attribute__((noinline)) void RunVec(GM_ADDR hAddr, GM_ADDR outAddr,
                                                   uint32_t group, uint32_t sub,
                                                   uint32_t B, uint32_t Bh, uint32_t blocks) {
    uint32_t myStart = 0U, myCount = 0U;
    GetSlabRange(group, blocks, B, myStart, myCount);
    if (myCount == 0U) return;

    GlobalTensor<float> hGm, outGm;
    hGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(hAddr), static_cast<uint64_t>(Bh) * PLANE_F);
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(outAddr), static_cast<uint64_t>(B) * PLANE_F);

    // UB Map (49,152 floats = 192.0 KiB EXACT!):
    //   [0     .. 16384)  h0Re (qh0 4096f | qh1 4096f) + h0Im (qh0 4096f | qh1 4096f)
    //   [16384 .. 32768)  h1Re (qh0 4096f | qh1 4096f) + h1Im (qh0 4096f | qh1 4096f)
    //   [32768 .. 40960)  bufA (32 KiB)
    //   [40960 .. 49152)  bufB (32 KiB)
    LocalTensor<float> ub(TPosition::VECCALC, 0U, 49152U);
    VMask64();

    // Wait Pass 1 final HBM read so field & h never contend for HBM!
    CrossCoreWaitFlag<2>(5U);

    uint32_t loadedHb0 = 0xFFFFFFFFU, loadedG0 = 0xFFFFFFFFU;
    uint32_t loadedHb1 = 0xFFFFFFFFU, loadedG1 = 0xFFFFFFFFU;

    for (uint32_t idx = 0U; idx < myCount; ) {
      const uint32_t ti0 = myStart + idx;
      const uint32_t g0  = ti0 / B;
      const uint32_t b0  = ti0 - g0 * B;
      const uint32_t hb0 = (Bh == 1U) ? 0U : b0;
      const bool canPair = (idx + 1U < myCount) && (((ti0 + 1U) / B) == g0);

      if (hb0 != loadedHb0 || g0 != loadedG0) {
        LoadH8SplitQ(hGm, static_cast<uint64_t>(hb0) * PLANE_F, g0, sub, ub, 0U);
        loadedHb0 = hb0;
        loadedG0  = g0;
      }

      if (canPair) {
        const uint32_t b1  = b0 + 1U;
        const uint32_t hb1 = (Bh == 1U) ? 0U : b1;
        const bool shareH  = (Bh == 1U);
        if (!shareH && (hb1 != loadedHb1 || g0 != loadedG1)) {
          LoadH8SplitQ(hGm, static_cast<uint64_t>(hb1) * PLANE_F, g0, sub, ub, 16384U);
          loadedHb1 = hb1;
          loadedG1  = g0;
        }
        const uint32_t h1Off = shareH ? 0U : 16384U;

        CrossCoreWaitFlag<2>(0U);
        ProcessVecHalf8(outGm, g0, b0, sub, 0U, ub, 0U);
        ProcessVecHalf8(outGm, g0, b1, sub, 0U, ub, h1Off);
        CrossCoreSetFlag<2, PIPE_MTE3>(2U);

        CrossCoreWaitFlag<2>(1U);
        ProcessVecHalf8(outGm, g0, b0, sub, 1U, ub, 0U);
        ProcessVecHalf8(outGm, g0, b1, sub, 1U, ub, h1Off);
        CrossCoreSetFlag<2, PIPE_MTE3>(3U);
        idx += 2U;
      } else {
        CrossCoreWaitFlag<2>(0U);
        ProcessVecHalf8(outGm, g0, b0, sub, 0U, ub, 0U);
        ProcessVecHalf8(outGm, g0, b0, sub, 1U, ub, 0U);
        CrossCoreSetFlag<2, PIPE_MTE3>(2U);
        idx += 1U;
      }
    }
    PipeBarrier<PIPE_ALL>();
  }
};

}  // namespace fps_c64_512_f32
