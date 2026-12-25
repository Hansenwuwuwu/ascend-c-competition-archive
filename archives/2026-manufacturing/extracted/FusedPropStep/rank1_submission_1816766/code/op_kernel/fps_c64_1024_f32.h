#pragma once
// PATH 25 (v10): Non-Symmetric 6-Pass Super-Pipelined All-Cube 32x32 2D-VR Complex64 Engine
// Supports complex64 1024x1024, B >= 1, Bh in {1, B}, norm in {0, 1}, blocks >= 16, 0 B WS.
//   Pass 1 (AIC, _BPGM field -> out): Fused Outer-X + P_32^T Deint + N=256 DB Reordered-3Prod Outer-Y
//   Barrier 1 || Pipelined BuildWeightFp16Tables (47 x 32x32 FP16 NZ hi/lo in L1[0..192K))
//   Center (256 quarter-slabs, TRUE 2-slab-ahead, ZERO WaitAIV inside Pass 2):
//     - Pass 2 & Pass 4 (AIC): N=256 DB Stage a + unitFlag=3 FixL1 + Zero-Bubble Split + 2-Bank L0A Stage b
//     - Pass 3 (AIV): Dual-Bank UB-Resident h (incremental 8-row/slab BuildHSub -> ~0 us WaitAIV!)
//                     + 4-Row DB DMA + BG-Staggered VMla Quartet Filter
//   Barrier 2 || Pass 5A Weights Load
//   Pass 5A (AIC, out -> out in-place): Pure FP32 Inv Outer-Y (128*B disjoint 64 KiB tiles, 1.5% imb, N=256 DB)
//   Barrier 3 || Pass 5B Weights Load
//   Pass 5B (AIC, out -> out in-place, cross-batch MTE2 prefetch): Pure FP32 Inv Outer-X + 22-bit P_32 Interleave
//           -> 1-call 64 KiB Contiguous RawFixGm (ZERO mSize=1, ZERO img2colv2, 1.5% imb, 1.00x Pass 5B L2_W!)

#include "kernel_operator.h"
#include "fused_prop_step_tiling.h"

namespace fps_c64_1024_f32 {
using namespace AscendC;

class KernelC64Cube1024F32 {
public:
  static constexpr uint32_t N = 1024U;
  static constexpr uint32_t ROW_R = 1024U;
  static constexpr uint32_t PLANE_R = N * ROW_R;                // 1,048,576 f32 (4 MiB: Re or Im plane)
  static constexpr uint32_t PLANE_B = 2U * PLANE_R;             // 2,097,152 f32 (8 MiB: 1 complex64 batch)
  static constexpr uint32_t ROW_C64_F = 2048U;
  static constexpr uint32_t OUTER_STRIDE_R = 32U * ROW_R;       // 32,768 f32 <= 65,535
  static constexpr uint32_t OUTER_STRIDE_C64 = 32U * ROW_C64_F; // 65,536 f32
  static constexpr uint64_t BPGM_OFFSET = 0x100000000000ULL;

  // Payload word offsets (55,808 u32 = 218.0 KiB <= 256 KiB):
  static constexpr uint32_t OFF_H32_1A_F32 = 0U;      // 1,024 f32 (4 KiB)
  static constexpr uint32_t OFF_H32_5A_F32 = 1024U;   // 1,024 f32 (4 KiB)
  static constexpr uint32_t OFF_M0_F32     = 2048U;   // 1,024 f32 (4 KiB)
  static constexpr uint32_t OFF_M16_F32    = 3072U;   // 1,024 f32 (4 KiB)
  static constexpr uint32_t OFF_CS_F32     = 4096U;   // 45 * 1,024 f32 (180 KiB)
  static constexpr uint32_t OFF_H32_1B_HI  = 50176U;  // 512 u32 = 1,024 f16 (2 KiB)
  static constexpr uint32_t OFF_H32_1B_LO  = 50688U;  // 512 u32 (2 KiB)
  static constexpr uint32_t OFF_H32_5B_F32 = 51200U;  // 1,024 f32 (4 KiB: H32_inv * 1.0)
  static constexpr uint32_t OFF_POS_I32    = 52224U;  // 1,024 f32 (+4096*I_32)
  static constexpr uint32_t OFF_NEG_I32    = 53248U;  // 512 u32 (-I_32 f16)
  static constexpr uint32_t OFF_P32_DEINT  = 53760U;  // 512 u32 (P_32^T L0B nZ f16)
  static constexpr uint32_t OFF_P32_INT    = 54272U;  // 512 u32 (P_32 * scale L0B nZ f16)
  static constexpr uint32_t OFF_AIV_IDX    = 54784U;  // 1,024 u32 (4 KiB: 16 x 64)
  static constexpr uint32_t PAYLOAD_WORDS  = 55808U;

  template <int = 0>
  __aicore__ inline void Run(GM_ADDR fieldAddr, GM_ADDR hAddr, GM_ADDR outAddr,
                             GM_ADDR tilingAddr, const FusedPropStepTilingHeader &t) {
    const uint32_t B = t.B;
    const uint32_t Bh = t.Bh;
    const uint32_t norm = t.norm;
    const uint32_t blocks = t.usedCores;
    if ASCEND_IS_AIC {
      RunCube(fieldAddr, outAddr, tilingAddr, static_cast<uint32_t>(GetBlockIdx()), B, blocks);
    }
    if ASCEND_IS_AIV {
      const uint32_t ratio = static_cast<uint32_t>(GetTaskRation());
      const uint32_t group = static_cast<uint32_t>(GetBlockIdx()) / ratio;
      const uint32_t sub   = static_cast<uint32_t>(GetSubBlockIdx());
      RunVec(hAddr, outAddr, tilingAddr, group, sub, blocks, B, Bh, norm);
    }
  }

private:
  // Shared schedule helpers
  __aicore__ inline void GetRange(uint32_t total, uint32_t group, uint32_t blocks,
                                  uint32_t &startOut, uint32_t &countOut) {
    const uint32_t base = total / blocks;
    const uint32_t rem  = total % blocks;
    countOut = base + ((group < rem) ? 1U : 0U);
    startOut = group * base + ((group < rem) ? group : rem);
  }

  __aicore__ inline void DecodeCenterSlab(uint32_t ti, uint32_t B,
                                          uint32_t &bOut, uint32_t &pgOut, uint32_t &q4Out) {
    const uint32_t pq = ti / B;
    bOut  = ti - pq * B;
    pgOut = pq >> 2U;
    q4Out = pq & 3U;
  }

  // =========================================================================
  // AIC Hardware Primitives (ALL inline; ONLY RunCube & RunVec are noinline!)
  // =========================================================================
  __aicore__ inline void AicBarrierMte2() {
    CrossCoreSetFlag<0, PIPE_MTE2>(7U);
    CrossCoreWaitFlag<0>(7U);
  }

  __aicore__ inline void RawFixGm(const GlobalTensor<float> &dst, uint64_t dstOff,
                                  const LocalTensor<float> &src, uint16_t nSize, uint16_t mSize,
                                  uint32_t dstStride, uint16_t srcStride, uint8_t unitFlag) {
    copy_matrix_cc_to_gm(const_cast<__gm__ float *>(dst.GetPhyAddr()) + dstOff,
                         (__cc__ float *)(src.GetPhyAddr()),
                         0, nSize, mSize, dstStride, srcStride, unitFlag,
                         QuantMode_t::NoQuant, 0, false, true);
  }

  __aicore__ inline void FixL1NzF16(const LocalTensor<half> &dst, const LocalTensor<float> &src,
                                    uint16_t mSize, uint16_t nSize,
                                    uint32_t dstStride, uint16_t srcStride, uint8_t unitFlag = 0) {
    copy_matrix_cc_to_cbuf((__cbuf__ half *)(dst.GetPhyAddr()),
                           (__cc__ float *)(src.GetPhyAddr()),
                           0, nSize, mSize, dstStride, srcStride, unitFlag,
                           QuantMode_t::F322F16, 0, false, false);
  }

  __aicore__ inline void LoadW32_F32(const LocalTensor<float> &dstL0A, const LocalTensor<float> &srcL1) {
    LoadData2DParams ld{}; ld.repeatTimes = 8; ld.srcStride = 1;
    LoadData(dstL0A, srcL1, ld);
  }

  __aicore__ inline void LoadW32Trans_F32(const LocalTensor<float> &dstL0A, const LocalTensor<float> &srcL1) {
    LoadData2dTransposeParams tp{}; tp.repeatTimes = 1;
    LoadDataWithTranspose(dstL0A[0U],   srcL1[0U],   tp);
    LoadDataWithTranspose(dstL0A[512U], srcL1[256U], tp);
    LoadDataWithTranspose(dstL0A[256U], srcL1[512U], tp);
    LoadDataWithTranspose(dstL0A[768U], srcL1[768U], tp);
  }

  __aicore__ inline void LoadW32_F16_ZZ(const LocalTensor<half> &dstL0A, const LocalTensor<half> &srcL1) {
    LoadData2DParams ld{}; ld.repeatTimes = 4; ld.srcStride = 1;
    LoadData(dstL0A, srcL1, ld);
  }

  __aicore__ inline void LoadW32DirectL0B_F16(const LocalTensor<half> &dstL0B, const LocalTensor<half> &srcL1) {
    LoadData2DParams ld{}; ld.repeatTimes = 4; ld.srcStride = 1; ld.ifTranspose = false;
    LoadData(dstL0B, srcL1, ld);
  }

  __aicore__ inline void LoadB32_F32_Dyn(const LocalTensor<float> &dstL0B, const LocalTensor<float> &srcL1,
                                         uint32_t nCols) {
    LoadData2dTransposeParams tp{};
    tp.repeatTimes = static_cast<uint8_t>(nCols / 16U);
    tp.srcStride = 1;
    tp.dstFracGap = static_cast<uint16_t>((nCols / 16U) - 1U);
    LoadDataWithTranspose(dstL0B[0U],           srcL1[0U],           tp);
    LoadDataWithTranspose(dstL0B[16U * nCols], srcL1[16U * nCols], tp);
  }

  // Load 32 x 256 FP32 slice from 32 x 512 L1 NZ (2 stacked 16 x 512 slabs): halfIdx=0 (cols 0..255) or 1 (256..511)
  __aicore__ inline void LoadB32_F32_Half256(const LocalTensor<float> &dstL0B, const LocalTensor<float> &srcL1,
                                             uint32_t halfIdx) {
    LoadData2dTransposeParams tp{};
    tp.repeatTimes = 16; tp.srcStride = 1; tp.dstFracGap = 15;
    const uint32_t cOff = halfIdx * 4096U;
    LoadDataWithTranspose(dstL0B[0U],    srcL1[cOff],         tp);
    LoadDataWithTranspose(dstL0B[4096U], srcL1[8192U + cOff], tp);
  }

  __aicore__ inline void LoadB32_F16(const LocalTensor<half> &dstL0B, const LocalTensor<half> &srcL1, uint32_t nCols) {
    LoadData2DParams ld{};
    ld.repeatTimes = static_cast<uint8_t>(nCols / 16U);
    ld.srcStride = 2;
    ld.ifTranspose = true;
    LoadData(dstL0B[0U],          srcL1[0U],   ld);
    LoadData(dstL0B[16U * nCols], srcL1[256U], ld);
  }

  __aicore__ inline void LoadSwiz32x256_F16(const LocalTensor<half> &dstL0B, const LocalTensor<half> &srcL1,
                                            uint16_t kStartPt) {
    img2colv2_cbuf_to_cb(reinterpret_cast<__cb__ half *>(dstL0B.GetPhyAddr()),
                         reinterpret_cast<__cbuf__ half *>(srcL1.GetPhyAddr()),
                         256U, 32U, kStartPt, 0U, 1U, 1U, 32U, 1U, 1U, 1U, false, false, false, true, 16U);
  }

  __aicore__ inline void Mmad3Prod_128(
    const LocalTensor<float> &l0c,
    const LocalTensor<half> &aHi, const LocalTensor<half> &aLo,
    const LocalTensor<half> &bHi, const LocalTensor<half> &bLo,
    uint32_t nCols, bool initC) {
    MmadParams mm{}; mm.m = 128; mm.n = static_cast<uint16_t>(nCols); mm.k = 32;
    mm.cmatrixInitVal = initC;
    Mmad(l0c, aHi, bHi, mm);
    mm.cmatrixInitVal = false;
    Mmad(l0c, aHi, bLo, mm);
    Mmad(l0c, aLo, bHi, mm);
  }

  __aicore__ inline void Mmad3Prod4x16_128(
    const LocalTensor<float> &c0, const LocalTensor<float> &c1,
    const LocalTensor<float> &c2, const LocalTensor<float> &c3,
    const LocalTensor<half> &aHi, const LocalTensor<half> &aLo,
    const LocalTensor<half> &b0Hi, const LocalTensor<half> &b0Lo,
    const LocalTensor<half> &b1Hi, const LocalTensor<half> &b1Lo,
    const LocalTensor<half> &b2Hi, const LocalTensor<half> &b2Lo,
    const LocalTensor<half> &b3Hi, const LocalTensor<half> &b3Lo,
    bool initC) {
    MmadParams mm{}; mm.m = 128; mm.n = 16; mm.k = 32;
    mm.cmatrixInitVal = initC;
    Mmad(c0, aHi, b0Hi, mm);
    Mmad(c1, aHi, b1Hi, mm);
    Mmad(c2, aHi, b2Hi, mm);
    Mmad(c3, aHi, b3Hi, mm);
    mm.cmatrixInitVal = false;
    Mmad(c0, aHi, b0Lo, mm);
    Mmad(c1, aHi, b1Lo, mm);
    Mmad(c2, aHi, b2Lo, mm);
    Mmad(c3, aHi, b3Lo, mm);
    Mmad(c0, aLo, b0Hi, mm);
    Mmad(c1, aLo, b1Hi, mm);
    Mmad(c2, aLo, b2Hi, mm);
    Mmad(c3, aLo, b3Hi, mm);
  }

  __aicore__ inline void Mmad3Prod2x16_128(
    const LocalTensor<float> &c0, const LocalTensor<float> &c1,
    const LocalTensor<half> &aHi, const LocalTensor<half> &aLo,
    const LocalTensor<half> &b0Hi, const LocalTensor<half> &b0Lo,
    const LocalTensor<half> &b1Hi, const LocalTensor<half> &b1Lo,
    bool initC) {
    MmadParams mm{}; mm.m = 128; mm.n = 16; mm.k = 32;
    mm.cmatrixInitVal = initC;
    Mmad(c0, aHi, b0Hi, mm);
    Mmad(c1, aHi, b1Hi, mm);
    mm.cmatrixInitVal = false;
    Mmad(c0, aHi, b0Lo, mm);
    Mmad(c1, aHi, b1Lo, mm);
    Mmad(c0, aLo, b0Hi, mm);
    Mmad(c1, aLo, b1Hi, mm);
  }

  // Pipelined BuildWeight: 47 x (32x32 FP16 NZ hi + lo) in L1[0..192K), hidden inside Barrier 1!
  __aicore__ inline void BuildWeightFp16Tables(
    const GlobalTensor<float> &tblF32,
    const LocalTensor<half> &l1WHi, const LocalTensor<half> &l1WLo,
    const LocalTensor<float> &l1Stage2x,
    const LocalTensor<float> &l0aPosI32, const LocalTensor<half> &l0aNegI32,
    const LocalTensor<float> &l0bF32, const LocalTensor<half> &l0bF16,
    const LocalTensor<float> &l0c) {
    MmadParams mm{}; mm.m = 32; mm.n = 512; mm.k = 32; mm.cmatrixInitVal = true; mm.unitFlag = 3;
    MmadParams mmSub{}; mmSub.m = 32; mmSub.n = 512; mmSub.k = 32; mmSub.cmatrixInitVal = false; mmSub.unitFlag = 3;
    LoadData2dTransposeParams tp{}; tp.repeatTimes = 2; tp.srcStride = 1; tp.dstFracGap = 31;

    // Prime ch=0 into l1Stage2x[0..16383]
    DataCopy(l1Stage2x[0U], tblF32[OFF_M0_F32], 16384U);
    SetFlag<HardEvent::MTE2_MTE1>(0);

    for (uint32_t ch = 0U; ch < 3U; ++ch) {
      const uint32_t bank = ch & 1U;
      const uint32_t nextBank = bank ^ 1U;
      const uint32_t mats = (ch < 2U) ? 16U : 15U;
      if (ch + 1U < 3U) {
        const uint32_t nextMats = (ch + 1U < 2U) ? 16U : 15U;
        if (ch >= 1U) WaitFlag<HardEvent::MTE1_MTE2>(nextBank);
        DataCopy(l1Stage2x[nextBank * 16384U], tblF32[OFF_M0_F32 + (ch + 1U) * 16384U], nextMats * 1024U);
        SetFlag<HardEvent::MTE2_MTE1>(nextBank);
      }

      if (ch >= 1U) WaitFlag<HardEvent::M_MTE1>(0);
      WaitFlag<HardEvent::MTE2_MTE1>(bank);
      const LocalTensor<float> curStage = l1Stage2x[bank * 16384U];
      for (uint32_t m = 0U; m < mats; ++m) {
        LoadDataWithTranspose(l0bF32[0U    + m * 256U], curStage[m * 1024U + 0U],   tp);
        LoadDataWithTranspose(l0bF32[8192U + m * 256U], curStage[m * 1024U + 512U], tp);
      }
      SetFlag<HardEvent::MTE1_MTE2>(bank);
      SetFlag<HardEvent::MTE1_M>(0);

      if (ch >= 1U) WaitFlag<HardEvent::FIX_M>(0);
      WaitFlag<HardEvent::MTE1_M>(0);
      Mmad(l0c[0U], l0aPosI32, l0bF32, mm);
      SetFlag<HardEvent::M_MTE1>(0);
      FixL1NzF16(l1WHi[ch * 16384U], l0c[0U], 32U, 512U, 32U, 32U, 3U);
      SetFlag<HardEvent::FIX_MTE1>(0);
      SetFlag<HardEvent::FIX_M>(0);

      WaitFlag<HardEvent::M_MTE1>(0);
      WaitFlag<HardEvent::FIX_MTE1>(0);
      LoadB32_F16(l0bF16, l1WHi[ch * 16384U], 512U);
      SetFlag<HardEvent::MTE1_M>(0);

      WaitFlag<HardEvent::FIX_M>(0);
      WaitFlag<HardEvent::MTE1_M>(0);
      Mmad(l0c[0U], l0aNegI32, l0bF16, mmSub);
      SetFlag<HardEvent::M_MTE1>(0);
      FixL1NzF16(l1WLo[ch * 16384U], l0c[0U], 32U, 512U, 32U, 32U, 3U);
      SetFlag<HardEvent::FIX_M>(0);
    }
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::FIX_M>(0);
    WaitFlag<HardEvent::MTE1_MTE2>(0);
    WaitFlag<HardEvent::MTE1_MTE2>(1);
    PipeBarrier<PIPE_ALL>();
  }

  // =========================================================================
  // PASS 1: Super-Pipelined Fused Outer-X + P_32^T Deint + N=256 DB Reordered-3Prod Outer-Y
  // =========================================================================
  __aicore__ inline void ReadPass1HalfRows(const LocalTensor<float> &l1Dst,
                                           const GlobalTensor<float> &fieldBpGm,
                                           uint64_t fBase, uint32_t rStart) {
    Nd2NzParams ndRow{};
    ndRow.ndNum = 2; ndRow.nValue = 16; ndRow.dValue = 64;
    ndRow.srcDValue = 64; ndRow.srcNdMatrixStride = 1024;
    ndRow.dstNzC0Stride = 16; ndRow.dstNzNStride = 1; ndRow.dstNzMatrixStride = 1024;
    for (uint32_t rl = 0U; rl < 16U; ++rl) {
      const uint32_t r = rStart + rl;
      DataCopy(l1Dst[rl * 2048U], fieldBpGm[fBase + static_cast<uint64_t>(r) * OUTER_STRIDE_C64], ndRow);
    }
  }

  __aicore__ inline void Pass1OuterFwd(
    const GlobalTensor<float> &fieldBpGm, const GlobalTensor<float> &outGm,
    const GlobalTensor<float> &tblF32, const GlobalTensor<half> &tblF16,
    uint32_t group, uint32_t blocks, uint32_t B,
    const LocalTensor<float> &l1All_f, const LocalTensor<half> &l1All_h,
    const LocalTensor<float> &l0a_f, const LocalTensor<half> &l0a_h,
    const LocalTensor<float> &l0b_f, const LocalTensor<half> &l0b_h,
    const LocalTensor<float> &l0c) {
    uint32_t tStart = 0U, tCount = 0U;
    GetRange(B * 32U, group, blocks, tStart, tCount);
    if (tCount == 0U) {
      CrossCoreSetFlag<0, PIPE_FIX>(7U);
      return;
    }

    LocalTensor<float> l1In0  = l1All_f[0U];
    LocalTensor<float> l1In1  = l1All_f[32768U];
    LocalTensor<half>  l1THi  = l1All_h[65536U * 2U];
    LocalTensor<half>  l1TLo  = l1All_h[73728U * 2U];
    LocalTensor<half>  l1DHi  = l1All_h[81920U * 2U];
    LocalTensor<half>  l1DLo  = l1All_h[98304U * 2U];
    LocalTensor<half>  l1P32D = l1All_h[114688U * 2U];

    DataCopy(l1All_f[0U],    tblF32[OFF_H32_1A_F32], 1024U);
    DataCopy(l1All_h[2048U], tblF16[OFF_H32_1B_HI * 2U], 2048U);
    DataCopy(l1All_h[4096U], tblF16[OFF_NEG_I32 * 2U], 1024U);
    DataCopy(l1P32D,         tblF16[OFF_P32_DEINT * 2U], 1024U);
    SetFlag<HardEvent::MTE2_MTE1>(0); WaitFlag<HardEvent::MTE2_MTE1>(0);

    LocalTensor<float> l0aH32_1a   = l0a_f[8192U];   // [32K..36K)
    LocalTensor<half>  l0aNegI32   = l0a_h[18432U];  // [36K..38K)
    LocalTensor<half>  l0aH32_1bHi = l0a_h[19456U];  // [38K..40K)
    LocalTensor<half>  l0aH32_1bLo = l0a_h[20480U];  // [40K..42K)
    LoadW32_F32(l0aH32_1a, l1All_f[0U]);
    LoadW32_F16_ZZ(l0aH32_1bHi, l1All_h[2048U]);
    LoadW32_F16_ZZ(l0aH32_1bLo, l1All_h[3072U]);
    LoadW32_F16_ZZ(l0aNegI32,   l1All_h[4096U]);
    SetFlag<HardEvent::MTE1_MTE2>(0); SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_MTE2>(0); WaitFlag<HardEvent::MTE1_M>(0);

    set_nd_para(1ULL);
    constexpr uint8_t padList[4] = {0, 0, 0, 0};
    Load3DSetFMatrixBCal(32, 32, padList);

    LoadData2dTransposeParams tp16{};
    tp16.repeatTimes = 16; tp16.srcStride = 8; tp16.dstGap = 1; tp16.dstFracGap = 31;
    LoadData2DParams ldP{}; ldP.repeatTimes = 16; ldP.srcStride = 4; ldP.dstGap = 3;

    MmadParams mm32u{};  mm32u.m  = 32;  mm32u.n  = 512; mm32u.k  = 32; mm32u.cmatrixInitVal  = true;  mm32u.unitFlag = 3;
    MmadParams mmSubU{}; mmSubU.m = 32;  mmSubU.n = 512; mmSubU.k = 32; mmSubU.cmatrixInitVal = false; mmSubU.unitFlag = 3;
    MmadParams mmP32u{}; mmP32u.m = 512; mmP32u.n = 32;  mmP32u.k = 32; mmP32u.cmatrixInitVal = true;  mmP32u.unitFlag = 3;
    MmadParams mm256Init{}; mm256Init.m = 32; mm256Init.n = 256; mm256Init.k = 32; mm256Init.cmatrixInitVal = true;
    MmadParams mm256Acc{};  mm256Acc.m  = 32; mm256Acc.n  = 256; mm256Acc.k  = 32; mm256Acc.cmatrixInitVal  = false;

    // Prime tile 0 r=0..15 into l1In0
    {
      const uint32_t b0 = tStart >> 5U, a0 = tStart & 31U;
      const uint64_t fBase0 = static_cast<uint64_t>(b0) * PLANE_B + static_cast<uint64_t>(a0) * ROW_C64_F;
      ReadPass1HalfRows(l1In0, fieldBpGm, fBase0, 0U);
      SetFlag<HardEvent::MTE2_MTE1>(0);
    }

    bool l0c0Busy = false, l0c1Busy = false;

    for (uint32_t i = 0U; i < tCount; ++i) {
      const uint32_t ti = tStart + i;
      const uint32_t b  = ti >> 5U;
      const uint32_t a  = ti & 31U;
      const uint64_t fBase = static_cast<uint64_t>(b) * PLANE_B + static_cast<uint64_t>(a) * ROW_C64_F;
      const uint64_t oBase = static_cast<uint64_t>(b) * PLANE_B + static_cast<uint64_t>(a) * ROW_R;

      if (i > 0U) WaitFlag<HardEvent::MTE1_MTE2>(1);
      ReadPass1HalfRows(l1In1, fieldBpGm, fBase, 16U);
      SetFlag<HardEvent::MTE2_MTE1>(1);

      for (uint32_t b1 = 0U; b1 < 2U; ++b1) {
        for (uint32_t rh = 0U; rh < 2U; ++rh) {
          if (b1 == 0U) WaitFlag<HardEvent::MTE2_MTE1>(rh);
          const LocalTensor<float> &l1Cur = (rh == 0U) ? l1In0 : l1In1;
          const uint32_t bOff = b1 * 512U;

          LoadDataWithTranspose(l0b_f[0U],     l1Cur[bOff + 0U],    tp16);
          LoadDataWithTranspose(l0b_f[128U],   l1Cur[bOff + 256U],  tp16);
          LoadDataWithTranspose(l0b_f[8192U],  l1Cur[bOff + 1024U], tp16);
          LoadDataWithTranspose(l0b_f[8320U],  l1Cur[bOff + 1280U], tp16);
          SetFlag<HardEvent::MTE1_M>(0);

          if (b1 == 1U) {
            SetFlag<HardEvent::MTE1_MTE2>(rh);
            if (rh == 0U && i + 1U < tCount) {
              const uint32_t tiN = ti + 1U;
              const uint64_t fBaseN = static_cast<uint64_t>(tiN >> 5U) * PLANE_B +
                                      static_cast<uint64_t>(tiN & 31U) * ROW_C64_F;
              WaitFlag<HardEvent::MTE1_MTE2>(0);
              ReadPass1HalfRows(l1In0, fieldBpGm, fBaseN, 0U);
              SetFlag<HardEvent::MTE2_MTE1>(0);
            }
          }

          if (l0c0Busy) { WaitFlag<HardEvent::FIX_M>(0); l0c0Busy = false; }
          WaitFlag<HardEvent::MTE1_M>(0);
          Mmad(l0c[0U], l0aH32_1a, l0b_f, mm32u);
          SetFlag<HardEvent::M_MTE1>(0);
          FixL1NzF16(l1THi, l0c[0U], 32U, 512U, 32U, 32U, 3U);
          SetFlag<HardEvent::FIX_MTE1>(0);
          SetFlag<HardEvent::FIX_M>(0);

          WaitFlag<HardEvent::M_MTE1>(0);
          WaitFlag<HardEvent::FIX_MTE1>(0);
          LoadB32_F16(l0b_h[0U], l1THi, 512U);
          SetFlag<HardEvent::MTE1_M>(0);
          LoadData(l0a_h[0U],   l1THi[0U],   ldP);
          LoadData(l0a_h[256U], l1THi[512U], ldP);
          LoadData(l0a_h[512U], l1THi[256U], ldP);
          LoadData(l0a_h[768U], l1THi[768U], ldP);
          LoadW32DirectL0B_F16(l0b_h[16384U], l1P32D);
          SetFlag<HardEvent::MTE1_M>(1);

          WaitFlag<HardEvent::FIX_M>(0);
          WaitFlag<HardEvent::MTE1_M>(0);
          Mmad(l0c[0U], l0aNegI32, l0b_h[0U], mmSubU);
          SetFlag<HardEvent::M_MTE1>(0);
          FixL1NzF16(l1TLo, l0c[0U], 32U, 512U, 32U, 32U, 3U);
          SetFlag<HardEvent::FIX_MTE1>(1);
          SetFlag<HardEvent::FIX_M>(0);

          if (l0c1Busy) { WaitFlag<HardEvent::FIX_M>(1); l0c1Busy = false; }
          WaitFlag<HardEvent::MTE1_M>(1);
          Mmad(l0c[16384U], l0a_h[0U], l0b_h[16384U], mmP32u);
          SetFlag<HardEvent::M_MTE1>(1);
          FixL1NzF16(l1DHi[rh * 8192U], l0c[16384U], 512U, 32U, 1024U, 512U, 3U);
          SetFlag<HardEvent::FIX_M>(1);
          l0c1Busy = true;
          if (rh == 1U) SetFlag<HardEvent::FIX_MTE1>(2);

          WaitFlag<HardEvent::M_MTE1>(1);
          WaitFlag<HardEvent::FIX_MTE1>(1);
          LoadData(l0a_h[0U],   l1TLo[0U],   ldP);
          LoadData(l0a_h[256U], l1TLo[512U], ldP);
          LoadData(l0a_h[512U], l1TLo[256U], ldP);
          LoadData(l0a_h[768U], l1TLo[768U], ldP);
          SetFlag<HardEvent::MTE1_M>(2);

          WaitFlag<HardEvent::FIX_M>(0);
          WaitFlag<HardEvent::MTE1_M>(2);
          Mmad(l0c[0U], l0a_h[0U], l0b_h[16384U], mmP32u);
          SetFlag<HardEvent::M_MTE1>(2);
          FixL1NzF16(l1DLo[rh * 8192U], l0c[0U], 512U, 32U, 1024U, 512U, 3U);
          SetFlag<HardEvent::FIX_M>(0);
          l0c0Busy = true;
          if (rh == 1U) SetFlag<HardEvent::FIX_MTE1>(3);

          // Only wait l0b release; DO NOT drain FIX_MTE1 on rh==0!
          WaitFlag<HardEvent::M_MTE1>(0);
          WaitFlag<HardEvent::M_MTE1>(2);
        }

        // Stage 1c: N=256 Double-Buffered img2colv2 || Reordered-3Prod Mmad || RawFixGm!
        #pragma unroll
        for (uint32_t h = 0U; h < 4U; ++h) {
          const uint32_t ri = h >> 1U;
          const uint32_t bank = h & 1U;
          const uint16_t kStart = static_cast<uint16_t>(bank * 256U);
          const uint32_t l1Off = ri * 16384U;
          const uint32_t bOff  = bank * 16384U;
          const uint32_t cOff  = h * 8192U;

          if (h >= 2U) WaitFlag<HardEvent::M_MTE1>(bank);
          if (h == 0U) WaitFlag<HardEvent::FIX_MTE1>(2);
          LoadSwiz32x256_F16(l0b_h[bOff + 0U], l1DHi[l1Off], kStart);
          SetFlag<HardEvent::MTE1_M>(bank);

          if (h == 0U) WaitFlag<HardEvent::FIX_MTE1>(3);
          LoadSwiz32x256_F16(l0b_h[bOff + 8192U], l1DLo[l1Off], kStart);
          SetFlag<HardEvent::MTE1_M>(2U + bank);

          if (h == 0U && l0c0Busy) { WaitFlag<HardEvent::FIX_M>(0); l0c0Busy = false; }
          if (h == 2U && l0c1Busy) { WaitFlag<HardEvent::FIX_M>(1); l0c1Busy = false; }
          WaitFlag<HardEvent::MTE1_M>(bank);
          Mmad(l0c[cOff], l0aH32_1bHi, l0b_h[bOff + 0U], mm256Init);
          Mmad(l0c[cOff], l0aH32_1bLo, l0b_h[bOff + 0U], mm256Acc);

          WaitFlag<HardEvent::MTE1_M>(2U + bank);
          Mmad(l0c[cOff], l0aH32_1bHi, l0b_h[bOff + 8192U], mm256Acc);
          SetFlag<HardEvent::M_MTE1>(bank);

          if (bank == 1U) {
            SetFlag<HardEvent::M_FIX>(ri);
            WaitFlag<HardEvent::M_FIX>(ri);
            RawFixGm(outGm, oBase + static_cast<uint64_t>(ri) * PLANE_R + static_cast<uint64_t>(b1) * 512ULL,
                     l0c[ri * 16384U], 512, 32, OUTER_STRIDE_R, 32, 0);
            SetFlag<HardEvent::FIX_M>(ri);
            if (ri == 0U) l0c0Busy = true;
            else          l0c1Busy = true;
          }
        }
        WaitFlag<HardEvent::M_MTE1>(0);
        WaitFlag<HardEvent::M_MTE1>(1);
      }
    }
    CrossCoreSetFlag<0, PIPE_FIX>(7U);
    if (l0c0Busy) WaitFlag<HardEvent::FIX_M>(0);
    if (l0c1Busy) WaitFlag<HardEvent::FIX_M>(1);
    WaitFlag<HardEvent::MTE1_MTE2>(0);
    WaitFlag<HardEvent::MTE1_MTE2>(1);
    PipeBarrier<PIPE_ALL>();
  }

  // =========================================================================
  // Center Helpers + N=256 DB Stage a + True 2-Slab-Ahead CenterQuarterSlab
  // =========================================================================
  __aicore__ inline void ReadCenterQuarterSlab(const GlobalTensor<float> &outGm,
                                               const LocalTensor<float> &l1In,
                                               uint32_t b, uint32_t pg, uint32_t q4) {
    const uint64_t rowBaseRe = static_cast<uint64_t>(b) * PLANE_B + static_cast<uint64_t>(pg * 64U) * ROW_R;
    const uint64_t rowBaseIm = rowBaseRe + PLANE_R;
    const uint32_t col0 = q4 * 128U;
    const uint32_t col1 = 512U + col0;
    Nd2NzParams nd{};
    nd.ndNum = 1; nd.nValue = 16; nd.dValue = 128;
    nd.srcDValue = ROW_R; nd.dstNzC0Stride = 16; nd.dstNzNStride = 1;
    #pragma unroll
    for (uint32_t r1 = 0U; r1 < 4U; ++r1) {
      const uint64_t rOff = static_cast<uint64_t>(r1 * 16U) * ROW_R;
      const uint32_t dOff = r1 * 8192U;
      DataCopy(l1In[dOff + 0U],    outGm[rowBaseRe + rOff + col0], nd);
      DataCopy(l1In[dOff + 2048U], outGm[rowBaseRe + rOff + col1], nd);
      DataCopy(l1In[dOff + 4096U], outGm[rowBaseIm + rOff + col0], nd);
      DataCopy(l1In[dOff + 6144U], outGm[rowBaseIm + rOff + col1], nd);
    }
  }

  __aicore__ inline void LoadT2SliceL0A_128(const LocalTensor<half> &dstL0A,
                                            const LocalTensor<half> &l1T, uint32_t qLoc) {
    LoadData2DParams ld{}; ld.repeatTimes = 4; ld.srcStride = 32; ld.dstGap = 3;
    const uint32_t rOff = qLoc * 512U;
    LoadData(dstL0A[0U],   l1T[rOff + 0U],    ld);
    LoadData(dstL0A[256U], l1T[rOff + 4096U], ld);
    LoadData(dstL0A[512U], l1T[rOff + 256U],  ld);
    LoadData(dstL0A[768U], l1T[rOff + 4352U], ld);
  }

  __aicore__ inline void LoadT4SliceL0A_128(const LocalTensor<half> &dstL0A,
                                            const LocalTensor<half> &l1T, uint32_t stripStart) {
    LoadData2DParams ld{}; ld.repeatTimes = 4; ld.srcStride = 32; ld.dstGap = 3;
    const uint32_t rOff = stripStart * 512U;
    LoadData(dstL0A[0U],   l1T[rOff + 0U],   ld);
    LoadData(dstL0A[256U], l1T[rOff + 512U], ld);
    LoadData(dstL0A[512U], l1T[rOff + 256U], ld);
    LoadData(dstL0A[768U], l1T[rOff + 768U], ld);
  }

  template <bool IS_INV>
  __aicore__ inline void CenterQuarterSlab(
    const GlobalTensor<float> &outGm, const GlobalTensor<float> &tblF32,
    uint32_t b, uint32_t pg, uint32_t q4, uint32_t &cachedPg,
    bool doPrefetch, uint32_t pfB, uint32_t pfPg, uint32_t pfQ4,
    bool &l0cBusy, bool &l0bBusy,
    const LocalTensor<half> &l1WHi, const LocalTensor<half> &l1WLo,
    const LocalTensor<float> &l1MpCache, const LocalTensor<float> &l1In,
    const LocalTensor<half> &l1THi, const LocalTensor<half> &l1TLo,
    const LocalTensor<float> &l0aP0, const LocalTensor<float> &l0aP1, const LocalTensor<float> &l0aP2,
    const LocalTensor<half> &l0aNegI32,
    const LocalTensor<half> &l0aBank0, const LocalTensor<half> &l0aBank1,
    const LocalTensor<float> &l0bF32, const LocalTensor<half> &l0bF16,
    const LocalTensor<float> &l0c) {
    const uint64_t rowBaseRe = static_cast<uint64_t>(b) * PLANE_B + static_cast<uint64_t>(pg * 64U) * ROW_R;
    const uint64_t rowBaseIm = rowBaseRe + PLANE_R;
    const uint32_t col0 = q4 * 128U;
    const uint32_t col1 = 512U + col0;

    if (l0bBusy) { WaitFlag<HardEvent::M_MTE1>(2); l0bBusy = false; }

    if (pg != cachedPg) {
      if (pg == 0U) {
        DataCopy(l1MpCache, tblF32[OFF_M0_F32], 2048U);
        SetFlag<HardEvent::MTE2_MTE1>(1); WaitFlag<HardEvent::MTE2_MTE1>(1);
        if constexpr (!IS_INV) {
          LoadW32_F32(l0aP0, l1MpCache[0U]);
          LoadW32_F32(l0aP1, l1MpCache[1024U]);
        } else {
          LoadW32Trans_F32(l0aP0, l1MpCache[0U]);
          LoadW32Trans_F32(l0aP1, l1MpCache[1024U]);
        }
      } else {
        DataCopy(l1MpCache, tblF32[OFF_CS_F32 + (pg - 1U) * 3072U], 3072U);
        SetFlag<HardEvent::MTE2_MTE1>(1); WaitFlag<HardEvent::MTE2_MTE1>(1);
        if constexpr (!IS_INV) {
          LoadW32_F32(l0aP0, l1MpCache[0U]);
          LoadW32_F32(l0aP1, l1MpCache[1024U]);
          LoadW32_F32(l0aP2, l1MpCache[2048U]);
        } else {
          LoadW32Trans_F32(l0aP0, l1MpCache[0U]);
          LoadW32Trans_F32(l0aP1, l1MpCache[1024U]);
          LoadW32Trans_F32(l0aP2, l1MpCache[2048U]);
        }
      }
      SetFlag<HardEvent::MTE1_M>(3); WaitFlag<HardEvent::MTE1_M>(3);
      cachedPg = pg;
    }

    // ---- Stage a: N=256 Double-Buffered FP32 Y-Inner + unitFlag=3 FixL1 ----
    MmadParams mm256Init{};  mm256Init.m  = 32; mm256Init.n  = 256; mm256Init.k  = 32; mm256Init.cmatrixInitVal  = true;
    MmadParams mm256InitU{}; mm256InitU.m = 32; mm256InitU.n = 256; mm256InitU.k = 32; mm256InitU.cmatrixInitVal = true;  mm256InitU.unitFlag = 3;
    MmadParams mm256AccU{};  mm256AccU.m  = 32; mm256AccU.n  = 256; mm256AccU.k  = 32; mm256AccU.cmatrixInitVal  = false; mm256AccU.unitFlag  = 3;

    WaitFlag<HardEvent::MTE2_MTE1>(0);
    LoadB32_F32_Half256(l0bF32[0U],    l1In[0U], 0U);
    SetFlag<HardEvent::MTE1_M>(0);
    LoadB32_F32_Half256(l0bF32[8192U], l1In[0U], 1U);
    SetFlag<HardEvent::MTE1_M>(1);

    if (pg == 0U) {
      if (l0cBusy) WaitFlag<HardEvent::FIX_M>(0);
      WaitFlag<HardEvent::MTE1_M>(0);
      Mmad(l0c[0U], l0aP0, l0bF32[0U], mm256InitU);
      SetFlag<HardEvent::M_MTE1>(0);
      FixL1NzF16(l1THi[0U], l0c[0U], 32U, 256U, 32U, 32U, 3U);

      WaitFlag<HardEvent::M_MTE1>(0);
      LoadB32_F32_Half256(l0bF32[0U], l1In[16384U], 0U);
      SetFlag<HardEvent::MTE1_M>(0);

      WaitFlag<HardEvent::MTE1_M>(1);
      Mmad(l0c[8192U], l0aP0, l0bF32[8192U], mm256InitU);
      SetFlag<HardEvent::M_MTE1>(1);
      FixL1NzF16(l1THi[16384U], l0c[8192U], 32U, 256U, 32U, 32U, 3U);
      SetFlag<HardEvent::FIX_MTE1>(0);
      SetFlag<HardEvent::FIX_M>(0);

      WaitFlag<HardEvent::M_MTE1>(1);
      LoadB32_F32_Half256(l0bF32[8192U], l1In[16384U], 1U);
      SetFlag<HardEvent::MTE1_MTE2>(0);
      SetFlag<HardEvent::MTE1_M>(1);

      if (doPrefetch) {
        WaitFlag<HardEvent::MTE1_MTE2>(0);
        ReadCenterQuarterSlab(outGm, l1In, pfB, pfPg, pfQ4);
        SetFlag<HardEvent::MTE2_MTE1>(0);
      } else {
        WaitFlag<HardEvent::MTE1_MTE2>(0);
      }

      if (l0cBusy) { WaitFlag<HardEvent::FIX_M>(1); l0cBusy = false; }
      WaitFlag<HardEvent::MTE1_M>(0);
      Mmad(l0c[16384U], l0aP1, l0bF32[0U], mm256InitU);
      SetFlag<HardEvent::M_MTE1>(0);
      FixL1NzF16(l1THi[8192U], l0c[16384U], 32U, 256U, 32U, 32U, 3U);

      WaitFlag<HardEvent::MTE1_M>(1);
      Mmad(l0c[24576U], l0aP1, l0bF32[8192U], mm256InitU);
      SetFlag<HardEvent::M_MTE1>(1);
      FixL1NzF16(l1THi[24576U], l0c[24576U], 32U, 256U, 32U, 32U, 3U);
      SetFlag<HardEvent::FIX_MTE1>(1);
      SetFlag<HardEvent::FIX_M>(1);
    } else {
      if (l0cBusy) WaitFlag<HardEvent::FIX_M>(0);
      WaitFlag<HardEvent::MTE1_M>(0);
      Mmad(l0c[0U], l0aP0, l0bF32[0U], mm256Init);
      if (l0cBusy) { WaitFlag<HardEvent::FIX_M>(1); l0cBusy = false; }
      Mmad(l0c[16384U], IS_INV ? l0aP1 : l0aP2, l0bF32[0U], mm256Init);
      SetFlag<HardEvent::M_MTE1>(0);

      WaitFlag<HardEvent::M_MTE1>(0);
      LoadB32_F32_Half256(l0bF32[0U], l1In[16384U], 0U);
      SetFlag<HardEvent::MTE1_M>(0);

      WaitFlag<HardEvent::MTE1_M>(1);
      Mmad(l0c[8192U],  l0aP0,                  l0bF32[8192U], mm256Init);
      Mmad(l0c[24576U], IS_INV ? l0aP1 : l0aP2, l0bF32[8192U], mm256Init);
      SetFlag<HardEvent::M_MTE1>(1);

      WaitFlag<HardEvent::M_MTE1>(1);
      LoadB32_F32_Half256(l0bF32[8192U], l1In[16384U], 1U);
      SetFlag<HardEvent::MTE1_MTE2>(0);
      SetFlag<HardEvent::MTE1_M>(1);

      if (doPrefetch) {
        WaitFlag<HardEvent::MTE1_MTE2>(0);
        ReadCenterQuarterSlab(outGm, l1In, pfB, pfPg, pfQ4);
        SetFlag<HardEvent::MTE2_MTE1>(0);
      } else {
        WaitFlag<HardEvent::MTE1_MTE2>(0);
      }

      WaitFlag<HardEvent::MTE1_M>(0);
      Mmad(l0c[0U],     IS_INV ? l0aP2 : l0aP1, l0bF32[0U], mm256AccU);
      FixL1NzF16(l1THi[0U],    l0c[0U],     32U, 256U, 32U, 32U, 3U);
      Mmad(l0c[16384U], l0aP0,                  l0bF32[0U], mm256AccU);
      SetFlag<HardEvent::M_MTE1>(0);
      FixL1NzF16(l1THi[8192U], l0c[16384U], 32U, 256U, 32U, 32U, 3U);

      WaitFlag<HardEvent::MTE1_M>(1);
      Mmad(l0c[8192U],  IS_INV ? l0aP2 : l0aP1, l0bF32[8192U], mm256AccU);
      FixL1NzF16(l1THi[16384U], l0c[8192U],  32U, 256U, 32U, 32U, 3U);
      SetFlag<HardEvent::FIX_MTE1>(0);
      SetFlag<HardEvent::FIX_M>(0);
      Mmad(l0c[24576U], l0aP0,                  l0bF32[8192U], mm256AccU);
      SetFlag<HardEvent::M_MTE1>(1);
      FixL1NzF16(l1THi[24576U], l0c[24576U], 32U, 256U, 32U, 32U, 3U);
      SetFlag<HardEvent::FIX_MTE1>(1);
      SetFlag<HardEvent::FIX_M>(1);
    }

    // ---- Zero-Bubble Dual Split + Overlapped 2-Call Bulk Weight Preload ----
    const uint32_t wBase = (q4 == 0U) ? 0U : ((2U + (q4 * 4U - 1U) * 3U) * 1024U);
    LoadData2DParams ldW{};
    ldW.repeatTimes = (q4 == 0U) ? 44U : 48U;
    ldW.srcStride = 1;
    ldW.ifTranspose = IS_INV;

    MmadParams mmNeg{}; mmNeg.m = 32; mmNeg.n = 512; mmNeg.k = 32; mmNeg.cmatrixInitVal = false;
    LoadData2DParams ld16{}; ld16.repeatTimes = 16; ld16.srcStride = 2; ld16.ifTranspose = true;

    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
    WaitFlag<HardEvent::FIX_MTE1>(0);
    LoadData(l0bF16[0U],             l1THi[0U],            ld16);
    LoadData(l0bF16[4096U],          l1THi[16384U],        ld16);
    LoadData(l0bF16[8192U],          l1THi[256U],          ld16);
    LoadData(l0bF16[8192U + 4096U],  l1THi[16384U + 256U], ld16);
    SetFlag<HardEvent::MTE1_M>(0);

    WaitFlag<HardEvent::FIX_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    Mmad(l0c[0U], l0aNegI32, l0bF16[0U], mmNeg);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_FIX>(0);

    WaitFlag<HardEvent::FIX_MTE1>(1);
    LoadData(l0bF16[16384U + 0U],            l1THi[8192U],         ld16);
    LoadData(l0bF16[16384U + 4096U],         l1THi[24576U],        ld16);
    LoadData(l0bF16[16384U + 8192U],         l1THi[8192U + 256U],  ld16);
    LoadData(l0bF16[16384U + 8192U + 4096U], l1THi[24576U + 256U], ld16);
    SetFlag<HardEvent::MTE1_M>(1);

    WaitFlag<HardEvent::M_FIX>(0);
    FixL1NzF16(l1TLo[0U],     l0c[0U],    32U, 256U, 32U, 32U);
    FixL1NzF16(l1TLo[16384U], l0c[8192U], 32U, 256U, 32U, 32U);
    SetFlag<HardEvent::FIX_MTE1>(2);
    SetFlag<HardEvent::FIX_M>(0);

    WaitFlag<HardEvent::M_MTE1>(0);
    LoadData(l0bF16[0U], l1WHi[wBase], ldW);

    WaitFlag<HardEvent::FIX_M>(1);
    WaitFlag<HardEvent::MTE1_M>(1);
    Mmad(l0c[16384U], l0aNegI32, l0bF16[16384U], mmNeg);
    SetFlag<HardEvent::M_MTE1>(1);
    SetFlag<HardEvent::M_FIX>(1);

    WaitFlag<HardEvent::M_FIX>(1);
    FixL1NzF16(l1TLo[8192U],  l0c[16384U], 32U, 256U, 32U, 32U);
    FixL1NzF16(l1TLo[24576U], l0c[24576U], 32U, 256U, 32U, 32U);
    SetFlag<HardEvent::FIX_MTE1>(3);
    SetFlag<HardEvent::FIX_M>(1);

    // Preload Lo weights AND step-0 l1THi (already ready!) BEFORE waiting on l1TLo FixL1!
    WaitFlag<HardEvent::M_MTE1>(1);
    LoadData(l0bF16[16384U], l1WLo[wBase], ldW);
    if constexpr (!IS_INV) {
      LoadT2SliceL0A_128(l0aBank0[0U], l1THi, 0U);
      WaitFlag<HardEvent::FIX_MTE1>(2);
      WaitFlag<HardEvent::FIX_MTE1>(3);
      LoadT2SliceL0A_128(l0aBank0[4096U], l1TLo, 0U);
    } else {
      LoadT4SliceL0A_128(l0aBank0[0U], l1THi, 0U);
      WaitFlag<HardEvent::FIX_MTE1>(2);
      WaitFlag<HardEvent::FIX_MTE1>(3);
      LoadT4SliceL0A_128(l0aBank0[4096U], l1TLo, 0U);
    }
    SetFlag<HardEvent::MTE1_M>(0);

    WaitFlag<HardEvent::FIX_M>(0);
    WaitFlag<HardEvent::FIX_M>(1);

    // ---- Stage b: 2-Bank L0A Ping-Pong across 8 half-steps ----
    LocalTensor<half> l0bWHi = l0bF16[0U];
    LocalTensor<half> l0bWLo = l0bF16[16384U];

    for (uint32_t step = 0U; step < 8U; ++step) {
      const uint32_t curBank  = step & 1U;
      const uint32_t nextBank = curBank ^ 1U;
      const uint32_t ql   = step >> 1U;
      const uint32_t side = step & 1U;
      const uint32_t qg   = q4 * 4U + ql;

      if (step + 1U < 8U) {
        if (step >= 1U) WaitFlag<HardEvent::M_MTE1>(nextBank);
        const LocalTensor<half> &dstB = (nextBank == 0U) ? l0aBank0 : l0aBank1;
        const uint32_t nStep = step + 1U;
        if constexpr (!IS_INV) {
          LoadT2SliceL0A_128(dstB[0U],    l1THi, nStep);
          LoadT2SliceL0A_128(dstB[4096U], l1TLo, nStep);
        } else {
          LoadT4SliceL0A_128(dstB[0U],    l1THi, nStep * 2U);
          LoadT4SliceL0A_128(dstB[4096U], l1TLo, nStep * 2U);
        }
        SetFlag<HardEvent::MTE1_M>(nextBank);
      }

      WaitFlag<HardEvent::MTE1_M>(curBank);
      const LocalTensor<half> &curB = (curBank == 0U) ? l0aBank0 : l0aBank1;
      LocalTensor<half> aHi = curB[0U];
      LocalTensor<half> aLo = curB[4096U];

      const uint32_t wLocOff = (q4 == 0U) ? ((ql == 0U) ? 0U : ((2U + (ql - 1U) * 3U) * 1024U))
                                          : ((ql * 3U) * 1024U);

      if constexpr (!IS_INV) {
        LocalTensor<float> cL = l0c[ql * 8192U];
        LocalTensor<float> cR = l0c[ql * 8192U + 4096U];
        if (qg == 0U) {
          if (side == 0U) {
            Mmad3Prod_128(cL, aHi, aLo, l0bWHi[0U],    l0bWLo[0U],    32U, true);
          } else {
            Mmad3Prod_128(cR, aHi, aLo, l0bWHi[1024U], l0bWLo[1024U], 32U, true);
          }
        } else {
          if (side == 0U) {
            Mmad3Prod_128(cL, aHi, aLo, l0bWHi[wLocOff + 0U],    l0bWLo[wLocOff + 0U],    32U, true);
            Mmad3Prod_128(cR, aHi, aLo, l0bWHi[wLocOff + 2048U], l0bWLo[wLocOff + 2048U], 32U, true);
          } else {
            Mmad3Prod_128(cL, aHi, aLo, l0bWHi[wLocOff + 1024U], l0bWLo[wLocOff + 1024U], 32U, false);
            Mmad3Prod_128(cR, aHi, aLo, l0bWHi[wLocOff + 0U],    l0bWLo[wLocOff + 0U],    32U, false);
          }
        }
        SetFlag<HardEvent::M_MTE1>(curBank);

        if (step == 3U) {
          SetFlag<HardEvent::M_FIX>(0); WaitFlag<HardEvent::M_FIX>(0);
          RawFixGm(outGm, rowBaseRe + col0, l0c[0U],    128, 64, ROW_R, 128, 0);
          RawFixGm(outGm, rowBaseIm + col0, l0c[1024U], 128, 64, ROW_R, 128, 0);
          SetFlag<HardEvent::FIX_M>(0);
        }
      } else {
        LocalTensor<float> c0L = l0c[ql * 4096U];
        LocalTensor<float> c0R = l0c[ql * 4096U + 2048U];
        LocalTensor<float> c1L = l0c[16384U + ql * 4096U];
        LocalTensor<float> c1R = l0c[16384U + ql * 4096U + 2048U];
        if (qg == 0U) {
          if (side == 0U) {
            Mmad3Prod2x16_128(c0L, c1L, aHi, aLo,
                              l0bWHi[0U], l0bWLo[0U], l0bWHi[512U], l0bWLo[512U], true);
          } else {
            Mmad3Prod2x16_128(c0R, c1R, aHi, aLo,
                              l0bWHi[1024U], l0bWLo[1024U], l0bWHi[1536U], l0bWLo[1536U], true);
          }
        } else {
          if (side == 0U) {
            Mmad3Prod4x16_128(c0L, c0R, c1L, c1R, aHi, aLo,
                              l0bWHi[wLocOff + 0U],    l0bWLo[wLocOff + 0U],
                              l0bWHi[wLocOff + 1024U], l0bWLo[wLocOff + 1024U],
                              l0bWHi[wLocOff + 512U],  l0bWLo[wLocOff + 512U],
                              l0bWHi[wLocOff + 1536U], l0bWLo[wLocOff + 1536U], true);
          } else {
            Mmad3Prod4x16_128(c0L, c0R, c1L, c1R, aHi, aLo,
                              l0bWHi[wLocOff + 2048U], l0bWLo[wLocOff + 2048U],
                              l0bWHi[wLocOff + 0U],    l0bWLo[wLocOff + 0U],
                              l0bWHi[wLocOff + 2560U], l0bWLo[wLocOff + 2560U],
                              l0bWHi[wLocOff + 512U],  l0bWLo[wLocOff + 512U], false);
          }
        }
        SetFlag<HardEvent::M_MTE1>(curBank);
      }
    }

    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
    SetFlag<HardEvent::M_MTE1>(2);
    l0bBusy = true;

    if constexpr (!IS_INV) {
      SetFlag<HardEvent::M_FIX>(1); WaitFlag<HardEvent::M_FIX>(1);
      RawFixGm(outGm, rowBaseRe + col1, l0c[16384U], 128, 64, ROW_R, 128, 0);
      RawFixGm(outGm, rowBaseIm + col1, l0c[17408U], 128, 64, ROW_R, 128, 0);
      SetFlag<HardEvent::FIX_M>(1);
    } else {
      SetFlag<HardEvent::M_FIX>(0); WaitFlag<HardEvent::M_FIX>(0);
      RawFixGm(outGm, rowBaseRe + col0, l0c[0U],     128, 64, ROW_R, 128, 0);
      RawFixGm(outGm, rowBaseIm + col0, l0c[1024U],  128, 64, ROW_R, 128, 0);
      SetFlag<HardEvent::FIX_M>(0);
      RawFixGm(outGm, rowBaseRe + col1, l0c[16384U], 128, 64, ROW_R, 128, 0);
      RawFixGm(outGm, rowBaseIm + col1, l0c[17408U], 128, 64, ROW_R, 128, 0);
      SetFlag<HardEvent::FIX_M>(1);
    }
    l0cBusy = true;
  }

  // =========================================================================
  // PASS 5A: Pure FP32 Inv Outer-Y (128 * B independent 64 KiB tiles, N=256 DB, 0 Split!)
  // =========================================================================
  __aicore__ inline uint64_t Pass5ATileOff(uint32_t ti) {
    const uint32_t b   = ti >> 7U;
    const uint32_t rem = ti & 127U;
    const uint32_t ri  = rem >> 6U;
    const uint32_t a   = (rem >> 1U) & 31U;
    const uint32_t b1  = rem & 1U;
    return static_cast<uint64_t>(b) * PLANE_B + static_cast<uint64_t>(ri) * PLANE_R +
           static_cast<uint64_t>(a) * ROW_R + static_cast<uint64_t>(b1) * 512ULL;
  }

  __aicore__ inline void ReadPass5ATile(const LocalTensor<float> &l1Dst,
                                        const GlobalTensor<float> &outGm, uint64_t baseOff) {
    Nd2NzParams nd{};
    nd.ndNum = 1; nd.nValue = 16; nd.dValue = 512;
    nd.srcDValue = OUTER_STRIDE_R; nd.dstNzC0Stride = 16; nd.dstNzNStride = 1;
    DataCopy(l1Dst[0U],    outGm[baseOff],                          nd);
    DataCopy(l1Dst[8192U], outGm[baseOff + 16ULL * OUTER_STRIDE_R], nd);
  }

  __aicore__ inline void Pass5AOuterY(
    const GlobalTensor<float> &outGm, uint32_t group, uint32_t blocks, uint32_t B,
    const LocalTensor<float> &l1All_f, const LocalTensor<float> &l0aH32_5a,
    const LocalTensor<float> &l0b_f, const LocalTensor<float> &l0c) {
    uint32_t tStart = 0U, tCount = 0U;
    GetRange(B * 128U, group, blocks, tStart, tCount);
    if (tCount == 0U) return;

    set_nd_para(1ULL);
    MmadParams mm256{}; mm256.m = 32; mm256.n = 256; mm256.k = 32; mm256.cmatrixInitVal = true;

    LocalTensor<float> l1Buf0 = l1All_f[0U];
    LocalTensor<float> l1Buf1 = l1All_f[16384U];

    uint64_t curOff = Pass5ATileOff(tStart);
    ReadPass5ATile(l1Buf0, outGm, curOff);
    SetFlag<HardEvent::MTE2_MTE1>(0);

    for (uint32_t i = 0U; i < tCount; ++i) {
      const uint32_t bank = i & 1U;
      const uint32_t nextBank = bank ^ 1U;
      uint64_t nextOff = 0ULL;
      if (i + 1U < tCount) {
        nextOff = Pass5ATileOff(tStart + i + 1U);
        if (i >= 1U) WaitFlag<HardEvent::MTE1_MTE2>(nextBank);
        ReadPass5ATile(nextBank ? l1Buf1 : l1Buf0, outGm, nextOff);
        SetFlag<HardEvent::MTE2_MTE1>(nextBank);
      }

      const LocalTensor<float> &l1Cur = bank ? l1Buf1 : l1Buf0;
      const LocalTensor<float> l0cCur = l0c[bank * 16384U];

      if (i >= 1U) WaitFlag<HardEvent::M_MTE1>(0);
      WaitFlag<HardEvent::MTE2_MTE1>(bank);
      LoadB32_F32_Half256(l0b_f[0U], l1Cur, 0U);
      SetFlag<HardEvent::MTE1_M>(0);

      if (i >= 1U) WaitFlag<HardEvent::M_MTE1>(1);
      LoadB32_F32_Half256(l0b_f[8192U], l1Cur, 1U);
      SetFlag<HardEvent::MTE1_MTE2>(bank);
      SetFlag<HardEvent::MTE1_M>(1);

      if (i >= 2U) WaitFlag<HardEvent::FIX_M>(bank);
      WaitFlag<HardEvent::MTE1_M>(0);
      Mmad(l0cCur[0U], l0aH32_5a, l0b_f[0U], mm256);
      SetFlag<HardEvent::M_MTE1>(0);

      WaitFlag<HardEvent::MTE1_M>(1);
      Mmad(l0cCur[8192U], l0aH32_5a, l0b_f[8192U], mm256);
      SetFlag<HardEvent::M_MTE1>(1);
      SetFlag<HardEvent::M_FIX>(bank);

      WaitFlag<HardEvent::M_FIX>(bank);
      RawFixGm(outGm, curOff, l0cCur, 512, 32, OUTER_STRIDE_R, 32, 0);
      SetFlag<HardEvent::FIX_M>(bank);

      curOff = nextOff;
    }

    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
    if (tCount >= 1U) {
      WaitFlag<HardEvent::MTE1_MTE2>((tCount - 1U) & 1U);
      WaitFlag<HardEvent::FIX_M>((tCount - 1U) & 1U);
    }
    if (tCount >= 2U) {
      WaitFlag<HardEvent::MTE1_MTE2>((tCount - 2U) & 1U);
      WaitFlag<HardEvent::FIX_M>((tCount - 2U) & 1U);
    }
  }

  // =========================================================================
  // PASS 5B: Pure FP32 Inv Outer-X + 22-bit P_32 Interleave -> 1-Call 64 KiB RawFixGm!
  //   ZERO mSize=1! ZERO img2colv2! Cross-batch MTE2 prefetch! 1.5% imbalance on 20 cores!
  // =========================================================================
  __aicore__ inline void ReadPass5BRows(const LocalTensor<float> &l1Dst,
                                        const GlobalTensor<float> &outGm,
                                        uint64_t bOff, uint32_t y0, uint32_t nRows) {
    const uint32_t halfStride = nRows * 1024U;
    Nd2NzParams nd{};
    nd.ndNum = static_cast<uint16_t>(nRows);
    nd.nValue = 16; nd.dValue = 16;
    nd.srcDValue = 16; nd.srcNdMatrixStride = ROW_R;
    nd.dstNzC0Stride = 16; nd.dstNzNStride = 1; nd.dstNzMatrixStride = 1024;
    const uint64_t rowBase = bOff + static_cast<uint64_t>(y0) * ROW_R;

    // uh = 0 (u_outer = 0..15)
    DataCopy(l1Dst[0U],   outGm[rowBase],                      nd);
    DataCopy(l1Dst[256U], outGm[rowBase + PLANE_R],            nd);
    DataCopy(l1Dst[512U], outGm[rowBase + 512ULL],             nd);
    DataCopy(l1Dst[768U], outGm[rowBase + PLANE_R + 512ULL],   nd);
    // uh = 1 (u_outer = 16..31)
    DataCopy(l1Dst[halfStride + 0U],   outGm[rowBase + 256ULL],                    nd);
    DataCopy(l1Dst[halfStride + 256U], outGm[rowBase + PLANE_R + 256ULL],          nd);
    DataCopy(l1Dst[halfStride + 512U], outGm[rowBase + 512ULL + 256ULL],           nd);
    DataCopy(l1Dst[halfStride + 768U], outGm[rowBase + PLANE_R + 512ULL + 256ULL], nd);
  }

  __aicore__ inline void LoadP32GroupL0A(const LocalTensor<half> &dstL0A,
                                         const LocalTensor<half> &srcL1,
                                         uint32_t b1, uint32_t nRows) {
    LoadData2DParams ld{};
    ld.repeatTimes = static_cast<uint8_t>(nRows);
    ld.srcStride = 8;
    ld.dstGap = 3;
    const uint32_t bOff = b1 * 1024U;
    LoadData(dstL0A[0U],   srcL1[bOff + 0U],   ld);
    LoadData(dstL0A[256U], srcL1[bOff + 512U], ld);
    LoadData(dstL0A[512U], srcL1[bOff + 256U], ld);
    LoadData(dstL0A[768U], srcL1[bOff + 768U], ld);
  }

  // Split l0c[0] -> l1Hi/l1Lo -> 22-bit P_32 into l0c[16384] -> 1-call RawFixGm!
  __aicore__ inline void FinishPass5BGroupFromL0C(
    const GlobalTensor<float> &outGm, uint64_t bOff, uint32_t y0, uint32_t nRows,
    bool &l0cOutBusy,
    const LocalTensor<half> &l1Hi, const LocalTensor<half> &l1Lo, const LocalTensor<half> &l1P32Int,
    const LocalTensor<half> &l0a_h, const LocalTensor<half> &l0aNegI32,
    const LocalTensor<half> &l0b_h, const LocalTensor<float> &l0c) {
    const uint32_t nCols = nRows * 64U;
    const uint32_t mSize = nRows * 32U;

    MmadParams mmSubU{}; mmSubU.m = 32; mmSubU.n = static_cast<uint16_t>(nCols); mmSubU.k = 32;
    mmSubU.cmatrixInitVal = false; mmSubU.unitFlag = 3;
    MmadParams mmPInit{}; mmPInit.m = static_cast<uint16_t>(mSize); mmPInit.n = 32; mmPInit.k = 32;
    mmPInit.cmatrixInitVal = true;
    MmadParams mmPAcc{};  mmPAcc.m  = static_cast<uint16_t>(mSize); mmPAcc.n  = 32; mmPAcc.k  = 32;
    mmPAcc.cmatrixInitVal = false;

    // 1. Export hi (1 bulk call!) -> LoadB32_F16 -> Mmad(-I_32) -> Export lo (1 bulk call!)
    FixL1NzF16(l1Hi, l0c[0U], 32U, static_cast<uint16_t>(nCols), 32U, 32U, 3U);
    SetFlag<HardEvent::FIX_MTE1>(0);
    SetFlag<HardEvent::FIX_M>(0);

    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::FIX_MTE1>(0);
    LoadB32_F16(l0b_h[0U], l1Hi, nCols);
    SetFlag<HardEvent::MTE1_M>(0);
    // Overlap loading b0_hi & b1_hi into L0A behind Mmad(-I_32) + FixL1(lo)!
    LoadP32GroupL0A(l0a_h[0U],    l1Hi, 0U, nRows);
    LoadP32GroupL0A(l0a_h[8192U], l1Hi, 1U, nRows);

    WaitFlag<HardEvent::FIX_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    Mmad(l0c[0U], l0aNegI32, l0b_h[0U], mmSubU);
    SetFlag<HardEvent::M_MTE1>(0);
    FixL1NzF16(l1Lo, l0c[0U], 32U, static_cast<uint16_t>(nCols), 32U, 32U, 3U);
    SetFlag<HardEvent::FIX_MTE1>(1);
    SetFlag<HardEvent::FIX_M>(0);

    // 2. Load P_32 -> l0b_h[0], fire b0_hi & b1_hi into l0c[16384] while loading b0_lo -> l0a_h[16384]!
    WaitFlag<HardEvent::M_MTE1>(0);
    LoadW32DirectL0B_F16(l0b_h[0U], l1P32Int);
    SetFlag<HardEvent::MTE1_M>(1);

    if (l0cOutBusy) { WaitFlag<HardEvent::FIX_M>(1); l0cOutBusy = false; }
    WaitFlag<HardEvent::MTE1_M>(1);
    Mmad(l0c[16384U],                l0a_h[0U],    l0b_h[0U], mmPInit);
    SetFlag<HardEvent::M_MTE1>(1);
    Mmad(l0c[16384U + mSize * 32U],  l0a_h[8192U], l0b_h[0U], mmPInit);
    SetFlag<HardEvent::M_MTE1>(2);

    WaitFlag<HardEvent::FIX_MTE1>(1);
    LoadP32GroupL0A(l0a_h[16384U], l1Lo, 0U, nRows);
    SetFlag<HardEvent::MTE1_M>(2);
    WaitFlag<HardEvent::M_MTE1>(1);
    LoadP32GroupL0A(l0a_h[0U],     l1Lo, 1U, nRows);
    SetFlag<HardEvent::MTE1_M>(3);

    if (nRows < 2U) PipeBarrier<PIPE_M>();
    WaitFlag<HardEvent::MTE1_M>(2);
    Mmad(l0c[16384U],                l0a_h[16384U], l0b_h[0U], mmPAcc);
    WaitFlag<HardEvent::MTE1_M>(3);
    Mmad(l0c[16384U + mSize * 32U],  l0a_h[0U],     l0b_h[0U], mmPAcc);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_FIX>(1);
    WaitFlag<HardEvent::M_MTE1>(2);

    // 3. ONE single contiguous RawFixGm writes ALL nRows full 8 KiB rows (64 KiB)!
    WaitFlag<HardEvent::M_FIX>(1);
    RawFixGm(outGm, bOff + static_cast<uint64_t>(y0) * ROW_C64_F,
             l0c[16384U], 64, static_cast<uint16_t>(mSize), 64, static_cast<uint16_t>(mSize), 0);
    SetFlag<HardEvent::FIX_M>(1);
    l0cOutBusy = true;
  }

  __aicore__ inline void Pass5BOuterX(
    const GlobalTensor<float> &outGm, uint32_t group, uint32_t blocks, uint32_t B,
    const LocalTensor<float> &l1All_f, const LocalTensor<half> &l1All_h,
    const LocalTensor<float> &l0aH32_5b, const LocalTensor<half> &l0a_h, const LocalTensor<half> &l0aNegI32,
    const LocalTensor<float> &l0b_f, const LocalTensor<half> &l0b_h,
    const LocalTensor<float> &l0c, const LocalTensor<half> &l1P32Int) {
    uint32_t yStart = 0U, yCount = 0U;
    GetRange(1024U, group, blocks, yStart, yCount);
    set_nd_para(1ULL);

    const uint32_t nGroups = (yCount + 7U) >> 3U;
    const bool useL0CFallback = (yCount > 52U); // Only for blocks < 20 (e.g. 16 cores -> yCount=64)

    LocalTensor<half> l1Hi = l1All_h[(useL0CFallback ? 98304U : 106496U) * 2U]; // 384K or 416K (32 KiB)
    LocalTensor<half> l1Lo = l1All_h[(useL0CFallback ? 106496U : 114688U) * 2U]; // 416K or 448K (32 KiB)

    if (!useL0CFallback) {
      // Fast path (blocks >= 20 -> yCount <= 52 -> 416 KiB <= 508 KiB L1 + cross-batch MTE2 prefetch!)
      for (uint32_t g = 0U; g < nGroups; ++g) {
        const uint32_t y0 = yStart + g * 8U;
        const uint32_t nRows = (yStart + yCount - y0 >= 8U) ? 8U : (yStart + yCount - y0);
        ReadPass5BRows(l1All_f[g * 16384U], outGm, 0ULL, y0, nRows);
      }
      SetFlag<HardEvent::MTE2_MTE1>(0);

      bool l0cOutBusy = false;
      bool l0cInBusy  = false;
      bool l0bBusy    = false;

      for (uint32_t b = 0U; b < B; ++b) {
        const uint64_t bOff = static_cast<uint64_t>(b) * PLANE_B;
        const uint64_t nextBOff = static_cast<uint64_t>(b + 1U) * PLANE_B;
        AicBarrierMte2();
        WaitFlag<HardEvent::MTE2_MTE1>(0);

        for (uint32_t g = 0U; g < nGroups; ++g) {
          const uint32_t y0 = yStart + g * 8U;
          const uint32_t nRows = (yStart + yCount - y0 >= 8U) ? 8U : (yStart + yCount - y0);
          const uint32_t nCols = nRows * 64U;

          if (l0bBusy) { WaitFlag<HardEvent::M_MTE1>(0); l0bBusy = false; }
          LoadB32_F32_Dyn(l0b_f, l1All_f[g * 16384U], nCols);
          SetFlag<HardEvent::MTE1_MTE2>(0);
          SetFlag<HardEvent::MTE1_M>(0);

          WaitFlag<HardEvent::MTE1_MTE2>(0);
          if (b + 1U < B) {
            ReadPass5BRows(l1All_f[g * 16384U], outGm, nextBOff, y0, nRows);
          }

          if (l0cInBusy) { WaitFlag<HardEvent::FIX_M>(0); l0cInBusy = false; }
          MmadParams mm5b{}; mm5b.m = 32; mm5b.n = static_cast<uint16_t>(nCols); mm5b.k = 32;
          mm5b.cmatrixInitVal = true; mm5b.unitFlag = 3;
          WaitFlag<HardEvent::MTE1_M>(0);
          Mmad(l0c[0U], l0aH32_5b, l0b_f, mm5b);
          SetFlag<HardEvent::M_MTE1>(0);

          FinishPass5BGroupFromL0C(outGm, bOff, y0, nRows, l0cOutBusy,
                                   l1Hi, l1Lo, l1P32Int, l0a_h, l0aNegI32, l0b_h, l0c);
          l0cInBusy = true;
          l0bBusy = true;
        }
        if (b + 1U < B) SetFlag<HardEvent::MTE2_MTE1>(0);
      }

      if (l0bBusy) WaitFlag<HardEvent::M_MTE1>(0);
      if (l0cInBusy) WaitFlag<HardEvent::FIX_M>(0);
      if (l0cOutBusy) WaitFlag<HardEvent::FIX_M>(1);
    } else {
      // Fallback for blocks < 20 (e.g., 16 cores -> yCount=64): cache groups 0..5 (48 rows=384K) in L1,
      // and pre-transform groups 6..nGroups-1 (<= 16 rows) into l0c[0] & l0c[16384] before AicBarrierMte2!
      const uint32_t l1Groups = 6U;
      for (uint32_t b = 0U; b < B; ++b) {
        const uint64_t bOff = static_cast<uint64_t>(b) * PLANE_B;
        for (uint32_t g = l1Groups; g < nGroups; ++g) {
          const uint32_t y0 = yStart + g * 8U;
          const uint32_t nRows = (yStart + yCount - y0 >= 8U) ? 8U : (yStart + yCount - y0);
          const uint32_t nCols = nRows * 64U;
          ReadPass5BRows(l1All_f[0U], outGm, bOff, y0, nRows);
          SetFlag<HardEvent::MTE2_MTE1>(0); WaitFlag<HardEvent::MTE2_MTE1>(0);
          LoadB32_F32_Dyn(l0b_f, l1All_f[0U], nCols);
          SetFlag<HardEvent::MTE1_MTE2>(0); SetFlag<HardEvent::MTE1_M>(0);
          WaitFlag<HardEvent::MTE1_MTE2>(0); WaitFlag<HardEvent::MTE1_M>(0);
          MmadParams mm5b{}; mm5b.m = 32; mm5b.n = static_cast<uint16_t>(nCols); mm5b.k = 32; mm5b.cmatrixInitVal = true;
          Mmad(l0c[(g - l1Groups) * 16384U], l0aH32_5b, l0b_f, mm5b);
          SetFlag<HardEvent::M_MTE1>(0); SetFlag<HardEvent::M_FIX>(0);
          WaitFlag<HardEvent::M_MTE1>(0); WaitFlag<HardEvent::M_FIX>(0);
        }
        for (uint32_t g = 0U; g < l1Groups; ++g) {
          const uint32_t y0 = yStart + g * 8U;
          ReadPass5BRows(l1All_f[g * 16384U], outGm, bOff, y0, 8U);
        }
        SetFlag<HardEvent::MTE2_MTE1>(0);
        AicBarrierMte2();
        WaitFlag<HardEvent::MTE2_MTE1>(0);

        // Save pre-transformed groups 6..7 (if any) into l1All_h[448K..506K) or finish directly
        // Note: group 6 is in l0c[0], group 7 is in l0c[16384]. Save group 7 hi/lo to L1 first if nGroups==8!
        bool l0cOutBusy = false;
        if (nGroups > l1Groups) {
          // If nGroups == 8, split group 7 (l0c[16384]) -> L1[448K..506K)? Only 58K < 64K.
          // Instead, group 7 has <= 8 rows: finish group 7 using l0c[16384] -> l0c[0]? No, group 6 is in l0c[0].
          // Wait: group 6 (l0c[0]) -> split into l1Hi/l1Lo (384K..448K) -> frees l0c[0]!
          // Then finish group 7 (l0c[16384] -> split -> P_32 into l0c[0] -> RawFixGm)!
          // Then P_32 group 6 (l1Hi/l1Lo -> l0c[16384] -> RawFixGm)!
          const uint32_t y6 = yStart + l1Groups * 8U;
          const uint32_t nr6 = (yStart + yCount - y6 >= 8U) ? 8U : (yStart + yCount - y6);
          if (nGroups == l1Groups + 1U) {
            SetFlag<HardEvent::M_MTE1>(0);
            FinishPass5BGroupFromL0C(outGm, bOff, y6, nr6, l0cOutBusy,
                                     l1Hi, l1Lo, l1P32Int, l0a_h, l0aNegI32, l0b_h, l0c);
            WaitFlag<HardEvent::M_MTE1>(0);
            WaitFlag<HardEvent::FIX_M>(0);
          } else {
            // Split group 6 (l0c[0]) into l1Hi/l1Lo (384K..448K) -> frees l0c[0]
            const uint32_t nc6 = nr6 * 64U;
            FixL1NzF16(l1Hi, l0c[0U], 32U, static_cast<uint16_t>(nc6), 32U, 32U, 0U);
            SetFlag<HardEvent::FIX_MTE1>(0); SetFlag<HardEvent::FIX_M>(0);
            WaitFlag<HardEvent::FIX_MTE1>(0); WaitFlag<HardEvent::FIX_M>(0);
            LoadB32_F16(l0b_h[0U], l1Hi, nc6);
            SetFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::MTE1_M>(0);
            MmadParams mmSub6{}; mmSub6.m = 32; mmSub6.n = static_cast<uint16_t>(nc6); mmSub6.k = 32; mmSub6.cmatrixInitVal = false;
            Mmad(l0c[0U], l0aNegI32, l0b_h[0U], mmSub6);
            SetFlag<HardEvent::M_FIX>(0); SetFlag<HardEvent::M_MTE1>(0);
            WaitFlag<HardEvent::M_FIX>(0); WaitFlag<HardEvent::M_MTE1>(0);
            FixL1NzF16(l1Lo, l0c[0U], 32U, static_cast<uint16_t>(nc6), 32U, 32U, 0U);
            SetFlag<HardEvent::FIX_MTE1>(0); SetFlag<HardEvent::FIX_M>(0);
            WaitFlag<HardEvent::FIX_MTE1>(0); WaitFlag<HardEvent::FIX_M>(0);

            // P_32 group 6 from l1Hi/l1Lo into l0c[0] -> RawFixGm!
            const uint32_t ms6 = nr6 * 32U;
            LoadW32DirectL0B_F16(l0b_h[0U], l1P32Int);
            LoadP32GroupL0A(l0a_h[0U],    l1Hi, 0U, nr6);
            LoadP32GroupL0A(l0a_h[8192U], l1Hi, 1U, nr6);
            SetFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::MTE1_M>(0);
            MmadParams mmPi{}; mmPi.m = static_cast<uint16_t>(ms6); mmPi.n = 32; mmPi.k = 32; mmPi.cmatrixInitVal = true;
            MmadParams mmPa{}; mmPa.m = static_cast<uint16_t>(ms6); mmPa.n = 32; mmPa.k = 32; mmPa.cmatrixInitVal = false;
            Mmad(l0c[0U],           l0a_h[0U],    l0b_h[0U], mmPi);
            Mmad(l0c[ms6 * 32U],    l0a_h[8192U], l0b_h[0U], mmPi);
            SetFlag<HardEvent::M_MTE1>(0); WaitFlag<HardEvent::M_MTE1>(0);
            LoadP32GroupL0A(l0a_h[0U],    l1Lo, 0U, nr6);
            LoadP32GroupL0A(l0a_h[8192U], l1Lo, 1U, nr6);
            SetFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::MTE1_M>(0);
            Mmad(l0c[0U],           l0a_h[0U],    l0b_h[0U], mmPa);
            Mmad(l0c[ms6 * 32U],    l0a_h[8192U], l0b_h[0U], mmPa);
            SetFlag<HardEvent::M_FIX>(0); SetFlag<HardEvent::M_MTE1>(0);
            WaitFlag<HardEvent::M_FIX>(0); WaitFlag<HardEvent::M_MTE1>(0);
            RawFixGm(outGm, bOff + static_cast<uint64_t>(y6) * ROW_C64_F, l0c[0U], 64, static_cast<uint16_t>(ms6), 64, static_cast<uint16_t>(ms6), 0);
            SetFlag<HardEvent::FIX_M>(0); WaitFlag<HardEvent::FIX_M>(0);

            // Now finish group 7 (l0c[16384]) -> split -> P_32 into l0c[0] -> RawFixGm!
            const uint32_t y7 = y6 + 8U;
            const uint32_t nr7 = yStart + yCount - y7;
            const uint32_t nc7 = nr7 * 64U;
            const uint32_t ms7 = nr7 * 32U;
            FixL1NzF16(l1Hi, l0c[16384U], 32U, static_cast<uint16_t>(nc7), 32U, 32U, 0U);
            SetFlag<HardEvent::FIX_MTE1>(0); SetFlag<HardEvent::FIX_M>(0);
            WaitFlag<HardEvent::FIX_MTE1>(0); WaitFlag<HardEvent::FIX_M>(0);
            LoadB32_F16(l0b_h[0U], l1Hi, nc7);
            SetFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::MTE1_M>(0);
            MmadParams mmSub7{}; mmSub7.m = 32; mmSub7.n = static_cast<uint16_t>(nc7); mmSub7.k = 32; mmSub7.cmatrixInitVal = false;
            Mmad(l0c[16384U], l0aNegI32, l0b_h[0U], mmSub7);
            SetFlag<HardEvent::M_FIX>(0); SetFlag<HardEvent::M_MTE1>(0);
            WaitFlag<HardEvent::M_FIX>(0); WaitFlag<HardEvent::M_MTE1>(0);
            FixL1NzF16(l1Lo, l0c[16384U], 32U, static_cast<uint16_t>(nc7), 32U, 32U, 0U);
            SetFlag<HardEvent::FIX_MTE1>(0); SetFlag<HardEvent::FIX_M>(0);
            WaitFlag<HardEvent::FIX_MTE1>(0); WaitFlag<HardEvent::FIX_M>(0);
            LoadW32DirectL0B_F16(l0b_h[0U], l1P32Int);
            LoadP32GroupL0A(l0a_h[0U],    l1Hi, 0U, nr7);
            LoadP32GroupL0A(l0a_h[8192U], l1Hi, 1U, nr7);
            SetFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::MTE1_M>(0);
            MmadParams mmPi7{}; mmPi7.m = static_cast<uint16_t>(ms7); mmPi7.n = 32; mmPi7.k = 32; mmPi7.cmatrixInitVal = true;
            MmadParams mmPa7{}; mmPa7.m = static_cast<uint16_t>(ms7); mmPa7.n = 32; mmPa7.k = 32; mmPa7.cmatrixInitVal = false;
            Mmad(l0c[0U],        l0a_h[0U],    l0b_h[0U], mmPi7);
            Mmad(l0c[ms7 * 32U], l0a_h[8192U], l0b_h[0U], mmPi7);
            SetFlag<HardEvent::M_MTE1>(0); WaitFlag<HardEvent::M_MTE1>(0);
            LoadP32GroupL0A(l0a_h[0U],    l1Lo, 0U, nr7);
            LoadP32GroupL0A(l0a_h[8192U], l1Lo, 1U, nr7);
            SetFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::MTE1_M>(0);
            Mmad(l0c[0U],        l0a_h[0U],    l0b_h[0U], mmPa7);
            Mmad(l0c[ms7 * 32U], l0a_h[8192U], l0b_h[0U], mmPa7);
            SetFlag<HardEvent::M_FIX>(0); SetFlag<HardEvent::M_MTE1>(0);
            WaitFlag<HardEvent::M_FIX>(0); WaitFlag<HardEvent::M_MTE1>(0);
            RawFixGm(outGm, bOff + static_cast<uint64_t>(y7) * ROW_C64_F, l0c[0U], 64, static_cast<uint16_t>(ms7), 64, static_cast<uint16_t>(ms7), 0);
            SetFlag<HardEvent::FIX_M>(0); WaitFlag<HardEvent::FIX_M>(0);
          }
        }
        bool l0cInBusy = false, l0bBusy = false;
        for (uint32_t g = 0U; g < l1Groups; ++g) {
          const uint32_t y0 = yStart + g * 8U;
          if (l0bBusy) { WaitFlag<HardEvent::M_MTE1>(0); l0bBusy = false; }
          LoadB32_F32_Dyn(l0b_f, l1All_f[g * 16384U], 512U);
          SetFlag<HardEvent::MTE1_M>(0);
          if (l0cInBusy) { WaitFlag<HardEvent::FIX_M>(0); l0cInBusy = false; }
          MmadParams mm5b{}; mm5b.m = 32; mm5b.n = 512; mm5b.k = 32; mm5b.cmatrixInitVal = true; mm5b.unitFlag = 3;
          WaitFlag<HardEvent::MTE1_M>(0);
          Mmad(l0c[0U], l0aH32_5b, l0b_f, mm5b);
          SetFlag<HardEvent::M_MTE1>(0);
          FinishPass5BGroupFromL0C(outGm, bOff, y0, 8U, l0cOutBusy,
                                   l1Hi, l1Lo, l1P32Int, l0a_h, l0aNegI32, l0b_h, l0c);
          l0cInBusy = true;
          l0bBusy = true;
        }
        if (l0bBusy) WaitFlag<HardEvent::M_MTE1>(0);
        if (l0cInBusy) WaitFlag<HardEvent::FIX_M>(0);
        if (l0cOutBusy) WaitFlag<HardEvent::FIX_M>(1);
        PipeBarrier<PIPE_ALL>();
      }
    }
  }

  // =========================================================================
  // AIC Main Entry
  // =========================================================================
  template <int = 0>
  __aicore__ __attribute__((noinline)) void RunCube(
    GM_ADDR fieldAddr, GM_ADDR outAddr, GM_ADDR tilingAddr,
    uint32_t group, uint32_t B, uint32_t blocks) {
    SetHF32Mode(false);
    SetLoadDataBoundary(0U);
    SetLoadDataPaddingValue(0.0f);
    set_nd_para(1ULL);

    GlobalTensor<float> fieldBpGm, outGm, tblF32;
    GlobalTensor<half> tblF16;
    fieldBpGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fieldAddr + BPGM_OFFSET),
                              static_cast<uint64_t>(B) * PLANE_B);
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(outAddr), static_cast<uint64_t>(B) * PLANE_B);
    tblF32.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(tilingAddr + sizeof(FusedPropStepTilingHeader)),
                           PAYLOAD_WORDS);
    tblF16.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(tilingAddr + sizeof(FusedPropStepTilingHeader)),
                           PAYLOAD_WORDS * 2U);

    LocalTensor<float> l1All_f(TPosition::A1, 0U, 130048U);  // 508 KiB
    LocalTensor<half>  l1All_h = l1All_f.ReinterpretCast<half>();
    LocalTensor<float> l0a_f(TPosition::A2, 0U, 16384U);     // 64 KiB
    LocalTensor<half>  l0a_h = l0a_f.ReinterpretCast<half>();
    LocalTensor<float> l0b_f(TPosition::B2, 0U, 16384U);     // 64 KiB
    LocalTensor<half>  l0b_h = l0b_f.ReinterpretCast<half>();
    LocalTensor<float> l0c(TPosition::CO1, 0U, 32768U);      // 128 KiB

    // ---- PASS 1 (fires CrossCoreSetFlag<0, PIPE_FIX>(7U) at end!) ----
    Pass1OuterFwd(fieldBpGm, outGm, tblF32, tblF16, group, blocks, B,
                  l1All_f, l1All_h, l0a_f, l0a_h, l0b_f, l0b_h, l0c);

    // ---- Build 47 FP16 NZ weight matrices HIDDEN INSIDE Barrier 1! ----
    LocalTensor<half>  l1WHi     = l1All_h[0U];              // [0..96K)
    LocalTensor<half>  l1WLo     = l1All_h[49152U];          // [96K..192K)
    LocalTensor<float> l1MpCache = l1All_f[49152U];          // [192K..204K)
    LocalTensor<float> l1In      = l1All_f[52224U];          // [204K..332K)
    LocalTensor<half>  l1THi     = l1All_h[84992U * 2U];     // [332K..396K)
    LocalTensor<half>  l1TLo     = l1All_h[101376U * 2U];    // [396K..460K)

    LocalTensor<float> l0aFwdP0  = l0a_f[0U];                // [0..4K)
    LocalTensor<float> l0aFwdP1  = l0a_f[1024U];             // [4K..8K)
    LocalTensor<float> l0aFwdP2  = l0a_f[2048U];             // [8K..12K)
    LocalTensor<float> l0aInvP0  = l0a_f[3072U];             // [12K..16K)
    LocalTensor<float> l0aInvP1  = l0a_f[4096U];             // [16K..20K)
    LocalTensor<float> l0aInvP2  = l0a_f[5120U];             // [20K..24K)
    LocalTensor<half>  l0aNegI32 = l0a_h[12288U];            // [24K..26K)
    LocalTensor<half>  l0aBank0  = l0a_h[13312U];            // [26K..42K)
    LocalTensor<half>  l0aBank1  = l0a_h[21504U];            // [42K..58K)

    DataCopy(l1MpCache, tblF32[OFF_POS_I32], 1536U);
    SetFlag<HardEvent::MTE2_MTE1>(0); WaitFlag<HardEvent::MTE2_MTE1>(0);
    LoadW32_F32(l0aFwdP0, l1MpCache[0U]);
    LocalTensor<half> l1NegI32 = l1All_h[49152U * 2U + 2048U];
    LoadW32_F16_ZZ(l0aNegI32, l1NegI32);
    SetFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::MTE1_M>(0);

    BuildWeightFp16Tables(tblF32, l1WHi, l1WLo, l1In, l0aFwdP0, l0aNegI32, l0b_f, l0b_h, l0c);
    CrossCoreWaitFlag<0>(7U); // Barrier 1 complete!

    // ---- TRUE 2-SLAB-AHEAD SUPER-PIPELINED CENTER (ZERO WaitAIV inside Pass 2!) ----
    uint32_t myStart = 0U, myCount = 0U;
    GetRange(64U * B, group, blocks, myStart, myCount);
    uint32_t cachedFwdPg = 0xFFFFFFFFU;
    uint32_t cachedInvPg = 0xFFFFFFFFU;
    bool l0cBusy = false, l0bBusy = false;

    if (myCount > 0U) {
      uint32_t b0 = 0U, pg0 = 0U, q40 = 0U;
      DecodeCenterSlab(myStart, B, b0, pg0, q40);
      ReadCenterQuarterSlab(outGm, l1In, b0, pg0, q40);
      SetFlag<HardEvent::MTE2_MTE1>(0);

      uint32_t b1 = 0U, pg1 = 0U, q41 = 0U;
      if (myCount > 1U) DecodeCenterSlab(myStart + 1U, B, b1, pg1, q41);
      CenterQuarterSlab<false>(outGm, tblF32, b0, pg0, q40, cachedFwdPg,
                               myCount > 1U, b1, pg1, q41,
                               l0cBusy, l0bBusy,
                               l1WHi, l1WLo, l1MpCache, l1In, l1THi, l1TLo,
                               l0aFwdP0, l0aFwdP1, l0aFwdP2, l0aNegI32, l0aBank0, l0aBank1,
                               l0b_f, l0b_h, l0c);
      CrossCoreSetFlag<2, PIPE_FIX>(0U);

      if (myCount > 1U) {
        CenterQuarterSlab<false>(outGm, tblF32, b1, pg1, q41, cachedFwdPg,
                                 false, 0U, 0U, 0U,
                                 l0cBusy, l0bBusy,
                                 l1WHi, l1WLo, l1MpCache, l1In, l1THi, l1TLo,
                                 l0aFwdP0, l0aFwdP1, l0aFwdP2, l0aNegI32, l0aBank0, l0aBank1,
                                 l0b_f, l0b_h, l0c);
        CrossCoreSetFlag<2, PIPE_FIX>(1U);
      }

      CrossCoreWaitFlag<2>(2U);
      ReadCenterQuarterSlab(outGm, l1In, b0, pg0, q40);
      SetFlag<HardEvent::MTE2_MTE1>(0);

      for (uint32_t i = 0U; i < myCount; ++i) {
        uint32_t bC = 0U, pgC = 0U, q4C = 0U;
        DecodeCenterSlab(myStart + i, B, bC, pgC, q4C);

        uint32_t bF = 0U, pgF = 0U, q4F = 0U;
        const bool hasNextFwd = (i + 2U < myCount);
        if (hasNextFwd) DecodeCenterSlab(myStart + i + 2U, B, bF, pgF, q4F);
        CenterQuarterSlab<true>(outGm, tblF32, bC, pgC, q4C, cachedInvPg,
                                hasNextFwd, bF, pgF, q4F,
                                l0cBusy, l0bBusy,
                                l1WHi, l1WLo, l1MpCache, l1In, l1THi, l1TLo,
                                l0aInvP0, l0aInvP1, l0aInvP2, l0aNegI32, l0aBank0, l0aBank1,
                                l0b_f, l0b_h, l0c);

        if (hasNextFwd) {
          CenterQuarterSlab<false>(outGm, tblF32, bF, pgF, q4F, cachedFwdPg,
                                   false, 0U, 0U, 0U,
                                   l0cBusy, l0bBusy,
                                   l1WHi, l1WLo, l1MpCache, l1In, l1THi, l1TLo,
                                   l0aFwdP0, l0aFwdP1, l0aFwdP2, l0aNegI32, l0aBank0, l0aBank1,
                                   l0b_f, l0b_h, l0c);
          CrossCoreSetFlag<2, PIPE_FIX>(static_cast<uint16_t>((i + 2U) & 1U));
        }

        if (i + 1U < myCount) {
          uint32_t bN = 0U, pgN = 0U, q4N = 0U;
          DecodeCenterSlab(myStart + i + 1U, B, bN, pgN, q4N);
          CrossCoreWaitFlag<2>(static_cast<uint16_t>(2U + ((i + 1U) & 1U)));
          ReadCenterQuarterSlab(outGm, l1In, bN, pgN, q4N);
          SetFlag<HardEvent::MTE2_MTE1>(0);
        }
      }

      if (l0bBusy) WaitFlag<HardEvent::M_MTE1>(2);
      if (l0cBusy) {
        WaitFlag<HardEvent::FIX_M>(0);
        WaitFlag<HardEvent::FIX_M>(1);
      }
    }

    // ---- Barrier 2 || Load Pass 5A weight (H32_5a -> L0A[58K..62K)) ----
    CrossCoreSetFlag<0, PIPE_FIX>(7U);
    PipeBarrier<PIPE_ALL>();
    LocalTensor<float> l0aH32_5a = l0a_f[14848U]; // [58K..62K)
    DataCopy(l1All_f[0U], tblF32[OFF_H32_5A_F32], 1024U);
    SetFlag<HardEvent::MTE2_MTE1>(0); WaitFlag<HardEvent::MTE2_MTE1>(0);
    LoadW32_F32(l0aH32_5a, l1All_f[0U]);
    SetFlag<HardEvent::MTE1_MTE2>(0); SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_MTE2>(0); WaitFlag<HardEvent::MTE1_M>(0);
    CrossCoreWaitFlag<0>(7U);

    // ---- PASS 5A: Pure FP32 Inv Outer-Y ----
    Pass5AOuterY(outGm, group, blocks, B, l1All_f, l0aH32_5a, l0b_f, l0c);

    // ---- Barrier 3 || Load Pass 5B weights (H32_5b, -I_32, P_32) ----
    CrossCoreSetFlag<0, PIPE_FIX>(7U);
    PipeBarrier<PIPE_ALL>();
    LocalTensor<half>  l1P32Int  = l1All_h[129536U * 2U]; // [506K..508K)
    LocalTensor<float> l0aH32_5b = l0a_f[14848U];         // [58K..62K)
    LocalTensor<half>  l0aNeg5B  = l0a_h[31744U];         // [62K..64K)
    DataCopy(l1All_f[0U],    tblF32[OFF_H32_5B_F32], 1024U);
    DataCopy(l1All_h[2048U], tblF16[OFF_NEG_I32 * 2U], 1024U);
    DataCopy(l1P32Int,       tblF16[OFF_P32_INT * 2U], 1024U);
    SetFlag<HardEvent::MTE2_MTE1>(0); WaitFlag<HardEvent::MTE2_MTE1>(0);
    LoadW32_F32(l0aH32_5b, l1All_f[0U]);
    LoadW32_F16_ZZ(l0aNeg5B, l1All_h[2048U]);
    SetFlag<HardEvent::MTE1_MTE2>(0); SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_MTE2>(0); WaitFlag<HardEvent::MTE1_M>(0);
    CrossCoreWaitFlag<0>(7U);

    // ---- PASS 5B: Pure FP32 Inv Outer-X + 22-bit P_32 -> 1-Call 64 KiB RawFixGm ----
    Pass5BOuterX(outGm, group, blocks, B, l1All_f, l1All_h,
                 l0aH32_5b, l0a_h, l0aNeg5B, l0b_f, l0b_h, l0c, l1P32Int);
    PipeBarrier<PIPE_ALL>();
  }

  // =========================================================================
  // AIV Side: Pass 3 — Dual-Bank UB-Resident h + 4-Row DB DMA + VMla Quartet Filter
  // =========================================================================
  __aicore__ inline void VMask64() {
    set_mask_norm();
    set_vector_mask(0, 0xFFFFFFFFFFFFFFFFULL);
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

  __aicore__ inline void MirCols256(
    const LocalTensor<float> &dst, const LocalTensor<float> &src, uint32_t nRows,
    bool hasQg0, const LocalTensor<uint32_t> &idxMirC0) {
    set_vector_mask(0, 0xFFFFFFFFULL);
    Copy<float, false>(dst[0U],  src[32U], 32ULL, static_cast<uint8_t>(nRows * 4U), CopyRepeatParams{1, 1, 8, 8});
    Copy<float, false>(dst[32U], src[0U],  32ULL, static_cast<uint8_t>(nRows * 4U), CopyRepeatParams{1, 1, 8, 8});
    if (hasQg0) {
      PipeBarrier<PIPE_V>();
      for (uint32_t r = 0U; r < nRows; ++r) {
        Gather(dst[r * 256U], src[r * 256U], idxMirC0, 0U, 64U, 1, 8);
      }
    }
    VMask64();
    PipeBarrier<PIPE_V>();
  }

  __aicore__ inline void MirCols256x4(
    const LocalTensor<float> &d0, const LocalTensor<float> &s0,
    const LocalTensor<float> &d1, const LocalTensor<float> &s1,
    const LocalTensor<float> &d2, const LocalTensor<float> &s2,
    const LocalTensor<float> &d3, const LocalTensor<float> &s3,
    uint32_t nRows, bool hasQg0, const LocalTensor<uint32_t> &idxMirC0) {
    const uint8_t reps = static_cast<uint8_t>(nRows * 4U);
    set_vector_mask(0, 0xFFFFFFFFULL);
    Copy<float, false>(d0[0U],  s0[32U], 32ULL, reps, CopyRepeatParams{1, 1, 8, 8});
    Copy<float, false>(d0[32U], s0[0U],  32ULL, reps, CopyRepeatParams{1, 1, 8, 8});
    Copy<float, false>(d1[0U],  s1[32U], 32ULL, reps, CopyRepeatParams{1, 1, 8, 8});
    Copy<float, false>(d1[32U], s1[0U],  32ULL, reps, CopyRepeatParams{1, 1, 8, 8});
    Copy<float, false>(d2[0U],  s2[32U], 32ULL, reps, CopyRepeatParams{1, 1, 8, 8});
    Copy<float, false>(d2[32U], s2[0U],  32ULL, reps, CopyRepeatParams{1, 1, 8, 8});
    Copy<float, false>(d3[0U],  s3[32U], 32ULL, reps, CopyRepeatParams{1, 1, 8, 8});
    Copy<float, false>(d3[32U], s3[0U],  32ULL, reps, CopyRepeatParams{1, 1, 8, 8});
    if (hasQg0) {
      PipeBarrier<PIPE_V>();
      for (uint32_t r = 0U; r < nRows; ++r) {
        const uint32_t off = r * 256U;
        Gather(d0[off], s0[off], idxMirC0, 0U, 64U, 1, 8);
        Gather(d1[off], s1[off], idxMirC0, 0U, 64U, 1, 8);
        Gather(d2[off], s2[off], idxMirC0, 0U, 64U, 1, 8);
        Gather(d3[off], s3[off], idxMirC0, 0U, 64U, 1, 8);
      }
    }
    VMask64();
    PipeBarrier<PIPE_V>();
  }

  // BG-staggered Quartet Filter for nRows <= 4 (sc stride = 1088 = 1024 + 64!)
  __aicore__ inline void FilterQuartetChunkClean(
    const LocalTensor<float> &Ap, const LocalTensor<float> &Am,
    const LocalTensor<float> &Bp, const LocalTensor<float> &Bm,
    const LocalTensor<float> &hrp, const LocalTensor<float> &hip,
    const LocalTensor<float> &hrm, const LocalTensor<float> &him,
    const LocalTensor<float> &sc, uint32_t nRows, bool hasQg0,
    const LocalTensor<uint32_t> &idxMirC0) {
    const uint32_t n = nRows * 256U;
    LocalTensor<float> s0 = sc[0U];
    LocalTensor<float> s1 = sc[1088U];
    LocalTensor<float> s2 = sc[2176U];
    LocalTensor<float> s3 = sc[3264U];
    LocalTensor<float> s4 = sc[4352U];
    LocalTensor<float> s5 = sc[5440U];

    // 1. Column mirrors: s0=Apm, s1=Amm, s2=Bpm, s3=Bmm
    MirCols256x4(s0, Ap, s1, Am, s2, Bp, s3, Bm, nRows, hasQg0, idxMirC0);

    // 2. Forward Hartley -> Complex DFT
    VAdd(s4, s0, Am, n); VSub(s5, Bp, s3, n);
    PipeBarrier<PIPE_V>();
    VAdd(s4, s4, s5, n); // s4 = Zrp
    VSub(Am, Am, s0, n);
    VAdd(s3, s3, Bp, n);
    PipeBarrier<PIPE_V>();
    VSub(s0, Ap, s1, n);
    VAdd(s5, s2, Bm, n);
    VSub(Bp, s3, Am, n); // Bp = Zim
    PipeBarrier<PIPE_V>();
    VSub(s5, s5, s0, n); // s5 = Zip
    VAdd(s3, s1, Ap, n);
    VSub(Am, Bm, s2, n);
    PipeBarrier<PIPE_V>();
    VAdd(Ap, s3, Am, n); // Ap = Zrm
    PipeBarrier<PIPE_V>();

    // 3. Complex multiply by h using VMla (100% disjoint R/W sets, saves 2 VAdds + 1 barrier!)
    VMul(s0, s4, hrp, n); VMul(Am, s5, hip, n);
    VMul(s1, s4, hip, n);
    VMul(s2, Ap, hrm, n); VMul(Bm, Bp, him, n);
    VMul(s3, Ap, him, n);
    PipeBarrier<PIPE_V>();
    VSub(s0, s0, Am, n);  // s0 = Zfrp
    VMla(s1, s5, hrp, n); // s1 = Zfip
    VSub(s2, s2, Bm, n);  // s2 = Zfrm
    VMla(s3, Bp, hrm, n); // s3 = Zfim
    PipeBarrier<PIPE_V>();

    // 4. Column mirrors of filtered Zf: s4=Zfrpm, s5=Zfrmm, Am=Zfipm, Bm=Zfimm
    MirCols256x4(s4, s0, s5, s2, Am, s1, Bm, s3, nRows, hasQg0, idxMirC0);

    // 5. Inverse Complex DFT -> Filtered 2D Hartley
    VAdd(Ap, s4, s2, n); VSub(Bp, s1, Bm, n);
    PipeBarrier<PIPE_V>();
    VSub(Ap, Ap, Bp, n); // Ap = Hxp
    VSub(s4, s2, s4, n);
    PipeBarrier<PIPE_V>();
    VAdd(Bp, Am, s3, n);
    VSub(s2, s0, s5, n);
    PipeBarrier<PIPE_V>();
    VAdd(Bp, Bp, s2, n); // Bp = Hyp
    VAdd(s0, s5, s0, n);
    VSub(s3, s3, Am, n);
    VAdd(s1, Bm, s1, n);
    PipeBarrier<PIPE_V>();
    VSub(Am, s0, s3, n); // Am = Hxm
    VAdd(Bm, s1, s4, n); // Bm = Hym
    PipeBarrier<PIPE_V>();
  }

  __aicore__ inline void FilterSelfMirrorRow(
    const LocalTensor<float> &Ap, const LocalTensor<float> &Bp,
    const LocalTensor<float> &hrp, const LocalTensor<float> &hip,
    const LocalTensor<float> &sc, bool hasQg0, const LocalTensor<uint32_t> &idxMirC0) {
    constexpr uint32_t n = 256U;
    LocalTensor<float> s0 = sc[0U], s1 = sc[320U], s2 = sc[640U], s3 = sc[960U], s4 = sc[1280U], s5 = sc[1600U];
    MirCols256(s0, Ap, 1U, hasQg0, idxMirC0);
    MirCols256(s2, Bp, 1U, hasQg0, idxMirC0);
    VAdd(s4, s0, Ap, n); VSub(s5, Bp, s2, n);
    VAdd(s1, s2, Bp, n); VSub(s3, Ap, s0, n);
    PipeBarrier<PIPE_V>();
    VAdd(s4, s4, s5, n);
    VSub(s1, s1, s3, n);
    PipeBarrier<PIPE_V>();
    VMul(s0, s4, hrp, n); VMul(s2, s1, hip, n);
    VMul(s3, s4, hip, n);
    PipeBarrier<PIPE_V>();
    VSub(s0, s0, s2, n);
    VMla(s3, s1, hrp, n);
    PipeBarrier<PIPE_V>();
    MirCols256(s2, s0, 1U, hasQg0, idxMirC0);
    MirCols256(s5, s3, 1U, hasQg0, idxMirC0);
    VAdd(s4, s2, s0, n); VSub(s1, s3, s5, n);
    VAdd(Ap, s5, s3, n); VSub(Bp, s0, s2, n);
    PipeBarrier<PIPE_V>();
    VAdd(Bp, Ap, Bp, n);
    VSub(Ap, s4, s1, n);
    PipeBarrier<PIPE_V>();
  }

  __aicore__ inline uint32_t GetHRowU(uint32_t pg, uint32_t sub, uint32_t rLoc) {
    if (pg >= 1U) {
      const uint32_t half = rLoc >> 4U;
      const uint32_t rl   = (sub << 4U) + (rLoc & 15U);
      return (half == 0U) ? (32U * rl + pg) : (32U * (31U - rl) + (32U - pg));
    }
    if (sub == 0U) {
      if (rLoc == 0U) return 0U;
      if (rLoc < 16U) return 32U * rLoc;
      if (rLoc == 16U) return 512U;
      return 32U * (48U - rLoc);
    }
    return (rLoc < 16U) ? (32U * rLoc + 16U) : (32U * (47U - rLoc) + 16U);
  }

  // Incremental BuildHSubRows: builds rows [rBegin, rEnd) (rBegin, rEnd multiples of 8, <= 32)
  __aicore__ inline void BuildHSubRows(
    const GlobalTensor<float> &hGm, uint64_t hbOff,
    uint32_t pg, uint32_t sub, float scaleH,
    const LocalTensor<float> &hBank,
    const LocalTensor<float> &sc, const LocalTensor<uint32_t> &idxSub,
    uint32_t rBegin, uint32_t rEnd) {
    if (rBegin >= rEnd) return;
    LocalTensor<float> hReTop = hBank[0U];
    LocalTensor<float> hReBot = hBank[4096U];
    LocalTensor<float> hImTop = hBank[8192U];
    LocalTensor<float> hImBot = hBank[12288U];
    LocalTensor<float> hRow0  = sc[0U];
    LocalTensor<float> hRow1  = sc[2112U];

    SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);
    DataCopy(hRow0, hGm[hbOff + static_cast<uint64_t>(GetHRowU(pg, sub, rBegin)) * ROW_C64_F], ROW_C64_F);
    SetFlag<HardEvent::MTE2_V>(0);

    const uint32_t count = rEnd - rBegin;
    #pragma nounroll
    for (uint32_t idx = 0U; idx < count; ++idx) {
      const uint32_t r = rBegin + idx;
      const uint32_t bank = idx & 1U;
      const uint32_t nextBank = bank ^ 1U;
      if (idx + 1U < count) {
        if (idx >= 1U) WaitFlag<HardEvent::V_MTE2>(nextBank);
        DataCopy(nextBank ? hRow1 : hRow0,
                 hGm[hbOff + static_cast<uint64_t>(GetHRowU(pg, sub, r + 1U)) * ROW_C64_F], ROW_C64_F);
        SetFlag<HardEvent::MTE2_V>(nextBank);
      }
      WaitFlag<HardEvent::MTE2_V>(bank);
      LocalTensor<float> curRow = bank ? hRow1 : hRow0;
      const uint32_t locOff = (r & 15U) * 256U;
      if (r < 16U) {
        Gather(hReTop[locOff], curRow, idxSub, 0U, 64U, 4, 8);
        Gather(hImTop[locOff], curRow, idxSub, 4U, 64U, 4, 8);
      } else {
        Gather(hReBot[locOff], curRow, idxSub, 0U, 64U, 4, 8);
        Gather(hImBot[locOff], curRow, idxSub, 4U, 64U, 4, 8);
      }
      SetFlag<HardEvent::V_MTE2>(bank);
    }
    WaitFlag<HardEvent::V_MTE2>(0);
    if (count > 1U) WaitFlag<HardEvent::V_MTE2>(1);
    VMask64();
    PipeBarrier<PIPE_V>();

    // Scale newly built rows
    const uint32_t topEnd = (rEnd < 16U) ? rEnd : 16U;
    if (rBegin < topEnd) {
      const uint32_t off = rBegin * 256U;
      const uint32_t len = (topEnd - rBegin) * 256U;
      VMuls(hReTop[off], hReTop[off], scaleH, len);
      VMuls(hImTop[off], hImTop[off], scaleH, len);
    }
    const uint32_t botBeg = (rBegin > 16U) ? rBegin : 16U;
    if (botBeg < rEnd) {
      const uint32_t off = (botBeg - 16U) * 256U;
      const uint32_t len = (rEnd - botBeg) * 256U;
      VMuls(hReBot[off], hReBot[off], scaleH, len);
      VMuls(hImBot[off], hImBot[off], scaleH, len);
    }
    PipeBarrier<PIPE_V>();
  }

  template <int = 0>
  __aicore__ __attribute__((noinline)) void RunVec(
    GM_ADDR hAddr, GM_ADDR outAddr, GM_ADDR tilingAddr,
    uint32_t group, uint32_t sub, uint32_t blocks, uint32_t B, uint32_t Bh, uint32_t norm) {
    uint32_t myStart = 0U, myCount = 0U;
    GetRange(64U * B, group, blocks, myStart, myCount);
    if (myCount == 0U) return;

    GlobalTensor<float> hGm, outGm;
    GlobalTensor<uint32_t> idxAllGm;
    hGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(hAddr), static_cast<uint64_t>(Bh) * PLANE_B);
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(outAddr), static_cast<uint64_t>(B) * PLANE_B);
    idxAllGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(tilingAddr + sizeof(FusedPropStepTilingHeader)) + OFF_AIV_IDX, 1024U);

    // UB Map (48,832 floats = 190.75 KiB <= 191.0 KiB):
    //   hBank0 [0     .. 16383] (64 KiB: hReTop, hReBot, hImTop, hImBot)
    //   hBank1 [16384 .. 32767] (64 KiB: double-buffered next (pq, hb)!)
    //   out0   [32768 .. 36991] (4-row BG-staggered: ReT=32768, ReB=33856, ImT=34880, ImB=35968)
    //   out1   [36992 .. 41215] (4-row BG-staggered: ReT=36992, ReB=38080, ImT=39104, ImB=40192)
    //   sc     [41280 .. 47743] (6 x 1024 with 64f stagger -> 6,464 f, also overlays BuildH 4,160 f!)
    //   idxAll [47744 .. 48767] (1,024 u32), idxMirC0 [48768 .. 48831] (64 u32)
    LocalTensor<float> ub(TPosition::VECCALC, 0U, 48832U);
    LocalTensor<float> hBank0 = ub[0U];
    LocalTensor<float> hBank1 = ub[16384U];
    LocalTensor<float> o0ReT = ub[32768U], o0ReB = ub[33856U], o0ImT = ub[34880U], o0ImB = ub[35968U];
    LocalTensor<float> o1ReT = ub[36992U], o1ReB = ub[38080U], o1ImT = ub[39104U], o1ImB = ub[40192U];
    LocalTensor<float> sc = ub[41280U];
    LocalTensor<uint32_t> idxAll   = ub[47744U].ReinterpretCast<uint32_t>();
    LocalTensor<uint32_t> idxMirC0 = ub[48768U].ReinterpretCast<uint32_t>();

    DataCopy(idxAll, idxAllGm, 1024U);
    idxMirC0.SetValue(0U, 0U);
    idxMirC0.SetValue(16U, 16U * 4U);
    for (uint32_t i = 1U; i < 16U; ++i) {
      idxMirC0.SetValue(i, (16U + i) * 4U);
      idxMirC0.SetValue(16U + i, i * 4U);
    }
    for (uint32_t i = 0U; i < 16U; ++i) {
      idxMirC0.SetValue(32U + i, (48U + i) * 4U);
      idxMirC0.SetValue(48U + i, (32U + i) * 4U);
    }
    SetFlag<HardEvent::S_V>(0); WaitFlag<HardEvent::S_V>(0);
    SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
    VMask64();

    const float g3 = (norm != 0U) ? (1.0f / 64.0f) : 4.0f;
    const float scaleH = 0.25f * g3;
    const DataCopyParams dcIn4{4, 16, 112, 16};
    const DataCopyParams dcOut4{4, 16, 16, 112};

    uint32_t bankPq[2]   = {0xFFFFFFFFU, 0xFFFFFFFFU};
    uint32_t bankHb[2]   = {0xFFFFFFFFU, 0xFFFFFFFFU};
    uint32_t bankRows[2] = {0U, 0U};

    // Pre-build FIRST TWO distinct (pq, hb) during AIC Pass 1 (100% FREE!)
    {
      const uint32_t pq0 = myStart / B;
      const uint32_t b0  = myStart - pq0 * B;
      const uint32_t hb0 = (Bh == 1U) ? 0U : b0;
      BuildHSubRows(hGm, static_cast<uint64_t>(hb0) * PLANE_B, pq0 >> 2U, sub, scaleH,
                    hBank0, sc, idxAll[(pq0 & 3U) * 256U], 0U, 32U);
      bankPq[0] = pq0; bankHb[0] = hb0; bankRows[0] = 32U;

      for (uint32_t j = 1U; j < myCount; ++j) {
        const uint32_t tj  = myStart + j;
        const uint32_t pqj = tj / B;
        const uint32_t bj  = tj - pqj * B;
        const uint32_t hbj = (Bh == 1U) ? 0U : bj;
        if (pqj != pq0 || hbj != hb0) {
          BuildHSubRows(hGm, static_cast<uint64_t>(hbj) * PLANE_B, pqj >> 2U, sub, scaleH,
                        hBank1, sc, idxAll[(pqj & 3U) * 256U], 0U, 32U);
          bankPq[1] = pqj; bankHb[1] = hbj; bankRows[1] = 32U;
          break;
        }
      }
    }

    uint32_t lastBank = 0U;
    bool out0Busy = false, out1Busy = false;

    for (uint32_t i = 0U; i < myCount; ++i) {
      const uint32_t ti = myStart + i;
      const uint32_t pq = ti / B;
      const uint32_t b  = ti - pq * B;
      const uint32_t pg = pq >> 2U;
      const uint32_t q4 = pq & 3U;
      const uint32_t hb = (Bh == 1U) ? 0U : b;

      uint32_t useBank = lastBank ^ 1U;
      if (bankPq[0] == pq && bankHb[0] == hb)      useBank = 0U;
      else if (bankPq[1] == pq && bankHb[1] == hb) useBank = 1U;
      else { bankPq[useBank] = pq; bankHb[useBank] = hb; bankRows[useBank] = 0U; }

      const LocalTensor<float> &curH = useBank ? hBank1 : hBank0;
      if (bankRows[useBank] < 32U) {
        BuildHSubRows(hGm, static_cast<uint64_t>(hb) * PLANE_B, pg, sub, scaleH,
                      curH, sc, idxAll[q4 * 256U], bankRows[useBank], 32U);
        bankRows[useBank] = 32U;
      }
      lastBank = useBank;

      CrossCoreWaitFlag<2>(static_cast<uint16_t>(i & 1U));

      const uint64_t slabRe = static_cast<uint64_t>(b) * PLANE_B + static_cast<uint64_t>(pg * 64U) * ROW_R;
      const uint64_t slabIm = slabRe + PLANE_R;
      const uint32_t col0 = q4 * 128U;
      const uint32_t col1 = 512U + col0;
      const uint32_t rTop = (pg >= 1U) ? (sub * 16U)       : (sub * 32U);
      const uint32_t rBot = (pg >= 1U) ? (32U + sub * 16U) : (sub * 32U + 16U);
      const bool hasQg0 = (q4 == 0U);

      LocalTensor<float> hReTop = curH[0U];
      LocalTensor<float> hReBot = curH[4096U];
      LocalTensor<float> hImTop = curH[8192U];
      LocalTensor<float> hImBot = curH[12288U];

      // 4-Row Double-Buffered MTE2 || V || MTE3 across ch = 0..3!
      if (out0Busy) { WaitFlag<HardEvent::MTE3_MTE2>(0); out0Busy = false; }
      DataCopy(o0ReT[0U],   outGm[slabRe + static_cast<uint64_t>(rTop) * ROW_R + col0], dcIn4);
      DataCopy(o0ReT[128U], outGm[slabRe + static_cast<uint64_t>(rTop) * ROW_R + col1], dcIn4);
      DataCopy(o0ReB[0U],   outGm[slabRe + static_cast<uint64_t>(rBot) * ROW_R + col0], dcIn4);
      DataCopy(o0ReB[128U], outGm[slabRe + static_cast<uint64_t>(rBot) * ROW_R + col1], dcIn4);
      DataCopy(o0ImT[0U],   outGm[slabIm + static_cast<uint64_t>(rTop) * ROW_R + col0], dcIn4);
      DataCopy(o0ImT[128U], outGm[slabIm + static_cast<uint64_t>(rTop) * ROW_R + col1], dcIn4);
      DataCopy(o0ImB[0U],   outGm[slabIm + static_cast<uint64_t>(rBot) * ROW_R + col0], dcIn4);
      DataCopy(o0ImB[128U], outGm[slabIm + static_cast<uint64_t>(rBot) * ROW_R + col1], dcIn4);
      SetFlag<HardEvent::MTE2_V>(0);

      for (uint32_t ch = 0U; ch < 4U; ++ch) {
        const uint32_t bk = ch & 1U;
        const uint32_t nbk = bk ^ 1U;
        if (ch + 1U < 4U) {
          const uint32_t nrOff = (ch + 1U) * 4U;
          if ((nbk == 0U && out0Busy) || (nbk == 1U && out1Busy)) {
            WaitFlag<HardEvent::MTE3_MTE2>(nbk);
            if (nbk == 0U) out0Busy = false; else out1Busy = false;
          }
          const LocalTensor<float> &nReT = nbk ? o1ReT : o0ReT;
          const LocalTensor<float> &nReB = nbk ? o1ReB : o0ReB;
          const LocalTensor<float> &nImT = nbk ? o1ImT : o0ImT;
          const LocalTensor<float> &nImB = nbk ? o1ImB : o0ImB;
          DataCopy(nReT[0U],   outGm[slabRe + static_cast<uint64_t>(rTop + nrOff) * ROW_R + col0], dcIn4);
          DataCopy(nReT[128U], outGm[slabRe + static_cast<uint64_t>(rTop + nrOff) * ROW_R + col1], dcIn4);
          DataCopy(nReB[0U],   outGm[slabRe + static_cast<uint64_t>(rBot + nrOff) * ROW_R + col0], dcIn4);
          DataCopy(nReB[128U], outGm[slabRe + static_cast<uint64_t>(rBot + nrOff) * ROW_R + col1], dcIn4);
          DataCopy(nImT[0U],   outGm[slabIm + static_cast<uint64_t>(rTop + nrOff) * ROW_R + col0], dcIn4);
          DataCopy(nImT[128U], outGm[slabIm + static_cast<uint64_t>(rTop + nrOff) * ROW_R + col1], dcIn4);
          DataCopy(nImB[0U],   outGm[slabIm + static_cast<uint64_t>(rBot + nrOff) * ROW_R + col0], dcIn4);
          DataCopy(nImB[128U], outGm[slabIm + static_cast<uint64_t>(rBot + nrOff) * ROW_R + col1], dcIn4);
          SetFlag<HardEvent::MTE2_V>(nbk);
        }

        const LocalTensor<float> &cReT = bk ? o1ReT : o0ReT;
        const LocalTensor<float> &cReB = bk ? o1ReB : o0ReB;
        const LocalTensor<float> &cImT = bk ? o1ImT : o0ImT;
        const LocalTensor<float> &cImB = bk ? o1ImB : o0ImB;
        const uint32_t hOff = ch * 1024U;
        const uint32_t rOff = ch * 4U;

        WaitFlag<HardEvent::MTE2_V>(bk);
        if (ch == 0U && pg == 0U && sub == 0U) {
          FilterSelfMirrorRow(cReT[0U], cImT[0U], hReTop[0U], hImTop[0U], sc, hasQg0, idxMirC0);
          FilterSelfMirrorRow(cReB[0U], cImB[0U], hReBot[0U], hImBot[0U], sc, hasQg0, idxMirC0);
          FilterQuartetChunkClean(cReT[256U], cReB[256U], cImT[256U], cImB[256U],
                                  hReTop[256U], hImTop[256U], hReBot[256U], hImBot[256U],
                                  sc, 3U, hasQg0, idxMirC0);
        } else {
          FilterQuartetChunkClean(cReT[0U], cReB[0U], cImT[0U], cImB[0U],
                                  hReTop[hOff], hImTop[hOff], hReBot[hOff], hImBot[hOff],
                                  sc, 4U, hasQg0, idxMirC0);
        }
        SetFlag<HardEvent::V_MTE3>(bk);

        WaitFlag<HardEvent::V_MTE3>(bk);
        DataCopy(outGm[slabRe + static_cast<uint64_t>(rTop + rOff) * ROW_R + col0], cReT[0U],   dcOut4);
        DataCopy(outGm[slabRe + static_cast<uint64_t>(rTop + rOff) * ROW_R + col1], cReT[128U], dcOut4);
        DataCopy(outGm[slabRe + static_cast<uint64_t>(rBot + rOff) * ROW_R + col0], cReB[0U],   dcOut4);
        DataCopy(outGm[slabRe + static_cast<uint64_t>(rBot + rOff) * ROW_R + col1], cReB[128U], dcOut4);
        DataCopy(outGm[slabIm + static_cast<uint64_t>(rTop + rOff) * ROW_R + col0], cImT[0U],   dcOut4);
        DataCopy(outGm[slabIm + static_cast<uint64_t>(rTop + rOff) * ROW_R + col1], cImT[128U], dcOut4);
        DataCopy(outGm[slabIm + static_cast<uint64_t>(rBot + rOff) * ROW_R + col0], cImB[0U],   dcOut4);
        DataCopy(outGm[slabIm + static_cast<uint64_t>(rBot + rOff) * ROW_R + col1], cImB[128U], dcOut4);
        if (ch == 3U) {
          CrossCoreSetFlag<2, PIPE_MTE3>(static_cast<uint16_t>(2U + (i & 1U)));
        }
        SetFlag<HardEvent::MTE3_MTE2>(bk);
        if (bk == 0U) out0Busy = true; else out1Busy = true;
      }

      // Incremental 8-row prefetch of NEXT distinct (pq, hb) into idle hBank while AIC is busy!
      const uint32_t otherBank = useBank ^ 1U;
      for (uint32_t j = i + 1U; j < myCount; ++j) {
        const uint32_t tj  = myStart + j;
        const uint32_t pqj = tj / B;
        const uint32_t bj  = tj - pqj * B;
        const uint32_t hbj = (Bh == 1U) ? 0U : bj;
        if (pqj != pq || hbj != hb) {
          if (bankPq[otherBank] != pqj || bankHb[otherBank] != hbj) {
            bankPq[otherBank] = pqj;
            bankHb[otherBank] = hbj;
            bankRows[otherBank] = 0U;
          }
          if (bankRows[otherBank] < 32U) {
            const uint32_t rNext = (bankRows[otherBank] + 8U <= 32U) ? (bankRows[otherBank] + 8U) : 32U;
            BuildHSubRows(hGm, static_cast<uint64_t>(hbj) * PLANE_B, pqj >> 2U, sub, scaleH,
                          otherBank ? hBank1 : hBank0, sc, idxAll[(pqj & 3U) * 256U],
                          bankRows[otherBank], rNext);
            bankRows[otherBank] = rNext;
          }
          break;
        }
      }
    }

    if (out0Busy) WaitFlag<HardEvent::MTE3_MTE2>(0);
    if (out1Busy) WaitFlag<HardEvent::MTE3_MTE2>(1);
    PipeBarrier<PIPE_ALL>();
  }
};

}  // namespace fps_c64_1024_f32
