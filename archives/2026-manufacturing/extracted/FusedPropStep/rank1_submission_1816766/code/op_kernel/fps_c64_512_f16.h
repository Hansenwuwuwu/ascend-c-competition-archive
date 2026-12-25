#pragma once
// KERNEL_PATH = 24 (MIX_AIC_1_2, DTYPE_MODE = 2, 0 B WS):
// v13 5-Pass All-Cube 68/96 MiB mSize=4 Dual-Bank Engine:
//   Pass 1 (AIC): Direct _BPGM FP32 -> 2-Half Pipelined P_deint_F32 + Dual-Bank Outer16 Fwd (8xFixL1(m=4)) -> q_perm bufGm
//   Pass 2/3/4:   Depth-2 Overlapped Dual-Bank Hoisted-LoadData Center32 (W32_lo[p%4!=0]) || 4-TransData q_perm AIV MulH
//   Pass 5 (AIC): Balanced 3-Wave Dual-Bank Outer16 Inv (8xFixL1(m=4)) + Hoisted 4-Panel P_int -> 512B-aligned FP32 outF

#include "kernel_operator.h"
#include "fused_prop_step_tiling.h"

namespace fps_c64_512_f16 {
using namespace AscendC;

class KernelC64_512F16 {
public:
  static constexpr uint32_t N = 512U;
  static constexpr uint32_t PLANE = N * N;              // 262,144
  static constexpr uint32_t C64_PLANE_F = 2U * PLANE;   // 524,288 floats = 2 MiB
  static constexpr uint32_t FP16_PLANE_H = 2U * PLANE;  // 524,288 halfs  = 1 MiB
  static constexpr uint32_t I_STRIDE = 16384U;          // 32 * 512 halfs = 32 KiB
  static constexpr uint32_t OUT_ROW_STRIDE_F = 32768U;  // 32 * 1024 floats = 128 KiB
  static constexpr uint32_t MAX_WAVE_B = 16U;

  // Payload offsets in half elements (total 131,072 halfs = 256 KiB)
  static constexpr uint32_t OFF_W32_HI      = 0U;      // 16 * 4096 = 65536 (128 KiB, q_perm order)
  static constexpr uint32_t OFF_W16_FWD_P0  = 65536U;  // 1024 (2 KiB)
  static constexpr uint32_t OFF_W16_FWD_P1  = 66560U;  // 4096 (8 KiB, 64x64)
  static constexpr uint32_t OFF_W16_INV_P0  = 70656U;  // 1024 (2 KiB, permuted cols)
  static constexpr uint32_t OFF_W16_INV_P1  = 71680U;  // 4096 (8 KiB, 64x64)
  static constexpr uint32_t OFF_P_INT_NZ    = 75776U;  // 1024 (2 KiB)
  static constexpr uint32_t OFF_P_DEINT_F32 = 76800U;  // 2048 halfs = 1024 floats (4 KiB, 512B-aligned)
  static constexpr uint32_t OFF_W32_LO      = 78848U;  // 12 * 4096 = 49152 (96 KiB, p%4 != 0)
  static constexpr uint32_t SMALL_W_HALFS   = 13312U;  // 26 KiB resident weights (65536..78847)

  __aicore__ inline void Run(GM_ADDR fieldAddr, GM_ADDR hAddr, GM_ADDR outAddr,
                             GM_ADDR tilingAddr, const FusedPropStepTilingHeader &t) {
    const uint32_t B = t.B;
    const uint32_t Bh = t.Bh;
    const uint32_t blocks = t.usedCores;
    if ASCEND_IS_AIC {
      RunCube(fieldAddr, outAddr, tilingAddr, static_cast<uint32_t>(GetBlockIdx()), B, blocks);
    }
    if ASCEND_IS_AIV {
      const uint32_t group = static_cast<uint32_t>(GetBlockIdx()) / static_cast<uint32_t>(GetTaskRation());
      const uint32_t sub = static_cast<uint32_t>(GetSubBlockIdx());
      RunVec(hAddr, outAddr, group, sub, B, Bh, blocks);
    }
  }

private:
  __aicore__ inline void NextWave(uint32_t rem, uint32_t &bw, uint32_t &bStart, bool &inPlace) {
    if (rem <= MAX_WAVE_B) {
      bw = rem; bStart = 0U; inPlace = true;
    } else {
      bw = (2U * rem) / 3U;
      if (bw > MAX_WAVE_B) bw = MAX_WAVE_B;
      bStart = rem - bw; inPlace = false;
    }
  }

  __aicore__ inline void GetPass2Range(uint32_t group, uint32_t bw, uint32_t blocks,
                                       uint32_t &tBegin, uint32_t &tCount) {
    const uint32_t total = bw * 16U;
    const uint32_t base = total / blocks;
    const uint32_t rem = total % blocks;
    tBegin = group * base + ((group < rem) ? group : rem);
    tCount = base + ((group < rem) ? 1U : 0U);
  }

  __aicore__ inline void DecodeCenterTask(uint32_t idx, uint32_t bw, uint32_t &pOut,
                                          uint64_t &reOffOut, uint64_t &imOffOut) {
    pOut = idx / bw;
    const uint32_t wb = idx % bw;
    reOffOut = static_cast<uint64_t>(wb) * FP16_PLANE_H + static_cast<uint64_t>(pOut) * I_STRIDE;
    imOffOut = reOffOut + PLANE;
  }

  __aicore__ inline void FixGm(const GlobalTensor<half> &dst, const LocalTensor<float> &src,
                               uint16_t mSize, uint16_t nSize, uint32_t dstStride, uint16_t srcStride,
                               uint8_t unitFlag, bool nz2ndEn) {
    copy_matrix_cc_to_gm(const_cast<__gm__ half *>(dst.GetPhyAddr()),
                         reinterpret_cast<__cc__ float *>(src.GetPhyAddr()),
                         0, nSize, mSize, dstStride, srcStride, unitFlag,
                         QuantMode_t::F322F16, 0, false, nz2ndEn);
  }

  __aicore__ inline void FixGmF32(const GlobalTensor<float> &dst, const LocalTensor<float> &src,
                                  uint16_t mSize, uint16_t nSize, uint32_t dstStride, uint16_t srcStride,
                                  uint8_t unitFlag) {
    copy_matrix_cc_to_gm(const_cast<__gm__ float *>(dst.GetPhyAddr()),
                         reinterpret_cast<__cc__ float *>(src.GetPhyAddr()),
                         0, nSize, mSize, dstStride, srcStride, unitFlag,
                         QuantMode_t::NoQuant, 0, false, true);
  }

  __aicore__ inline void FixL1(const LocalTensor<half> &dst, const LocalTensor<float> &src,
                               uint16_t mSize, uint16_t nSize, uint32_t dstStride, uint16_t srcStride,
                               uint8_t unitFlag) {
    copy_matrix_cc_to_cbuf(reinterpret_cast<__cbuf__ half *>(dst.GetPhyAddr()),
                           reinterpret_cast<__cc__ float *>(src.GetPhyAddr()),
                           0, nSize, mSize, dstStride, srcStride, unitFlag,
                           QuantMode_t::F322F16, 0, false, false);
  }

  __aicore__ inline void LoadBL0B_F32_32x32(const LocalTensor<float> &dstL0B,
                                            const LocalTensor<float> &srcL1) {
    LoadData2dTransposeParams tp{};
    tp.repeatTimes = 2;
    tp.srcStride = 1;
    tp.dstFracGap = 1;
    LoadDataWithTranspose(dstL0B[0],   srcL1[0],   tp);
    LoadDataWithTranspose(dstL0B[512], srcL1[512], tp);
  }

  // =========================================================================
  // Pass 1 (AIC): Direct _BPGM FP32 -> 2-Half P_deint_F32 + Dual-Bank mSize=4 Outer16 Fwd
  // =========================================================================
  __aicore__ inline void ReadFieldRow(uint64_t rowOffF, const GlobalTensor<float> &fieldBpF,
                                      const LocalTensor<float> &dstL1F) {
    Nd2NzParams nd{};
    nd.ndNum = 16; nd.nValue = 16; nd.dValue = 64;
    nd.srcNdMatrixStride = OUT_ROW_STRIDE_F; nd.srcDValue = 64;
    nd.dstNzC0Stride = 16; nd.dstNzNStride = 1; nd.dstNzMatrixStride = 1024;
    DataCopy(dstL1F, fieldBpF[rowOffF], nd);
  }

  __aicore__ inline void RunOuterFwdFromField(const GlobalTensor<float> &fieldBpF,
                                              const GlobalTensor<half> &bufGm,
                                              uint32_t group, uint32_t bStart, uint32_t bw,
                                              uint32_t blocks,
                                              const LocalTensor<half> &w16FwdP0,
                                              const LocalTensor<half> &w16FwdP1,
                                              const LocalTensor<half> &pDeintL1,
                                              const LocalTensor<half> &stage0,
                                              const LocalTensor<half> &stage1,
                                              const LocalTensor<half> &midL1,
                                              const LocalTensor<half> &deintL1,
                                              const LocalTensor<half> &a,
                                              const LocalTensor<half> &b,
                                              const LocalTensor<float> &c) {
    const uint32_t totalTiles = bw * 16U;
    if (group >= totalTiles) return;

    LocalTensor<float> stage0F   = stage0.ReinterpretCast<float>();
    LocalTensor<float> stage1F   = stage1.ReinterpretCast<float>();
    LocalTensor<float> pDeintL1F = pDeintL1.ReinterpretCast<float>();
    LocalTensor<float> aF        = a.ReinterpretCast<float>();
    LocalTensor<float> bF        = b.ReinterpretCast<float>();

    LoadData2DParams ld64{};  ld64.repeatTimes = 64;   ld64.srcStride = 1;
    LoadData2DParams ld4{};   ld4.repeatTimes = 4;     ld4.srcStride = 1;
    LoadData2DParams ld16{};  ld16.repeatTimes = 16;   ld16.srcStride = 1;
    LoadData2DParams ldR{};   ldR.repeatTimes = 16;    ldR.srcStride = 2; ldR.ifTranspose = true;
    LoadData2DParams ld1{};   ld1.repeatTimes = 8;     ld1.srcStride = 8; ld1.dstGap = 1; ld1.ifTranspose = true;

    MmadParams mmDeint{};
    mmDeint.m = 256; mmDeint.n = 32; mmDeint.k = 32; mmDeint.cmatrixInitVal = true;
    MmadParams mm32{};
    mm32.m = 32; mm32.n = 512; mm32.k = 32; mm32.cmatrixInitVal = true;
    MmadParams mm64{};
    mm64.m = 64; mm64.n = 256; mm64.k = 64; mm64.cmatrixInitVal = true;

    SetFlag<HardEvent::MTE1_MTE2>(0);
    SetFlag<HardEvent::MTE1_MTE2>(1);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(1);
    SetFlag<HardEvent::FIX_M>(0);
    SetFlag<HardEvent::FIX_M>(1);

    uint32_t ti = group;
    uint32_t curWb = ti >> 4U;
    uint32_t curAp = ti & 15U;
    uint64_t curFieldA0 = static_cast<uint64_t>(bStart + curWb) * C64_PLANE_F + static_cast<uint64_t>(curAp * 2U) * 1024ULL;
    uint64_t curOutOff  = static_cast<uint64_t>(curWb) * FP16_PLANE_H + static_cast<uint64_t>(curAp) * 1024ULL;

    // Prefetch BOTH a0 AND a1 of first tile up front!
    WaitFlag<HardEvent::MTE1_MTE2>(0);
    ReadFieldRow(curFieldA0, fieldBpF, stage0F);
    SetFlag<HardEvent::MTE2_MTE1>(0);
    WaitFlag<HardEvent::MTE1_MTE2>(1);
    ReadFieldRow(curFieldA0 + 1024ULL, fieldBpF, stage1F);
    SetFlag<HardEvent::MTE2_MTE1>(1);

    for (; ti < totalTiles; ti += blocks) {
      const uint32_t nextTi = ti + blocks;
      uint64_t nextFieldA0 = 0ULL;
      uint64_t nextOutOff = 0ULL;
      if (nextTi < totalTiles) {
        const uint32_t nWb = nextTi >> 4U;
        const uint32_t nAp = nextTi & 15U;
        nextFieldA0 = static_cast<uint64_t>(bStart + nWb) * C64_PLANE_F + static_cast<uint64_t>(nAp * 2U) * 1024ULL;
        nextOutOff  = static_cast<uint64_t>(nWb) * FP16_PLANE_H + static_cast<uint64_t>(nAp) * 1024ULL;
      }

      // 1) 2-Half Pipelined P_deint_F32 for a0 (pDeint in bF[8192]=b[16384] so b[0..16383] is free for Pass 0(a0)!)
      WaitFlag<HardEvent::M_MTE1>(0);
      WaitFlag<HardEvent::M_MTE1>(1);
      WaitFlag<HardEvent::MTE2_MTE1>(0);
      LoadBL0B_F32_32x32(bF[8192], pDeintL1F);
      LoadData(aF[0], stage0F[0], ld64);
      SetFlag<HardEvent::MTE1_M>(0);

      LoadData(aF[8192], stage0F[8192], ld64);
      SetFlag<HardEvent::MTE1_MTE2>(0);
      SetFlag<HardEvent::MTE1_M>(1);

      // Prefetch NEXT tile's a0 _BPGM read into stage0F!
      if (nextTi < totalTiles) {
        WaitFlag<HardEvent::MTE1_MTE2>(0);
        ReadFieldRow(nextFieldA0, fieldBpF, stage0F);
        SetFlag<HardEvent::MTE2_MTE1>(0);
      }

      WaitFlag<HardEvent::MTE1_M>(0);
      WaitFlag<HardEvent::FIX_M>(0);
      Mmad(c[0], aF[0], bF[8192], mmDeint);
      SetFlag<HardEvent::M_MTE1>(0);
      SetFlag<HardEvent::M_FIX>(0);

      // Load a1_h0 into aF[0..8191] while a0_h1 runs Mmad!
      WaitFlag<HardEvent::M_MTE1>(0);
      WaitFlag<HardEvent::MTE2_MTE1>(1);
      LoadData(aF[0], stage1F[0], ld64);
      SetFlag<HardEvent::MTE1_M>(2);

      WaitFlag<HardEvent::MTE1_M>(1);
      Mmad(c[8192], aF[8192], bF[8192], mmDeint);
      SetFlag<HardEvent::M_MTE1>(1);
      SetFlag<HardEvent::M_FIX>(1);

      WaitFlag<HardEvent::M_FIX>(0);
      FixL1(deintL1[0],    c[0],    256, 32, 512, 256, 0);
      WaitFlag<HardEvent::M_FIX>(1);
      FixL1(deintL1[4096], c[8192], 256, 32, 512, 256, 0);
      SetFlag<HardEvent::FIX_MTE1>(3);
      SetFlag<HardEvent::FIX_M>(0);

      // 2) 2-Half Pipelined P_deint_F32 for a1 -> deintL1[16384..32767] (overlaps FixL1(a0)!)
      WaitFlag<HardEvent::M_MTE1>(1);
      LoadData(aF[8192], stage1F[8192], ld64);
      SetFlag<HardEvent::MTE1_MTE2>(1);
      SetFlag<HardEvent::MTE1_M>(3);

      // Prefetch NEXT tile's a1 _BPGM read into stage1F (hides 100% of a1 HBM read behind Pass 0+1!)
      if (nextTi < totalTiles) {
        WaitFlag<HardEvent::MTE1_MTE2>(1);
        ReadFieldRow(nextFieldA0 + 1024ULL, fieldBpF, stage1F);
        SetFlag<HardEvent::MTE2_MTE1>(1);
      }

      WaitFlag<HardEvent::MTE1_M>(2);
      WaitFlag<HardEvent::FIX_M>(1);
      Mmad(c[16384], aF[0], bF[8192], mmDeint);
      SetFlag<HardEvent::M_MTE1>(0);
      SetFlag<HardEvent::M_FIX>(2);

      // Hoist w16FwdP0/P1 into a[0..5119] AND deint0 into b[0..12288] WHILE a1_h1 runs Mmad on aF[8192] & bF[8192]!
      WaitFlag<HardEvent::M_MTE1>(0);
      LoadData(a[0],    w16FwdP0, ld4);
      LoadData(a[1024], w16FwdP1, ld16);
      WaitFlag<HardEvent::FIX_MTE1>(3);
      LoadData(b[0],     deintL1[0],    ldR);
      LoadData(b[4096],  deintL1[256],  ldR);
      LoadData(b[8192],  deintL1[8192], ldR);
      LoadData(b[12288], deintL1[8448], ldR);
      SetFlag<HardEvent::MTE1_M>(0);

      WaitFlag<HardEvent::MTE1_M>(3);
      Mmad(c[24576], aF[8192], bF[8192], mmDeint);
      SetFlag<HardEvent::M_MTE1>(1);
      SetFlag<HardEvent::M_FIX>(3);

      WaitFlag<HardEvent::M_FIX>(2);
      FixL1(deintL1[16384], c[16384], 256, 32, 512, 256, 0);
      WaitFlag<HardEvent::M_FIX>(3);
      FixL1(deintL1[20480], c[24576], 256, 32, 512, 256, 0);
      SetFlag<HardEvent::FIX_MTE1>(4);
      SetFlag<HardEvent::FIX_M>(1);

      // 3) Pass 0 (a0 -> c[0..16383] -> 8xFixL1(m=4, n=512) -> midL1[0..16383])
      WaitFlag<HardEvent::MTE1_M>(0);
      WaitFlag<HardEvent::FIX_M>(0);
      Mmad(c[0], a[0], b[0], mm32);
      SetFlag<HardEvent::M_MTE1>(0);
      SetFlag<HardEvent::M_FIX>(0);

      // Hoist deint1 -> b[16384..28672] right after a1_h1 freed bF[8192] & FixL1(deint1) finished!
      WaitFlag<HardEvent::M_MTE1>(1);
      WaitFlag<HardEvent::FIX_MTE1>(4);
      LoadData(b[16384], deintL1[16384], ldR);
      LoadData(b[20480], deintL1[16640], ldR);
      LoadData(b[24576], deintL1[24576], ldR);
      LoadData(b[28672], deintL1[24832], ldR);
      SetFlag<HardEvent::MTE1_M>(1);

      WaitFlag<HardEvent::M_FIX>(0);
      #pragma unroll
      for (uint32_t qp = 0U; qp < 8U; ++qp) {
        FixL1(midL1[qp * 2048U], c[qp * 64U], 4, 512, 4, 32, 0);
      }
      SetFlag<HardEvent::FIX_MTE1>(3);
      SetFlag<HardEvent::FIX_M>(0);

      // 4) Pass 0 (a1 -> c[16384..32767] -> 8xFixL1(m=4, n=512) -> midL1[16384..32767])
      WaitFlag<HardEvent::MTE1_M>(1);
      WaitFlag<HardEvent::FIX_M>(1);
      Mmad(c[16384], a[0], b[16384], mm32);
      SetFlag<HardEvent::M_MTE1>(1);
      SetFlag<HardEvent::M_FIX>(1);
      WaitFlag<HardEvent::M_FIX>(1);
      #pragma unroll
      for (uint32_t qp = 0U; qp < 8U; ++qp) {
        FixL1(midL1[16384U + qp * 2048U], c[16384U + qp * 64U], 4, 512, 4, 32, 0);
      }
      SetFlag<HardEvent::FIX_MTE1>(4);
      SetFlag<HardEvent::FIX_M>(1);

      // 5) Pass 1 (a0 & a1: hoist LoadData(b1) BEFORE Pass 1(a0) Mmad!)
      WaitFlag<HardEvent::M_MTE1>(0);
      WaitFlag<HardEvent::FIX_MTE1>(3);
      #pragma unroll
      for (uint32_t rk = 0U; rk < 4U; ++rk) {
        LoadData(b[rk * 4096U + 0U],   midL1[rk * 256U],          ld1);
        LoadData(b[rk * 4096U + 256U], midL1[(4U + rk) * 256U],   ld1);
      }
      SetFlag<HardEvent::MTE1_M>(0);

      WaitFlag<HardEvent::M_MTE1>(1);
      WaitFlag<HardEvent::FIX_MTE1>(4);
      #pragma unroll
      for (uint32_t rk = 0U; rk < 4U; ++rk) {
        LoadData(b[16384U + rk * 4096U + 0U],   midL1[16384U + rk * 256U],        ld1);
        LoadData(b[16384U + rk * 4096U + 256U], midL1[16384U + (4U + rk) * 256U], ld1);
      }
      SetFlag<HardEvent::MTE1_M>(1);

      WaitFlag<HardEvent::MTE1_M>(0);
      WaitFlag<HardEvent::FIX_M>(0);
      Mmad(c[0], a[1024], b[0], mm64);
      SetFlag<HardEvent::M_MTE1>(0);
      SetFlag<HardEvent::M_FIX>(0);
      WaitFlag<HardEvent::M_FIX>(0);
      FixGm(bufGm[curOutOff],        c[0],   32, 256, I_STRIDE, 64, 0, true);
      FixGm(bufGm[curOutOff + 256U], c[512], 32, 256, I_STRIDE, 64, 0, true);
      SetFlag<HardEvent::FIX_M>(0);

      WaitFlag<HardEvent::MTE1_M>(1);
      WaitFlag<HardEvent::FIX_M>(1);
      Mmad(c[16384], a[1024], b[16384], mm64);
      SetFlag<HardEvent::M_MTE1>(1);
      SetFlag<HardEvent::M_FIX>(1);
      WaitFlag<HardEvent::M_FIX>(1);
      FixGm(bufGm[curOutOff + 512U], c[16384],       32, 256, I_STRIDE, 64, 0, true);
      FixGm(bufGm[curOutOff + 768U], c[16384 + 512], 32, 256, I_STRIDE, 64, 0, true);
      SetFlag<HardEvent::FIX_M>(1);

      curFieldA0 = nextFieldA0;
      curOutOff  = nextOutOff;
    }

    WaitFlag<HardEvent::MTE1_MTE2>(0);
    WaitFlag<HardEvent::MTE1_MTE2>(1);
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
    WaitFlag<HardEvent::FIX_M>(0);
    WaitFlag<HardEvent::FIX_M>(1);
    PipeBarrier<PIPE_ALL>();
  }

  // =========================================================================
  // Pass 5 (AIC): Dual-Bank mSize=4 Outer16 Inv + Hoisted 4-Panel P_int -> FP32 outF
  // =========================================================================
  __aicore__ inline void ReadOuterTile(uint64_t tileOff, const GlobalTensor<half> &bufGm,
                                       const LocalTensor<half> &stage) {
    Nd2NzParams nd{};
    nd.ndNum = 32; nd.nValue = 32; nd.dValue = 32;
    nd.srcNdMatrixStride = I_STRIDE; nd.srcDValue = 32;
    nd.dstNzC0Stride = 32; nd.dstNzNStride = 1; nd.dstNzMatrixStride = 1024;
    DataCopy(stage, bufGm[tileOff], nd);
  }

  __aicore__ inline void ComputeOuterTileInvDirect(uint64_t outOffA0, uint32_t releaseLane,
                                                   const GlobalTensor<float> &outF,
                                                   const LocalTensor<half> &stage,
                                                   const LocalTensor<half> &midL1,
                                                   const LocalTensor<half> &p1L1,
                                                   const LocalTensor<half> &w16InvP0,
                                                   const LocalTensor<half> &w16InvP1,
                                                   const LocalTensor<half> &pIntL1,
                                                   const LocalTensor<half> &a,
                                                   const LocalTensor<half> &b,
                                                   const LocalTensor<float> &c) {
    LoadData2DParams ld4{};   ld4.repeatTimes = 4;   ld4.srcStride = 1;
    LoadData2DParams ld16{};  ld16.repeatTimes = 16; ld16.srcStride = 1;
    LoadData2DParams ld0{};   ld0.repeatTimes = 16;  ld0.srcStride = 4; ld0.ifTranspose = true;
    LoadData2DParams ld1{};   ld1.repeatTimes = 8;   ld1.srcStride = 8; ld1.dstGap = 1; ld1.ifTranspose = true;
    LoadData2DParams ldP{};   ldP.repeatTimes = 4;   ldP.srcStride = 16; ldP.dstGap = 1;

    MmadParams mm32{}; mm32.m = 32; mm32.n = 512; mm32.k = 32; mm32.cmatrixInitVal = true;
    MmadParams mm64{}; mm64.m = 64; mm64.n = 256; mm64.k = 64; mm64.cmatrixInitVal = true;
    MmadParams mmP{};  mmP.m = 64;  mmP.n = 32;   mmP.k = 32;  mmP.cmatrixInitVal = true;

    // 1) Load w16InvP0/P1 + stage(a0 -> b[0..16383], a1 -> b[16384..32767])
    LoadData(a[0],    w16InvP0, ld4);
    LoadData(a[1024], w16InvP1, ld16);
    LoadData(b[0],     stage[0],           ld0);
    LoadData(b[4096],  stage[512],         ld0);
    LoadData(b[8192],  stage[16384 + 0],   ld0);
    LoadData(b[12288], stage[16384 + 512], ld0);
    SetFlag<HardEvent::MTE1_M>(0);

    LoadData(b[16384], stage[256],         ld0);
    LoadData(b[20480], stage[768],         ld0);
    LoadData(b[24576], stage[16384 + 256], ld0);
    LoadData(b[28672], stage[16384 + 768], ld0);
    if (releaseLane < 2U) {
      SetFlag<HardEvent::MTE1_MTE2>(releaseLane);
    }
    SetFlag<HardEvent::MTE1_M>(1);

    // 2) Pass 0 (a0 -> c[0..16383] -> 8xFixL1(m=4, n=512) -> midL1[0..16383])
    WaitFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::FIX_M>(0);
    Mmad(c[0], a[0], b[0], mm32);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    #pragma unroll
    for (uint32_t cp = 0U; cp < 8U; ++cp) {
      FixL1(midL1[cp * 2048U], c[cp * 64U], 4, 512, 4, 32, 0);
    }
    SetFlag<HardEvent::FIX_MTE1>(3);
    SetFlag<HardEvent::FIX_M>(0);

    // 3) Pass 0 (a1 -> c[16384..32767] -> 8xFixL1(m=4, n=512) -> midL1[16384..32767], overlaps 8xFixL1(a0)!)
    WaitFlag<HardEvent::MTE1_M>(1);
    WaitFlag<HardEvent::FIX_M>(1);
    Mmad(c[16384], a[0], b[16384], mm32);
    SetFlag<HardEvent::M_MTE1>(1);
    SetFlag<HardEvent::M_FIX>(1);
    WaitFlag<HardEvent::M_FIX>(1);
    #pragma unroll
    for (uint32_t cp = 0U; cp < 8U; ++cp) {
      FixL1(midL1[16384U + cp * 2048U], c[16384U + cp * 64U], 4, 512, 4, 32, 0);
    }
    SetFlag<HardEvent::FIX_MTE1>(4);
    SetFlag<HardEvent::FIX_M>(1);

    // 4) Pass 1 (a0 & a1: hoist LoadData(b1) BEFORE Pass 1(a0) Mmad!)
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::FIX_MTE1>(3);
    #pragma unroll
    for (uint32_t pk = 0U; pk < 4U; ++pk) {
      LoadData(b[pk * 4096U + 0U],   midL1[pk * 256U],        ld1);
      LoadData(b[pk * 4096U + 256U], midL1[(4U + pk) * 256U], ld1);
    }
    SetFlag<HardEvent::MTE1_M>(0);

    WaitFlag<HardEvent::M_MTE1>(1);
    WaitFlag<HardEvent::FIX_MTE1>(4);
    #pragma unroll
    for (uint32_t pk = 0U; pk < 4U; ++pk) {
      LoadData(b[16384U + pk * 4096U + 0U],   midL1[16384U + pk * 256U],        ld1);
      LoadData(b[16384U + pk * 4096U + 256U], midL1[16384U + (4U + pk) * 256U], ld1);
    }
    SetFlag<HardEvent::MTE1_M>(1);

    WaitFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::FIX_M>(0);
    Mmad(c[0], a[1024], b[0], mm64);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    FixL1(p1L1[0], c[0], 64, 256, 64, 64, 0);
    SetFlag<HardEvent::FIX_MTE1>(3);
    SetFlag<HardEvent::FIX_M>(0);

    // Hoist pInt load into b[0..1023] while Pass 1(a1) runs on b[16384..32767]!
    WaitFlag<HardEvent::M_MTE1>(0);
    LoadData(b[0], pIntL1, ld4);

    WaitFlag<HardEvent::MTE1_M>(1);
    WaitFlag<HardEvent::FIX_M>(1);
    Mmad(c[16384], a[1024], b[16384], mm64);
    SetFlag<HardEvent::M_MTE1>(1);
    SetFlag<HardEvent::M_FIX>(1);
    WaitFlag<HardEvent::M_FIX>(1);
    FixL1(p1L1[16384], c[16384], 64, 256, 64, 64, 0);
    SetFlag<HardEvent::FIX_MTE1>(4);
    SetFlag<HardEvent::FIX_M>(1);

    // 6) 8-Panel P_int (N=256 = 1 KiB bursts, ndNum=4!) for a0 -> a[16384..32767], c[0..16383]
    WaitFlag<HardEvent::FIX_MTE1>(3);
    LoadData(a[16384U + 0U],      p1L1[0U],    ldP);
    LoadData(a[16384U + 256U],    p1L1[256U],  ldP);
    LoadData(a[16384U + 2048U],   p1L1[1024U], ldP);
    LoadData(a[16384U + 2304U],   p1L1[1280U], ldP);
    LoadData(a[16384U + 4096U],   p1L1[512U],  ldP);
    LoadData(a[16384U + 4352U],   p1L1[768U],  ldP);
    LoadData(a[16384U + 6144U],   p1L1[1536U], ldP);
    LoadData(a[16384U + 6400U],   p1L1[1792U], ldP);
    LoadData(a[16384U + 8192U],   p1L1[2048U], ldP);
    LoadData(a[16384U + 8448U],   p1L1[2304U], ldP);
    LoadData(a[16384U + 10240U],  p1L1[3072U], ldP);
    LoadData(a[16384U + 10496U],  p1L1[3328U], ldP);
    LoadData(a[16384U + 12288U],  p1L1[2560U], ldP);
    LoadData(a[16384U + 12544U],  p1L1[2816U], ldP);
    LoadData(a[16384U + 14336U],  p1L1[3584U], ldP);
    LoadData(a[16384U + 14592U],  p1L1[3840U], ldP);
    SetFlag<HardEvent::MTE1_M>(0);

    // Load a1 panels into a[0..16383] while P_int(a0) runs Mmad!
    WaitFlag<HardEvent::M_MTE1>(1);
    WaitFlag<HardEvent::FIX_MTE1>(4);
    LoadData(a[0U],      p1L1[16384U + 0U],    ldP);
    LoadData(a[256U],    p1L1[16384U + 256U],  ldP);
    LoadData(a[2048U],   p1L1[16384U + 1024U], ldP);
    LoadData(a[2304U],   p1L1[16384U + 1280U], ldP);
    LoadData(a[4096U],   p1L1[16384U + 512U],  ldP);
    LoadData(a[4352U],   p1L1[16384U + 768U],  ldP);
    LoadData(a[6144U],   p1L1[16384U + 1536U], ldP);
    LoadData(a[6400U],   p1L1[16384U + 1792U], ldP);
    LoadData(a[8192U],   p1L1[16384U + 2048U], ldP);
    LoadData(a[8448U],   p1L1[16384U + 2304U], ldP);
    LoadData(a[10240U],  p1L1[16384U + 3072U], ldP);
    LoadData(a[10496U],  p1L1[16384U + 3328U], ldP);
    LoadData(a[12288U],  p1L1[16384U + 2560U], ldP);
    LoadData(a[12544U],  p1L1[16384U + 2816U], ldP);
    LoadData(a[14336U],  p1L1[16384U + 3584U], ldP);
    LoadData(a[14592U],  p1L1[16384U + 3840U], ldP);
    SetFlag<HardEvent::MTE1_M>(1);

    WaitFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::FIX_M>(0);
    #pragma unroll
    for (uint32_t g = 0U; g < 8U; ++g) {
      Mmad(c[g * 2048U], a[16384U + g * 2048U], b[0], mmP);
    }
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    FixGmF32(outF[outOffA0], c[0], 16, 256, OUT_ROW_STRIDE_F, 64, 0);
    SetFlag<HardEvent::FIX_M>(0);

    // 7) 8-Panel P_int (N=256 = 1 KiB bursts, ndNum=4!) for a1 -> a[0..16383], c[16384..32767]
    WaitFlag<HardEvent::MTE1_M>(1);
    WaitFlag<HardEvent::FIX_M>(1);
    #pragma unroll
    for (uint32_t g = 0U; g < 8U; ++g) {
      Mmad(c[16384U + g * 2048U], a[g * 2048U], b[0], mmP);
    }
    SetFlag<HardEvent::M_MTE1>(1);
    SetFlag<HardEvent::M_FIX>(1);
    WaitFlag<HardEvent::M_FIX>(1);
    FixGmF32(outF[outOffA0 + 1024ULL], c[16384U], 16, 256, OUT_ROW_STRIDE_F, 64, 0);
    SetFlag<HardEvent::FIX_M>(1);
  }

  template <bool SIGNAL_MTE2_DONE>
  __aicore__ inline void RunOuterInvDirectTileRange(const GlobalTensor<half> &bufGm,
                                                    const GlobalTensor<float> &outF,
                                                    uint32_t group, uint32_t bStart,
                                                    uint32_t tiBegin, uint32_t tiEnd,
                                                    uint32_t blocks,
                                                    const LocalTensor<half> &w16InvP0,
                                                    const LocalTensor<half> &w16InvP1,
                                                    const LocalTensor<half> &pIntL1,
                                                    const LocalTensor<half> &stage0,
                                                    const LocalTensor<half> &stage1,
                                                    const LocalTensor<half> &midL1,
                                                    const LocalTensor<half> &p1L1,
                                                    const LocalTensor<half> &a,
                                                    const LocalTensor<half> &b,
                                                    const LocalTensor<float> &c) {
    const uint32_t totalTiles = tiEnd - tiBegin;
    if (group >= totalTiles) {
      if constexpr (SIGNAL_MTE2_DONE) {
        CrossCoreSetFlag<0, PIPE_MTE2>(6U);
      }
      return;
    }

    SetFlag<HardEvent::MTE1_MTE2>(0);
    SetFlag<HardEvent::MTE1_MTE2>(1);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(1);
    SetFlag<HardEvent::FIX_M>(0);
    SetFlag<HardEvent::FIX_M>(1);

    uint32_t localTi = group;
    uint32_t k = 0U;
    uint32_t curTi = tiBegin + localTi;
    uint32_t curWb = curTi >> 4U;
    uint32_t curAp = curTi & 15U;
    uint64_t curInOff = static_cast<uint64_t>(curWb) * FP16_PLANE_H + static_cast<uint64_t>(curAp) * 1024ULL;
    uint64_t curOutOff = static_cast<uint64_t>(bStart + curWb) * C64_PLANE_F + static_cast<uint64_t>(curAp * 2U) * 1024ULL;
    WaitFlag<HardEvent::MTE1_MTE2>(0);
    ReadOuterTile(curInOff, bufGm, stage0);
    SetFlag<HardEvent::MTE2_MTE1>(0);

    for (; localTi < totalTiles; localTi += blocks, ++k) {
      const uint32_t lane = k & 1U;
      const uint32_t nextLocalTi = localTi + blocks;
      uint64_t nextOutOff = 0ULL;
      if (nextLocalTi < totalTiles) {
        const uint32_t nTi = tiBegin + nextLocalTi;
        const uint32_t nWb = nTi >> 4U;
        const uint32_t nAp = nTi & 15U;
        const uint64_t nInOff = static_cast<uint64_t>(nWb) * FP16_PLANE_H + static_cast<uint64_t>(nAp) * 1024ULL;
        nextOutOff = static_cast<uint64_t>(bStart + nWb) * C64_PLANE_F + static_cast<uint64_t>(nAp * 2U) * 1024ULL;
        WaitFlag<HardEvent::MTE1_MTE2>(lane ^ 1U);
        ReadOuterTile(nInOff, bufGm, (lane ^ 1U) ? stage1 : stage0);
        SetFlag<HardEvent::MTE2_MTE1>(lane ^ 1U);
      } else if constexpr (SIGNAL_MTE2_DONE) {
        // Signal all reads from this wave's bufGm are done BEFORE the final tile's Mmad/FixGm!
        CrossCoreSetFlag<0, PIPE_MTE2>(6U);
      }
      WaitFlag<HardEvent::M_MTE1>(0);
      WaitFlag<HardEvent::M_MTE1>(1);
      WaitFlag<HardEvent::MTE2_MTE1>(lane);
      ComputeOuterTileInvDirect(curOutOff, lane, outF, lane ? stage1 : stage0,
                                midL1, p1L1, w16InvP0, w16InvP1, pIntL1, a, b, c);
      curOutOff = nextOutOff;
    }

    WaitFlag<HardEvent::MTE1_MTE2>(0);
    WaitFlag<HardEvent::MTE1_MTE2>(1);
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
    WaitFlag<HardEvent::FIX_M>(0);
    WaitFlag<HardEvent::FIX_M>(1);
    PipeBarrier<PIPE_ALL>();
  }

  __aicore__ inline void RunOuterInvDirectTail(const GlobalTensor<half> &bufGm,
                                               const GlobalTensor<float> &outF,
                                               uint32_t group, uint32_t totalTiles,
                                               uint32_t blocks,
                                               const LocalTensor<half> &l1,
                                               const LocalTensor<half> &w16InvP0,
                                               const LocalTensor<half> &w16InvP1,
                                               const LocalTensor<half> &pIntL1,
                                               const LocalTensor<half> &midL1,
                                               const LocalTensor<half> &p1L1,
                                               const LocalTensor<half> &a,
                                               const LocalTensor<half> &b,
                                               const LocalTensor<float> &c) {
    uint64_t outOffs[4];
    uint32_t myCount = 0U;
    for (uint32_t ti = group; ti < totalTiles; ti += blocks) {
      const uint32_t wb = ti >> 4U;
      const uint32_t ap = ti & 15U;
      const uint64_t inOff = static_cast<uint64_t>(wb) * FP16_PLANE_H + static_cast<uint64_t>(ap) * 1024ULL;
      const uint32_t l1Off = (myCount < 2U) ? (myCount * 32768U) : (73728U + (myCount - 2U) * 32768U);
      ReadOuterTile(inOff, bufGm, l1[l1Off]);
      outOffs[myCount++] = static_cast<uint64_t>(wb) * C64_PLANE_F + static_cast<uint64_t>(ap * 2U) * 1024ULL;
    }
    SetFlag<HardEvent::MTE2_MTE1>(0);
    CrossCoreSetFlag<0, PIPE_MTE2>(6U);
    CrossCoreWaitFlag<0>(6U);
    WaitFlag<HardEvent::MTE2_MTE1>(0);

    if (myCount == 0U) return;

    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(1);
    SetFlag<HardEvent::FIX_M>(0);
    SetFlag<HardEvent::FIX_M>(1);
    for (uint32_t k = 0U; k < myCount; ++k) {
      const uint32_t l1Off = (k < 2U) ? (k * 32768U) : (73728U + (k - 2U) * 32768U);
      WaitFlag<HardEvent::M_MTE1>(0);
      WaitFlag<HardEvent::M_MTE1>(1);
      ComputeOuterTileInvDirect(outOffs[k], 2U, outF, l1[l1Off],
                                midL1, p1L1, w16InvP0, w16InvP1, pIntL1, a, b, c);
    }
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
    WaitFlag<HardEvent::FIX_M>(0);
    WaitFlag<HardEvent::FIX_M>(1);
    PipeBarrier<PIPE_ALL>();
  }

  // =========================================================================
  // Pass 2 & Pass 4 (AIC): Depth-2 Overlapped Dual-Bank Hoisted-LoadData Center32
  // =========================================================================
  template <bool INVERSE>
  __aicore__ inline void LoadCenterWeight(const LocalTensor<half> &a, const LocalTensor<half> &src) {
    LoadData2DParams ld{};
    if constexpr (INVERSE) {
      ld.repeatTimes = 4; ld.srcStride = 4; ld.ifTranspose = true;
      for (uint32_t row = 0U; row < 4U; ++row) LoadData(a[row * 1024U], src[row * 256U], ld);
    } else {
      ld.repeatTimes = 16; ld.srcStride = 1;
      LoadData(a, src, ld);
    }
  }

  __aicore__ inline void LoadBL0B32Half(const LocalTensor<half> &dstL0B, const LocalTensor<half> &srcRe,
                                        const LocalTensor<half> &srcIm) {
    LoadData2DParams q{};
    q.repeatTimes = 16; q.srcStride = 2; q.ifTranspose = true;
    LoadData(dstL0B[0],     srcRe[0],   q);
    LoadData(dstL0B[4096],  srcRe[256], q);
    LoadData(dstL0B[8192],  srcIm[0],   q);
    LoadData(dstL0B[12288], srcIm[256], q);
  }

  __aicore__ inline void LoadCenterQHalf(const LocalTensor<half> &b, const LocalTensor<half> &mid) {
    LoadData2DParams ld{};
    ld.repeatTimes = 8; ld.srcStride = 8; ld.dstGap = 7;
    #pragma unroll
    for (uint32_t part = 0U; part < 2U; ++part)
      #pragma unroll
      for (uint32_t k = 0U; k < 2U; ++k)
        #pragma unroll
        for (uint32_t n = 0U; n < 2U; ++n)
          LoadData(b[(part * 4U + k * 2U + n) * 256U], mid[(k * 4U + part * 2U + n) * 256U], ld);
  }

  __aicore__ inline void ReadCenterFwdIn(const GlobalTensor<half> &bufGm, uint64_t reOff, uint64_t imOff,
                                         const LocalTensor<half> &fwdIn) {
    Nd2NzParams nd{};
    nd.ndNum = 1; nd.nValue = 32; nd.dValue = 512; nd.srcDValue = 512;
    nd.dstNzC0Stride = 32; nd.dstNzNStride = 1;
    DataCopy(fwdIn[0], bufGm[reOff], nd);
    DataCopy(fwdIn[I_STRIDE], bufGm[imOff], nd);
  }

  // Dual-bank q0/q1 overlapped Center32Fwd with hoisted LoadData!
  __aicore__ inline void Center32Fwd(uint16_t notifyFlag, uint32_t p, uint64_t reOff, uint64_t imOff,
                                     const GlobalTensor<half> &bufGm,
                                     const LocalTensor<half> &w32AllL1,
                                     const LocalTensor<half> &w32LoFwd,
                                     const LocalTensor<half> &fwdIn,
                                     const LocalTensor<half> &midL1,
                                     const LocalTensor<half> &a,
                                     const LocalTensor<half> &b,
                                     const LocalTensor<float> &c) {
    const uint32_t pSlot = ((p & 1U) << 3U) | (p >> 1U);
    const bool hasLo = ((p & 3U) != 0U);
    LoadCenterWeight<false>(a[28672], w32AllL1[pSlot * 4096U]);
    if (hasLo) LoadCenterWeight<false>(a[24576], w32LoFwd);
    LoadBL0B32Half(b[0], fwdIn[0], fwdIn[I_STRIDE]);
    SetFlag<HardEvent::MTE1_M>(0);

    LoadBL0B32Half(b[16384], fwdIn[8192], fwdIn[I_STRIDE + 8192U]);
    LoadData2DParams ldW{};
    ldW.repeatTimes = 64; ldW.srcStride = 1;
    LoadData(a[0], w32AllL1[0], ldW);
    SetFlag<HardEvent::MTE1_M>(1);

    MmadParams mm0{}; mm0.m = 64; mm0.k = 64; mm0.n = 256; mm0.cmatrixInitVal = true;
    MmadParams mm1 = mm0; mm1.cmatrixInitVal = false;

    // Fwd_a(q0) -> c[0..16383] -> FixL1(midL1[0..16383])
    WaitFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::FIX_M>(0);
    Mmad(c[0], a[28672], b[0], mm0);
    if (hasLo) Mmad(c[0], a[24576], b[0], mm1);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    FixL1(midL1[0], c[0], 64, 256, 64, 64, 0);
    SetFlag<HardEvent::FIX_MTE1>(3);
    SetFlag<HardEvent::FIX_M>(0);

    // Fwd_a(q1) -> c[16384..32767] -> FixL1(midL1[16384..32767]) (overlaps FixL1(q0)!)
    WaitFlag<HardEvent::MTE1_M>(1);
    WaitFlag<HardEvent::FIX_M>(1);
    Mmad(c[16384], a[28672], b[16384], mm0);
    if (hasLo) Mmad(c[16384], a[24576], b[16384], mm1);
    SetFlag<HardEvent::M_MTE1>(1);
    SetFlag<HardEvent::M_FIX>(1);
    WaitFlag<HardEvent::M_FIX>(1);
    FixL1(midL1[16384], c[16384], 64, 256, 64, 64, 0);
    SetFlag<HardEvent::FIX_MTE1>(4);
    SetFlag<HardEvent::FIX_M>(1);

    // Load q0 for Fwd_b into b[0..16383] + hoist w32All[4..7] into a[16384] BEFORE base=0 Mmad!
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::FIX_MTE1>(3);
    LoadCenterQHalf(b[0], midL1[0]);
    SetFlag<HardEvent::MTE1_M>(0);

    WaitFlag<HardEvent::M_MTE1>(1);
    LoadData(a[16384], w32AllL1[4U * 4096U], ldW);
    SetFlag<HardEvent::MTE1_M>(1);

    MmadParams qm{};
    qm.m = 64; qm.k = 64; qm.n = 32; qm.cmatrixInitVal = true;

    // base = 0 (q_slot 0..3 -> c[0..8191])
    WaitFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::FIX_M>(0);
    #pragma unroll
    for (uint32_t i = 0U; i < 4U; ++i) {
      Mmad(c[i * 2048U], a[i * 4096U], b[i * 2048U], qm);
    }
    SetFlag<HardEvent::M_MTE1>(6);

    // Hoist LoadCenterQHalf(b[16384]) + w32All[8..11] into a[0] BEFORE base=4 Mmad!
    WaitFlag<HardEvent::FIX_MTE1>(4);
    LoadCenterQHalf(b[16384], midL1[16384]);
    WaitFlag<HardEvent::M_MTE1>(6);
    LoadData(a[0], w32AllL1[8U * 4096U], ldW);
    SetFlag<HardEvent::MTE1_M>(0);

    // base = 4 (q_slot 4..7 -> c[8192..16383]) -> FixGm(q0)
    WaitFlag<HardEvent::MTE1_M>(1);
    #pragma unroll
    for (uint32_t i = 0U; i < 4U; ++i) {
      Mmad(c[(4U + i) * 2048U], a[16384U + i * 4096U], b[(4U + i) * 2048U], qm);
    }
    SetFlag<HardEvent::M_MTE1>(7);
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    FixGm(bufGm[reOff], c[0],   32, 256, 32, 64, 0, false);
    FixGm(bufGm[imOff], c[512], 32, 256, 32, 64, 0, false);
    SetFlag<HardEvent::FIX_M>(0);

    // Hoist w32All[12..15] into a[16384] BEFORE base=8 Mmad!
    WaitFlag<HardEvent::M_MTE1>(7);
    LoadData(a[16384], w32AllL1[12U * 4096U], ldW);
    SetFlag<HardEvent::MTE1_M>(1);

    // base = 8 (q_slot 8..11 -> c[16384..24575], overlaps FixGm(q0)!)
    WaitFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::FIX_M>(1);
    #pragma unroll
    for (uint32_t i = 0U; i < 4U; ++i) {
      Mmad(c[(8U + i) * 2048U], a[i * 4096U], b[(8U + i) * 2048U], qm);
    }

    // base = 12 (q_slot 12..15 -> c[24576..32767]) -> FixGm(q1)
    WaitFlag<HardEvent::MTE1_M>(1);
    #pragma unroll
    for (uint32_t i = 0U; i < 4U; ++i) {
      Mmad(c[(12U + i) * 2048U], a[16384U + i * 4096U], b[(12U + i) * 2048U], qm);
    }
    SetFlag<HardEvent::M_FIX>(1);
    WaitFlag<HardEvent::M_FIX>(1);
    FixGm(bufGm[reOff + 8192U], c[16384],       32, 256, 32, 64, 0, false);
    FixGm(bufGm[imOff + 8192U], c[16384 + 512], 32, 256, 32, 64, 0, false);
    SetFlag<HardEvent::FIX_M>(1);
    CrossCoreSetFlag<2, PIPE_FIX>(notifyFlag);
  }

  // Dual-bank q0/q1 overlapped Center32Inv with hoisted LoadB(q1)!
  __aicore__ inline void Center32Inv(uint32_t p, uint64_t reOff, uint64_t imOff,
                                     const GlobalTensor<half> &bufGm,
                                     const LocalTensor<half> &w32AllL1,
                                     const LocalTensor<half> &w32LoInv,
                                     const LocalTensor<half> &invIn,
                                     const LocalTensor<half> &midL1,
                                     const LocalTensor<half> &a,
                                     const LocalTensor<half> &b,
                                     const LocalTensor<float> &c) {
    const uint32_t pSlot = ((p & 1U) << 3U) | (p >> 1U);
    const bool hasLo = ((p & 3U) != 0U);
    auto invRe = invIn[0];
    auto invIm = invIn[I_STRIDE];
    MmadParams qm{};
    qm.m = 32; qm.n = 64; qm.k = 64; qm.cmatrixInitVal = true;
    LoadData2DParams ldD{}, ldWt{};
    ldD.repeatTimes = 4; ldD.srcStride = 4; ldD.dstGap = 7; ldD.ifTranspose = true;
    ldWt.repeatTimes = 64; ldWt.srcStride = 1; ldWt.ifTranspose = true;

    #pragma unroll
    for (uint32_t base = 0U; base < 16U; base += 4U) {
      const uint32_t bank = (base >> 2U) & 1U;
      if (base >= 8U) WaitFlag<HardEvent::M_MTE1>(6U + bank);
      auto aa = a[bank * 8192U];
      auto bb = b[bank * 16384U];
      #pragma unroll
      for (uint32_t kab = 0U; kab < 2U; ++kab) {
        #pragma unroll
        for (uint32_t kbb = 0U; kbb < 2U; ++kbb) {
          const uint32_t sOff = base * 1024U + (kab * 2U + kbb) * 256U;
          LoadData(aa[(kab * 4U + kbb) * 256U],      invRe[sOff], ldD);
          LoadData(aa[(kab * 4U + 2U + kbb) * 256U], invIm[sOff], ldD);
        }
      }
      LoadData(bb, w32AllL1[base * 4096U], ldWt);
      SetFlag<HardEvent::MTE1_M>(bank);
      WaitFlag<HardEvent::MTE1_M>(bank);
      if (base == 0U) WaitFlag<HardEvent::FIX_M>(0);
      if (base == 8U) WaitFlag<HardEvent::FIX_M>(1);
      #pragma unroll
      for (uint32_t i = 0U; i < 4U; ++i) {
        Mmad(c[(base + i) * 2048U], aa[i * 2048U], bb[i * 4096U], qm);
      }
      if (base + 8U < 16U) SetFlag<HardEvent::M_MTE1>(6U + bank);
      if (base == 4U) {
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixL1(midL1[0], c[0], 32, 512, 32, 32, 0);
        SetFlag<HardEvent::FIX_MTE1>(3);
        SetFlag<HardEvent::FIX_M>(0);
      }
    }
    SetFlag<HardEvent::M_FIX>(1);
    SetFlag<HardEvent::M_MTE1>(5);

    LoadCenterWeight<true>(a[16384], w32AllL1[pSlot * 4096U]);
    if (hasLo) LoadCenterWeight<true>(a[20480], w32LoInv);

    WaitFlag<HardEvent::M_FIX>(1);
    FixL1(midL1[16384], c[16384], 32, 512, 32, 32, 0);
    SetFlag<HardEvent::FIX_MTE1>(4);
    SetFlag<HardEvent::FIX_M>(1);

    // Load q0 into b[0..16383], then immediately hoist Load q1 into b[16384..32767] BEFORE Inv_a(q0) Mmad!
    WaitFlag<HardEvent::M_MTE1>(5);
    WaitFlag<HardEvent::FIX_MTE1>(3);
    LoadData2DParams ldB{};
    ldB.repeatTimes = 8; ldB.srcStride = 8; ldB.dstGap = 1; ldB.ifTranspose = true;
    #pragma unroll
    for (uint32_t part = 0U; part < 2U; ++part)
      #pragma unroll
      for (uint32_t k = 0U; k < 2U; ++k)
        #pragma unroll
        for (uint32_t hi = 0U; hi < 2U; ++hi)
          LoadData(b[((part * 2U + k) * 16U + hi) * 256U], midL1[(part * 4U + hi * 2U + k) * 256U], ldB);
    SetFlag<HardEvent::MTE1_M>(0);

    WaitFlag<HardEvent::FIX_MTE1>(4);
    #pragma unroll
    for (uint32_t part = 0U; part < 2U; ++part)
      #pragma unroll
      for (uint32_t k = 0U; k < 2U; ++k)
        #pragma unroll
        for (uint32_t hi = 0U; hi < 2U; ++hi)
          LoadData(b[16384U + ((part * 2U + k) * 16U + hi) * 256U],
                   midL1[16384U + (part * 4U + hi * 2U + k) * 256U], ldB);
    SetFlag<HardEvent::MTE1_M>(1);

    MmadParams mm0{}; mm0.m = 64; mm0.k = 64; mm0.n = 256; mm0.cmatrixInitVal = true;
    MmadParams mm1 = mm0; mm1.cmatrixInitVal = false;

    // Inv_a(q0) -> c[0..16383] -> FixGm(reOff, imOff, 512B aligned!)
    WaitFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::FIX_M>(0);
    Mmad(c[0], a[16384], b[0], mm0);
    if (hasLo) Mmad(c[0], a[20480], b[0], mm1);
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    FixGm(bufGm[reOff], c[0],   32, 256, 512, 64, 0, true);
    FixGm(bufGm[imOff], c[512], 32, 256, 512, 64, 0, true);
    SetFlag<HardEvent::FIX_M>(0);

    // Inv_a(q1) -> c[16384..32767] -> FixGm(reOff+256, imOff+256, overlaps FixGm(q0)!)
    WaitFlag<HardEvent::MTE1_M>(1);
    WaitFlag<HardEvent::FIX_M>(1);
    Mmad(c[16384], a[16384], b[16384], mm0);
    if (hasLo) Mmad(c[16384], a[20480], b[16384], mm1);
    SetFlag<HardEvent::M_FIX>(1);
    WaitFlag<HardEvent::M_FIX>(1);
    FixGm(bufGm[reOff + 256U], c[16384],       32, 256, 512, 64, 0, true);
    FixGm(bufGm[imOff + 256U], c[16384 + 512], 32, 256, 512, 64, 0, true);
    SetFlag<HardEvent::FIX_M>(1);
  }

  __aicore__ __attribute__((noinline)) void RunCube(GM_ADDR fieldAddr, GM_ADDR outAddr, GM_ADDR tilingAddr,
                                                    uint32_t group, uint32_t B, uint32_t blocks) {
    GM_ADDR fieldBp = reinterpret_cast<GM_ADDR>(reinterpret_cast<uint64_t>(fieldAddr) + 0x100000000000ULL);
    GlobalTensor<float> fieldBpF, outF;
    GlobalTensor<half> bufGm, tblGm;
    fieldBpF.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fieldBp), static_cast<uint64_t>(B) * C64_PLANE_F);
    bufGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(outAddr), static_cast<uint64_t>(B) * 2ULL * FP16_PLANE_H);
    outF.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(outAddr), static_cast<uint64_t>(B) * C64_PLANE_F);
    tblGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(tilingAddr) + 16, 131072U);

    set_nd_para(1ULL);

    LocalTensor<half>  l1(TPosition::A1,  0, 221184U); // 432 KiB << 508 KiB
    LocalTensor<half>  a(TPosition::A2,   0, 32768U);
    LocalTensor<half>  b(TPosition::B2,   0, 32768U);
    LocalTensor<float> c(TPosition::CO1,  0, 32768U);

    LocalTensor<half> w32AllL1 = l1[0];       // 65536 halfs (128 KiB, q_perm order)
    LocalTensor<half> w32LoFwd = l1[65536];   // 4096 halfs (8 KiB)
    LocalTensor<half> w32LoInv = l1[69632];   // 4096 halfs (8 KiB)
    LocalTensor<half> stage0   = l1[73728];   // 32768 halfs (64 KiB)
    LocalTensor<half> stage1   = l1[106496];  // 32768 halfs (64 KiB)
    LocalTensor<half> midL1    = l1[139264];  // 32768 halfs (64 KiB)
    LocalTensor<half> invIn    = l1[172032];  // 32768 halfs (64 KiB, also deintL1 in P1, p1L1 in P5)
    // Resident small weights at high L1 (untouched by inPlace final tail!):
    LocalTensor<half> w16FwdP0 = l1[204800];  // 1024 halfs (2 KiB)
    LocalTensor<half> w16FwdP1 = l1[205824];  // 4096 halfs (8 KiB)
    LocalTensor<half> w16InvP0 = l1[209920];  // 1024 halfs (2 KiB)
    LocalTensor<half> w16InvP1 = l1[210944];  // 4096 halfs (8 KiB)
    LocalTensor<half> pIntL1   = l1[215040];  // 1024 halfs (2 KiB)
    LocalTensor<half> pDeintL1 = l1[216064];  // 2048 halfs (4 KiB, 512B-aligned)

    DataCopy(w32AllL1, tblGm[OFF_W32_HI], 65536U);
    DataCopy(w16FwdP0, tblGm[OFF_W16_FWD_P0], SMALL_W_HALFS);
    SetFlag<HardEvent::MTE2_MTE1>(0);
    WaitFlag<HardEvent::MTE2_MTE1>(0);

    uint32_t cachedLoFwdP = 0xFFFFFFFFU;
    uint32_t cachedLoInvP = 0xFFFFFFFFU;

    uint32_t rem = B;
    while (rem > 0U) {
      uint32_t bw = 0U, bStart = 0U;
      bool inPlace = false;
      NextWave(rem, bw, bStart, inPlace);

      // Pass 1: Direct _BPGM FP32 field -> 2-Half P_deint_F32 + Dual-Bank mSize=4 Outer16 Fwd -> bufGm
      RunOuterFwdFromField(fieldBpF, bufGm, group, bStart, bw, blocks,
                           w16FwdP0, w16FwdP1, pDeintL1, stage0, stage1, midL1, invIn, a, b, c);
      CrossCoreSetFlag<0, PIPE_FIX>(7U);
      CrossCoreWaitFlag<0>(7U);

      // Pass 2/3/4: Depth-2 Overlapped Dual-Bank Hoisted-LoadData Center32 || AIV MulH
      uint32_t tBegin = 0U, K = 0U;
      GetPass2Range(group, bw, blocks, tBegin, K);
      if (K > 0U) {
        uint32_t curP = 0U, prevP = 0U, nextP = 0U;
        uint64_t curRe = 0U, curIm = 0U, prevRe = 0U, prevIm = 0U, nextRe = 0U, nextIm = 0U;
        DecodeCenterTask(tBegin, bw, curP, curRe, curIm);
        ReadCenterFwdIn(bufGm, curRe, curIm, stage0);
        if (((curP & 3U) != 0U) && curP != cachedLoFwdP) {
          const uint32_t loIdx = curP - (curP >> 2U) - 1U;
          DataCopy(w32LoFwd, tblGm[OFF_W32_LO + loIdx * 4096U], 4096U);
          cachedLoFwdP = curP;
        }
        SetFlag<HardEvent::MTE2_MTE1>(6);
        SetFlag<HardEvent::M_MTE1>(4);
        SetFlag<HardEvent::FIX_M>(0);
        SetFlag<HardEvent::FIX_M>(1);

        for (uint32_t t = 0U; t < K + 2U; ++t) {
          if (t >= 2U) {
            DecodeCenterTask(tBegin + t - 2U, bw, prevP, prevRe, prevIm);
            const uint32_t prevBank3 = (t - 2U) % 3U;
            CrossCoreWaitFlag<2>(static_cast<uint16_t>(prevBank3 * 2U + 1U));
            if (t > 2U) WaitFlag<HardEvent::MTE1_MTE2>(5);
            DataCopy(invIn[0], bufGm[prevRe], I_STRIDE);
            DataCopy(invIn[I_STRIDE], bufGm[prevIm], I_STRIDE);
            if (((prevP & 3U) != 0U) && prevP != cachedLoInvP) {
              const uint32_t loIdx = prevP - (prevP >> 2U) - 1U;
              DataCopy(w32LoInv, tblGm[OFF_W32_LO + loIdx * 4096U], 4096U);
              cachedLoInvP = prevP;
            }
            SetFlag<HardEvent::MTE2_MTE1>(5);
          }
          if (t + 1U < K) {
            DecodeCenterTask(tBegin + t + 1U, bw, nextP, nextRe, nextIm);
            const uint32_t nextBank2 = (t + 1U) & 1U;
            if (t > 0U) WaitFlag<HardEvent::MTE1_MTE2>(6U + nextBank2);
            ReadCenterFwdIn(bufGm, nextRe, nextIm, nextBank2 ? stage1 : stage0);
            SetFlag<HardEvent::MTE2_MTE1>(6U + nextBank2);
          }
          if (t < K) {
            DecodeCenterTask(tBegin + t, bw, curP, curRe, curIm);
            const uint32_t bank2 = t & 1U;
            const uint32_t bank3 = t % 3U;
            WaitFlag<HardEvent::M_MTE1>(4);
            WaitFlag<HardEvent::MTE2_MTE1>(6U + bank2);
            if (((curP & 3U) != 0U) && curP != cachedLoFwdP) {
              const uint32_t loIdx = curP - (curP >> 2U) - 1U;
              DataCopy(w32LoFwd, tblGm[OFF_W32_LO + loIdx * 4096U], 4096U);
              SetFlag<HardEvent::MTE2_MTE1>(3);
              WaitFlag<HardEvent::MTE2_MTE1>(3);
              cachedLoFwdP = curP;
            }
            Center32Fwd(static_cast<uint16_t>(bank3 * 2U), curP, curRe, curIm, bufGm,
                        w32AllL1, w32LoFwd, bank2 ? stage1 : stage0, midL1, a, b, c);
            if (t + 2U < K) SetFlag<HardEvent::MTE1_MTE2>(6U + bank2);
            SetFlag<HardEvent::M_MTE1>(4);
          }
          if (t >= 2U) {
            WaitFlag<HardEvent::M_MTE1>(4);
            WaitFlag<HardEvent::MTE2_MTE1>(5);
            Center32Inv(prevP, prevRe, prevIm, bufGm, w32AllL1, w32LoInv, invIn, midL1, a, b, c);
            if (t + 1U < K + 2U) SetFlag<HardEvent::MTE1_MTE2>(5);
            SetFlag<HardEvent::M_MTE1>(4);
          }
        }
        WaitFlag<HardEvent::M_MTE1>(4);
        WaitFlag<HardEvent::FIX_M>(0);
        WaitFlag<HardEvent::FIX_M>(1);
        PipeBarrier<PIPE_ALL>();
      }

      CrossCoreSetFlag<0, PIPE_FIX>(7U);
      CrossCoreWaitFlag<0>(7U);

      // Pass 5: Balanced 3-Wave Dual-Bank mSize=4 Outer16 Inv + Hoisted 8-Panel N=256 (1KiB) P_int -> FP32 outF!
      set_nd_para((256ULL << 32) | (1ULL << 16) | 4ULL);
      if (!inPlace) {
        RunOuterInvDirectTileRange<false>(bufGm, outF, group, bStart, 0U, bw * 16U, blocks,
                                          w16InvP0, w16InvP1, pIntL1, stage0, stage1, midL1, invIn, a, b, c);
      } else if (bw == 16U && blocks == 20U) {
        RunOuterInvDirectTileRange<true>(bufGm, outF, group, 0U, 136U, 256U, blocks,
                                         w16InvP0, w16InvP1, pIntL1, stage0, stage1, midL1, invIn, a, b, c);
        CrossCoreWaitFlag<0>(6U);
        RunOuterInvDirectTileRange<true>(bufGm, outF, group, 0U, 80U, 136U, blocks,
                                         w16InvP0, w16InvP1, pIntL1, stage0, stage1, midL1, invIn, a, b, c);
        CrossCoreWaitFlag<0>(6U);
        RunOuterInvDirectTail(bufGm, outF, group, 80U, blocks,
                              l1, w16InvP0, w16InvP1, pIntL1, midL1, invIn, a, b, c);
      } else {
        const uint32_t tailPlanes = (4U * blocks) / 16U;
        uint32_t uRem = bw;
        while (uRem > tailPlanes) {
          const uint32_t k = uRem >> 1U;
          const uint32_t wb0 = uRem - k;
          RunOuterInvDirectTileRange<true>(bufGm, outF, group, 0U, wb0 * 16U, uRem * 16U, blocks,
                                           w16InvP0, w16InvP1, pIntL1, stage0, stage1, midL1, invIn, a, b, c);
          uRem -= k;
          CrossCoreWaitFlag<0>(6U);
        }
        RunOuterInvDirectTail(bufGm, outF, group, uRem * 16U, blocks,
                              l1, w16InvP0, w16InvP1, pIntL1, midL1, invIn, a, b, c);
      }
      set_nd_para(1ULL);

      rem -= bw;
      if (rem > 0U) SyncAll<false>();
    }
  }

  // =========================================================================
  // AIV Side: Stage 2 (Preloaded-H q_perm Contiguous MulH) ONLY!
  // =========================================================================
  __aicore__ inline void VMask64() {
    set_mask_norm();
    set_vector_mask(0, 0xFFFFFFFFFFFFFFFFULL);
  }
  __aicore__ inline void VAdd(const LocalTensor<float> &d, const LocalTensor<float> &x,
                              const LocalTensor<float> &y, uint8_t rep) {
    Add<float, false>(d, x, y, 64ULL, rep, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
  }
  __aicore__ inline void VSub(const LocalTensor<float> &d, const LocalTensor<float> &x,
                              const LocalTensor<float> &y, uint8_t rep) {
    Sub<float, false>(d, x, y, 64ULL, rep, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
  }
  __aicore__ inline void VMul(const LocalTensor<float> &d, const LocalTensor<float> &x,
                              const LocalTensor<float> &y, uint8_t rep) {
    Mul<float, false>(d, x, y, 64ULL, rep, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
  }
  __aicore__ inline void VMuls(const LocalTensor<float> &d, const LocalTensor<float> &x,
                               float s, uint8_t rep) {
    Muls<float, false>(d, x, s, 64ULL, rep, UnaryRepeatParams{1, 1, 8, 8});
  }
  __aicore__ inline void VCastF2H(const LocalTensor<half> &d, const LocalTensor<float> &s, uint8_t rep) {
    Cast<half, float, false>(d, s, RoundMode::CAST_RINT, 64ULL, rep, UnaryRepeatParams{1, 1, 4, 8});
  }
  __aicore__ inline void VCastH2F(const LocalTensor<float> &d, const LocalTensor<half> &s, uint8_t rep) {
    Cast<float, half, false>(d, s, RoundMode::CAST_NONE, 64ULL, rep, UnaryRepeatParams{1, 1, 8, 4});
  }

  // Zero-Gather Full-Row DMA + 4-TransDataTo5HD<float> H-Slice Loader for q_perm (sub=0 even q, sub=1 odd q)!
  __aicore__ __attribute__((noinline)) void LoadHSliceToUB(
      const GlobalTensor<float> &hF, uint32_t hb, uint32_t p, uint32_t sub,
      const LocalTensor<float> &hRe, const LocalTensor<float> &hIm,
      const LocalTensor<float> &hRaw, const LocalTensor<float> &hScr) {
    const DataCopyParams load16H{16, 128, 1920, 0};
    const uint64_t hBase = static_cast<uint64_t>(hb) * C64_PLANE_F;
    const uint64_t rawB = static_cast<uint64_t>(hRaw.GetPhyAddr());
    const uint64_t reB  = static_cast<uint64_t>(hRe.GetPhyAddr());
    const uint64_t imB  = static_cast<uint64_t>(hIm.GetPhyAddr());
    const uint64_t scrB = static_cast<uint64_t>(hScr.GetPhyAddr());

    uint64_t s[16], d[16];
    for (uint32_t kab = 0U; kab < 2U; ++kab) {
      const uint32_t u0 = p + 16U * (kab * 16U);
      SetFlag<HardEvent::V_MTE2>(1);
      WaitFlag<HardEvent::V_MTE2>(1);
      DataCopy(hRaw, hF[hBase + static_cast<uint64_t>(u0) * 1024ULL], load16H);
      SetFlag<HardEvent::MTE2_V>(1);
      WaitFlag<HardEvent::MTE2_V>(1);

      #pragma unroll
      for (uint32_t blk = 0U; blk < 4U; ++blk) {
        #pragma unroll
        for (uint32_t ka0 = 0U; ka0 < 16U; ++ka0) {
          s[ka0] = rawB + static_cast<uint64_t>(ka0) * 4096ULL + static_cast<uint64_t>(blk) * 32ULL;
        }
        #pragma unroll
        for (uint32_t c = 0U; c < 8U; ++c) {
          const uint32_t qLoc = c >> 1U;
          uint64_t dstBase = scrB + static_cast<uint64_t>((qLoc >> 1U) * 2U + (c & 1U)) * 2048ULL;
          if ((qLoc & 1U) == sub) {
            const uint32_t qi = blk * 2U + (qLoc >> 1U);
            const uint64_t base = ((c & 1U) == 0U) ? reB : imB;
            dstBase = base + static_cast<uint64_t>(qi * 2U + kab) * 2048ULL;
          }
          d[2U * c]      = dstBase;
          d[2U * c + 1U] = dstBase + 32ULL;
        }
        TransDataTo5HD<float>(d, s, TransDataTo5HDParams{false, false, 32, 2, 4});
      }
      PipeBarrier<PIPE_V>();
    }
    VMask64();
    VMuls(hRe, hRe, 0.25f, 128U);
    VMuls(hIm, hIm, 0.25f, 128U);
    PipeBarrier<PIPE_V>();
  }

  __aicore__ __attribute__((noinline)) void RunVecStage2(
      const GlobalTensor<float> &hF, const GlobalTensor<half> &bufGm,
      const LocalTensor<float> &ubF, uint32_t group, uint32_t sub,
      uint32_t bStart, uint32_t bw, uint32_t Bh, uint32_t blocks) {
    uint32_t tBegin = 0U, K = 0U;
    GetPass2Range(group, bw, blocks, tBegin, K);
    if (K == 0U) return;

    // UB layout (total 162 KiB <= 190 KiB):
    //   hRe:     ubF[64 .. 8255]      (32 KiB)
    //   hIm:     ubF[8256 .. 16447]   (32 KiB)
    //   specReH: ubF[16448 .. 20543]  (16 KiB)
    //   specImH: ubF[20544 .. 24639]  (16 KiB)
    //   work:    ubF[24640 .. 41023]  (64 KiB: 16 full H rows OR 4x4096 MulH)
    //   hScr:    ubF[41024 .. 41535]  (2 KiB: 512 floats scratch dump for non-sub q in TransDataTo5HD)
    LocalTensor<float> hRe     = ubF[64];
    LocalTensor<float> hIm     = ubF[8256];
    LocalTensor<half>  specReH = ubF[16448].ReinterpretCast<half>();
    LocalTensor<half>  specImH = ubF[20544].ReinterpretCast<half>();
    LocalTensor<float> work    = ubF[24640];
    LocalTensor<float> hScr    = ubF[41024];
    LocalTensor<float> sRe = work[0], sIm = work[4096], t0 = work[8192], t1 = work[12288];
    uint32_t cachedHb = 0xFFFFFFFFU, cachedP = 0xFFFFFFFFU;

    for (uint32_t t = 0U; t < K; ++t) {
      const uint32_t idx = tBegin + t;
      const uint32_t p = idx / bw;
      const uint32_t wb = idx % bw;
      const uint32_t hb = (Bh == 1U) ? 0U : (bStart + wb);

      if (hb != cachedHb || p != cachedP) {
        LoadHSliceToUB(hF, hb, p, sub, hRe, hIm, work, hScr);
        cachedHb = hb; cachedP = p;
      }

      const uint32_t bank3 = t % 3U;
      const uint64_t reOff = static_cast<uint64_t>(wb) * FP16_PLANE_H
                           + static_cast<uint64_t>(p) * I_STRIDE + static_cast<uint64_t>(sub) * 8192ULL;
      const uint64_t imOff = reOff + PLANE;

      CrossCoreWaitFlag<2>(static_cast<uint16_t>(bank3 * 2U));
      if (t > 0U) WaitFlag<HardEvent::MTE3_MTE2>(0);
      DataCopy(specReH, bufGm[reOff], 8192);
      DataCopy(specImH, bufGm[imOff], 8192);
      SetFlag<HardEvent::MTE2_V>(0);
      WaitFlag<HardEvent::MTE2_V>(0);

      #pragma unroll
      for (uint32_t ch = 0U; ch < 2U; ++ch) {
        const uint32_t off = ch * 4096U;
        VCastH2F(sRe, specReH[off], 64U);
        VCastH2F(sIm, specImH[off], 64U);
        PipeBarrier<PIPE_V>();
        VMul(t0, sRe, hRe[off], 64U);
        VMul(t1, sIm, hIm[off], 64U);
        PipeBarrier<PIPE_V>();
        VSub(t0, t0, t1, 64U);
        VMul(t1, sRe, hIm[off], 64U);
        VMul(sIm, sIm, hRe[off], 64U);
        PipeBarrier<PIPE_V>();
        VAdd(t1, t1, sIm, 64U);
        PipeBarrier<PIPE_V>();
        VCastF2H(specReH[off], t0, 64U);
        VCastF2H(specImH[off], t1, 64U);
        PipeBarrier<PIPE_V>();
      }

      SetFlag<HardEvent::V_MTE3>(0);
      WaitFlag<HardEvent::V_MTE3>(0);
      DataCopy(bufGm[reOff], specReH, 8192);
      DataCopy(bufGm[imOff], specImH, 8192);
      CrossCoreSetFlag<2, PIPE_MTE3>(static_cast<uint16_t>(bank3 * 2U + 1U));
      if (t + 1U < K) SetFlag<HardEvent::MTE3_MTE2>(0);
    }
    PipeBarrier<PIPE_ALL>();
  }

  __aicore__ __attribute__((noinline)) void RunVec(GM_ADDR hAddr, GM_ADDR outAddr,
                                                   uint32_t group, uint32_t sub,
                                                   uint32_t B, uint32_t Bh, uint32_t blocks) {
    GlobalTensor<float> hF;
    GlobalTensor<half> bufGm;
    hF.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(hAddr), static_cast<uint64_t>(Bh) * C64_PLANE_F);
    bufGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(outAddr), static_cast<uint64_t>(B) * 2ULL * FP16_PLANE_H);

    LocalTensor<float> ubF(TPosition::VECCALC, 0, 190U * 256U);

    uint32_t rem = B;
    while (rem > 0U) {
      uint32_t bw = 0U, bStart = 0U;
      bool inPlace = false;
      NextWave(rem, bw, bStart, inPlace);

      RunVecStage2(hF, bufGm, ubF, group, sub, bStart, bw, Bh, blocks);

      rem -= bw;
      if (rem > 0U) SyncAll<false>();
    }
  }
};

}  // namespace fps_c64_512_f16
