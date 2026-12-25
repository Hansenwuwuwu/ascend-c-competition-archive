#pragma once
#include "kernel_operator.h"
#include "fused_prop_step_tiling.h"

namespace fps_f32_512_3f16 {
using namespace AscendC;

// PATH 21 (MIX_AIC_1_2, 0 B WS): 3xFP16 (R=32xS=16, B=1024, d3=1) Magic-Constant Ozaki + AIV-UB-Stash for fp32 512x512 (B>=2, blk=16).
class KernelF32_512_3F16 {
public:
  static constexpr uint32_t N = 512U, ROW_H = 512U, SLICE_H = 262144U, PLANE_F = 262144U, OUTER_STRIDE_H = 8192U;
  static constexpr uint64_t BPGM_OFFSET = 0x100000000000ULL;
  static constexpr uint32_t OFF_H32_FWD = 0U, OFF_H32_INV = 3072U, OFF_ROW_FWD = 6144U, OFF_ROW_INV = 55296U;
  static constexpr uint32_t OFF_SCALE = 104448U, OFF_NEGI = 105472U, OFF_COLC1 = 106496U, OFF_COLC0 = 107008U;
  static constexpr uint32_t OFF_COLS0 = 107520U, OFF_ONES = 108032U, AIC_TBL_H = 110080U, OFF_AIV_IDX_B = 220160U;
  static constexpr uint32_t R_SCALE = 0U, R_NEGI = 1024U, R_Q2_C1 = 2048U, R_Q1_C0 = 3584U, R_Y0_S0 = 5120U;
  static constexpr uint32_t WS_W2 = 0U, WS_W3 = 3072U, WS_W1 = 5120U, WS_W0 = 7168U;

  __aicore__ inline void Run(GM_ADDR fieldAddr, GM_ADDR hAddr, GM_ADDR outAddr, GM_ADDR tilingAddr,
                             const FusedPropStepTilingHeader &t) {
    GM_ADDR payloadAddr = tilingAddr + sizeof(FusedPropStepTilingHeader);
    if ASCEND_IS_AIC {
      RunCube(outAddr, payloadAddr, static_cast<uint32_t>(GetBlockIdx()), t.B, t.usedCores);
    }
    if ASCEND_IS_AIV {
      const uint32_t ratio = static_cast<uint32_t>(GetTaskRation());
      const uint32_t group = static_cast<uint32_t>(GetBlockIdx()) / ratio;
      const uint32_t sub = static_cast<uint32_t>(GetSubBlockIdx());
      RunVec(fieldAddr, hAddr, outAddr, payloadAddr, group, sub, t.B, t.Bh, t.norm);
    }
  }

private:
  __aicore__ inline void AicBarrier() { CrossCoreSetFlag<0, PIPE_FIX>(7U); CrossCoreWaitFlag<0>(7U); }
  __aicore__ inline void LoadWSl(const LocalTensor<half> &d, const LocalTensor<half> &s, uint32_t n) {
    LoadData2DParams ld{}; ld.repeatTimes = static_cast<uint8_t>(2U * n); ld.srcStride = 2; ld.ifTranspose = false;
    LoadData(d[0U], s[0U], ld); LoadData(d[n * 512U], s[256U], ld);
  }
  __aicore__ inline void LoadH32Set(const LocalTensor<half> &d, const LocalTensor<half> &s3) {
    LoadWSl(d[WS_W2], s3[0U], 3U); LoadWSl(d[WS_W3], s3[1024U], 2U);
    LoadWSl(d[WS_W1], s3[0U], 2U); LoadWSl(d[WS_W0], s3[0U], 1U);
  }
  template <bool INV>
  __aicore__ inline void LoadMpgSet(const LocalTensor<half> &d, const LocalTensor<half> &tbl, uint32_t pg) {
    const uint32_t b = (INV ? OFF_ROW_INV : OFF_ROW_FWD) + (pg >> 2U) * 12288U + (pg & 3U) * 1024U;
    LoadData2DParams ld{}; ld.repeatTimes = 2; ld.srcStride = 2; ld.ifTranspose = false;
    #pragma unroll
    for (uint32_t s = 0U; s < 3U; ++s) {
      LoadData(d[WS_W2 + s * 512U], tbl[b + s * 4096U], ld);
      LoadData(d[WS_W2 + 1536U + s * 512U], tbl[b + s * 4096U + 256U], ld);
    }
    #pragma unroll
    for (uint32_t s = 0U; s < 2U; ++s) {
      LoadData(d[WS_W3 + s * 512U], tbl[b + (s + 1U) * 4096U], ld);
      LoadData(d[WS_W3 + 1024U + s * 512U], tbl[b + (s + 1U) * 4096U + 256U], ld);
      LoadData(d[WS_W1 + s * 512U], tbl[b + s * 4096U], ld);
      LoadData(d[WS_W1 + 1024U + s * 512U], tbl[b + s * 4096U + 256U], ld);
    }
    LoadData(d[WS_W0], tbl[b], ld); LoadData(d[WS_W0 + 512U], tbl[b + 256U], ld);
  }
  __aicore__ inline void LoadK48(const LocalTensor<half> &d, const LocalTensor<half> &mS, const LocalTensor<half> &cC) {
    LoadData2DParams l2{}; l2.repeatTimes = 2; l2.srcStride = 2; l2.ifTranspose = false;
    LoadData2DParams l1{}; l1.repeatTimes = 1; l1.srcStride = 1; l1.ifTranspose = false;
    LoadData(d[0U], mS[0U], l2); LoadData(d[512U], cC[0U], l1);
    LoadData(d[768U], mS[256U], l2); LoadData(d[1280U], cC[256U], l1);
  }
  __aicore__ inline void LoadB128(const LocalTensor<half> &d, const LocalTensor<half> &s) {
    LoadData2DParams ld{}; ld.repeatTimes = 8; ld.srcStride = 2; ld.ifTranspose = true;
    LoadData(d[0U], s[0U], ld); LoadData(d[2048U], s[256U], ld);
  }
  __aicore__ inline void FixL1(const LocalTensor<half> &d, const LocalTensor<float> &s) {
    copy_matrix_cc_to_cbuf(reinterpret_cast<__cbuf__ half *>(d.GetPhyAddr()),
                           reinterpret_cast<__cc__ float *>(s.GetPhyAddr()), 0, 128U, 32U, 32U, 32U, 0, QuantMode_t::F322F16, 0, false, false);
  }
  __aicore__ inline void FixGm(const GlobalTensor<half> &d, uint64_t o, const LocalTensor<float> &s, uint32_t st, bool n2n) {
    copy_matrix_cc_to_gm(const_cast<__gm__ half *>(d.GetPhyAddr()) + o,
                         reinterpret_cast<__cc__ float *>(s.GetPhyAddr()), 0, 128U, 32U, st, 32U, 0, QuantMode_t::F322F16, 0, false, n2n);
  }

  template <bool TO_GM, bool NZ2ND>
  __aicore__ inline void CarryDual(const GlobalTensor<half> &gm, uint64_t oA, uint64_t oB, uint32_t st,
    const LocalTensor<half> &tA, const LocalTensor<half> &tB, const LocalTensor<half> &aR,
    const LocalTensor<half> &qA, const LocalTensor<half> &qB, const LocalTensor<half> &bQA, const LocalTensor<half> &bQB,
    const LocalTensor<float> &cA, const LocalTensor<float> &cB) {
    constexpr uint32_t E = 4096U;
    MmadParams m32{}; m32.m = 32; m32.n = 128; m32.k = 32; m32.cmatrixInitVal = false;
    MmadParams m48{}; m48.m = 32; m48.n = 128; m48.k = 48; m48.cmatrixInitVal = false;
    MmadParams m48i = m48; m48i.cmatrixInitVal = true;
    LocalTensor<half> aS = aR[R_SCALE], aN = aR[R_NEGI], aQ2 = aR[R_Q2_C1], aQ1 = aR[R_Q1_C0], aY0 = aR[R_Y0_S0];

    WaitFlag<HardEvent::M_FIX>(0); FixL1(qA, cA[3U * E]); SetFlag<HardEvent::FIX_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(0); WaitFlag<HardEvent::FIX_MTE1>(0); LoadB128(bQA, qA); SetFlag<HardEvent::MTE1_M>(0); SetFlag<HardEvent::MTE1_FIX>(0);

    WaitFlag<HardEvent::M_FIX>(1); FixL1(qB, cB[3U * E]); SetFlag<HardEvent::FIX_MTE1>(1);
    WaitFlag<HardEvent::MTE1_M>(0); Mmad(cA[2U * E], aS, bQA, m32); SetFlag<HardEvent::M_FIX>(0); SetFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1); WaitFlag<HardEvent::FIX_MTE1>(1); LoadB128(bQB, qB); SetFlag<HardEvent::MTE1_M>(1); SetFlag<HardEvent::MTE1_FIX>(1);

    WaitFlag<HardEvent::MTE1_FIX>(0); WaitFlag<HardEvent::M_FIX>(0); FixL1(qA, cA[2U * E]); SetFlag<HardEvent::FIX_MTE1>(0);
    WaitFlag<HardEvent::MTE1_M>(1); Mmad(cB[2U * E], aS, bQB, m32); SetFlag<HardEvent::M_FIX>(1); SetFlag<HardEvent::M_MTE1>(1);
    WaitFlag<HardEvent::M_MTE1>(0); WaitFlag<HardEvent::FIX_MTE1>(0); LoadB128(bQA, qA); SetFlag<HardEvent::MTE1_M>(0); SetFlag<HardEvent::MTE1_FIX>(0);

    WaitFlag<HardEvent::MTE1_FIX>(1); WaitFlag<HardEvent::M_FIX>(1); FixL1(qB, cB[2U * E]); SetFlag<HardEvent::FIX_MTE1>(1);
    WaitFlag<HardEvent::MTE1_M>(0); Mmad(cA[1U * E], aQ2, bQA, m48); SetFlag<HardEvent::M_FIX>(0); SetFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1); WaitFlag<HardEvent::FIX_MTE1>(1); LoadB128(bQB, qB); SetFlag<HardEvent::MTE1_M>(1); SetFlag<HardEvent::MTE1_FIX>(1);

    WaitFlag<HardEvent::MTE1_FIX>(0); WaitFlag<HardEvent::M_FIX>(0); FixL1(qA, cA[1U * E]); SetFlag<HardEvent::FIX_MTE1>(0);
    WaitFlag<HardEvent::MTE1_M>(1); Mmad(cB[1U * E], aQ2, bQB, m48); SetFlag<HardEvent::M_FIX>(1); SetFlag<HardEvent::M_MTE1>(1);
    WaitFlag<HardEvent::M_MTE1>(0); WaitFlag<HardEvent::FIX_MTE1>(0); LoadB128(bQA, qA); SetFlag<HardEvent::MTE1_M>(0); SetFlag<HardEvent::MTE1_FIX>(0);

    WaitFlag<HardEvent::MTE1_FIX>(1); WaitFlag<HardEvent::M_FIX>(1); FixL1(qB, cB[1U * E]); SetFlag<HardEvent::FIX_MTE1>(1);
    WaitFlag<HardEvent::MTE1_M>(0);
    Mmad(cA[0U * E], aQ1, bQA, m48); SetFlag<HardEvent::M_FIX>(0);
    Mmad(cA[1U * E], aN, bQA, m32); SetFlag<HardEvent::M_FIX>(2); SetFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1); WaitFlag<HardEvent::FIX_MTE1>(1); LoadB128(bQB, qB); SetFlag<HardEvent::MTE1_M>(1); SetFlag<HardEvent::MTE1_FIX>(1);

    WaitFlag<HardEvent::MTE1_FIX>(0); WaitFlag<HardEvent::M_FIX>(0); FixL1(qA, cA[0U * E]); SetFlag<HardEvent::FIX_MTE1>(0);
    WaitFlag<HardEvent::MTE1_M>(1);
    Mmad(cB[0U * E], aQ1, bQB, m48); SetFlag<HardEvent::M_FIX>(1);
    Mmad(cB[1U * E], aN, bQB, m32); SetFlag<HardEvent::M_FIX>(3); SetFlag<HardEvent::M_MTE1>(1);
    WaitFlag<HardEvent::M_MTE1>(0); WaitFlag<HardEvent::FIX_MTE1>(0); LoadB128(bQA, qA); SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::M_FIX>(2);
    if constexpr (TO_GM) FixGm(gm, oA + 2ULL * SLICE_H, cA[1U * E], st, NZ2ND); else FixL1(tA[8192U], cA[1U * E]);

    WaitFlag<HardEvent::MTE1_FIX>(1); WaitFlag<HardEvent::M_FIX>(1); FixL1(qB, cB[0U * E]); SetFlag<HardEvent::FIX_MTE1>(1);
    WaitFlag<HardEvent::MTE1_M>(0);
    Mmad(cA[0U * E], aN, bQA, m32); SetFlag<HardEvent::M_FIX>(0);
    Mmad(cA[3U * E], aY0, bQA, m48i); SetFlag<HardEvent::M_FIX>(2);
    WaitFlag<HardEvent::M_MTE1>(1); WaitFlag<HardEvent::FIX_MTE1>(1); LoadB128(bQB, qB); SetFlag<HardEvent::MTE1_M>(1);
    WaitFlag<HardEvent::M_FIX>(3);
    if constexpr (TO_GM) FixGm(gm, oB + 2ULL * SLICE_H, cB[1U * E], st, NZ2ND); else FixL1(tB[8192U], cB[1U * E]);

    WaitFlag<HardEvent::MTE1_M>(1);
    Mmad(cB[0U * E], aN, bQB, m32); SetFlag<HardEvent::M_FIX>(1);
    Mmad(cB[3U * E], aY0, bQB, m48i); SetFlag<HardEvent::M_FIX>(3);
    SetFlag<HardEvent::M_MTE1>(4);

    WaitFlag<HardEvent::M_FIX>(0); if constexpr (TO_GM) FixGm(gm, oA + SLICE_H, cA[0U], st, NZ2ND); else FixL1(tA[4096U], cA[0U]);
    WaitFlag<HardEvent::M_FIX>(2); if constexpr (TO_GM) FixGm(gm, oA, cA[3U * E], st, NZ2ND); else FixL1(tA[0U], cA[3U * E]);
    WaitFlag<HardEvent::M_FIX>(1); if constexpr (TO_GM) FixGm(gm, oB + SLICE_H, cB[0U], st, NZ2ND); else FixL1(tB[4096U], cB[0U]);
    WaitFlag<HardEvent::M_FIX>(3); if constexpr (TO_GM) FixGm(gm, oB, cB[3U * E], st, NZ2ND); else FixL1(tB[0U], cB[3U * E]);
    SetFlag<HardEvent::FIX_M>(4);
  }

  __aicore__ inline uint64_t OuterOff(bool isRow, uint32_t ti) {
    return isRow ? (static_cast<uint64_t>(ti * 8U) * ROW_H)
                 : (static_cast<uint64_t>(ti >> 2U) * ROW_H + static_cast<uint64_t>((ti & 3U) * 128U));
  }

  template <bool IS_ROW>
  __aicore__ __attribute__((noinline)) void PassOuter(
    const GlobalTensor<half> &gm, uint32_t group, uint32_t blocks, bool waitP0, bool notifyP6,
    const LocalTensor<half> &aR, const LocalTensor<half> &aW,
    const LocalTensor<half> &in0, const LocalTensor<half> &in1,
    const LocalTensor<half> &qA, const LocalTensor<half> &qB,
    const LocalTensor<half> &bA, const LocalTensor<half> &bB,
    const LocalTensor<float> &cA, const LocalTensor<float> &cB) {
    const uint32_t tStart = (group * 64U) / blocks, tEnd = ((group + 1U) * 64U) / blocks;
    if (tStart >= tEnd) return;
    constexpr uint32_t E = 4096U, ST = IS_ROW ? 32U : OUTER_STRIDE_H;
    constexpr bool N2N = !IS_ROW;
    Nd2NzParams nd{}; nd.ndNum = 1; nd.nValue = 32; nd.dValue = 128; nd.srcDValue = OUTER_STRIDE_H; nd.dstNzC0Stride = 32; nd.dstNzNStride = 1;
    MmadParams m32i{}; m32i.m = 32; m32i.n = 128; m32i.k = 32; m32i.cmatrixInitVal = true;
    MmadParams m64i = m32i; m64i.k = 64; MmadParams m96i = m32i; m96i.k = 96;
    LocalTensor<half> bQA = bA[8192U], bQB = bB[8192U];

    if (waitP0) CrossCoreWaitFlag<2>(4U);
    {
      const uint64_t oA = OuterOff(IS_ROW, tStart), oB = OuterOff(IS_ROW, (tStart + 1U < tEnd) ? (tStart + 1U) : tStart);
      #pragma unroll
      for (uint32_t s = 0U; s < 3U; ++s) {
        if constexpr (IS_ROW) { DataCopy(in0[s * E], gm[oA + s * SLICE_H], E); DataCopy(in0[12288U + s * E], gm[oB + s * SLICE_H], E); }
        else                  { DataCopy(in0[s * E], gm[oA + s * SLICE_H], nd); DataCopy(in0[12288U + s * E], gm[oB + s * SLICE_H], nd); }
      }
      SetFlag<HardEvent::MTE2_MTE1>(0);
    }
    uint32_t pi = 0U;
    for (uint32_t ti = tStart; ti < tEnd; ti += 2U, ++pi) {
      const uint32_t bk = pi & 1U, nbk = bk ^ 1U;
      const LocalTensor<half> &cL1 = (bk == 0U) ? in0 : in1, &nL1 = (nbk == 0U) ? in0 : in1;
      const uint64_t oA = OuterOff(IS_ROW, ti), oB = OuterOff(IS_ROW, (ti + 1U < tEnd) ? (ti + 1U) : ti);
      if (pi > 0U) WaitFlag<HardEvent::M_MTE1>(4);
      WaitFlag<HardEvent::MTE2_MTE1>(bk);
      LoadB128(bA[0U], cL1[8192U]); LoadB128(bA[E], cL1[E]); LoadB128(bA[8192U], cL1[0U]);
      LoadB128(bB[0U], cL1[20480U]); LoadB128(bB[E], cL1[16384U]); LoadB128(bB[8192U], cL1[12288U]);
      SetFlag<HardEvent::MTE1_MTE2>(bk); SetFlag<HardEvent::MTE1_M>(0);
      if (ti + 2U < tEnd) {
        if (waitP0) CrossCoreWaitFlag<2>(static_cast<uint16_t>(4U + ((pi + 1U) & 1U)));
        if (pi >= 1U) WaitFlag<HardEvent::MTE1_MTE2>(nbk);
        const uint64_t nA = OuterOff(IS_ROW, ti + 2U), nB = OuterOff(IS_ROW, (ti + 3U < tEnd) ? (ti + 3U) : (ti + 2U));
        #pragma unroll
        for (uint32_t s = 0U; s < 3U; ++s) {
          if constexpr (IS_ROW) { DataCopy(nL1[s * E], gm[nA + s * SLICE_H], E); DataCopy(nL1[12288U + s * E], gm[nB + s * SLICE_H], E); }
          else                  { DataCopy(nL1[s * E], gm[nA + s * SLICE_H], nd); DataCopy(nL1[12288U + s * E], gm[nB + s * SLICE_H], nd); }
        }
        SetFlag<HardEvent::MTE2_MTE1>(nbk);
      }
      if (pi > 0U) WaitFlag<HardEvent::FIX_M>(4);
      WaitFlag<HardEvent::MTE1_M>(0);
      Mmad(cA[3U * E], aW[WS_W3], bA[0U], m64i); SetFlag<HardEvent::M_FIX>(0);
      Mmad(cA[2U * E], aW[WS_W2], bA[0U], m96i); Mmad(cA[1U * E], aW[WS_W1], bA[E], m64i);
      Mmad(cA[0U], aW[WS_W0], bA[8192U], m32i); SetFlag<HardEvent::M_MTE1>(0);
      Mmad(cB[3U * E], aW[WS_W3], bB[0U], m64i); SetFlag<HardEvent::M_FIX>(1);
      Mmad(cB[2U * E], aW[WS_W2], bB[0U], m96i); Mmad(cB[1U * E], aW[WS_W1], bB[E], m64i);
      Mmad(cB[0U], aW[WS_W0], bB[8192U], m32i); SetFlag<HardEvent::M_MTE1>(1);
      CarryDual<true, N2N>(gm, oA, oB, ST, in0, in1, aR, qA, qB, bQA, bQB, cA, cB);
      if (notifyP6) CrossCoreSetFlag<2, PIPE_FIX>(static_cast<uint16_t>(6U + (pi & 1U)));
    }
    if (pi >= 1U) { WaitFlag<HardEvent::M_MTE1>(4); WaitFlag<HardEvent::FIX_M>(4); WaitFlag<HardEvent::MTE1_MTE2>((pi - 1U) & 1U); }
    if (pi >= 2U) WaitFlag<HardEvent::MTE1_MTE2>((pi - 2U) & 1U);
  }

  __aicore__ inline void LoadXToL0A(const LocalTensor<half> &aX, const LocalTensor<half> &l1T) {
    LoadData2DParams ld{}; ld.repeatTimes = 2; ld.srcStride = 2; ld.ifTranspose = false;
    #pragma unroll
    for (uint32_t s = 0U; s < 3U; ++s)
      #pragma unroll
      for (uint32_t j = 0U; j < 4U; ++j) {
        LoadData(aX[s * 4096U + j * 1024U], l1T[s * 4096U + j * 1024U], ld);
        LoadData(aX[s * 4096U + j * 1024U + 512U], l1T[s * 4096U + j * 1024U + 256U], ld);
      }
  }
  __aicore__ inline void AccumRowInner(const LocalTensor<float> &cS, uint32_t d, const LocalTensor<half> &aX, const LocalTensor<half> &bW) {
    MmadParams m{}; m.m = 32; m.n = 32; m.k = 32;
    bool initC = true;
    #pragma unroll
    for (uint32_t i = 0U; i < 3U; ++i)
      if (d >= i && (d - i) < 3U) {
        m.cmatrixInitVal = initC;
        #pragma unroll
        for (uint32_t j = 0U; j < 4U; ++j) Mmad(cS[j * 1024U], aX[(d - i) * 4096U + j * 1024U], bW[(i * 4U + j) * 1024U], m);
        initC = false;
      }
  }

  template <bool INV>
  __aicore__ __attribute__((noinline)) void PassCenterPair(
    const GlobalTensor<half> &gm, uint32_t pg, uint32_t cAId, uint32_t cBId,
    const LocalTensor<half> &tbl, const LocalTensor<half> &l1In, const LocalTensor<half> &tA, const LocalTensor<half> &tB,
    const LocalTensor<half> &qA, const LocalTensor<half> &qB,
    const LocalTensor<half> &aR, const LocalTensor<half> &aW, const LocalTensor<half> &aX,
    const LocalTensor<half> &bA, const LocalTensor<half> &bB, const LocalTensor<float> &cA, const LocalTensor<float> &cB) {
    constexpr uint32_t E = 4096U;
    const uint64_t oA = static_cast<uint64_t>(pg * 32U) * ROW_H + cAId * 128U, oB = static_cast<uint64_t>(pg * 32U) * ROW_H + cBId * 128U;
    Nd2NzParams nd{}; nd.ndNum = 1; nd.nValue = 32; nd.dValue = 128; nd.srcDValue = ROW_H; nd.dstNzC0Stride = 32; nd.dstNzNStride = 1;
    #pragma unroll
    for (uint32_t s = 0U; s < 3U; ++s) {
      DataCopy(l1In[s * E], gm[oA + s * SLICE_H], nd); DataCopy(l1In[12288U + s * E], gm[oB + s * SLICE_H], nd);
    }
    SetFlag<HardEvent::MTE2_MTE1>(0);
    LoadMpgSet<INV>(aW, tbl, pg);
    WaitFlag<HardEvent::MTE2_MTE1>(0);
    LoadB128(bA[0U], l1In[8192U]); LoadB128(bA[E], l1In[E]); LoadB128(bA[8192U], l1In[0U]);
    LoadB128(bB[0U], l1In[20480U]); LoadB128(bB[E], l1In[16384U]); LoadB128(bB[8192U], l1In[12288U]);
    SetFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::MTE1_M>(0);

    MmadParams m32i{}; m32i.m = 32; m32i.n = 128; m32i.k = 32; m32i.cmatrixInitVal = true;
    MmadParams m64i = m32i; m64i.k = 64; MmadParams m96i = m32i; m96i.k = 96;
    Mmad(cA[3U * E], aW[WS_W3], bA[0U], m64i); SetFlag<HardEvent::M_FIX>(0);
    Mmad(cA[2U * E], aW[WS_W2], bA[0U], m96i); Mmad(cA[1U * E], aW[WS_W1], bA[E], m64i);
    Mmad(cA[0U], aW[WS_W0], bA[8192U], m32i); SetFlag<HardEvent::M_MTE1>(0);
    Mmad(cB[3U * E], aW[WS_W3], bB[0U], m64i); SetFlag<HardEvent::M_FIX>(1);
    Mmad(cB[2U * E], aW[WS_W2], bB[0U], m96i); Mmad(cB[1U * E], aW[WS_W1], bB[E], m64i);
    Mmad(cB[0U], aW[WS_W0], bB[8192U], m32i); SetFlag<HardEvent::M_MTE1>(1);
    LocalTensor<half> bQA = bA[8192U], bQB = bB[8192U];
    CarryDual<false, false>(gm, 0ULL, 0ULL, ROW_H, tA, tB, aR, qA, qB, bQA, bQB, cA, cB);

    WaitFlag<HardEvent::M_MTE1>(4);
    LoadData2DParams ldW{}; ldW.repeatTimes = 48; ldW.srcStride = 1; ldW.ifTranspose = false;
    const uint32_t wB = INV ? OFF_ROW_INV : OFF_ROW_FWD;
    LoadData(bA, tbl[wB + cAId * 12288U], ldW); LoadData(bB, tbl[wB + cBId * 12288U], ldW);
    SetFlag<HardEvent::FIX_MTE1>(5); WaitFlag<HardEvent::FIX_MTE1>(5);
    LoadXToL0A(aX[0U], tA); LoadXToL0A(aX[12288U], tB);
    SetFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::FIX_M>(4); WaitFlag<HardEvent::MTE1_M>(0);

    AccumRowInner(cA[3U * E], 3U, aX[0U], bA); SetFlag<HardEvent::M_FIX>(0);
    AccumRowInner(cA[2U * E], 2U, aX[0U], bA); AccumRowInner(cA[1U * E], 1U, aX[0U], bA);
    AccumRowInner(cA[0U], 0U, aX[0U], bA); SetFlag<HardEvent::M_MTE1>(0);
    AccumRowInner(cB[3U * E], 3U, aX[12288U], bB); SetFlag<HardEvent::M_FIX>(1);
    AccumRowInner(cB[2U * E], 2U, aX[12288U], bB); AccumRowInner(cB[1U * E], 1U, aX[12288U], bB);
    AccumRowInner(cB[0U], 0U, aX[12288U], bB); SetFlag<HardEvent::M_MTE1>(1);
    CarryDual<true, true>(gm, oA, oB, ROW_H, tA, tB, aR, qA, qB, bQA, bQB, cA, cB);
    WaitFlag<HardEvent::M_MTE1>(4); WaitFlag<HardEvent::FIX_M>(4);
  }

  __aicore__ __attribute__((noinline)) void RunCube(GM_ADDR outAddr, GM_ADDR payloadAddr, uint32_t group, uint32_t B, uint32_t blocks) {
    SetLoadDataBoundary(0U); set_nd_para(1ULL);
    GlobalTensor<half> outGm, tblGm;
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(outAddr), 3ULL * SLICE_H);
    tblGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(payloadAddr), AIC_TBL_H);

    LocalTensor<half> l1Tbl(TPosition::A1, 0U, AIC_TBL_H), l1In0(TPosition::A1, 221184U, 24576U), l1In1(TPosition::A1, 270336U, 24576U);
    LocalTensor<half> l1TA(TPosition::A1, 319488U, 12288U), l1TB(TPosition::A1, 344064U, 12288U);
    LocalTensor<half> l1QA(TPosition::A1, 368640U, 4096U), l1QB(TPosition::A1, 376832U, 4096U);
    LocalTensor<half> l0aR(TPosition::A2, 0U, 8192U), l0aW(TPosition::A2, 16384U, 8192U), l0aX(TPosition::A2, 16384U, 24576U);
    LocalTensor<half> l0bA(TPosition::B2, 0U, 14336U), l0bB(TPosition::B2, 32768U, 14336U);
    LocalTensor<half> l0bOA(TPosition::B2, 24576U, 2048U), l0bOB(TPosition::B2, 57344U, 2048U);
    LocalTensor<float> l0cA(TPosition::CO1, 0U, 16384U), l0cB(TPosition::CO1, 65536U, 16384U);

    DataCopy(l1Tbl, tblGm, AIC_TBL_H); SetFlag<HardEvent::MTE2_MTE1>(0); WaitFlag<HardEvent::MTE2_MTE1>(0);
    LoadWSl(l0aR[R_SCALE], l1Tbl[OFF_SCALE], 1U); LoadWSl(l0aR[R_NEGI], l1Tbl[OFF_NEGI], 1U);
    LoadK48(l0aR[R_Q2_C1], l1Tbl[OFF_SCALE], l1Tbl[OFF_COLC1]);
    LoadK48(l0aR[R_Q1_C0], l1Tbl[OFF_SCALE], l1Tbl[OFF_COLC0]);
    LoadK48(l0aR[R_Y0_S0], l1Tbl[OFF_SCALE], l1Tbl[OFF_COLS0]);
    LoadData2DParams ldO{}; ldO.repeatTimes = 8; ldO.srcStride = 1; ldO.ifTranspose = false;
    LoadData(l0bOA, l1Tbl[OFF_ONES], ldO); LoadData(l0bOB, l1Tbl[OFF_ONES], ldO);
    SetFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::MTE1_M>(0);

    for (int32_t bi = static_cast<int32_t>(B) - 1; bi >= 0; --bi) {
      LoadH32Set(l0aW, l1Tbl[OFF_H32_FWD]); SetFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::MTE1_M>(0);
      PassOuter<true>(outGm, group, blocks, true, false, l0aR, l0aW, l1In0, l1In1, l1QA, l1QB, l0bA, l0bB, l0cA, l0cB);
      AicBarrier();
      PassOuter<false>(outGm, group, blocks, false, false, l0aR, l0aW, l1In0, l1In1, l1QA, l1QB, l0bA, l0bB, l0cA, l0cB);
      AicBarrier();
      PassCenterPair<false>(outGm, group, 0U, 1U, l1Tbl, l1In0, l1TA, l1TB, l1QA, l1QB, l0aR, l0aW, l0aX, l0bA, l0bB, l0cA, l0cB);
      CrossCoreSetFlag<2, PIPE_FIX>(0U);
      PassCenterPair<false>(outGm, group, 2U, 3U, l1Tbl, l1In0, l1TA, l1TB, l1QA, l1QB, l0aR, l0aW, l0aX, l0bA, l0bB, l0cA, l0cB);
      CrossCoreSetFlag<2, PIPE_FIX>(1U);
      CrossCoreWaitFlag<2>(2U);
      PassCenterPair<true>(outGm, group, 0U, 1U, l1Tbl, l1In0, l1TA, l1TB, l1QA, l1QB, l0aR, l0aW, l0aX, l0bA, l0bB, l0cA, l0cB);
      CrossCoreWaitFlag<2>(3U);
      PassCenterPair<true>(outGm, group, 2U, 3U, l1Tbl, l1In0, l1TA, l1TB, l1QA, l1QB, l0aR, l0aW, l0aX, l0bA, l0bB, l0cA, l0cB);
      AicBarrier();
      LoadH32Set(l0aW, l1Tbl[OFF_H32_INV]); SetFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::MTE1_M>(0);
      PassOuter<false>(outGm, group, blocks, false, false, l0aR, l0aW, l1In0, l1In1, l1QA, l1QB, l0bA, l0bB, l0cA, l0cB);
      AicBarrier();
      PassOuter<true>(outGm, group, blocks, false, true, l0aR, l0aW, l1In0, l1In1, l1QA, l1QB, l0bA, l0bB, l0cA, l0cB);
    }
    PipeBarrier<PIPE_ALL>();
  }

  // ---- AIV Helpers ----
  __aicore__ inline void VMask64() { set_mask_norm(); set_vector_mask(0, 0xFFFFFFFFFFFFFFFFULL); }
  __aicore__ inline void VAdd(const LocalTensor<float> &d, const LocalTensor<float> &a, const LocalTensor<float> &b, uint32_t n) { Add<float, false>(d, a, b, 64ULL, static_cast<uint8_t>(n >> 6U), BinaryRepeatParams{1, 1, 1, 8, 8, 8}); }
  __aicore__ inline void VSub(const LocalTensor<float> &d, const LocalTensor<float> &a, const LocalTensor<float> &b, uint32_t n) { Sub<float, false>(d, a, b, 64ULL, static_cast<uint8_t>(n >> 6U), BinaryRepeatParams{1, 1, 1, 8, 8, 8}); }
  __aicore__ inline void VMul(const LocalTensor<float> &d, const LocalTensor<float> &a, const LocalTensor<float> &b, uint32_t n) { Mul<float, false>(d, a, b, 64ULL, static_cast<uint8_t>(n >> 6U), BinaryRepeatParams{1, 1, 1, 8, 8, 8}); }
  __aicore__ inline void VMla(const LocalTensor<float> &d, const LocalTensor<float> &a, const LocalTensor<float> &b, uint32_t n) { MulAddDst<float, float, false>(d, a, b, 64ULL, static_cast<uint8_t>(n >> 6U), BinaryRepeatParams{1, 1, 1, 8, 8, 8}); }
  __aicore__ inline void VMuls(const LocalTensor<float> &d, const LocalTensor<float> &a, float s, uint32_t n) { Muls<float, false>(d, a, s, 64ULL, static_cast<uint8_t>(n >> 6U), UnaryRepeatParams{1, 1, 8, 8}); }
  __aicore__ inline void VAdds(const LocalTensor<float> &d, const LocalTensor<float> &a, float s, uint32_t n) { Adds<float, false>(d, a, s, 64ULL, static_cast<uint8_t>(n >> 6U), UnaryRepeatParams{1, 1, 8, 8}); }
  __aicore__ inline void VTwoSum(const LocalTensor<float> &s, const LocalTensor<float> &e, const LocalTensor<float> &a, const LocalTensor<float> &b, const LocalTensor<float> &t0, const LocalTensor<float> &t1, uint32_t n) {
    VAdd(s, a, b, n); PipeBarrier<PIPE_V>(); VSub(t0, s, a, n); PipeBarrier<PIPE_V>();
    VSub(t1, s, t0, n); VSub(e, b, t0, n); PipeBarrier<PIPE_V>(); VSub(t1, a, t1, n); PipeBarrier<PIPE_V>(); VAdd(e, t1, e, n); PipeBarrier<PIPE_V>();
  }
  __aicore__ inline void RoundMagic(const LocalTensor<half> &dS, const LocalTensor<float> &xF, const LocalTensor<float> &uF, const LocalTensor<half> &tH, float mg, uint32_t n) {
    const uint8_t r64 = static_cast<uint8_t>(n >> 6U);
    VAdds(xF, uF, mg, n); PipeBarrier<PIPE_V>();
    Cast<half, float, false>(tH, xF, RoundMode::CAST_NONE, 64ULL, r64, UnaryRepeatParams{1, 1, 4, 8}); PipeBarrier<PIPE_V>();
    Cast<float, half, false>(xF, tH, RoundMode::CAST_NONE, 64ULL, r64, UnaryRepeatParams{1, 1, 8, 4}); PipeBarrier<PIPE_V>();
    VAdds(xF, xF, -mg, n); PipeBarrier<PIPE_V>();
    Cast<half, float, false>(dS, xF, RoundMode::CAST_NONE, 64ULL, r64, UnaryRepeatParams{1, 1, 4, 8});
  }
  __aicore__ inline void SplitF32(const LocalTensor<half> &s0, const LocalTensor<half> &s1, const LocalTensor<half> &s2, const LocalTensor<float> &inF, const LocalTensor<float> &sc, uint32_t n) {
    LocalTensor<float> u = sc[0U], xF = sc[n]; LocalTensor<half> tH = sc[2U * n].ReinterpretCast<half>();
    VMuls(u, inF, 0.5f, n); PipeBarrier<PIPE_V>();
    RoundMagic(s0, xF, u, tH, 3.0f, n); VSub(u, u, xF, n); PipeBarrier<PIPE_V>(); VMuls(u, u, 1024.0f, n); PipeBarrier<PIPE_V>();
    RoundMagic(s1, xF, u, tH, 3.0f, n); VSub(u, u, xF, n); PipeBarrier<PIPE_V>(); VMuls(u, u, 1024.0f, n); PipeBarrier<PIPE_V>();
    Cast<half, float, false>(s2, u, RoundMode::CAST_NONE, 64ULL, static_cast<uint8_t>(n >> 6U), UnaryRepeatParams{1, 1, 4, 8}); PipeBarrier<PIPE_V>();
  }
  __aicore__ inline void SplitDF32(const LocalTensor<half> &s0, const LocalTensor<half> &s1, const LocalTensor<half> &s2, const LocalTensor<float> &iH, const LocalTensor<float> &iL, const LocalTensor<float> &sc, uint32_t n) {
    LocalTensor<float> aH = sc[0U], aL = sc[n], xF = sc[2U * n], t0 = sc[3U * n]; LocalTensor<half> tH = sc[4U * n].ReinterpretCast<half>();
    VTwoSum(aH, aL, iH, iL, xF, t0, n);
    VMuls(aH, aH, 1.0f / 1024.0f, n); PipeBarrier<PIPE_V>();
    RoundMagic(s0, xF, aH, tH, 6.0f, n); VSub(t0, aH, xF, n); PipeBarrier<PIPE_V>(); VMuls(t0, t0, 1024.0f, n); PipeBarrier<PIPE_V>();
    VAdd(aH, t0, aL, n); PipeBarrier<PIPE_V>();
    RoundMagic(s1, xF, aH, tH, 6.0f, n); VSub(t0, aH, xF, n); PipeBarrier<PIPE_V>(); VMuls(t0, t0, 1024.0f, n); PipeBarrier<PIPE_V>();
    Cast<half, float, false>(s2, t0, RoundMode::CAST_NONE, 64ULL, static_cast<uint8_t>(n >> 6U), UnaryRepeatParams{1, 1, 4, 8}); PipeBarrier<PIPE_V>();
  }
  __aicore__ inline void Swap16F(const LocalTensor<float> &d, const LocalTensor<float> &s, uint32_t n) {
    set_vector_mask(0, 0x0000FFFF0000FFFFULL); const uint8_t r = static_cast<uint8_t>(n >> 6U);
    Copy<float, false>(d[0U], s[16U], 64ULL, r, CopyRepeatParams{1, 1, 8, 8});
    Copy<float, false>(d[16U], s[0U], 64ULL, r, CopyRepeatParams{1, 1, 8, 8});
    VMask64(); PipeBarrier<PIPE_V>();
  }
  __aicore__ inline void Swap16H(const LocalTensor<half> &d, const LocalTensor<half> &s, uint32_t n) {
    set_vector_mask(0x0000FFFF0000FFFFULL, 0x0000FFFF0000FFFFULL); const uint8_t r = static_cast<uint8_t>(n >> 7U);
    LocalTensor<uint16_t> sU = s.ReinterpretCast<uint16_t>(), dU = d.ReinterpretCast<uint16_t>();
    Copy<uint16_t, false>(dU[0U], sU[16U], 128ULL, r, CopyRepeatParams{1, 1, 8, 8});
    Copy<uint16_t, false>(dU[16U], sU[0U], 128ULL, r, CopyRepeatParams{1, 1, 8, 8});
    VMask64(); PipeBarrier<PIPE_V>();
  }

  __aicore__ __attribute__((noinline)) void BuildDCAll4(
    const GlobalTensor<float> &hGm, uint64_t hbOff, uint32_t pg, uint32_t sub,
    const LocalTensor<half> &dHiA, const LocalTensor<float> &dLoA, const LocalTensor<half> &cHiA, const LocalTensor<float> &cLoA,
    const LocalTensor<float> &hP, const LocalTensor<float> &hM, const LocalTensor<float> &w,
    const LocalTensor<uint32_t> &idxA, const LocalTensor<uint32_t> &idxM0) {
    constexpr uint32_t N8 = 1024U;
    LocalTensor<float> gP = w[0U], gM = w[1024U], gPM = w[2048U], gMM = w[3072U], aH = w[4096U], aL = w[5120U];
    LocalTensor<float> bH = w[6144U], bL = w[7168U], sH = w[8192U], sL = w[9216U], t0 = w[10240U], t1 = w[11264U], nA = w[12288U], hf = w[13312U];
    const DataCopyParams cpH8{8, 64, 1984, 0};
    SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);
    if (pg >= 1U) {
      DataCopy(hP, hGm[hbOff + static_cast<uint64_t>(32U * sub * 8U + pg) * 512ULL], cpH8);
      DataCopy(hM, hGm[hbOff + static_cast<uint64_t>(512U - (32U * (sub * 8U + 7U) + pg)) * 512ULL], cpH8);
    } else if (sub == 0U) {
      DataCopy(hP, hGm[hbOff], cpH8); DataCopy(hM, hGm[hbOff + 256ULL * 512ULL], cpH8);
    } else {
      DataCopy(hP, hGm[hbOff + 16ULL * 512ULL], cpH8); DataCopy(hM, hGm[hbOff + 272ULL * 512ULL], cpH8);
    }
    SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);

    for (uint32_t ch = 0U; ch < 4U; ++ch) {
      const LocalTensor<uint32_t> iS = idxA[ch * 128U];
      const LocalTensor<half> dHi = dHiA[ch * N8], cHi = cHiA[ch * N8];
      const LocalTensor<float> dLo = dLoA[ch * N8], cLo = cLoA[ch * N8];
      if (pg == 0U && sub == 0U) {
        Gather(gP[0U], hP[0U], iS, 0U, 128U); Gather(gM[0U], hM[0U], iS, 0U, 128U);
        #pragma unroll
        for (uint32_t rl = 1U; rl < 8U; ++rl) { Gather(gP[rl * 128U], hP[rl * 512U], iS, 0U, 128U); Gather(gM[rl * 128U], hM[(8U - rl) * 512U], iS, 0U, 128U); }
      } else {
        #pragma unroll
        for (uint32_t rl = 0U; rl < 8U; ++rl) { Gather(gP[rl * 128U], hP[rl * 512U], iS, 0U, 128U); Gather(gM[rl * 128U], hM[(7U - rl) * 512U], iS, 0U, 128U); }
      }
      VMask64(); PipeBarrier<PIPE_V>();
      Swap16F(gPM, gP, N8); Swap16F(gMM, gM, N8);
      if (ch == 0U) {
        #pragma unroll
        for (uint32_t rl = 0U; rl < 8U; ++rl) { Gather(gPM[rl * 128U], gP[rl * 128U], idxM0, 0U, 32U); Gather(gMM[rl * 128U], gM[rl * 128U], idxM0, 0U, 32U); }
        VMask64(); PipeBarrier<PIPE_V>();
      }
      VTwoSum(aH, aL, gP, gMM, t0, t1, N8); VTwoSum(bH, bL, gPM, gM, t0, t1, N8);
      VTwoSum(sH, sL, aH, bH, t0, t1, N8); VAdd(t0, aL, bL, N8); PipeBarrier<PIPE_V>(); VAdd(sL, sL, t0, N8); PipeBarrier<PIPE_V>();
      VMuls(sH, sH, 0.5f, N8); VMuls(sL, sL, 0.5f, N8); PipeBarrier<PIPE_V>();
      Cast<half, float, false>(dHi, sH, RoundMode::CAST_NONE, 64ULL, 16U, UnaryRepeatParams{1, 1, 4, 8}); PipeBarrier<PIPE_V>();
      Cast<float, half, false>(hf, dHi, RoundMode::CAST_NONE, 64ULL, 16U, UnaryRepeatParams{1, 1, 8, 4}); PipeBarrier<PIPE_V>();
      VSub(t0, sH, hf, N8); PipeBarrier<PIPE_V>(); VAdd(dLo, t0, sL, N8); PipeBarrier<PIPE_V>();

      VMuls(nA, aH, -1.0f, N8); PipeBarrier<PIPE_V>();
      VTwoSum(sH, sL, bH, nA, t0, t1, N8); VSub(t0, bL, aL, N8); PipeBarrier<PIPE_V>(); VAdd(sL, sL, t0, N8); PipeBarrier<PIPE_V>();
      VMuls(sH, sH, 0.5f, N8); VMuls(sL, sL, 0.5f, N8); PipeBarrier<PIPE_V>();
      Cast<half, float, false>(cHi, sH, RoundMode::CAST_NONE, 64ULL, 16U, UnaryRepeatParams{1, 1, 4, 8}); PipeBarrier<PIPE_V>();
      Cast<float, half, false>(hf, cHi, RoundMode::CAST_NONE, 64ULL, 16U, UnaryRepeatParams{1, 1, 8, 4}); PipeBarrier<PIPE_V>();
      VSub(t0, sH, hf, N8); PipeBarrier<PIPE_V>(); VAdd(cLo, t0, sL, N8); PipeBarrier<PIPE_V>();

      if (pg == 0U && sub == 0U) {
        VTwoSum(sH, sL, gP, gPM, t0, t1, 128U);
        Cast<half, float, false>(dHi, sH, RoundMode::CAST_NONE, 64ULL, 2U, UnaryRepeatParams{1, 1, 4, 8}); PipeBarrier<PIPE_V>();
        Cast<float, half, false>(hf, dHi, RoundMode::CAST_NONE, 64ULL, 2U, UnaryRepeatParams{1, 1, 8, 4}); PipeBarrier<PIPE_V>();
        VSub(t0, sH, hf, 128U); PipeBarrier<PIPE_V>(); VAdd(dLo, t0, sL, 128U); PipeBarrier<PIPE_V>();
        VTwoSum(sH, sL, gM, gMM, t0, t1, 128U);
        Cast<half, float, false>(cHi, sH, RoundMode::CAST_NONE, 64ULL, 2U, UnaryRepeatParams{1, 1, 4, 8}); PipeBarrier<PIPE_V>();
        Cast<float, half, false>(hf, cHi, RoundMode::CAST_NONE, 64ULL, 2U, UnaryRepeatParams{1, 1, 8, 4}); PipeBarrier<PIPE_V>();
        VSub(t0, sH, hf, 128U); PipeBarrier<PIPE_V>(); VAdd(cLo, t0, sL, 128U); PipeBarrier<PIPE_V>();
      }
    }
  }

  __aicore__ inline void LoadSl(const LocalTensor<float> &ya, const LocalTensor<float> &yb, const LocalTensor<float> &yM, const LocalTensor<float> &zM,
    const LocalTensor<half> &iT, const LocalTensor<half> &iB, const LocalTensor<half> &mA, const LocalTensor<half> &mB,
    uint32_t s, uint32_t n, uint32_t rO, uint32_t nR, uint8_t r64, bool q0, const LocalTensor<uint32_t> &idxM0) {
    Cast<float, half, false>(ya, iT[s * 1024U + rO], RoundMode::CAST_NONE, 64ULL, r64, UnaryRepeatParams{1, 1, 8, 4});
    Cast<float, half, false>(yb, iB[s * 1024U + rO], RoundMode::CAST_NONE, 64ULL, r64, UnaryRepeatParams{1, 1, 8, 4});
    Cast<float, half, false>(yM, mA[s * n], RoundMode::CAST_NONE, 64ULL, r64, UnaryRepeatParams{1, 1, 8, 4});
    Cast<float, half, false>(zM, mB[s * n], RoundMode::CAST_NONE, 64ULL, r64, UnaryRepeatParams{1, 1, 8, 4});
    PipeBarrier<PIPE_V>();
    if (q0) {
      for (uint32_t r = 0U; r < nR; ++r) { Gather(yM[r * 128U], ya[r * 128U], idxM0, 0U, 32U); Gather(zM[r * 128U], yb[r * 128U], idxM0, 0U, 32U); }
      VMask64(); PipeBarrier<PIPE_V>();
    }
  }

  __aicore__ inline void FilterRows(const LocalTensor<half> &dst, const LocalTensor<half> &iT, const LocalTensor<half> &iB,
    const LocalTensor<half> &dHiH, const LocalTensor<float> &dLo, const LocalTensor<half> &cHiH, const LocalTensor<float> &cLo,
    bool q0, uint32_t rS, uint32_t nR, const LocalTensor<uint32_t> &idxM0, const LocalTensor<float> &w) {
    const uint32_t n = nR * 128U, rO = rS * 128U;
    const uint8_t r64 = static_cast<uint8_t>(n >> 6U);
    LocalTensor<float> dH = w[0U], dF = w[n], cH = w[2U * n], cF = w[3U * n], ya = w[4U * n], yb = w[5U * n];
    LocalTensor<float> yM = w[6U * n], zM = w[7U * n], tT = w[8U * n], tB = w[9U * n], sc = w[13U * n];
    LocalTensor<half> mA = w[10U * n].ReinterpretCast<half>(), mB = mA[3U * n];

    Cast<float, half, false>(dH, dHiH[rO], RoundMode::CAST_NONE, 64ULL, r64, UnaryRepeatParams{1, 1, 8, 4});
    Cast<float, half, false>(cH, cHiH[rO], RoundMode::CAST_NONE, 64ULL, r64, UnaryRepeatParams{1, 1, 8, 4});
    PipeBarrier<PIPE_V>(); VAdd(dF, dH, dLo[rO], n); VAdd(cF, cH, cLo[rO], n);
    if (nR == 8U) Swap16H(mA, iT, 6144U);
    else {
      #pragma unroll
      for (uint32_t s = 0U; s < 3U; ++s) { Swap16H(mA[s * n], iT[s * 1024U + rO], n); Swap16H(mB[s * n], iB[s * 1024U + rO], n); }
    }
    LoadSl(ya, yb, yM, zM, iT, iB, mA, mB, 2U, n, rO, nR, r64, q0, idxM0);
    VMul(tT, dF, ya, n); VMul(tB, dF, yb, n); VMul(sc, cF, yM, n); PipeBarrier<PIPE_V>();
    VMla(tT, cF, zM, n); VSub(tB, tB, sc, n); PipeBarrier<PIPE_V>();
    VMuls(tT, tT, 1.0f / 1024.0f, n); VMuls(tB, tB, 1.0f / 1024.0f, n); PipeBarrier<PIPE_V>();

    LoadSl(ya, yb, yM, zM, iT, iB, mA, mB, 1U, n, rO, nR, r64, q0, idxM0);
    VMla(tT, dF, ya, n); VMla(tB, dF, yb, n); VMul(sc, cF, yM, n); PipeBarrier<PIPE_V>();
    VMla(tT, cF, zM, n); VSub(tB, tB, sc, n); PipeBarrier<PIPE_V>();

    LoadSl(ya, yb, yM, zM, iT, iB, mA, mB, 0U, n, rO, nR, r64, q0, idxM0);
    VMuls(ya, ya, 1024.0f, n); VMuls(yb, yb, 1024.0f, n); VMuls(yM, yM, 1024.0f, n); VMuls(zM, zM, 1024.0f, n); PipeBarrier<PIPE_V>();
    LocalTensor<float> aH = w[10U * n], aTH = w[10U * n], aBH = w[11U * n], aL = w[12U * n], aTL = w[12U * n], aBL = w[13U * n], t0 = w[14U * n], t1 = w[15U * n];
    VMul(dF, dH, ya, n); VMul(cF, cH, zM, n); VMla(tT, dLo[rO], ya, n); PipeBarrier<PIPE_V>();
    VMla(tT, cLo[rO], zM, n); VTwoSum(aTH, aTL, dF, cF, t0, t1, n); VAdd(aTL, aTL, tT, n);
    VMul(dF, dH, yb, n); VMul(cF, cH, yM, n); VMla(tB, dLo[rO], yb, n); VMul(t0, cLo[rO], yM, n); PipeBarrier<PIPE_V>();
    VMuls(cF, cF, -1.0f, n); VSub(tB, tB, t0, n); PipeBarrier<PIPE_V>();
    VTwoSum(aBH, aBL, dF, cF, t0, t1, n); VAdd(aBL, aBL, tB, n); PipeBarrier<PIPE_V>();
    const uint32_t n2 = 2U * n;
    SplitDF32(dst[0U], dst[n2], dst[2U * n2], aH, aL, w[0U], n2);
  }

  __aicore__ inline void FilterSelf(const LocalTensor<half> &d0, const LocalTensor<half> &d1, const LocalTensor<half> &d2,
    const LocalTensor<half> &s0, const LocalTensor<half> &s1, const LocalTensor<half> &s2,
    const LocalTensor<half> &dHiH, const LocalTensor<float> &dLo, const LocalTensor<float> &w) {
    constexpr uint32_t n = 128U;
    LocalTensor<float> dH = w[0U], dF = w[n], ya = w[2U * n], aH = w[3U * n], tl = w[4U * n], sc = w[5U * n];
    Cast<float, half, false>(dH, dHiH, RoundMode::CAST_NONE, 64ULL, 2U, UnaryRepeatParams{1, 1, 8, 4}); PipeBarrier<PIPE_V>();
    VAdd(dF, dH, dLo, n); PipeBarrier<PIPE_V>();
    Cast<float, half, false>(ya, s2, RoundMode::CAST_NONE, 64ULL, 2U, UnaryRepeatParams{1, 1, 8, 4}); PipeBarrier<PIPE_V>();
    VMul(tl, dF, ya, n); PipeBarrier<PIPE_V>(); VMuls(tl, tl, 1.0f / 1024.0f, n); PipeBarrier<PIPE_V>();
    Cast<float, half, false>(ya, s1, RoundMode::CAST_NONE, 64ULL, 2U, UnaryRepeatParams{1, 1, 8, 4}); PipeBarrier<PIPE_V>();
    VMla(tl, dF, ya, n); PipeBarrier<PIPE_V>();
    Cast<float, half, false>(ya, s0, RoundMode::CAST_NONE, 64ULL, 2U, UnaryRepeatParams{1, 1, 8, 4}); PipeBarrier<PIPE_V>();
    VMuls(ya, ya, 1024.0f, n); PipeBarrier<PIPE_V>(); VMul(aH, dH, ya, n); VMla(tl, dLo, ya, n); PipeBarrier<PIPE_V>();
    SplitDF32(d0, d1, d2, aH, tl, sc, n);
  }

  __aicore__ inline void RunPass0(const GlobalTensor<float> &fBp, const GlobalTensor<half> &oH, const LocalTensor<float> &ub, uint32_t g, uint32_t sub, uint32_t b) {
    constexpr uint32_t C = 4096U;
    LocalTensor<float> i0 = ub[12288U], i1 = ub[16384U], sc = ub[20480U];
    LocalTensor<half> dO = ub[30720U].ReinterpretCast<half>();
    const uint64_t fB = static_cast<uint64_t>(b) * PLANE_F;
    const uint32_t o0 = (g * 4U + sub) * C, o1 = (g * 4U + 2U + sub) * C;
    SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);
    DataCopy(i0, fBp[fB + o0], C); SetFlag<HardEvent::MTE2_V>(0);
    DataCopy(i1, fBp[fB + o1], C); SetFlag<HardEvent::MTE2_V>(1);
    WaitFlag<HardEvent::MTE2_V>(0); SplitF32(dO[0U], dO[C], dO[2U * C], i0, sc, C);
    SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(oH[o0], dO[0U], C); DataCopy(oH[o0 + SLICE_H], dO[C], C); DataCopy(oH[o0 + 2ULL * SLICE_H], dO[2U * C], C);
    CrossCoreSetFlag<2, PIPE_MTE3>(4U); SetFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE2_V>(1); SplitF32(dO[0U], dO[C], dO[2U * C], i1, sc, C);
    SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(oH[o1], dO[0U], C); DataCopy(oH[o1 + SLICE_H], dO[C], C); DataCopy(oH[o1 + 2ULL * SLICE_H], dO[2U * C], C);
    CrossCoreSetFlag<2, PIPE_MTE3>(5U); SetFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(0);
  }

  __aicore__ inline void Unpack4K(const LocalTensor<float> &dst, const LocalTensor<float> &tmp,
    const LocalTensor<half> &p0, const LocalTensor<half> &p1, const LocalTensor<half> &p2, float sc) {
    constexpr uint32_t C = 4096U;
    Cast<float, half, false>(tmp, p2, RoundMode::CAST_NONE, 64ULL, 64U, UnaryRepeatParams{1, 1, 8, 4});
    Cast<float, half, false>(dst, p1, RoundMode::CAST_NONE, 64ULL, 64U, UnaryRepeatParams{1, 1, 8, 4}); PipeBarrier<PIPE_V>();
    VMuls(tmp, tmp, 1.0f / 1024.0f, C); PipeBarrier<PIPE_V>(); VAdd(dst, dst, tmp, C);
    Cast<float, half, false>(tmp, p0, RoundMode::CAST_NONE, 64ULL, 64U, UnaryRepeatParams{1, 1, 8, 4}); PipeBarrier<PIPE_V>();
    VMuls(tmp, tmp, 1024.0f, C); PipeBarrier<PIPE_V>(); VAdd(dst, dst, tmp, C); PipeBarrier<PIPE_V>();
    VMuls(dst, dst, sc, C); PipeBarrier<PIPE_V>();
  }

  __aicore__ inline void RunPass6(const GlobalTensor<half> &oH, const GlobalTensor<float> &oF, const LocalTensor<float> &ub,
    const LocalTensor<float> &ubH, uint32_t g, uint32_t sub, uint32_t b, uint32_t norm, bool stash, bool flush) {
    constexpr uint32_t C = 4096U;
    LocalTensor<half> sA0 = ub[12288U].ReinterpretCast<half>(), sB0 = ub[18432U].ReinterpretCast<half>();
    LocalTensor<float> f0 = ub[24576U], f1 = ub[28672U], ft = ub[32768U];
    const uint32_t o0 = (g * 4U + sub) * C, o1 = (g * 4U + 2U + sub) * C;
    const float sc = (norm != 0U) ? (1.0f / 1024.0f) : 256.0f;

    SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);
    CrossCoreWaitFlag<2>(6U);
    DataCopy(sA0[0U], oH[o0], C); DataCopy(sA0[C], oH[o0 + SLICE_H], C); DataCopy(sA0[2U * C], oH[o0 + 2ULL * SLICE_H], C);
    SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);

    if (stash) {
      Unpack4K(ubH[0U], ft, sA0[0U], sA0[C], sA0[2U * C], sc);
      CrossCoreWaitFlag<2>(7U);
      DataCopy(sB0[0U], oH[o1], C); DataCopy(sB0[C], oH[o1 + SLICE_H], C); DataCopy(sB0[2U * C], oH[o1 + 2ULL * SLICE_H], C);
      SetFlag<HardEvent::MTE2_V>(1); WaitFlag<HardEvent::MTE2_V>(1);
      Unpack4K(ubH[C], ft, sB0[0U], sB0[C], sB0[2U * C], sc);
    } else {
      Unpack4K(f0, ft, sA0[0U], sA0[C], sA0[2U * C], sc);
      CrossCoreWaitFlag<2>(7U);
      DataCopy(sB0[0U], oH[o1], C); DataCopy(sB0[C], oH[o1 + SLICE_H], C); DataCopy(sB0[2U * C], oH[o1 + 2ULL * SLICE_H], C);
      SetFlag<HardEvent::MTE2_V>(1); WaitFlag<HardEvent::MTE2_V>(1);
      if (b < 2U) SyncAll<true>();
      const uint64_t bF = static_cast<uint64_t>(b) * PLANE_F;
      SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
      DataCopy(oF[bF + o0], f0, C);
      if (flush) { DataCopy(oF[PLANE_F + o0], ubH[0U], C); DataCopy(oF[PLANE_F + o1], ubH[C], C); }
      Unpack4K(f1, ft, sB0[0U], sB0[C], sB0[2U * C], sc);
      SetFlag<HardEvent::V_MTE3>(1); WaitFlag<HardEvent::V_MTE3>(1);
      DataCopy(oF[bF + o1], f1, C);
      SetFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(0);
    }
  }

  __aicore__ __attribute__((noinline)) void RunVec(GM_ADDR fieldAddr, GM_ADDR hAddr, GM_ADDR outAddr, GM_ADDR payloadAddr,
    uint32_t group, uint32_t sub, uint32_t B, uint32_t Bh, uint32_t norm) {
    GlobalTensor<float> fBp, hGm, oF; GlobalTensor<half> oH; GlobalTensor<uint32_t> iAGm;
    fBp.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fieldAddr + BPGM_OFFSET), static_cast<uint64_t>(B) * PLANE_F);
    hGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(hAddr), static_cast<uint64_t>(Bh) * PLANE_F);
    oF.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(outAddr), static_cast<uint64_t>(B) * PLANE_F);
    oH.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(outAddr), 3ULL * SLICE_H);
    iAGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(payloadAddr + OFF_AIV_IDX_B), 512U);

    LocalTensor<float> ub(TPosition::VECCALC, 0U, 48128U);
    LocalTensor<half> dHiA = ub[0U].ReinterpretCast<half>(), cHiA = ub[2048U].ReinterpretCast<half>();
    LocalTensor<float> dLoA = ub[4096U], cLoA = ub[8192U], hPB = ub[12288U], hMB = ub[16384U], work = ub[21504U], ubH = ub[39936U];
    LocalTensor<half> sInT = ub[12288U].ReinterpretCast<half>(), sInB = ub[13824U].ReinterpretCast<half>();
    LocalTensor<half> sOut0 = ub[15360U].ReinterpretCast<half>(), sOut1 = ub[18432U].ReinterpretCast<half>();
    LocalTensor<uint32_t> idxA = ub[37888U].ReinterpretCast<uint32_t>(), idxM0 = ub[38400U].ReinterpretCast<uint32_t>();

    VMask64(); DataCopy(idxA, iAGm, 512U);
    for (uint32_t c = 0U; c < 32U; ++c) idxM0.SetValue(c, ((c == 0U || c == 8U) ? c : (c ^ 8U)) * 4U);
    SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0); PipeBarrier<PIPE_ALL>(); VMask64();

    const DataCopyParams cp8I{8, 8, 24, 0}, cp8O{8, 8, 0, 24}, cp7O{7, 8, 0, 24}, cp1O{1, 8, 0, 0};
    const uint32_t rT0 = (group >= 1U) ? (sub * 8U) : (sub * 16U), rB0 = (group >= 1U) ? (16U + sub * 8U) : (sub * 16U + 8U);
    bool dcDone = false;

    for (int32_t bi = static_cast<int32_t>(B) - 1; bi >= 0; --bi) {
      const uint32_t b = static_cast<uint32_t>(bi);
      RunPass0(fBp, oH, ub, group, sub, b);
      if (Bh != 1U || !dcDone) {
        BuildDCAll4(hGm, (Bh == 1U) ? 0ULL : (static_cast<uint64_t>(b) * PLANE_F), group, sub, dHiA, dLoA, cHiA, cLoA, hPB, hMB, work, idxA, idxM0);
        dcDone = true;
      }
      for (uint32_t pair = 0U; pair < 2U; ++pair) {
        CrossCoreWaitFlag<2>(static_cast<uint16_t>(pair));
        for (uint32_t ci = 0U; ci < 2U; ++ci) {
          const uint32_t ch = pair * 2U + ci;
          const uint64_t sB = static_cast<uint64_t>(group * 32U) * ROW_H + ch * 128U;
          const LocalTensor<half> &cO = (ci == 0U) ? sOut0 : sOut1;
          SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);
          #pragma unroll
          for (uint32_t s = 0U; s < 3U; ++s) {
            const uint64_t sO = sB + s * SLICE_H;
            DataCopy(sInT[s * 1024U], oH[sO + rT0 * ROW_H], cp8I); DataCopy(sInB[s * 1024U], oH[sO + rB0 * ROW_H], cp8I);
          }
          SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
          if (group == 0U && sub == 0U) {
            FilterSelf(cO[0U], cO[128U], cO[256U], sInT[0U], sInT[1024U], sInT[2048U], dHiA[ch * 1024U], dLoA[ch * 1024U], work);
            FilterSelf(cO[384U], cO[512U], cO[640U], sInB[0U], sInB[1024U], sInB[2048U], cHiA[ch * 1024U], cLoA[ch * 1024U], work);
            SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
            #pragma unroll
            for (uint32_t s = 0U; s < 3U; ++s) {
              const uint64_t sO = sB + s * SLICE_H;
              DataCopy(oH[sO], cO[s * 128U], cp1O); DataCopy(oH[sO + 8ULL * ROW_H], cO[384U + s * 128U], cp1O);
            }
            SetFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(0);
            FilterRows(cO, sInT, sInB, dHiA[ch * 1024U], dLoA[ch * 1024U], cHiA[ch * 1024U], cLoA[ch * 1024U], ch == 0U, 1U, 7U, idxM0, work);
            SetFlag<HardEvent::V_MTE3>(ci); WaitFlag<HardEvent::V_MTE3>(ci);
            #pragma unroll
            for (uint32_t s = 0U; s < 3U; ++s) {
              const uint64_t sO = sB + s * SLICE_H;
              DataCopy(oH[sO + (rT0 + 1U) * ROW_H], cO[s * 1792U], cp7O); DataCopy(oH[sO + (rB0 + 1U) * ROW_H], cO[s * 1792U + 896U], cp7O);
            }
            SetFlag<HardEvent::MTE3_V>(ci);
          } else {
            FilterRows(cO, sInT, sInB, dHiA[ch * 1024U], dLoA[ch * 1024U], cHiA[ch * 1024U], cLoA[ch * 1024U], ch == 0U, 0U, 8U, idxM0, work);
            SetFlag<HardEvent::V_MTE3>(ci); WaitFlag<HardEvent::V_MTE3>(ci);
            #pragma unroll
            for (uint32_t s = 0U; s < 3U; ++s) {
              const uint64_t sO = sB + s * SLICE_H;
              DataCopy(oH[sO + rT0 * ROW_H], cO[s * 2048U], cp8O); DataCopy(oH[sO + rB0 * ROW_H], cO[s * 2048U + 1024U], cp8O);
            }
            SetFlag<HardEvent::MTE3_V>(ci);
          }
        }
        CrossCoreSetFlag<2, PIPE_MTE3>(static_cast<uint16_t>(2U + pair));
        WaitFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(1);
        SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
      }
      RunPass6(oH, oF, ub, ubH, group, sub, b, norm, (b == 1U), (b == 0U));
    }
    PipeBarrier<PIPE_ALL>();
  }
};

}  // namespace fps_f32_512_3f16
