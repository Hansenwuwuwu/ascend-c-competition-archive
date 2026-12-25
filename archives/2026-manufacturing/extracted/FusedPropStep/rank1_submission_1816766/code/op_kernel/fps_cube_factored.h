#pragma once
// Regime 3 (v19): L2-Resident Cube 2D Transform Regime (MIX_AIC_1_2).
//   1. KernelCubeVecRadix<R, S1, S2, BH_ONE>: Unified Zero-Transpose 2D Vector-Radix Cube
//      for N = R * S1, M = R * S2 with R in {16, 32}, S1, S2 in {16, 32} (both square & rectangular:
//      256x256, 256x512, 512x256, 512x512, 512x1024, 1024x512, 1024x1024), all B >= 1, Bh in {1, B}, norm in {0, 1}.
//      - Square BH_ONE (TWO_AXIS): absorbs BOTH outer twiddles into contiguous [S, Q*S] center Cube
//        and uses tile-local AIC/AIV filtering for the central spectrum.
//      - Independent 512-square real pair: pack DC and Nyquist into real channels, retain nine y residues per batch,
//        and apply the even part of h before the real inverse.
//      - R=16 !BH_ONE (OVERLAP_C4_AD): keeps 6 KiB per-core W2a and overlaps BuildADPair under AIC Sweep 1 / Inv!
//   2. KernelCubeFactored<L, L1, L2, BH_ONE>: Row-Factored Cube 2D FFT for 2048x2048 (L1=32, L2=64) and 1024x1024 Bh>1.

#include "kernel_operator.h"
#include "fused_prop_step_tiling.h"

namespace fps_cube_factored {
using namespace AscendC;

static constexpr uint64_t BPGM_OFFSET = 0x100000000000ULL;

__aicore__ inline void FixpipeGmNzRaw(const GlobalTensor<half> &dst, const LocalTensor<float> &src,
                                      uint16_t mSize, uint16_t nSize, uint32_t dstStride, uint16_t srcStride,
                                      uint8_t unitFlag = 0) {
  if ASCEND_IS_AIC {
    copy_matrix_cc_to_gm((__gm__ half *)dst.GetPhyAddr(),
                         (__cc__ float *)src.GetPhyAddr(),
                         0, nSize, mSize, dstStride, srcStride, unitFlag,
                         QuantMode_t::F322F16, 0, false, false);
  }
}

__aicore__ inline void FixpipeGmRmRaw(const GlobalTensor<half> &dst, const LocalTensor<float> &src,
                                      uint16_t mSize, uint16_t nSize, uint32_t dstStride, uint16_t srcStride,
                                      uint8_t unitFlag = 0) {
  if ASCEND_IS_AIC {
    copy_matrix_cc_to_gm((__gm__ half *)dst.GetPhyAddr(),
                         (__cc__ float *)src.GetPhyAddr(),
                         0, nSize, mSize, dstStride, srcStride, unitFlag,
                         QuantMode_t::F322F16, 0, false, true);
  }
}

__aicore__ inline void FixpipeL1NzRaw(const LocalTensor<half> &dst, const LocalTensor<float> &src,
                                      uint16_t mSize, uint16_t nSize, uint32_t dstStride, uint16_t srcStride,
                                      uint8_t unitFlag = 0) {
  if ASCEND_IS_AIC {
    copy_matrix_cc_to_cbuf((__cbuf__ half *)dst.GetPhyAddr(),
                           (__cc__ float *)src.GetPhyAddr(),
                           0, nSize, mSize, dstStride, srcStride, unitFlag,
                           QuantMode_t::F322F16, 0, false, false);
  }
}

template <uint32_t L, uint32_t L1, uint32_t L2, bool BH_ONE>
class KernelCubeFactored {
public:
  static constexpr uint32_t PLANE = L * L;
  static constexpr uint32_t W1_ELEMS = L1 * L1;
  static constexpr uint32_t W2_ELEMS = L2 * L2;
  static constexpr uint32_t W_MAX_ELEMS = (W1_ELEMS > W2_ELEMS) ? W1_ELEMS : W2_ELEMS;
  static constexpr bool SAME_W = (L1 == L2);
  static constexpr uint32_t W2_BASE = SAME_W ? 0U : (3U * W1_ELEMS);
  static constexpr uint32_t T_BASE  = (L == 2048U) ? 0U : (SAME_W ? (3U * W1_ELEMS) : (3U * W1_ELEMS + 3U * W2_ELEMS));
  static constexpr uint32_t R_TILE  = (L == 2048U) ? 8U : ((L == 512U && BH_ONE) ? 32U : 16U);
  static constexpr uint32_t R_HALF  = R_TILE / 2U;
  static constexpr uint32_t TILE_H  = R_TILE * L;
  static constexpr uint32_t HALF_H  = R_HALF * L;
  static constexpr uint32_t TAIL_RT = (!BH_ONE && L == 512U) ? 12U : ((R_TILE >= 16U) ? (R_TILE / 2U) : R_TILE);
  static constexpr uint32_t TAIL_RH = TAIL_RT / 2U;

  __aicore__ inline void Run(GM_ADDR field, GM_ADDR h, GM_ADDR out, GM_ADDR workspace, GM_ADDR tilingAddr,
                 const FusedPropStepTilingHeader &t) {
    uint32_t B = t.B;
    uint32_t Bh = t.Bh;
    const uint32_t norm = t.norm;
    const uint32_t blocks = t.usedCores;
    if ((B & 1U) != 0U && B >= 3U) {
      const uint64_t tailBytes = static_cast<uint64_t>(B - 1U) * static_cast<uint64_t>(PLANE) * sizeof(half);
      GM_ADDR fieldTail = field + tailBytes;
      GM_ADDR hTail     = (Bh == 1U) ? h : (h + tailBytes);
      GM_ADDR outTail   = out + tailBytes;
      GM_ADDR wsTail    = out;  // Unwritten out[0] serves as 0-WS Im scratch plane for tail batch!
      if ASCEND_IS_AIC {
        const uint32_t group = static_cast<uint32_t>(GetBlockIdx());
        RunCube(fieldTail, outTail, wsTail, tilingAddr, group, 1U, 1U, blocks);
      }
      if ASCEND_IS_AIV {
        const uint32_t group = static_cast<uint32_t>(GetBlockIdx()) / static_cast<uint32_t>(GetTaskRation());
        const uint32_t sub = static_cast<uint32_t>(GetSubBlockIdx());
        RunVec(hTail, outTail, wsTail, tilingAddr, group, sub, 1U, 1U, 1U, norm, blocks);
      }
      SyncAll<false>();
      B -= 1U;
      if (Bh > 1U) {
        Bh = B;
      }
    }
    const uint32_t numPairs = (B + 1U) >> 1U;
    if ASCEND_IS_AIC {
      const uint32_t group = static_cast<uint32_t>(GetBlockIdx());
      RunCube(field, out, workspace, tilingAddr, group, B, numPairs, blocks);
    }
    if ASCEND_IS_AIV {
      const uint32_t group = static_cast<uint32_t>(GetBlockIdx()) / static_cast<uint32_t>(GetTaskRation());
      const uint32_t sub = static_cast<uint32_t>(GetSubBlockIdx());
      RunVec(h, out, workspace, tilingAddr, group, sub, B, numPairs, Bh, norm, blocks);
    }
  }

private:
  __aicore__ inline GlobalTensor<half> PlaneSlice(const GlobalTensor<half> &gm, const GlobalTensor<half> &wsGm,
                          uint32_t pl, uint32_t B, uint64_t off) {
    return (pl < B) ? gm[static_cast<uint64_t>(pl) * PLANE + off] : wsGm[off];
  }

  __aicore__ inline void GetTileSchedule(uint32_t group, uint32_t numPairs, uint32_t blocks,
                       uint32_t &K, uint32_t &fullWaves, bool &hasHalfTail) {
    constexpr uint32_t rowTilesPerPlane = L / R_TILE;
    const uint32_t totalFullTiles = numPairs * rowTilesPerPlane;
    if (totalFullTiles == 0U || group >= blocks) {
      K = 0U;
      fullWaves = 0U;
      hasHalfTail = false;
      return;
    }
    fullWaves = totalFullTiles / blocks;
    const uint32_t remFullTiles = totalFullTiles % blocks;
    if constexpr (BH_ONE && (L == 512U || L == 1024U) && R_TILE >= 16U) {
      if (remFullTiles > 0U && remFullTiles <= (blocks >> 1U)) {
        hasHalfTail = (group < 2U * remFullTiles);
        K = hasHalfTail ? (fullWaves + 1U) : fullWaves;
        return;
      }
    }
    hasHalfTail = false;
    K = (group < totalFullTiles) ? ((totalFullTiles - 1U - group) / blocks + 1U) : 0U;
  }

  __aicore__ inline void ResolveFullTile(uint32_t k, uint32_t group, uint32_t blocks,
                       uint32_t &pairOut, uint32_t &r0Out) {
    constexpr uint32_t rowTilesPerPlane = L / R_TILE;
    const uint32_t ti = group + k * blocks;
    pairOut = ti / rowTilesPerPlane;
    r0Out = (ti % rowTilesPerPlane) * R_TILE;
  }

  __aicore__ inline void ResolveHalfTailTile(uint32_t group, uint32_t numPairs, uint32_t blocks, uint32_t fullWaves,
                         uint32_t &pairOut, uint32_t &r0Out) {
    if constexpr (!BH_ONE && L == 512U) {
      (void)blocks;
      (void)fullWaves;
      pairOut = numPairs - 1U;
      r0Out = 320U + group * 12U;
    } else {
      (void)numPairs;
      constexpr uint32_t rowTilesPerPlane = L / R_TILE;
      const uint32_t origTi = fullWaves * blocks + (group >> 1U);
      pairOut = origTi / rowTilesPerPlane;
      r0Out = (origTi % rowTilesPerPlane) * R_TILE + (group & 1U) * TAIL_RT;
    }
  }

  template <uint32_t M>
  __aicore__ inline void LoadWL0A(const LocalTensor<half> &dstL0A, const LocalTensor<half> &srcL1) {
    LoadData2DParams q{};
    q.repeatTimes = M / 16U;
    q.srcStride = M / 16U;
    for (uint32_t mb = 0U; mb < M / 16U; ++mb) {
      LoadData(dstL0A[mb * M * 16U], srcL1[mb * 256U], q);
    }
  }

  template <uint32_t K, uint32_t N>
  __aicore__ inline void LoadBL0B(const LocalTensor<half> &dstL0B, const LocalTensor<half> &srcL1) {
    LoadData2DParams q{};
    q.repeatTimes = N / 16U;
    q.srcStride = K / 16U;
    q.ifTranspose = true;
    for (uint32_t kb = 0U; kb < K / 16U; ++kb) {
      LoadData(dstL0B[kb * N * 16U], srcL1[kb * 256U], q);
    }
  }

  template <uint32_t RT>
  __aicore__ inline Nd2NzParams MakeNd1() {
    Nd2NzParams nd1{};
    nd1.ndNum = RT;
    nd1.nValue = L1;
    nd1.dValue = L2;
    nd1.srcNdMatrixStride = L;
    nd1.srcDValue = L2;
    nd1.dstNzC0Stride = L1;
    nd1.dstNzNStride = 1;
    nd1.dstNzMatrixStride = L;
    return nd1;
  }

  template <uint32_t RH>
  __aicore__ inline Nd2NzParams MakeNd2() {
    Nd2NzParams nd2{};
    nd2.ndNum = 2;
    nd2.nValue = L2;
    nd2.dValue = RH * L1;
    nd2.srcNdMatrixStride = RH * L;
    nd2.srcDValue = RH * L1;
    nd2.dstNzC0Stride = L2;
    nd2.dstNzNStride = 1;
    nd2.dstNzMatrixStride = RH * L;
    return nd2;
  }

  template <uint32_t CUR_RT, uint32_t AUX_RT, bool ALREADY_IN_L1, bool PREFETCH_NEXT, bool PREFETCH_STEP3>
  __aicore__ inline void CubeStep1(
    uint16_t notifyFlag, uint16_t prevWaitFlag,
    const GlobalTensor<half> &inReBase, uint64_t inReOff,
    const GlobalTensor<half> &inImBase, uint64_t inImOff,
    const GlobalTensor<half> &outReBase, uint64_t outReOff,
    const GlobalTensor<half> &outImBase, uint64_t outImOff,
    const GlobalTensor<half> &nextReBase, uint64_t nextReOff,
    const GlobalTensor<half> &nextImBase, uint64_t nextImOff,
    const LocalTensor<half> &l1Re, const LocalTensor<half> &l1Im,
    const LocalTensor<half> &l1NextRe, const LocalTensor<half> &l1NextIm,
    const LocalTensor<half> &l0bRe, const LocalTensor<half> &l0bIm,
    const LocalTensor<float> &cRe, const LocalTensor<float> &cIm,
    const LocalTensor<half> &w1Re, const LocalTensor<half> &w1PosIm, const LocalTensor<half> &w1NegIm) {
    if constexpr (!ALREADY_IN_L1) {
      const Nd2NzParams nd1 = MakeNd1<CUR_RT>();
      DataCopy(l1Re, inReBase[inReOff], nd1);
      SetFlag<HardEvent::MTE2_MTE1>(0);
      DataCopy(l1Im, inImBase[inImOff], nd1);
      SetFlag<HardEvent::MTE2_MTE1>(1);

      WaitFlag<HardEvent::MTE2_MTE1>(0);
      LoadBL0B<L1, CUR_RT * L2>(l0bRe, l1Re);
      SetFlag<HardEvent::MTE1_M>(0);

      WaitFlag<HardEvent::MTE2_MTE1>(1);
      LoadBL0B<L1, CUR_RT * L2>(l0bIm, l1Im);
      SetFlag<HardEvent::MTE1_M>(1);
    } else {
      LoadBL0B<L1, CUR_RT * L2>(l0bRe, l1Re);
      SetFlag<HardEvent::MTE1_M>(0);
      LoadBL0B<L1, CUR_RT * L2>(l0bIm, l1Im);
      SetFlag<HardEvent::MTE1_M>(1);
    }

    if constexpr (PREFETCH_NEXT) {
      const Nd2NzParams nd1Next = MakeNd1<AUX_RT>();
      DataCopy(l1NextRe, nextReBase[nextReOff], nd1Next);
      DataCopy(l1NextIm, nextImBase[nextImOff], nd1Next);
    }

    MmadParams m{};
    m.m = L1;
    m.n = CUR_RT * L2;
    m.k = L1;
    m.cmatrixInitVal = true;
    WaitFlag<HardEvent::MTE1_M>(0);
    Mmad(cRe, w1Re, l0bRe, m);
    Mmad(cIm, w1PosIm, l0bRe, m);

    m.cmatrixInitVal = false;
    WaitFlag<HardEvent::MTE1_M>(1);
    Mmad(cRe, w1NegIm, l0bIm, m);
    SetFlag<HardEvent::M_FIX>(0);
    Mmad(cIm, w1Re, l0bIm, m);
    SetFlag<HardEvent::M_FIX>(1);

    constexpr uint32_t CUR_RH = CUR_RT / 2U;
    constexpr uint32_t CUR_HH = CUR_RH * L;
    FixpipeParamsV220 fp1{};
    fp1.mSize = L1;
    fp1.nSize = CUR_RH * L2;
    fp1.srcStride = L1;
    fp1.dstStride = CUR_RH * L2;
    fp1.quantPre = QuantMode_t::F322F16;
    fp1.ndNum = 2;
    fp1.srcNdStride = static_cast<uint16_t>(CUR_HH / 256U);
    fp1.dstNdStride = static_cast<uint16_t>(CUR_HH);

    WaitFlag<HardEvent::M_FIX>(0);
    Fixpipe<half, float, CFG_ROW_MAJOR>(outReBase[outReOff], cRe, fp1);
    WaitFlag<HardEvent::M_FIX>(1);
    Fixpipe<half, float, CFG_ROW_MAJOR>(outImBase[outImOff], cIm, fp1);
    CrossCoreSetFlag<2, PIPE_FIX>(notifyFlag);

    if constexpr (PREFETCH_STEP3) {
      CrossCoreWaitFlag<2>(prevWaitFlag);
      const Nd2NzParams nd2 = MakeNd2<AUX_RT / 2U>();
      DataCopy(l1NextRe, nextReBase[nextReOff], nd2);
      DataCopy(l1NextIm, nextImBase[nextImOff], nd2);
    }
    PipeBarrier<PIPE_ALL>();
  }

  template <uint32_t PREV_RT, uint32_t NEXT_RT, bool ALREADY_IN_L1, bool PREFETCH_NEXT>
  __aicore__ inline void CubeStep3(
    const GlobalTensor<half> &outReBase, uint64_t outReOff,
    const GlobalTensor<half> &outImBase, uint64_t outImOff,
    const GlobalTensor<half> &nextReBase, uint64_t nextReOff,
    const GlobalTensor<half> &nextImBase, uint64_t nextImOff,
    const LocalTensor<half> &l1Re0, const LocalTensor<half> &l1Im0,
    const LocalTensor<half> &l1Re1, const LocalTensor<half> &l1Im1,
    const LocalTensor<half> &l0bRe, const LocalTensor<half> &l0bIm,
    const LocalTensor<float> &cRe, const LocalTensor<float> &cIm,
    const LocalTensor<half> &w2Re, const LocalTensor<half> &w2PosIm, const LocalTensor<half> &w2NegIm) {
    if constexpr (!ALREADY_IN_L1) {
      const Nd2NzParams nd2 = MakeNd2<PREV_RT / 2U>();
      DataCopy(l1Re0, outReBase[outReOff], nd2);
      SetFlag<HardEvent::MTE2_MTE1>(0);
      DataCopy(l1Im0, outImBase[outImOff], nd2);
      SetFlag<HardEvent::MTE2_MTE1>(1);

      WaitFlag<HardEvent::MTE2_MTE1>(0);
      LoadBL0B<L2, PREV_RT * L1>(l0bRe, l1Re0);
      SetFlag<HardEvent::MTE1_M>(0);

      WaitFlag<HardEvent::MTE2_MTE1>(1);
      LoadBL0B<L2, PREV_RT * L1>(l0bIm, l1Im0);
      SetFlag<HardEvent::MTE1_M>(1);
    } else {
      LoadBL0B<L2, PREV_RT * L1>(l0bRe, l1Re0);
      SetFlag<HardEvent::MTE1_M>(0);
      LoadBL0B<L2, PREV_RT * L1>(l0bIm, l1Im0);
      SetFlag<HardEvent::MTE1_M>(1);
    }

    if constexpr (PREFETCH_NEXT) {
      const Nd2NzParams nd1 = MakeNd1<NEXT_RT>();
      DataCopy(l1Re1, nextReBase[nextReOff], nd1);
      DataCopy(l1Im1, nextImBase[nextImOff], nd1);
    }

    MmadParams m{};
    m.m = L2;
    m.n = PREV_RT * L1;
    m.k = L2;
    m.cmatrixInitVal = true;
    WaitFlag<HardEvent::MTE1_M>(0);
    Mmad(cRe, w2Re, l0bRe, m);
    Mmad(cIm, w2PosIm, l0bRe, m);

    m.cmatrixInitVal = false;
    WaitFlag<HardEvent::MTE1_M>(1);
    Mmad(cRe, w2NegIm, l0bIm, m);
    SetFlag<HardEvent::M_FIX>(0);
    Mmad(cIm, w2Re, l0bIm, m);
    SetFlag<HardEvent::M_FIX>(1);

    FixpipeParamsV220 fp2{};
    if constexpr (L1 == 16U) {
      fp2.mSize = PREV_RT * L2;
      fp2.nSize = 16;
      fp2.srcStride = PREV_RT * L2;
      fp2.dstStride = 16;
      fp2.quantPre = QuantMode_t::F322F16;
      fp2.ndNum = 1;
    } else {
      fp2.mSize = L2;
      fp2.nSize = L1;
      fp2.srcStride = L2;
      fp2.dstStride = L1;
      fp2.quantPre = QuantMode_t::F322F16;
      fp2.ndNum = PREV_RT;
      fp2.srcNdStride = static_cast<uint16_t>((L2 * L1) / 256U);
      fp2.dstNdStride = static_cast<uint16_t>(L);
    }

    WaitFlag<HardEvent::M_FIX>(0);
    Fixpipe<half, float, CFG_ROW_MAJOR>(outReBase[outReOff], cRe, fp2);
    WaitFlag<HardEvent::M_FIX>(1);
    Fixpipe<half, float, CFG_ROW_MAJOR>(outImBase[outImOff], cIm, fp2);
    PipeBarrier<PIPE_ALL>();
  }

  template <bool ODD_B>
  __aicore__ inline void CubeRowPass(
    const GlobalTensor<half> &inGm, const GlobalTensor<half> &outGm, const GlobalTensor<half> &wsGm,
    uint32_t group, uint32_t B, uint32_t numPairs, uint32_t blocks,
    const LocalTensor<half> &l1Re0, const LocalTensor<half> &l1Im0,
    const LocalTensor<half> &l1Re1, const LocalTensor<half> &l1Im1,
    const LocalTensor<half> &l0bRe, const LocalTensor<half> &l0bIm,
    const LocalTensor<float> &cRe, const LocalTensor<float> &cIm,
    const LocalTensor<half> &w1Re, const LocalTensor<half> &w1PosIm, const LocalTensor<half> &w1NegIm,
    const LocalTensor<half> &w2Re, const LocalTensor<half> &w2PosIm, const LocalTensor<half> &w2NegIm) {
    uint32_t K = 0U, fullWaves = 0U;
    bool hasHalfTail = false;
    GetTileSchedule(group, numPairs, blocks, K, fullWaves, hasHalfTail);
    if (K == 0U) {
      return;
    }

    uint32_t pair0 = 0U, r0_0 = 0U;
    if (hasHalfTail && fullWaves == 0U) {
      ResolveHalfTailTile(group, numPairs, blocks, 0U, pair0, r0_0);
      const uint64_t rOff0 = static_cast<uint64_t>(r0_0) * L;
      const uint64_t prevReOff = static_cast<uint64_t>(2U * pair0) * PLANE + rOff0;
      const bool prevWs = ODD_B && (2U * pair0 + 1U >= B);
      const uint64_t prevImOff = prevWs ? rOff0 : (prevReOff + PLANE);
      const GlobalTensor<half> *prevInImB  = prevWs ? &wsGm : &inGm;
      const GlobalTensor<half> *prevOutImB = prevWs ? &wsGm : &outGm;
      CubeStep1<TAIL_RT, TAIL_RT, false, false, false>(
        0U, 0U, inGm, prevReOff, *prevInImB, prevImOff, outGm, prevReOff, *prevOutImB, prevImOff,
        inGm, prevReOff, *prevInImB, prevImOff,
        l1Re0, l1Im0, l1Re1, l1Im1, l0bRe, l0bIm, cRe, cIm, w1Re, w1PosIm, w1NegIm);
      CrossCoreWaitFlag<2>(1U);
      CubeStep3<TAIL_RT, TAIL_RT, false, false>(
        outGm, prevReOff, *prevOutImB, prevImOff, inGm, prevReOff, *prevInImB, prevImOff,
        l1Re0, l1Im0, l1Re1, l1Im1, l0bRe, l0bIm, cRe, cIm, w2Re, w2PosIm, w2NegIm);
      return;
    }

    ResolveFullTile(0U, group, blocks, pair0, r0_0);
    const uint64_t rOff0 = static_cast<uint64_t>(r0_0) * L;
    uint64_t prevReOff = static_cast<uint64_t>(2U * pair0) * PLANE + rOff0;
    const bool prevWs  = ODD_B && (2U * pair0 + 1U >= B);
    uint64_t prevImOff = prevWs ? rOff0 : (prevReOff + PLANE);
    const GlobalTensor<half> *prevInImB  = prevWs ? &wsGm : &inGm;
    const GlobalTensor<half> *prevOutImB = prevWs ? &wsGm : &outGm;

    if (K == 1U) {
      CubeStep1<R_TILE, R_TILE, false, false, false>(
        0U, 0U, inGm, prevReOff, *prevInImB, prevImOff, outGm, prevReOff, *prevOutImB, prevImOff,
        inGm, prevReOff, *prevInImB, prevImOff,
        l1Re0, l1Im0, l1Re1, l1Im1, l0bRe, l0bIm, cRe, cIm, w1Re, w1PosIm, w1NegIm);
      CrossCoreWaitFlag<2>(1U);
      CubeStep3<R_TILE, R_TILE, false, false>(
        outGm, prevReOff, *prevOutImB, prevImOff, inGm, prevReOff, *prevInImB, prevImOff,
        l1Re0, l1Im0, l1Re1, l1Im1, l0bRe, l0bIm, cRe, cIm, w2Re, w2PosIm, w2NegIm);
      return;
    }

    uint32_t pair1 = 0U, r0_1 = 0U;
    const bool secondIsTail = (hasHalfTail && fullWaves == 1U);
    if (secondIsTail) {
      ResolveHalfTailTile(group, numPairs, blocks, 1U, pair1, r0_1);
    } else {
      ResolveFullTile(1U, group, blocks, pair1, r0_1);
    }
    const uint64_t rOff1 = static_cast<uint64_t>(r0_1) * L;
    uint64_t curReOff = static_cast<uint64_t>(2U * pair1) * PLANE + rOff1;
    const bool curWs0 = ODD_B && (2U * pair1 + 1U >= B);
    uint64_t curImOff = curWs0 ? rOff1 : (curReOff + PLANE);
    const GlobalTensor<half> *curInImB  = curWs0 ? &wsGm : &inGm;
    const GlobalTensor<half> *curOutImB = curWs0 ? &wsGm : &outGm;

    if (secondIsTail) {
      CubeStep1<R_TILE, TAIL_RT, false, true, false>(
        0U, 0U, inGm, prevReOff, *prevInImB, prevImOff, outGm, prevReOff, *prevOutImB, prevImOff,
        inGm, curReOff, *curInImB, curImOff,
        l1Re0, l1Im0, l1Re1, l1Im1, l0bRe, l0bIm, cRe, cIm, w1Re, w1PosIm, w1NegIm);
    } else {
      CubeStep1<R_TILE, R_TILE, false, true, false>(
        0U, 0U, inGm, prevReOff, *prevInImB, prevImOff, outGm, prevReOff, *prevOutImB, prevImOff,
        inGm, curReOff, *curInImB, curImOff,
        l1Re0, l1Im0, l1Re1, l1Im1, l0bRe, l0bIm, cRe, cIm, w1Re, w1PosIm, w1NegIm);
    }

    const uint32_t fullEnd = hasHalfTail ? fullWaves : K;
    for (uint32_t k = 1U; k < fullEnd; ++k) {
      const uint16_t curSetFlag = (k & 1U) ? 2U : 0U;
      const uint16_t prevWaitFlag = (k & 1U) ? 1U : 3U;

      CubeStep1<R_TILE, R_TILE, true, false, true>(
        curSetFlag, prevWaitFlag, inGm, curReOff, *curInImB, curImOff, outGm, curReOff, *curOutImB, curImOff,
        outGm, prevReOff, *prevOutImB, prevImOff,
        l1Re1, l1Im1, l1Re0, l1Im0, l0bRe, l0bIm, cRe, cIm, w1Re, w1PosIm, w1NegIm);

      if (k + 1U < fullEnd) {
        uint32_t pairN = 0U, r0_N = 0U;
        ResolveFullTile(k + 1U, group, blocks, pairN, r0_N);
        const uint64_t rOffN = static_cast<uint64_t>(r0_N) * L;
        const uint64_t nextReOff = static_cast<uint64_t>(2U * pairN) * PLANE + rOffN;
        const bool nextWs = ODD_B && (2U * pairN + 1U >= B);
        const uint64_t nextImOff = nextWs ? rOffN : (nextReOff + PLANE);
        const GlobalTensor<half> *nextInImB  = nextWs ? &wsGm : &inGm;
        const GlobalTensor<half> *nextOutImB = nextWs ? &wsGm : &outGm;
        CubeStep3<R_TILE, R_TILE, true, true>(
          outGm, prevReOff, *prevOutImB, prevImOff, inGm, nextReOff, *nextInImB, nextImOff,
          l1Re0, l1Im0, l1Re1, l1Im1, l0bRe, l0bIm, cRe, cIm, w2Re, w2PosIm, w2NegIm);
        prevReOff  = curReOff;
        prevImOff  = curImOff;
        prevOutImB = curOutImB;
        curReOff   = nextReOff;
        curImOff   = nextImOff;
        curInImB   = nextInImB;
        curOutImB  = nextOutImB;
      } else if (hasHalfTail) {
        uint32_t pairN = 0U, r0_N = 0U;
        ResolveHalfTailTile(group, numPairs, blocks, fullWaves, pairN, r0_N);
        const uint64_t rOffN = static_cast<uint64_t>(r0_N) * L;
        const uint64_t nextReOff = static_cast<uint64_t>(2U * pairN) * PLANE + rOffN;
        const bool nextWs = ODD_B && (2U * pairN + 1U >= B);
        const uint64_t nextImOff = nextWs ? rOffN : (nextReOff + PLANE);
        const GlobalTensor<half> *nextInImB  = nextWs ? &wsGm : &inGm;
        const GlobalTensor<half> *nextOutImB = nextWs ? &wsGm : &outGm;
        CubeStep3<R_TILE, TAIL_RT, true, true>(
          outGm, prevReOff, *prevOutImB, prevImOff, inGm, nextReOff, *nextInImB, nextImOff,
          l1Re0, l1Im0, l1Re1, l1Im1, l0bRe, l0bIm, cRe, cIm, w2Re, w2PosIm, w2NegIm);
        prevReOff  = curReOff;
        prevImOff  = curImOff;
        prevOutImB = curOutImB;
        curReOff   = nextReOff;
        curImOff   = nextImOff;
        curInImB   = nextInImB;
        curOutImB  = nextOutImB;
      } else {
        CubeStep3<R_TILE, R_TILE, true, false>(
          outGm, prevReOff, *prevOutImB, prevImOff, inGm, curReOff, *curInImB, curImOff,
          l1Re0, l1Im0, l1Re1, l1Im1, l0bRe, l0bIm, cRe, cIm, w2Re, w2PosIm, w2NegIm);
        prevReOff  = curReOff;
        prevImOff  = curImOff;
        prevOutImB = curOutImB;
      }
    }

    if (hasHalfTail) {
      const uint32_t k = fullWaves;
      const uint16_t curSetFlag = (k & 1U) ? 2U : 0U;
      const uint16_t prevWaitFlag = (k & 1U) ? 1U : 3U;
      CubeStep1<TAIL_RT, R_TILE, true, false, true>(
        curSetFlag, prevWaitFlag, inGm, curReOff, *curInImB, curImOff, outGm, curReOff, *curOutImB, curImOff,
        outGm, prevReOff, *prevOutImB, prevImOff,
        l1Re1, l1Im1, l1Re0, l1Im0, l0bRe, l0bIm, cRe, cIm, w1Re, w1PosIm, w1NegIm);
      CubeStep3<R_TILE, TAIL_RT, true, false>(
        outGm, prevReOff, *prevOutImB, prevImOff, inGm, curReOff, *curInImB, curImOff,
        l1Re0, l1Im0, l1Re1, l1Im1, l0bRe, l0bIm, cRe, cIm, w2Re, w2PosIm, w2NegIm);
      const uint16_t lastWaitFlag = ((K - 1U) & 1U) ? 3U : 1U;
      CrossCoreWaitFlag<2>(lastWaitFlag);
      CubeStep3<TAIL_RT, TAIL_RT, false, false>(
        outGm, curReOff, *curOutImB, curImOff, outGm, curReOff, *curOutImB, curImOff,
        l1Re0, l1Im0, l1Re1, l1Im1, l0bRe, l0bIm, cRe, cIm, w2Re, w2PosIm, w2NegIm);
    } else {
      const uint16_t lastWaitFlag = ((K - 1U) & 1U) ? 3U : 1U;
      CrossCoreWaitFlag<2>(lastWaitFlag);
      CubeStep3<R_TILE, R_TILE, false, false>(
        outGm, prevReOff, *prevOutImB, prevImOff, outGm, prevReOff, *prevOutImB, prevImOff,
        l1Re0, l1Im0, l1Re1, l1Im1, l0bRe, l0bIm, cRe, cIm, w2Re, w2PosIm, w2NegIm);
    }
  }

  __aicore__ __attribute__((noinline)) void RunCube(GM_ADDR fieldAddr, GM_ADDR outAddr, GM_ADDR wsAddr, GM_ADDR tilingAddr,
                            uint32_t group, uint32_t B, uint32_t numPairs, uint32_t blocks) {
    GlobalTensor<half> fieldGm, outGm, wsGm, tblGm;
    fieldGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(fieldAddr + BPGM_OFFSET), static_cast<uint64_t>(B) * PLANE);
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(outAddr), static_cast<uint64_t>(B) * PLANE);
    wsGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(wsAddr), PLANE);
    tblGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(tilingAddr) + 16, T_BASE + 2U * L);

    TPipe pipe;
    TBuf<TPosition::A1> l1Buf;
    TBuf<TPosition::A2> l0aBuf;
    TBuf<TPosition::B2> l0bBuf;
    TBuf<TPosition::CO1> l0cBuf;
    pipe.InitBuffer(l1Buf, (3U * W_MAX_ELEMS + 4U * TILE_H) * sizeof(half));
    pipe.InitBuffer(l0aBuf, (SAME_W ? (3U * W1_ELEMS) : (3U * W1_ELEMS + 3U * W2_ELEMS)) * sizeof(half));
    pipe.InitBuffer(l0bBuf, 2U * TILE_H * sizeof(half));
    pipe.InitBuffer(l0cBuf, 2U * TILE_H * sizeof(float));

    LocalTensor<half> l1    = l1Buf.Get<half>();
    LocalTensor<half> l1W0  = l1[0];
    LocalTensor<half> l1W1  = l1[W_MAX_ELEMS];
    LocalTensor<half> l1W2  = l1[2U * W_MAX_ELEMS];
    LocalTensor<half> l1Re0 = l1[3U * W_MAX_ELEMS];
    LocalTensor<half> l1Im0 = l1[3U * W_MAX_ELEMS + TILE_H];
    LocalTensor<half> l1Re1 = l1[3U * W_MAX_ELEMS + 2U * TILE_H];
    LocalTensor<half> l1Im1 = l1[3U * W_MAX_ELEMS + 3U * TILE_H];

    LocalTensor<half> l0a   = l0aBuf.Get<half>();
    LocalTensor<half> w1Re  = l0a[0];
    LocalTensor<half> w1Im  = l0a[W1_ELEMS];
    LocalTensor<half> w1NIm = l0a[2U * W1_ELEMS];
    LocalTensor<half> w2Re  = l0a[W2_BASE];
    LocalTensor<half> w2Im  = l0a[W2_BASE + W2_ELEMS];
    LocalTensor<half> w2NIm = l0a[W2_BASE + 2U * W2_ELEMS];

    LocalTensor<half> l0bRe = l0bBuf.Get<half>()[0];
    LocalTensor<half> l0bIm = l0bBuf.Get<half>()[TILE_H];
    LocalTensor<float> l0c  = l0cBuf.Get<float>();
    LocalTensor<float> cRe  = l0c[0];
    LocalTensor<float> cIm  = l0c[TILE_H];

    Nd2NzParams ndW1{};
    ndW1.ndNum = 1; ndW1.nValue = L1; ndW1.dValue = L1;
    ndW1.srcDValue = L1; ndW1.dstNzC0Stride = L1; ndW1.dstNzNStride = 1;
    if constexpr (L == 2048U) {
      SyncAll<false>();
      DataCopy(l1W0, outGm[12288U], ndW1);
      DataCopy(l1W1, outGm[12288U + W1_ELEMS], ndW1);
      DataCopy(l1W2, outGm[12288U + 2U * W1_ELEMS], ndW1);
      SetFlag<HardEvent::MTE2_MTE1>(0);
      WaitFlag<HardEvent::MTE2_MTE1>(0);
      LoadWL0A<L1>(w1Re, l1W0);
      LoadWL0A<L1>(w1Im, l1W1);
      LoadWL0A<L1>(w1NIm, l1W2);
      SetFlag<HardEvent::MTE1_MTE2>(0);
      WaitFlag<HardEvent::MTE1_MTE2>(0);
      Nd2NzParams ndW2{};
      ndW2.ndNum = 1; ndW2.nValue = L2; ndW2.dValue = L2;
      ndW2.srcDValue = L2; ndW2.dstNzC0Stride = L2; ndW2.dstNzNStride = 1;
      DataCopy(l1W0, outGm[0], ndW2);
      DataCopy(l1W1, outGm[W2_ELEMS], ndW2);
      DataCopy(l1W2, outGm[2U * W2_ELEMS], ndW2);
      SetFlag<HardEvent::MTE2_MTE1>(0);
      CrossCoreSetFlag<0, PIPE_MTE2>(6);
      WaitFlag<HardEvent::MTE2_MTE1>(0);
      LoadWL0A<L2>(w2Re, l1W0);
      LoadWL0A<L2>(w2Im, l1W1);
      LoadWL0A<L2>(w2NIm, l1W2);
      CrossCoreWaitFlag<0>(6);
    } else {
      DataCopy(l1W0, tblGm[0], ndW1);
      DataCopy(l1W1, tblGm[W1_ELEMS], ndW1);
      DataCopy(l1W2, tblGm[2U * W1_ELEMS], ndW1);
      SetFlag<HardEvent::MTE2_MTE1>(0);
      WaitFlag<HardEvent::MTE2_MTE1>(0);
      LoadWL0A<L1>(w1Re, l1W0);
      LoadWL0A<L1>(w1Im, l1W1);
      LoadWL0A<L1>(w1NIm, l1W2);
      if constexpr (!SAME_W) {
        SetFlag<HardEvent::MTE1_MTE2>(0);
        WaitFlag<HardEvent::MTE1_MTE2>(0);
        Nd2NzParams ndW2{};
        ndW2.ndNum = 1; ndW2.nValue = L2; ndW2.dValue = L2;
        ndW2.srcDValue = L2; ndW2.dstNzC0Stride = L2; ndW2.dstNzNStride = 1;
        DataCopy(l1W0, tblGm[W2_BASE], ndW2);
        DataCopy(l1W1, tblGm[W2_BASE + W2_ELEMS], ndW2);
        DataCopy(l1W2, tblGm[W2_BASE + 2U * W2_ELEMS], ndW2);
        SetFlag<HardEvent::MTE2_MTE1>(0);
        WaitFlag<HardEvent::MTE2_MTE1>(0);
        LoadWL0A<L2>(w2Re, l1W0);
        LoadWL0A<L2>(w2Im, l1W1);
        LoadWL0A<L2>(w2NIm, l1W2);
      }
    }
    if ((B & 1U) != 0U) {
      SyncAll<false>();
    }
    PipeBarrier<PIPE_ALL>();

    #pragma clang loop unroll(disable)
    for (uint32_t pass = 0U; pass < 4U; ++pass) {
      const GlobalTensor<half> &inGm = (pass == 0U) ? fieldGm : outGm;
      const LocalTensor<half> &pW1Pos = (pass < 2U) ? w1Im  : w1NIm;
      const LocalTensor<half> &pW1Neg = (pass < 2U) ? w1NIm : w1Im;
      const LocalTensor<half> &pW2Pos = (pass < 2U) ? w2Im  : w2NIm;
      const LocalTensor<half> &pW2Neg = (pass < 2U) ? w2NIm : w2Im;
      if ((B & 1U) == 0U) {
        CubeRowPass<false>(inGm, outGm, wsGm, group, B, numPairs, blocks,
                   l1Re0, l1Im0, l1Re1, l1Im1, l0bRe, l0bIm, cRe, cIm,
                   w1Re, pW1Pos, pW1Neg, w2Re, pW2Pos, pW2Neg);
      } else {
        CubeRowPass<true>(inGm, outGm, wsGm, group, B, numPairs, blocks,
                  l1Re0, l1Im0, l1Re1, l1Im1, l0bRe, l0bIm, cRe, cIm,
                  w1Re, pW1Pos, pW1Neg, w2Re, pW2Pos, pW2Neg);
      }
      if (pass == 3U) {
        break;
      }
      SyncAll<false>();
      SyncAll<false>();
    }
    PipeBarrier<PIPE_ALL>();
  }

  __aicore__ inline void Transpose64x64Half(const LocalTensor<half> &dst, const LocalTensor<half> &src) {
    uint64_t srcList[16], dstList[16];
    const uint64_t sBase = static_cast<uint64_t>(src.GetPhyAddr());
    const uint64_t dBase = static_cast<uint64_t>(dst.GetPhyAddr());
    for (uint32_t br = 0U; br < 4U; ++br) {
      const uint64_t sRow = sBase + static_cast<uint64_t>(br) * 2048ULL;
      const uint64_t dCol = dBase + static_cast<uint64_t>(br) * 32ULL;
      for (uint32_t i = 0U; i < 16U; ++i) {
        srcList[i] = sRow + static_cast<uint64_t>(i) * 128ULL;
        dstList[i] = dCol + static_cast<uint64_t>(i) * 128ULL;
      }
      TransDataTo5HD<half>(dstList, srcList, TransDataTo5HDParams{false, false, 4, 64, 1});
    }
  }

  __aicore__ inline void Transpose128x128Half(const LocalTensor<half> &dst, const LocalTensor<half> &src) {
    uint64_t srcList[16], dstList[16];
    const uint64_t sBase = static_cast<uint64_t>(src.GetPhyAddr());
    const uint64_t dBase = static_cast<uint64_t>(dst.GetPhyAddr());
    for (uint32_t br = 0U; br < 8U; ++br) {
      const uint64_t sRow = sBase + static_cast<uint64_t>(br) * 4096ULL;
      const uint64_t dCol = dBase + static_cast<uint64_t>(br) * 32ULL;
      for (uint32_t i = 0U; i < 16U; ++i) {
        srcList[i] = sRow + static_cast<uint64_t>(i) * 256ULL;
        dstList[i] = dCol + static_cast<uint64_t>(i) * 256ULL;
      }
      TransDataTo5HD<half>(dstList, srcList, TransDataTo5HDParams{false, false, 8, 128, 1});
    }
  }

  template <uint32_t RH>
  __aicore__ inline void TransposeStep2Half(const LocalTensor<half> &dst, const LocalTensor<half> &src) {
    uint64_t srcList[16], dstList[16];
    const uint64_t sBase = static_cast<uint64_t>(src.GetPhyAddr());
    const uint64_t dBase = static_cast<uint64_t>(dst.GetPhyAddr());
    constexpr uint64_t SRC_ROW_B = static_cast<uint64_t>(RH * L2) * 2ULL;
    constexpr uint64_t DST_ROW_B = static_cast<uint64_t>(RH * L1) * 2ULL;
    constexpr uint16_t SRC_REP = static_cast<uint16_t>(L2 / 16U);
    constexpr uint16_t DST_REP = static_cast<uint16_t>(L1 / 16U);
    if constexpr (DST_REP == 1U && SRC_REP == 1U) {
      for (uint32_t r = 0U; r < RH; ++r) {
        for (uint32_t i = 0U; i < 16U; ++i) {
          srcList[i] = sBase + static_cast<uint64_t>(i) * SRC_ROW_B + static_cast<uint64_t>(r) * 32ULL;
          dstList[i] = dBase + static_cast<uint64_t>(i) * DST_ROW_B + static_cast<uint64_t>(r) * 32ULL;
        }
        TransDataTo5HD<half>(dstList, srcList, TransDataTo5HDParams{false, false, 1, 0, 0});
      }
      return;
    }
    for (uint32_t bk = 0U; bk < L1 / 16U; ++bk) {
      for (uint32_t bn = 0U; bn < L2 / 16U; ++bn) {
        const uint64_t sOff = sBase + static_cast<uint64_t>(bk) * 16ULL * SRC_ROW_B + static_cast<uint64_t>(bn) * 32ULL;
        const uint64_t dOff = dBase + static_cast<uint64_t>(bn) * 16ULL * DST_ROW_B + static_cast<uint64_t>(bk) * 32ULL;
        for (uint32_t i = 0U; i < 16U; ++i) {
          srcList[i] = sOff + static_cast<uint64_t>(i) * SRC_ROW_B;
          dstList[i] = dOff + static_cast<uint64_t>(i) * DST_ROW_B;
        }
        TransDataTo5HD<half>(dstList, srcList,
                   TransDataTo5HDParams{false, false, static_cast<uint8_t>(RH), DST_REP, SRC_REP});
      }
    }
  }

  __aicore__ inline void VecTranspose128AllPlanes(
    const GlobalTensor<half> &outGm, const GlobalTensor<half> &wsGm, uint32_t B,
    uint32_t aivId, uint32_t totalAivs, uint32_t numPlanes,
    const LocalTensor<half> &bufA, const LocalTensor<half> &bufB,
    const LocalTensor<half> &bufAT, const LocalTensor<half> &bufBT) {
    constexpr uint32_t NT = L / 128U;
    constexpr uint32_t OFF_PAIRS = (NT * (NT - 1U)) / 2U;
    constexpr uint16_t GAP = static_cast<uint16_t>((L - 128U) / 16U);
    const DataCopyParams dpIn{128, 8, GAP, 0};
    const DataCopyParams dpOut{128, 8, 0, GAP};
    const uint32_t offTasks  = numPlanes * OFF_PAIRS;
    const uint32_t diagTasks = (numPlanes >> 1U) * NT;
    const uint32_t totalTasks = offTasks + diagTasks;

    uint32_t iter = 0U;
    for (uint32_t task = aivId; task < totalTasks; task += totalAivs, ++iter) {
      if (iter >= 1U) {
        WaitFlag<HardEvent::V_MTE2>(0);
      }
      if (task < offTasks) {
        const uint32_t pl = task / OFF_PAIRS;
        uint32_t idx = task % OFF_PAIRS;
        uint32_t tr = 0U;
        while (idx >= (NT - 1U) - tr) {
          idx -= ((NT - 1U) - tr);
          ++tr;
        }
        const uint32_t tc = tr + 1U + idx;
        const bool plWs = (pl >= B);
        const GlobalTensor<half> &plGm = plWs ? wsGm : outGm;
        const uint64_t plBase = plWs ? 0ULL : (static_cast<uint64_t>(pl) * PLANE);
        const uint64_t offA = plBase + static_cast<uint64_t>(tr * 128U) * L + tc * 128U;
        const uint64_t offB = plBase + static_cast<uint64_t>(tc * 128U) * L + tr * 128U;
        DataCopy(bufA, plGm[offA], dpIn);
        DataCopy(bufB, plGm[offB], dpIn);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        if (iter >= 1U) {
          WaitFlag<HardEvent::MTE3_V>(0);
        }
        Transpose128x128Half(bufAT, bufA);
        Transpose128x128Half(bufBT, bufB);
        SetFlag<HardEvent::V_MTE2>(0);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(plGm[offB], bufAT, dpOut);
        DataCopy(plGm[offA], bufBT, dpOut);
        SetFlag<HardEvent::MTE3_V>(0);
      } else {
        const uint32_t dTask = task - offTasks;
        const uint32_t pair  = dTask / NT;
        const uint32_t tr    = dTask % NT;
        const uint32_t plA   = 2U * pair;
        const uint32_t plB   = plA + 1U;
        const uint64_t diagOff = static_cast<uint64_t>(tr * 128U) * L + tr * 128U;
        const uint64_t offA  = static_cast<uint64_t>(plA) * PLANE + diagOff;
        const bool bWs       = (plB >= B);
        const GlobalTensor<half> &plGmB = bWs ? wsGm : outGm;
        const uint64_t offB  = bWs ? diagOff : (static_cast<uint64_t>(plB) * PLANE + diagOff);
        DataCopy(bufA, outGm[offA], dpIn);
        DataCopy(bufB, plGmB[offB], dpIn);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        if (iter >= 1U) {
          WaitFlag<HardEvent::MTE3_V>(0);
        }
        Transpose128x128Half(bufAT, bufA);
        Transpose128x128Half(bufBT, bufB);
        SetFlag<HardEvent::V_MTE2>(0);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(outGm[offA], bufAT, dpOut);
        DataCopy(plGmB[offB], bufBT, dpOut);
        SetFlag<HardEvent::MTE3_V>(0);
      }
    }
    if (iter >= 1U) {
      WaitFlag<HardEvent::V_MTE2>(0);
      WaitFlag<HardEvent::MTE3_V>(0);
    }
    PipeBarrier<PIPE_ALL>();
  }

  __aicore__ inline void VecTranspose64AllPlanes(
    const GlobalTensor<half> &outGm, const GlobalTensor<half> &wsGm, uint32_t B,
    uint32_t aivId, uint32_t totalAivs, uint32_t numPlanes,
    const LocalTensor<half> &bufA, const LocalTensor<half> &bufB,
    const LocalTensor<half> &bufAT, const LocalTensor<half> &bufBT) {
    constexpr uint32_t NT = L / 64U;
    constexpr uint32_t OFF_PAIRS = (NT * (NT - 1U)) / 2U;
    constexpr uint16_t GAP = static_cast<uint16_t>((L - 64U) / 16U);
    const DataCopyParams dpIn{64, 4, GAP, 0};
    const DataCopyParams dpOut{64, 4, 0, GAP};
    const uint32_t offTasks  = numPlanes * OFF_PAIRS;
    const uint32_t diagTasks = (numPlanes >> 1U) * NT;
    const uint32_t totalTasks = offTasks + diagTasks;

    uint32_t iter = 0U;
    for (uint32_t task = aivId; task < totalTasks; task += totalAivs, ++iter) {
      if (iter >= 1U) {
        WaitFlag<HardEvent::V_MTE2>(0);
      }
      if (task < offTasks) {
        const uint32_t pl = task / OFF_PAIRS;
        uint32_t idx = task % OFF_PAIRS;
        uint32_t tr = 0U;
        while (idx >= (NT - 1U) - tr) {
          idx -= ((NT - 1U) - tr);
          ++tr;
        }
        const uint32_t tc = tr + 1U + idx;
        const bool plWs = (pl >= B);
        const GlobalTensor<half> &plGm = plWs ? wsGm : outGm;
        const uint64_t plBase = plWs ? 0ULL : (static_cast<uint64_t>(pl) * PLANE);
        const uint64_t offA = plBase + static_cast<uint64_t>(tr * 64U) * L + tc * 64U;
        const uint64_t offB = plBase + static_cast<uint64_t>(tc * 64U) * L + tr * 64U;
        DataCopy(bufA, plGm[offA], dpIn);
        DataCopy(bufB, plGm[offB], dpIn);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        if (iter >= 1U) {
          WaitFlag<HardEvent::MTE3_V>(0);
        }
        Transpose64x64Half(bufAT, bufA);
        Transpose64x64Half(bufBT, bufB);
        SetFlag<HardEvent::V_MTE2>(0);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(plGm[offB], bufAT, dpOut);
        DataCopy(plGm[offA], bufBT, dpOut);
        SetFlag<HardEvent::MTE3_V>(0);
      } else {
        const uint32_t dTask = task - offTasks;
        const uint32_t pair  = dTask / NT;
        const uint32_t tr    = dTask % NT;
        const uint32_t plA   = 2U * pair;
        const uint32_t plB   = plA + 1U;
        const uint64_t diagOff = static_cast<uint64_t>(tr * 64U) * L + tr * 64U;
        const uint64_t offA  = static_cast<uint64_t>(plA) * PLANE + diagOff;
        const bool bWs       = (plB >= B);
        const GlobalTensor<half> &plGmB = bWs ? wsGm : outGm;
        const uint64_t offB  = bWs ? diagOff : (static_cast<uint64_t>(plB) * PLANE + diagOff);
        DataCopy(bufA, outGm[offA], dpIn);
        DataCopy(bufB, plGmB[offB], dpIn);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        if (iter >= 1U) {
          WaitFlag<HardEvent::MTE3_V>(0);
        }
        Transpose64x64Half(bufAT, bufA);
        Transpose64x64Half(bufBT, bufB);
        SetFlag<HardEvent::V_MTE2>(0);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(outGm[offA], bufAT, dpOut);
        DataCopy(plGmB[offB], bufBT, dpOut);
        SetFlag<HardEvent::MTE3_V>(0);
      }
    }
    if (iter >= 1U) {
      WaitFlag<HardEvent::V_MTE2>(0);
      WaitFlag<HardEvent::MTE3_V>(0);
    }
    PipeBarrier<PIPE_ALL>();
  }

  __aicore__ inline void VecRowPass(
    bool inverse, bool applyScale, half postScale,
    const GlobalTensor<half> &outGm, const GlobalTensor<half> &wsGm, uint32_t B,
    uint32_t group, uint32_t sub, uint32_t numPairs, uint32_t blocks,
    const LocalTensor<half> &tTileReH, const LocalTensor<half> &tTileImH,
    const LocalTensor<half> &stReH, const LocalTensor<half> &stImH,
    const LocalTensor<half> &trRe0, const LocalTensor<half> &trRe1,
    const LocalTensor<half> &trIm0, const LocalTensor<half> &trIm1,
    const LocalTensor<half> &w0H, const LocalTensor<half> &w1H,
    const LocalTensor<half> &w2H, const LocalTensor<half> &w3H) {
    constexpr uint32_t CHUNK_H = (HALF_H <= 4096U) ? HALF_H : 4096U;
    uint32_t K = 0U, fullWaves = 0U;
    bool hasHalfTail = false;
    GetTileSchedule(group, numPairs, blocks, K, fullWaves, hasHalfTail);
    if (K == 0U) {
      return;
    }

    const uint32_t fullEnd = hasHalfTail ? fullWaves : K;
    const uint64_t fullSubOff = static_cast<uint64_t>(sub) * HALF_H;
    for (uint32_t k = 0U; k < fullEnd; ++k) {
      const int32_t slot = static_cast<int32_t>(k & 1U);
      const uint16_t waitFlag = (k & 1U) ? 2U : 0U;
      const uint16_t doneFlag = (k & 1U) ? 3U : 1U;
      const LocalTensor<half> &trRe = (slot == 0) ? trRe0 : trRe1;
      const LocalTensor<half> &trIm = (slot == 0) ? trIm0 : trIm1;

      uint32_t pair = 0U, r0 = 0U;
      ResolveFullTile(k, group, blocks, pair, r0);
      const uint64_t rowSubOff = static_cast<uint64_t>(r0) * L + fullSubOff;
      const uint64_t reOff = static_cast<uint64_t>(2U * pair) * PLANE + rowSubOff;
      const bool imWs = (2U * pair + 1U >= B);
      const GlobalTensor<half> &imBase = imWs ? wsGm : outGm;
      const uint64_t imOff = imWs ? rowSubOff : (reOff + PLANE);

      CrossCoreWaitFlag<2>(waitFlag);
      if (k >= 1U) {
        WaitFlag<HardEvent::V_MTE2>(0);
      }
      DataCopy(stReH, outGm[reOff], HALF_H);
      DataCopy(stImH, imBase[imOff], HALF_H);
      SetFlag<HardEvent::MTE2_V>(0);

      WaitFlag<HardEvent::MTE2_V>(0);
      for (uint32_t off = 0U; off < HALF_H; off += CHUNK_H) {
        Mul(w0H, stReH[off], tTileReH[off], CHUNK_H);
        Mul(w1H, stImH[off], tTileImH[off], CHUNK_H);
        Mul(w2H, stReH[off], tTileImH[off], CHUNK_H);
        Mul(w3H, stImH[off], tTileReH[off], CHUNK_H);
        PipeBarrier<PIPE_V>();
        if (!inverse) {
          Sub(stReH[off], w0H, w1H, CHUNK_H);
          Add(stImH[off], w3H, w2H, CHUNK_H);
        } else {
          Add(stReH[off], w0H, w1H, CHUNK_H);
          Sub(stImH[off], w3H, w2H, CHUNK_H);
        }
        PipeBarrier<PIPE_V>();
        if (applyScale) {
          Muls(stReH[off], stReH[off], postScale, CHUNK_H);
          Muls(stImH[off], stImH[off], postScale, CHUNK_H);
          PipeBarrier<PIPE_V>();
        }
      }

      if (k >= 2U) {
        WaitFlag<HardEvent::MTE3_V>(slot);
      }
      TransposeStep2Half<R_HALF>(trRe, stReH);
      TransposeStep2Half<R_HALF>(trIm, stImH);
      SetFlag<HardEvent::V_MTE2>(0);
      SetFlag<HardEvent::V_MTE3>(slot);

      WaitFlag<HardEvent::V_MTE3>(slot);
      DataCopy(outGm[reOff], trRe, HALF_H);
      DataCopy(imBase[imOff], trIm, HALF_H);
      CrossCoreSetFlag<2, PIPE_MTE3>(doneFlag);
      SetFlag<HardEvent::MTE3_V>(slot);
    }

    if (hasHalfTail) {
      constexpr uint32_t TAIL_HH = TAIL_RH * L;
      constexpr uint32_t ROW_LEN = TAIL_RH * L2;
      constexpr uint8_t D_BLK = static_cast<uint8_t>(ROW_LEN / 16U);
      constexpr uint8_t T_BLK = static_cast<uint8_t>((R_HALF * L2) / 16U);
      const uint32_t k = fullWaves;
      const int32_t slot = static_cast<int32_t>(k & 1U);
      const uint16_t waitFlag = (k & 1U) ? 2U : 0U;
      const uint16_t doneFlag = (k & 1U) ? 3U : 1U;
      const LocalTensor<half> &trRe = (slot == 0) ? trRe0 : trRe1;
      const LocalTensor<half> &trIm = (slot == 0) ? trIm0 : trIm1;

      uint32_t pair = 0U, r0 = 0U;
      ResolveHalfTailTile(group, numPairs, blocks, fullWaves, pair, r0);
      const uint64_t rowSubOff = static_cast<uint64_t>(r0) * L + static_cast<uint64_t>(sub) * TAIL_HH;
      const uint64_t reOff = static_cast<uint64_t>(2U * pair) * PLANE + rowSubOff;
      const bool imWs = (2U * pair + 1U >= B);
      const GlobalTensor<half> &imBase = imWs ? wsGm : outGm;
      const uint64_t imOff = imWs ? rowSubOff : (reOff + PLANE);

      CrossCoreWaitFlag<2>(waitFlag);
      if (k >= 1U) {
        WaitFlag<HardEvent::V_MTE2>(0);
      }
      DataCopy(stReH, outGm[reOff], TAIL_HH);
      DataCopy(stImH, imBase[imOff], TAIL_HH);
      SetFlag<HardEvent::MTE2_V>(0);

      WaitFlag<HardEvent::MTE2_V>(0);
      const BinaryRepeatParams rpT{1, 1, 1, D_BLK, D_BLK, T_BLK};
      for (uint32_t cOff = 0U; cOff < ROW_LEN; cOff += 128U) {
        const uint32_t curMask = (ROW_LEN - cOff < 128U) ? (ROW_LEN - cOff) : 128U;
        Mul(w0H[cOff], stReH[cOff], tTileReH[cOff], curMask, L1, rpT);
        Mul(w1H[cOff], stImH[cOff], tTileImH[cOff], curMask, L1, rpT);
        Mul(w2H[cOff], stReH[cOff], tTileImH[cOff], curMask, L1, rpT);
        Mul(w3H[cOff], stImH[cOff], tTileReH[cOff], curMask, L1, rpT);
      }
      PipeBarrier<PIPE_V>();
      if (!inverse) {
        Sub(stReH, w0H, w1H, TAIL_HH);
        Add(stImH, w3H, w2H, TAIL_HH);
      } else {
        Add(stReH, w0H, w1H, TAIL_HH);
        Sub(stImH, w3H, w2H, TAIL_HH);
      }
      PipeBarrier<PIPE_V>();
      if (applyScale) {
        Muls(stReH, stReH, postScale, TAIL_HH);
        Muls(stImH, stImH, postScale, TAIL_HH);
        PipeBarrier<PIPE_V>();
      }

      if (k >= 2U) {
        WaitFlag<HardEvent::MTE3_V>(slot);
      }
      TransposeStep2Half<TAIL_RH>(trRe, stReH);
      TransposeStep2Half<TAIL_RH>(trIm, stImH);
      SetFlag<HardEvent::V_MTE2>(0);
      SetFlag<HardEvent::V_MTE3>(slot);

      WaitFlag<HardEvent::V_MTE3>(slot);
      DataCopy(outGm[reOff], trRe, TAIL_HH);
      DataCopy(imBase[imOff], trIm, TAIL_HH);
      CrossCoreSetFlag<2, PIPE_MTE3>(doneFlag);
      SetFlag<HardEvent::MTE3_V>(slot);
    }

    WaitFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::MTE3_V>(0);
    if (K >= 2U) {
      WaitFlag<HardEvent::MTE3_V>(1);
    }
    PipeBarrier<PIPE_ALL>();
  }

  __aicore__ inline void LoadMirror64x64Half(
    const LocalTensor<half> &dst64x64,
    const GlobalTensor<half> &gm, uint64_t baseOff,
    uint32_t rTile, uint32_t cTile,
    const LocalTensor<half> &raw65x80,
    const LocalTensor<uint32_t> &idxMir8x64) {
    constexpr uint16_t GAP64 = static_cast<uint16_t>((L - 64U) / 16U);
    constexpr uint16_t GAP80 = static_cast<uint16_t>((L - 80U) / 16U);
    const uint32_t rBase = (rTile == 0U) ? (L - 64U) : (L - rTile - 64U);
    const uint32_t rLast = (rTile == 0U) ? 0U : (L - rTile);
    if (cTile > 0U) {
      const uint32_t cBase = L - cTile - 64U;
      DataCopy(raw65x80[0], gm[baseOff + static_cast<uint64_t>(rBase) * L + cBase],
           DataCopyParams{64, 5, GAP80, 0});
      DataCopy(raw65x80[64U * 80U], gm[baseOff + static_cast<uint64_t>(rLast) * L + cBase], 80);
    } else {
      DataCopy(raw65x80[0], gm[baseOff + static_cast<uint64_t>(rBase) * L + (L - 64U)],
           DataCopyParams{64, 4, GAP64, 1});
      DataCopy(raw65x80[64], gm[baseOff + static_cast<uint64_t>(rBase) * L],
           DataCopyParams{64, 1, static_cast<uint16_t>((L - 16U) / 16U), 4});
      DataCopy(raw65x80[64U * 80U], gm[baseOff + static_cast<uint64_t>(rLast) * L + (L - 64U)], 64);
      DataCopy(raw65x80[64U * 80U + 64U], gm[baseOff + static_cast<uint64_t>(rLast) * L], 16);
    }
    SetFlag<HardEvent::MTE2_V>(2);
    WaitFlag<HardEvent::MTE2_V>(2);

    LocalTensor<uint16_t> dstU16 = dst64x64.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> rawU16 = raw65x80.ReinterpretCast<uint16_t>();
    for (uint32_t blk = 0U; blk < 8U; ++blk) {
      const uint32_t rawBase = (57U - blk * 8U) * 80U;
      Gather(dstU16[blk * 512U], rawU16[rawBase], idxMir8x64, 0U, 512U);
    }
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(2);
    WaitFlag<HardEvent::V_MTE2>(2);
  }

  __aicore__ inline void VecMulHEvenTransposed64(
    const GlobalTensor<half> &hGm, const GlobalTensor<half> &outGm, const GlobalTensor<half> &wsGm,
    uint32_t B, uint32_t norm,
    uint32_t aivId, uint32_t totalAivs, uint32_t numPairs,
    const LocalTensor<uint32_t> &idxMir8x64,
    const LocalTensor<half> &hDirH, const LocalTensor<half> &hMirRawH,
    const LocalTensor<half> &hMirH, const LocalTensor<half> &hEvenT,
    const LocalTensor<half> &fRe0, const LocalTensor<half> &fRe1,
    const LocalTensor<half> &fIm0, const LocalTensor<half> &fIm1,
    const LocalTensor<float> &fp32Scratch) {
    constexpr uint32_t NT = L / 64U;
    constexpr uint32_t TOTAL_TILES = NT * NT;
    constexpr uint16_t GAP64 = static_cast<uint16_t>((L - 64U) / 16U);
    const DataCopyParams dp64In{64, 4, GAP64, 0};
    const DataCopyParams dp64Out{64, 4, 0, GAP64};

    const uint32_t totalItems = TOTAL_TILES * numPairs;
    const uint32_t baseCnt = totalItems / totalAivs;
    const uint32_t rem = totalItems % totalAivs;
    const uint32_t itemStart = aivId * baseCnt + ((aivId < rem) ? aivId : rem);
    const uint32_t itemCnt = baseCnt + ((aivId < rem) ? 1U : 0U);
    if (itemCnt == 0U) {
      return;
    }
    const uint32_t itemEnd = itemStart + itemCnt;
    const uint32_t tiFirst = itemStart / numPairs;
    const uint32_t tiLast  = (itemEnd - 1U) / numPairs;

    uint32_t gIdx = 0U;
    for (uint32_t ti = tiFirst; ti <= tiLast; ++ti) {
      const uint32_t tv = (ti / NT) * 64U;
      const uint32_t tu = (ti % NT) * 64U;
      const uint32_t pStart = (ti == tiFirst) ? (itemStart % numPairs) : 0U;
      const uint32_t pEnd   = (ti == tiLast) ? ((itemEnd - 1U) % numPairs + 1U) : numPairs;
      const uint32_t pCnt   = pEnd - pStart;

      if (ti > tiFirst) {
        WaitFlag<HardEvent::V_MTE2>(3);
      }
      DataCopy(hDirH, hGm[static_cast<uint64_t>(tu) * L + tv], dp64In);
      LoadMirror64x64Half(hMirH, hGm, 0ULL, tu, tv, hMirRawH, idxMir8x64);
      if (norm != 0U) {
        Add(hDirH, hDirH, hMirH, 4096);
        PipeBarrier<PIPE_V>();
        Muls(hDirH, hDirH, static_cast<half>(0.5f), 4096);
        PipeBarrier<PIPE_V>();
      } else {
        LocalTensor<float> f0 = fp32Scratch[0];
        LocalTensor<float> f1 = fp32Scratch[4096];
        Cast<float, half>(f0, hDirH, RoundMode::CAST_NONE, 4096);
        Cast<float, half>(f1, hMirH, RoundMode::CAST_NONE, 4096);
        PipeBarrier<PIPE_V>();
        Add(f0, f0, f1, 4096);
        PipeBarrier<PIPE_V>();
        Muls(f0, f0, 0.5f * static_cast<float>(static_cast<int32_t>(L)), 4096);
        PipeBarrier<PIPE_V>();
        Cast<half, float>(hDirH, f0, RoundMode::CAST_RINT, 4096);
        PipeBarrier<PIPE_V>();
      }
      Transpose64x64Half(hEvenT, hDirH);
      SetFlag<HardEvent::V_MTE2>(3);
      PipeBarrier<PIPE_V>();

      for (uint32_t idx = 0U; idx < pCnt; ++idx, ++gIdx) {
        const uint32_t pair = pStart + idx;
        const int32_t slot = static_cast<int32_t>(gIdx & 1U);
        const LocalTensor<half> &fRe = (slot == 0) ? fRe0 : fRe1;
        const LocalTensor<half> &fIm = (slot == 0) ? fIm0 : fIm1;
        const uint64_t tileOff = static_cast<uint64_t>(tv) * L + tu;
        const uint64_t reOff = static_cast<uint64_t>(2U * pair) * PLANE + tileOff;
        const bool imWs = (2U * pair + 1U >= B);
        const GlobalTensor<half> &imBase = imWs ? wsGm : outGm;
        const uint64_t imOff = imWs ? tileOff : (reOff + PLANE);
        if (gIdx >= 2U) {
          WaitFlag<HardEvent::MTE3_MTE2>(slot);
        }
        DataCopy(fRe, outGm[reOff], dp64In);
        DataCopy(fIm, imBase[imOff], dp64In);
        SetFlag<HardEvent::MTE2_V>(slot);

        WaitFlag<HardEvent::MTE2_V>(slot);
        Mul(fRe, fRe, hEvenT, 4096);
        Mul(fIm, fIm, hEvenT, 4096);
        SetFlag<HardEvent::V_MTE3>(slot);

        WaitFlag<HardEvent::V_MTE3>(slot);
        DataCopy(outGm[reOff], fRe, dp64Out);
        DataCopy(imBase[imOff], fIm, dp64Out);
        SetFlag<HardEvent::MTE3_MTE2>(slot);
      }
    }
    WaitFlag<HardEvent::MTE3_MTE2>(0);
    if (gIdx >= 2U) {
      WaitFlag<HardEvent::MTE3_MTE2>(1);
    }
    WaitFlag<HardEvent::V_MTE2>(3);
    PipeBarrier<PIPE_ALL>();
  }

  __aicore__ inline void BuildADVecHalf(
    const LocalTensor<half> &aVec, const LocalTensor<half> &dVec,
    const LocalTensor<half> &h0U, const LocalTensor<half> &h0N,
    const LocalTensor<half> &h1U, const LocalTensor<half> &h1N,
    const LocalTensor<float> &fp32Buf, uint32_t len, uint32_t norm) {
    if (norm != 0U) {
      Add(h0U, h0U, h0N, len);
      Add(h1U, h1N, h1U, len);
      PipeBarrier<PIPE_V>();
      Add(aVec, h0U, h1U, len);
      Sub(dVec, h0U, h1U, len);
      PipeBarrier<PIPE_V>();
      Muls(aVec, aVec, static_cast<half>(0.25f), len);
      Muls(dVec, dVec, static_cast<half>(0.25f), len);
      PipeBarrier<PIPE_V>();
    } else {
      LocalTensor<float> e0 = fp32Buf[0];
      LocalTensor<float> e1 = fp32Buf[1024];
      LocalTensor<float> tf = fp32Buf[2048];
      LocalTensor<float> df = fp32Buf[3072];
      const float sc = 0.25f * static_cast<float>(static_cast<int32_t>(L));
      for (uint32_t off = 0U; off < len; off += 1024U) {
        const uint32_t cur = (len - off < 1024U) ? (len - off) : 1024U;
        Cast<float, half>(e0, h0U[off], RoundMode::CAST_NONE, cur);
        Cast<float, half>(tf, h0N[off], RoundMode::CAST_NONE, cur);
        Cast<float, half>(e1, h1U[off], RoundMode::CAST_NONE, cur);
        Cast<float, half>(df, h1N[off], RoundMode::CAST_NONE, cur);
        PipeBarrier<PIPE_V>();
        Add(e0, e0, tf, cur);
        Add(e1, e1, df, cur);
        PipeBarrier<PIPE_V>();
        Add(tf, e0, e1, cur);
        Sub(df, e0, e1, cur);
        PipeBarrier<PIPE_V>();
        Muls(tf, tf, sc, cur);
        Muls(df, df, sc, cur);
        PipeBarrier<PIPE_V>();
        Cast<half, float>(aVec[off], tf, RoundMode::CAST_RINT, cur);
        Cast<half, float>(dVec[off], df, RoundMode::CAST_RINT, cur);
        PipeBarrier<PIPE_V>();
      }
    }
  }

  __aicore__ inline void VecUnscrambleBhBHalf(
    const GlobalTensor<half> &hGm, const GlobalTensor<half> &outGm, const GlobalTensor<half> &wsGm,
    uint32_t B, uint32_t norm,
    uint32_t aivId, uint32_t totalAivs, uint32_t numPairs,
    const LocalTensor<uint32_t> &idxNegU16,
    const LocalTensor<half> &bufH,
    const LocalTensor<float> &fp32Extra) {
    constexpr uint32_t U_GRP = (L == 512U) ? 7U : ((L < 512U) ? 4U : ((L == 1024U) ? 2U : 1U));
    constexpr uint32_t GL = U_GRP * L;
    constexpr uint32_t NUM_FULL = (L / 2U - 1U) / U_GRP;
    constexpr uint32_t REM_INT  = (L / 2U - 1U) % U_GRP;
    constexpr uint32_t HAS_REM  = (REM_INT > 0U) ? 1U : 0U;
    constexpr uint32_t TASKS_PER_PAIR = NUM_FULL + HAS_REM + 2U;

    LocalTensor<half> frU  = bufH[0U * GL];
    LocalTensor<half> fiU  = bufH[1U * GL];
    LocalTensor<half> frNr = bufH[2U * GL];
    LocalTensor<half> fiNr = bufH[3U * GL];
    LocalTensor<half> h0U  = bufH[4U * GL];
    LocalTensor<half> h1U  = bufH[5U * GL];
    LocalTensor<half> h0Nr = bufH[6U * GL];
    LocalTensor<half> h1Nr = bufH[7U * GL];
    LocalTensor<half> frN  = bufH[8U * GL];
    LocalTensor<half> fiN  = bufH[9U * GL];
    LocalTensor<half> h0N  = bufH[10U * GL];
    LocalTensor<half> h1N  = bufH[11U * GL];
    LocalTensor<half> aVec = bufH[12U * GL];
    LocalTensor<half> dVec = bufH[13U * GL];
    LocalTensor<half> t1   = bufH[6U * GL];
    LocalTensor<half> t2   = bufH[7U * GL];

    LocalTensor<int32_t> idxNegI32 = idxNegU16.ReinterpretCast<int32_t>();
    LocalTensor<int32_t> idxGrpI32 = bufH[14U * GL].ReinterpretCast<int32_t>();
    LocalTensor<uint32_t> idxNegGrp = idxGrpI32.ReinterpretCast<uint32_t>();
    for (uint32_t d = 0U; d < U_GRP; ++d) {
      Adds(idxGrpI32[d * L], idxNegI32, static_cast<int32_t>((U_GRP - 1U - d) * L * 2U), L);
    }
    PipeBarrier<PIPE_V>();

    LocalTensor<uint16_t> frUU  = frU.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> fiUU  = fiU.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> frNrU = frNr.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> fiNrU = fiNr.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> h0UU  = h0U.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> h0NrU = h0Nr.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> h1UU  = h1U.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> h1NrU = h1Nr.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> frNU  = frN.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> fiNU  = fiN.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> h0NU  = h0N.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> h1NU  = h1N.ReinterpretCast<uint16_t>();

    const uint32_t totalTasks = numPairs * TASKS_PER_PAIR;
    uint32_t iter = 0U;
    for (uint32_t task = aivId; task < totalTasks; task += totalAivs, ++iter) {
      const uint32_t pair = task / TASKS_PER_PAIR;
      const uint32_t tSub = task % TASKS_PER_PAIR;
      const uint32_t pl0 = 2U * pair;
      const uint32_t pl1 = 2U * pair + 1U;
      const uint32_t hPl1 = (pl1 < B) ? pl1 : pl0;

      if (iter >= 1U) {
        WaitFlag<HardEvent::MTE3_MTE2>(0);
      }
      if (tSub < NUM_FULL + HAS_REM) {
        const uint32_t u0  = (tSub < NUM_FULL) ? (1U + tSub * U_GRP) : (1U + NUM_FULL * U_GRP);
        const uint32_t cnt = (tSub < NUM_FULL) ? U_GRP : REM_INT;
        const uint32_t len = cnt * L;
        const uint32_t negStart = L - u0 - (cnt - 1U);
        LocalTensor<uint32_t> idxCur = idxNegGrp[(U_GRP - cnt) * L];

        GlobalTensor<half> out0Pos = outGm[static_cast<uint64_t>(pl0) * PLANE + u0 * L];
        GlobalTensor<half> out1Pos = PlaneSlice(outGm, wsGm, pl1, B, u0 * L);
        GlobalTensor<half> out0Neg = outGm[static_cast<uint64_t>(pl0) * PLANE + negStart * L];
        GlobalTensor<half> out1Neg = PlaneSlice(outGm, wsGm, pl1, B, negStart * L);

        DataCopy(frU,  out0Pos, len);
        DataCopy(fiU,  out1Pos, len);
        DataCopy(frNr, out0Neg, len);
        DataCopy(fiNr, out1Neg, len);
        DataCopy(h0U,  hGm[static_cast<uint64_t>(pl0) * PLANE + u0 * L], len);
        DataCopy(h0Nr, hGm[static_cast<uint64_t>(pl0) * PLANE + negStart * L], len);
        DataCopy(h1U,  hGm[static_cast<uint64_t>(hPl1) * PLANE + u0 * L], len);
        DataCopy(h1Nr, hGm[static_cast<uint64_t>(hPl1) * PLANE + negStart * L], len);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);

        Gather(frNU, frNrU, idxCur, 0U, len);
        Gather(fiNU, fiNrU, idxCur, 0U, len);
        Gather(h0NU, h0NrU, idxCur, 0U, len);
        Gather(h1NU, h1NrU, idxCur, 0U, len);
        PipeBarrier<PIPE_V>();
        BuildADVecHalf(aVec, dVec, h0U, h0N, h1U, h1N, fp32Extra, len, norm);

        Mul(t1, frU, aVec, len);
        Mul(t2, frN, dVec, len);
        PipeBarrier<PIPE_V>();
        Add(h0U, t1, t2, len);
        Mul(t1, fiU, aVec, len);
        Mul(t2, fiN, dVec, len);
        PipeBarrier<PIPE_V>();
        Sub(h1U, t1, t2, len);
        PipeBarrier<PIPE_V>();

        Mul(t1, frN, aVec, len);
        Mul(t2, frU, dVec, len);
        PipeBarrier<PIPE_V>();
        Add(h0N, t1, t2, len);
        Mul(t1, fiN, aVec, len);
        Mul(t2, fiU, dVec, len);
        PipeBarrier<PIPE_V>();
        Sub(h1N, t1, t2, len);
        PipeBarrier<PIPE_V>();

        Gather(frNU, h0NU, idxCur, 0U, len);
        Gather(fiNU, h1NU, idxCur, 0U, len);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(out0Pos, h0U, len);
        DataCopy(out1Pos, h1U, len);
        DataCopy(out0Neg, frN, len);
        DataCopy(out1Neg, fiN, len);
        SetFlag<HardEvent::MTE3_MTE2>(0);
      } else {
        const uint32_t u = (tSub == NUM_FULL + HAS_REM) ? 0U : (L / 2U);
        GlobalTensor<half> out0U = outGm[static_cast<uint64_t>(pl0) * PLANE + u * L];
        GlobalTensor<half> out1U = PlaneSlice(outGm, wsGm, pl1, B, u * L);
        DataCopy(frU, out0U, L);
        DataCopy(fiU, out1U, L);
        DataCopy(h0U, hGm[static_cast<uint64_t>(pl0) * PLANE + u * L], L);
        DataCopy(h1U, hGm[static_cast<uint64_t>(hPl1) * PLANE + u * L], L);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        Gather(frNU, frUU, idxNegU16, 0U, L);
        Gather(fiNU, fiUU, idxNegU16, 0U, L);
        Gather(h0NU, h0UU, idxNegU16, 0U, L);
        Gather(h1NU, h1UU, idxNegU16, 0U, L);
        PipeBarrier<PIPE_V>();
        BuildADVecHalf(aVec, dVec, h0U, h0N, h1U, h1N, fp32Extra, L, norm);

        Mul(t1, frU, aVec, L);
        Mul(t2, frN, dVec, L);
        PipeBarrier<PIPE_V>();
        Add(frU, t1, t2, L);
        Mul(t1, fiU, aVec, L);
        Mul(t2, fiN, dVec, L);
        PipeBarrier<PIPE_V>();
        Sub(fiU, t1, t2, L);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(out0U, frU, L);
        DataCopy(out1U, fiU, L);
        SetFlag<HardEvent::MTE3_MTE2>(0);
      }
    }
    if (iter >= 1U) {
      WaitFlag<HardEvent::MTE3_MTE2>(0);
    }
    PipeBarrier<PIPE_ALL>();
  }

  __aicore__ __attribute__((noinline)) void RunVec(GM_ADDR hAddr, GM_ADDR outAddr, GM_ADDR wsAddr, GM_ADDR tilingAddr,
                           uint32_t group, uint32_t sub, uint32_t B, uint32_t numPairs,
                           uint32_t Bh, uint32_t norm, uint32_t blocks) {
    GlobalTensor<half> hGm, outGm, wsGm, tblGm;
    hGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(hAddr), static_cast<uint64_t>(Bh) * PLANE);
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(outAddr), static_cast<uint64_t>(B) * PLANE);
    wsGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(wsAddr), PLANE);
    constexpr uint32_t IDX_BASE = (L == 2048U) ? 4416U : (T_BASE + 2U * L);
    constexpr uint32_t IDX_U16  = BH_ONE ? 1024U : (2U * L);
    tblGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(tilingAddr) + 16, IDX_BASE + IDX_U16);

    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 184 * 1024);
    LocalTensor<float> ub = ubBuf.Get<float>();

    LocalTensor<half> tTileReH   = ub[0].ReinterpretCast<half>();
    LocalTensor<half> tTileImH   = ub[4096].ReinterpretCast<half>();
    LocalTensor<uint32_t> idxTbl = ub[8192].ReinterpretCast<uint32_t>();

    LocalTensor<half> workBase   = ub[10240].ReinterpretCast<half>();
    LocalTensor<float> fp32Extra = ub[43008];
    LocalTensor<half> stReH      = workBase[0];
    LocalTensor<half> stImH      = workBase[8192];
    LocalTensor<half> trRe0      = workBase[16384];
    LocalTensor<half> trRe1      = workBase[24576];
    LocalTensor<half> trIm0      = workBase[32768];
    LocalTensor<half> trIm1      = workBase[40960];
    LocalTensor<half> w0H        = workBase[49152];
    LocalTensor<half> w1H        = workBase[53248];
    LocalTensor<half> w2H        = workBase[57344];
    LocalTensor<half> w3H        = workBase[61440];

    LocalTensor<half> tp128A     = workBase[0];
    LocalTensor<half> tp128B     = workBase[16384];
    LocalTensor<half> tp128AT    = workBase[32768];
    LocalTensor<half> tp128BT    = workBase[49152];

    const uint32_t aivId = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t totalAivs = blocks * 2U;
    const uint32_t numPlanes = numPairs * 2U;

    if constexpr (L == 2048U) {
      DataCopy(trRe0, tblGm[4096U], 320U);
      SetFlag<HardEvent::MTE2_V>(0);
      WaitFlag<HardEvent::MTE2_V>(0);
      LocalTensor<uint16_t> auxU16 = trRe0.ReinterpretCast<uint16_t>();
      LocalTensor<int32_t> row1    = trRe0[192].ReinterpretCast<int32_t>();
      LocalTensor<int32_t> cur32   = trRe1.ReinterpretCast<int32_t>();
      LocalTensor<int32_t> mask32  = trIm0.ReinterpretCast<int32_t>();
      LocalTensor<uint16_t> curU16  = cur32.ReinterpretCast<uint16_t>();
      LocalTensor<uint16_t> maskU16 = mask32.ReinterpretCast<uint16_t>();
      LocalTensor<uint32_t> curU32  = cur32.ReinterpretCast<uint32_t>();
      LocalTensor<uint16_t> wReU16  = w0H.ReinterpretCast<uint16_t>();
      LocalTensor<uint16_t> wImU16  = w1H.ReinterpretCast<uint16_t>();
      if (aivId < 16U) {
        Duplicate(mask32, static_cast<int32_t>(126), 256);
        const uint32_t rBase = aivId * 4U;
        for (uint32_t d = 0U; d < 4U; ++d) {
          Muls(cur32[d * 64U], row1, static_cast<int32_t>(rBase + d), 64);
        }
        PipeBarrier<PIPE_V>();
        And(curU16, curU16, maskU16, 512);
        PipeBarrier<PIPE_V>();
        Gather(wReU16, auxU16[0], curU32, 0U, 256);
        Gather(wImU16, auxU16[64], curU32, 0U, 256);
        PipeBarrier<PIPE_V>();
        Muls(w2H, w1H, static_cast<half>(-1.0f), 256);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        const uint64_t off = static_cast<uint64_t>(aivId) * 256ULL;
        DataCopy(outGm[0U * 4096U + off], w0H, 256);
        DataCopy(outGm[1U * 4096U + off], w1H, 256);
        DataCopy(outGm[2U * 4096U + off], w2H, 256);
        SetFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(0);
      } else if (aivId < 24U) {
        const uint32_t subId = aivId - 16U;
        Duplicate(mask32, static_cast<int32_t>(62), 128);
        const uint32_t rBase = subId * 4U;
        for (uint32_t d = 0U; d < 4U; ++d) {
          Muls(cur32[d * 32U], row1, static_cast<int32_t>(rBase + d), 32);
        }
        PipeBarrier<PIPE_V>();
        And(curU16, curU16, maskU16, 256);
        PipeBarrier<PIPE_V>();
        Gather(wReU16, auxU16[128], curU32, 0U, 128);
        Gather(wImU16, auxU16[160], curU32, 0U, 128);
        PipeBarrier<PIPE_V>();
        Muls(w2H, w1H, static_cast<half>(-1.0f), 128);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        const uint64_t off = 12288ULL + static_cast<uint64_t>(subId) * 128ULL;
        DataCopy(outGm[0U * 1024U + off], w0H, 128);
        DataCopy(outGm[1U * 1024U + off], w1H, 128);
        DataCopy(outGm[2U * 1024U + off], w2H, 128);
        SetFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(0);
      }
      SyncAll<false>();
    }

    if ((B & 1U) != 0U) {
      Duplicate(stReH, static_cast<half>(0.0f), 8192);
      SetFlag<HardEvent::V_MTE3>(0);
      WaitFlag<HardEvent::V_MTE3>(0);
      for (uint64_t off = static_cast<uint64_t>(aivId) * 8192ULL; off < PLANE; off += static_cast<uint64_t>(totalAivs) * 8192ULL) {
        DataCopy(wsGm[off], stReH, 8192);
      }
      PipeBarrier<PIPE_ALL>();
      SyncAll<false>();
    }

    DataCopy(stReH, tblGm[T_BASE], L);
    DataCopy(stImH, tblGm[T_BASE + L], L);
    DataCopy(idxTbl.ReinterpretCast<half>(), tblGm[IDX_BASE], IDX_U16);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    const CopyRepeatParams cpRep{1, 1, static_cast<uint16_t>(L2 / 16U), 0};
    for (uint32_t k2 = 0U; k2 < L1; ++k2) {
      const uint32_t dstOff = k2 * (R_HALF * L2);
      Copy(tTileReH[dstOff], stReH[k2 * L2], L2, static_cast<uint8_t>(R_HALF), cpRep);
      Copy(tTileImH[dstOff], stImH[k2 * L2], L2, static_cast<uint8_t>(R_HALF), cpRep);
    }
    SetFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(0);
    PipeBarrier<PIPE_V>();

    #pragma clang loop unroll(disable)
    for (uint32_t pass = 0U; pass < 4U; ++pass) {
      const bool applyScale = (norm == 0U && pass >= 2U);
      const half postScale = (pass == 2U) ? static_cast<half>(static_cast<float>(static_cast<int32_t>(L1)))
                        : static_cast<half>(static_cast<float>(static_cast<int32_t>(L2)));
      VecRowPass((pass >= 2U), applyScale, postScale, outGm, wsGm, B, group, sub, numPairs, blocks,
             tTileReH, tTileImH, stReH, stImH, trRe0, trRe1, trIm0, trIm1, w0H, w1H, w2H, w3H);
      if (pass == 3U) {
        break;
      }
      SyncAll<false>();

      if constexpr (BH_ONE) {
        if (pass != 1U) {
          if (numPlanes >= 4U) {
            VecTranspose128AllPlanes(outGm, wsGm, B, aivId, totalAivs, numPlanes, tp128A, tp128B, tp128AT, tp128BT);
          } else {
            VecTranspose64AllPlanes(outGm, wsGm, B, aivId, totalAivs, numPlanes, stReH[0], stImH[0], trRe0[0], trIm0[0]);
          }
        } else {
          VecMulHEvenTransposed64(hGm, outGm, wsGm, B, norm, aivId, totalAivs, numPairs, idxTbl,
                      stReH[0], trRe0[0], stReH[4096], stImH[0],
                      trRe1[0], trRe1[4096], trIm0[0], trIm0[4096],
                      w0H.ReinterpretCast<float>());
        }
        SyncAll<false>();
      } else {
        const uint32_t nTrans = (pass == 1U) ? 2U : 1U;
        #pragma clang loop unroll(disable)
        for (uint32_t tIdx = 0U; tIdx < nTrans; ++tIdx) {
          VecTranspose64AllPlanes(outGm, wsGm, B, aivId, totalAivs, numPlanes, stReH[0], stImH[0], trRe0[0], trIm0[0]);
          if (pass == 1U && tIdx == 0U) {
            SyncAll<true>();
            VecUnscrambleBhBHalf(hGm, outGm, wsGm, B, norm, aivId, totalAivs, numPairs, idxTbl, workBase, fp32Extra);
            SyncAll<true>();
          } else {
            SyncAll<false>();
          }
        }
      }
    }
  }
};

// =========================================================================
// KernelCubeVecRadix<R, S1, S2, BH_ONE> (v18 Unified 3-Sweep Zero-Transpose 2D Vector-Radix):
//   Covers N = R * S1, M = R * S2 for R in {16, 32}, S1 in {16, 32}, S2 in {16, 32}
//   (square & rectangular: 256x256, 256x512, 512x256, 512x512, 512x1024, 1024x512, 1024x1024).
// =========================================================================
template <uint32_t R, uint32_t S1, uint32_t S2, bool BH_ONE>
class KernelCubeVecRadix {
public:
  static constexpr uint32_t N          = R * S1;
  static constexpr uint32_t M          = R * S2;
  static constexpr uint64_t PLANE      = static_cast<uint64_t>(N) * static_cast<uint64_t>(M);
  static constexpr uint32_t I_STRIDE   = R * S1 * S2;           // S1 * M == S2 * N (4096..32768 halfs)
  static constexpr uint32_t WS1_ELEMS  = S1 * S1;               // 256 or 1024
  static constexpr uint32_t WS2_ELEMS  = S2 * S2;               // 256 or 1024
  static constexpr uint32_t WR_ELEMS   = R * R;                 // 256 or 1024
  static constexpr uint32_t W2A_STRIDE = 3U * WS1_ELEMS;        // 768 or 3072

  static constexpr bool HAS_W16 = (R == 16U || S1 == 16U || S2 == 16U);
  static constexpr bool HAS_W32 = (R == 32U || S1 == 32U || S2 == 32U);
  static constexpr uint32_t W16_BASE = 0U;
  static constexpr uint32_t W32_BASE = HAS_W16 ? 768U : 0U;
  static constexpr uint32_t WR_BASE  = (R == 16U) ? W16_BASE : W32_BASE;
  static constexpr uint32_t WS1_BASE = (S1 == 16U) ? W16_BASE : W32_BASE;
  static constexpr uint32_t WS2_BASE = (S2 == 16U) ? W16_BASE : W32_BASE;

  static constexpr uint32_t TM_BASE     = W32_BASE + (HAS_W32 ? 3072U : 0U);
  static constexpr uint32_t TN_BASE     = (N == M) ? TM_BASE : (TM_BASE + 2U * M);
  static constexpr uint32_t VR_IDX_BASE = TN_BASE + 2U * N;

  static constexpr bool TWO_AXIS         = (BH_ONE && S1 == 32U && S2 == 32U);
  static constexpr bool PACKED_OUTER = BH_ONE && S1 == 32U && S2 == 32U;
  static constexpr bool OVERLAP_C4_AD    = (!BH_ONE && R == 16U);
  static constexpr uint32_t MAX_ED_SLOTS = 5U;

  static constexpr bool SPLIT_SW2_P      = (I_STRIDE == 32768U); // 1024x1024 splits p into two 16-q halves
  static constexpr uint32_t Q_FULL       = SPLIT_SW2_P ? 16U : R;
  static constexpr uint32_t Q_TAIL       = Q_FULL / 2U;
  static constexpr bool ALLOW_HALF_TAIL  = BH_ONE && (S1 == 32U && S2 == 32U);
  static constexpr uint32_t NEG_TBL_I32  = 2U * Q_FULL * S1;
  static constexpr uint32_t MIR_TBL_I32  = BH_ONE ? 0U : (4U * R * S1);
  static constexpr uint32_t VR_IDX_I32   = NEG_TBL_I32 + MIR_TBL_I32;
  static constexpr uint32_t VR_IDX_U16   = 2U * VR_IDX_I32;

  static constexpr uint32_t L_SUB        = S2 / 2U;             // 8 or 16
  static constexpr uint32_t HALF_M       = M / 2U;              // 128, 256, or 512
  static constexpr uint32_t BLK_HALF_M   = HALF_M / 16U;        // 8, 16, or 32
  static constexpr uint32_t BLK_NEG      = BLK_HALF_M + 1U;     // 9, 17, or 33
  static constexpr uint32_t NEG_W        = HALF_M + 16U;        // 144, 272, or 528
  static constexpr uint32_t HBUF_ELEMS   = S1 * NEG_W;          // <= 16,896 halfs

  __aicore__ inline void Run(GM_ADDR field, GM_ADDR h, GM_ADDR out, GM_ADDR workspace, GM_ADDR tilingAddr,
                 const FusedPropStepTilingHeader &t) {
    const uint32_t origB = t.B;
    const uint32_t origBh = t.Bh;
    const uint32_t norm = t.norm;
    const uint32_t blocks = t.usedCores;
    if constexpr (R == 16U && S1 == 32U && S2 == 32U && !BH_ONE) {
      if (blocks == 9U && norm && origB == 2U && origBh == origB) {
        if ASCEND_IS_AIC {
          RealCube(field, out, tilingAddr, GetBlockIdx());
        }
        if ASCEND_IS_AIV {
          RealVec(h, out, tilingAddr, GetBlockIdx() / GetTaskRation(), GetSubBlockIdx(), norm);
        }
        return;
      }
    }
    const bool hasOddTail = ((origB & 1U) != 0U && origB >= 3U);
    const uint32_t totalPasses = hasOddTail ? 2U : 1U;
    for (uint32_t pass = 0U; pass < totalPasses; ++pass) {
      const bool isTail = (hasOddTail && pass == 0U);
      const uint64_t tailBytes = static_cast<uint64_t>(origB - 1U) * static_cast<uint64_t>(PLANE) * sizeof(half);
      GM_ADDR curField = isTail ? (field + tailBytes) : field;
      GM_ADDR curH     = (isTail && origBh > 1U) ? (h + tailBytes) : h;
      GM_ADDR curOut   = isTail ? (out + tailBytes) : out;
      GM_ADDR curWs    = isTail ? out : workspace;
      const uint32_t curB     = isTail ? 1U : (hasOddTail ? (origB - 1U) : origB);
      const uint32_t curBh    = isTail ? 1U : ((origBh == 1U) ? 1U : curB);
      const uint32_t numPairs = (curB + 1U) >> 1U;
      if ASCEND_IS_AIC {
        const uint32_t group = static_cast<uint32_t>(GetBlockIdx());
        RunCubeHot(curField, curOut, curWs, tilingAddr, group, curB, numPairs, norm, blocks);
      }
      if ASCEND_IS_AIV {
        const uint32_t group = static_cast<uint32_t>(GetBlockIdx()) / static_cast<uint32_t>(GetTaskRation());
        const uint32_t sub = static_cast<uint32_t>(GetSubBlockIdx());
        RunVecHot(curH, curOut, curWs, tilingAddr, group, sub, curB, numPairs, curBh, norm, blocks);
      }
      if (isTail) {
        SyncAll<false>();
      }
    }
  }

private:
  __aicore__ inline void GetSchedule(uint32_t tilesPerPair, bool allowHalf,
                     uint32_t group, uint32_t numPairs, uint32_t blocks,
                     uint32_t &K, uint32_t &fullWaves, bool &hasHalfTail) {
    const uint32_t totalFull = tilesPerPair * numPairs;
    if (totalFull == 0U || group >= blocks) {
      K = 0U; fullWaves = 0U; hasHalfTail = false;
      return;
    }
    fullWaves = totalFull / blocks;
    const uint32_t rem = totalFull % blocks;
    if (allowHalf && rem > 0U && rem <= (blocks >> 1U)) {
      hasHalfTail = (group < 2U * rem);
      K = fullWaves + (hasHalfTail ? 1U : 0U);
      return;
    }
    hasHalfTail = false;
    K = fullWaves + ((group < rem) ? 1U : 0U);
  }

  __aicore__ inline void ResolveOuter16Tile(uint32_t t, uint32_t group, uint32_t fullWaves, bool hasHalfTail,
                        uint32_t numPairs, uint32_t blocks,
                        uint32_t &pairOut, uint32_t &aStartOut, uint32_t &widthOut) {
    if (t < fullWaves) {
      const uint32_t origIdx = group * fullWaves + t;
      aStartOut = 2U * (origIdx / numPairs);
      pairOut   = origIdx % numPairs;
      widthOut  = 2U * M;
    } else if (hasHalfTail) {
      const uint32_t origIdx = blocks * fullWaves + (group >> 1U);
      aStartOut = 2U * (origIdx / numPairs) + (group & 1U);
      pairOut   = origIdx % numPairs;
      widthOut  = M;
    } else {
      const uint32_t origIdx = blocks * fullWaves + group;
      aStartOut = 2U * (origIdx / numPairs);
      pairOut   = origIdx % numPairs;
      widthOut  = 2U * M;
    }
  }

  __aicore__ inline void ResolveSweep2Tile(uint32_t t, uint32_t group, uint32_t fullWaves, bool hasHalfTail,
                       uint32_t numPairs, uint32_t blocks,
                       uint32_t &pairOut, uint32_t &pOut, uint32_t &qStartOut, bool &isHalfOut) {
    if constexpr (PACKED_OUTER) {
      const bool paired = !SPLIT_SW2_P && (numPairs & 1U) == 0U;
      if (SPLIT_SW2_P || paired) {
        // Each core owns adjacent half tiles. Both owners of a split
        // tile run their half last. Mirror frequencies share H panels.
        const uint32_t pairGroups = paired ? numPairs / 2U : numPairs;
        const uint32_t rem = 2U * R * pairGroups - blocks * fullWaves;
        const uint32_t extra = rem <= blocks / 2U ? 2U * rem : 0U;
        const uint32_t start = 2U * group * fullWaves + (group < extra ? group : extra);
        isHalfOut = hasHalfTail && t == fullWaves;
        const uint32_t halfIndex = (start & 1U) && isHalfOut ? start : start + (start & 1U) + 2U * t;
        const uint32_t index = extra ? halfIndex / 2U : group * fullWaves + (group < rem ? group : rem) + t;
        const uint32_t pq = index / pairGroups, ordinal = pq / 2U;
        pOut = (ordinal & 1U) ? (ordinal + 1U) / 2U : (R - ordinal / 2U) % R;
        const uint32_t member = isHalfOut ? halfIndex & 1U : 0U;
        pairOut = paired ? 2U * (index % pairGroups) + member : index % pairGroups;
        qStartOut = paired ? (pq & 1U) * 8U : (pq & 1U) * Q_FULL + member * Q_TAIL;
        return;
      }
    }
    if constexpr (SPLIT_SW2_P) {
      if (t < fullWaves) {
        const uint32_t origIdx = group * fullWaves + t;
        const uint32_t pq = origIdx / numPairs;
        pairOut   = origIdx % numPairs;
        pOut      = pq >> 1U;
        qStartOut = (pq & 1U) * 16U;
        isHalfOut = false;
      } else if (hasHalfTail) {
        const uint32_t origIdx = blocks * fullWaves + (group >> 1U);
        const uint32_t pq = origIdx / numPairs;
        pairOut   = origIdx % numPairs;
        pOut      = pq >> 1U;
        qStartOut = (pq & 1U) * 16U + (group & 1U) * 8U;
        isHalfOut = true;
      } else {
        const uint32_t origIdx = blocks * fullWaves + group;
        const uint32_t pq = origIdx / numPairs;
        pairOut   = origIdx % numPairs;
        pOut      = pq >> 1U;
        qStartOut = (pq & 1U) * 16U;
        isHalfOut = false;
      }
    } else {
      if (t < fullWaves) {
        const uint32_t origIdx = group * fullWaves + t;
        pOut      = origIdx / numPairs;
        pairOut   = origIdx % numPairs;
        qStartOut = 0U;
        isHalfOut = false;
      } else if (hasHalfTail) {
        const uint32_t origIdx = blocks * fullWaves + (group >> 1U);
        pOut      = origIdx / numPairs;
        pairOut   = origIdx % numPairs;
        qStartOut = (group & 1U) * Q_TAIL;
        isHalfOut = true;
      } else {
        const uint32_t origIdx = blocks * fullWaves + group;
        pOut      = origIdx / numPairs;
        pairOut   = origIdx % numPairs;
        qStartOut = 0U;
        isHalfOut = false;
      }
    }
  }

  template <uint32_t M_DIM>
  __aicore__ inline void LoadWL0A(const LocalTensor<half> &dstL0A, const LocalTensor<half> &srcL1) {
    LoadData2DParams q{};
    q.repeatTimes = M_DIM / 16U;
    q.srcStride = M_DIM / 16U;
    if constexpr (M_DIM == 16U) {
      LoadData(dstL0A[0], srcL1[0], q);
    } else {
      LoadData(dstL0A[0],   srcL1[0],   q);
      LoadData(dstL0A[512], srcL1[256], q);
    }
  }

  template <uint32_t M_DIM>
  __aicore__ inline void LoadWL0ATrans(const LocalTensor<half> &dstL0A, const LocalTensor<half> &srcL1) {
    LoadData2DParams q{};
    q.repeatTimes = (M_DIM / 16U) * (M_DIM / 16U);
    q.srcStride = 1;
    q.ifTranspose = true;
    LoadData(dstL0A[0], srcL1[0], q);
  }

  template <uint32_t K_DIM>
  __aicore__ inline void LoadBL0B(const LocalTensor<half> &dstL0B, const LocalTensor<half> &srcL1, uint32_t width) {
    LoadData2DParams q{};
    q.repeatTimes = static_cast<uint8_t>(width / 16U);
    q.srcStride = K_DIM / 16U;
    q.ifTranspose = true;
    if constexpr (K_DIM == 16U) {
      LoadData(dstL0B[0], srcL1[0], q);
    } else {
      LoadData(dstL0B[0],           srcL1[0],   q);
      LoadData(dstL0B[width * 16U], srcL1[256], q);
    }
  }

  template <uint32_t M_PREV, uint32_t M_NEXT>
  __aicore__ inline void PermuteMidL1ToL0B(const LocalTensor<half> &dstL0B, const LocalTensor<half> &midL1, uint32_t qCols) {
    constexpr uint32_t B_PREV = M_PREV / 16U;
    constexpr uint32_t B_NEXT = M_NEXT / 16U;
    LoadData2DParams q{};
    q.repeatTimes = static_cast<uint8_t>(qCols);
    q.srcStride = B_NEXT * B_PREV;
    q.dstGap = B_PREV - 1U;
    q.ifTranspose = false;
    for (uint32_t nb = 0U; nb < B_NEXT; ++nb) {
      for (uint32_t pb = 0U; pb < B_PREV; ++pb) {
        LoadData(dstL0B[(nb * qCols * B_PREV + pb) * 256U],
             midL1[(nb * B_PREV + pb) * 256U], q);
      }
    }
  }

  template <uint32_t M_DIM, uint32_t WIDTH>
  __aicore__ inline void ComplexMmadRaw(
    const LocalTensor<float> &cRe, const LocalTensor<float> &cIm,
    const LocalTensor<half> &wRe, const LocalTensor<half> &wPosIm, const LocalTensor<half> &wNegIm,
    const LocalTensor<half> &bRe, const LocalTensor<half> &bIm) {
    MmadParams m{};
    m.m = M_DIM;
    m.n = WIDTH;
    m.k = M_DIM;
    m.cmatrixInitVal = true;
    Mmad(cRe, wRe,    bRe, m);
    Mmad(cIm, wPosIm, bRe, m);
    m.cmatrixInitVal = false;
    Mmad(cRe, wNegIm, bIm, m);
    Mmad(cIm, wRe,    bIm, m);
  }

  template <uint32_t M_DIM>
  __aicore__ inline void ComplexMmad(
    const LocalTensor<float> &cRe, const LocalTensor<float> &cIm,
    const LocalTensor<half> &wRe, const LocalTensor<half> &wPosIm, const LocalTensor<half> &wNegIm,
    const LocalTensor<half> &bRe, const LocalTensor<half> &bIm, uint32_t width) {
    MmadParams m{};
    m.m = M_DIM;
    m.n = static_cast<uint16_t>(width);
    m.k = M_DIM;
    m.cmatrixInitVal = true;
    Mmad(cRe, wRe,    bRe, m);
    Mmad(cIm, wPosIm, bRe, m);
    m.cmatrixInitVal = false;
    Mmad(cRe, wNegIm, bIm, m);
    SetFlag<HardEvent::M_FIX>(0);
    Mmad(cIm, wRe,    bIm, m);
    SetFlag<HardEvent::M_FIX>(1);
  }

  __aicore__ inline void IssueOuter16Nd2Nz(
    uint32_t width, const Nd2NzParams &ndOuter,
    const LocalTensor<half> &dstRe, const LocalTensor<half> &dstIm,
    const GlobalTensor<half> &srcRe, uint64_t reOff,
    const GlobalTensor<half> &srcIm, uint64_t imOff) {
    DataCopy(dstRe[0], srcRe[reOff], ndOuter);
    DataCopy(dstIm[0], srcIm[imOff], ndOuter);
    if (width == 2U * M) {
      DataCopy(dstRe[16U * M], srcRe[reOff + M], ndOuter);
      DataCopy(dstIm[16U * M], srcIm[imOff + M], ndOuter);
    }
  }

  __aicore__ inline void RunOuter16StageMmadFix(
    uint32_t width,
    const LocalTensor<half> &srcRe, const LocalTensor<half> &srcIm,
    const GlobalTensor<half> &outGm, uint64_t reOff,
    const GlobalTensor<half> &outImB, uint64_t imOff,
    const LocalTensor<half> &l0bRe, const LocalTensor<half> &l0bIm,
    const LocalTensor<float> &cRe, const LocalTensor<float> &cIm,
    const LocalTensor<half> &wRRe, const LocalTensor<half> &wRPosIm, const LocalTensor<half> &wRNegIm) {
    FixpipeParamsV220 fpOuter{};
    fpOuter.mSize = 16;
    fpOuter.nSize = static_cast<uint16_t>(width);
    fpOuter.srcStride = 16U;
    fpOuter.dstStride = I_STRIDE;
    fpOuter.quantPre = QuantMode_t::F322F16;
    fpOuter.ndNum = 1;

    LoadBL0B<16U>(l0bRe, srcRe, width);
    LoadBL0B<16U>(l0bIm, srcIm, width);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    ComplexMmad<16U>(cRe, cIm, wRRe, wRPosIm, wRNegIm, l0bRe, l0bIm, width);
    WaitFlag<HardEvent::M_FIX>(0);
    Fixpipe<half, float, CFG_ROW_MAJOR>(outGm[reOff], cRe, fpOuter);
    WaitFlag<HardEvent::M_FIX>(1);
    Fixpipe<half, float, CFG_ROW_MAJOR>(outImB[imOff], cIm, fpOuter);
  }

  static constexpr uint32_t OUTER_COLS = 8192U / R;
  static constexpr uint32_t OUTER_PARTS = R == 32U ? 4U : 2U;
  static constexpr uint32_t OUTER_ROWS = R == 32U ? 1U : 2U;

  struct OuterTile {
    uint32_t re, im;
    bool external;
  };

  template <bool PAIRED>
  __aicore__ inline OuterTile OuterAddress(uint32_t ti, uint32_t batches) {
    constexpr uint32_t perPair = S1 / OUTER_ROWS;
    const uint32_t pair = ti / perPair, row = ti % perPair * OUTER_ROWS * M;
    const uint32_t re = pair * 2U * PLANE + row;
    const bool ext = !PAIRED && pair * 2U + 1U >= batches;
    return {re, ext ? row : re + static_cast<uint32_t>(PLANE), ext};
  }

  template <bool SPLIT_TILE, bool PAIRED>
  __aicore__ inline void ReadOuterTile(const OuterTile &tile, uint32_t sub, uint32_t lane,
    const GlobalTensor<half> &src, const GlobalTensor<half> &ws, const LocalTensor<half> &stage) {
    constexpr uint32_t width = SPLIT_TILE ? OUTER_COLS : OUTER_ROWS * M / 2U;
    constexpr uint32_t parts = SPLIT_TILE ? 1U : 2U;
    const bool external = !PAIRED && tile.external;
    Nd2NzParams nd{};
    nd.ndNum = R == 16U ? (external ? R : 2U * R) : width / S2; nd.nValue = R; nd.dValue = S2;
    nd.srcNdMatrixStride = I_STRIDE; nd.srcDValue = S2;
    nd.dstNzC0Stride = R; nd.dstNzNStride = 1; nd.dstNzMatrixStride = M;
    WaitFlag<HardEvent::MTE1_MTE2>(lane);
    if constexpr (!SPLIT_TILE && PAIRED && R == 16U) {
      nd.ndNum = 2U * R;
      nd.nValue = 32U; nd.dstNzC0Stride = 32U; nd.dstNzMatrixStride = 1024U;
      DataCopy(stage[lane * OUTER_PARTS * 16384U], src[tile.re], nd);
      SetFlag<HardEvent::MTE2_MTE1>(lane * OUTER_PARTS);
      return;
    }
    for (uint32_t q = 0; q < parts; ++q) {
      const uint32_t col = SPLIT_TILE ? sub * OUTER_COLS : q * width;
      const uint32_t off = R == 32U ? (col / S2) * I_STRIDE : col;
      const uint32_t base = lane * OUTER_PARTS * 16384U + q * 2U * R * width;
      DataCopy(stage[base], src[tile.re + off], nd);
      if (R == 32U || external)
        DataCopy(stage[base + R * width], (external ? ws : src)[tile.im + off], nd);
      SetFlag<HardEvent::MTE2_MTE1>(lane * OUTER_PARTS + q);
    }
    if constexpr (!SPLIT_TILE && R == 32U) SetFlag<HardEvent::MTE2_FIX>(lane);
  }

  template <bool SPLIT_TILE, bool PAIRED>
  __aicore__ inline void ComputeOuterTile(const OuterTile &tile, uint32_t sub, uint32_t lane,
    const GlobalTensor<half> &out, const GlobalTensor<half> &ws, const LocalTensor<half> &stage,
    const LocalTensor<half> &b, const LocalTensor<float> &c, const LocalTensor<half> &weight) {
    constexpr uint32_t width = SPLIT_TILE ? OUTER_COLS : OUTER_ROWS * M / 2U;
    const bool external = !PAIRED && tile.external;
    MmadParams mm{};
    mm.m = 2U * R; mm.n = width; mm.k = 2U * R; mm.cmatrixInitVal = true;
    mm.unitFlag = 3;
    const uint16_t fpM = static_cast<uint16_t>(external ? R : 2U * R);
    if constexpr (!SPLIT_TILE && PAIRED && R == 16U) {
      // Concatenate the two 512-column panels along N in each K block.
      LoadData2DParams ld{};
      ld.repeatTimes = R * width / 256U; ld.srcStride = 2; ld.ifTranspose = true;
      WaitFlag<HardEvent::M_MTE1>(4);
      WaitFlag<HardEvent::MTE2_MTE1>(lane * OUTER_PARTS);
      auto src = stage[lane * OUTER_PARTS * 16384U];
      for (uint32_t box = 0; box < 4U; ++box) {
        LoadData(b[box * 8192U], src[(box / 2U) * 16384U + (box % 2U) * 256U], ld);
      }
      SetFlag<HardEvent::MTE1_M>(0);
      WaitFlag<HardEvent::MTE1_M>(0);
      mm.n = 2U * width;
      Mmad(c, weight, b, mm);
      SetFlag<HardEvent::M_MTE1>(4);
      FixpipeGmRmRaw(out[tile.re], c, fpM, static_cast<uint16_t>(2U * width), I_STRIDE, 2U * R, 3);
      SetFlag<HardEvent::MTE1_MTE2>(lane);
      return;
    }
    for (uint32_t q = 0; q < (SPLIT_TILE ? 1U : 2U); ++q) {
      const uint32_t bank = R == 16U ? q & 1U : 0U, event = 4U + bank;
      const uint32_t base = lane * OUTER_PARTS * 16384U + q * 2U * R * width;
      auto bb = b[bank * 16384U];
      auto cc = c[bank * 16384U];
      WaitFlag<HardEvent::M_MTE1>(event);
      WaitFlag<HardEvent::MTE2_MTE1>(lane * OUTER_PARTS + q);
      if constexpr (R == 16U) {
        LoadData2DParams ld{};
        ld.repeatTimes = 2U * R * width / 256U; ld.srcStride = 1; ld.ifTranspose = true;
        LoadData(bb, stage[base], ld);
      } else {
        LoadBL0B<R>(bb, stage[base], width);
        LoadBL0B<R>(bb[R * width], stage[base + R * width], width);
      }
      SetFlag<HardEvent::MTE1_M>(bank);
      WaitFlag<HardEvent::MTE1_M>(bank);
      Mmad(cc, weight, bb, mm);
      SetFlag<HardEvent::M_MTE1>(event);
      if constexpr (!SPLIT_TILE && R == 32U) {
        if (!q) WaitFlag<HardEvent::MTE2_FIX>(lane);
      }
      const uint32_t col = SPLIT_TILE ? sub * OUTER_COLS : q * width;
      FixpipeGmRmRaw(out[tile.re + col], cc, fpM, static_cast<uint16_t>(width), I_STRIDE, 2U * R, 3);
      if (external) FixpipeGmRmRaw(ws[tile.im + col], cc[R * 16U], fpM, static_cast<uint16_t>(width), I_STRIDE, 2U * R, 3);
    }
    SetFlag<HardEvent::MTE1_MTE2>(lane);
  }

  __aicore__ inline void CopyCenterChunk(const LocalTensor<half> &center, const GlobalTensor<half> &table,
                       uint32_t offset) {
    constexpr uint32_t size = R * 1024U;
    // The first radix-32 matrix in the center table is the resident outer basis.
    const uint32_t prefix = R == 32U && offset == 0U ? 4U * WR_ELEMS : 0U;
    DataCopy(center[offset + prefix], table[offset + prefix], size - prefix);
  }

  template <bool PAIRED>
  __aicore__ inline void PackedOuterSweep(bool inverse, const GlobalTensor<half> &input,
    const GlobalTensor<half> &out, const GlobalTensor<half> &ws, uint32_t group,
    uint32_t batches, uint32_t pairs, uint32_t blocks, const LocalTensor<half> &stage,
    const LocalTensor<half> &b, const LocalTensor<float> &c, const LocalTensor<half> &weight,
    const LocalTensor<half> &center, const GlobalTensor<half> &table) {
    const uint32_t tasks = pairs * (S1 / OUTER_ROWS), rem = tasks % blocks;
    const bool split = rem && rem <= blocks / OUTER_PARTS;
    const uint32_t limit = split ? tasks - rem : tasks;
    const bool active = split && group < OUTER_PARTS * rem;
    const OuterTile tail = OuterAddress<PAIRED>(limit + group / OUTER_PARTS, batches);
    const uint32_t sub = group % OUTER_PARTS;
    SetFlag<HardEvent::MTE1_MTE2>(0); SetFlag<HardEvent::MTE1_MTE2>(1);
    SetFlag<HardEvent::M_MTE1>(4); SetFlag<HardEvent::M_MTE1>(5);
    set_nd_para(1ULL);
    constexpr uint32_t chunk = R * 1024U;
    uint32_t chunks = 0U;
    for (uint32_t pass = 0; pass < 2U; ++pass) {
      const auto &src = pass ? out : input;
      if (pass && split && R == 32U) CrossCoreWaitFlag<0>(6U);
      if (active) {
        if (pass && R == 16U) WaitFlag<HardEvent::FIX_MTE2>(6);
        ReadOuterTile<true, PAIRED>(tail, sub, 1, src, ws, stage);
      }
      // Quarter stores intersect peer row reads on every in-place pass.
      const bool fence = R == 32U && split && (pass || inverse || !PAIRED);
      if (fence) CrossCoreSetFlag<0, PIPE_MTE2>(5U);
      const bool firstFull = group < limit;
      if (firstFull) {
        const auto first = OuterAddress<PAIRED>(group, batches);
        if (pass) WaitFlag<HardEvent::FIX_MTE2>(4);
        ReadOuterTile<false, PAIRED>(first, 0, 0, src, ws, stage);
        if (!inverse && chunks < 4U) {
          const uint32_t off = ((group + chunks++) & 3U) * chunk;
          CopyCenterChunk(center, table, off);
        }
        ComputeOuterTile<false, PAIRED>(first, 0, 0, out, ws, stage, b, c, weight);
        if (!pass) SetFlag<HardEvent::FIX_MTE2>(4);
      }
      uint32_t ti = group + blocks, lane = 0;
      OuterTile cur = OuterAddress<PAIRED>(ti, batches);
      if (ti < limit) {
        if (pass) WaitFlag<HardEvent::FIX_MTE2>(3);
        ReadOuterTile<false, PAIRED>(cur, 0, lane, src, ws, stage);
      }
      if (fence) CrossCoreWaitFlag<0>(5U);
      if (active) {
        ComputeOuterTile<true, PAIRED>(tail, sub, 1, out, ws, stage, b, c, weight);
        if (!pass && R == 16U) SetFlag<HardEvent::FIX_MTE2>(6);
      }
      if (!pass && split && R == 32U) CrossCoreSetFlag<0, PIPE_FIX>(6U);
      for (; ti < limit; ti += blocks) {
        const uint32_t nextTi = ti + blocks;
        OuterTile next;
        if (nextTi < limit) {
          next = OuterAddress<PAIRED>(nextTi, batches);
          ReadOuterTile<false, PAIRED>(next, 0, lane ^ 1U, src, ws, stage);
        }
        if (!inverse && chunks < 4U) {
          const uint32_t off = ((group + chunks++) & 3U) * chunk;
          CopyCenterChunk(center, table, off);
        }
        ComputeOuterTile<false, PAIRED>(cur, 0, lane, out, ws, stage, b, c, weight);
        if (nextTi < limit) cur = next;
        lane ^= 1U;
      }
      if (!pass && group + blocks < limit) SetFlag<HardEvent::FIX_MTE2>(3);
    }
    if (!inverse) {
      for (; chunks < 4U; ++chunks) {
        const uint32_t off = ((group + chunks) & 3U) * chunk;
        CopyCenterChunk(center, table, off);
      }
    }
    WaitFlag<HardEvent::MTE1_MTE2>(0); WaitFlag<HardEvent::MTE1_MTE2>(1);
    WaitFlag<HardEvent::M_MTE1>(4); WaitFlag<HardEvent::M_MTE1>(5);
  }

  template <bool SYNC_AIV>
  __aicore__ inline void CubeOuterSweep(
    bool inverse,
    const GlobalTensor<half> &inGm, const GlobalTensor<half> &outGm, const GlobalTensor<half> &wsGm,
    uint32_t group, uint32_t B, uint32_t numPairs, uint32_t blocks,
    const LocalTensor<half> &l1Re0, const LocalTensor<half> &l1Im0,
    const LocalTensor<half> &l1Re1, const LocalTensor<half> &l1Im1,
    const LocalTensor<half> &l0bRe, const LocalTensor<half> &l0bIm,
    const LocalTensor<float> &cRe, const LocalTensor<float> &cIm,
    const LocalTensor<half> &wRRe, const LocalTensor<half> &wRPosIm, const LocalTensor<half> &wRNegIm,
    const LocalTensor<half> &center, const GlobalTensor<half> &table) {
    if constexpr (PACKED_OUTER) {
      if ((B & 1U) == 0U) {
        PackedOuterSweep<true>(inverse, inGm, outGm, wsGm, group, B, numPairs, blocks, l1Re0, l0bRe, cRe, wRRe, center, table);
      } else {
        PackedOuterSweep<false>(inverse, inGm, outGm, wsGm, group, B, numPairs, blocks, l1Re0, l0bRe, cRe, wRRe, center, table);
      }
    } else if constexpr (R == 16U) {
      uint32_t K = 0U, fullWaves = 0U;
      bool hasHalfTail = false;
      GetSchedule(S1 / 2U, ALLOW_HALF_TAIL, group, numPairs, blocks, K, fullWaves, hasHalfTail);
      if (K == 0U) {
        return;
      }

      Nd2NzParams ndOuter{};
      ndOuter.ndNum = 16;
      ndOuter.nValue = 16;
      ndOuter.dValue = S2;
      ndOuter.srcNdMatrixStride = I_STRIDE;
      ndOuter.srcDValue = S2;
      ndOuter.dstNzC0Stride = 16;
      ndOuter.dstNzNStride = 1;
      ndOuter.dstNzMatrixStride = M;

      uint32_t curPair = 0U, curA = 0U, curW = 2U * M;
      ResolveOuter16Tile(0U, group, fullWaves, hasHalfTail, numPairs, blocks, curPair, curA, curW);
      uint64_t curAOff  = static_cast<uint64_t>(curA) * M;
      uint64_t curReOff = static_cast<uint64_t>(2U * curPair) * PLANE + curAOff;
      bool curWs        = (2U * curPair + 1U >= B);
      const GlobalTensor<half> *curInImB  = curWs ? &wsGm : &inGm;
      const GlobalTensor<half> *curOutImB = curWs ? &wsGm : &outGm;
      uint64_t curImOff = curWs ? curAOff : (curReOff + PLANE);

      if constexpr (SYNC_AIV) {
        if (inverse) {
          CrossCoreWaitFlag<2>(0U);
        }
      }
      IssueOuter16Nd2Nz(curW, ndOuter, l1Re0, l1Im0, inGm, curReOff, *curInImB, curImOff);
      SetFlag<HardEvent::MTE2_MTE1>(0);
      WaitFlag<HardEvent::MTE2_MTE1>(0);

      for (uint32_t t = 0U; t < K; ++t) {
        const LocalTensor<half> &bufRe  = (t & 1U) ? l1Re1 : l1Re0;
        const LocalTensor<half> &bufIm  = (t & 1U) ? l1Im1 : l1Im0;
        const LocalTensor<half> &nextRe = (t & 1U) ? l1Re0 : l1Re1;
        const LocalTensor<half> &nextIm = (t & 1U) ? l1Im0 : l1Im1;
        const uint16_t curFlag = (t & 1U) ? 2U : 0U;

        RunOuter16StageMmadFix(curW, bufRe, bufIm, outGm, curReOff, *curOutImB, curImOff,
                     l0bRe, l0bIm, cRe, cIm, wRRe, wRPosIm, wRNegIm);
        PipeBarrier<PIPE_ALL>();

        IssueOuter16Nd2Nz(curW, ndOuter, bufRe, bufIm, outGm, curReOff, *curOutImB, curImOff);
        SetFlag<HardEvent::MTE2_MTE1>(0);
        WaitFlag<HardEvent::MTE2_MTE1>(0);

        RunOuter16StageMmadFix(curW, bufRe, bufIm, outGm, curReOff, *curOutImB, curImOff,
                     l0bRe, l0bIm, cRe, cIm, wRRe, wRPosIm, wRNegIm);
        if constexpr (SYNC_AIV) {
          if (!inverse) {
            CrossCoreSetFlag<2, PIPE_FIX>(curFlag);
          }
        } else {
          (void)curFlag;
        }

        if (t + 1U < K) {
          uint32_t nextPair = 0U, nextA = 0U, nextW = 2U * M;
          ResolveOuter16Tile(t + 1U, group, fullWaves, hasHalfTail, numPairs, blocks, nextPair, nextA, nextW);
          const uint64_t nextAOff  = static_cast<uint64_t>(nextA) * M;
          const uint64_t nextReOff = static_cast<uint64_t>(2U * nextPair) * PLANE + nextAOff;
          const bool nextWs        = (2U * nextPair + 1U >= B);
          const GlobalTensor<half> *nextInImB  = nextWs ? &wsGm : &inGm;
          const GlobalTensor<half> *nextOutImB = nextWs ? &wsGm : &outGm;
          const uint64_t nextImOff = nextWs ? nextAOff : (nextReOff + PLANE);
          const uint16_t nextFlag  = ((t + 1U) & 1U) ? 2U : 0U;

          if constexpr (SYNC_AIV) {
            if (inverse) {
              CrossCoreWaitFlag<2>(nextFlag);
            }
          } else {
            (void)nextFlag;
          }
          IssueOuter16Nd2Nz(nextW, ndOuter, nextRe, nextIm, inGm, nextReOff, *nextInImB, nextImOff);

          curPair   = nextPair;
          curA      = nextA;
          curW      = nextW;
          curReOff  = nextReOff;
          curInImB  = nextInImB;
          curOutImB = nextOutImB;
          curImOff  = nextImOff;
        }
        PipeBarrier<PIPE_ALL>();
      }
    } else {
      constexpr uint32_t W_HALF = 16U * S2;
      Nd2NzParams ndOuter{};
      ndOuter.ndNum = 16;
      ndOuter.nValue = 32;
      ndOuter.dValue = S2;
      ndOuter.srcNdMatrixStride = I_STRIDE;
      ndOuter.srcDValue = S2;
      ndOuter.dstNzC0Stride = 32;
      ndOuter.dstNzNStride = 1;
      ndOuter.dstNzMatrixStride = M;

      FixpipeParamsV220 fpOuter{};
      fpOuter.mSize = 32;
      fpOuter.nSize = W_HALF;
      fpOuter.srcStride = 32U;
      fpOuter.dstStride = I_STRIDE;
      fpOuter.quantPre = QuantMode_t::F322F16;
      fpOuter.ndNum = 1;

      const uint32_t totalTasks = numPairs * S1;
      if (group >= totalTasks) {
        return;
      }
      uint32_t curPair   = group / S1;
      uint32_t curA      = group % S1;
      uint64_t curAOff   = static_cast<uint64_t>(curA) * M;
      uint64_t curReOff  = static_cast<uint64_t>(2U * curPair) * PLANE + curAOff;
      bool curWs         = (2U * curPair + 1U >= B);
      const GlobalTensor<half> *curInImB  = curWs ? &wsGm : &inGm;
      const GlobalTensor<half> *curOutImB = curWs ? &wsGm : &outGm;
      uint64_t curImOff  = curWs ? curAOff : (curReOff + PLANE);

      if constexpr (SYNC_AIV) {
        if (inverse) {
          CrossCoreWaitFlag<2>(0U);
        }
      }
      DataCopy(l1Re0, inGm[curReOff],      ndOuter);
      DataCopy(l1Im0, (*curInImB)[curImOff], ndOuter);
      SetFlag<HardEvent::MTE2_MTE1>(0);
      WaitFlag<HardEvent::MTE2_MTE1>(0);

      uint32_t k = 0U;
      for (uint32_t ti = group; ti < totalTasks; ti += blocks, ++k) {
        const uint16_t flag = (k & 1U) ? 2U : 0U;

        DataCopy(l1Re1, inGm[curReOff + 16ULL * I_STRIDE],      ndOuter);
        DataCopy(l1Im1, (*curInImB)[curImOff + 16ULL * I_STRIDE], ndOuter);
        SetFlag<HardEvent::MTE2_S>(0);

        LoadBL0B<32U>(l0bRe, l1Re0, W_HALF);
        LoadBL0B<32U>(l0bIm, l1Im0, W_HALF);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        ComplexMmad<32U>(cRe, cIm, wRRe, wRPosIm, wRNegIm, l0bRe, l0bIm, W_HALF);

        WaitFlag<HardEvent::MTE2_S>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        Fixpipe<half, float, CFG_ROW_MAJOR>(outGm[curReOff], cRe, fpOuter);
        WaitFlag<HardEvent::M_FIX>(1);
        Fixpipe<half, float, CFG_ROW_MAJOR>((*curOutImB)[curImOff], cIm, fpOuter);
        PipeBarrier<PIPE_ALL>();

        LoadBL0B<32U>(l0bRe, l1Re1, W_HALF);
        LoadBL0B<32U>(l0bIm, l1Im1, W_HALF);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        ComplexMmad<32U>(cRe, cIm, wRRe, wRPosIm, wRNegIm, l0bRe, l0bIm, W_HALF);
        WaitFlag<HardEvent::M_FIX>(0);
        Fixpipe<half, float, CFG_ROW_MAJOR>(outGm[curReOff + W_HALF], cRe, fpOuter);
        WaitFlag<HardEvent::M_FIX>(1);
        Fixpipe<half, float, CFG_ROW_MAJOR>((*curOutImB)[curImOff + W_HALF], cIm, fpOuter);
        PipeBarrier<PIPE_ALL>();

        DataCopy(l1Re0, outGm[curReOff],                         ndOuter);
        DataCopy(l1Im0, (*curOutImB)[curImOff],                  ndOuter);
        SetFlag<HardEvent::MTE2_MTE1>(0);
        DataCopy(l1Re1, outGm[curReOff + 16ULL * I_STRIDE],      ndOuter);
        DataCopy(l1Im1, (*curOutImB)[curImOff + 16ULL * I_STRIDE], ndOuter);
        SetFlag<HardEvent::MTE2_S>(0);

        WaitFlag<HardEvent::MTE2_MTE1>(0);
        LoadBL0B<32U>(l0bRe, l1Re0, W_HALF);
        LoadBL0B<32U>(l0bIm, l1Im0, W_HALF);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        ComplexMmad<32U>(cRe, cIm, wRRe, wRPosIm, wRNegIm, l0bRe, l0bIm, W_HALF);

        WaitFlag<HardEvent::MTE2_S>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        Fixpipe<half, float, CFG_ROW_MAJOR>(outGm[curReOff], cRe, fpOuter);
        WaitFlag<HardEvent::M_FIX>(1);
        Fixpipe<half, float, CFG_ROW_MAJOR>((*curOutImB)[curImOff], cIm, fpOuter);
        PipeBarrier<PIPE_ALL>();

        LoadBL0B<32U>(l0bRe, l1Re1, W_HALF);
        LoadBL0B<32U>(l0bIm, l1Im1, W_HALF);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        ComplexMmad<32U>(cRe, cIm, wRRe, wRPosIm, wRNegIm, l0bRe, l0bIm, W_HALF);
        WaitFlag<HardEvent::M_FIX>(0);
        Fixpipe<half, float, CFG_ROW_MAJOR>(outGm[curReOff + W_HALF], cRe, fpOuter);
        WaitFlag<HardEvent::M_FIX>(1);
        Fixpipe<half, float, CFG_ROW_MAJOR>((*curOutImB)[curImOff + W_HALF], cIm, fpOuter);

        if constexpr (SYNC_AIV) {
          if (!inverse) {
            CrossCoreSetFlag<2, PIPE_FIX>(flag);
          }
        } else {
          (void)flag;
        }

        if (ti + blocks < totalTasks) {
          const uint32_t nextTi   = ti + blocks;
          const uint32_t nextPair = nextTi / S1;
          const uint32_t nextA    = nextTi % S1;
          const uint64_t nextAOff = static_cast<uint64_t>(nextA) * M;
          const uint64_t nextReOff = static_cast<uint64_t>(2U * nextPair) * PLANE + nextAOff;
          const bool nextWs       = (2U * nextPair + 1U >= B);
          const GlobalTensor<half> *nextInImB  = nextWs ? &wsGm : &inGm;
          const GlobalTensor<half> *nextOutImB = nextWs ? &wsGm : &outGm;
          const uint64_t nextImOff = nextWs ? nextAOff : (nextReOff + PLANE);
          const uint16_t nextFlag  = ((k + 1U) & 1U) ? 2U : 0U;

          if constexpr (SYNC_AIV) {
            if (inverse) {
              CrossCoreWaitFlag<2>(nextFlag);
            }
          } else {
            (void)nextFlag;
          }
          DataCopy(l1Re0, inGm[nextReOff],       ndOuter);
          DataCopy(l1Im0, (*nextInImB)[nextImOff], ndOuter);

          curReOff  = nextReOff;
          curInImB  = nextInImB;
          curOutImB = nextOutImB;
          curImOff  = nextImOff;
        }
        PipeBarrier<PIPE_ALL>();
      }
    }
  }

  template <bool NOTIFY_AIV>
  __aicore__ inline void RunSweep2FwdOne(
    uint32_t qCur, uint16_t setF, uint32_t pIdx, uint64_t reBase, uint64_t imBase, uint32_t qStart,
    const GlobalTensor<half> &outGm, const GlobalTensor<half> &imB,
    const LocalTensor<half> &w2aAllL1,
    const LocalTensor<half> &l1Re, const LocalTensor<half> &l1Im,
    const LocalTensor<half> &midReL1, const LocalTensor<half> &midImL1,
    const LocalTensor<half> &wpRe, const LocalTensor<half> &wpIm, const LocalTensor<half> &wpNIm,
    const LocalTensor<half> &l0bRe, const LocalTensor<half> &l0bIm,
    const LocalTensor<float> &cRe, const LocalTensor<float> &cIm,
    const LocalTensor<half> &wS2Re, const LocalTensor<half> &wS2PosIm, const LocalTensor<half> &wS2NegIm) {
    const uint32_t w2a = qCur * S2;
    const uint32_t w2b = qCur * S1;
    const uint64_t inColOff  = static_cast<uint64_t>(qStart) * S2;
    const uint64_t outColOff = static_cast<uint64_t>(qStart) * S1;

    Nd2NzParams nd2{};
    nd2.ndNum = 1; nd2.nValue = S1; nd2.dValue = static_cast<uint16_t>(w2a);
    nd2.srcDValue = M; nd2.dstNzC0Stride = S1; nd2.dstNzNStride = 1;

    FixpipeParamsV220 fpL1{};
    fpL1.mSize = S1; fpL1.nSize = static_cast<uint16_t>(w2a); fpL1.srcStride = S1; fpL1.dstStride = S1;
    fpL1.quantPre = QuantMode_t::F322F16; fpL1.ndNum = 1;

    FixpipeParamsV220 fpGm{};
    fpGm.mSize = S2; fpGm.nSize = static_cast<uint16_t>(w2b); fpGm.srcStride = S2; fpGm.dstStride = N;
    fpGm.quantPre = QuantMode_t::F322F16; fpGm.ndNum = 1;

    const uint32_t pBase = pIdx * W2A_STRIDE;
    DataCopy(l1Re, outGm[reBase + inColOff], nd2);
    SetFlag<HardEvent::MTE2_MTE1>(0);
    DataCopy(l1Im, imB[imBase + inColOff], nd2);
    SetFlag<HardEvent::MTE2_MTE1>(1);

    LoadWL0A<S1>(wpRe,  w2aAllL1[pBase]);
    LoadWL0A<S1>(wpIm,  w2aAllL1[pBase + WS1_ELEMS]);
    LoadWL0A<S1>(wpNIm, w2aAllL1[pBase + 2U * WS1_ELEMS]);

    WaitFlag<HardEvent::MTE2_MTE1>(0);
    LoadBL0B<S1>(l0bRe, l1Re, w2a);
    WaitFlag<HardEvent::MTE2_MTE1>(1);
    LoadBL0B<S1>(l0bIm, l1Im, w2a);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);

    ComplexMmad<S1>(cRe, cIm, wpRe, wpIm, wpNIm, l0bRe, l0bIm, w2a);
    WaitFlag<HardEvent::M_FIX>(0);
    Fixpipe<half, float, CFG_NZ>(midReL1, cRe, fpL1);
    WaitFlag<HardEvent::M_FIX>(1);
    Fixpipe<half, float, CFG_NZ>(midImL1, cIm, fpL1);
    PipeBarrier<PIPE_ALL>();

    PermuteMidL1ToL0B<S1, S2>(l0bRe, midReL1, qCur);
    PermuteMidL1ToL0B<S1, S2>(l0bIm, midImL1, qCur);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);

    ComplexMmad<S2>(cRe, cIm, wS2Re, wS2PosIm, wS2NegIm, l0bRe, l0bIm, w2b);
    WaitFlag<HardEvent::M_FIX>(0);
    Fixpipe<half, float, CFG_ROW_MAJOR>(outGm[reBase + outColOff], cRe, fpGm);
    WaitFlag<HardEvent::M_FIX>(1);
    Fixpipe<half, float, CFG_ROW_MAJOR>(imB[imBase + outColOff], cIm, fpGm);
    if constexpr (NOTIFY_AIV) {
      CrossCoreSetFlag<2, PIPE_FIX>(setF);
    } else {
      (void)setF;
    }
    PipeBarrier<PIPE_ALL>();
  }

  template <bool WAIT_AIV>
  __aicore__ inline void RunSweep2InvOne(
    uint32_t qCur, uint16_t waitF, uint32_t pIdx, uint64_t reBase, uint64_t imBase, uint32_t qStart,
    const GlobalTensor<half> &outGm, const GlobalTensor<half> &imB,
    const LocalTensor<half> &w2aAllL1,
    const LocalTensor<half> &l1Re, const LocalTensor<half> &l1Im,
    const LocalTensor<half> &midReL1, const LocalTensor<half> &midImL1,
    const LocalTensor<half> &wpInvRe, const LocalTensor<half> &wpInvPosIm, const LocalTensor<half> &wpInvNegIm,
    const LocalTensor<half> &l0bRe, const LocalTensor<half> &l0bIm,
    const LocalTensor<float> &cRe, const LocalTensor<float> &cIm,
    const LocalTensor<half> &wS2Re, const LocalTensor<half> &wS2PosIm, const LocalTensor<half> &wS2NegIm) {
    const uint32_t wIn  = qCur * S1;
    const uint32_t wOut = qCur * S2;
    const uint64_t inColOff  = static_cast<uint64_t>(qStart) * S1;
    const uint64_t outColOff = static_cast<uint64_t>(qStart) * S2;

    Nd2NzParams nd2{};
    nd2.ndNum = 1; nd2.nValue = S2; nd2.dValue = static_cast<uint16_t>(wIn);
    nd2.srcDValue = N; nd2.dstNzC0Stride = S2; nd2.dstNzNStride = 1;

    FixpipeParamsV220 fpL1{};
    fpL1.mSize = S2; fpL1.nSize = static_cast<uint16_t>(wIn); fpL1.srcStride = S2; fpL1.dstStride = S2;
    fpL1.quantPre = QuantMode_t::F322F16; fpL1.ndNum = 1;

    FixpipeParamsV220 fpGm{};
    fpGm.mSize = S1; fpGm.nSize = static_cast<uint16_t>(wOut); fpGm.srcStride = S1; fpGm.dstStride = M;
    fpGm.quantPre = QuantMode_t::F322F16; fpGm.ndNum = 1;

    const uint32_t pBase = pIdx * W2A_STRIDE;
    LoadWL0ATrans<S1>(wpInvRe,    w2aAllL1[pBase]);
    LoadWL0ATrans<S1>(wpInvPosIm, w2aAllL1[pBase + 2U * WS1_ELEMS]);
    LoadWL0ATrans<S1>(wpInvNegIm, w2aAllL1[pBase + WS1_ELEMS]);

    if constexpr (WAIT_AIV) {
      CrossCoreWaitFlag<2>(waitF);
    } else {
      (void)waitF;
    }
    DataCopy(l1Re, outGm[reBase + inColOff], nd2);
    SetFlag<HardEvent::MTE2_MTE1>(0);
    DataCopy(l1Im, imB[imBase + inColOff], nd2);
    SetFlag<HardEvent::MTE2_MTE1>(1);

    WaitFlag<HardEvent::MTE2_MTE1>(0);
    LoadBL0B<S2>(l0bRe, l1Re, wIn);
    WaitFlag<HardEvent::MTE2_MTE1>(1);
    LoadBL0B<S2>(l0bIm, l1Im, wIn);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);

    ComplexMmad<S2>(cRe, cIm, wS2Re, wS2NegIm, wS2PosIm, l0bRe, l0bIm, wIn);
    WaitFlag<HardEvent::M_FIX>(0);
    Fixpipe<half, float, CFG_NZ>(midReL1, cRe, fpL1);
    WaitFlag<HardEvent::M_FIX>(1);
    Fixpipe<half, float, CFG_NZ>(midImL1, cIm, fpL1);
    PipeBarrier<PIPE_ALL>();

    PermuteMidL1ToL0B<S2, S1>(l0bRe, midReL1, qCur);
    PermuteMidL1ToL0B<S2, S1>(l0bIm, midImL1, qCur);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);

    ComplexMmad<S1>(cRe, cIm, wpInvRe, wpInvPosIm, wpInvNegIm, l0bRe, l0bIm, wOut);
    WaitFlag<HardEvent::M_FIX>(0);
    Fixpipe<half, float, CFG_ROW_MAJOR>(outGm[reBase + outColOff], cRe, fpGm);
    WaitFlag<HardEvent::M_FIX>(1);
    Fixpipe<half, float, CFG_ROW_MAJOR>(imB[imBase + outColOff], cIm, fpGm);
    PipeBarrier<PIPE_ALL>();
  }

  template <bool FILTERED = false>
  __aicore__ inline void IssueTwoAxisNd2Nz(
    uint32_t qCur, uint32_t srcStride,
    const LocalTensor<half> &l1Re, const LocalTensor<half> &l1Im,
    const GlobalTensor<half> &outGm, uint64_t reOff,
    const GlobalTensor<half> &imB, uint64_t imOff) {
    if constexpr (FILTERED && S1 == 32U) {
      const uint32_t width = qCur * S1;
      DataCopyParams stripe{S1, static_cast<uint16_t>(width / 16U),
                  static_cast<uint16_t>((srcStride - width) / 16U), 0};
      DataCopy(l1Re, outGm[reOff], stripe);
      DataCopy(l1Im, imB[imOff], stripe);
      return;
    }
    Nd2NzParams nd2{};
    nd2.ndNum = 1;
    nd2.nValue = S1;
    nd2.dValue = static_cast<uint16_t>(qCur * S1);
    nd2.srcDValue = static_cast<uint16_t>(srcStride);
    nd2.dstNzC0Stride = S1;
    nd2.dstNzNStride = 1;
    DataCopy(l1Re, outGm[reOff], nd2);
    DataCopy(l1Im, imB[imOff],   nd2);
  }

  template <bool INVERSE>
  __aicore__ inline void LoadCenterWeight(const LocalTensor<half> &a, const LocalTensor<half> &src) {
    LoadData2DParams ld{};
    if constexpr (INVERSE) {
      ld.repeatTimes = 4; ld.srcStride = 4; ld.ifTranspose = true;
      for (uint32_t row = 0; row < 4U; ++row) {
        LoadData(a[row * 1024U], src[row * 256U], ld);
      }
    } else {
      ld.repeatTimes = 16; ld.srcStride = 1;
      LoadData(a, src, ld);
    }
  }

  // Reorder (b-block, component, a-block) to (component, b-block, a-block)
  // after the p product. Each 16x16 fractal keeps its element order.
  __aicore__ inline void LoadCenterQ(const LocalTensor<half> &b, const LocalTensor<half> &mid, uint32_t count) {
    LoadData2DParams ld{};
    ld.repeatTimes = count; ld.srcStride = 8; ld.dstGap = 7;
    for (uint32_t part = 0; part < 2U; ++part) {
      for (uint32_t k = 0; k < 2U; ++k) {
        for (uint32_t n = 0; n < 2U; ++n) {
          LoadData(b[(part * 4U + k * 2U + n) * 256U], mid[(k * 4U + part * 2U + n) * 256U], ld);
        }
      }
    }
  }

  template <bool PUBLISH, uint32_t count>
  __aicore__ inline void CenterQProducts(const LocalTensor<float> &c, const LocalTensor<half> &a,
    const LocalTensor<half> &b, const LocalTensor<half> &weights, uint32_t start,
    const GlobalTensor<half> &realDst, uint64_t off) {
    MmadParams mm{};
    mm.m = 64; mm.k = 64; mm.n = 32; mm.cmatrixInitVal = true;
    mm.unitFlag = PUBLISH ? 3 : 0;
    constexpr uint32_t GROUP = PUBLISH ? 4U : 2U;
    constexpr HardEvent release = PUBLISH ? HardEvent::M_MTE1 : HardEvent::M_S;
    #pragma unroll
    for (uint32_t base = 0; base < count; base += GROUP) {
      const uint32_t bank = (base / GROUP) & 1U;
      const uint32_t event = PUBLISH ? 6U + bank : bank;
      if (base >= 2U * GROUP) WaitFlag<release>(event);
      auto aa = a[bank * GROUP * 4096U];
      LoadData2DParams ld{};
      ld.repeatTimes = GROUP * 16U; ld.srcStride = 1;
      if (!PUBLISH || base) LoadData(aa, weights[(start + base) * 4096U], ld);
      SetFlag<HardEvent::MTE1_M>(bank);
      WaitFlag<HardEvent::MTE1_M>(bank);
      #pragma unroll
      for (uint32_t i = 0; i < GROUP; ++i) {
        Mmad(c[(base + i) * 2048U], aa[i * 4096U], b[(base + i) * 2048U], mm);
      }
      if (base + 2U * GROUP < count) SetFlag<release>(event);
      if constexpr (PUBLISH) {
        if (count == 16U && base + GROUP == 8U) {
          StoreCenterSpectrum(realDst[off], c, 512U, 3);
        }
      }
    }
    if constexpr (!PUBLISH) {
      SetFlag<HardEvent::M_FIX>(0);
      WaitFlag<HardEvent::M_FIX>(0);
    }
  }

  __aicore__ inline void StoreCenterSpectrum(const GlobalTensor<half> &dst,
    const LocalTensor<float> &c, uint32_t width, uint8_t unit = 0) {
    const uint16_t mSize = static_cast<uint16_t>(width == N ? width : width / 16U);
    const uint16_t nSize = static_cast<uint16_t>(width == N ? 32U : 512U);
    const uint32_t dstStride = width == N ? width : N / 16U;
    FixpipeGmNzRaw(dst, c, mSize, nSize, dstStride, mSize, unit);
  }

  template <bool MAILBOX, uint32_t count>
  __aicore__ inline void PackedCenterFwd(uint16_t flag, uint32_t p, uint64_t re,
    uint64_t im, uint32_t q, const GlobalTensor<half> &out, const GlobalTensor<half> &imGm,
    const LocalTensor<half> &weights, const LocalTensor<half> &xr, const LocalTensor<half> &xi,
    const LocalTensor<half> &mid, const LocalTensor<half> &a, const LocalTensor<half> &b,
    const LocalTensor<float> &c) {
    const uint32_t width = count * 32U;
    constexpr bool BANKED = PACKED_OUTER && !MAILBOX;
    const uint32_t cols = width;
    LoadCenterWeight<false>(BANKED ? a[28672U] : a, MAILBOX ? mid[2U * I_STRIDE + R * 2048U] : weights[p * 4096U]);
    MmadParams mm{};
    mm.m = 64; mm.k = 64; mm.n = cols; mm.cmatrixInitVal = true;
    mm.unitFlag = BANKED ? 3 : 0;
    if constexpr (MAILBOX) {
      LoadData2DParams ld{};
      ld.repeatTimes = width / 16U; ld.srcStride = 4; ld.ifTranspose = true;
      for (uint32_t k = 0; k < 4U; ++k) LoadData(b[k * width * 16U], xr[k * 256U], ld);
    } else {
      LoadBL0B<32>(b, xr, cols);
      LoadBL0B<32>(b[32U * cols], xi, cols);
    }
    const uint32_t ready = BANKED ? 2U : 0U;
    SetFlag<HardEvent::MTE1_M>(ready);
    WaitFlag<HardEvent::MTE1_M>(ready);
    Mmad(c, BANKED ? a[28672U] : a, b, mm);
    if constexpr (BANKED) {
      LoadData2DParams ld{};
      ld.repeatTimes = 64; ld.srcStride = 1;
      LoadData(a, weights[q * 4096U], ld);
    }
    if constexpr (!BANKED) {
      SetFlag<HardEvent::M_FIX>(0);
      WaitFlag<HardEvent::M_FIX>(0);
    }
    FixpipeParamsV220 fp{};
    fp.unitFlag = BANKED ? 3 : 0;
    fp.mSize = 64; fp.nSize = width; fp.srcStride = 64; fp.dstStride = 64;
    fp.quantPre = QuantMode_t::F322F16; fp.ndNum = 1;
    Fixpipe<half, float, CFG_NZ>(mid, c, fp);
    SetFlag<HardEvent::FIX_MTE1>(3);
    WaitFlag<HardEvent::FIX_MTE1>(3);
    if constexpr (MAILBOX) WaitFlag<HardEvent::MTE2_MTE1>(6);
    LoadCenterQ(b, mid, count);
    if constexpr (MAILBOX) {
      if (re == im) {
        // RealX rotates these two real channels by (1-i). The real
        // part is the Hartley spectrum. An even real filter preserves it.
        auto hartley = mid[2U * I_STRIDE];
        MmadParams hm{};
        hm.m = 32; hm.k = 64; hm.n = 32; hm.cmatrixInitVal = true;
        LoadData2DParams ld{};
        ld.repeatTimes = 32; ld.srcStride = 1;
        for (uint32_t base = 0; base < R; base += 4U) {
          const uint32_t bank = base / 4U % 2U;
          if (base >= 8U) WaitFlag<HardEvent::M_S>(bank);
          auto aa = a[bank * 8192U];
          LoadData(aa, hartley[base * 2048U], ld);
          SetFlag<HardEvent::MTE1_M>(bank);
          WaitFlag<HardEvent::MTE1_M>(bank);
          for (uint32_t i = 0; i < 4U; ++i)
            Mmad(c[(base + i) * 1024U], aa[i * 2048U], b[(base + i) * 2048U], hm);
          if (base + 8U < R) SetFlag<HardEvent::M_S>(bank);
        }
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        StoreCenterSpectrum(out[re], c, width);
        CrossCoreSetFlag<2, PIPE_FIX>(0);
        CrossCoreWaitFlag<2>(1);
        DataCopy(xr, out[re], I_STRIDE);
        SetFlag<HardEvent::MTE2_MTE1>(0);
        WaitFlag<HardEvent::MTE2_MTE1>(0);
        return;
      }
    }
    CenterQProducts<!MAILBOX && PACKED_OUTER, count>(c, a, b, weights, q, out, re + q * 32U);
    if (MAILBOX || !PACKED_OUTER || count != 16U) {
      StoreCenterSpectrum(out[re + q * 32U], c, width, BANKED ? 3 : 0);
    }
    StoreCenterSpectrum(imGm[im + q * 32U], c[32U * width], width, BANKED ? 3 : 0);
    if constexpr (MAILBOX) {
      CrossCoreSetFlag<2, PIPE_FIX>(0U);
      CrossCoreWaitFlag<2>(1U);
      DataCopy(xr, out[re], I_STRIDE);
      DataCopy(xi, imGm[im], I_STRIDE);
      SetFlag<HardEvent::MTE2_MTE1>(0);
      WaitFlag<HardEvent::MTE2_MTE1>(0);
    } else {
      CrossCoreSetFlag<2, PIPE_FIX>(flag);
    }
  }

  template <bool MAILBOX, uint32_t count>
  __aicore__ inline void PackedCenterInv(uint32_t p, uint64_t re, uint64_t im,
    uint32_t q, const GlobalTensor<half> &out, const GlobalTensor<half> &imGm,
    const LocalTensor<half> &weights, const LocalTensor<half> &xr, const LocalTensor<half> &xi,
    const LocalTensor<half> &mid, const LocalTensor<half> &a, const LocalTensor<half> &b,
    const LocalTensor<float> &c) {
    // Y^T W uses the forward block matrix on the right. One transposing
    // L1 load supplies all four inverse q weights in a bank.
    constexpr uint32_t GROUP = 4U;
    constexpr bool BANKED = PACKED_OUTER && !MAILBOX;
    constexpr HardEvent release = BANKED ? HardEvent::M_MTE1 : HardEvent::M_S;
    if constexpr (BANKED) LoadCenterWeight<true>(a[16384U], weights[p * 4096U]);
    const bool realSpectrum = MAILBOX && re == im;
    const uint32_t inputSize = realSpectrum ? 1024U : 2048U;
    const uint32_t weightSize = 2U * inputSize;
    MmadParams qm{};
    qm.unitFlag = BANKED ? 3 : 0;
    qm.m = 32; qm.n = 64; qm.k = realSpectrum ? 32 : 64; qm.cmatrixInitVal = true;
    LoadData2DParams data{}, wt{};
    data.repeatTimes = GROUP * inputSize / 256U; data.srcStride = 1; data.ifTranspose = true;
    wt.repeatTimes = GROUP * weightSize / 256U; wt.srcStride = 1; wt.ifTranspose = true;
    #pragma unroll
    for (uint32_t base = 0; base < count; base += GROUP) {
      const uint32_t bank = base / GROUP % 2U;
      const uint32_t event = BANKED ? 6U + bank : bank;
      if (base >= GROUP * 2U) WaitFlag<release>(event);
      auto aa = a[bank * GROUP * 2048U];
      auto bb = b[bank * GROUP * 4096U];
      if (realSpectrum) {
        LoadData(aa, xr[base * inputSize], data);
        LoadData(bb, mid[2U * I_STRIDE + base * weightSize], wt);
      } else {
        const uint32_t halfQ = count / 2U;
        LoadData(aa, (base < halfQ ? xr : xi)[(base % halfQ) * inputSize], data);
        LoadData(bb, weights[(q + base) * weightSize], wt);
      }
      SetFlag<HardEvent::MTE1_M>(bank);
      WaitFlag<HardEvent::MTE1_M>(bank);
      #pragma unroll
      for (uint32_t i = 0; i < GROUP; ++i) {
        Mmad(c[(base + i) * 2048U], aa[i * inputSize], bb[i * weightSize], qm);
      }
      if (base + GROUP * 2U < count) SetFlag<release>(event);
    }
    if constexpr (!BANKED) {
      SetFlag<HardEvent::M_FIX>(0);
      WaitFlag<HardEvent::M_FIX>(0);
    }
    FixpipeParamsV220 fp{};
    fp.unitFlag = BANKED ? 3 : 0;
    fp.mSize = 32; fp.nSize = count * 64U; fp.srcStride = 32; fp.dstStride = 32;
    fp.quantPre = QuantMode_t::F322F16; fp.ndNum = 1;
    Fixpipe<half, float, CFG_NZ>(mid, c, fp);
    if constexpr (!BANKED) {
      SetFlag<HardEvent::M_MTE1>(5);
      WaitFlag<HardEvent::M_MTE1>(5);
      LoadCenterWeight<true>(a, MAILBOX ? mid[2U * I_STRIDE + R * 2048U] : weights[p * 4096U]);
    }
    SetFlag<HardEvent::FIX_MTE1>(3);
    WaitFlag<HardEvent::FIX_MTE1>(3);
    const uint32_t bankQ = count;
    {
      const auto &bb = b;
      const auto &cc = c;
      const auto &source = mid;
      LoadData2DParams ld{};
      ld.repeatTimes = bankQ; ld.srcStride = 8; ld.dstGap = MAILBOX ? 0U : 1U; ld.ifTranspose = true;
      #pragma unroll
      for (uint32_t part = 0; part < 2U; ++part) {
        #pragma unroll
        for (uint32_t k = 0; k < 2U; ++k) {
          #pragma unroll
          for (uint32_t hi = 0; hi < 2U; ++hi) {
            const uint32_t dst = (part * 2U + k) * bankQ * 2U + (MAILBOX ? hi * bankQ : hi);
            LoadData(bb[dst * 256U], source[(part * 4U + hi * 2U + k) * 256U], ld);
          }
        }
      }
      const uint32_t ready = BANKED ? 2U : 0U;
      SetFlag<HardEvent::MTE1_M>(ready);
      WaitFlag<HardEvent::MTE1_M>(ready);
      MmadParams mm{};
      mm.m = 64; mm.k = 64; mm.n = bankQ * 32U; mm.cmatrixInitVal = true;
      mm.unitFlag = BANKED ? 3 : 0;
      Mmad(cc, BANKED ? a[16384U] : a, bb, mm);
      if constexpr (!BANKED) {
        SetFlag<HardEvent::M_FIX>(ready);
        WaitFlag<HardEvent::M_FIX>(ready);
      }
      if constexpr (MAILBOX) {
        RealPairToL1<S1, R>(xr, cc);
      } else {
        const uint32_t col = q * 32U;
        const uint8_t u = BANKED ? 3 : 0;
        FixpipeGmRmRaw(out[re + col], cc, 32, static_cast<uint16_t>(bankQ * 32U), M, 64, u);
        FixpipeGmRmRaw(imGm[im + col], cc[512U], 32, static_cast<uint16_t>(bankQ * 32U), M, 64, u);
      }
    }
  }

  template <bool NOTIFY_AIV>
  __aicore__ inline void RunSweep2FwdTwoAxis(
    uint32_t qCur, uint16_t setF, uint32_t pIdx, uint64_t reBase, uint64_t imBase, uint32_t qStart,
    const GlobalTensor<half> &outGm, const GlobalTensor<half> &imB,
    const LocalTensor<half> &w2aAllL1,
    const LocalTensor<half> &l1Re, const LocalTensor<half> &l1Im,
    const LocalTensor<half> &midReL1, const LocalTensor<half> &midImL1,
    const LocalTensor<half> &w2aL0A,
    const LocalTensor<half> &l0bRe, const LocalTensor<half> &l0bIm,
    const LocalTensor<float> &cRe, const LocalTensor<float> &cIm) {
    if constexpr (S1 == 32U && S2 == 32U) {
      if (qCur == 16U) {
        PackedCenterFwd<false, 16U>(setF, pIdx, reBase, imBase, qStart, outGm, imB,
        w2aAllL1, l1Re, l1Im, midReL1, w2aL0A, l0bRe, cRe);
      } else {
        PackedCenterFwd<false, 8U>(setF, pIdx, reBase, imBase, qStart, outGm, imB,
        w2aAllL1, l1Re, l1Im, midReL1, w2aL0A, l0bRe, cRe);
      }
      return;
    }
    const uint32_t wCur        = qCur * S1;
    constexpr uint32_t CG_STEP = 4U;
    const uint32_t numCg       = qCur / CG_STEP;
    const uint64_t colOff      = static_cast<uint64_t>(qStart) * S1;

    FixpipeParamsV220 fpL1{};
    fpL1.mSize = S1; fpL1.nSize = static_cast<uint16_t>(wCur); fpL1.srcStride = S1; fpL1.dstStride = S1;
    fpL1.quantPre = QuantMode_t::F322F16; fpL1.ndNum = 1;

    FixpipeParamsV220 fpGm{};
    fpGm.mSize = S1; fpGm.nSize = static_cast<uint16_t>(wCur); fpGm.srcStride = S1; fpGm.dstStride = N;
    fpGm.quantPre = QuantMode_t::F322F16; fpGm.ndNum = 1;

    const uint32_t pBase = pIdx * W2A_STRIDE;
    LoadWL0A<S1>(w2aL0A[0],              w2aAllL1[pBase]);
    LoadWL0A<S1>(w2aL0A[WS1_ELEMS],      w2aAllL1[pBase + WS1_ELEMS]);
    LoadWL0A<S1>(w2aL0A[2U * WS1_ELEMS], w2aAllL1[pBase + 2U * WS1_ELEMS]);
    LoadBL0B<S1>(l0bRe, l1Re, wCur);
    LoadBL0B<S1>(l0bIm, l1Im, wCur);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);

    ComplexMmad<S1>(cRe, cIm, w2aL0A[0], w2aL0A[WS1_ELEMS], w2aL0A[2U * WS1_ELEMS], l0bRe, l0bIm, wCur);
    WaitFlag<HardEvent::M_FIX>(0);
    Fixpipe<half, float, CFG_NZ>(midReL1, cRe, fpL1);
    WaitFlag<HardEvent::M_FIX>(1);
    Fixpipe<half, float, CFG_NZ>(midImL1, cIm, fpL1);
    SetFlag<HardEvent::FIX_MTE1>(3);
    WaitFlag<HardEvent::FIX_MTE1>(3);

    for (uint32_t qLoc = 0U; qLoc < qCur; ++qLoc) {
      PermuteMidL1ToL0B<S1, S1>(l0bRe[qLoc * WS1_ELEMS], midReL1[qLoc * WS1_ELEMS], 1U);
      PermuteMidL1ToL0B<S1, S1>(l0bIm[qLoc * WS1_ELEMS], midImL1[qLoc * WS1_ELEMS], 1U);
    }
    for (uint32_t cg = 0U; cg < numCg; ++cg) {
      const int32_t slot     = static_cast<int32_t>(cg & 1U);
      const uint32_t bufBase = static_cast<uint32_t>(slot) * (CG_STEP * W2A_STRIDE);
      if (cg >= 2U) {
        WaitFlag<HardEvent::M_MTE1>(6U + slot);
      }
      for (uint32_t loc = 0U; loc < CG_STEP; ++loc) {
        const uint32_t qLoc = cg * CG_STEP + loc;
        const uint32_t sOff = (qStart + qLoc) * W2A_STRIDE;
        const uint32_t dOff = bufBase + loc * W2A_STRIDE;
        LoadWL0A<S1>(w2aL0A[dOff],                  w2aAllL1[sOff]);
        LoadWL0A<S1>(w2aL0A[dOff + WS1_ELEMS],      w2aAllL1[sOff + WS1_ELEMS]);
        LoadWL0A<S1>(w2aL0A[dOff + 2U * WS1_ELEMS], w2aAllL1[sOff + 2U * WS1_ELEMS]);
      }
      SetFlag<HardEvent::MTE1_M>(slot);
      WaitFlag<HardEvent::MTE1_M>(slot);
      for (uint32_t loc = 0U; loc < CG_STEP; ++loc) {
        const uint32_t qLoc = cg * CG_STEP + loc;
        const uint32_t dOff = bufBase + loc * W2A_STRIDE;
        ComplexMmadRaw<S1, S1>(cRe[qLoc * WS1_ELEMS], cIm[qLoc * WS1_ELEMS],
                     w2aL0A[dOff], w2aL0A[dOff + WS1_ELEMS], w2aL0A[dOff + 2U * WS1_ELEMS],
                     l0bRe[qLoc * WS1_ELEMS], l0bIm[qLoc * WS1_ELEMS]);
      }
      if (cg + 2U < numCg) {
        SetFlag<HardEvent::M_MTE1>(6U + slot);
      }
    }
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    Fixpipe<half, float, CFG_ROW_MAJOR>(outGm[reBase + colOff], cRe, fpGm);
    Fixpipe<half, float, CFG_ROW_MAJOR>(imB[imBase + colOff], cIm, fpGm);
    if constexpr (NOTIFY_AIV) {
      CrossCoreSetFlag<2, PIPE_FIX>(setF);
    } else {
      (void)setF;
    }
  }

  __aicore__ inline void RunSweep2InvTwoAxis(
    uint32_t qCur, uint32_t pIdx, uint64_t reBase, uint64_t imBase, uint32_t qStart,
    const GlobalTensor<half> &outGm, const GlobalTensor<half> &imB,
    const LocalTensor<half> &w2aAllL1,
    const LocalTensor<half> &l1Re, const LocalTensor<half> &l1Im,
    const LocalTensor<half> &midReL1, const LocalTensor<half> &midImL1,
    const LocalTensor<half> &w2aL0A,
    const LocalTensor<half> &l0bRe, const LocalTensor<half> &l0bIm,
    const LocalTensor<float> &cRe, const LocalTensor<float> &cIm) {
    if constexpr (S1 == 32U && S2 == 32U) {
      if (qCur == 16U) {
        PackedCenterInv<false, 16U>(pIdx, reBase, imBase, qStart, outGm, imB,
        w2aAllL1, l1Re, l1Im, midReL1, w2aL0A, l0bRe, cRe);
      } else {
        PackedCenterInv<false, 8U>(pIdx, reBase, imBase, qStart, outGm, imB,
        w2aAllL1, l1Re, l1Im, midReL1, w2aL0A, l0bRe, cRe);
      }
      return;
    }
    const uint32_t wCur        = qCur * S1;
    constexpr uint32_t CG_STEP = 4U;
    const uint32_t numCg       = qCur / CG_STEP;
    const uint64_t colOff      = static_cast<uint64_t>(qStart) * S1;

    FixpipeParamsV220 fpL1{};
    fpL1.mSize = S1; fpL1.nSize = static_cast<uint16_t>(wCur); fpL1.srcStride = S1; fpL1.dstStride = S1;
    fpL1.quantPre = QuantMode_t::F322F16; fpL1.ndNum = 1;

    FixpipeParamsV220 fpGm{};
    fpGm.mSize = S1; fpGm.nSize = static_cast<uint16_t>(wCur); fpGm.srcStride = S1; fpGm.dstStride = M;
    fpGm.quantPre = QuantMode_t::F322F16; fpGm.ndNum = 1;

    for (uint32_t loc = 0U; loc < CG_STEP; ++loc) {
      const uint32_t sOff = (qStart + loc) * W2A_STRIDE;
      const uint32_t dOff = loc * W2A_STRIDE;
      LoadWL0ATrans<S1>(w2aL0A[dOff],                  w2aAllL1[sOff]);
      LoadWL0ATrans<S1>(w2aL0A[dOff + WS1_ELEMS],      w2aAllL1[sOff + 2U * WS1_ELEMS]);
      LoadWL0ATrans<S1>(w2aL0A[dOff + 2U * WS1_ELEMS], w2aAllL1[sOff + WS1_ELEMS]);
    }
    for (uint32_t qLoc = 0U; qLoc < qCur; ++qLoc) {
      LoadBL0B<S1>(l0bRe[qLoc * WS1_ELEMS], l1Re[qLoc * WS1_ELEMS], S1);
      LoadBL0B<S1>(l0bIm[qLoc * WS1_ELEMS], l1Im[qLoc * WS1_ELEMS], S1);
    }
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    for (uint32_t loc = 0U; loc < CG_STEP; ++loc) {
      const uint32_t dOff = loc * W2A_STRIDE;
      ComplexMmadRaw<S1, S1>(cRe[loc * WS1_ELEMS], cIm[loc * WS1_ELEMS],
                   w2aL0A[dOff], w2aL0A[dOff + WS1_ELEMS], w2aL0A[dOff + 2U * WS1_ELEMS],
                   l0bRe[loc * WS1_ELEMS], l0bIm[loc * WS1_ELEMS]);
    }
    if (numCg > 2U) {
      SetFlag<HardEvent::M_MTE1>(6);
    }
    for (uint32_t cg = 1U; cg < numCg; ++cg) {
      const int32_t slot     = static_cast<int32_t>(cg & 1U);
      const uint32_t bufBase = static_cast<uint32_t>(slot) * (CG_STEP * W2A_STRIDE);
      if (cg >= 2U) {
        WaitFlag<HardEvent::M_MTE1>(6U + slot);
      }
      for (uint32_t loc = 0U; loc < CG_STEP; ++loc) {
        const uint32_t qLoc = cg * CG_STEP + loc;
        const uint32_t sOff = (qStart + qLoc) * W2A_STRIDE;
        const uint32_t dOff = bufBase + loc * W2A_STRIDE;
        LoadWL0ATrans<S1>(w2aL0A[dOff],                  w2aAllL1[sOff]);
        LoadWL0ATrans<S1>(w2aL0A[dOff + WS1_ELEMS],      w2aAllL1[sOff + 2U * WS1_ELEMS]);
        LoadWL0ATrans<S1>(w2aL0A[dOff + 2U * WS1_ELEMS], w2aAllL1[sOff + WS1_ELEMS]);
      }
      SetFlag<HardEvent::MTE1_M>(slot);
      WaitFlag<HardEvent::MTE1_M>(slot);
      for (uint32_t loc = 0U; loc < CG_STEP; ++loc) {
        const uint32_t qLoc = cg * CG_STEP + loc;
        const uint32_t dOff = bufBase + loc * W2A_STRIDE;
        ComplexMmadRaw<S1, S1>(cRe[qLoc * WS1_ELEMS], cIm[qLoc * WS1_ELEMS],
                     w2aL0A[dOff], w2aL0A[dOff + WS1_ELEMS], w2aL0A[dOff + 2U * WS1_ELEMS],
                     l0bRe[qLoc * WS1_ELEMS], l0bIm[qLoc * WS1_ELEMS]);
      }
      if (cg + 2U < numCg) {
        SetFlag<HardEvent::M_MTE1>(6U + slot);
      }
    }
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    Fixpipe<half, float, CFG_NZ>(midReL1, cRe, fpL1);
    Fixpipe<half, float, CFG_NZ>(midImL1, cIm, fpL1);
    SetFlag<HardEvent::FIX_MTE1>(3);
    WaitFlag<HardEvent::FIX_MTE1>(3);

    const uint32_t pBase = pIdx * W2A_STRIDE;
    LoadWL0ATrans<S1>(w2aL0A[0],              w2aAllL1[pBase]);
    LoadWL0ATrans<S1>(w2aL0A[WS1_ELEMS],      w2aAllL1[pBase + 2U * WS1_ELEMS]);
    LoadWL0ATrans<S1>(w2aL0A[2U * WS1_ELEMS], w2aAllL1[pBase + WS1_ELEMS]);
    PermuteMidL1ToL0B<S1, S1>(l0bRe, midReL1, qCur);
    PermuteMidL1ToL0B<S1, S1>(l0bIm, midImL1, qCur);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);

    ComplexMmad<S1>(cRe, cIm, w2aL0A[0], w2aL0A[WS1_ELEMS], w2aL0A[2U * WS1_ELEMS], l0bRe, l0bIm, wCur);
    WaitFlag<HardEvent::M_FIX>(0);
    Fixpipe<half, float, CFG_ROW_MAJOR>(outGm[reBase + colOff], cRe, fpGm);
    WaitFlag<HardEvent::M_FIX>(1);
    Fixpipe<half, float, CFG_ROW_MAJOR>(imB[imBase + colOff], cIm, fpGm);
  }

  struct CenterTile {
    uint64_t re, im;
    uint32_t p, q, count;
    bool externalIm;
  };

  __aicore__ inline void LocateCenterTile(CenterTile &tile, uint32_t t, uint32_t group,
    uint32_t fullWaves, bool tail, uint32_t pairs, uint32_t blocks, uint32_t batches) {
    uint32_t pair;
    bool halfTile;
    ResolveSweep2Tile(t, group, fullWaves, tail, pairs, blocks, pair, tile.p, tile.q, halfTile);
    tile.count = halfTile ? Q_TAIL : Q_FULL;
    const uint64_t off = static_cast<uint64_t>(tile.p) * I_STRIDE;
    tile.re = 2U * pair * PLANE + off;
    tile.externalIm = 2U * pair + 1U >= batches;
    tile.im = tile.externalIm ? off : tile.re + PLANE;
  }

  // Two batch pairs use the same eight q matrices. Interleave their columns
  // in the p product so a 64-column q product handles both pairs.
  template <bool FILTERED>
  __aicore__ inline void ReadCenterTile(const CenterTile &tile, bool dual, const LocalTensor<half> &xr,
    const LocalTensor<half> &xi, const GlobalTensor<half> &out, const GlobalTensor<half> &ws) {
    const uint32_t col = tile.q * S1;
    const uint64_t re = tile.re + col, im = tile.im + col;
    if (!dual || tile.count != 16U) {
      IssueTwoAxisNd2Nz<FILTERED>(tile.count, M, xr, xi, out, re, tile.externalIm ? ws : out, im);
    } else if constexpr (FILTERED) {
      const DataCopyParams stripe{32, 16, (M - 256U) / 16U, 0};
      for (uint32_t box = 0; box < 4U; ++box)
        DataCopy(xr[box * 8192U], out[re + box * PLANE], stripe);
    } else {
      Nd2NzParams nd{};
      nd.ndNum = 1; nd.nValue = 32; nd.dValue = 256; nd.srcDValue = M;
      nd.dstNzC0Stride = 64;
      nd.dstNzNStride = 1;
      for (uint32_t pair = 0; pair < 2U; ++pair) {
        DataCopy(xr[pair * 512U], out[re + pair * 2U * PLANE], nd);
        DataCopy(xi[pair * 512U], out[im + pair * 2U * PLANE], nd);
      }
    }
  }

  __aicore__ inline void ForwardBatchPair(const CenterTile &tile, uint16_t flag, const GlobalTensor<half> &out,
    const LocalTensor<half> &xr, const LocalTensor<half> &xi, const LocalTensor<half> &mid,
    const LocalTensor<half> &w, const LocalTensor<half> &a, const LocalTensor<half> &b, const LocalTensor<float> &c) {
    LoadCenterWeight<false>(a[28672U], w[tile.p * 4096U]);
    LoadBL0B<32>(b, xr, 512); LoadBL0B<32>(b[16384U], xi, 512);
    SetFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::MTE1_M>(0);
    MmadParams mm{};
    mm.m = 32; mm.k = 64; mm.n = 512; mm.cmatrixInitVal = true; mm.unitFlag = 3;
    FixpipeParamsV220 fp{};
    fp.mSize = 128; fp.nSize = 128; fp.srcStride = 128; fp.dstStride = 256;
    fp.quantPre = QuantMode_t::F322F16; fp.ndNum = 1; fp.unitFlag = 3;
    for (uint32_t z = 0; z < 2U; ++z) {
      auto cc = c[z * 16384U];
      Mmad(cc, a[28672U + z * 2048U], b, mm);
      Fixpipe<half, float, CFG_NZ>(mid[z * 2048U], cc, fp);
    }
    LoadData2DParams ld{};
    ld.repeatTimes = 64; ld.srcStride = 1;
    LoadData(a, w[tile.q * 4096U], ld);
    SetFlag<HardEvent::FIX_MTE1>(3);
    WaitFlag<HardEvent::FIX_MTE1>(3);
    ld.repeatTimes = 128;
    LoadData(b, mid, ld);
    SetFlag<HardEvent::MTE1_M>(0);
    ld.repeatTimes = 64;
    LoadData(a[16384U], w[(tile.q + 4U) * 4096U], ld);
    SetFlag<HardEvent::MTE1_M>(1);
    WaitFlag<HardEvent::MTE1_M>(0);
    mm.m = 64; mm.n = 64;
    const uint64_t off = tile.re + tile.q * S1;
    for (uint32_t box = 0; box < 4U; ++box) {
      if (box == 2U) WaitFlag<HardEvent::MTE1_M>(1);
      for (uint32_t i = 2U * box; i < 2U * box + 2U; ++i)
        Mmad(c[i * 4096U], a[i * 4096U], b[i * 4096U], mm);
      StoreCenterSpectrum(out[off + box * PLANE], c[box * 8192U], 256U, 3);
    }
    CrossCoreSetFlag<2, PIPE_FIX>(flag);
  }

  __aicore__ inline void InverseBatchPair(const CenterTile &tile, const GlobalTensor<half> &out,
    const LocalTensor<half> &in, const LocalTensor<half> &mid, const LocalTensor<half> &w,
    const LocalTensor<half> &a, const LocalTensor<half> &b, const LocalTensor<float> &c) {
    LoadData2DParams ld{};
    ld.repeatTimes = 64; ld.srcStride = 1; ld.ifTranspose = true;
    MmadParams mm{};
    mm.m = 64; mm.n = 64; mm.k = 64; mm.cmatrixInitVal = true; mm.unitFlag = 3;
    for (uint32_t bank = 0; bank < 2U; ++bank) {
      LoadData(a[bank * 16384U], in[bank * 16384U], ld);
      LoadData(b[bank * 16384U], w[(tile.q + 4U * bank) * 4096U], ld);
      SetFlag<HardEvent::MTE1_M>(bank);
      WaitFlag<HardEvent::MTE1_M>(bank);
      for (uint32_t i = 4U * bank; i < 4U * bank + 4U; ++i)
        Mmad(c[i * 4096U], a[i * 4096U], b[i * 4096U], mm);
      if (!bank) SetFlag<HardEvent::M_MTE1>(5);
    }
    FixpipeParamsV220 fp{};
    fp.mSize = 128; fp.nSize = 128; fp.srcStride = 256; fp.dstStride = 128;
    fp.quantPre = QuantMode_t::F322F16; fp.ndNum = 1; fp.unitFlag = 3;
    Fixpipe<half, float, CFG_NZ>(mid, c, fp);
    Fixpipe<half, float, CFG_NZ>(mid[16384U], c[2048U], fp);
    WaitFlag<HardEvent::M_MTE1>(5);
    LoadCenterWeight<true>(a, w[tile.p * 4096U]);
    SetFlag<HardEvent::FIX_MTE1>(3); WaitFlag<HardEvent::FIX_MTE1>(3);
    ld.repeatTimes = 16; ld.srcStride = 4; ld.dstGap = 0;
    fp.mSize = 32; fp.nSize = 256; fp.srcStride = 64; fp.dstStride = M;
    mm.n = 256;
    const uint64_t off = tile.re + tile.q * S1;
    for (uint32_t pair = 0; pair < 2U; ++pair) {
      auto bb = b[pair * 16384U];
      auto cc = c[pair * 16384U];
      for (uint32_t z = 0; z < 2U; ++z)
        for (uint32_t hi = 0; hi < 2U; ++hi)
          LoadData(bb[(z * 2U + hi) * 4096U], mid[z * 16384U + (pair * 2U + hi) * 256U], ld);
      SetFlag<HardEvent::MTE1_M>(pair);
      WaitFlag<HardEvent::MTE1_M>(pair);
      Mmad(cc, a, bb, mm);
      FixpipeGmRmRaw(out[off + 2U * pair * PLANE], cc, 32, 256, M, 64, 3);
      FixpipeGmRmRaw(out[off + (2U * pair + 1U) * PLANE], cc[512U], 32, 256, M, 64, 3);
    }
  }

  template <uint32_t PAIRS = 0U>
  __aicore__ inline void CubeCenterSweep2(
    const GlobalTensor<half> &outGm, const GlobalTensor<half> &wsGm,
    uint32_t group, uint32_t batches, uint32_t runtimePairs, uint32_t blocks,
    const LocalTensor<half> &w2aAllL1,
    const LocalTensor<half> &l1Re, const LocalTensor<half> &l1Im,
    const LocalTensor<half> &midReL1, const LocalTensor<half> &midImL1,
    const LocalTensor<half> &w2aL0A,
    const LocalTensor<half> &l0bRe, const LocalTensor<half> &l0bIm,
    const LocalTensor<float> &cRe, const LocalTensor<float> &cIm,
    const LocalTensor<half> &wS2Re, const LocalTensor<half> &wS2PosIm, const LocalTensor<half> &wS2NegIm) {
    const uint32_t B = PAIRS ? 2U * PAIRS : batches;
    const uint32_t numPairs = PAIRS ? PAIRS : runtimePairs;
    LocalTensor<half> wp0 = w2aL0A[0];
    LocalTensor<half> wp1 = w2aL0A[WS1_ELEMS];
    LocalTensor<half> wp2 = w2aL0A[2U * WS1_ELEMS];
    LocalTensor<half> wp3 = w2aL0A[3U * WS1_ELEMS];
    LocalTensor<half> wp4 = w2aL0A[4U * WS1_ELEMS];
    LocalTensor<half> wp5 = w2aL0A[5U * WS1_ELEMS];

    if constexpr (!BH_ONE) {
      for (uint32_t pair = 0U; pair < numPairs; ++pair) {
        const bool imWs = (2U * pair + 1U >= B);
        const GlobalTensor<half> &imB = imWs ? wsGm : outGm;
        if constexpr (R == 16U) {
          if (group < 16U) {
            const uint64_t pOff  = static_cast<uint64_t>(group) * I_STRIDE;
            const uint64_t reOff = static_cast<uint64_t>(2U * pair) * PLANE + pOff;
            const uint64_t imOff = imWs ? pOff : (reOff + PLANE);
            RunSweep2FwdOne<false>(R, 0U, 0U, reOff, imOff, 0U, outGm, imB, w2aAllL1,
                         l1Re, l1Im, midReL1, midImL1, wp0, wp1, wp2,
                         l0bRe, l0bIm, cRe, cIm, wS2Re, wS2PosIm, wS2NegIm);
          }
          SyncAll<false>();
          SyncAll<false>();
          if (group < 16U) {
            const uint64_t pOff  = static_cast<uint64_t>(group) * I_STRIDE;
            const uint64_t reOff = static_cast<uint64_t>(2U * pair) * PLANE + pOff;
            const uint64_t imOff = imWs ? pOff : (reOff + PLANE);
            RunSweep2InvOne<false>(R, 0U, 0U, reOff, imOff, 0U, outGm, imB, w2aAllL1,
                         l1Re, l1Im, midReL1, midImL1, wp3, wp4, wp5,
                         l0bRe, l0bIm, cRe, cIm, wS2Re, wS2PosIm, wS2NegIm);
          }
        } else {
          for (uint32_t p = group; p < R; p += blocks) {
            const uint64_t pOff  = static_cast<uint64_t>(p) * I_STRIDE;
            const uint64_t reOff = static_cast<uint64_t>(2U * pair) * PLANE + pOff;
            const uint64_t imOff = imWs ? pOff : (reOff + PLANE);
            RunSweep2FwdOne<false>(R, 0U, p, reOff, imOff, 0U, outGm, imB, w2aAllL1,
                         l1Re, l1Im, midReL1, midImL1, wp0, wp1, wp2,
                         l0bRe, l0bIm, cRe, cIm, wS2Re, wS2PosIm, wS2NegIm);
          }
          SyncAll<false>();
          SyncAll<false>();
          for (uint32_t p = group; p < R; p += blocks) {
            const uint64_t pOff  = static_cast<uint64_t>(p) * I_STRIDE;
            const uint64_t reOff = static_cast<uint64_t>(2U * pair) * PLANE + pOff;
            const uint64_t imOff = imWs ? pOff : (reOff + PLANE);
            RunSweep2InvOne<false>(R, 0U, p, reOff, imOff, 0U, outGm, imB, w2aAllL1,
                         l1Re, l1Im, midReL1, midImL1, wp3, wp4, wp5,
                         l0bRe, l0bIm, cRe, cIm, wS2Re, wS2PosIm, wS2NegIm);
          }
        }
        if (pair + 1U < numPairs) {
          SyncAll<false>();
        }
      }
      return;
    }

    constexpr uint32_t SW2_TILES_PER_PAIR = SPLIT_SW2_P ? 64U : R;
    uint32_t K = 0U, fullWaves = 0U;
    bool hasHalfTail = false;
    GetSchedule(SW2_TILES_PER_PAIR, ALLOW_HALF_TAIL, group, numPairs, blocks, K, fullWaves, hasHalfTail);
    if (K == 0U) {
      return;
    }

    if constexpr (TWO_AXIS) {
      set_nd_para(1ULL);
      LocalTensor<half> invRe = l1Re[65536U];
      LocalTensor<half> invIm = l1Re[81920U];
      // Two forward input slots surround the intermediate and filtered-input buffers in L1.
      constexpr uint32_t fwdSlotStride = 6U * 16384U;
      CenterTile tiles[3];
      LocateCenterTile(tiles[0], 0, group, fullWaves, hasHalfTail, numPairs, blocks, B);
      const bool dual = !SPLIT_SW2_P && (numPairs & 1U) == 0U;
      ReadCenterTile<false>(tiles[0], dual, l1Re, l1Im, outGm, wsGm);
      SetFlag<HardEvent::MTE2_MTE1>(6);
      SetFlag<HardEvent::M_MTE1>(4);
      for (uint32_t t = 0; t <= K; ++t) {
        if (t + 1U < K) {
          CenterTile &next = tiles[(t + 1U) % 3U];
          LocateCenterTile(next, t + 1U, group, fullWaves, hasHalfTail, numPairs, blocks, B);
          const uint32_t nextBank = (t + 1U) & 1U;
          if (t) WaitFlag<HardEvent::MTE1_MTE2>(6U + nextBank);
          ReadCenterTile<false>(next, dual, l1Re[nextBank * fwdSlotStride], l1Im[nextBank * fwdSlotStride], outGm, wsGm);
          SetFlag<HardEvent::MTE2_MTE1>(6U + nextBank);
        }
        if (t < K) {
          const CenterTile &cur = tiles[t % 3U];
          WaitFlag<HardEvent::M_MTE1>(4);
          const uint32_t bank = t & 1U;
          WaitFlag<HardEvent::MTE2_MTE1>(6U + bank);
          if (dual && cur.count == 16U)
            ForwardBatchPair(cur, bank * 2U, outGm, l1Re[bank * fwdSlotStride], l1Im[bank * fwdSlotStride],
                     midReL1, w2aAllL1, w2aL0A, l0bRe, cRe);
          else RunSweep2FwdTwoAxis<true>(cur.count, (t % 2U) * 2U, cur.p, cur.re, cur.im, cur.q,
                       outGm, cur.externalIm ? wsGm : outGm, w2aAllL1,
                       l1Re[bank * fwdSlotStride], l1Im[bank * fwdSlotStride], midReL1, midImL1, w2aL0A, l0bRe, l0bIm, cRe, cIm);
          if (t + 2U < K) SetFlag<HardEvent::MTE1_MTE2>(6U + bank);
          SetFlag<HardEvent::M_MTE1>(4);
        }
        if (t > 0U) {
          const CenterTile &prev = tiles[(t - 1U) % 3U];
          CrossCoreWaitFlag<2>(((t - 1U) % 2U) * 2U + 1U);
          if (t > 1U) WaitFlag<HardEvent::MTE1_MTE2>(5);
          ReadCenterTile<true>(prev, dual, invRe, invIm, outGm, wsGm);
          SetFlag<HardEvent::MTE2_MTE1>(5);
          WaitFlag<HardEvent::M_MTE1>(4);
          WaitFlag<HardEvent::MTE2_MTE1>(5);
          if (dual && prev.count == 16U)
            InverseBatchPair(prev, outGm, invRe, midReL1, w2aAllL1, w2aL0A, l0bRe, cRe);
          else RunSweep2InvTwoAxis(prev.count, prev.p, prev.re, prev.im, prev.q, outGm,
                    prev.externalIm ? wsGm : outGm, w2aAllL1, invRe, invIm,
                    midReL1, midImL1, w2aL0A, l0bRe, l0bIm, cRe, cIm);
          if (t < K) SetFlag<HardEvent::MTE1_MTE2>(5);
          SetFlag<HardEvent::M_MTE1>(4);
        }
      }
      WaitFlag<HardEvent::M_MTE1>(4);
      return;
    }

    uint32_t curPair = 0U, curP = 0U, curQStart = 0U;
    bool curHalf = false;
    ResolveSweep2Tile(0U, group, fullWaves, hasHalfTail, numPairs, blocks, curPair, curP, curQStart, curHalf);
    uint64_t curPBase  = static_cast<uint64_t>(curP) * I_STRIDE;
    uint64_t curReBase = static_cast<uint64_t>(2U * curPair) * PLANE + curPBase;
    bool curWs         = (2U * curPair + 1U >= B);
    const GlobalTensor<half> *curImB = curWs ? &wsGm : &outGm;
    uint64_t curImBase = curWs ? curPBase : (curReBase + PLANE);

    uint32_t prevP = curP, prevQStart = curQStart;
    bool prevHalf = curHalf;
    uint64_t prevReBase = curReBase, prevImBase = curImBase;
    const GlobalTensor<half> *prevImB = curImB;

    RunSweep2FwdOne<true>(prevHalf ? Q_TAIL : Q_FULL, 0U, prevP, prevReBase, prevImBase, prevQStart,
                outGm, *prevImB, w2aAllL1, l1Re, l1Im, midReL1, midImL1,
                wp0, wp1, wp2, l0bRe, l0bIm, cRe, cIm, wS2Re, wS2PosIm, wS2NegIm);

    for (uint32_t t = 1U; t < K; ++t) {
      ResolveSweep2Tile(t, group, fullWaves, hasHalfTail, numPairs, blocks, curPair, curP, curQStart, curHalf);
      curPBase  = static_cast<uint64_t>(curP) * I_STRIDE;
      curReBase = static_cast<uint64_t>(2U * curPair) * PLANE + curPBase;
      curWs     = (2U * curPair + 1U >= B);
      curImB    = curWs ? &wsGm : &outGm;
      curImBase = curWs ? curPBase : (curReBase + PLANE);

      const uint16_t curSetF   = (t & 1U) ? 2U : 0U;
      const uint16_t prevWaitF = ((t - 1U) & 1U) ? 3U : 1U;

      RunSweep2FwdOne<true>(curHalf ? Q_TAIL : Q_FULL, curSetF, curP, curReBase, curImBase, curQStart,
                  outGm, *curImB, w2aAllL1, l1Re, l1Im, midReL1, midImL1,
                  wp0, wp1, wp2, l0bRe, l0bIm, cRe, cIm, wS2Re, wS2PosIm, wS2NegIm);
      RunSweep2InvOne<true>(prevHalf ? Q_TAIL : Q_FULL, prevWaitF, prevP, prevReBase, prevImBase, prevQStart,
                  outGm, *prevImB, w2aAllL1, l1Re, l1Im, midReL1, midImL1,
                  wp3, wp4, wp5, l0bRe, l0bIm, cRe, cIm, wS2Re, wS2PosIm, wS2NegIm);

      prevP = curP; prevQStart = curQStart; prevHalf = curHalf;
      prevReBase = curReBase; prevImB = curImB; prevImBase = curImBase;
    }

    const uint16_t lastWaitF = ((K - 1U) & 1U) ? 3U : 1U;
    RunSweep2InvOne<true>(prevHalf ? Q_TAIL : Q_FULL, lastWaitF, prevP, prevReBase, prevImBase, prevQStart,
                outGm, *prevImB, w2aAllL1, l1Re, l1Im, midReL1, midImL1,
                wp3, wp4, wp5, l0bRe, l0bIm, cRe, cIm, wS2Re, wS2PosIm, wS2NegIm);
  }

  // The outer y radix occupies exactly R real channels, including DC and Nyquist.
  // The DC and Nyquist channels each exchange one real Hartley spectrum.
  __aicore__ inline void ReadRealX(const LocalTensor<half> &dst, const GlobalTensor<half> &src, bool edge) {
    Nd2NzParams nd{};
    nd.ndNum = edge ? 1 : 2; nd.nValue = S1 * R; nd.dValue = S2; nd.srcDValue = S2;
    nd.srcNdMatrixStride = I_STRIDE; nd.dstNzC0Stride = S1 * R;
    nd.dstNzNStride = 1; nd.dstNzMatrixStride = I_STRIDE;
    DataCopy(dst, src, nd);
  }

  template <bool INVERSE>
  __aicore__ inline void RealY(const GlobalTensor<half> &src, const GlobalTensor<half> &dst,
    uint32_t group, const LocalTensor<half> &stage0, const LocalTensor<half> &stage1, const LocalTensor<half> &b0,
    const LocalTensor<half> &weight, const LocalTensor<float> &acc, const GlobalTensor<half> &table,
    const LocalTensor<half> &pWeight, const LocalTensor<half> &w) {
    // 64 stripes of 256 cols per plane across 9 cores (7 or 8 stripes per plane; max 15 total).
    const uint32_t s0 = (group == 0U) ? 0U : (group * 7U + 1U);
    const uint32_t n0 = (group == 0U) ? 8U : 7U;
    const uint32_t g1 = 8U - group;
    const uint32_t s1 = (g1 == 0U) ? 0U : (g1 * 7U + 1U);
    const uint32_t n1 = (g1 == 0U) ? 8U : 7U;
    const uint32_t cols0 = n0 * 256U, cols1 = n1 * 256U;
    const uint64_t off0 = static_cast<uint64_t>(s0) * 256ULL;
    const uint64_t off1 = PLANE + static_cast<uint64_t>(s1) * 256ULL;
    Nd2NzParams nd0{};
    nd0.ndNum = 1; nd0.nValue = R; nd0.dValue = static_cast<uint16_t>(cols0); nd0.srcDValue = I_STRIDE;
    nd0.dstNzC0Stride = R; nd0.dstNzNStride = 1;
    Nd2NzParams nd1 = nd0;
    nd1.dValue = static_cast<uint16_t>(cols1);
    DataCopy(stage0, src[off0], nd0);
    SetFlag<HardEvent::MTE2_MTE1>(0);
    DataCopy(stage1, src[off1], nd1);
    SetFlag<HardEvent::MTE2_MTE1>(1);
    if constexpr (!INVERSE) {
      WaitFlag<HardEvent::MTE2_MTE1>(4);
      LoadData2DParams ld{};
      ld.repeatTimes = 10; ld.srcStride = 1;
      LoadData(weight, pWeight[4096U], ld);
      DataCopy(pWeight, table[R * 4096U + 18U * WR_ELEMS + group * 4096U], 4096U);
      if (group == 0U || group == R / 2U) {
        const DataCopyParams topRows{R, 128, 128, 0};
        DataCopy(w, table, topRows);
      } else {
        DataCopy(w, table, 9U * 4096U);
      }
      SetFlag<HardEvent::MTE2_MTE1>(6);
    }
    set_nd_para(1ULL);
    MmadParams mm{};
    mm.m = R; mm.k = R; mm.n = static_cast<uint16_t>(cols0); mm.cmatrixInitVal = true; mm.unitFlag = 3;
    WaitFlag<HardEvent::MTE2_MTE1>(0);
    LoadBL0B<R>(b0, stage0, cols0);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    Mmad(acc, weight[INVERSE ? WR_ELEMS : 0U], b0, mm);
    SetFlag<HardEvent::M_MTE1>(4);
    FixpipeGmRmRaw(dst[off0], acc, R, static_cast<uint16_t>(cols0), I_STRIDE, R, 3);

    WaitFlag<HardEvent::MTE2_MTE1>(1);
    WaitFlag<HardEvent::M_MTE1>(4);
    LoadBL0B<R>(b0, stage1, cols1);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    mm.n = static_cast<uint16_t>(cols1);
    Mmad(acc, weight[INVERSE ? WR_ELEMS : 0U], b0, mm);
    SetFlag<HardEvent::M_MTE1>(4);
    FixpipeGmRmRaw(dst[off1], acc, R, static_cast<uint16_t>(cols1), I_STRIDE, R, 3);
    WaitFlag<HardEvent::M_MTE1>(4);
  }

  template <uint32_t ROWS, uint32_t GROUPS>
  __aicore__ inline void RealPairToL1(const LocalTensor<half> &dst, const LocalTensor<float> &c, uint8_t unit = 0) {
    FixpipeL1NzRaw(dst, c, static_cast<uint16_t>(2U * ROWS), static_cast<uint16_t>(GROUPS * S2),
                   2U * ROWS, static_cast<uint16_t>(2U * ROWS), unit);
    SetFlag<HardEvent::FIX_MTE1>(3);
    WaitFlag<HardEvent::FIX_MTE1>(3);
  }

  __aicore__ inline void RealX(bool inverse, bool edge,
    const GlobalTensor<half> &re, const GlobalTensor<half> &im, const LocalTensor<half> &xr,
    const LocalTensor<half> &xi, const LocalTensor<half> &weight, const LocalTensor<half> &b,
    const LocalTensor<float> &c) {
    constexpr uint32_t W = S1 * S2;
    if (inverse) {
      // Single LoadData3D with channelSize=64 (a_hi, b_blk) and filterW=16 (a_lo): ZERO filterW=32!
      LoadData3DParamsV2<half> gather{};
      gather.l1H = R; gather.l1W = 32; gather.channelSize = 64;
      gather.mExtension = 2U * R; gather.kExtension = S1 * S2;
      gather.filterW = 16; gather.dilationFilterW = 2;
      LoadData(b, xr, gather);
    } else {
      LoadBL0B<R>(b, xr, W);
      if (!edge) LoadBL0B<R>(b[R * W], xi, W);
    }
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    MmadParams mm{};
    mm.m = inverse && edge ? R : 2U * R; mm.k = !inverse && edge ? R : 2U * R;
    mm.n = W; mm.cmatrixInitVal = true;
    mm.unitFlag = inverse ? 0 : 3;
    Mmad(c, weight[inverse ? 4U * WR_ELEMS : 0U], b, mm);
    SetFlag<HardEvent::M_MTE1>(4);
    if (!inverse) {
      RealPairToL1<R, S1>(xr, c, 3);
      WaitFlag<HardEvent::M_MTE1>(4);
    } else {
      SetFlag<HardEvent::M_FIX>(0);
      WaitFlag<HardEvent::M_FIX>(0);
      set_nd_para((static_cast<uint64_t>(M) << 32) | (static_cast<uint64_t>(mm.m / 16U) << 16) | 16ULL);
      const uint16_t srcS = static_cast<uint16_t>(16U * mm.m);
      const uint32_t hiOff = mm.m * 512U;
      FixpipeGmRmRaw(re,          c[0],          R, S2, S2, srcS, 0);
      FixpipeGmRmRaw(re[16U * M], c[hiOff],      R, S2, S2, srcS, 0);
      if (!edge) {
        FixpipeGmRmRaw(im,          c[R * 16U],         R, S2, S2, srcS, 0);
        FixpipeGmRmRaw(im[16U * M], c[hiOff + R * 16U], R, S2, S2, srcS, 0);
      }
      WaitFlag<HardEvent::M_MTE1>(4);
    }
  }

  __aicore__ inline void RealCenterEdgeFwd(const GlobalTensor<half> &mail, const LocalTensor<half> &weights,
    const LocalTensor<half> &xr, const LocalTensor<half> &mid, const LocalTensor<half> &a,
    const LocalTensor<half> &b, const LocalTensor<float> &c, uint16_t flagBase) {
    constexpr uint32_t width = R * S2;
    constexpr uint32_t count = R / 2U;
    constexpr uint32_t samples = 1024U, coeffs = 2048U;
    LoadData3DParamsV2<half> gather{};
    gather.l1H = S1; gather.l1W = 2U * R; gather.channelSize = S2;
    gather.mExtension = 2U * S1; gather.kExtension = width;
    gather.filterW = R; gather.dilationFilterW = 2;
    LoadData(b, xr, gather);
    MmadParams pm{};
    pm.m = 64; pm.k = 64; pm.n = width; pm.cmatrixInitVal = true; pm.unitFlag = 3;
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    Mmad(c, a, b, pm);
    SetFlag<HardEvent::M_MTE1>(4);
    FixpipeL1NzRaw(mid, c, 64, width, 64, 64, 3);
    SetFlag<HardEvent::FIX_MTE1>(3);
    WaitFlag<HardEvent::FIX_MTE1>(3);
    WaitFlag<HardEvent::M_MTE1>(4);

    LoadData2DParams tiles{};
    tiles.repeatTimes = R; tiles.srcStride = 4; tiles.dstGap = 7;
    for (uint32_t part = 0; part < 2U; ++part)
      for (uint32_t hi = 0; hi < 2U; ++hi)
        for (uint32_t n = 0; n < 2U; ++n)
          LoadData(b[(part * 4U + hi * 2U + n) * 256U],
               mid[(hi * R * 4U + part * 2U + n) * 256U], tiles);

    MmadParams qm{};
    qm.unitFlag = 3;
    qm.m = 32; qm.k = 64; qm.n = 32; qm.cmatrixInitVal = true;
    LoadData2DParams wt{};
    wt.repeatTimes = count * coeffs / 256U; wt.srcStride = 1;
    for (uint32_t halfQ = 0; halfQ < 2U; ++halfQ) {
      const uint32_t first = halfQ * count;
      LoadData(a[first * coeffs], weights[first * coeffs], wt);
      SetFlag<HardEvent::MTE1_M>(0);
      WaitFlag<HardEvent::MTE1_M>(0);
      for (uint32_t i = 0; i < count; ++i) {
        Mmad(c[(first + i) * samples], a[(first + i) * coeffs], b[(first + i) * 2048U], qm);
      }
      FixpipeGmNzRaw(mail[first * samples], c[first * samples], 32, count * samples / 32U, 32, 32, 3);
      CrossCoreSetFlag<2, PIPE_FIX>(flagBase + 2U * halfQ);
    }
    SetFlag<HardEvent::M_MTE1>(4);
    WaitFlag<HardEvent::M_MTE1>(4);
  }

  __aicore__ inline void RealCenterEdgeInv(const GlobalTensor<half> &mail, const LocalTensor<half> &weights,
    const LocalTensor<half> &pWeight, const LocalTensor<half> &outer, const LocalTensor<half> &xr,
    const LocalTensor<half> &mid, const LocalTensor<half> &a, const LocalTensor<half> &b,
    const LocalTensor<float> &c, uint16_t flagBase, bool loadOuter, bool waitFixM = false) {
    constexpr uint32_t width = R * S2;
    constexpr uint32_t count = R / 2U;
    constexpr uint32_t samples = 1024U, coeffs = 2048U;
    if (loadOuter) {
      LoadData2DParams outerLd{};
      outerLd.repeatTimes = 10; outerLd.srcStride = 1;
      LoadData(a[24576U], outer, outerLd);
    }
    MmadParams qm{};
    qm.unitFlag = 3;
    qm.m = 32; qm.k = 32; qm.n = 64; qm.cmatrixInitVal = true;
    LoadData2DParams wt{};
    wt.repeatTimes = R * coeffs / 256U; wt.srcStride = 1; wt.ifTranspose = true;
    LoadData(b, weights, wt);
    LoadData2DParams data{};
    data.repeatTimes = count * samples / 256U; data.srcStride = 1; data.ifTranspose = true;
    for (uint32_t halfQ = 0; halfQ < 2U; ++halfQ) {
      const uint32_t first = halfQ * count;
      CrossCoreWaitFlag<2>(flagBase + 2U * halfQ + 1U);
      DataCopy(xr[first * samples], mail[first * samples], count * samples);
      SetFlag<HardEvent::MTE2_MTE1>(0);
      WaitFlag<HardEvent::MTE2_MTE1>(0);
      LoadData(a[first * samples], xr[first * samples], data);
      SetFlag<HardEvent::MTE1_M>(0);
      WaitFlag<HardEvent::MTE1_M>(0);
      if (waitFixM && halfQ == 0U) {
        WaitFlag<HardEvent::FIX_M>(0);
      }
      for (uint32_t i = 0; i < count; ++i)
        Mmad(c[(first + i) * 2048U], a[(first + i) * samples], b[(first + i) * coeffs], qm);
      FixpipeL1NzRaw(mid[first * 2048U], c[first * 2048U], 32, count * 64U, 32, 32, 3);
    }
    SetFlag<HardEvent::M_MTE1>(4);
    WaitFlag<HardEvent::M_MTE1>(4);
    SetFlag<HardEvent::FIX_MTE1>(3);
    WaitFlag<HardEvent::FIX_MTE1>(3);
    LoadCenterWeight<true>(a, pWeight);
    LoadData2DParams tiles{};
    tiles.repeatTimes = R; tiles.srcStride = 8; tiles.dstGap = 0; tiles.ifTranspose = true;
    for (uint32_t part = 0; part < 2U; ++part)
      for (uint32_t k = 0; k < 2U; ++k)
        for (uint32_t hi = 0; hi < 2U; ++hi)
          LoadData(b[((part * 2U + k) * 2U + hi) * R * 256U],
               mid[(part * 4U + hi * 2U + k) * 256U], tiles);
    MmadParams pm{};
    pm.m = 64; pm.k = 64; pm.n = width; pm.cmatrixInitVal = true; pm.unitFlag = 0;
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    Mmad(c, a, b, pm);
    SetFlag<HardEvent::M_MTE1>(4);
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    FixpipeL1NzRaw(xr[0],     c[0],   32, width, 32, 64, 0);
    FixpipeL1NzRaw(xr[16384], c[512], 32, width, 32, 64, 0);
    SetFlag<HardEvent::FIX_MTE1>(3);
    WaitFlag<HardEvent::FIX_MTE1>(3);
    WaitFlag<HardEvent::M_MTE1>(4);
  }

  __aicore__ inline void RealCenterPairedFwd(const GlobalTensor<half> &mail, const LocalTensor<half> &w,
    const LocalTensor<half> &xr, const LocalTensor<half> &mid, const LocalTensor<half> &a,
    const LocalTensor<half> &b, const LocalTensor<float> &c, uint16_t flagBase, bool preloadInvW) {
    constexpr uint32_t width = R * S2;
    LoadData3DParamsV2<half> gather{};
    gather.l1H = S1; gather.l1W = 2U * R; gather.channelSize = S2;
    gather.mExtension = 2U * S1; gather.kExtension = width;
    gather.filterW = R; gather.dilationFilterW = 2;
    LoadData(b, xr, gather);
    MmadParams pm{};
    pm.m = 64; pm.k = 64; pm.n = width; pm.cmatrixInitVal = true; pm.unitFlag = 3;
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    Mmad(c, a, b, pm);
    SetFlag<HardEvent::M_MTE1>(4);
    LoadData2DParams tail{};
    tail.repeatTimes = 16; tail.srcStride = 1;
    LoadData(a[6U * 4096U], w[6U * 4096U], tail);
    LoadData(a[7U * 4096U], w[8U * 4096U], tail);
    FixpipeL1NzRaw(mid, c, 64, width, 64, 64, 3);
    SetFlag<HardEvent::FIX_MTE1>(3);
    WaitFlag<HardEvent::FIX_MTE1>(3);
    WaitFlag<HardEvent::M_MTE1>(4);

    LoadData2DParams ld{};
    ld.repeatTimes = 16; ld.srcStride = 1;
    LoadData(a, w, ld);
    for (uint32_t z = 0; z < 2U; ++z) {
      for (uint32_t hi = 0; hi < 2U; ++hi) {
        for (uint32_t k = 0; k < 2U; ++k) {
          for (uint32_t member = 0; member < 2U; ++member) {
            const uint32_t src = hi * R * 4U + member * 4U + (z ^ member) * 2U + k;
            const uint32_t tile = (z * 2U + hi) * 4U + member * 2U + k;
            ld.repeatTimes = 1; ld.srcStride = 1; ld.dstGap = 0;
            LoadData(b[(member * 8U + (z * 2U + hi) * 2U + k) * 256U], mid[src * 256U], ld);
            ld.repeatTimes = 7; ld.srcStride = 8; ld.dstGap = 15;
            LoadData(b[(16U + tile) * 256U], mid[(src + 8U) * 256U], ld);
          }
        }
      }
    }
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    MmadParams qm{};
    qm.m = 64; qm.k = 64; qm.n = 32; qm.cmatrixInitVal = true; qm.unitFlag = 3;
    Mmad(c, a, b, qm);
    Mmad(c[2048U], a[7U * 4096U], b[2048U], qm);
    SetFlag<HardEvent::M_MTE1>(4);
    qm.n = 64;
    for (uint32_t pair = 1; pair < 4U; ++pair)
      Mmad(c[pair * 4096U], a[pair * 4096U], b[pair * 4096U], qm);
    FixpipeGmNzRaw(mail, c, 64, 256, 64, 64, 3);
    CrossCoreSetFlag<2, PIPE_FIX>(flagBase);
    WaitFlag<HardEvent::M_MTE1>(4);
    ld.repeatTimes = 16; ld.srcStride = 1; ld.dstGap = 0;
    LoadData(a[7U * 4096U], w[7U * 4096U], ld);
    SetFlag<HardEvent::MTE1_M>(1);
    if (preloadInvW) {
      SetFlag<HardEvent::M_MTE1>(5);
      WaitFlag<HardEvent::M_MTE1>(5);
      ld.repeatTimes = 64; ld.ifTranspose = true;
      LoadData(b, w, ld);
    }
    for (uint32_t pair = 4; pair < 7U; ++pair)
      Mmad(c[pair * 4096U], a[pair * 4096U], b[pair * 4096U], qm);
    WaitFlag<HardEvent::MTE1_M>(1);
    Mmad(c[7U * 4096U], a[7U * 4096U], b[7U * 4096U], qm);
    FixpipeGmNzRaw(mail[I_STRIDE], c[16384U], 64, 256, 64, 64, 3);
    CrossCoreSetFlag<2, PIPE_FIX>(flagBase + 2U);
    SetFlag<HardEvent::M_MTE1>(4);
    WaitFlag<HardEvent::M_MTE1>(4);
  }

  __aicore__ inline void RealCenterPairedInv(const GlobalTensor<half> &mail, const LocalTensor<half> &w,
    const LocalTensor<half> &pWeight, const LocalTensor<half> &outer, const LocalTensor<half> &xr,
    const LocalTensor<half> &mid, const LocalTensor<half> &a, const LocalTensor<half> &b,
    const LocalTensor<float> &c, uint16_t flagBase, bool w03Preloaded, bool waitFixM = false) {
    constexpr uint32_t width = R * S2;
    LoadData2DParams ld{};
    ld.repeatTimes = 64; ld.srcStride = 1; ld.ifTranspose = true;
    if (!w03Preloaded) LoadData(b, w, ld);
    LoadData(b[16384U], w[16384U], ld);
    CrossCoreWaitFlag<2>(flagBase + 1U);
    DataCopy(xr, mail, I_STRIDE);
    SetFlag<HardEvent::MTE2_MTE1>(0);
    WaitFlag<HardEvent::MTE2_MTE1>(0);
    LoadData(a, xr, ld);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    if (waitFixM) {
      WaitFlag<HardEvent::FIX_M>(0);
    }
    MmadParams qm{};
    qm.m = 32; qm.k = 64; qm.n = 64; qm.cmatrixInitVal = true; qm.unitFlag = 3;
    Mmad(c, a, b, qm);
    SetFlag<HardEvent::M_MTE1>(4);
    qm.m = 64;
    for (uint32_t pair = 1; pair < 4U; ++pair)
      Mmad(c[pair * 4096U], a[pair * 4096U], b[pair * 4096U], qm);
    WaitFlag<HardEvent::M_MTE1>(4);
    ld.repeatTimes = 16;
    LoadData(b, w[8U * 4096U], ld);
    SetFlag<HardEvent::MTE1_M>(1);
    WaitFlag<HardEvent::MTE1_M>(1);
    qm.m = 32;
    Mmad(c[2048U], a[2048U], b, qm);
    FixpipeL1NzRaw(mid, c, 32, 64, 64, 32, 3);
    FixpipeL1NzRaw(mid[512U], c[2048U], 32, 64, 64, 32, 3);
    FixpipeL1NzRaw(mid[4096U], c[4096U], 32, 384, 32, 32, 3);
    CrossCoreWaitFlag<2>(flagBase + 3U);
    DataCopy(xr[I_STRIDE], mail[I_STRIDE], I_STRIDE);
    SetFlag<HardEvent::MTE2_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(4);
    WaitFlag<HardEvent::M_MTE1>(4);
    LoadCenterWeight<true>(a, pWeight);
    WaitFlag<HardEvent::MTE2_MTE1>(0);
    ld.repeatTimes = 64;
    LoadData(a[16384U], xr[16384U], ld);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    qm.m = 64;
    for (uint32_t pair = 4; pair < 8U; ++pair)
      Mmad(c[pair * 4096U], a[pair * 4096U], b[pair * 4096U], qm);
    FixpipeL1NzRaw(mid[16384U], c[16384U], 32, 512, 32, 32, 3);
    SetFlag<HardEvent::M_MTE1>(4);
    WaitFlag<HardEvent::M_MTE1>(4);
    ld.repeatTimes = 10; ld.ifTranspose = false;
    LoadData(a[24576U], outer, ld);
    SetFlag<HardEvent::FIX_MTE1>(3);
    WaitFlag<HardEvent::FIX_MTE1>(3);
    ld.ifTranspose = true;
    for (uint32_t z = 0; z < 2U; ++z) {
      for (uint32_t k = 0; k < 2U; ++k) {
        for (uint32_t hi = 0; hi < 2U; ++hi) {
          for (uint32_t member = 0; member < 2U; ++member) {
            const uint32_t dst = ((z * 2U + k) * 2U + hi) * R + member;
            const uint32_t part = z ^ member;
            ld.repeatTimes = 8; ld.srcStride = 16; ld.dstGap = 1;
            LoadData(b[dst * 256U], mid[((part * 2U + hi) * 4U + member * 2U + k) * 256U], ld);
          }
        }
      }
    }
    MmadParams pm{};
    pm.m = 64; pm.k = 64; pm.n = width; pm.cmatrixInitVal = true; pm.unitFlag = 0;
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    Mmad(c, a, b, pm);
    SetFlag<HardEvent::M_MTE1>(4);
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    FixpipeL1NzRaw(xr[0],     c[0],   32, width, 32, 64, 0);
    FixpipeL1NzRaw(xr[16384], c[512], 32, width, 32, 64, 0);
    SetFlag<HardEvent::FIX_MTE1>(3);
    WaitFlag<HardEvent::FIX_MTE1>(3);
    WaitFlag<HardEvent::M_MTE1>(4);
  }

  __aicore__ __attribute__((noinline)) void RealCube(GM_ADDR field, GM_ADDR out, GM_ADDR tiling, uint32_t group) {
    GlobalTensor<half> fieldGm, outGm, tbl;
    fieldGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(field + BPGM_OFFSET), 2U * PLANE);
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(out), 2U * PLANE);
    tbl.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(tiling) + 16);
    constexpr uint32_t WB = VR_IDX_BASE + VR_IDX_U16;
    constexpr uint32_t TAB = R * 4096U;
    LocalTensor<half> w(TPosition::A1, 0, R * 4096U + 6U * I_STRIDE + 4096U + 10U * WR_ELEMS);
    auto xr = w[R * 4096U], xi = xr[I_STRIDE], mr = xi[I_STRIDE];
    auto pWeight = mr[2U * I_STRIDE], outer = pWeight[4096U];
    auto xr1 = outer[10U * WR_ELEMS], xi1 = xr1[I_STRIDE];
    LocalTensor<half> wa(TPosition::A2, 0, 32768U);
    auto wy = wa[24576U], wx = wy[2U * WR_ELEMS];
    LocalTensor<half> br(TPosition::B2, 0, 2U * I_STRIDE);
    LocalTensor<float> cr(TPosition::CO1, 0, 2U * I_STRIDE);
    const uint32_t p = group;
    const bool edge = (p == 0U || p == R / 2U);
    if (edge) {
      DataCopy(outer, tbl[WB + TAB], 2U * WR_ELEMS);
      DataCopy(outer[2U * WR_ELEMS], tbl[WB + TAB + 10U * WR_ELEMS], 8U * WR_ELEMS);
    } else {
      DataCopy(outer, tbl[WB + TAB], 10U * WR_ELEMS);
    }
    SetFlag<HardEvent::MTE2_MTE1>(4);
    LoadData2DParams ld{};
    ld.srcStride = 1;
    RealY<false>(fieldGm, outGm, group, xr, mr, br, wy, cr, tbl[WB], pWeight, w);
    CrossCoreSetFlag<0, PIPE_FIX>(8U);
    WaitFlag<HardEvent::MTE2_MTE1>(6);
    LoadCenterWeight<false>(wa, pWeight);
    if (!edge) {
      ld.repeatTimes = 5U * 16U;
      LoadData(wa[4096U], w[4096U], ld);
    }
    CrossCoreWaitFlag<0>(8U);

    const uint32_t ch = edge ? (p == 0U ? 0U : 1U) : 2U * p;
    const uint64_t re0 = static_cast<uint64_t>(ch) * I_STRIDE;
    const uint64_t im0 = edge ? re0 : re0 + I_STRIDE;
    const uint64_t re1 = PLANE + re0;
    const uint64_t im1 = edge ? re1 : re1 + I_STRIDE;

    ReadRealX(xr, outGm[re0], edge);
    SetFlag<HardEvent::MTE2_MTE1>(0);
    ReadRealX(xr1, outGm[re1], edge);
    SetFlag<HardEvent::MTE2_MTE1>(1);
    WaitFlag<HardEvent::MTE2_MTE1>(0);
    RealX(false, edge, outGm[re0], outGm[im0], xr, xi, wx, br, cr);
    if (edge) {
      RealCenterEdgeFwd(outGm[re0], w, xr, mr, wa, br, cr, 0U);
      ld.repeatTimes = 10U;
      LoadData(wa[24576U], outer, ld);
      LoadCenterWeight<false>(wa, pWeight);
      WaitFlag<HardEvent::MTE2_MTE1>(1);
      RealX(false, true, outGm[re1], outGm[im1], xr1, xi1, wx, br, cr);
      RealCenterEdgeFwd(outGm[re1], w, xr1, mr, wa, br, cr, 4U);
      RealCenterEdgeInv(outGm[re0], w, pWeight, outer, xr, mr, wa, br, cr, 0U, true, false);
      RealX(true, true, outGm[re0], outGm[im0], xr, xi, wx, br, cr);
      SetFlag<HardEvent::FIX_M>(0);
      RealCenterEdgeInv(outGm[re1], w, pWeight, outer, xr1, mr, wa, br, cr, 4U, true, true);
      RealX(true, true, outGm[re1], outGm[im1], xr1, xi1, wx, br, cr);
    } else {
      RealCenterPairedFwd(outGm[re0], w, xr, mr, wa, br, cr, 0U, false);
      ld.repeatTimes = 10U;
      LoadData(wa[24576U], outer, ld);
      LoadCenterWeight<false>(wa, pWeight);
      WaitFlag<HardEvent::MTE2_MTE1>(1);
      RealX(false, false, outGm[re1], outGm[im1], xr1, xi1, wx, br, cr);
      RealCenterPairedFwd(outGm[re1], w, xr1, mr, wa, br, cr, 4U, true);
      RealCenterPairedInv(outGm[re0], w, pWeight, outer, xr, mr, wa, br, cr, 0U, true, false);
      RealX(true, false, outGm[re0], outGm[im0], xr, xi, wx, br, cr);
      SetFlag<HardEvent::FIX_M>(0);
      RealCenterPairedInv(outGm[re1], w, pWeight, outer, xr1, mr, wa, br, cr, 4U, false, true);
      RealX(true, false, outGm[re1], outGm[im1], xr1, xi1, wx, br, cr);
    }
    CrossCoreSetFlag<0, PIPE_FIX>(8U);
    CrossCoreWaitFlag<0>(8U);
    RealY<true>(outGm, outGm, group, xr, mr, br, wy, cr, tbl[WB], pWeight, w);
  }

  // A filter value is shared by adjacent real/imaginary 256-half fragments.
  __aicore__ inline void FilterPackedQ(const LocalTensor<half> &data, const LocalTensor<half> &coeff,
                     uint32_t width);

  __aicore__ __attribute__((noinline)) void RealVec(GM_ADDR h, GM_ADDR out, GM_ADDR tiling,
    uint32_t group, uint32_t sub, uint32_t norm);

  static constexpr bool PER_CORE_W2A    = (!BH_ONE && R == 16U);
  static constexpr uint32_t W2A_L1_ELEM = PACKED_OUTER ? R * 4096U : (PER_CORE_W2A ? W2A_STRIDE : R * W2A_STRIDE);
  static constexpr uint32_t W16_L0A_SZ  = HAS_W16 ? 768U : 0U;
  static constexpr uint32_t W32_L0A_SZ  = HAS_W32 ? 3072U : 0U;
  static constexpr uint32_t W2A_L0A_SZ  = TWO_AXIS ? (24U * WS1_ELEMS) : (6U * WS1_ELEMS);
  static constexpr uint32_t fixedA = PACKED_OUTER ? 4U * WR_ELEMS : W16_L0A_SZ + W32_L0A_SZ;
  static constexpr uint32_t stagingElems = (PACKED_OUTER ? 8U : 4U) * 16384U;
  static constexpr uint32_t inverseElems = PACKED_OUTER && R != 32U ? 4U * WR_ELEMS : 0U;

  __aicore__ __attribute__((noinline)) void RunCubeStagesCold(
    GM_ADDR fieldAddr, GM_ADDR outAddr, GM_ADDR wsAddr, GM_ADDR tilingAddr,
    uint32_t group, uint32_t B, uint32_t numPairs, uint32_t norm, uint32_t blocks) {
    TPipe pipe;
    TBuf<TPosition::A1> l1Buf;
    TBuf<TPosition::A2> l0aBuf;
    TBuf<TPosition::B2> l0bBuf;
    TBuf<TPosition::CO1> l0cBuf;
    pipe.InitBuffer(l1Buf, (W2A_L1_ELEM + stagingElems + inverseElems) * sizeof(half));
    pipe.InitBuffer(l0aBuf, (PACKED_OUTER ? 32768U : fixedA + W2A_L0A_SZ) * sizeof(half));
    pipe.InitBuffer(l0bBuf, 2U * 16384U * sizeof(half));
    pipe.InitBuffer(l0cBuf, 2U * 16384U * sizeof(float));

    RunCubeStages(fieldAddr, outAddr, wsAddr, tilingAddr, group, B, numPairs, norm, blocks,
            l1Buf.Get<half>(), l0aBuf.Get<half>(), l0bBuf.Get<half>(), l0cBuf.Get<float>());
  }

  __aicore__ inline void RunCubeHot(GM_ADDR fieldAddr, GM_ADDR outAddr, GM_ADDR wsAddr, GM_ADDR tilingAddr,
                    uint32_t group, uint32_t B, uint32_t numPairs, uint32_t norm, uint32_t blocks) {
    if constexpr (PACKED_OUTER) {
      constexpr uint32_t pairs = R == 32U ? 2U : 8U;
      if (blocks == 20U && B == 2U * pairs && norm) {
        LocalTensor<half> l1(TPosition::A1, 0, W2A_L1_ELEM + stagingElems + inverseElems);
        LocalTensor<half> a(TPosition::A2, 0, 32768U), b(TPosition::B2, 0, 32768U);
        LocalTensor<float> c(TPosition::CO1, 0, 32768U);
        RunCubeStages<pairs>(fieldAddr, outAddr, wsAddr, tilingAddr, group, B, numPairs, norm, blocks, l1, a, b, c);
        return;
      }
    }
    RunCubeStagesCold(fieldAddr, outAddr, wsAddr, tilingAddr, group, B, numPairs, norm, blocks);
  }

  template <uint32_t PAIRS = 0U>
  __aicore__ inline void RunCubeStages(GM_ADDR fieldAddr, GM_ADDR outAddr, GM_ADDR wsAddr, GM_ADDR tilingAddr,
                    uint32_t group, uint32_t batches, uint32_t runtimePairs, uint32_t runtimeNorm, uint32_t runtimeBlocks,
                    const LocalTensor<half> &l1, const LocalTensor<half> &l0a,
                    const LocalTensor<half> &l0b, const LocalTensor<float> &l0c) {
    const uint32_t B = PAIRS ? 2U * PAIRS : batches;
    const uint32_t numPairs = PAIRS ? PAIRS : runtimePairs;
    const uint32_t norm = PAIRS ? 1U : runtimeNorm;
    const uint32_t blocks = PAIRS ? 20U : runtimeBlocks;
    GlobalTensor<half> fieldGm, outGm, wsGm, tblGm;
    fieldGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(fieldAddr + BPGM_OFFSET), static_cast<uint64_t>(B) * PLANE);
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(outAddr), static_cast<uint64_t>(B) * PLANE);
    wsGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(wsAddr), PLANE);
    constexpr bool FULL32 = PACKED_OUTER && R == 32U;
    const uint32_t wBase = FULL32 ? 0U : VR_IDX_BASE + VR_IDX_U16 + ((TWO_AXIS && norm == 0U) ? 3U * WR_ELEMS : 0U);
    constexpr uint32_t tableHalfs = PACKED_OUTER ? R * 4096U : R * W2A_STRIDE;
    tblGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(tilingAddr) + 16,
                wBase + tableHalfs + (PACKED_OUTER && !FULL32 ? 10U * WR_ELEMS : 0U));

    LocalTensor<half> w2aAllL1 = l1[0];
    LocalTensor<half> l1Re0    = l1[W2A_L1_ELEM];
    LocalTensor<half> l1Im0    = l1[W2A_L1_ELEM + 16384U];
    LocalTensor<half> l1Re1    = l1[W2A_L1_ELEM + 32768U];
    LocalTensor<half> l1Im1    = l1[W2A_L1_ELEM + 49152U];

    LocalTensor<half> w2aL0A   = l0a[fixedA];

    LocalTensor<half> l0bRe = l0b[0];
    LocalTensor<half> l0bIm = l0b[16384];
    LocalTensor<float> cRe  = l0c[0];
    LocalTensor<float> cIm  = l0c[16384];

    if constexpr (PACKED_OUTER) {
      const uint32_t table = FULL32 ? 0U : wBase + tableHalfs + 2U * WR_ELEMS;
      auto packed = FULL32 ? w2aAllL1 : l1Re0[65536U];
      DataCopy(packed, tblGm[table], 4U * WR_ELEMS);
      if constexpr (!FULL32) DataCopy(l1Re0[stagingElems], tblGm[table + 4U * WR_ELEMS], 4U * WR_ELEMS);
      SetFlag<HardEvent::MTE2_MTE1>(0);
      WaitFlag<HardEvent::MTE2_MTE1>(0);
      LoadData2DParams ld{};
      ld.repeatTimes = 4U * WR_ELEMS / 256U; ld.srcStride = 1;
      LoadData(l0a, packed, ld);
    }
    if constexpr (HAS_W16 && !PACKED_OUTER) {
      Nd2NzParams ndW16{};
      ndW16.ndNum = 1; ndW16.nValue = 16; ndW16.dValue = 16;
      ndW16.srcDValue = 16; ndW16.dstNzC0Stride = 16; ndW16.dstNzNStride = 1;
      DataCopy(l1Re0[0],   tblGm[W16_BASE],        ndW16);
      DataCopy(l1Re0[256], tblGm[W16_BASE + 256U], ndW16);
      DataCopy(l1Re0[512], tblGm[W16_BASE + 512U], ndW16);
      SetFlag<HardEvent::MTE2_MTE1>(0);
      WaitFlag<HardEvent::MTE2_MTE1>(0);
      LoadWL0A<16U>(l0a[0],   l1Re0[0]);
      LoadWL0A<16U>(l0a[256], l1Re0[256]);
      LoadWL0A<16U>(l0a[512], l1Re0[512]);
      PipeBarrier<PIPE_ALL>();
    }
    if constexpr (HAS_W32 && !PACKED_OUTER) {
      Nd2NzParams ndW32{};
      ndW32.ndNum = 1; ndW32.nValue = 32; ndW32.dValue = 32;
      ndW32.srcDValue = 32; ndW32.dstNzC0Stride = 32; ndW32.dstNzNStride = 1;
      DataCopy(l1Re0[0],    tblGm[W32_BASE],         ndW32);
      DataCopy(l1Re0[1024], tblGm[W32_BASE + 1024U], ndW32);
      DataCopy(l1Re0[2048], tblGm[W32_BASE + 2048U], ndW32);
      SetFlag<HardEvent::MTE2_MTE1>(0);
      WaitFlag<HardEvent::MTE2_MTE1>(0);
      LoadWL0A<32U>(l0a[W16_L0A_SZ + 0U],    l1Re0[0]);
      LoadWL0A<32U>(l0a[W16_L0A_SZ + 1024U], l1Re0[1024]);
      LoadWL0A<32U>(l0a[W16_L0A_SZ + 2048U], l1Re0[2048]);
      PipeBarrier<PIPE_ALL>();
    }

    constexpr uint32_t WR_L0A  = (R == 16U) ? 0U : W16_L0A_SZ;
    constexpr uint32_t WS2_L0A = (S2 == 16U) ? 0U : W16_L0A_SZ;
    LocalTensor<half> wRRe     = l0a[WR_L0A];
    LocalTensor<half> wRPosIm  = l0a[WR_L0A + WR_ELEMS];
    LocalTensor<half> wRNegIm  = l0a[WR_L0A + 2U * WR_ELEMS];
    LocalTensor<half> wS2Re    = l0a[WS2_L0A];
    LocalTensor<half> wS2PosIm = l0a[WS2_L0A + WS2_ELEMS];
    LocalTensor<half> wS2NegIm = l0a[WS2_L0A + 2U * WS2_ELEMS];

    if ((B & 1U) != 0U) {
      SyncAll<false>();
    }
    CubeOuterSweep<!TWO_AXIS>(false, fieldGm, outGm, wsGm, group, B, numPairs, blocks,
                  l1Re0, l1Im0, l1Re1, l1Im1, l0bRe, l0bIm, cRe, cIm, PACKED_OUTER ? l0a : wRRe, wRPosIm, wRNegIm, w2aAllL1, tblGm[wBase]);
    if constexpr (PER_CORE_W2A) {
      if (group < R) {
        DataCopy(w2aAllL1, tblGm[wBase + group * W2A_STRIDE], W2A_STRIDE);
      }
    } else if constexpr (!PACKED_OUTER) {
      DataCopy(w2aAllL1, tblGm[wBase], R * W2A_STRIDE);
    }
    if constexpr (PACKED_OUTER) CrossCoreSetFlag<0, PIPE_FIX>(7U);
    SetFlag<HardEvent::MTE2_MTE1>(0);
    WaitFlag<HardEvent::MTE2_MTE1>(0);
    if constexpr (PACKED_OUTER) {
      CrossCoreWaitFlag<0>(7U);
    } else {
      SyncAll<false>();
    }

    constexpr uint32_t packedPairs = R == 32U ? 2U : 8U;
    if (PACKED_OUTER && B == 2U * packedPairs) {
      CubeCenterSweep2<packedPairs>(outGm, wsGm, group, B, numPairs, blocks,
             w2aAllL1, l1Re0, l1Im0, l1Re1, l1Im1, PACKED_OUTER ? l0a : w2aL0A,
             l0bRe, l0bIm, cRe, cIm, wS2Re, wS2PosIm, wS2NegIm);
    } else {
      CubeCenterSweep2(outGm, wsGm, group, B, numPairs, blocks,
             w2aAllL1, l1Re0, l1Im0, l1Re1, l1Im1, PACKED_OUTER ? l0a : w2aL0A,
             l0bRe, l0bIm, cRe, cIm, wS2Re, wS2PosIm, wS2NegIm);
    }
    if constexpr (PACKED_OUTER) {
      CrossCoreSetFlag<0, PIPE_FIX>(7U);
      if constexpr (FULL32) {
        LoadCenterWeight<true>(l0a, w2aAllL1);
      } else {
        LoadData2DParams ld{};
        ld.repeatTimes = 4U * WR_ELEMS / 256U; ld.srcStride = 1;
        LoadData(l0a, l1Re0[stagingElems], ld);
      }
      CrossCoreWaitFlag<0>(7U);
    } else {
      SyncAll<false>();
    }

    (void)norm;
    CubeOuterSweep<!TWO_AXIS>(true, outGm, outGm, wsGm, group, B, numPairs, blocks,
                  l1Re0, l1Im0, l1Re1, l1Im1, l0bRe, l0bIm, cRe, cIm, PACKED_OUTER ? l0a : wRRe, wRNegIm, wRPosIm, w2aAllL1, tblGm[wBase]);
    PipeBarrier<PIPE_ALL>();
  }

  __aicore__ inline void VecOuterSweep(
    bool inverse, bool applyScale, half postScale,
    const GlobalTensor<half> &outGm, const GlobalTensor<half> &wsGm,
    uint32_t group, uint32_t sub, uint32_t B, uint32_t numPairs, uint32_t blocks,
    const LocalTensor<half> &twSubRe, const LocalTensor<half> &twSubIm,
    const LocalTensor<half> &stRe, const LocalTensor<half> &stIm,
    const LocalTensor<half> &w0, const LocalTensor<half> &w1,
    const LocalTensor<half> &w2, const LocalTensor<half> &w3) {
    if constexpr (R == 16U) {
      uint32_t K = 0U, fullWaves = 0U;
      bool hasHalfTail = false;
      GetSchedule(S1 / 2U, ALLOW_HALF_TAIL, group, numPairs, blocks, K, fullWaves, hasHalfTail);
      if (K == 0U) {
        return;
      }

      constexpr uint16_t BLK_2M  = static_cast<uint16_t>((2U * M) / 16U);
      constexpr uint16_t GAP_2M  = static_cast<uint16_t>((I_STRIDE - 2U * M) / 16U);
      constexpr uint16_t BLK_1M  = static_cast<uint16_t>(M / 16U);
      constexpr uint16_t GAP_1M  = static_cast<uint16_t>((I_STRIDE - M) / 16U);
      const DataCopyParams dp2MIn{8, BLK_2M, GAP_2M, 0};
      const DataCopyParams dp2MOut{8, BLK_2M, 0, GAP_2M};
      const DataCopyParams dp1MIn{8, BLK_1M, GAP_1M, 0};
      const DataCopyParams dp1MOut{8, BLK_1M, 0, GAP_1M};
      const uint64_t subOff = static_cast<uint64_t>(sub) * 8ULL * I_STRIDE;

      for (uint32_t t = 0U; t < K; ++t) {
        uint32_t pair = 0U, aStart = 0U, width = 2U * M;
        ResolveOuter16Tile(t, group, fullWaves, hasHalfTail, numPairs, blocks, pair, aStart, width);
        const uint64_t aOff  = static_cast<uint64_t>(aStart) * M + subOff;
        const uint64_t reOff = static_cast<uint64_t>(2U * pair) * PLANE + aOff;
        const bool imWs      = (2U * pair + 1U >= B);
        const GlobalTensor<half> &imB = imWs ? wsGm : outGm;
        const uint64_t imOff = imWs ? aOff : (reOff + PLANE);
        const uint32_t totalLen = 8U * width;
        const uint32_t step     = (totalLen < 4096U) ? totalLen : 4096U;

        const uint16_t flag = (t & 1U) ? 2U : 0U;
        if (!inverse) {
          CrossCoreWaitFlag<2>(flag);
        }
        if (t >= 1U) {
          WaitFlag<HardEvent::MTE3_MTE2>(0);
        }
        if (width == 2U * M) {
          DataCopy(stRe, outGm[reOff], dp2MIn);
          DataCopy(stIm, imB[imOff], dp2MIn);
        } else {
          DataCopy(stRe, outGm[reOff], dp1MIn);
          DataCopy(stIm, imB[imOff], dp1MIn);
        }
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);

        for (uint32_t off = 0U; off < totalLen; off += step) {
          Mul(w0, stRe[off], twSubRe[off], step);
          Mul(w1, stIm[off], twSubIm[off], step);
          Mul(w2, stRe[off], twSubIm[off], step);
          Mul(w3, stIm[off], twSubRe[off], step);
          PipeBarrier<PIPE_V>();
          if (!inverse) {
            Sub(stRe[off], w0, w1, step);
            Add(stIm[off], w3, w2, step);
          } else {
            Add(stRe[off], w0, w1, step);
            Sub(stIm[off], w3, w2, step);
          }
          PipeBarrier<PIPE_V>();
          if (applyScale) {
            Muls(stRe[off], stRe[off], postScale, step);
            Muls(stIm[off], stIm[off], postScale, step);
            PipeBarrier<PIPE_V>();
          }
        }
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        if (width == 2U * M) {
          DataCopy(outGm[reOff], stRe, dp2MOut);
          DataCopy(imB[imOff], stIm, dp2MOut);
        } else {
          DataCopy(outGm[reOff], stRe, dp1MOut);
          DataCopy(imB[imOff], stIm, dp1MOut);
        }
        if (inverse) {
          CrossCoreSetFlag<2, PIPE_MTE3>(flag);
        }
        SetFlag<HardEvent::MTE3_MTE2>(0);
      }
      WaitFlag<HardEvent::MTE3_MTE2>(0);
      PipeBarrier<PIPE_ALL>();
    } else {
      constexpr uint16_t BLK_M   = static_cast<uint16_t>(M / 16U);
      constexpr uint16_t GAP_M   = static_cast<uint16_t>((I_STRIDE - M) / 16U);
      constexpr uint32_t TOT_LEN = 16U * M;
      const DataCopyParams dpIn{16, BLK_M, GAP_M, 0};
      const DataCopyParams dpOut{16, BLK_M, 0, GAP_M};
      const uint32_t totalTasks = numPairs * S1;
      const uint64_t subOff     = static_cast<uint64_t>(sub) * 16ULL * I_STRIDE;

      uint32_t k = 0U;
      for (uint32_t ti = group; ti < totalTasks; ti += blocks, ++k) {
        const uint32_t pair  = ti / S1;
        const uint32_t a     = ti % S1;
        const uint64_t aOff  = static_cast<uint64_t>(a) * M + subOff;
        const uint64_t reOff = static_cast<uint64_t>(2U * pair) * PLANE + aOff;
        const bool imWs      = (2U * pair + 1U >= B);
        const GlobalTensor<half> &imB = imWs ? wsGm : outGm;
        const uint64_t imOff = imWs ? aOff : (reOff + PLANE);

        const uint16_t flag = (k & 1U) ? 2U : 0U;
        if (!inverse) {
          CrossCoreWaitFlag<2>(flag);
        }
        if (k >= 1U) {
          WaitFlag<HardEvent::MTE3_MTE2>(0);
        }
        DataCopy(stRe, outGm[reOff], dpIn);
        DataCopy(stIm, imB[imOff], dpIn);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);

        for (uint32_t off = 0U; off < TOT_LEN; off += 4096U) {
          Mul(w0, stRe[off], twSubRe[off], 4096);
          Mul(w1, stIm[off], twSubIm[off], 4096);
          Mul(w2, stRe[off], twSubIm[off], 4096);
          Mul(w3, stIm[off], twSubRe[off], 4096);
          PipeBarrier<PIPE_V>();
          if (!inverse) {
            Sub(stRe[off], w0, w1, 4096);
            Add(stIm[off], w3, w2, 4096);
          } else {
            Add(stRe[off], w0, w1, 4096);
            Sub(stIm[off], w3, w2, 4096);
          }
          PipeBarrier<PIPE_V>();
          if (applyScale) {
            Muls(stRe[off], stRe[off], postScale, 4096);
            Muls(stIm[off], stIm[off], postScale, 4096);
            PipeBarrier<PIPE_V>();
          }
        }
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(outGm[reOff], stRe, dpOut);
        DataCopy(imB[imOff], stIm, dpOut);
        if (inverse) {
          CrossCoreSetFlag<2, PIPE_MTE3>(flag);
        }
        SetFlag<HardEvent::MTE3_MTE2>(0);
      }
      if (k >= 1U) {
        WaitFlag<HardEvent::MTE3_MTE2>(0);
      }
      PipeBarrier<PIPE_ALL>();
    }
  }

  __aicore__ inline void GatherHSum(
    const LocalTensor<half> &dstSum, const GlobalTensor<half> &hGmSlice,
    uint32_t p, uint32_t sub, uint32_t qStart, uint32_t qCur,
    const LocalTensor<half> &hBuf, const LocalTensor<half> &tmpT, const LocalTensor<half> &tmpNeg,
    const LocalTensor<int32_t> &idxHalf,
    const LocalTensor<int32_t> &negNoWrap, const LocalTensor<int32_t> &negWrap0) {
    constexpr uint16_t B_S1       = static_cast<uint16_t>(S1 / 16U);
    constexpr uint16_t DST_REP_T  = static_cast<uint16_t>(16U * B_S1);
    constexpr uint16_t GAP_POS    = static_cast<uint16_t>((R * M - HALF_M) / 16U);
    constexpr uint16_t GAP_COL0   = static_cast<uint16_t>((R * M - 16U) / 16U);
    constexpr uint16_t GAP_NEG1   = static_cast<uint16_t>((R * M - NEG_W) / 16U);

    const DataCopyParams dpPos{static_cast<uint16_t>(S1), static_cast<uint16_t>(BLK_HALF_M), GAP_POS, 0};
    const DataCopyParams dpNeg0Col0_Full{static_cast<uint16_t>(S1), 1, GAP_COL0, static_cast<uint16_t>(BLK_HALF_M)};
    const DataCopyParams dpNeg0Rest_Full{static_cast<uint16_t>(S1), static_cast<uint16_t>(BLK_HALF_M), GAP_POS, 1};
    const DataCopyParams dpNeg0Col0_M1{static_cast<uint16_t>(S1 - 1U), 1, GAP_COL0, static_cast<uint16_t>(BLK_HALF_M)};
    const DataCopyParams dpNeg0Rest_M1{static_cast<uint16_t>(S1 - 1U), static_cast<uint16_t>(BLK_HALF_M), GAP_POS, 1};
    const DataCopyParams dpNeg1_Full{static_cast<uint16_t>(S1), static_cast<uint16_t>(BLK_NEG), GAP_NEG1, 0};
    const DataCopyParams dpNeg1_M1{static_cast<uint16_t>(S1 - 1U), static_cast<uint16_t>(BLK_NEG), GAP_NEG1, 0};

    const uint32_t chunkLen = qCur * S1;
    const uint32_t totalLen = L_SUB * chunkLen;
    constexpr uint32_t D_PER_LH  = (Q_FULL * S1 == 1024U) ? 4U : 8U;
    constexpr uint32_t LH_CHUNKS = L_SUB / D_PER_LH;
    const uint32_t lhLen = D_PER_LH * chunkLen;

    LocalTensor<uint16_t> tmpTU16   = tmpT.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> tmpNegU16 = tmpNeg.ReinterpretCast<uint16_t>();
    LocalTensor<uint32_t> idxHalfU  = idxHalf.ReinterpretCast<uint32_t>();

    // 1. edPos via half-row DMA + TransDataTo5HD (ZERO Gather):
    DataCopy(hBuf, hGmSlice[static_cast<uint64_t>(p) * M + static_cast<uint64_t>(sub) * HALF_M], dpPos);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);

    uint64_t srcList[16], dstList[16];
    const uint64_t hBase = static_cast<uint64_t>(hBuf.GetPhyAddr());
    if constexpr (SPLIT_SW2_P) {
      if (qCur == 16U) {
        const uint64_t sCol = (qStart == 16U) ? 32ULL : 0ULL;
        const uint64_t dBase = static_cast<uint64_t>(dstSum.GetPhyAddr());
        for (uint32_t br = 0U; br < 2U; ++br) {
          const uint64_t sRow = hBase + static_cast<uint64_t>(br) * 16384ULL + sCol;
          const uint64_t dCol = dBase + static_cast<uint64_t>(br) * 32ULL;
          for (uint32_t i = 0U; i < 16U; ++i) {
            srcList[i] = sRow + static_cast<uint64_t>(i) * 1024ULL;
            dstList[i] = dCol + static_cast<uint64_t>(i) * 64ULL;
          }
          TransDataTo5HD<half>(dstList, srcList, TransDataTo5HDParams{false, false, 16, 32, 2});
        }
        PipeBarrier<PIPE_V>();
      } else {
        const uint64_t tBase = static_cast<uint64_t>(tmpT.GetPhyAddr());
        for (uint32_t br = 0U; br < 2U; ++br) {
          const uint64_t sRow = hBase + static_cast<uint64_t>(br) * 16384ULL;
          const uint64_t dCol = tBase + static_cast<uint64_t>(br) * 32ULL;
          for (uint32_t i = 0U; i < 16U; ++i) {
            srcList[i] = sRow + static_cast<uint64_t>(i) * 1024ULL;
            dstList[i] = dCol + static_cast<uint64_t>(i) * 64ULL;
          }
          TransDataTo5HD<half>(dstList, srcList, TransDataTo5HDParams{false, false, 32, 32, 1});
        }
        PipeBarrier<PIPE_V>();
        Copy(dstSum[0],   tmpT[qStart * 32U],        128, 16, CopyRepeatParams{1, 1, 16, 64});
        Copy(dstSum[128], tmpT[qStart * 32U + 128U], 128, 16, CopyRepeatParams{1, 1, 16, 64});
        PipeBarrier<PIPE_V>();
      }
    } else {
      if (qCur == R) {
        const uint64_t dBase = static_cast<uint64_t>(dstSum.GetPhyAddr());
        for (uint32_t br = 0U; br < B_S1; ++br) {
          const uint64_t sRow = hBase + static_cast<uint64_t>(br) * 16ULL * M;
          const uint64_t dCol = dBase + static_cast<uint64_t>(br) * 32ULL;
          for (uint32_t i = 0U; i < 16U; ++i) {
            srcList[i] = sRow + static_cast<uint64_t>(i) * M;
            dstList[i] = dCol + static_cast<uint64_t>(i) * (S1 * 2ULL);
          }
          TransDataTo5HD<half>(dstList, srcList,
                     TransDataTo5HDParams{false, false, static_cast<uint8_t>(BLK_HALF_M), DST_REP_T, 1});
        }
        PipeBarrier<PIPE_V>();
      } else {
        const uint64_t tBase = static_cast<uint64_t>(tmpT.GetPhyAddr());
        for (uint32_t br = 0U; br < B_S1; ++br) {
          const uint64_t sRow = hBase + static_cast<uint64_t>(br) * 16ULL * M;
          const uint64_t dCol = tBase + static_cast<uint64_t>(br) * 32ULL;
          for (uint32_t i = 0U; i < 16U; ++i) {
            srcList[i] = sRow + static_cast<uint64_t>(i) * M;
            dstList[i] = dCol + static_cast<uint64_t>(i) * (S1 * 2ULL);
          }
          TransDataTo5HD<half>(dstList, srcList,
                     TransDataTo5HDParams{false, false, static_cast<uint8_t>(BLK_HALF_M), DST_REP_T, 1});
        }
        PipeBarrier<PIPE_V>();
        Copy(dstSum[0],   tmpT[qStart * S1],        128, 16, CopyRepeatParams{1, 1, 16, 32});
        Copy(dstSum[128], tmpT[qStart * S1 + 128U], 128, 16, CopyRepeatParams{1, 1, 16, 32});
        PipeBarrier<PIPE_V>();
      }
    }
    SetFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(0);

    // 2. edNeg via (BLK_HALF_M + 1)-block DMA + TransDataTo5HD + conflict-free (+2B) Gather:
    if (sub == 0U) {
      if (p > 0U) {
        const uint64_t gOff = static_cast<uint64_t>(R - p) * M;
        DataCopy(hBuf[0],  hGmSlice[gOff],          dpNeg0Col0_Full);
        DataCopy(hBuf[16], hGmSlice[gOff + HALF_M], dpNeg0Rest_Full);
      } else {
        DataCopy(hBuf[(S1 - 1U) * NEG_W],       hGmSlice[0],            16);
        DataCopy(hBuf[(S1 - 1U) * NEG_W + 16U], hGmSlice[HALF_M],       HALF_M);
        DataCopy(hBuf[0],                       hGmSlice[R * M],        dpNeg0Col0_M1);
        DataCopy(hBuf[16],                      hGmSlice[R * M + HALF_M], dpNeg0Rest_M1);
      }
    } else {
      if (p > 0U) {
        DataCopy(hBuf[0], hGmSlice[static_cast<uint64_t>(R - p) * M], dpNeg1_Full);
      } else {
        DataCopy(hBuf[(S1 - 1U) * NEG_W], hGmSlice[0],     NEG_W);
        DataCopy(hBuf[0],                 hGmSlice[R * M], dpNeg1_M1);
      }
    }
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);

    const uint64_t tBase = static_cast<uint64_t>(tmpT.GetPhyAddr());
    for (uint32_t br = 0U; br < B_S1; ++br) {
      const uint64_t dCol = tBase + static_cast<uint64_t>(br) * 32ULL;
      for (uint32_t i = 0U; i < 16U; ++i) {
        const uint32_t r = (S1 - 1U) - (br * 16U + i);
        srcList[i] = hBase + static_cast<uint64_t>(r) * (NEG_W * 2ULL);
        dstList[i] = dCol + static_cast<uint64_t>(i) * (S1 * 2ULL);
      }
      TransDataTo5HD<half>(dstList, srcList,
                 TransDataTo5HDParams{false, false, static_cast<uint8_t>(BLK_NEG), DST_REP_T, 1});
    }
    PipeBarrier<PIPE_V>();

    const int32_t topRow  = (sub == 0U) ? static_cast<int32_t>(NEG_W) : static_cast<int32_t>(HALF_M);
    const int32_t rowBytes = static_cast<int32_t>(S1 * 2U);
    for (uint32_t lh = 0U; lh < LH_CHUNKS; ++lh) {
      for (uint32_t d = 0U; d < D_PER_LH; ++d) {
        const uint32_t lLo   = lh * D_PER_LH + d;
        const uint32_t vLoc0 = R * lLo + qStart;
        if (sub == 0U && vLoc0 == 0U) {
          Adds(idxHalf[0], negWrap0[0], 0, chunkLen);
        } else {
          const int32_t cBaseBytes = (topRow - static_cast<int32_t>(vLoc0)) * rowBytes;
          Adds(idxHalf[d * chunkLen], negNoWrap[0], cBaseBytes, chunkLen);
        }
      }
      PipeBarrier<PIPE_V>();
      Gather(tmpNegU16[lh * lhLen], tmpTU16, idxHalfU, 0U, lhLen);
      PipeBarrier<PIPE_V>();
    }
    SetFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(0);

    Add(dstSum, dstSum, tmpNeg, totalLen);
    PipeBarrier<PIPE_V>();
  }

  __aicore__ inline void BuildADPairFromHSum(
    const LocalTensor<half> &aVec, const LocalTensor<half> &dVec,
    const GlobalTensor<half> &hGm, uint32_t pair, uint32_t p, uint32_t sub, bool imWs, uint32_t norm,
    const LocalTensor<half> &hBuf, const LocalTensor<half> &tmpT, const LocalTensor<half> &tmpNeg,
    const LocalTensor<int32_t> &idxHalf, const LocalTensor<float> &fp32S,
    const LocalTensor<int32_t> &negNoWrap, const LocalTensor<int32_t> &negWrap0) {
    constexpr uint32_t SUB_LEN = L_SUB * N;
    constexpr uint32_t STEP    = (SUB_LEN < 4096U) ? SUB_LEN : 4096U;
    GatherHSum(aVec, hGm[static_cast<uint64_t>(2U * pair) * PLANE], p, sub, 0U, R,
           hBuf, tmpT, tmpNeg, idxHalf, negNoWrap, negWrap0);
    if (!imWs) {
      GatherHSum(dVec, hGm[static_cast<uint64_t>(2U * pair + 1U) * PLANE], p, sub, 0U, R,
             hBuf, tmpT, tmpNeg, idxHalf, negNoWrap, negWrap0);
    } else {
      Duplicate(dVec, static_cast<half>(0.0f), SUB_LEN);
      PipeBarrier<PIPE_V>();
    }
    if (norm != 0U) {
      Add(tmpNeg, aVec, dVec, SUB_LEN);
      Sub(dVec,   aVec, dVec, SUB_LEN);
      PipeBarrier<PIPE_V>();
      Muls(aVec, tmpNeg, static_cast<half>(0.25f), SUB_LEN);
      Muls(dVec, dVec,   static_cast<half>(0.25f), SUB_LEN);
      PipeBarrier<PIPE_V>();
    } else {
      const float sc = 0.25f * static_cast<float>(static_cast<int32_t>(N));
      LocalTensor<float> f0 = fp32S[0];
      LocalTensor<float> f1 = fp32S[4096];
      for (uint32_t off = 0U; off < SUB_LEN; off += STEP) {
        Cast<float, half>(f0, aVec[off], RoundMode::CAST_NONE, STEP);
        Cast<float, half>(f1, dVec[off], RoundMode::CAST_NONE, STEP);
        PipeBarrier<PIPE_V>();
        Add(f0, f0, f1, STEP);
        Muls(f1, f1, 2.0f, STEP);
        PipeBarrier<PIPE_V>();
        Sub(f1, f0, f1, STEP);
        Muls(f0, f0, sc, STEP);
        Muls(f1, f1, sc, STEP);
        PipeBarrier<PIPE_V>();
        Cast<half, float>(aVec[off], f0, RoundMode::CAST_RINT, STEP);
        Cast<half, float>(dVec[off], f1, RoundMode::CAST_RINT, STEP);
        PipeBarrier<PIPE_V>();
      }
    }
  }

  __aicore__ inline void FilterOneCompMir(
    bool isIm, uint32_t p, uint32_t sub, uint32_t norm,
    const LocalTensor<half> &dstOut,
    const LocalTensor<half> &specSelf, const LocalTensor<half> &specMir,
    const LocalTensor<half> &aVec, const LocalTensor<half> &dVec,
    const LocalTensor<int32_t> &baseP0, const LocalTensor<int32_t> &row0P0,
    const LocalTensor<int32_t> &basePPos, const LocalTensor<int32_t> &row0PPos,
    const LocalTensor<half> &tmpMir, const LocalTensor<half> &t0,
    const LocalTensor<int32_t> &idxChk) {
    constexpr uint32_t SUB_LEN      = L_SUB * N;
    constexpr uint32_t ROWS_PER_CHK = 2048U / N;
    constexpr uint32_t NUM_CHK      = L_SUB / ROWS_PER_CHK;

    const LocalTensor<int32_t> &bTbl  = (p == 0U) ? baseP0 : basePPos;
    const LocalTensor<int32_t> &r0Tbl = (p == 0U) ? row0P0 : row0PPos;
    LocalTensor<uint16_t> mirU    = specMir.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> tmpMirU = tmpMir.ReinterpretCast<uint16_t>();
    LocalTensor<uint32_t> idxChkU = idxChk.ReinterpretCast<uint32_t>();

    for (uint32_t ch = 0U; ch < NUM_CHK; ++ch) {
      const uint32_t off = ch * 2048U;
      for (uint32_t d = 0U; d < ROWS_PER_CHK; ++d) {
        const uint32_t l = sub * L_SUB + ch * ROWS_PER_CHK + d;
        if (l == 0U) {
          Adds(idxChk[0], r0Tbl[0], 0, N);
        } else {
          Adds(idxChk[d * N], bTbl[0], static_cast<int32_t>((S2 - 1U - l) * 2U * N), N);
        }
      }
      PipeBarrier<PIPE_V>();
      Gather(tmpMirU, mirU, idxChkU, 0U, 2048);
      Mul(t0, specSelf[off], aVec[off], 2048);
      PipeBarrier<PIPE_V>();
      Mul(tmpMir, tmpMir, dVec[off], 2048);
      PipeBarrier<PIPE_V>();
      if (!isIm) {
        Add(dstOut[off], t0, tmpMir, 2048);
      } else {
        Sub(dstOut[off], t0, tmpMir, 2048);
      }
      PipeBarrier<PIPE_V>();
    }
    if (norm == 0U) {
      Muls(dstOut, dstOut, static_cast<half>(static_cast<float>(static_cast<int32_t>(S2))), SUB_LEN);
      PipeBarrier<PIPE_V>();
    }
  }

  __aicore__ inline void BuildTwoAxisEdSlot(
    const LocalTensor<half> &edSlot, const GlobalTensor<half> &hGm,
    uint32_t p, uint32_t qStart, uint32_t qCur, uint32_t sub, uint32_t norm,
    const LocalTensor<int32_t> &negNoWrap, const LocalTensor<int32_t> &negWrap0,
    const LocalTensor<half> &workBase) {
    constexpr uint32_t HBUF_ALIGN = ((HBUF_ELEMS + 255U) & ~255U);
    const uint32_t totalLen = L_SUB * qCur * S1;
    const uint32_t step     = (totalLen < 4096U) ? totalLen : 4096U;
    LocalTensor<half> hBuf        = workBase[0];
    LocalTensor<half> tmpT        = workBase[HBUF_ALIGN];
    LocalTensor<half> edNeg       = workBase[2U * HBUF_ALIGN];
    LocalTensor<int32_t> idxHalf  = workBase[2U * HBUF_ALIGN + 8192U].ReinterpretCast<int32_t>();
    LocalTensor<float> f0         = workBase[0].ReinterpretCast<float>();

    GatherHSum(edSlot, hGm, p, sub, qStart, qCur, hBuf, tmpT, edNeg, idxHalf, negNoWrap, negWrap0);
    if (norm != 0U) {
      Muls(edSlot, edSlot, static_cast<half>(0.5f), totalLen);
      PipeBarrier<PIPE_V>();
    } else {
      const float sc = 0.5f * static_cast<float>(static_cast<int32_t>(N));
      for (uint32_t off = 0U; off < totalLen; off += step) {
        Cast<float, half>(f0, edSlot[off], RoundMode::CAST_NONE, step);
        PipeBarrier<PIPE_V>();
        Muls(f0, f0, sc, step);
        PipeBarrier<PIPE_V>();
        Cast<half, float>(edSlot[off], f0, RoundMode::CAST_RINT, step);
        PipeBarrier<PIPE_V>();
      }
      SetFlag<HardEvent::V_MTE2>(0);
      WaitFlag<HardEvent::V_MTE2>(0);
    }
  }

  __aicore__ inline void VecCenterSweep2(
    const GlobalTensor<half> &hGm, const GlobalTensor<half> &outGm, const GlobalTensor<half> &wsGm,
    uint32_t group, uint32_t sub, uint32_t B, uint32_t numPairs, uint32_t norm, uint32_t blocks,
    const LocalTensor<int32_t> &idxTbl, const LocalTensor<half> &workBase) {
    constexpr uint32_t NEG_ONE_I32 = Q_FULL * S1;
    LocalTensor<int32_t> negNoWrap = idxTbl[0];
    LocalTensor<int32_t> negWrap0  = idxTbl[NEG_ONE_I32];

    if constexpr (!BH_ONE) {
      constexpr uint32_t MIR_ONE_I32 = R * S1;
      LocalTensor<int32_t> baseP0   = idxTbl[2U * NEG_ONE_I32 + 0U * MIR_ONE_I32];
      LocalTensor<int32_t> row0P0   = idxTbl[2U * NEG_ONE_I32 + 1U * MIR_ONE_I32];
      LocalTensor<int32_t> basePPos = idxTbl[2U * NEG_ONE_I32 + 2U * MIR_ONE_I32];
      LocalTensor<int32_t> row0PPos = idxTbl[2U * NEG_ONE_I32 + 3U * MIR_ONE_I32];

      if constexpr (R == 16U) {
        constexpr uint32_t SUB_LEN      = L_SUB * N;
        constexpr uint32_t ROWS_PER_CHK = 2048U / N;
        constexpr uint32_t NUM_CHK      = L_SUB / ROWS_PER_CHK;

        LocalTensor<half> aVec       = workBase[0];
        LocalTensor<half> dVec       = workBase[8192];
        LocalTensor<half> hBuf       = workBase[16384];
        LocalTensor<half> tmpT       = workBase[25088];
        LocalTensor<half> tmpNeg     = workBase[33792];
        LocalTensor<int32_t> idxHalf = workBase[41984].ReinterpretCast<int32_t>();
        LocalTensor<float> fp32S     = workBase[50176].ReinterpretCast<float>();

        LocalTensor<half> specMirRe  = workBase[16384];
        LocalTensor<half> specMirIm  = workBase[32768];
        LocalTensor<half> specSelfRe = workBase[49152];
        LocalTensor<half> specSelfIm = workBase[57344];
        LocalTensor<half> tmpMir     = workBase[65536];
        LocalTensor<half> t0         = workBase[67584];
        LocalTensor<int32_t> idxChk  = workBase[69632].ReinterpretCast<int32_t>();

        for (uint32_t pair = 0U; pair < numPairs; ++pair) {
          const bool imWs = (2U * pair + 1U >= B);
          const GlobalTensor<half> &imB = imWs ? wsGm : outGm;
          SyncAll<false>();

          if (group < 16U) {
            const uint32_t p    = group;
            const uint32_t pMir = (16U - p) & 15U;
            const uint64_t pairReBase = static_cast<uint64_t>(2U * pair) * PLANE;
            const uint64_t pairImBase = imWs ? 0ULL : (pairReBase + PLANE);
            DataCopy(specMirRe,  outGm[pairReBase + static_cast<uint64_t>(pMir) * I_STRIDE], I_STRIDE);
            DataCopy(specMirIm,  imB[pairImBase   + static_cast<uint64_t>(pMir) * I_STRIDE], I_STRIDE);
            DataCopy(specSelfRe, outGm[pairReBase + static_cast<uint64_t>(p) * I_STRIDE + static_cast<uint64_t>(sub) * SUB_LEN], SUB_LEN);
            DataCopy(specSelfIm, imB[pairImBase   + static_cast<uint64_t>(p) * I_STRIDE + static_cast<uint64_t>(sub) * SUB_LEN], SUB_LEN);
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
          }
          PipeBarrier<PIPE_ALL>();
          SyncAll<true>();

          if (group < 16U) {
            const uint32_t p = group;
            const LocalTensor<int32_t> &bTbl  = (p == 0U) ? baseP0 : basePPos;
            const LocalTensor<int32_t> &r0Tbl = (p == 0U) ? row0P0 : row0PPos;
            LocalTensor<uint16_t> mirReU  = specMirRe.ReinterpretCast<uint16_t>();
            LocalTensor<uint16_t> mirImU  = specMirIm.ReinterpretCast<uint16_t>();
            LocalTensor<uint16_t> tmpMirU = tmpMir.ReinterpretCast<uint16_t>();
            LocalTensor<uint32_t> idxChkU = idxChk.ReinterpretCast<uint32_t>();

            for (uint32_t ch = 0U; ch < NUM_CHK; ++ch) {
              const uint32_t off = ch * 2048U;
              for (uint32_t d = 0U; d < ROWS_PER_CHK; ++d) {
                const uint32_t l = sub * L_SUB + ch * ROWS_PER_CHK + d;
                if (l == 0U) {
                  Adds(idxChk[0], r0Tbl[0], 0, N);
                } else {
                  Adds(idxChk[d * N], bTbl[0], static_cast<int32_t>((S2 - 1U - l) * 2U * N), N);
                }
              }
              PipeBarrier<PIPE_V>();
              Gather(tmpMirU, mirReU, idxChkU, 0U, 2048);
              Mul(t0, specSelfRe[off], aVec[off], 2048);
              PipeBarrier<PIPE_V>();
              Mul(tmpMir, tmpMir, dVec[off], 2048);
              PipeBarrier<PIPE_V>();
              Add(specSelfRe[off], t0, tmpMir, 2048);
              Gather(tmpMirU, mirImU, idxChkU, 0U, 2048);
              Mul(t0, specSelfIm[off], aVec[off], 2048);
              PipeBarrier<PIPE_V>();
              Mul(tmpMir, tmpMir, dVec[off], 2048);
              PipeBarrier<PIPE_V>();
              Sub(specSelfIm[off], t0, tmpMir, 2048);
              PipeBarrier<PIPE_V>();
            }
            if (norm == 0U) {
              Muls(specSelfRe, specSelfRe, static_cast<half>(static_cast<float>(static_cast<int32_t>(S2))), SUB_LEN);
              Muls(specSelfIm, specSelfIm, static_cast<half>(static_cast<float>(static_cast<int32_t>(S2))), SUB_LEN);
              PipeBarrier<PIPE_V>();
            }
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            const uint64_t pairReBase = static_cast<uint64_t>(2U * pair) * PLANE;
            const uint64_t pairImBase = imWs ? 0ULL : (pairReBase + PLANE);
            DataCopy(outGm[pairReBase + static_cast<uint64_t>(p) * I_STRIDE + static_cast<uint64_t>(sub) * SUB_LEN], specSelfRe, SUB_LEN);
            DataCopy(imB[pairImBase   + static_cast<uint64_t>(p) * I_STRIDE + static_cast<uint64_t>(sub) * SUB_LEN], specSelfIm, SUB_LEN);
          }
          PipeBarrier<PIPE_ALL>();
          SyncAll<false>();
          if (pair + 1U < numPairs) {
            const uint32_t nextPair = pair + 1U;
            const bool nextImWs = (2U * nextPair + 1U >= B);
            if (group < 16U) {
              BuildADPairFromHSum(aVec, dVec, hGm, nextPair, group, sub, nextImWs, norm,
                        hBuf, tmpT, tmpNeg, idxHalf, fp32S, negNoWrap, negWrap0);
            }
            PipeBarrier<PIPE_ALL>();
            SyncAll<false>();
          }
        }
      } else {
        // R == 32 && !BH_ONE (512x1024 / 1024x512, I_STRIDE == 16384, SUB_LEN == 8192):
        // 17 disjoint mirror-closed groups (mg = 0..16 <= 20 cores):
        LocalTensor<half> aVec0      = workBase[0];       // 8192
        LocalTensor<half> dVec0      = workBase[8192];    // 8192
        LocalTensor<half> aVec1      = workBase[16384];   // 8192
        LocalTensor<half> dVec1      = workBase[24576];   // 8192
        LocalTensor<half> hBuf       = workBase[32768];   // <= 8704
        LocalTensor<half> tmpT       = workBase[41472];   // <= 8704
        LocalTensor<half> tmpNeg     = workBase[50176];   // 8192
        LocalTensor<int32_t> idxHalf = workBase[58368].ReinterpretCast<int32_t>(); // 4096 i32 (8192 halfs)
        LocalTensor<float> fp32S     = workBase[66560].ReinterpretCast<float>();   // 8192 floats (16384 halfs -> 82944!)

        LocalTensor<half> spec0Full  = workBase[32768];   // 16384
        LocalTensor<half> spec1Full  = workBase[49152];   // 16384
        LocalTensor<half> outSub     = workBase[65536];   // 8192
        LocalTensor<half> tmpMir     = workBase[73728];   // 2048
        LocalTensor<half> t0         = workBase[75776];   // 2048
        LocalTensor<int32_t> idxChk  = workBase[77824].ReinterpretCast<int32_t>(); // 2048 i32 (4096 halfs -> 81920!)

        const bool active    = (group <= 16U);
        const bool hasSecond = (group >= 1U && group <= 15U);
        const uint32_t p0    = group;
        const uint32_t p1    = 32U - group;

        for (uint32_t pair = 0U; pair < numPairs; ++pair) {
          const bool imWs = (2U * pair + 1U >= B);
          const GlobalTensor<half> &imB = imWs ? wsGm : outGm;
          if (active) {
            BuildADPairFromHSum(aVec0, dVec0, hGm, pair, p0, sub, imWs, norm,
                      hBuf, tmpT, tmpNeg, idxHalf, fp32S, negNoWrap, negWrap0);
            if (hasSecond) {
              BuildADPairFromHSum(aVec1, dVec1, hGm, pair, p1, sub, imWs, norm,
                        hBuf, tmpT, tmpNeg, idxHalf, fp32S, negNoWrap, negWrap0);
            }
          }
          PipeBarrier<PIPE_ALL>();
          SyncAll<false>();

          const uint64_t pairReBase = static_cast<uint64_t>(2U * pair) * PLANE;
          const uint64_t pairImBase = imWs ? 0ULL : (pairReBase + PLANE);
          for (uint32_t comp = 0U; comp < 2U; ++comp) {
            const bool isIm = (comp == 1U);
            const GlobalTensor<half> &compGm = isIm ? imB : outGm;
            const uint64_t compBase = isIm ? pairImBase : pairReBase;

            if (active) {
              DataCopy(spec0Full, compGm[compBase + static_cast<uint64_t>(p0) * 16384ULL], 16384);
              if (hasSecond) {
                DataCopy(spec1Full, compGm[compBase + static_cast<uint64_t>(p1) * 16384ULL], 16384);
              }
              SetFlag<HardEvent::MTE2_V>(0);
              WaitFlag<HardEvent::MTE2_V>(0);
            }
            PipeBarrier<PIPE_ALL>();
            SyncAll<true>();

            if (active) {
              FilterOneCompMir(isIm, p0, sub, norm, outSub,
                       spec0Full[sub * 8192U], hasSecond ? spec1Full : spec0Full,
                       aVec0, dVec0, baseP0, row0P0, basePPos, row0PPos, tmpMir, t0, idxChk);
              SetFlag<HardEvent::V_MTE3>(0);
              WaitFlag<HardEvent::V_MTE3>(0);
              DataCopy(compGm[compBase + static_cast<uint64_t>(p0) * 16384ULL + static_cast<uint64_t>(sub) * 8192ULL], outSub, 8192);
              SetFlag<HardEvent::MTE3_V>(0);
              WaitFlag<HardEvent::MTE3_V>(0);

              if (hasSecond) {
                FilterOneCompMir(isIm, p1, sub, norm, outSub,
                         spec1Full[sub * 8192U], spec0Full,
                         aVec1, dVec1, baseP0, row0P0, basePPos, row0PPos, tmpMir, t0, idxChk);
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                DataCopy(compGm[compBase + static_cast<uint64_t>(p1) * 16384ULL + static_cast<uint64_t>(sub) * 8192ULL], outSub, 8192);
                SetFlag<HardEvent::MTE3_V>(0);
                WaitFlag<HardEvent::MTE3_V>(0);
              }
            }
            PipeBarrier<PIPE_ALL>();
            SyncAll<true>();
          }
          SyncAll<false>();
          if (pair + 1U < numPairs) {
            SyncAll<false>();
          }
        }
      }
      return;
    }

    // BH_ONE == true:
    constexpr uint32_t SW2_TILES_PER_PAIR = SPLIT_SW2_P ? 64U : R;
    uint32_t K = 0U, fullWaves = 0U;
    bool hasHalfTail = false;
    GetSchedule(SW2_TILES_PER_PAIR, ALLOW_HALF_TAIL, group, numPairs, blocks, K, fullWaves, hasHalfTail);
    if (K == 0U) {
      return;
    }

    const DataCopyParams dpFull1024In{16, 32, 32, 0};
    const DataCopyParams dpFull1024Out{16, 32, 0, 32};
    const DataCopyParams dpTail1024In{16, 16, 48, 0};
    const DataCopyParams dpTail1024Out{16, 16, 0, 48};
    const DataCopyParams dpTail512In{16, 16, 16, 0};
    const DataCopyParams dpTail512Out{16, 16, 0, 16};

    constexpr uint32_t HBUF_ALIGN = ((HBUF_ELEMS + 255U) & ~255U);
    constexpr uint32_t EDPOS_OFF  = (2U * HBUF_ALIGN < 16384U) ? 16384U : (2U * HBUF_ALIGN);
    LocalTensor<half> hBuf       = workBase[0];
    LocalTensor<half> tmpT       = workBase[HBUF_ALIGN];
    LocalTensor<half> edPos      = workBase[EDPOS_OFF];
    LocalTensor<half> edNeg      = workBase[EDPOS_OFF + 8192U];
    LocalTensor<int32_t> idxHalf = workBase[EDPOS_OFF + 16384U].ReinterpretCast<int32_t>();
    LocalTensor<float> fp32S     = workBase[EDPOS_OFF + 24576U].ReinterpretCast<float>();
    LocalTensor<half> fRe        = workBase[0];
    LocalTensor<half> fIm        = workBase[8192];

    uint32_t cachedP = 0xFFFFFFFFU, cachedQStart = 0xFFFFFFFFU, cachedQCur = 0U;
    for (uint32_t t = 0U; t < K; ++t) {
      uint32_t pair = 0U, p = 0U, qStart = 0U;
      bool isHalf = false;
      ResolveSweep2Tile(t, group, fullWaves, hasHalfTail, numPairs, blocks, pair, p, qStart, isHalf);
      const uint32_t qCur     = isHalf ? Q_TAIL : Q_FULL;
      const uint32_t width    = qCur * S1;
      const uint32_t totalLen = L_SUB * width;
      const uint32_t step     = (totalLen < 4096U) ? totalLen : 4096U;

      if (p != cachedP || qStart != cachedQStart || qCur != cachedQCur) {
        GatherHSum(edPos, hGm, p, sub, qStart, qCur, hBuf, tmpT, edNeg, idxHalf, negNoWrap, negWrap0);
        if (norm != 0U) {
          Muls(edPos, edPos, static_cast<half>(0.5f), totalLen);
          PipeBarrier<PIPE_V>();
        } else {
          const float sc = 0.5f * static_cast<float>(static_cast<int32_t>(N));
          LocalTensor<float> f0 = fp32S[0];
          for (uint32_t off = 0U; off < totalLen; off += step) {
            Cast<float, half>(f0, edPos[off], RoundMode::CAST_NONE, step);
            PipeBarrier<PIPE_V>();
            Muls(f0, f0, sc, step);
            PipeBarrier<PIPE_V>();
            Cast<half, float>(edPos[off], f0, RoundMode::CAST_RINT, step);
            PipeBarrier<PIPE_V>();
          }
        }
        cachedP = p; cachedQStart = qStart; cachedQCur = qCur;
      }

      const uint64_t pqSubOff = static_cast<uint64_t>(p) * I_STRIDE +
                    static_cast<uint64_t>(sub) * L_SUB * N + static_cast<uint64_t>(qStart) * S1;
      const uint64_t reOff = static_cast<uint64_t>(2U * pair) * PLANE + pqSubOff;
      const bool imWs      = (2U * pair + 1U >= B);
      const GlobalTensor<half> &imB = imWs ? wsGm : outGm;
      const uint64_t imOff = imWs ? pqSubOff : (reOff + PLANE);
      const uint16_t waitF = (t & 1U) ? 2U : 0U;
      const uint16_t doneF = (t & 1U) ? 3U : 1U;

      CrossCoreWaitFlag<2>(waitF);
      if constexpr (SPLIT_SW2_P) {
        if (isHalf) {
          DataCopy(fRe, outGm[reOff], dpTail1024In);
          DataCopy(fIm, imB[imOff], dpTail1024In);
        } else {
          DataCopy(fRe, outGm[reOff], dpFull1024In);
          DataCopy(fIm, imB[imOff], dpFull1024In);
        }
      } else {
        if (isHalf) {
          DataCopy(fRe, outGm[reOff], dpTail512In);
          DataCopy(fIm, imB[imOff], dpTail512In);
        } else {
          DataCopy(fRe, outGm[reOff], totalLen);
          DataCopy(fIm, imB[imOff], totalLen);
        }
      }
      SetFlag<HardEvent::MTE2_V>(0);
      WaitFlag<HardEvent::MTE2_V>(0);

      Mul(fRe, fRe, edPos, totalLen);
      Mul(fIm, fIm, edPos, totalLen);
      PipeBarrier<PIPE_V>();
      if (norm == 0U) {
        Muls(fRe, fRe, static_cast<half>(static_cast<float>(static_cast<int32_t>(S2))), totalLen);
        Muls(fIm, fIm, static_cast<half>(static_cast<float>(static_cast<int32_t>(S2))), totalLen);
        PipeBarrier<PIPE_V>();
      }
      SetFlag<HardEvent::V_MTE3>(0);
      WaitFlag<HardEvent::V_MTE3>(0);

      if constexpr (SPLIT_SW2_P) {
        if (isHalf) {
          DataCopy(outGm[reOff], fRe, dpTail1024Out);
          DataCopy(imB[imOff], fIm, dpTail1024Out);
        } else {
          DataCopy(outGm[reOff], fRe, dpFull1024Out);
          DataCopy(imB[imOff], fIm, dpFull1024Out);
        }
      } else {
        if (isHalf) {
          DataCopy(outGm[reOff], fRe, dpTail512Out);
          DataCopy(imB[imOff], fIm, dpTail512Out);
        } else {
          DataCopy(outGm[reOff], fRe, totalLen);
          DataCopy(imB[imOff], fIm, totalLen);
        }
      }
      CrossCoreSetFlag<2, PIPE_MTE3>(doneF);
      SetFlag<HardEvent::MTE3_MTE2>(0);
      WaitFlag<HardEvent::MTE3_MTE2>(0);
    }
    PipeBarrier<PIPE_ALL>();
  }

  // Gather indices are byte offsets. The first table reverses frequency rows,
  // the second writes packed q slices, and the last two reflect a packed peer.
  __aicore__ inline void FilterBlockIndices(const LocalTensor<int32_t> &idx) {
    // Reverse x in 32-half rows, keeping the two 16-half blocks together.
    for (uint32_t j = 0; j < 8; ++j)
      idx.SetValue(j, static_cast<int32_t>((128U - j / 2U) * 64U + (j % 2U) * 32U));
    auto pack = idx[256], reverse = idx[384], edge = idx[1408];
    for (uint32_t j = 0; j < 16; ++j) {
      pack.SetValue(j, static_cast<int32_t>(2U * j * R * S1));
      reverse.SetValue(j, static_cast<int32_t>(2U * (1023U - j)));
      edge.SetValue(j, static_cast<int32_t>(2U * (HALF_M * S1 + 31U - j)));
    }
    SetFlag<HardEvent::S_V>(0); WaitFlag<HardEvent::S_V>(0);
    for (uint32_t n = 8; n < 256U; n *= 2U) {
      Adds(idx[n], idx, -static_cast<int32_t>(32U * n), n);
      PipeBarrier<PIPE_V>();
    }
    Adds(pack[16], pack, 32, 16);
    PipeBarrier<PIPE_V>();
    for (uint32_t n = 32; n < 128U; n *= 2U) {
      Adds(pack[n], pack, static_cast<int32_t>(2U * n), n);
      PipeBarrier<PIPE_V>();
    }
    for (uint32_t n = 16; n < 1024U; n *= 2U) {
      Adds(reverse[n], reverse, -static_cast<int32_t>(2U * n), n);
      if (n < 256U) Adds(edge[n], edge, -static_cast<int32_t>(n / 16U * R * S1 * 2U), n);
      PipeBarrier<PIPE_V>();
    }
    Adds(edge[256], edge, -32, 256);
    PipeBarrier<PIPE_V>();
  }

  __aicore__ inline void TransposeFilterRows(const GlobalTensor<half> &h, uint32_t p, uint32_t sub,
    bool reflect, const LocalTensor<half> &raw, const LocalTensor<half> &matrix) {
    const uint64_t src = static_cast<uint64_t>(raw.GetPhyAddr());
    const uint64_t dst = static_cast<uint64_t>(matrix.GetPhyAddr());
    uint64_t srcList[16], dstList[16];
    for (uint32_t br = 0; br < 2U; ++br) {
      const bool rotate = reflect && p == 0U;
      const bool wrapRow = rotate && br == 1U;
      const uint32_t off = p * M + (br * 16U + static_cast<uint32_t>(rotate)) * R * M;
      const uint16_t rows = 16U - static_cast<uint16_t>(wrapRow);
      if (!sub) {
        DataCopy(raw, h[off], DataCopyParams{rows, NEG_W / 16U, (R * M - NEG_W) / 16U, 0});
        if (wrapRow) DataCopy(raw[15U * NEG_W], h, NEG_W);
      } else {
        DataCopy(raw, h[off + HALF_M], DataCopyParams{rows, HALF_M / 16U, (R * M - HALF_M) / 16U, 1});
        DataCopy(raw[HALF_M], h[off], DataCopyParams{rows, 1, R * M / 16U - 1U, HALF_M / 16U});
        if (wrapRow) {
          DataCopy(raw[15U * NEG_W], h[HALF_M], HALF_M);
          DataCopy(raw[15U * NEG_W + HALF_M], h, 16);
        }
      }
      SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
      for (uint32_t i = 0; i < 16U; ++i) {
        srcList[i] = src + 2U * (reflect ? 15U - i : i) * NEG_W;
        dstList[i] = dst + 2U * (i * S1 + (reflect ? 1U - br : br) * 16U);
      }
      TransDataTo5HD<half>(dstList, srcList, TransDataTo5HDParams{false, false, BLK_NEG, S1, 1});
      SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);
    }
  }

  // Keep the scaled full-p sum in [x, row] order until all of its q slices
  // and its reflected peer have been packed.
  __aicore__ inline void BuildFullFilter(const LocalTensor<half> &dst, const GlobalTensor<half> &h,
    uint32_t p, uint32_t sub, uint32_t norm, const LocalTensor<int32_t> &indices,
    const LocalTensor<half> &work, bool readRows, uint32_t firstQ, uint32_t lastQ,
    const LocalTensor<half> &peer, bool mirrored);

  __aicore__ inline void PackFilterSlot(const LocalTensor<half> &slot, const LocalTensor<half> &temp, uint32_t qCur) {
    const uint32_t width = qCur * S1;
    CopyRepeatParams copy{16, 1, 1, static_cast<uint16_t>(width / 16U)};
    for (uint32_t col = 0; col < width / 16U; col += 8U) {
      Copy(temp[col * 256U], slot[col * 16U], 128, 16, copy);
    }
    PipeBarrier<PIPE_V>();
    Copy(slot, temp, 128, static_cast<uint8_t>(width * L_SUB / 128U), CopyRepeatParams{1, 1, 8, 8});
    SetFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(0);
  }

  __aicore__ __attribute__((noinline)) void RunVecStagesCold(
    GM_ADDR hAddr, GM_ADDR outAddr, GM_ADDR wsAddr, GM_ADDR tilingAddr,
    uint32_t group, uint32_t sub, uint32_t B, uint32_t numPairs,
    uint32_t Bh, uint32_t norm, uint32_t blocks);

  __aicore__ inline void RunVecHot(GM_ADDR hAddr, GM_ADDR outAddr, GM_ADDR wsAddr, GM_ADDR tilingAddr,
                   uint32_t group, uint32_t sub, uint32_t B, uint32_t numPairs,
                   uint32_t Bh, uint32_t norm, uint32_t blocks) {
    if constexpr (PACKED_OUTER) {
      constexpr uint32_t pairs = R == 32U ? 2U : 8U;
      if (B == 2U * pairs && blocks == 20U && norm) {
        LocalTensor<half> ub(TPosition::VECCALC, 0, 190U * 512U);
        RunVecStages<pairs>(hAddr, outAddr, wsAddr, tilingAddr, group, sub, B, numPairs, Bh, norm, blocks, ub);
        return;
      }
    }
    RunVecStagesCold(hAddr, outAddr, wsAddr, tilingAddr, group, sub, B, numPairs, Bh, norm, blocks);
  }

  template <uint32_t PAIRS = 0U>
  __aicore__ inline void RunVecStages(GM_ADDR hAddr, GM_ADDR outAddr, GM_ADDR wsAddr, GM_ADDR tilingAddr,
                   uint32_t group, uint32_t sub, uint32_t batches, uint32_t runtimePairs,
                   uint32_t Bh, uint32_t runtimeNorm, uint32_t runtimeBlocks, const LocalTensor<half> &ubH);
};

#pragma begin_pipe(V)
template <uint32_t R, uint32_t S1, uint32_t S2, bool BH_ONE>
__aicore__ inline void KernelCubeVecRadix<R, S1, S2, BH_ONE>::FilterPackedQ(const LocalTensor<half> &data, const LocalTensor<half> &coeff,
                   uint32_t width) {
  BinaryRepeatParams rep{1, 1, 1, 32, 32, 16};
  for (uint32_t part = 0; part < 2U; ++part) {
    for (uint32_t halfBlock = 0; halfBlock < 2U; ++halfBlock) {
      const uint32_t off = part * 256U + halfBlock * 128U;
      Mul(data[off], data[off], coeff[halfBlock * 128U], 128, width / 32U, rep);
    }
  }
}

template <uint32_t R, uint32_t S1, uint32_t S2, bool BH_ONE>
__aicore__ inline void KernelCubeVecRadix<R, S1, S2, BH_ONE>::BuildFullFilter(const LocalTensor<half> &dst, const GlobalTensor<half> &h,
  uint32_t p, uint32_t sub, uint32_t norm, const LocalTensor<int32_t> &indices,
  const LocalTensor<half> &work, bool readRows, uint32_t firstQ, uint32_t lastQ,
  const LocalTensor<half> &peer, bool mirrored) {
  constexpr uint32_t planeRows = S1 * NEG_W, perQ = S1 * L_SUB;
  auto sum = work, neg = work[planeRows], tmp = work[2U * planeRows];
  auto ix = indices.template ReinterpretCast<uint32_t>();
  GatherRepeatParams gp{1, 8};
  if (readRows) {
    const uint32_t side = p > R / 2U ? 1U - sub : sub;
    TransposeFilterRows(h, p, side, false, tmp, sum);
    TransposeFilterRows(h, (R - p) % R, 1U - side, true, tmp, neg);
    PipeBarrier<PIPE_V>();
    constexpr uint32_t n = 128U * S1;
    for (uint32_t x = 0; x < HALF_M; x += 128U) {
      Gatherb<uint16_t>(tmp.template ReinterpretCast<uint16_t>(),
               neg[(HALF_M - 128U - x) * S1].template ReinterpretCast<uint16_t>(), ix, n / 128U, gp);
      PipeBarrier<PIPE_V>();
      Add(sum[x * S1], sum[x * S1], tmp, n);
      PipeBarrier<PIPE_V>();
    }
    Add(sum[HALF_M * S1], sum[HALF_M * S1], neg, S1);
    PipeBarrier<PIPE_V>();
    if (norm) {
      Muls(sum, sum, static_cast<half>(0.5f), (HALF_M + 1U) * S1);
    } else {
      auto f = tmp.template ReinterpretCast<float>();
      for (uint32_t off = 0; off < (HALF_M + 1U) * S1; off += n) {
        const uint32_t size = off == HALF_M * S1 ? S1 : n;
        Cast<float, half>(f, sum[off], RoundMode::CAST_NONE, size);
        PipeBarrier<PIPE_V>(); Muls(f, f, 0.5f * N, size); PipeBarrier<PIPE_V>();
        Cast<half, float>(sum[off], f, RoundMode::CAST_RINT, size);
        PipeBarrier<PIPE_V>();
      }
    }
    PipeBarrier<PIPE_V>();
  }
  if (mirrored) {
    PipeBarrier<PIPE_V>();
    uint32_t q = firstQ;
    if (q == 0U) {
      Gather(dst.template ReinterpretCast<uint16_t>(), sum.template ReinterpretCast<uint16_t>(), ix[1408], 0U, perQ);
      Gather(dst[perQ].template ReinterpretCast<uint16_t>(), peer[(R - 1U) * perQ].template ReinterpretCast<uint16_t>(),
           ix[384U + perQ], 0U, perQ);
      q = 2U;
    }
    for (; q < lastQ; q += 2U)
      Gather(dst[q * perQ].template ReinterpretCast<uint16_t>(), peer[(R - q - 1U) * perQ].template ReinterpretCast<uint16_t>(),
           ix[384], 0U, 2U * perQ);
  } else {
    for (uint32_t q = firstQ; q < lastQ; q += 4U)
      Gatherb<uint16_t>(dst[q * perQ].template ReinterpretCast<uint16_t>(),
               sum[q * S1].template ReinterpretCast<uint16_t>(), ix[256], 4U * perQ / 128U, gp);
  }
  SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);
}

template <uint32_t R, uint32_t S1, uint32_t S2, bool BH_ONE>
__aicore__ __attribute__((noinline)) void KernelCubeVecRadix<R, S1, S2, BH_ONE>::RealVec(GM_ADDR h, GM_ADDR out, GM_ADDR tiling,
  uint32_t group, uint32_t sub, uint32_t norm) {
  GlobalTensor<half> hGm, outGm, tbl;
  hGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(h), 2U * PLANE);
  outGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(out), 2U * PLANE);
  tbl.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(tiling) + 16);
  LocalTensor<int32_t> idx(TPosition::VECCALC, 0, NEG_TBL_I32);
  LocalTensor<half> coeff(TPosition::VECCALC, NEG_TBL_I32 * sizeof(int32_t),
              190U * 512U - 2U * NEG_TBL_I32);
  auto work = coeff[L_SUB * N];
  const uint32_t p = group;
  const bool edge = (p == 0U || p == R / 2U);
  const uint32_t ch = edge ? (p == 0U ? 0U : 1U) : 2U * p;
  if (!edge) {
    constexpr uint32_t lut = VR_IDX_BASE + VR_IDX_U16 + R * 4096U
      + 18U * WR_ELEMS + 9U * 4096U;
    auto offsets = work[32768U].template ReinterpretCast<uint32_t>();
    auto pos = work[0], neg = work[8704U], reflected = work[17408U];
    auto posCols = work[40960U], negCols = work[49664U];
    DataCopy(offsets.template ReinterpretCast<half>(), tbl[lut], 2048U);
    const DataCopyParams rows{16, 32, 480, 1};
    const DataCopyParams wrap{16, 1, 511, 32};
    const DataCopyParams readHalf{8, 64, 64, 0};
    const DataCopyParams writeHalf{8, 64, 0, 64};
    for (uint32_t batch = 0; batch < 2U; ++batch) {
      const uint16_t flagBase = static_cast<uint16_t>(batch * 4U);
      const uint64_t batchOff = static_cast<uint64_t>(batch) * PLANE;
      DataCopy(pos, hGm[batchOff + (p + R * sub * 16U) * M], rows);
      const uint64_t mirror = batchOff + (R - p + R * (1U - sub) * 16U) * M;
      DataCopy(neg, hGm[mirror], rows);
      DataCopy(neg[512U], hGm[mirror], wrap);
      SetFlag<HardEvent::MTE2_V>(0);
      WaitFlag<HardEvent::MTE2_V>(0);
      uint64_t srcList[16], dstList[16];
      for (uint32_t y = 0; y < 16U; ++y) {
        srcList[y] = static_cast<uint64_t>(pos.GetPhyAddr()) + y * 528U * sizeof(half);
        dstList[y] = static_cast<uint64_t>(posCols.GetPhyAddr()) + y * 16U * sizeof(half);
      }
      TransDataTo5HD<half>(dstList, srcList, TransDataTo5HDParams{false, false, 32, 16, 1});
      for (uint32_t y = 0; y < 16U; ++y) {
        srcList[y] = static_cast<uint64_t>(neg.GetPhyAddr()) + (15U - y) * 528U * sizeof(half);
        dstList[y] = static_cast<uint64_t>(negCols.GetPhyAddr()) + y * 16U * sizeof(half);
      }
      TransDataTo5HD<half>(dstList, srcList, TransDataTo5HDParams{false, false, 33, 16, 1});
      PipeBarrier<PIPE_V>();
      const GatherRepeatParams gather{1, 8};
      for (uint32_t halfQ = 0; halfQ < 2U; ++halfQ) {
        auto gain = coeff[halfQ * 4096U];
        Gatherb<uint16_t>(gain.template ReinterpretCast<uint16_t>(), posCols.template ReinterpretCast<uint16_t>(),
                  offsets[halfQ * 256U], 32, gather);
        Gatherb<uint16_t>(reflected.template ReinterpretCast<uint16_t>(), negCols.template ReinterpretCast<uint16_t>(),
                  offsets[512U + halfQ * 256U], 32, gather);
        PipeBarrier<PIPE_V>();
        Add(gain, gain, reflected, 4096U);
        PipeBarrier<PIPE_V>();
        Muls(gain, gain, static_cast<half>(0.5f), 4096U);
        PipeBarrier<PIPE_V>();
      }
      if (batch == 1U) {
        WaitFlag<HardEvent::MTE3_MTE2>(0);
      }
      const uint64_t off = batchOff + ch * I_STRIDE + sub * 1024U;
      for (uint32_t halfQ = 0; halfQ < 2U; ++halfQ) {
        auto gain = coeff[halfQ * 4096U];
        auto tile = work[60416U + halfQ * 8192U];
        CrossCoreWaitFlag<2>(flagBase + 2U * halfQ);
        DataCopy(tile, outGm[off + halfQ * I_STRIDE], readHalf);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        BinaryRepeatParams rep{1, 1, 1, 64, 64, 32};
        for (uint32_t component = 0; component < 2U; ++component) {
          for (uint32_t fragment = 0; fragment < 4U; ++fragment) {
            const uint32_t gainOff = fragment * 128U;
            const uint32_t dataOff = component * 512U + gainOff;
            Mul(tile[dataOff], tile[dataOff], gain[gainOff], 128, R / 2U, rep);
          }
        }
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(outGm[off + halfQ * I_STRIDE], tile, writeHalf);
        CrossCoreSetFlag<2, PIPE_MTE3>(flagBase + 2U * halfQ + 1U);
      }
      if (batch == 0U) {
        SetFlag<HardEvent::MTE3_MTE2>(0);
        SetFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(0);
      }
    }
    return;
  }
  DataCopy(idx.ReinterpretCast<half>(), tbl[VR_IDX_BASE], 2U * NEG_TBL_I32);
  SetFlag<HardEvent::MTE2_V>(0);
  WaitFlag<HardEvent::MTE2_V>(0);
  constexpr uint32_t length = I_STRIDE / 2U;
  const DataCopyParams stripe{static_cast<uint16_t>(length / 512U), 16, 16, 0};
  const DataCopyParams store{stripe.blockCount, 16, 0, 16};
  for (uint32_t batch = 0; batch < 2U; ++batch) {
    const uint16_t flagBase = static_cast<uint16_t>(batch * 4U);
    BuildTwoAxisEdSlot(coeff, hGm[static_cast<uint64_t>(batch) * PLANE], p, 0, R, sub, norm,
               idx, idx[Q_FULL * S1], work);
    PackFilterSlot(coeff, work, R);
    const uint64_t base = static_cast<uint64_t>(batch) * PLANE + ch * I_STRIDE + sub * 256U;
    for (uint32_t halfQ = 0; halfQ < 2U; ++halfQ) {
      auto tile = work[halfQ * length / 2U];
      auto hTile = coeff[halfQ * L_SUB * N / 2U];
      const uint64_t off = base + halfQ * length;
      CrossCoreWaitFlag<2>(flagBase + 2U * halfQ);
      DataCopy(tile, outGm[off], stripe);
      SetFlag<HardEvent::MTE2_V>(0);
      WaitFlag<HardEvent::MTE2_V>(0);
      Mul(tile, tile, hTile, length / 2U);
      SetFlag<HardEvent::V_MTE3>(0);
      WaitFlag<HardEvent::V_MTE3>(0);
      DataCopy(outGm[off], tile, store);
      CrossCoreSetFlag<2, PIPE_MTE3>(flagBase + 2U * halfQ + 1U);
    }
    if (batch == 0U) {
      PipeBarrier<PIPE_ALL>();
    }
  }
}

template <uint32_t R, uint32_t S1, uint32_t S2, bool BH_ONE>
template <uint32_t PAIRS>
__aicore__ inline void KernelCubeVecRadix<R, S1, S2, BH_ONE>::RunVecStages(GM_ADDR hAddr, GM_ADDR outAddr, GM_ADDR wsAddr, GM_ADDR tilingAddr,
                 uint32_t group, uint32_t sub, uint32_t batches, uint32_t runtimePairs,
                 uint32_t Bh, uint32_t runtimeNorm, uint32_t runtimeBlocks, const LocalTensor<half> &ubH) {
  const uint32_t B = PAIRS ? 2U * PAIRS : batches;
  const uint32_t numPairs = PAIRS ? PAIRS : runtimePairs;
  const uint32_t blocks = PAIRS ? 20U : runtimeBlocks;
  const uint32_t norm = PAIRS ? 1U : runtimeNorm;
  GlobalTensor<half> hGm, outGm, wsGm, tblGm;
  hGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(hAddr), static_cast<uint64_t>(Bh) * PLANE);
  outGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(outAddr), static_cast<uint64_t>(B) * PLANE);
  wsGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(wsAddr), PLANE);
  tblGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(tilingAddr) + 16, VR_IDX_BASE + VR_IDX_U16);

  constexpr bool COMPACT_TW      = (!BH_ONE && R == 32U);
  constexpr uint32_t TW_SUB_H    = 16U * M;
  constexpr bool fullFilter = PACKED_OUTER;
  constexpr uint32_t slots = SPLIT_SW2_P ? 3U : MAX_ED_SLOTS;
  constexpr uint32_t idxHalfs = fullFilter ? 4096U : VR_IDX_U16;
  constexpr uint32_t ED_SLOT_LEN = L_SUB * (fullFilter ? R : Q_FULL) * S1;
  constexpr uint32_t IDX_OFF_H   = TWO_AXIS ? 0U : (COMPACT_TW ? 2048U : (2U * TW_SUB_H));
  constexpr uint32_t WORK_OFF_H  = TWO_AXIS ? (idxHalfs + slots * ED_SLOT_LEN) : (IDX_OFF_H + VR_IDX_U16);

  LocalTensor<int32_t> idxTbl = ubH[IDX_OFF_H].ReinterpretCast<int32_t>();
  LocalTensor<half> edPacked  = ubH[idxHalfs];
  LocalTensor<half> workBase  = ubH[WORK_OFF_H];

  // Transposition and the non-normalized float conversion reuse the same scratch.
  constexpr uint32_t scratch = 16U * NEG_W > 8192U ? 16U * NEG_W : 8192U;
  static_assert(!fullFilter || WORK_OFF_H + 2U * S1 * NEG_W + scratch <= 190U * 512U);

  const uint32_t aivId = static_cast<uint32_t>(GetBlockIdx());
  const uint32_t totalAivs = blocks * 2U;

  if ((B & 1U) != 0U) {
    Duplicate(workBase[0], static_cast<half>(0.0f), 8192);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    for (uint64_t off = static_cast<uint64_t>(aivId) * 8192ULL; off < PLANE; off += static_cast<uint64_t>(totalAivs) * 8192ULL) {
      DataCopy(wsGm[off], workBase[0], 8192);
    }
    PipeBarrier<PIPE_ALL>();
  }

  if ((B & 1U) != 0U) {
    SyncAll<false>();
  }
  LocalTensor<half> tMReH = COMPACT_TW ? ubH[0] : workBase[0];
  LocalTensor<half> tMImH = COMPACT_TW ? ubH[M] : workBase[M];
  if constexpr (!TWO_AXIS) {
    DataCopy(tMReH, tblGm[TM_BASE], M);
    DataCopy(tMImH, tblGm[TM_BASE + M], M);
  }
  if constexpr (fullFilter) {
    FilterBlockIndices(idxTbl);
  } else {
    DataCopy(idxTbl.ReinterpretCast<half>(), tblGm[VR_IDX_BASE], VR_IDX_U16);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
  }

  LocalTensor<half> twSubRe = COMPACT_TW ? workBase[0]        : ubH[0];
  LocalTensor<half> twSubIm = COMPACT_TW ? workBase[TW_SUB_H] : ubH[TW_SUB_H];
  if constexpr (!TWO_AXIS && !COMPACT_TW) {
    for (uint32_t rep = 0U; rep < 16U; ++rep) {
      Copy(twSubRe[rep * M], tMReH[0], 128, static_cast<uint8_t>(M / 128U), CopyRepeatParams{1, 1, 8, 8});
      Copy(twSubIm[rep * M], tMImH[0], 128, static_cast<uint8_t>(M / 128U), CopyRepeatParams{1, 1, 8, 8});
    }
    PipeBarrier<PIPE_V>();
  }

  if constexpr (TWO_AXIS) {
    constexpr uint32_t SW2_TILES_PER_PAIR = SPLIT_SW2_P ? 64U : R;
    uint32_t K = 0U, fullWaves = 0U;
    bool hasHalfTail = false;
    GetSchedule(SW2_TILES_PER_PAIR, ALLOW_HALF_TAIL, group, numPairs, blocks, K, fullWaves, hasHalfTail);

    uint32_t slotKey[slots], qFirst[slots], qLast[slots];
    uint32_t numUniq = 0U;
    const uint32_t lookahead = K < 8U ? K : 8U;
    bool complete = K <= lookahead;
    for (uint32_t t = 0; t < lookahead; ++t) {
      uint32_t pair, pTile, q;
      bool halfTile;
      ResolveSweep2Tile(t, group, fullWaves, hasHalfTail, numPairs, blocks, pair, pTile, q, halfTile);
      const uint32_t count = halfTile || (!SPLIT_SW2_P && !(numPairs & 1U)) ? 8U : 16U;
      uint32_t slot = 0;
      while (slot < numUniq && slotKey[slot] != pTile) ++slot;
      if (slot == slots) {
        complete = false;
      } else if (slot == numUniq) {
        slotKey[numUniq++] = pTile;
        qFirst[slot] = q; qLast[slot] = q + count;
      } else if (qFirst[slot] != q || qLast[slot] != q + count) {
        qFirst[slot] = 0; qLast[slot] = R;
      }
    }
    uint32_t built = 0;
    for (uint32_t first = 0; first < numUniq; ++first) {
      if (built & (1U << first)) continue;
      const uint32_t pTile = slotKey[first];
      uint32_t mate = first + 1U;
      while (mate < numUniq && slotKey[mate] != R - pTile) ++mate;
      const bool full = mate < numUniq || !complete;
      auto coeff = edPacked[first * ED_SLOT_LEN];
      BuildFullFilter(coeff, hGm, pTile, sub, norm, idxTbl, workBase, true,
              full ? 0U : qFirst[first], full ? R : qLast[first], coeff, false);
      if (mate < numUniq) {
        BuildFullFilter(edPacked[mate * ED_SLOT_LEN], hGm, slotKey[mate], sub, norm, idxTbl, workBase, false,
                complete ? qFirst[mate] : 0U, complete ? qLast[mate] : R, coeff, true);
        built |= 1U << mate;
      }
    }

    if (K > 0U) {
      for (uint32_t t = 0U; t < K; ++t) {
        const uint32_t bank = t & 1U;
        LocalTensor<half> fRe = workBase[bank * 16384U];
        LocalTensor<half> fIm = fRe[8192U];
        if (t >= 2U) WaitFlag<HardEvent::MTE3_MTE2>(bank);
        uint32_t pair = 0U, pTile = 0U, qStart = 0U;
        bool isHalf = false;
        ResolveSweep2Tile(t, group, fullWaves, hasHalfTail, numPairs, blocks, pair, pTile, qStart, isHalf);
        const uint32_t qCur     = isHalf ? Q_TAIL : Q_FULL;
        const uint32_t totalLen = L_SUB * qCur * S1;
        const uint32_t key      = pTile;

        uint32_t slot = slots - 1U;
        bool found = false;
        for (uint32_t s = 0U; s < numUniq; ++s) {
          if (slotKey[s] == key) {
            slot = s;
            found = true;
            break;
          }
        }
        if (!found) {
          if (numUniq < slots) slot = numUniq++;
          SetFlag<HardEvent::MTE3_MTE2>(3);
          WaitFlag<HardEvent::MTE3_MTE2>(3);
          slotKey[slot] = key;
          BuildFullFilter(edPacked[slot * ED_SLOT_LEN], hGm, pTile, sub, norm, idxTbl,
                  workBase, true, 0, R, edPacked, false);
          SetFlag<HardEvent::V_MTE2>(1);
          WaitFlag<HardEvent::V_MTE2>(1);
        }
        LocalTensor<half> edSlot = edPacked[slot * ED_SLOT_LEN + qStart * S1 * L_SUB];

        const uint32_t width = qCur * S1;
        const uint32_t localSub = pTile > R / 2U ? 1U - sub : sub;
        if (!SPLIT_SW2_P && (numPairs & 1U) == 0U && !isHalf) {
          const uint64_t off = 2U * pair * PLANE + pTile * I_STRIDE + qStart * S1 + localSub * N;
          const DataCopyParams rd{16, 16, (2U * N - 256U) / 16U, 0};
          const DataCopyParams wr{16, 16, 0, (2U * N - 256U) / 16U};
          CrossCoreWaitFlag<2>(bank * 2U);
          for (uint32_t box = 0; box < 4U; ++box)
            DataCopy(fRe[box * 4096U], outGm[off + box * PLANE], rd);
          SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
          const BinaryRepeatParams rep{1, 1, 1, 128, 128, 32};
          for (uint32_t member = 0; member < 2U; ++member)
            for (uint32_t row = 0; row < 2U; ++row)
              for (uint32_t z = 0; z < 2U; ++z)
                for (uint32_t frag = 0; frag < 2U; ++frag) {
                  const uint32_t off = ((member * 2U + row) * 2U + z) * 256U + frag * 128U;
                  Mul(fRe[off], fRe[off], edSlot[row * 256U + frag * 128U], 128, 8, rep);
                }
          if (!norm) {
            PipeBarrier<PIPE_V>();
            Muls(fRe, fRe, static_cast<half>(static_cast<float>(static_cast<int32_t>(S1))), 16384U);
          }
          SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
          for (uint32_t box = 0; box < 4U; ++box)
            DataCopy(outGm[off + box * PLANE], fRe[box * 4096U], wr);
          CrossCoreSetFlag<2, PIPE_MTE3>(bank * 2U + 1U);
          if (t + 2U < K) SetFlag<HardEvent::MTE3_MTE2>(bank);
          continue;
        }
        const uint32_t filterOff = localSub * (width == 256U ? N : 256U);
        const uint64_t pqSubOff = static_cast<uint64_t>(pTile) * I_STRIDE + filterOff + qStart * S1;
        const uint16_t pitch = static_cast<uint16_t>(width == 256U ? 2U * N : N);
        const uint16_t chunks = static_cast<uint16_t>(totalLen / 256U);
        const DataCopyParams nzIn{chunks, 16, static_cast<uint16_t>(pitch / 16U - 16U), 0};
        const DataCopyParams nzOut{chunks, 16, 0, static_cast<uint16_t>(pitch / 16U - 16U)};
        const uint64_t reOff = static_cast<uint64_t>(2U * pair) * PLANE + pqSubOff;
        const bool imWs      = (2U * pair + 1U >= B);
        const GlobalTensor<half> &imB = imWs ? wsGm : outGm;
        const uint64_t imOff = imWs ? pqSubOff : (reOff + PLANE);
        const uint16_t waitF = (t % 2U) * 2U;
        const uint16_t doneF = waitF + 1U;

        CrossCoreWaitFlag<2>(waitF);
        DataCopy(fRe, outGm[reOff], nzIn);
        DataCopy(fIm, imB[imOff], nzIn);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);

        FilterPackedQ(fRe, edSlot, width);
        FilterPackedQ(fIm, edSlot[totalLen / 2U], width);
        if (norm == 0U) {
          PipeBarrier<PIPE_V>();
          Muls(fRe, fRe, static_cast<half>(static_cast<float>(static_cast<int32_t>(S1))), totalLen);
          Muls(fIm, fIm, static_cast<half>(static_cast<float>(static_cast<int32_t>(S1))), totalLen);
        }
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);

        DataCopy(outGm[reOff], fRe, nzOut);
        DataCopy(imB[imOff], fIm, nzOut);
        CrossCoreSetFlag<2, PIPE_MTE3>(doneF);
        if (t + 2U < K) SetFlag<HardEvent::MTE3_MTE2>(bank);
      }
      PipeBarrier<PIPE_ALL>();
    }
    return;
  }

  if constexpr (OVERLAP_C4_AD) {
    constexpr uint32_t NEG_ONE_I32 = Q_FULL * S1;
    LocalTensor<int32_t> negNoWrap = idxTbl[0];
    LocalTensor<int32_t> negWrap0  = idxTbl[NEG_ONE_I32];
    LocalTensor<half> aVec         = workBase[0];
    LocalTensor<half> dVec         = workBase[8192];
    LocalTensor<half> hBuf         = workBase[16384];
    LocalTensor<half> tmpT         = workBase[25088];
    LocalTensor<half> tmpNeg       = workBase[33792];
    LocalTensor<int32_t> idxHalf   = workBase[41984].ReinterpretCast<int32_t>();
    LocalTensor<float> fp32S       = workBase[50176].ReinterpretCast<float>();
    if (numPairs > 0U && group < 16U) {
      BuildADPairFromHSum(aVec, dVec, hGm, 0U, group, sub, (1U >= B), norm,
                hBuf, tmpT, tmpNeg, idxHalf, fp32S, negNoWrap, negWrap0);
      SetFlag<HardEvent::V_MTE2>(0);
      WaitFlag<HardEvent::V_MTE2>(0);
    }
  }

  constexpr uint32_t OUTER_ST_BASE = OVERLAP_C4_AD ? 16384U : (COMPACT_TW ? (2U * TW_SUB_H) : 0U);
  LocalTensor<half> stRe = workBase[OUTER_ST_BASE];
  LocalTensor<half> stIm = workBase[OUTER_ST_BASE + TW_SUB_H];
  LocalTensor<half> w0   = workBase[OUTER_ST_BASE + 2U * TW_SUB_H];
  LocalTensor<half> w1   = workBase[OUTER_ST_BASE + 2U * TW_SUB_H + 4096U];
  LocalTensor<half> w2   = workBase[OUTER_ST_BASE + 2U * TW_SUB_H + 8192U];
  LocalTensor<half> w3   = workBase[OUTER_ST_BASE + 2U * TW_SUB_H + 12288U];

  if constexpr (COMPACT_TW) {
    for (uint32_t rep = 0U; rep < 16U; ++rep) {
      Copy(twSubRe[rep * M], tMReH[0], 128, static_cast<uint8_t>(M / 128U), CopyRepeatParams{1, 1, 8, 8});
      Copy(twSubIm[rep * M], tMImH[0], 128, static_cast<uint8_t>(M / 128U), CopyRepeatParams{1, 1, 8, 8});
    }
    PipeBarrier<PIPE_V>();
  }
  VecOuterSweep(false, false, static_cast<half>(1.0f), outGm, wsGm,
          group, sub, B, numPairs, blocks, twSubRe, twSubIm, stRe, stIm, w0, w1, w2, w3);
  SyncAll<false>();

  VecCenterSweep2(hGm, outGm, wsGm, group, sub, B, numPairs, norm, blocks, idxTbl, workBase);
  SyncAll<false>();

  if constexpr (COMPACT_TW) {
    for (uint32_t rep = 0U; rep < 16U; ++rep) {
      Copy(twSubRe[rep * M], tMReH[0], 128, static_cast<uint8_t>(M / 128U), CopyRepeatParams{1, 1, 8, 8});
      Copy(twSubIm[rep * M], tMImH[0], 128, static_cast<uint8_t>(M / 128U), CopyRepeatParams{1, 1, 8, 8});
    }
    PipeBarrier<PIPE_V>();
  }
  VecOuterSweep(true, (norm == 0U), static_cast<half>(static_cast<float>(static_cast<int32_t>(R))), outGm, wsGm,
          group, sub, B, numPairs, blocks, twSubRe, twSubIm, stRe, stIm, w0, w1, w2, w3);
  PipeBarrier<PIPE_ALL>();
}

template <uint32_t R, uint32_t S1, uint32_t S2, bool BH_ONE>
__aicore__ __attribute__((noinline)) void KernelCubeVecRadix<R, S1, S2, BH_ONE>::RunVecStagesCold(
  GM_ADDR hAddr, GM_ADDR outAddr, GM_ADDR wsAddr, GM_ADDR tilingAddr,
  uint32_t group, uint32_t sub, uint32_t B, uint32_t numPairs,
  uint32_t Bh, uint32_t norm, uint32_t blocks) {
  TPipe pipe;
  TBuf<TPosition::VECCALC> ubBuf;
  pipe.InitBuffer(ubBuf, 190 * 1024);
  RunVecStages(hAddr, outAddr, wsAddr, tilingAddr, group, sub, B, numPairs, Bh, norm, blocks, ubBuf.Get<half>());
}
#pragma end_pipe

}  // namespace fps_cube_factored
