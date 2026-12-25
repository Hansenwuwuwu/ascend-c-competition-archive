#pragma once
// Regime 2-F32: L1 Single-Plane Resident Native FP32 Cube 2D Real Hartley (MIX_AIC_1_2, 0 B WS).
// Covers DTYPE_MODE == 1 (float32), N == 128, M == 128, B >= 1, Bh in {1, B}, norm in {0, 1}.
// Architecture:
//   - Single 64 KiB FP32 NZ basis table in L1 feeds H (LoadData2D) and H^T (LoadData3D enTranspose).
//   - 2-way N/K=64+64 streaming pipeline: L0C -> L2(NZ channelSplit) -> L0B direct (load_gm_to_cb, bypasses L1/MTE1).
//   - 2-half M=64+64 ping-pong overlaps AIV filter halves 0/1 completely behind Mmad 2_bot and Mmad 3a,
//     with AIV Half-1 gain synthesis deferred after Half-0 release so Half-0 is pre-armed on flag 3.

#include "kernel_operator.h"
#include "fused_prop_step_tiling.h"

namespace fps_cube128_f32 {
using namespace AscendC;

constexpr uint32_t SquareFreqF32(uint32_t r) {
  const uint32_t u = (r / 32U) * 16U + (r % 16U);
  return (r & 16U) ? (u == 0U ? 64U : 128U - u) : u;
}

struct alignas(512) SquareBasisF32 {
  uint32_t values[128 * 128];
};

struct alignas(32) SquareOffsetsF32 {
  uint32_t values[3][8][128];
};

constexpr uint32_t CasScaledBits(uint32_t phaseMod) {
  // Exact IEEE-754 float32 bits of (sqrt(2) / 16) * cos(2 * pi * q / 128) for q = 0..32.
  constexpr uint32_t quadrant[33] = {
    0x3db504f3U, 0x3db4cd21U, 0x3db425ceU, 0x3db30f61U,
    0x3db18a86U, 0x3daf982bU, 0x3dad3986U, 0x3daa700cU,
    0x3da73d75U, 0x3da3a3b9U, 0x3d9fa512U, 0x3d9b43f5U,
    0x3d968317U, 0x3d916566U, 0x3d8bee0aU, 0x3d862061U,
    0x3d800000U, 0x3d73215cU, 0x3d65acc6U, 0x3d57aa8bU,
    0x3d49234eU, 0x3d3a2005U, 0x3d2aa9f2U, 0x3d1aca9eU,
    0x3d0a8bd4U, 0x3cf3ef2fU, 0x3cd23045U, 0x3cafefbbU,
    0x3c8d42afU, 0x3c547d09U, 0x3c0df1a9U, 0x3b8e1d7bU,
    0x00000000U,
  };
  const uint32_t phase = (phaseMod + 128U - 16U) & 127U;
  const uint32_t q = phase > 64U ? (128U - phase) : phase;
  return q > 32U ? (quadrant[64U - q] | 0x80000000U) : quadrant[q];
}

// Single 64 KiB basis table stored in FP32 NZ layout (16 col-strips of 128 x 8 floats):
//   H[r, x] at ((x / 8) * 8 + (r / 16)) * 128 + (r % 16) * 8 + (x % 8).
constexpr SquareBasisF32 MakeSquareBasisNzF32() {
  SquareBasisF32 t{};
  for (uint32_t r = 0U; r < 128U; ++r) {
    const uint32_t k = SquareFreqF32(r);
    for (uint32_t x = 0U; x < 128U; ++x) {
      const uint32_t tile = ((x / 8U) * 8U + (r / 16U)) * 128U;
      t.values[tile + (r % 16U) * 8U + (x % 8U)] = CasScaledBits((k * x) & 127U);
    }
  }
  return t;
}

constexpr SquareOffsetsF32 MakeSquareOffsetsF32() {
  SquareOffsetsF32 t{};
  for (uint32_t row = 0U; row < 8U; ++row) {
    for (uint32_t v = 0U; v < 128U; ++v) {
      const uint32_t k = SquareFreqF32(v);
      t.values[0][row][v] = 4U * (row * 128U + k);
      t.values[1][row][v] = 4U * (row * 128U + ((128U - k) & 127U));
      t.values[2][row][v] = 4U * ((7U - row) * 128U + ((128U - v) & 127U));
    }
  }
  return t;
}

static constexpr __gm__ SquareBasisF32 squareBasisNzF32 = MakeSquareBasisNzF32();
static constexpr __gm__ SquareOffsetsF32 squareOffsetsF32 = MakeSquareOffsetsF32();

class KernelCube128F32 {
public:
  __aicore__ inline void Run(GM_ADDR field, GM_ADDR h, GM_ADDR out, GM_ADDR tiling) {
    if ASCEND_IS_AIC {
      RunCube(field, out, tiling, static_cast<uint32_t>(GetBlockIdx()));
    }
    if ASCEND_IS_AIV {
      RunVec(h, out, tiling,
             static_cast<uint32_t>(GetBlockIdx()) / 2U,
             static_cast<uint32_t>(GetSubBlockIdx()));
    }
  }

private:
  static constexpr uint32_t N = 128U;
  static constexpr uint32_t M = 128U;
  static constexpr uint32_t PLANE = N * M;
  static constexpr uint32_t HALF_N = N / 2U;
  static constexpr uint32_t HALF_PLANE = HALF_N * M;
  static constexpr uint32_t HROWS = 16U;
  static constexpr uint32_t HCOUNT = HROWS * M;       // 2048 floats = 8 KiB
  static constexpr uint32_t QUAD_PLANE = 2U * HCOUNT; // 4096 floats = 16 KiB
  static constexpr uint32_t BLK8 = 8U * M;

  __aicore__ inline void LoadFwdSplit(const LocalTensor<float> &aLo,
                                      const LocalTensor<float> &aHi,
                                      const LocalTensor<float> &basisL1) {
    LoadData2DParams ld{};
    ld.repeatTimes = 8U;
    ld.srcStride = 8U;
    #pragma unroll
    for (uint32_t m = 0U; m < 8U; ++m) {
      LoadData(aLo[m * 1024U], basisL1[m * 128U], ld);
    }
    #pragma unroll
    for (uint32_t m = 0U; m < 8U; ++m) {
      LoadData(aHi[m * 1024U], basisL1[HALF_PLANE + m * 128U], ld);
    }
  }

  __aicore__ inline void LoadInvHalf(const LocalTensor<float> &dst,
                                     const LocalTensor<float> &basisL1,
                                     uint64_t mPos) {
    LoadData3DParamsV2Pro ld3d{};
    ld3d.channelSize = N;
    ld3d.enTranspose = true;
    ld3d.extConfig = (mPos << 48) | (0ULL << 32) | (64ULL << 16) | 128ULL;
    LoadData<float>(dst, basisL1, ld3d);
  }

  __aicore__ inline void FixpipeNz64(__gm__ float *dst, const LocalTensor<float> &src) {
    copy_matrix_cc_to_gm(dst, (__cc__ float *)src.GetPhyAddr(), 0,
                         64, 128, 128, 128, 3,
                         QuantMode_t::NoQuant, 0, true, false);
  }

  __aicore__ inline void FixpipeRm64(__gm__ float *dst, const LocalTensor<float> &src) {
    copy_matrix_cc_to_gm(dst, (__cc__ float *)src.GetPhyAddr(), 0,
                         128, 64, 128, 64, 3,
                         QuantMode_t::NoQuant, 0, false, true);
  }

  __aicore__ inline void FixpipeRm128(__gm__ float *dst, const LocalTensor<float> &src) {
    copy_matrix_cc_to_gm(dst, (__cc__ float *)src.GetPhyAddr(), 0,
                         128, 128, 128, 128, 3,
                         QuantMode_t::NoQuant, 0, false, true);
  }

  __aicore__ inline void RunCube(GM_ADDR fieldAddr, GM_ADDR outAddr, GM_ADDR tilingAddr, uint32_t group) {
    SetHF32Mode(false);
    SetLoadDataBoundary(0U);
    SetLoadDataPaddingValue(0.0f);
    set_nd_para(1ULL);
    const uint8_t padList[4] = {0, 0, 0, 0};
    SetFmatrix(1, N, padList, FmatrixMode::FMATRIX_LEFT);

    GlobalTensor<float> field, out, basisGm;
    field.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fieldAddr));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(outAddr));
    basisGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(const_cast<__gm__ uint32_t *>(squareBasisNzF32.values)));

    // L1 (128 KiB of 508 KiB): basisL1 (64K) | in0L1 (32K) | in1L1 (32K)
    // Intermediate NZ stage bypasses L1 directly via load_gm_to_cb (L2 -> L0B)!
    LocalTensor<float> basisL1(TPosition::A1, 0, 2U * PLANE);
    auto in0L1 = basisL1[PLANE];
    auto in1L1 = in0L1[HALF_PLANE];

    // L0A (64 KiB), L0B (64 KiB), L0C (128 KiB: acc0 32K | acc1 32K | acc2Top 32K | acc2Bot 32K)
    LocalTensor<float> aLo(TPosition::A2, 0, PLANE);
    auto aHi = aLo[HALF_PLANE];
    LocalTensor<float> b0(TPosition::B2, 0, PLANE);
    auto b1 = b0[HALF_PLANE];
    LocalTensor<float> acc0(TPosition::CO1, 0, 2U * PLANE);
    auto acc1 = acc0[HALF_PLANE];
    auto acc2 = acc1[HALF_PLANE];
    auto acc2Top = acc2;
    auto acc2Bot = acc2[HALF_PLANE];

    Nd2NzParams nd64{};
    nd64.ndNum = 1U;
    nd64.nValue = HALF_N;
    nd64.dValue = M;
    nd64.srcDValue = M;
    nd64.dstNzC0Stride = HALF_N;
    nd64.dstNzNStride = 1U;

    LoadData2DParams lin64{};
    lin64.repeatTimes = 64U;
    lin64.srcStride = 1U;

    MmadParams m1Init{};
    m1Init.m = 128U; m1Init.k = 64U; m1Init.n = 64U;
    m1Init.cmatrixInitVal = true; m1Init.unitFlag = 0U;

    MmadParams m1Acc{};
    m1Acc.m = 128U; m1Acc.k = 64U; m1Acc.n = 64U;
    m1Acc.cmatrixInitVal = false; m1Acc.unitFlag = 3U;

    MmadParams m2HalfInit{};
    m2HalfInit.m = 64U; m2HalfInit.k = 64U; m2HalfInit.n = 128U;
    m2HalfInit.cmatrixInitVal = true; m2HalfInit.unitFlag = 0U;

    MmadParams m2HalfAcc{};
    m2HalfAcc.m = 64U; m2HalfAcc.k = 64U; m2HalfAcc.n = 128U;
    m2HalfAcc.cmatrixInitVal = false; m2HalfAcc.unitFlag = 3U;

    MmadParams m4Init{};
    m4Init.m = 128U; m4Init.k = 64U; m4Init.n = 128U;
    m4Init.cmatrixInitVal = true; m4Init.unitFlag = 0U;

    MmadParams m4Acc{};
    m4Acc.m = 128U; m4Acc.k = 64U; m4Acc.n = 128U;
    m4Acc.cmatrixInitVal = false; m4Acc.unitFlag = 3U;

    // Issue initial DMAs immediately with ZERO prior scalar GM read.
    DataCopy(basisL1, basisGm, PLANE);
    SetFlag<HardEvent::MTE2_MTE1>(0);
    const uint64_t off0 = static_cast<uint64_t>(group) * PLANE;
    DataCopy(in0L1, field[off0], nd64);
    SetFlag<HardEvent::MTE2_MTE1>(1);
    DataCopy(in1L1, field[off0 + HALF_PLANE], nd64);
    SetFlag<HardEvent::MTE2_MTE1>(2);

    uint32_t batch = group;
    uint32_t B = 0U;
    uint32_t blocks = 0U;
    do {
      const uint64_t off = static_cast<uint64_t>(batch) * PLANE;
      __gm__ float *outPtr = const_cast<__gm__ float *>(out[off].GetPhyAddr());
      if (batch == group) {
        WaitFlag<HardEvent::MTE2_MTE1>(0);
      } else {
        DataCopy(in0L1, field[off], nd64);
        SetFlag<HardEvent::MTE2_MTE1>(1);
        DataCopy(in1L1, field[off + HALF_PLANE], nd64);
        SetFlag<HardEvent::MTE2_MTE1>(2);
      }
      LoadFwdSplit(aLo, aHi, basisL1);

      // ---- Forward Pass 1a: acc0 = H * X[0..63, :]^T (128 x 64) ----
      WaitFlag<HardEvent::MTE2_MTE1>(1);
      LoadData(b0, in0L1, lin64);
      PipeBarrier<PIPE_MTE1>();
      SetFlag<HardEvent::MTE1_M>(0);
      WaitFlag<HardEvent::MTE1_M>(0);
      Mmad(acc0, aLo, b0, m1Init);
      Mmad(acc0, aHi, b0[4096U], m1Acc);
      SetFlag<HardEvent::M_MTE2>(0);
      FixpipeNz64(outPtr, acc0);
      SetFlag<HardEvent::FIX_MTE2>(0);
      SetFlag<HardEvent::FIX_M>(0);

      // Direct L2 -> L0B (load_gm_to_cb): bypasses L1 & MTE1 completely, overlaps with Pass 1b!
      WaitFlag<HardEvent::FIX_MTE2>(0);
      WaitFlag<HardEvent::M_MTE2>(0);
      LoadData(b0, out[off], lin64);
      SetFlag<HardEvent::MTE2_M>(0);
      SetFlag<HardEvent::MTE2_FIX>(3);

      // ---- Forward Pass 1b: acc1 = H * X[64..127, :]^T (128 x 64) ----
      WaitFlag<HardEvent::MTE2_MTE1>(2);
      LoadData(b1, in1L1, lin64);
      SetFlag<HardEvent::MTE1_M>(1);
      WaitFlag<HardEvent::MTE1_M>(1);
      Mmad(acc1, aLo, b1, m1Init);
      Mmad(acc1, aHi, b1[4096U], m1Acc);
      SetFlag<HardEvent::M_MTE2>(1);
      FixpipeNz64(outPtr + HALF_PLANE, acc1);
      SetFlag<HardEvent::FIX_MTE2>(1);
      SetFlag<HardEvent::FIX_M>(1);

      // Direct L2 -> L0B (load_gm_to_cb): overlaps with Pass 2_top_lo!
      WaitFlag<HardEvent::FIX_MTE2>(1);
      WaitFlag<HardEvent::M_MTE2>(1);
      LoadData(b1, out[off + HALF_PLANE], lin64);
      SetFlag<HardEvent::MTE2_M>(1);
      SetFlag<HardEvent::MTE2_FIX>(2);

      // ---- Forward Pass 2_top: S[0..63, :] -> out[off] -> wake AIV Half 0 EARLY! ----
      WaitFlag<HardEvent::MTE2_M>(0);
      Mmad(acc2Top, aLo, b0, m2HalfInit);
      WaitFlag<HardEvent::MTE2_M>(1);
      Mmad(acc2Top, aHi, b1, m2HalfAcc);
      WaitFlag<HardEvent::MTE2_FIX>(3);
      FixpipeRm64(outPtr, acc2Top);
      CrossCoreSetFlag<2, PIPE_FIX>(3);

      // ---- Forward Pass 2_bot: S[64..127, :] -> out[off + HALF_PLANE] -> wake AIV Half 1 ----
      Mmad(acc2Bot, aLo[4096U], b0, m2HalfInit);
      SetFlag<HardEvent::M_MTE1>(2);
      Mmad(acc2Bot, aHi[4096U], b1, m2HalfAcc);
      SetFlag<HardEvent::M_MTE1>(3);
      WaitFlag<HardEvent::MTE2_FIX>(2);
      FixpipeRm64(outPtr + HALF_PLANE, acc2Bot);
      CrossCoreSetFlag<2, PIPE_FIX>(5);
      SetFlag<HardEvent::FIX_M>(2);

      // Load inv_lo (overlapped with Mmad 2_bot_hi) and inv_hi into L0A!
      WaitFlag<HardEvent::M_MTE1>(2);
      LoadInvHalf(aLo, basisL1, 0ULL);
      WaitFlag<HardEvent::M_MTE1>(3);
      LoadInvHalf(aHi, basisL1, 64ULL);

      if (batch == group) {
        const __gm__ FusedPropStepTilingHeader *hdr =
          reinterpret_cast<const __gm__ FusedPropStepTilingHeader *>(tilingAddr);
        B = hdr->B;
        blocks = hdr->usedCores;
      }

      // ---- Inverse Pass 3a: wait AIV Half 0 (already done!) -> acc0 = H^T * S_filt[0..63, :]^T ----
      CrossCoreWaitFlag<2>(4);
      DataCopy(in0L1, out[off], nd64);
      SetFlag<HardEvent::MTE2_MTE1>(1);
      SetFlag<HardEvent::MTE2_FIX>(0);

      WaitFlag<HardEvent::MTE2_MTE1>(1);
      LoadData(b0, in0L1, lin64);
      PipeBarrier<PIPE_MTE1>();
      SetFlag<HardEvent::MTE1_M>(0);
      WaitFlag<HardEvent::MTE1_M>(0);
      WaitFlag<HardEvent::FIX_M>(0);
      Mmad(acc0, aLo, b0, m1Init);
      Mmad(acc0, aHi, b0[4096U], m1Acc);
      SetFlag<HardEvent::M_MTE2>(0);
      WaitFlag<HardEvent::MTE2_FIX>(0);
      FixpipeNz64(outPtr, acc0);
      SetFlag<HardEvent::FIX_MTE2>(0);

      // ---- Inverse Pass 3b: pull in1L1 BEFORE waiting FIX_MTE2(0) so MTE2 never stalls! ----
      CrossCoreWaitFlag<2>(6);
      DataCopy(in1L1, out[off + HALF_PLANE], nd64);
      SetFlag<HardEvent::MTE2_MTE1>(2);
      SetFlag<HardEvent::MTE2_FIX>(1);

      // Direct L2 -> L0B for C3[:, 0..63]^T (overlaps with Pass 3b!)
      WaitFlag<HardEvent::FIX_MTE2>(0);
      WaitFlag<HardEvent::M_MTE2>(0);
      LoadData(b0, out[off], lin64);
      SetFlag<HardEvent::MTE2_M>(0);

      WaitFlag<HardEvent::MTE2_MTE1>(2);
      LoadData(b1, in1L1, lin64);
      SetFlag<HardEvent::MTE1_M>(1);
      WaitFlag<HardEvent::MTE1_M>(1);
      WaitFlag<HardEvent::FIX_M>(1);
      Mmad(acc1, aLo, b1, m1Init);
      Mmad(acc1, aHi, b1[4096U], m1Acc);
      SetFlag<HardEvent::M_MTE2>(1);
      WaitFlag<HardEvent::MTE2_FIX>(1);
      FixpipeNz64(outPtr + HALF_PLANE, acc1);
      SetFlag<HardEvent::FIX_MTE2>(1);

      // Direct L2 -> L0B for C3[:, 64..127]^T (overlaps with Pass 4a!)
      WaitFlag<HardEvent::FIX_MTE2>(1);
      WaitFlag<HardEvent::M_MTE2>(1);
      LoadData(b1, out[off + HALF_PLANE], lin64);
      SetFlag<HardEvent::MTE2_M>(1);
      SetFlag<HardEvent::MTE2_FIX>(2);

      // ---- Inverse Pass 4: acc2 = H^T * S_filt * H -> out[off] ----
      WaitFlag<HardEvent::MTE2_M>(0);
      WaitFlag<HardEvent::FIX_M>(2);
      Mmad(acc2, aLo, b0, m4Init);

      WaitFlag<HardEvent::MTE2_M>(1);
      Mmad(acc2, aHi, b1, m4Acc);
      WaitFlag<HardEvent::MTE2_FIX>(2);
      FixpipeRm128(outPtr, acc2);

      batch += blocks;
      if (batch < B) {
        PipeBarrier<PIPE_ALL>();
      }
    } while (batch < B);
  }

  __aicore__ inline void GatherRowsF32(LocalTensor<float> dst, LocalTensor<float> src,
                                       LocalTensor<uint32_t> offsets, uint8_t rows) {
    Gather(dst, src, offsets, 0U, 64, static_cast<uint8_t>(2U * rows), 8U);
  }

  __aicore__ inline void BuildHalfGains(const LocalTensor<float> &diagOut,
                                        const LocalTensor<float> &crossOut,
                                        const LocalTensor<float> &pos,
                                        const LocalTensor<float> &neg,
                                        const LocalTensor<float> &a,
                                        const LocalTensor<float> &b,
                                        const LocalTensor<float> &ny,
                                        const LocalTensor<float> &nyGain,
                                        const LocalTensor<uint32_t> &direct,
                                        const LocalTensor<uint32_t> &flipX,
                                        const LocalTensor<uint32_t> &flipXY,
                                        bool isZero,
                                        uint32_t norm) {
    const BinaryRepeatParams contig{1, 1, 1, 8, 8, 8};
    #pragma unroll
    for (uint32_t i = 0U; i < HCOUNT; i += BLK8) {
      GatherRowsF32(b[i], neg[HCOUNT - BLK8 - i], flipXY, 8U);
    }
    if (isZero) {
      GatherRowsF32(nyGain, ny, direct, 1U);
      GatherRowsF32(a, ny, flipX, 1U);
    }
    PipeBarrier<PIPE_V>();
    Add(pos, pos, b, 64, 32, contig);
    if (isZero) {
      Add(nyGain, a, nyGain, 64, 2, contig);
    }
    PipeBarrier<PIPE_V>();
    #pragma unroll
    for (uint32_t i = 0U; i < HCOUNT; i += BLK8) {
      GatherRowsF32(a[i], pos[i], direct, 8U);
      GatherRowsF32(b[i], pos[i], flipX, 8U);
    }
    PipeBarrier<PIPE_V>();
    Add(diagOut, b, a, 64, 32, contig);
    Sub(crossOut, b, a, 64, 32, contig);
    if (isZero) {
      Add(nyGain, nyGain, nyGain, 64, 2, contig);
    }
    if (norm == 0U) {
      PipeBarrier<PIPE_V>();
      Muls(diagOut, diagOut, 16384.0f, HCOUNT);
      Muls(crossOut, crossOut, 16384.0f, HCOUNT);
      if (isZero) {
        Muls(nyGain, nyGain, 16384.0f, M);
      }
    }
  }

  __aicore__ inline void ApplyHalfFilter(const LocalTensor<float> &result,
                                         const LocalTensor<float> &spec,
                                         const LocalTensor<float> &diag,
                                         const LocalTensor<float> &cross,
                                         const LocalTensor<float> &nyGain,
                                         bool isZero) {
    const BinaryRepeatParams contig{1, 1, 1, 8, 8, 8};
    const BinaryRepeatParams pairs{4, 4, 4, 32, 32, 32};
    auto spec0 = spec;
    auto spec1 = spec[HCOUNT];
    auto res0 = result;
    auto res1 = result[HCOUNT];
    Mul(res0, spec0, diag, 64, 32, contig);
    if (isZero) {
      Mul(res1, spec1, nyGain, 64, 2, contig);
      Mul(res1[M], spec1[M], diag[M], 64, 30, contig);
    } else {
      Mul(res1, spec1, diag, 64, 32, contig);
    }
    PipeBarrier<PIPE_V>();
    #pragma unroll
    for (uint32_t v = 0U; v < 32U; v += 8U) {
      MulAddDst(res0[v], spec1[v ^ 16U], cross[v], 64, 8, pairs);
    }
    #pragma unroll
    for (uint32_t v = 0U; v < 32U; v += 8U) {
      MulAddDst(res1[v], spec0[v ^ 16U], cross[v ^ 16U], 64, 8, pairs);
    }
  }

  __aicore__ inline void RunVec(GM_ADDR hAddr, GM_ADDR outAddr, GM_ADDR tilingAddr,
                                uint32_t group, uint32_t sub) {
    const uint32_t start0 = sub * HROWS;
    const uint32_t start1 = 32U + sub * HROWS;
    const bool isZero0 = (sub == 0U);

    GlobalTensor<float> h, out;
    GlobalTensor<uint32_t> indices;
    h.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(hAddr));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(outAddr));
    indices.SetGlobalBuffer(const_cast<__gm__ uint32_t *>(squareOffsetsF32.values[0][0]));

    // Bank-group-staggered UB layout (total 163,840 B = 160.0 KiB < 191 KiB):
    LocalTensor<uint32_t> direct(TPosition::VECCALC, 0, 3U * BLK8);
    auto flipX = direct[BLK8];
    auto flipXY = flipX[BLK8];
    LocalTensor<float> diag0(TPosition::VECCALC, 12544U, HCOUNT);
    LocalTensor<float> diag1(TPosition::VECCALC, 21248U, HCOUNT);
    LocalTensor<float> cross0(TPosition::VECCALC, 29728U, HCOUNT);
    LocalTensor<float> cross1(TPosition::VECCALC, 38432U, HCOUNT);
    LocalTensor<float> ny(TPosition::VECCALC, 47104U, M);
    LocalTensor<float> nyGain(TPosition::VECCALC, 47872U, M);
    LocalTensor<float> pos0(TPosition::VECCALC, 48640U, HCOUNT);
    LocalTensor<float> neg0(TPosition::VECCALC, 56832U, HCOUNT);
    LocalTensor<float> pos1(TPosition::VECCALC, 65024U, HCOUNT);
    LocalTensor<float> neg1(TPosition::VECCALC, 73216U, HCOUNT);
    LocalTensor<float> a(TPosition::VECCALC, 81408U, HCOUNT);
    LocalTensor<float> b(TPosition::VECCALC, 89856U, HCOUNT);
    LocalTensor<float> specA(TPosition::VECCALC, 98304U, QUAD_PLANE);
    LocalTensor<float> resultA(TPosition::VECCALC, 114688U, QUAD_PLANE);
    LocalTensor<float> specB(TPosition::VECCALC, 131072U, QUAD_PLANE);
    LocalTensor<float> resultB(TPosition::VECCALC, 147456U, QUAD_PLANE);

    // Start index DMA before scalar header read.
    DataCopy(direct, indices, 3U * BLK8);
    SetFlag<HardEvent::MTE2_V>(0);

    const __gm__ FusedPropStepTilingHeader *hdr =
      reinterpret_cast<const __gm__ FusedPropStepTilingHeader *>(tilingAddr);
    const uint32_t B = hdr->B;
    const uint32_t Bh = hdr->Bh;
    const uint32_t norm = hdr->norm;
    const uint32_t blocks = hdr->usedCores;

    uint32_t batch = group;
    do {
      const bool buildGains = (Bh != 1U || batch == group);
      if (buildGains) {
        const uint64_t hBase = (Bh == 1U) ? 0ULL : (static_cast<uint64_t>(batch) * PLANE);
        DataCopy(pos0, h[hBase + start0 * M], HCOUNT);
        if (isZero0) {
          DataCopy(neg0, h[hBase + (N - HROWS + 1U) * M], HCOUNT - M);
          DataCopy(neg0[HCOUNT - M], h[hBase], M);
          DataCopy(ny, h[hBase + HALF_N * M], M);
        } else {
          DataCopy(neg0, h[hBase + (N + 1U - HROWS - start0) * M], HCOUNT);
        }
        SetFlag<HardEvent::MTE2_V>(1);

        // Queue Half 1 h-slices asynchronously while Half 0 gains build.
        DataCopy(pos1, h[hBase + start1 * M], HCOUNT);
        DataCopy(neg1, h[hBase + (N + 1U - HROWS - start1) * M], HCOUNT);
        SetFlag<HardEvent::MTE2_V>(2);

        if (batch == group) {
          WaitFlag<HardEvent::MTE2_V>(0);
        }
        WaitFlag<HardEvent::MTE2_V>(1);
        BuildHalfGains(diag0, cross0, pos0, neg0, a, b, ny, nyGain, direct, flipX, flipXY, isZero0, norm);
      }

      // ---- Half 0: pre-armed BEFORE AIC finishes Mmad 2_top! ----
      const uint64_t offA = static_cast<uint64_t>(batch) * PLANE + sub * QUAD_PLANE;
      CrossCoreWaitFlag<2>(3);
      DataCopy(specA, out[offA], QUAD_PLANE);
      SetFlag<HardEvent::MTE2_V>(3);
      WaitFlag<HardEvent::MTE2_V>(3);

      ApplyHalfFilter(resultA, specA, diag0, cross0, nyGain, isZero0);
      SetFlag<HardEvent::V_MTE3>(0);
      WaitFlag<HardEvent::V_MTE3>(0);
      DataCopy(out[offA], resultA, QUAD_PLANE);
      CrossCoreSetFlag<2, PIPE_MTE3>(4);

      // ---- Build Half 1 gains while AIC runs LoadInv + Mmad 3a! ----
      if (buildGains) {
        WaitFlag<HardEvent::MTE2_V>(2);
        BuildHalfGains(diag1, cross1, pos1, neg1, a, b, ny, nyGain, direct, flipX, flipXY, false, norm);
      }

      // ---- Half 1: rows [64..127] ----
      const uint64_t offB = static_cast<uint64_t>(batch) * PLANE + HALF_PLANE + sub * QUAD_PLANE;
      CrossCoreWaitFlag<2>(5);
      DataCopy(specB, out[offB], QUAD_PLANE);
      SetFlag<HardEvent::MTE2_V>(4);
      WaitFlag<HardEvent::MTE2_V>(4);

      ApplyHalfFilter(resultB, specB, diag1, cross1, nyGain, false);
      SetFlag<HardEvent::V_MTE3>(1);
      WaitFlag<HardEvent::V_MTE3>(1);
      DataCopy(out[offB], resultB, QUAD_PLANE);
      CrossCoreSetFlag<2, PIPE_MTE3>(6);

      batch += blocks;
      if (batch < B) {
        PipeBarrier<PIPE_ALL>();
      }
    } while (batch < B);
  }
};

}  // namespace fps_cube128_f32
