#pragma once
// Regime 2: L1 Single-Plane Resident Cube 2D Real Hartley Regime (MIX_AIC_1_2, 0 B WS).
// Hardware & mathematical boundary:
//   - DTYPE_MODE == 0 (fp16), 32 <= N <= 128, 32 <= M <= 128, N*M >= 2048
//     (covers all 8 square & rectangular shapes: 32x64, 64x32, 32x128, 128x32, 64x64, 64x128, 128x64, 128x128).
//   - Arbitrary B >= 1 (even & odd), Bh in {1, B}, norm in {0, 1}, 0 B Workspace!
//   - For one 128-square plane, two cube groups share the paired Fourier rows.
//     Batched square planes keep the four Hartley contractions on their owning cube.

#include "kernel_operator.h"
#include "fused_prop_step_tiling.h"

namespace fps_cube128 {
using namespace AscendC;

constexpr uint32_t SquareFrequency(uint32_t r) {
  const uint32_t u = r / 32 * 16 + r % 16;
  return (r & 16) ? (u == 0 ? 64 : 128 - u) : u;
}

struct alignas(32) SquareBasis { uint16_t values[128 * 128]; };
struct alignas(32) SquareOffsets { uint32_t values[3][8][128]; };

constexpr SquareBasis MakeSquareBasis() {
  // Rounded half bits of sqrt(2) * cos(2*pi*i/128) / 16 over one quadrant.
  constexpr uint16_t quadrant[] = {
    0x2da8, 0x2da6, 0x2da1, 0x2d98, 0x2d8c, 0x2d7d, 0x2d6a, 0x2d54,
    0x2d3a, 0x2d1d, 0x2cfd, 0x2cda, 0x2cb4, 0x2c8b, 0x2c5f, 0x2c31,
    0x2c00, 0x2b99, 0x2b2d, 0x2abd, 0x2a49, 0x29d1, 0x2955, 0x28d6,
    0x2854, 0x279f, 0x2692, 0x257f, 0x246a, 0x22a4, 0x2070, 0x1c71,
    0x0000,
  };
  SquareBasis t{};
  for (uint32_t r = 0; r < 128; ++r) {
    const uint32_t k = SquareFrequency(r);
    for (uint32_t x = 0; x < 128; ++x) {
      const uint32_t phase = (k * x + 128 - 16) % 128;
      const uint32_t q = phase > 64 ? 128 - phase : phase;
      const uint32_t tile = (r / 16 * 8 + x / 16) * 256;
      t.values[tile + (r % 16) * 16 + x % 16] =
        q > 32 ? (quadrant[64 - q] | 0x8000U) : quadrant[q];
    }
  }
  return t;
}

constexpr SquareOffsets MakeSquareOffsets() {
  SquareOffsets t{};
  for (uint32_t row = 0; row < 8; ++row) {
    for (uint32_t v = 0; v < 128; ++v) {
      const uint32_t k = SquareFrequency(v);
      t.values[0][row][v] = 2 * (row * 128 + k);
      t.values[1][row][v] = 2 * (row * 128 + (128 - k) % 128);
      t.values[2][row][v] = 2 * ((7 - row) * 128 + (128 - v) % 128);
    }
  }
  return t;
}

inline constexpr __gm__ SquareBasis squareBasis = MakeSquareBasis();
inline constexpr __gm__ SquareOffsets squareOffsets = MakeSquareOffsets();

template <uint32_t N, uint32_t M>
class KernelCubeHartley {
public:
  __aicore__ inline void Run(GM_ADDR field, GM_ADDR h, GM_ADDR out, GM_ADDR tilingAddr,
                 const FusedPropStepTilingHeader &t) {
    const uint32_t B = t.B;
    const uint32_t Bh = t.Bh;
    const uint32_t norm = t.norm;
    const uint32_t blocks = t.usedCores;
    if ASCEND_IS_AIC {
      const uint32_t group = static_cast<uint32_t>(GetBlockIdx());
      if constexpr (N == 128U && M == 128U) {
        if (t.mode == 1) CubeSquareDual(field, out, tilingAddr, group);
        else CubeSquareSingle(field, out, tilingAddr, group, B, blocks);
      } else {
        RunCubeCold(field, out, tilingAddr, group, B, norm, blocks);
      }
    }
    if ASCEND_IS_AIV {
      const uint32_t group = static_cast<uint32_t>(GetBlockIdx()) / static_cast<uint32_t>(GetTaskRation());
      const uint32_t sub = static_cast<uint32_t>(GetSubBlockIdx());
      if constexpr (N == 128U && M == 128U) {
        if (t.mode == 1) VecSquareDual(h, out, tilingAddr, group, sub, Bh);
        else VecSquareSingle(h, out, tilingAddr, group, sub, B, Bh, blocks);
      } else {
        RunVecCold(h, out, tilingAddr, group, sub, B, Bh, norm, blocks);
      }
    }
  }

  template <bool BroadcastH>
  __aicore__ inline void FixedSquare(GM_ADDR field, GM_ADDR h, GM_ADDR out, GM_ADDR tiling) {
    if ASCEND_IS_AIC {
      CubeSquareSingle<true>(field, out, tiling, GetBlockIdx());
    }
    if ASCEND_IS_AIV {
      FilterFixed<BroadcastH>(h, out, GetBlockIdx() / 2, GetSubBlockIdx());
    }
  }

private:
  template <bool BroadcastH>
  __aicore__ inline void FilterFixed(GM_ADDR h, GM_ADDR out, uint32_t group, uint32_t sub);
  __aicore__ inline void GatherFixedRows(LocalTensor<half> dst, LocalTensor<half> src,
                       LocalTensor<uint32_t> offsets, uint8_t rows) {
    Gather(dst.ReinterpretCast<uint16_t>(), src.ReinterpretCast<uint16_t>(), offsets, 0U, 128, rows, 8);
  }

  static constexpr uint32_t PLANE       = N * M;
  static constexpr uint32_t HALF_N      = N / 2U;
  static constexpr uint32_t HALF_PLANE  = HALF_N * M;
  static constexpr uint32_t QUART_N     = N / 4U;
  static constexpr uint32_t QUART_PLANE = QUART_N * M;
  static constexpr uint32_t BLK8        = 8U * M;
  static constexpr uint32_t NUM_FULL8   = (HALF_N - 8U) / 8U;
  static constexpr uint32_t WN_ELEMS    = N * N;
  static constexpr uint32_t WM_ELEMS    = M * M;
  static constexpr uint32_t W_TOTAL_H   = (N == M) ? WN_ELEMS : (WN_ELEMS + WM_ELEMS);
  static constexpr uint32_t W_TOTAL_U32 = W_TOTAL_H / 2U;

  // For the local path, successive left multiplications consume the transposed
  // result of the preceding stage. NZ tiles already have L0B's required order.
  static constexpr uint32_t TILE_ROW = 16 * M;

  template <bool OnePlane = false>
  __aicore__ inline void CubeSquareSingle(GM_ADDR fieldAddr, GM_ADDR outAddr, GM_ADDR table,
                    uint32_t group, uint32_t batches = 1, uint32_t blocks = 1) {
    GlobalTensor<half> field, out, weights;
    field.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(fieldAddr));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(outAddr));
    if constexpr (OnePlane) {
      weights.SetGlobalBuffer((__gm__ half *)squareBasis.values);
    } else {
      weights.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(table) + sizeof(FusedPropStepTilingHeader) / sizeof(half));
    }
    LocalTensor<half> basis(TPosition::A1, 0, 3 * PLANE);
    auto input = basis[PLANE];
    auto stage = input[PLANE];
    LocalTensor<half> fwd(TPosition::A2, 0, 2 * PLANE);
    auto inv = fwd[PLANE];
    LocalTensor<half> right(TPosition::B2, 0, 2 * PLANE);
    auto temp = right[PLANE];
    LocalTensor<float> acc(TPosition::CO1, 0, PLANE);
    Nd2NzParams nd{};
    nd.ndNum = 1;
    nd.nValue = N;
    nd.dValue = M;
    nd.srcDValue = M;
    nd.dstNzC0Stride = N;
    nd.dstNzNStride = 1;
    LoadData2DParams linear{};
    linear.repeatTimes = PLANE / 256;
    linear.srcStride = 1;
    LoadData2DParams transpose{};
    transpose.repeatTimes = N / 16;
    transpose.srcStride = M / 16;
    transpose.ifTranspose = true;
    if constexpr (OnePlane) {
      // Hoist set_nd_para(1ULL) once; use bare copy_matrix_cc_to_cbuf / copy_matrix_cc_to_gm
      // + 2-half M-split L0C double-buffering (acc0/acc1) to eliminate Fixpipe<> PipeBarrier<PIPE_FIX>()
      // and overlap Fixpipe with the second half Mmad on all 4 contractions!
      set_nd_para(1ULL);
      LocalTensor<float> acc0(TPosition::CO1, 0, HALF_PLANE);
      LocalTensor<float> acc1(TPosition::CO1, HALF_PLANE * sizeof(float), HALF_PLANE);
      MmadParams mm{};
      mm.m = HALF_N;
      mm.n = M;
      mm.k = N;
      mm.cmatrixInitVal = true;
      mm.unitFlag = 3;
      const uint64_t off = static_cast<uint64_t>(group) * PLANE;
      DataCopy(basis, weights, PLANE);
      SetFlag<HardEvent::MTE2_MTE1>(0);
      DataCopy(input, field[off], nd);
      SetFlag<HardEvent::MTE2_MTE1>(1);
      WaitFlag<HardEvent::MTE2_MTE1>(0);
      LoadData(fwd, basis, linear);
      WaitFlag<HardEvent::MTE2_MTE1>(1);
      LoadData(right, input, linear);
      SetFlag<HardEvent::MTE1_M>(0);
      WaitFlag<HardEvent::MTE1_M>(0);

      // Forward Axis 1: 2-half M-split overlapped Mmad + L0C->L1 bare Fixpipe
      Mmad(acc0, fwd[0], right, mm);
      copy_matrix_cc_to_cbuf((__cbuf__ half *)stage.GetPhyAddr(), (__cc__ float *)acc0.GetPhyAddr(),
                             0, M, HALF_N, N, HALF_N, 3, QuantMode_t::F322F16, 0, false, false);
      Mmad(acc1, fwd[HALF_PLANE], right, mm);
      copy_matrix_cc_to_cbuf((__cbuf__ half *)stage[HALF_N * 16].GetPhyAddr(), (__cc__ float *)acc1.GetPhyAddr(),
                             0, M, HALF_N, N, HALF_N, 3, QuantMode_t::F322F16, 0, false, false);
      SetFlag<HardEvent::FIX_MTE1>(0);
      WaitFlag<HardEvent::FIX_MTE1>(0);
      LoadData(temp, stage, linear);
      SetFlag<HardEvent::MTE1_M>(0);
      WaitFlag<HardEvent::MTE1_M>(0);

      // Forward Axis 2: 2-half M-split overlapped Mmad + L0C->GM bare Fixpipe (zero hidden PIPE_FIX barrier!)
      Mmad(acc0, fwd[0], temp, mm);
      copy_matrix_cc_to_gm((__gm__ half *)out[off].GetPhyAddr(), (__cc__ float *)acc0.GetPhyAddr(),
                           0, M, HALF_N, M, HALF_N, 3, QuantMode_t::F322F16, 0, false, true);
      Mmad(acc1, fwd[HALF_PLANE], temp, mm);
      copy_matrix_cc_to_gm((__gm__ half *)out[off + HALF_PLANE].GetPhyAddr(), (__cc__ float *)acc1.GetPhyAddr(),
                           0, M, HALF_N, M, HALF_N, 3, QuantMode_t::F322F16, 0, false, true);
      CrossCoreSetFlag<2, PIPE_FIX>(3);

      // Load inv basis into L0A while AIV filters!
      #pragma unroll
      for (uint32_t r = 0; r < N / 16; ++r)
        LoadData(inv[r * TILE_ROW], basis[r * 256], transpose);

      CrossCoreWaitFlag<2>(4);
      DataCopy(input, out[off], nd);
      SetFlag<HardEvent::MTE2_MTE1>(1);
      WaitFlag<HardEvent::MTE2_MTE1>(1);
      LoadData(right, input, linear);
      SetFlag<HardEvent::MTE1_M>(0);
      WaitFlag<HardEvent::MTE1_M>(0);

      // Inverse Axis 1: 2-half M-split overlapped Mmad + L0C->L1 bare Fixpipe
      Mmad(acc0, inv[0], right, mm);
      copy_matrix_cc_to_cbuf((__cbuf__ half *)stage.GetPhyAddr(), (__cc__ float *)acc0.GetPhyAddr(),
                             0, M, HALF_N, N, HALF_N, 3, QuantMode_t::F322F16, 0, false, false);
      Mmad(acc1, inv[HALF_PLANE], right, mm);
      copy_matrix_cc_to_cbuf((__cbuf__ half *)stage[HALF_N * 16].GetPhyAddr(), (__cc__ float *)acc1.GetPhyAddr(),
                             0, M, HALF_N, N, HALF_N, 3, QuantMode_t::F322F16, 0, false, false);
      SetFlag<HardEvent::FIX_MTE1>(0);
      WaitFlag<HardEvent::FIX_MTE1>(0);
      LoadData(temp, stage, linear);
      SetFlag<HardEvent::MTE1_M>(0);
      WaitFlag<HardEvent::MTE1_M>(0);

      // Inverse Axis 2: 2-half M-split overlapped Mmad + L0C->GM bare Fixpipe
      Mmad(acc0, inv[0], temp, mm);
      copy_matrix_cc_to_gm((__gm__ half *)out[off].GetPhyAddr(), (__cc__ float *)acc0.GetPhyAddr(),
                           0, M, HALF_N, M, HALF_N, 3, QuantMode_t::F322F16, 0, false, true);
      Mmad(acc1, inv[HALF_PLANE], temp, mm);
      copy_matrix_cc_to_gm((__gm__ half *)out[off + HALF_PLANE].GetPhyAddr(), (__cc__ float *)acc1.GetPhyAddr(),
                           0, M, HALF_N, M, HALF_N, 3, QuantMode_t::F322F16, 0, false, true);
      return;
    }
    FixpipeParamsV220 fix{};
    fix.mSize = N;
    fix.nSize = M;
    fix.srcStride = N;
    fix.dstStride = M;
    fix.quantPre = QuantMode_t::F322F16;
    fix.unitFlag = 3;
    MmadParams mm{};
    mm.m = N;
    mm.n = M;
    mm.k = N;
    mm.cmatrixInitVal = true;
    mm.unitFlag = 3;
    if (group >= batches) return;
    DataCopy(basis, weights, PLANE);
    SetFlag<HardEvent::MTE2_MTE1>(0);
    uint32_t batch = group;
    do {
      const uint64_t off = static_cast<uint64_t>(batch) * PLANE;
      DataCopy(input, field[off], nd);
      SetFlag<HardEvent::MTE2_MTE1>(1);
      if (batch == group) {
        WaitFlag<HardEvent::MTE2_MTE1>(0);
        LoadData(fwd, basis, linear);
      }
      WaitFlag<HardEvent::MTE2_MTE1>(1);
      LoadData(right, input, linear);
      SetFlag<HardEvent::MTE1_M>(0);
      WaitFlag<HardEvent::MTE1_M>(0);
      Mmad(acc, fwd, right, mm);
      Fixpipe<half, float, CFG_NZ>(stage, acc, fix);
      SetFlag<HardEvent::FIX_MTE1>(0);
      WaitFlag<HardEvent::FIX_MTE1>(0);
      LoadData(temp, stage, linear);
      SetFlag<HardEvent::MTE1_M>(0);
      WaitFlag<HardEvent::MTE1_M>(0);
      Mmad(acc, fwd, temp, mm);
      Fixpipe<half, float, CFG_ROW_MAJOR>(out[off], acc, fix);
      CrossCoreSetFlag<2, PIPE_FIX>(3);
      if (batch == group) {
        #pragma unroll
        for (uint32_t r = 0; r < N / 16; ++r)
          LoadData(inv[r * TILE_ROW], basis[r * 256], transpose);
      }
      CrossCoreWaitFlag<2>(4);
      DataCopy(input, out[off], nd);
      SetFlag<HardEvent::MTE2_MTE1>(1);
      WaitFlag<HardEvent::MTE2_MTE1>(1);
      LoadData(right, input, linear);
      SetFlag<HardEvent::MTE1_M>(0);
      WaitFlag<HardEvent::MTE1_M>(0);
      Mmad(acc, inv, right, mm);
      Fixpipe<half, float, CFG_NZ>(stage, acc, fix);
      SetFlag<HardEvent::FIX_MTE1>(0);
      WaitFlag<HardEvent::FIX_MTE1>(0);
      LoadData(temp, stage, linear);
      SetFlag<HardEvent::MTE1_M>(0);
      WaitFlag<HardEvent::MTE1_M>(0);
      Mmad(acc, inv, temp, mm);
      Fixpipe<half, float, CFG_ROW_MAJOR>(out[off], acc, fix);
      batch += blocks;
      if (batch < batches) PipeBarrier<PIPE_ALL>();
    } while (batch < batches);
  }

  static constexpr uint32_t FOURIER_WEIGHTS = 2 * PLANE + TILE_ROW;

  template <uint32_t Rows>
  __aicore__ inline void LoadPairedRows(const LocalTensor<half> &a, const LocalTensor<half> &src) {
    LoadData2DParams ld{};
    ld.repeatTimes = M / 16;
    ld.srcStride = Rows / 16;
    #pragma unroll
    for (uint32_t u = 0; u < Rows / 16; ++u) {
      LoadData(a[u * 2 * TILE_ROW], src[u * 256], ld);
      LoadData(a[(2 * u + 1) * TILE_ROW], src[(u ^ (Rows / 32)) * 256], ld);
    }
  }

  __aicore__ inline void LoadHorizontal(const LocalTensor<half> &right, const LocalTensor<half> &basis) {
    LoadData2DParams ld{};
    ld.srcStride = 1;
    ld.repeatTimes = 32;
    LoadData(right, basis, ld);
    LoadData(right[HALF_PLANE], basis[PLANE], ld);
    LoadData(right[PLANE + HALF_PLANE], basis[PLANE + HALF_PLANE], ld);
    ld.repeatTimes = 8;
    LoadData(right[PLANE], basis[2 * PLANE], ld);
    ld.repeatTimes = 24;
    LoadData(right[PLANE + TILE_ROW], basis[HALF_PLANE + TILE_ROW], ld);
  }

  __aicore__ __attribute__((noinline)) void CubeSquareDual(GM_ADDR fieldAddr, GM_ADDR outAddr, GM_ADDR table,
                    uint32_t group) {
    constexpr uint32_t rows = HALF_N;
    constexpr uint32_t panel = rows * M;
    const uint32_t halfId = group % 2;
    const uint32_t batch = group / 2;
    GlobalTensor<half> field, out, weights;
    field.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(fieldAddr));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(outAddr));
    weights.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(table) + sizeof(FusedPropStepTilingHeader) / sizeof(half));
    LocalTensor<half> basis(TPosition::A1, 0, FOURIER_WEIGHTS + 2 * PLANE);
    auto input = basis[FOURIER_WEIGHTS];
    auto stage = input[PLANE];
    LocalTensor<half> left(TPosition::A2, 0, 2 * PLANE);
    LocalTensor<half> right(TPosition::B2, 0, 2 * PLANE);
    LocalTensor<float> acc(TPosition::CO1, 0, panel);

    Nd2NzParams nd{};
    nd.dValue = M;
    nd.srcDValue = M;
    nd.dstNzNStride = 1;
    nd.ndNum = N / 16;
    nd.nValue = 16;
    nd.dstNzC0Stride = 16;
    nd.srcNdMatrixStride = TILE_ROW;
    nd.dstNzMatrixStride = TILE_ROW;
    Nd2NzParams filtered{};
    filtered.ndNum = 1;
    filtered.nValue = rows;
    filtered.dValue = M;
    filtered.srcDValue = M;
    filtered.dstNzC0Stride = rows;
    filtered.dstNzNStride = 1;

    LoadData2DParams ld{};
    ld.repeatTimes = rows / 4;
    ld.srcStride = 1;
    ld.ifTranspose = true;
    auto spatial = ld;
    spatial.repeatTimes = 64;
    FixpipeParamsV220 nz{};
    nz.mSize = rows;
    nz.nSize = M;
    nz.srcStride = rows;
    nz.dstStride = rows;
    nz.quantPre = QuantMode_t::F322F16;
    nz.unitFlag = 3;
    auto ndFix = nz;
    ndFix.dstStride = M;
    MmadParams outer{};
    outer.m = rows;
    outer.n = M;
    outer.k = N;
    outer.cmatrixInitVal = true;
    outer.unitFlag = 3;
    auto inner = outer;
    inner.k = 2 * M;
    DataCopy(basis, weights, PLANE);
    SetFlag<HardEvent::MTE2_MTE1>(0);
    const uint64_t base = static_cast<uint64_t>(batch) * PLANE;
    const uint64_t own = base + halfId * panel;
    const uint64_t dest = base + (1 - halfId) * panel;
    DataCopy(input, field[base], nd);
    SetFlag<HardEvent::MTE2_MTE1>(1);
    DataCopy(basis[PLANE], weights[PLANE], FOURIER_WEIGHTS - PLANE);
    SetFlag<HardEvent::MTE2_MTE1>(2);
    WaitFlag<HardEvent::MTE2_MTE1>(0);
    LoadData(left, basis[halfId * panel / 2], ld);
    LoadData(left[panel / 2], basis[HALF_PLANE + halfId * panel / 2], ld);
    WaitFlag<HardEvent::MTE2_MTE1>(1);
    LoadData(right, input, spatial);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    Mmad(acc, left, right, outer);
    SetFlag<HardEvent::M_MTE1>(0);
    Fixpipe<half, float, CFG_NZ>(stage, acc, nz);
    SetFlag<HardEvent::FIX_MTE1>(0);
    WaitFlag<HardEvent::MTE2_MTE1>(2);
    WaitFlag<HardEvent::M_MTE1>(0);
    LoadHorizontal(right, basis);
    WaitFlag<HardEvent::FIX_MTE1>(0);
    LoadPairedRows<rows>(left, stage);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    Mmad(acc, left, right, inner);
    Fixpipe<half, float, CFG_ROW_MAJOR>(out[own], acc, ndFix);
    CrossCoreSetFlag<2, PIPE_FIX>(3);
    CrossCoreWaitFlag<2>(4);
    DataCopy(input, out[own], filtered);
    SetFlag<HardEvent::MTE2_MTE1>(0);
    WaitFlag<HardEvent::MTE2_MTE1>(0);
    LoadPairedRows<rows>(left, input);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    Mmad(acc, left, right, inner);
    SetFlag<HardEvent::M_MTE1>(0);
    Fixpipe<half, float, CFG_NZ>(out[own], acc, nz);
    SetFlag<HardEvent::FIX_MTE2>(0);
    WaitFlag<HardEvent::FIX_MTE2>(0);
    DataCopy(stage[halfId * panel], out[own], panel);
    SetFlag<HardEvent::MTE2_S>(0);
    WaitFlag<HardEvent::MTE2_S>(0);
    // Each group keeps its panel and only reads its partner's panel after the fence.
    // Final output replaces the partner's panel, with a single reader per region.
    SyncAll<false>();
    DataCopy(stage[(1 - halfId) * panel], out[dest], panel);
    SetFlag<HardEvent::MTE2_MTE1>(1);
    WaitFlag<HardEvent::M_MTE1>(0);
    LoadData2DParams inv{};
    inv.repeatTimes = N / 16;
    inv.srcStride = M / 16;
    const uint32_t spatialTile = (1 - halfId) * (rows / 16);
    #pragma unroll
    for (uint32_t y = 0; y < rows / 16; ++y) {
      LoadData(left[y * TILE_ROW], basis[(spatialTile + y) * 256], inv);
    }
    WaitFlag<HardEvent::MTE2_MTE1>(1);
    LoadData2DParams k{};
    k.repeatTimes = M / 16;
    k.srcStride = rows / 16;
    k.ifTranspose = true;
    #pragma unroll
    for (uint32_t u = 0; u < N / 16; ++u) {
      const uint32_t owner = (u / 2) % 2;
      const uint32_t localTile = (u / 4) * 2 + u % 2;
      LoadData(right[u * TILE_ROW], stage[owner * panel + localTile * 256], k);
    }
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    Mmad(acc, left, right, outer);
    Fixpipe<half, float, CFG_ROW_MAJOR>(out[dest], acc, ndFix);

  }

  template <typename Index>
  __aicore__ inline void GatherHalf(const LocalTensor<half> &dst, const LocalTensor<half> &src,
                   const LocalTensor<Index> &offsets, uint32_t count) {
    Gather(dst.ReinterpretCast<uint16_t>(), src.ReinterpretCast<uint16_t>(),
         offsets.template ReinterpretCast<uint32_t>(), 0U, count);
  }

  __aicore__ __attribute__((noinline)) void VecSquareSingle(GM_ADDR hAddr, GM_ADDR outAddr, GM_ADDR table,
                   uint32_t group, uint32_t sub, uint32_t batches,
                   uint32_t filterBatches, uint32_t blocks) {
    // Each panel contains 32 consecutive positive frequencies and their 32 partners.
    constexpr uint32_t rows = 32;
    constexpr uint32_t count = rows * M;
    const uint32_t start = sub * rows;
    GlobalTensor<half> h, out;
    GlobalTensor<int32_t> indices;
    h.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(hAddr));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(outAddr));
    indices.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(table)
                + sizeof(FusedPropStepTilingHeader) / 4 + PLANE / 2);
    LocalTensor<int32_t> direct(TPosition::VECCALC, 0, 3 * BLK8 + 3 * M + 128 + 3 * M / 2);
    auto flipX = direct[BLK8];
    auto flipXY = flipX[BLK8];
    auto bases = flipXY[BLK8];
    auto ramps = bases[3 * M];
    auto packed = ramps[128].template ReinterpretCast<half>();
    LocalTensor<half> pos(TPosition::VECCALC, (3 * BLK8 + 3 * M + 128 + 3 * M / 2) * 4, 11 * count + 2 * M);
    auto neg = pos[count];
    auto a = neg[count];
    auto b = a[count];
    auto diag = b[count];
    auto negDiag = diag[count];
    auto cross = negDiag[count];
    auto spec = cross[count];
    auto result = spec[2 * count];
    auto ny = result[2 * count];
    auto nyGain = ny[M];
    GlobalTensor<half> packedColumns;
    packedColumns.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(table) + sizeof(FusedPropStepTilingHeader) / 2 + PLANE);
    DataCopy(packed, packedColumns, 3 * M);
    DataCopy(ramps, indices[3 * M / 2], 128);
    SetFlag<HardEvent::MTE2_V>(0);
    for (uint32_t batch = group; batch < batches; batch += blocks) {
      const uint64_t off = static_cast<uint64_t>(batch) * PLANE
        + sub * HALF_PLANE;
      if (filterBatches != 1 || batch == group) {
        const uint64_t base = filterBatches == 1 ? 0 : static_cast<uint64_t>(batch) * PLANE;
        DataCopy(pos, h[base + start * M], count);
        if (start == 0) {
          DataCopy(neg, h[base + (N - rows + 1) * M], count - M);
          DataCopy(neg[count - M], h[base], M);
          DataCopy(ny, h[base + HALF_N * M], M);
        } else {
          DataCopy(neg, h[base + (N + 1 - rows - start) * M], count);
        }
        SetFlag<HardEvent::MTE2_V>(1);
        if (batch == group) {
          WaitFlag<HardEvent::MTE2_V>(0);
          Cast(bases, packed, RoundMode::CAST_RINT, 3 * M);
          PipeBarrier<PIPE_V>();
          const BinaryRepeatParams expand{1, 1, 0, 16, 0, 1};
          #pragma unroll
          for (uint32_t k = 0; k < 2; ++k) {
            Add(direct[k * 64], bases[k * 64], ramps, 64, 8, expand);
            Add(flipX[k * 64], bases[M + k * 64], ramps, 64, 8, expand);
            Add(flipXY[k * 64], bases[2 * M + k * 64], ramps[64], 64, 8, expand);
          }
          PipeBarrier<PIPE_V>();
        }
        WaitFlag<HardEvent::MTE2_V>(1);
        #pragma unroll
        for (uint32_t i = 0; i < count; i += BLK8) {
          GatherHalf(b[i], neg[count - BLK8 - i], flipXY, BLK8);
        }
        if (start == 0) {
          GatherHalf(nyGain, ny, direct, M);
          GatherHalf(a, ny, flipX, M);
        }
        PipeBarrier<PIPE_V>();
        Add(pos, pos, b, count);
        if (start == 0) Add(nyGain, a, nyGain, M);
        PipeBarrier<PIPE_V>();
        #pragma unroll
        for (uint32_t i = 0; i < count; i += BLK8) {
          GatherHalf(a[i], pos[i], direct, BLK8);
          GatherHalf(b[i], pos[i], flipX, BLK8);
        }
        PipeBarrier<PIPE_V>();
        // In the separable Hartley basis, conjugate coefficients mix with
        // gains (b+a)/4 and (b-a)/4. Four factors of 1/16 in the basis
        // already supply the quarter relative to four unitary transforms.
        Add(diag, b, a, count);
        Sub(cross, b, a, count);
        PipeBarrier<PIPE_V>();
        if (start == 0) Add(nyGain, nyGain, nyGain, M);
        Sub(neg, a, b, count);
        const CopyRepeatParams copy{1, 1, 8, 8};
        Copy(negDiag, diag, 128, rows, copy);
        if (start == 0) {
          PipeBarrier<PIPE_V>();
          Copy(negDiag, nyGain, 128, 1, copy);
        }
        PipeBarrier<PIPE_V>();
      }
      CrossCoreWaitFlag<2>(3);
      const DataCopyParams read{rows / 16, M, M, 0};
      DataCopy(spec, out[off], read);
      DataCopy(spec[count], out[off + 16 * M], read);
      SetFlag<HardEvent::MTE2_V>(0);
      WaitFlag<HardEvent::MTE2_V>(0);
      Mul(result, spec, diag, 2 * count);
      PipeBarrier<PIPE_V>();
      // Conjugate columns have opposite cross gains. DC and Nyquist have zero cross gain.
      const BinaryRepeatParams pairs{2, 2, 2, 16, 16, 16};
      #pragma unroll
      for (uint32_t v = 0; v < 32; v += 16) {
        MulAddDst(result[v], spec[count + (v ^ 16)], cross[v], 128, rows / 2, pairs);
      }
      #pragma unroll
      for (uint32_t v = 0; v < 32; v += 16) {
        MulAddDst(result[count + v], spec[v ^ 16], neg[v], 128, rows / 2, pairs);
      }
      SetFlag<HardEvent::V_MTE3>(0);
      WaitFlag<HardEvent::V_MTE3>(0);
      const DataCopyParams write{rows / 16, M, 0, M};
      DataCopy(out[off], result, write);
      DataCopy(out[off + 16 * M], result[count], write);
      CrossCoreSetFlag<2, PIPE_MTE3>(4);
      if (batch + blocks < batches) PipeBarrier<PIPE_ALL>();
    }
  }

  __aicore__ __attribute__((noinline)) void VecSquareDual(GM_ADDR hAddr, GM_ADDR outAddr, GM_ADDR table,
                   uint32_t group, uint32_t sub, uint32_t filterBatches) {
    constexpr uint32_t rows = N / 8;
    constexpr uint32_t count = rows * M;
    const uint32_t batch = group / 2;
    const uint32_t band = 2 * (group % 2) + sub;
    GlobalTensor<half> h, out;
    GlobalTensor<int32_t> indices;
    h.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(hAddr));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(outAddr));
    indices.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(table)
                + sizeof(FusedPropStepTilingHeader) / 4 + FOURIER_WEIGHTS / 2);
    LocalTensor<int32_t> idx(TPosition::VECCALC, 0, M + 2 * BLK8);
    auto col = idx[M];
    auto rev = col[BLK8];
    LocalTensor<half> gain(TPosition::VECCALC, (M + 2 * BLK8) * 4, 8 * count + 4 * M);
    auto reflectedGain = gain[count];
    auto negative = reflectedGain[count];
    auto mirrored = negative[count];
    auto spectrum = mirrored[count];
    auto result = spectrum[2 * count];
    auto nyquist = result[2 * count];
    auto delta = nyquist[M];
    auto negDelta = delta[M];
    auto edge = negDelta[M];
    DataCopy(idx, indices, M);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    #pragma unroll
    for (uint32_t r = 0; r < 8; ++r) {
      Adds(col[r * M], idx, int32_t(r * M * 2), M);
      Adds(rev[r * M], idx, int32_t((7 - r) * M * 2), M);
    }
    PipeBarrier<PIPE_V>();
    const uint64_t off = static_cast<uint64_t>(batch) * PLANE
      + (group % 2) * HALF_PLANE + sub * count;
    const uint64_t base = filterBatches == 1 ? 0 : static_cast<uint64_t>(batch) * PLANE;
    DataCopy(gain, h[base + band * count], count);
    if (band == 0) {
      DataCopy(negative, h[base + (N - rows + 1) * M], count - M);
      DataCopy(negative[count - M], h[base], M);
      DataCopy(nyquist, h[base + HALF_N * M], M);
    } else {
      DataCopy(negative, h[base + (N + 1 - (band + 1) * rows) * M], count);
    }
    SetFlag<HardEvent::MTE2_V>(1);
    WaitFlag<HardEvent::MTE2_V>(1);
    #pragma unroll
    for (uint32_t i = 0; i < count; i += BLK8) {
      GatherHalf(mirrored[i], negative[count - BLK8 - i], rev, BLK8);
    }
    if (band == 0) GatherHalf(edge, nyquist, idx, M);
    PipeBarrier<PIPE_V>();
    Add(gain, gain, mirrored, count);
    if (band == 0) Add(nyquist, nyquist, edge, M);
    PipeBarrier<PIPE_V>();
    if (band == 0) {
      Sub(delta, gain, nyquist, M);
      Add(gain, gain, nyquist, M);
      PipeBarrier<PIPE_V>();
      Muls(gain, gain, static_cast<half>(0.25f), M);
      Muls(negDelta, delta, static_cast<half>(-0.25f), M);
      Muls(delta, delta, static_cast<half>(0.25f), M);
      PipeBarrier<PIPE_V>();
    }
    #pragma unroll
    for (uint32_t i = 0; i < count; i += BLK8) {
      GatherHalf(reflectedGain[i], gain[i], col, BLK8);
    }
    PipeBarrier<PIPE_V>();
    CrossCoreWaitFlag<2>(3);
    DataCopy(spectrum, out[off], count);
    DataCopy(spectrum[count], out[off + 2 * count], count);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    Mul(result, spectrum, reflectedGain, count);
    Mul(result[count], spectrum[count], gain, count);
    if (band == 0) {
      GatherHalf(mirrored, spectrum, idx, M);
      GatherHalf(mirrored[M], spectrum[count], idx, M);
      PipeBarrier<PIPE_V>();
      MulAddDst(result, mirrored, delta, M);
      MulAddDst(result[count], mirrored[M], negDelta, M);
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(out[off], result, count);
    DataCopy(out[off + 2 * count], result[count], count);
    CrossCoreSetFlag<2, PIPE_MTE3>(4);
    SyncAll<false>();
  }

  __aicore__ inline void ReadOwned(const LocalTensor<half> &dst,
                   const GlobalTensor<half> &src, uint64_t off, uint32_t sub) {
    const uint32_t first  = (sub == 0U) ? (N / 4U) : 1U;
    const uint32_t start  = (sub == 0U) ? 1U : 0U;
    const uint32_t second = (sub == 0U) ? (3U * N / 4U) : (N / 4U + 1U);
    DataCopy(dst, src[off + start * M], first * M);
    DataCopy(dst[first * M], src[off + second * M], (HALF_N - first) * M);
  }

  __aicore__ inline void WriteOwned(const GlobalTensor<half> &dst, uint64_t off,
                    const LocalTensor<half> &src, uint32_t sub) {
    const uint32_t first  = (sub == 0U) ? (N / 4U) : 1U;
    const uint32_t start  = (sub == 0U) ? 1U : 0U;
    const uint32_t second = (sub == 0U) ? (3U * N / 4U) : (N / 4U + 1U);
    DataCopy(dst[off + start * M], src, first * M);
    DataCopy(dst[off + second * M], src[first * M], (HALF_N - first) * M);
  }

  // Disjoint mirror-closed row gather on owned HALF_N rows:
  __aicore__ inline void MirrorOwnedHalf(const LocalTensor<half> &dstHalf,
                       const LocalTensor<half> &srcOwned,
                       uint32_t sub,
                       const LocalTensor<uint32_t> &idxNgU16,
                       const LocalTensor<uint32_t> &curMirU32) {
    LocalTensor<uint16_t> dstU16 = dstHalf.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> srcU16 = srcOwned.ReinterpretCast<uint16_t>();
    if (sub == 0U) {
      for (uint32_t blk = 0U; blk < HALF_N / 8U; ++blk) {
        Gather(dstU16[blk * BLK8], srcU16[(HALF_N - 8U - 8U * blk) * M], curMirU32, 0U, BLK8);
      }
    } else {
      Gather(dstU16, srcU16, idxNgU16, 0U, M);
      for (uint32_t blk = 0U; blk < NUM_FULL8; ++blk) {
        Gather(dstU16[(1U + 8U * blk) * M], srcU16[(HALF_N - 8U - 8U * blk) * M], curMirU32, 0U, BLK8);
      }
      Gather(dstU16[(HALF_N - 7U) * M], srcU16, curMirU32, 0U, 7U * M);
    }
  }

  __aicore__ inline void MirrorContigHalf64(const LocalTensor<half> &dstHalf,
                        const LocalTensor<half> &srcFull,
                        uint32_t sub,
                        const LocalTensor<uint32_t> &idxNgU16,
                        const LocalTensor<uint32_t> &curMirU32) {
    LocalTensor<uint16_t> dstU16 = dstHalf.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> srcU16 = srcFull.ReinterpretCast<uint16_t>();
    const uint32_t negU0 = (sub == 0U) ? 0U : HALF_N;
    Gather(dstU16[0], srcU16[negU0 * M], idxNgU16, 0U, M);
    const uint32_t baseRow = (sub == 0U) ? (N - 1U) : (HALF_N - 1U);
    for (uint32_t blk = 0U; blk < NUM_FULL8; ++blk) {
      const uint32_t srcStart = baseRow - blk * 8U - 7U;
      Gather(dstU16[(1U + blk * 8U) * M], srcU16[srcStart * M], curMirU32, 0U, BLK8);
    }
    Gather(dstU16[(HALF_N - 7U) * M], srcU16[(baseRow - (HALF_N - 1U)) * M], curMirU32, 0U, 7U * M);
  }

  // Exploits alpha[-u, v] == +alpha[u, v] and beta[-u, v] == -beta[u, v] to cut Gather repeats by 50%!
  __aicore__ inline void BuildAlphaBetaOwned(const LocalTensor<half> &alphaH,
                         const LocalTensor<half> &betaH,
                         const LocalTensor<half> &hOwnedH,
                         const LocalTensor<half> &sMirH,
                         const LocalTensor<half> &t1H,
                         const LocalTensor<half> &t2H,
                         const LocalTensor<float> &f0,
                         const LocalTensor<float> &f1,
                         uint32_t sub, uint32_t norm,
                         const LocalTensor<uint32_t> &idxNgU16,
                         const LocalTensor<uint32_t> &curMirU32,
                         const LocalTensor<uint32_t> &rowRevU32) {
    constexpr uint32_t Q = N / 4U;
    LocalTensor<uint16_t> hU    = hOwnedH.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> sMirU = sMirH.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> t1U   = t1H.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> t2U   = t2H.ReinterpretCast<uint16_t>();
    const CopyRepeatParams cpRow{1, 1, 8, 8};

    if (sub == 0U) {
      constexpr uint32_t LEN0 = Q * M;
      for (uint32_t blk = 0U; blk < Q / 8U; ++blk) {
        Gather(sMirU[blk * BLK8], hU[(2U * Q - 8U - 8U * blk) * M], curMirU32, 0U, BLK8);
      }
      PipeBarrier<PIPE_V>();
      if (norm != 0U) {
        Add(t1H, hOwnedH, sMirH, LEN0);
        PipeBarrier<PIPE_V>();
        for (uint32_t blk = 0U; blk < Q / 8U; ++blk) {
          Gather(t2U[blk * BLK8], t1U[blk * BLK8], rowRevU32, 0U, BLK8);
        }
        PipeBarrier<PIPE_V>();
        Add(alphaH, t2H, t1H, LEN0);
        Sub(betaH,  t2H, t1H, LEN0);
        PipeBarrier<PIPE_V>();
        Muls(alphaH, alphaH, static_cast<half>(0.25f), LEN0);
        Muls(betaH,  betaH,  static_cast<half>(0.25f), LEN0);
        PipeBarrier<PIPE_V>();
      } else {
        Cast<float, half>(f0, hOwnedH, RoundMode::CAST_NONE, LEN0);
        Cast<float, half>(f1, sMirH,   RoundMode::CAST_NONE, LEN0);
        PipeBarrier<PIPE_V>();
        Add(f0, f0, f1, LEN0);
        PipeBarrier<PIPE_V>();
        Muls(f0, f0, 0.25f * static_cast<float>(static_cast<int32_t>(N)), LEN0);
        PipeBarrier<PIPE_V>();
        Cast<half, float>(t1H, f0, RoundMode::CAST_RINT, LEN0);
        PipeBarrier<PIPE_V>();
        for (uint32_t blk = 0U; blk < Q / 8U; ++blk) {
          Gather(t2U[blk * BLK8], t1U[blk * BLK8], rowRevU32, 0U, BLK8);
        }
        PipeBarrier<PIPE_V>();
        Add(alphaH, t2H, t1H, LEN0);
        Sub(betaH,  t2H, t1H, LEN0);
        PipeBarrier<PIPE_V>();
      }
      for (uint32_t r = 0U; r < Q; ++r) {
        Copy(alphaH[(Q + r) * M], alphaH[(Q - 1U - r) * M], M, 1, cpRow);
        Muls(betaH[(Q + r) * M],  betaH[(Q - 1U - r) * M], static_cast<half>(-1.0f), M);
      }
      PipeBarrier<PIPE_V>();
    } else {
      constexpr uint32_t LEN1 = (Q + 1U) * M;
      Gather(sMirU[0], hU[0], idxNgU16, 0U, M);
      for (uint32_t blk = 0U; blk < Q / 8U; ++blk) {
        Gather(sMirU[M + blk * BLK8], hU[(2U * Q - 8U - 8U * blk) * M], curMirU32, 0U, BLK8);
      }
      PipeBarrier<PIPE_V>();
      if (norm != 0U) {
        Add(t1H, hOwnedH, sMirH, LEN1);
        PipeBarrier<PIPE_V>();
        Gather(t2U[0], t1U[0], idxNgU16, 0U, M);
        for (uint32_t blk = 0U; blk < Q / 8U; ++blk) {
          Gather(t2U[M + blk * BLK8], t1U[M + blk * BLK8], rowRevU32, 0U, BLK8);
        }
        PipeBarrier<PIPE_V>();
        Add(alphaH, t2H, t1H, LEN1);
        Sub(betaH,  t2H, t1H, LEN1);
        PipeBarrier<PIPE_V>();
        Muls(alphaH, alphaH, static_cast<half>(0.25f), LEN1);
        Muls(betaH,  betaH,  static_cast<half>(0.25f), LEN1);
        PipeBarrier<PIPE_V>();
      } else {
        Cast<float, half>(f0, hOwnedH, RoundMode::CAST_NONE, LEN1);
        Cast<float, half>(f1, sMirH,   RoundMode::CAST_NONE, LEN1);
        PipeBarrier<PIPE_V>();
        Add(f0, f0, f1, LEN1);
        PipeBarrier<PIPE_V>();
        Muls(f0, f0, 0.25f * static_cast<float>(static_cast<int32_t>(N)), LEN1);
        PipeBarrier<PIPE_V>();
        Cast<half, float>(t1H, f0, RoundMode::CAST_RINT, LEN1);
        PipeBarrier<PIPE_V>();
        Gather(t2U[0], t1U[0], idxNgU16, 0U, M);
        for (uint32_t blk = 0U; blk < Q / 8U; ++blk) {
          Gather(t2U[M + blk * BLK8], t1U[M + blk * BLK8], rowRevU32, 0U, BLK8);
        }
        PipeBarrier<PIPE_V>();
        Add(alphaH, t2H, t1H, LEN1);
        Sub(betaH,  t2H, t1H, LEN1);
        PipeBarrier<PIPE_V>();
      }
      for (uint32_t r = 1U; r < Q; ++r) {
        Copy(alphaH[(Q + r) * M], alphaH[(Q - r) * M], M, 1, cpRow);
        Muls(betaH[(Q + r) * M],  betaH[(Q - r) * M], static_cast<half>(-1.0f), M);
      }
      PipeBarrier<PIPE_V>();
    }
    if (norm == 0U) {
      SetFlag<HardEvent::V_MTE2>(2);
      WaitFlag<HardEvent::V_MTE2>(2);
    }
  }

  __aicore__ inline void BuildAlphaBetaContig64(const LocalTensor<half> &alphaH,
                          const LocalTensor<half> &betaH,
                          const LocalTensor<half> &hAllH,
                          const LocalTensor<half> &sMirH,
                          const LocalTensor<half> &t1H,
                          const LocalTensor<half> &t2H,
                          uint32_t sub,
                          const LocalTensor<uint32_t> &idxNgU16,
                          const LocalTensor<uint32_t> &curMirU32,
                          const LocalTensor<uint32_t> &rowRevU32) {
    MirrorContigHalf64(sMirH, hAllH, sub, idxNgU16, curMirU32);
    PipeBarrier<PIPE_V>();
    Add(t1H, hAllH[sub * HALF_PLANE], sMirH, HALF_PLANE);
    PipeBarrier<PIPE_V>();
    LocalTensor<uint16_t> t1U16 = t1H.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> t2U16 = t2H.ReinterpretCast<uint16_t>();
    for (uint32_t blk = 0U; blk < HALF_N / 8U; ++blk) {
      Gather(t2U16[blk * BLK8], t1U16[blk * BLK8], rowRevU32, 0U, BLK8);
    }
    PipeBarrier<PIPE_V>();
    Add(alphaH, t2H, t1H, HALF_PLANE);
    Sub(betaH,  t2H, t1H, HALF_PLANE);
    PipeBarrier<PIPE_V>();
    Muls(alphaH, alphaH, static_cast<half>(0.25f), HALF_PLANE);
    Muls(betaH,  betaH,  static_cast<half>(0.25f), HALF_PLANE);
    PipeBarrier<PIPE_V>();
  }

  __aicore__ inline void RunVecHot(GM_ADDR hAddr, GM_ADDR outAddr, GM_ADDR tilingAddr,
                           uint32_t group, uint32_t sub, uint32_t B, uint32_t Bh, uint32_t norm, uint32_t blocks) {
    if (group >= blocks) return;
    GlobalTensor<half> hGm, outGm;
    hGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(hAddr), static_cast<uint64_t>(Bh) * PLANE);
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(outAddr), static_cast<uint64_t>(B) * PLANE);

    GlobalTensor<uint32_t> idxNgGm;
    idxNgGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(tilingAddr) + 8 + W_TOTAL_U32, M);

    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 190 * 1024);
    LocalTensor<float> ub = ubBuf.Get<float>();

    LocalTensor<uint32_t> idxNgU16  = ub[0].ReinterpretCast<uint32_t>();
    LocalTensor<int32_t> cur32      = ub[256].ReinterpretCast<int32_t>();
    LocalTensor<int32_t> rowRev32   = ub[1280].ReinterpretCast<int32_t>();

    LocalTensor<half> alphaH        = ub[2304].ReinterpretCast<half>();
    LocalTensor<half> betaH         = ub[6400].ReinterpretCast<half>();
    LocalTensor<half> sMirH         = ub[10496].ReinterpretCast<half>();
    LocalTensor<half> t1H           = ub[14592].ReinterpretCast<half>();
    LocalTensor<half> t2H           = ub[18688].ReinterpretCast<half>();
    LocalTensor<half> sAllH         = ub[22784].ReinterpretCast<half>();
    LocalTensor<half> hAllH         = ub[30976].ReinterpretCast<half>();
    LocalTensor<float> f0           = ub[22784];
    LocalTensor<float> f1           = ub[39168];

    LocalTensor<int32_t> idxNgI32   = idxNgU16.ReinterpretCast<int32_t>();
    LocalTensor<uint32_t> curU32    = cur32.ReinterpretCast<uint32_t>();
    LocalTensor<uint32_t> rowRevU32 = rowRev32.ReinterpretCast<uint32_t>();

    const bool usePair64 = (N == 64U && M == 64U && norm != 0U && B >= 2U * blocks);

    DataCopy(idxNgU16, idxNgGm[0], M);
    SetFlag<HardEvent::MTE2_V>(0);
    if (Bh == 1U) {
      if (usePair64) {
        DataCopy(hAllH, hGm[0], PLANE);
      } else {
        ReadOwned(hAllH, hGm, 0ULL, sub);
      }
      SetFlag<HardEvent::MTE2_V>(1);
    }

    WaitFlag<HardEvent::MTE2_V>(0);
    for (uint32_t dr = 0U; dr < 8U; ++dr) {
      Adds(cur32[dr * M], idxNgI32, static_cast<int32_t>((7U - dr) * M * 2U), M);
      Adds(rowRev32[dr * M], idxNgI32, static_cast<int32_t>(dr * M * 2U), M);
    }
    PipeBarrier<PIPE_V>();

    if constexpr (N == 64U && M == 64U) {
      if (usePair64) {
        const uint32_t totalSteps = (B > group) ? ((B - 1U - group) / blocks + 1U) : 0U;
        const uint32_t pairSteps = totalSteps >> 1U;
        const bool hasRem = ((totalSteps & 1U) != 0U);

        if (Bh == 1U) {
          WaitFlag<HardEvent::MTE2_V>(1);
          BuildAlphaBetaContig64(alphaH[0], betaH[0], hAllH, sMirH, t1H, t2H, 0U, idxNgU16, curU32, rowRevU32);
          BuildAlphaBetaContig64(alphaH[HALF_PLANE], betaH[HALF_PLANE], hAllH, sMirH, t1H, t2H, 1U, idxNgU16, curU32, rowRevU32);
        }

        for (uint32_t p = 0U; p < pairSteps; ++p) {
          const uint32_t bSub = group + (2U * p + sub) * blocks;
          if (Bh > 1U) {
            DataCopy(hAllH, hGm[static_cast<uint64_t>(bSub) * PLANE], PLANE);
            SetFlag<HardEvent::MTE2_V>(1);
            WaitFlag<HardEvent::MTE2_V>(1);
            BuildAlphaBetaContig64(alphaH[0], betaH[0], hAllH, sMirH, t1H, t2H, 0U, idxNgU16, curU32, rowRevU32);
            BuildAlphaBetaContig64(alphaH[HALF_PLANE], betaH[HALF_PLANE], hAllH, sMirH, t1H, t2H, 1U, idxNgU16, curU32, rowRevU32);
          }
          const uint64_t bOff = static_cast<uint64_t>(bSub) * PLANE;
          CrossCoreWaitFlag<2>(3);
          DataCopy(sAllH, outGm[bOff], PLANE);
          SetFlag<HardEvent::MTE2_V>(0);
          WaitFlag<HardEvent::MTE2_V>(0);

          MirrorContigHalf64(sMirH[0], sAllH, 0U, idxNgU16, curU32);
          MirrorContigHalf64(sMirH[HALF_PLANE], sAllH, 1U, idxNgU16, curU32);
          PipeBarrier<PIPE_V>();
          Mul(t1H, sAllH, alphaH, PLANE);
          Mul(t2H, sMirH, betaH, PLANE);
          PipeBarrier<PIPE_V>();
          Add(t1H, t1H, t2H, PLANE);
          SetFlag<HardEvent::V_MTE3>(0);
          WaitFlag<HardEvent::V_MTE3>(0);

          DataCopy(outGm[bOff], t1H, PLANE);
          CrossCoreSetFlag<2, PIPE_MTE3>(4);
          SetFlag<HardEvent::MTE3_MTE2>(0);
          WaitFlag<HardEvent::MTE3_MTE2>(0);
        }

        if (hasRem) {
          const uint32_t bRem = group + (2U * pairSteps) * blocks;
          const uint32_t aOff = (Bh == 1U) ? (sub * HALF_PLANE) : 0U;
          if (Bh > 1U) {
            DataCopy(hAllH, hGm[static_cast<uint64_t>(bRem) * PLANE], PLANE);
            SetFlag<HardEvent::MTE2_V>(1);
            WaitFlag<HardEvent::MTE2_V>(1);
            BuildAlphaBetaContig64(alphaH, betaH, hAllH, sMirH, t1H, t2H, sub, idxNgU16, curU32, rowRevU32);
          }
          const uint64_t bOff = static_cast<uint64_t>(bRem) * PLANE;
          CrossCoreWaitFlag<2>(3);
          DataCopy(sAllH, outGm[bOff], PLANE);
          CrossCoreSetFlag<2, PIPE_MTE2>(5);
          SetFlag<HardEvent::MTE2_V>(0);
          WaitFlag<HardEvent::MTE2_V>(0);

          MirrorContigHalf64(sMirH, sAllH, sub, idxNgU16, curU32);
          PipeBarrier<PIPE_V>();
          Mul(t1H, sAllH[sub * HALF_PLANE], alphaH[aOff], HALF_PLANE);
          Mul(t2H, sMirH, betaH[aOff], HALF_PLANE);
          PipeBarrier<PIPE_V>();
          Add(t1H, t1H, t2H, HALF_PLANE);
          SetFlag<HardEvent::V_MTE3>(0);
          WaitFlag<HardEvent::V_MTE3>(0);

          CrossCoreWaitFlag<2>(7);
          DataCopy(outGm[bOff + static_cast<uint64_t>(sub) * HALF_PLANE], t1H, HALF_PLANE);
          CrossCoreSetFlag<2, PIPE_MTE3>(4);
          SetFlag<HardEvent::MTE3_MTE2>(0);
          WaitFlag<HardEvent::MTE3_MTE2>(0);
        }
        return;
      }
    }

    if (Bh == 1U) {
      WaitFlag<HardEvent::MTE2_V>(1);
      BuildAlphaBetaOwned(alphaH, betaH, hAllH, sMirH, t1H, t2H, f0, f1, sub, norm, idxNgU16, curU32, rowRevU32);
    }

    for (uint32_t b = group; b < B; b += blocks) {
      if (Bh > 1U) {
        if (b != group) {
          SetFlag<HardEvent::V_MTE2>(2);
          WaitFlag<HardEvent::V_MTE2>(2);
        }
        ReadOwned(hAllH, hGm, static_cast<uint64_t>(b) * PLANE, sub);
        SetFlag<HardEvent::MTE2_V>(1);
        WaitFlag<HardEvent::MTE2_V>(1);
        BuildAlphaBetaOwned(alphaH, betaH, hAllH, sMirH, t1H, t2H, f0, f1, sub, norm, idxNgU16, curU32, rowRevU32);
      }

      const uint64_t bOff = static_cast<uint64_t>(b) * PLANE;
      CrossCoreWaitFlag<2>(3);
      ReadOwned(sAllH, outGm, bOff, sub);
      SetFlag<HardEvent::MTE2_V>(0);
      WaitFlag<HardEvent::MTE2_V>(0);

      MirrorOwnedHalf(sMirH, sAllH, sub, idxNgU16, curU32);
      Mul(t1H, sAllH, alphaH, HALF_PLANE);
      PipeBarrier<PIPE_V>();
      Mul(t2H, sMirH, betaH, HALF_PLANE);
      PipeBarrier<PIPE_V>();
      Add(t1H, t1H, t2H, HALF_PLANE);
      if (norm == 0U) {
        PipeBarrier<PIPE_V>();
        Muls(t1H, t1H, static_cast<half>(static_cast<float>(static_cast<int32_t>(M))), HALF_PLANE);
      }
      SetFlag<HardEvent::V_MTE3>(0);
      WaitFlag<HardEvent::V_MTE3>(0);

      WriteOwned(outGm, bOff, t1H, sub);
      CrossCoreSetFlag<2, PIPE_MTE3>(4);
      if (b + blocks < B) {
        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);
      }
    }
  }

  template <uint32_t R_DIM, uint32_t C_DIM>
  __aicore__ inline void LoadMatL0A(const LocalTensor<half> &dstL0A, const LocalTensor<half> &srcL1) {
    LoadData2DParams q{};
    q.repeatTimes = C_DIM / 16U;
    q.srcStride   = R_DIM / 16U;
    for (uint32_t mb = 0U; mb < R_DIM / 16U; ++mb) {
      LoadData(dstL0A[mb * C_DIM * 16U], srcL1[mb * 256U], q);
    }
  }

  template <uint32_t K_DIM, uint32_t N_DIM>
  __aicore__ inline void LoadMatL0B(const LocalTensor<half> &dstL0B, const LocalTensor<half> &srcL1) {
    LoadData2DParams q{};
    q.repeatTimes = N_DIM / 16U;
    q.srcStride   = K_DIM / 16U;
    q.ifTranspose = true;
    for (uint32_t kb = 0U; kb < K_DIM / 16U; ++kb) {
      LoadData(dstL0B[kb * N_DIM * 16U], srcL1[kb * 256U], q);
    }
  }

  template <uint32_t M_DIM, uint32_t K_DIM, uint32_t N_DIM>
  __aicore__ inline void MmadRect(const LocalTensor<float> &c, const LocalTensor<half> &a,
                  const LocalTensor<half> &b) {
    MmadParams mp{};
    mp.m = M_DIM;
    mp.k = K_DIM;
    mp.n = N_DIM;
    mp.cmatrixInitVal = true;
    Mmad(c, a, b, mp);
  }

  __aicore__ __attribute__((noinline)) void RunCubeCold(
    GM_ADDR field, GM_ADDR out, GM_ADDR tilingAddr,
    uint32_t group, uint32_t B, uint32_t norm, uint32_t blocks) {
    RunCubeHot(field, out, tilingAddr, group, B, norm, blocks);
  }

  __aicore__ __attribute__((noinline)) void RunVecCold(
    GM_ADDR h, GM_ADDR out, GM_ADDR tilingAddr,
    uint32_t group, uint32_t sub, uint32_t B, uint32_t Bh, uint32_t norm, uint32_t blocks) {
    RunVecHot(h, out, tilingAddr, group, sub, B, Bh, norm, blocks);
  }

  __aicore__ inline void RunCubeHot(GM_ADDR fieldAddr, GM_ADDR outAddr, GM_ADDR tilingAddr,
                            uint32_t group, uint32_t B, uint32_t norm, uint32_t blocks) {
    if (group >= blocks) return;
    GlobalTensor<half> fieldGm, outGm, wGm;
    fieldGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(fieldAddr), static_cast<uint64_t>(B) * PLANE);
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(outAddr), static_cast<uint64_t>(B) * PLANE);
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(tilingAddr) + 16, W_TOTAL_H);

    TPipe pipe;
    TBuf<TPosition::A1> l1Buf;
    TBuf<TPosition::A2> l0aBuf;
    TBuf<TPosition::B2> l0bBuf;
    TBuf<TPosition::CO1> l0cBuf;
    constexpr uint32_t EXTRA_PLANES = (N == 64U && M == 64U) ? 3U : 2U;
    pipe.InitBuffer(l1Buf, (W_TOTAL_H + EXTRA_PLANES * PLANE) * sizeof(half));
    pipe.InitBuffer(l0aBuf, (WN_ELEMS + PLANE) * sizeof(half));
    pipe.InitBuffer(l0bBuf, (WM_ELEMS + PLANE) * sizeof(half));
    pipe.InitBuffer(l0cBuf, PLANE * sizeof(float));

    LocalTensor<half> l1    = l1Buf.Get<half>();
    LocalTensor<half> wNL1  = l1[0];
    LocalTensor<half> wML1  = (N == M) ? l1[0] : l1[WN_ELEMS];
    LocalTensor<half> xL1   = l1[W_TOTAL_H];
    LocalTensor<half> rL1   = l1[W_TOTAL_H + PLANE];

    LocalTensor<half> wNL0A = l0aBuf.Get<half>()[0];
    LocalTensor<half> xL0A  = l0aBuf.Get<half>()[WN_ELEMS];
    LocalTensor<half> wML0B = l0bBuf.Get<half>()[0];
    LocalTensor<half> xL0B  = l0bBuf.Get<half>()[WM_ELEMS];
    LocalTensor<float> c0   = l0cBuf.Get<float>()[0];

    Nd2NzParams ndX{};
    ndX.ndNum = 1; ndX.nValue = N; ndX.dValue = M;
    ndX.srcDValue = M; ndX.dstNzC0Stride = N; ndX.dstNzNStride = 1;

    Nd2NzParams ndWN{};
    ndWN.ndNum = 1; ndWN.nValue = N; ndWN.dValue = N;
    ndWN.srcDValue = N; ndWN.dstNzC0Stride = N; ndWN.dstNzNStride = 1;

    Nd2NzParams ndWM{};
    ndWM.ndNum = 1; ndWM.nValue = M; ndWM.dValue = M;
    ndWM.srcDValue = M; ndWM.dstNzC0Stride = M; ndWM.dstNzNStride = 1;

    FixpipeParamsV220 fpL1{};
    fpL1.mSize = N; fpL1.nSize = M; fpL1.srcStride = N; fpL1.dstStride = N;
    fpL1.quantPre = QuantMode_t::F322F16;

    FixpipeParamsV220 fpGm{};
    fpGm.mSize = N; fpGm.nSize = M; fpGm.srcStride = N; fpGm.dstStride = M;
    fpGm.quantPre = QuantMode_t::F322F16;

    DataCopy(xL1, fieldGm[static_cast<uint64_t>(group) * PLANE], ndX);
    SetFlag<HardEvent::MTE2_MTE1>(0);
    DataCopy(wNL1, wGm[0], ndWN);
    if constexpr (N != M) {
      DataCopy(wML1, wGm[WN_ELEMS], ndWM);
    }
    SetFlag<HardEvent::MTE2_MTE1>(1);

    WaitFlag<HardEvent::MTE2_MTE1>(0);
    LoadMatL0A<N, M>(xL0A, xL1);
    WaitFlag<HardEvent::MTE2_MTE1>(1);
    LoadMatL0A<N, N>(wNL0A, wNL1);
    LoadMatL0B<M, M>(wML0B, wML1);
    SetFlag<HardEvent::MTE1_M>(0);

    if constexpr (N == 64U && M == 64U) {
      if (norm != 0U && B >= 2U * blocks) {
        LocalTensor<half> x1L1 = l1[W_TOTAL_H + 2U * PLANE];
        const uint32_t totalSteps = (B > group) ? ((B - 1U - group) / blocks + 1U) : 0U;
        const uint32_t pairSteps = totalSteps >> 1U;
        const bool hasRem = ((totalSteps & 1U) != 0U);

        for (uint32_t p = 0U; p < pairSteps; ++p) {
          const uint32_t b0 = group + (2U * p) * blocks;
          const uint32_t b1 = b0 + blocks;
          const uint64_t b0Off = static_cast<uint64_t>(b0) * PLANE;
          const uint64_t b1Off = static_cast<uint64_t>(b1) * PLANE;

          if (p > 0U) {
            WaitFlag<HardEvent::MTE2_MTE1>(0);
            LoadMatL0A<N, M>(xL0A, xL1);
            SetFlag<HardEvent::MTE1_M>(0);
          }
          DataCopy(x1L1, fieldGm[b1Off], ndX);
          SetFlag<HardEvent::MTE2_MTE1>(2);

          WaitFlag<HardEvent::MTE1_M>(0);
          MmadRect<N, M, M>(c0, xL0A, wML0B);
          SetFlag<HardEvent::M_FIX>(0);
          WaitFlag<HardEvent::M_FIX>(0);
          Fixpipe<half, float, CFG_NZ>(rL1, c0, fpL1);
          PipeBarrier<PIPE_ALL>();

          LoadMatL0B<N, M>(xL0B, rL1);
          SetFlag<HardEvent::MTE1_M>(0);
          WaitFlag<HardEvent::MTE1_M>(0);
          MmadRect<N, N, M>(c0, wNL0A, xL0B);
          SetFlag<HardEvent::M_FIX>(0);
          WaitFlag<HardEvent::M_FIX>(0);
          Fixpipe<half, float, CFG_ROW_MAJOR>(outGm[b0Off], c0, fpGm);
          PipeBarrier<PIPE_ALL>();

          WaitFlag<HardEvent::MTE2_MTE1>(2);
          LoadMatL0A<N, M>(xL0A, x1L1);
          SetFlag<HardEvent::MTE1_M>(0);
          WaitFlag<HardEvent::MTE1_M>(0);
          MmadRect<N, M, M>(c0, xL0A, wML0B);
          SetFlag<HardEvent::M_FIX>(0);
          WaitFlag<HardEvent::M_FIX>(0);
          Fixpipe<half, float, CFG_NZ>(rL1, c0, fpL1);
          PipeBarrier<PIPE_ALL>();

          LoadMatL0B<N, M>(xL0B, rL1);
          SetFlag<HardEvent::MTE1_M>(0);
          WaitFlag<HardEvent::MTE1_M>(0);
          MmadRect<N, N, M>(c0, wNL0A, xL0B);
          SetFlag<HardEvent::M_FIX>(0);
          WaitFlag<HardEvent::M_FIX>(0);
          Fixpipe<half, float, CFG_ROW_MAJOR>(outGm[b1Off], c0, fpGm);
          PipeBarrier<PIPE_ALL>();
          CrossCoreSetFlag<2, PIPE_FIX>(3);

          CrossCoreWaitFlag<2>(4);
          DataCopy(xL1, outGm[b0Off], ndX);
          SetFlag<HardEvent::MTE2_MTE1>(0);
          DataCopy(x1L1, outGm[b1Off], ndX);
          SetFlag<HardEvent::MTE2_MTE1>(2);

          WaitFlag<HardEvent::MTE2_MTE1>(0);
          LoadMatL0B<N, M>(xL0B, xL1);
          SetFlag<HardEvent::MTE1_M>(0);
          WaitFlag<HardEvent::MTE1_M>(0);
          MmadRect<N, N, M>(c0, wNL0A, xL0B);
          SetFlag<HardEvent::M_FIX>(0);
          WaitFlag<HardEvent::M_FIX>(0);
          Fixpipe<half, float, CFG_NZ>(rL1, c0, fpL1);
          PipeBarrier<PIPE_ALL>();

          LoadMatL0A<N, M>(xL0A, rL1);
          SetFlag<HardEvent::MTE1_M>(0);
          WaitFlag<HardEvent::MTE1_M>(0);
          MmadRect<N, M, M>(c0, xL0A, wML0B);
          SetFlag<HardEvent::M_FIX>(0);
          WaitFlag<HardEvent::M_FIX>(0);
          Fixpipe<half, float, CFG_ROW_MAJOR>(outGm[b0Off], c0, fpGm);
          PipeBarrier<PIPE_ALL>();

          WaitFlag<HardEvent::MTE2_MTE1>(2);
          LoadMatL0B<N, M>(xL0B, x1L1);
          SetFlag<HardEvent::MTE1_M>(0);
          WaitFlag<HardEvent::MTE1_M>(0);
          MmadRect<N, N, M>(c0, wNL0A, xL0B);
          SetFlag<HardEvent::M_FIX>(0);
          WaitFlag<HardEvent::M_FIX>(0);
          Fixpipe<half, float, CFG_NZ>(rL1, c0, fpL1);
          PipeBarrier<PIPE_ALL>();

          LoadMatL0A<N, M>(xL0A, rL1);
          SetFlag<HardEvent::MTE1_M>(0);
          if (b1 + blocks < B) {
            DataCopy(xL1, fieldGm[static_cast<uint64_t>(b1 + blocks) * PLANE], ndX);
            SetFlag<HardEvent::MTE2_MTE1>(0);
          }
          WaitFlag<HardEvent::MTE1_M>(0);
          MmadRect<N, M, M>(c0, xL0A, wML0B);
          SetFlag<HardEvent::M_FIX>(0);
          WaitFlag<HardEvent::M_FIX>(0);
          Fixpipe<half, float, CFG_ROW_MAJOR>(outGm[b1Off], c0, fpGm);
          PipeBarrier<PIPE_ALL>();
        }

        if (hasRem) {
          const uint32_t bRem = group + (2U * pairSteps) * blocks;
          const uint64_t bOff = static_cast<uint64_t>(bRem) * PLANE;
          WaitFlag<HardEvent::MTE2_MTE1>(0);
          LoadMatL0A<N, M>(xL0A, xL1);
          SetFlag<HardEvent::MTE1_M>(0);
          WaitFlag<HardEvent::MTE1_M>(0);
          MmadRect<N, M, M>(c0, xL0A, wML0B);
          SetFlag<HardEvent::M_FIX>(0);
          WaitFlag<HardEvent::M_FIX>(0);
          Fixpipe<half, float, CFG_NZ>(rL1, c0, fpL1);
          PipeBarrier<PIPE_ALL>();

          LoadMatL0B<N, M>(xL0B, rL1);
          SetFlag<HardEvent::MTE1_M>(0);
          WaitFlag<HardEvent::MTE1_M>(0);
          MmadRect<N, N, M>(c0, wNL0A, xL0B);
          SetFlag<HardEvent::M_FIX>(0);
          WaitFlag<HardEvent::M_FIX>(0);
          Fixpipe<half, float, CFG_ROW_MAJOR>(outGm[bOff], c0, fpGm);
          PipeBarrier<PIPE_ALL>();
          CrossCoreSetFlag<2, PIPE_FIX>(3);

          CrossCoreWaitFlag<2>(5);
          CrossCoreSetFlag<2, PIPE_MTE2>(7);
          CrossCoreWaitFlag<2>(4);
          DataCopy(xL1, outGm[bOff], ndX);
          SetFlag<HardEvent::MTE2_MTE1>(0);
          WaitFlag<HardEvent::MTE2_MTE1>(0);

          LoadMatL0B<N, M>(xL0B, xL1);
          SetFlag<HardEvent::MTE1_M>(0);
          WaitFlag<HardEvent::MTE1_M>(0);
          MmadRect<N, N, M>(c0, wNL0A, xL0B);
          SetFlag<HardEvent::M_FIX>(0);
          WaitFlag<HardEvent::M_FIX>(0);
          Fixpipe<half, float, CFG_NZ>(rL1, c0, fpL1);
          PipeBarrier<PIPE_ALL>();

          LoadMatL0A<N, M>(xL0A, rL1);
          SetFlag<HardEvent::MTE1_M>(0);
          WaitFlag<HardEvent::MTE1_M>(0);
          MmadRect<N, M, M>(c0, xL0A, wML0B);
          SetFlag<HardEvent::M_FIX>(0);
          WaitFlag<HardEvent::M_FIX>(0);
          Fixpipe<half, float, CFG_ROW_MAJOR>(outGm[bOff], c0, fpGm);
          PipeBarrier<PIPE_ALL>();
        }
        return;
      }
    }

    for (uint32_t b = group; b < B; b += blocks) {
      const uint64_t bOff = static_cast<uint64_t>(b) * PLANE;
      if (b != group) {
        WaitFlag<HardEvent::MTE2_MTE1>(0);
        LoadMatL0A<N, M>(xL0A, xL1);
        SetFlag<HardEvent::MTE1_M>(0);
      }

      WaitFlag<HardEvent::MTE1_M>(0);
      MmadRect<N, M, M>(c0, xL0A, wML0B);
      SetFlag<HardEvent::M_FIX>(0);
      WaitFlag<HardEvent::M_FIX>(0);
      Fixpipe<half, float, CFG_NZ>(rL1, c0, fpL1);
      PipeBarrier<PIPE_ALL>();

      LoadMatL0B<N, M>(xL0B, rL1);
      SetFlag<HardEvent::MTE1_M>(0);
      WaitFlag<HardEvent::MTE1_M>(0);
      MmadRect<N, N, M>(c0, wNL0A, xL0B);
      SetFlag<HardEvent::M_FIX>(0);
      WaitFlag<HardEvent::M_FIX>(0);
      Fixpipe<half, float, CFG_ROW_MAJOR>(outGm[bOff], c0, fpGm);
      PipeBarrier<PIPE_ALL>();
      CrossCoreSetFlag<2, PIPE_FIX>(3);

      CrossCoreWaitFlag<2>(4);
      DataCopy(xL1, outGm[bOff], ndX);
      SetFlag<HardEvent::MTE2_MTE1>(0);
      WaitFlag<HardEvent::MTE2_MTE1>(0);

      LoadMatL0B<N, M>(xL0B, xL1);
      SetFlag<HardEvent::MTE1_M>(0);
      WaitFlag<HardEvent::MTE1_M>(0);
      MmadRect<N, N, M>(c0, wNL0A, xL0B);
      SetFlag<HardEvent::M_FIX>(0);
      WaitFlag<HardEvent::M_FIX>(0);
      Fixpipe<half, float, CFG_NZ>(rL1, c0, fpL1);
      PipeBarrier<PIPE_ALL>();

      LoadMatL0A<N, M>(xL0A, rL1);
      SetFlag<HardEvent::MTE1_M>(0);
      if (b + blocks < B) {
        DataCopy(xL1, fieldGm[static_cast<uint64_t>(b + blocks) * PLANE], ndX);
        SetFlag<HardEvent::MTE2_MTE1>(0);
      }
      WaitFlag<HardEvent::MTE1_M>(0);
      MmadRect<N, M, M>(c0, xL0A, wML0B);
      SetFlag<HardEvent::M_FIX>(0);
      WaitFlag<HardEvent::M_FIX>(0);
      Fixpipe<half, float, CFG_ROW_MAJOR>(outGm[bOff], c0, fpGm);
      PipeBarrier<PIPE_ALL>();
    }
  }
};

#pragma begin_pipe(V)
template <uint32_t N, uint32_t M>
template <bool BroadcastH>
__aicore__ inline void KernelCubeHartley<N, M>::FilterFixed(GM_ADDR hAddr, GM_ADDR outAddr,
                             uint32_t group, uint32_t sub) {
  // Each panel contains 32 consecutive positive frequencies and their 32 partners.
  constexpr uint32_t rows = 32;
  constexpr uint32_t count = rows * M;
  const uint32_t start = sub * rows;
  GlobalTensor<half> h, out;
  GlobalTensor<uint32_t> indices;
  h.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(hAddr));
  out.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(outAddr));
  indices.SetGlobalBuffer((__gm__ uint32_t *)squareOffsets.values);
  LocalTensor<uint32_t> direct(TPosition::VECCALC, 0, 3 * BLK8);
  auto flipX = direct[BLK8];
  auto flipXY = flipX[BLK8];
  LocalTensor<half> pos(TPosition::VECCALC, 3 * BLK8 * sizeof(uint32_t), 11 * count + 2 * M);
  auto neg = pos[count];
  auto a = neg[count];
  auto b = a[count];
  auto diag = b[count];
  auto negDiag = diag[count];
  auto cross = negDiag[count];
  auto spec = cross[count];
  auto result = spec[2 * count];
  auto ny = result[2 * count];
  auto nyGain = ny[M];
  const BinaryRepeatParams contiguous{1, 1, 1, 8, 8, 8};
  DataCopy(direct, indices, 3 * BLK8);
  const uint64_t off = group * PLANE + sub * HALF_PLANE;
  const uint32_t base = BroadcastH ? 0U : group * PLANE;
  DataCopy(pos, h[base + start * M], count);
  if (start == 0) {
    DataCopy(neg, h[base + (N - rows + 1) * M], count - M);
    DataCopy(neg[count - M], h[base], M);
    DataCopy(ny, h[base + HALF_N * M], M);
  } else {
    DataCopy(neg, h[base + (N + 1 - rows - start) * M], count);
  }
  SetFlag<HardEvent::MTE2_V>(1);
  WaitFlag<HardEvent::MTE2_V>(1);
  #pragma unroll
  for (uint32_t i = 0; i < count; i += BLK8) {
    GatherFixedRows(b[i], neg[count - BLK8 - i], flipXY, 8);
  }
  if (start == 0) {
    GatherFixedRows(nyGain, ny, direct, 1);
    GatherFixedRows(a, ny, flipX, 1);
  }
  PipeBarrier<PIPE_V>();
  Add(pos, pos, b, 128, rows, contiguous);
  if (start == 0) Add(nyGain, a, nyGain, 128, 1, contiguous);
  PipeBarrier<PIPE_V>();
  #pragma unroll
  for (uint32_t i = 0; i < count; i += BLK8) {
    GatherFixedRows(a[i], pos[i], direct, 8);
    GatherFixedRows(b[i], pos[i], flipX, 8);
  }
  PipeBarrier<PIPE_V>();
  // In the separable Hartley basis, conjugate coefficients mix with
  // gains (b+a)/4 and (b-a)/4. Four factors of 1/16 in the basis
  // already supply the quarter relative to four unitary transforms.
  Add(diag, b, a, 128, rows, contiguous);
  Sub(cross, b, a, 128, rows, contiguous);
  if (start == 0) {
    Add(negDiag, nyGain, nyGain, 128, 1, contiguous);
    Add(negDiag[M], b[M], a[M], 128, rows - 1, contiguous);
  } else {
    Add(negDiag, b, a, 128, rows, contiguous);
  }
  PipeBarrier<PIPE_V>();
  CrossCoreWaitFlag<2>(3);
  const DataCopyParams read{rows / 16, M, M, 0};
  DataCopy(spec, out[off], read);
  SetFlag<HardEvent::MTE2_V>(0);
  DataCopy(spec[count], out[off + 16 * M], read);
  SetFlag<HardEvent::MTE2_V>(1);
  WaitFlag<HardEvent::MTE2_V>(0);
  Mul(result, spec, diag, 128, rows, contiguous);
  WaitFlag<HardEvent::MTE2_V>(1);
  Mul(result[count], spec[count], negDiag, 128, rows, contiguous);
  PipeBarrier<PIPE_V>();
  // Conjugate columns have opposite cross gains. DC and Nyquist have zero cross gain.
  const BinaryRepeatParams pairs{2, 2, 2, 16, 16, 16};
  #pragma unroll
  for (uint32_t v = 0; v < 32; v += 16) {
    MulAddDst(result[v], spec[count + (v ^ 16)], cross[v], 128, rows / 2, pairs);
  }
  SetFlag<HardEvent::V_MTE3>(0);
  #pragma unroll
  for (uint32_t v = 0; v < 32; v += 16) {
    MulAddDst(result[count + v], spec[v ^ 16], cross[v ^ 16], 128, rows / 2, pairs);
  }
  SetFlag<HardEvent::V_MTE3>(1);
  const DataCopyParams write{rows / 16, M, 0, M};
  WaitFlag<HardEvent::V_MTE3>(0);
  DataCopy(out[off], result, write);
  WaitFlag<HardEvent::V_MTE3>(1);
  DataCopy(out[off + 16 * M], result[count], write);
  CrossCoreSetFlag<2, PIPE_MTE3>(4);
}

#pragma end_pipe

}  // namespace fps_cube128
