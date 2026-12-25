#pragma once
// Zero-tiling .rodata UB-resident Complex64 kernels for 8x8 (PATH 16) and 16x32 (PATH 17).
#include "kernel_operator.h"

namespace fps_tiny_c64 {
using namespace AscendC;

// =========================================================================
// Device-side .rodata constant tables (zero host memcpy / zero GM tiling read)
// =========================================================================
constexpr double kCos64C64[17] = {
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

constexpr double Cos64C64(int32_t idx) {
  const uint32_t k = static_cast<uint32_t>(idx) & 63U;
  if (k <= 16U) return kCos64C64[k];
  if (k <= 32U) return -kCos64C64[32U - k];
  if (k <= 48U) return -kCos64C64[k - 32U];
  return kCos64C64[64U - k];
}

constexpr double Sin64C64(int32_t idx) {
  return Cos64C64(idx - 16);
}

struct alignas(32) Complex16x32Rodata {
  // Stage 1 (1024 words = 4 KiB): precomputed Re+Im reflection/de-interleave indices
  uint32_t idxLowRe[256];
  uint32_t idxLowIm[256];
  uint32_t idxHighRe[256];
  uint32_t idxHighIm[256];
  // Stage 2 (512 words = 2 KiB): forward axis matrices
  float axis0[8][64];
  // Stage 3 (1088 words = 4.25 KiB): H gather maps (Re+Im) + row reversal
  uint32_t hMap12Re[512];
  uint32_t hMap12Im[512];
  uint32_t rowsRev64[64];
  // Stage 4 (1024 words = 4 KiB): pre-transposed inverse axis matrices + unfold + interleave
  float axis1[8][64];
  uint32_t highPlanar[256];
  uint32_t idxInterleave[256];
};
static_assert(sizeof(Complex16x32Rodata) == 3648 * sizeof(uint32_t));

constexpr Complex16x32Rodata MakeComplex16x32Rodata() {
  Complex16x32Rodata t{};
  constexpr double invColDiv = 0.17677669529663688110;  // 1 / sqrt(32)
  constexpr double invRowDiv = 0.125;                   // 1 / 8
  for (uint32_t s = 0U; s < 2U; ++s) {
    for (uint32_t p = 0U; p < 2U; ++p) {
      for (uint32_t k = 0U; k < 8U; ++k) {
        uint32_t v = 2U * k + p;
        if (s == 1U && v == 0U) {
          v = 16U;
        }
        for (uint32_t j = 0U; j < 8U; ++j) {
          const int32_t cIdx = static_cast<int32_t>(v) * (2 * static_cast<int32_t>(j) - 15);
          const int32_t rSign = (s != 0U) ? -1 : 1;
          const int32_t rIdx = rSign * static_cast<int32_t>((2U * k + p) * j * 4U);
          const uint32_t m = 2U * s + p;
          const float cv = static_cast<float>((s != 0U ? Sin64C64(cIdx) : Cos64C64(cIdx)) * invColDiv);
          const float rv = static_cast<float>((Cos64C64(rIdx) + Sin64C64(rIdx)) * invRowDiv);
          t.axis0[m][8U * k + j] = cv;
          t.axis1[m][8U * j + k] = cv;
          t.axis0[4U + m][8U * k + j] = rv;
          t.axis1[4U + m][8U * j + k] = rv;
        }
      }
    }
  }
  for (uint32_t n = 0U; n < 256U; ++n) {
    const uint32_t b = n / 8U;
    const uint32_t j = n % 8U;
    const uint32_t q = n / 128U;
    const uint32_t p = (n / 64U) % 2U;
    const uint32_t i = (n / 8U) % 8U;
    const uint32_t u = 2U * i + p;
    const uint32_t v = 2U * j + q;
    const uint32_t lo = 4U * (32U * b + 2U * j);
    const uint32_t hi = 4U * (32U * b + 2U * (15U - j));
    t.idxLowRe[n]   = lo;
    t.idxLowIm[n]   = lo + 4U;
    t.idxHighRe[n]  = hi;
    t.idxHighIm[n]  = hi + 4U;
    t.highPlanar[n] = 4U * (16U * b + (15U - j));
    const uint32_t h1 = 8U * (32U * u + v);
    const uint32_t h2 = (j == 0U && q == 0U)
                          ? 8U * (32U * u + 16U)
                          : 8U * (32U * ((16U - u) % 16U) + (32U - v) % 32U);
    t.hMap12Re[n]        = h1;
    t.hMap12Re[256U + n] = h2;
    t.hMap12Im[n]        = h1 + 4U;
    t.hMap12Im[256U + n] = h2 + 4U;
    if (j == 0U) {
      const uint32_t rOff = 4U * (128U * q + 64U * p + 8U * (((16U - u) % 16U) / 2U));
      t.rowsRev64[b]       = rOff;
      t.rowsRev64[32U + b] = rOff + 1024U;
    }
  }
  for (uint32_t k = 0U; k < 128U; ++k) {
    t.idxInterleave[2U * k]      = 4U * k;
    t.idxInterleave[2U * k + 1U] = 4U * (512U + k);
  }
  return t;
}

inline constexpr __gm__ Complex16x32Rodata complex16x32Rodata = MakeComplex16x32Rodata();

// =========================================================================
// KERNEL_PATH = 16: Headerless Complex64 8x8 Real-Hartley Engine (Bh == 1, B <= AIV)
// Compact packed-pair [Re(64), Im(64)] layout: single 2-repeat Gather/Add/Sub/Mul
// instructions, zero GatherMask/V_S sync, zero bank conflicts (stride 9).
// =========================================================================
#pragma begin_pipe(V)
class Fast8C64Transform {
public:
  using F = LocalTensor<float>;

  static constexpr int FieldIo   = 0;     // 128 floats (reused as OutIo)
  static constexpr int HIo       = 128;   // 128 floats
  static constexpr int X         = 256;   // 128 floats: [XRe(64), XIm(64)] (reused as B / Y)
  static constexpr int H         = 384;   // 128 floats: [HRe(64), HIm(64)]
  static constexpr int Row       = 512;   // 128 floats: [RowRe(64), RowIm(64)]
  static constexpr int A         = 640;   // 128 floats: [ARe(64), AIm(64)]
  static constexpr int HMir      = 768;   // 128 floats (reused as AMm)
  static constexpr int HE        = 896;   // 128 floats (reused as APm)
  static constexpr int HO        = 1024;  // 128 floats (reused as AMp)
  static constexpr int HERev     = 1152;  // 128 floats (reused as A0 = [A0Re, A0Im])
  static constexpr int HORev     = 1280;  // 128 floats (reused as A1 = [A1Im, A1Re])
  static constexpr int Alp       = 1408;  // 128 floats: [AlpRe(64), AlpIm(64)]
  static constexpr int Bet       = 1536;  // 128 floats: [BetRe(64), BetIm(64)]
  static constexpr int Gam       = 1664;  // 128 floats: [GamRe(64), GamIm(64)]
  static constexpr int Del       = 1792;  // 128 floats: [DelRe(64), DelIm(64)]
  static constexpr int GSumI     = 1920;  // 64 floats
  static constexpr int B0        = 1984;  // 128 floats: [B0Re(64), B0Im(64)]
  static constexpr int B1        = 2112;  // 128 floats: [B1Im(64), B1Re(64)]
  static constexpr int C0        = 2240;  // 128 floats: [C0Re(64), C0Im(64)]
  static constexpr int C1        = 2368;  // 128 floats: [C1Re(64), C1Im(64)]
  static constexpr int ScratchRe = 2496;  // 576 floats (72 blocks, stride 9)
  static constexpr int ScratchIm = 3072;  // 576 floats (72 blocks, stride 9)
  static constexpr int Table     = 3648;  // 592 words

  // Offsets within Table:
  static constexpr int W             = 0;    // 64 floats
  static constexpr int IdxDeint      = 64;   // 128 u32
  static constexpr int IdxMir128     = 192;  // 128 u32
  static constexpr int IdxRevCol128  = 320;  // 128 u32
  static constexpr int IdxRevRow16   = 448;  // 16 u32
  static constexpr int IdxInterleave = 464;  // 128 u32
  static constexpr int TableWords    = 592;

public:
  __aicore__ inline void Compute(F ub) {
    auto words = ub.ReinterpretCast<uint32_t>();
    const BinaryRepeatParams transposed{9, 1, 0, 1, 0, 1};
    const BinaryRepeatParams one{1, 1, 1, 8, 8, 8};
    const BinaryRepeatParams bcast0{1, 1, 1, 8, 0, 8};
    const UnaryRepeatParams uOne{1, 1, 8, 8};

    WaitFlag<HardEvent::MTE2_V>(0);
    Gather(ub[X], ub[FieldIo], words[Table + IdxDeint], 0U, 64, 2, 8);
    WaitFlag<HardEvent::MTE2_V>(1);
    Gather(ub[H], ub[HIo], words[Table + IdxDeint], 0U, 64, 2, 8);
    PipeBarrier<PIPE_V>();

    // Forward Axis 1 + H mirror:
    Mul(ub[ScratchRe], ub[Table + W], ub[X],      64, 8, transposed);
    Mul(ub[ScratchIm], ub[Table + W], ub[X + 64], 64, 8, transposed);
    Gather(ub[HMir], ub[H], words[Table + IdxMir128], 0U, 64, 2, 8);
    PipeBarrier<PIPE_V>();

    BlockReduceSum<float>(ub[Row],      ub[ScratchRe], 8, 64, 1, 1, 9);
    BlockReduceSum<float>(ub[Row + 64], ub[ScratchIm], 8, 64, 1, 1, 9);
    Add(ub[HE], ub[H], ub[HMir], 64, 2, one);
    Sub(ub[HO], ub[H], ub[HMir], 64, 2, one);
    PipeBarrier<PIPE_V>();

    // Forward Axis 2 + H row-reverse:
    Mul(ub[ScratchRe], ub[Table + W], ub[Row],      64, 8, transposed);
    Mul(ub[ScratchIm], ub[Table + W], ub[Row + 64], 64, 8, transposed);
    Gatherb(words[HERev], words[HE], words[Table + IdxRevRow16], 2, {1, 8});
    Gatherb(words[HORev], words[HO], words[Table + IdxRevRow16], 2, {1, 8});
    PipeBarrier<PIPE_V>();

    BlockReduceSum<float>(ub[A],      ub[ScratchRe], 8, 64, 1, 1, 9);
    BlockReduceSum<float>(ub[A + 64], ub[ScratchIm], 8, 64, 1, 1, 9);
    Add(ub[Alp],      ub[HE],         ub[HERev],      64, 2, one);
    Sub(ub[Bet],      ub[HERev],      ub[HE],         64, 2, one);
    Add(ub[Gam + 64], ub[HO],         ub[HORev],      64, 1, one);
    Add(ub[GSumI],    ub[HO + 64],    ub[HORev + 64], 64, 1, one);
    Sub(ub[Del],      ub[HORev + 64], ub[HO + 64],    64, 1, one);
    Sub(ub[Del + 64], ub[HO],         ub[HORev],      64, 1, one);
    PipeBarrier<PIPE_V>();

    // Middle M1: Gather A_mm, A_pm, A_mp + negate GamRe + Mul Alp * A (packed 2-rep!):
    Muls(ub[Gam], ub[GSumI], -1.0f, 64, 1, uOne);
    Gather(ub[HMir],  ub[A], words[Table + IdxMir128],    0U, 64, 2, 8);
    Gather(ub[HE],    ub[A], words[Table + IdxRevCol128], 0U, 64, 2, 8);
    Gatherb(words[HO], words[A], words[Table + IdxRevRow16], 2, {1, 8});
    Mul(ub[HERev], ub[Alp],      ub[A], 64, 2, bcast0);  // [AlpRe*ARe, AlpRe*AIm]
    Mul(ub[HORev], ub[Alp + 64], ub[A], 64, 2, bcast0);  // [AlpIm*ARe, AlpIm*AIm]
    PipeBarrier<PIPE_V>();

    // Middle M2: += Bet * A_mm; B0/B1 = Gam * A_pm:
    MulAddDst<float, float>(ub[HERev], ub[Bet],      ub[HMir], 64, 2, bcast0);
    MulAddDst<float, float>(ub[HORev], ub[Bet + 64], ub[HMir], 64, 2, bcast0);
    Mul(ub[B0], ub[Gam],      ub[HE], 64, 2, bcast0);
    Mul(ub[B1], ub[Gam + 64], ub[HE], 64, 2, bcast0);
    PipeBarrier<PIPE_V>();

    // Middle M3: C0 = A0 +/- A1; B0/B1 += Del * A_mp:
    Sub(ub[C0],      ub[HERev],      ub[HORev + 64], 64, 1, one);
    Add(ub[C0 + 64], ub[HERev + 64], ub[HORev],      64, 1, one);
    MulAddDst<float, float>(ub[B0], ub[Del],      ub[HO], 64, 2, bcast0);
    MulAddDst<float, float>(ub[B1], ub[Del + 64], ub[HO], 64, 2, bcast0);
    PipeBarrier<PIPE_V>();

    // Middle M4 & M5: C1 = B0 +/- B1; B = C0 + C1 -> X:
    Sub(ub[C1],      ub[B0],      ub[B1 + 64], 64, 1, one);
    Add(ub[C1 + 64], ub[B0 + 64], ub[B1],      64, 1, one);
    PipeBarrier<PIPE_V>();
    Add(ub[X], ub[C0], ub[C1], 64, 2, one);
    PipeBarrier<PIPE_V>();

    // Inverse 2D Hartley:
    Mul(ub[ScratchRe], ub[Table + W], ub[X],      64, 8, transposed);
    Mul(ub[ScratchIm], ub[Table + W], ub[X + 64], 64, 8, transposed);
    PipeBarrier<PIPE_V>();
    BlockReduceSum<float>(ub[Row],      ub[ScratchRe], 8, 64, 1, 1, 9);
    BlockReduceSum<float>(ub[Row + 64], ub[ScratchIm], 8, 64, 1, 1, 9);
    PipeBarrier<PIPE_V>();

    Mul(ub[ScratchRe], ub[Table + W], ub[Row],      64, 8, transposed);
    Mul(ub[ScratchIm], ub[Table + W], ub[Row + 64], 64, 8, transposed);
    PipeBarrier<PIPE_V>();
    BlockReduceSum<float>(ub[X],      ub[ScratchRe], 8, 64, 1, 1, 9);
    BlockReduceSum<float>(ub[X + 64], ub[ScratchIm], 8, 64, 1, 1, 9);
    PipeBarrier<PIPE_V>();

    // Re-interleave [XRe(64), XIm(64)] -> FieldIo (OutIo):
    Gather(ub[FieldIo], ub[X], words[Table + IdxInterleave], 0U, 64, 2, 8);
  }
};
#pragma end_pipe

class Fast8C64 {
  using T = Fast8C64Transform;

public:
  __aicore__ inline void Run(GM_ADDR field, GM_ADDR h, GM_ADDR out, GM_ADDR tiling) {
    const uint32_t batch = GetBlockIdx();
    GlobalTensor<float> fieldGm, hGm, outGm;
    fieldGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(field));
    hGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(h));
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(out));
    GlobalTensor<uint32_t> tableGm;
    tableGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(tiling));

    LocalTensor<float> ub(TPosition::VECCALC, 0U, T::Table + T::TableWords);
    auto words = ub.ReinterpretCast<uint32_t>();

    DataCopy(ub[T::FieldIo], fieldGm[batch * 128U], 128U);
    DataCopy(words[T::Table], tableGm, T::TableWords);
    SetFlag<HardEvent::MTE2_V>(0);
    DataCopy(ub[T::HIo], hGm, 128U);
    SetFlag<HardEvent::MTE2_V>(1);

    T math;
    math.Compute(ub);

    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(outGm[batch * 128U], ub[T::FieldIo], 128U);
  }
};

// =========================================================================
// KERNEL_PATH = 17: Zero-Tiling Complex64 16x32 Engine (norm=True, Bh=1)
// - Zero MTE2_S / GetValue / tiling DMA; staged L2-hot .rodata loads hide all table latency
// - Eliminated 8x UB transpose Gathers + 3x index Adds
// - Unified 2-op M1 (Up/Um) & 2-Gatherb I1 + 2-op I2 (-21 vector insns, -3 Gatherb!)
// =========================================================================
#pragma begin_pipe(V)
class Complex16x32Transform {
public:
  using F = LocalTensor<float>;

  static constexpr int FieldIo = 0;      // 1024 floats (reused as OutIo)
  static constexpr int HIo     = 1024;   // 1024 floats
  static constexpr int BufA    = 2048;   // 1024 floats
  static constexpr int BufB    = 3072;   // 1024 floats
  static constexpr int BufC    = 4096;   // 1024 floats
  static constexpr int BufD    = 5120;   // 1024 floats
  static constexpr int BufE    = 6144;   // 1024 floats
  static constexpr int BufS    = 7168;   // 1024 floats
  static constexpr int BufP    = 8192;   // 1024 floats
  static constexpr int BufH    = 9216;   // 1536 floats: [H1r, H2r, H1i, H2i, negH1i, negH2i]
  static constexpr int Scratch = 10752;  // 8192 floats (1024 blocks for 16 tiles Re+Im)
  static constexpr int Table   = 18944;  // 3648 words

  // Offsets within Table matching Complex16x32Rodata:
  static constexpr int IdxLowRe      = 0;     // 256 u32
  static constexpr int IdxLowIm      = 256;   // 256 u32
  static constexpr int IdxHighRe     = 512;   // 256 u32
  static constexpr int IdxHighIm     = 768;   // 256 u32
  static constexpr int Stage1Words   = 1024;
  static constexpr int Axis0         = 1024;  // 512 floats
  static constexpr int Stage2Words   = 512;
  static constexpr int HMap12Re      = 1536;  // 512 u32
  static constexpr int HMap12Im      = 2048;  // 512 u32
  static constexpr int RowsRev64     = 2560;  // 64 u32
  static constexpr int Stage3Words   = 1088;
  static constexpr int Axis1         = 2624;  // 512 floats
  static constexpr int HighPlanar    = 3136;  // 256 u32
  static constexpr int IdxInterleave = 3392;  // 256 u32
  static constexpr int Stage4Words   = 1024;
  static constexpr int TableWords    = 3648;

private:
  template <bool Row, bool Inverse>
  __aicore__ inline void Axis(F ub, int dstOff, int srcOff) {
    constexpr int matBase = Table + (Inverse ? Axis1 : Axis0);
#pragma unroll
    for (int tile = 0; tile < 8; ++tile) {
      const int matrix = Row ? (4 + 2 * (tile / 4) + (tile & 1)) : (tile / 2);
      auto mat = ub[matBase + 64 * matrix];
      Mul(ub[Scratch + 512 * tile],        ub[srcOff + 64 * tile],       mat, 64, 8, {1, 1, 0, 8, 0, 1});
      Mul(ub[Scratch + 4096 + 512 * tile], ub[srcOff + 512 + 64 * tile], mat, 64, 8, {1, 1, 0, 8, 0, 1});
    }
    PipeBarrier<PIPE_V>();
    BlockReduceSum<float>(ub[dstOff], ub[Scratch], 128, 64, 1, 1, 8);
    PipeBarrier<PIPE_V>();
  }

public:
  __aicore__ inline void Compute(F ub) {
    auto words = ub.ReinterpretCast<uint32_t>();
    const BinaryRepeatParams one{1, 1, 1, 8, 8, 8};
    const UnaryRepeatParams uOne{1, 1, 8, 8};

    // Interleaved Row & Col Fold (overlaps Stage1..4 + HIo MTE2 loads!):
    WaitFlag<HardEvent::MTE2_V>(0);
    Add(ub[BufA],       ub[FieldIo], ub[FieldIo + 512], 64, 8, one);
    Sub(ub[BufA + 512], ub[FieldIo], ub[FieldIo + 512], 64, 8, one);
    PipeBarrier<PIPE_V>();

    const BinaryRepeatParams colFold{1, 1, 1, 4, 8, 8};
    Add(ub[BufB],       ub[BufA], ub[BufA + 32], 32, 16, colFold);
    Sub(ub[BufB + 512], ub[BufA], ub[BufA + 32], 32, 16, colFold);
    WaitFlag<HardEvent::MTE2_V>(1);
    PipeBarrier<PIPE_V>();

    // Reflection + De-interleave Gather (using precomputed Re & Im .rodata indices):
    Gather(ub[BufC + 0],   ub[BufB], words[Table + IdxLowRe],  0U, 64, 4, 8);
    Gather(ub[BufC + 256], ub[BufB], words[Table + IdxLowIm],  0U, 64, 4, 8);
    Gather(ub[BufC + 512], ub[BufB], words[Table + IdxHighRe], 0U, 64, 4, 8);
    Gather(ub[BufC + 768], ub[BufB], words[Table + IdxHighIm], 0U, 64, 4, 8);
    PipeBarrier<PIPE_V>();

    // Symmetric / Antisymmetric Fold -> BufA = [inpRe(512), inpIm(512)]:
    Add(ub[BufA + 0],   ub[BufC + 0],   ub[BufC + 512], 64, 4, one);
    Sub(ub[BufA + 256], ub[BufC + 0],   ub[BufC + 512], 64, 4, one);
    Add(ub[BufA + 512], ub[BufC + 256], ub[BufC + 768], 64, 4, one);
    Sub(ub[BufA + 768], ub[BufC + 256], ub[BufC + 768], 64, 4, one);
    WaitFlag<HardEvent::MTE2_V>(2);
    PipeBarrier<PIPE_V>();

    // Forward Col Axis (BufA -> BufB):
    Axis<false, false>(ub, BufB, BufA);

    // Forward Row Axis outputting packed [Ur(256), Ui(256), Vr(256), Vi(256)] into BufA
    // overlapped with packed 8-repeat H Gather & negation:
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      auto matU = ub[Table + Axis0 + 64 * (4 + (t & 1))];
      Mul(ub[Scratch + 512 * t],        ub[BufB + 64 * t],       matU, 64, 8, {1, 1, 0, 8, 0, 1});
      Mul(ub[Scratch + 2048 + 512 * t], ub[BufB + 512 + 64 * t], matU, 64, 8, {1, 1, 0, 8, 0, 1});
      auto matV = ub[Table + Axis0 + 64 * (6 + (t & 1))];
      Mul(ub[Scratch + 4096 + 512 * t], ub[BufB + 256 + 64 * t], matV, 64, 8, {1, 1, 0, 8, 0, 1});
      Mul(ub[Scratch + 6144 + 512 * t], ub[BufB + 768 + 64 * t], matV, 64, 8, {1, 1, 0, 8, 0, 1});
    }
    WaitFlag<HardEvent::MTE2_V>(3);
    Gather(ub[BufH + 0],   ub[HIo], words[Table + HMap12Re], 0U, 64, 8, 8);  // [H1r(256), H2r(256)]
    Gather(ub[BufH + 512], ub[HIo], words[Table + HMap12Im], 0U, 64, 8, 8);  // [H1i(256), H2i(256)]
    PipeBarrier<PIPE_V>();

    BlockReduceSum<float>(ub[BufA], ub[Scratch], 128, 64, 1, 1, 8);
    Muls(ub[BufH + 1024], ub[BufH + 512], -1.0f, 64, 8, uOne);               // [-H1i(256), -H2i(256)]
    PipeBarrier<PIPE_V>();

    // Spectrum Extraction: BufA = [Ur(256), Ui(256), Vr(256), Vi(256)] -> BufS = [S1r, S2r, S1i, S2i]
    Gatherb(words[BufB + 0],   words[BufA + 0],   words[Table + RowsRev64], 8, {1, 8});
    Gatherb(words[BufB + 512], words[BufA + 512], words[Table + RowsRev64], 8, {1, 8});
    PipeBarrier<PIPE_V>();

    // Stage M1 (2 ops!): BufC = [Up_r, Up_i, Vp_r, Vp_i], BufD = [Um_r, Um_i, Vm_r, Vm_i]
    Add(ub[BufC], ub[BufA], ub[BufB], 64, 16, one);
    Sub(ub[BufD], ub[BufA], ub[BufB], 64, 16, one);
    PipeBarrier<PIPE_V>();

    // Stage M2: Pp = Up + Vm, Pm = Um + Vp; prefill DC/Nyquist into BufS[:128]:
    Add(ub[BufE + 0],   ub[BufC + 0],   ub[BufD + 512], 64, 8, one);
    Add(ub[BufE + 512], ub[BufD + 0],   ub[BufC + 512], 64, 8, one);
    Add(ub[BufS + 0],   ub[BufC + 0],   ub[BufD + 256], 64, 2, one);  // S1r nyq
    Sub(ub[BufS + 256], ub[BufC + 512], ub[BufD + 768], 64, 2, one);  // S2r nyq
    Sub(ub[BufS + 512], ub[BufC + 256], ub[BufD + 0],   64, 2, one);  // S1i nyq
    Add(ub[BufS + 768], ub[BufC + 768], ub[BufD + 512], 64, 2, one);  // S2i nyq
    PipeBarrier<PIPE_V>();

    // Stage M3 (grouped nonNyq then 64 -> 1 mask switch!):
    uint64_t nonNyq[2] = {0xFEFEFEFEFEFEFEFEULL, 0ULL};
    Add(ub[BufS + 0],   ub[BufE + 0],   ub[BufE + 768], nonNyq, 2, one);
    Sub(ub[BufS + 256], ub[BufE + 0],   ub[BufE + 768], nonNyq, 2, one);
    Sub(ub[BufS + 512], ub[BufE + 256], ub[BufE + 512], nonNyq, 2, one);
    Add(ub[BufS + 768], ub[BufE + 256], ub[BufE + 512], nonNyq, 2, one);
    Add(ub[BufS + 128], ub[BufE + 128], ub[BufE + 896], 64, 2, one);
    Sub(ub[BufS + 384], ub[BufE + 128], ub[BufE + 896], 64, 2, one);
    Sub(ub[BufS + 640], ub[BufE + 384], ub[BufE + 640], 64, 2, one);
    Add(ub[BufS + 896], ub[BufE + 384], ub[BufE + 640], 64, 2, one);
    PipeBarrier<PIPE_V>();

    // Pointwise Complex Multiply P = S * H -> BufP = [P1r, P2r, P1i, P2i] in 4 insns:
    Mul(ub[BufP + 0],   ub[BufS + 0], ub[BufH + 0],   64, 8, one);
    Mul(ub[BufP + 512], ub[BufS + 0], ub[BufH + 512], 64, 8, one);
    PipeBarrier<PIPE_V>();
    MulAddDst<float, float>(ub[BufP + 0],   ub[BufS + 512], ub[BufH + 1024], 64, 8, one);
    MulAddDst<float, float>(ub[BufP + 512], ub[BufS + 512], ub[BufH + 0],    64, 8, one);
    PipeBarrier<PIPE_V>();

    // Inverse Spectrum Conversion: BufP=[P1r, P2r, P1i, P2i] -> BufA=[Upr, Vpr, Upi, Vpi]
    // Stage I1 (2 Gatherbs!): BufB = rowRev(BufP)
    Gatherb(words[BufB + 0],   words[BufP + 0],   words[Table + RowsRev64], 8, {1, 8});
    Gatherb(words[BufB + 512], words[BufP + 512], words[Table + RowsRev64], 8, {1, 8});
    PipeBarrier<PIPE_V>();

    // Stage I2 (2 ops!): BufC = [P1pr, P2pr, P1pi, P2pi], BufD = [P1mr, P2mr, P1mi, P2mi]
    Add(ub[BufC], ub[BufP], ub[BufB], 64, 16, one);
    Sub(ub[BufD], ub[BufP], ub[BufB], 64, 16, one);
    PipeBarrier<PIPE_V>();

    // Stage I3: X1/X2 directly in BufA[0/512], Y1/Y2 nyq prefilled in BufA[256/768], Z1/Z2 in BufE, Y1/W1/Y2/W2 in BufB
    Sub(ub[BufA + 0],   ub[BufC + 0],   ub[BufD + 512], 64, 4, one);  // X1 (Up_r nyq ready!)
    Add(ub[BufA + 256], ub[BufC + 256], ub[BufD + 768], 64, 2, one);  // Y1 nyq (Vp_r nyq ready!)
    Add(ub[BufA + 512], ub[BufC + 512], ub[BufD + 0],   64, 4, one);  // X2 (Up_i nyq ready!)
    Sub(ub[BufA + 768], ub[BufC + 768], ub[BufD + 256], 64, 2, one);  // Y2 nyq (Vp_i nyq ready!)
    Sub(ub[BufE + 256], ub[BufD + 0],   ub[BufC + 512], 64, 4, one);  // Z1
    Add(ub[BufE + 768], ub[BufD + 512], ub[BufC + 0],   64, 4, one);  // Z2
    Add(ub[BufB + 0],   ub[BufC + 256], ub[BufD + 768], 64, 4, one);  // Y1
    Add(ub[BufB + 256], ub[BufD + 256], ub[BufC + 768], 64, 4, one);  // W1
    Sub(ub[BufB + 512], ub[BufC + 768], ub[BufD + 256], 64, 4, one);  // Y2
    Sub(ub[BufB + 768], ub[BufD + 768], ub[BufC + 256], 64, 4, one);  // W2
    PipeBarrier<PIPE_V>();

    // Stage I4 (grouped nonNyq then 64 -> 1 mask switch!):
    Add(ub[BufA + 0],   ub[BufA + 0],   ub[BufB + 0],   nonNyq, 2, one);
    Add(ub[BufA + 256], ub[BufE + 256], ub[BufB + 256], nonNyq, 2, one);
    Add(ub[BufA + 512], ub[BufA + 512], ub[BufB + 512], nonNyq, 2, one);
    Add(ub[BufA + 768], ub[BufE + 768], ub[BufB + 768], nonNyq, 2, one);
    Add(ub[BufA + 128], ub[BufA + 128], ub[BufB + 128], 64, 2, one);
    Add(ub[BufA + 384], ub[BufE + 384], ub[BufB + 384], 64, 2, one);
    Add(ub[BufA + 640], ub[BufA + 640], ub[BufB + 640], 64, 2, one);
    Add(ub[BufA + 896], ub[BufE + 896], ub[BufB + 896], 64, 2, one);
    PipeBarrier<PIPE_V>();

    // Inverse Col & Row Axes (BufA -> BufB -> BufA):
    Axis<false, true>(ub, BufB, BufA);
    Axis<true,  true>(ub, BufA, BufB);

    // Unfold Re and Im in parallel:
    const BinaryRepeatParams alternating{2, 1, 1, 16, 8, 8};
    Add(ub[Scratch + 0],    ub[BufA + 0],   ub[BufA + 256], 64, 4, alternating);
    Sub(ub[Scratch + 520],  ub[BufA + 0],   ub[BufA + 256], 64, 4, alternating);
    Add(ub[Scratch + 1024], ub[BufA + 512], ub[BufA + 768], 64, 4, alternating);
    Sub(ub[Scratch + 1544], ub[BufA + 512], ub[BufA + 768], 64, 4, alternating);
    PipeBarrier<PIPE_V>();

    Gather(ub[Scratch + 2048], ub[Scratch + 512],  words[Table + HighPlanar], 0U, 64, 4, 8);
    Gather(ub[Scratch + 2304], ub[Scratch + 1536], words[Table + HighPlanar], 0U, 64, 4, 8);
    const BinaryRepeatParams low{4, 2, 2, 32, 16, 16};
    Add(ub[BufC + 0],   ub[Scratch + 0],    ub[Scratch + 256],  64, 2, low);
    Sub(ub[BufC + 16],  ub[Scratch + 0],    ub[Scratch + 256],  64, 2, low);
    Add(ub[BufC + 512], ub[Scratch + 1024], ub[Scratch + 1280], 64, 2, low);
    Sub(ub[BufC + 528], ub[Scratch + 1024], ub[Scratch + 1280], 64, 2, low);
    PipeBarrier<PIPE_V>();

    const BinaryRepeatParams high{4, 1, 1, 32, 8, 8};
    Add(ub[BufC + 8],   ub[Scratch + 2048], ub[Scratch + 2176], 64, 2, high);
    Sub(ub[BufC + 24],  ub[Scratch + 2048], ub[Scratch + 2176], 64, 2, high);
    Add(ub[BufC + 520], ub[Scratch + 2304], ub[Scratch + 2432], 64, 2, high);
    Sub(ub[BufC + 536], ub[Scratch + 2304], ub[Scratch + 2432], 64, 2, high);
    PipeBarrier<PIPE_V>();

    // Row unfold -> BufA = [yr(512), yi(512)]:
    Add(ub[BufA + 0],   ub[BufC + 0],   ub[BufC + 256], 64, 4, one);
    Sub(ub[BufA + 256], ub[BufC + 0],   ub[BufC + 256], 64, 4, one);
    Add(ub[BufA + 512], ub[BufC + 512], ub[BufC + 768], 64, 4, one);
    Sub(ub[BufA + 768], ub[BufC + 512], ub[BufC + 768], 64, 4, one);
    PipeBarrier<PIPE_V>();

    // Re-interleave [yr, yi] -> FieldIo (OutIo):
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      Gather(ub[FieldIo + c * 256], ub[BufA + c * 128], words[Table + IdxInterleave], 0U, 64, 4, 8);
    }
  }
};
#pragma end_pipe

class Complex16x32 {
  using T = Complex16x32Transform;

public:
  __aicore__ inline void Run(GM_ADDR field, GM_ADDR h, GM_ADDR out, GM_ADDR) {
    const uint32_t batch = GetBlockIdx();
    GlobalTensor<float> fieldGm, hGm, outGm;
    fieldGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(field));
    hGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(h));
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(out));
    GlobalTensor<uint32_t> tableGm;
    tableGm.SetGlobalBuffer((__gm__ uint32_t *)&complex16x32Rodata);

    LocalTensor<float> ub(TPosition::VECCALC, 0U, T::Table + T::TableWords);
    auto words = ub.ReinterpretCast<uint32_t>();

    // Staged MTE2: FieldIo -> Flag 0; Stage1+Axis0 (6 KiB) -> Flag 1; HIo + Stage3+Stage4 -> Flag 3!
    DataCopy(ub[T::FieldIo], fieldGm[batch * 1024U], 1024U);
    SetFlag<HardEvent::MTE2_V>(0);
    DataCopy(words[T::Table + T::IdxLowRe], tableGm[T::IdxLowRe], T::Stage1Words);
    SetFlag<HardEvent::MTE2_V>(1);
    DataCopy(words[T::Table + T::Axis0], tableGm[T::Axis0], T::Stage2Words);
    SetFlag<HardEvent::MTE2_V>(2);
    DataCopy(ub[T::HIo], hGm, 1024U);
    DataCopy(words[T::Table + T::HMap12Re], tableGm[T::HMap12Re], T::Stage3Words + T::Stage4Words);
    SetFlag<HardEvent::MTE2_V>(3);

    T math;
    math.Compute(ub);

    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(outGm[batch * 1024U], ub[T::FieldIo], 1024U);
  }
};

}  // namespace fps_tiny_c64
