#pragma once
// Regime 2-C64: L1 Single-Plane Resident FP16 Cube 2D Real Hartley (MIX_AIC_1_2, 0 B WS).
// Covers complex64, norm=True, 128x128, B >= 1, Bh in {1, B}.

#include "kernel_operator.h"
#include "fused_prop_step_tiling.h"

namespace fps_cube128_c64 {
using namespace AscendC;
using LF = LocalTensor<float>;
using LH = LocalTensor<half>;
using LU = LocalTensor<uint32_t>;

static constexpr uint32_t N = 128U, M = 128U, PLANE = N * M, HALF_PLANE = PLANE / 2U;

constexpr uint32_t ColFreq(uint32_t c) { return (c < 64U) ? c : ((c == 64U) ? 64U : (192U - c)); }
constexpr uint32_t RowFreq(uint32_t r) {
  const uint32_t u = (r / 32U) * 16U + (r % 16U);
  return (r & 16U) ? (u == 0U ? 64U : 128U - u) : u;
}

constexpr uint16_t CasHalfBits(uint32_t ph, bool halfScale) {
  constexpr uint16_t q[33] = {
    0x3000,0x2ffe,0x2ff6,0x2fea,0x2fd9,0x2fc3,0x2fa8,0x2f88,0x2f64,0x2f3b,0x2f0e,
    0x2edd,0x2ea7,0x2e6d,0x2e2f,0x2ded,0x2da8,0x2d5f,0x2d13,0x2cc4,0x2c72,0x2c1d,
    0x2b8b,0x2ad7,0x2a1f,0x2964,0x28a5,0x27c6,0x263e,0x24b2,0x2246,0x1e48,0x0000,
  };
  const uint32_t p = (ph + 112U) & 127U, i = (p > 64U) ? (128U - p) : p;
  uint16_t mag = (i > 32U) ? q[64U - i] : q[i];
  if (halfScale && mag != 0U) mag = static_cast<uint16_t>(mag - 0x0400U);
  return (mag == 0U) ? 0U : ((i > 32U) ? static_cast<uint16_t>(mag | 0x8000U) : mag);
}

struct alignas(512) CubeBasisC64 { uint16_t wCol[PLANE], wRow[PLANE]; };
constexpr CubeBasisC64 MakeCubeBasis() {
  CubeBasisC64 w{};
  for (uint32_t r = 0U; r < N; ++r) {
    const uint32_t kc = ColFreq(r), kr = RowFreq(r);
    for (uint32_t x = 0U; x < M; ++x) {
      const uint32_t zz = ((r / 16U) * 8U + (x / 16U)) * 256U + (r % 16U) * 16U + (x % 16U);
      w.wCol[zz] = CasHalfBits((kc * x) & 127U, false);
      w.wRow[zz] = CasHalfBits((kr * x) & 127U, true);
    }
  }
  return w;
}

struct alignas(32) AivTablesC64 {
  uint32_t rev64[512U], rowRev64[512U], col032H[32U], hCol0Pos[32U], hCol0Neg[32U];
};
constexpr AivTablesC64 MakeAivTables() {
  AivTablesC64 t{};
  for (uint32_t r = 0U; r < 8U; ++r) {
    for (uint32_t j = 0U; j < 64U; ++j) {
      const uint32_t c = (j == 0U) ? 0U : (64U - j);
      t.rev64[r * 64U + j]    = (r * 64U + c) * 4U;
      t.rowRev64[r * 64U + j] = ((7U - r) * 64U + c) * 4U;
    }
  }
  for (uint32_t r = 0U; r < 16U; ++r) {
    t.col032H[r]  = (r * 128U) * 2U;          t.col032H[16U + r]  = (r * 128U + 64U) * 2U;
    t.hCol0Pos[r] = (r * 256U) * 4U;          t.hCol0Pos[16U + r] = (r * 256U + 128U) * 4U;
    t.hCol0Neg[r] = ((15U - r) * 256U) * 4U;  t.hCol0Neg[16U + r] = ((15U - r) * 256U + 128U) * 4U;
  }
  return t;
}

static constexpr __gm__ CubeBasisC64 c64Basis = MakeCubeBasis();
static constexpr __gm__ AivTablesC64 c64Tables = MakeAivTables();

#pragma begin_pipe(V)
__aicore__ inline void Pair2Vec(
    const LF &oxA, const LF &oxB, const LF &oyA, const LF &oyB,
    const LF &xA, const LF &xB, const LF &yA, const LF &yB,
    const LF &hrA, const LF &hiA, const LF &hrB, const LF &hiB,
    const LF &w0, const LF &w1, const LF &w2, const LF &w3, uint64_t m) {
  const BinaryRepeatParams rp{1, 1, 1, 8, 8, 8};
  Add<float, true>(w0, xA, xB, m, 1, rp);   Sub<float, false>(w1, xA, xB, m, 1, rp);
  Add<float, false>(w2, yA, yB, m, 1, rp);  Sub<float, false>(w3, yA, yB, m, 1, rp);
  PipeBarrier<PIPE_V>();
  Add<float, false>(oxA, w0, w3, m, 1, rp); Sub<float, false>(oyA, w2, w1, m, 1, rp);
  Sub<float, false>(oxB, w0, w3, m, 1, rp); Add<float, false>(oyB, w2, w1, m, 1, rp);
  PipeBarrier<PIPE_V>();
  Mul<float, false>(w0, oxA, hrA, m, 1, rp); Mul<float, false>(w1, oyA, hiA, m, 1, rp);
  Mul<float, false>(w2, oxA, hiA, m, 1, rp); Mul<float, false>(w3, oyA, hrA, m, 1, rp);
  PipeBarrier<PIPE_V>();
  Sub<float, false>(oxA, w0, w1, m, 1, rp); Add<float, false>(oyA, w2, w3, m, 1, rp);
  Mul<float, false>(w0, oxB, hrB, m, 1, rp); Mul<float, false>(w1, oyB, hiB, m, 1, rp);
  Mul<float, false>(w2, oxB, hiB, m, 1, rp); Mul<float, false>(w3, oyB, hrB, m, 1, rp);
  PipeBarrier<PIPE_V>();
  Sub<float, false>(oxB, w0, w1, m, 1, rp); Add<float, false>(oyB, w2, w3, m, 1, rp);
  PipeBarrier<PIPE_V>();
  Add<float, false>(w0, oxA, oxB, m, 1, rp); Sub<float, false>(w1, oxA, oxB, m, 1, rp);
  Add<float, false>(w2, oyA, oyB, m, 1, rp); Sub<float, false>(w3, oyA, oyB, m, 1, rp);
  PipeBarrier<PIPE_V>();
  Sub<float, false>(oxA, w0, w3, m, 1, rp); Add<float, false>(oxB, w0, w3, m, 1, rp);
  Add<float, false>(oyA, w2, w1, m, 1, rp); Sub<float, false>(oyB, w2, w1, m, 1, rp);
  PipeBarrier<PIPE_V>();
}

__aicore__ inline void DeintPass1(const LH &tmp, const LH &in) {
  const uint64_t iB = in.GetPhyAddr(), tB = tmp.GetPhyAddr();
  uint64_t s[16], d[16];
  const TransDataTo5HDParams p{false, false, 32, 32, 32};
  for (uint32_t k = 0U; k < 16U; ++k) { s[k] = iB + 64ULL * k; d[k] = tB + 32ULL * k; }
  TransDataTo5HD<half>(d, s, p);
  for (uint32_t k = 0U; k < 16U; ++k) { s[k] = iB + 64ULL * k + 32ULL; d[k] = tB + 32ULL * (16U + k); }
  TransDataTo5HD<half>(d, s, p);
}

__aicore__ inline void DeintPass2(const LH &out, const LH &tmp, uint32_t odd) {
  const uint64_t oB = out.GetPhyAddr(), tB = tmp.GetPhyAddr();
  uint64_t s[16], d[16];
  for (uint32_t k = 0U; k < 16U; ++k) { s[k] = tB + 32ULL * (2U * k + odd); d[k] = oB + 32ULL * k; }
  TransDataTo5HD<half>(d, s, TransDataTo5HDParams{false, false, 32, 16, 32});
}

__aicore__ inline void DeintFloatSplit64(
    const LF &reL, const LF &reR, const LF &imL, const LF &imR, const LF &tmp, const LF &in) {
  const uint64_t iB = in.GetPhyAddr(), tB = tmp.GetPhyAddr();
  const uint64_t rLB = reL.GetPhyAddr(), rRB = reR.GetPhyAddr();
  const uint64_t iLB = imL.GetPhyAddr(), iRB = imR.GetPhyAddr();
  uint64_t s[16], d[16];
  const TransDataTo5HDParams p1{false, false, 16, 32, 32}, p2{false, false, 16, 8, 32};
  for (uint32_t k = 0U; k < 16U; ++k) { s[k] = iB + 64ULL * k; d[k] = tB + 32ULL * k; }
  TransDataTo5HD<float>(d, s, p1);
  for (uint32_t k = 0U; k < 16U; ++k) { s[k] = iB + 64ULL * k + 32ULL; d[k] = tB + 32ULL * (16U + k); }
  TransDataTo5HD<float>(d, s, p1);
  PipeBarrier<PIPE_V>();
  constexpr uint32_t idxRe[16] = {0,4,8,12,16,20,24,28, 1,5,9,13,17,21,25,29};
  for (uint32_t k = 0U; k < 16U; ++k) { s[k] = tB + 32ULL * idxRe[k]; }
  for (uint32_t c = 0U; c < 8U; ++c) { d[2U * c] = rLB + 32ULL * c; d[2U * c + 1U] = rRB + 32ULL * c; }
  TransDataTo5HD<float>(d, s, p2);
  for (uint32_t k = 0U; k < 16U; ++k) { s[k] = tB + 32ULL * (idxRe[k] + 2U); }
  for (uint32_t c = 0U; c < 8U; ++c) { d[2U * c] = iLB + 32ULL * c; d[2U * c + 1U] = iRB + 32ULL * c; }
  TransDataTo5HD<float>(d, s, p2);
}

__aicore__ inline void BroadcastCol0Half(const LH &col0Tr, const LH &c0OutH) {
  const uint64_t sB = c0OutH.GetPhyAddr(), dB = col0Tr.GetPhyAddr();
  uint64_t s[16], d[16];
  for (uint32_t k = 0U; k < 16U; ++k) { s[k] = sB; d[k] = dB + 32ULL * k; }
  TransDataTo5HD<half>(d, s, TransDataTo5HDParams{false, false, 8, 16, 1});
}

__aicore__ inline void BuildHalfH(
    const LF &hCol0, const LF &hCol1, const LF &hcBuf,
    const LF &hRawPos, const LF &hRawNeg, const LF &hTmp, const LF &tmpLR,
    const LU &rev64, const LU &rowRev64, const LU &hCol0Pos, const LU &hCol0Neg) {
  auto hr_mp = hCol0[0U], hi_mp = hCol0[1024U], hr_mm = hCol0[2048U], hi_mm = hCol0[3072U];
  auto hr_pp = hCol1[0U], hi_pp = hCol1[1024U], hr_pm = hCol1[2048U], hi_pm = hCol1[3072U];
  auto hc_rA = hcBuf[0U], hc_iA = hcBuf[32U], hc_rB = hcBuf[64U], hc_iB = hcBuf[96U];
  auto tLRe = tmpLR[0U], tLIm = tmpLR[1024U], tRRe = tmpLR[2048U], tRIm = tmpLR[3072U];
  const CopyRepeatParams cp1{1, 1, 8, 8};

  DeintFloatSplit64(hr_pp, tRRe, hi_pp, tRIm, hTmp, hRawPos);
  PipeBarrier<PIPE_V>();
  Gather(hr_pm[0U],   tRRe[0U],   rev64, 0U, 64, 8, 8);
  Gather(hr_pm[512U], tRRe[512U], rev64, 0U, 64, 8, 8);
  Gather(hi_pm[0U],   tRIm[0U],   rev64, 0U, 64, 8, 8);
  Gather(hi_pm[512U], tRIm[512U], rev64, 0U, 64, 8, 8);
  Gather(hc_rA, hRawPos, hCol0Pos, 0U, 32, 1, 8);
  Gather(hc_iA, hRawPos, hCol0Pos, 4U, 32, 1, 8);
  PipeBarrier<PIPE_V>();

  DeintFloatSplit64(tLRe, tRRe, tLIm, tRIm, hTmp, hRawNeg);
  PipeBarrier<PIPE_V>();
  Copy<float, true>(hr_mp[0U], tLRe[15U * 64U], 64, 1, cp1);
  Copy<float, false>(hi_mp[0U], tLIm[15U * 64U], 64, 1, cp1);
  for (uint32_t r = 1U; r < 16U; ++r) {
    Copy<float, false>(hr_mp[r * 64U], tLRe[(15U - r) * 64U], 64, 1, cp1);
    Copy<float, false>(hi_mp[r * 64U], tLIm[(15U - r) * 64U], 64, 1, cp1);
  }
  Gather(hr_mm[0U],   tRRe[512U], rowRev64, 0U, 64, 8, 8);
  Gather(hr_mm[512U], tRRe[0U],   rowRev64, 0U, 64, 8, 8);
  Gather(hi_mm[0U],   tRIm[512U], rowRev64, 0U, 64, 8, 8);
  Gather(hi_mm[512U], tRIm[0U],   rowRev64, 0U, 64, 8, 8);
  Gather(hc_rB, hRawNeg, hCol0Neg, 0U, 32, 1, 8);
  Gather(hc_iB, hRawNeg, hCol0Neg, 4U, 32, 1, 8);
  PipeBarrier<PIPE_V>();
}

__aicore__ inline void FilterHalf16(
    const LH &gxH, const LH &gyH, const LF &hCol0, const LF &hCol1,
    const LF &hcBuf, const LF &c0Buf, const LH &r0OutH,
    const LF &cCol0, const LF &cCol1, const LU &idxCol032H, bool hasRow0) {
  auto gxP = gxH[0U], gxN = gxH[2048U], gyP = gyH[0U], gyN = gyH[2048U];
  auto hr_mp = hCol0[0U], hi_mp = hCol0[1024U], hr_mm = hCol0[2048U], hi_mm = hCol0[3072U];
  auto hr_pp = hCol1[0U], hi_pp = hCol1[1024U], hr_pm = hCol1[2048U], hi_pm = hCol1[3072U];
  auto hc_rA = hcBuf[0U], hc_iA = hcBuf[32U], hc_rB = hcBuf[64U], hc_iB = hcBuf[96U];
  auto c0_xA = c0Buf[0U], c0_xB = c0Buf[32U], c0_yA = c0Buf[64U], c0_yB = c0Buf[96U];
  auto c0_oxA = c0Buf[128U], c0_oxB = c0Buf[160U], c0_oyA = c0Buf[192U], c0_oyB = c0Buf[224U];
  auto r0GxP = r0OutH[0U], r0GxN = r0OutH[128U], r0GyP = r0OutH[256U], r0GyN = r0OutH[384U];
  auto c0OutH = r0OutH[512U];

  auto b0 = cCol0[0U],    b1 = cCol0[1024U], b4 = cCol0[2048U], b5 = cCol0[3072U];
  auto b8 = cCol0[4096U], b10 = cCol0[5120U], b12 = cCol0[6144U], b14 = cCol0[7168U];
  auto b16 = cCol0[8192U], b18 = cCol0[9216U];
  auto b2 = cCol1[0U],    b3 = cCol1[1024U], b6 = cCol1[2048U], b7 = cCol1[3072U];
  auto b9 = cCol1[4096U], b11 = cCol1[5120U], b13 = cCol1[6144U], b15 = cCol1[7168U];
  auto b17 = cCol1[8192U], b19 = cCol1[9216U];

  const UnaryRepeatParams cs{1, 1, 8, 8};
  const BinaryRepeatParams rp{1, 1, 1, 8, 8, 8};
  const CopyRepeatParams cpRow{1, 1, 8, 8}, cpCol0{1, 1, 8, 1};
  constexpr auto RN = RoundMode::CAST_NONE, RR = RoundMode::CAST_RINT;

  auto c0U = c0OutH.ReinterpretCast<uint16_t>();
  Gather(c0U[0U],  gxP.ReinterpretCast<uint16_t>(), idxCol032H, 0U, 32, 1, 8);
  Gather(c0U[32U], gxN.ReinterpretCast<uint16_t>(), idxCol032H, 0U, 32, 1, 8);
  Gather(c0U[64U], gyP.ReinterpretCast<uint16_t>(), idxCol032H, 0U, 32, 1, 8);
  Gather(c0U[96U], gyN.ReinterpretCast<uint16_t>(), idxCol032H, 0U, 32, 1, 8);
  PipeBarrier<PIPE_V>();
  Cast<float, half, true>(c0_xA, c0OutH[0U], RN, 32, 1, cs);
  Cast<float, half, false>(c0_xB, c0OutH[32U], RN, 32, 1, cs);
  Cast<float, half, false>(c0_yA, c0OutH[64U], RN, 32, 1, cs);
  Cast<float, half, false>(c0_yB, c0OutH[96U], RN, 32, 1, cs);
  PipeBarrier<PIPE_V>();
  Pair2Vec(c0_oxA, c0_oxB, c0_oyA, c0_oyB, c0_xA, c0_xB, c0_yA, c0_yB,
           hc_rA, hc_iA, hc_rB, hc_iB, b0, b1, b2, b3, 32);
  if (hasRow0) {
    uint64_t m016[2] = {0x00010001ULL, 0ULL};
    Mul<float, true>(b0, c0_xA, hc_rA, m016, 1, rp);  Mul<float, false>(b1, c0_yA, hc_iA, m016, 1, rp);
    Mul<float, false>(b2, c0_xA, hc_iA, m016, 1, rp); Mul<float, false>(b3, c0_yA, hc_rA, m016, 1, rp);
    Mul<float, false>(b4, c0_xB, hc_rB, m016, 1, rp); Mul<float, false>(b5, c0_yB, hc_iB, m016, 1, rp);
    Mul<float, false>(b6, c0_xB, hc_iB, m016, 1, rp); Mul<float, false>(b7, c0_yB, hc_rB, m016, 1, rp);
    PipeBarrier<PIPE_V>();
    Sub<float, false>(c0_oxA, b0, b1, m016, 1, rp); Add<float, false>(c0_oyA, b2, b3, m016, 1, rp);
    Sub<float, false>(c0_oxB, b4, b5, m016, 1, rp); Add<float, false>(c0_oyB, b6, b7, m016, 1, rp);
    PipeBarrier<PIPE_V>();
    Muls<float, false>(c0_oxA, c0_oxA, 4.0f, m016, 1, cs); Muls<float, false>(c0_oyA, c0_oyA, 4.0f, m016, 1, cs);
    Muls<float, false>(c0_oxB, c0_oxB, 4.0f, m016, 1, cs); Muls<float, false>(c0_oyB, c0_oyB, 4.0f, m016, 1, cs);
    PipeBarrier<PIPE_V>();
  }
  Cast<half, float, true>(c0OutH[0U], c0_oxA, RR, 32, 1, cs);
  Cast<half, float, false>(c0OutH[32U], c0_oxB, RR, 32, 1, cs);
  Cast<half, float, false>(c0OutH[64U], c0_oyA, RR, 32, 1, cs);
  Cast<half, float, false>(c0OutH[96U], c0_oyB, RR, 32, 1, cs);
  PipeBarrier<PIPE_V>();

  Cast<float, half, true>(b0, gxP[0U], RN, 64, 16, cs);   Cast<float, half, false>(b1, gxP[64U], RN, 64, 16, cs);
  Cast<float, half, false>(b2, gxN[0U], RN, 64, 16, cs);  Cast<float, half, false>(b3, gxN[64U], RN, 64, 16, cs);
  Cast<float, half, false>(b4, gyP[0U], RN, 64, 16, cs);  Cast<float, half, false>(b5, gyP[64U], RN, 64, 16, cs);
  Cast<float, half, false>(b6, gyN[0U], RN, 64, 16, cs);  Cast<float, half, false>(b7, gyN[64U], RN, 64, 16, cs);
  PipeBarrier<PIPE_V>();

  if (hasRow0) {
    Pair2Vec(b8, b9, b10, b11, b0, b1, b4, b5, hr_pp, hi_pp, hr_pm, hi_pm, b16, b17, b18, b19, 64);
    Pair2Vec(b12, b13, b14, b15, b2, b3, b6, b7, hr_mp, hi_mp, hr_mm, hi_mm, b16, b17, b18, b19, 64);
    Cast<half, float, false>(r0GxP[0U], b8, RR, 64, 1, cs);  Cast<half, float, false>(r0GxP[64U], b9, RR, 64, 1, cs);
    Cast<half, float, false>(r0GyP[0U], b10, RR, 64, 1, cs); Cast<half, float, false>(r0GyP[64U], b11, RR, 64, 1, cs);
    Cast<half, float, false>(r0GxN[0U], b12, RR, 64, 1, cs); Cast<half, float, false>(r0GxN[64U], b13, RR, 64, 1, cs);
    Cast<half, float, false>(r0GyN[0U], b14, RR, 64, 1, cs); Cast<half, float, false>(r0GyN[64U], b15, RR, 64, 1, cs);
    PipeBarrier<PIPE_V>();
  }

  Add<float, false>(b8, b0, b3, 64, 16, rp);  Sub<float, false>(b12, b0, b3, 64, 16, rp);
  Add<float, false>(b10, b1, b2, 64, 16, rp); Sub<float, false>(b14, b1, b2, 64, 16, rp);
  Add<float, false>(b9, b4, b7, 64, 16, rp);  Sub<float, false>(b13, b4, b7, 64, 16, rp);
  Add<float, false>(b11, b5, b6, 64, 16, rp); Sub<float, false>(b15, b5, b6, 64, 16, rp);
  PipeBarrier<PIPE_V>();
  Add<float, false>(b0, b10, b13, 64, 16, rp); Sub<float, false>(b1, b11, b12, 64, 16, rp);
  Sub<float, false>(b2, b10, b13, 64, 16, rp); Add<float, false>(b3, b11, b12, 64, 16, rp);
  Add<float, false>(b4, b8, b15, 64, 16, rp);  Sub<float, false>(b5, b9, b14, 64, 16, rp);
  Sub<float, false>(b6, b8, b15, 64, 16, rp);  Add<float, false>(b7, b9, b14, 64, 16, rp);
  PipeBarrier<PIPE_V>();
  Mul<float, false>(b8, b0, hr_pp, 64, 16, rp);  Mul<float, false>(b13, b1, hi_pp, 64, 16, rp);
  Mul<float, false>(b16, b0, hi_pp, 64, 16, rp); Mul<float, false>(b9, b2, hr_mm, 64, 16, rp);
  Mul<float, false>(b12, b3, hi_mm, 64, 16, rp); Mul<float, false>(b17, b2, hi_mm, 64, 16, rp);
  Mul<float, false>(b10, b4, hr_pm, 64, 16, rp); Mul<float, false>(b15, b5, hi_pm, 64, 16, rp);
  Mul<float, false>(b18, b4, hi_pm, 64, 16, rp); Mul<float, false>(b11, b6, hr_mp, 64, 16, rp);
  Mul<float, false>(b14, b7, hi_mp, 64, 16, rp); Mul<float, false>(b19, b6, hi_mp, 64, 16, rp);
  PipeBarrier<PIPE_V>();
  Sub<float, false>(b8, b8, b13, 64, 16, rp);   MulAddDst<float, float, false>(b16, b1, hr_pp, 64, 16, rp);
  Sub<float, false>(b9, b9, b12, 64, 16, rp);   MulAddDst<float, float, false>(b17, b3, hr_mm, 64, 16, rp);
  Sub<float, false>(b10, b10, b15, 64, 16, rp); MulAddDst<float, float, false>(b18, b5, hr_pm, 64, 16, rp);
  Sub<float, false>(b11, b11, b14, 64, 16, rp); MulAddDst<float, float, false>(b19, b7, hr_mp, 64, 16, rp);
  PipeBarrier<PIPE_V>();
  Add<float, false>(b0, b8, b9, 64, 16, rp);   Sub<float, false>(b1, b8, b9, 64, 16, rp);
  Add<float, false>(b4, b16, b17, 64, 16, rp); Sub<float, false>(b5, b16, b17, 64, 16, rp);
  Add<float, false>(b2, b10, b11, 64, 16, rp); Sub<float, false>(b3, b10, b11, 64, 16, rp);
  Add<float, false>(b6, b18, b19, 64, 16, rp); Sub<float, false>(b7, b18, b19, 64, 16, rp);
  PipeBarrier<PIPE_V>();
  Sub<float, false>(b8, b2, b5, 64, 16, rp);   Add<float, false>(b9, b2, b5, 64, 16, rp);
  Sub<float, false>(b10, b0, b7, 64, 16, rp);  Add<float, false>(b11, b0, b7, 64, 16, rp);
  Add<float, false>(b12, b6, b1, 64, 16, rp);  Sub<float, false>(b13, b6, b1, 64, 16, rp);
  Add<float, false>(b14, b4, b3, 64, 16, rp);  Sub<float, false>(b15, b4, b3, 64, 16, rp);
  PipeBarrier<PIPE_V>();

  auto col0Tr = b0.ReinterpretCast<half>();
  BroadcastCol0Half(col0Tr, c0OutH);
  Cast<half, float, false>(gxP[0U], b8, RR, 64, 16, cs);   Cast<half, float, false>(gxP[64U], b10, RR, 64, 16, cs);
  Cast<half, float, false>(gxN[0U], b11, RR, 64, 16, cs);  Cast<half, float, false>(gxN[64U], b9, RR, 64, 16, cs);
  Cast<half, float, false>(gyP[0U], b12, RR, 64, 16, cs);  Cast<half, float, false>(gyP[64U], b14, RR, 64, 16, cs);
  Cast<half, float, false>(gyN[0U], b15, RR, 64, 16, cs);  Cast<half, float, false>(gyN[64U], b13, RR, 64, 16, cs);
  PipeBarrier<PIPE_V>();

  if (hasRow0) {
    Copy(gxP, r0GxP, 128, 1, cpRow); Copy(gxN, r0GxN, 128, 1, cpRow);
    Copy(gyP, r0GyP, 128, 1, cpRow); Copy(gyN, r0GyN, 128, 1, cpRow);
    PipeBarrier<PIPE_V>();
  }
  Copy<half, true>(gxP[0U], col0Tr[0U], 1ULL, 16, cpCol0);
  Copy<half, false>(gxP[64U], col0Tr[256U], 1ULL, 16, cpCol0);
  Copy<half, false>(gxN[0U], col0Tr[512U], 1ULL, 16, cpCol0);
  Copy<half, false>(gxN[64U], col0Tr[768U], 1ULL, 16, cpCol0);
  Copy<half, false>(gyP[0U], col0Tr[1024U], 1ULL, 16, cpCol0);
  Copy<half, false>(gyP[64U], col0Tr[1280U], 1ULL, 16, cpCol0);
  Copy<half, false>(gyN[0U], col0Tr[1536U], 1ULL, 16, cpCol0);
  Copy<half, false>(gyN[64U], col0Tr[1792U], 1ULL, 16, cpCol0);
}
#pragma end_pipe

class KernelCubeHartleyC64 {
public:
  __aicore__ inline void Run(GM_ADDR field, GM_ADDR h, GM_ADDR out, GM_ADDR tiling) {
    if ASCEND_IS_AIC { RunCube(out, tiling, static_cast<uint32_t>(GetBlockIdx())); }
    if ASCEND_IS_AIV {
      RunVec(field, h, out, tiling, static_cast<uint32_t>(GetBlockIdx()) / 2U,
             static_cast<uint32_t>(GetSubBlockIdx()));
    }
  }

private:
  __aicore__ inline void FixL1Nz(const LH &dst, const LF &src, uint16_t nSize) {
    copy_matrix_cc_to_cbuf((__cbuf__ half *)dst.GetPhyAddr(), (__cc__ float *)src.GetPhyAddr(),
                           0, nSize, N, N, N, 3, QuantMode_t::F322F16, 0, false, false);
  }
  __aicore__ inline void FixGmHalf64(__gm__ half *dst, const LF &src) {
    copy_matrix_cc_to_gm(dst, (__cc__ float *)src.GetPhyAddr(),
                         0, M, 64, M, 64, 3, QuantMode_t::F322F16, 0, false, true);
  }
  __aicore__ inline void FixGmC64(__gm__ float *dst, const LF &src) {
    copy_matrix_cc_to_gm(dst, (__cc__ float *)src.GetPhyAddr(),
                         0, 128, 128, 256, 128, 3, QuantMode_t::NoQuant, 0, false, true);
  }

  __aicore__ inline void RunCube(GM_ADDR outAddr, GM_ADDR tilingAddr, uint32_t group) {
    set_nd_para(1ULL);
    GlobalTensor<half> outH, wBaseGm, wIntGm; GlobalTensor<float> outF;
    outH.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(outAddr));
    outF.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(outAddr));
    wBaseGm.SetGlobalBuffer(const_cast<__gm__ half *>(reinterpret_cast<const __gm__ half *>(c64Basis.wCol)));
    wIntGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(tilingAddr) + sizeof(FusedPropStepTilingHeader) / 2U);

    LH wColL1(TPosition::A1, 0, 10U * PLANE);
    auto wRowL1 = wColL1[1U * PLANE], wEv0L1 = wColL1[2U * PLANE], wOd0L1 = wColL1[3U * PLANE];
    auto wEv1L1 = wColL1[4U * PLANE], wOd1L1 = wColL1[5U * PLANE];
    auto inX = wColL1[6U * PLANE], inX1 = inX[HALF_PLANE];
    auto inY = wColL1[7U * PLANE], inY1 = inY[HALF_PLANE];
    auto st0 = wColL1[8U * PLANE], st0Bot = st0[HALF_PLANE];
    auto st1 = wColL1[9U * PLANE], st1Bot = st1[HALF_PLANE];

    LH a0(TPosition::A2, 0, 2U * PLANE); auto a1 = a0[PLANE], a1Bot = a1[HALF_PLANE];
    LH b0(TPosition::B2, 0, 2U * PLANE); auto b1 = b0[PLANE];
    LF c0(TPosition::CO1, 0, 2U * PLANE); auto c1 = c0[PLANE];
    auto c0Top = c0, c1Top = c0[HALF_PLANE], cBot0 = c1, cBot1 = c1[HALF_PLANE];

    Nd2NzParams nd128{}; nd128.ndNum = 1; nd128.nValue = N; nd128.dValue = M;
    nd128.srcDValue = M; nd128.dstNzC0Stride = N; nd128.dstNzNStride = 1;
    Nd2NzParams nd64{};  nd64.ndNum = 1; nd64.nValue = 64U; nd64.dValue = M;
    nd64.srcDValue = M; nd64.dstNzC0Stride = 64U; nd64.dstNzNStride = 1;

    LoadData2DParams lin64{}, lin32{}, tr8{};
    lin64.repeatTimes = 64U; lin64.srcStride = 1U;
    lin32.repeatTimes = 32U; lin32.srcStride = 1U;
    tr8.repeatTimes = 8U; tr8.srcStride = 8U; tr8.ifTranspose = true;

    MmadParams mm128{}, mm64m{}, mmI64{}, mmA64{};
    mm128.m = 128; mm128.n = 128; mm128.k = 128; mm128.cmatrixInitVal = true; mm128.unitFlag = 3;
    mm64m.m = 64;  mm64m.n = 128; mm64m.k = 128; mm64m.cmatrixInitVal = true; mm64m.unitFlag = 3;
    mmI64.m = 128; mmI64.n = 64;  mmI64.k = 128; mmI64.cmatrixInitVal = true;
    mmA64.m = 128; mmA64.n = 64;  mmA64.k = 128; mmA64.cmatrixInitVal = false; mmA64.unitFlag = 3;

    DataCopy(wColL1, wBaseGm[0], 2U * PLANE);
    SetFlag<HardEvent::MTE2_MTE1>(0);

    uint32_t batch = group, B = 0U, blocks = 1U; bool onePlane = true;
    do {
      const uint64_t baseH = static_cast<uint64_t>(batch) * (4U * PLANE);
      const uint64_t baseF = static_cast<uint64_t>(batch) * (2U * PLANE);
      __gm__ half *outHPtr = const_cast<__gm__ half *>(outH[baseH].GetPhyAddr());
      __gm__ float *outFPtr = const_cast<__gm__ float *>(outF[baseF].GetPhyAddr());

      if (batch == group) { WaitFlag<HardEvent::MTE2_MTE1>(0); }
      LoadData(a0, wColL1, lin64); LoadData(a1, wRowL1, lin64);

      CrossCoreWaitFlag<2>(1);
      DataCopy(inX, outH[baseH], nd128); SetFlag<HardEvent::MTE2_MTE1>(0);
      WaitFlag<HardEvent::MTE2_MTE1>(0);
      LoadData(b0, inX, lin64); SetFlag<HardEvent::MTE1_M>(0);
      WaitFlag<HardEvent::MTE1_M>(0);
      Mmad(c0, a0, b0, mm128); FixL1Nz(st0, c0, 128U); SetFlag<HardEvent::FIX_MTE1>(0);

      CrossCoreWaitFlag<2>(2);
      DataCopy(inY, outH[baseH + PLANE], nd128); SetFlag<HardEvent::MTE2_MTE1>(1);
      if (batch == group) { DataCopy(wEv0L1, wIntGm[0], 4U * PLANE); SetFlag<HardEvent::MTE2_MTE1>(2); }
      WaitFlag<HardEvent::MTE2_MTE1>(1);
      LoadData(b1, inY, lin64); SetFlag<HardEvent::MTE1_M>(1);
      WaitFlag<HardEvent::MTE1_M>(1);
      Mmad(c1, a0, b1, mm128); FixL1Nz(st1, c1, 128U); SetFlag<HardEvent::FIX_MTE1>(1);

      WaitFlag<HardEvent::FIX_MTE1>(0);
      LoadData(b0, st0, lin64); SetFlag<HardEvent::MTE1_M>(0);
      WaitFlag<HardEvent::MTE1_M>(0);
      Mmad(c0Top, a1, b0, mm64m); FixGmHalf64(outHPtr + 2U * PLANE, c0Top);

      WaitFlag<HardEvent::FIX_MTE1>(1);
      LoadData(b1, st1, lin64); SetFlag<HardEvent::MTE1_M>(1);
      WaitFlag<HardEvent::MTE1_M>(1);
      Mmad(c1Top, a1, b1, mm64m); FixGmHalf64(outHPtr + 3U * PLANE, c1Top);
      CrossCoreSetFlag<2, PIPE_FIX>(3);

      Mmad(cBot0, a1Bot, b0, mm64m); FixGmHalf64(outHPtr + 2U * PLANE + HALF_PLANE, cBot0);
      Mmad(cBot1, a1Bot, b1, mm64m); SetFlag<HardEvent::M_MTE1>(0);
      FixGmHalf64(outHPtr + 3U * PLANE + HALF_PLANE, cBot1);
      CrossCoreSetFlag<2, PIPE_FIX>(5);
      SetFlag<HardEvent::FIX_M>(0);

      if (batch == group) {
        WaitFlag<HardEvent::MTE2_MTE1>(2);
        const auto *hdr = reinterpret_cast<const __gm__ FusedPropStepTilingHeader *>(tilingAddr);
        B = hdr->B; blocks = hdr->usedCores; onePlane = (hdr->mode == 1U);
      }
      WaitFlag<HardEvent::M_MTE1>(0);
      LoadData(a0, wEv1L1, lin64); LoadData(a1, wOd1L1, lin64);

      CrossCoreWaitFlag<2>(4);
      DataCopy(inX, outH[baseH], nd64); SetFlag<HardEvent::MTE2_MTE1>(0);
      DataCopy(inY, outH[baseH + PLANE], nd64); SetFlag<HardEvent::MTE2_MTE1>(1);
      WaitFlag<HardEvent::MTE2_MTE1>(0);
      LoadData(b0, inX, lin32); SetFlag<HardEvent::MTE1_M>(0);
      WaitFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::FIX_M>(0);
      Mmad(c1Top, a0, b0, mmI64); SetFlag<HardEvent::M_MTE1>(0);

      WaitFlag<HardEvent::MTE2_MTE1>(1);
      LoadData(b1, inY, lin32); SetFlag<HardEvent::MTE1_M>(1);
      WaitFlag<HardEvent::MTE1_M>(1);
      Mmad(c1Top, a1, b1, mmA64); SetFlag<HardEvent::M_MTE1>(1);
      FixL1Nz(st1, c1Top, 64U);

      WaitFlag<HardEvent::M_MTE1>(0);
      LoadData(a0, wEv0L1, lin64); SetFlag<HardEvent::MTE1_M>(0);
      WaitFlag<HardEvent::MTE1_M>(0);
      Mmad(c0Top, a0, b0, mmI64);
      WaitFlag<HardEvent::M_MTE1>(1);
      LoadData(a1, wOd0L1, lin64); SetFlag<HardEvent::MTE1_M>(1);
      WaitFlag<HardEvent::MTE1_M>(1);
      Mmad(c0Top, a1, b1, mmA64); SetFlag<HardEvent::M_MTE1>(1);
      FixL1Nz(st0, c0Top, 64U); SetFlag<HardEvent::FIX_M>(1);

      CrossCoreWaitFlag<2>(6);
      DataCopy(inX1, outH[baseH + HALF_PLANE], nd64); SetFlag<HardEvent::MTE2_MTE1>(0);
      DataCopy(inY1, outH[baseH + PLANE + HALF_PLANE], nd64); SetFlag<HardEvent::MTE2_MTE1>(1);
      WaitFlag<HardEvent::MTE2_MTE1>(0); WaitFlag<HardEvent::M_MTE1>(1);
      LoadData(b0, inX1, lin32); SetFlag<HardEvent::MTE1_M>(0);
      WaitFlag<HardEvent::MTE1_M>(0);
      Mmad(cBot0, a0, b0, mmI64); SetFlag<HardEvent::M_MTE1>(0);

      WaitFlag<HardEvent::MTE2_MTE1>(1);
      LoadData(b1, inY1, lin32); SetFlag<HardEvent::MTE1_M>(1);
      WaitFlag<HardEvent::MTE1_M>(1);
      Mmad(cBot0, a1, b1, mmA64); SetFlag<HardEvent::M_MTE1>(1);
      FixL1Nz(st0Bot, cBot0, 64U); SetFlag<HardEvent::FIX_MTE1>(0);

      WaitFlag<HardEvent::M_MTE1>(0);
      LoadData(a0, wEv1L1, lin64); SetFlag<HardEvent::MTE1_M>(0);
      WaitFlag<HardEvent::MTE1_M>(0);
      Mmad(cBot1, a0, b0, mmI64); SetFlag<HardEvent::M_MTE1>(0);

      WaitFlag<HardEvent::M_MTE1>(1);
      LoadData(a1, wOd1L1, lin64); SetFlag<HardEvent::MTE1_M>(1);
      WaitFlag<HardEvent::MTE1_M>(1);
      Mmad(cBot1, a1, b1, mmA64);
      FixL1Nz(st1Bot, cBot1, 64U); SetFlag<HardEvent::FIX_MTE1>(1);

      WaitFlag<HardEvent::M_MTE1>(0);
      #pragma unroll
      for (uint32_t r = 0U; r < 8U; ++r) { LoadData(a0[r * 2048U], wRowL1[r * 256U], tr8); }
      WaitFlag<HardEvent::FIX_MTE1>(0);
      LoadData(b0, st0, lin64); SetFlag<HardEvent::MTE1_M>(0);
      WaitFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::FIX_M>(1);
      Mmad(c0, a0, b0, mm128); FixGmC64(outFPtr, c0);

      WaitFlag<HardEvent::FIX_MTE1>(1);
      LoadData(b1, st1, lin64); SetFlag<HardEvent::MTE1_M>(1);
      WaitFlag<HardEvent::MTE1_M>(1);
      Mmad(c1, a0, b1, mm128); FixGmC64(outFPtr + 128U, c1);

      if (onePlane) return;
      batch += blocks;
      if (batch < B) PipeBarrier<PIPE_ALL>();
    } while (batch < B);
  }

  __aicore__ inline void RunVec(GM_ADDR fieldAddr, GM_ADDR hAddr, GM_ADDR outAddr,
                                GM_ADDR tilingAddr, uint32_t group, uint32_t sub);
};

#pragma begin_pipe(V)
__aicore__ inline void KernelCubeHartleyC64::RunVec(
    GM_ADDR fieldAddr, GM_ADDR hAddr, GM_ADDR outAddr,
    GM_ADDR tilingAddr, uint32_t group, uint32_t sub) {
  GlobalTensor<float> fieldF, hF; GlobalTensor<half> outH; GlobalTensor<uint32_t> tblGm;
  fieldF.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fieldAddr));
  hF.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(hAddr));
  outH.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(outAddr));
  tblGm.SetGlobalBuffer(const_cast<__gm__ uint32_t *>(c64Tables.rev64));

  LU rev64(TPosition::VECCALC, 0, 1120U);
  auto rowRev64 = rev64[512U], col032H = rowRev64[512U], hCol0Pos = col032H[32U], hCol0Neg = hCol0Pos[32U];
  LF hcBuf0(TPosition::VECCALC, 4608U, 128U), hcBuf1(TPosition::VECCALC, 5120U, 128U);
  LF c0Buf(TPosition::VECCALC, 5632U, 256U);
  LH r0OutH(TPosition::VECCALC, 6656U, 640U);

  LF s1Field(TPosition::VECCALC, 8192U, PLANE);
  LH s1Tmp(TPosition::VECCALC, 8192U, PLANE), s1Re(TPosition::VECCALC, 41216U, HALF_PLANE);
  LH s1Im(TPosition::VECCALC, 57856U, HALF_PLANE), s1Half(TPosition::VECCALC, 74496U, PLANE);

  LF h0Col0(TPosition::VECCALC, 8192U, 4096U), h0Col1(TPosition::VECCALC, 24832U, 4096U);
  LH gxH0(TPosition::VECCALC, 41472U, 4096U), gyH0(TPosition::VECCALC, 49920U, 4096U);
  LF cCol0(TPosition::VECCALC, 58368U, 10240U), cCol1(TPosition::VECCALC, 99584U, 10240U);
  LF hRaw1Pos(TPosition::VECCALC, 74752U, 4096U), hRaw1Neg(TPosition::VECCALC, 91136U, 4096U);
  LF hRaw0Pos(TPosition::VECCALC, 107520U, 4096U), hRaw0Neg(TPosition::VECCALC, 123904U, 4096U);
  LF h1Col0(TPosition::VECCALC, 140800U, 4096U), h1Col1(TPosition::VECCALC, 157440U, 4096U);
  LF hTmp(TPosition::VECCALC, 174080U, 4096U);
  LH gxH1(TPosition::VECCALC, 174080U, 4096U), gyH1(TPosition::VECCALC, 182528U, 4096U);

  const UnaryRepeatParams castF2H{1, 1, 4, 8};
  const uint64_t subFOff0 = static_cast<uint64_t>(group) * (2U * PLANE) + static_cast<uint64_t>(sub) * PLANE;
  DataCopy(s1Field, fieldF[subFOff0], PLANE); SetFlag<HardEvent::MTE2_V>(0);
  DataCopy(rev64, tblGm, 1120U);              SetFlag<HardEvent::MTE2_V>(2);

  const auto *hdr = reinterpret_cast<const __gm__ FusedPropStepTilingHeader *>(tilingAddr);
  const uint32_t B = hdr->B, Bh = hdr->Bh, blocks = hdr->usedCores;
  const bool onePlane = (hdr->mode == 1U), broadcastH = (Bh == 1U);

  uint32_t batch = group;
  do {
    const uint64_t baseF = static_cast<uint64_t>(batch) * (2U * PLANE);
    const uint64_t baseH = static_cast<uint64_t>(batch) * (4U * PLANE);
    const uint64_t subFOff = baseF + static_cast<uint64_t>(sub) * PLANE;
    const uint64_t hBase = broadcastH ? 0ULL : baseF;

    if (batch != group) { DataCopy(s1Field, fieldF[subFOff], PLANE); SetFlag<HardEvent::MTE2_V>(0); }
    DataCopy(hRaw0Pos, hF[hBase + static_cast<uint64_t>(sub) * 16U * 256U], 4096U);
    if (sub == 0U) {
      DataCopy(hRaw0Neg[0U],         hF[hBase + 113U * 256U], 15U * 256U);
      DataCopy(hRaw0Neg[15U * 256U], hF[hBase + 64U * 256U],  256U);
    } else {
      DataCopy(hRaw0Neg[0U],         hF[hBase + 97U * 256U],  16U * 256U);
    }
    SetFlag<HardEvent::MTE2_V>(1);

    WaitFlag<HardEvent::MTE2_V>(0);
    Cast<half, float, true>(s1Half[0],           s1Field[0],          RoundMode::CAST_RINT, 64, 128, castF2H);
    Cast<half, float, false>(s1Half[HALF_PLANE], s1Field[HALF_PLANE], RoundMode::CAST_RINT, 64, 128, castF2H);
    PipeBarrier<PIPE_V>();
    DeintPass1(s1Tmp, s1Half);
    SetFlag<HardEvent::V_MTE2>(0);
    PipeBarrier<PIPE_V>();
    DeintPass2(s1Re, s1Tmp, 0U); SetFlag<HardEvent::V_MTE3>(0);
    DeintPass2(s1Im, s1Tmp, 1U); SetFlag<HardEvent::V_MTE3>(1);

    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(outH[baseH + static_cast<uint64_t>(sub) * HALF_PLANE], s1Re, HALF_PLANE);
    CrossCoreSetFlag<2, PIPE_MTE3>(1);

    WaitFlag<HardEvent::V_MTE3>(1);
    DataCopy(outH[baseH + PLANE + static_cast<uint64_t>(sub) * HALF_PLANE], s1Im, HALF_PLANE);
    CrossCoreSetFlag<2, PIPE_MTE3>(2);

    WaitFlag<HardEvent::V_MTE2>(0);
    DataCopy(hRaw1Pos, hF[hBase + static_cast<uint64_t>(32U + sub * 16U) * 256U], 4096U);
    DataCopy(hRaw1Neg, hF[hBase + static_cast<uint64_t>(81U - sub * 16U) * 256U], 4096U);
    SetFlag<HardEvent::MTE2_V>(3);

    if (batch == group) { WaitFlag<HardEvent::MTE2_V>(2); }
    WaitFlag<HardEvent::MTE2_V>(1);
    SetFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(0);
    BuildHalfH(h0Col0, h0Col1, hcBuf0, hRaw0Pos, hRaw0Neg, hTmp, cCol0, rev64, rowRev64, hCol0Pos, hCol0Neg);
    WaitFlag<HardEvent::MTE2_V>(3);
    BuildHalfH(h1Col0, h1Col1, hcBuf1, hRaw1Pos, hRaw1Neg, hTmp, cCol0, rev64, rowRev64, hCol0Pos, hCol0Neg);
    SetFlag<HardEvent::V_MTE2>(1);

    const uint64_t off0 = static_cast<uint64_t>(sub) * 4096U;
    const uint64_t off1 = HALF_PLANE + off0;
    CrossCoreWaitFlag<2>(3);
    DataCopy(gxH0, outH[baseH + 2U * PLANE + off0], 4096U);
    DataCopy(gyH0, outH[baseH + 3U * PLANE + off0], 4096U);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    FilterHalf16(gxH0, gyH0, h0Col0, h0Col1, hcBuf0, c0Buf, r0OutH, cCol0, cCol1, col032H, sub == 0U);
    SetFlag<HardEvent::V_MTE3>(0);

    // Overlap Half 1 MTE2 load into disjoint gxH1/gyH1 with Half 0 MTE3 store!
    WaitFlag<HardEvent::V_MTE2>(1);
    CrossCoreWaitFlag<2>(5);
    DataCopy(gxH1, outH[baseH + 2U * PLANE + off1], 4096U);
    DataCopy(gyH1, outH[baseH + 3U * PLANE + off1], 4096U);
    SetFlag<HardEvent::MTE2_V>(0);

    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(outH[baseH + off0],         gxH0, 4096U);
    DataCopy(outH[baseH + PLANE + off0], gyH0, 4096U);
    CrossCoreSetFlag<2, PIPE_MTE3>(4);

    WaitFlag<HardEvent::MTE2_V>(0);
    FilterHalf16(gxH1, gyH1, h1Col0, h1Col1, hcBuf1, c0Buf, r0OutH, cCol0, cCol1, col032H, false);
    SetFlag<HardEvent::V_MTE3>(1);
    WaitFlag<HardEvent::V_MTE3>(1);
    DataCopy(outH[baseH + off1],         gxH1, 4096U);
    DataCopy(outH[baseH + PLANE + off1], gyH1, 4096U);
    CrossCoreSetFlag<2, PIPE_MTE3>(6);

    if (onePlane) return;
    batch += blocks;
    if (batch < B) PipeBarrier<PIPE_ALL>();
  } while (batch < B);
}
#pragma end_pipe

}  // namespace fps_cube128_c64
