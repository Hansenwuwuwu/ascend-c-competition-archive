#ifndef RANDOM_WALK_MED_ZEROWS_H
#define RANDOM_WALK_MED_ZEROWS_H

#include "kernel_operator.h"
#include "random_walk_tiling.h"

namespace medzerows {

using namespace AscendC;

// ============================================================================
// W1v5b Gold: Pure PIPE_V bm16+bmL2 (Zero Scalar Scatter!) + Direct Half wLutH +
//             4-Barrier FP16 2-Level vcgadd + SWAR + 4xLD_B64 16-Edge Scan (< 8.5 KB!)
//   Covers: N <= 512, E <= 2048, dyadic (maxW <= 64), 2 <= L <= 32, B <= 512 (f32 + f16)
//   Lives in MODE 2 (.text.unlikely, noinline) -> ZERO bytes added to _8/_24/Group1/_5!
// ============================================================================

// ---- Permanent Buffers ([0 .. 25,600), 100% Disjoint, BG0/BG1 Alternating) ----
constexpr uint32_t W5_COL2U32_OFF   = 0u;       //  8,704 B (%512==0   BG0; (2048+128) u32; ends 8,704)
constexpr uint32_t W5_BM16_OFF      = 8704u;    //  8,192 B (%512==0   BG0; 128 x 64 B (or 32 B); ends 16,896)
constexpr uint32_t W5_BML2_OFF      = 16896u;   //  1,024 B (%512==0   BG0; 16 x 64 B L2 super-tiles; ends 17,920)
constexpr uint32_t W5_RPI16_OFF     = 17920u;   //  1,280 B (<= 640 int16 normalized [-1, nE32]; ends 19,200)
constexpr uint32_t W5_COLU16_OFF    = 19200u;   //  4,096 B (<= 2048 u16; ends 23,296)
constexpr uint32_t W5_WLUTH_OFF     = 23296u;   //  1,024 B (%512==256 BG1; 512 half; ends 24,320)
constexpr uint32_t W5_CW1H_OFF      = 24576u;   //    256 B (%512==0   BG0; const hW1, src0RepStride=0; ends 24,832)
constexpr uint32_t W5_CWQH_OFF      = 24832u;   //    256 B (%512==256 BG1; const hWQ cmpmask; ends 25,088)
constexpr uint32_t W5_INP_OFF       = 25088u;   //    256 B (%512==0   BG0; 64 B inP mask; ends 25,344)
constexpr uint32_t W5_ZERO_OFF      = 25344u;   //    256 B (%512==256 BG1; 256 B zero cmpmask; ends 25,600)
constexpr uint32_t W5_SEED_OFF      = 25600u;   //    512 B (<= 64 int64 seeds per tile; ends 26,112)
constexpr uint32_t W5_POW2_OFF      = 26112u;   //    256 B (16 u16 pow2 LUT; ends 26,368)
constexpr uint32_t W5_RAND_TILE_OFF = 26368u;   //  8,192 B (<= 64 * 32 * 4 B rand per tile; ends 34,560)
constexpr uint32_t W5_OUT_TILE_OFF  = 34560u;   // 17,408 B (<= 64 * 33 * 8 B full-tile out; ends 51,968)

// ---- Walk Scratch Region ([52,480 .. 62,464), 100% BG0/BG1-Disjoint!) ----
constexpr uint32_t W5_WH_OFF        = 52480u;   //  4,352 B (%512==256? 52480%512==256 BG1; ends 56,832)
constexpr uint32_t W5_CHKH_OFF      = 56832u;   //    512 B (%512==0   BG0; <= 256 half; ends 57,344)
constexpr uint32_t W5_CHKI16_OFF    = 57600u;   //    512 B (%512==256 BG1; <= 256 int16; ends 58,112)
constexpr uint32_t W5_BLK256H_OFF   = 58112u;   //    256 B (%512==256 BG1; <= 128 half; ends 58,368)
constexpr uint32_t W5_BLK256I_OFF   = 58368u;   //    256 B (%512==0   BG0; <= 128 int16; ends 58,624)
constexpr uint32_t W5_CHKF_OFF      = 58624u;   //  1,024 B (%512==256 BG1; maxW>8 fallback; ends 59,648)
constexpr uint32_t W5_BLK128F_OFF   = 59904u;   //    256 B (%512==0   BG0; maxW>8 fallback; ends 60,160)
constexpr uint32_t W5_OVMASK_OFF    = 60160u;   //    512 B (<= 264 B vcmpvs_eq mask; ends 60,672)
constexpr uint32_t W5_TREE_ACC_OFF  = 60928u;   //    512 B (%512==0   BG0; TreeOr scratch; ends 61,440)
constexpr uint32_t W5_TREE_TMP_OFF  = 61696u;   //    512 B (%512==256 BG1; TreeOr L2 sub-result; ends 62,208)

// ---- Shared Phase-1 Init / Phase-2 Lazy bm16 Build Scratch ([62,464 .. 152,064) < 196,608!) ----
// Phase 1: Graph Setup Init Scratch (ends 112,384)
constexpr uint32_t W5_INIT_RP64_OFF  = 62464u;  //  4,352 B (ends 66,816)
constexpr uint32_t W5_INIT_COL64_OFF = 66816u;  // 16,384 B (ends 83,200)
constexpr uint32_t W5_INIT_LO_OFF    = 83200u;  //  8,192 B (ends 91,392)
constexpr uint32_t W5_INIT_HI_OFF    = 91392u;  //  8,192 B (ends 99,584)
constexpr uint32_t W5_INIT_COLF_OFF  = 99584u;  //  8,192 B (ends 107,776)
constexpr uint32_t W5_INIT_RPF_OFF   = 107776u; //  2,560 B (ends 110,336)
constexpr uint32_t W5_INIT_TMP_OFF   = 110336u; //  2,048 B (ends 112,384)

// Phase 2: Lazy PIPE_V bm16 Build Scratch ([62,464 .. 152,064))
constexpr uint32_t W5_BM_WORDH_OFF   = 62464u;  //  4,096 B (2048 half; ends 66,560)
constexpr uint32_t W5_BM_BITU16_OFF  = 66560u;  //  4,096 B (2048 u16; ends 70,656)
constexpr uint32_t W5_BM_MASK30_OFF  = 70656u;  //    256 B (256 B const 30u; ends 70,912)
constexpr uint32_t W5_BM_SCR32_OFF   = 71168u;  //  8,192 B (2048 u32/f32 temp; ends 79,360)
constexpr uint32_t W5_BM_CMPM_OFF    = 79360u;  //  2,048 B (8 words x 256 B masks; ends 81,408)
constexpr uint32_t W5_BM_TMP_OFF     = 81408u;  // 32,768 B (%512==0   BG0; 8 words x 4 KB; ends 114,176)
constexpr uint32_t W5_BM_TR_OFF      = 114432u; // 32,768 B (%512==256 BG1; 8 words x 4 KB; ends 147,200)
constexpr uint32_t W5_BM_RED_OFF     = 147456u; //  4,096 B (%512==0   BG0; 16 words x 8 groups x 32 B; ends 151,552)

// Bit-exact fast integer sampler for 1 <= totW <= 131,072
template <typename DT_RAND>
__aicore__ __attribute__((always_inline)) uint32_t SampleFastW5(
    const __ubuf__ uint16_t *rd16, const __ubuf__ uint32_t *rd32, uint32_t off, uint32_t totW) {
    if constexpr (IsHalfType<DT_RAND>::value) {
        const uint32_t bu = static_cast<uint32_t>(rd16[off]);
        const uint32_t exp = bu >> 10u;
        if (__builtin_expect((exp - 1u) < 14u, 1)) {
            return (((bu & 0x3FFu) | 0x400u) * totW) >> (25u - exp);
        }
        if (__builtin_expect(exp == 0u, 0)) {
            return (bu * totW) >> 24u;
        }
        return (bu <= 0x7C00u) ? (totW - 1u) : 0u;
    } else {
        const uint32_t b = rd32[off];
        if (__builtin_expect((b - 0x35800000u) < 0x0A000000u, 1)) {
            const uint64_t m = static_cast<uint64_t>(b & 0x7FFFFFu) | 0x800000ULL;
            return static_cast<uint32_t>((m * static_cast<uint64_t>(totW)) >> (150u - (b >> 23u)));
        }
        return (b >= 0x3F800000u && b <= 0x7F800000u) ? (totW - 1u) : 0u;
    }
}

// Per-walker cold OOB fallback (100% self-contained, zero SyncAll, zero cross-core race!)
template <typename DT_RAND>
__aicore__ __attribute__((noinline, cold, section(".text.unlikely"))) void WalkOneWalkerOobColdW4(
    const __gm__ int64_t *rpGm, const __gm__ int64_t *clGm,
    const __gm__ DT_RAND *rdGm, __gm__ int64_t *outGm,
    uint32_t w, int64_t seedV, uint32_t nN32, uint32_t nE32, uint32_t wl,
    uint32_t wP, uint32_t w1, uint32_t wQ, bool qIsOne) {
    const uint64_t uN = static_cast<uint64_t>(nN32);
    const uint64_t uE = static_cast<uint64_t>(nE32);
    const int64_t nE64 = static_cast<int64_t>(nE32);
    const uint32_t os = wl + 1u;
    const uint64_t oBase = static_cast<uint64_t>(w) * os;
    const uint64_t rBase = static_cast<uint64_t>(w) * wl;
    __ubuf__ uint64_t *inPBits = UbPtr<uint64_t>(W5_INP_OFF);
    __ubuf__ int64_t *oRow = UbPtr<int64_t>(W5_OUT_TILE_OFF);

    int64_t v = seedV;
    int64_t prev = v;
    oRow[0] = v;
    for (uint32_t step = 0u; step < wl; ++step) {
        if (static_cast<uint64_t>(v) >= uN) {
            for (uint32_t j = step + 1u; j <= wl; ++j) oRow[j] = v;
            break;
        }
        int64_t st = rpGm[v];
        int64_t en = rpGm[v + 1];
        if (static_cast<uint64_t>(st) >= uE) {
            for (uint32_t j = step + 1u; j <= wl; ++j) oRow[j] = v;
            break;
        }
        if (en > nE64) en = nE64;
        int64_t deg = en - st;
        if (deg <= 0) {
            for (uint32_t j = step + 1u; j <= wl; ++j) oRow[j] = v;
            break;
        }
        int64_t nextV = v;
        if (deg == 1) {
            nextV = clGm[st];
        } else if (step == 0u) {
            int64_t pick0 = IsHalfType<DT_RAND>::value
                                ? FloorHalfBitsMulDeg(HalfToU16Bits(rdGm[rBase]), deg)
                                : FloorFloatBitsMulDeg(FloatToU32Bits(RandToFloat(rdGm[rBase])), deg);
            nextV = clGm[st + pick0];
        } else {
            int64_t ps = 0, pe = 0;
            bool hasP = false;
            if (!qIsOne && static_cast<uint64_t>(prev) < uN) {
                for (uint32_t bi = 0u; bi < 8u; ++bi) inPBits[bi] = 0ULL;
                ps = rpGm[prev];
                pe = rpGm[prev + 1];
                if (static_cast<uint64_t>(ps) < uE) {
                    if (pe > nE64) pe = nE64;
                    if (pe > ps) {
                        hasP = true;
                        for (int64_t k = ps; k < pe; ++k) {
                            int64_t pn = clGm[k];
                            if (static_cast<uint64_t>(pn) < 512ULL) {
                                uint32_t u = static_cast<uint32_t>(pn);
                                inPBits[u >> 6] |= (1ULL << (u & 63u));
                            }
                        }
                    }
                }
            }
            int64_t totW = 0;
            for (int64_t e = st; e < en; ++e) {
                int64_t cand = clGm[e];
                int64_t wt = qIsOne ? static_cast<int64_t>(w1) : static_cast<int64_t>(wQ);
                if (cand == prev) {
                    wt = static_cast<int64_t>(wP);
                } else if (hasP) {
                    if (static_cast<uint64_t>(cand) < 512ULL) {
                        uint32_t u = static_cast<uint32_t>(cand);
                        if ((inPBits[u >> 6] & (1ULL << (u & 63u))) != 0ULL) wt = static_cast<int64_t>(w1);
                    } else {
                        for (int64_t k = ps; k < pe; ++k) {
                            if (clGm[k] == cand) { wt = static_cast<int64_t>(w1); break; }
                        }
                    }
                }
                totW += wt;
            }
            int64_t target = IsHalfType<DT_RAND>::value
                                 ? FloorHalfBitsMulDeg(HalfToU16Bits(rdGm[rBase + step]), totW)
                                 : FloorFloatBitsMulDeg(FloatToU32Bits(RandToFloat(rdGm[rBase + step])), totW);
            int64_t acc = 0;
            nextV = clGm[en - 1];
            for (int64_t e = st; e < en; ++e) {
                int64_t cand = clGm[e];
                int64_t wt = qIsOne ? static_cast<int64_t>(w1) : static_cast<int64_t>(wQ);
                if (cand == prev) {
                    wt = static_cast<int64_t>(wP);
                } else if (hasP) {
                    if (static_cast<uint64_t>(cand) < 512ULL) {
                        uint32_t u = static_cast<uint32_t>(cand);
                        if ((inPBits[u >> 6] & (1ULL << (u & 63u))) != 0ULL) wt = static_cast<int64_t>(w1);
                    } else {
                        for (int64_t k = ps; k < pe; ++k) {
                            if (clGm[k] == cand) { wt = static_cast<int64_t>(w1); break; }
                        }
                    }
                }
                acc += wt;
                if (acc > target) { nextV = cand; break; }
            }
        }
        prev = v;
        v = nextV;
        oRow[step + 1u] = v;
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    RawUbToGm(outGm + oBase, W5_OUT_TILE_OFF, os);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

// Compact direct uint16_t scatter into W5_WLUTH_OFF (only <= 15 edges per fringe!)
__aicore__ inline void ScatterToHalfLutW5(uint32_t beg, uint32_t end, uint16_t valBits) {
    const __ubuf__ uint16_t * __restrict__ src16 = UbPtr<uint16_t>(W5_COLU16_OFF);
    __ubuf__ uint16_t * __restrict__ dst16 = UbPtr<uint16_t>(W5_WLUTH_OFF);
    uint32_t e = beg;
    #pragma clang loop unroll(disable)
    while (e < end && (e & 3u) != 0u) {
        dst16[src16[e]] = valBits;
        ++e;
    }
    const __ubuf__ uint64_t * __restrict__ p64 = reinterpret_cast<const __ubuf__ uint64_t *>(src16 + e);
    const uint32_t nQ = (end - e) >> 2u;
    #pragma clang loop unroll(disable)
    for (uint32_t q = 0u; q < nQ; ++q) {
        const uint64_t a = p64[q];
        dst16[static_cast<uint32_t>(a) & 0xFFFFu] = valBits;
        dst16[static_cast<uint32_t>(a >> 16u) & 0xFFFFu] = valBits;
        dst16[static_cast<uint32_t>(a >> 32u) & 0xFFFFu] = valBits;
        dst16[static_cast<uint32_t>(a >> 48u) & 0xFFFFu] = valBits;
    }
    e += (nQ << 2u);
    #pragma clang loop unroll(disable)
    for (; e < end; ++e) {
        dst16[src16[e]] = valBits;
    }
}

// ============================================================================
// Pure PIPE_V bm16 (16-edge pages) + bmL2 (8-page = 128-edge super-tiles) Builder!
//   ZERO scalar scatter loops! Shared non-templated helper in .text.unlikely!
// ============================================================================
__aicore__ __attribute__((noinline, section(".text.unlikely"))) void BuildBm16PipeVW5(
    uint32_t nN32, uint32_t nE32) {
    const uint32_t P16    = nE32 >> 4u;
    const uint32_t G      = (P16 + 15u) >> 4u;
    const uint32_t rep64  = G << 2u;
    const uint32_t rep128 = G << 1u;
    const uint32_t W      = (nN32 + 15u) >> 4u;
    const bool bigN       = (nN32 > 256u);
    const uint32_t nHalf  = bigN ? 2u : 1u;

    __ubuf__ uint64_t *pow2Q = UbPtr<uint64_t>(W5_POW2_OFF);
    pow2Q[0] = 0x0008000400020001ULL;
    pow2Q[1] = 0x0080004000200010ULL;
    pow2Q[2] = 0x0800040002000100ULL;
    pow2Q[3] = 0x8000400020001000ULL;
    SetFlag<HardEvent::S_V>(EVENT_ID1);

    RawMaskFull();
    int32_t c30 = 30;
    half hZero = HalfFromU16(0u);
    vector_dup(UbPtr<int32_t>(W5_BM_MASK30_OFF), c30, 1, 1, 1, 8, 0);
    vshr(UbPtr<uint32_t>(W5_BM_SCR32_OFF), UbPtr<uint32_t>(W5_COL2U32_OFF), 5u,
         static_cast<uint8_t>(rep64), 1, 1, 8, 8, false);
    PipeBarrier<PIPE_V>();

    vand(UbPtr<uint16_t>(W5_BM_TMP_OFF), UbPtr<uint16_t>(W5_COL2U32_OFF),
         UbPtr<uint16_t>(W5_BM_MASK30_OFF), static_cast<uint8_t>(rep64), 1, 1, 1, 8, 8, 0);
    vconv_s322f32(UbPtr<float>(W5_BM_SCR32_OFF), UbPtr<int32_t>(W5_BM_SCR32_OFF),
                  static_cast<uint8_t>(rep64), 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();

    vconv_f322f16(UbPtr<half>(W5_BM_WORDH_OFF), UbPtr<float>(W5_BM_SCR32_OFF),
                  static_cast<uint8_t>(rep64), 1, 1, 4, 8);
    WaitFlag<HardEvent::S_V>(EVENT_ID1);
    vgather(UbPtr<uint16_t>(W5_BM_BITU16_OFF), UbPtr<uint32_t>(W5_BM_TMP_OFF),
            W5_POW2_OFF, 8, static_cast<uint8_t>(rep128));
    set_cmpmask(UbPtr<half>(W5_ZERO_OFF));
    PipeBarrier<PIPE_V>();

    uint64_t vaSrc1[8], vaSrc2[8], vaDst1[8], vaDst2[8];
    for (uint32_t i = 0u; i < 8u; ++i) {
        vaSrc1[i] = W5_BM_TMP_OFF + i * 32u;
        vaSrc2[i] = W5_BM_TMP_OFF + (i + 8u) * 32u;
        vaDst1[i] = W5_BM_TR_OFF  + i * 32u;
        vaDst2[i] = W5_BM_TR_OFF  + (i + 8u) * 32u;
    }
    __ubuf__ uint16_t *tr16 = UbPtr<uint16_t>(W5_BM_TR_OFF);

    #pragma clang loop unroll(disable)
    for (uint32_t hi = 0u; hi < nHalf; ++hi) {
        const uint32_t wStart = hi << 4u;
        const uint32_t halfW = (W > wStart) ? ((W - wStart > 16u) ? 16u : (W - wStart)) : 0u;
        if (halfW == 0u) break;
        if (halfW < 16u) {
            RawMaskFull();
            const uint32_t clrStart = halfW * G * 32u;
            const uint32_t clrBytes = (16u - halfW) * G * 32u;
            const uint32_t clrReps  = (clrBytes + 255u) >> 8u;
            vector_dup(UbPtr<half>(W5_BM_RED_OFF + clrStart), hZero,
                       static_cast<uint8_t>(clrReps), 1, 1, 8, 0);
        }

        #pragma clang loop unroll(disable)
        for (uint32_t sub = 0u; sub < halfW; sub += 8u) {
            uint32_t bW = halfW - sub;
            if (bW > 8u) bW = 8u;
            const uint8_t totR = static_cast<uint8_t>(bW * G);

            RawMaskFull();
            #pragma clang loop unroll(disable)
            for (uint32_t k = 0u; k < bW; ++k) {
                half hW = static_cast<half>(static_cast<int32_t>(wStart + sub + k));
                vcmpvs_eq(UbPtr<uint8_t>(W5_BM_CMPM_OFF + (k << 8u)),
                          UbPtr<half>(W5_BM_WORDH_OFF), hW,
                          static_cast<uint8_t>(rep128), 1, 1, 8, 8);
            }
            PipeBarrier<PIPE_V>();

            #pragma clang loop unroll(disable)
            for (uint32_t k = 0u; k < bW; ++k) {
                vsel(UbPtr<half>(W5_BM_TMP_OFF + k * (G << 9u)),
                     UbPtr<half>(W5_BM_BITU16_OFF),
                     UbPtr<uint8_t>(W5_BM_CMPM_OFF + (k << 8u)),
                     static_cast<uint8_t>(rep128), 1, 1, 1, 8, 8, 8, 1);
            }
            set_va_reg_sb(VA2, vaSrc1);
            set_va_reg_sb(VA3, vaSrc2);
            set_va_reg_sb(VA0, vaDst1);
            set_va_reg_sb(VA1, vaDst2);
            PipeBarrier<PIPE_V>();

            scatter_vnchwconv_b16(VA0, VA2, totR, 16u, 16u);
            PipeBarrier<PIPE_V>();

            vor(tr16, tr16, tr16 + 128u, totR, 1, 1, 1, 16, 16, 16);
            PipeBarrier<PIPE_V>();
            set_vector_mask(0ULL, ~0ULL);
            vor(tr16, tr16, tr16 + 64u, totR, 1, 1, 1, 16, 16, 16);
            PipeBarrier<PIPE_V>();
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vor(tr16, tr16, tr16 + 32u, totR, 1, 1, 1, 16, 16, 16);
            PipeBarrier<PIPE_V>();
            set_vector_mask(0ULL, 0xFFFFULL);
            vor(UbPtr<uint16_t>(W5_BM_RED_OFF + sub * G * 32u),
                tr16, tr16 + 16u, totR, 1, 1, 1, 1, 16, 16);
            PipeBarrier<PIPE_V>();
        }

        uint64_t t2S0[8], t2S1[8], t2D0[8], t2D1[8];
        const uint32_t wStepB = G * 32u;
        const uint32_t pStepB = bigN ? 64u : 32u;
        const uint32_t hiOffB = hi * 32u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            t2S0[i] = W5_BM_RED_OFF + i * wStepB;
            t2S1[i] = W5_BM_RED_OFF + (i + 8u) * wStepB;
            t2D0[i] = W5_BM16_OFF + hiOffB + i * pStepB;
            t2D1[i] = W5_BM16_OFF + hiOffB + (i + 8u) * pStepB;
        }
        set_va_reg_sb(VA2, t2S0);
        set_va_reg_sb(VA3, t2S1);
        set_va_reg_sb(VA0, t2D0);
        set_va_reg_sb(VA1, t2D1);
        PipeBarrier<PIPE_V>();
        scatter_vnchwconv_b16(VA0, VA2, static_cast<uint8_t>(G), bigN ? 32u : 16u, 1u);
        PipeBarrier<PIPE_V>();
    }

    const uint32_t P128 = P16 >> 3u;
    if (P128 > 0u) {
        __ubuf__ uint16_t *bm16 = UbPtr<uint16_t>(W5_BM16_OFF);
        __ubuf__ uint16_t *bmL2 = UbPtr<uint16_t>(W5_BML2_OFF);
        __ubuf__ uint16_t *tmp  = UbPtr<uint16_t>(W5_BM_TMP_OFF);
        if (!bigN) {
            set_vector_mask(0ULL, ~0ULL);
            vor(tmp, bm16, bm16 + 64u, static_cast<uint8_t>(P128), 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vor(tmp, tmp, tmp + 32u, static_cast<uint8_t>(P128), 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            set_vector_mask(0ULL, 0xFFFFULL);
            vor(bmL2, tmp, tmp + 16u, static_cast<uint8_t>(P128), 1, 1, 1, 1, 8, 8);
        } else {
            RawMaskFull();
            vor(tmp, bm16, bm16 + 128u, static_cast<uint8_t>(P128), 1, 1, 1, 16, 16, 16);
            PipeBarrier<PIPE_V>();
            set_vector_mask(0ULL, ~0ULL);
            vor(tmp, tmp, tmp + 64u, static_cast<uint8_t>(P128), 1, 1, 1, 16, 16, 16);
            PipeBarrier<PIPE_V>();
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vor(bmL2, tmp, tmp + 32u, static_cast<uint8_t>(P128), 1, 1, 1, 2, 16, 16);
        }
        PipeBarrier<PIPE_V>();
    }

    RawMaskFull();
    set_cmpmask(UbPtr<half>(W5_CWQH_OFF));
    PipeBarrier<PIPE_V>();
}

// Inline ZERO-SPILL compact TreeOr of contiguous pages src[a..b-1] -> dst16!
__aicore__ inline void TreeOrContigW5(
    __ubuf__ uint16_t *dst16, __ubuf__ uint16_t *srcBase, uint32_t a, uint32_t b, bool bigN) {
    const uint32_t n = b - a;
    const uint32_t sh = bigN ? 5u : 4u;
    const uint64_t oneMask = bigN ? 0xFFFFFFFFULL : 0xFFFFULL;
    int16_t z16 = 0;

    if (n == 1u) {
        set_vector_mask(0ULL, oneMask);
        vadds(reinterpret_cast<__ubuf__ int16_t *>(dst16),
              reinterpret_cast<__ubuf__ int16_t *>(srcBase + (a << sh)), z16, 1, 1, 1, 8, 8);
        RawMaskFull();
        return;
    }
    if (n == 2u) {
        set_vector_mask(0ULL, oneMask);
        vor(dst16, srcBase + (a << sh), srcBase + ((a + 1u) << sh), 1, 1, 1, 1, 8, 8, 8);
        RawMaskFull();
        return;
    }

    __ubuf__ uint16_t *acc = UbPtr<uint16_t>(W5_TREE_ACC_OFF);
    if (n == 3u) {
        set_vector_mask(0ULL, oneMask);
        vor(acc, srcBase + (a << sh), srcBase + ((a + 1u) << sh), 1, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vor(dst16, acc, srcBase + ((a + 2u) << sh), 1, 1, 1, 1, 8, 8, 8);
        RawMaskFull();
        return;
    }

    const uint32_t perVec = bigN ? 4u : 8u;
    if (n < perVec) {
        set_vector_mask(0ULL, ~0ULL);
        vadds(reinterpret_cast<__ubuf__ int16_t *>(acc),
              reinterpret_cast<__ubuf__ int16_t *>(srcBase + (a << 4u)), z16, 1, 1, 1, 8, 8);
        if (n > 4u) {
            PipeBarrier<PIPE_V>();
            set_vector_mask(0ULL, (1ULL << ((n - 4u) << 4u)) - 1ULL);
            vor(acc, acc, srcBase + ((a + 4u) << 4u), 1, 1, 1, 1, 8, 8, 8);
        }
        PipeBarrier<PIPE_V>();
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vor(acc, acc, acc + 32u, 1, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        set_vector_mask(0ULL, 0xFFFFULL);
        vor(dst16, acc, acc + 16u, 1, 1, 1, 1, 8, 8, 8);
        RawMaskFull();
        return;
    }

    RawMaskFull();
    uint32_t k = a;
    if (n >= (perVec << 1u)) {
        vor(acc, srcBase + (k << sh), srcBase + ((k + perVec) << sh), 1, 1, 1, 1, 8, 8, 8);
        k += (perVec << 1u);
    } else {
        vadds(reinterpret_cast<__ubuf__ int16_t *>(acc),
              reinterpret_cast<__ubuf__ int16_t *>(srcBase + (k << sh)), z16, 1, 1, 1, 8, 8);
        k += perVec;
    }
    #pragma clang loop unroll(disable)
    while (k + perVec <= b) {
        PipeBarrier<PIPE_V>();
        vor(acc, acc, srcBase + (k << sh), 1, 1, 1, 1, 8, 8, 8);
        k += perVec;
    }
    const uint32_t rem = b - k;
    if (rem > 0u) {
        PipeBarrier<PIPE_V>();
        const uint32_t remU16 = rem << sh;
        const uint64_t m0 = (remU16 >= 64u) ? ~0ULL : ((1ULL << remU16) - 1ULL);
        const uint64_t m1 = (remU16 > 64u) ? ((remU16 >= 128u) ? ~0ULL : ((1ULL << (remU16 - 64u)) - 1ULL)) : 0ULL;
        set_vector_mask(m1, m0);
        vor(acc, acc, srcBase + (k << sh), 1, 1, 1, 1, 8, 8, 8);
    }
    PipeBarrier<PIPE_V>();
    set_vector_mask(0ULL, ~0ULL);
    vor(acc, acc, acc + 64u, 1, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
    if (!bigN) {
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vor(acc, acc, acc + 32u, 1, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        set_vector_mask(0ULL, 0xFFFFULL);
        vor(dst16, acc, acc + 16u, 1, 1, 1, 1, 8, 8, 8);
    } else {
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vor(dst16, acc, acc + 32u, 1, 1, 1, 1, 8, 8, 8);
    }
    RawMaskFull();
}

// Single-entry hierarchical TreeOr over bm16[t0..t1-1] using bmL2 (ZERO per-hop call spill!)
__aicore__ inline void TreeOrBm16W5(__ubuf__ uint16_t *dst16, uint32_t t0, uint32_t t1, bool bigN) {
    const uint32_t s0 = (t0 + 7u) >> 3u;
    const uint32_t s1 = t1 >> 3u;
    __ubuf__ uint16_t *bm16 = UbPtr<uint16_t>(W5_BM16_OFF);
    if (s0 < s1) {
        __ubuf__ uint16_t *bmL2 = UbPtr<uint16_t>(W5_BML2_OFF);
        __ubuf__ uint16_t *tmp  = UbPtr<uint16_t>(W5_TREE_TMP_OFF);
        const uint64_t oneMask = bigN ? 0xFFFFFFFFULL : 0xFFFFULL;
        TreeOrContigW5(dst16, bmL2, s0, s1, bigN);
        const uint32_t lEnd = s0 << 3u;
        if (t0 < lEnd) {
            PipeBarrier<PIPE_V>();
            TreeOrContigW5(tmp, bm16, t0, lEnd, bigN);
            PipeBarrier<PIPE_V>();
            set_vector_mask(0ULL, oneMask);
            vor(dst16, dst16, tmp, 1, 1, 1, 1, 8, 8, 8);
            RawMaskFull();
        }
        const uint32_t rBeg = s1 << 3u;
        if (rBeg < t1) {
            PipeBarrier<PIPE_V>();
            TreeOrContigW5(tmp, bm16, rBeg, t1, bigN);
            PipeBarrier<PIPE_V>();
            set_vector_mask(0ULL, oneMask);
            vor(dst16, dst16, tmp, 1, 1, 1, 1, 8, 8, 8);
            RawMaskFull();
        }
    } else {
        TreeOrContigW5(dst16, bm16, t0, t1, bigN);
    }
}

// Ultra-compact SWAR 4xint16 UB scanner
__aicore__ inline uint32_t ScanSwarU64W5(const __ubuf__ uint64_t *ptr, uint32_t nQ, uint32_t &rem) {
    #pragma clang loop unroll(disable)
    for (uint32_t qi = 0u; qi < nQ; ++qi) {
        const uint64_t q = ptr[qi];
        const uint64_t s = q + (q >> 32u);
        const uint32_t qSum = static_cast<uint32_t>(s & 0xFFFFu) + static_cast<uint32_t>((s >> 16u) & 0xFFFFu);
        if (rem < qSum) {
            uint64_t t = q;
            #pragma clang loop unroll(disable)
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t v = static_cast<uint32_t>(t & 0xFFFFu);
                if (rem < v) return (qi << 2u) + k;
                rem -= v;
                t >>= 16u;
            }
            return (qi << 2u) + 3u;
        }
        rem -= qSum;
    }
    return (nQ << 2u) - 1u;
}

// Full-containment fastpath when [cs, ce) subset [ps, pe): 0 B stack!
template <typename DT_RAND>
__aicore__ __attribute__((noinline, section(".text.unlikely"))) int64_t SampleContainedW5(
    uint32_t cs, uint32_t ce, uint32_t prevU,
    uint32_t wP, uint32_t w1, uint32_t w1Shift,
    const __ubuf__ uint16_t *rd16, const __ubuf__ uint32_t *rd32, uint32_t rOff) {
    const uint32_t deg = ce - cs;
    const __ubuf__ uint16_t *colU16 = UbPtr<uint16_t>(W5_COLU16_OFF);
    if (wP == w1) {
        return static_cast<int64_t>(colU16[cs + SampleFastW5<DT_RAND>(rd16, rd32, rOff, deg)]);
    }
    const uint32_t base = cs & ~7u;
    const uint32_t lead = cs & 7u;
    const uint32_t span = lead + deg;
    const uint32_t nB64 = (span + 63u) >> 6u;
    const int32_t prev2 = static_cast<int32_t>(prevU << 1u);

    RawMaskFull();
    vcmpvs_eq(UbPtr<uint8_t>(W5_OVMASK_OFF), UbPtr<int32_t>(W5_COL2U32_OFF) + base,
              prev2, static_cast<uint8_t>(nB64), 1, 1, 8, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);

    const __ubuf__ uint64_t *m64 = UbPtr<uint64_t>(W5_OVMASK_OFF);
    const uint32_t lastU64 = nB64 - 1u;
    uint32_t cntRet = 0u;
    #pragma clang loop unroll(disable)
    for (uint32_t wi = 0u; wi < nB64; ++wi) {
        uint64_t bits = m64[wi];
        if (wi == 0u && lead > 0u) bits &= (~0ULL << lead);
        if (wi == lastU64) {
            const uint32_t hi = span - (wi << 6u);
            if (hi < 64u) bits &= ((1ULL << hi) - 1ULL);
        }
        if (bits != 0ULL) cntRet += PopcountU64(bits);
    }
    const int32_t dWP = static_cast<int32_t>(wP) - static_cast<int32_t>(w1);
    const uint32_t totW = static_cast<uint32_t>(static_cast<int32_t>(deg * w1) + static_cast<int32_t>(cntRet) * dWP);
    uint32_t rem = SampleFastW5<DT_RAND>(rd16, rd32, rOff, totW);
    if (cntRet == 0u) {
        uint32_t idx = cs + (rem >> w1Shift);
        if (idx >= ce) idx = ce - 1u;
        return static_cast<int64_t>(colU16[idx]);
    }
    uint32_t curPos = cs;
    #pragma clang loop unroll(disable)
    for (uint32_t wi = 0u; wi < nB64; ++wi) {
        uint64_t b64 = m64[wi];
        if (wi == 0u && lead > 0u) b64 &= (~0ULL << lead);
        if (wi == lastU64) {
            const uint32_t hi = span - (wi << 6u);
            if (hi < 64u) b64 &= ((1ULL << hi) - 1ULL);
        }
        while (b64 != 0ULL) {
            const uint64_t lsb = b64 & (~b64 + 1ULL);
            b64 ^= lsb;
            const uint32_t hitPos = base + (wi << 6u) + (63u - ClzU64(lsb));
            const uint32_t gapW = (hitPos - curPos) << w1Shift;
            if (rem < gapW) return static_cast<int64_t>(colU16[curPos + (rem >> w1Shift)]);
            rem -= gapW;
            if (rem < wP) return static_cast<int64_t>(prevU);
            rem -= wP;
            curPos = hitPos + 1u;
        }
    }
    uint32_t idx = curPos + (rem >> w1Shift);
    if (idx >= ce) idx = ce - 1u;
    return static_cast<int64_t>(colU16[idx]);
}

// Cold outlined fallback when maxW > 8 (16..64)
template <typename DT_RAND>
__aicore__ __attribute__((noinline, cold, section(".text.unlikely"))) uint32_t ScanMaxWGt8ColdW5(
    uint32_t base, uint32_t nB, uint32_t totChunks,
    const __ubuf__ uint16_t *rd16, const __ubuf__ uint32_t *rd32, uint32_t rOff, uint32_t &outRem) {
    const uint32_t repChk64 = (nB + 7u) >> 3u;
    const uint32_t alChunks = repChk64 << 6u;
    half hZero = HalfFromU16(0u);
    __ubuf__ half  *chkH    = UbPtr<half>(W5_CHKH_OFF);
    __ubuf__ float *chkF    = UbPtr<float>(W5_CHKF_OFF);
    __ubuf__ float *blk128F = UbPtr<float>(W5_BLK128F_OFF);
    PipeBarrier<PIPE_V>();
    if (totChunks < alChunks) {
        const uint32_t tv = totChunks - (alChunks - 64u);
        set_vector_mask(0ULL, ~((1ULL << tv) - 1ULL));
        vector_dup(chkH + (alChunks - 64u), hZero, 1, 1, 1, 8, 0);
        RawMaskFull();
        PipeBarrier<PIPE_V>();
    }
    vconv_f162f32(chkF, chkH, static_cast<uint8_t>(repChk64), 1, 1, 8, 4);
    PipeBarrier<PIPE_V>();
    vcgadd(blk128F, chkF, static_cast<int32_t>(repChk64), 1, 1, 8);
    PipeBarrier<PIPE_V>();
    vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t *>(chkF), chkF,
                   static_cast<uint8_t>(repChk64), 1, 1, 8, 8);
    vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t *>(blk128F), blk128F, 1, 1, 1, 8, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);

    const __ubuf__ uint32_t *b32 = UbPtr<uint32_t>(W5_BLK128F_OFF);
    uint32_t totW = 0u;
    for (uint32_t b = 0u; b < nB; ++b) totW += b32[b];
    uint32_t rem = SampleFastW5<DT_RAND>(rd16, rd32, rOff, totW);
    uint32_t winB = nB - 1u;
    for (uint32_t b = 0u; b < nB; ++b) {
        const uint32_t bw = b32[b];
        if (rem < bw) { winB = b; break; }
        rem -= bw;
    }
    const __ubuf__ uint32_t *g32 = UbPtr<uint32_t>(W5_CHKF_OFF) + (winB << 3u);
    uint32_t winG = 7u;
    for (uint32_t g = 0u; g < 8u; ++g) {
        const uint32_t gw = g32[g];
        if (rem < gw) { winG = g; break; }
        rem -= gw;
    }
    outRem = rem;
    return base + (winB << 7u) + (winG << 4u);
}

template <typename DT_RAND>
__aicore__ __attribute__((noinline, section(".text.unlikely"))) void RunMedBiasedZeroWs(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out,
    const __gm__ RandomWalkTilingData *td) {
    const uint32_t B = td->batchSize;
    if (B == 0u) return;
    const uint32_t coreIdx  = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t numCores = static_cast<uint32_t>(GetBlockNum());
    uint32_t cStart = 0u, cCount = 0u;
    ComputeCoreRange1Walker(B, coreIdx, numCores, cStart, cCount);
    if (cCount == 0u) return;

    const uint32_t nN32 = static_cast<uint32_t>(td->numNodes);
    const uint32_t nE32 = static_cast<uint32_t>(td->numEdges);
    const uint32_t wl   = td->walkLength;
    const uint32_t os   = wl + 1u;
    const uint64_t uN   = static_cast<uint64_t>(nN32);
    const uint32_t wP   = td->intWP;
    const uint32_t w1   = td->intW1;
    const uint32_t wQ   = td->intWQ;
    const uint32_t maxW = (wP >= w1 && wP >= wQ) ? wP : ((w1 >= wQ) ? w1 : wQ);
    const uint32_t w1Shift = 63u - ClzU64(static_cast<uint64_t>(w1));
    const bool qIsOne   = ((td->flags & RW_FLAG_Q_IS_ONE) != 0u);
    const bool bigN     = (nN32 > 256u);
    const uint8_t wLutRepsH = static_cast<uint8_t>((nN32 + 127u) >> 7u);
    const uint32_t numPages16 = nE32 >> 4u;
    const bool canUseBm = (!qIsOne && numPages16 >= 2u);

    const __gm__ int64_t *rpGm = reinterpret_cast<const __gm__ int64_t *>(rowptr);
    const __gm__ int64_t *clGm = reinterpret_cast<const __gm__ int64_t *>(col);
    const __gm__ int64_t *spGm = reinterpret_cast<const __gm__ int64_t *>(seed);
    const __gm__ DT_RAND *rdGm = reinterpret_cast<const __gm__ DT_RAND *>(rand);
    __gm__ int64_t *outGm      = reinterpret_cast<__gm__ int64_t *>(out);

    const uint32_t firstTileW = (cCount > 64u) ? 64u : cCount;
    const uint32_t rpCnt = nN32 + 1u;

    // 1. Single parallel 4-tensor MTE2 burst!
    RawGmToUb(W5_INIT_RP64_OFF, rpGm, rpCnt);
    RawGmToUb(W5_INIT_COL64_OFF, clGm, nE32);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    RawGmToUb(W5_SEED_OFF, spGm + cStart, firstTileW);
    RawGmToUb(W5_RAND_TILE_OFF, rdGm + static_cast<uint64_t>(cStart) * wl, firstTileW * wl);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID2);

    float fN    = static_cast<float>(static_cast<int32_t>(nN32));
    float fE    = static_cast<float>(static_cast<int32_t>(nE32));
    float fZero = 0.0f;
    float fNeg1 = -1.0f;
    half hZero  = HalfFromU16(0u);
    half hWP    = static_cast<half>(static_cast<float>(static_cast<int32_t>(wP)));
    half hW1    = static_cast<half>(static_cast<float>(static_cast<int32_t>(w1)));
    half hWQ    = static_cast<half>(static_cast<float>(static_cast<int32_t>(wQ)));
    const uint16_t wPHBits = HalfToU16Bits(hWP);
    const uint16_t w1HBits = HalfToU16Bits(hW1);
    const uint16_t wQHBits = HalfToU16Bits(hWQ);
    int32_t c0  = 0;
    uint32_t z32 = 0u;

    // 2. Single-pass PIPE_V: col narrow + OOB + col2U32 + colU16 + rpI16 + consts!
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    {
        const uint32_t pad64  = AlignUp64(nE32);
        const uint32_t pad256 = AlignUp256(nE32);
        const uint8_t rep64   = static_cast<uint8_t>(pad64 >> 6u);
        const uint8_t repRp   = static_cast<uint8_t>((rpCnt + 63u) >> 6u);

        RawMaskFull();
        if (nE32 < pad64) {
            vector_dup(UbPtr<int32_t>(W5_INIT_LO_OFF) + (pad64 - 64u), c0, 1, 1, 1, 8, 0);
            vector_dup(UbPtr<int32_t>(W5_INIT_HI_OFF) + (pad64 - 64u), c0, 1, 1, 1, 8, 0);
        }
        vector_dup(UbPtr<float>(W5_INIT_TMP_OFF + 768u), fNeg1, 1, 1, 1, 8, 0);
        vector_dup(UbPtr<half>(W5_CW1H_OFF), hW1, 1, 1, 1, 8, 0);
        vector_dup(UbPtr<half>(W5_CWQH_OFF), hWQ, 1, 1, 1, 8, 0);
        vector_dup(UbPtr<half>(W5_ZERO_OFF), hZero, 1, 1, 1, 8, 0);
        PipeBarrier<PIPE_V>();

        GatherMaskPat1NoWaitU32(UbPtr<uint32_t>(W5_INIT_LO_OFF), UbPtr<uint32_t>(W5_INIT_COL64_OFF), nE32 * 2u);
        GatherMaskPat2NoWaitU32(UbPtr<uint32_t>(W5_INIT_HI_OFF), UbPtr<uint32_t>(W5_INIT_COL64_OFF), nE32 * 2u);
        SetMaskCount();
        set_vector_mask(0ULL, static_cast<uint64_t>(rpCnt));
        vconv_s642f32r(UbPtr<float>(W5_INIT_RPF_OFF), UbPtr<int64_t>(W5_INIT_RP64_OFF), 1, 1, 1, 4, 8);
        RawMaskFull();
        PipeBarrier<PIPE_V>();

        vconv_s322f32(UbPtr<float>(W5_INIT_COLF_OFF), UbPtr<int32_t>(W5_INIT_LO_OFF), rep64, 1, 1, 8, 8);
        vconv_s322f32(UbPtr<float>(W5_INIT_HI_OFF),   UbPtr<int32_t>(W5_INIT_HI_OFF), rep64, 1, 1, 8, 8);
        vshl(UbPtr<uint32_t>(W5_COL2U32_OFF), UbPtr<uint32_t>(W5_INIT_LO_OFF), 1u, rep64, 1, 1, 8, 8);
        vmins(UbPtr<float>(W5_INIT_RP64_OFF), UbPtr<float>(W5_INIT_RPF_OFF), fE, repRp, 1, 1, 8, 8);
        vcmpvs_ge(UbPtr<uint8_t>(W5_INIT_TMP_OFF + 1024u), UbPtr<float>(W5_INIT_RPF_OFF), fZero, repRp, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        GatherMaskPat1NoWaitU16(UbPtr<uint16_t>(W5_COLU16_OFF), UbPtr<uint16_t>(W5_INIT_LO_OFF), pad64 * 2u);
        RawMaskFull();
        vabs(UbPtr<float>(W5_INIT_HI_OFF), UbPtr<float>(W5_INIT_HI_OFF), rep64, 1, 1, 8, 8);
        const uint32_t padTailEnd = (pad256 > pad64 + 128u) ? pad256 : (pad64 + 128u);
        const uint8_t  padTailReps = static_cast<uint8_t>((padTailEnd - pad64 + 63u) >> 6u);
        vector_dup(UbPtr<uint32_t>(W5_COL2U32_OFF) + pad64, z32, padTailReps, 1, 1, 8, 0);
        RawVselScalarF32(UbPtr<float>(W5_INIT_RP64_OFF), UbPtr<float>(W5_INIT_RP64_OFF),
                         UbPtr<uint8_t>(W5_INIT_TMP_OFF + 1024u), UbPtr<float>(W5_INIT_TMP_OFF + 768u),
                         static_cast<uint32_t>(repRp) << 6u);
        PipeBarrier<PIPE_V>();

        __ubuf__ float *tmpMax = UbPtr<float>(W5_INIT_TMP_OFF);
        __ubuf__ float *tmpMin = UbPtr<float>(W5_INIT_TMP_OFF + 256u);
        __ubuf__ float *tmpHi  = UbPtr<float>(W5_INIT_TMP_OFF + 512u);
        vcmax(tmpMax, UbPtr<float>(W5_INIT_COLF_OFF), rep64, 1, 1, 8, Order_t::ONLY_VALUE);
        vcmin(tmpMin, UbPtr<float>(W5_INIT_COLF_OFF), rep64, 1, 1, 8, Order_t::ONLY_VALUE);
        vcmax(tmpHi,  UbPtr<float>(W5_INIT_HI_OFF),   rep64, 1, 1, 8, Order_t::ONLY_VALUE);
        vconv_f322s32r(UbPtr<int32_t>(W5_INIT_RP64_OFF), UbPtr<float>(W5_INIT_RP64_OFF), repRp, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        if (rep64 > 1u) {
            set_vector_mask(0ULL, (1ULL << rep64) - 1ULL);
            vcmax(tmpMax, tmpMax, 1, 1, 1, 8, Order_t::ONLY_VALUE);
            vcmin(tmpMin, tmpMin, 1, 1, 1, 8, Order_t::ONLY_VALUE);
            vcmax(tmpHi,  tmpHi,  1, 1, 1, 8, Order_t::ONLY_VALUE);
        }
        GatherMaskPat1NoWaitU16(UbPtr<uint16_t>(W5_RPI16_OFF), UbPtr<uint16_t>(W5_INIT_RP64_OFF),
                                static_cast<uint32_t>(repRp) * 64u * 2u);
        RawMaskFull();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
    }

    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);

    // 3. ONLY 3 scalar UB reads for 100% exact OOB check!
    {
        const float vMax = UbPtr<float>(W5_INIT_TMP_OFF)[0];
        const float vMin = UbPtr<float>(W5_INIT_TMP_OFF + 256u)[0];
        const float vHi  = UbPtr<float>(W5_INIT_TMP_OFF + 512u)[0];
        if (__builtin_expect(vMax >= fN || vMin < 0.0f || vHi != 0.0f, 0)) {
            for (uint32_t i = 0u; i < cCount; ++i) {
                const uint32_t w = cStart + i;
                WalkOneWalkerOobColdW4<DT_RAND>(rpGm, clGm, rdGm, outGm, w, spGm[w],
                                                nN32, nE32, wl, wP, w1, wQ, qIsOne);
            }
            return;
        }
    }

    const __ubuf__ int16_t  *rpI16  = UbPtr<int16_t>(W5_RPI16_OFF);
    const __ubuf__ uint16_t *colU16 = UbPtr<uint16_t>(W5_COLU16_OFF);
    const __ubuf__ int64_t  *spUb   = UbPtr<int64_t>(W5_SEED_OFF);
    const __ubuf__ uint16_t *rd16   = UbPtr<uint16_t>(W5_RAND_TILE_OFF);
    const __ubuf__ uint32_t *rd32   = UbPtr<uint32_t>(W5_RAND_TILE_OFF);
    __ubuf__ int64_t        *outUb  = UbPtr<int64_t>(W5_OUT_TILE_OFF);

    int32_t cachedPrev = -1;
    bool bmBuilt       = false;
    bool pendingMte3   = false;

    for (uint32_t tOff = 0u; tOff < cCount; tOff += 64u) {
        uint32_t tCnt = cCount - tOff;
        if (tCnt > 64u) tCnt = 64u;

        if (tOff > 0u) {
            SetFlag<HardEvent::S_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID2);
            RawGmToUb(W5_SEED_OFF, spGm + cStart + tOff, tCnt);
            RawGmToUb(W5_RAND_TILE_OFF, rdGm + static_cast<uint64_t>(cStart + tOff) * wl, tCnt * wl);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
            if (pendingMte3) {
                WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
                pendingMte3 = false;
            }
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
        }

        for (uint32_t ti = 0u; ti < tCnt; ++ti) {
            int64_t v = spUb[ti];
            const uint32_t rBase = ti * wl;
            __ubuf__ int64_t *oRow = outUb + ti * os;
            oRow[0] = v;

            if (__builtin_expect(static_cast<uint64_t>(v) >= uN, 0)) {
                for (uint32_t k = 1u; k <= wl; ++k) oRow[k] = v;
                continue;
            }
            const uint32_t v0u = static_cast<uint32_t>(v);
            const int32_t s0   = static_cast<int32_t>(rpI16[v0u]);
            const int32_t e0   = static_cast<int32_t>(rpI16[v0u + 1u]);
            if (s0 < 0 || e0 <= s0) {
                for (uint32_t k = 1u; k <= wl; ++k) oRow[k] = v;
                continue;
            }
            const uint32_t d0   = static_cast<uint32_t>(e0 - s0);
            const uint32_t off0 = (d0 == 1u) ? 0u : SampleFastW5<DT_RAND>(rd16, rd32, rBase, d0);
            uint32_t prevU = v0u;
            uint32_t ps    = static_cast<uint32_t>(s0);
            uint32_t pe    = static_cast<uint32_t>(e0);
            v = static_cast<int64_t>(colU16[ps + off0]);
            oRow[1] = v;

            for (uint32_t step = 1u; step < wl; ++step) {
                const uint32_t vu  = static_cast<uint32_t>(v);
                const int32_t csI  = static_cast<int32_t>(rpI16[vu]);
                const int32_t ceI  = static_cast<int32_t>(rpI16[vu + 1u]);
                if (csI < 0 || ceI <= csI) {
                    for (uint32_t k = step + 1u; k <= wl; ++k) oRow[k] = v;
                    break;
                }
                const uint32_t cs  = static_cast<uint32_t>(csI);
                const uint32_t ce  = static_cast<uint32_t>(ceI);
                const uint32_t deg = ce - cs;
                int64_t nextV;

                if (deg == 1u) {
                    nextV = static_cast<int64_t>(colU16[cs]);
                } else {
                    const uint32_t rOff = rBase + step;

                    if (!qIsOne && cs >= ps && ce <= pe) {
                        nextV = SampleContainedW5<DT_RAND>(
                            cs, ce, prevU, wP, w1, w1Shift, rd16, rd32, rOff);
                    } else {
                        bool wLutUpdated = false;
                        if (static_cast<int32_t>(prevU) != cachedPrev) {
                            wLutUpdated = true;
                            if (qIsOne || pe <= ps) {
                                RawMaskFull();
                                half hInit = qIsOne ? hW1 : hWQ;
                                vector_dup(UbPtr<half>(W5_WLUTH_OFF), hInit, wLutRepsH, 1, 1, 8, 0);
                                PipeBarrier<PIPE_V>();
                                set_vector_mask(0ULL, 1ULL << (prevU & 15u));
                                vector_dup(UbPtr<half>(W5_WLUTH_OFF) + (prevU & ~15u), hWP, 1, 1, 1, 8, 0);
                                RawMaskFull();
                                PipeBarrier<PIPE_V>();
                            } else {
                                const uint32_t t0 = (ps + 15u) >> 4u;
                                const uint32_t t1 = pe >> 4u;
                                if (canUseBm && !bmBuilt && t0 < t1 &&
                                    ((pe - ps) >= 48u || cCount >= 2u || (wl - step) >= 3u)) {
                                    BuildBm16PipeVW5(nN32, nE32);
                                    bmBuilt = true;
                                }
                                if (bmBuilt && t0 < t1) {
                                    TreeOrBm16W5(UbPtr<uint16_t>(W5_INP_OFF), t0, t1, bigN);
                                    PipeBarrier<PIPE_V>();
                                    RawMaskFull();
                                    vsel(UbPtr<half>(W5_WLUTH_OFF), UbPtr<half>(W5_CW1H_OFF),
                                         UbPtr<uint8_t>(W5_INP_OFF), wLutRepsH, 1, 1, 1, 8, 0, 8, 1);
                                    const uint32_t lEnd   = t0 << 4u;
                                    const uint32_t rStart = t1 << 4u;
                                    if (ps < lEnd || rStart < pe) {
                                        SetFlag<HardEvent::V_S>(EVENT_ID0);
                                        WaitFlag<HardEvent::V_S>(EVENT_ID0);
                                        if (ps < lEnd)   ScatterToHalfLutW5(ps, lEnd, w1HBits);
                                        if (rStart < pe) ScatterToHalfLutW5(rStart, pe, w1HBits);
                                        UbPtr<uint16_t>(W5_WLUTH_OFF)[prevU] = wPHBits;
                                        SetFlag<HardEvent::S_V>(EVENT_ID0);
                                        WaitFlag<HardEvent::S_V>(EVENT_ID0);
                                    } else {
                                        PipeBarrier<PIPE_V>();
                                        set_vector_mask(0ULL, 1ULL << (prevU & 15u));
                                        vector_dup(UbPtr<half>(W5_WLUTH_OFF) + (prevU & ~15u), hWP, 1, 1, 1, 8, 0);
                                        RawMaskFull();
                                        PipeBarrier<PIPE_V>();
                                    }
                                } else {
                                    RawMaskFull();
                                    vector_dup(UbPtr<half>(W5_WLUTH_OFF), hWQ, wLutRepsH, 1, 1, 8, 0);
                                    SetFlag<HardEvent::V_S>(EVENT_ID0);
                                    WaitFlag<HardEvent::V_S>(EVENT_ID0);
                                    ScatterToHalfLutW5(ps, pe, w1HBits);
                                    UbPtr<uint16_t>(W5_WLUTH_OFF)[prevU] = wPHBits;
                                    SetFlag<HardEvent::S_V>(EVENT_ID0);
                                    WaitFlag<HardEvent::S_V>(EVENT_ID0);
                                }
                            }
                            cachedPrev = static_cast<int32_t>(prevU);
                        }

                        if (deg <= 16u) {
                            if (wLutUpdated) {
                                SetFlag<HardEvent::V_S>(EVENT_ID0);
                                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                            }
                            const __ubuf__ uint16_t *wLut16 = UbPtr<uint16_t>(W5_WLUTH_OFF);
                            uint32_t totW = 0u;
                            #pragma clang loop unroll(disable)
                            for (uint32_t e = cs; e < ce; ++e) {
                                const uint16_t hb = wLut16[colU16[e]];
                                totW += (hb == w1HBits) ? w1 : ((hb == wQHBits) ? wQ : wP);
                            }
                            uint32_t rem = SampleFastW5<DT_RAND>(rd16, rd32, rOff, totW);
                            nextV = static_cast<int64_t>(colU16[ce - 1u]);
                            #pragma clang loop unroll(disable)
                            for (uint32_t e = cs; e < ce; ++e) {
                                const uint32_t u = colU16[e];
                                const uint16_t hb = wLut16[u];
                                const uint32_t ew = (hb == w1HBits) ? w1 : ((hb == wQHBits) ? wQ : wP);
                                if (rem < ew) { nextV = static_cast<int64_t>(u); break; }
                                rem -= ew;
                            }
                        } else {
                            const uint32_t base      = cs & ~7u;
                            const uint32_t lead      = cs & 7u;
                            const uint32_t span      = lead + deg;
                            const uint32_t nB        = (span + 127u) >> 7u;
                            const uint32_t al        = nB << 7u;
                            const uint32_t totChunks = nB << 3u;

                            __ubuf__ half *wH   = UbPtr<half>(W5_WH_OFF);
                            __ubuf__ half *chkH = UbPtr<half>(W5_CHKH_OFF);

                            RawMaskFull();
                            vgather(reinterpret_cast<__ubuf__ uint16_t *>(wH),
                                    UbPtr<uint32_t>(W5_COL2U32_OFF) + base,
                                    W5_WLUTH_OFF, 8, static_cast<uint8_t>(nB));
                            PipeBarrier<PIPE_V>();

                            if (lead > 0u) {
                                set_vector_mask(0ULL, (1ULL << lead) - 1ULL);
                                vector_dup(wH, hZero, 1, 1, 1, 8, 0);
                            }
                            if (span < al) {
                                const uint32_t tb = nB - 1u;
                                const uint32_t tv = span - (tb << 7u);
                                const uint64_t m0 = (tv >= 64u) ? 0ULL : ~((1ULL << tv) - 1ULL);
                                const uint64_t m1 = (tv >= 64u) ? ~((1ULL << (tv - 64u)) - 1ULL) : ~0ULL;
                                if (tb == 0u && lead > 0u) PipeBarrier<PIPE_V>();
                                set_vector_mask(m1, m0);
                                vector_dup(wH + (tb << 7u), hZero, 1, 1, 1, 8, 0);
                            }
                            RawMaskFull();
                            PipeBarrier<PIPE_V>();

                            vcgadd(chkH, wH, static_cast<int32_t>(nB), 1, 1, 8);
                            uint32_t gStart = base;
                            uint32_t rem = 0u;

                            if (__builtin_expect(maxW <= 8u, 1)) {
                                const uint32_t repB256  = (nB + 15u) >> 4u;
                                const uint32_t alChunks = repB256 << 7u;
                                __ubuf__ int16_t *chkI  = UbPtr<int16_t>(W5_CHKI16_OFF);
                                __ubuf__ half    *b256H = UbPtr<half>(W5_BLK256H_OFF);
                                __ubuf__ int16_t *b256I = UbPtr<int16_t>(W5_BLK256I_OFF);

                                vector_dup(b256H, hZero, 1, 1, 1, 8, 0);
                                PipeBarrier<PIPE_V>();
                                if (totChunks < alChunks) {
                                    const uint32_t tv = totChunks - (alChunks - 128u);
                                    const uint64_t m0 = (tv >= 64u) ? 0ULL : ~((1ULL << tv) - 1ULL);
                                    const uint64_t m1 = (tv >= 64u) ? ~((1ULL << (tv - 64u)) - 1ULL) : ~0ULL;
                                    set_vector_mask(m1, m0);
                                    vector_dup(chkH + (alChunks - 128u), hZero, 1, 1, 1, 8, 0);
                                    RawMaskFull();
                                    PipeBarrier<PIPE_V>();
                                }
                                vcgadd(b256H, chkH, static_cast<int32_t>(repB256), 1, 1, 8);
                                vconv_f162s16r(chkI, chkH, static_cast<uint8_t>(repB256), 1, 1, 8, 8);
                                PipeBarrier<PIPE_V>();
                                vconv_f162s16r(b256I, b256H, 1, 1, 1, 8, 8);
                                SetFlag<HardEvent::V_S>(EVENT_ID0);
                                WaitFlag<HardEvent::V_S>(EVENT_ID0);

                                const __ubuf__ uint64_t *bQ = UbPtr<uint64_t>(W5_BLK256I_OFF);
                                const uint32_t nQ = repB256 << 1u;
                                const uint64_t b0 = bQ[0];
                                const uint64_t b1 = bQ[1];
                                const uint64_t b2 = (nQ > 2u) ? bQ[2] : 0ULL;
                                const uint64_t s0 = b0 + (b0 >> 32u);
                                const uint64_t s1 = b1 + (b1 >> 32u);
                                const uint64_t s2 = b2 + (b2 >> 32u);
                                const uint32_t w0  = static_cast<uint32_t>(s0 & 0xFFFFu) + static_cast<uint32_t>((s0 >> 16u) & 0xFFFFu);
                                const uint32_t w1s = static_cast<uint32_t>(s1 & 0xFFFFu) + static_cast<uint32_t>((s1 >> 16u) & 0xFFFFu);
                                const uint32_t w2  = static_cast<uint32_t>(s2 & 0xFFFFu) + static_cast<uint32_t>((s2 >> 16u) & 0xFFFFu);
                                const uint32_t totW = w0 + w1s + w2;
                                rem = SampleFastW5<DT_RAND>(rd16, rd32, rOff, totW);

                                uint32_t winB = 0u;
                                uint64_t selQ = b0;
                                if (rem >= w0) {
                                    rem -= w0;
                                    if (rem < w1s) { winB = 4u; selQ = b1; }
                                    else           { rem -= w1s; winB = 8u; selQ = b2; }
                                }
                                #pragma clang loop unroll(disable)
                                for (uint32_t k = 0u; k < 4u; ++k) {
                                    const uint32_t bv = static_cast<uint32_t>(selQ & 0xFFFFu);
                                    if (rem < bv) { winB += k; break; }
                                    rem -= bv;
                                    selQ >>= 16u;
                                }
                                const __ubuf__ uint64_t *chkQ = UbPtr<uint64_t>(W5_CHKI16_OFF) + (winB << 2u);
                                const uint32_t winG = ScanSwarU64W5(chkQ, 4u, rem);
                                gStart = base + (winB << 8u) + (winG << 4u);
                            } else {
                                gStart = ScanMaxWGt8ColdW5<DT_RAND>(base, nB, totChunks, rd16, rd32, rOff, rem);
                            }

                            const __ubuf__ uint64_t *w64 = reinterpret_cast<const __ubuf__ uint64_t *>(
                                UbPtr<uint16_t>(W5_WH_OFF) + (gStart - base));
                            const uint64_t q0 = w64[0];
                            const uint64_t q1 = w64[1];
                            const uint64_t q2 = w64[2];
                            const uint64_t q3 = w64[3];
                            uint32_t winE = ce - 1u;
                            #pragma clang loop unroll(disable)
                            for (uint32_t k = 0u; k < 16u; ++k) {
                                const uint64_t qw = (k < 4u) ? q0 : ((k < 8u) ? q1 : ((k < 12u) ? q2 : q3));
                                const uint16_t hb = static_cast<uint16_t>((qw >> ((k & 3u) << 4u)) & 0xFFFFu);
                                const uint32_t ew = (hb == w1HBits) ? w1
                                                  : ((hb == wQHBits) ? wQ
                                                                     : ((hb == 0u) ? 0u : wP));
                                if (rem < ew) { winE = gStart + k; break; }
                                rem -= ew;
                            }
                            nextV = static_cast<int64_t>(colU16[winE]);
                        }
                    }
                }

                prevU = vu;
                ps = cs;
                pe = ce;
                v = nextV;
                oRow[step + 1u] = v;
            }
        }

        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        RawUbToGm(outGm + static_cast<uint64_t>(cStart + tOff) * os, W5_OUT_TILE_OFF, tCnt * os);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        pendingMte3 = true;
    }

    if (pendingMte3) {
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }
}

}  // namespace medzerows

#endif  // RANDOM_WALK_MED_ZEROWS_H
