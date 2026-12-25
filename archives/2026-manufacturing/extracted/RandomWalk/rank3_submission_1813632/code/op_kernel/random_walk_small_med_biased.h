#ifndef RANDOM_WALK_SMALL_MED_BIASED_H
#define RANDOM_WALK_SMALL_MED_BIASED_H

#include "kernel_operator.h"
#include "random_walk_tiling.h"
#include "random_walk_sb_v66gen.h"

namespace smbiased {

using namespace AscendC;

// ============================================================================
// Regime B: RunSmallBiasedUbFast<DT_RAND> (MODE 2 + RW_FLAG_UB_FULL_GRAPH, ws=0 B, 0 SyncAll!)
//   Covers: N <= 128, E <= 512, dyadic, maxW <= 64, 2 <= L <= 32, B <= 512 (f32 + f16, ANY p, q!)
//   HYBRID REGISTER-BITSET (deg <= 32) + BG0/BG1 PIPE_V VGATHER+VCGADD (deg > 32) ENGINE:
//   1. Single parallel 4-tensor MTE2 burst (~6 KB total, ZERO SyncAll, ws=0 B!)
//   2. Entire graph unpacked ONCE into L1D stack (rpI16[130], colU8[512], pgLo/Hi[32])
//      + UB col2U32[0..511] (padded to 640 with 0 for safe vgather).
//   3. Per-prev 128-bit inP bitset in 2 registers (inPLo, inPHi):
//      - deg <= 32: pure L1D register-bitset scan (0 V_S sync -> ~2.3 us on E=32!)
//      - deg >  32: 1-op vsel(wLutH[128]) + 1-op prevU patch + vgather(<=5 reps) +
//                   vcgadd + 1-op vconv_f162f32 -> 1 V_S sync + <=16-edge register scan!
//   4. 100% OOB-safe: falls back cleanly to RunBiasedOobColFallbackM4 on any col[e] OOB!
// ============================================================================
constexpr uint32_t SM_RP64_OFF  = 0u;      // 1,280 B (<= 129 int64)
constexpr uint32_t SM_COL64_OFF = 1280u;   // 4,096 B (<= 512 int64)
constexpr uint32_t SM_SEED_OFF  = 5376u;   // 512 B   (<= 64 int64)
constexpr uint32_t SM_RAND_OFF  = 5888u;   // 8,192 B (<= 64 * 32 * 4 B)
constexpr uint32_t SM_OUT_OFF   = 14080u;  // 16,896 B (<= 64 * 33 * 8 B; ends 30,976)

// Disjoint PIPE_V Walk Region [32,768 .. 43,264), BG0/BG1 alternating!
constexpr uint32_t SM_COL2_OFF  = 32768u;  // 2,560 B (640 u32 exact 2*col[e], %4096==0 BG0; ends 35,328)
constexpr uint32_t SM_WLUT_OFF  = 36864u;  // 256 B   (128 half weights, %4096==0 BG0; ends 37,120)
constexpr uint32_t SM_CW1H_OFF  = 37120u;  // 256 B   (128 half const hW1; ends 37,376)
constexpr uint32_t SM_CWQH_OFF  = 37376u;  // 256 B   (128 half const hWQ for cmpmask; ends 37,632)
constexpr uint32_t SM_INP_OFF   = 37632u;  // 256 B   (16 B inP 128-bit mask [inPLo, inPHi]; ends 37,888)
constexpr uint32_t SM_WH_OFF    = 38912u;  // 1,280 B (640 half vgather out, %4096==2048 BG1! ends 40,192)
constexpr uint32_t SM_CHKH_OFF  = 40960u;  // 256 B   (<= 40 half vcgadd out, %4096==0 BG0; ends 41,216)
constexpr uint32_t SM_CHKF_OFF  = 43008u;  // 256 B   (<= 40 float vconv out, %4096==2048 BG1; ends 43,264)

__aicore__ inline void ComputeInPBitsetSM(
    const int16_t *rpI16, const uint8_t *colU8,
    const uint64_t *pgLo, const uint64_t *pgHi,
    uint32_t prevU, uint32_t nE32, bool qIsOne,
    uint64_t &outLo, uint64_t &outHi) {
    if (qIsOne) {
        outLo = ~0ULL;
        outHi = ~0ULL;
        return;
    }
    uint64_t inPLo = 0ULL, inPHi = 0ULL;
    const int32_t psI = static_cast<int32_t>(rpI16[prevU]);
    const int32_t peI = static_cast<int32_t>(rpI16[prevU + 1u]);
    if (psI >= 0 && static_cast<uint32_t>(psI) < nE32 && peI > psI) {
        const uint32_t ps = static_cast<uint32_t>(psI);
        const uint32_t pe = static_cast<uint32_t>(peI);
        const uint32_t t0 = (ps + 15u) >> 4u;
        const uint32_t t1 = pe >> 4u;
        uint32_t lEnd = pe, rStart = pe;
        if (t0 < t1) {
            for (uint32_t p = t0; p < t1; ++p) {
                inPLo |= pgLo[p];
                inPHi |= pgHi[p];
            }
            lEnd = t0 << 4u;
            rStart = t1 << 4u;
        }
        for (uint32_t e = ps; e < lEnd; ++e) {
            const uint32_t u = static_cast<uint32_t>(colU8[e]);
            if (u < 64u) inPLo |= (1ULL << u);
            else         inPHi |= (1ULL << (u - 64u));
        }
        for (uint32_t e = rStart; e < pe; ++e) {
            const uint32_t u = static_cast<uint32_t>(colU8[e]);
            if (u < 64u) inPLo |= (1ULL << u);
            else         inPHi |= (1ULL << (u - 64u));
        }
    }
    outLo = inPLo;
    outHi = inPHi;
}

__aicore__ inline uint32_t EdgeWeightRegSM(
    uint32_t u, uint32_t prevU, uint64_t inPLo, uint64_t inPHi,
    uint32_t wP, uint32_t w1, uint32_t wQ) {
    if (u == prevU) return wP;
    const uint64_t word = (u < 64u) ? inPLo : inPHi;
    return (((word >> (u & 63u)) & 1ULL) != 0ULL) ? w1 : wQ;
}

// ============================================================================
// Ultra-Compact Tiny Biased Engine: RunTinyBiasedE32<DT_RAND> (MODE 2, N<=128, E<=32)
//   - Zero PIPE_V, Zero SyncAll, ws=0 B, lives in .text.unlikely (0B shift on all 15 kernels!)
//   - Packed L1D rpPack[128] ((cs<<8)|deg -> 1 L1D load/hop!), colU8[32], lazy pref[16][33] in L1D!
//   - Bit-exact integer SampleTinyE32 (totW <= 2048) + 5-step branchless binary search in L1D!
//   - Path A (N <= 16 && cCount >= 4): Lazy pref[16][33] -> O(log E) 5-step bsearch/hop!
//   - Path B (N > 16 || cCount < 4): Single-pass cum[32] in L1D (0 second EdgeWeight loop!)
// ============================================================================
constexpr uint32_t T32_RP_OFF   = 0u;      //  1,088 B (<= 129 int64)
constexpr uint32_t T32_COL_OFF  = 1088u;   //    256 B (<= 32 int64)
constexpr uint32_t T32_SEED_OFF = 1344u;   //    512 B (<= 64 int64)
constexpr uint32_t T32_RAND_OFF = 1856u;   //  8,192 B (<= 64 * 32 * 4 B)
constexpr uint32_t T32_OUT_OFF  = 10048u;  // 16,896 B (<= 64 * 33 * 8 B; ends 26,944)

template <typename DT_RAND>
__aicore__ __attribute__((always_inline)) uint32_t SampleTinyE32(
    const __ubuf__ uint16_t *rd16, const __ubuf__ uint32_t *rd32, uint32_t off, uint32_t totW) {
    if constexpr (IsHalfType<DT_RAND>::value) {
        const uint32_t bu = static_cast<uint32_t>(rd16[off]);
        const uint32_t exp = bu >> 10u;
        if (__builtin_expect((exp - 1u) < 14u, 1)) {
            return (((bu & 0x3FFu) | 0x400u) * totW) >> (25u - exp);
        }
        return (exp >= 15u && bu <= 0x7C00u) ? (totW - 1u) : 0u;
    } else {
        const uint32_t b = rd32[off];
        if (__builtin_expect((b - 0x35800000u) < 0x0A000000u, 1)) {
            const uint64_t m = static_cast<uint64_t>(b & 0x7FFFFFu) | 0x800000ULL;
            return static_cast<uint32_t>((m * static_cast<uint64_t>(totW)) >> (150u - (b >> 23u)));
        }
        return (b >= 0x3F800000u && b <= 0x7F800000u) ? (totW - 1u) : 0u;
    }
}

template <typename DT_RAND>
__aicore__ __attribute__((noinline, section(".text.unlikely"))) void RunTinyBiasedE32(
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
    const int64_t  nE64 = static_cast<int64_t>(nE32);
    const uint32_t wP   = td->intWP;
    const uint32_t w1   = td->intW1;
    const uint32_t wQ   = td->intWQ;
    const bool qIsOne   = ((td->flags & RW_FLAG_Q_IS_ONE) != 0u);

    const __gm__ int64_t *rpGm = reinterpret_cast<const __gm__ int64_t *>(rowptr);
    const __gm__ int64_t *clGm = reinterpret_cast<const __gm__ int64_t *>(col);
    const __gm__ int64_t *spGm = reinterpret_cast<const __gm__ int64_t *>(seed);
    const __gm__ DT_RAND *rdGm = reinterpret_cast<const __gm__ DT_RAND *>(rand);
    __gm__ int64_t *outGm      = reinterpret_cast<__gm__ int64_t *>(out);

    const uint32_t firstTileW = (cCount > 64u) ? 64u : cCount;

    // 1. Single parallel 4-tensor MTE2 burst (ZERO PIPE_V, ZERO SyncAll, ws=0 B!)
    RawGmToUb(T32_RP_OFF, rpGm, nN32 + 1u);
    RawGmToUb(T32_COL_OFF, clGm, nE32);
    RawGmToUb(T32_SEED_OFF, spGm + cStart, firstTileW);
    RawGmToUb(T32_RAND_OFF, rdGm + static_cast<uint64_t>(cStart) * wl, firstTileW * wl);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);

    // Compact L1D-resident tables (total 1.3 KB -> 100% L1D hit, 2-3 cycle scalar loads!)
    uint16_t rpPack[128];
    uint8_t  colU8[32];
    uint16_t pref[16][33];

    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    const __ubuf__ int64_t *rp64 = UbPtr<int64_t>(T32_RP_OFF);
    const __ubuf__ int64_t *cl64 = UbPtr<int64_t>(T32_COL_OFF);

    bool anyOob = false;
    for (uint32_t e = 0u; e < nE32; ++e) {
        const uint64_t x = static_cast<uint64_t>(cl64[e]);
        if (__builtin_expect(x >= uN, 0)) { anyOob = true; break; }
        colU8[e] = static_cast<uint8_t>(x);
    }
    if (__builtin_expect(anyOob, 0)) {
        RunBiasedOobColFallbackM4(rowptr, col, seed, rand, out, td, coreIdx, numCores, IsHalfType<DT_RAND>::value);
        return;
    }

    {
        int64_t prevR = rp64[0];
        for (uint32_t i = 0u; i < nN32; ++i) {
            const int64_t nextR = rp64[i + 1u];
            uint16_t pk = 0u;
            if (static_cast<uint64_t>(prevR) < static_cast<uint64_t>(nE64)) {
                const int64_t ce = (nextR > nE64) ? nE64 : nextR;
                if (ce > prevR) {
                    pk = static_cast<uint16_t>((static_cast<uint32_t>(prevR) << 8u) |
                                               static_cast<uint32_t>(ce - prevR));
                }
            }
            rpPack[i] = pk;
            prevR = nextR;
        }
    }

    const bool useLazyPref = (nN32 <= 16u && cCount >= 4u);
    const bool smallN64    = (nN32 <= 64u);
    uint32_t prefBuilt     = 0u;
    int32_t  cachedPrev    = -1;
    uint64_t inPLo         = 0ULL;
    uint64_t inPHi         = 0ULL;
    bool pendingMte3       = false;

    const __ubuf__ int64_t  *spUb = UbPtr<int64_t>(T32_SEED_OFF);
    const __ubuf__ uint16_t *rd16 = UbPtr<uint16_t>(T32_RAND_OFF);
    const __ubuf__ uint32_t *rd32 = UbPtr<uint32_t>(T32_RAND_OFF);
    __ubuf__ int64_t        *outUb = UbPtr<int64_t>(T32_OUT_OFF);

    for (uint32_t tOff = 0u; tOff < cCount; tOff += 64u) {
        uint32_t tCnt = cCount - tOff;
        if (tCnt > 64u) tCnt = 64u;

        if (tOff > 0u) {
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
            RawGmToUb(T32_SEED_OFF, spGm + cStart + tOff, tCnt);
            RawGmToUb(T32_RAND_OFF, rdGm + static_cast<uint64_t>(cStart + tOff) * wl, tCnt * wl);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            if (pendingMte3) {
                WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
                pendingMte3 = false;
            }
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }

        for (uint32_t i = 0u; i < tCnt; ++i) {
            int64_t v = spUb[i];
            const uint32_t rBase = i * wl;
            __ubuf__ int64_t *oRow = outUb + i * os;
            oRow[0] = v;

            if (__builtin_expect(static_cast<uint64_t>(v) >= uN, 0)) {
                for (uint32_t k = 1u; k <= wl; ++k) oRow[k] = v;
                continue;
            }
            const uint32_t v0u = static_cast<uint32_t>(v);
            const uint32_t pk0 = static_cast<uint32_t>(rpPack[v0u]);
            const uint32_t d0  = pk0 & 0xFFu;
            if (d0 == 0u) {
                for (uint32_t k = 1u; k <= wl; ++k) oRow[k] = v;
                continue;
            }
            const uint32_t s0   = pk0 >> 8u;
            const uint32_t off0 = (d0 == 1u) ? 0u : SampleTinyE32<DT_RAND>(rd16, rd32, rBase, d0);
            uint32_t prevU = v0u;
            v = static_cast<int64_t>(colU8[s0 + off0]);
            oRow[1] = v;

            for (uint32_t step = 1u; step < wl; ++step) {
                const uint32_t vu  = static_cast<uint32_t>(v);
                const uint32_t pk  = static_cast<uint32_t>(rpPack[vu]);
                const uint32_t deg = pk & 0xFFu;
                if (deg == 0u) {
                    for (uint32_t k = step + 1u; k <= wl; ++k) oRow[k] = v;
                    break;
                }
                const uint32_t cs = pk >> 8u;
                int64_t nextV;

                if (deg == 1u) {
                    nextV = static_cast<int64_t>(colU8[cs]);
                } else if (useLazyPref) {
                    uint16_t *pr = pref[prevU];
                    if (((prefBuilt >> prevU) & 1u) == 0u) {
                        prefBuilt |= (1u << prevU);
                        uint32_t mask = 0u;
                        if (qIsOne) {
                            mask = 0xFFFFu;
                        } else {
                            const uint32_t ppk  = static_cast<uint32_t>(rpPack[prevU]);
                            const uint32_t pdeg = ppk & 0xFFu;
                            if (pdeg > 0u) {
                                const uint32_t ps = ppk >> 8u;
                                for (uint32_t e = ps; e < ps + pdeg; ++e) {
                                    mask |= (1u << colU8[e]);
                                }
                            }
                        }
                        uint32_t acc = 0u;
                        pr[0] = 0u;
                        for (uint32_t e = 0u; e < nE32; ++e) {
                            const uint32_t u = static_cast<uint32_t>(colU8[e]);
                            const uint32_t ew = (u == prevU) ? wP : ((((mask >> u) & 1u) != 0u) ? w1 : wQ);
                            acc += ew;
                            pr[e + 1u] = static_cast<uint16_t>(acc);
                        }
                    }
                    const uint32_t base = static_cast<uint32_t>(pr[cs]);
                    const uint32_t totW = static_cast<uint32_t>(pr[cs + deg]) - base;
                    const uint32_t rem  = SampleTinyE32<DT_RAND>(rd16, rd32, rBase + step, totW);
                    const uint32_t target = base + rem;
                    uint32_t lo = cs;
                    uint32_t hi = cs + deg - 1u;
                    uint32_t mid;
                    mid = (lo + hi) >> 1u; if (static_cast<uint32_t>(pr[mid + 1u]) <= target) lo = mid + 1u; else hi = mid;
                    mid = (lo + hi) >> 1u; if (static_cast<uint32_t>(pr[mid + 1u]) <= target) lo = mid + 1u; else hi = mid;
                    mid = (lo + hi) >> 1u; if (static_cast<uint32_t>(pr[mid + 1u]) <= target) lo = mid + 1u; else hi = mid;
                    mid = (lo + hi) >> 1u; if (static_cast<uint32_t>(pr[mid + 1u]) <= target) lo = mid + 1u; else hi = mid;
                    mid = (lo + hi) >> 1u; if (static_cast<uint32_t>(pr[mid + 1u]) <= target) lo = mid + 1u; else hi = mid;
                    nextV = static_cast<int64_t>(colU8[lo]);
                } else {
                    if (!qIsOne && static_cast<int32_t>(prevU) != cachedPrev) {
                        cachedPrev = static_cast<int32_t>(prevU);
                        inPLo = 0ULL;
                        inPHi = 0ULL;
                        const uint32_t ppk  = static_cast<uint32_t>(rpPack[prevU]);
                        const uint32_t pdeg = ppk & 0xFFu;
                        if (pdeg > 0u) {
                            const uint32_t ps = ppk >> 8u;
                            if (smallN64) {
                                for (uint32_t e = ps; e < ps + pdeg; ++e) {
                                    inPLo |= (1ULL << colU8[e]);
                                }
                            } else {
                                for (uint32_t e = ps; e < ps + pdeg; ++e) {
                                    const uint32_t u = static_cast<uint32_t>(colU8[e]);
                                    if (u < 64u) inPLo |= (1ULL << u);
                                    else         inPHi |= (1ULL << (u - 64u));
                                }
                            }
                        }
                    }
                    uint16_t *cum = pref[0];
                    uint32_t acc = 0u;
                    if (qIsOne) {
                        for (uint32_t k = 0u; k < deg; ++k) {
                            const uint32_t u = static_cast<uint32_t>(colU8[cs + k]);
                            acc += (u == prevU) ? wP : w1;
                            cum[k] = static_cast<uint16_t>(acc);
                        }
                    } else if (smallN64) {
                        for (uint32_t k = 0u; k < deg; ++k) {
                            const uint32_t u = static_cast<uint32_t>(colU8[cs + k]);
                            const uint32_t ew = (u == prevU) ? wP : ((((inPLo >> u) & 1ULL) != 0ULL) ? w1 : wQ);
                            acc += ew;
                            cum[k] = static_cast<uint16_t>(acc);
                        }
                    } else {
                        for (uint32_t k = 0u; k < deg; ++k) {
                            const uint32_t u = static_cast<uint32_t>(colU8[cs + k]);
                            const uint64_t word = (u < 64u) ? inPLo : inPHi;
                            const uint32_t ew = (u == prevU) ? wP : ((((word >> (u & 63u)) & 1ULL) != 0ULL) ? w1 : wQ);
                            acc += ew;
                            cum[k] = static_cast<uint16_t>(acc);
                        }
                    }
                    const uint32_t rem = SampleTinyE32<DT_RAND>(rd16, rd32, rBase + step, acc);
                    uint32_t lo = 0u;
                    uint32_t hi = deg - 1u;
                    uint32_t mid;
                    mid = (lo + hi) >> 1u; if (static_cast<uint32_t>(cum[mid]) <= rem) lo = mid + 1u; else hi = mid;
                    mid = (lo + hi) >> 1u; if (static_cast<uint32_t>(cum[mid]) <= rem) lo = mid + 1u; else hi = mid;
                    mid = (lo + hi) >> 1u; if (static_cast<uint32_t>(cum[mid]) <= rem) lo = mid + 1u; else hi = mid;
                    mid = (lo + hi) >> 1u; if (static_cast<uint32_t>(cum[mid]) <= rem) lo = mid + 1u; else hi = mid;
                    mid = (lo + hi) >> 1u; if (static_cast<uint32_t>(cum[mid]) <= rem) lo = mid + 1u; else hi = mid;
                    nextV = static_cast<int64_t>(colU8[cs + lo]);
                }

                prevU = vu;
                v = nextV;
                oRow[step + 1u] = v;
            }
        }

        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        RawUbToGm(outGm + static_cast<uint64_t>(cStart + tOff) * os, T32_OUT_OFF, tCnt * os);
        if (tOff + 64u < cCount) {
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            pendingMte3 = true;
        }
    }
    if (pendingMte3) {
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }
}

template <typename DT_RAND>
__aicore__ __attribute__((noinline, section(".text.unlikely"))) void RunSmallBiasedUbFast(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out,
    const __gm__ RandomWalkTilingData *td) {
    if ((td->flags & RW_FLAG_SECTOR_4X) != 0u) {
        sbv66gen::RunSmallBiasedV66Gen<DT_RAND>(rowptr, col, seed, rand, out, td);
        return;
    }
    if (td->numEdges <= 32LL) {
        RunTinyBiasedE32<DT_RAND>(rowptr, col, seed, rand, out, td);
        return;
    }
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
    const int64_t  nE64 = static_cast<int64_t>(nE32);
    const uint32_t wP   = td->intWP;
    const uint32_t w1   = td->intW1;
    const uint32_t wQ   = td->intWQ;
    const bool qIsOne   = ((td->flags & RW_FLAG_Q_IS_ONE) != 0u);
    const bool usePipeV = (nE32 > 32u);

    const __gm__ int64_t *rpGm = reinterpret_cast<const __gm__ int64_t *>(rowptr);
    const __gm__ int64_t *clGm = reinterpret_cast<const __gm__ int64_t *>(col);
    const __gm__ int64_t *spGm = reinterpret_cast<const __gm__ int64_t *>(seed);
    const __gm__ DT_RAND *rdGm = reinterpret_cast<const __gm__ DT_RAND *>(rand);
    __gm__ int64_t *outGm      = reinterpret_cast<__gm__ int64_t *>(out);

    const uint32_t firstTileW = (cCount > 64u) ? 64u : cCount;

    // 1. Single parallel 4-tensor MTE2 burst (~6 KB total, ZERO SyncAll, ws=0 B!)
    RawGmToUb(SM_RP64_OFF, rpGm, nN32 + 1u);
    RawGmToUb(SM_COL64_OFF, clGm, nE32);
    RawGmToUb(SM_SEED_OFF, spGm + cStart, firstTileW);
    RawGmToUb(SM_RAND_OFF, rdGm + static_cast<uint64_t>(cStart) * wl, firstTileW * wl);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);

    half hZero = HalfFromU16(0u);
    half hWP   = static_cast<half>(static_cast<int32_t>(wP));
    half hW1   = static_cast<half>(static_cast<int32_t>(w1));
    half hWQ   = static_cast<half>(static_cast<int32_t>(wQ));

    if (usePipeV) {
        // Initialize PIPE_V constants in parallel while MTE2 DMA is in flight!
        RawMaskFull();
        uint32_t z32 = 0u;
        vector_dup(UbPtr<half>(SM_CW1H_OFF), hW1, 1, 1, 1, 8, 0);
        vector_dup(UbPtr<half>(SM_CWQH_OFF), hWQ, 1, 1, 1, 8, 0);
        vector_dup(UbPtr<half>(SM_CHKH_OFF), hZero, 1, 1, 1, 8, 0);
        vector_dup(UbPtr<uint32_t>(SM_COL2_OFF) + 512u, z32, 2, 1, 1, 8, 0);
        PipeBarrier<PIPE_V>();
        set_cmpmask(UbPtr<half>(SM_CWQH_OFF));
        PipeBarrier<PIPE_V>();
    }

    int16_t  rpI16[130];
    uint8_t  colU8[512];
    uint64_t pgLo[32];
    uint64_t pgHi[32];
    uint32_t grpSum[40];

    const uint32_t numPages = (nE32 + 15u) >> 4u;
    for (uint32_t p = 0u; p < numPages; ++p) {
        pgLo[p] = 0ULL;
        pgHi[p] = 0ULL;
    }

    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    // 2. Unpack rp & col ONCE from UB -> L1D stack (+ packed col2U32 in UB when usePipeV)
    const __ubuf__ int64_t *rp64 = UbPtr<int64_t>(SM_RP64_OFF);
    const __ubuf__ int64_t *cl64 = UbPtr<int64_t>(SM_COL64_OFF);
    for (uint32_t i = 0u; i <= nN32; ++i) {
        const int64_t x = rp64[i];
        rpI16[i] = (x < 0) ? static_cast<int16_t>(-1)
                           : ((x > nE64) ? static_cast<int16_t>(nE32) : static_cast<int16_t>(x));
    }

    bool anyOob = false;
    __ubuf__ uint64_t *col2U64 = UbPtr<uint64_t>(SM_COL2_OFF);
    for (uint32_t p = 0u; p < numPages; ++p) {
        const uint32_t eBeg = p << 4u;
        uint32_t eEnd = eBeg + 16u;
        if (eEnd > nE32) eEnd = nE32;
        uint64_t pLo = 0ULL, pHi = 0ULL;
        for (uint32_t e = eBeg; e < eEnd; ++e) {
            const uint64_t x = static_cast<uint64_t>(cl64[e]);
            if (__builtin_expect(x >= uN, 0)) { anyOob = true; break; }
            const uint32_t u = static_cast<uint32_t>(x);
            colU8[e] = static_cast<uint8_t>(u);
            if (u < 64u) pLo |= (1ULL << u);
            else         pHi |= (1ULL << (u - 64u));
        }
        if (__builtin_expect(anyOob, 0)) break;
        pgLo[p] = pLo;
        pgHi[p] = pHi;
        if (usePipeV) {
            const uint32_t qBeg = eBeg >> 1u;
            for (uint32_t q = 0u; q < 8u; ++q) {
                const uint32_t e0 = eBeg + (q << 1u);
                const uint32_t v0 = (e0 < eEnd) ? (static_cast<uint32_t>(colU8[e0]) << 1u) : 0u;
                const uint32_t v1 = (e0 + 1u < eEnd) ? (static_cast<uint32_t>(colU8[e0 + 1u]) << 1u) : 0u;
                col2U64[qBeg + q] = static_cast<uint64_t>(v0) | (static_cast<uint64_t>(v1) << 32u);
            }
        }
    }
    if (__builtin_expect(anyOob, 0)) {
        RunBiasedOobColFallbackM4(rowptr, col, seed, rand, out, td, coreIdx, numCores, IsHalfType<DT_RAND>::value);
        return;
    }
    if (usePipeV) {
        const uint32_t padStartQ = (numPages << 3u);
        for (uint32_t q = padStartQ; q < 256u; ++q) col2U64[q] = 0ULL;
        SetFlag<HardEvent::S_V>(EVENT_ID1);
        WaitFlag<HardEvent::S_V>(EVENT_ID1);
    }

    // 3. Walk owned walkers in <= 64-walker tiles (1 tile for all normal cases!)
    int32_t cachedPrevReg = -1;
    int32_t cachedPrevUb  = -1;
    uint64_t inPLo = 0ULL, inPHi = 0ULL;
    bool pendingMte3 = false;

    for (uint32_t tOff = 0u; tOff < cCount; tOff += 64u) {
        uint32_t tCnt = cCount - tOff;
        if (tCnt > 64u) tCnt = 64u;

        if (tOff > 0u) {
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
            RawGmToUb(SM_SEED_OFF, spGm + cStart + tOff, tCnt);
            RawGmToUb(SM_RAND_OFF, rdGm + static_cast<uint64_t>(cStart + tOff) * wl, tCnt * wl);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            if (pendingMte3) {
                WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
                pendingMte3 = false;
            }
        }

        const __ubuf__ int64_t *spUb = UbPtr<int64_t>(SM_SEED_OFF);
        const __ubuf__ DT_RAND *rdUb = UbPtr<DT_RAND>(SM_RAND_OFF);
        __ubuf__ int64_t *outUb      = UbPtr<int64_t>(SM_OUT_OFF);

        for (uint32_t i = 0u; i < tCnt; ++i) {
            int64_t v = spUb[i];
            const __ubuf__ DT_RAND *rRow = rdUb + i * wl;
            __ubuf__ int64_t *oRow = outUb + i * os;
            oRow[0] = v;

            if (static_cast<uint64_t>(v) >= uN) {
                for (uint32_t k = 1u; k <= wl; ++k) oRow[k] = v;
                continue;
            }
            const uint32_t v0u = static_cast<uint32_t>(v);
            const int32_t s0 = static_cast<int32_t>(rpI16[v0u]);
            const int32_t e0 = static_cast<int32_t>(rpI16[v0u + 1u]);
            if (s0 < 0 || static_cast<uint32_t>(s0) >= nE32 || e0 <= s0) {
                for (uint32_t k = 1u; k <= wl; ++k) oRow[k] = v;
                continue;
            }
            const uint32_t d0 = static_cast<uint32_t>(e0 - s0);
            uint32_t off0 = (d0 == 1u) ? 0u : static_cast<uint32_t>(
                FloorRandMulDegUb<DT_RAND>(rRow[0], static_cast<int64_t>(d0)));
            if (__builtin_expect(off0 >= d0, 0)) off0 = d0 - 1u;
            uint32_t prevU = v0u;
            v = static_cast<int64_t>(colU8[static_cast<uint32_t>(s0) + off0]);
            oRow[1] = v;

            for (uint32_t step = 1u; step < wl; ++step) {
                const uint32_t vu = static_cast<uint32_t>(v);
                const int32_t csI = static_cast<int32_t>(rpI16[vu]);
                const int32_t ceI = static_cast<int32_t>(rpI16[vu + 1u]);
                if (csI < 0 || static_cast<uint32_t>(csI) >= nE32 || ceI <= csI) {
                    for (uint32_t k = step + 1u; k <= wl; ++k) oRow[k] = v;
                    break;
                }
                const uint32_t cs  = static_cast<uint32_t>(csI);
                const uint32_t ce  = static_cast<uint32_t>(ceI);
                const uint32_t deg = ce - cs;
                int64_t nextV;

                if (deg == 1u) {
                    nextV = static_cast<int64_t>(colU8[cs]);
                } else {
                    if (static_cast<int32_t>(prevU) != cachedPrevReg) {
                        ComputeInPBitsetSM(rpI16, colU8, pgLo, pgHi, prevU, nE32, qIsOne, inPLo, inPHi);
                        cachedPrevReg = static_cast<int32_t>(prevU);
                    }
                    if (!usePipeV || deg <= 32u) {
                        // Pure L1D Register-Bitset Fastpath (0 PIPE_V sync!)
                        uint32_t totW = 0u;
                        for (uint32_t k = cs; k < ce; ++k) {
                            totW += EdgeWeightRegSM(static_cast<uint32_t>(colU8[k]), prevU, inPLo, inPHi, wP, w1, wQ);
                        }
                        uint32_t rem = static_cast<uint32_t>(
                            FloorRandMulDegUb<DT_RAND>(rRow[step], static_cast<int64_t>(totW)));
                        if (__builtin_expect(rem >= totW, 0)) rem = totW - 1u;
                        nextV = static_cast<int64_t>(colU8[ce - 1u]);
                        for (uint32_t k = cs; k < ce; ++k) {
                            const uint32_t u = static_cast<uint32_t>(colU8[k]);
                            const uint32_t ew = EdgeWeightRegSM(u, prevU, inPLo, inPHi, wP, w1, wQ);
                            if (rem < ew) { nextV = static_cast<int64_t>(u); break; }
                            rem -= ew;
                        }
                    } else {
                        // BG0/BG1 PIPE_V 1-op vsel + vgather + vcgadd + <=16-edge register scan!
                        if (static_cast<int32_t>(prevU) != cachedPrevUb) {
                            if (!qIsOne) {
                                UbPtr<uint64_t>(SM_INP_OFF)[0] = inPLo;
                                UbPtr<uint64_t>(SM_INP_OFF)[1] = inPHi;
                                SetFlag<HardEvent::S_V>(EVENT_ID0);
                                WaitFlag<HardEvent::S_V>(EVENT_ID0);
                                SetMaskCount();
                                set_vector_mask(0ULL, 128ULL);
                                vsel(UbPtr<half>(SM_WLUT_OFF), UbPtr<half>(SM_CW1H_OFF),
                                     UbPtr<uint8_t>(SM_INP_OFF), 1, 1, 1, 1, 8, 8, 8, 1);
                                SetMaskNorm();
                            } else {
                                RawMaskFull();
                                vector_dup(UbPtr<half>(SM_WLUT_OFF), hW1, 1, 1, 1, 8, 0);
                            }
                            PipeBarrier<PIPE_V>();
                            set_vector_mask(0ULL, 1ULL << (prevU & 15u));
                            vector_dup(UbPtr<half>(SM_WLUT_OFF) + (prevU & ~15u), hWP, 1, 1, 1, 8, 0);
                            RawMaskFull();
                            PipeBarrier<PIPE_V>();
                            cachedPrevUb = static_cast<int32_t>(prevU);
                        }

                        const uint32_t dma0  = cs & ~7u;
                        const uint32_t lead  = cs & 7u;
                        const uint32_t span  = lead + deg;
                        const uint32_t nB128 = (span + 127u) >> 7u;
                        const uint32_t al128 = nB128 << 7u;
                        const uint32_t nG    = nB128 << 3u;

                        RawMaskFull();
                        vgather(UbPtr<uint16_t>(SM_WH_OFF), UbPtr<uint32_t>(SM_COL2_OFF) + dma0,
                                SM_WLUT_OFF, 8, static_cast<uint8_t>(nB128));
                        PipeBarrier<PIPE_V>();

                        if (lead > 0u) {
                            set_vector_mask(0ULL, (1ULL << lead) - 1ULL);
                            vector_dup(UbPtr<half>(SM_WH_OFF), hZero, 1, 1, 1, 8, 0);
                            RawMaskFull();
                            PipeBarrier<PIPE_V>();
                        }
                        if (span < al128) {
                            const uint32_t tb = nB128 - 1u;
                            const uint32_t tv = span - (tb << 7u);
                            const uint64_t m0 = (tv >= 64u) ? 0ULL : ~((1ULL << tv) - 1ULL);
                            const uint64_t m1 = (tv >= 64u) ? ~((1ULL << (tv - 64u)) - 1ULL) : ~0ULL;
                            set_vector_mask(m1, m0);
                            vector_dup(UbPtr<half>(SM_WH_OFF) + (tb << 7u), hZero, 1, 1, 1, 8, 0);
                            RawMaskFull();
                            PipeBarrier<PIPE_V>();
                        }

                        vcgadd(UbPtr<half>(SM_CHKH_OFF), UbPtr<half>(SM_WH_OFF),
                               static_cast<int32_t>(nB128), 1, 1, 8);
                        PipeBarrier<PIPE_V>();
                        vconv_f162f32(UbPtr<float>(SM_CHKF_OFF), UbPtr<half>(SM_CHKH_OFF), 1, 1, 1, 8, 4);
                        SetFlag<HardEvent::V_S>(EVENT_ID0);
                        WaitFlag<HardEvent::V_S>(EVENT_ID0);

                        const __ubuf__ float *chkF = UbPtr<float>(SM_CHKF_OFF);
                        uint32_t totW = 0u;
                        for (uint32_t g = 0u; g < nG; ++g) {
                            const uint32_t gw = static_cast<uint32_t>(static_cast<int32_t>(chkF[g]));
                            grpSum[g] = gw;
                            totW += gw;
                        }

                        uint32_t rem = static_cast<uint32_t>(
                            FloorRandMulDegUb<DT_RAND>(rRow[step], static_cast<int64_t>(totW)));
                        if (__builtin_expect(rem >= totW, 0)) rem = totW - 1u;

                        uint32_t winG = nG - 1u;
                        for (uint32_t g = 0u; g < nG; ++g) {
                            const uint32_t gw = grpSum[g];
                            if (rem < gw) { winG = g; break; }
                            rem -= gw;
                        }
                        uint32_t eLo = dma0 + (winG << 4u);
                        uint32_t eHi = eLo + 16u;
                        if (eLo < cs) eLo = cs;
                        if (eHi > ce) eHi = ce;
                        nextV = static_cast<int64_t>(colU8[ce - 1u]);
                        for (uint32_t k = eLo; k < eHi; ++k) {
                            const uint32_t u = static_cast<uint32_t>(colU8[k]);
                            const uint32_t ew = EdgeWeightRegSM(u, prevU, inPLo, inPHi, wP, w1, wQ);
                            if (rem < ew) { nextV = static_cast<int64_t>(u); break; }
                            rem -= ew;
                        }
                    }
                }

                prevU = vu;
                v = nextV;
                oRow[step + 1u] = v;
            }
        }

        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        RawUbToGm(outGm + static_cast<uint64_t>(cStart + tOff) * os, SM_OUT_OFF, tCnt * os);
        if (tOff + 64u < cCount) {
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            pendingMte3 = true;
        }
    }
    if (pendingMte3) {
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }
}

}  // namespace smbiased

#endif  // RANDOM_WALK_SMALL_MED_BIASED_H
