#ifndef RANDOM_WALK_LARGE_BIASED_H
#define RANDOM_WALK_LARGE_BIASED_H

#include "kernel_operator.h"
#include "random_walk_tiling.h"

namespace m3large {

using namespace AscendC;

// ============================================================================
// MODE 3 v13: Large Biased (N <= 65535, E <= 262144, dyadic, B <= 512, L <= 32)
//   1. M3_PAGE_SHIFT = 11 (2,048 edges/page -> 122 pages): halves fringe length!
//   2. Direct col2U32: deletes 256 PIPE_V conversion reps per 4,096-edge tile!
//   3. SetupBmPagesM3: MTE2 16 KB clGm -> PIPE_V narrow+OOB+vshl -> MTE3 col2U32
//      + 0-branch 100%-coverage seenU16[65,536] -> half vcmpvs_ne (ZERO GM scalar loads!).
//   4. BuildWeightM3: Direct col2U32 PIPE_V Pre-Filter (>= 12k int) + L1 col2Gm
//      fire-and-forget ST_B16 fallback + calibrated LPT cost model (kills w14 spike!).
//   5. All-core launch + Branch B Multi-Core Split (totalAct <= 16, 1-core W3)!
// ============================================================================

constexpr uint32_t M3_PAGE_SHIFT  = 11u;    // 2,048 edges/page -> 120 pages = 3.00 pages/core on 40c (exact global opt!)
constexpr uint32_t M3_PAGE_SIZE   = 1u << M3_PAGE_SHIFT;
constexpr uint32_t M3_SCAN_TILE   = 4096u;  // 4,096 edges/tile (16 KB col2U32, L2-resident!)
constexpr uint32_t M3_UNIF_TILE   = 4096u;  // 4,096 edges/tile for uniform/overlap return scan
constexpr uint32_t M3_FR_TILE     = 2048u;  // 2,048 edges/tile (8 KB col2U32) for PIPE_V fringe filter

// ---- Unified 192 KiB UB Map (Exact 196,608 B, BG0/BG1 Bank-Group Alternating!) ----
constexpr uint32_t M3_WLUT_OFF      = 0u;       // 131,072 B (65,536 half weights; BG0)
// BuildWeightM3 2-acc BG0/BG1 zero-conflict vor & PIPE_V fringe-filter buffers
constexpr uint32_t M3_INP_BM_OFF    = 131072u;  // 8,192 B   (acc0 inP bitset, %4096==0 BG0; ends 139,264)
constexpr uint32_t M3_BM_PING0_OFF  = 141312u;  // 8,192 B   (ping page 0, %4096==2048 BG1! ends 149,504)
constexpr uint32_t M3_BM_PING1_OFF  = 153600u;  // 8,192 B   (ping page 1, %4096==2048 BG1! ends 161,792)
constexpr uint32_t M3_INP_BM1_OFF   = 163840u;  // 8,192 B   (acc1 inP bitset, %4096==0 BG0! ends 172,032 < 190,464!)
constexpr uint32_t M3_FR_WH_OFF     = 141312u;  // 4,096 B   (2,048 half vgather from WLUT, %4096==2048 BG1; ends 145,408)
constexpr uint32_t M3_FR_MASK_OFF   = 145408u;  // 256 B     (2,048-bit hWQ match mask; ends 145,664)
constexpr uint32_t M3_FR_COL2_P1_OFF= 147456u;  // 8,192 B   (2,048 u32 col2 ping 1 for fringe prefetch; ends 155,648)
constexpr uint32_t M3_FR_COMP_OFF   = 155648u;  // 8,192 B   (<= 2,048 compacted col2 u32; ends 163,840)
// ScanExt / SelectExt / ScanUniformRet / SelectUniformRet Buffers ([131,072 .. 178,432), BG0/BG1-disjoint!)
constexpr uint32_t M3_COL2_P0_OFF   = 131072u;  // 16,384 B  (4,096 u32 col2U32 ping 0; %4096==0 BG0)
constexpr uint32_t M3_COL2_P1_OFF   = 147456u;  // 16,384 B  (4,096 u32 col2U32 ping 1; %4096==0 BG0; ends 163,840)
constexpr uint32_t M3_WH_OFF        = 165888u;  // 8,192 B   (4,096 half; %4096==2048 BG1! ends 174,080)
constexpr uint32_t M3_CHKH_OFF      = 174080u;  // 512 B     (256 half; %4096==0 BG0! ends 174,592)
constexpr uint32_t M3_OVMASK0_OFF   = 174592u;  // 512 B     (4,096-bit return mask, disjoint from WH! ends 175,104)
constexpr uint32_t M3_ZMASK_OFF     = 175104u;  // 256 B     (0.0h cmpmask / SelectUniformRet zero-word mask; ends 175,360)
constexpr uint32_t M3_CHKF_OFF      = 176128u;  // 1,024 B   (256 float; %4096==2048 BG1! ends 177,152)
constexpr uint32_t M3_BLK128F_OFF   = 178176u;  // 256 B     (64 float; %4096==0 BG0! ends 178,432)
constexpr uint32_t M3_TILE_H8_OFF   = 180224u;  // 2,560 B   (<= 68 x 16 half vcadd(8) sums; %4096==0 BG0! ends 182,784 < 190,464)
// Inter-wave / Split Scratch (used ONLY between draws, disjoint from [178,432 .. 196,608)!)
constexpr uint32_t M3_SPLIT_UB_OFF  = 139264u;  // 48 x 32 B = 1,536 B during split reduce
constexpr uint32_t M3_WAVE_UB_OFF   = 139264u;  // <= 48 x 512 B = 24,576 B between waves (ends 163,840 < 178,432)
constexpr uint32_t M3_OUTWAVE_UB_OFF= 139264u;  // <= 512 B outgoing wave after draws finish
// Permanent Walk Constants & Outputs ([190,464 .. 196,608) exact!)
constexpr uint32_t M3_CW1H_OFF      = 190464u;  // 2,048 B   (1,024 half hW1; ends 192,512)
constexpr uint32_t M3_TILE_SUMS_OFF = 192512u;  // 2,112 B   (66 x 32 B; ends 194,624)
constexpr uint32_t M3_SEGSUM_L_OFF  = 194624u;  // 288 B     (72 u32; ends 194,912)
constexpr uint32_t M3_SEGSUM_R_OFF  = 194912u;  // 288 B     (72 u32; ends 195,200)
constexpr uint32_t M3_SEGSUM_M_OFF  = 195200u;  // 288 B     (72 u32; ends 195,488)
constexpr uint32_t M3_CWQH_OFF      = 195488u;  // 256 B     (hWQ for set_cmpmask; ends 195,744)
constexpr uint32_t M3_OUT0_OFF      = 195744u;  // 288 B     (<= 36 int64 out slot 0; ends 196,032)
constexpr uint32_t M3_OUT1_OFF      = 196032u;  // 288 B     (<= 36 int64 out slot 1; ends 196,320)
constexpr uint32_t M3_META_SCR_OFF  = 196320u;  // 288 B     (misc 32B-aligned scratch; ends 196,608!)

static_assert(M3_META_SCR_OFF + 288u == 196608u, "MODE 3 v13 UB map must fit in 192 KiB");

// Setup Phase UB Map: MTE2 16 KB clGm -> PIPE_V narrow+OOB+vshl -> 2-half ZERO-ST_B16 ST_B32 seenU32[32,768]!
constexpr uint32_t M3_S_SEENF_OFF      = 0u;       // 131,072 B (32,768 float/u32; ends 131,072)
constexpr uint32_t M3_S_COLDMA_OFF     = 131072u;  // 16,384 B  (2,048 int64 clGm DMA; ends 147,456)
constexpr uint32_t M3_S_TMPF_OFF       = 131072u;  // 8,192 B   (2,048 float OOB+split, reuses dead COLDMA lo)
constexpr uint32_t M3_S_PART_OFF       = 139264u;  // 8,192 B   (2,048 u32 lo/hi partition, reuses dead COLDMA hi!)
constexpr uint32_t M3_S_LO32_OFF       = 147456u;  // 8,192 B   (2,048 u32 lo32; ends 155,648)
constexpr uint32_t M3_S_HI32_OFF       = 155648u;  // 8,192 B   (2,048 u32 hi32; ends 163,840)
constexpr uint32_t M3_S_COL2_OFF       = 163840u;  // 8,192 B   (2,048 u32 col2U32 MTE3; ends 172,032)
constexpr uint32_t M3_S_BM_P0_OFF      = 172032u;  // 8,192 B   (bmOut ping 0; ends 180,224)
constexpr uint32_t M3_S_BM_P1_OFF      = 180224u;  // 8,192 B   (bmOut ping 1; ends 188,416)
constexpr uint32_t M3_S_MA_OFF         = 188416u;  // 256 B     (2,048-bit OOB mask A; ends 188,672)
constexpr uint32_t M3_S_MB_OFF         = 188672u;  // 256 B     (2,048-bit OOB mask B; ends 188,928)
constexpr uint32_t M3_S_MC_OFF         = 188928u;  // 256 B     (2,048-bit OOB mask C; ends 189,184)
constexpr uint32_t M3_S_META_OFF       = 192512u;  // 64 B      (OOB flag; ends 192,576)
constexpr uint32_t M3_S_WREC_OFF       = 192576u;  // 512 B     (Step-0 outgoing WaveRecs; ends 193,088)
// Step-0 buffers run AFTER SetupBmPagesM3 finishes (reuses dead [0 .. 17,408))
constexpr uint32_t M3_S_SEED_OFF       = 0u;       // 1,024 B   (<= 128 int64)
constexpr uint32_t M3_S_RAND_OFF       = 1024u;    // 16,384 B  (<= 128 * 32 * 4 B; ends 17,408)

// Sparse-CSR fastpath scratch (independent path, returns immediately)
constexpr uint32_t M3_SP_SEED_OFF   = 0u;       // 512 B
constexpr uint32_t M3_SP_RAND_OFF   = 512u;     // 8,192 B

struct WaveRec {
    uint32_t w;
    uint32_t prev;
    uint32_t cur;
    uint32_t work;
};
static_assert(sizeof(WaveRec) == 16, "WaveRec must be 16 bytes");

struct SubRangeState {
    uint32_t segLo;
    uint32_t segHi;
    uint32_t ovL;
    uint32_t ovR;
    uint32_t nLT;
    uint32_t nRT;
    uint32_t nMT;
    uint32_t totRetM;
    int64_t  wL;
    int64_t  wM;
    int64_t  wR;
    bool     hasP;
    bool     allOverlap;
};

struct M3Ctx {
    uint32_t nN32;
    uint32_t nE32;
    uint32_t B;
    uint32_t wl;
    uint32_t os;
    uint32_t bmBytes;
    uint32_t numPages;
    uint32_t numL2;
    uint32_t numL3;
    uint32_t slotBytes;
    uint32_t capPerCore;
    uint32_t wsCol2Off;
    uint32_t wsMetaOff;
    uint32_t wsWave0Off;
    uint32_t intWP;
    uint32_t intW1;
    uint32_t intWQ;
    uint32_t w1Shift;
    uint32_t wQShift;
    int32_t  cachedPrev;
    uint16_t wPHalfBits;
    uint16_t w1HalfBits;
    uint16_t wQHalfBits;
    uint16_t pad0;
};

__aicore__ inline uint32_t AlignUp512M3(uint32_t x) {
    return (x + 511u) & ~511u;
}

__aicore__ inline uint32_t GetValidRangeM3(
    const __gm__ int64_t *rpGm, uint32_t node, uint32_t nN32, uint32_t nE32, uint32_t &outStart) {
    if (node >= nN32) {
        outStart = 0u;
        return 0u;
    }
    const int64_t st = rpGm[node];
    int64_t en = rpGm[node + 1u];
    if (static_cast<uint64_t>(st) >= static_cast<uint64_t>(nE32)) {
        outStart = 0u;
        return 0u;
    }
    if (en > static_cast<int64_t>(nE32)) en = static_cast<int64_t>(nE32);
    if (en <= st) {
        outStart = 0u;
        return 0u;
    }
    outStart = static_cast<uint32_t>(st);
    return static_cast<uint32_t>(en - st);
}

// Calibrated Work Model (col2U32 + SHIFT=12 + wide PIPE_V pre-filter)
__aicore__ inline void ComputeWorkPartsM3(
    const __gm__ int64_t *rpGm, uint32_t prevU, uint32_t cs, uint32_t cDeg,
    uint32_t nN32, uint32_t nE32, uint32_t numPages,
    uint32_t &outBwCost, uint32_t &outScanCost) {
    uint32_t ps = 0u;
    const uint32_t pDeg = GetValidRangeM3(rpGm, prevU, nN32, nE32, ps);
    if (pDeg == 0u) {
        outBwCost = 256u;
        outScanCost = (cDeg >> 1u) + 256u;
        return;
    }
    const uint32_t ce = cs + cDeg;
    const uint32_t pe = ps + pDeg;
    const uint32_t tL = (cs > ps) ? cs : ps;
    const uint32_t tR = (ce < pe) ? ce : pe;
    const uint32_t ov = (tR > tL && (tR - tL) >= 256u) ? (tR - tL) : 0u;
    const uint32_t ext = cDeg - ov;
    if (ext == 0u) {
        outBwCost = 256u;
        outScanCost = (ov >> 1u) + 256u;
        return;
    }
    const uint32_t t0 = (ps + M3_PAGE_SIZE - 1u) >> M3_PAGE_SHIFT;
    uint32_t t1 = pe >> M3_PAGE_SHIFT;
    if (t1 > numPages) t1 = numPages;
    uint32_t totFr = pDeg;
    uint32_t nIntP = 0u;
    if (t0 < t1) {
        nIntP = t1 - t0;
        totFr = ((t0 << M3_PAGE_SHIFT) - ps) + (pe - (t1 << M3_PAGE_SHIFT));
    }
    // Calibrated for SHIFT=11 + L2/L3 Hierarchical Super-Pages + BG1 2-acc vor + PIPE_V fringe pre-filter
    const uint32_t frCost = (nIntP >= 2u) ? (totFr >> 1u) : (totFr * 2u);
    outBwCost = (nIntP << 9u) + frCost + 4096u;
    outScanCost = (ext << 1u) + (ov >> 1u);
}

__aicore__ inline uint32_t ComputeEffWorkM3(
    const __gm__ int64_t *rpGm, uint32_t prevU, uint32_t cs, uint32_t cDeg,
    uint32_t nN32, uint32_t nE32, uint32_t numPages) {
    uint32_t bw = 0u, sc = 0u;
    ComputeWorkPartsM3(rpGm, prevU, cs, cDeg, nN32, nE32, numPages, bw, sc);
    return bw + sc;
}

__aicore__ inline void VectorDupHalfM3(__ubuf__ half *dst, half val, uint32_t reps128) {
    RawMaskFull();
    uint32_t off = 0u;
    while (off < reps128) {
        uint32_t chunk = reps128 - off;
        if (chunk > 252u) chunk = 252u;
        vector_dup(dst + (off << 7u), val, static_cast<uint8_t>(chunk), 1, 1, 8, 0);
        off += chunk;
    }
}

__aicore__ inline void VectorDupFloatM3(__ubuf__ float *dst, float val, uint32_t reps64) {
    RawMaskFull();
    uint32_t off = 0u;
    while (off < reps64) {
        uint32_t chunk = reps64 - off;
        if (chunk > 240u) chunk = 240u;
        vector_dup(dst + (off << 6u), val, static_cast<uint8_t>(chunk), 1, 1, 8, 0);
        off += chunk;
    }
}

__aicore__ inline void VcmpNeZeroFloatM3(__ubuf__ uint8_t *dstMask, __ubuf__ float *src, uint32_t reps64) {
    RawMaskFull();
    float fZero = 0.0f;
    uint32_t off = 0u;
    while (off < reps64) {
        uint32_t chunk = reps64 - off;
        if (chunk > 192u) chunk = 192u;
        vcmpvs_ne(dstMask + (off << 3u), src + (off << 6u), fZero, static_cast<uint8_t>(chunk), 1, 1, 8, 8);
        off += chunk;
    }
}

// Zero [span .. al128) in uint32_t col2 buffer on PIPE_V so vgather NEVER reads stale/OOB offsets!
__aicore__ inline void ZeroCol2TailPipeVM3(__ubuf__ uint32_t *col2Ub, uint32_t span, uint32_t al128) {
    if (span >= al128) return;
    uint32_t bStart = span >> 6u;
    const uint32_t bEnd = al128 >> 6u;
    const uint32_t rem = span & 63u;
    if (rem > 0u) {
        set_vector_mask(0ULL, ~((1ULL << rem) - 1ULL));
        vector_dup(col2Ub + (bStart << 6u), 0u, 1, 1, 1, 8, 0);
        RawMaskFull();
        ++bStart;
    }
    if (bStart < bEnd) {
        vector_dup(col2Ub + (bStart << 6u), 0u, static_cast<uint8_t>(bEnd - bStart), 1, 1, 8, 0);
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void VcmpNeZeroHalfM3(__ubuf__ uint8_t *dstMask, __ubuf__ half *src, uint32_t reps128) {
    RawMaskFull();
    half hZero = HalfFromU16(0u);
    uint32_t off = 0u;
    while (off < reps128) {
        uint32_t chunk = reps128 - off;
        if (chunk > 192u) chunk = 192u;
        vcmpvs_ne(dstMask + (off << 4u), src + (off << 7u), hZero, static_cast<uint8_t>(chunk), 1, 1, 8, 8);
        off += chunk;
    }
}

// ============================================================================
// SetupBmPagesM3 (v20): SHIFT=11 (2,048 edges/page) + 1-Pass seenU16 (proven fastest on 910B2!)
// ============================================================================
__aicore__ __attribute__((noinline)) void SetupBmPagesM3(
    const __gm__ int64_t *clGm, __gm__ uint8_t *wsGm,
    const M3Ctx &ctx, uint32_t coreIdx, uint32_t numCores) {
    const uint32_t nN32 = ctx.nN32;
    const uint32_t nE32 = ctx.nE32;
    const uint32_t bmBytes = ctx.bmBytes;
    const uint16_t bmBlks = static_cast<uint16_t>(bmBytes >> 5u);
    const uint32_t nNReps128 = (nN32 + 127u) >> 7u;
    const uint32_t numPages = ctx.numPages;
    const uint32_t tailStart = numPages << M3_PAGE_SHIFT;
    const uint32_t tailLen = nE32 - tailStart;
    const uint64_t uN = static_cast<uint64_t>(nN32);
    __gm__ uint32_t *col2Gm = reinterpret_cast<__gm__ uint32_t *>(wsGm + ctx.wsCol2Off);

    const uint32_t qP = numPages / numCores;
    const uint32_t rP = numPages % numCores;
    const uint32_t pStart = coreIdx * qP + ((coreIdx < rP) ? coreIdx : rP);
    const uint32_t pCnt   = qP + ((coreIdx < rP) ? 1u : 0u);
    const uint32_t pEnd   = pStart + pCnt;

    half hZero = HalfFromU16(0u);
    float fZero = 0.0f;
    float fN = static_cast<float>(static_cast<int32_t>(nN32));
    int32_t c0 = 0;
    const uint16_t oneH16 = 0x3C00u; // 1.0h
    uint32_t myOob = 0u;

    VectorDupHalfM3(UbPtr<half>(M3_S_BM_P0_OFF), hZero, 64u);
    if (pCnt > 1u) VectorDupHalfM3(UbPtr<half>(M3_S_BM_P1_OFF), hZero, 64u);
    PipeBarrier<PIPE_V>();

    if (pCnt > 0u) {
        uint32_t slot = 0u;
        uint32_t pendBm = 0u;
        bool col2Pend = false;
        __ubuf__ uint16_t * __restrict__ seenU16 = UbPtr<uint16_t>(M3_S_SEENF_OFF);

        for (uint32_t p = pStart; p < pEnd; ++p) {
            const uint32_t edgeBase = p << M3_PAGE_SHIFT;
            const uint32_t curBmOff = (slot == 0u) ? M3_S_BM_P0_OFF : M3_S_BM_P1_OFF;

            RawGmToUb(M3_S_COLDMA_OFF, clGm + edgeBase, M3_PAGE_SIZE);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

            VectorDupHalfM3(UbPtr<half>(M3_S_SEENF_OFF), hZero, nNReps128);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            GatherMaskPat1NoWaitU32(UbPtr<uint32_t>(M3_S_LO32_OFF),         UbPtr<uint32_t>(M3_S_COLDMA_OFF),         2048u);
            GatherMaskPat2NoWaitU32(UbPtr<uint32_t>(M3_S_HI32_OFF),         UbPtr<uint32_t>(M3_S_COLDMA_OFF),         2048u);
            GatherMaskPat1NoWaitU32(UbPtr<uint32_t>(M3_S_LO32_OFF) + 1024u, UbPtr<uint32_t>(M3_S_COLDMA_OFF) + 2048u, 2048u);
            GatherMaskPat2NoWaitU32(UbPtr<uint32_t>(M3_S_HI32_OFF) + 1024u, UbPtr<uint32_t>(M3_S_COLDMA_OFF) + 2048u, 2048u);
            PipeBarrier<PIPE_V>();

            if (col2Pend) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                col2Pend = false;
            }
            RawMaskFull();
            vshl(UbPtr<uint32_t>(M3_S_COL2_OFF), UbPtr<uint32_t>(M3_S_LO32_OFF), 1u, 32, 1, 1, 8, 8);
            vconv_s322f32(UbPtr<float>(M3_S_TMPF_OFF), UbPtr<int32_t>(M3_S_LO32_OFF), 32, 1, 1, 8, 8);
            vcmpvs_eq(UbPtr<uint8_t>(M3_S_MC_OFF), UbPtr<int32_t>(M3_S_HI32_OFF), c0, 32, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();

            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            copy_ubuf_to_gm(
                reinterpret_cast<__gm__ void *>(col2Gm + edgeBase),
                UbPtr<void>(M3_S_COL2_OFF), 0, 1, 256u, 0, 0);
            if (p + 1u < pEnd) {
                SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                col2Pend = true;
            }

            vcmpvs_ge(UbPtr<uint8_t>(M3_S_MA_OFF), UbPtr<float>(M3_S_TMPF_OFF), fZero, 32, 1, 1, 8, 8);
            vcmpvs_lt(UbPtr<uint8_t>(M3_S_MB_OFF), UbPtr<float>(M3_S_TMPF_OFF), fN, 32, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vand(UbPtr<uint16_t>(M3_S_MA_OFF), UbPtr<uint16_t>(M3_S_MA_OFF), UbPtr<uint16_t>(M3_S_MB_OFF), 1, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vand(UbPtr<uint16_t>(M3_S_MA_OFF), UbPtr<uint16_t>(M3_S_MA_OFF), UbPtr<uint16_t>(M3_S_MC_OFF), 1, 1, 1, 1, 8, 8, 8);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);

            const __ubuf__ uint64_t *mA64 = UbPtr<uint64_t>(M3_S_MA_OFF);
            uint64_t bad = 0ULL;
            for (uint32_t wi = 0u; wi < 32u; ++wi) bad |= ~mA64[wi];
            if (__builtin_expect(bad != 0ULL, 0)) {
                myOob = 1u;
                break;
            }

            const __ubuf__ uint64_t * __restrict__ lo64 = UbPtr<uint64_t>(M3_S_LO32_OFF);
            #pragma clang loop unroll(disable)
            for (uint32_t q = 0u; q < 1024u; q += 4u) {
                const uint64_t a0 = lo64[q], a1 = lo64[q + 1u], a2 = lo64[q + 2u], a3 = lo64[q + 3u];
                seenU16[static_cast<uint32_t>(a0)]        = oneH16;
                seenU16[static_cast<uint32_t>(a0 >> 32u)] = oneH16;
                seenU16[static_cast<uint32_t>(a1)]        = oneH16;
                seenU16[static_cast<uint32_t>(a1 >> 32u)] = oneH16;
                seenU16[static_cast<uint32_t>(a2)]        = oneH16;
                seenU16[static_cast<uint32_t>(a2 >> 32u)] = oneH16;
                seenU16[static_cast<uint32_t>(a3)]        = oneH16;
                seenU16[static_cast<uint32_t>(a3 >> 32u)] = oneH16;
            }
            if ((pendBm & (1u << slot)) != 0u) {
                if (slot == 0u) WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                else            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                pendBm &= ~(1u << slot);
            }
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            VcmpNeZeroHalfM3(UbPtr<uint8_t>(curBmOff), UbPtr<half>(M3_S_SEENF_OFF), nNReps128);

            if (slot == 0u) { SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0); }
            else            { SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1); }
            copy_ubuf_to_gm(
                reinterpret_cast<__gm__ void *>(wsGm + p * bmBytes),
                UbPtr<void>(curBmOff), 0, 1, bmBlks, 0, 0);
            if (p + 2u < pEnd) {
                if (slot == 0u) SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                else            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                pendBm |= (1u << slot);
            }
            if (p + 1u < pEnd) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }
            slot ^= 1u;
        }

        if (col2Pend) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        if ((pendBm & 1u) != 0u) WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        if ((pendBm & 2u) != 0u) WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }

    // All cores cooperatively pack tail edges [tailStart, nE32) in 32B-aligned 8-u32 slices!
    if (tailLen > 0u && myOob == 0u) {
        const uint32_t nChunks = (tailLen + 7u) >> 3u;
        const uint32_t qC = nChunks / numCores;
        const uint32_t rC = nChunks % numCores;
        const uint32_t ch0 = coreIdx * qC + ((coreIdx < rC) ? coreIdx : rC);
        const uint32_t chN = qC + ((coreIdx < rC) ? 1u : 0u);
        if (chN > 0u) {
            const uint32_t myE0 = tailStart + (ch0 << 3u);
            uint32_t myE1 = tailStart + ((ch0 + chN) << 3u);
            if (myE1 > nE32) myE1 = nE32;
            __ubuf__ uint32_t *tOut = UbPtr<uint32_t>(M3_S_COL2_OFF);
            for (uint32_t base = myE0; base < myE1; base += 1024u) {
                uint32_t cnt = myE1 - base;
                if (cnt > 1024u) cnt = 1024u;
                RawGmToUb(M3_S_COLDMA_OFF, clGm + base, cnt);
                SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                const __ubuf__ int64_t *cIn = UbPtr<int64_t>(M3_S_COLDMA_OFF);
                for (uint32_t i = 0u; i < cnt; ++i) {
                    const uint64_t x = static_cast<uint64_t>(cIn[i]);
                    if (__builtin_expect(x >= uN, 0)) { myOob = 1u; break; }
                    tOut[i] = static_cast<uint32_t>(x) << 1u;
                }
                if (myOob != 0u) break;
                const uint32_t padCnt = (cnt + 7u) & ~7u;
                for (uint32_t i = cnt; i < padCnt; ++i) tOut[i] = 0u;
                SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
                copy_ubuf_to_gm(
                    reinterpret_cast<__gm__ void *>(col2Gm + base),
                    UbPtr<void>(M3_S_COL2_OFF), 0, 1, static_cast<uint16_t>(padCnt >> 3u), 0, 0);
                if (base + 1024u < myE1) {
                    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
                }
            }
        }
    }

    UbPtr<uint32_t>(M3_S_META_OFF)[0] = myOob;
    SetFlag<HardEvent::S_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
    copy_ubuf_to_gm(
        reinterpret_cast<__gm__ void *>(wsGm + ctx.wsMetaOff + (coreIdx << 5u)),
        UbPtr<void>(M3_S_META_OFF), 0, 1, 1, 0, 0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
}

// ============================================================================
// BuildWeightM3 (v15): vsel-First + PIPE_V Pre-Filter (>=4 intP) + UB-DMA Fallback!
//   - Interior pages [t0..t1) -> ping-pong vor -> single vsel into M3_WLUT_OFF
//   - Fringe >= 128 & nIntPages >= 4: MTE2 col2 -> vgather WLUT -> vcmpvs_eq(hWQ) ->
//     vreducev2 compacts ONLY the ~19% uncovered edges -> 5x fewer UB scalar writes!
//   - Small fringe / <4 intP: MTE2 col2 into UB -> zero GM scalar loads!
// ============================================================================
__aicore__ __attribute__((noinline)) void BuildWeightM3(
    const __gm__ uint32_t *col2Gm, const __gm__ uint8_t *wsGm,
    M3Ctx &ctx, uint32_t prevU, uint32_t ps, uint32_t pe) {
    const uint32_t nN32 = ctx.nN32;
    const uint32_t bmBytes = ctx.bmBytes;
    const uint16_t bmBlks = static_cast<uint16_t>(bmBytes >> 5u);
    const uint8_t bmReps128 = static_cast<uint8_t>(bmBytes >> 8u);
    const uint32_t nNAl128 = (nN32 + 127u) & ~127u;
    const uint32_t nNAl1024 = (nN32 + 1023u) & ~1023u;
    half hW1 = HalfFromU16(ctx.w1HalfBits);
    half hWQ = HalfFromU16(ctx.wQHalfBits);
    half hWP = HalfFromU16(ctx.wPHalfBits);

    const uint32_t t0 = (ps + M3_PAGE_SIZE - 1u) >> M3_PAGE_SHIFT;
    uint32_t t1 = pe >> M3_PAGE_SHIFT;
    if (t1 > ctx.numPages) t1 = ctx.numPages;
    const bool hasPages = (t0 < t1 && ctx.numPages > 0u);
    const uint32_t nIntPages = hasPages ? (t1 - t0) : 0u;

    const uint32_t lEnd   = hasPages ? (t0 << M3_PAGE_SHIFT) : pe;
    const uint32_t rStart = hasPages ? (t1 << M3_PAGE_SHIFT) : pe;
    const uint32_t lLen   = (lEnd > ps) ? (lEnd - ps) : 0u;
    const uint32_t rLen   = (pe > rStart) ? (pe - rStart) : 0u;
    const uint32_t totFr  = lLen + rLen;

    if (hasPages) {
        uint16_t pageList[40];
        uint32_t nPages = 0u;
        uint32_t cur = t0;
        while (cur < t1 && (cur & 7u) != 0u) {
            pageList[nPages++] = static_cast<uint16_t>(cur);
            ++cur;
        }
        while (cur + 8u <= t1) {
            pageList[nPages++] = static_cast<uint16_t>(ctx.numPages + (cur >> 3u));
            cur += 8u;
        }
        while (cur < t1) {
            pageList[nPages++] = static_cast<uint16_t>(cur);
            ++cur;
        }

        copy_gm_to_ubuf(
            UbPtr<void>(M3_INP_BM_OFF),
            const_cast<__gm__ void *>(reinterpret_cast<const __gm__ void *>(wsGm + static_cast<uint32_t>(pageList[0]) * bmBytes)),
            0, 1, bmBlks, 0, 0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        if (nPages == 2u) {
            copy_gm_to_ubuf(
                UbPtr<void>(M3_BM_PING0_OFF),
                const_cast<__gm__ void *>(reinterpret_cast<const __gm__ void *>(wsGm + static_cast<uint32_t>(pageList[1]) * bmBytes)),
                0, 1, bmBlks, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            RawMaskFull();
            vor(UbPtr<uint16_t>(M3_INP_BM_OFF), UbPtr<uint16_t>(M3_INP_BM_OFF),
                UbPtr<uint16_t>(M3_BM_PING0_OFF), bmReps128, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
        } else if (nPages >= 3u) {
            // 2-Accumulator BG0/BG1 Zero-Conflict vor over Hierarchical L1/L2/L3 pageList!
            copy_gm_to_ubuf(
                UbPtr<void>(M3_INP_BM1_OFF),
                const_cast<__gm__ void *>(reinterpret_cast<const __gm__ void *>(wsGm + static_cast<uint32_t>(pageList[1]) * bmBytes)),
                0, 1, bmBlks, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
            copy_gm_to_ubuf(
                UbPtr<void>(M3_BM_PING0_OFF),
                const_cast<__gm__ void *>(reinterpret_cast<const __gm__ void *>(wsGm + static_cast<uint32_t>(pageList[2]) * bmBytes)),
                0, 1, bmBlks, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);

            RawMaskFull();
            uint32_t slot = 0u;
            for (uint32_t pi = 2u; pi < nPages; ++pi) {
                const uint32_t curBuf = (slot == 0u) ? M3_BM_PING0_OFF : M3_BM_PING1_OFF;
                const uint32_t nxtBuf = (slot == 0u) ? M3_BM_PING1_OFF : M3_BM_PING0_OFF;
                const uint32_t curAcc = (slot == 0u) ? M3_INP_BM_OFF   : M3_INP_BM1_OFF;
                if (pi + 1u < nPages) {
                    if (pi > 2u) {
                        if (slot == 0u) WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                        else            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                    }
                    copy_gm_to_ubuf(
                        UbPtr<void>(nxtBuf),
                        const_cast<__gm__ void *>(reinterpret_cast<const __gm__ void *>(wsGm + static_cast<uint32_t>(pageList[pi + 1u]) * bmBytes)),
                        0, 1, bmBlks, 0, 0);
                    if (slot == 0u) SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                    else            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                }
                if (slot == 0u) WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                else            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                if (slot == 0u && pi > 2u) PipeBarrier<PIPE_V>();
                vor(UbPtr<uint16_t>(curAcc), UbPtr<uint16_t>(curAcc),
                    UbPtr<uint16_t>(curBuf), bmReps128, 1, 1, 1, 8, 8, 8);
                if (pi + 2u < nPages) {
                    if (slot == 0u) SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                    else            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                }
                slot ^= 1u;
            }
            PipeBarrier<PIPE_V>();
            vor(UbPtr<uint16_t>(M3_INP_BM_OFF), UbPtr<uint16_t>(M3_INP_BM_OFF),
                UbPtr<uint16_t>(M3_INP_BM1_OFF), bmReps128, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
        } else {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }

        RawMaskFull();
        set_cmpmask(UbPtr<half>(M3_CWQH_OFF));
        PipeBarrier<PIPE_V>();
        const uint32_t nNReps128 = (nN32 + 127u) >> 7u;
        uint32_t vOff = 0u;
        while (vOff < nNReps128) {
            uint32_t chunk = nNReps128 - vOff;
            if (chunk > 252u) chunk = 252u;
            vsel(UbPtr<half>(M3_WLUT_OFF) + (vOff << 7u),
                 UbPtr<half>(M3_CW1H_OFF),
                 UbPtr<uint8_t>(M3_INP_BM_OFF) + (vOff << 4u),
                 static_cast<uint8_t>(chunk), 1, 1, 1, 8, 0, 8, 1);
            vOff += chunk;
        }
        PipeBarrier<PIPE_V>();
    } else {
        VectorDupHalfM3(UbPtr<half>(M3_WLUT_OFF), hWQ, nNAl128 >> 7u);
        PipeBarrier<PIPE_V>();
    }

    if (totFr > 0u) {
        const uint16_t w1Bits = ctx.w1HalfBits;
        __ubuf__ uint8_t * __restrict__ wLutB = UbPtr<uint8_t>(M3_WLUT_OFF);
        const bool usePipeVFilter = (hasPages && nIntPages >= 2u && totFr >= 128u);

        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

        if (usePipeVFilter) {
            // Ping-pong MTE2 prefetch across all fringe chunks (supports tailLen up to 16+ chunks!)
            uint32_t chDma0[16], chLead[16], chSpan[16];
            uint32_t nCh = 0u;
            for (uint32_t fi = 0u; fi < 2u; ++fi) {
                uint32_t pos = (fi == 0u) ? ps : rStart;
                const uint32_t fLen = (fi == 0u) ? lLen : rLen;
                const uint32_t fEnd = pos + fLen;
                while (pos < fEnd && nCh < 16u) {
                    const uint32_t dma0 = pos & ~7u;
                    const uint32_t lead = pos & 7u;
                    uint32_t cnt = fEnd - pos;
                    if (cnt > 2040u) cnt = 2040u;
                    chDma0[nCh] = dma0;
                    chLead[nCh] = lead;
                    chSpan[nCh] = lead + cnt;
                    ++nCh;
                    pos += cnt;
                }
            }
            copy_gm_to_ubuf(
                UbPtr<void>(M3_COL2_P0_OFF),
                const_cast<__gm__ void *>(reinterpret_cast<const __gm__ void *>(col2Gm + chDma0[0])),
                0, 1, static_cast<uint16_t>((chSpan[0] + 7u) >> 3u), 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

            bool needSV = false;
            uint32_t slot = 0u;
            for (uint32_t ci = 0u; ci < nCh; ++ci) {
                const uint32_t curOff = (slot == 0u) ? M3_COL2_P0_OFF : M3_FR_COL2_P1_OFF;
                const uint32_t nxtOff = (slot == 0u) ? M3_FR_COL2_P1_OFF : M3_COL2_P0_OFF;
                if (ci + 1u < nCh) {
                    if (ci > 0u) {
                        if (slot == 0u) WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                        else            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    }
                    copy_gm_to_ubuf(
                        UbPtr<void>(nxtOff),
                        const_cast<__gm__ void *>(reinterpret_cast<const __gm__ void *>(col2Gm + chDma0[ci + 1u])),
                        0, 1, static_cast<uint16_t>((chSpan[ci + 1u] + 7u) >> 3u), 0, 0);
                    if (slot == 0u) SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                    else            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                }
                if (needSV) {
                    SetFlag<HardEvent::S_V>(EVENT_ID0);
                    WaitFlag<HardEvent::S_V>(EVENT_ID0);
                    needSV = false;
                }
                if (slot == 0u) WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                else            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

                const uint32_t lead = chLead[ci];
                const uint32_t span = chSpan[ci];
                const uint32_t nB128 = (span + 127u) >> 7u;
                const uint32_t al128 = nB128 << 7u;

                RawMaskFull();
                if (__builtin_expect(span < al128, 0)) {
                    ZeroCol2TailPipeVM3(UbPtr<uint32_t>(curOff), span, al128);
                }
                vgather(UbPtr<uint16_t>(M3_FR_WH_OFF), UbPtr<uint32_t>(curOff),
                        M3_WLUT_OFF, 8, static_cast<uint8_t>(nB128));
                PipeBarrier<PIPE_V>();

                if (lead > 0u) {
                    set_vector_mask(0ULL, (1ULL << lead) - 1ULL);
                    vector_dup(UbPtr<half>(M3_FR_WH_OFF), hW1, 1, 1, 1, 8, 0);
                    RawMaskFull();
                    PipeBarrier<PIPE_V>();
                }
                if (span < al128) {
                    const uint32_t tb = nB128 - 1u;
                    const uint32_t v = span - (tb << 7u);
                    const uint64_t m0 = (v >= 64u) ? 0ULL : ~((1ULL << v) - 1ULL);
                    const uint64_t m1 = (v >= 64u) ? ~((1ULL << (v - 64u)) - 1ULL) : ~0ULL;
                    set_vector_mask(m1, m0);
                    vector_dup(UbPtr<half>(M3_FR_WH_OFF) + (tb << 7u), hW1, 1, 1, 1, 8, 0);
                    RawMaskFull();
                    PipeBarrier<PIPE_V>();
                }

                vcmpvs_eq(UbPtr<uint8_t>(M3_FR_MASK_OFF), UbPtr<half>(M3_FR_WH_OFF),
                          hWQ, static_cast<uint8_t>(nB128), 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
                const uint32_t nSurv = GatherMaskCntU32(
                    UbPtr<uint32_t>(M3_FR_COMP_OFF), UbPtr<uint32_t>(curOff),
                    UbPtr<uint32_t>(M3_FR_MASK_OFF), al128);
                if (ci + 2u < nCh) {
                    if (slot == 0u) SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    else            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                }

                if (nSurv > 0u) {
                    const __ubuf__ uint64_t * __restrict__ c64 = UbPtr<uint64_t>(M3_FR_COMP_OFF);
                    const __ubuf__ uint32_t * __restrict__ c32 = UbPtr<uint32_t>(M3_FR_COMP_OFF);
                    const uint32_t qEnd = nSurv >> 1u;
                    uint32_t q = 0u;
                    #pragma clang loop unroll(disable)
                    for (; q + 3u < qEnd; q += 4u) {
                        const uint64_t a0 = c64[q], a1 = c64[q + 1u], a2 = c64[q + 2u], a3 = c64[q + 3u];
                        *reinterpret_cast<__ubuf__ uint16_t *>(wLutB + static_cast<uint32_t>(a0))        = w1Bits;
                        *reinterpret_cast<__ubuf__ uint16_t *>(wLutB + static_cast<uint32_t>(a0 >> 32u)) = w1Bits;
                        *reinterpret_cast<__ubuf__ uint16_t *>(wLutB + static_cast<uint32_t>(a1))        = w1Bits;
                        *reinterpret_cast<__ubuf__ uint16_t *>(wLutB + static_cast<uint32_t>(a1 >> 32u)) = w1Bits;
                        *reinterpret_cast<__ubuf__ uint16_t *>(wLutB + static_cast<uint32_t>(a2))        = w1Bits;
                        *reinterpret_cast<__ubuf__ uint16_t *>(wLutB + static_cast<uint32_t>(a2 >> 32u)) = w1Bits;
                        *reinterpret_cast<__ubuf__ uint16_t *>(wLutB + static_cast<uint32_t>(a3))        = w1Bits;
                        *reinterpret_cast<__ubuf__ uint16_t *>(wLutB + static_cast<uint32_t>(a3 >> 32u)) = w1Bits;
                    }
                    for (uint32_t k = q << 1u; k < nSurv; ++k) {
                        *reinterpret_cast<__ubuf__ uint16_t *>(wLutB + c32[k]) = w1Bits;
                    }
                    needSV = true;
                }
                slot ^= 1u;
            }
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            if (prevU < nN32) {
                if (!needSV) {
                    SetFlag<HardEvent::V_S>(EVENT_ID0);
                    WaitFlag<HardEvent::V_S>(EVENT_ID0);
                }
                UbPtr<uint16_t>(M3_WLUT_OFF)[prevU] = ctx.wPHalfBits;
                needSV = true;
            }
            if (needSV) {
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
            }
        } else {
            // Fast UB-DMA burst + unrolled UB scatter (ZERO GM scalar loads!)
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            for (uint32_t fi = 0u; fi < 2u; ++fi) {
                uint32_t pos = (fi == 0u) ? ps : rStart;
                const uint32_t fLen = (fi == 0u) ? lLen : rLen;
                if (fLen == 0u) continue;
                const uint32_t fEnd = pos + fLen;
                while (pos < fEnd) {
                    const uint32_t dma0 = pos & ~7u;
                    const uint32_t lead = pos & 7u;
                    uint32_t cnt = fEnd - pos;
                    if (cnt > 2040u) cnt = 2040u;
                    const uint32_t span = lead + cnt;
                    copy_gm_to_ubuf(
                        UbPtr<void>(M3_COL2_P0_OFF),
                        const_cast<__gm__ void *>(reinterpret_cast<const __gm__ void *>(col2Gm + dma0)),
                        0, 1, static_cast<uint16_t>((span + 7u) >> 3u), 0, 0);
                    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                    const __ubuf__ uint32_t * __restrict__ c32 = UbPtr<uint32_t>(M3_COL2_P0_OFF);
                    uint32_t k = lead;
                    if ((k & 1u) != 0u && k < span) {
                        *reinterpret_cast<__ubuf__ uint16_t *>(wLutB + c32[k]) = w1Bits;
                        ++k;
                    }
                    const __ubuf__ uint64_t * __restrict__ c64 = UbPtr<uint64_t>(M3_COL2_P0_OFF);
                    uint32_t q = k >> 1u;
                    const uint32_t qEnd = span >> 1u;
                    #pragma clang loop unroll(disable)
                    for (; q + 3u < qEnd; q += 4u) {
                        const uint64_t a0 = c64[q], a1 = c64[q + 1u], a2 = c64[q + 2u], a3 = c64[q + 3u];
                        *reinterpret_cast<__ubuf__ uint16_t *>(wLutB + static_cast<uint32_t>(a0))        = w1Bits;
                        *reinterpret_cast<__ubuf__ uint16_t *>(wLutB + static_cast<uint32_t>(a0 >> 32u)) = w1Bits;
                        *reinterpret_cast<__ubuf__ uint16_t *>(wLutB + static_cast<uint32_t>(a1))        = w1Bits;
                        *reinterpret_cast<__ubuf__ uint16_t *>(wLutB + static_cast<uint32_t>(a1 >> 32u)) = w1Bits;
                        *reinterpret_cast<__ubuf__ uint16_t *>(wLutB + static_cast<uint32_t>(a2))        = w1Bits;
                        *reinterpret_cast<__ubuf__ uint16_t *>(wLutB + static_cast<uint32_t>(a2 >> 32u)) = w1Bits;
                        *reinterpret_cast<__ubuf__ uint16_t *>(wLutB + static_cast<uint32_t>(a3))        = w1Bits;
                        *reinterpret_cast<__ubuf__ uint16_t *>(wLutB + static_cast<uint32_t>(a3 >> 32u)) = w1Bits;
                    }
                    for (uint32_t remK = q << 1u; remK < span; ++remK) {
                        *reinterpret_cast<__ubuf__ uint16_t *>(wLutB + c32[remK]) = w1Bits;
                    }
                    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
                    pos += cnt;
                }
            }
            if (prevU < nN32) {
                UbPtr<uint16_t>(M3_WLUT_OFF)[prevU] = ctx.wPHalfBits;
            }
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        }
    } else {
        if (prevU < nN32) {
            set_vector_mask(0ULL, 1ULL << (prevU & 15u));
            vector_dup(UbPtr<half>(M3_WLUT_OFF) + (prevU & ~15u), hWP, 1, 1, 1, 8, 0);
            RawMaskFull();
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }

    ctx.cachedPrev = static_cast<int32_t>(prevU);
}

// ============================================================================
// ScanExtSegPipeVM3: Direct col2U32 4,096-Edge Ping-Pong vgather + 1-level vcadd!
// ============================================================================
__aicore__ __attribute__((noinline)) int64_t ScanExtSegPipeVM3(
    const __gm__ uint32_t *col2Gm, uint32_t segLo, uint32_t segHi,
    bool useVcadd, __ubuf__ uint32_t *dstSumsU32, uint32_t &outNTiles) {
    if (segHi <= segLo) { outNTiles = 0u; return 0; }
    const uint32_t dma0 = segLo & ~7u;
    const uint32_t lead0 = segLo & 7u;
    const uint32_t totSpan = segHi - dma0;
    const uint32_t nTiles = (totSpan + M3_SCAN_TILE - 1u) >> 12u;
    outNTiles = nTiles;

    half hZero = HalfFromU16(0u);
    float fZero = 0.0f;

    uint32_t span0 = (totSpan > M3_SCAN_TILE) ? M3_SCAN_TILE : totSpan;
    copy_gm_to_ubuf(
        UbPtr<void>(M3_COL2_P0_OFF),
        const_cast<__gm__ void *>(reinterpret_cast<const __gm__ void *>(col2Gm + dma0)),
        0, 1, static_cast<uint16_t>((span0 + 7u) >> 3u), 0, 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    const uint32_t nGroups64 = (nTiles + 3u) >> 2u;
    if (useVcadd) {
        // Zero M3_TILE_H8_OFF overlapped with Tile-0 MTE2 load (16 halves/tile, upper 8 stay 0!)
        const uint32_t zReps128 = (nGroups64 + 1u) >> 1u;
        RawMaskFull();
        vector_dup(UbPtr<half>(M3_TILE_H8_OFF), hZero, static_cast<uint8_t>(zReps128), 1, 1, 8, 0);
        PipeBarrier<PIPE_V>();
    }

    uint32_t slot = 0u;
    for (uint32_t t = 0u; t < nTiles; ++t) {
        const uint32_t off = t << 12u;
        uint32_t span = totSpan - off;
        if (span > M3_SCAN_TILE) span = M3_SCAN_TILE;
        const uint32_t curColOff = (slot == 0u) ? M3_COL2_P0_OFF : M3_COL2_P1_OFF;
        const uint32_t nxtColOff = (slot == 0u) ? M3_COL2_P1_OFF : M3_COL2_P0_OFF;

        if (t + 1u < nTiles) {
            if (t > 0u) {
                if (slot == 0u) WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                else            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }
            const uint32_t nxtOff = (t + 1u) << 12u;
            uint32_t nxtSpan = totSpan - nxtOff;
            if (nxtSpan > M3_SCAN_TILE) nxtSpan = M3_SCAN_TILE;
            copy_gm_to_ubuf(
                UbPtr<void>(nxtColOff),
                const_cast<__gm__ void *>(reinterpret_cast<const __gm__ void *>(col2Gm + dma0 + nxtOff)),
                0, 1, static_cast<uint16_t>((nxtSpan + 7u) >> 3u), 0, 0);
            if (slot == 0u) SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            else            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }

        if (slot == 0u) WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        else            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

        const uint32_t nB128 = (span + 127u) >> 7u;
        const uint32_t al128 = nB128 << 7u;

        RawMaskFull();
        if (__builtin_expect(span < al128, 0)) {
            ZeroCol2TailPipeVM3(UbPtr<uint32_t>(curColOff), span, al128);
        }
        vgather(UbPtr<uint16_t>(M3_WH_OFF), UbPtr<uint32_t>(curColOff),
                M3_WLUT_OFF, 8, static_cast<uint8_t>(nB128));
        if (t + 2u < nTiles) {
            if (slot == 0u) SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            else            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        }
        PipeBarrier<PIPE_V>();

        if (t == 0u && lead0 > 0u) {
            set_vector_mask(0ULL, (1ULL << lead0) - 1ULL);
            vector_dup(UbPtr<half>(M3_WH_OFF), hZero, 1, 1, 1, 8, 0);
            RawMaskFull();
            PipeBarrier<PIPE_V>();
        }
        if (span < al128) {
            const uint32_t tb = nB128 - 1u;
            const uint32_t v = span - (tb << 7u);
            const uint64_t m0 = (v >= 64u) ? 0ULL : ~((1ULL << v) - 1ULL);
            const uint64_t m1 = (v >= 64u) ? ~((1ULL << (v - 64u)) - 1ULL) : ~0ULL;
            set_vector_mask(m1, m0);
            vector_dup(UbPtr<half>(M3_WH_OFF) + (tb << 7u), hZero, 1, 1, 1, 8, 0);
            RawMaskFull();
            PipeBarrier<PIPE_V>();
        }

        // BG-alternating vertical vadd fold:
        //   - useVcadd (maxW <= 4, 100% of official (0.5,2.0)/(2.0,0.5)): ONLY 3 PipeBarriers!
        //     32 -> 16 -> 8 blocks (4*4*128 = 2048 exact FP16!) + 8-rep vcadd -> batched vconv+vcgadd!
        //   - general (maxW <= 64): full 32 -> 1 fold + 1-rep FP32 vcadd!
        __ubuf__ half *wh = UbPtr<half>(M3_WH_OFF);
        if (nB128 < 32u) {
            vector_dup(wh + (nB128 << 7u), hZero, static_cast<uint8_t>(32u - nB128), 1, 1, 8, 0);
            PipeBarrier<PIPE_V>();
        }
        vadd(wh,         wh,         wh + 1024u, 8, 1, 1, 1, 8, 8, 8);
        vadd(wh + 3072u, wh + 2048u, wh + 3072u, 8, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vadd(wh,         wh,         wh + 3072u, 8, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        if (useVcadd) {
            vcadd(UbPtr<half>(M3_TILE_H8_OFF) + (t << 4u), wh, 8, 1, 1, 8, false);
            PipeBarrier<PIPE_V>();
        } else {
            vadd(wh,         wh,         wh + 512u,  4, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vadd(wh,         wh,         wh + 256u,  2, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vadd(wh,         wh,         wh + 128u,  1, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vconv_f162f32(UbPtr<float>(M3_CHKF_OFF), wh, 2, 1, 1, 8, 4);
            PipeBarrier<PIPE_V>();
            vadd(UbPtr<float>(M3_CHKF_OFF), UbPtr<float>(M3_CHKF_OFF), UbPtr<float>(M3_CHKF_OFF) + 64u, 1, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vcadd(UbPtr<float>(M3_TILE_SUMS_OFF + (t << 5u)), UbPtr<float>(M3_CHKF_OFF), 1, 1, 1, 8, false);
            PipeBarrier<PIPE_V>();
        }

        slot ^= 1u;
    }

    (void)fZero;

    if (useVcadd) {
        RawMaskFull();
        vconv_f162f32(UbPtr<float>(M3_COL2_P0_OFF), UbPtr<half>(M3_TILE_H8_OFF),
                      static_cast<uint8_t>(nGroups64), 1, 1, 8, 4);
        PipeBarrier<PIPE_V>();
        vcgadd(UbPtr<float>(M3_TILE_SUMS_OFF), UbPtr<float>(M3_COL2_P0_OFF),
               static_cast<uint8_t>(nGroups64), 1, 1, 8);
        PipeBarrier<PIPE_V>();
    }

    SetFlag<HardEvent::V_S>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    const __ubuf__ float *tSumsF = UbPtr<float>(M3_TILE_SUMS_OFF);
    int64_t totalW = 0;
    if (useVcadd) {
        for (uint32_t t = 0u; t < nTiles; ++t) {
            const uint32_t sw = static_cast<uint32_t>(static_cast<int32_t>(tSumsF[t << 1u]));
            dstSumsU32[t] = sw;
            totalW += static_cast<int64_t>(sw);
        }
    } else {
        for (uint32_t t = 0u; t < nTiles; ++t) {
            const uint32_t sw = static_cast<uint32_t>(static_cast<int32_t>(tSumsF[t << 3u]));
            dstSumsU32[t] = sw;
            totalW += static_cast<int64_t>(sw);
        }
    }
    return totalW;
}

// ============================================================================
// SelectExtTileM3: 1-Tile 4,096-Edge Direct col2U32 Reload & Exact Selection
// ============================================================================
__aicore__ __attribute__((noinline)) int64_t SelectExtTileM3(
    const __gm__ uint32_t *col2Gm, const M3Ctx &ctx,
    uint32_t segLo, uint32_t segHi, const __ubuf__ uint32_t *tileSumsU32, uint32_t nTiles, int64_t rem) {
    uint32_t winT = nTiles - 1u;
    for (uint32_t t = 0u; t < nTiles; ++t) {
        const int64_t sw = static_cast<int64_t>(tileSumsU32[t]);
        if (rem < sw) { winT = t; break; }
        rem -= sw;
    }
    const uint32_t dma0 = segLo & ~7u;
    const uint32_t lead = (winT == 0u) ? (segLo & 7u) : 0u;
    const uint32_t tStart = dma0 + (winT << 12u);
    uint32_t span = segHi - tStart;
    if (span > M3_SCAN_TILE) span = M3_SCAN_TILE;

    copy_gm_to_ubuf(
        UbPtr<void>(M3_COL2_P0_OFF),
        const_cast<__gm__ void *>(reinterpret_cast<const __gm__ void *>(col2Gm + tStart)),
        0, 1, static_cast<uint16_t>((span + 7u) >> 3u), 0, 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    const uint32_t nB128 = (span + 127u) >> 7u;
    const uint32_t al128 = nB128 << 7u;
    half hZero = HalfFromU16(0u);
    float fZero = 0.0f;

    RawMaskFull();
    if (__builtin_expect(span < al128, 0)) {
        ZeroCol2TailPipeVM3(UbPtr<uint32_t>(M3_COL2_P0_OFF), span, al128);
    }
    vgather(UbPtr<uint16_t>(M3_WH_OFF), UbPtr<uint32_t>(M3_COL2_P0_OFF),
            M3_WLUT_OFF, 8, static_cast<uint8_t>(nB128));
    PipeBarrier<PIPE_V>();
    if (lead > 0u) {
        set_vector_mask(0ULL, (1ULL << lead) - 1ULL);
        vector_dup(UbPtr<half>(M3_WH_OFF), hZero, 1, 1, 1, 8, 0);
        RawMaskFull();
        PipeBarrier<PIPE_V>();
    }
    if (span < al128) {
        const uint32_t tb = nB128 - 1u;
        const uint32_t v = span - (tb << 7u);
        const uint64_t m0 = (v >= 64u) ? 0ULL : ~((1ULL << v) - 1ULL);
        const uint64_t m1 = (v >= 64u) ? ~((1ULL << (v - 64u)) - 1ULL) : ~0ULL;
        set_vector_mask(m1, m0);
        vector_dup(UbPtr<half>(M3_WH_OFF) + (tb << 7u), hZero, 1, 1, 1, 8, 0);
        RawMaskFull();
        PipeBarrier<PIPE_V>();
    }
    if (nB128 < 32u) {
        vector_dup(UbPtr<half>(M3_CHKH_OFF), hZero, 2, 1, 1, 8, 0);
        PipeBarrier<PIPE_V>();
    }
    vcgadd(UbPtr<half>(M3_CHKH_OFF), UbPtr<half>(M3_WH_OFF), static_cast<int32_t>(nB128), 1, 1, 8);
    vector_dup(UbPtr<float>(M3_BLK128F_OFF), fZero, 1, 1, 1, 8, 0);
    PipeBarrier<PIPE_V>();
    vconv_f162f32(UbPtr<float>(M3_CHKF_OFF), UbPtr<half>(M3_CHKH_OFF), 4, 1, 1, 8, 4);
    PipeBarrier<PIPE_V>();
    vcgadd(UbPtr<float>(M3_BLK128F_OFF), UbPtr<float>(M3_CHKF_OFF), 4, 1, 1, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);

    const __ubuf__ float *blk128F = UbPtr<float>(M3_BLK128F_OFF);
    const __ubuf__ float *chkF    = UbPtr<float>(M3_CHKF_OFF);
    const __ubuf__ uint16_t *wU16 = UbPtr<uint16_t>(M3_WH_OFF);
    const __ubuf__ uint32_t *col2 = UbPtr<uint32_t>(M3_COL2_P0_OFF);

    uint32_t winB = nB128 - 1u;
    for (uint32_t b = 0u; b < nB128; ++b) {
        const int64_t bw = static_cast<int64_t>(blk128F[b]);
        if (rem < bw) { winB = b; break; }
        rem -= bw;
    }
    const __ubuf__ float *cPtr = chkF + (winB << 3u);
    uint32_t winG = 7u;
    for (uint32_t g = 0u; g < 8u; ++g) {
        const int64_t gw = static_cast<int64_t>(cPtr[g]);
        if (rem < gw) { winG = g; break; }
        rem -= gw;
    }
    const uint16_t w1B = ctx.w1HalfBits;
    const uint16_t wQB = ctx.wQHalfBits;
    const int64_t w1 = static_cast<int64_t>(ctx.intW1);
    const int64_t wQ = static_cast<int64_t>(ctx.intWQ);
    const int64_t wP = static_cast<int64_t>(ctx.intWP);
    uint32_t eLo = (winB << 7u) + (winG << 4u);
    uint32_t eHi = eLo + 16u;
    if (eLo < lead) eLo = lead;
    if (eHi > span) eHi = span;
    int64_t picked = static_cast<int64_t>(col2[span - 1u] >> 1u);
    for (uint32_t e = eLo; e < eHi; ++e) {
        const uint16_t hb = wU16[e];
        const int64_t ew = (hb == w1B) ? w1 : ((hb == wQB) ? wQ : wP);
        if (rem < ew) { picked = static_cast<int64_t>(col2[e] >> 1u); break; }
        rem -= ew;
    }
    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
    return picked;
}

// ============================================================================
// ScanUniformRetSegPipeVM3: ZERO V_S/S_V Flush PIPE_V vsel + 1-level vcadd!
// ============================================================================
__aicore__ __attribute__((noinline)) uint32_t ScanUniformRetSegPipeVM3(
    const __gm__ uint32_t *col2Gm, uint32_t segLo, uint32_t segHi, uint32_t prevU,
    uint32_t w1Shift, bool useVcadd, __ubuf__ uint32_t *dstCntsU32, uint32_t &outNTiles) {
    if (segHi <= segLo) { outNTiles = 0u; return 0u; }
    const uint32_t dma0 = segLo & ~7u;
    const uint32_t lead0 = segLo & 7u;
    const uint32_t totSpan = segHi - dma0;
    const uint32_t nTiles = (totSpan + M3_UNIF_TILE - 1u) >> 12u;
    outNTiles = nTiles;

    const int32_t prev2I32 = static_cast<int32_t>(prevU << 1u);
    const int32_t bad2I32  = prev2I32 ^ 1;
    half hZero = HalfFromU16(0u);
    float fZero = 0.0f;
    uint16_t z16 = 0u;

    uint32_t span0 = (totSpan > M3_UNIF_TILE) ? M3_UNIF_TILE : totSpan;
    copy_gm_to_ubuf(
        UbPtr<void>(M3_COL2_P0_OFF),
        const_cast<__gm__ void *>(reinterpret_cast<const __gm__ void *>(col2Gm + dma0)),
        0, 1, static_cast<uint16_t>((span0 + 7u) >> 3u), 0, 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    RawMaskFull();
    vector_dup(UbPtr<half>(M3_ZMASK_OFF), hZero, 1, 1, 1, 8, 0);
    PipeBarrier<PIPE_V>();
    set_cmpmask(UbPtr<half>(M3_ZMASK_OFF));
    PipeBarrier<PIPE_V>();

    uint32_t slot = 0u;
    for (uint32_t t = 0u; t < nTiles; ++t) {
        const uint32_t off = t << 12u;
        uint32_t span = totSpan - off;
        if (span > M3_UNIF_TILE) span = M3_UNIF_TILE;
        const uint32_t curColOff = (slot == 0u) ? M3_COL2_P0_OFF : M3_COL2_P1_OFF;
        const uint32_t nxtColOff = (slot == 0u) ? M3_COL2_P1_OFF : M3_COL2_P0_OFF;

        if (t + 1u < nTiles) {
            if (t > 0u) {
                if (slot == 0u) WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                else            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }
            const uint32_t nxtOff = (t + 1u) << 12u;
            uint32_t nxtSpan = totSpan - nxtOff;
            if (nxtSpan > M3_UNIF_TILE) nxtSpan = M3_UNIF_TILE;
            copy_gm_to_ubuf(
                UbPtr<void>(nxtColOff),
                const_cast<__gm__ void *>(reinterpret_cast<const __gm__ void *>(col2Gm + dma0 + nxtOff)),
                0, 1, static_cast<uint16_t>((nxtSpan + 7u) >> 3u), 0, 0);
            if (slot == 0u) SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            else            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }

        if (slot == 0u) WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        else            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

        const uint32_t nB64 = (span + 63u) >> 6u;
        const uint32_t al64 = nB64 << 6u;

        RawMaskFull();
        if (t == 0u && lead0 > 0u) {
            set_vector_mask(0ULL, (1ULL << lead0) - 1ULL);
            vector_dup(UbPtr<int32_t>(curColOff), bad2I32, 1, 1, 1, 8, 0);
        }
        if (span < al64) {
            const uint32_t tb = nB64 - 1u;
            const uint32_t tv = span - (tb << 6u);
            if (t == 0u && lead0 > 0u && tb == 0u) PipeBarrier<PIPE_V>();
            set_vector_mask(0ULL, ~((1ULL << tv) - 1ULL));
            vector_dup(UbPtr<int32_t>(curColOff) + (tb << 6u), bad2I32, 1, 1, 1, 8, 0);
        }
        if ((t == 0u && lead0 > 0u) || span < al64) {
            RawMaskFull();
            PipeBarrier<PIPE_V>();
        }
        if (nB64 < 64u) {
            vector_dup(UbPtr<uint16_t>(M3_OVMASK0_OFF), z16, 2, 1, 1, 8, 0);
            PipeBarrier<PIPE_V>();
        }

        vcmpvs_eq(UbPtr<uint8_t>(M3_OVMASK0_OFF), UbPtr<int32_t>(curColOff), prev2I32,
                  static_cast<uint8_t>(nB64), 1, 1, 8, 8);
        if (t + 2u < nTiles) {
            if (slot == 0u) SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            else            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        }
        PipeBarrier<PIPE_V>();

        vsel(UbPtr<half>(M3_WH_OFF),
             UbPtr<half>(M3_CW1H_OFF),
             UbPtr<uint8_t>(M3_OVMASK0_OFF),
             32, 1, 1, 1, 8, 0, 8, 1);
        PipeBarrier<PIPE_V>();

        __ubuf__ half *wh = UbPtr<half>(M3_WH_OFF);
        vadd(wh,         wh,         wh + 1024u, 8, 1, 1, 1, 8, 8, 8);
        vadd(wh + 3072u, wh + 2048u, wh + 3072u, 8, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vadd(wh,         wh,         wh + 3072u, 8, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vadd(wh,         wh,         wh + 512u,  4, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vadd(wh,         wh,         wh + 256u,  2, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vadd(wh,         wh,         wh + 128u,  1, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vconv_f162f32(UbPtr<float>(M3_CHKF_OFF), wh, 2, 1, 1, 8, 4);
        PipeBarrier<PIPE_V>();
        vadd(UbPtr<float>(M3_CHKF_OFF), UbPtr<float>(M3_CHKF_OFF), UbPtr<float>(M3_CHKF_OFF) + 64u, 1, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vcadd(UbPtr<float>(M3_TILE_SUMS_OFF + (t << 5u)), UbPtr<float>(M3_CHKF_OFF), 1, 1, 1, 8, false);
        PipeBarrier<PIPE_V>();

        slot ^= 1u;
    }

    (void)useVcadd;
    (void)fZero;

    SetFlag<HardEvent::V_S>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);

    const __ubuf__ float *tSumsF = UbPtr<float>(M3_TILE_SUMS_OFF);
    uint32_t totalRet = 0u;
    for (uint32_t t = 0u; t < nTiles; ++t) {
        const uint32_t sw = static_cast<uint32_t>(static_cast<int32_t>(tSumsF[t << 3u]));
        const uint32_t rc = sw >> w1Shift;
        dstCntsU32[t] = rc;
        totalRet += rc;
    }
    return totalRet;
}

// O(hits) PIPE_V Bitscan SelectUniformRetTileM3 (replaces 4,096-iter UB scalar scan!)
__aicore__ __attribute__((noinline)) int64_t SelectUniformRetTileM3(
    const __gm__ uint32_t *col2Gm, uint32_t segLo, uint32_t segHi,
    const __ubuf__ uint32_t *retCntsU32, uint32_t nTiles, uint32_t totalRet,
    uint32_t prevU, int64_t baseW, uint32_t baseShift, int64_t retW, int64_t rem) {
    if (totalRet == 0u) {
        uint32_t idx = segLo + static_cast<uint32_t>(static_cast<uint64_t>(rem) >> baseShift);
        if (idx >= segHi) idx = segHi - 1u;
        return static_cast<int64_t>(col2Gm[idx] >> 1u);
    }
    const uint32_t dma0 = segLo & ~7u;
    const uint32_t lead0 = segLo & 7u;
    const int64_t dW = retW - baseW;
    uint32_t winT = nTiles - 1u;
    for (uint32_t t = 0u; t < nTiles; ++t) {
        const uint32_t tStart = dma0 + (t << 12u);
        const uint32_t eBeg = (t == 0u) ? segLo : tStart;
        uint32_t eEnd = tStart + M3_UNIF_TILE;
        if (eEnd > segHi) eEnd = segHi;
        const uint32_t validCnt = eEnd - eBeg;
        const int64_t tw = static_cast<int64_t>(validCnt) * baseW + static_cast<int64_t>(retCntsU32[t]) * dW;
        if (rem < tw) { winT = t; break; }
        rem -= tw;
    }
    const uint32_t tStart = dma0 + (winT << 12u);
    const uint32_t lead = (winT == 0u) ? lead0 : 0u;
    uint32_t span = segHi - tStart;
    if (span > M3_UNIF_TILE) span = M3_UNIF_TILE;
    if (retCntsU32[winT] == 0u) {
        uint32_t idx = tStart + lead + static_cast<uint32_t>(static_cast<uint64_t>(rem) >> baseShift);
        if (idx >= tStart + span) idx = tStart + span - 1u;
        return static_cast<int64_t>(col2Gm[idx] >> 1u);
    }
    copy_gm_to_ubuf(
        UbPtr<void>(M3_COL2_P0_OFF),
        const_cast<__gm__ void *>(reinterpret_cast<const __gm__ void *>(col2Gm + tStart)),
        0, 1, static_cast<uint16_t>((span + 7u) >> 3u), 0, 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    const int32_t prev2I32 = static_cast<int32_t>(prevU << 1u);
    const int32_t bad2I32  = prev2I32 ^ 1;
    const uint32_t nB64 = (span + 63u) >> 6u;
    const uint32_t al64 = nB64 << 6u;
    int32_t c0 = 0;
    uint16_t z16 = 0u;

    RawMaskFull();
    if (lead > 0u) {
        set_vector_mask(0ULL, (1ULL << lead) - 1ULL);
        vector_dup(UbPtr<int32_t>(M3_COL2_P0_OFF), bad2I32, 1, 1, 1, 8, 0);
    }
    if (span < al64) {
        const uint32_t tb = nB64 - 1u;
        const uint32_t tv = span - (tb << 6u);
        if (lead > 0u && tb == 0u) PipeBarrier<PIPE_V>();
        set_vector_mask(0ULL, ~((1ULL << tv) - 1ULL));
        vector_dup(UbPtr<int32_t>(M3_COL2_P0_OFF) + (tb << 6u), bad2I32, 1, 1, 1, 8, 0);
    }
    if (lead > 0u || span < al64) {
        RawMaskFull();
        PipeBarrier<PIPE_V>();
    }
    if (nB64 < 64u) {
        vector_dup(UbPtr<uint16_t>(M3_OVMASK0_OFF), z16, 2, 1, 1, 8, 0);
        PipeBarrier<PIPE_V>();
    }
    vcmpvs_eq(UbPtr<uint8_t>(M3_OVMASK0_OFF), UbPtr<int32_t>(M3_COL2_P0_OFF), prev2I32,
              static_cast<uint8_t>(nB64), 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    vcmpvs_eq(UbPtr<uint8_t>(M3_ZMASK_OFF), UbPtr<int32_t>(M3_OVMASK0_OFF), c0, 2, 1, 1, 8, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);

    const __ubuf__ uint64_t *z64 = UbPtr<uint64_t>(M3_ZMASK_OFF);
    const __ubuf__ uint32_t *m32 = UbPtr<uint32_t>(M3_OVMASK0_OFF);
    const __ubuf__ uint32_t *cPtr = UbPtr<uint32_t>(M3_COL2_P0_OFF);
    uint64_t nz[2] = {~z64[0], ~z64[1]};
    uint32_t curPos = lead;
    int64_t picked = -1;

    for (uint32_t h = 0u; h < 2u && picked < 0; ++h) {
        uint64_t wm = nz[h];
        while (wm != 0ULL) {
            const uint32_t w = (h << 6u) + static_cast<uint32_t>(__builtin_ctzll(wm));
            wm &= (wm - 1ULL);
            uint32_t bits = m32[w];
            while (bits != 0u) {
                const uint32_t e = (w << 5u) + static_cast<uint32_t>(__builtin_ctz(bits));
                bits &= (bits - 1u);
                const int64_t gapW = static_cast<int64_t>(e - curPos) << baseShift;
                if (rem < gapW) {
                    const uint32_t idx = curPos + static_cast<uint32_t>(static_cast<uint64_t>(rem) >> baseShift);
                    picked = static_cast<int64_t>(cPtr[idx] >> 1u);
                    break;
                }
                rem -= gapW;
                if (rem < retW) {
                    picked = static_cast<int64_t>(prevU);
                    break;
                }
                rem -= retW;
                curPos = e + 1u;
            }
            if (picked >= 0) break;
        }
    }
    if (picked < 0) {
        uint32_t idx = curPos + static_cast<uint32_t>(static_cast<uint64_t>(rem) >> baseShift);
        if (idx >= span) idx = span - 1u;
        picked = static_cast<int64_t>(cPtr[idx] >> 1u);
    }
    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
    return picked;
}

// ============================================================================
// ScanSubRangeM3 & SelectSubRangeM3: Unified Engine (Single & Multi-Core Split)
// ============================================================================
__aicore__ __attribute__((noinline)) int64_t ScanSubRangeM3(
    const __gm__ uint32_t *col2Gm, const __gm__ uint8_t *wsGm,
    M3Ctx &ctx, uint32_t segLo, uint32_t segHi, uint32_t prevU,
    uint32_t ps, uint32_t pe, bool hasP, SubRangeState &st) {
    const uint32_t segLen = segHi - segLo;
    st.segLo = segLo;
    st.segHi = segHi;
    st.hasP = hasP;
    st.allOverlap = false;
    st.nLT = 0u; st.nRT = 0u; st.nMT = 0u; st.totRetM = 0u;
    st.wL = 0; st.wM = 0; st.wR = 0;
    st.ovL = segHi; st.ovR = segHi;
    if (segLen == 0u) return 0;

    const int64_t wP = static_cast<int64_t>(ctx.intWP);
    const int64_t w1 = static_cast<int64_t>(ctx.intW1);
    const int64_t wQ = static_cast<int64_t>(ctx.intWQ);
    uint32_t maxW = ctx.intWP;
    if (ctx.intW1 > maxW) maxW = ctx.intW1;
    if (ctx.intWQ > maxW) maxW = ctx.intWQ;
    const bool useVcadd = (maxW <= 4u);
    const bool useRetVcadd = (ctx.intW1 <= 4u);

    if (__builtin_expect(!hasP, 0)) {
        if (wP == wQ) {
            st.wM = static_cast<int64_t>(segLen) * wQ;
            return st.wM;
        }
        st.totRetM = ScanUniformRetSegPipeVM3(
            col2Gm, segLo, segHi, prevU, ctx.w1Shift, useRetVcadd, UbPtr<uint32_t>(M3_SEGSUM_M_OFF), st.nMT);
        st.wM = static_cast<int64_t>(segLen) * wQ + static_cast<int64_t>(st.totRetM) * (wP - wQ);
        return st.wM;
    }

    uint32_t ovL = segHi, ovR = segHi;
    {
        const uint32_t tL = (segLo > ps) ? segLo : ps;
        const uint32_t tR = (segHi < pe) ? segHi : pe;
        if (tR > tL && (tR - tL) >= 256u) { ovL = tL; ovR = tR; }
    }
    st.ovL = ovL;
    st.ovR = ovR;
    const uint32_t lenL = ovL - segLo;
    const uint32_t lenM = ovR - ovL;
    const uint32_t lenR = segHi - ovR;

    if (lenM == segLen) {
        st.allOverlap = true;
        if (wP == w1) {
            st.wM = static_cast<int64_t>(segLen) * w1;
            return st.wM;
        }
        st.totRetM = ScanUniformRetSegPipeVM3(
            col2Gm, segLo, segHi, prevU, ctx.w1Shift, useRetVcadd, UbPtr<uint32_t>(M3_SEGSUM_M_OFF), st.nMT);
        st.wM = static_cast<int64_t>(segLen) * w1 + static_cast<int64_t>(st.totRetM) * (wP - w1);
        return st.wM;
    }

    if (static_cast<int32_t>(prevU) != ctx.cachedPrev) {
        BuildWeightM3(col2Gm, wsGm, ctx, prevU, ps, pe);
    }

    if (lenL > 0u) {
        st.wL = ScanExtSegPipeVM3(col2Gm, segLo, ovL, useVcadd, UbPtr<uint32_t>(M3_SEGSUM_L_OFF), st.nLT);
    }
    if (lenR > 0u) {
        st.wR = ScanExtSegPipeVM3(col2Gm, ovR, segHi, useVcadd, UbPtr<uint32_t>(M3_SEGSUM_R_OFF), st.nRT);
    }
    if (lenM > 0u) {
        if (wP == w1) {
            st.wM = static_cast<int64_t>(lenM) * w1;
        } else {
            st.totRetM = ScanUniformRetSegPipeVM3(
                col2Gm, ovL, ovR, prevU, ctx.w1Shift, useRetVcadd, UbPtr<uint32_t>(M3_SEGSUM_M_OFF), st.nMT);
            st.wM = static_cast<int64_t>(lenM) * w1 + static_cast<int64_t>(st.totRetM) * (wP - w1);
        }
    }
    return st.wL + st.wM + st.wR;
}

__aicore__ __attribute__((noinline)) int64_t SelectSubRangeM3(
    const __gm__ uint32_t *col2Gm, const M3Ctx &ctx,
    const SubRangeState &st, uint32_t prevU, int64_t rem) {
    const int64_t wP = static_cast<int64_t>(ctx.intWP);
    const int64_t w1 = static_cast<int64_t>(ctx.intW1);
    const int64_t wQ = static_cast<int64_t>(ctx.intWQ);

    if (!st.hasP) {
        if (wP == wQ) {
            uint32_t idx = st.segLo + static_cast<uint32_t>(static_cast<uint64_t>(rem) >> ctx.wQShift);
            if (idx >= st.segHi) idx = st.segHi - 1u;
            return static_cast<int64_t>(col2Gm[idx] >> 1u);
        }
        return SelectUniformRetTileM3(col2Gm, st.segLo, st.segHi, UbPtr<uint32_t>(M3_SEGSUM_M_OFF),
                                      st.nMT, st.totRetM, prevU, wQ, ctx.wQShift, wP, rem);
    }
    if (st.allOverlap) {
        if (wP == w1) {
            uint32_t idx = st.segLo + static_cast<uint32_t>(static_cast<uint64_t>(rem) >> ctx.w1Shift);
            if (idx >= st.segHi) idx = st.segHi - 1u;
            return static_cast<int64_t>(col2Gm[idx] >> 1u);
        }
        return SelectUniformRetTileM3(col2Gm, st.segLo, st.segHi, UbPtr<uint32_t>(M3_SEGSUM_M_OFF),
                                      st.nMT, st.totRetM, prevU, w1, ctx.w1Shift, wP, rem);
    }

    if (rem < st.wL) {
        return SelectExtTileM3(col2Gm, ctx, st.segLo, st.ovL, UbPtr<uint32_t>(M3_SEGSUM_L_OFF), st.nLT, rem);
    }
    rem -= st.wL;
    if (rem < st.wM) {
        if (wP == w1) {
            uint32_t idx = st.ovL + static_cast<uint32_t>(static_cast<uint64_t>(rem) >> ctx.w1Shift);
            if (idx >= st.ovR) idx = st.ovR - 1u;
            return static_cast<int64_t>(col2Gm[idx] >> 1u);
        }
        return SelectUniformRetTileM3(col2Gm, st.ovL, st.ovR, UbPtr<uint32_t>(M3_SEGSUM_M_OFF),
                                      st.nMT, st.totRetM, prevU, w1, ctx.w1Shift, wP, rem);
    }
    rem -= st.wM;
    return SelectExtTileM3(col2Gm, ctx, st.ovR, st.segHi, UbPtr<uint32_t>(M3_SEGSUM_R_OFF), st.nRT, rem);
}

template <typename DT_RAND>
__aicore__ inline int64_t SampleBiasedLargeM3(
    const __gm__ int64_t *rpGm, const __gm__ uint32_t *col2Gm, const __gm__ uint8_t *wsGm,
    M3Ctx &ctx, uint32_t cs, uint32_t deg, uint32_t prevU, DT_RAND rVal) {
    if (deg == 1u) return static_cast<int64_t>(col2Gm[cs] >> 1u);
    uint32_t ps = 0u;
    const uint32_t pDeg = GetValidRangeM3(rpGm, prevU, ctx.nN32, ctx.nE32, ps);
    SubRangeState st;
    const int64_t totW = ScanSubRangeM3(
        col2Gm, wsGm, ctx, cs, cs + deg, prevU, ps, ps + pDeg, pDeg > 0u, st);
    int64_t rem = FloorRandMulDegUb<DT_RAND>(rVal, totW);
    if (__builtin_expect(rem >= totW, 0)) rem = totW - 1;
    return SelectSubRangeM3(col2Gm, ctx, st, prevU, rem);
}

// ============================================================================
// Direct Sparse-CSR Fastpath (L1-Stack pArr/cArr, ZERO SyncAll, ZERO ws!)
// ============================================================================
template <typename DT_RAND>
__aicore__ __attribute__((noinline)) void RunSparseCsrFastM3(
    const __gm__ int64_t *rpGm, const __gm__ int64_t *clGm,
    const __gm__ int64_t *spGm, const __gm__ DT_RAND *rdGm, __gm__ int64_t *outGm,
    M3Ctx &ctx, uint32_t coreIdx, uint32_t numCores) {
    uint32_t cStart = 0u, cCount = 0u;
    ComputeCoreRange1Walker(ctx.B, coreIdx, numCores, cStart, cCount);
    if (cCount == 0u) return;

    const uint32_t nN32 = ctx.nN32;
    const uint32_t nE32 = ctx.nE32;
    const uint32_t wl = ctx.wl;
    const uint32_t os = ctx.os;
    const int64_t wP = static_cast<int64_t>(ctx.intWP);
    const int64_t w1 = static_cast<int64_t>(ctx.intW1);
    const int64_t wQ = static_cast<int64_t>(ctx.intWQ);

    uint32_t outSlot = 0u;
    uint32_t pendingMask = 0u;

    for (uint32_t off = 0u; off < cCount; off += 64u) {
        uint32_t curB = cCount - off;
        if (curB > 64u) curB = 64u;
        const uint32_t gOff = cStart + off;
        RawGmToUb(M3_SP_SEED_OFF, spGm + gOff, curB);
        RawGmToUb(M3_SP_RAND_OFF, rdGm + static_cast<uint64_t>(gOff) * wl, curB * wl);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

        const __ubuf__ int64_t *spUb = UbPtr<int64_t>(M3_SP_SEED_OFF);
        const __ubuf__ DT_RAND *rdUb = UbPtr<DT_RAND>(M3_SP_RAND_OFF);

        for (uint32_t i = 0u; i < curB; ++i) {
            int64_t v = spUb[i];
            int64_t prev = v;
            uint32_t prevPs = 0u;
            uint32_t prevPDeg = 0u;
            bool prevBufValid = false;
            int64_t pArr[32];
            int64_t cArr[128];

            const __ubuf__ DT_RAND *rRow = rdUb + i * wl;
            __ubuf__ int64_t *oRow = AcquireOutSlotReg(outSlot, pendingMask, M3_OUT0_OFF, M3_OUT1_OFF);
            oRow[0] = v;

            for (uint32_t step = 0u; step < wl; ++step) {
                uint32_t cs = 0u;
                uint32_t deg = (static_cast<uint64_t>(v) < static_cast<uint64_t>(nN32))
                                   ? GetValidRangeM3(rpGm, static_cast<uint32_t>(v), nN32, nE32, cs)
                                   : 0u;
                if (deg == 0u) {
                    for (uint32_t k = step + 1u; k <= wl; ++k) oRow[k] = v;
                    break;
                }
                int64_t nextV = v;
                bool curSavedInCArr = false;
                if (deg == 1u) {
                    nextV = clGm[cs];
                    cArr[0] = nextV;
                    curSavedInCArr = true;
                } else if (step == 0u) {
                    uint32_t idx = static_cast<uint32_t>(
                        FloorRandMulDegUb<DT_RAND>(rRow[0], static_cast<int64_t>(deg)));
                    if (idx >= deg) idx = deg - 1u;
                    nextV = clGm[cs + idx];
                } else {
                    const uint32_t ps = prevPs;
                    const uint32_t pDeg = prevPDeg;
                    if (pDeg <= 32u && deg <= 128u) {
                        if (!prevBufValid) {
                            for (uint32_t j = 0u; j < pDeg; ++j) pArr[j] = clGm[ps + j];
                        }
                        int64_t totW = 0;
                        uint64_t retLo = 0ULL, retHi = 0ULL;
                        uint64_t inPLo = 0ULL, inPHi = 0ULL;
                        for (uint32_t k = 0u; k < deg; ++k) {
                            const int64_t x = clGm[cs + k];
                            cArr[k] = x;
                            int64_t w = wQ;
                            if (x == prev) {
                                w = wP;
                                if (k < 64u) retLo |= (1ULL << k);
                                else         retHi |= (1ULL << (k - 64u));
                            } else {
                                for (uint32_t j = 0u; j < pDeg; ++j) {
                                    if (pArr[j] == x) {
                                        w = w1;
                                        if (k < 64u) inPLo |= (1ULL << k);
                                        else         inPHi |= (1ULL << (k - 64u));
                                        break;
                                    }
                                }
                            }
                            totW += w;
                        }
                        curSavedInCArr = (deg <= 32u);
                        int64_t rem = FloorRandMulDegUb<DT_RAND>(rRow[step], totW);
                        if (rem >= totW) rem = totW - 1;
                        nextV = cArr[deg - 1u];
                        for (uint32_t k = 0u; k < deg; ++k) {
                            const bool isR = (k < 64u) ? (((retLo >> k) & 1ULL) != 0ULL)
                                                       : (((retHi >> (k - 64u)) & 1ULL) != 0ULL);
                            const bool isI = (k < 64u) ? (((inPLo >> k) & 1ULL) != 0ULL)
                                                       : (((inPHi >> (k - 64u)) & 1ULL) != 0ULL);
                            const int64_t w = isR ? wP : (isI ? w1 : wQ);
                            if (rem < w) { nextV = cArr[k]; break; }
                            rem -= w;
                        }
                    } else {
                        const uint32_t nWords = (nN32 + 31u) >> 5u;
                        __ubuf__ uint32_t *bs = UbPtr<uint32_t>(M3_INP_BM_OFF);
                        for (uint32_t wi = 0u; wi < nWords; ++wi) bs[wi] = 0u;
                        bool anyOob = false;
                        for (uint32_t j = 0u; j < pDeg; ++j) {
                            int64_t u = clGm[ps + j];
                            if (static_cast<uint64_t>(u) < static_cast<uint64_t>(nN32)) {
                                uint32_t uu = static_cast<uint32_t>(u);
                                bs[uu >> 5u] |= (1u << (uu & 31u));
                            } else {
                                anyOob = true;
                            }
                        }
                        int64_t totW = 0;
                        for (uint32_t k = 0u; k < deg; ++k) {
                            int64_t x = clGm[cs + k];
                            int64_t w = wQ;
                            if (x == prev) {
                                w = wP;
                            } else if (static_cast<uint64_t>(x) < static_cast<uint64_t>(nN32)) {
                                uint32_t uu = static_cast<uint32_t>(x);
                                if (((bs[uu >> 5u] >> (uu & 31u)) & 1u) != 0u) w = w1;
                            } else if (anyOob) {
                                for (uint32_t j = 0u; j < pDeg; ++j) {
                                    if (clGm[ps + j] == x) { w = w1; break; }
                                }
                            }
                            totW += w;
                        }
                        int64_t rem = FloorRandMulDegUb<DT_RAND>(rRow[step], totW);
                        if (rem >= totW) rem = totW - 1;
                        nextV = clGm[cs + deg - 1u];
                        for (uint32_t k = 0u; k < deg; ++k) {
                            int64_t x = clGm[cs + k];
                            int64_t w = wQ;
                            if (x == prev) {
                                w = wP;
                            } else if (static_cast<uint64_t>(x) < static_cast<uint64_t>(nN32)) {
                                uint32_t uu = static_cast<uint32_t>(x);
                                if (((bs[uu >> 5u] >> (uu & 31u)) & 1u) != 0u) w = w1;
                            } else if (anyOob) {
                                for (uint32_t j = 0u; j < pDeg; ++j) {
                                    if (clGm[ps + j] == x) { w = w1; break; }
                                }
                            }
                            if (rem < w) { nextV = x; break; }
                            rem -= w;
                        }
                    }
                }
                prev = v;
                prevPs = cs;
                prevPDeg = deg;
                if (curSavedInCArr) {
                    for (uint32_t j = 0u; j < deg; ++j) pArr[j] = cArr[j];
                    prevBufValid = true;
                } else {
                    prevBufValid = false;
                }
                v = nextV;
                oRow[step + 1u] = v;
            }
            FlushOutSlotReg(outGm, static_cast<uint64_t>(gOff + i) * os, os, outSlot, pendingMask,
                            M3_OUT0_OFF, M3_OUT1_OFF);
        }
    }
    DrainOutSlotsReg(pendingMask);
}

// ============================================================================
// Main MODE 3 Entrypoint: RunBiasedLargeM3<DT_RAND>
// ============================================================================
template <typename DT_RAND>
__aicore__ inline void RunBiasedLargeM3(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out,
    GM_ADDR workspace, const __gm__ RandomWalkTilingData *td) {
    const uint32_t B = td->batchSize;
    if (B == 0u) return;

    const __gm__ int64_t *rpGm = reinterpret_cast<const __gm__ int64_t *>(rowptr);
    const __gm__ int64_t *clGm = reinterpret_cast<const __gm__ int64_t *>(col);
    const __gm__ int64_t *spGm = reinterpret_cast<const __gm__ int64_t *>(seed);
    const __gm__ DT_RAND *rdGm = reinterpret_cast<const __gm__ DT_RAND *>(rand);
    __gm__ int64_t *outGm      = reinterpret_cast<__gm__ int64_t *>(out);
    __gm__ uint8_t *wsGm       = reinterpret_cast<__gm__ uint8_t *>(workspace);

    const uint32_t coreIdx  = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t numCores = static_cast<uint32_t>(GetBlockNum());
    const uint32_t maxPerCore = (B + numCores - 1u) / numCores;

    M3Ctx ctx;
    ctx.nN32       = static_cast<uint32_t>(td->numNodes);
    ctx.nE32       = static_cast<uint32_t>(td->numEdges);
    ctx.B          = B;
    ctx.wl         = td->walkLength;
    ctx.os         = ctx.wl + 1u;
    ctx.bmBytes    = AlignUp256((ctx.nN32 + 7u) >> 3u);
    uint32_t numPages = ctx.nE32 >> M3_PAGE_SHIFT;
    const uint32_t remP = (numCores > 0u) ? (numPages % numCores) : 0u;
    if (numPages > numCores && remP > 0u && remP <= 4u) {
        numPages -= remP;
    }
    ctx.numPages   = numPages;
    ctx.numL2      = numPages >> 3u;
    ctx.numL3      = 0u;
    ctx.slotBytes  = (maxPerCore <= 13u) ? 256u : 512u;
    ctx.capPerCore = (ctx.slotBytes == 256u) ? 15u : 21u;
    const uint32_t bmTotal    = AlignUp512M3((ctx.numPages + ctx.numL2) * ctx.bmBytes);
    const uint32_t col2Total  = AlignUp512M3(ctx.nE32 * 4u);
    ctx.wsCol2Off  = bmTotal;
    ctx.wsMetaOff  = bmTotal + col2Total;
    ctx.wsWave0Off = ctx.wsMetaOff + 2048u;
    ctx.intWP      = td->intWP;
    ctx.intW1      = td->intW1;
    ctx.intWQ      = td->intWQ;
    ctx.w1Shift    = 63u - ClzU64(static_cast<uint64_t>(ctx.intW1));
    ctx.wQShift    = 63u - ClzU64(static_cast<uint64_t>(ctx.intWQ));
    ctx.cachedPrev = -1;
    ctx.wPHalfBits = HalfToU16Bits(static_cast<half>(static_cast<int32_t>(ctx.intWP)));
    ctx.w1HalfBits = HalfToU16Bits(static_cast<half>(static_cast<int32_t>(ctx.intW1)));
    ctx.wQHalfBits = HalfToU16Bits(static_cast<half>(static_cast<int32_t>(ctx.intWQ)));
    ctx.pad0       = 0u;

    // 1. Deterministic 48-node Sparse-vs-Dense Probe (ZERO SyncAll!)
    uint32_t probeMaxDeg = 0u;
    {
        const uint32_t nN32 = ctx.nN32;
        const uint32_t nE32 = ctx.nE32;
        for (uint32_t i = 0u; i < 32u; ++i) {
            uint32_t v = (i * nN32) >> 5u;
            uint32_t st = 0u;
            uint32_t d = GetValidRangeM3(rpGm, v, nN32, nE32, st);
            if (d > probeMaxDeg) probeMaxDeg = d;
        }
        const uint32_t sLim = (B < 16u) ? B : 16u;
        for (uint32_t i = 0u; i < sLim; ++i) {
            int64_t sv = spGm[i];
            if (static_cast<uint64_t>(sv) < static_cast<uint64_t>(nN32)) {
                uint32_t st = 0u;
                uint32_t d = GetValidRangeM3(rpGm, static_cast<uint32_t>(sv), nN32, nE32, st);
                if (d > probeMaxDeg) probeMaxDeg = d;
            }
        }
    }
    if (probeMaxDeg <= 512u || ctx.numPages == 0u || maxPerCore > 21u || numCores > 48u || B > 512u) {
        RunSparseCsrFastM3<DT_RAND>(rpGm, clGm, spGm, rdGm, outGm, ctx, coreIdx, numCores);
        return;
    }

    // 2. Cooperative Phase 1: MTE2+PIPE_V col2U32 + 0-ECC ST_B32 bmPages!
    SetupBmPagesM3(clGm, wsGm, ctx, coreIdx, numCores);

    // 3. Parallel Step-0 Uniform BEFORE Barrier 1 (cleanly handles cCount == 0 when B < numCores!)
    uint32_t cStart = 0u, cCount = 0u;
    ComputeCoreRange1Walker(B, coreIdx, numCores, cStart, cCount);
    {
        __ubuf__ uint32_t *wHdr = UbPtr<uint32_t>(M3_S_WREC_OFF);
        __ubuf__ WaveRec  *wOut = reinterpret_cast<__ubuf__ WaveRec *>(UbPtr<uint8_t>(M3_S_WREC_OFF + 16u));
        uint32_t mySurv = 0u;
        uint32_t outSlot = 0u;
        uint32_t pendingMask = 0u;

        if (cCount > 0u) {
            RawGmToUb(M3_S_SEED_OFF, spGm + cStart, cCount);
            RawGmToUb(M3_S_RAND_OFF, rdGm + static_cast<uint64_t>(cStart) * ctx.wl, cCount * ctx.wl);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);

            const __ubuf__ int64_t *spUb = UbPtr<int64_t>(M3_S_SEED_OFF);
            const __ubuf__ DT_RAND *rdUb = UbPtr<DT_RAND>(M3_S_RAND_OFF);
            const uint32_t wl = ctx.wl;
            const uint32_t os = ctx.os;
            const uint32_t nN32 = ctx.nN32;
            const uint32_t nE32 = ctx.nE32;

            for (uint32_t i = 0u; i < cCount; ++i) {
                const uint32_t gw = cStart + i;
                int64_t v = spUb[i];
                __ubuf__ int64_t *oRow = AcquireOutSlotReg(outSlot, pendingMask, M3_OUT0_OFF, M3_OUT1_OFF);
                oRow[0] = v;

                uint32_t s0 = 0u;
                uint32_t d0 = (static_cast<uint64_t>(v) < static_cast<uint64_t>(nN32))
                                  ? GetValidRangeM3(rpGm, static_cast<uint32_t>(v), nN32, nE32, s0)
                                  : 0u;
                if (d0 == 0u) {
                    for (uint32_t k = 1u; k <= wl; ++k) oRow[k] = v;
                    FlushOutSlotReg(outGm, static_cast<uint64_t>(gw) * os, os, outSlot, pendingMask,
                                    M3_OUT0_OFF, M3_OUT1_OFF);
                    continue;
                }
                uint32_t off0 = (d0 == 1u) ? 0u : static_cast<uint32_t>(
                    FloorRandMulDegUb<DT_RAND>(rdUb[i * wl], static_cast<int64_t>(d0)));
                if (off0 >= d0) off0 = d0 - 1u;
                const int64_t v1 = clGm[s0 + off0];
                oRow[1] = v1;

                uint32_t s1 = 0u;
                uint32_t d1 = (static_cast<uint64_t>(v1) < static_cast<uint64_t>(nN32))
                                  ? GetValidRangeM3(rpGm, static_cast<uint32_t>(v1), nN32, nE32, s1)
                                  : 0u;
                if (d1 == 0u) {
                    for (uint32_t k = 2u; k <= wl; ++k) oRow[k] = v1;
                    FlushOutSlotReg(outGm, static_cast<uint64_t>(gw) * os, os, outSlot, pendingMask,
                                    M3_OUT0_OFF, M3_OUT1_OFF);
                } else {
                    FlushOutSlotReg(outGm, static_cast<uint64_t>(gw) * os, 2u, outSlot, pendingMask,
                                    M3_OUT0_OFF, M3_OUT1_OFF);
                    const uint32_t prevU = static_cast<uint32_t>(v);
                    wOut[mySurv].w    = gw;
                    wOut[mySurv].prev = prevU;
                    wOut[mySurv].cur  = static_cast<uint32_t>(v1);
                    wOut[mySurv].work = ComputeEffWorkM3(rpGm, prevU, s1, d1, nN32, nE32, ctx.numPages);
                    ++mySurv;
                }
            }
            DrainOutSlotsReg(pendingMask);
        }
        wHdr[0] = mySurv;
        wHdr[1] = 0u; wHdr[2] = 0u; wHdr[3] = 0u;
        const uint32_t sendBytes = AlignUp32(16u + mySurv * 16u);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
        copy_ubuf_to_gm(
            reinterpret_cast<__gm__ void *>(wsGm + ctx.wsWave0Off + coreIdx * ctx.slotBytes),
            UbPtr<void>(M3_S_WREC_OFF), 0, 1, static_cast<uint16_t>(sendBytes >> 5u), 0, 0);
    }

    // ---- BARRIER 1 ----
    PipeBarrier<PIPE_ALL>();
    AscendC::SyncAll<true>();
    PipeBarrier<PIPE_ALL>();

    // Check global OOB flag via MTE2
    {
        copy_gm_to_ubuf(
            UbPtr<void>(M3_WAVE_UB_OFF),
            const_cast<__gm__ void *>(reinterpret_cast<const __gm__ void *>(wsGm + ctx.wsMetaOff)),
            0, 1, static_cast<uint16_t>(numCores), 0, 0);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        uint32_t anyOob = 0u;
        for (uint32_t c = 0u; c < numCores; ++c) {
            anyOob |= UbPtr<uint32_t>(M3_WAVE_UB_OFF + (c << 5u))[0];
        }
        if (__builtin_expect(anyOob != 0u, 0)) {
            RunSparseCsrFastM3<DT_RAND>(rpGm, clGm, spGm, rdGm, outGm, ctx, coreIdx, numCores);
            return;
        }
    }

    // Initialize permanent Walk PIPE_V constants (once!)
    {
        RawMaskFull();
        half hW1 = HalfFromU16(ctx.w1HalfBits);
        half hWQ = HalfFromU16(ctx.wQHalfBits);
        vector_dup(UbPtr<half>(M3_CW1H_OFF), hW1, 8, 1, 1, 8, 0);
        vector_dup(UbPtr<half>(M3_CWQH_OFF), hWQ, 1, 1, 1, 8, 0);
        PipeBarrier<PIPE_V>();
    }

    // 3b. Cooperative L2 Super-Page Build ONLY (L3 removed: -44.8KB ws = -3.2us LIVE SDMA & halves Barrier 2 tail!)
    const uint32_t totSuper = ctx.numL2;
    if (totSuper > 0u) {
        const uint32_t bmBytes = ctx.bmBytes;
        const uint16_t bmBlks = static_cast<uint16_t>(bmBytes >> 5u);
        const uint8_t bmReps128 = static_cast<uint8_t>(bmBytes >> 8u);
        for (uint32_t task = coreIdx; task < totSuper; task += numCores) {
            const uint32_t p0 = task << 3u;
            const uint32_t cntP = 8u;
            const uint32_t dstPage = ctx.numPages + task;

            copy_gm_to_ubuf(
                UbPtr<void>(M3_INP_BM_OFF),
                const_cast<__gm__ void *>(reinterpret_cast<const __gm__ void *>(wsGm + p0 * bmBytes)),
                0, 1, bmBlks, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            copy_gm_to_ubuf(
                UbPtr<void>(M3_INP_BM1_OFF),
                const_cast<__gm__ void *>(reinterpret_cast<const __gm__ void *>(wsGm + (p0 + 1u) * bmBytes)),
                0, 1, bmBlks, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
            copy_gm_to_ubuf(
                UbPtr<void>(M3_BM_PING0_OFF),
                const_cast<__gm__ void *>(reinterpret_cast<const __gm__ void *>(wsGm + (p0 + 2u) * bmBytes)),
                0, 1, bmBlks, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);

            RawMaskFull();
            uint32_t slot = 0u;
            for (uint32_t k = 2u; k < cntP; ++k) {
                const uint32_t curBuf = (slot == 0u) ? M3_BM_PING0_OFF : M3_BM_PING1_OFF;
                const uint32_t nxtBuf = (slot == 0u) ? M3_BM_PING1_OFF : M3_BM_PING0_OFF;
                const uint32_t curAcc = (slot == 0u) ? M3_INP_BM_OFF   : M3_INP_BM1_OFF;
                if (k + 1u < cntP) {
                    if (k > 2u) {
                        if (slot == 0u) WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                        else            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                    }
                    copy_gm_to_ubuf(
                        UbPtr<void>(nxtBuf),
                        const_cast<__gm__ void *>(reinterpret_cast<const __gm__ void *>(wsGm + (p0 + k + 1u) * bmBytes)),
                        0, 1, bmBlks, 0, 0);
                    if (slot == 0u) SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                    else            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                }
                if (slot == 0u) WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                else            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                if (slot == 0u && k > 2u) PipeBarrier<PIPE_V>();
                vor(UbPtr<uint16_t>(curAcc), UbPtr<uint16_t>(curAcc),
                    UbPtr<uint16_t>(curBuf), bmReps128, 1, 1, 1, 8, 8, 8);
                if (k + 2u < cntP) {
                    if (slot == 0u) SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                    else            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                }
                slot ^= 1u;
            }
            PipeBarrier<PIPE_V>();
            vor(UbPtr<uint16_t>(M3_INP_BM_OFF), UbPtr<uint16_t>(M3_INP_BM_OFF),
                UbPtr<uint16_t>(M3_INP_BM1_OFF), bmReps128, 1, 1, 1, 8, 8, 8);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            copy_ubuf_to_gm(
                reinterpret_cast<__gm__ void *>(wsGm + dstPage * bmBytes),
                UbPtr<void>(M3_INP_BM_OFF), 0, 1, bmBlks, 0, 0);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
        PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();
        PipeBarrier<PIPE_ALL>();
    }

    // 4. 1-Barrier Full-Run Execution: Single LPT Assignment of surv1 -> Walk-to-Completion (ZERO Wave-A/Branch-B SyncAll!)
    const __gm__ uint32_t *col2Gm = reinterpret_cast<const __gm__ uint32_t *>(wsGm + ctx.wsCol2Off);
    const uint32_t wl = ctx.wl;
    const uint32_t os = ctx.os;
    const uint32_t nN32 = ctx.nN32;
    const uint32_t nE32 = ctx.nE32;
    const uint16_t waveReadBlks = static_cast<uint16_t>((numCores * ctx.slotBytes) >> 5u);

    if (wl <= 1u) return;

    // L1D-cached stack LPT state (1-cycle L1D hits, avoids 6-8 cycle UB scalar load stalls!)
    WaveRec act[512];
    uint16_t srtIdx[512];
    uint16_t myIdx[512];
    uint64_t heap[48];
    uint32_t bktCnt[32];
    uint32_t bktPos[32];

    copy_gm_to_ubuf(
        UbPtr<void>(M3_WAVE_UB_OFF),
        const_cast<__gm__ void *>(reinterpret_cast<const __gm__ void *>(wsGm + ctx.wsWave0Off)),
        0, 1, waveReadBlks, 0, 0);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    for (uint32_t bk = 0u; bk < 32u; ++bk) bktCnt[bk] = 0u;

    uint32_t totalAct = 0u;
    for (uint32_t c = 0u; c < numCores; ++c) {
        const uint32_t baseOff = M3_WAVE_UB_OFF + c * ctx.slotBytes;
        const uint32_t cnt = UbPtr<uint32_t>(baseOff)[0];
        if (cnt == 0u) continue;
        const __ubuf__ uint64_t *src64 = UbPtr<uint64_t>(baseOff + 16u);
        for (uint32_t j = 0u; j < cnt; ++j) {
            const uint64_t lo = src64[j << 1u];
            const uint64_t hi = src64[(j << 1u) + 1u];
            const uint32_t rk = static_cast<uint32_t>(hi >> 32u);
            act[totalAct].w    = static_cast<uint32_t>(lo);
            act[totalAct].prev = static_cast<uint32_t>(lo >> 32u);
            act[totalAct].cur  = static_cast<uint32_t>(hi);
            act[totalAct].work = rk;
            ++totalAct;
            uint32_t bk = rk >> 14u;
            if (bk > 31u) bk = 31u;
            ++bktCnt[bk];
        }
    }
    if (totalAct == 0u) return;
    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);

    uint32_t myCnt = 0u;
    if (totalAct <= numCores) {
        if (coreIdx < totalAct) {
            myIdx[0] = coreIdx;
            myCnt = 1u;
        }
    } else {
        uint32_t curP = 0u;
        for (int32_t bk = 31; bk >= 0; --bk) {
            bktPos[bk] = curP;
            curP += bktCnt[bk];
        }
        for (uint32_t i = 0u; i < totalAct; ++i) {
            uint32_t bk = act[i].work >> 14u;
            if (bk > 31u) bk = 31u;
            srtIdx[bktPos[bk]++] = i;
        }

        uint32_t heapSz = numCores;
        for (uint32_t c = 0u; c < numCores; ++c) {
            heap[c] = static_cast<uint64_t>(c);
        }
        for (uint32_t i = 0u; i < totalAct; ++i) {
            const uint32_t idx = srtIdx[i];
            const uint64_t top = heap[0];
            const uint32_t bestC   = static_cast<uint32_t>(top & 0xFFu);
            const uint64_t newLoad = (top >> 8u) + static_cast<uint64_t>(act[idx].work);

            if (bestC == coreIdx) {
                myIdx[myCnt++] = idx;
            }

            const uint64_t val = (newLoad << 8u) | static_cast<uint64_t>(bestC);
            uint32_t pos = 0u;
            while (true) {
                uint32_t l = (pos << 1u) + 1u;
                if (l >= heapSz) break;
                uint32_t r = l + 1u;
                uint32_t ch = (r < heapSz && heap[r] < heap[l]) ? r : l;
                if (heap[ch] < val) {
                    heap[pos] = heap[ch];
                    pos = ch;
                } else {
                    break;
                }
            }
            heap[pos] = val;
        }
    }

    if (myCnt == 0u) return;

    uint32_t outSlot = 0u;
    uint32_t pendingMask = 0u;
    const uint32_t remSteps = wl - 1u;
    for (uint32_t k = 0u; k < myCnt; ++k) {
        const uint32_t idx = static_cast<uint32_t>(myIdx[k]);
        const uint32_t recW = act[idx].w;
        uint32_t curPrev = act[idx].prev;
        uint32_t curNode = act[idx].cur;
        __ubuf__ int64_t *oRow = AcquireOutSlotReg(outSlot, pendingMask, M3_OUT0_OFF, M3_OUT1_OFF);
        for (uint32_t s = 1u; s < wl; ++s) {
            uint32_t cs = 0u;
            const uint32_t deg = GetValidRangeM3(rpGm, curNode, nN32, nE32, cs);
            if (deg == 0u) {
                const int64_t stuck = static_cast<int64_t>(curNode);
                for (uint32_t f = s - 1u; f < remSteps; ++f) oRow[f] = stuck;
                break;
            }
            const DT_RAND rVal = rdGm[static_cast<uint64_t>(recW) * wl + s];
            const int64_t nextV = SampleBiasedLargeM3<DT_RAND>(
                rpGm, col2Gm, wsGm, ctx, cs, deg, curPrev, rVal);
            oRow[s - 1u] = nextV;
            if (s + 1u < wl) {
                if (static_cast<uint64_t>(nextV) >= static_cast<uint64_t>(nN32)) {
                    for (uint32_t f = s; f < remSteps; ++f) oRow[f] = nextV;
                    break;
                }
                curPrev = curNode;
                curNode = static_cast<uint32_t>(nextV);
            }
        }
        FlushOutSlotReg(outGm, static_cast<uint64_t>(recW) * os + 2u, remSteps,
                        outSlot, pendingMask, M3_OUT0_OFF, M3_OUT1_OFF);
    }
    DrainOutSlotsReg(pendingMask);
}

}  // namespace m3large

#endif  // RANDOM_WALK_LARGE_BIASED_H
