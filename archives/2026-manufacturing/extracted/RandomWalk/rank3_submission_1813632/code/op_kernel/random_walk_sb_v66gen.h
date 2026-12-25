#ifndef RANDOM_WALK_SB_V66GEN_H
#define RANDOM_WALK_SB_V66GEN_H

#include "kernel_operator.h"
#include "random_walk_tiling.h"

// ============================================================================
// Generalized Full-Vector Small Biased Engine (MODE 2 + UB_FULL_GRAPH + SECTOR_4X)
//   Covers: N <= 128, 32 < E <= 512, 32 <= B <= 512, 2 <= L <= 32,
//           dyadic weights with E * maxW <= 2048 (0-ULP exact FP16 prefix sums!),
//           BOTH f32 and f16, ANY (p, q) including q == 1!
//   - Zero SyncAll, ws = 0 B, AIV_ONLY, blk = ceil(B / 64) in [1..8]
//   - Lives 100% in .text.unlikely -> ZERO byte shift on Group 1 / MODE 5 / MODE 4 / MODE 3!
//   - Eliminates 16 KB COARSE_LUT via 3-op float-exponent popcount (supports full E <= 512!)
//   - General L <= 32 via 1-op vgather rand per hop + 16/64-stride scatter_vnchwconv_b32 epilogue
//   - 100% OOB & K > 64 safe via per-core [wBeg, wBeg + wCnt) scalar fallback
// ============================================================================
namespace sbv66gen {

using namespace AscendC;

// ---- Persistent Meta Region [0x00000 .. 0x05200) = 20,992 B ----
constexpr uint32_t COLI32_OFF       = 0x00000u; // 2,048 B (colI32[0..511])
constexpr uint32_t COLOFF32_OFF     = 0x00800u; // 2,048 B (colI32 << 5)
constexpr uint32_t STI32_OFF        = 0x01000u; //   512 B (normLo[0..127])
constexpr uint32_t DEGI32_OFF       = 0x01200u; //   512 B (normDeg[0..127])
constexpr uint32_t STOFF32_OFF      = 0x01400u; //   512 B (normLo << 5 -> normLo * 160)
constexpr uint32_t ENOFF128_OFF     = 0x01600u; //   512 B (normHi * 160)
constexpr uint32_t PTOSLOT_OFF      = 0x01800u; //   512 B ((curSlot<<8)|(prvSlot<<2), dead=0x4000)
constexpr uint32_t SEEDI32_OFF      = 0x01A00u; //   256 B (seedI32[0..63])
constexpr uint32_t IOTA_OFF         = 0x01B00u; //   512 B (iota[0..127])
constexpr uint32_t NODE_D_OFF       = 0x01D00u; //   512 B ((iota<<16) | ptoslot)
constexpr uint32_t SEED_IDX4_OFF    = 0x01F00u; //   256 B (seedI32 << 2)
constexpr uint32_t STOFF_ACT_OFF    = 0x02000u; //   256 B (active start*160)
constexpr uint32_t ENOFF_ACT_OFF    = 0x02100u; //   256 B (active end*160)
constexpr uint32_t P1_ACTID_OFF     = 0x02200u; //   512 B (active node IDs)
constexpr uint32_t H0_E04_OFF       = 0x02400u; //   256 B (hop-0 edge index << 2)
constexpr uint32_t H0_ALIVE_OFF     = 0x02500u; //   256 B (hop-0 alive mask)
constexpr uint32_t HWQ32_OFF        = 0x02600u; //   256 B (hWQ)
constexpr uint32_t HWO32_OFF        = 0x02700u; //   256 B (hW1)
constexpr uint32_t HWP32_OFF        = 0x02800u; //   256 B (hWP)
constexpr uint32_t PAD4096_OFF      = 0x02900u; //   256 B (4096.0h = 0x6C00)
constexpr uint32_t ZERO32_OFF       = 0x02A00u; //   256 B (0.0f / 0)
constexpr uint32_t ARGSAVE_OFF      = 0x02B00u; //   256 B (saved ptrs + scalars)
constexpr uint32_t C_FE_OFF         = 0x02C00u; //   256 B (float(E))
constexpr uint32_t P2_OFF           = 0x02D00u; //   256 B (1<<0 .. 1<<15)
constexpr uint32_t W_M_CUR_OFF      = 0x02E00u; //   256 B (0x00007F00u)
constexpr uint32_t W_M_PRV_OFF      = 0x02F00u; //   256 B (0x000000FCu)
constexpr uint32_t W_CPSTRIDE_OFF   = 0x03000u; //   256 B (P_STRIDE >> 2 = 280)
constexpr uint32_t C_STLSTRIDE_OFF  = 0x03100u; //   256 B (ST_LVL_STRIDE = 0x4100)
constexpr uint32_t RAND_F32_RAW_OFF = 0x03200u; // 8,192 B (64 * 32 f32 -> 0x05200)

// ---- Pass 1: SparseTable ST[0..8] [0x05200 .. 0x27B00) ----
constexpr uint32_t ST_LVL_STRIDE    = 0x4100u;  // 16,640 B (%512 == 256 -> BG0/BG1 alternating!)
constexpr uint32_t ST_BASE_OFF      = 0x05200u; // 8*0x4100 + 0x2100 = 0x22900 -> ends 0x27B00!
constexpr uint32_t S0_COL_OFF       = 0x05200u; //  4,096 B (raw col DMA -> 0x06200)
constexpr uint32_t S0_SEED_OFF      = 0x06200u; //    512 B (raw seed DMA -> 0x06400)
constexpr uint32_t S0_RP_OFF        = 0x06400u; //  1,088 B (raw rp DMA <= 129*8=1032B -> 0x06840)
constexpr uint32_t S0_RAND_H_OFF    = 0x06900u; //  4,096 B (raw f16 rand DMA -> 0x07900)

// Pass 1 Scratch [0x27B00 .. 0x2EE00) (completely disjoint from ST[0..8]!)
constexpr uint32_t P1_M100_OFF      = 0x27B00u; //   256 B (+0=mN[0..N-1], +32=m1_N[1..N])
constexpr uint32_t P1_BIT32B_OFF    = 0x27C00u; // 4,096 B (128 x 32 B, BG0 -> 0x28C00)
constexpr uint32_t P1_P2BCAST_OFF   = 0x28D00u; //   512 B (BG1 -> 0x28F00)
constexpr uint32_t P1_KEEPLO8_OFF   = 0x28F00u; //   256 B -> 0x29000
constexpr uint32_t P1_S0_T0_OFF     = 0x29000u; // 2,048 B -> 0x29800
constexpr uint32_t P1_S0_T1_OFF     = 0x29800u; // 2,048 B (+512=seedF, +1024=rawEndF, +1536=startF -> 0x2A000)
constexpr uint32_t P1_S0_F32_OFF    = 0x2A000u; // 2,048 B -> 0x2A800
constexpr uint32_t P1_S0_RPTMP_OFF  = 0x2A800u; // 2,304 B (+0=rawF[768], +768=hiF[768], +1536=nonneg, +1792=act -> 0x2B100)
constexpr uint32_t P1_S0_M0_OFF     = 0x2B100u; // 1,536 B (6 x 256 B -> 0x2B700)
constexpr uint32_t P1_OFFA_OFF      = 0x2B700u; //   512 B -> 0x2B900
constexpr uint32_t P1_OFFB_OFF      = 0x2B900u; //   512 B -> 0x2BB00
constexpr uint32_t P1_OFFL_OFF      = 0x2BB00u; //   512 B -> 0x2BD00
constexpr uint32_t P1_OFFR_OFF      = 0x2BD00u; //   512 B -> 0x2BF00
constexpr uint32_t P1_ACT32_OFF     = 0x2BF00u; //   512 B -> 0x2C100
constexpr uint32_t P1_KI32_OFF      = 0x2C100u; //   512 B -> 0x2C300
constexpr uint32_t P1_SPAN_OFF      = 0x2C300u; //   512 B -> 0x2C500
constexpr uint32_t P1_LVLOFF_OFF    = 0x2C500u; //   512 B -> 0x2C700
constexpr uint32_t P1_TMPL_OFF      = 0x2C700u; // 2,048 B -> 0x2CF00
constexpr uint32_t P1_TMPR_OFF      = 0x2CF00u; // 2,048 B -> 0x2D700
constexpr uint32_t P1_TMPD_OFF      = 0x2D700u; // 2,048 B -> 0x2DF00
constexpr uint32_t P1_MASK_OFF      = 0x2DF00u; // 1,024 B -> 0x2E300
constexpr uint32_t P1_DIAG_OFF      = 0x2E300u; // 1,024 B -> 0x2E700
constexpr uint32_t H0_TMP0_OFF      = 0x2E700u; //   256 B
constexpr uint32_t H0_TMP1_OFF      = 0x2E800u; //   256 B
constexpr uint32_t H0_TMP2_OFF      = 0x2E900u; //   256 B
constexpr uint32_t H0_TMP3_OFF      = 0x2EA00u; //   256 B
constexpr uint32_t H0_R0_OFF        = 0x2EB00u; //   256 B
constexpr uint32_t H0_RLO_OFF       = 0x2EC00u; //   256 B
constexpr uint32_t H0_RIDX_OFF      = 0x2ED00u; //   256 B -> ends 0x2EE00!

// Stage 1B-2 CLASS Buffers (reuses dead ST[0..8] [0x05200..0x0DA00)!)
constexpr uint32_t CLASS_BLK_BYTES    = 4096u;  // 128 x 32 B
constexpr uint32_t CLASS_OFF          = 0x05200u; // 16,384 B (4 x 4,096 B -> 0x09200)
constexpr uint32_t P1_CLASSROW_STRIDE = 288u;     // 9 * 32 B -> gcd(9, 16) == 1
constexpr uint32_t P1_CLASSROW_OFF    = 0x09200u; // 18,432 B (64 x 288 B -> 0x0DA00)

// ---- Pass 2: P_OFF + COARSE + CUT/MASS_H + SCANB [0x05200 .. 0x2F3A0) ----
constexpr uint32_t P_STRIDE         = 1120u;    // 35 * 32 B -> gcd(35, 16) == 1 (560 halfs >= 544!)
constexpr uint32_t P_OFF            = 0x05200u; // 71,680 B (64 x 1,120 B -> 0x16A00)
constexpr uint32_t COARSE_OFF       = 0x16A00u; //  2,048 B (64 x 32 B -> 0x17200)
// BLKSCR/2 live in [0x17200..0x18600) during Brent-Kung, DEAD after COARSE transpose -> reused by CUT_H/MASS_H!
constexpr uint32_t BLKSCR_OFF       = 0x17200u; //  2,304 B (18 x 128 B, BG0 -> 0x17B00)
constexpr uint32_t BLKSCR2_OFF      = 0x17D00u; //  2,304 B (18 x 128 B, BG1 -> 0x18600)
constexpr uint32_t CUT_H_OFF        = 0x17200u; //  8,192 B (64 x 128 B, BG0 -> 0x19200)
constexpr uint32_t MASS_H_OFF       = 0x19300u; //  8,192 B (64 x 128 B, BG1 -> 0x1B300)
constexpr uint32_t SCANB_ROW_B      = 160u;     //  5 * 32 B -> bank-free!
constexpr uint32_t SCANB_OFF        = 0x1B300u; // 82,080 B (513 x 160 B -> 0x2F3A0 < 0x30000!)

// ---- Pass 3: Walk Buffers (SCANB is 100% dead!) ----
constexpr uint32_t CUT_F32_OFF      = 0x1B300u; // 16,640 B (65 x 256 B, BG1 vs CUT_H BG0 -> 0x1F400)
constexpr uint32_t MASS_F32_OFF     = 0x1F400u; // 16,640 B (65 x 256 B, BG0 vs MASS_H BG1 -> 0x23500)
// Reuses dead CUT_H/MASS_H [0x17200..0x1B100) after f16->f32 conversion!
constexpr uint32_t W_FINE_OFF       = 0x17200u; //  4,096 B (BG0 -> 0x18200)
constexpr uint32_t W_TBRC_OFF       = 0x18300u; //  4,096 B (BG1 -> 0x19300)
constexpr uint32_t W_COARSE_OFF     = 0x19400u; //  4,096 B (BG0 -> 0x1A400)
constexpr uint32_t W_SCR0_OFF       = 0x1A400u; //    256 B (BG0)
constexpr uint32_t W_SCR1_OFF       = 0x1A500u; //    256 B (BG1)
constexpr uint32_t W_SCR2_OFF       = 0x1A600u; //    512 B (+0 BG0, +256 BG1 -> 0x1A800)
constexpr uint32_t W_SCR3_OFF       = 0x1A900u; //    768 B (+0 BG1, +256 BG0, +512 BG1 -> 0x1AC00)
constexpr uint32_t W_FMASK_OFF      = 0x1AC00u; //    256 B (BG0)
constexpr uint32_t W_SCR4_OFF       = 0x1AD00u; //    256 B (BG1)
constexpr uint32_t W_R_IDX_OFF      = 0x1AE00u; //    256 B (BG0)
constexpr uint32_t W_R_HI_OFF       = 0x1AF00u; //    256 B (BG1)
constexpr uint32_t W_R_LO_OFF       = 0x1B000u; //    256 B (BG0 -> 0x1B100 < 0x1B300!)

constexpr uint32_t COL_D_OFF        = 0x23500u; //  2,048 B -> 0x23D00
constexpr uint32_t COL_CS8_OFF      = 0x23E00u; //  2,048 B -> 0x24600
constexpr uint32_t COL_IDX4_OFF     = 0x24600u; //  2,048 B -> 0x24E00
constexpr uint32_t SEED_SLOT_OFF    = 0x24E00u; //    256 B -> 0x24F00
constexpr uint32_t H0_OUT0_OFF      = 0x24F00u; //    256 B -> 0x25000
constexpr uint32_t H0_COLD_OFF      = 0x25000u; //    256 B -> 0x25100
constexpr uint32_t H0_COLCS8_OFF    = 0x25100u; //    256 B -> 0x25200
constexpr uint32_t W_PRV_S2_OFF     = 0x25200u; //    256 B
constexpr uint32_t W_CUR_CS8_OFF    = 0x25300u; //    256 B
constexpr uint32_t W_NXT_C32_OFF    = 0x25400u; //    256 B
constexpr uint32_t W_PRV_PB0_OFF    = 0x25500u; //    256 B
constexpr uint32_t W_PRV_PB1_OFF    = 0x25600u; //    256 B
constexpr uint32_t W_NXT_S2_OFF     = 0x25700u; //    256 B
constexpr uint32_t W_NXT_PB0_OFF    = 0x25800u; //    256 B
constexpr uint32_t W_NXT_PB1_OFF    = 0x25900u; //    256 B -> 0x25A00
constexpr uint32_t W_OUTSTEP_STRIDE = 288u;     //  9 * 32 B
constexpr uint32_t W_OUTSTEP_OFF    = 0x25A00u; // 13,824 B (48 x 288 B -> 0x29000 < 0x30000!)

// ---- Stage 4 Epilogue Buffers (reuses dead P_OFF [0x05200..0x0F800)!) ----
constexpr uint32_t S4_TRANS_OFF     = 0x05200u; // 16,384 B (64 x 64 u32 -> 0x09200)
constexpr uint32_t S4_MASK_OFF      = 0x09200u; //    512 B -> 0x09400
constexpr uint32_t S4_PACK_OFF      = 0x09400u; //  8,448 B (64 x 33 u32 -> 0x0B500)
constexpr uint32_t S4_OUT64_OFF     = 0x0B600u; // 16,896 B (64 x 33 i64 -> 0x0F800)

template <typename T>
__aicore__ __attribute__((always_inline)) __ubuf__ T *UbSPtr(uint32_t byteOff) {
    return reinterpret_cast<__ubuf__ T *>(static_cast<uintptr_t>(byteOff));
}

template <uint32_t SRC_BASE, uint32_t SRC_STEP, uint32_t DST_BASE, uint32_t DST_STEP, bool HI_BANK = false>
__aicore__ __attribute__((always_inline)) void SetVa16LinearConst() {
    uint64_t s0[8] = {
        SRC_BASE + 0u * SRC_STEP, SRC_BASE + 1u * SRC_STEP, SRC_BASE + 2u * SRC_STEP, SRC_BASE + 3u * SRC_STEP,
        SRC_BASE + 4u * SRC_STEP, SRC_BASE + 5u * SRC_STEP, SRC_BASE + 6u * SRC_STEP, SRC_BASE + 7u * SRC_STEP
    };
    uint64_t s1[8] = {
        SRC_BASE + 8u * SRC_STEP,  SRC_BASE + 9u * SRC_STEP,  SRC_BASE + 10u * SRC_STEP, SRC_BASE + 11u * SRC_STEP,
        SRC_BASE + 12u * SRC_STEP, SRC_BASE + 13u * SRC_STEP, SRC_BASE + 14u * SRC_STEP, SRC_BASE + 15u * SRC_STEP
    };
    uint64_t d0[8] = {
        DST_BASE + 0u * DST_STEP, DST_BASE + 1u * DST_STEP, DST_BASE + 2u * DST_STEP, DST_BASE + 3u * DST_STEP,
        DST_BASE + 4u * DST_STEP, DST_BASE + 5u * DST_STEP, DST_BASE + 6u * DST_STEP, DST_BASE + 7u * DST_STEP
    };
    uint64_t d1[8] = {
        DST_BASE + 8u * DST_STEP,  DST_BASE + 9u * DST_STEP,  DST_BASE + 10u * DST_STEP, DST_BASE + 11u * DST_STEP,
        DST_BASE + 12u * DST_STEP, DST_BASE + 13u * DST_STEP, DST_BASE + 14u * DST_STEP, DST_BASE + 15u * DST_STEP
    };
    if constexpr (!HI_BANK) {
        set_va_reg_sb(VA2, s0);
        set_va_reg_sb(VA3, s1);
        set_va_reg_sb(VA0, d0);
        set_va_reg_sb(VA1, d1);
    } else {
        set_va_reg_sb(VA6, s0);
        set_va_reg_sb(VA7, s1);
        set_va_reg_sb(VA4, d0);
        set_va_reg_sb(VA5, d1);
    }
}

__aicore__ __attribute__((always_inline)) void SetVa16CoarseAll16(uint32_t mBlocks) {
    uint64_t s0[8];
    uint64_t s1[8];
    for (uint32_t i = 0u; i < 8u; ++i) {
        s0[i] = (i < mBlocks) ? (BLKSCR_OFF + i * 128u) : PAD4096_OFF;
    }
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t idx = i + 8u;
        s1[i] = (idx < mBlocks) ? (BLKSCR_OFF + idx * 128u) : PAD4096_OFF;
    }
    uint64_t d0[8] = {
        COARSE_OFF + 0u * 32u, COARSE_OFF + 1u * 32u, COARSE_OFF + 2u * 32u, COARSE_OFF + 3u * 32u,
        COARSE_OFF + 4u * 32u, COARSE_OFF + 5u * 32u, COARSE_OFF + 6u * 32u, COARSE_OFF + 7u * 32u
    };
    uint64_t d1[8] = {
        COARSE_OFF + 8u * 32u,  COARSE_OFF + 9u * 32u,  COARSE_OFF + 10u * 32u, COARSE_OFF + 11u * 32u,
        COARSE_OFF + 12u * 32u, COARSE_OFF + 13u * 32u, COARSE_OFF + 14u * 32u, COARSE_OFF + 15u * 32u
    };
    set_va_reg_sb(VA2, s0);
    set_va_reg_sb(VA3, s1);
    set_va_reg_sb(VA0, d0);
    set_va_reg_sb(VA1, d1);
}

__aicore__ __attribute__((always_inline)) void SetVa16S4Stride256(uint32_t srcBase, uint32_t dstBase) {
    uint64_t s0[8], s1[8];
    for (uint32_t i = 0u; i < 8u; ++i) {
        s0[i] = srcBase + i * W_OUTSTEP_STRIDE;
        s1[i] = srcBase + (i + 8u) * W_OUTSTEP_STRIDE;
    }
    uint64_t d0[8] = {
        dstBase +   0u, dstBase +  32u, dstBase + 256u, dstBase + 288u,
        dstBase + 512u, dstBase + 544u, dstBase + 768u, dstBase + 800u
    };
    uint64_t d1[8] = {
        dstBase + 1024u, dstBase + 1056u, dstBase + 1280u, dstBase + 1312u,
        dstBase + 1536u, dstBase + 1568u, dstBase + 1792u, dstBase + 1824u
    };
    set_va_reg_sb(VA2, s0);
    set_va_reg_sb(VA3, s1);
    set_va_reg_sb(VA0, d0);
    set_va_reg_sb(VA1, d1);
}

// General In-Place 160B Bank-Free L5 Brent-Kung for M blocks of 32 (M in [1..16], covers E <= 512!)
__aicore__ __attribute__((always_inline)) void InPlaceBrentKung160BGen(
    uint64_t rowMask, uint32_t mBlocks, uint32_t nE32) {
    __ubuf__ half *X  = UbPtr<half>(SCANB_OFF);
    __ubuf__ half *bA = UbPtr<half>(BLKSCR_OFF);
    __ubuf__ half *bB = UbPtr<half>(BLKSCR2_OFF);
    half hZero = static_cast<half>(0.0f);

    RawMaskFull();
    // Clear trailing bA rows [mBlocks .. 17]
    vector_dup(bA, hZero, 9u, 1, 1, 8, 0);
    PipeBarrier<PIPE_V>();

    set_vector_mask(0ULL, rowMask);
    const uint32_t r1 = mBlocks << 4u;
    if (r1 <= 255u) {
        vadd(X + 1u * 80u, X + 1u * 80u, X + 0u * 80u, static_cast<uint8_t>(r1), 1, 1, 1, 10, 10, 10);
    } else {
        vadd(X + 1u * 80u,   X + 1u * 80u,   X + 0u * 80u,   128u, 1, 1, 1, 10, 10, 10);
        vadd(X + 257u * 80u, X + 257u * 80u, X + 256u * 80u, 128u, 1, 1, 1, 10, 10, 10);
    }
    PipeBarrier<PIPE_V>();
    vadd(X +  3u * 80u, X +  3u * 80u, X +  1u * 80u, static_cast<uint8_t>(mBlocks << 3u), 1, 1, 1, 20, 20, 20);
    PipeBarrier<PIPE_V>();
    vadd(X +  7u * 80u, X +  7u * 80u, X +  3u * 80u, static_cast<uint8_t>(mBlocks << 2u), 1, 1, 1, 40, 40, 40);
    PipeBarrier<PIPE_V>();
    vadd(X + 15u * 80u, X + 15u * 80u, X +  7u * 80u, static_cast<uint8_t>(mBlocks << 1u), 1, 1, 1, 80, 80, 80);
    PipeBarrier<PIPE_V>();
    vadd(bA,            X + 31u * 80u, X + 15u * 80u, static_cast<uint8_t>(mBlocks), 1, 1, 1, 4, 160, 160);
    PipeBarrier<PIPE_V>();

    if (mBlocks > 1u) {
        // 4-step Hillis-Steele inclusive scan across up to 16 block totals (18-row safe buffer)
        vadds(bB, bA, hZero, 1, 1, 1, 8, 8);
        set_vector_mask(rowMask, rowMask);
        vadd(bB +  64u, bA +  64u, bA, 8u, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vadds(bA, bB, hZero, 1, 1, 1, 8, 8);
        vadd(bA + 128u, bB + 128u, bB, 7u, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vadds(bB, bA, hZero, 2, 1, 1, 8, 8);
        vadd(bB + 256u, bA + 256u, bA, 6u, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vadds(bA, bB, hZero, 4, 1, 1, 8, 8);
        vadd(bA + 512u, bB + 512u, bB, 4u, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
    }

    set_vector_mask(0ULL, rowMask);
    vadds(X + 31u * 80u, bA, hZero, static_cast<uint8_t>(mBlocks), 1, 1, 160, 4);
    if (mBlocks > 1u) {
        vadd(X + 47u * 80u, X + 47u * 80u, bA, static_cast<uint8_t>(mBlocks - 1u), 1, 1, 1, 160, 160, 4);
    }
    PipeBarrier<PIPE_V>();
    vadd(X + 23u * 80u, X + 23u * 80u, X + 15u * 80u, static_cast<uint8_t>((mBlocks << 1u) - 1u), 1, 1, 1, 80, 80, 80);
    PipeBarrier<PIPE_V>();
    vadd(X + 11u * 80u, X + 11u * 80u, X +  7u * 80u, static_cast<uint8_t>((mBlocks << 2u) - 1u), 1, 1, 1, 40, 40, 40);
    PipeBarrier<PIPE_V>();
    SetVa16CoarseAll16(mBlocks);
    vadd(X +  5u * 80u, X +  5u * 80u, X +  3u * 80u, static_cast<uint8_t>((mBlocks << 3u) - 1u), 1, 1, 1, 20, 20, 20);
    PipeBarrier<PIPE_V>();
    SetVa16LinearConst<SCANB_OFF + 0u, SCANB_ROW_B, P_OFF + 0u * P_STRIDE, P_STRIDE, true>();
    vadd(X +  2u * 80u, X +  2u * 80u, X +  1u * 80u, static_cast<uint8_t>((mBlocks << 4u) - 1u), 1, 1, 1, 10, 10, 10);
    PipeBarrier<PIPE_V>();
    if ((mBlocks << 5u) == nE32) {
        // Exact multiple of 32 (e.g. E=256, 448, 512): finalize X[E] = X[E-1] + w[E-1]!
        vadd(X + nE32 * 80u, X + nE32 * 80u, X + (nE32 - 1u) * 80u, 1u, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
    }
    RawMaskFull();
}

// Per-core [wBeg, wBeg + wCnt) exact fallback (handles OOB col/seed, K==0, K>64, unaligned GM!)
template <typename DT_RAND>
__aicore__ __attribute__((cold, noinline, section(".text.unlikely"))) void RunV66GenColdFallbackFromUb() {
    const __ubuf__ uint64_t *argSave = UbPtr<uint64_t>(ARGSAVE_OFF);
    const __gm__ int64_t *rpGm = reinterpret_cast<const __gm__ int64_t *>(argSave[0]);
    const __gm__ int64_t *clGm = reinterpret_cast<const __gm__ int64_t *>(argSave[1]);
    const __gm__ int64_t *spGm = reinterpret_cast<const __gm__ int64_t *>(argSave[2]);
    const __gm__ DT_RAND *rdGm = reinterpret_cast<const __gm__ DT_RAND *>(argSave[3]);
    __gm__ int64_t *outGm      = reinterpret_cast<__gm__ int64_t *>(argSave[4]);
    const __gm__ RandomWalkTilingData *td = reinterpret_cast<const __gm__ RandomWalkTilingData *>(argSave[5]);
    const uint32_t wBeg = static_cast<uint32_t>(argSave[7]);
    const uint32_t wCnt = static_cast<uint32_t>(argSave[8]);
    if (wCnt == 0u) return;

    const uint32_t nN32 = static_cast<uint32_t>(td->numNodes);
    const uint32_t nE32 = static_cast<uint32_t>(td->numEdges);
    const uint32_t wl   = td->walkLength;
    const uint32_t os   = wl + 1u;
    const uint64_t uN   = static_cast<uint64_t>(nN32);
    const uint64_t uE   = static_cast<uint64_t>(nE32);
    const int64_t  nE64 = static_cast<int64_t>(nE32);
    const uint32_t wP   = td->intWP;
    const uint32_t w1   = td->intW1;
    const uint32_t wQ   = td->intWQ;
    const bool qIsOne   = ((td->flags & RW_FLAG_Q_IS_ONE) != 0u);
    constexpr uint32_t QSHIFT = IsHalfType<DT_RAND>::value ? 24u : 43u;

    constexpr uint32_t FB_RP_OFF   = 0x00000u; // 1,280 B
    constexpr uint32_t FB_COL_OFF  = 0x00500u; // 4,096 B
    constexpr uint32_t FB_SEED_OFF = 0x01500u; //   512 B
    constexpr uint32_t FB_RAND_OFF = 0x01700u; // 8,192 B
    constexpr uint32_t FB_OUT_OFF  = 0x03700u; // 16,896 B

    SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
    RawGmToUb(FB_RP_OFF, rpGm, nN32 + 1u);
    RawGmToUb(FB_COL_OFF, clGm, nE32);
    RawGmToUb(FB_SEED_OFF, spGm + wBeg, wCnt);
    RawGmToUb(FB_RAND_OFF, rdGm + static_cast<uint64_t>(wBeg) * wl, wCnt * wl);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);

    const __ubuf__ int64_t *rpUb  = UbPtr<int64_t>(FB_RP_OFF);
    const __ubuf__ int64_t *colUb = UbPtr<int64_t>(FB_COL_OFF);
    const __ubuf__ int64_t *spUb  = UbPtr<int64_t>(FB_SEED_OFF);
    const __ubuf__ DT_RAND *rdUb  = UbPtr<DT_RAND>(FB_RAND_OFF);
    __ubuf__ int64_t *outUb       = UbPtr<int64_t>(FB_OUT_OFF);

    // Unpack rowptr + check if all col in [0, N) for fast 128-bit register bitset!
    int16_t rpI16[130];
    uint8_t colU8[512];
    for (uint32_t i = 0u; i <= nN32; ++i) {
        const int64_t x = rpUb[i];
        rpI16[i] = (x < 0) ? static_cast<int16_t>(-1)
                           : ((x > nE64) ? static_cast<int16_t>(nE32) : static_cast<int16_t>(x));
    }
    bool allColIn = true;
    for (uint32_t e = 0u; e < nE32; ++e) {
        const uint64_t x = static_cast<uint64_t>(colUb[e]);
        if (x >= uN) { allColIn = false; break; }
        colU8[e] = static_cast<uint8_t>(x);
    }

    int32_t cachedPrev = -1;
    uint64_t inPLo = 0ULL, inPHi = 0ULL;

    for (uint32_t i = 0u; i < wCnt; ++i) {
        int64_t v = spUb[i];
        int64_t prev = v;
        __ubuf__ int64_t *oRow = outUb + i * os;
        oRow[0] = v;
        for (uint32_t s = 0u; s < wl; ++s) {
            int64_t nxt = v;
            if (static_cast<uint64_t>(v) < uN) {
                const uint32_t vu = static_cast<uint32_t>(v);
                const int32_t stI = static_cast<int32_t>(rpI16[vu]);
                const int32_t enI = static_cast<int32_t>(rpI16[vu + 1u]);
                if (stI >= 0 && static_cast<uint32_t>(stI) < nE32 && enI > stI) {
                    const uint32_t st  = static_cast<uint32_t>(stI);
                    const uint32_t en  = static_cast<uint32_t>(enI);
                    const uint32_t deg = en - st;
                    uint64_t q = 0ULL;
                    if constexpr (IsHalfType<DT_RAND>::value) {
                        q = DecodeHalfBitsQ24Leaf(reinterpret_cast<const __ubuf__ uint16_t *>(rdUb)[i * wl + s]);
                    } else {
                        q = DecodeFloatBitsQ43Leaf(reinterpret_cast<const __ubuf__ uint32_t *>(rdUb)[i * wl + s]);
                    }
                    if (deg == 1u) {
                        nxt = colUb[st];
                    } else if (s == 0u) {
                        uint32_t idx = static_cast<uint32_t>((q * static_cast<uint64_t>(deg)) >> QSHIFT);
                        if (idx >= deg) idx = deg - 1u;
                        nxt = colUb[st + idx];
                    } else if (allColIn && static_cast<uint64_t>(prev) < uN) {
                        const uint32_t prevU = static_cast<uint32_t>(prev);
                        if (static_cast<int32_t>(prevU) != cachedPrev) {
                            inPLo = 0ULL; inPHi = 0ULL;
                            if (qIsOne) {
                                inPLo = ~0ULL; inPHi = ~0ULL;
                            } else {
                                const int32_t psI = static_cast<int32_t>(rpI16[prevU]);
                                const int32_t peI = static_cast<int32_t>(rpI16[prevU + 1u]);
                                if (psI >= 0 && static_cast<uint32_t>(psI) < nE32 && peI > psI) {
                                    for (uint32_t e = static_cast<uint32_t>(psI); e < static_cast<uint32_t>(peI); ++e) {
                                        const uint32_t u = static_cast<uint32_t>(colU8[e]);
                                        if (u < 64u) inPLo |= (1ULL << u);
                                        else         inPHi |= (1ULL << (u - 64u));
                                    }
                                }
                            }
                            cachedPrev = static_cast<int32_t>(prevU);
                        }
                        uint32_t totW = 0u;
                        for (uint32_t e = st; e < en; ++e) {
                            const uint32_t u = static_cast<uint32_t>(colU8[e]);
                            uint32_t ew = (u == prevU) ? wP
                                : ((((u < 64u ? inPLo : inPHi) >> (u & 63u)) & 1ULL) ? w1 : wQ);
                            totW += ew;
                        }
                        uint32_t tgt = static_cast<uint32_t>((q * static_cast<uint64_t>(totW)) >> QSHIFT);
                        if (tgt >= totW) tgt = totW - 1u;
                        uint32_t acc = 0u;
                        nxt = static_cast<int64_t>(colU8[en - 1u]);
                        for (uint32_t e = st; e < en; ++e) {
                            const uint32_t u = static_cast<uint32_t>(colU8[e]);
                            uint32_t ew = (u == prevU) ? wP
                                : ((((u < 64u ? inPLo : inPHi) >> (u & 63u)) & 1ULL) ? w1 : wQ);
                            acc += ew;
                            if (acc > tgt) { nxt = static_cast<int64_t>(u); break; }
                        }
                    } else {
                        const bool prevIn = (static_cast<uint64_t>(prev) < uN);
                        int64_t ps = 0, pe = 0;
                        if (!qIsOne && prevIn) {
                            ps = rpUb[prev]; pe = rpUb[prev + 1];
                            if (pe > nE64) pe = nE64;
                            if (static_cast<uint64_t>(ps) >= uE || pe <= ps) { ps = 0; pe = 0; }
                            if (static_cast<int32_t>(prev) != cachedPrev) {
                                inPLo = 0ULL; inPHi = 0ULL;
                                for (int64_t j = ps; j < pe; ++j) {
                                    const uint64_t u = static_cast<uint64_t>(colUb[j]);
                                    if (u < 64ULL) inPLo |= (1ULL << u);
                                    else if (u < 128ULL) inPHi |= (1ULL << (u - 64ULL));
                                }
                                cachedPrev = static_cast<int32_t>(prev);
                            }
                        }
                        uint32_t totW = 0u;
                        for (uint32_t k = 0u; k < deg; ++k) {
                            const int64_t x = colUb[st + k];
                            uint32_t w = qIsOne ? w1 : wQ;
                            if (x == prev) w = wP;
                            else if (!qIsOne && prevIn) {
                                const uint64_t ux = static_cast<uint64_t>(x);
                                if (ux < 128ULL) {
                                    if ((((ux < 64ULL ? inPLo : inPHi) >> (ux & 63ULL)) & 1ULL) != 0ULL) w = w1;
                                } else {
                                    for (int64_t j = ps; j < pe; ++j) if (colUb[j] == x) { w = w1; break; }
                                }
                            }
                            totW += w;
                        }
                        uint32_t tgt = static_cast<uint32_t>((q * static_cast<uint64_t>(totW)) >> QSHIFT);
                        if (tgt >= totW) tgt = totW - 1u;
                        uint32_t acc = 0u, pick = deg - 1u;
                        for (uint32_t k = 0u; k < deg; ++k) {
                            const int64_t x = colUb[st + k];
                            uint32_t w = qIsOne ? w1 : wQ;
                            if (x == prev) w = wP;
                            else if (!qIsOne && prevIn) {
                                const uint64_t ux = static_cast<uint64_t>(x);
                                if (ux < 128ULL) {
                                    if ((((ux < 64ULL ? inPLo : inPHi) >> (ux & 63ULL)) & 1ULL) != 0ULL) w = w1;
                                } else {
                                    for (int64_t j = ps; j < pe; ++j) if (colUb[j] == x) { w = w1; break; }
                                }
                            }
                            acc += w;
                            if (acc > tgt) { pick = k; break; }
                        }
                        nxt = colUb[st + pick];
                    }
                }
            }
            prev = v; v = nxt;
            oRow[s + 1u] = v;
        }
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    RawUbToGm(outGm + static_cast<uint64_t>(wBeg) * os, FB_OUT_OFF, wCnt * os);
}

__aicore__ __attribute__((always_inline)) uint8_t StRepLv(uint32_t nE32, uint32_t lv) {
    const uint32_t len = 1u << lv;
    if (nE32 < len) return 0u;
    return static_cast<uint8_t>(((nE32 - len + 1u) + 7u) >> 3u);
}

template <typename DT_RAND>
__aicore__ __attribute__((noinline, section(".text.unlikely"))) void RunSmallBiasedV66Gen(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out,
    const __gm__ RandomWalkTilingData *td) {
    AscendC::ICachePreLoad(8);
    const uint32_t B = td->batchSize;
    const uint32_t c = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t wBeg = c << 6u;
    if (wBeg >= B) return;
    const uint32_t wCnt = ((B - wBeg) > 64u) ? 64u : (B - wBeg);

    const uint32_t nN32 = static_cast<uint32_t>(td->numNodes);
    const uint32_t nE32 = static_cast<uint32_t>(td->numEdges);
    const uint32_t wl   = td->walkLength;
    const uint32_t os   = wl + 1u;
    const uint32_t wP   = td->intWP;
    const uint32_t w1   = td->intW1;
    const uint32_t wQ   = ((td->flags & RW_FLAG_Q_IS_ONE) != 0u) ? td->intW1 : td->intWQ;

    const __gm__ int64_t *rpGm = reinterpret_cast<const __gm__ int64_t *>(rowptr);
    const __gm__ int64_t *clGm = reinterpret_cast<const __gm__ int64_t *>(col);
    const __gm__ int64_t *spGm = reinterpret_cast<const __gm__ int64_t *>(seed);
    const __gm__ DT_RAND *rdGm = reinterpret_cast<const __gm__ DT_RAND *>(rand);

    // Save args & range for cold fallback / epilogue
    __ubuf__ uint64_t *argSave = UbSPtr<uint64_t>(ARGSAVE_OFF);
    argSave[0] = reinterpret_cast<uint64_t>(rowptr);
    argSave[1] = reinterpret_cast<uint64_t>(col);
    argSave[2] = reinterpret_cast<uint64_t>(seed);
    argSave[3] = reinterpret_cast<uint64_t>(rand);
    argSave[4] = reinterpret_cast<uint64_t>(out);
    argSave[5] = reinterpret_cast<uint64_t>(td);
    argSave[7] = static_cast<uint64_t>(wBeg);
    argSave[8] = static_cast<uint64_t>(wCnt);

    // 1. Fire 4 parallel input DMAs immediately (RawGmToUb handles any alignment & size!)
    RawGmToUb(S0_RP_OFF, rpGm, nN32 + 1u);
    RawGmToUb(S0_COL_OFF, clGm, nE32);
    RawGmToUb(S0_SEED_OFF, spGm + wBeg, wCnt);
    if constexpr (IsHalfType<DT_RAND>::value) {
        RawGmToUb(S0_RAND_H_OFF, rdGm + static_cast<uint64_t>(wBeg) * wl, wCnt * wl);
    } else {
        RawGmToUb(RAND_F32_RAW_OFF, rdGm + static_cast<uint64_t>(wBeg) * wl, wCnt * wl);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    // 2. PIPE_S init: IOTA[0..7], P2[0..15], mN[0..N-1], m1_N[1..N]
    {
        __ubuf__ uint64_t *io = UbSPtr<uint64_t>(IOTA_OFF);
        io[0] = 0x0000000100000000ULL;
        io[1] = 0x0000000300000002ULL;
        io[2] = 0x0000000500000004ULL;
        io[3] = 0x0000000700000006ULL;
        __ubuf__ uint64_t *p2 = UbSPtr<uint64_t>(P2_OFF);
        p2[0] = 0x0008000400020001ULL;
        p2[1] = 0x0080004000200010ULL;
        p2[2] = 0x0800040002000100ULL;
        p2[3] = 0x8000400020001000ULL;

        __ubuf__ uint64_t *mN = UbSPtr<uint64_t>(P1_M100_OFF);
        mN[0] = (nN32 >= 64u) ? ~0ULL : ((1ULL << nN32) - 1ULL);
        mN[1] = (nN32 <= 64u) ? 0ULL : ((nN32 == 128u) ? ~0ULL : ((1ULL << (nN32 - 64u)) - 1ULL));
        mN[2] = 0ULL;
        mN[3] = 0ULL;
        mN[4] = (nN32 >= 63u) ? ~1ULL : (((1ULL << nN32) - 1ULL) << 1u);
        mN[5] = (nN32 <= 63u) ? 0ULL : ((nN32 >= 127u) ? ~0ULL : ((1ULL << (nN32 - 63u)) - 1ULL));
        mN[6] = (nN32 == 128u) ? 1ULL : 0ULL;
        mN[7] = 0ULL;
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);

    const uint8_t repRp    = static_cast<uint8_t>((nN32 + 64u) >> 6u); // 1..3
    const uint8_t repE     = static_cast<uint8_t>((nE32 + 63u) >> 6u); // 1..8
    const uint8_t stRep0   = static_cast<uint8_t>((nE32 + 7u) >> 3u);  // 1..64
    const uint8_t repRand  = static_cast<uint8_t>((wCnt * wl + 63u) >> 6u); // 1..32
    const uint32_t mBlocks = (nE32 + 31u) >> 5u; // 1..16

    SetMaskNorm();
    RawMaskFull();
    float fZero = 0.0f;
    float fOne  = 1.0f;
    float fN    = static_cast<float>(static_cast<int32_t>(nN32));
    float fE    = static_cast<float>(static_cast<int32_t>(nE32));
    int32_t c0  = 0;
    half hWP    = static_cast<half>(static_cast<int32_t>(wP));
    half hW1    = static_cast<half>(static_cast<int32_t>(w1));
    half hWQ    = static_cast<half>(static_cast<int32_t>(wQ));

    vector_dup(UbPtr<float>(ZERO32_OFF),          fZero, 1, 1, 1, 8, 0);
    vector_dup(UbPtr<float>(C_FE_OFF),            fE, 1, 1, 1, 8, 0);
    vector_dup(UbPtr<half>(HWQ32_OFF),            hWQ, 1, 1, 1, 8, 0);
    vector_dup(UbPtr<half>(HWO32_OFF),            hW1, 1, 1, 1, 8, 0);
    vector_dup(UbPtr<half>(HWP32_OFF),            hWP, 1, 1, 1, 8, 0);
    vector_dup(UbPtr<uint16_t>(PAD4096_OFF),      static_cast<uint16_t>(0x6C00u), 1, 1, 1, 8, 0);
    vector_dup(UbPtr<uint16_t>(P1_KEEPLO8_OFF),   static_cast<uint16_t>(0x00FFu), 1, 1, 1, 8, 0);
    vector_dup(UbPtr<uint32_t>(W_M_CUR_OFF),      0x00007F00u, 1, 1, 1, 8, 0);
    vector_dup(UbPtr<uint32_t>(W_M_PRV_OFF),      0x000000FCu, 1, 1, 1, 8, 0);
    vector_dup(UbPtr<int32_t>(W_CPSTRIDE_OFF),    static_cast<int32_t>(P_STRIDE >> 2u), 1, 1, 1, 8, 0);
    vector_dup(UbPtr<int32_t>(C_STLSTRIDE_OFF),   static_cast<int32_t>(ST_LVL_STRIDE), 1, 1, 1, 8, 0);
    vector_dup(UbPtr<int32_t>(COLI32_OFF),        c0, 8, 1, 1, 8, 0);
    vector_dup(UbPtr<int32_t>(SEEDI32_OFF),       c0, 1, 1, 1, 8, 0);
    vector_dup(UbPtr<uint32_t>(PTOSLOT_OFF),      0x00004000u, 2, 1, 1, 8, 0);
    vector_dup(UbPtr<int32_t>(P1_BIT32B_OFF),     c0, 16, 1, 1, 8, 0);
    vector_dup(UbPtr<int32_t>(P1_S0_T0_OFF),      c0, 8, 1, 1, 8, 0);
    vector_dup(UbPtr<int32_t>(P1_S0_T1_OFF),      c0, 8, 1, 1, 8, 0);
    vector_dup(UbPtr<float>(P1_S0_RPTMP_OFF),     fZero, 9, 1, 1, 8, 0);
    vector_dup(UbPtr<uint16_t>(P1_S0_M0_OFF),     static_cast<uint16_t>(0), 6, 1, 1, 8, 0);
    vector_dup(UbPtr<uint32_t>(P1_ACTID_OFF),     0u, 2, 1, 1, 8, 0);
    vector_dup(UbPtr<int32_t>(H0_TMP0_OFF),       static_cast<int32_t>(wl << 2u), 1, 1, 1, 8, 0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    PipeBarrier<PIPE_V>();

    // Hide IOTA[0..127] + BIT32B[0..127] + NODE_D + H0_RIDX behind MTE2!
    {
        __ubuf__ int32_t *iotaI = UbPtr<int32_t>(IOTA_OFF);
        __ubuf__ int16_t *bit32 = UbPtr<int16_t>(P1_BIT32B_OFF);
        __ubuf__ int16_t *p2Bc  = UbPtr<int16_t>(P1_P2BCAST_OFF);
        vbrcb(UbPtr<uint16_t>(P1_P2BCAST_OFF), UbPtr<uint16_t>(P2_OFF), 1, 8, 2);
        set_vector_mask(0ULL, 0xFFULL);
        vadds(iotaI + 8u, iotaI, static_cast<int32_t>(8), 1, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        set_vector_mask(0ULL, 0xFFFFULL);
        vadds(iotaI + 16u, iotaI, static_cast<int32_t>(16), 1, 1, 1, 8, 8);
        set_vector_mask(0x0001000100010001ULL, 0x0001000100010001ULL);
        vadds(bit32 + (0u << 8), p2Bc, static_cast<int16_t>(0), 2, 1, 1, 8, 8);
        set_vector_mask(0x0002000200020002ULL, 0x0002000200020002ULL);
        vadds(bit32 + (1u << 8), p2Bc, static_cast<int16_t>(0), 2, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadds(iotaI + 32u, iotaI, static_cast<int32_t>(32), 1, 1, 1, 8, 8);
        set_vector_mask(0x0004000400040004ULL, 0x0004000400040004ULL);
        vadds(bit32 + (2u << 8), p2Bc, static_cast<int16_t>(0), 2, 1, 1, 8, 8);
        set_vector_mask(0x0008000800080008ULL, 0x0008000800080008ULL);
        vadds(bit32 + (3u << 8), p2Bc, static_cast<int16_t>(0), 2, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        RawMaskFull();
        vadds(iotaI + 64u, iotaI, static_cast<int32_t>(64), 1, 1, 1, 8, 8);
        vmins(UbPtr<int32_t>(H0_RIDX_OFF), iotaI, static_cast<int32_t>(wCnt - 1u), 1, 1, 1, 8, 8);
        set_vector_mask(0x0010001000100010ULL, 0x0010001000100010ULL);
        vadds(bit32 + (4u << 8), p2Bc, static_cast<int16_t>(0), 2, 1, 1, 8, 8);
        set_vector_mask(0x0020002000200020ULL, 0x0020002000200020ULL);
        vadds(bit32 + (5u << 8), p2Bc, static_cast<int16_t>(0), 2, 1, 1, 8, 8);
        set_vector_mask(0x0040004000400040ULL, 0x0040004000400040ULL);
        vadds(bit32 + (6u << 8), p2Bc, static_cast<int16_t>(0), 2, 1, 1, 8, 8);
        set_vector_mask(0x0080008000800080ULL, 0x0080008000800080ULL);
        vadds(bit32 + (7u << 8), p2Bc, static_cast<int16_t>(0), 2, 1, 1, 8, 8);
        RawMaskFull();
        PipeBarrier<PIPE_V>();

        set_cmpmask(UbPtr<float>(C_FE_OFF));
        vshl(UbPtr<uint32_t>(NODE_D_OFF), UbPtr<uint32_t>(IOTA_OFF), 16u, 2, 1, 1, 8, 8);
        vmul(UbPtr<int32_t>(H0_RIDX_OFF), UbPtr<int32_t>(H0_RIDX_OFF), UbPtr<int32_t>(H0_TMP0_OFF), 1, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
    }

    // ========================================================================
    // STAGE 1A: Parse rowptr/col/seed/rand + Build ST[0]!
    // ========================================================================
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    {
        __ubuf__ uint8_t *m0 = UbPtr<uint8_t>(P1_S0_M0_OFF);
        __ubuf__ uint8_t *m1 = UbPtr<uint8_t>(P1_S0_M0_OFF + 256u);
        __ubuf__ uint8_t *m2 = UbPtr<uint8_t>(P1_S0_M0_OFF + 512u);
        __ubuf__ uint8_t *m3 = UbPtr<uint8_t>(P1_S0_M0_OFF + 768u);
        __ubuf__ uint8_t *m4 = UbPtr<uint8_t>(P1_S0_M0_OFF + 1024u);
        __ubuf__ uint8_t *m5 = UbPtr<uint8_t>(P1_S0_M0_OFF + 1280u);
        __ubuf__ float *rawF    = UbPtr<float>(P1_S0_RPTMP_OFF);
        __ubuf__ float *hiF     = UbPtr<float>(P1_S0_RPTMP_OFF + 768u);
        __ubuf__ float *rawEndF = UbPtr<float>(P1_S0_T1_OFF + 1024u);
        __ubuf__ float *startF  = UbPtr<float>(P1_S0_T1_OFF + 1536u);

        SetMaskCount();
        set_vector_mask(0ULL, static_cast<uint64_t>(nN32 + 1u));
        vconv_s642f32r(rawF, UbPtr<int64_t>(S0_RP_OFF), 1, 1, 1, 4, 8);
        set_vector_mask(0ULL, static_cast<uint64_t>(nE32 << 1u));
        vreducev2(UbPtr<uint32_t>(COLI32_OFF),   UbPtr<uint32_t>(S0_COL_OFF), UbPtr<uint32_t>(S0_COL_OFF), 1, 1, 1, 8, 1);
        vreducev2(UbPtr<uint32_t>(P1_S0_T0_OFF), UbPtr<uint32_t>(S0_COL_OFF), UbPtr<uint32_t>(S0_COL_OFF), 1, 1, 2, 8, 1);
        set_vector_mask(0ULL, static_cast<uint64_t>(wCnt << 1u));
        vreducev2(UbPtr<uint32_t>(SEEDI32_OFF),  UbPtr<uint32_t>(S0_SEED_OFF), UbPtr<uint32_t>(S0_SEED_OFF), 1, 1, 1, 8, 1);
        vreducev2(UbPtr<uint32_t>(P1_S0_T1_OFF), UbPtr<uint32_t>(S0_SEED_OFF), UbPtr<uint32_t>(S0_SEED_OFF), 1, 1, 2, 8, 1);
        SetMaskNorm();
        RawMaskFull();
        if constexpr (IsHalfType<DT_RAND>::value) {
            vconv_f162f32(UbPtr<float>(RAND_F32_RAW_OFF), UbPtr<half>(S0_RAND_H_OFF), repRand, 1, 1, 8, 4);
        } else {
            vmaxs(UbPtr<float>(RAND_F32_RAW_OFF), UbPtr<float>(RAND_F32_RAW_OFF), 0x1p-12f, repRand, 1, 1, 8, 8);
        }
        PipeBarrier<PIPE_V>();

        // S0_RP/COL/SEED/RAND_H are all dead now -> safe to write ST[0] after COLOFF32 is ready!
        if constexpr (IsHalfType<DT_RAND>::value) {
            vmaxs(UbPtr<float>(RAND_F32_RAW_OFF), UbPtr<float>(RAND_F32_RAW_OFF), fZero, repRand, 1, 1, 8, 8);
        } else {
            vmins(UbPtr<float>(RAND_F32_RAW_OFF), UbPtr<float>(RAND_F32_RAW_OFF), 0.9999999403953552f, repRand, 1, 1, 8, 8);
        }
        vmins(hiF, rawF, fE, repRp, 1, 1, 8, 8);
        vcmpvs_ge(UbPtr<uint8_t>(P1_S0_RPTMP_OFF + 1536u), rawF, fZero, 2, 1, 1, 8, 8);
        vconv_s322f32(UbPtr<float>(P1_S0_F32_OFF), UbPtr<int32_t>(COLI32_OFF), repE, 1, 1, 8, 8);
        vcmpvs_eq(m2, UbPtr<int32_t>(P1_S0_T0_OFF), c0, repE, 1, 1, 8, 8);
        vconv_s322f32(UbPtr<float>(P1_S0_T1_OFF + 512u), UbPtr<int32_t>(SEEDI32_OFF), 1, 1, 1, 8, 8);
        vcmpvs_eq(m5, UbPtr<int32_t>(P1_S0_T1_OFF), c0, 1, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        if constexpr (IsHalfType<DT_RAND>::value) {
            vmins(UbPtr<float>(RAND_F32_RAW_OFF), UbPtr<float>(RAND_F32_RAW_OFF), 0.99951171875f, repRand, 1, 1, 8, 8);
        }
        vsel(startF, hiF, UbPtr<uint8_t>(P1_S0_RPTMP_OFF + 1536u), 2, 1, 1, 1, 8, 8, 8, 1);
        vcmpvs_ge(m0, UbPtr<float>(P1_S0_F32_OFF), fZero, repE, 1, 1, 8, 8);
        vcmpvs_lt(m1, UbPtr<float>(P1_S0_F32_OFF), fN,    repE, 1, 1, 8, 8);
        vcmpvs_ge(m3, UbPtr<float>(P1_S0_T1_OFF + 512u), fZero, 1, 1, 1, 8, 8);
        vcmpvs_lt(m4, UbPtr<float>(P1_S0_T1_OFF + 512u), fN,    1, 1, 1, 8, 8);
        vmaxs(UbPtr<int32_t>(COLI32_OFF),  UbPtr<int32_t>(COLI32_OFF),  c0, repE, 1, 1, 8, 8);
        vmaxs(UbPtr<int32_t>(SEEDI32_OFF), UbPtr<int32_t>(SEEDI32_OFF), c0, 1, 1, 1, 8, 8);
        SetMaskCount();
        set_vector_mask(0ULL, static_cast<uint64_t>(nN32 + 1u));
        vreducev2(UbPtr<uint32_t>(P1_S0_T1_OFF + 1024u), UbPtr<uint32_t>(P1_S0_RPTMP_OFF + 768u),
                  UbPtr<uint32_t>(P1_M100_OFF + 32u), 1, 1, 0, 8, 1);
        SetMaskNorm();
        RawMaskFull();
        PipeBarrier<PIPE_V>();

        const int32_t nNM1 = static_cast<int32_t>(nN32 - 1u);
        vsub(UbPtr<float>(P1_S0_RPTMP_OFF), rawEndF, startF, 2, 1, 1, 1, 8, 8, 8);
        vconv_f322s32z(UbPtr<int32_t>(STI32_OFF), startF, 2, 1, 1, 8, 8);
        vconv_f322s32z(UbPtr<int32_t>(ENOFF128_OFF), rawEndF, 2, 1, 1, 8, 8);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(m0), reinterpret_cast<__ubuf__ uint16_t *>(m0),
             reinterpret_cast<__ubuf__ uint16_t *>(m1), 1, 1, 1, 1, 8, 8, 8);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(m3), reinterpret_cast<__ubuf__ uint16_t *>(m3),
             reinterpret_cast<__ubuf__ uint16_t *>(m4), 1, 1, 1, 1, 8, 8, 8);
        vmins(UbPtr<int32_t>(COLI32_OFF),  UbPtr<int32_t>(COLI32_OFF),  nNM1, repE, 1, 1, 8, 8);
        vmins(UbPtr<int32_t>(SEEDI32_OFF), UbPtr<int32_t>(SEEDI32_OFF), nNM1, 1, 1, 1, 8, 8);
        vgather(UbPtr<uint32_t>(H0_R0_OFF), UbPtr<uint32_t>(H0_RIDX_OFF), RAND_F32_RAW_OFF, 8, 1);
        PipeBarrier<PIPE_V>();

        vcmpvs_gt(UbPtr<uint8_t>(P1_S0_RPTMP_OFF + 1792u), UbPtr<float>(P1_S0_RPTMP_OFF), fZero, 2, 1, 1, 8, 8);
        // Clamp span <= 511.0f for log2 so span==512 uses lv=8 ([0..255] | [256..511]) cleanly!
        vmins(UbPtr<float>(P1_SPAN_OFF), UbPtr<float>(P1_S0_RPTMP_OFF), 511.0f, 2, 1, 1, 8, 8);
        vmaxs(UbPtr<float>(P1_S0_RPTMP_OFF), UbPtr<float>(P1_S0_RPTMP_OFF), fZero, 2, 1, 1, 8, 8);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(m0), reinterpret_cast<__ubuf__ uint16_t *>(m0),
             reinterpret_cast<__ubuf__ uint16_t *>(m2), 1, 1, 1, 1, 8, 8, 8);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(m3), reinterpret_cast<__ubuf__ uint16_t *>(m3),
             reinterpret_cast<__ubuf__ uint16_t *>(m5), 1, 1, 1, 1, 8, 8, 8);
        vshl(UbPtr<uint32_t>(COLOFF32_OFF),  UbPtr<uint32_t>(COLI32_OFF),  5u, repE, 1, 1, 8, 8);
        vshl(UbPtr<uint32_t>(SEED_IDX4_OFF), UbPtr<uint32_t>(SEEDI32_OFF), 2u, 1, 1, 1, 8, 8);
        vector_dup(UbPtr<int32_t>(ST_BASE_OFF + static_cast<uint32_t>(stRep0) * 256u), c0, 1, 1, 1, 8, 0);
        set_cmpmask(UbPtr<float>(ZERO32_OFF));
        PipeBarrier<PIPE_V>();

        vmaxs(UbPtr<float>(P1_SPAN_OFF), UbPtr<float>(P1_SPAN_OFF), fOne, 2, 1, 1, 8, 8);
        vconv_f322s32z(UbPtr<int32_t>(DEGI32_OFF), UbPtr<float>(P1_S0_RPTMP_OFF), 2, 1, 1, 8, 8);
        vand(UbPtr<uint16_t>(P1_S0_RPTMP_OFF + 1792u), UbPtr<uint16_t>(P1_S0_RPTMP_OFF + 1792u),
             UbPtr<uint16_t>(P1_M100_OFF), 1, 1, 1, 1, 8, 8, 8);
        vgatherb(UbPtr<uint16_t>(ST_BASE_OFF), UbPtr<uint32_t>(COLOFF32_OFF), P1_BIT32B_OFF, 8, 1, stRep0);
        PipeBarrier<PIPE_V>();
    }

    // ========================================================================
    // STAGE 1B-1: SparseTable ST[1..maxLv] || Hop 0 + ACTID + STOFF/ENOFF_ACT!
    // ========================================================================
    {
        // Lv 1
        vshr(UbPtr<uint32_t>(P1_SPAN_OFF), UbPtr<uint32_t>(P1_SPAN_OFF), 23u, 2, 1, 1, 8, 8, false);
        vsel(UbPtr<float>(STI32_OFF),    UbPtr<float>(STI32_OFF),    UbPtr<uint8_t>(P1_S0_RPTMP_OFF + 1792u), 2, 1, 1, 1, 8, 8, 8, 1);
        vsel(UbPtr<float>(ENOFF128_OFF), UbPtr<float>(ENOFF128_OFF), UbPtr<uint8_t>(P1_S0_RPTMP_OFF + 1792u), 2, 1, 1, 1, 8, 8, 8, 1);
        SetMaskCount();
        set_vector_mask(0ULL, 128ULL);
        vreducev2(UbPtr<uint32_t>(P1_ACTID_OFF), UbPtr<uint32_t>(IOTA_OFF), UbPtr<uint32_t>(P1_S0_RPTMP_OFF + 1792u), 1, 1, 0, 8, 1);
        SetMaskNorm();
        RawMaskFull();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        vgather(UbPtr<uint32_t>(H0_TMP2_OFF), UbPtr<uint32_t>(SEED_IDX4_OFF), DEGI32_OFF, 8, 1);
        if (uint8_t r = StRepLv(nE32, 1u)) {
            vor(UbPtr<uint16_t>(ST_BASE_OFF + 1u * ST_LVL_STRIDE), UbPtr<uint16_t>(ST_BASE_OFF + 0u * ST_LVL_STRIDE),
                UbPtr<uint16_t>(ST_BASE_OFF + 0u * ST_LVL_STRIDE) + 16u, r, 1, 1, 1, 8, 8, 8);
        }
        PipeBarrier<PIPE_V>();

        // Lv 2
        vadds(UbPtr<int32_t>(P1_OFFA_OFF), UbPtr<int32_t>(P1_SPAN_OFF), static_cast<int32_t>(-127), 2, 1, 1, 8, 8);
        vshl(UbPtr<uint32_t>(P1_SPAN_OFF), UbPtr<uint32_t>(P1_SPAN_OFF), 23u, 2, 1, 1, 8, 8);
        vgather(UbPtr<uint32_t>(H0_TMP1_OFF), UbPtr<uint32_t>(SEED_IDX4_OFF), STI32_OFF, 8, 1);
        vconv_s322f32(UbPtr<float>(H0_TMP0_OFF), UbPtr<int32_t>(H0_TMP2_OFF), 1, 1, 1, 8, 8);
        vshl(UbPtr<uint32_t>(P1_S0_T0_OFF), UbPtr<uint32_t>(ENOFF128_OFF), 5u, 2, 1, 1, 8, 8);
        vshl(UbPtr<uint32_t>(STOFF32_OFF),  UbPtr<uint32_t>(STI32_OFF),    5u, 2, 1, 1, 8, 8);
        vshl(UbPtr<uint32_t>(P1_ACT32_OFF), UbPtr<uint32_t>(P1_ACTID_OFF), 5u, 1, 1, 1, 8, 8);
        vshl(UbPtr<uint32_t>(P1_KI32_OFF),  UbPtr<uint32_t>(P1_ACTID_OFF), 2u, 1, 1, 1, 8, 8);
        if constexpr (!IsHalfType<DT_RAND>::value) {
            vshl(UbPtr<uint32_t>(H0_RLO_OFF), UbPtr<uint32_t>(H0_R0_OFF), 16u, 1, 1, 1, 8, 8);
        }
        if (uint8_t r = StRepLv(nE32, 2u)) {
            vor(UbPtr<uint16_t>(ST_BASE_OFF + 2u * ST_LVL_STRIDE), UbPtr<uint16_t>(ST_BASE_OFF + 1u * ST_LVL_STRIDE),
                UbPtr<uint16_t>(ST_BASE_OFF + 1u * ST_LVL_STRIDE) + 32u, r, 1, 1, 1, 8, 8, 8);
        }
        PipeBarrier<PIPE_V>();

        // Lv 3
        vmul(UbPtr<int32_t>(P1_LVLOFF_OFF), UbPtr<int32_t>(P1_OFFA_OFF), UbPtr<int32_t>(C_STLSTRIDE_OFF), 2, 1, 1, 1, 8, 8, 0);
        vconv_f322s32z(UbPtr<int32_t>(P1_SPAN_OFF), UbPtr<float>(P1_SPAN_OFF), 2, 1, 1, 8, 8);
        vcmpvs_gt(UbPtr<uint8_t>(H0_ALIVE_OFF), UbPtr<float>(H0_TMP0_OFF), fZero, 1, 1, 1, 8, 8);
        vshl(UbPtr<uint32_t>(ENOFF128_OFF), UbPtr<uint32_t>(ENOFF128_OFF), 7u, 2, 1, 1, 8, 8);
        vshl(UbPtr<uint32_t>(P1_S0_T1_OFF), UbPtr<uint32_t>(STOFF32_OFF),  2u, 2, 1, 1, 8, 8);
        vmul(UbPtr<float>(H0_TMP3_OFF), UbPtr<float>(H0_R0_OFF), UbPtr<float>(H0_TMP0_OFF), 1, 1, 1, 1, 8, 8, 8);
        if constexpr (!IsHalfType<DT_RAND>::value) {
            vmul(UbPtr<int32_t>(H0_TMP0_OFF), UbPtr<int32_t>(H0_RLO_OFF), UbPtr<int32_t>(H0_TMP2_OFF), 1, 1, 1, 1, 8, 8, 8);
        }
        if (uint8_t r = StRepLv(nE32, 3u)) {
            vor(UbPtr<uint16_t>(ST_BASE_OFF + 3u * ST_LVL_STRIDE), UbPtr<uint16_t>(ST_BASE_OFF + 2u * ST_LVL_STRIDE),
                UbPtr<uint16_t>(ST_BASE_OFF + 2u * ST_LVL_STRIDE) + 64u, r, 1, 1, 1, 8, 8, 8);
        }
        PipeBarrier<PIPE_V>();

        // Lv 4
        vadd(UbPtr<int32_t>(P1_OFFA_OFF),  UbPtr<int32_t>(STOFF32_OFF),  UbPtr<int32_t>(P1_LVLOFF_OFF), 2, 1, 1, 1, 8, 8, 8);
        vsub(UbPtr<int32_t>(P1_OFFB_OFF),  UbPtr<int32_t>(DEGI32_OFF),   UbPtr<int32_t>(P1_SPAN_OFF), 2, 1, 1, 1, 8, 8, 8);
        vadd(UbPtr<int32_t>(ENOFF128_OFF), UbPtr<int32_t>(ENOFF128_OFF), UbPtr<int32_t>(P1_S0_T0_OFF), 2, 1, 1, 1, 8, 8, 8);
        vadd(UbPtr<int32_t>(STOFF32_OFF),  UbPtr<int32_t>(P1_S0_T1_OFF), UbPtr<int32_t>(STOFF32_OFF), 2, 1, 1, 1, 8, 8, 8);
        if constexpr (IsHalfType<DT_RAND>::value) {
            vconv_f322s32f(UbPtr<int32_t>(H0_TMP3_OFF), UbPtr<float>(H0_TMP3_OFF), 1, 1, 1, 8, 8);
        } else {
            vshr(UbPtr<uint32_t>(H0_TMP0_OFF), UbPtr<uint32_t>(H0_TMP0_OFF), 31u, 1, 1, 1, 8, 8, false);
        }
        if (uint8_t r = StRepLv(nE32, 4u)) {
            vor(UbPtr<uint16_t>(ST_BASE_OFF + 4u * ST_LVL_STRIDE), UbPtr<uint16_t>(ST_BASE_OFF + 3u * ST_LVL_STRIDE),
                UbPtr<uint16_t>(ST_BASE_OFF + 3u * ST_LVL_STRIDE) + 128u, r, 1, 1, 1, 8, 8, 8);
        }
        PipeBarrier<PIPE_V>();

        // Lv 5
        vmaxs(UbPtr<int32_t>(P1_OFFB_OFF), UbPtr<int32_t>(P1_OFFB_OFF), c0, 2, 1, 1, 8, 8);
        vgather(UbPtr<uint32_t>(P1_OFFL_OFF),   UbPtr<uint32_t>(P1_KI32_OFF), P1_OFFA_OFF, 8, 1);
        vgather(UbPtr<uint32_t>(STOFF_ACT_OFF), UbPtr<uint32_t>(P1_KI32_OFF), STOFF32_OFF, 8, 1);
        vgather(UbPtr<uint32_t>(ENOFF_ACT_OFF), UbPtr<uint32_t>(P1_KI32_OFF), ENOFF128_OFF, 8, 1);
        if constexpr (IsHalfType<DT_RAND>::value) {
            vadd(UbPtr<int32_t>(H0_E04_OFF), UbPtr<int32_t>(H0_TMP1_OFF), UbPtr<int32_t>(H0_TMP3_OFF), 1, 1, 1, 1, 8, 8, 8);
        } else {
            vsub(UbPtr<int32_t>(H0_TMP3_OFF), UbPtr<int32_t>(H0_TMP3_OFF), UbPtr<int32_t>(H0_TMP0_OFF), 1, 1, 1, 1, 8, 8, 8);
        }
        if (uint8_t r = StRepLv(nE32, 5u)) {
            vor(UbPtr<uint16_t>(ST_BASE_OFF + 5u * ST_LVL_STRIDE), UbPtr<uint16_t>(ST_BASE_OFF + 4u * ST_LVL_STRIDE),
                UbPtr<uint16_t>(ST_BASE_OFF + 4u * ST_LVL_STRIDE) + 256u, r, 1, 1, 1, 8, 8, 8);
        }
        PipeBarrier<PIPE_V>();

        // Lv 6
        vadd(UbPtr<int32_t>(P1_OFFB_OFF), UbPtr<int32_t>(P1_OFFB_OFF), UbPtr<int32_t>(STI32_OFF), 2, 1, 1, 1, 8, 8, 8);
        if constexpr (IsHalfType<DT_RAND>::value) {
            vshl(UbPtr<uint32_t>(H0_E04_OFF), UbPtr<uint32_t>(H0_E04_OFF), 2u, 1, 1, 1, 8, 8);
        } else {
            vconv_f322s32f(UbPtr<int32_t>(H0_TMP3_OFF), UbPtr<float>(H0_TMP3_OFF), 1, 1, 1, 8, 8);
        }
        if (uint8_t r = StRepLv(nE32, 6u)) {
            vor(UbPtr<uint16_t>(ST_BASE_OFF + 6u * ST_LVL_STRIDE), UbPtr<uint16_t>(ST_BASE_OFF + 5u * ST_LVL_STRIDE),
                UbPtr<uint16_t>(ST_BASE_OFF + 5u * ST_LVL_STRIDE) + 512u, r, 1, 1, 1, 8, 8, 8);
        }
        PipeBarrier<PIPE_V>();

        // Lv 7
        vshl(UbPtr<uint32_t>(P1_OFFB_OFF), UbPtr<uint32_t>(P1_OFFB_OFF), 5u, 2, 1, 1, 8, 8);
        if constexpr (!IsHalfType<DT_RAND>::value) {
            vadd(UbPtr<int32_t>(H0_E04_OFF), UbPtr<int32_t>(H0_TMP1_OFF), UbPtr<int32_t>(H0_TMP3_OFF), 1, 1, 1, 1, 8, 8, 8);
        }
        if (uint8_t r = StRepLv(nE32, 7u)) {
            vor(UbPtr<uint16_t>(ST_BASE_OFF + 7u * ST_LVL_STRIDE), UbPtr<uint16_t>(ST_BASE_OFF + 6u * ST_LVL_STRIDE),
                UbPtr<uint16_t>(ST_BASE_OFF + 6u * ST_LVL_STRIDE) + 1024u, r, 1, 1, 1, 8, 8, 8);
        }
        PipeBarrier<PIPE_V>();

        // Lv 8
        vadd(UbPtr<int32_t>(P1_OFFB_OFF), UbPtr<int32_t>(P1_OFFB_OFF), UbPtr<int32_t>(P1_LVLOFF_OFF), 2, 1, 1, 1, 8, 8, 8);
        if constexpr (!IsHalfType<DT_RAND>::value) {
            vshl(UbPtr<uint32_t>(H0_E04_OFF), UbPtr<uint32_t>(H0_E04_OFF), 2u, 1, 1, 1, 8, 8);
        }
        if (uint8_t r = StRepLv(nE32, 8u)) {
            vor(UbPtr<uint16_t>(ST_BASE_OFF + 8u * ST_LVL_STRIDE), UbPtr<uint16_t>(ST_BASE_OFF + 7u * ST_LVL_STRIDE),
                UbPtr<uint16_t>(ST_BASE_OFF + 7u * ST_LVL_STRIDE) + 2048u, r, 1, 1, 1, 8, 8, 8);
        }
        PipeBarrier<PIPE_V>();
        vgather(UbPtr<uint32_t>(P1_OFFR_OFF), UbPtr<uint32_t>(P1_KI32_OFF), P1_OFFB_OFF, 8, 1);
        PipeBarrier<PIPE_V>();

        // Hidden V_S(0) wait: check COL/SEED validity + active node count K <= 64!
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        const __ubuf__ uint64_t *mc64 = UbSPtr<uint64_t>(P1_S0_M0_OFF);
        const uint32_t nFullW = nE32 >> 6u;
        const uint32_t remB   = nE32 & 63u;
        uint64_t anyBad = 0ULL;
        for (uint32_t wi = 0u; wi < nFullW; ++wi) anyBad |= ~mc64[wi];
        if (remB > 0u) anyBad |= (~mc64[nFullW]) & ((1ULL << remB) - 1ULL);
        const uint64_t wMask = (wCnt == 64u) ? ~0ULL : ((1ULL << wCnt) - 1ULL);
        anyBad |= (~UbSPtr<uint64_t>(P1_S0_M0_OFF + 768u)[0]) & wMask;
        const uint32_t kVal = static_cast<uint32_t>(get_rsvd_cnt());
        if (__builtin_expect(anyBad != 0ULL || kVal == 0u || kVal > 64u, 0)) {
            return RunV66GenColdFallbackFromUb<DT_RAND>();
        }
        UbSPtr<uint32_t>(ARGSAVE_OFF + 48u)[0] = kVal;
    }

    // ========================================================================
    // STAGE 1B-2: K-Tightened 2-Term Query + 128-Node CLASS Transpose!
    // ========================================================================
    const uint32_t kHot1    = UbSPtr<uint32_t>(ARGSAVE_OFF + 48u)[0];
    const uint8_t  kGathRep = static_cast<uint8_t>((kHot1 + 7u) >> 3u);
    const uint8_t  kVselRep = static_cast<uint8_t>(kHot1);
    const uint8_t  kVnotRep = static_cast<uint8_t>((kHot1 + 15u) >> 4u);
    vgatherb(UbPtr<uint16_t>(P1_TMPL_OFF), UbPtr<uint32_t>(P1_OFFL_OFF),  ST_BASE_OFF,   8, 1, kGathRep);
    vgatherb(UbPtr<uint16_t>(P1_TMPR_OFF), UbPtr<uint32_t>(P1_OFFR_OFF),  ST_BASE_OFF,   8, 1, kGathRep);
    vgatherb(UbPtr<uint16_t>(P1_TMPD_OFF), UbPtr<uint32_t>(P1_ACT32_OFF), P1_BIT32B_OFF, 8, 1, kGathRep);
    PipeBarrier<PIPE_V>();

    // ST[0..8] is 100% DEAD now -> safe to write P1_CLASSROW_OFF & CLASS_OFF!
    vor(UbPtr<uint16_t>(P1_TMPL_OFF), UbPtr<uint16_t>(P1_TMPL_OFF), UbPtr<uint16_t>(P1_TMPR_OFF), kGathRep, 1, 1, 1, 8, 8, 8);
    SetMaskCount();
    set_vector_mask(0ULL, static_cast<uint64_t>(kHot1) << 4u);
    vreducev2(UbPtr<uint16_t>(P1_DIAG_OFF), UbPtr<uint16_t>(P1_TMPD_OFF), UbPtr<uint16_t>(P1_KEEPLO8_OFF), 1, 1, 0, 8, 1);
    SetMaskNorm();
    RawMaskFull();
    PipeBarrier<PIPE_V>();

    SetMaskCount();
    set_vector_mask(0ULL, static_cast<uint64_t>(kHot1) << 4u);
    vreducev2(UbPtr<uint16_t>(P1_MASK_OFF), UbPtr<uint16_t>(P1_TMPL_OFF), UbPtr<uint16_t>(P1_KEEPLO8_OFF), 1, 1, 0, 8, 1);
    SetMaskNorm();
    RawMaskFull();
    set_cmpmask(UbPtr<half>(HWQ32_OFF));
    vnot(UbPtr<uint16_t>(P1_DIAG_OFF), UbPtr<uint16_t>(P1_DIAG_OFF), kVnotRep, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();

    vsel(UbPtr<half>(P1_CLASSROW_OFF), UbPtr<half>(HWO32_OFF), UbPtr<uint8_t>(P1_MASK_OFF), kVselRep, 1, 1, 1, 9, 0, 8, 1);
    SetVa16LinearConst<P1_CLASSROW_OFF + 1u * 16u * P1_CLASSROW_STRIDE, P1_CLASSROW_STRIDE, CLASS_OFF + 1u * CLASS_BLK_BYTES, 32u, true>();
    PipeBarrier<PIPE_V>();

    set_cmpmask(UbPtr<half>(HWP32_OFF));
    vsel(UbPtr<half>(P1_CLASSROW_OFF), UbPtr<half>(P1_CLASSROW_OFF), UbPtr<uint8_t>(P1_DIAG_OFF), kVselRep, 1, 1, 1, 9, 9, 8, 1);
    SetVa16LinearConst<P1_CLASSROW_OFF + 0u * 16u * P1_CLASSROW_STRIDE, P1_CLASSROW_STRIDE, CLASS_OFF + 0u * CLASS_BLK_BYTES, 32u, false>();
    PipeBarrier<PIPE_V>();

    const uint8_t clsRep = static_cast<uint8_t>((nN32 + 15u) >> 4u); // 1..8
    scatter_vnchwconv_b16(VA0, VA2, clsRep, 16u, 1u); // #0
    if (kHot1 > 16u) {
        SetVa16LinearConst<P1_CLASSROW_OFF + 2u * 16u * P1_CLASSROW_STRIDE, P1_CLASSROW_STRIDE, CLASS_OFF + 2u * CLASS_BLK_BYTES, 32u, false>();
        scatter_vnchwconv_b16(VA4, VA6, clsRep, 16u, 1u); // #1
    }
    if (kHot1 > 32u) {
        scatter_vnchwconv_b16(VA0, VA2, clsRep, 16u, 1u); // #2
    }
    if (kHot1 > 48u) {
        SetVa16LinearConst<P1_CLASSROW_OFF + 3u * 16u * P1_CLASSROW_STRIDE, P1_CLASSROW_STRIDE, CLASS_OFF + 3u * CLASS_BLK_BYTES, 32u, true>();
        scatter_vnchwconv_b16(VA4, VA6, clsRep, 16u, 1u); // #3
    }
    PipeBarrier<PIPE_V>();

    // ========================================================================
    // STAGE 2: 160B Bank-Free L5 Brent-Kung + P_OFF/COARSE Transpose + PTOSLOT!
    // ========================================================================
    set_vector_mask(0ULL, ~0ULL);
    vector_dup(UbPtr<uint16_t>(SCANB_OFF), static_cast<uint16_t>(0), 1, 1, 1, 8, 0);
    RawMaskFull();
    const uint32_t padRows = (mBlocks << 5u) - nE32;
    if (padRows > 0u) {
        const uint8_t padReps = static_cast<uint8_t>((padRows * SCANB_ROW_B + 255u) >> 8u);
        vector_dup(UbPtr<uint16_t>(SCANB_OFF + (nE32 + 1u) * SCANB_ROW_B), static_cast<uint16_t>(0), padReps, 1, 1, 8, 0);
    }
    vgatherb(UbPtr<uint16_t>(SCANB_OFF + SCANB_ROW_B +  0u), UbPtr<uint32_t>(COLOFF32_OFF), CLASS_OFF + 0u * CLASS_BLK_BYTES, 40u, 5u, stRep0);
    if (kHot1 > 16u) {
        vgatherb(UbPtr<uint16_t>(SCANB_OFF + SCANB_ROW_B + 32u), UbPtr<uint32_t>(COLOFF32_OFF), CLASS_OFF + 1u * CLASS_BLK_BYTES, 40u, 5u, stRep0);
    }
    if (kHot1 > 32u) {
        vgatherb(UbPtr<uint16_t>(SCANB_OFF + SCANB_ROW_B + 64u), UbPtr<uint32_t>(COLOFF32_OFF), CLASS_OFF + 2u * CLASS_BLK_BYTES, 40u, 5u, stRep0);
    }
    if (kHot1 > 48u) {
        vgatherb(UbPtr<uint16_t>(SCANB_OFF + SCANB_ROW_B + 96u), UbPtr<uint32_t>(COLOFF32_OFF), CLASS_OFF + 3u * CLASS_BLK_BYTES, 40u, 5u, stRep0);
    }
    PipeBarrier<PIPE_V>();

    // CLASS_OFF is DEAD now -> P_OFF [0x05200..0x16A00) can be written after Brent-Kung!
    const uint64_t rowMask = (kHot1 > 48u) ? ~0ULL
                           : ((kHot1 > 32u) ? 0x0000FFFFFFFFFFFFULL
                           : ((kHot1 > 16u) ? 0x00000000FFFFFFFFULL : 0x000000000000FFFFULL));
    InPlaceBrentKung160BGen(rowMask, mBlocks, nE32);

    // Populate PTOSLOT in PIPE_S (zero COARSE_LUT needed!)
    {
        const __ubuf__ uint32_t *actId = UbSPtr<uint32_t>(P1_ACTID_OFF);
        __ubuf__ int32_t *slots = UbSPtr<int32_t>(PTOSLOT_OFF);
        #pragma clang loop unroll(disable)
        for (uint32_t slot = 0u; slot < kHot1; ++slot) {
            slots[actId[slot]] = static_cast<int32_t>((slot << 8u) | (slot << 2u));
        }
        SetFlag<HardEvent::S_V>(EVENT_ID1);
    }

    const uint8_t kBlk = static_cast<uint8_t>((kHot1 + 15u) >> 4u); // 1..4
    const uint8_t pRep = static_cast<uint8_t>(mBlocks << 1u);       // 2..32 (16 halfs per rep)

    // 1. Transpose COARSE_OFF from BLKSCR_OFF BEFORE CUT_H/MASS_H overwrites BLKSCR_OFF!
    scatter_vnchwconv_b16(VA0, VA2, kBlk, 16u, 1u);
    // 2. Transpose P_OFF [0..mBlocks*32 - 1] from SCANB_OFF!
    SetVa16LinearConst<SCANB_OFF + 32u, SCANB_ROW_B, P_OFF + 16u * P_STRIDE, P_STRIDE, false>();
    scatter_vnchwconv_b16(VA4, VA6, pRep, 1, 80); // #0
    if (kHot1 > 16u) {
        SetVa16LinearConst<SCANB_OFF + 64u, SCANB_ROW_B, P_OFF + 32u * P_STRIDE, P_STRIDE, true>();
        scatter_vnchwconv_b16(VA0, VA2, pRep, 1, 80); // #1
    }
    if (kHot1 > 32u) {
        scatter_vnchwconv_b16(VA4, VA6, pRep, 1, 80); // #2
    }
    if (kHot1 > 48u) {
        SetVa16LinearConst<SCANB_OFF + 96u, SCANB_ROW_B, P_OFF + 48u * P_STRIDE, P_STRIDE, false>();
        scatter_vnchwconv_b16(VA0, VA2, pRep, 1, 80); // #3
    }
    PipeBarrier<PIPE_V>();

    // When E is exact multiple of 32 (e.g. E=64, 256, 448, 512), fill sentinel block [E .. E+31] = 4096.0h
    // (Since T <= P[E] - 1 < 4096.0h, all 32 entries compare > T => W_FMASK = 0 => edge = E - 1!)
    if ((mBlocks << 5u) == nE32) {
        const uint32_t colByte = nE32 << 1u; // multiple of 64 B!
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vector_dup(UbPtr<uint16_t>(P_OFF + colByte), static_cast<uint16_t>(0x6C00u),
                   static_cast<uint8_t>(kHot1), 1, 1, static_cast<uint8_t>(P_STRIDE >> 5u), 0);
        RawMaskFull();
        PipeBarrier<PIPE_V>();
    }

    // BLKSCR_OFF is 100% DEAD now -> gather CUT_H & MASS_H into [0x17200..0x1B300)!
    WaitFlag<HardEvent::S_V>(EVENT_ID1);
    const uint8_t cutRep = static_cast<uint8_t>((kHot1 + 7u) >> 3u);
    for (uint32_t t = 0u; t < kBlk; ++t) {
        vgatherb(UbPtr<uint16_t>(CUT_H_OFF  + (t << 5u)), UbPtr<uint32_t>(STOFF_ACT_OFF), SCANB_OFF + (t << 5u), 32u, 4u, cutRep);
        vgatherb(UbPtr<uint16_t>(MASS_H_OFF + (t << 5u)), UbPtr<uint32_t>(ENOFF_ACT_OFF), SCANB_OFF + (t << 5u), 32u, 4u, cutRep);
    }
    vor(UbPtr<uint16_t>(NODE_D_OFF), UbPtr<uint16_t>(NODE_D_OFF), UbPtr<uint16_t>(PTOSLOT_OFF), 2, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();

    // ========================================================================
    // STAGE 3A: Convert CUT/MASS to F32 + Build COL_D/COL_CS8 + Hop-0 State!
    // (SCANB_OFF [0x1B300..0x2F3A0) is 100% DEAD now!)
    // ========================================================================
    const uint8_t kRows    = static_cast<uint8_t>(kHot1);
    const uint8_t kHalfRep = static_cast<uint8_t>((kHot1 + 1u) >> 1u);
    const bool    narrow48 = (kHot1 <= 48u);

    if (narrow48) set_vector_mask(0x0000FFFFFFFFFFFFULL, 0x0000FFFFFFFFFFFFULL);
    vsub(UbPtr<half>(MASS_H_OFF), UbPtr<half>(MASS_H_OFF), UbPtr<half>(CUT_H_OFF), kHalfRep, 1, 1, 1, 8, 8, 8);
    if (narrow48) set_vector_mask(0ULL, 0x0000FFFFFFFFFFFFULL);
    vconv_f162f32(UbPtr<float>(CUT_F32_OFF), UbPtr<half>(CUT_H_OFF), kRows, 1, 1, 8, 4);
    if (narrow48) RawMaskFull();
    vector_dup(UbPtr<float>(CUT_F32_OFF  + 64u * 256u), fZero, 1, 1, 1, 8, 0);
    vector_dup(UbPtr<float>(MASS_F32_OFF + 64u * 256u), fZero, 1, 1, 1, 8, 0);
    vshl(UbPtr<uint32_t>(COL_IDX4_OFF), UbPtr<uint32_t>(COLI32_OFF), 2u, repE, 1, 1, 8, 8);
    vgather(UbPtr<uint32_t>(SEED_SLOT_OFF), UbPtr<uint32_t>(SEED_IDX4_OFF), PTOSLOT_OFF, 8, 1);
    vgather(UbPtr<uint32_t>(H0_OUT0_OFF),   UbPtr<uint32_t>(SEED_IDX4_OFF), NODE_D_OFF,  8, 1);
    PipeBarrier<PIPE_V>();

    if (narrow48) set_vector_mask(0ULL, 0x0000FFFFFFFFFFFFULL);
    vconv_f162f32(UbPtr<float>(MASS_F32_OFF), UbPtr<half>(MASS_H_OFF), kRows, 1, 1, 8, 4);
    if (narrow48) RawMaskFull();
    vgather(UbPtr<uint32_t>(COL_D_OFF), UbPtr<uint32_t>(COL_IDX4_OFF), NODE_D_OFF, 8, repE);
    vand(UbPtr<uint16_t>(W_PRV_S2_OFF),  UbPtr<uint16_t>(SEED_SLOT_OFF), UbPtr<uint16_t>(W_M_PRV_OFF), 1, 1, 1, 1, 8, 8, 8);
    vand(UbPtr<uint16_t>(W_CUR_CS8_OFF), UbPtr<uint16_t>(SEED_SLOT_OFF), UbPtr<uint16_t>(W_M_CUR_OFF), 1, 1, 1, 1, 8, 8, 8);
    vadds(UbPtr<int32_t>(W_OUTSTEP_OFF), UbPtr<int32_t>(H0_OUT0_OFF), c0, 1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();

    // CUT_H & MASS_H [0x17200..0x1B300) are 100% DEAD now -> init W_COARSE+32, W_TBRC+32, W_R_IDX!
    vector_dup(UbPtr<uint16_t>(W_COARSE_OFF + 32u), static_cast<uint16_t>(0x6C00u), 8u, 2, 1, 16, 0);
    vector_dup(UbPtr<uint16_t>(W_TBRC_OFF   + 32u), static_cast<uint16_t>(0),       8u, 2, 1, 16, 0);
    vector_dup(UbPtr<int32_t>(W_SCR0_OFF), static_cast<int32_t>(wl << 2u), 1, 1, 1, 8, 0);
    vmins(UbPtr<int32_t>(W_R_IDX_OFF), UbPtr<int32_t>(IOTA_OFF), static_cast<int32_t>(wCnt - 1u), 1, 1, 1, 8, 8);
    vand(UbPtr<uint16_t>(COL_CS8_OFF), UbPtr<uint16_t>(COL_D_OFF), UbPtr<uint16_t>(W_M_CUR_OFF), repE, 1, 1, 1, 8, 8, 0);
    vgather(UbPtr<uint32_t>(H0_COLD_OFF), UbPtr<uint32_t>(H0_E04_OFF), COL_D_OFF, 8, 1);
    vshl(UbPtr<uint32_t>(W_NXT_C32_OFF), UbPtr<uint32_t>(W_PRV_S2_OFF), 3u, 1, 1, 1, 8, 8);
    vmul(UbPtr<int32_t>(W_PRV_PB0_OFF),  UbPtr<int32_t>(W_PRV_S2_OFF), UbPtr<int32_t>(W_CPSTRIDE_OFF), 1, 1, 1, 1, 8, 8, 8);
    set_cmpmask(UbPtr<uint8_t>(H0_ALIVE_OFF));
    PipeBarrier<PIPE_V>();

    vmul(UbPtr<int32_t>(W_R_IDX_OFF), UbPtr<int32_t>(W_R_IDX_OFF), UbPtr<int32_t>(W_SCR0_OFF), 1, 1, 1, 1, 8, 8, 8);
    vand(UbPtr<uint16_t>(H0_COLCS8_OFF), UbPtr<uint16_t>(H0_COLD_OFF), UbPtr<uint16_t>(W_M_CUR_OFF), 1, 1, 1, 1, 8, 8, 8);
    vsel(UbPtr<float>(W_OUTSTEP_OFF + W_OUTSTEP_STRIDE), UbPtr<float>(H0_COLD_OFF), UbPtr<float>(H0_OUT0_OFF), 1, 1, 1, 1, 8, 8, 8);
    vadds(UbPtr<int32_t>(W_PRV_PB0_OFF), UbPtr<int32_t>(W_PRV_PB0_OFF), static_cast<int32_t>(-8128), 1, 1, 1, 8, 8);
    vgatherb(UbPtr<uint16_t>(W_COARSE_OFF), UbPtr<uint32_t>(W_NXT_C32_OFF), COARSE_OFF, 16, 2, 8u);
    PipeBarrier<PIPE_V>();

    vadds(UbPtr<int32_t>(W_PRV_PB1_OFF), UbPtr<int32_t>(W_PRV_PB0_OFF), static_cast<int32_t>(32), 1, 1, 1, 8, 8);
    vsel(UbPtr<float>(W_CUR_CS8_OFF), UbPtr<float>(H0_COLCS8_OFF), UbPtr<float>(W_CUR_CS8_OFF), 1, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();

    // ========================================================================
    // STAGE 3B: Rolled General Biased Hops (s = 1 .. wl - 1, L <= 32, E <= 512!)
    // ========================================================================
    const uint32_t lastHop = wl - 1u;
    #pragma clang loop unroll(disable)
    for (uint32_t s = 1u; s < wl; ++s) {
        const uint32_t curOff  = W_OUTSTEP_OFF + s * W_OUTSTEP_STRIDE;
        const uint32_t nxtOff  = curOff + W_OUTSTEP_STRIDE;
        const bool     oddHop  = ((s & 1u) != 0u);
        const uint32_t prvS2O  = oddHop ? W_PRV_S2_OFF  : W_NXT_S2_OFF;
        const uint32_t prvPb0O = oddHop ? W_PRV_PB0_OFF : W_NXT_PB0_OFF;
        const uint32_t prvPb1O = oddHop ? W_PRV_PB1_OFF : W_NXT_PB1_OFF;
        const uint32_t nxtS2O  = oddHop ? W_NXT_S2_OFF  : W_PRV_S2_OFF;
        const uint32_t nxtPb0O = oddHop ? W_NXT_PB0_OFF : W_PRV_PB0_OFF;
        const uint32_t nxtPb1O = oddHop ? W_NXT_PB1_OFF : W_PRV_PB1_OFF;

        vadds(UbPtr<int32_t>(W_R_IDX_OFF), UbPtr<int32_t>(W_R_IDX_OFF), static_cast<int32_t>(4), 1, 1, 1, 8, 8);
        vor(UbPtr<uint16_t>(W_SCR0_OFF), UbPtr<uint16_t>(W_CUR_CS8_OFF), UbPtr<uint16_t>(prvS2O), 1, 1, 1, 1, 8, 8, 8);
        if (s < lastHop) {
            vand(UbPtr<uint16_t>(nxtS2O), UbPtr<uint16_t>(curOff), UbPtr<uint16_t>(W_M_PRV_OFF), 1, 1, 1, 1, 8, 8, 8);
        }
        PipeBarrier<PIPE_V>();

        vgather(UbPtr<uint32_t>(W_R_HI_OFF), UbPtr<uint32_t>(W_R_IDX_OFF), RAND_F32_RAW_OFF, 8, 1);
        vgather(UbPtr<uint32_t>(W_SCR1_OFF), UbPtr<uint32_t>(W_SCR0_OFF),  CUT_F32_OFF,      8, 1);
        vgather(UbPtr<uint32_t>(W_SCR2_OFF), UbPtr<uint32_t>(W_SCR0_OFF),  MASS_F32_OFF,     8, 1);
        PipeBarrier<PIPE_V>();

        if constexpr (IsHalfType<DT_RAND>::value) {
            vmul(UbPtr<float>(W_SCR3_OFF), UbPtr<float>(W_R_HI_OFF), UbPtr<float>(W_SCR2_OFF), 1, 1, 1, 1, 8, 8, 8);
            vcmpvs_gt(UbPtr<uint8_t>(W_SCR3_OFF + 256u), UbPtr<float>(W_SCR2_OFF), fZero, 1, 1, 1, 8, 8);
            if (s < lastHop) {
                vshl(UbPtr<uint32_t>(W_NXT_C32_OFF), UbPtr<uint32_t>(nxtS2O), 3u, 1, 1, 1, 8, 8);
                vmul(UbPtr<int32_t>(nxtPb0O), UbPtr<int32_t>(nxtS2O), UbPtr<int32_t>(W_CPSTRIDE_OFF), 1, 1, 1, 1, 8, 8, 8);
            }
            PipeBarrier<PIPE_V>();
            set_cmpmask(UbPtr<uint8_t>(W_SCR3_OFF + 256u));
            vconv_f322f32f(UbPtr<float>(W_SCR3_OFF), UbPtr<float>(W_SCR3_OFF), 1, 1, 1, 8, 8);
            if (s < lastHop) {
                vadds(UbPtr<int32_t>(nxtPb0O), UbPtr<int32_t>(nxtPb0O), static_cast<int32_t>(-8128), 1, 1, 1, 8, 8);
            }
            PipeBarrier<PIPE_V>();
            vaddreluconv_f322f16(UbPtr<half>(W_SCR3_OFF + 512u), UbPtr<float>(W_SCR1_OFF), UbPtr<float>(W_SCR3_OFF),
                                 1, 1, 1, 1, 4, 8, 8, false);
            if (s < lastHop) {
                vadds(UbPtr<int32_t>(nxtPb1O), UbPtr<int32_t>(nxtPb0O), static_cast<int32_t>(32), 1, 1, 1, 8, 8);
            }
            PipeBarrier<PIPE_V>();
        } else {
            vshl(UbPtr<uint32_t>(W_R_LO_OFF), UbPtr<uint32_t>(W_R_HI_OFF), 16u, 1, 1, 1, 8, 8);
            vconv_f322s32z(UbPtr<int32_t>(W_SCR2_OFF + 256u), UbPtr<float>(W_SCR2_OFF), 1, 1, 1, 8, 8);
            vmul(UbPtr<float>(W_SCR3_OFF), UbPtr<float>(W_R_HI_OFF), UbPtr<float>(W_SCR2_OFF), 1, 1, 1, 1, 8, 8, 8);
            vcmpvs_gt(UbPtr<uint8_t>(W_SCR3_OFF + 256u), UbPtr<float>(W_SCR2_OFF), fZero, 1, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            set_cmpmask(UbPtr<uint8_t>(W_SCR3_OFF + 256u));
            vmul(UbPtr<int32_t>(W_SCR0_OFF), UbPtr<int32_t>(W_R_LO_OFF), UbPtr<int32_t>(W_SCR2_OFF + 256u), 1, 1, 1, 1, 8, 8, 8);
            if (s < lastHop) {
                vshl(UbPtr<uint32_t>(W_NXT_C32_OFF), UbPtr<uint32_t>(nxtS2O), 3u, 1, 1, 1, 8, 8);
                vmul(UbPtr<int32_t>(nxtPb0O), UbPtr<int32_t>(nxtS2O), UbPtr<int32_t>(W_CPSTRIDE_OFF), 1, 1, 1, 1, 8, 8, 8);
            }
            PipeBarrier<PIPE_V>();
            vshr(UbPtr<uint32_t>(W_SCR0_OFF), UbPtr<uint32_t>(W_SCR0_OFF), 31u, 1, 1, 1, 8, 8, false);
            if (s < lastHop) {
                vadds(UbPtr<int32_t>(nxtPb0O), UbPtr<int32_t>(nxtPb0O), static_cast<int32_t>(-8128), 1, 1, 1, 8, 8);
            }
            PipeBarrier<PIPE_V>();
            vsub(UbPtr<int32_t>(W_SCR3_OFF), UbPtr<int32_t>(W_SCR3_OFF), UbPtr<int32_t>(W_SCR0_OFF), 1, 1, 1, 1, 8, 8, 8);
            if (s < lastHop) {
                vadds(UbPtr<int32_t>(nxtPb1O), UbPtr<int32_t>(nxtPb0O), static_cast<int32_t>(32), 1, 1, 1, 8, 8);
            }
            PipeBarrier<PIPE_V>();
            vconv_f322f32f(UbPtr<float>(W_SCR3_OFF), UbPtr<float>(W_SCR3_OFF), 1, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vaddreluconv_f322f16(UbPtr<half>(W_SCR3_OFF + 512u), UbPtr<float>(W_SCR1_OFF), UbPtr<float>(W_SCR3_OFF),
                                 1, 1, 1, 1, 4, 8, 8, false);
            PipeBarrier<PIPE_V>();
        }

        // LUT-free Coarse Search (supports FULL E <= 512, cc in [0..16]!; -8128 absorbed into prvPb0/1 & W_SCR4!)
        vbrcb(UbPtr<uint16_t>(W_TBRC_OFF), UbPtr<uint16_t>(W_SCR3_OFF + 512u), 2, 16, 8u);
        PipeBarrier<PIPE_V>();
        vcmpv_le(UbPtr<uint8_t>(W_SCR1_OFF), UbPtr<half>(W_COARSE_OFF), UbPtr<half>(W_TBRC_OFF),
                 16u, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vconv_s322f32(UbPtr<float>(W_SCR0_OFF), UbPtr<int32_t>(W_SCR1_OFF), 1, 1, 1, 8, 8);
        vbrcb(UbPtr<uint16_t>(W_TBRC_OFF + 32u), UbPtr<uint16_t>(W_SCR3_OFF + 512u), 2, 16, 8u);
        PipeBarrier<PIPE_V>();
        vadds(UbPtr<float>(W_SCR0_OFF), UbPtr<float>(W_SCR0_OFF), fOne, 1, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vshr(UbPtr<uint32_t>(W_SCR0_OFF), UbPtr<uint32_t>(W_SCR0_OFF), 17u, 1, 1, 1, 8, 8, false);
        PipeBarrier<PIPE_V>();

        // Fine Search (W_SCR0 = 8128 + (cc<<6); prvPb0/1 pre-offset by -8128!)
        vadd(UbPtr<int32_t>(W_SCR2_OFF),        UbPtr<int32_t>(prvPb0O),    UbPtr<int32_t>(W_SCR0_OFF), 1, 1, 1, 1, 8, 8, 8);
        vadd(UbPtr<int32_t>(W_SCR2_OFF + 256u), UbPtr<int32_t>(prvPb1O),    UbPtr<int32_t>(W_SCR0_OFF), 1, 1, 1, 1, 8, 8, 8);
        vshl(UbPtr<uint32_t>(W_SCR4_OFF),       UbPtr<uint32_t>(W_SCR0_OFF), 1u, 1, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        vgatherb(UbPtr<uint16_t>(W_FINE_OFF),       UbPtr<uint32_t>(W_SCR2_OFF),        P_OFF, 16, 2, 8u);
        vgatherb(UbPtr<uint16_t>(W_FINE_OFF + 32u), UbPtr<uint32_t>(W_SCR2_OFF + 256u), P_OFF, 16, 2, 8u);
        PipeBarrier<PIPE_V>();
        vcmpv_le(UbPtr<uint8_t>(W_FMASK_OFF), UbPtr<half>(W_FINE_OFF), UbPtr<half>(W_TBRC_OFF), 16u, 1, 1, 1, 8, 8, 8);
        if (s < lastHop) {
            vgatherb(UbPtr<uint16_t>(W_COARSE_OFF), UbPtr<uint32_t>(W_NXT_C32_OFF), COARSE_OFF, 16, 2, 8u);
        }
        PipeBarrier<PIPE_V>();

        vconv_s322f32(UbPtr<float>(W_SCR2_OFF), UbPtr<int32_t>(W_FMASK_OFF), 1, 1, 1, 8, 8);
        vadds(UbPtr<int32_t>(W_SCR4_OFF), UbPtr<int32_t>(W_SCR4_OFF), static_cast<int32_t>(-16768), 1, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vadds(UbPtr<float>(W_SCR2_OFF), UbPtr<float>(W_SCR2_OFF), fOne, 1, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vshr(UbPtr<uint32_t>(W_SCR2_OFF), UbPtr<uint32_t>(W_SCR2_OFF), 21u, 1, 1, 1, 8, 8, false);
        PipeBarrier<PIPE_V>();

        vadd(UbPtr<int32_t>(W_SCR0_OFF), UbPtr<int32_t>(W_SCR4_OFF), UbPtr<int32_t>(W_SCR2_OFF), 1, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vgather(UbPtr<uint32_t>(W_SCR1_OFF), UbPtr<uint32_t>(W_SCR0_OFF), COL_D_OFF, 8, 1);
        if (s < lastHop) {
            vgather(UbPtr<uint32_t>(W_SCR2_OFF), UbPtr<uint32_t>(W_SCR0_OFF), COL_CS8_OFF, 8, 1);
        }
        PipeBarrier<PIPE_V>();
        vsel(UbPtr<float>(nxtOff), UbPtr<float>(W_SCR1_OFF), UbPtr<float>(curOff), 1, 1, 1, 1, 8, 8, 8);
        if (s < lastHop) {
            vsel(UbPtr<float>(W_CUR_CS8_OFF), UbPtr<float>(W_SCR2_OFF), UbPtr<float>(W_CUR_CS8_OFF), 1, 1, 1, 1, 8, 8, 8);
        }
        PipeBarrier<PIPE_V>();
    }

    // ========================================================================
    // STAGE 4: Strip D(u)>>16 + General L<=32 Transpose + Widen i32->i64 + MTE3!
    // ========================================================================
    const uint32_t s4PadRows = (os <= 16u) ? 16u : ((os <= 32u) ? 32u : 48u);
    if (s4PadRows > os) {
        vector_dup(UbPtr<int32_t>(W_OUTSTEP_OFF + os * W_OUTSTEP_STRIDE), c0,
                   static_cast<uint8_t>(s4PadRows - os), 1, 1, 9, 0);
    }
    vshr(UbPtr<uint32_t>(W_OUTSTEP_OFF), UbPtr<uint32_t>(W_OUTSTEP_OFF), 16u,
         static_cast<uint8_t>(os), 1, 1, 9, 9, false);

    if (os <= 16u) {
        const uint32_t m16 = (os == 16u) ? 0xFFFFu : ((1u << os) - 1u);
        const uint32_t m32 = m16 | (m16 << 16u);
        vector_dup(UbPtr<uint32_t>(S4_MASK_OFF), m32, 1, 1, 1, 8, 0);
        SetVa16LinearConst<W_OUTSTEP_OFF, W_OUTSTEP_STRIDE, S4_TRANS_OFF, 32u, false>();
        PipeBarrier<PIPE_V>();

        scatter_vnchwconv_b32(VA0, VA2, 8u, 16, 1);
        PipeBarrier<PIPE_V>();

        SetMaskCount();
        set_vector_mask(0ULL, 1024ULL);
        vreducev2(UbPtr<uint32_t>(S4_PACK_OFF), UbPtr<uint32_t>(S4_TRANS_OFF), UbPtr<uint32_t>(S4_MASK_OFF), 1, 1, 0, 8, 1);
        SetMaskNorm();
    } else {
        const uint64_t m64 = (1ULL << os) - 1ULL;
        const uint32_t mLo = static_cast<uint32_t>(m64 & 0xFFFFFFFFULL);
        const uint32_t mHi = static_cast<uint32_t>(m64 >> 32u);
        set_vector_mask(0ULL, 0x5555555555555555ULL);
        vector_dup(UbPtr<uint32_t>(S4_MASK_OFF), mLo, 2, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0xAAAAAAAAAAAAAAAAULL);
        vector_dup(UbPtr<uint32_t>(S4_MASK_OFF), mHi, 2, 1, 1, 8, 0);
        RawMaskFull();
        SetVa16S4Stride256(W_OUTSTEP_OFF, S4_TRANS_OFF);
        PipeBarrier<PIPE_V>();

        scatter_vnchwconv_b32(VA0, VA2, 8u, 64, 1);
        PipeBarrier<PIPE_V>();
        SetVa16S4Stride256(W_OUTSTEP_OFF + 16u * W_OUTSTEP_STRIDE, S4_TRANS_OFF + 64u);
        PipeBarrier<PIPE_V>();
        scatter_vnchwconv_b32(VA0, VA2, 8u, 64, 1);
        if (os > 32u) {
            PipeBarrier<PIPE_V>();
            SetVa16S4Stride256(W_OUTSTEP_OFF + 32u * W_OUTSTEP_STRIDE, S4_TRANS_OFF + 128u);
            PipeBarrier<PIPE_V>();
            scatter_vnchwconv_b32(VA0, VA2, 8u, 64, 1);
        }
        PipeBarrier<PIPE_V>();

        SetMaskCount();
        set_vector_mask(0ULL, 4096ULL);
        vreducev2(UbPtr<uint32_t>(S4_PACK_OFF), UbPtr<uint32_t>(S4_TRANS_OFF), UbPtr<uint32_t>(S4_MASK_OFF), 1, 1, 0, 8, 1);
        SetMaskNorm();
    }
    PipeBarrier<PIPE_V>();

    const uint32_t totalOut = wCnt * os;
    const uint8_t  widenRep = static_cast<uint8_t>((totalOut + 31u) >> 5u); // <= 66
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vconv_s322s64(UbPtr<int64_t>(S4_OUT64_OFF), UbPtr<int32_t>(S4_PACK_OFF), widenRep, 1, 1, 8, 4);
    RawMaskFull();
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

    __gm__ int64_t *outGm = reinterpret_cast<__gm__ int64_t *>(UbSPtr<uint64_t>(ARGSAVE_OFF)[4]);
    RawUbToGm(outGm + static_cast<uint64_t>(wBeg) * os, S4_OUT64_OFF, totalOut);
}

}  // namespace sbv66gen

#endif  // RANDOM_WALK_SB_V66GEN_H
