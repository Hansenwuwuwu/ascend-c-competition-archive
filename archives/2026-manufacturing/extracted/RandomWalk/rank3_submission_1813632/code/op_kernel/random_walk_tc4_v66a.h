#pragma once

// ============================================================================
// MODE 15 (TC4 / TC9 V65a): V63a + Zero-Dup VSEL(HWO32) + S1B2 Barrier Merge + Stage 0 Split!
//   1. vsel(P1_CLASSROW, HWO32 [src0Rep=0], P1_MASK) deletes 49-rep vector_dup (-47 ns!)
//   2. Stage 1B2 merges vreducev2(DIAG) into B020 & vnot(DIAG) into B021 -> DELETES B022 (-33 ns!)
//   3. Stage 0 splits BIT32B across B002..B004 + trims BIT32B to 13 reps -> finishes BEFORE MTE2 (-15 ns!)
//   4. Stage 3A replaces vgather(H0_COLCS8) with 1-rep vand(H0_COLD, W_M_CUR) (-9 ns!)
//   5. ICachePreLoad(10) + MODE 5 at 0x3d20 (zero TC1/2/5/8 impact, zero COLD40 ICache tax!)
// Exact target shape: N=100, E=400, B=512, L=8, p=0.5 (wP=4), q=2.0 (wQ=1), w1=2.
// ============================================================================

namespace tc4v66a {

// Persistent Meta Region [0x00000..0x03100) = 12,544 B
constexpr uint32_t COLI32_OFF      = 0x00000u; // 2,048 B (colI32[0..399], pad 0 -> 0x00800)
constexpr uint32_t COLOFF32_OFF    = 0x00800u; // 2,048 B (colI32 << 5 -> 0x01000)
constexpr uint32_t STI32_OFF       = 0x01000u; //   512 B (normLo[0..99], pad 0 -> 0x01200)
constexpr uint32_t DEGI32_OFF      = 0x01200u; //   512 B (normDeg[0..99], pad 0 -> 0x01400)
constexpr uint32_t STOFF32_OFF     = 0x01400u; //   512 B (normLo << 5 in S1 -> normLo * 160 in S2 -> 0x01600)
constexpr uint32_t ENOFF128_OFF    = 0x01600u; //   512 B (normHi[0..99] * 160 -> 0x01800)
constexpr uint32_t PTOSLOT_OFF     = 0x01800u; //   512 B ((curSlot<<8)|(prvSlot<<2), dead=0x4000 -> 0x01A00)
constexpr uint32_t SEEDI32_OFF     = 0x01A00u; //   256 B (seedI32[0..63] -> 0x01B00)
constexpr uint32_t IOTA_OFF        = 0x01B00u; //   512 B (iota[0..127] -> 0x01D00)
constexpr uint32_t RAND_RAW_OFF    = 0x01D00u; // 2,048 B (raw rand DMA -> 0x02500)
constexpr uint32_t HWQ32_OFF       = 0x02500u; //   256 B (1.0h)
constexpr uint32_t HWP32_OFF       = 0x02600u; //   256 B (4.0h)
constexpr uint32_t PAD4096_OFF     = 0x02700u; //   256 B (4096.0h)
constexpr uint32_t ZERO32_OFF      = 0x02800u; //   256 B (0.0f / 0)
constexpr uint32_t ARGSAVE_OFF     = 0x02900u; //   256 B (5 GM ptrs + +40=kVal)
constexpr uint32_t C_FE_OFF        = 0x02A00u; //   256 B (400.0f)
constexpr uint32_t P2_OFF          = 0x02B00u; //   256 B (P2[0..15])
constexpr uint32_t W_M_CUR_OFF     = 0x02C00u; //   256 B (0x00007F00u = curSlot << 8)
constexpr uint32_t W_M_PRV_OFF     = 0x02D00u; //   256 B (0x000000FCu = prvSlot << 2)
constexpr uint32_t W_C216_OFF      = 0x02E00u; //   256 B (216 = P_STRIDE/4)
constexpr uint32_t OUT_MASK_OFF    = 0x02F00u; //   256 B (0x01FF)
constexpr uint32_t C_3300_OFF      = 0x03000u; //   256 B (0x3300 = uniform ST level stride -> 0x03100)
constexpr uint32_t NODE_D_OFF      = 0x03200u; //   512 B (BG0 vs COL_D BG1! persistent iota<<16 -> 0x03400)
constexpr uint32_t SEED_IDX4_OFF   = 0x03400u; //   256 B (persistent seed<<2 -> 0x03500)
constexpr uint32_t HWO32_OFF       = 0x03500u; //   256 B (BG1 vs P1_CLASSROW BG0! 2.0h = 0x4000u -> 0x03600)

// Pass 1 Uniform 0x3300 BG-Alternating ST[0..8] [0x03800..0x1E300)
constexpr uint32_t ST_LVL_STRIDE   = 0x3300u;  // 13,056 B (%512==256 -> alternates BG0/BG1 every level!)
constexpr uint32_t ST_BASE_OFF     = 0x03800u; // 8*0x3300 + 0x1300 = 0x1AB00 -> ends 0x1E300!
constexpr uint32_t S0_COL_OFF      = 0x03800u; //   3,328 B (raw col DMA)
constexpr uint32_t S0_SEED_OFF     = 0x04500u; //     512 B (raw seed DMA)
constexpr uint32_t S0_RP_OFF       = 0x2F000u; //     808 B (raw rp[0..100] DMA -> 0x2F328 < 0x2FE00!)

constexpr uint32_t P1_M100_OFF     = 0x1E300u; //   256 B (+0=m100[0..99], +32=m1_100[1..100] -> 0x1E400)
constexpr uint32_t P1_BIT32B_OFF   = 0x1E400u; // 4,096 B (BG0 -> 0x1F400)
constexpr uint32_t P1_P2BCAST_OFF  = 0x1F500u; //   512 B (BG1 vs BIT32B BG0! -> 0x1F700)
constexpr uint32_t P1_KEEPLO8_OFF  = 0x1F700u; //   256 B -> 0x1F800
constexpr uint32_t P1_S0_T0_OFF    = 0x1F800u; // 2,048 B -> 0x20000
constexpr uint32_t P1_S0_T1_OFF    = 0x20000u; // 2,048 B (+1024=rawEndF, +1536=startF -> 0x20800)
constexpr uint32_t P1_S0_F32_OFF   = 0x20800u; // 2,048 B -> 0x21000
constexpr uint32_t P1_S0_RPTMP_OFF = 0x21000u; // 2,048 B -> 0x21800
constexpr uint32_t P1_S0_M0_OFF    = 0x21800u; // 1,536 B -> 0x21E00
constexpr uint32_t P1_OFFA_OFF     = 0x21E00u; //   512 B -> 0x22000
constexpr uint32_t P1_OFFB_OFF     = 0x22000u; //   512 B -> 0x22200
constexpr uint32_t P1_OFFL_OFF     = 0x22200u; //   512 B -> 0x22400
constexpr uint32_t P1_OFFR_OFF     = 0x22400u; //   512 B -> 0x22600
constexpr uint32_t P1_ACT32_OFF    = 0x22600u; //   512 B -> 0x22800
constexpr uint32_t P1_KI32_OFF     = 0x22800u; //   512 B -> 0x22A00
constexpr uint32_t P1_SPAN_OFF     = 0x22A00u; //   512 B -> 0x22C00
constexpr uint32_t P1_LVLOFF_OFF   = 0x22C00u; //   512 B -> 0x22E00
constexpr uint32_t P1_TMPL_OFF     = 0x22E00u; // 2,048 B -> 0x23600
constexpr uint32_t P1_TMPR_OFF     = 0x23600u; // 2,048 B -> 0x23E00
constexpr uint32_t P1_TMPD_OFF     = 0x23E00u; // 2,048 B -> 0x24600
constexpr uint32_t P1_MASK_OFF     = 0x24600u; // 1,024 B -> 0x24A00
constexpr uint32_t P1_DIAG_OFF     = 0x24A00u; // 1,024 B -> 0x24E00
constexpr uint32_t P1_CLASSROW_STRIDE = 288u;  // 9 * 32 B -> gcd(9,16)==1
constexpr uint32_t P1_CLASSROW_OFF = 0x24E00u; // 18,432 B (64 x 288 B -> 0x29600 < 0x29A00!)

// Hop-0 temporary scratch during ST[0..8]
constexpr uint32_t H0_TMP0_OFF     = 0x24E00u; //   256 B
constexpr uint32_t H0_TMP1_OFF     = 0x24F00u; //   256 B
constexpr uint32_t H0_TMP2_OFF     = 0x25000u; //   256 B
constexpr uint32_t H0_TMP3_OFF     = 0x25100u; //   256 B

// Disjoint High Region [0x29A00..0x2EE00)
constexpr uint32_t STOFF_ACT_OFF   = 0x29A00u; //   256 B -> 0x29B00
constexpr uint32_t ENOFF_ACT_OFF   = 0x29B00u; //   256 B -> 0x29C00
constexpr uint32_t P1_ACTID_OFF    = 0x29C00u; //   512 B -> 0x29E00
constexpr uint32_t CLASS_OFF       = 0x2B600u; // 14,336 B (dead after SCANB gather -> reused by COARSE_LUT!)
constexpr uint32_t COARSE_LUT_OFF  = 0x2AE00u; // 16,384 B (BG0, 0x2AE00..0x2EE00: written in PIPE_S behind BK!)

// Pass 2 & Pass 3 FIXED Compile-Time Layout (K <= 64, P_STRIDE = 864 B)
constexpr uint32_t P_STRIDE        = 864u;     // 27 * 32 B -> gcd(27,16)==1
constexpr uint32_t P_OFF           = 0x03800u; // 55,296 B (64 x 864 B -> 0x11000)
constexpr uint32_t COARSE_OFF      = 0x11000u; //  2,048 B (64 x 32 B  -> 0x11800)

// Stage 2 Compact 64-Row CUT_H & MASS_H [0x11800..0x15A00) -> reused by MASS_I32!
constexpr uint32_t CUT_H_OFF       = 0x11800u; //  8,192 B (BG0, 64 x 128 B -> 0x13800)
constexpr uint32_t MASS_H_OFF      = 0x13900u; //  8,192 B (BG1, 64 x 128 B -> 0x15900)
constexpr uint32_t MASS_I32_OFF    = 0x11900u; // 16,640 B (BG1 vs MASS_F32 BG0! 65 x 256 B -> 0x15A00)

// Disjoint Bridge Region [0x15A00..0x18200)
constexpr uint32_t COL_D_OFF       = 0x15D00u; // 2,048 B (BG1 -> 0x16500)
constexpr uint32_t COL_CS8_OFF     = 0x16600u; // 2,048 B (BG0 -> 0x16E00)
constexpr uint32_t COL_IDX4_OFF    = 0x16E00u; // 1,792 B -> 0x17500
constexpr uint32_t SEED_SLOT_OFF   = 0x17600u; //   256 B -> 0x17700
constexpr uint32_t H0_OUT0_OFF     = 0x17700u; //   256 B -> 0x17800
constexpr uint32_t H0_COLD_OFF     = 0x17800u; //   256 B -> 0x17900
constexpr uint32_t H0_COLCS8_OFF   = 0x17900u; //   256 B -> 0x17A00
constexpr uint32_t W_PRV_S2_OFF    = 0x17A00u; //   256 B (Bank A prvSlot << 2)
constexpr uint32_t W_CUR_CS8_OFF   = 0x17B00u; //   256 B (curSlot << 8)
constexpr uint32_t W_NXT_C32_OFF   = 0x17C00u; //   256 B (next hop COARSE off)
constexpr uint32_t W_PRV_PB0_OFF   = 0x17D00u; //   256 B (Bank A prvSlot * P_STRIDE)
constexpr uint32_t W_PRV_PB1_OFF   = 0x17E00u; //   256 B (Bank A prvSlot * P_STRIDE + 32)
constexpr uint32_t W_NXT_S2_OFF    = 0x17F00u; //   256 B (Bank B prvSlot << 2)
constexpr uint32_t W_NXT_PB0_OFF   = 0x18000u; //   256 B (Bank B prvSlot * P_STRIDE)
constexpr uint32_t W_NXT_PB1_OFF   = 0x18100u; //   256 B (Bank B prvSlot * P_STRIDE + 32 -> ends 0x18200!)

// Pass 2 IN-PLACE 160B BANK-FREE L5 BRENT-KUNG BUFFER
constexpr uint32_t SCANB_ROW_B     = 160u;
constexpr uint32_t SCANB_OFF       = 0x18200u; // 66,720 B (417 x 160 B -> 0x286A0)
constexpr uint32_t BLKSCR_OFF      = 0x28800u; //  2,048 B (BG0, 16 x 128 B -> 0x29000)
constexpr uint32_t BLKSCR2_OFF     = 0x29100u; //  2,048 B (BG1, 16 x 128 B -> 0x29900 < 0x29A00!)

// Overlapped Rand (BG0 / BG1!) + Persistent Hop-0 Output Buffers
constexpr uint32_t W_RAND_F32_OFF  = 0x2EE00u; // 2,048 B (BG0, 8 x 64 f32 -> 0x2F600)
constexpr uint32_t W_RAND_BITS_OFF = 0x2F700u; // 2,048 B (BG1 vs W_RAND_F32 BG0! -> 0x2FF00 < 0x30000!)
constexpr uint32_t H0_E04_OFF      = 0x29F00u; //   256 B (disjoint [0x29F00..0x2A100) < 0x2AE00!)
constexpr uint32_t H0_ALIVE_OFF    = 0x2A000u; //   256 B -> 0x2A100

// Pass 3 Pure-PIPE_V Walk Buffers [0x18200..0x29F00)
constexpr uint32_t W_OUTSTEP_STRIDE = 288u;    // 9 * 32 B -> gcd(9,16)==1
constexpr uint32_t W_OUTSTEP_OFF   = 0x18200u; //  4,608 B (16 x 288 B -> 0x19400)
constexpr uint32_t W_FINE_OFF      = 0x19400u; //  4,096 B (BG0 -> 0x1A400)
constexpr uint32_t W_TBRC_OFF      = 0x1A500u; //  4,096 B (BG1 -> 0x1B500)
constexpr uint32_t W_COARSE_OFF    = 0x1B600u; //  4,096 B (BG0, 64 x 64 B -> 0x1C600)
constexpr uint32_t W_SCR0_OFF      = 0x1C600u; //    256 B in S3B (BG0; 4 KB 0x1C600..0x1D600 in S4!)
constexpr uint32_t W_SCR1_OFF      = 0x1C700u; //    256 B in S3B (BG1)
constexpr uint32_t W_SCR2_OFF      = 0x1C800u; //    512 B in S3B (+0 BG0, +256 BG1 -> 0x1CA00)
constexpr uint32_t W_SCR3_OFF      = 0x1CB00u; //    768 B in S3B (+0 BG1, +256 BG0, +512 BG1 -> 0x1CE00)
constexpr uint32_t W_FMASK_OFF     = 0x1CE00u; //    256 B in S3B (BG0: FINE bitmask -> 0x1CF00)
constexpr uint32_t W_SCR4_OFF      = 0x1CF00u; //    256 B in S3B (BG1 vs W_SCR2 BG0! -> 0x1D000)
constexpr uint32_t W_SCR1_S4_OFF   = 0x1D700u; //  4,096 B in S4 ONLY (BG1 -> 0x1E700)
constexpr uint32_t W_OUT64_OFF     = 0x1E800u; //  4,608 B in S4 ONLY (BG0 -> 0x1FA00)

// Compact 65-Row CUT_F32 & MASS_F32
constexpr uint32_t CUT_F32_OFF     = 0x21D00u; // 16,640 B (BG1 vs CUT_H BG0! -> 0x25E00)
constexpr uint32_t MASS_F32_OFF    = 0x25E00u; // 16,640 B (BG0 vs MASS_H BG1 & MASS_I32 BG1! -> 0x29F00 < 0x2AE00!)

__aicore__ __attribute__((always_inline)) constexpr uint32_t StLvlRelOff(uint32_t lv) {
    return lv * ST_LVL_STRIDE;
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

template <uint32_t RAND_SRC_BASE>
__aicore__ __attribute__((always_inline)) void SetVa16RandTransposeConst() {
    uint64_t s0[8] = {
        RAND_SRC_BASE +  0u * 32u, RAND_SRC_BASE +  1u * 32u, RAND_SRC_BASE +  2u * 32u, RAND_SRC_BASE +  3u * 32u,
        RAND_SRC_BASE +  4u * 32u, RAND_SRC_BASE +  5u * 32u, RAND_SRC_BASE +  6u * 32u, RAND_SRC_BASE +  7u * 32u
    };
    uint64_t s1[8] = {
        RAND_SRC_BASE +  8u * 32u, RAND_SRC_BASE +  9u * 32u, RAND_SRC_BASE + 10u * 32u, RAND_SRC_BASE + 11u * 32u,
        RAND_SRC_BASE + 12u * 32u, RAND_SRC_BASE + 13u * 32u, RAND_SRC_BASE + 14u * 32u, RAND_SRC_BASE + 15u * 32u
    };
    uint64_t d0[8] = {
        W_RAND_F32_OFF + 0u * 256u + 0u, W_RAND_F32_OFF + 0u * 256u + 32u,
        W_RAND_F32_OFF + 1u * 256u + 0u, W_RAND_F32_OFF + 1u * 256u + 32u,
        W_RAND_F32_OFF + 2u * 256u + 0u, W_RAND_F32_OFF + 2u * 256u + 32u,
        W_RAND_F32_OFF + 3u * 256u + 0u, W_RAND_F32_OFF + 3u * 256u + 32u
    };
    uint64_t d1[8] = {
        W_RAND_F32_OFF + 4u * 256u + 0u, W_RAND_F32_OFF + 4u * 256u + 32u,
        W_RAND_F32_OFF + 5u * 256u + 0u, W_RAND_F32_OFF + 5u * 256u + 32u,
        W_RAND_F32_OFF + 6u * 256u + 0u, W_RAND_F32_OFF + 6u * 256u + 32u,
        W_RAND_F32_OFF + 7u * 256u + 0u, W_RAND_F32_OFF + 7u * 256u + 32u
    };
    set_va_reg_sb(VA2, s0);
    set_va_reg_sb(VA3, s1);
    set_va_reg_sb(VA0, d0);
    set_va_reg_sb(VA1, d1);
}

template <typename T>
__aicore__ __attribute__((always_inline)) __ubuf__ T *UbScalarPtr(uint32_t byteOff) {
    return reinterpret_cast<__ubuf__ T *>(static_cast<uintptr_t>(byteOff));
}

__aicore__ __attribute__((always_inline)) void SetVa16CoarseFromBaConst() {
    uint64_t s0[8] = {
        PAD4096_OFF,
        PAD4096_OFF,
        BLKSCR_OFF +  0u * 128u, BLKSCR_OFF +  1u * 128u,
        BLKSCR_OFF +  2u * 128u, BLKSCR_OFF +  3u * 128u,
        BLKSCR_OFF +  4u * 128u, BLKSCR_OFF +  5u * 128u
    };
    uint64_t s1[8] = {
        BLKSCR_OFF +  6u * 128u, BLKSCR_OFF +  7u * 128u,
        BLKSCR_OFF +  8u * 128u, BLKSCR_OFF +  9u * 128u,
        BLKSCR_OFF + 10u * 128u, BLKSCR_OFF + 11u * 128u,
        PAD4096_OFF,
        PAD4096_OFF
    };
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

__aicore__ __attribute__((always_inline)) void InPlaceBrentKung160BL5(uint64_t rowMask) {
    __ubuf__ half *X  = UbPtr<half>(SCANB_OFF);
    __ubuf__ half *bA = UbPtr<half>(BLKSCR_OFF);
    __ubuf__ half *bB = UbPtr<half>(BLKSCR2_OFF);
    half hZero = static_cast<half>(0.0f);

    RawMaskFull();
    vector_dup(bA + 13u * 64u, hZero, 2u, 1, 1, 8, 0);

    set_vector_mask(0ULL, rowMask);
    vadd(X +  1u * 80u, X +  1u * 80u, X +  0u * 80u, 208u, 1, 1, 1,  10,  10,  10);
    PipeBarrier<PIPE_V>();
    vadd(X +  3u * 80u, X +  3u * 80u, X +  1u * 80u, 104u, 1, 1, 1,  20,  20,  20);
    PipeBarrier<PIPE_V>();
    vadd(X +  7u * 80u, X +  7u * 80u, X +  3u * 80u,  52u, 1, 1, 1,  40,  40,  40);
    PipeBarrier<PIPE_V>();
    vadd(X + 15u * 80u, X + 15u * 80u, X +  7u * 80u,  26u, 1, 1, 1,  80,  80,  80);
    PipeBarrier<PIPE_V>();
    vadd(bA,            X + 31u * 80u, X + 15u * 80u,  13u, 1, 1, 1,   4, 160, 160);
    PipeBarrier<PIPE_V>();

    vadds(bB, bA, hZero, 1, 1, 1, 8, 8);
    set_vector_mask(rowMask, rowMask);
    vadd(bB +  64u, bA +  64u, bA, 6u, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
    vadds(bA, bB, hZero, 1, 1, 1, 8, 8);
    vadd(bA + 128u, bB + 128u, bB, 6u, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
    vadds(bB, bA, hZero, 2, 1, 1, 8, 8);
    vadd(bB + 256u, bA + 256u, bA, 5u, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
    vadds(bA, bB, hZero, 4, 1, 1, 8, 8);
    vadd(bA + 512u, bB + 512u, bB, 3u, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();

    set_vector_mask(0ULL, rowMask);
    vadds(X + 31u * 80u, bA, hZero, 13u, 1, 1, 160, 4);
    vadd(X + 47u * 80u, X + 47u * 80u, bA, 12u, 1, 1, 1, 160, 160, 4);
    PipeBarrier<PIPE_V>();
    vadd(X + 23u * 80u, X + 23u * 80u, X + 15u * 80u,  25u, 1, 1, 1,  80,  80,  80);
    PipeBarrier<PIPE_V>();
    vadd(X + 11u * 80u, X + 11u * 80u, X +  7u * 80u,  51u, 1, 1, 1,  40,  40,  40);
    PipeBarrier<PIPE_V>();
    SetVa16CoarseFromBaConst();
    vadd(X +  5u * 80u, X +  5u * 80u, X +  3u * 80u, 103u, 1, 1, 1,  20,  20,  20);
    PipeBarrier<PIPE_V>();
    SetVa16LinearConst<SCANB_OFF + 0u, SCANB_ROW_B, P_OFF + 0u * P_STRIDE, P_STRIDE, true>();
    vadd(X +  2u * 80u, X +  2u * 80u, X +  1u * 80u, 207u, 1, 1, 1,  10,  10,  10);
    RawMaskFull();
    PipeBarrier<PIPE_V>();
}

template <typename DT_RAND>
__aicore__ __attribute__((cold, noinline)) void RunTc4V24ColdFallbackFromUb() {
    const __ubuf__ uint64_t *argSave = UbPtr<uint64_t>(ARGSAVE_OFF);
    const __gm__ int64_t *rpGm = reinterpret_cast<const __gm__ int64_t *>(argSave[0]);
    const __gm__ int64_t *clGm = reinterpret_cast<const __gm__ int64_t *>(argSave[1]);
    const __gm__ int64_t *spGm = reinterpret_cast<const __gm__ int64_t *>(argSave[2]);
    const __gm__ DT_RAND *rdGm = reinterpret_cast<const __gm__ DT_RAND *>(argSave[3]);
    __gm__ int64_t *outGm = reinterpret_cast<__gm__ int64_t *>(argSave[4]);

    const uint32_t c = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t wBeg = c << 6;
    const uint32_t elemBeg = c * 576u;
    constexpr uint32_t QSHIFT = IsHalfType<DT_RAND>::value ? 24u : 43u;

    constexpr uint32_t FB_RP_OFF   = 0x00000u;
    constexpr uint32_t FB_COL_OFF  = 0x00400u;
    constexpr uint32_t FB_SEED_OFF = 0x01200u;
    constexpr uint32_t FB_RAND_OFF = 0x01400u;
    constexpr uint32_t FB_OUT_OFF  = 0x03000u;

    SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
    RawGmToUb(FB_RP_OFF, rpGm, 101u);
    RawGmToUb(FB_COL_OFF, clGm, 400u);
    RawGmToUb(FB_SEED_OFF, spGm + wBeg, 64u);
    RawGmToUb(FB_RAND_OFF, rdGm + static_cast<uint64_t>(wBeg) * 8u, 512u);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);

    const __ubuf__ int64_t *rpUb  = UbPtr<int64_t>(FB_RP_OFF);
    const __ubuf__ int64_t *colUb = UbPtr<int64_t>(FB_COL_OFF);
    const __ubuf__ int64_t *spUb  = UbPtr<int64_t>(FB_SEED_OFF);
    const __ubuf__ DT_RAND *rdUb  = UbPtr<DT_RAND>(FB_RAND_OFF);
    __ubuf__ int64_t *outUb       = UbPtr<int64_t>(FB_OUT_OFF);

    for (uint32_t i = 0u; i < 64u; ++i) {
        int64_t v = spUb[i];
        int64_t prev = v;
        __ubuf__ int64_t *oRow = outUb + i * 9u;
        oRow[0] = v;
        for (uint32_t s = 0u; s < 8u; ++s) {
            int64_t nxt = v;
            if (static_cast<uint64_t>(v) < 100ULL) {
                const int64_t st = rpUb[v];
                int64_t en = rpUb[v + 1];
                if (en > 400) en = 400;
                if (static_cast<uint64_t>(st) < 400ULL && en > st) {
                    const uint32_t deg = static_cast<uint32_t>(en - st);
                    uint64_t q = 0ULL;
                    if constexpr (IsHalfType<DT_RAND>::value) {
                        q = DecodeHalfBitsQ24Leaf(reinterpret_cast<const __ubuf__ uint16_t *>(rdUb)[i * 8u + s]);
                    } else {
                        q = DecodeFloatBitsQ43Leaf(reinterpret_cast<const __ubuf__ uint32_t *>(rdUb)[i * 8u + s]);
                    }
                    if (deg == 1u) {
                        nxt = colUb[st];
                    } else if (s == 0u) {
                        uint32_t idx = static_cast<uint32_t>((q * static_cast<uint64_t>(deg)) >> QSHIFT);
                        if (idx >= deg) idx = deg - 1u;
                        nxt = colUb[st + idx];
                    } else {
                        int64_t ps = 0, pe = 0;
                        if (static_cast<uint64_t>(prev) < 100ULL) {
                            ps = rpUb[prev]; pe = rpUb[prev + 1];
                            if (pe > 400) pe = 400;
                            if (static_cast<uint64_t>(ps) >= 400ULL || pe <= ps) { ps = 0; pe = 0; }
                        }
                        uint32_t totW = 0u;
                        for (uint32_t k = 0u; k < deg; ++k) {
                            const int64_t x = colUb[st + k];
                            uint32_t w = 1u;
                            if (x == prev) w = 4u;
                            else { for (int64_t j = ps; j < pe; ++j) if (colUb[j] == x) { w = 2u; break; } }
                            totW += w;
                        }
                        uint32_t tgt = static_cast<uint32_t>((q * static_cast<uint64_t>(totW)) >> QSHIFT);
                        if (tgt >= totW) tgt = totW - 1u;
                        uint32_t acc = 0u, pick = deg - 1u;
                        for (uint32_t k = 0u; k < deg; ++k) {
                            const int64_t x = colUb[st + k];
                            uint32_t w = 1u;
                            if (x == prev) w = 4u;
                            else { for (int64_t j = ps; j < pe; ++j) if (colUb[j] == x) { w = 2u; break; } }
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
    RawUbToGm(outGm + elemBeg, FB_OUT_OFF, 576u);
}

__aicore__ __attribute__((noinline)) void EmitTc4V24Epilogue() {
    const uint32_t cOut = static_cast<uint32_t>(GetBlockIdx());
    const uint64_t outAddr = UbPtr<uint64_t>(ARGSAVE_OFF)[4];
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vconv_s322s64(UbPtr<int64_t>(W_OUT64_OFF), UbPtr<int32_t>(W_SCR1_S4_OFF), 18u, 1, 1, 8, 4);
    RawMaskFull();
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    const uint32_t outElemBeg = (cOut << 6) * 9u;
    copy_ubuf_to_gm(
        reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ int64_t *>(outAddr) + outElemBeg),
        UbPtr<void>(W_OUT64_OFF), 0, 1, 144u, 0, 0);
}

__aicore__ __attribute__((always_inline)) void InitIotaP2PipeS() {
    __ubuf__ uint64_t *io = UbPtr<uint64_t>(IOTA_OFF);
    io[0] = 0x0000000100000000ULL;
    io[1] = 0x0000000300000002ULL;
    io[2] = 0x0000000500000004ULL;
    io[3] = 0x0000000700000006ULL;
    __ubuf__ uint64_t *p2 = UbPtr<uint64_t>(P2_OFF);
    p2[0] = 0x0008000400020001ULL;
    p2[1] = 0x0080004000200010ULL;
    p2[2] = 0x0800040002000100ULL;
    p2[3] = 0x8000400020001000ULL;
}

__aicore__ __attribute__((always_inline)) void SaveArgsAndM100PipeS(
    uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4) {
    __ubuf__ uint64_t *argSave = UbPtr<uint64_t>(ARGSAVE_OFF);
    argSave[0] = a0;
    argSave[1] = a1;
    argSave[2] = a2;
    argSave[3] = a3;
    argSave[4] = a4;
    __ubuf__ uint64_t *m100 = UbPtr<uint64_t>(P1_M100_OFF);
    m100[0] = ~0ULL;
    m100[1] = 0xFFFFFFFFFULL;
    m100[2] = 0ULL;
    m100[3] = 0ULL;
    // +32 B: m1_100 = bits [1..100] (1-op vreducev2 rawEndF = hiF[1..100]!)
    m100[4] = 0xFFFFFFFFFFFFFFFEULL;
    m100[5] = 0x0000001FFFFFFFFFULL;
    m100[6] = 0ULL;
    m100[7] = 0ULL;
}

template <typename DT_RAND, uint32_t C_BLK = 8u>
__aicore__ inline void RunTc4V66a(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR seed, GM_ADDR rand, GM_ADDR out) {
    static_assert(C_BLK == 8u, "V66a locks C_BLK = 8u");
    AscendC::ICachePreLoad(8);

    const uint32_t c = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t wBeg = c << 6;

    if (__builtin_expect((((reinterpret_cast<uint64_t>(col) | reinterpret_cast<uint64_t>(out) |
                            reinterpret_cast<uint64_t>(seed) | reinterpret_cast<uint64_t>(rand)) & 31ULL) != 0ULL), 0)) {
        SaveArgsAndM100PipeS(
            reinterpret_cast<uint64_t>(rowptr), reinterpret_cast<uint64_t>(col),
            reinterpret_cast<uint64_t>(seed), reinterpret_cast<uint64_t>(rand), reinterpret_cast<uint64_t>(out));
        return RunTc4V24ColdFallbackFromUb<DT_RAND>();
    }

    // 1. Fire ONLY 4 aligned input DMAs at cycle 0 (0.34 us MTE2!)
    copy_gm_to_ubuf_align_b32(
        UbPtr<uint32_t>(S0_RP_OFF),
        const_cast<__gm__ uint32_t *>(reinterpret_cast<const __gm__ uint32_t *>(rowptr)),
        0, 1, 808u, 0, 0, 0, 0);
    copy_gm_to_ubuf(
        UbPtr<void>(S0_COL_OFF),
        const_cast<__gm__ void *>(reinterpret_cast<const __gm__ void *>(col)),
        0, 1, 100u, 0, 0);
    copy_gm_to_ubuf(
        UbPtr<void>(S0_SEED_OFF),
        reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ int64_t *>(seed) + wBeg),
        0, 1, 16u, 0, 0);
    if constexpr (IsHalfType<DT_RAND>::value) {
        copy_gm_to_ubuf(
            UbPtr<void>(RAND_RAW_OFF),
            reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ uint16_t *>(rand) + (wBeg << 3)),
            0, 1, 32u, 0, 0);
    } else {
        copy_gm_to_ubuf(
            UbPtr<void>(RAND_RAW_OFF),
            reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ uint32_t *>(rand) + (wBeg << 3)),
            0, 1, 64u, 0, 0);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    // Split PIPE_S init: ONLY 8 u64 stores (IOTA + P2) before S_V(0)!
    InitIotaP2PipeS();
    SetFlag<HardEvent::S_V>(EVENT_ID0);

    SetMaskNorm();
    RawMaskFull();
    float fZero = 0.0f;
    float fOne  = 1.0f;
    int32_t c0  = 0;

    vector_dup(UbPtr<float>(ZERO32_OFF),        fZero, 1, 1, 1, 8, 0);
    vector_dup(UbPtr<float>(C_FE_OFF),          static_cast<float>(400.0f), 1, 1, 1, 8, 0);
    vector_dup(UbPtr<uint16_t>(HWQ32_OFF),      static_cast<uint16_t>(0x3C00u), 1, 1, 1, 8, 0);
    vector_dup(UbPtr<uint16_t>(HWO32_OFF),      static_cast<uint16_t>(0x4000u), 1, 1, 1, 8, 0);
    vector_dup(UbPtr<uint16_t>(HWP32_OFF),      static_cast<uint16_t>(0x4400u), 1, 1, 1, 8, 0);
    vector_dup(UbPtr<uint16_t>(PAD4096_OFF),    static_cast<uint16_t>(0x6C00u), 1, 1, 1, 8, 0);
    vector_dup(UbPtr<uint16_t>(P1_KEEPLO8_OFF), static_cast<uint16_t>(0x00FFu), 1, 1, 1, 8, 0);
    vector_dup(UbPtr<uint32_t>(W_M_CUR_OFF),    0x00007F00u, 1, 1, 1, 8, 0);
    vector_dup(UbPtr<uint32_t>(W_M_PRV_OFF),    0x000000FCu, 1, 1, 1, 8, 0);
    vector_dup(UbPtr<int32_t>(W_C216_OFF),      static_cast<int32_t>(P_STRIDE >> 2), 1, 1, 1, 8, 0);
    vector_dup(UbPtr<uint16_t>(OUT_MASK_OFF),   static_cast<uint16_t>(0x01FFu), 1, 1, 1, 8, 0);
    vector_dup(UbPtr<int32_t>(C_3300_OFF),      static_cast<int32_t>(ST_LVL_STRIDE), 1, 1, 1, 8, 0);
    vector_dup(UbPtr<int32_t>(COLI32_OFF + 1536u),      c0, 1, 1, 1, 8, 0);
    vector_dup(UbPtr<uint32_t>(PTOSLOT_OFF),            0x00004000u, 2, 1, 1, 8, 0);
    vector_dup(UbPtr<int32_t>(P1_BIT32B_OFF),           c0, 13, 1, 1, 8, 0);
    vector_dup(UbPtr<int32_t>(ST_BASE_OFF + 400u * 32u),c0, 2, 1, 1, 8, 0); // ST[0] tail zeros -> 50-rep vgatherb!
    vector_dup(UbPtr<int32_t>(P1_S0_T0_OFF + 1536u),    c0, 1, 1, 1, 8, 0);
    vector_dup(UbPtr<int32_t>(P1_S0_T1_OFF + 1280u),    c0, 1, 1, 1, 8, 0);
    vector_dup(UbPtr<float>(P1_S0_RPTMP_OFF + 256u),    fZero, 1, 1, 1, 8, 0);
    vector_dup(UbPtr<float>(P1_S0_RPTMP_OFF + 1536u),   fZero, 2, 1, 1, 8, 0);
    vector_dup(UbPtr<uint16_t>(P1_S0_M0_OFF),           static_cast<uint16_t>(0), 6, 1, 1, 8, 0);
    vector_dup(UbPtr<uint32_t>(P1_ACTID_OFF),           0u, 1, 1, 1, 8, 0);
    vector_dup(UbPtr<float>(MASS_F32_OFF + 64u * 256u), fZero, 1, 1, 1, 8, 0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    PipeBarrier<PIPE_V>();

    // Hide BIT32B (split across B002..B004!) + NODE_D + VA0..VA3 completely inside Stage 0 MTE2 shadow!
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
        set_vector_mask(0x0010001000100010ULL, 0x0010001000100010ULL);
        vadds(bit32 + (4u << 8), p2Bc, static_cast<int16_t>(0), 2, 1, 1, 8, 8);
        set_vector_mask(0x0020002000200020ULL, 0x0020002000200020ULL);
        vadds(bit32 + (5u << 8), p2Bc, static_cast<int16_t>(0), 2, 1, 1, 8, 8);
        set_vector_mask(0x0040004000400040ULL, 0x0040004000400040ULL);
        vadds(bit32 + (6u << 8), p2Bc, static_cast<int16_t>(0), 1, 1, 1, 8, 8);
        RawMaskFull();
        set_cmpmask(UbPtr<float>(C_FE_OFF));
        vshl(UbPtr<uint32_t>(NODE_D_OFF), UbPtr<uint32_t>(IOTA_OFF), 16u, 2, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
    }

    // Write ARGSAVE + m100 on PIPE_S while PIPE_V runs BIT32B & waits for MTE2!
    SaveArgsAndM100PipeS(
        reinterpret_cast<uint64_t>(rowptr), reinterpret_cast<uint64_t>(col),
        reinterpret_cast<uint64_t>(seed), reinterpret_cast<uint64_t>(rand), reinterpret_cast<uint64_t>(out));
    SetFlag<HardEvent::S_V>(EVENT_ID1);

    // ========================================================================
    // STAGE 1A: Zero-VGATHER Parse + B010 ST[0] (B011 DELETED!) + Hidden V_S!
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
        set_vector_mask(0ULL, 101ULL);
        vconv_s642f32r(rawF, UbPtr<int64_t>(S0_RP_OFF), 1, 1, 1, 4, 8);
        set_vector_mask(0ULL, 800ULL);
        vreducev2(UbPtr<uint32_t>(COLI32_OFF),   UbPtr<uint32_t>(S0_COL_OFF), UbPtr<uint32_t>(S0_COL_OFF), 1, 1, 1, 8, 1);
        vreducev2(UbPtr<uint32_t>(P1_S0_T0_OFF), UbPtr<uint32_t>(S0_COL_OFF), UbPtr<uint32_t>(S0_COL_OFF), 1, 1, 2, 8, 1);
        set_vector_mask(0ULL, 128ULL);
        vreducev2(UbPtr<uint32_t>(SEEDI32_OFF),  UbPtr<uint32_t>(S0_SEED_OFF), UbPtr<uint32_t>(S0_SEED_OFF), 1, 1, 1, 8, 1);
        vreducev2(UbPtr<uint32_t>(P1_S0_T1_OFF), UbPtr<uint32_t>(S0_SEED_OFF), UbPtr<uint32_t>(S0_SEED_OFF), 1, 1, 2, 8, 1);
        SetMaskNorm();
        RawMaskFull();
        if constexpr (IsHalfType<DT_RAND>::value) {
            SetVa16RandTransposeConst<W_RAND_BITS_OFF>();
        } else {
            SetVa16RandTransposeConst<RAND_RAW_OFF>();
        }
        PipeBarrier<PIPE_V>();

        float f100 = 100.0f;
        float f400 = 400.0f;
        // S0_RP_OFF is dead now -> overlap RAND transpose in B006!
        if constexpr (IsHalfType<DT_RAND>::value) {
            vconv_f162f32(UbPtr<float>(W_RAND_BITS_OFF), UbPtr<half>(RAND_RAW_OFF), 8, 1, 1, 8, 4);
        } else {
            scatter_vnchwconv_b32(VA0, VA2, 4, 2, 16);
        }
        vmins(hiF, rawF, f400, 2, 1, 1, 8, 8);
        vcmpvs_ge(UbPtr<uint8_t>(P1_S0_RPTMP_OFF + 1536u), rawF, fZero, 2, 1, 1, 8, 8);
        vconv_s322f32(UbPtr<float>(P1_S0_F32_OFF), UbPtr<int32_t>(COLI32_OFF), 7, 1, 1, 8, 8);
        vcmpvs_eq(m2, UbPtr<int32_t>(P1_S0_T0_OFF), c0, 7, 1, 1, 8, 8);
        vconv_s322f32(UbPtr<float>(P1_S0_T1_OFF + 512u), UbPtr<int32_t>(SEEDI32_OFF), 1, 1, 1, 8, 8);
        vcmpvs_eq(m5, UbPtr<int32_t>(P1_S0_T1_OFF), c0, 1, 1, 1, 8, 8);
        WaitFlag<HardEvent::S_V>(EVENT_ID1);
        PipeBarrier<PIPE_V>();

        vsel(startF, hiF, UbPtr<uint8_t>(P1_S0_RPTMP_OFF + 1536u), 2, 1, 1, 1, 8, 8, 8, 1);
        vcmpvs_ge(m0, UbPtr<float>(P1_S0_F32_OFF), fZero, 7, 1, 1, 8, 8);
        vcmpvs_lt(m1, UbPtr<float>(P1_S0_F32_OFF), f100,  7, 1, 1, 8, 8);
        vcmpvs_ge(m3, UbPtr<float>(P1_S0_T1_OFF + 512u), fZero, 1, 1, 1, 8, 8);
        vcmpvs_lt(m4, UbPtr<float>(P1_S0_T1_OFF + 512u), f100,  1, 1, 1, 8, 8);
        vmaxs(UbPtr<int32_t>(COLI32_OFF),  UbPtr<int32_t>(COLI32_OFF),  c0, 7, 1, 1, 8, 8);
        vmaxs(UbPtr<int32_t>(SEEDI32_OFF), UbPtr<int32_t>(SEEDI32_OFF), c0, 1, 1, 1, 8, 8);
        SetMaskCount();
        set_vector_mask(0ULL, 101ULL);
        vreducev2(UbPtr<uint32_t>(P1_S0_T1_OFF + 1024u), UbPtr<uint32_t>(P1_S0_RPTMP_OFF + 768u), UbPtr<uint32_t>(P1_M100_OFF + 32u), 1, 1, 0, 8, 1);
        SetMaskNorm();
        RawMaskFull();
        PipeBarrier<PIPE_V>();

        vsub(UbPtr<float>(P1_S0_RPTMP_OFF), rawEndF, startF, 2, 1, 1, 1, 8, 8, 8);
        vconv_f322s32z(UbPtr<int32_t>(STI32_OFF), startF, 2, 1, 1, 8, 8);
        vconv_f322s32z(UbPtr<int32_t>(ENOFF128_OFF), rawEndF, 2, 1, 1, 8, 8);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(m0), reinterpret_cast<__ubuf__ uint16_t *>(m0),
             reinterpret_cast<__ubuf__ uint16_t *>(m1), 1, 1, 1, 1, 8, 8, 8);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(m3), reinterpret_cast<__ubuf__ uint16_t *>(m3),
             reinterpret_cast<__ubuf__ uint16_t *>(m4), 1, 1, 1, 1, 8, 8, 8);
        vmins(UbPtr<int32_t>(COLI32_OFF),  UbPtr<int32_t>(COLI32_OFF),  static_cast<int32_t>(99), 7, 1, 1, 8, 8);
        vmins(UbPtr<int32_t>(SEEDI32_OFF), UbPtr<int32_t>(SEEDI32_OFF), static_cast<int32_t>(99), 1, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        // Advance P1_SPAN = max(rawEnd-start, 1.0f) to B009!
        vcmpvs_gt(UbPtr<uint8_t>(P1_S0_RPTMP_OFF + 1792u), UbPtr<float>(P1_S0_RPTMP_OFF), fZero, 2, 1, 1, 8, 8);
        vmaxs(UbPtr<float>(P1_SPAN_OFF), UbPtr<float>(P1_S0_RPTMP_OFF), fOne, 2, 1, 1, 8, 8);
        vmaxs(UbPtr<float>(P1_S0_RPTMP_OFF), UbPtr<float>(P1_S0_RPTMP_OFF), fZero, 2, 1, 1, 8, 8);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(m0), reinterpret_cast<__ubuf__ uint16_t *>(m0),
             reinterpret_cast<__ubuf__ uint16_t *>(m2), 1, 1, 1, 1, 8, 8, 8);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(m3), reinterpret_cast<__ubuf__ uint16_t *>(m3),
             reinterpret_cast<__ubuf__ uint16_t *>(m5), 1, 1, 1, 1, 8, 8, 8);
        vshl(UbPtr<uint32_t>(COLOFF32_OFF),  UbPtr<uint32_t>(COLI32_OFF),  5u, 7, 1, 1, 8, 8);
        vshl(UbPtr<uint32_t>(SEED_IDX4_OFF), UbPtr<uint32_t>(SEEDI32_OFF), 2u, 1, 1, 1, 8, 8);
        set_cmpmask(UbPtr<float>(ZERO32_OFF));
        PipeBarrier<PIPE_V>();

        // B010: VGATHERB(ST0, 50 reps) runs HERE -> COMPLETELY DELETES B011!
        vconv_f322s32z(UbPtr<int32_t>(DEGI32_OFF), UbPtr<float>(P1_S0_RPTMP_OFF), 2, 1, 1, 8, 8);
        vshr(UbPtr<uint32_t>(P1_SPAN_OFF), UbPtr<uint32_t>(P1_SPAN_OFF), 23u, 2, 1, 1, 8, 8, false);
        vand(UbPtr<uint16_t>(P1_S0_RPTMP_OFF + 1792u), UbPtr<uint16_t>(P1_S0_RPTMP_OFF + 1792u),
             UbPtr<uint16_t>(P1_M100_OFF), 1, 1, 1, 1, 8, 8, 8);
        vgatherb(UbPtr<uint16_t>(ST_BASE_OFF), UbPtr<uint32_t>(COLOFF32_OFF), P1_BIT32B_OFF, 8, 1, 50u);
        PipeBarrier<PIPE_V>();
    }

    // ========================================================================
    // STAGE 1B-1: Uniform 0x3300 ST[1..8] (Full-Width RawMaskFull!) || HOP 0 + ACTID + STOFF/ENOFF_ACT!
    // ========================================================================
    {
        // Lv 1: 2xVSEL(STI32/ENOFF) + VREDUCEV2(ACTID) + SetFlag<V_S> overlapped behind ST[1]!
        vsel(UbPtr<float>(STI32_OFF),    UbPtr<float>(STI32_OFF),    UbPtr<uint8_t>(P1_S0_RPTMP_OFF + 1792u), 2, 1, 1, 1, 8, 8, 8, 1);
        vsel(UbPtr<float>(ENOFF128_OFF), UbPtr<float>(ENOFF128_OFF), UbPtr<uint8_t>(P1_S0_RPTMP_OFF + 1792u), 2, 1, 1, 1, 8, 8, 8, 1);
        SetMaskCount();
        set_vector_mask(0ULL, 128ULL);
        vreducev2(UbPtr<uint32_t>(P1_ACTID_OFF), UbPtr<uint32_t>(IOTA_OFF), UbPtr<uint32_t>(P1_S0_RPTMP_OFF + 1792u), 1, 1, 0, 8, 1);
        SetMaskNorm();
        RawMaskFull();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        if constexpr (IsHalfType<DT_RAND>::value) {
            scatter_vnchwconv_b32(VA0, VA2, 4, 2, 16);
        } else {
            vmaxs(UbPtr<float>(W_RAND_F32_OFF), UbPtr<float>(W_RAND_F32_OFF), 0x1p-12f, 8, 1, 1, 8, 8);
        }
        vgather(UbPtr<uint32_t>(H0_TMP2_OFF), UbPtr<uint32_t>(SEED_IDX4_OFF), DEGI32_OFF, 8, 1);
        vadds(UbPtr<int32_t>(P1_OFFA_OFF),  UbPtr<int32_t>(P1_SPAN_OFF), static_cast<int32_t>(-127), 2, 1, 1, 8, 8);
        vshl(UbPtr<uint32_t>(P1_SPAN_OFF),  UbPtr<uint32_t>(P1_SPAN_OFF), 23u, 2, 1, 1, 8, 8);
        vor(UbPtr<uint16_t>(ST_BASE_OFF + StLvlRelOff(1u)), UbPtr<uint16_t>(ST_BASE_OFF + StLvlRelOff(0u)),
            UbPtr<uint16_t>(ST_BASE_OFF + StLvlRelOff(0u)) + 16u, 50u, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();

        // Lv 2
        if constexpr (IsHalfType<DT_RAND>::value) {
            vmaxs(UbPtr<float>(W_RAND_F32_OFF), UbPtr<float>(W_RAND_F32_OFF), fZero, 8, 1, 1, 8, 8);
        } else {
            vmins(UbPtr<float>(W_RAND_F32_OFF), UbPtr<float>(W_RAND_F32_OFF), 0.9999999403953552f, 8, 1, 1, 8, 8);
        }
        vgather(UbPtr<uint32_t>(H0_TMP1_OFF), UbPtr<uint32_t>(SEED_IDX4_OFF), STI32_OFF, 8, 1);
        vconv_s322f32(UbPtr<float>(H0_TMP0_OFF), UbPtr<int32_t>(H0_TMP2_OFF), 1, 1, 1, 8, 8);
        vmul(UbPtr<int32_t>(P1_LVLOFF_OFF), UbPtr<int32_t>(P1_OFFA_OFF), UbPtr<int32_t>(C_3300_OFF), 2, 1, 1, 1, 8, 8, 0);
        vconv_f322s32z(UbPtr<int32_t>(P1_SPAN_OFF), UbPtr<float>(P1_SPAN_OFF), 2, 1, 1, 8, 8);
        vshl(UbPtr<uint32_t>(P1_S0_T0_OFF), UbPtr<uint32_t>(ENOFF128_OFF), 5u, 2, 1, 1, 8, 8);
        vshl(UbPtr<uint32_t>(STOFF32_OFF),  UbPtr<uint32_t>(STI32_OFF),    5u, 2, 1, 1, 8, 8);
        vshl(UbPtr<uint32_t>(P1_ACT32_OFF), UbPtr<uint32_t>(P1_ACTID_OFF), 5u, 1, 1, 1, 8, 8);
        vshl(UbPtr<uint32_t>(P1_KI32_OFF),  UbPtr<uint32_t>(P1_ACTID_OFF), 2u, 1, 1, 1, 8, 8);
        vor(UbPtr<uint16_t>(ST_BASE_OFF + StLvlRelOff(2u)), UbPtr<uint16_t>(ST_BASE_OFF + StLvlRelOff(1u)),
            UbPtr<uint16_t>(ST_BASE_OFF + StLvlRelOff(1u)) + 32u, 50u, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();

        // Lv 3
        if constexpr (IsHalfType<DT_RAND>::value) {
            vmins(UbPtr<float>(W_RAND_F32_OFF), UbPtr<float>(W_RAND_F32_OFF), 0.99951171875f, 8, 1, 1, 8, 8);
        } else {
            vshl(UbPtr<uint32_t>(W_RAND_BITS_OFF), UbPtr<uint32_t>(W_RAND_F32_OFF), 16u, 8, 1, 1, 8, 8);
        }
        vcmpvs_gt(UbPtr<uint8_t>(H0_ALIVE_OFF), UbPtr<float>(H0_TMP0_OFF), fZero, 1, 1, 1, 8, 8);
        vshl(UbPtr<uint32_t>(ENOFF128_OFF), UbPtr<uint32_t>(ENOFF128_OFF), 7u, 2, 1, 1, 8, 8);
        vshl(UbPtr<uint32_t>(P1_S0_T1_OFF), UbPtr<uint32_t>(STOFF32_OFF),  2u, 2, 1, 1, 8, 8);
        vadd(UbPtr<int32_t>(P1_OFFA_OFF),  UbPtr<int32_t>(STOFF32_OFF),  UbPtr<int32_t>(P1_LVLOFF_OFF), 2, 1, 1, 1, 8, 8, 8);
        vsub(UbPtr<int32_t>(P1_OFFB_OFF),  UbPtr<int32_t>(DEGI32_OFF),   UbPtr<int32_t>(P1_SPAN_OFF), 2, 1, 1, 1, 8, 8, 8);
        vor(UbPtr<uint16_t>(ST_BASE_OFF + StLvlRelOff(3u)), UbPtr<uint16_t>(ST_BASE_OFF + StLvlRelOff(2u)),
            UbPtr<uint16_t>(ST_BASE_OFF + StLvlRelOff(2u)) + 64u, 50u, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();

        // Lv 4
        vmul(UbPtr<float>(H0_TMP3_OFF), UbPtr<float>(W_RAND_F32_OFF), UbPtr<float>(H0_TMP0_OFF), 1, 1, 1, 1, 8, 8, 8);
        if constexpr (!IsHalfType<DT_RAND>::value) {
            vmul(UbPtr<int32_t>(H0_TMP0_OFF), UbPtr<int32_t>(W_RAND_BITS_OFF), UbPtr<int32_t>(H0_TMP2_OFF), 1, 1, 1, 1, 8, 8, 8);
        }
        vmaxs(UbPtr<int32_t>(P1_OFFB_OFF), UbPtr<int32_t>(P1_OFFB_OFF), c0, 2, 1, 1, 8, 8);
        vadd(UbPtr<int32_t>(ENOFF128_OFF), UbPtr<int32_t>(ENOFF128_OFF), UbPtr<int32_t>(P1_S0_T0_OFF), 2, 1, 1, 1, 8, 8, 8);
        vadd(UbPtr<int32_t>(STOFF32_OFF),  UbPtr<int32_t>(P1_S0_T1_OFF), UbPtr<int32_t>(STOFF32_OFF), 2, 1, 1, 1, 8, 8, 8);
        vgather(UbPtr<uint32_t>(P1_OFFL_OFF), UbPtr<uint32_t>(P1_KI32_OFF), P1_OFFA_OFF, 8, 1);
        vor(UbPtr<uint16_t>(ST_BASE_OFF + StLvlRelOff(4u)), UbPtr<uint16_t>(ST_BASE_OFF + StLvlRelOff(3u)),
            UbPtr<uint16_t>(ST_BASE_OFF + StLvlRelOff(3u)) + 128u, 49u, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();

        // Lv 5: STOFF_ACT & ENOFF_ACT gathered HERE -> deletes 31 ns from B023!
        if constexpr (IsHalfType<DT_RAND>::value) {
            vconv_f322s32f(UbPtr<int32_t>(H0_TMP3_OFF), UbPtr<float>(H0_TMP3_OFF), 1, 1, 1, 8, 8);
        } else {
            vshr(UbPtr<uint32_t>(H0_TMP0_OFF), UbPtr<uint32_t>(H0_TMP0_OFF), 31u, 1, 1, 1, 8, 8, false);
        }
        vadd(UbPtr<int32_t>(P1_OFFB_OFF), UbPtr<int32_t>(P1_OFFB_OFF), UbPtr<int32_t>(STI32_OFF), 2, 1, 1, 1, 8, 8, 8);
        vgather(UbPtr<uint32_t>(STOFF_ACT_OFF), UbPtr<uint32_t>(P1_KI32_OFF), STOFF32_OFF,  8, 1);
        vgather(UbPtr<uint32_t>(ENOFF_ACT_OFF), UbPtr<uint32_t>(P1_KI32_OFF), ENOFF128_OFF, 8, 1);
        vor(UbPtr<uint16_t>(ST_BASE_OFF + StLvlRelOff(5u)), UbPtr<uint16_t>(ST_BASE_OFF + StLvlRelOff(4u)),
            UbPtr<uint16_t>(ST_BASE_OFF + StLvlRelOff(4u)) + 256u, 47u, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();

        // Lv 6
        if constexpr (IsHalfType<DT_RAND>::value) {
            vadd(UbPtr<int32_t>(H0_E04_OFF), UbPtr<int32_t>(H0_TMP1_OFF), UbPtr<int32_t>(H0_TMP3_OFF), 1, 1, 1, 1, 8, 8, 8);
        } else {
            vsub(UbPtr<int32_t>(H0_TMP3_OFF), UbPtr<int32_t>(H0_TMP3_OFF), UbPtr<int32_t>(H0_TMP0_OFF), 1, 1, 1, 1, 8, 8, 8);
        }
        vshl(UbPtr<uint32_t>(P1_OFFB_OFF), UbPtr<uint32_t>(P1_OFFB_OFF), 5u, 2, 1, 1, 8, 8);
        vor(UbPtr<uint16_t>(ST_BASE_OFF + StLvlRelOff(6u)), UbPtr<uint16_t>(ST_BASE_OFF + StLvlRelOff(5u)),
            UbPtr<uint16_t>(ST_BASE_OFF + StLvlRelOff(5u)) + 512u, 43u, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();

        // Lv 7
        if constexpr (IsHalfType<DT_RAND>::value) {
            vshl(UbPtr<uint32_t>(H0_E04_OFF), UbPtr<uint32_t>(H0_E04_OFF), 2u, 1, 1, 1, 8, 8);
        } else {
            vconv_f322s32f(UbPtr<int32_t>(H0_TMP3_OFF), UbPtr<float>(H0_TMP3_OFF), 1, 1, 1, 8, 8);
        }
        vadd(UbPtr<int32_t>(P1_OFFB_OFF), UbPtr<int32_t>(P1_OFFB_OFF), UbPtr<int32_t>(P1_LVLOFF_OFF), 2, 1, 1, 1, 8, 8, 8);
        vor(UbPtr<uint16_t>(ST_BASE_OFF + StLvlRelOff(7u)), UbPtr<uint16_t>(ST_BASE_OFF + StLvlRelOff(6u)),
            UbPtr<uint16_t>(ST_BASE_OFF + StLvlRelOff(6u)) + 1024u, 35u, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();

        // Lv 8: P1_OFFR gathered HERE -> ZERO B20!
        if constexpr (!IsHalfType<DT_RAND>::value) {
            vadd(UbPtr<int32_t>(H0_E04_OFF), UbPtr<int32_t>(H0_TMP1_OFF), UbPtr<int32_t>(H0_TMP3_OFF), 1, 1, 1, 1, 8, 8, 8);
        }
        vgather(UbPtr<uint32_t>(P1_OFFR_OFF), UbPtr<uint32_t>(P1_KI32_OFF), P1_OFFB_OFF, 8, 1);
        vor(UbPtr<uint16_t>(ST_BASE_OFF + StLvlRelOff(8u)), UbPtr<uint16_t>(ST_BASE_OFF + StLvlRelOff(7u)),
            UbPtr<uint16_t>(ST_BASE_OFF + StLvlRelOff(7u)) + 2048u, 19u, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();

        // Hidden V_S(0) wait (overlapped 100% behind ST[1..8]!)
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        const __ubuf__ uint64_t *mc64 = UbScalarPtr<uint64_t>(P1_S0_M0_OFF);
        uint64_t anyBad = (~UbScalarPtr<uint64_t>(P1_S0_M0_OFF + 768u)[0])
                        | (~(mc64[0] & mc64[1] & mc64[2] & mc64[3] & mc64[4] & mc64[5]))
                        | ((~mc64[6]) & 0xFFFFULL);
        const uint32_t kVal = static_cast<uint32_t>(get_rsvd_cnt());
        if (__builtin_expect(anyBad != 0ULL || kVal == 0u || kVal > 64u, 0)) {
            return RunTc4V24ColdFallbackFromUb<DT_RAND>();
        }
        UbScalarPtr<uint32_t>(ARGSAVE_OFF + 40u)[0] = kVal;
    }

    // ========================================================================
    // STAGE 1B-2: K-Tightened 2-Term Query + Clean Post-Barrier Ping-Pong CLASS Transpose!
    // ========================================================================
    const uint32_t kHot1 = UbScalarPtr<uint32_t>(ARGSAVE_OFF + 40u)[0];
    const uint8_t  kGathRep = static_cast<uint8_t>((kHot1 + 7u) >> 3);
    const uint8_t  kVselRep = static_cast<uint8_t>(kHot1);
    const uint8_t  kVnotRep = static_cast<uint8_t>((kHot1 + 15u) >> 4);
    if constexpr (!IsHalfType<DT_RAND>::value) {
        vshl(UbPtr<uint32_t>(H0_E04_OFF), UbPtr<uint32_t>(H0_E04_OFF), 2u, 1, 1, 1, 8, 8);
    }
    vgatherb(UbPtr<uint16_t>(P1_TMPL_OFF), UbPtr<uint32_t>(P1_OFFL_OFF),  ST_BASE_OFF,   8, 1, kGathRep);
    vgatherb(UbPtr<uint16_t>(P1_TMPR_OFF), UbPtr<uint32_t>(P1_OFFR_OFF),  ST_BASE_OFF,   8, 1, kGathRep);
    vgatherb(UbPtr<uint16_t>(P1_TMPD_OFF), UbPtr<uint32_t>(P1_ACT32_OFF), P1_BIT32B_OFF, 8, 1, kGathRep);
    PipeBarrier<PIPE_V>();

    // B020: Zero-dup! Merge vreducev2(DIAG) here!
    vor(UbPtr<uint16_t>(P1_TMPL_OFF), UbPtr<uint16_t>(P1_TMPL_OFF), UbPtr<uint16_t>(P1_TMPR_OFF), kGathRep, 1, 1, 1, 8, 8, 8);
    SetMaskCount();
    set_vector_mask(0ULL, static_cast<uint64_t>(kHot1) << 4);
    vreducev2(UbPtr<uint16_t>(P1_DIAG_OFF), UbPtr<uint16_t>(P1_TMPD_OFF), UbPtr<uint16_t>(P1_KEEPLO8_OFF), 1, 1, 0, 8, 1);
    SetMaskNorm();
    RawMaskFull();
    PipeBarrier<PIPE_V>();

    // B021: Merge vreducev2(MASK) + vnot(DIAG) + set_cmpmask -> DELETES B022!
    SetMaskCount();
    set_vector_mask(0ULL, static_cast<uint64_t>(kHot1) << 4);
    vreducev2(UbPtr<uint16_t>(P1_MASK_OFF), UbPtr<uint16_t>(P1_TMPL_OFF), UbPtr<uint16_t>(P1_KEEPLO8_OFF), 1, 1, 0, 8, 1);
    SetMaskNorm();
    RawMaskFull();
    set_cmpmask(UbPtr<half>(HWQ32_OFF));
    vnot(UbPtr<uint16_t>(P1_DIAG_OFF), UbPtr<uint16_t>(P1_DIAG_OFF), kVnotRep, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();

    // B023: Non-RMW vsel directly from constant HWO32_OFF (2.0h, src0RepStride=0) + VA4..7 preload!
    vsel(UbPtr<half>(P1_CLASSROW_OFF), UbPtr<half>(HWO32_OFF), UbPtr<uint8_t>(P1_MASK_OFF), kVselRep, 1, 1, 1, 9, 0, 8, 1);
    SetVa16LinearConst<P1_CLASSROW_OFF + 1u * 16u * P1_CLASSROW_STRIDE, P1_CLASSROW_STRIDE, CLASS_OFF + 1u * 3584u, 32u, true>();
    PipeBarrier<PIPE_V>();
    // B024: Hide CLASS #0 VA0..3 preload completely inside 40 ns vsel(DIAG)!
    set_cmpmask(UbPtr<half>(HWP32_OFF));
    vsel(UbPtr<half>(P1_CLASSROW_OFF), UbPtr<half>(P1_CLASSROW_OFF), UbPtr<uint8_t>(P1_DIAG_OFF), kVselRep, 1, 1, 1, 9, 9, 8, 1);
    SetVa16LinearConst<P1_CLASSROW_OFF + 0u * 16u * P1_CLASSROW_STRIDE, P1_CLASSROW_STRIDE, CLASS_OFF + 0u * 3584u, 32u, false>();
    PipeBarrier<PIPE_V>();

    // Clean Post-Barrier Ping-Pong VA0..3 / VA4..7 CLASS transpose (ZERO VA hazard!)
    scatter_vnchwconv_b16(VA0, VA2, 7, 16u, 1u); // #0
    SetVa16LinearConst<P1_CLASSROW_OFF + 2u * 16u * P1_CLASSROW_STRIDE, P1_CLASSROW_STRIDE, CLASS_OFF + 2u * 3584u, 32u, false>();
    scatter_vnchwconv_b16(VA4, VA6, 7, 16u, 1u); // #1
    scatter_vnchwconv_b16(VA0, VA2, 7, 16u, 1u); // #2
    if (kHot1 > 48u) {
        SetVa16LinearConst<P1_CLASSROW_OFF + 3u * 16u * P1_CLASSROW_STRIDE, P1_CLASSROW_STRIDE, CLASS_OFF + 3u * 3584u, 32u, true>();
        scatter_vnchwconv_b16(VA4, VA6, 7, 16u, 1u); // #3
    }
    PipeBarrier<PIPE_V>();

    // ========================================================================
    // STAGE 2: 160B BANK-FREE L5 BRENT-KUNG + HIDDEN PTOSLOT & COARSE_LUT!
    // ========================================================================
    set_vector_mask(0ULL, ~0ULL);
    vector_dup(UbPtr<uint16_t>(SCANB_OFF), static_cast<uint16_t>(0), 1, 1, 1, 8, 0);
    RawMaskFull();
    vector_dup(UbPtr<uint16_t>(SCANB_OFF + 401u * SCANB_ROW_B), static_cast<uint16_t>(0), 10u, 1, 1, 8, 0);
    vshl(UbPtr<uint32_t>(COL_IDX4_OFF),  UbPtr<uint32_t>(COLI32_OFF),  2u, 7, 1, 1, 8, 8);
    vgatherb(UbPtr<uint16_t>(SCANB_OFF + SCANB_ROW_B +  0u), UbPtr<uint32_t>(COLOFF32_OFF), CLASS_OFF + 0u * 3584u, 40u, 5u, 50u);
    vgatherb(UbPtr<uint16_t>(SCANB_OFF + SCANB_ROW_B + 32u), UbPtr<uint32_t>(COLOFF32_OFF), CLASS_OFF + 1u * 3584u, 40u, 5u, 50u);
    vgatherb(UbPtr<uint16_t>(SCANB_OFF + SCANB_ROW_B + 64u), UbPtr<uint32_t>(COLOFF32_OFF), CLASS_OFF + 2u * 3584u, 40u, 5u, 50u);
    if (kHot1 > 48u) {
        vgatherb(UbPtr<uint16_t>(SCANB_OFF + SCANB_ROW_B + 96u), UbPtr<uint32_t>(COLOFF32_OFF), CLASS_OFF + 3u * 3584u, 40u, 5u, 50u);
    }
    SetFlag<HardEvent::V_S>(EVENT_ID1);
    PipeBarrier<PIPE_V>();

    InPlaceBrentKung160BL5((kHot1 > 48u) ? ~0ULL : 0x0000FFFFFFFFFFFFULL);

    {
        const __ubuf__ uint32_t *actId = UbScalarPtr<uint32_t>(P1_ACTID_OFF);
        __ubuf__ int32_t *slots = UbScalarPtr<int32_t>(PTOSLOT_OFF);
        #pragma clang loop unroll(disable)
        for (uint32_t slot = 0u; slot < kHot1; ++slot) {
            slots[actId[slot]] = static_cast<int32_t>((slot << 8) | (slot << 2));
        }
        WaitFlag<HardEvent::V_S>(EVENT_ID1);
        __ubuf__ int32_t *lutByte = UbScalarPtr<int32_t>(COARSE_LUT_OFF);
        #pragma clang loop unroll(disable)
        for (uint32_t cc = 0u; cc < 13u; ++cc) {
            lutByte[(1u << cc) - 1u] = static_cast<int32_t>(cc << 6);
        }
        SetFlag<HardEvent::S_V>(EVENT_ID1);
    }

    WaitFlag<HardEvent::S_V>(EVENT_ID1);

    const uint32_t kHot2 = UbScalarPtr<uint32_t>(ARGSAVE_OFF + 40u)[0];
    const uint8_t cutRep = static_cast<uint8_t>((kHot2 + 7u) >> 3);
    const uint8_t kBlk   = (kHot2 > 48u) ? 4u : 3u;
    #pragma clang loop unroll(full)
    for (uint32_t t = 0u; t < 3u; ++t) {
        vgatherb(UbPtr<uint16_t>(CUT_H_OFF  + (t << 5)), UbPtr<uint32_t>(STOFF_ACT_OFF), SCANB_OFF + (t << 5), 32u, 4u, cutRep);
        vgatherb(UbPtr<uint16_t>(MASS_H_OFF + (t << 5)), UbPtr<uint32_t>(ENOFF_ACT_OFF), SCANB_OFF + (t << 5), 32u, 4u, cutRep);
    }
    if (kHot2 > 48u) {
        vgatherb(UbPtr<uint16_t>(CUT_H_OFF  + 96u), UbPtr<uint32_t>(STOFF_ACT_OFF), SCANB_OFF + 96u, 32u, 4u, cutRep);
        vgatherb(UbPtr<uint16_t>(MASS_H_OFF + 96u), UbPtr<uint32_t>(ENOFF_ACT_OFF), SCANB_OFF + 96u, 32u, 4u, cutRep);
    }
    vor(UbPtr<uint16_t>(NODE_D_OFF), UbPtr<uint16_t>(NODE_D_OFF), UbPtr<uint16_t>(PTOSLOT_OFF), 2, 1, 1, 1, 8, 8, 8);
    vgather(UbPtr<uint32_t>(SEED_SLOT_OFF), UbPtr<uint32_t>(SEED_IDX4_OFF), PTOSLOT_OFF, 8, 1);
    PipeBarrier<PIPE_V>();

    // Clean Post-Barrier Ping-Pong VA0..3 / VA4..7 COARSE + P_OFF transpose (VA0..7 preloaded in BK!)
    scatter_vnchwconv_b16(VA0, VA2, kBlk, 16u, 1u); // COARSE
    SetVa16LinearConst<SCANB_OFF + 32u, SCANB_ROW_B, P_OFF + 16u * P_STRIDE, P_STRIDE, false>();
    scatter_vnchwconv_b16(VA4, VA6, 26, 1, 80);     // P_OFF #0
    SetVa16LinearConst<SCANB_OFF + 64u, SCANB_ROW_B, P_OFF + 32u * P_STRIDE, P_STRIDE, true>();
    scatter_vnchwconv_b16(VA0, VA2, 26, 1, 80);     // P_OFF #1
    scatter_vnchwconv_b16(VA4, VA6, 26, 1, 80);     // P_OFF #2
    if (kHot2 > 48u) {
        SetVa16LinearConst<SCANB_OFF + 96u, SCANB_ROW_B, P_OFF + 48u * P_STRIDE, P_STRIDE, false>();
        scatter_vnchwconv_b16(VA0, VA2, 26, 1, 80); // P_OFF #3
    }
    vgather(UbPtr<uint32_t>(COL_D_OFF),   UbPtr<uint32_t>(COL_IDX4_OFF),  NODE_D_OFF, 8, 7);
    vgather(UbPtr<uint32_t>(H0_OUT0_OFF), UbPtr<uint32_t>(SEED_IDX4_OFF), NODE_D_OFF, 8, 1);
    vand(UbPtr<uint16_t>(W_PRV_S2_OFF),   UbPtr<uint16_t>(SEED_SLOT_OFF), UbPtr<uint16_t>(W_M_PRV_OFF), 1, 1, 1, 1, 8, 8, 8);
    vand(UbPtr<uint16_t>(W_CUR_CS8_OFF),  UbPtr<uint16_t>(SEED_SLOT_OFF), UbPtr<uint16_t>(W_M_CUR_OFF), 1, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();

    // ========================================================================
    // STAGE 3A: Half-Repeat W_COARSE+32 & W_TBRC+32 Init + Lean 3-Barrier CUT/MASS!
    // ========================================================================
    const uint8_t  kRows    = static_cast<uint8_t>(kHot2);
    const uint8_t  kHalfRep = static_cast<uint8_t>((kHot2 + 1u) >> 1);
    const bool     narrow48 = (kHot2 <= 48u);

    if (narrow48) set_vector_mask(0x0000FFFFFFFFFFFFULL, 0x0000FFFFFFFFFFFFULL);
    vsub(UbPtr<half>(MASS_H_OFF), UbPtr<half>(MASS_H_OFF), UbPtr<half>(CUT_H_OFF), kHalfRep, 1, 1, 1, 8, 8, 8);
    if (narrow48) set_vector_mask(0ULL, 0x0000FFFFFFFFFFFFULL);
    vconv_f162f32(UbPtr<float>(CUT_F32_OFF), UbPtr<half>(CUT_H_OFF), kRows, 1, 1, 8, 4);
    if (narrow48) RawMaskFull();
    vector_dup(UbPtr<float>(CUT_F32_OFF  + 64u * 256u), fZero, 1, 1, 1, 8, 0);
    vector_dup(UbPtr<uint16_t>(W_COARSE_OFF + 32u), static_cast<uint16_t>(0x6C00u), 8u, 2, 1, 16, 0);
    vector_dup(UbPtr<uint16_t>(W_TBRC_OFF   + 32u), static_cast<uint16_t>(0),       8u, 2, 1, 16, 0);
    vadds(UbPtr<int32_t>(W_OUTSTEP_OFF), UbPtr<int32_t>(H0_OUT0_OFF), c0, 1, 1, 1, 8, 8);
    vand(UbPtr<uint16_t>(COL_CS8_OFF), UbPtr<uint16_t>(COL_D_OFF), UbPtr<uint16_t>(W_M_CUR_OFF), 7, 1, 1, 1, 8, 8, 0);
    vgather(UbPtr<uint32_t>(H0_COLD_OFF), UbPtr<uint32_t>(H0_E04_OFF), COL_D_OFF, 8, 1);
    vshl(UbPtr<uint32_t>(W_NXT_C32_OFF), UbPtr<uint32_t>(W_PRV_S2_OFF), 3u, 1, 1, 1, 8, 8);
    vmul(UbPtr<int32_t>(W_PRV_PB0_OFF),  UbPtr<int32_t>(W_PRV_S2_OFF), UbPtr<int32_t>(W_C216_OFF), 1, 1, 1, 1, 8, 8, 8);
    set_cmpmask(UbPtr<uint8_t>(H0_ALIVE_OFF));
    PipeBarrier<PIPE_V>();

    if (narrow48) set_vector_mask(0ULL, 0x0000FFFFFFFFFFFFULL);
    vconv_f162f32(UbPtr<float>(MASS_F32_OFF), UbPtr<half>(MASS_H_OFF), kRows, 1, 1, 8, 4);
    if (narrow48) RawMaskFull();
    vand(UbPtr<uint16_t>(H0_COLCS8_OFF), UbPtr<uint16_t>(H0_COLD_OFF), UbPtr<uint16_t>(W_M_CUR_OFF), 1, 1, 1, 1, 8, 8, 8);
    vsel(UbPtr<float>(W_OUTSTEP_OFF + W_OUTSTEP_STRIDE), UbPtr<float>(H0_COLD_OFF), UbPtr<float>(H0_OUT0_OFF), 1, 1, 1, 1, 8, 8, 8);
    vadds(UbPtr<int32_t>(W_PRV_PB1_OFF), UbPtr<int32_t>(W_PRV_PB0_OFF), static_cast<int32_t>(32), 1, 1, 1, 8, 8);
    vgatherb(UbPtr<uint16_t>(W_COARSE_OFF), UbPtr<uint32_t>(W_NXT_C32_OFF), COARSE_OFF, 16, 2, 8u);
    PipeBarrier<PIPE_V>();

    vsel(UbPtr<float>(W_CUR_CS8_OFF), UbPtr<float>(H0_COLCS8_OFF), UbPtr<float>(W_CUR_CS8_OFF), 1, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();

    // ========================================================================
    // STAGE 3B: Rolled 7 Biased Hops (1-VGATHER COARSE_LUT + Optimal Bar 11 VBRCB, 0 X30!)
    // ========================================================================
    #pragma clang loop unroll(disable)
    for (uint32_t s = 1u; s < 8u; ++s) {
        const uint32_t curOff   = W_OUTSTEP_OFF + s * W_OUTSTEP_STRIDE;
        const uint32_t nxtOff   = curOff + W_OUTSTEP_STRIDE;
        const uint32_t rHiOff   = W_RAND_F32_OFF + (s << 8);
        const uint32_t rLoOff   = W_RAND_BITS_OFF + (s << 8);
        const bool     oddHop   = ((s & 1u) != 0u);
        const uint32_t prvS2O   = oddHop ? W_PRV_S2_OFF  : W_NXT_S2_OFF;
        const uint32_t prvPb0O  = oddHop ? W_PRV_PB0_OFF : W_NXT_PB0_OFF;
        const uint32_t prvPb1O  = oddHop ? W_PRV_PB1_OFF : W_NXT_PB1_OFF;
        const uint32_t nxtS2O   = oddHop ? W_NXT_S2_OFF  : W_PRV_S2_OFF;
        const uint32_t nxtPb0O  = oddHop ? W_NXT_PB0_OFF : W_PRV_PB0_OFF;
        const uint32_t nxtPb1O  = oddHop ? W_NXT_PB1_OFF : W_PRV_PB1_OFF;

        vor(UbPtr<uint16_t>(W_SCR0_OFF), UbPtr<uint16_t>(W_CUR_CS8_OFF), UbPtr<uint16_t>(prvS2O), 1, 1, 1, 1, 8, 8, 8);
        if (s < 7u) {
            vand(UbPtr<uint16_t>(nxtS2O), UbPtr<uint16_t>(curOff), UbPtr<uint16_t>(W_M_PRV_OFF), 1, 1, 1, 1, 8, 8, 8);
        }
        PipeBarrier<PIPE_V>();

        vgather(UbPtr<uint32_t>(W_SCR1_OFF), UbPtr<uint32_t>(W_SCR0_OFF), CUT_F32_OFF,  8, 1);
        vgather(UbPtr<uint32_t>(W_SCR2_OFF), UbPtr<uint32_t>(W_SCR0_OFF), MASS_F32_OFF, 8, 1);
        PipeBarrier<PIPE_V>();

        if constexpr (IsHalfType<DT_RAND>::value) {
            vmul(UbPtr<float>(W_SCR3_OFF), UbPtr<float>(rHiOff), UbPtr<float>(W_SCR2_OFF), 1, 1, 1, 1, 8, 8, 8);
            vcmpvs_gt(UbPtr<uint8_t>(W_SCR3_OFF + 256u), UbPtr<float>(W_SCR2_OFF), fZero, 1, 1, 1, 8, 8);
            if (s < 7u) {
                vshl(UbPtr<uint32_t>(W_NXT_C32_OFF), UbPtr<uint32_t>(nxtS2O), 3u, 1, 1, 1, 8, 8);
                vmul(UbPtr<int32_t>(nxtPb0O), UbPtr<int32_t>(nxtS2O), UbPtr<int32_t>(W_C216_OFF), 1, 1, 1, 1, 8, 8, 8);
            }
            PipeBarrier<PIPE_V>();
            set_cmpmask(UbPtr<uint8_t>(W_SCR3_OFF + 256u));
            vconv_f322f32f(UbPtr<float>(W_SCR3_OFF), UbPtr<float>(W_SCR3_OFF), 1, 1, 1, 8, 8);
            if (s < 7u) {
                vadds(UbPtr<int32_t>(nxtPb1O), UbPtr<int32_t>(nxtPb0O), static_cast<int32_t>(32), 1, 1, 1, 8, 8);
            }
            PipeBarrier<PIPE_V>();
            vaddreluconv_f322f16(UbPtr<half>(W_SCR3_OFF + 512u), UbPtr<float>(W_SCR1_OFF), UbPtr<float>(W_SCR3_OFF),
                                 1, 1, 1, 1, 4, 8, 8, false);
            PipeBarrier<PIPE_V>();
        } else {
            vconv_f322s32z(UbPtr<int32_t>(W_SCR2_OFF + 256u), UbPtr<float>(W_SCR2_OFF), 1, 1, 1, 8, 8);
            vmul(UbPtr<float>(W_SCR3_OFF), UbPtr<float>(rHiOff), UbPtr<float>(W_SCR2_OFF), 1, 1, 1, 1, 8, 8, 8);
            vcmpvs_gt(UbPtr<uint8_t>(W_SCR3_OFF + 256u), UbPtr<float>(W_SCR2_OFF), fZero, 1, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            set_cmpmask(UbPtr<uint8_t>(W_SCR3_OFF + 256u));
            vmul(UbPtr<int32_t>(W_SCR0_OFF), UbPtr<int32_t>(rLoOff), UbPtr<int32_t>(W_SCR2_OFF + 256u), 1, 1, 1, 1, 8, 8, 8);
            if (s < 7u) {
                vshl(UbPtr<uint32_t>(W_NXT_C32_OFF), UbPtr<uint32_t>(nxtS2O), 3u, 1, 1, 1, 8, 8);
                vmul(UbPtr<int32_t>(nxtPb0O), UbPtr<int32_t>(nxtS2O), UbPtr<int32_t>(W_C216_OFF), 1, 1, 1, 1, 8, 8, 8);
            }
            PipeBarrier<PIPE_V>();
            vshr(UbPtr<uint32_t>(W_SCR0_OFF), UbPtr<uint32_t>(W_SCR0_OFF), 31u, 1, 1, 1, 8, 8, false);
            if (s < 7u) {
                vadds(UbPtr<int32_t>(nxtPb1O), UbPtr<int32_t>(nxtPb0O), static_cast<int32_t>(32), 1, 1, 1, 8, 8);
            }
            PipeBarrier<PIPE_V>();
            vsub(UbPtr<int32_t>(W_SCR3_OFF), UbPtr<int32_t>(W_SCR3_OFF), UbPtr<int32_t>(W_SCR0_OFF), 1, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vconv_f322f32f(UbPtr<float>(W_SCR3_OFF), UbPtr<float>(W_SCR3_OFF), 1, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vaddreluconv_f322f16(UbPtr<half>(W_SCR3_OFF + 512u), UbPtr<float>(W_SCR1_OFF), UbPtr<float>(W_SCR3_OFF),
                                 1, 1, 1, 1, 4, 8, 8, false);
            PipeBarrier<PIPE_V>();
        }

        vbrcb(UbPtr<uint16_t>(W_TBRC_OFF), UbPtr<uint16_t>(W_SCR3_OFF + 512u), 2, 16, 8u);
        PipeBarrier<PIPE_V>();
        vcmpv_le(UbPtr<uint8_t>(W_SCR1_OFF), UbPtr<half>(W_COARSE_OFF), UbPtr<half>(W_TBRC_OFF),
                 16u, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vgather(UbPtr<uint32_t>(W_SCR0_OFF), UbPtr<uint32_t>(W_SCR1_OFF), COARSE_LUT_OFF, 8, 1);
        PipeBarrier<PIPE_V>();

        // Optimal Bar 11 VBRCB + zero-conflict vshl(W_SCR4, W_SCR0, 1u)!
        vadd(UbPtr<int32_t>(W_SCR2_OFF),        UbPtr<int32_t>(prvPb0O),    UbPtr<int32_t>(W_SCR0_OFF), 1, 1, 1, 1, 8, 8, 8);
        vadd(UbPtr<int32_t>(W_SCR2_OFF + 256u), UbPtr<int32_t>(prvPb1O),    UbPtr<int32_t>(W_SCR0_OFF), 1, 1, 1, 1, 8, 8, 8);
        vshl(UbPtr<uint32_t>(W_SCR4_OFF),       UbPtr<uint32_t>(W_SCR0_OFF), 1u, 1, 1, 1, 8, 8);
        vbrcb(UbPtr<uint16_t>(W_TBRC_OFF + 32u), UbPtr<uint16_t>(W_SCR3_OFF + 512u), 2, 16, 8u);
        PipeBarrier<PIPE_V>();

        vgatherb(UbPtr<uint16_t>(W_FINE_OFF),       UbPtr<uint32_t>(W_SCR2_OFF),        P_OFF, 16, 2, 8u);
        vgatherb(UbPtr<uint16_t>(W_FINE_OFF + 32u), UbPtr<uint32_t>(W_SCR2_OFF + 256u), P_OFF, 16, 2, 8u);
        PipeBarrier<PIPE_V>();
        vcmpv_le(UbPtr<uint8_t>(W_FMASK_OFF), UbPtr<half>(W_FINE_OFF), UbPtr<half>(W_TBRC_OFF), 16u, 1, 1, 1, 8, 8, 8);
        if (s < 7u) {
            vgatherb(UbPtr<uint16_t>(W_COARSE_OFF), UbPtr<uint32_t>(W_NXT_C32_OFF), COARSE_OFF, 16, 2, 8u);
        }
        PipeBarrier<PIPE_V>();

        vconv_s322f32(UbPtr<float>(W_SCR2_OFF), UbPtr<int32_t>(W_FMASK_OFF), 1, 1, 1, 8, 8);
        vadds(UbPtr<int32_t>(W_SCR4_OFF), UbPtr<int32_t>(W_SCR4_OFF), static_cast<int32_t>(-512), 1, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vadds(UbPtr<float>(W_SCR2_OFF), UbPtr<float>(W_SCR2_OFF), fOne, 1, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vshr(UbPtr<uint32_t>(W_SCR2_OFF), UbPtr<uint32_t>(W_SCR2_OFF), 21u, 1, 1, 1, 8, 8, false);
        PipeBarrier<PIPE_V>();

        vadd(UbPtr<int32_t>(W_SCR0_OFF), UbPtr<int32_t>(W_SCR4_OFF), UbPtr<int32_t>(W_SCR2_OFF), 1, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vgather(UbPtr<uint32_t>(W_SCR1_OFF), UbPtr<uint32_t>(W_SCR0_OFF), COL_D_OFF, 8, 1);
        if (s < 7u) {
            vgather(UbPtr<uint32_t>(W_SCR2_OFF), UbPtr<uint32_t>(W_SCR0_OFF), COL_CS8_OFF, 8, 1);
        }
        PipeBarrier<PIPE_V>();
        vsel(UbPtr<float>(nxtOff), UbPtr<float>(W_SCR1_OFF), UbPtr<float>(curOff), 1, 1, 1, 1, 8, 8, 8);
        if (s < 7u) {
            vsel(UbPtr<float>(W_CUR_CS8_OFF), UbPtr<float>(W_SCR2_OFF), UbPtr<float>(W_CUR_CS8_OFF), 1, 1, 1, 1, 8, 8, 8);
        }
        PipeBarrier<PIPE_V>();
    }

    // ========================================================================
    // STAGE 4: Strip D(u)>>16 + Zero W_OUTSTEP[9..15] + Leaf Epilogue!
    // ========================================================================
    vector_dup(UbPtr<int32_t>(W_OUTSTEP_OFF + 9u * W_OUTSTEP_STRIDE), c0, 7u, 1, 1, 9, 0);
    vshr(UbPtr<uint32_t>(W_OUTSTEP_OFF), UbPtr<uint32_t>(W_OUTSTEP_OFF), 16u, 9u, 1, 1, 9, 9, false);
    SetVa16LinearConst<W_OUTSTEP_OFF, W_OUTSTEP_STRIDE, W_SCR0_OFF, 32u, false>();
    PipeBarrier<PIPE_V>();

    scatter_vnchwconv_b32(VA0, VA2, 8u, 16, 1);
    PipeBarrier<PIPE_V>();

    SetMaskCount();
    set_vector_mask(0ULL, 1024ULL);
    vreducev2(UbPtr<uint32_t>(W_SCR1_S4_OFF), UbPtr<uint32_t>(W_SCR0_OFF), UbPtr<uint32_t>(OUT_MASK_OFF), 1, 1, 0, 8, 1);
    SetMaskNorm();
    PipeBarrier<PIPE_V>();

    EmitTc4V24Epilogue();
}

} // namespace tc4v66a
