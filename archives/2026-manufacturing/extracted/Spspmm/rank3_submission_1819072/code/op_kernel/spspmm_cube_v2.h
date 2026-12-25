// Cube v11: c_pat-First AIC-AIV Overlapped Engine!
//   - FP32 (C5/C6): 40-Core Balanced ND (20A+20B / 10A+30B) + Full-K Nd2NzB32 + 1-Call L0B
//   - FP16 (U3/U4): Pre-NZ Flat DataCopy (1.88 us aic_mte2, avoids Nd2NzB16 3x cliff!)
//   - BOTH: AIC computes c_pat FIRST + loads a_val/b_val into L1 -> fires Flag 7U/8U ->
//           20 Even AIVs run Stage 3A (c_pat gather + Flag 10U + ALL 2.0MB out_row + 24KB out_col pre-cast)
//           100% OVERLAPPED behind AIC Mmad(c_val) + Fixpipe(c_val)!
//           After Flag 6U/3U, Stage 3B ONLY loads c_val + writes out_val + remaining out_col (~3.8 us!)
#pragma once

#include "kernel_operator.h"

namespace spspmm_v2 {

constexpr uint32_t V2_UB_BYTES       = 184U * 1024U;
constexpr uint32_t V2_OWNER_BASE_F16 = 0x0400U;      // positive normal half range [0x0400 .. 0x7BFF]
constexpr uint32_t V2_OWNER_BASE_F32 = 0x3F800000U;  // positive normal float range 1.0f + e * 2^-23
constexpr uint32_t V2_NZ_SHIFT       = 14U;          // 16384 >= max(bkt_rows * k_al16) for FP16 Pre-NZ

__aicore__ inline uint32_t V2AlignUp(uint32_t x, uint32_t a) { return ((x + a - 1U) / a) * a; }
__aicore__ inline uint32_t V2AlignUp32(uint32_t x) { return (x + 31U) & ~31U; }
__aicore__ inline uint64_t V2AlignUp64(uint64_t x, uint64_t a) { return ((x + a - 1ULL) / a) * a; }
__aicore__ inline uint32_t V2MinU32(uint32_t a, uint32_t b) { return a < b ? a : b; }
__aicore__ inline uint32_t V2MaxU32(uint32_t a, uint32_t b) { return a > b ? a : b; }

__aicore__ inline void V2SetMask32()  { set_mask_norm(); set_vector_mask(0ULL, 0xFFFFFFFFULL); }
__aicore__ inline void V2SetMask64()  { set_mask_norm(); set_vector_mask(0ULL, ~0ULL); }
__aicore__ inline void V2SetMask128() { set_mask_norm(); set_vector_mask(~0ULL, ~0ULL); }

template <AscendC::HardEvent EV>
__aicore__ inline void V2Sync() {
    AscendC::SetFlag<EV>(EVENT_ID0);
    AscendC::WaitFlag<EV>(EVENT_ID0);
}

template <typename T>
__aicore__ inline void V2DmaIn(__ubuf__ T* dst, __gm__ const T* src, uint32_t bytes) {
    if (bytes == 0U) return;
    copy_gm_to_ubuf(dst, const_cast<__gm__ T*>(src), 0, 1, static_cast<uint16_t>(bytes >> 5U), 0, 0);
}

template <typename T>
__aicore__ inline void V2DmaOut(__gm__ T* dst, __ubuf__ const T* src, uint32_t bytes) {
    if (bytes == 0U) return;
    copy_ubuf_to_gm(dst, const_cast<__ubuf__ T*>(src), 0, 1, static_cast<uint16_t>(bytes >> 5U), 0, 0);
}

template <typename T>
__aicore__ inline void V2LoadGm(__ubuf__ T* dst_ptr, __gm__ const T* src_ptr, uint32_t count) {
    if (count == 0U) return;
    const uint64_t addr = reinterpret_cast<uint64_t>(src_ptr);
    const uint32_t bytes = count * static_cast<uint32_t>(sizeof(T));
    if ((addr & 31ULL) == 0ULL && (bytes & 31U) == 0U) {
        copy_gm_to_ubuf(dst_ptr, const_cast<__gm__ T*>(src_ptr), 0, 1, static_cast<uint16_t>(bytes >> 5U), 0, 0);
    } else if constexpr (sizeof(T) == 2U) {
        copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ uint16_t*>(dst_ptr),
            const_cast<__gm__ uint16_t*>(reinterpret_cast<__gm__ const uint16_t*>(src_ptr)),
            0, 1, bytes, 0, 0, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t*>(dst_ptr),
            const_cast<__gm__ uint32_t*>(reinterpret_cast<__gm__ const uint32_t*>(src_ptr)),
            0, 1, bytes, 0, 0, 0, 0);
    }
}

template <typename T>
__aicore__ inline void V2StoreGm(__gm__ T* dst_ptr, __ubuf__ const T* src_ptr, uint32_t count) {
    if (count == 0U) return;
    const uint64_t addr = reinterpret_cast<uint64_t>(dst_ptr);
    const uint32_t bytes = count * static_cast<uint32_t>(sizeof(T));
    if ((addr & 31ULL) == 0ULL && (bytes & 31U) == 0U) {
        copy_ubuf_to_gm(dst_ptr, const_cast<__ubuf__ T*>(src_ptr), 0, 1, static_cast<uint16_t>(bytes >> 5U), 0, 0);
    } else if constexpr (sizeof(T) == 2U) {
        copy_ubuf_to_gm_align_b16(reinterpret_cast<__gm__ uint16_t*>(dst_ptr),
            const_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ const uint16_t*>(src_ptr)),
            0, 1, bytes, 0, 0, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t*>(dst_ptr),
            const_cast<__ubuf__ uint32_t*>(reinterpret_cast<__ubuf__ const uint32_t*>(src_ptr)),
            0, 1, bytes, 0, 0, 0, 0);
    }
}

__aicore__ inline void V2DupI32(__ubuf__ int32_t* p, int32_t val, uint32_t count_i32) {
    if (count_i32 == 0U) return;
    V2SetMask64();
    for (uint32_t off = 0U; off < count_i32; off += 16320U) {
        const uint32_t c = V2MinU32(16320U, count_i32 - off);
        vector_dup(p + off, val, static_cast<uint8_t>((c + 63U) >> 6U), 1, 1, 8, 0);
    }
}

__aicore__ inline void V2AddsI32(__ubuf__ int32_t* dst, __ubuf__ int32_t* src, int32_t val, uint32_t count) {
    if (count == 0U) return;
    if (count < 64U) {
        set_mask_norm();
        set_vector_mask(0ULL, (1ULL << count) - 1ULL);
        vadds(dst, src, val, 1U, 1, 1, 8, 8);
    } else {
        V2SetMask64();
        vadds(dst, src, val, static_cast<uint8_t>((count + 63U) >> 6U), 1, 1, 8, 8);
    }
}

__aicore__ inline void V2AddsI16(__ubuf__ int16_t* dst, __ubuf__ int16_t* src, int16_t val, uint32_t count) {
    if (count == 0U) return;
    if (count < 64U) {
        set_mask_norm();
        set_vector_mask(0ULL, (1ULL << count) - 1ULL);
        vadds(dst, src, val, 1U, 1, 1, 8, 8);
    } else if (count == 64U) {
        V2SetMask64();
        vadds(dst, src, val, 1U, 1, 1, 8, 8);
    } else {
        V2SetMask128();
        vadds(dst, src, val, static_cast<uint8_t>((count + 127U) >> 7U), 1, 1, 8, 8);
    }
}

__aicore__ inline void V2AndMask(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* s0, __ubuf__ uint16_t* s1, uint32_t u16_cnt) {
    V2SetMask128();
    vand(dst, s0, s1, static_cast<uint8_t>((u16_cnt + 127U) >> 7U), 1, 1, 1, 8, 8, 8);
}

__aicore__ inline void V2AndConstU32(__ubuf__ uint32_t* dst, __ubuf__ uint32_t* src, __ubuf__ uint32_t* c64, uint32_t count_al64) {
    V2SetMask128();
    vand(reinterpret_cast<__ubuf__ uint16_t*>(dst), reinterpret_cast<__ubuf__ uint16_t*>(src),
        reinterpret_cast<__ubuf__ uint16_t*>(c64), static_cast<uint8_t>(count_al64 >> 6U), 1, 1, 1, 8, 8, 0);
}

__aicore__ inline void V2ReduceU32NoCnt(__ubuf__ uint32_t* dst, __ubuf__ uint32_t* src, __ubuf__ uint32_t* mask_u32, uint32_t count) {
    if (count == 0U) return;
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(count));
    vreducev2(dst, src, mask_u32, 1U, 1U, 0U, 8U, 0U);
    set_mask_norm();
}

__aicore__ inline void V2ReduceU32PairNoCnt(
    __ubuf__ uint32_t* dst0, __ubuf__ uint32_t* src0,
    __ubuf__ uint32_t* dst1, __ubuf__ uint32_t* src1,
    __ubuf__ uint32_t* mask_u32, uint32_t count)
{
    if (count == 0U) return;
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(count));
    vreducev2(dst0, src0, mask_u32, 1U, 1U, 0U, 8U, 0U);
    vreducev2(dst1, src1, mask_u32, 1U, 1U, 0U, 8U, 0U);
    set_mask_norm();
}

__aicore__ inline void V2ReduceU16NoCnt(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src, __ubuf__ uint16_t* mask_u16, uint32_t count) {
    if (count == 0U) return;
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(count));
    vreducev2(dst, src, mask_u16, 1U, 1U, 0U, 8U, 0U);
    set_mask_norm();
}

__aicore__ inline void V2UnpackPatU16(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src_pairs, uint8_t pat, uint32_t out_cnt) {
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(out_cnt * 2U));
    vreducev2(dst, src_pairs, src_pairs, 1U, 1U, pat, 8U, 0U);
    set_mask_norm();
}

__aicore__ inline void V2UnpackPatU32(__ubuf__ uint32_t* dst, __ubuf__ uint32_t* src_pairs, uint8_t pat, uint32_t out_cnt) {
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(out_cnt * 2U));
    vreducev2(dst, src_pairs, src_pairs, 1U, 1U, pat, 8U, 0U);
    set_mask_norm();
}

__aicore__ inline void V2SelF32(
    __ubuf__ float* dst, __ubuf__ float* src0, __ubuf__ float* src1,
    __ubuf__ uint8_t* sel_mask, __ubuf__ uint32_t* sel_tmp, uint8_t rep64)
{
    const uint32_t sel_addr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(sel_mask));
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFULL);
    vector_dup(sel_tmp, sel_addr, 1U, 1, 1, 8, 0);
    AscendC::PipeBarrier<PIPE_V>();
    set_cmpmask(sel_tmp);
    AscendC::PipeBarrier<PIPE_V>();
    V2SetMask64();
    vsel(dst, src0, src1, rep64, 1, 1, 1, 8, 8, 0, 2);
}

__aicore__ inline void V2BuildRCGrid(__ubuf__ int32_t* rc_p, uint32_t row_begin, uint32_t num_rows, uint32_t n_pad) {
    if (num_rows == 0U) return;
    V2Sync<AscendC::HardEvent::V_S>();
    auto* seed64 = reinterpret_cast<__ubuf__ uint64_t*>(rc_p);
    const uint32_t base = row_begin << 16U;
    for (uint32_t i = 0U; i < 4U; ++i) {
        const uint32_t lo = base + 2U * i;
        seed64[i] = (static_cast<uint64_t>(lo + 1U) << 32U) | static_cast<uint64_t>(lo);
    }
    V2Sync<AscendC::HardEvent::S_V>();
    for (uint32_t len = 8U; len < n_pad; len <<= 1U) {
        const uint32_t step = V2MinU32(len, n_pad - len);
        V2AddsI32(rc_p + len, rc_p, static_cast<int32_t>(len), step);
        AscendC::PipeBarrier<PIPE_V>();
    }
    for (uint32_t built = 1U; built < num_rows; built <<= 1U) {
        const uint32_t add_rows = V2MinU32(built, num_rows - built);
        V2AddsI32(rc_p + built * n_pad, rc_p, static_cast<int32_t>(built << 16U), add_rows * n_pad);
        if (built + add_rows < num_rows) AscendC::PipeBarrier<PIPE_V>();
    }
}

template <typename DT_VAL, bool ONLY_ROW>
__aicore__ inline void V2FillRangeSplit(
    __gm__ int64_t* out_row_gm, __gm__ int64_t* out_col_gm, __gm__ DT_VAL* out_val_gm,
    uint64_t begin, uint64_t end, uint64_t block, uint64_t blocks,
    __ubuf__ uint8_t* ub_base_p, uint64_t chunk_cap)
{
    if (begin >= end || block >= blocks) return;
    const uint64_t first_al = V2AlignUp64(begin, 16ULL);
    uint64_t lo = begin, hi = end;
    if (first_al >= end) {
        if (block != 0ULL) return;
    } else {
        const uint64_t num_blk16 = (end - first_al + 15ULL) / 16ULL;
        const uint64_t b0 = (num_blk16 * block) / blocks;
        const uint64_t b1 = (num_blk16 * (block + 1ULL)) / blocks;
        lo = (block == 0ULL) ? begin : (first_al + b0 * 16ULL);
        hi = first_al + b1 * 16ULL;
        if (lo > end) lo = end;
        if (hi > end) hi = end;
        if (lo >= hi) return;
    }
    auto* neg1_p = reinterpret_cast<__ubuf__ int64_t*>(ub_base_p);
    auto* zero_p = reinterpret_cast<__ubuf__ DT_VAL*>(ub_base_p + chunk_cap * 8ULL);
    for (uint64_t pos = lo; pos < hi; pos += chunk_cap) {
        const uint64_t rem = hi - pos;
        const uint32_t cnt = static_cast<uint32_t>(rem < chunk_cap ? rem : chunk_cap);
        if constexpr (ONLY_ROW) {
            V2StoreGm(out_row_gm + pos, neg1_p, cnt);
        } else {
            V2StoreGm(out_col_gm + pos, neg1_p, cnt);
            V2StoreGm(out_val_gm + pos, zero_p, cnt);
        }
    }
}

// =============================================================================
// Stage 1A: 20-Port Cold-HBM Coalesced Prepack
//   - FP32: Ultra-lean 3-op ND key (d0 * k_al16 + d1)
//   - FP16: Pre-NZ key (bkt << 14 | nz_in_bkt) -> avoids Nd2NzB16 3x cliff!
// =============================================================================
template <typename DT_VAL>
__aicore__ inline void V2Stage1APrepackSide(
    const AscendC::LocalTensor<uint8_t>& ub,
    __gm__ const int64_t* d0_gm, __gm__ const int64_t* d1_gm, __gm__ const DT_VAL* val_gm,
    __gm__ float* key_f_gm, __gm__ DT_VAL* val_l2_gm,
    uint64_t total_edges, uint32_t D0, uint32_t D1, uint32_t k_al16,
    uint32_t bkt_shift, uint32_t p_id, uint32_t p_num)
{
    constexpr bool IS_FP32 = (sizeof(DT_VAL) == sizeof(float));
    const uint64_t blk16 = (total_edges + 15ULL) >> 4U;
    const uint64_t e0 = ((blk16 * p_id) / p_num) << 4U;
    const uint64_t e1_raw = ((blk16 * (p_id + 1U)) / p_num) << 4U;
    const uint64_t e1 = (e1_raw < total_edges) ? e1_raw : total_edges;
    if (e0 >= e1) return;

    const uint32_t cnt = static_cast<uint32_t>(e1 - e0);
    const uint32_t cnt_al64 = V2AlignUp(cnt, 64U);
    const uint8_t rep32 = static_cast<uint8_t>(cnt_al64 >> 5U);
    const uint8_t rep64 = static_cast<uint8_t>(cnt_al64 >> 6U);

    constexpr uint32_t RAW_D0_OFF = 0U;      // 16 KB
    constexpr uint32_t RAW_D1_OFF = 16384U;  // 16 KB
    constexpr uint32_t RAW_V_OFF  = 32768U;  //  8 KB
    constexpr uint32_t I_D0_OFF   = 40960U;  //  8 KB
    constexpr uint32_t I_D1_OFF   = 49152U;  //  8 KB
    constexpr uint32_t F_D0_OFF   = 57344U;  //  8 KB
    constexpr uint32_t F_D1_OFF   = 65536U;  //  8 KB
    constexpr uint32_t KEY_F_OFF  = 73728U;  //  8 KB
    constexpr uint32_t TMP0_OFF   = 81920U;  //  8 KB (FP16 only)
    constexpr uint32_t TMP1_OFF   = 90112U;  //  8 KB (FP16 only)
    constexpr uint32_t TMP2_OFF   = 98304U;  //  8 KB (FP16 only)
    constexpr uint32_t CMP0_OFF   = 106496U;
    constexpr uint32_t CMP1_OFF   = CMP0_OFF + 512U;
    constexpr uint32_t CMP2_OFF   = CMP1_OFF + 512U;
    constexpr uint32_t CMP3_OFF   = CMP2_OFF + 512U;
    constexpr uint32_t C_M1_OFF   = CMP3_OFF + 512U;
    constexpr uint32_t C_M15_OFF  = C_M1_OFF + 256U;
    constexpr uint32_t C_NEG1_OFF = C_M15_OFF + 256U;
    constexpr uint32_t SELTMP_OFF = C_NEG1_OFF + 256U;

    auto* raw_d0_p = reinterpret_cast<__ubuf__ int64_t*>(ub[RAW_D0_OFF].GetPhyAddr());
    auto* raw_d1_p = reinterpret_cast<__ubuf__ int64_t*>(ub[RAW_D1_OFF].GetPhyAddr());
    auto* i_d0_p   = reinterpret_cast<__ubuf__ int32_t*>(ub[I_D0_OFF].GetPhyAddr());
    auto* i_d1_p   = reinterpret_cast<__ubuf__ int32_t*>(ub[I_D1_OFF].GetPhyAddr());
    auto* f_d0_p   = reinterpret_cast<__ubuf__ float*>(ub[F_D0_OFF].GetPhyAddr());
    auto* f_d1_p   = reinterpret_cast<__ubuf__ float*>(ub[F_D1_OFF].GetPhyAddr());
    auto* key_f_p  = reinterpret_cast<__ubuf__ float*>(ub[KEY_F_OFF].GetPhyAddr());
    auto* cmp0_p   = reinterpret_cast<__ubuf__ uint8_t*>(ub[CMP0_OFF].GetPhyAddr());
    auto* cmp1_p   = reinterpret_cast<__ubuf__ uint8_t*>(ub[CMP1_OFF].GetPhyAddr());
    auto* cmp2_p   = reinterpret_cast<__ubuf__ uint8_t*>(ub[CMP2_OFF].GetPhyAddr());
    auto* cmp3_p   = reinterpret_cast<__ubuf__ uint8_t*>(ub[CMP3_OFF].GetPhyAddr());
    auto* c_neg1_p = reinterpret_cast<__ubuf__ float*>(ub[C_NEG1_OFF].GetPhyAddr());
    auto* selt_p   = reinterpret_cast<__ubuf__ uint32_t*>(ub[SELTMP_OFF].GetPhyAddr());

    V2LoadGm(reinterpret_cast<__ubuf__ DT_VAL*>(ub[RAW_V_OFF].GetPhyAddr()), val_gm + e0, cnt);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);

    V2LoadGm(raw_d0_p, d0_gm + e0, cnt);
    V2LoadGm(raw_d1_p, d1_gm + e0, cnt);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    V2SetMask64();
    float fn1 = -1.0f;
    vector_dup(c_neg1_p, fn1, 1U, 1, 1, 8, 0);
    if constexpr (!IS_FP32) {
        vector_dup(reinterpret_cast<__ubuf__ int32_t*>(ub[C_M1_OFF].GetPhyAddr()),  1,  1U, 1, 1, 8, 0);
        vector_dup(reinterpret_cast<__ubuf__ int32_t*>(ub[C_M15_OFF].GetPhyAddr()), 15, 1U, 1, 1, 8, 0);
        AscendC::PipeBarrier<PIPE_V>();
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
    V2DmaOut(val_l2_gm + e0, reinterpret_cast<__ubuf__ const DT_VAL*>(ub[RAW_V_OFF].GetPhyAddr()),
        V2AlignUp32(cnt * static_cast<uint32_t>(sizeof(DT_VAL))));

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    V2SetMask32();
    vconv_s642s32(i_d0_p, raw_d0_p, rep32, 1, 1, 4, 8);
    vconv_s642s32(i_d1_p, raw_d1_p, rep32, 1, 1, 4, 8);
    vconv_s642f32z(f_d0_p, raw_d0_p, rep32, 1, 1, 4, 8);
    vconv_s642f32z(f_d1_p, raw_d1_p, rep32, 1, 1, 4, 8);
    AscendC::PipeBarrier<PIPE_V>();

    V2SetMask64();
    float fz = 0.0f, fd0 = static_cast<float>(static_cast<int32_t>(D0)), fd1 = static_cast<float>(static_cast<int32_t>(D1));
    vcmpvs_ge(cmp0_p, f_d0_p, fz,  rep64, 1, 1, 8, 8);
    vcmpvs_lt(cmp1_p, f_d0_p, fd0, rep64, 1, 1, 8, 8);
    vcmpvs_ge(cmp2_p, f_d1_p, fz,  rep64, 1, 1, 8, 8);
    vcmpvs_lt(cmp3_p, f_d1_p, fd1, rep64, 1, 1, 8, 8);
    const uint32_t m_u16 = cnt_al64 >> 4U;

    if constexpr (IS_FP32) {
        vmuls(i_d0_p, i_d0_p, static_cast<int32_t>(k_al16), rep64, 1, 1, 8, 8);
        AscendC::PipeBarrier<PIPE_V>();
        vadd(i_d0_p, i_d0_p, i_d1_p, rep64, 1, 1, 1, 8, 8, 8);
        V2AndMask(reinterpret_cast<__ubuf__ uint16_t*>(cmp0_p), reinterpret_cast<__ubuf__ uint16_t*>(cmp0_p),
            reinterpret_cast<__ubuf__ uint16_t*>(cmp1_p), m_u16);
        V2AndMask(reinterpret_cast<__ubuf__ uint16_t*>(cmp2_p), reinterpret_cast<__ubuf__ uint16_t*>(cmp2_p),
            reinterpret_cast<__ubuf__ uint16_t*>(cmp3_p), m_u16);
        AscendC::PipeBarrier<PIPE_V>();
        V2AndMask(reinterpret_cast<__ubuf__ uint16_t*>(cmp0_p), reinterpret_cast<__ubuf__ uint16_t*>(cmp0_p),
            reinterpret_cast<__ubuf__ uint16_t*>(cmp2_p), m_u16);
        V2SetMask64();
        vconv_s322f32(key_f_p, i_d0_p, rep64, 1, 1, 8, 8);
        AscendC::PipeBarrier<PIPE_V>();
    } else {
        auto* u_d0_p  = reinterpret_cast<__ubuf__ uint32_t*>(i_d0_p);
        auto* u_d1_p  = reinterpret_cast<__ubuf__ uint32_t*>(i_d1_p);
        auto* tmp0_p  = reinterpret_cast<__ubuf__ uint32_t*>(ub[TMP0_OFF].GetPhyAddr());
        auto* tmp1_p  = reinterpret_cast<__ubuf__ uint32_t*>(ub[TMP1_OFF].GetPhyAddr());
        auto* tmp2_p  = reinterpret_cast<__ubuf__ uint32_t*>(ub[TMP2_OFF].GetPhyAddr());
        auto* c_m1_p  = reinterpret_cast<__ubuf__ uint32_t*>(ub[C_M1_OFF].GetPhyAddr());
        auto* c_m15_p = reinterpret_cast<__ubuf__ uint32_t*>(ub[C_M15_OFF].GetPhyAddr());
        vshr(tmp0_p, u_d0_p, bkt_shift, rep64, 1, 1, 8, 8, false);
        vshr(tmp2_p, u_d1_p, 4U, rep64, 1, 1, 8, 8, false);
        AscendC::PipeBarrier<PIPE_V>();
        V2AndMask(reinterpret_cast<__ubuf__ uint16_t*>(cmp0_p), reinterpret_cast<__ubuf__ uint16_t*>(cmp0_p),
            reinterpret_cast<__ubuf__ uint16_t*>(cmp1_p), m_u16);
        V2AndMask(reinterpret_cast<__ubuf__ uint16_t*>(cmp2_p), reinterpret_cast<__ubuf__ uint16_t*>(cmp2_p),
            reinterpret_cast<__ubuf__ uint16_t*>(cmp3_p), m_u16);
        V2AndConstU32(tmp1_p, u_d0_p, c_m15_p, cnt_al64);
        V2AndConstU32(u_d1_p, u_d1_p, c_m15_p, cnt_al64);
        AscendC::PipeBarrier<PIPE_V>();
        V2AndMask(reinterpret_cast<__ubuf__ uint16_t*>(cmp0_p), reinterpret_cast<__ubuf__ uint16_t*>(cmp0_p),
            reinterpret_cast<__ubuf__ uint16_t*>(cmp2_p), m_u16);
        V2SetMask64();
        vshl(tmp0_p, tmp0_p, V2_NZ_SHIFT, rep64, 1, 1, 8, 8);
        vshl(tmp1_p, tmp1_p, 4U, rep64, 1, 1, 8, 8);
        vshl(tmp2_p, tmp2_p, 8U, rep64, 1, 1, 8, 8);
        AscendC::PipeBarrier<PIPE_V>();
        vadd(reinterpret_cast<__ubuf__ int32_t*>(tmp0_p), reinterpret_cast<__ubuf__ int32_t*>(tmp0_p),
            reinterpret_cast<__ubuf__ int32_t*>(tmp2_p), rep64, 1, 1, 1, 8, 8, 8);
        vadd(reinterpret_cast<__ubuf__ int32_t*>(tmp1_p), reinterpret_cast<__ubuf__ int32_t*>(tmp1_p),
            reinterpret_cast<__ubuf__ int32_t*>(u_d1_p), rep64, 1, 1, 1, 8, 8, 8);
        if (bkt_shift == 5U) {
            AscendC::PipeBarrier<PIPE_V>();
            vshr(tmp2_p, u_d0_p, 4U, rep64, 1, 1, 8, 8, false);
            AscendC::PipeBarrier<PIPE_V>();
            V2AndConstU32(tmp2_p, tmp2_p, c_m1_p, cnt_al64);
            AscendC::PipeBarrier<PIPE_V>();
            V2SetMask64();
            vmuls(reinterpret_cast<__ubuf__ int32_t*>(tmp2_p), reinterpret_cast<__ubuf__ int32_t*>(tmp2_p),
                static_cast<int32_t>(16U * k_al16), rep64, 1, 1, 8, 8);
            AscendC::PipeBarrier<PIPE_V>();
            vadd(reinterpret_cast<__ubuf__ int32_t*>(tmp0_p), reinterpret_cast<__ubuf__ int32_t*>(tmp0_p),
                reinterpret_cast<__ubuf__ int32_t*>(tmp2_p), rep64, 1, 1, 1, 8, 8, 8);
        }
        AscendC::PipeBarrier<PIPE_V>();
        vadd(reinterpret_cast<__ubuf__ int32_t*>(tmp0_p), reinterpret_cast<__ubuf__ int32_t*>(tmp0_p),
            reinterpret_cast<__ubuf__ int32_t*>(tmp1_p), rep64, 1, 1, 1, 8, 8, 8);
        AscendC::PipeBarrier<PIPE_V>();
        vconv_s322f32(key_f_p, reinterpret_cast<__ubuf__ int32_t*>(tmp0_p), rep64, 1, 1, 8, 8);
        AscendC::PipeBarrier<PIPE_V>();
    }

    V2SelF32(key_f_p, key_f_p, c_neg1_p, cmp0_p, selt_p, rep64);
    V2Sync<AscendC::HardEvent::V_MTE3>();
    V2DmaOut(key_f_gm + e0, key_f_p, V2AlignUp32(cnt * 4U));
}

// =============================================================================
// Ultra-Lean Raw-CCE 64-Batch 1-Pass 64b-Paired PIPE_V Wave Duplicate Accumulator
// =============================================================================
template <typename DT_VAL>
__aicore__ inline void V2FlushDups64(
    const AscendC::LocalTensor<uint8_t>& ub,
    uint32_t exp_off, uint32_t all_idx_off, uint32_t all_val_off,
    uint32_t scratch_off, uint32_t num_dups)
{
    constexpr bool IS_FP32 = (sizeof(DT_VAL) == sizeof(float));
    constexpr uint32_t B_CAP = 64U;
    constexpr uint32_t B_AL  = IS_FP32 ? 64U : 128U;
    uint32_t so = scratch_off;
    const uint32_t d_idx_a_off = so; so += B_AL * 4U;
    const uint32_t d_val_a_off = so; so += B_AL * 4U;
    const uint32_t d_idx_b_off = so; so += B_AL * 4U;
    const uint32_t d_val_b_off = so; so += B_AL * 4U;
    const uint32_t boff_off    = so; so += B_AL * 4U;
    const uint32_t rd_own_off  = so; so += B_AL * 4U;
    const uint32_t w_idx_off   = so; so += B_AL * 4U;
    const uint32_t w_val_off   = so; so += B_AL * 4U;
    const uint32_t w_old_off   = so; so += B_AL * 4U;
    const uint32_t w_f0_off    = so; so += B_AL * 4U;
    const uint32_t w_f1_off    = so; so += B_AL * 4U;
    const uint32_t wmask_off   = so; so += 32U;
    const uint32_t rmask_off   = so;

    const uint32_t tile_addr = static_cast<uint32_t>(ub[0].GetPhyAddr());
    auto* tile_u16_p = reinterpret_cast<__ubuf__ uint16_t*>(ub[0].GetPhyAddr());
    auto* tile_u32_p = reinterpret_cast<__ubuf__ uint32_t*>(ub[0].GetPhyAddr());
    auto* src_idx_p  = reinterpret_cast<__ubuf__ const uint32_t*>(ub[all_idx_off].GetPhyAddr());
    auto* src_v16_p  = reinterpret_cast<__ubuf__ const uint16_t*>(ub[all_val_off].GetPhyAddr());
    auto* src_v32_p  = reinterpret_cast<__ubuf__ const uint32_t*>(ub[all_val_off].GetPhyAddr());

    for (uint32_t b_off = 0U; b_off < num_dups; b_off += B_CAP) {
        uint32_t rem = V2MinU32(B_CAP, num_dups - b_off);
        uint32_t cur_idx_off, cur_val_off;
        if (b_off == 0U && num_dups <= B_CAP) {
            cur_idx_off = all_idx_off;
            cur_val_off = all_val_off;
        } else {
            cur_idx_off = d_idx_a_off;
            cur_val_off = d_val_a_off;
            auto* da_i_p = reinterpret_cast<__ubuf__ uint32_t*>(ub[d_idx_a_off].GetPhyAddr());
            for (uint32_t i = 0U; i < rem; ++i) da_i_p[i] = src_idx_p[b_off + i];
            if constexpr (!IS_FP32) {
                auto* da_v_p = reinterpret_cast<__ubuf__ uint16_t*>(ub[d_val_a_off].GetPhyAddr());
                for (uint32_t i = 0U; i < rem; ++i) da_v_p[i] = src_v16_p[b_off + i];
            } else {
                auto* da_v_p = reinterpret_cast<__ubuf__ uint32_t*>(ub[d_val_a_off].GetPhyAddr());
                for (uint32_t i = 0U; i < rem; ++i) da_v_p[i] = src_v32_p[b_off + i];
            }
        }
        uint32_t nxt_idx_off = d_idx_b_off, nxt_val_off = d_val_b_off;

        while (rem > 0U) {
            auto* ci_p    = reinterpret_cast<__ubuf__ uint32_t*>(ub[cur_idx_off].GetPhyAddr());
            auto* ci64_p  = reinterpret_cast<__ubuf__ uint64_t*>(ci_p);
            auto* boff_p  = reinterpret_cast<__ubuf__ uint32_t*>(ub[boff_off].GetPhyAddr());
            auto* wmask_p = reinterpret_cast<__ubuf__ uint8_t*>(ub[wmask_off].GetPhyAddr());
            auto* rmask_p = reinterpret_cast<__ubuf__ uint8_t*>(ub[rmask_off].GetPhyAddr());
            auto* w_idx_p = reinterpret_cast<__ubuf__ uint32_t*>(ub[w_idx_off].GetPhyAddr());

            if constexpr (!IS_FP32) {
                for (uint32_t i = 0U; i + 1U < rem; i += 2U) {
                    const uint64_t p2 = ci64_p[i >> 1U];
                    tile_u16_p[(static_cast<uint32_t>(p2) << 1U) + 1U] = static_cast<uint16_t>(V2_OWNER_BASE_F16 + i);
                    tile_u16_p[(static_cast<uint32_t>(p2 >> 32U) << 1U) + 1U] = static_cast<uint16_t>(V2_OWNER_BASE_F16 + i + 1U);
                }
                if ((rem & 1U) != 0U) {
                    tile_u16_p[(ci_p[rem - 1U] << 1U) + 1U] = static_cast<uint16_t>(V2_OWNER_BASE_F16 + rem - 1U);
                    ci_p[rem] = 0U;
                }
                for (uint32_t i = (rem + 1U) >> 1U; i < (B_AL >> 1U); ++i) ci64_p[i] = 0ULL;
                V2Sync<AscendC::HardEvent::S_V>();
                V2SetMask64();
                vshl(boff_p, ci_p, 2U, 2U, 1, 1, 8, 8);
                AscendC::PipeBarrier<PIPE_V>();
                auto* rd_u32_p = reinterpret_cast<__ubuf__ uint32_t*>(ub[w_old_off].GetPhyAddr());
                vgather(rd_u32_p, boff_p, tile_addr, 8U, 2U);
                AscendC::PipeBarrier<PIPE_V>();
                auto* rd_own_p = reinterpret_cast<__ubuf__ uint16_t*>(ub[rd_own_off].GetPhyAddr());
                auto* rd_old_p = reinterpret_cast<__ubuf__ uint16_t*>(ub[w_f0_off].GetPhyAddr());
                V2UnpackPatU16(rd_own_p, reinterpret_cast<__ubuf__ uint16_t*>(rd_u32_p), 2U, B_AL);
                V2UnpackPatU16(rd_old_p, reinterpret_cast<__ubuf__ uint16_t*>(rd_u32_p), 1U, B_AL);
                AscendC::PipeBarrier<PIPE_V>();
                V2SetMask128();
                vcmpv_eq(wmask_p, reinterpret_cast<__ubuf__ half*>(rd_own_p),
                    reinterpret_cast<__ubuf__ half*>(ub[exp_off].GetPhyAddr()), 1U, 1, 1, 1, 8, 8, 8);
                vcmpv_ne(rmask_p, reinterpret_cast<__ubuf__ half*>(rd_own_p),
                    reinterpret_cast<__ubuf__ half*>(ub[exp_off].GetPhyAddr()), 1U, 1, 1, 1, 8, 8, 8);
                AscendC::PipeBarrier<PIPE_V>();

                auto* w_val_u16 = reinterpret_cast<__ubuf__ uint16_t*>(ub[w_val_off].GetPhyAddr());
                V2ReduceU16NoCnt(w_val_u16, reinterpret_cast<__ubuf__ uint16_t*>(ub[cur_val_off].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ uint16_t*>(wmask_p), rem);
                V2ReduceU16NoCnt(rd_own_p, rd_old_p, reinterpret_cast<__ubuf__ uint16_t*>(wmask_p), rem);
                V2ReduceU32NoCnt(w_idx_p, ci_p, reinterpret_cast<__ubuf__ uint32_t*>(wmask_p), rem);
                V2Sync<AscendC::HardEvent::V_S>();
                const uint32_t w_cnt = static_cast<uint32_t>(AscendC::AscendCUtils::GetRsvdCnt());

                V2SetMask64();
                auto* old_f_p = reinterpret_cast<__ubuf__ float*>(ub[w_f0_off].GetPhyAddr());
                auto* add_f_p = reinterpret_cast<__ubuf__ float*>(ub[w_f1_off].GetPhyAddr());
                vconv_f162f32(old_f_p, reinterpret_cast<__ubuf__ half*>(rd_own_p), 1U, 1, 1, 8, 4);
                vconv_f162f32(add_f_p, reinterpret_cast<__ubuf__ half*>(w_val_u16), 1U, 1, 1, 8, 4);
                AscendC::PipeBarrier<PIPE_V>();
                vadd(old_f_p, old_f_p, add_f_p, 1U, 1, 1, 1, 8, 8, 8);
                AscendC::PipeBarrier<PIPE_V>();
                vconv_f322f16r(reinterpret_cast<__ubuf__ half*>(rd_own_p), old_f_p, 1U, 1, 1, 4, 8);
                V2ReduceU16NoCnt(reinterpret_cast<__ubuf__ uint16_t*>(ub[nxt_val_off].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ uint16_t*>(ub[cur_val_off].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ uint16_t*>(rmask_p), rem);
                V2ReduceU32NoCnt(reinterpret_cast<__ubuf__ uint32_t*>(ub[nxt_idx_off].GetPhyAddr()),
                    ci_p, reinterpret_cast<__ubuf__ uint32_t*>(rmask_p), rem);
                V2Sync<AscendC::HardEvent::V_S>();
                const uint32_t next_rem = static_cast<uint32_t>(AscendC::AscendCUtils::GetRsvdCnt());
                auto* wi64_p = reinterpret_cast<__ubuf__ const uint64_t*>(w_idx_p);
                auto* ro32_p = reinterpret_cast<__ubuf__ const uint32_t*>(rd_own_p);
                for (uint32_t j = 0U; j + 1U < w_cnt; j += 2U) {
                    const uint64_t p2 = wi64_p[j >> 1U];
                    const uint32_t v2 = ro32_p[j >> 1U];
                    tile_u16_p[static_cast<uint32_t>(p2) << 1U] = static_cast<uint16_t>(v2);
                    tile_u16_p[static_cast<uint32_t>(p2 >> 32U) << 1U] = static_cast<uint16_t>(v2 >> 16U);
                }
                if ((w_cnt & 1U) != 0U) tile_u16_p[w_idx_p[w_cnt - 1U] << 1U] = rd_own_p[w_cnt - 1U];
                if (next_rem >= rem) break;
                rem = next_rem;
            } else {
                for (uint32_t i = 0U; i + 1U < rem; i += 2U) {
                    const uint64_t p2 = ci64_p[i >> 1U];
                    tile_u32_p[(static_cast<uint32_t>(p2) << 1U) + 1U] = V2_OWNER_BASE_F32 + i;
                    tile_u32_p[(static_cast<uint32_t>(p2 >> 32U) << 1U) + 1U] = V2_OWNER_BASE_F32 + i + 1U;
                }
                if ((rem & 1U) != 0U) {
                    tile_u32_p[(ci_p[rem - 1U] << 1U) + 1U] = V2_OWNER_BASE_F32 + rem - 1U;
                    ci_p[rem] = 0U;
                }
                for (uint32_t i = (rem + 1U) >> 1U; i < (B_AL >> 1U); ++i) ci64_p[i] = 0ULL;
                V2Sync<AscendC::HardEvent::S_V>();
                V2SetMask64();
                auto* w_old_f   = reinterpret_cast<__ubuf__ float*>(ub[w_old_off].GetPhyAddr());
                auto* rd_own_f  = reinterpret_cast<__ubuf__ float*>(ub[rd_own_off].GetPhyAddr());
                auto* cur_val_f = reinterpret_cast<__ubuf__ float*>(ub[cur_val_off].GetPhyAddr());
                vshl(boff_p, ci_p, 3U, 1U, 1, 1, 8, 8);
                AscendC::PipeBarrier<PIPE_V>();
                vgather(reinterpret_cast<__ubuf__ uint32_t*>(w_old_f), boff_p, tile_addr, 8U, 1U);
                AscendC::PipeBarrier<PIPE_V>();
                vadds(reinterpret_cast<__ubuf__ int32_t*>(boff_p), reinterpret_cast<__ubuf__ int32_t*>(boff_p), 4, 1U, 1, 1, 8, 8);
                vadd(w_old_f, w_old_f, cur_val_f, 1U, 1, 1, 1, 8, 8, 8);
                AscendC::PipeBarrier<PIPE_V>();
                vgather(reinterpret_cast<__ubuf__ uint32_t*>(rd_own_f), boff_p, tile_addr, 8U, 1U);
                AscendC::PipeBarrier<PIPE_V>();
                vcmpv_eq(wmask_p, rd_own_f, reinterpret_cast<__ubuf__ float*>(ub[exp_off].GetPhyAddr()), 1U, 1, 1, 1, 8, 8, 8);
                vcmpv_ne(rmask_p, rd_own_f, reinterpret_cast<__ubuf__ float*>(ub[exp_off].GetPhyAddr()), 1U, 1, 1, 1, 8, 8, 8);
                AscendC::PipeBarrier<PIPE_V>();

                auto* w_val_u32 = reinterpret_cast<__ubuf__ uint32_t*>(ub[w_val_off].GetPhyAddr());
                V2ReduceU32PairNoCnt(w_val_u32, reinterpret_cast<__ubuf__ uint32_t*>(w_old_f),
                    w_idx_p, ci_p, reinterpret_cast<__ubuf__ uint32_t*>(wmask_p), rem);
                V2Sync<AscendC::HardEvent::V_S>();
                const uint32_t w_cnt = static_cast<uint32_t>(AscendC::AscendCUtils::GetRsvdCnt());

                V2ReduceU32PairNoCnt(reinterpret_cast<__ubuf__ uint32_t*>(ub[nxt_val_off].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ uint32_t*>(cur_val_f),
                    reinterpret_cast<__ubuf__ uint32_t*>(ub[nxt_idx_off].GetPhyAddr()),
                    ci_p, reinterpret_cast<__ubuf__ uint32_t*>(rmask_p), rem);
                V2Sync<AscendC::HardEvent::V_S>();
                const uint32_t next_rem = static_cast<uint32_t>(AscendC::AscendCUtils::GetRsvdCnt());
                auto* wi64_p = reinterpret_cast<__ubuf__ const uint64_t*>(w_idx_p);
                auto* wv64_p = reinterpret_cast<__ubuf__ const uint64_t*>(w_val_u32);
                for (uint32_t j = 0U; j + 1U < w_cnt; j += 2U) {
                    const uint64_t p2 = wi64_p[j >> 1U];
                    const uint64_t v2 = wv64_p[j >> 1U];
                    tile_u32_p[static_cast<uint32_t>(p2) << 1U] = static_cast<uint32_t>(v2);
                    tile_u32_p[static_cast<uint32_t>(p2 >> 32U) << 1U] = static_cast<uint32_t>(v2 >> 32U);
                }
                if ((w_cnt & 1U) != 0U) tile_u32_p[w_idx_p[w_cnt - 1U] << 1U] = w_val_u32[w_cnt - 1U];
                if (next_rem >= rem) break;
                rem = next_rem;
            }
            if (cur_idx_off == all_idx_off) {
                cur_idx_off = nxt_idx_off; cur_val_off = nxt_val_off;
                nxt_idx_off = d_idx_a_off; nxt_val_off = d_val_a_off;
            } else {
                uint32_t ti = cur_idx_off; cur_idx_off = nxt_idx_off; nxt_idx_off = ti;
                uint32_t tv = cur_val_off; cur_val_off = nxt_val_off; nxt_val_off = tv;
            }
        }
    }
}

// =============================================================================
// Stage 1B: Unified FP32 (40-Core ND) & FP16 (Pre-NZ) Build!
// =============================================================================
template <typename DT_VAL>
__aicore__ inline void V2Stage1BBuildSlice(
    const AscendC::LocalTensor<uint8_t>& ub,
    __gm__ const float* key_f_gm, __gm__ const DT_VAL* val_l2_gm,
    __gm__ DT_VAL* mat_val_gm, __gm__ half* mat_pat_gm,
    uint64_t total_edges, uint32_t row0, uint32_t row1,
    uint32_t key_lo, uint32_t key_hi,
    uint32_t dim_valid, uint32_t dim_al, uint32_t k_al16,
    uint32_t rot_seed, bool tile_already_zero)
{
    constexpr bool IS_FP32 = (sizeof(DT_VAL) == sizeof(float));
    if (row0 >= row1) return;
    const uint32_t actual_rows = row1 - row0;
    const uint32_t tile_elems  = actual_rows * k_al16;
    const uint32_t tile_al128  = V2AlignUp(tile_elems, 128U);
    const uint32_t tile_addr   = static_cast<uint32_t>(ub[0].GetPhyAddr());

    const uint32_t tile_end = V2AlignUp32(tile_al128 * (IS_FP32 ? 8U : 4U));
    const uint32_t mcap = (tile_end >= 98304U) ? 1536U : 2048U;
    constexpr uint32_t ALIGN_STEP = IS_FP32 ? 8U : 16U;

    const uint32_t m_idx_off  = tile_end;
    const uint32_t m_val_off  = m_idx_off + mcap * 4U;
    const uint32_t scan_off   = m_val_off + mcap * static_cast<uint32_t>(sizeof(DT_VAL));
    const uint32_t free_sc_b  = V2_UB_BYTES - scan_off - 512U;
    const uint32_t sng_cap    = V2MinU32(15360U,
        ((free_sc_b * 4U) / (17U + 4U * static_cast<uint32_t>(sizeof(DT_VAL)))) & ~127U);
    const bool use_dbl        = (total_edges > sng_cap);
    const uint32_t ch_cap     = use_dbl
        ? V2MinU32(15360U, ((free_sc_b * 2U) / (17U + 4U * static_cast<uint32_t>(sizeof(DT_VAL)))) & ~127U)
        : sng_cap;
    const uint32_t cmp_b      = V2AlignUp(ch_cap >> 3U, 64U);
    const uint32_t buf_stride = ch_cap * (4U + static_cast<uint32_t>(sizeof(DT_VAL))) + 2U * cmp_b;

    if (!tile_already_zero) {
        V2DupI32(reinterpret_cast<__ubuf__ int32_t*>(ub[0].GetPhyAddr()), 0, tile_end >> 2U);
    }

    float f_lo = static_cast<float>(static_cast<int32_t>(key_lo));
    float f_hi = static_cast<float>(static_cast<int32_t>(key_hi));

    const uint32_t num_ch = static_cast<uint32_t>((total_edges + ch_cap - 1ULL) / ch_cap);
    const uint32_t rot = (num_ch > 1U) ? (rot_seed % num_ch) : 0U;

    uint32_t m_end = 0U;
    uint32_t seg_pos[16], seg_len[16];
    uint32_t num_segs = 0U;

    // Double-Buffered Stage 1B Scan: overlaps chunk (ci+1) MTE2 100% behind chunk ci PIPE_V + V_S!
    if (num_ch > 0U) {
        const uint32_t ch0 = rot % num_ch;
        const uint64_t b0  = static_cast<uint64_t>(ch0) * ch_cap;
        const uint32_t c0  = static_cast<uint32_t>((total_edges - b0 < ch_cap) ? (total_edges - b0) : ch_cap);
        V2DmaIn(reinterpret_cast<__ubuf__ float*>(ub[scan_off].GetPhyAddr()), key_f_gm + b0, V2AlignUp32(c0 * 4U));
        V2DmaIn(reinterpret_cast<__ubuf__ DT_VAL*>(ub[scan_off + ch_cap * 4U].GetPhyAddr()), val_l2_gm + b0,
            V2AlignUp32(c0 * static_cast<uint32_t>(sizeof(DT_VAL))));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    }
    for (uint32_t ci = 0U; ci < num_ch; ++ci) {
        const uint32_t cur = use_dbl ? (ci & 1U) : 0U;
        const uint32_t nxt = use_dbl ? (cur ^ 1U) : 0U;
        const event_t ev_c = (cur == 0U) ? EVENT_ID0 : EVENT_ID1;
        const event_t ev_n = (nxt == 0U) ? EVENT_ID0 : EVENT_ID1;
        if (ci + 1U < num_ch) {
            if (ci >= 1U) AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev_n);
            const uint32_t ch_n = (ci + 1U + rot) % num_ch;
            const uint64_t bn   = static_cast<uint64_t>(ch_n) * ch_cap;
            const uint32_t cn   = static_cast<uint32_t>((total_edges - bn < ch_cap) ? (total_edges - bn) : ch_cap);
            const uint32_t nb   = scan_off + nxt * buf_stride;
            V2DmaIn(reinterpret_cast<__ubuf__ float*>(ub[nb].GetPhyAddr()), key_f_gm + bn, V2AlignUp32(cn * 4U));
            V2DmaIn(reinterpret_cast<__ubuf__ DT_VAL*>(ub[nb + ch_cap * 4U].GetPhyAddr()), val_l2_gm + bn,
                V2AlignUp32(cn * static_cast<uint32_t>(sizeof(DT_VAL))));
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev_n);
        }

        const uint32_t ch_id = (ci + rot) % num_ch;
        const uint64_t base  = static_cast<uint64_t>(ch_id) * ch_cap;
        const uint32_t cnt   = static_cast<uint32_t>((total_edges - base < ch_cap) ? (total_edges - base) : ch_cap);
        const uint32_t cnt_al128 = V2AlignUp(cnt, 128U);
        const uint8_t rep64  = static_cast<uint8_t>(cnt_al128 >> 6U);
        const uint32_t cb    = scan_off + cur * buf_stride;
        const uint32_t in_val_off = cb + ch_cap * 4U;
        auto* in_key_p = reinterpret_cast<__ubuf__ float*>(ub[cb].GetPhyAddr());
        auto* cmp0_p   = reinterpret_cast<__ubuf__ uint8_t*>(ub[in_val_off + ch_cap * static_cast<uint32_t>(sizeof(DT_VAL))].GetPhyAddr());
        auto* cmp1_p   = cmp0_p + cmp_b;

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev_c);
        V2SetMask64();
        vcmpvs_ge(cmp0_p, in_key_p, f_lo, rep64, 1, 1, 8, 8);
        vcmpvs_lt(cmp1_p, in_key_p, f_hi, rep64, 1, 1, 8, 8);
        AscendC::PipeBarrier<PIPE_V>();
        V2AndMask(reinterpret_cast<__ubuf__ uint16_t*>(cmp0_p), reinterpret_cast<__ubuf__ uint16_t*>(cmp0_p),
            reinterpret_cast<__ubuf__ uint16_t*>(cmp1_p), cnt_al128 >> 4U);
        AscendC::PipeBarrier<PIPE_V>();

        if (m_end < mcap && num_segs < 16U) {
            if constexpr (IS_FP32) {
                V2ReduceU32PairNoCnt(
                    reinterpret_cast<__ubuf__ uint32_t*>(ub[m_idx_off + m_end * 4U].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ uint32_t*>(in_key_p),
                    reinterpret_cast<__ubuf__ uint32_t*>(ub[m_val_off + m_end * 4U].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ uint32_t*>(ub[in_val_off].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ uint32_t*>(cmp0_p), cnt);
            } else {
                V2ReduceU16NoCnt(reinterpret_cast<__ubuf__ uint16_t*>(ub[m_val_off + m_end * 2U].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ uint16_t*>(ub[in_val_off].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ uint16_t*>(cmp0_p), cnt);
                V2ReduceU32NoCnt(reinterpret_cast<__ubuf__ uint32_t*>(ub[m_idx_off + m_end * 4U].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ uint32_t*>(in_key_p),
                    reinterpret_cast<__ubuf__ uint32_t*>(cmp0_p), cnt);
            }
            if (ci + 2U < num_ch) AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev_c);
            V2Sync<AscendC::HardEvent::V_S>();
            const uint32_t matched = static_cast<uint32_t>(AscendC::AscendCUtils::GetRsvdCnt());
            if (matched > 0U) {
                const uint32_t m_al = V2AlignUp(matched, ALIGN_STEP);
                if (m_end + m_al <= mcap) {
                    seg_pos[num_segs] = m_end;
                    seg_len[num_segs] = matched;
                    ++num_segs;
                    m_end += m_al;
                }
            }
        } else if (ci + 2U < num_ch) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev_c);
        }
    }

    if (m_end > 0U) {
        const uint32_t m_al128 = V2AlignUp(m_end, 128U);
        const uint8_t m_rep64  = static_cast<uint8_t>(m_al128 >> 6U);
        uint32_t wo = scan_off;
        const uint32_t boff_off   = wo; wo += m_al128 * 4U;
        const uint32_t exp_off    = wo; wo += m_al128 * (IS_FP32 ? 4U : 2U);
        const uint32_t rd_own_off = wo; wo += m_al128 * (IS_FP32 ? 4U : 2U);
        const uint32_t idx16_off  = wo; wo += m_al128 * 2U;
        const uint32_t vmask_off  = wo; wo += 256U;
        const uint32_t dmask_off  = wo; wo += 256U;
        const uint32_t aux_off    = wo;

        auto* m_idx_p   = reinterpret_cast<__ubuf__ uint32_t*>(ub[m_idx_off].GetPhyAddr());
        auto* boff_p    = reinterpret_cast<__ubuf__ uint32_t*>(ub[boff_off].GetPhyAddr());
        auto* m_idx16_p = reinterpret_cast<__ubuf__ int16_t*>(ub[idx16_off].GetPhyAddr());
        auto* vmask_p   = reinterpret_cast<__ubuf__ uint8_t*>(ub[vmask_off].GetPhyAddr());
        auto* dmask_p   = reinterpret_cast<__ubuf__ uint8_t*>(ub[dmask_off].GetPhyAddr());

        V2SetMask64();
        vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t*>(m_idx_p), reinterpret_cast<__ubuf__ float*>(m_idx_p),
            m_rep64, 1, 1, 8, 8);
        AscendC::PipeBarrier<PIPE_V>();
        if (key_lo != 0U) {
            vadds(reinterpret_cast<__ubuf__ int32_t*>(m_idx_p), reinterpret_cast<__ubuf__ int32_t*>(m_idx_p),
                -static_cast<int32_t>(key_lo), m_rep64, 1, 1, 8, 8);
            AscendC::PipeBarrier<PIPE_V>();
        }
        vconv_s322s16(m_idx16_p, reinterpret_cast<__ubuf__ int32_t*>(m_idx_p), m_rep64, 1, 1, 4, 8);

        V2Sync<AscendC::HardEvent::V_S>();
        {
            uint64_t vm_s[32];
            const uint32_t nw = m_al128 >> 6U;
            for (uint32_t w = 0U; w < nw; ++w) vm_s[w] = ~0ULL;
            auto* mi64_mut = reinterpret_cast<__ubuf__ uint64_t*>(m_idx_p);
            for (uint32_t s = 0U; s < num_segs; ++s) {
                const uint32_t g_lo = seg_pos[s] + seg_len[s];
                const uint32_t g_hi = (s + 1U < num_segs) ? seg_pos[s + 1U] : m_al128;
                if (g_lo < g_hi) {
                    uint32_t g = g_lo;
                    if ((g & 1U) != 0U) { m_idx_p[g] = 0U; vm_s[g >> 6U] &= ~(1ULL << (g & 63U)); ++g; }
                    for (; g + 1U < g_hi; g += 2U) {
                        mi64_mut[g >> 1U] = 0ULL;
                        vm_s[g >> 6U] &= ~(3ULL << (g & 63U));
                    }
                    if (g < g_hi) { m_idx_p[g] = 0U; vm_s[g >> 6U] &= ~(1ULL << (g & 63U)); }
                }
            }
            auto* vm64_p = reinterpret_cast<__ubuf__ uint64_t*>(vmask_p);
            for (uint32_t w = 0U; w < nw; ++w) vm64_p[w] = vm_s[w];
            if constexpr (!IS_FP32) {
                auto* es_p = reinterpret_cast<__ubuf__ uint16_t*>(ub[exp_off].GetPhyAddr());
                #pragma unroll(16)
                for (uint32_t i = 0U; i < 16U; ++i) es_p[i] = static_cast<uint16_t>(V2_OWNER_BASE_F16 + i);
            } else {
                auto* es_p = reinterpret_cast<__ubuf__ uint32_t*>(ub[exp_off].GetPhyAddr());
                #pragma unroll(8)
                for (uint32_t i = 0U; i < 8U; ++i) es_p[i] = V2_OWNER_BASE_F32 + i;
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);

        V2SetMask64();
        if constexpr (!IS_FP32) {
            auto* exp_i16_p = reinterpret_cast<__ubuf__ int16_t*>(ub[exp_off].GetPhyAddr());
            vshl(boff_p, m_idx_p, 2U, m_rep64, 1, 1, 8, 8);
            for (uint32_t len = 16U; len < m_al128; len <<= 1U) {
                const uint32_t step = V2MinU32(len, m_al128 - len);
                V2AddsI16(exp_i16_p + len, exp_i16_p, static_cast<int16_t>(len), step);
                if ((len << 1U) < m_al128) AscendC::PipeBarrier<PIPE_V>();
            }
        } else {
            auto* exp_i32_p = reinterpret_cast<__ubuf__ int32_t*>(ub[exp_off].GetPhyAddr());
            vshl(boff_p, m_idx_p, 3U, m_rep64, 1, 1, 8, 8);
            AscendC::PipeBarrier<PIPE_V>();
            vadds(reinterpret_cast<__ubuf__ int32_t*>(boff_p), reinterpret_cast<__ubuf__ int32_t*>(boff_p), 4, m_rep64, 1, 1, 8, 8);
            for (uint32_t len = 8U; len < m_al128; len <<= 1U) {
                const uint32_t step = V2MinU32(len, m_al128 - len);
                V2AddsI32(exp_i32_p + len, exp_i32_p, static_cast<int32_t>(len), step);
                if ((len << 1U) < m_al128) AscendC::PipeBarrier<PIPE_V>();
            }
        }

        // Peeled Branchless SW-Pipelined Blind Scatter
        for (uint32_t s = 0U; s < num_segs; ++s) {
            const uint32_t sp = seg_pos[s], sl = seg_len[s];
            auto* idx16_64_p = reinterpret_cast<__ubuf__ const uint64_t*>(m_idx16_p) + (sp >> 2U);
            auto* idx16_p    = reinterpret_cast<__ubuf__ const uint16_t*>(m_idx16_p) + sp;
            const uint32_t quads = sl >> 2U;
            if constexpr (!IS_FP32) {
                auto* tile_u32_p = reinterpret_cast<__ubuf__ uint32_t*>(ub[0].GetPhyAddr());
                auto* val64_p = reinterpret_cast<__ubuf__ const uint64_t*>(ub[m_val_off].GetPhyAddr()) + (sp >> 2U);
                auto* val16_p = reinterpret_cast<__ubuf__ const uint16_t*>(ub[m_val_off].GetPhyAddr()) + sp;
                if (quads > 0U) {
                    uint64_t i03 = idx16_64_p[0], v03 = val64_p[0];
                    const uint32_t qm1 = quads - 1U;
                    for (uint32_t q = 0U; q < qm1; ++q) {
                        const uint64_t ni = idx16_64_p[q + 1U];
                        const uint64_t nv = val64_p[q + 1U];
                        const uint32_t ob = V2_OWNER_BASE_F16 + sp + (q << 2U);
                        tile_u32_p[static_cast<uint32_t>(i03 & 0xFFFFULL)]          = (ob << 16U)        | static_cast<uint32_t>(v03 & 0xFFFFULL);
                        tile_u32_p[static_cast<uint32_t>((i03 >> 16U) & 0xFFFFULL)] = ((ob + 1U) << 16U) | static_cast<uint32_t>((v03 >> 16U) & 0xFFFFULL);
                        tile_u32_p[static_cast<uint32_t>((i03 >> 32U) & 0xFFFFULL)] = ((ob + 2U) << 16U) | static_cast<uint32_t>((v03 >> 32U) & 0xFFFFULL);
                        tile_u32_p[static_cast<uint32_t>(i03 >> 48U)]               = ((ob + 3U) << 16U) | static_cast<uint32_t>(v03 >> 48U);
                        i03 = ni; v03 = nv;
                    }
                    const uint32_t ob = V2_OWNER_BASE_F16 + sp + (qm1 << 2U);
                    tile_u32_p[static_cast<uint32_t>(i03 & 0xFFFFULL)]          = (ob << 16U)        | static_cast<uint32_t>(v03 & 0xFFFFULL);
                    tile_u32_p[static_cast<uint32_t>((i03 >> 16U) & 0xFFFFULL)] = ((ob + 1U) << 16U) | static_cast<uint32_t>((v03 >> 16U) & 0xFFFFULL);
                    tile_u32_p[static_cast<uint32_t>((i03 >> 32U) & 0xFFFFULL)] = ((ob + 2U) << 16U) | static_cast<uint32_t>((v03 >> 32U) & 0xFFFFULL);
                    tile_u32_p[static_cast<uint32_t>(i03 >> 48U)]               = ((ob + 3U) << 16U) | static_cast<uint32_t>(v03 >> 48U);
                }
                for (uint32_t e = quads << 2U; e < sl; ++e) {
                    tile_u32_p[idx16_p[e]] = ((V2_OWNER_BASE_F16 + sp + e) << 16U) | static_cast<uint32_t>(val16_p[e]);
                }
            } else {
                auto* tile_u64_p = reinterpret_cast<__ubuf__ uint64_t*>(ub[0].GetPhyAddr());
                auto* val64_p = reinterpret_cast<__ubuf__ const uint64_t*>(ub[m_val_off].GetPhyAddr()) + (sp >> 1U);
                auto* val32_p = reinterpret_cast<__ubuf__ const uint32_t*>(ub[m_val_off].GetPhyAddr()) + sp;
                if (quads > 0U) {
                    uint64_t i03 = idx16_64_p[0], v01 = val64_p[0], v23 = val64_p[1];
                    const uint32_t qm1 = quads - 1U;
                    for (uint32_t q = 0U; q < qm1; ++q) {
                        const uint64_t ni  = idx16_64_p[q + 1U];
                        const uint64_t nv0 = val64_p[(q + 1U) * 2U];
                        const uint64_t nv1 = val64_p[(q + 1U) * 2U + 1U];
                        const uint64_t ob  = static_cast<uint64_t>(V2_OWNER_BASE_F32 + sp + (q << 2U));
                        tile_u64_p[static_cast<uint32_t>(i03 & 0xFFFFULL)]          = (ob << 32U)          | (v01 & 0xFFFFFFFFULL);
                        tile_u64_p[static_cast<uint32_t>((i03 >> 16U) & 0xFFFFULL)] = ((ob + 1ULL) << 32U) | (v01 >> 32U);
                        tile_u64_p[static_cast<uint32_t>((i03 >> 32U) & 0xFFFFULL)] = ((ob + 2ULL) << 32U) | (v23 & 0xFFFFFFFFULL);
                        tile_u64_p[static_cast<uint32_t>(i03 >> 48U)]               = ((ob + 3ULL) << 32U) | (v23 >> 32U);
                        i03 = ni; v01 = nv0; v23 = nv1;
                    }
                    const uint64_t ob = static_cast<uint64_t>(V2_OWNER_BASE_F32 + sp + (qm1 << 2U));
                    tile_u64_p[static_cast<uint32_t>(i03 & 0xFFFFULL)]          = (ob << 32U)          | (v01 & 0xFFFFFFFFULL);
                    tile_u64_p[static_cast<uint32_t>((i03 >> 16U) & 0xFFFFULL)] = ((ob + 1ULL) << 32U) | (v01 >> 32U);
                    tile_u64_p[static_cast<uint32_t>((i03 >> 32U) & 0xFFFFULL)] = ((ob + 2ULL) << 32U) | (v23 & 0xFFFFFFFFULL);
                    tile_u64_p[static_cast<uint32_t>(i03 >> 48U)]               = ((ob + 3ULL) << 32U) | (v23 >> 32U);
                }
                for (uint32_t e = quads << 2U; e < sl; ++e) {
                    tile_u64_p[idx16_p[e]] = (static_cast<uint64_t>(V2_OWNER_BASE_F32 + sp + e) << 32U) | static_cast<uint64_t>(val32_p[e]);
                }
            }
        }

        V2Sync<AscendC::HardEvent::S_V>();
        const uint32_t dup_idx_off = boff_off;
        const uint32_t dup_val_off = rd_own_off;
        if constexpr (!IS_FP32) {
            auto* rd_u32_p = reinterpret_cast<__ubuf__ uint32_t*>(ub[aux_off].GetPhyAddr());
            auto* rd_own_p = reinterpret_cast<__ubuf__ uint16_t*>(ub[rd_own_off].GetPhyAddr());
            V2SetMask64();
            vgather(rd_u32_p, boff_p, tile_addr, 8U, m_rep64);
            AscendC::PipeBarrier<PIPE_V>();
            V2UnpackPatU16(rd_own_p, reinterpret_cast<__ubuf__ uint16_t*>(rd_u32_p), 2U, m_al128);
            AscendC::PipeBarrier<PIPE_V>();
            V2SetMask128();
            vcmpv_ne(dmask_p, reinterpret_cast<__ubuf__ half*>(rd_own_p),
                reinterpret_cast<__ubuf__ half*>(ub[exp_off].GetPhyAddr()), static_cast<uint8_t>(m_al128 >> 7U), 1, 1, 1, 8, 8, 8);
            AscendC::PipeBarrier<PIPE_V>();
            V2AndMask(reinterpret_cast<__ubuf__ uint16_t*>(dmask_p), reinterpret_cast<__ubuf__ uint16_t*>(dmask_p),
                reinterpret_cast<__ubuf__ uint16_t*>(vmask_p), m_al128 >> 4U);
            AscendC::PipeBarrier<PIPE_V>();
            V2ReduceU16NoCnt(reinterpret_cast<__ubuf__ uint16_t*>(ub[dup_val_off].GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint16_t*>(ub[m_val_off].GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint16_t*>(dmask_p), m_end);
            V2ReduceU32NoCnt(reinterpret_cast<__ubuf__ uint32_t*>(ub[dup_idx_off].GetPhyAddr()),
                m_idx_p, reinterpret_cast<__ubuf__ uint32_t*>(dmask_p), m_end);
        } else {
            auto* rd_own_f = reinterpret_cast<__ubuf__ float*>(ub[rd_own_off].GetPhyAddr());
            V2SetMask64();
            vgather(reinterpret_cast<__ubuf__ uint32_t*>(rd_own_f), boff_p, tile_addr, 8U, m_rep64);
            AscendC::PipeBarrier<PIPE_V>();
            vcmpv_ne(dmask_p, rd_own_f, reinterpret_cast<__ubuf__ float*>(ub[exp_off].GetPhyAddr()), m_rep64, 1, 1, 1, 8, 8, 8);
            AscendC::PipeBarrier<PIPE_V>();
            V2AndMask(reinterpret_cast<__ubuf__ uint16_t*>(dmask_p), reinterpret_cast<__ubuf__ uint16_t*>(dmask_p),
                reinterpret_cast<__ubuf__ uint16_t*>(vmask_p), m_al128 >> 4U);
            AscendC::PipeBarrier<PIPE_V>();
            V2ReduceU32PairNoCnt(reinterpret_cast<__ubuf__ uint32_t*>(ub[dup_idx_off].GetPhyAddr()), m_idx_p,
                reinterpret_cast<__ubuf__ uint32_t*>(ub[dup_val_off].GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint32_t*>(ub[m_val_off].GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint32_t*>(dmask_p), m_end);
        }
        V2Sync<AscendC::HardEvent::V_S>();
        const uint32_t num_dups = static_cast<uint32_t>(AscendC::AscendCUtils::GetRsvdCnt());
        if (num_dups > 0U) {
            V2FlushDups64<DT_VAL>(ub, exp_off, dup_idx_off, dup_val_off, m_idx_off, num_dups);
        }
    }
    V2Sync<AscendC::HardEvent::S_V>();

    // Emit mat_val + mat_pat (FP16 Pre-NZ / FP32 ND — ZERO boff_4096!)
    const uint64_t gm_elem_off = static_cast<uint64_t>(row0) * k_al16;
    if constexpr (!IS_FP32) {
        const uint32_t vh_off   = tile_end;
        const uint32_t oh_off   = vh_off + V2AlignUp32(tile_al128 * 2U);
        const uint32_t msk_off  = oh_off + V2AlignUp32(tile_al128 * 2U);
        const uint32_t one_off  = msk_off + V2AlignUp32(tile_al128 >> 3U);
        const uint32_t zero_off = one_off + 256U;

        auto* val_h_p = reinterpret_cast<__ubuf__ uint16_t*>(ub[vh_off].GetPhyAddr());
        auto* own_h_p = reinterpret_cast<__ubuf__ uint16_t*>(ub[oh_off].GetPhyAddr());
        auto pat_h_t  = ub[oh_off].ReinterpretCast<half>();
        auto msk_t    = ub[msk_off].ReinterpretCast<uint8_t>();
        auto one_t    = ub[one_off].ReinterpretCast<half>();
        auto zero_t   = ub[zero_off].ReinterpretCast<half>();

        V2SetMask64();
        vector_dup(reinterpret_cast<__ubuf__ int32_t*>(one_t.GetPhyAddr()), 0x3C003C00, 1U, 1, 1, 8, 0);
        vector_dup(reinterpret_cast<__ubuf__ int32_t*>(zero_t.GetPhyAddr()), 0, 1U, 1, 1, 8, 0);
        V2UnpackPatU16(val_h_p, reinterpret_cast<__ubuf__ uint16_t*>(ub[0].GetPhyAddr()), 1U, tile_al128);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        V2UnpackPatU16(own_h_p, reinterpret_cast<__ubuf__ uint16_t*>(ub[0].GetPhyAddr()), 2U, tile_al128);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        V2DmaOut(mat_val_gm + gm_elem_off, reinterpret_cast<__ubuf__ const half*>(val_h_p), tile_elems * 2U);

        V2SetMask128();
        half hz = static_cast<half>(0.0f);
        vcmpvs_gt(reinterpret_cast<__ubuf__ uint8_t*>(msk_t.GetPhyAddr()),
            reinterpret_cast<__ubuf__ half*>(own_h_p), hz, static_cast<uint8_t>(tile_al128 >> 7U), 1, 1, 8, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Select(pat_h_t, msk_t, one_t, zero_t,
            AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128ULL, static_cast<uint8_t>(tile_al128 >> 7U), {1, 1, 1, 8, 0, 0});
        AscendC::ResetMask();
        V2Sync<AscendC::HardEvent::V_MTE3>();
        V2DmaOut(mat_pat_gm + gm_elem_off, reinterpret_cast<__ubuf__ const half*>(pat_h_t.GetPhyAddr()), tile_elems * 2U);
    } else {
        constexpr uint32_t VAL0_OFF = 131072U;
        constexpr uint32_t OWN0_OFF = 163840U;
        constexpr uint32_t MSK_OFF  = 180224U;
        constexpr uint32_t ONE_OFF  = 182272U;
        constexpr uint32_t ZERO_OFF = 182528U;
        constexpr uint32_t VAL1_OFF = 0U;
        constexpr uint32_t OWN1_OFF = 32768U;
        constexpr uint32_t PAT_OFF  = 65536U;

        auto* tile_u32_p = reinterpret_cast<__ubuf__ uint32_t*>(ub[0].GetPhyAddr());
        const uint32_t s0_cnt   = V2MinU32(8192U, tile_elems);
        const uint32_t s0_al128 = V2AlignUp(s0_cnt, 128U);
        float fz = 0.0f;

        V2UnpackPatU32(reinterpret_cast<__ubuf__ uint32_t*>(ub[VAL0_OFF].GetPhyAddr()), tile_u32_p, 1U, s0_cnt);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        for (uint32_t h = 0U; h < s0_cnt; h += 4096U) {
            const uint32_t hc = V2MinU32(4096U, s0_cnt - h);
            const uint32_t hc_al128 = V2AlignUp(hc, 128U);
            V2UnpackPatU32(reinterpret_cast<__ubuf__ uint32_t*>(ub[OWN0_OFF].GetPhyAddr()), tile_u32_p + h * 2U, 2U, hc);
            AscendC::PipeBarrier<PIPE_V>();
            V2SetMask64();
            vcmpvs_gt(reinterpret_cast<__ubuf__ uint8_t*>(ub[MSK_OFF + (h >> 3U)].GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(ub[OWN0_OFF].GetPhyAddr()), fz, static_cast<uint8_t>(hc_al128 >> 6U), 1, 1, 8, 8);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        V2DmaOut(mat_val_gm + gm_elem_off, reinterpret_cast<__ubuf__ const float*>(ub[VAL0_OFF].GetPhyAddr()), s0_cnt * 4U);

        if (tile_elems > 8192U) {
            const uint32_t s1_cnt   = tile_elems - 8192U;
            const uint32_t s1_al128 = V2AlignUp(s1_cnt, 128U);
            auto* src1_p = tile_u32_p + 16384U;
            V2UnpackPatU32(reinterpret_cast<__ubuf__ uint32_t*>(ub[VAL1_OFF].GetPhyAddr()), src1_p, 1U, s1_cnt);
            V2UnpackPatU32(reinterpret_cast<__ubuf__ uint32_t*>(ub[OWN1_OFF].GetPhyAddr()), src1_p, 2U, s1_cnt);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::PipeBarrier<PIPE_V>();
            V2SetMask64();
            vcmpvs_gt(reinterpret_cast<__ubuf__ uint8_t*>(ub[MSK_OFF + (s0_al128 >> 3U)].GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(ub[OWN1_OFF].GetPhyAddr()), fz, static_cast<uint8_t>(s1_al128 >> 6U), 1, 1, 8, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            V2DmaOut(mat_val_gm + gm_elem_off + 8192U, reinterpret_cast<__ubuf__ const float*>(ub[VAL1_OFF].GetPhyAddr()), s1_cnt * 4U);
        }

        auto one_t  = ub[ONE_OFF].ReinterpretCast<half>();
        auto zero_t = ub[ZERO_OFF].ReinterpretCast<half>();
        auto pat_t  = ub[PAT_OFF].ReinterpretCast<half>();
        V2SetMask64();
        vector_dup(reinterpret_cast<__ubuf__ int32_t*>(one_t.GetPhyAddr()), 0x3C003C00, 1U, 1, 1, 8, 0);
        vector_dup(reinterpret_cast<__ubuf__ int32_t*>(zero_t.GetPhyAddr()), 0, 1U, 1, 1, 8, 0);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Select(pat_t, ub[MSK_OFF].ReinterpretCast<uint8_t>(), one_t, zero_t,
            AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128ULL, static_cast<uint8_t>(tile_al128 >> 7U), {1, 1, 1, 8, 0, 0});
        AscendC::ResetMask();
        V2Sync<AscendC::HardEvent::V_MTE3>();
        V2DmaOut(mat_pat_gm + gm_elem_off, reinterpret_cast<__ubuf__ const half*>(pat_t.GetPhyAddr()), tile_elems * 2U);

        // Zero-pad trailing ND rows [dim_valid .. dim_al) on the last worker
        if (row1 == dim_valid && dim_al > dim_valid) {
            V2Sync<AscendC::HardEvent::MTE3_V>();
            const uint32_t pad_elems = (dim_al - dim_valid) * k_al16;
            const uint32_t z_cap = 8192U;
            V2DupI32(reinterpret_cast<__ubuf__ int32_t*>(ub[0].GetPhyAddr()), 0, V2MinU32(z_cap, pad_elems));
            V2Sync<AscendC::HardEvent::V_MTE3>();
            const uint64_t pad_base = static_cast<uint64_t>(dim_valid) * k_al16;
            for (uint32_t off = 0U; off < pad_elems; off += z_cap) {
                const uint32_t c = V2MinU32(z_cap, pad_elems - off);
                V2DmaOut(mat_val_gm + pad_base + off, reinterpret_cast<__ubuf__ const float*>(ub[0].GetPhyAddr()), c * 4U);
                V2DmaOut(mat_pat_gm + pad_base + off, reinterpret_cast<__ubuf__ const half*>(ub[0].GetPhyAddr()), c * 2U);
            }
        }
    }
}

// =============================================================================
// Stage 2: Raw Level-0 AIC Cube Helpers (Pre-NZ for FP16, ND2NZ for FP32)
// =============================================================================
template <typename IN_T>
__aicore__ inline void V2AicCopyND2NZ(
    const AscendC::LocalTensor<IN_T>& dst_l1,
    __gm__ const IN_T* src_ptr,
    uint32_t height, uint32_t width)
{
    const uint32_t w32 = (sizeof(IN_T) == 2U) ? (width >> 1U) : width;
    AscendC::GlobalTensor<float> src_f32;
    src_f32.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(const_cast<__gm__ IN_T*>(src_ptr)),
        static_cast<uint64_t>(height) * w32);
    AscendC::Nd2NzParams p;
    p.ndNum = 1U;
    p.nValue = static_cast<uint16_t>(height);
    p.dValue = static_cast<uint16_t>(w32);
    p.srcNdMatrixStride = 0U;
    p.srcDValue = static_cast<uint16_t>(w32);
    p.dstNzC0Stride = static_cast<uint16_t>(height);
    p.dstNzNStride = 1U;
    p.dstNzMatrixStride = 0U;
    AscendC::DataCopy(dst_l1.template ReinterpretCast<float>(), src_f32, p);
}

template <typename IN_T, bool IS_ND2NZ>
__aicore__ inline void V2AicMmadL1(
    const AscendC::LocalTensor<float>& l0c,
    const AscendC::LocalTensor<IN_T>& l1_a,
    const AscendC::LocalTensor<IN_T>& l1_b,
    const AscendC::LocalTensor<IN_T>& l0a0,
    const AscendC::LocalTensor<IN_T>& l0a1,
    const AscendC::LocalTensor<IN_T>& l0b0,
    const AscendC::LocalTensor<IN_T>& l0b1,
    uint32_t madM, uint32_t k_len, uint32_t madN, bool init_c)
{
    constexpr uint32_t C0 = 32U / static_cast<uint32_t>(sizeof(IN_T));
    constexpr uint32_t K_STEP = (sizeof(IN_T) == sizeof(float)) ? 64U : 128U;
    constexpr uint32_t FRAC_ELEMS = 16U * C0;
    const uint32_t m_strips = madM >> 4U;
    const uint32_t n_strips = madN >> 4U;
    const uint32_t strip_elems = 16U * k_len;

    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);

    uint32_t step = 0U;
    for (uint32_t k0 = 0U; k0 < k_len; k0 += K_STEP, ++step) {
        const uint32_t k_cur = V2MinU32(K_STEP, k_len - k0);
        const uint32_t k_blks = k_cur / C0;
        const uint32_t buf = step & 1U;
        const event_t ev = (buf == 0U) ? EVENT_ID0 : EVENT_ID1;
        auto& l0a = (buf == 0U) ? l0a0 : l0a1;
        auto& l0b = (buf == 0U) ? l0b0 : l0b1;

        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev);

        AscendC::LoadData2DParams pa;
        pa.startIndex  = 0U;
        pa.repeatTimes = static_cast<uint8_t>(k_blks);
        pa.srcStride   = IS_ND2NZ ? static_cast<uint16_t>(m_strips) : static_cast<uint16_t>(1U);
        pa.sid         = 0U;
        pa.dstGap      = 0U;
        pa.ifTranspose = false;
        pa.addrMode    = 0U;
        const uint32_t l0a_m_stride = 16U * k_cur;
        if constexpr (IS_ND2NZ) {
            const uint32_t a_k_off = k0 * madM;
            for (uint32_t m1 = 0U; m1 < m_strips; ++m1) {
                AscendC::LoadData(l0a[m1 * l0a_m_stride], l1_a[a_k_off + m1 * FRAC_ELEMS], pa);
            }
            AscendC::LoadData2DParams pb;
            pb.startIndex  = 0U;
            pb.repeatTimes = static_cast<uint8_t>(k_blks * n_strips);
            pb.srcStride   = 1U;
            pb.sid         = 0U;
            pb.dstGap      = 0U;
            pb.ifTranspose = false;
            pb.addrMode    = 0U;
            AscendC::LoadData(l0b, l1_b[k0 * madN], pb);
        } else {
            const uint32_t k_elem_off = k0 * 16U;
            for (uint32_t m1 = 0U; m1 < m_strips; ++m1) {
                AscendC::LoadData(l0a[m1 * l0a_m_stride], l1_a[m1 * strip_elems + k_elem_off], pa);
            }
            AscendC::LoadData2DParams pb;
            pb.startIndex  = 0U;
            pb.repeatTimes = static_cast<uint8_t>(k_blks);
            pb.srcStride   = 1U;
            pb.sid         = 0U;
            pb.dstGap      = static_cast<uint16_t>(n_strips - 1U);
            pb.ifTranspose = false;
            pb.addrMode    = 0U;
            for (uint32_t n1 = 0U; n1 < n_strips; ++n1) {
                AscendC::LoadData(l0b[n1 * FRAC_ELEMS], l1_b[n1 * strip_elems + k_elem_off], pb);
            }
        }

        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(ev);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(ev);

        AscendC::MmadParams mp;
        mp.m = static_cast<uint16_t>(madM);
        mp.n = static_cast<uint16_t>(madN);
        mp.k = static_cast<uint16_t>(k_cur);
        mp.cmatrixInitVal = init_c && (k0 == 0U);
        mp.cmatrixSource  = false;
        mp.isBias         = false;
        mp.unitFlag       = 0U;
        mp.kDirectionAlign = false;
        AscendC::Mmad(l0c, l0a, l0b, mp);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ev);
    }
}

// =============================================================================
// Top-Level Cube v11 Entry Point (c_pat-First AIC-AIV Overlap!)
// =============================================================================
template <typename DT_VAL>
__aicore__ inline bool RunCubeV2Kernel(
    __gm__ const int64_t* rowA_gm, __gm__ const int64_t* colA_gm, __gm__ const DT_VAL* valA_gm,
    __gm__ const int64_t* rowB_gm, __gm__ const int64_t* colB_gm, __gm__ const DT_VAL* valB_gm,
    __gm__ int64_t* out_row_gm, __gm__ int64_t* out_col_gm, __gm__ DT_VAL* out_val_gm,
    uint64_t M_u64, uint64_t K_u64, uint64_t N_u64,
    uint64_t E1_u64, uint64_t E2_u64, uint64_t U_u64,
    uint32_t cores, uint32_t n_pad, uint32_t /*b_mask_row_bytes*/,
    uint32_t tile_m, uint32_t tile_n, uint32_t split_rows, uint32_t packed_arg)
{
    constexpr bool IS_FP32 = (sizeof(DT_VAL) == sizeof(float));
    const uint32_t M = static_cast<uint32_t>(M_u64);
    const uint32_t K = static_cast<uint32_t>(K_u64);
    const uint32_t N = static_cast<uint32_t>(N_u64);
    const uint32_t m_al16 = V2AlignUp(M, 16U);
    const uint32_t k_al16 = V2AlignUp(K, 16U);
    const uint32_t aic_cores = cores >> 1U;

    __gm__ uint8_t* idx_u8 = reinterpret_cast<__gm__ uint8_t*>(out_row_gm);
    __gm__ uint8_t* val_u8 = reinterpret_cast<__gm__ uint8_t*>(out_val_gm);

    const uint64_t a_val_b = V2AlignUp64(static_cast<uint64_t>(m_al16) * k_al16 * sizeof(DT_VAL), 256ULL);
    const uint64_t b_val_b = V2AlignUp64(static_cast<uint64_t>(n_pad)  * k_al16 * sizeof(DT_VAL), 256ULL);
    const uint64_t a_pat_b = V2AlignUp64(static_cast<uint64_t>(m_al16) * k_al16 * 2ULL, 256ULL);
    const uint64_t b_pat_b = V2AlignUp64(static_cast<uint64_t>(n_pad)  * k_al16 * 2ULL, 256ULL);
    const uint64_t c_val_b = V2AlignUp64(static_cast<uint64_t>(m_al16) * n_pad  * sizeof(DT_VAL), 256ULL);

    __gm__ DT_VAL* a_val_gm = reinterpret_cast<__gm__ DT_VAL*>(idx_u8);
    __gm__ DT_VAL* b_val_gm = reinterpret_cast<__gm__ DT_VAL*>(idx_u8 + a_val_b);
    __gm__ half*   a_pat_gm = nullptr;
    __gm__ half*   b_pat_gm = nullptr;
    __gm__ DT_VAL* c_val_gm = nullptr;
    __gm__ half*   c_pat_hi_gm = nullptr;
    __gm__ half*   c_pat_lo_gm = nullptr;
    uint64_t s1a_scratch_off = 0ULL;

    if constexpr (IS_FP32) {
        b_pat_gm    = reinterpret_cast<__gm__ half*>(idx_u8 + a_val_b + b_val_b);
        c_val_gm    = reinterpret_cast<__gm__ DT_VAL*>(idx_u8 + a_val_b + b_val_b + b_pat_b);
        c_pat_lo_gm = reinterpret_cast<__gm__ half*>(idx_u8 + a_val_b + b_val_b + b_pat_b + c_val_b);
        a_pat_gm    = reinterpret_cast<__gm__ half*>(val_u8);
        c_pat_hi_gm = reinterpret_cast<__gm__ half*>(val_u8 + a_pat_b);
        s1a_scratch_off = a_val_b + b_val_b + b_pat_b;
    } else {
        a_pat_gm    = reinterpret_cast<__gm__ half*>(idx_u8 + a_val_b + b_val_b);
        b_pat_gm    = reinterpret_cast<__gm__ half*>(idx_u8 + a_val_b + b_val_b + a_pat_b);
        c_val_gm    = reinterpret_cast<__gm__ DT_VAL*>(idx_u8 + a_val_b + b_val_b + a_pat_b + b_pat_b);
        c_pat_hi_gm = reinterpret_cast<__gm__ half*>(idx_u8 + a_val_b + b_val_b + a_pat_b + b_pat_b + c_val_b);
        c_pat_lo_gm = c_pat_hi_gm;
        s1a_scratch_off = a_val_b + b_val_b + a_pat_b + b_pat_b;
    }

    // =========================================================================
    // AIC SIDE: c_pat FIRST -> Flag 7U/8U wakes Stage 3A -> c_val OVERLAPPED!
    // =========================================================================
    if ASCEND_IS_AIC {
        const uint32_t aic = static_cast<uint32_t>(AscendC::GetBlockIdx());
        if (aic >= aic_cores) return true;
        AscendC::InitSocState();
        if constexpr (IS_FP32) {
            AscendC::SetHF32Mode(false);
        }

        AscendC::CrossCoreWaitFlag(4U);
        AscendC::CrossCoreSetFlag<0x0, PIPE_FIX>(5U);
        AscendC::CrossCoreWaitFlag(5U);
        V2Sync<AscendC::HardEvent::S_MTE2>();

        const uint32_t grid_n = (n_pad + tile_n - 1U) / tile_n;
        const uint32_t m_blk  = aic / grid_n;
        const uint32_t n_blk  = aic % grid_n;
        const uint32_t m0     = m_blk * tile_m;
        const uint32_t n0     = n_blk * tile_n;
        const uint32_t madM   = (m0 < m_al16) ? V2MinU32(tile_m, m_al16 - m0) : 0U;
        const uint32_t madN   = (n0 < n_pad)  ? V2MinU32(tile_n, n_pad - n0) : 0U;

        const uint32_t a_val_elems = madM * k_al16;
        const uint32_t b_val_elems = madN * k_al16;
        const uint32_t a_pat_elems = madM * k_al16;
        const uint32_t b_pat_elems = madN * k_al16;
        const uint32_t l1_a_val_b  = V2AlignUp32(a_val_elems * static_cast<uint32_t>(sizeof(DT_VAL)));
        const uint32_t l1_b_val_b  = V2AlignUp32(b_val_elems * static_cast<uint32_t>(sizeof(DT_VAL)));
        const uint32_t l1_a_pat_b  = V2AlignUp32(a_pat_elems * 2U);

        AscendC::LocalTensor<DT_VAL> l1_a_val(AscendC::TPosition::A1, 0U, a_val_elems);
        AscendC::LocalTensor<DT_VAL> l1_b_val(AscendC::TPosition::B1, l1_a_val_b, b_val_elems);
        const uint32_t pat_l1_base = IS_FP32 ? 0U : (l1_a_val_b + l1_b_val_b);
        AscendC::LocalTensor<half>   l1_a_pat(AscendC::TPosition::A1, pat_l1_base, a_pat_elems);
        AscendC::LocalTensor<half>   l1_b_pat(AscendC::TPosition::B1, pat_l1_base + l1_a_pat_b, b_pat_elems);

        AscendC::LocalTensor<DT_VAL> l0a0_v(AscendC::TPosition::A2, 0U, 32768U / sizeof(DT_VAL));
        AscendC::LocalTensor<DT_VAL> l0a1_v(AscendC::TPosition::A2, 32768U, 32768U / sizeof(DT_VAL));
        AscendC::LocalTensor<DT_VAL> l0b0_v(AscendC::TPosition::B2, 0U, 32768U / sizeof(DT_VAL));
        AscendC::LocalTensor<DT_VAL> l0b1_v(AscendC::TPosition::B2, 32768U, 32768U / sizeof(DT_VAL));
        AscendC::LocalTensor<half>   l0a0_p(AscendC::TPosition::A2, 0U, 16384U);
        AscendC::LocalTensor<half>   l0a1_p(AscendC::TPosition::A2, 32768U, 16384U);
        AscendC::LocalTensor<half>   l0b0_p(AscendC::TPosition::B2, 0U, 16384U);
        AscendC::LocalTensor<half>   l0b1_p(AscendC::TPosition::B2, 32768U, 16384U);
        AscendC::LocalTensor<float>  l0c_val(AscendC::TPosition::CO1, 0U, 16384U);
        AscendC::LocalTensor<float>  l0c_pat(AscendC::TPosition::CO1, 65536U, 16384U);

        AscendC::GlobalTensor<DT_VAL> c_val_gt;
        AscendC::GlobalTensor<half>   c_pat_gt;
        AscendC::FixpipeParamsV220 fp_val;
        fp_val.nSize = static_cast<uint16_t>(madN);
        fp_val.mSize = static_cast<uint16_t>(madM);
        fp_val.srcStride = static_cast<uint16_t>(madM);
        fp_val.dstStride = n_pad;
        fp_val.quantPre  = IS_FP32 ? QuantMode_t::NoQuant : QuantMode_t::F322F16;
        fp_val.ndNum = 1U;
        fp_val.srcNdStride = 0U;
        fp_val.dstNdStride = 0U;
        fp_val.reluEn = false;
        fp_val.unitFlag = 0U;
        fp_val.isChannelSplit = false;
        AscendC::FixpipeParamsV220 fp_pat = fp_val;
        fp_pat.quantPre = QuantMode_t::F322F16;

        if constexpr (IS_FP32) {
            // FP32 PART 1: Compute c_pat + pull a_val/b_val into L1 -> wake Stage 3A!
            if (madM > 0U && madN > 0U) {
                c_val_gt.SetGlobalBuffer(c_val_gm + static_cast<uint64_t>(m0) * n_pad + n0, static_cast<uint64_t>(madM) * n_pad);
                const bool in_hi = (m0 < split_rows);
                const uint32_t pat_r0 = in_hi ? m0 : (m0 - split_rows);
                __gm__ half* seg_gm = in_hi ? c_pat_hi_gm : c_pat_lo_gm;
                c_pat_gt.SetGlobalBuffer(seg_gm + static_cast<uint64_t>(pat_r0) * n_pad + n0, static_cast<uint64_t>(madM) * n_pad);

                __gm__ const float* a_val_p = a_val_gm + static_cast<uint64_t>(m0) * k_al16;
                __gm__ const float* b_val_p = b_val_gm + static_cast<uint64_t>(n0) * k_al16;
                __gm__ const half*  a_pat_p = a_pat_gm + static_cast<uint64_t>(m0) * k_al16;
                __gm__ const half*  b_pat_p = b_pat_gm + static_cast<uint64_t>(n0) * k_al16;

                V2AicCopyND2NZ<half>(l1_a_pat, a_pat_p, madM, k_al16);
                V2AicCopyND2NZ<half>(l1_b_pat, b_pat_p, madN, k_al16);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
                V2AicMmadL1<half, true>(l0c_pat, l1_a_pat, l1_b_pat, l0a0_p, l0a1_p, l0b0_p, l0b1_p, madM, k_al16, madN, true);
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);

                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
                V2AicCopyND2NZ<float>(l1_a_val, a_val_p, madM, k_al16);
                V2AicCopyND2NZ<float>(l1_b_val, b_val_p, madN, k_al16);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID1);

                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                AscendC::Fixpipe<half, float, AscendC::CFG_ROW_MAJOR>(c_pat_gt, l0c_pat, fp_pat);
                V2Sync<AscendC::HardEvent::MTE2_S>();
            }
            AscendC::CrossCoreSetFlag<0x0, PIPE_FIX>(7U);
            AscendC::CrossCoreWaitFlag(7U);
            V2Sync<AscendC::HardEvent::S_MTE3>();
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(8U);

            // FP32 PART 2: Compute c_val 100% OVERLAPPED with AIV Stage 3A!
            if (madM > 0U && madN > 0U) {
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID1);
                V2AicMmadL1<float, true>(l0c_val, l1_a_val, l1_b_val, l0a0_v, l0a1_v, l0b0_v, l0b1_v, madM, k_al16, madN, true);
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
                AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(c_val_gt, l0c_val, fp_val);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
            }
            AscendC::CrossCoreSetFlag<0x0, PIPE_FIX>(6U);
            AscendC::CrossCoreWaitFlag(6U);
            V2Sync<AscendC::HardEvent::S_MTE3>();
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(3U);
        } else {
            // FP16: Single-Shot Pre-NZ Cube (1.88 us aic_mte2, 1.91 us total mac -> 1 single AIC->AIV sync!)
            if (madM > 0U && madN > 0U) {
                c_val_gt.SetGlobalBuffer(c_val_gm + static_cast<uint64_t>(m0) * n_pad + n0, static_cast<uint64_t>(madM) * n_pad);
                c_pat_gt.SetGlobalBuffer(c_pat_hi_gm + static_cast<uint64_t>(m0) * n_pad + n0, static_cast<uint64_t>(madM) * n_pad);
                AscendC::GlobalTensor<half> a_val_gt, b_val_gt, a_pat_gt, b_pat_gt;
                a_val_gt.SetGlobalBuffer(a_val_gm + static_cast<uint64_t>(m0) * k_al16, a_val_elems);
                b_val_gt.SetGlobalBuffer(b_val_gm + static_cast<uint64_t>(n0) * k_al16, b_val_elems);
                a_pat_gt.SetGlobalBuffer(a_pat_gm + static_cast<uint64_t>(m0) * k_al16, a_pat_elems);
                b_pat_gt.SetGlobalBuffer(b_pat_gm + static_cast<uint64_t>(n0) * k_al16, b_pat_elems);

                AscendC::DataCopy(l1_a_val, a_val_gt, a_val_elems);
                AscendC::DataCopy(l1_b_val, b_val_gt, b_val_elems);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);

                AscendC::DataCopy(l1_a_pat, a_pat_gt, a_pat_elems);
                AscendC::DataCopy(l1_b_pat, b_pat_gt, b_pat_elems);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID1);

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
                V2AicMmadL1<half, false>(l0c_val, l1_a_val, l1_b_val, l0a0_v, l0a1_v, l0b0_v, l0b1_v, madM, k_al16, madN, true);
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                AscendC::Fixpipe<half, float, AscendC::CFG_ROW_MAJOR>(c_val_gt, l0c_val, fp_val);

                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID1);
                V2AicMmadL1<half, false>(l0c_pat, l1_a_pat, l1_b_pat, l0a0_p, l0a1_p, l0b0_p, l0b1_p, madM, k_al16, madN, true);
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
                AscendC::Fixpipe<half, float, AscendC::CFG_ROW_MAJOR>(c_pat_gt, l0c_pat, fp_pat);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
            }
            AscendC::CrossCoreSetFlag<0x0, PIPE_FIX>(7U);
            AscendC::CrossCoreWaitFlag(7U);
            V2Sync<AscendC::HardEvent::S_MTE3>();
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(8U);
        }
        return true;
    }

    // =========================================================================
    // AIV SIDE
    // =========================================================================
    if ASCEND_IS_AIV {
        const uint32_t core = static_cast<uint32_t>(AscendC::GetBlockIdx());
        AscendC::InitSocState();
        AscendC::LocalTensor<uint8_t> ub(AscendC::TPosition::VECCALC, 0U, V2_UB_BYTES);

        const uint32_t arg0    = packed_arg & 0xFFU;
        const uint32_t arg1    = (packed_arg >> 8U) & 0xFFU;
        const uint32_t p_num_a = (packed_arg >> 16U) & 0xFFU;
        const uint32_t p_num_b = (packed_arg >> 24U) & 0xFFU;

        const uint64_t e1_al64 = V2AlignUp64(E1_u64, 64ULL);
        const uint64_t e2_al64 = V2AlignUp64(E2_u64, 64ULL);
        uint64_t so = s1a_scratch_off;
        __gm__ float*  a_key_gm    = reinterpret_cast<__gm__ float*>(idx_u8 + so);  so += V2AlignUp64(e1_al64 * 4ULL, 256ULL);
        __gm__ DT_VAL* a_val_l2_gm = reinterpret_cast<__gm__ DT_VAL*>(idx_u8 + so); so += V2AlignUp64(e1_al64 * sizeof(DT_VAL), 256ULL);
        __gm__ float*  b_key_gm    = reinterpret_cast<__gm__ float*>(idx_u8 + so);  so += V2AlignUp64(e2_al64 * 4ULL, 256ULL);
        __gm__ DT_VAL* b_val_l2_gm = reinterpret_cast<__gm__ DT_VAL*>(idx_u8 + so);

        const uint64_t tail_counts_off = (2ULL * U_u64 * sizeof(int64_t) - 2048ULL) & ~63ULL;
        __gm__ uint32_t* core_counts_gm = reinterpret_cast<__gm__ uint32_t*>(idx_u8 + tail_counts_off);

        // Compute per-core Stage 1B assignment (ND for FP32, Pre-NZ for FP16)
        bool is_a_worker = false, is_b_worker = false;
        uint32_t p0_r0 = 0U, p0_r1 = 0U, p0_klo = 0U, p0_khi = 0U;
        uint32_t p1_r0 = 0U, p1_r1 = 0U, p1_klo = 0U, p1_khi = 0U;
        uint32_t n_parts = 0U;
        if constexpr (IS_FP32) {
            const uint32_t a_workers = arg0, b_workers = arg1;
            is_a_worker = (core < a_workers);
            is_b_worker = (!is_a_worker) && (core < a_workers + b_workers);
            if (is_a_worker || is_b_worker) {
                const uint32_t w_id  = is_a_worker ? core : (core - a_workers);
                const uint32_t w_cnt = is_a_worker ? a_workers : b_workers;
                const uint32_t w_dim = is_a_worker ? M : N;
                const uint32_t r0 = (w_dim * w_id) / w_cnt;
                const uint32_t r1 = (w_dim * (w_id + 1U)) / w_cnt;
                const uint32_t max_rc = 16384U / k_al16;
                if (r1 > r0) {
                    if ((r1 - r0) > max_rc) {
                        const uint32_t rm = r0 + ((r1 - r0) >> 1U);
                        p0_r0 = r0; p0_r1 = rm; p0_klo = r0 * k_al16; p0_khi = rm * k_al16;
                        p1_r0 = rm; p1_r1 = r1; p1_klo = rm * k_al16; p1_khi = r1 * k_al16;
                        n_parts = 2U;
                    } else {
                        p0_r0 = r0; p0_r1 = r1; p0_klo = r0 * k_al16; p0_khi = r1 * k_al16;
                        n_parts = 1U;
                    }
                }
            }
        } else {
            const uint32_t br_a = 1U << arg0, br_b = 1U << arg1;
            const uint32_t nb_a = (m_al16 + br_a - 1U) / br_a;
            const uint32_t nb_b = (n_pad  + br_b - 1U) / br_b;
            const bool pack_a_2x = (nb_a + nb_b > cores);
            const uint32_t a_workers = pack_a_2x ? ((nb_a + 1U) >> 1U) : nb_a;
            is_a_worker = (core < a_workers);
            is_b_worker = (!is_a_worker) && (core < a_workers + nb_b);
            if (is_a_worker || is_b_worker) {
                const uint32_t b0 = is_a_worker ? (pack_a_2x ? (core * 2U) : core) : (core - a_workers);
                const uint32_t b1 = is_a_worker ? V2MinU32(nb_a, pack_a_2x ? (core * 2U + 2U) : (core + 1U)) : (b0 + 1U);
                const uint32_t br = is_a_worker ? br_a : br_b;
                const uint32_t lim = is_a_worker ? m_al16 : n_pad;
                if (b0 < b1) {
                    p0_r0 = b0 * br; p0_r1 = V2MinU32(lim, p0_r0 + br);
                    p0_klo = b0 << V2_NZ_SHIFT; p0_khi = (b0 + 1U) << V2_NZ_SHIFT;
                    n_parts = 1U;
                    if (b0 + 1U < b1) {
                        p1_r0 = (b0 + 1U) * br; p1_r1 = V2MinU32(lim, p1_r0 + br);
                        p1_klo = (b0 + 1U) << V2_NZ_SHIFT; p1_khi = (b0 + 2U) << V2_NZ_SHIFT;
                        n_parts = 2U;
                    }
                }
            }
        }

        // STAGE 1A: 20 EVEN AIVs Cold-HBM Prepack + Split-Phase Tile-Zero behind Flag 1U!
        bool tile_pre_zeroed = false;
        const uint32_t even_idx = core >> 1U;
        if ((core & 1U) == 0U && even_idx < p_num_a + p_num_b) {
            const bool prod_b = (even_idx >= p_num_a);
            const uint32_t p_id = prod_b ? (even_idx - p_num_a) : even_idx;
            V2Stage1APrepackSide<DT_VAL>(ub,
                prod_b ? colB_gm : rowA_gm,
                prod_b ? rowB_gm : colA_gm,
                prod_b ? valB_gm : valA_gm,
                prod_b ? b_key_gm : a_key_gm,
                prod_b ? b_val_l2_gm : a_val_l2_gm,
                prod_b ? E2_u64 : E1_u64,
                prod_b ? N : M, K, k_al16,
                prod_b ? arg1 : arg0,
                p_id, prod_b ? p_num_b : p_num_a);
            AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(1U);
            V2Sync<AscendC::HardEvent::MTE3_V>();
        } else {
            AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(1U);
        }
        // ALL 40 cores zero their Stage 1B tile BEHIND Flag 1U propagation (0.00 us stall!)
        if (n_parts > 0U && p0_r0 < p0_r1) {
            const uint32_t te_al = V2AlignUp((p0_r1 - p0_r0) * k_al16, 128U);
            const uint32_t zb = V2AlignUp32(te_al * (IS_FP32 ? 8U : 4U));
            V2DupI32(reinterpret_cast<__ubuf__ int32_t*>(ub[0].GetPhyAddr()), 0, zb >> 2U);
            V2Sync<AscendC::HardEvent::V_S>();
            tile_pre_zeroed = true;
        }
        AscendC::CrossCoreWaitFlag(1U);
        V2Sync<AscendC::HardEvent::S_MTE2>();
        V2Sync<AscendC::HardEvent::V_MTE2>();

        // STAGE 1B: 1 Call Site Build Slice!
        if (n_parts > 0U) {
            __gm__ const float* kf_gm   = is_a_worker ? a_key_gm : b_key_gm;
            __gm__ const DT_VAL* vl_gm  = is_a_worker ? a_val_l2_gm : b_val_l2_gm;
            __gm__ DT_VAL* mv_gm        = is_a_worker ? a_val_gm : b_val_gm;
            __gm__ half* mp_gm          = is_a_worker ? a_pat_gm : b_pat_gm;
            const uint64_t tot_e        = is_a_worker ? E1_u64 : E2_u64;
            const uint32_t w_dim        = is_a_worker ? M : N;
            const uint32_t dim_al       = is_a_worker ? m_al16 : n_pad;
            for (uint32_t sp = 0U; sp < n_parts; ++sp) {
                if (sp > 0U) { V2Sync<AscendC::HardEvent::MTE3_V>(); V2Sync<AscendC::HardEvent::MTE3_MTE2>(); }
                V2Stage1BBuildSlice<DT_VAL>(ub, kf_gm, vl_gm, mv_gm, mp_gm, tot_e,
                    (sp == 0U) ? p0_r0 : p1_r0, (sp == 0U) ? p0_r1 : p1_r1,
                    (sp == 0U) ? p0_klo : p1_klo, (sp == 0U) ? p0_khi : p1_khi,
                    w_dim, dim_al, k_al16, core + sp, tile_pre_zeroed && (sp == 0U));
            }
        }

        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(4U);

        // 20 ODD AIVs drain mode-2 AIC->AIV signal(s) and fire 10U/2U!
        if ((core & 1U) != 0U) {
            AscendC::CrossCoreWaitFlag(8U);
            AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(10U);
            AscendC::CrossCoreSetFlag<0x0, PIPE_MTE2>(2U);
            if constexpr (IS_FP32) {
                AscendC::CrossCoreWaitFlag(3U);
            }
            V2Sync<AscendC::HardEvent::MTE3_S>();
            return true;
        }

        // =====================================================================
        // 20 EVEN AIVs:
        //   - FP32: c_pat-First Overlapped Stage 3A + Both-Halves DualLoad Stage 3B!
        //   - FP16: Single-Shot Stage 3 (lean 12.4 KB, 1 AIC->AIV sync!)
        // =====================================================================
        const uint32_t s3_cores  = aic_cores;
        const uint32_t e_id      = core >> 1U;
        const uint32_t row_begin = (e_id < s3_cores) ? static_cast<uint32_t>((M_u64 * e_id) / s3_cores) : M;
        const uint32_t row_end   = (e_id < s3_cores) ? static_cast<uint32_t>((M_u64 * (e_id + 1ULL)) / s3_cores) : M;
        const uint32_t my_rows   = row_end - row_begin;
        const uint32_t r_h0      = my_rows >> 1U;
        const uint32_t r_h1      = my_rows - r_h0;
        const uint32_t max_hr    = V2MaxU32(r_h0, r_h1);
        const uint32_t h_slots_m = max_hr * n_pad;
        const uint32_t h_al128   = V2AlignUp(V2MaxU32(h_slots_m, 128U), 128U);
        const uint32_t tot_al64  = V2AlignUp(V2MaxU32(my_rows * n_pad, 64U), 64U) + 32U;

        const uint32_t comp_val_b   = V2AlignUp32(tot_al64 * static_cast<uint32_t>(sizeof(DT_VAL)));
        const uint32_t comp_rc_off  = comp_val_b;
        const uint32_t comp_rc_b    = V2AlignUp32(tot_al64 * 4U);
        const uint32_t phase_base   = comp_rc_off + comp_rc_b;

        constexpr uint32_t WCH      = 3072U;
        const uint32_t w0_i64_off   = phase_base;
        const uint32_t w1_i64_off   = w0_i64_off + WCH * 8U;
        const uint32_t tmp_i32_off  = w1_i64_off + WCH * 8U;

        if constexpr (!IS_FP32) {
            const uint32_t c_val_h_off  = phase_base;
            const uint32_t c_val_h_b    = V2AlignUp32(h_al128 * 2U);
            const uint32_t c_pat_h_off  = c_val_h_off + c_val_h_b;
            const uint32_t c_pat_h_b    = V2AlignUp32(h_al128 * 2U);
            const uint32_t grid_rc_off  = c_pat_h_off + c_pat_h_b;
            const uint32_t grid_rc_b    = V2AlignUp32(h_al128 * 4U);
            const uint32_t c_mask_off   = grid_rc_off + grid_rc_b;
            const uint32_t phase_a_end  = c_mask_off + V2AlignUp32(h_al128 >> 3U);
            const uint32_t phase_b_end  = tmp_i32_off + WCH * 4U;

            const uint32_t ctrl_base     = V2MaxU32(phase_a_end, phase_b_end);
            const uint32_t counts_ub_off = ctrl_base;
            const uint32_t counts_ub_b   = V2AlignUp32(s3_cores * 32U);
            const uint32_t mf_off        = counts_ub_off + counts_ub_b;
            const uint32_t tail_min_off  = mf_off + 256U;
            const uint32_t tail_elem_b   = 10U;
            const uint32_t eff_fill_cap  = V2MinU32(1536U, ((V2_UB_BYTES - tail_min_off) / tail_elem_b) & ~63U);
            const uint32_t tail_buf_off  = V2_UB_BYTES - V2AlignUp32(eff_fill_cap * tail_elem_b);

            auto* grid_rc_p = reinterpret_cast<__ubuf__ int32_t*>(ub[grid_rc_off].GetPhyAddr());
            auto* comp_rc_p = reinterpret_cast<__ubuf__ uint32_t*>(ub[comp_rc_off].GetPhyAddr());
            auto* mf_u32_p  = reinterpret_cast<__ubuf__ uint32_t*>(ub[mf_off].GetPhyAddr());
            auto* tmp_u32_p = reinterpret_cast<__ubuf__ uint32_t*>(ub[tmp_i32_off].GetPhyAddr());
            auto* tmp_i32_p = reinterpret_cast<__ubuf__ int32_t*>(tmp_u32_p);

            V2Sync<AscendC::HardEvent::MTE3_V>();
            if (max_hr > 0U) V2BuildRCGrid(grid_rc_p, row_begin, max_hr, n_pad);
            V2DupI32(reinterpret_cast<__ubuf__ int32_t*>(mf_u32_p), static_cast<int32_t>(0x0000FFFF), 64U);
            V2DupI32(reinterpret_cast<__ubuf__ int32_t*>(ub[tail_buf_off].GetPhyAddr()), static_cast<int32_t>(-1), eff_fill_cap * 2U);
            V2DupI32(reinterpret_cast<__ubuf__ int32_t*>(ub[tail_buf_off + eff_fill_cap * 8U].GetPhyAddr()), 0, eff_fill_cap >> 1U);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::CrossCoreWaitFlag(8U);
            V2Sync<AscendC::HardEvent::S_MTE2>();
            V2Sync<AscendC::HardEvent::V_MTE2>();

            uint32_t cnt0 = 0U, cnt1 = 0U, cnt0_al = 0U;
            for (uint32_t hi = 0U; hi < 2U; ++hi) {
                const uint32_t hr0 = (hi == 0U) ? row_begin : (row_begin + r_h0);
                const uint32_t hn  = (hi == 0U) ? r_h0 : r_h1;
                if (hn == 0U) continue;
                const uint32_t h_slots    = hn * n_pad;
                const uint32_t h_sl_al128 = V2AlignUp(h_slots, 128U);
                if (hi == 1U) V2Sync<AscendC::HardEvent::V_MTE2>();
                V2DmaIn(reinterpret_cast<__ubuf__ half*>(ub[c_val_h_off].GetPhyAddr()),
                    c_val_gm + static_cast<uint64_t>(hr0) * n_pad, h_slots * 2U);
                V2DmaIn(reinterpret_cast<__ubuf__ half*>(ub[c_pat_h_off].GetPhyAddr()),
                    c_pat_hi_gm + static_cast<uint64_t>(hr0) * n_pad, h_slots * 2U);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                if (hi == 1U && r_h0 > 0U) V2AddsI32(grid_rc_p, grid_rc_p, static_cast<int32_t>(r_h0 << 16U), h_sl_al128);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                V2SetMask128();
                half h_half = static_cast<half>(0.5f);
                vcmpvs_gt(reinterpret_cast<__ubuf__ uint8_t*>(ub[c_mask_off].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ half*>(ub[c_pat_h_off].GetPhyAddr()),
                    h_half, static_cast<uint8_t>(h_sl_al128 >> 7U), 1, 1, 8, 8);
                AscendC::PipeBarrier<PIPE_V>();
                const uint32_t dst_e = (hi == 0U) ? 0U : cnt0_al;
                V2ReduceU16NoCnt(reinterpret_cast<__ubuf__ uint16_t*>(ub[dst_e * 2U].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ uint16_t*>(ub[c_val_h_off].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ uint16_t*>(ub[c_mask_off].GetPhyAddr()), h_slots);
                V2ReduceU32NoCnt(comp_rc_p + dst_e, reinterpret_cast<__ubuf__ uint32_t*>(grid_rc_p),
                    reinterpret_cast<__ubuf__ uint32_t*>(ub[c_mask_off].GetPhyAddr()), h_slots);
                V2Sync<AscendC::HardEvent::V_S>();
                const uint32_t c_got = static_cast<uint32_t>(AscendC::AscendCUtils::GetRsvdCnt());
                if (hi == 0U) { cnt0 = c_got; cnt0_al = V2AlignUp(c_got, 16U); }
                else { cnt1 = c_got; }
            }
            const uint32_t my_cnt = cnt0 + cnt1;

            if (e_id < s3_cores) {
                auto* sc_p = reinterpret_cast<__ubuf__ uint32_t*>(ub[counts_ub_off].GetPhyAddr());
                sc_p[0] = my_cnt;
                V2Sync<AscendC::HardEvent::S_MTE3>();
                V2DmaOut(core_counts_gm + e_id * 8U, sc_p, 32U);
            }
            AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(10U);
            const uint32_t pre0_c = V2MinU32(WCH, cnt0);
            if (pre0_c > 0U) {
                V2SetMask64();
                vshr(tmp_u32_p, comp_rc_p, 16U, static_cast<uint8_t>(V2AlignUp(pre0_c, 64U) >> 6U), 1, 1, 8, 8, false);
                AscendC::PipeBarrier<PIPE_V>();
                V2SetMask32();
                vconv_s322s64(reinterpret_cast<__ubuf__ int64_t*>(ub[w0_i64_off].GetPhyAddr()),
                    tmp_i32_p, static_cast<uint8_t>(V2AlignUp(pre0_c, 32U) >> 5U), 1, 1, 8, 4);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::CrossCoreWaitFlag(10U);
            V2Sync<AscendC::HardEvent::MTE3_MTE2>();
            V2Sync<AscendC::HardEvent::S_MTE2>();
            auto* counts_p = reinterpret_cast<__ubuf__ uint32_t*>(ub[counts_ub_off].GetPhyAddr());
            V2DmaIn(counts_p, core_counts_gm, s3_cores * 32U);
            AscendC::CrossCoreSetFlag<0x0, PIPE_MTE2>(2U);
            V2Sync<AscendC::HardEvent::MTE2_S>();

            uint64_t my_start = 0ULL, total_e3 = 0ULL;
            for (uint32_t c = 0U; c < s3_cores; ++c) {
                const uint32_t cnt_c = counts_p[c * 8U];
                if (c < e_id) my_start += cnt_c;
                total_e3 += cnt_c;
            }
            const bool safe_split_tail = (U_u64 >= 512ULL) && (total_e3 + 512ULL <= U_u64);
            if (!safe_split_tail) { AscendC::CrossCoreWaitFlag(2U); V2Sync<AscendC::HardEvent::S_MTE3>(); }

            if (my_cnt > 0U) {
                V2Sync<AscendC::HardEvent::V_MTE3>();
                if (cnt0 > 0U) V2StoreGm(out_val_gm + my_start, reinterpret_cast<__ubuf__ const half*>(ub[0].GetPhyAddr()), cnt0);
                if (cnt1 > 0U) V2StoreGm(out_val_gm + my_start + cnt0, reinterpret_cast<__ubuf__ const half*>(ub[cnt0_al * 2U].GetPhyAddr()), cnt1);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                uint32_t wi = 0U;
                if (pre0_c > 0U) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    V2StoreGm(out_row_gm + my_start, reinterpret_cast<__ubuf__ const int64_t*>(ub[w0_i64_off].GetPhyAddr()), pre0_c);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    wi = 1U;
                }
                for (uint32_t pass = 0U; pass < 2U; ++pass) {
                    __gm__ int64_t* dst_base = (pass == 0U) ? out_row_gm : out_col_gm;
                    for (uint32_t hi = 0U; hi < 2U; ++hi) {
                        const uint32_t hc    = (hi == 0U) ? cnt0 : cnt1;
                        const uint32_t src_b = (hi == 0U) ? 0U : cnt0_al;
                        const uint64_t gm_b  = my_start + ((hi == 0U) ? 0ULL : static_cast<uint64_t>(cnt0));
                        const uint32_t off0  = (pass == 0U && hi == 0U) ? pre0_c : 0U;
                        for (uint32_t off = off0; off < hc; off += WCH, ++wi) {
                            const uint32_t ch   = V2MinU32(WCH, hc - off);
                            const uint32_t ch64 = V2AlignUp(ch, 64U);
                            const uint8_t rep64 = static_cast<uint8_t>(ch64 >> 6U);
                            const uint8_t rep32 = static_cast<uint8_t>(V2AlignUp(ch, 32U) >> 5U);
                            const event_t ev    = ((wi & 1U) == 0U) ? EVENT_ID0 : EVENT_ID1;
                            auto* w_i64_p = reinterpret_cast<__ubuf__ int64_t*>(ub[((wi & 1U) == 0U) ? w0_i64_off : w1_i64_off].GetPhyAddr());
                            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev);
                            AscendC::PipeBarrier<PIPE_V>();
                            if (pass == 0U) { V2SetMask64(); vshr(tmp_u32_p, comp_rc_p + src_b + off, 16U, rep64, 1, 1, 8, 8, false); }
                            else { V2AndConstU32(tmp_u32_p, comp_rc_p + src_b + off, mf_u32_p, ch64); }
                            AscendC::PipeBarrier<PIPE_V>();
                            V2SetMask32();
                            vconv_s322s64(w_i64_p, tmp_i32_p, rep32, 1, 1, 8, 4);
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev);
                            V2StoreGm(dst_base + gm_b + off, w_i64_p, ch);
                            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev);
                        }
                    }
                }
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            }
            if (safe_split_tail && (e_id + 1U == s3_cores)) { AscendC::CrossCoreWaitFlag(2U); V2Sync<AscendC::HardEvent::S_MTE3>(); }
            if (total_e3 < U_u64 && e_id < s3_cores) {
                if (my_cnt == 0U) V2Sync<AscendC::HardEvent::V_MTE3>();
                V2FillRangeSplit<DT_VAL, true>(out_row_gm, out_col_gm, out_val_gm, total_e3, U_u64, e_id, s3_cores,
                    reinterpret_cast<__ubuf__ uint8_t*>(ub[tail_buf_off].GetPhyAddr()), eff_fill_cap);
                V2FillRangeSplit<DT_VAL, false>(out_row_gm, out_col_gm, out_val_gm, total_e3, U_u64, e_id, s3_cores,
                    reinterpret_cast<__ubuf__ uint8_t*>(ub[tail_buf_off].GetPhyAddr()), eff_fill_cap);
            }
            if (safe_split_tail && (e_id + 1U < s3_cores)) AscendC::CrossCoreWaitFlag(2U);
            V2Sync<AscendC::HardEvent::MTE3_S>();
            return true;
        } else {
            // FP32: c_pat-First Overlapped Stage 3A + Both-Halves c_val DualLoad & t=0 Split-Phase Flag 2U Stage 3B!
            const uint32_t c_pat_h_off  = phase_base;
            const uint32_t c_pat_h_b    = V2AlignUp32(h_al128 * 2U);
            const uint32_t grid_rc_off  = c_pat_h_off + c_pat_h_b;
            const uint32_t grid_rc_b    = V2AlignUp32(h_al128 * 4U);
            const uint32_t phase_a_end  = grid_rc_off + grid_rc_b;

            const uint32_t c_val_h0_off = phase_base;
            const uint32_t c_val_h0_b   = V2AlignUp32(r_h0 * n_pad * 4U);
            const uint32_t c_val_h1_off = c_val_h0_off + c_val_h0_b;
            const uint32_t c_val_tot_end = c_val_h1_off + V2AlignUp32(r_h1 * n_pad * 4U);
            const uint32_t phase_b_end  = V2MaxU32(c_val_tot_end, tmp_i32_off + WCH * 4U);

            const uint32_t ctrl_base     = V2MaxU32(phase_a_end, phase_b_end);
            const uint32_t c_mask_b      = V2AlignUp32(h_al128 >> 3U);
            const uint32_t c_mask0_off   = ctrl_base;
            const uint32_t c_mask1_off   = c_mask0_off + c_mask_b;
            const uint32_t counts_ub_off = c_mask1_off + c_mask_b;
            const uint32_t counts_ub_b   = V2AlignUp32(s3_cores * 32U);
            const uint32_t mf_off        = counts_ub_off + counts_ub_b;
            const uint32_t tail_min_off  = mf_off + 256U;
            const uint32_t tail_elem_b   = 12U;
            const uint32_t eff_fill_cap  = V2MinU32(1536U, ((V2_UB_BYTES - tail_min_off) / tail_elem_b) & ~63U);
            const uint32_t tail_buf_off  = V2_UB_BYTES - V2AlignUp32(eff_fill_cap * tail_elem_b);

            auto* grid_rc_p = reinterpret_cast<__ubuf__ int32_t*>(ub[grid_rc_off].GetPhyAddr());
            auto* comp_rc_p = reinterpret_cast<__ubuf__ uint32_t*>(ub[comp_rc_off].GetPhyAddr());
            auto* mf_u32_p  = reinterpret_cast<__ubuf__ uint32_t*>(ub[mf_off].GetPhyAddr());
            auto* tmp_u32_p = reinterpret_cast<__ubuf__ uint32_t*>(ub[tmp_i32_off].GetPhyAddr());
            auto* tmp_i32_p = reinterpret_cast<__ubuf__ int32_t*>(tmp_u32_p);

            V2Sync<AscendC::HardEvent::MTE3_V>();
            if (max_hr > 0U) V2BuildRCGrid(grid_rc_p, row_begin, max_hr, n_pad);
            V2DupI32(reinterpret_cast<__ubuf__ int32_t*>(mf_u32_p), static_cast<int32_t>(0x0000FFFF), 64U);
            V2DupI32(reinterpret_cast<__ubuf__ int32_t*>(ub[tail_buf_off].GetPhyAddr()), static_cast<int32_t>(-1), eff_fill_cap * 2U);
            V2DupI32(reinterpret_cast<__ubuf__ int32_t*>(ub[tail_buf_off + eff_fill_cap * 8U].GetPhyAddr()), 0, eff_fill_cap);
            AscendC::PipeBarrier<PIPE_V>();

            // STAGE 3A: Wake on Flag 8U (runs 100% in parallel with AIC Mmad c_val!)
            AscendC::CrossCoreWaitFlag(8U);
            V2Sync<AscendC::HardEvent::S_MTE2>();
            V2Sync<AscendC::HardEvent::V_MTE2>();

            uint32_t cnt0 = 0U, cnt1 = 0U, cnt0_al = 0U;
            for (uint32_t hi = 0U; hi < 2U; ++hi) {
                const uint32_t hr0 = (hi == 0U) ? row_begin : (row_begin + r_h0);
                const uint32_t hn  = (hi == 0U) ? r_h0 : r_h1;
                if (hn == 0U) continue;
                const uint32_t h_slots    = hn * n_pad;
                const uint32_t h_sl_al128 = V2AlignUp(h_slots, 128U);
                const uint32_t m_off      = (hi == 0U) ? c_mask0_off : c_mask1_off;
                if (hi == 1U) V2Sync<AscendC::HardEvent::V_MTE2>();
                const uint32_t hr1 = hr0 + hn;
                if (hr1 <= split_rows) {
                    V2DmaIn(reinterpret_cast<__ubuf__ half*>(ub[c_pat_h_off].GetPhyAddr()),
                        c_pat_hi_gm + static_cast<uint64_t>(hr0) * n_pad, h_slots * 2U);
                } else if (hr0 >= split_rows) {
                    V2DmaIn(reinterpret_cast<__ubuf__ half*>(ub[c_pat_h_off].GetPhyAddr()),
                        c_pat_lo_gm + static_cast<uint64_t>(hr0 - split_rows) * n_pad, h_slots * 2U);
                } else {
                    const uint32_t rh = split_rows - hr0;
                    const uint32_t rl = hr1 - split_rows;
                    V2DmaIn(reinterpret_cast<__ubuf__ half*>(ub[c_pat_h_off].GetPhyAddr()),
                        c_pat_hi_gm + static_cast<uint64_t>(hr0) * n_pad, rh * n_pad * 2U);
                    V2DmaIn(reinterpret_cast<__ubuf__ half*>(ub[c_pat_h_off + rh * n_pad * 2U].GetPhyAddr()),
                        c_pat_lo_gm, rl * n_pad * 2U);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                if (hi == 1U && r_h0 > 0U) V2AddsI32(grid_rc_p, grid_rc_p, static_cast<int32_t>(r_h0 << 16U), h_sl_al128);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                V2SetMask128();
                half h_half = static_cast<half>(0.5f);
                vcmpvs_gt(reinterpret_cast<__ubuf__ uint8_t*>(ub[m_off].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ half*>(ub[c_pat_h_off].GetPhyAddr()),
                    h_half, static_cast<uint8_t>(h_sl_al128 >> 7U), 1, 1, 8, 8);
                AscendC::PipeBarrier<PIPE_V>();
                const uint32_t dst_e = (hi == 0U) ? 0U : cnt0_al;
                V2ReduceU32NoCnt(comp_rc_p + dst_e, reinterpret_cast<__ubuf__ uint32_t*>(grid_rc_p),
                    reinterpret_cast<__ubuf__ uint32_t*>(ub[m_off].GetPhyAddr()), h_slots);
                V2Sync<AscendC::HardEvent::V_S>();
                const uint32_t c_got = static_cast<uint32_t>(AscendC::AscendCUtils::GetRsvdCnt());
                if (hi == 0U) { cnt0 = c_got; cnt0_al = V2AlignUp(c_got, 16U); }
                else { cnt1 = c_got; }
            }
            const uint32_t my_cnt = cnt0 + cnt1;

            if (e_id < s3_cores) {
                auto* sc_p = reinterpret_cast<__ubuf__ uint32_t*>(ub[counts_ub_off].GetPhyAddr());
                sc_p[0] = my_cnt;
                V2Sync<AscendC::HardEvent::S_MTE3>();
                V2DmaOut(core_counts_gm + e_id * 8U, sc_p, 32U);
            }
            AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(10U);
            const uint32_t pre0_c = V2MinU32(WCH, cnt0);
            if (pre0_c > 0U) {
                V2SetMask64();
                vshr(tmp_u32_p, comp_rc_p, 16U, static_cast<uint8_t>(V2AlignUp(pre0_c, 64U) >> 6U), 1, 1, 8, 8, false);
                AscendC::PipeBarrier<PIPE_V>();
                V2SetMask32();
                vconv_s322s64(reinterpret_cast<__ubuf__ int64_t*>(ub[w0_i64_off].GetPhyAddr()),
                    tmp_i32_p, static_cast<uint8_t>(V2AlignUp(pre0_c, 32U) >> 5U), 1, 1, 8, 4);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::CrossCoreWaitFlag(10U);
            V2Sync<AscendC::HardEvent::MTE3_MTE2>();
            V2Sync<AscendC::HardEvent::S_MTE2>();
            auto* counts_p = reinterpret_cast<__ubuf__ uint32_t*>(ub[counts_ub_off].GetPhyAddr());
            V2DmaIn(counts_p, core_counts_gm, s3_cores * 32U);
            V2Sync<AscendC::HardEvent::MTE2_S>();

            uint64_t my_start = 0ULL, total_e3 = 0ULL;
            for (uint32_t c = 0U; c < s3_cores; ++c) {
                const uint32_t cnt_c = counts_p[c * 8U];
                if (c < e_id) my_start += cnt_c;
                total_e3 += cnt_c;
            }

            if (my_cnt > 0U) {
                V2Sync<AscendC::HardEvent::V_MTE3>();
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                uint32_t wi = 0U;
                if (pre0_c > 0U) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    V2StoreGm(out_row_gm + my_start, reinterpret_cast<__ubuf__ const int64_t*>(ub[w0_i64_off].GetPhyAddr()), pre0_c);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    wi = 1U;
                }
                for (uint32_t hi = 0U; hi < 2U; ++hi) {
                    const uint32_t hc    = (hi == 0U) ? cnt0 : cnt1;
                    const uint32_t src_b = (hi == 0U) ? 0U : cnt0_al;
                    const uint64_t gm_b  = my_start + ((hi == 0U) ? 0ULL : static_cast<uint64_t>(cnt0));
                    const uint32_t off0  = (hi == 0U) ? pre0_c : 0U;
                    for (uint32_t off = off0; off < hc; off += WCH, ++wi) {
                        const uint32_t ch   = V2MinU32(WCH, hc - off);
                        const uint32_t ch64 = V2AlignUp(ch, 64U);
                        const uint8_t rep64 = static_cast<uint8_t>(ch64 >> 6U);
                        const uint8_t rep32 = static_cast<uint8_t>(V2AlignUp(ch, 32U) >> 5U);
                        const event_t ev    = ((wi & 1U) == 0U) ? EVENT_ID0 : EVENT_ID1;
                        auto* w_i64_p = reinterpret_cast<__ubuf__ int64_t*>(ub[((wi & 1U) == 0U) ? w0_i64_off : w1_i64_off].GetPhyAddr());
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev);
                        AscendC::PipeBarrier<PIPE_V>();
                        V2SetMask64();
                        vshr(tmp_u32_p, comp_rc_p + src_b + off, 16U, rep64, 1, 1, 8, 8, false);
                        AscendC::PipeBarrier<PIPE_V>();
                        V2SetMask32();
                        vconv_s322s64(w_i64_p, tmp_i32_p, rep32, 1, 1, 8, 4);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev);
                        V2StoreGm(out_row_gm + gm_b + off, w_i64_p, ch);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev);
                    }
                }
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            }
            if (total_e3 < U_u64 && e_id < s3_cores) {
                if (my_cnt == 0U) V2Sync<AscendC::HardEvent::V_MTE3>();
                V2FillRangeSplit<DT_VAL, true>(out_row_gm, out_col_gm, out_val_gm, total_e3, U_u64, e_id, s3_cores,
                    reinterpret_cast<__ubuf__ uint8_t*>(ub[tail_buf_off].GetPhyAddr()), eff_fill_cap);
            }

            // STAGE 3B: Load BOTH c_val halves back-to-back -> IMMEDIATELY fire Split-Phase Flag 2U at t=0.01us!
            AscendC::CrossCoreWaitFlag(3U);
            V2Sync<AscendC::HardEvent::S_MTE2>();
            V2Sync<AscendC::HardEvent::MTE3_MTE2>();

            if (cnt0 > 0U && r_h0 > 0U) {
                V2DmaIn(reinterpret_cast<__ubuf__ float*>(ub[c_val_h0_off].GetPhyAddr()),
                    c_val_gm + static_cast<uint64_t>(row_begin) * n_pad, r_h0 * n_pad * 4U);
            }
            if (cnt1 > 0U && r_h1 > 0U) {
                V2DmaIn(reinterpret_cast<__ubuf__ float*>(ub[c_val_h1_off].GetPhyAddr()),
                    c_val_gm + static_cast<uint64_t>(row_begin + r_h0) * n_pad, r_h1 * n_pad * 4U);
            }
            AscendC::CrossCoreSetFlag<0x0, PIPE_MTE2>(2U);

            // 100% HIDDEN behind Flag 2U: compress BOTH c_val halves + fire ALL out_val + pre-cast 48KB out_col!
            if (my_cnt > 0U) {
                V2Sync<AscendC::HardEvent::MTE2_V>();
                if (cnt0 > 0U && r_h0 > 0U) {
                    V2ReduceU32NoCnt(reinterpret_cast<__ubuf__ uint32_t*>(ub[0].GetPhyAddr()),
                        reinterpret_cast<__ubuf__ uint32_t*>(ub[c_val_h0_off].GetPhyAddr()),
                        reinterpret_cast<__ubuf__ uint32_t*>(ub[c_mask0_off].GetPhyAddr()), r_h0 * n_pad);
                }
                if (cnt1 > 0U && r_h1 > 0U) {
                    V2ReduceU32NoCnt(reinterpret_cast<__ubuf__ uint32_t*>(ub[cnt0_al * 4U].GetPhyAddr()),
                        reinterpret_cast<__ubuf__ uint32_t*>(ub[c_val_h1_off].GetPhyAddr()),
                        reinterpret_cast<__ubuf__ uint32_t*>(ub[c_mask1_off].GetPhyAddr()), r_h1 * n_pad);
                }
                V2Sync<AscendC::HardEvent::V_MTE3>();
                if (cnt0 > 0U) V2StoreGm(out_val_gm + my_start, reinterpret_cast<__ubuf__ const float*>(ub[0].GetPhyAddr()), cnt0);
                if (cnt1 > 0U) V2StoreGm(out_val_gm + my_start + cnt0, reinterpret_cast<__ubuf__ const float*>(ub[cnt0_al * 4U].GetPhyAddr()), cnt1);
            }
            const uint32_t pre_c0 = V2MinU32(WCH, cnt0);
            const uint32_t pre_c1 = (cnt0 > WCH) ? V2MinU32(WCH, cnt0 - WCH) : 0U;
            if (pre_c0 > 0U) {
                AscendC::PipeBarrier<PIPE_V>();
                V2AndConstU32(tmp_u32_p, comp_rc_p, mf_u32_p, V2AlignUp(pre_c0, 64U));
                AscendC::PipeBarrier<PIPE_V>();
                V2SetMask32();
                vconv_s322s64(reinterpret_cast<__ubuf__ int64_t*>(ub[w0_i64_off].GetPhyAddr()),
                    tmp_i32_p, static_cast<uint8_t>(V2AlignUp(pre_c0, 32U) >> 5U), 1, 1, 8, 4);
                if (pre_c1 > 0U) {
                    AscendC::PipeBarrier<PIPE_V>();
                    V2AndConstU32(tmp_u32_p, comp_rc_p + WCH, mf_u32_p, V2AlignUp(pre_c1, 64U));
                    AscendC::PipeBarrier<PIPE_V>();
                    V2SetMask32();
                    vconv_s322s64(reinterpret_cast<__ubuf__ int64_t*>(ub[w1_i64_off].GetPhyAddr()),
                        tmp_i32_p, static_cast<uint8_t>(V2AlignUp(pre_c1, 32U) >> 5U), 1, 1, 8, 4);
                }
                V2Sync<AscendC::HardEvent::V_MTE3>();
            }

            AscendC::CrossCoreWaitFlag(2U);
            V2Sync<AscendC::HardEvent::S_MTE3>();

            if (my_cnt > 0U) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                uint32_t wi = 0U;
                if (pre_c0 > 0U) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    V2StoreGm(out_col_gm + my_start, reinterpret_cast<__ubuf__ const int64_t*>(ub[w0_i64_off].GetPhyAddr()), pre_c0);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    wi = 1U;
                    if (pre_c1 > 0U) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                        V2StoreGm(out_col_gm + my_start + WCH, reinterpret_cast<__ubuf__ const int64_t*>(ub[w1_i64_off].GetPhyAddr()), pre_c1);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                        wi = 2U;
                    }
                }
                for (uint32_t hi = 0U; hi < 2U; ++hi) {
                    const uint32_t hc    = (hi == 0U) ? cnt0 : cnt1;
                    const uint32_t src_b = (hi == 0U) ? 0U : cnt0_al;
                    const uint64_t gm_b  = my_start + ((hi == 0U) ? 0ULL : static_cast<uint64_t>(cnt0));
                    const uint32_t off0  = (hi == 0U) ? (pre_c0 + pre_c1) : 0U;
                    for (uint32_t off = off0; off < hc; off += WCH, ++wi) {
                        const uint32_t ch   = V2MinU32(WCH, hc - off);
                        const uint32_t ch64 = V2AlignUp(ch, 64U);
                        const uint8_t rep32 = static_cast<uint8_t>(V2AlignUp(ch, 32U) >> 5U);
                        const event_t ev    = ((wi & 1U) == 0U) ? EVENT_ID0 : EVENT_ID1;
                        auto* w_i64_p = reinterpret_cast<__ubuf__ int64_t*>(ub[((wi & 1U) == 0U) ? w0_i64_off : w1_i64_off].GetPhyAddr());
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev);
                        AscendC::PipeBarrier<PIPE_V>();
                        V2AndConstU32(tmp_u32_p, comp_rc_p + src_b + off, mf_u32_p, ch64);
                        AscendC::PipeBarrier<PIPE_V>();
                        V2SetMask32();
                        vconv_s322s64(w_i64_p, tmp_i32_p, rep32, 1, 1, 8, 4);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev);
                        V2StoreGm(out_col_gm + gm_b + off, w_i64_p, ch);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev);
                    }
                }
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            }
            if (total_e3 < U_u64 && e_id < s3_cores) {
                if (my_cnt == 0U) V2Sync<AscendC::HardEvent::V_MTE3>();
                V2FillRangeSplit<DT_VAL, false>(out_row_gm, out_col_gm, out_val_gm, total_e3, U_u64, e_id, s3_cores,
                    reinterpret_cast<__ubuf__ uint8_t*>(ub[tail_buf_off].GetPhyAddr()), eff_fill_cap);
            }
            V2Sync<AscendC::HardEvent::MTE3_S>();
            return true;
        }
    }

    return true;
}

}  // namespace spspmm_v2
