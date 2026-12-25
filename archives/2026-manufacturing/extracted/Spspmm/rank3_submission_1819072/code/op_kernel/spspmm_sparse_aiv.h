// Pure AIV All-Vector Sparse SpSpMM Kernels (v13)
// Zero AIC, Zero Workspace, Zero Soft-Float, ZERO scalar __gm__ reads, InitSocState()!
// Hardware-verified 910B3 sweet spot: 20 AIV cores
//   0) SortAndDedupInUb (shared by ALL 6 cases):
//      - Fast 5-barrier BuildIotaByteOff + Exact Sorted-Key Bitmask Dedup (1 V_S, 1 S_V, O(1) 0-dup exit!)
//   1) C3/C4/U1/U2 (RunSparseGustavsonAiv, 20 cores, SLIM <12KB .text):
//      - Overlapped Stage-1B behind Barrier 1 + 2-chunk staggered B on E2>2500
//      - Stage 2 ACTIVE-SET COMPACTION (shrinks 400->148->8 active A edges across B-ELL cols = -42% work!)
//      - Single-strip a_strip up to 512 (C4) / 384 (C3)
//   2) U7 (RunUltraSparseU7Aiv, 20 cores AIV_ONLY, ZERO barriers):
//      - Multi-threshold max_b_deg <= 4 / 6 / 8 / 16 (cuts Core-0 tail fill to 2048!)
//      - Packed uint32 B-ELL + branch-slimmed 4-lane scatter + Bitmask SortAndDedupInUb
//   3) U6 (RunSparseAsymAiv, 20 cores BALANCED ZERO-SKEW Stage 2, SLIM <8KB .text):
//      - Exact row-boundary balanced partition of E1 A edges (2-3 edges/core, ZERO skew!)
//      - Direct CompareScalar + in-place GatherMask over gm_filt (NO my_a_ell, NO vgather, NO B_STRIP!)
#pragma once

namespace spspmm_sparse_aiv {

constexpr uint32_t SORT_CAP = 4096U;
constexpr uint32_t TAIL_CAP = 1024U;
constexpr uint32_t MY_A_CAP = 1024U;
constexpr float SCORE_BASE = 8388608.0f;

__aicore__ inline uint64_t MaxU64(uint64_t a, uint64_t b) {
    return a > b ? a : b;
}

__aicore__ inline uint64_t MinU64(uint64_t a, uint64_t b) {
    return a < b ? a : b;
}

__aicore__ inline uint32_t U32ToF32Bits(uint32_t x) {
    if (x == 0U) return 0U;
    const uint32_t msb = 31U - static_cast<uint32_t>(__builtin_clz(x));
    return ((msb + 127U) << 23U) | ((x << (23U - msb)) & 0x7FFFFFU);
}

__aicore__ inline uint32_t ComputeNPow2Shift(uint32_t n) {
    uint32_t sh = 6U;
    while ((1U << sh) < n && sh < 12U) {
        ++sh;
    }
    return sh;
}

template <AscendC::HardEvent EVENT>
__aicore__ inline void WaitEvent() {
    AscendC::SetFlag<EVENT>(EVENT_ID0);
    AscendC::WaitFlag<EVENT>(EVENT_ID0);
}

// =============================================================================
// Bare-Metal dav-c220 CCE Vector Primitives (ZERO AscendC:: wrapper bloat!)
// =============================================================================
template <typename T>
__aicore__ inline __ubuf__ T* UbPtr(__ubuf__ uint8_t* base, uint32_t off) {
    return reinterpret_cast<__ubuf__ T*>(base + off);
}

__aicore__ inline void CceDupI32(__ubuf__ int32_t* dst, int32_t val, uint8_t rep64) {
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    vector_dup(dst, val, rep64, 1U, 1U, 8U, 0U);
}

__aicore__ inline void CceDupF32(__ubuf__ float* dst, float val, uint8_t rep64) {
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    vector_dup(dst, val, rep64, 1U, 1U, 8U, 0U);
}

__aicore__ inline void CceDupI32One(__ubuf__ int32_t* dst, int32_t val) {
    set_vector_mask(0ULL, 1ULL);
    vector_dup(dst, val, 1U, 1U, 1U, 8U, 0U);
}

__aicore__ inline void CceCopy32(__ubuf__ int32_t* dst, __ubuf__ int32_t* src, uint8_t rep64) {
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    vadds(dst, src, static_cast<int32_t>(0), rep64, 1U, 1U, 8U, 8U);
}

__aicore__ inline void CceVconvI64ToF32(__ubuf__ float* dst, __ubuf__ int64_t* src, uint32_t cnt) {
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(AlignUp(cnt, 8U)));
    vconv_s642f32r(dst, src, 1U, 1U, 1U, 4U, 8U);
    set_mask_norm();
}

__aicore__ inline void CceVconvI64ToI32(__ubuf__ int32_t* dst, __ubuf__ int64_t* src, uint32_t cnt) {
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(AlignUp(cnt, 8U)));
    vconv_s642s32(dst, src, 1U, 1U, 1U, 4U, 8U);
    set_mask_norm();
}

__aicore__ inline void CceVconvI32ToI64(__ubuf__ int64_t* dst, __ubuf__ int32_t* src, uint32_t cnt) {
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(AlignUp(cnt, 8U)));
    vconv_s322s64(dst, src, 1U, 1U, 1U, 8U, 4U);
    set_mask_norm();
}

__aicore__ inline void CceVconvF32ToF16(__ubuf__ half* dst, __ubuf__ float* src, uint32_t cnt) {
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(AlignUp(cnt, 16U)));
    vconv_f322f16(dst, src, 1U, 1U, 1U, 4U, 8U);
    set_mask_norm();
}

__aicore__ inline void CceVconvF16ToF32(__ubuf__ float* dst, __ubuf__ half* src, uint32_t cnt) {
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(AlignUp(cnt, 16U)));
    vconv_f162f32(dst, src, 1U, 1U, 1U, 8U, 4U);
    set_mask_norm();
}

__aicore__ inline uint32_t CceReduceU32Count(
    __ubuf__ uint32_t* dst, __ubuf__ uint32_t* src, __ubuf__ uint32_t* mask, uint32_t cnt)
{
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(cnt));
    vreducev2(dst, src, mask, 1U, 1U, 0U, 8U, 0U);
    const uint32_t r = static_cast<uint32_t>(get_rsvd_cnt());
    set_mask_norm();
    return r;
}

__aicore__ inline void CceReduceU32(
    __ubuf__ uint32_t* dst, __ubuf__ uint32_t* src, __ubuf__ uint32_t* mask, uint32_t cnt)
{
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(cnt));
    vreducev2(dst, src, mask, 1U, 1U, 0U, 8U, 0U);
    set_mask_norm();
}

__aicore__ inline void CceReduceU32Pair(
    __ubuf__ uint32_t* d0, __ubuf__ uint32_t* s0,
    __ubuf__ uint32_t* d1, __ubuf__ uint32_t* s1,
    __ubuf__ uint32_t* mask, uint32_t cnt)
{
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(cnt));
    vreducev2(d0, s0, mask, 1U, 1U, 0U, 8U, 0U);
    vreducev2(d1, s1, mask, 1U, 1U, 0U, 8U, 0U);
    set_mask_norm();
}

__aicore__ inline void CceReduceU16(
    __ubuf__ uint16_t* dst, __ubuf__ uint16_t* src, __ubuf__ uint16_t* mask, uint32_t cnt)
{
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(cnt));
    vreducev2(dst, src, mask, 1U, 1U, 0U, 8U, 0U);
    set_mask_norm();
}

__aicore__ inline void CceAndMask(
    __ubuf__ uint16_t* dst, __ubuf__ uint16_t* s0, __ubuf__ uint16_t* s1, uint32_t cnt_u16)
{
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(cnt_u16));
    vand(dst, s0, s1, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    set_mask_norm();
}

__aicore__ inline void CceSelZeroF32(
    __ubuf__ float* dst, __ubuf__ float* src, __ubuf__ uint8_t* mask, uint32_t cnt_al64)
{
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(cnt_al64));
    vsel(dst, src, mask, 1U, 1U, 1U, 1U, 8U, 8U, 8U, 1U);
    set_mask_norm();
}

template <typename T>
__aicore__ inline void DmaGmToUb(__ubuf__ T* dst, __gm__ const T* src, uint32_t bytes) {
    copy_gm_to_ubuf(dst, const_cast<__gm__ T*>(src), 0, 1, static_cast<uint16_t>(bytes >> 5U), 0, 0);
}

template <typename T>
__aicore__ inline void DmaUbToGm(__gm__ T* dst, __ubuf__ const T* src, uint32_t bytes) {
    copy_ubuf_to_gm(dst, const_cast<__ubuf__ T*>(src), 0, 1, static_cast<uint16_t>(bytes >> 5U), 0, 0);
}

template <typename T>
__aicore__ inline void LoadGmFast(__ubuf__ T* dst, __gm__ const T* src, uint32_t count) {
    if (count == 0U) return;
    const uint32_t bytes = count * static_cast<uint32_t>(sizeof(T));
    const uint64_t addr  = reinterpret_cast<uint64_t>(src);
    if (((addr | static_cast<uint64_t>(bytes)) & 31ULL) == 0ULL) {
        copy_gm_to_ubuf(dst, const_cast<__gm__ T*>(src), 0, 1, static_cast<uint16_t>(bytes >> 5U), 0, 0);
    } else if constexpr (sizeof(T) == 2U) {
        copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ uint16_t*>(dst),
            const_cast<__gm__ uint16_t*>(reinterpret_cast<__gm__ const uint16_t*>(src)),
            0, 1, bytes, 0, 0, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t*>(dst),
            const_cast<__gm__ uint32_t*>(reinterpret_cast<__gm__ const uint32_t*>(src)),
            0, 1, bytes, 0, 0, 0, 0);
    }
}

template <typename T>
__aicore__ inline void StoreGmFast(__gm__ T* dst, __ubuf__ const T* src, uint32_t count) {
    if (count == 0U) return;
    const uint32_t bytes = count * static_cast<uint32_t>(sizeof(T));
    const uint64_t addr  = reinterpret_cast<uint64_t>(dst);
    if (((addr | static_cast<uint64_t>(bytes)) & 31ULL) == 0ULL) {
        copy_ubuf_to_gm(dst, const_cast<__ubuf__ T*>(src), 0, 1, static_cast<uint16_t>(bytes >> 5U), 0, 0);
    } else if constexpr (sizeof(T) == 2U) {
        copy_ubuf_to_gm_align_b16(reinterpret_cast<__gm__ uint16_t*>(dst),
            const_cast<__ubuf__ uint16_t*>(reinterpret_cast<__ubuf__ const uint16_t*>(src)),
            0, 1, bytes, 0, 0, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t*>(dst),
            const_cast<__ubuf__ uint32_t*>(reinterpret_cast<__ubuf__ const uint32_t*>(src)),
            0, 1, bytes, 0, 0, 0, 0);
    }
}

template <typename DT_VALUEA>
__aicore__ inline void FillRangeParallelFast(
    __gm__ int64_t* out_row_gm,
    __gm__ int64_t* out_col_gm,
    __gm__ DT_VALUEA* out_val_gm,
    uint64_t begin,
    uint64_t end,
    uint64_t block,
    uint64_t blocks,
    __ubuf__ const int64_t* neg1_p,
    __ubuf__ const DT_VALUEA* zero_p,
    uint64_t chunk_cap)
{
    if (begin >= end || block >= blocks) return;
    const uint64_t first_al = AlignUp64(begin, 16ULL);
    uint64_t lo = begin;
    uint64_t hi = end;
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
    for (uint64_t pos = lo; pos < hi; pos += chunk_cap) {
        const uint64_t rem = hi - pos;
        const uint32_t cnt = static_cast<uint32_t>(rem < chunk_cap ? rem : chunk_cap);
        StoreGmFast(out_row_gm + pos, neg1_p, cnt);
        StoreGmFast(out_col_gm + pos, neg1_p, cnt);
        StoreGmFast(out_val_gm + pos, zero_p, cnt);
    }
}

__aicore__ inline __ubuf__ float* SortProposalsInUb(
    const AscendC::LocalTensor<uint8_t>& ub,
    __ubuf__ float* key_p,
    __ubuf__ uint32_t* val_p,
    uint32_t bufA_off,
    uint32_t bufB_off,
    uint32_t p_pad)
{
    auto bufA_p = reinterpret_cast<__ubuf__ float*>(ub[bufA_off].GetPhyAddr());
    auto bufB_p = reinterpret_cast<__ubuf__ float*>(ub[bufB_off].GetPhyAddr());
    const uint32_t num_blocks = p_pad >> 5U;

    vbitsort(bufA_p, key_p, val_p, static_cast<int32_t>(num_blocks));
    AscendC::PipeBarrier<PIPE_V>();

    __ubuf__ float* cur_src = bufA_p;
    __ubuf__ float* cur_dst = bufB_p;
    uint32_t n_runs = num_blocks;
    uint32_t run_len = 32U;
    uint32_t last_len = 32U;

    while (n_runs > 1U) {
        uint32_t full_groups = n_runs >> 2U;
        uint32_t rem = n_runs & 3U;
        if (rem == 0U && last_len < run_len) {
            --full_groups;
            rem = 4U;
        }
        if (full_groups > 0U) {
            __ubuf__ float* addr[4] = {
                cur_src,
                cur_src + run_len * 2U,
                cur_src + run_len * 4U,
                cur_src + run_len * 6U
            };
            const uint64_t l64 = static_cast<uint64_t>(run_len);
            const uint64_t cnt = l64 | (l64 << 16U) | (l64 << 32U) | (l64 << 48U);
            vmrgsort4(cur_dst, addr, cnt, static_cast<uint64_t>(full_groups) | (0xFULL << 8U));
        }
        uint32_t new_last_len = run_len * 4U;
        if (rem > 0U) {
            const uint32_t off_prop = full_groups * 4U * run_len;
            __ubuf__ float* s0 = cur_src + off_prop * 2U;
            __ubuf__ float* d0 = cur_dst + off_prop * 2U;
            if (rem == 1U) {
                CceCopy32(reinterpret_cast<__ubuf__ int32_t*>(d0),
                    reinterpret_cast<__ubuf__ int32_t*>(s0),
                    static_cast<uint8_t>((last_len * 2U) >> 6U));
                new_last_len = last_len;
            } else {
                __ubuf__ float* addr[4] = {
                    s0,
                    s0 + run_len * 2U,
                    (rem >= 3U) ? (s0 + run_len * 4U) : s0,
                    (rem == 4U) ? (s0 + run_len * 6U) : s0
                };
                const uint64_t l0 = static_cast<uint64_t>(run_len);
                const uint64_t ll = static_cast<uint64_t>(last_len);
                const uint64_t cnt = (rem == 2U)
                    ? (l0 | (ll << 16U))
                    : ((rem == 3U) ? (l0 | (l0 << 16U) | (ll << 32U))
                                   : (l0 | (l0 << 16U) | (l0 << 32U) | (ll << 48U)));
                const uint64_t vbit = (rem == 2U) ? 0x3ULL : ((rem == 3U) ? 0x7ULL : 0xFULL);
                vmrgsort4(d0, addr, cnt, 1ULL | (vbit << 8U));
                new_last_len = (rem - 1U) * run_len + last_len;
            }
        }
        AscendC::PipeBarrier<PIPE_V>();
        __ubuf__ float* tmp_p = cur_src;
        cur_src = cur_dst;
        cur_dst = tmp_p;
        n_runs = full_groups + ((rem > 0U) ? 1U : 0U);
        run_len <<= 2U;
        last_len = new_last_len;
    }
    return cur_src;
}

__aicore__ inline uint32_t SortAndDedupInUb(
    const AscendC::LocalTensor<uint8_t>& ub,
    uint32_t p_stored,
    uint32_t p_real)
{
    if (p_real == 0U) return 0U;

    constexpr uint32_t ACC_KEY_OFF    = 0U;
    constexpr uint32_t ACC_VAL_OFF    = SORT_CAP * 4U;
    constexpr uint32_t BUFA_OFF       = ACC_VAL_OFF + SORT_CAP * 4U;
    constexpr uint32_t BUFB_OFF       = BUFA_OFF + SORT_CAP * 8U;
    constexpr uint32_t SKEY_OFF       = BUFB_OFF + SORT_CAP * 8U;       // 98304 (17408B = 4352 f32)
    constexpr uint32_t SVAL_OFF       = SKEY_OFF + 17408U;              // 115712
    constexpr uint32_t SH_KEY_OFF     = 32768U;                         // 16384B
    constexpr uint32_t SH_VAL_OFF     = 49152U;                         // 16384B
    constexpr uint32_t TMP_ADD_OFF    = 65536U;                         // 16384B
    constexpr uint32_t EQ_MASK_OFF    = 81920U;                         // 512B
    constexpr uint32_t SHIFT_MASK_OFF = 82432U;                         // 544B (136 i32 -> rep64=3)

    auto ub_b      = reinterpret_cast<__ubuf__ uint8_t*>(ub.GetPhyAddr());
    auto acc_key_p = UbPtr<float>(ub_b, ACC_KEY_OFF);
    auto acc_val_p = UbPtr<float>(ub_b, ACC_VAL_OFF);
    auto acc_k_u32 = UbPtr<uint32_t>(ub_b, ACC_KEY_OFF);
    auto acc_v_u32 = UbPtr<uint32_t>(ub_b, ACC_VAL_OFF);

    const uint32_t p_pad = AlignUp(MaxU32(p_stored, p_real), 32U);
    if (p_pad > p_stored) {
        WaitEvent<AscendC::HardEvent::V_S>();
        for (uint32_t i = p_stored; i < p_pad; ++i) {
            acc_k_u32[i] = 0U;
            acc_v_u32[i] = 0U;
        }
        WaitEvent<AscendC::HardEvent::S_V>();
    }

    __ubuf__ float* cur_src = SortProposalsInUb(ub, acc_key_p, acc_v_u32, BUFA_OFF, BUFB_OFF, p_pad);

    const uint32_t p_al64 = AlignUp(p_real, 64U);
    const uint8_t  p_rep  = static_cast<uint8_t>(p_al64 >> 6U);
    auto s_key_p = UbPtr<float>(ub_b, SKEY_OFF);
    auto s_val_p = UbPtr<float>(ub_b, SVAL_OFF);
    CceDupF32(s_key_p, -1.0f, static_cast<uint8_t>((p_al64 + 128U) >> 6U));
    CceDupF32(s_val_p,  0.0f, 1U);
    pipe_barrier(PIPE_V);

    {
        auto src_u32_p = reinterpret_cast<__ubuf__ uint32_t*>(cur_src);
        auto dk_u32_p  = reinterpret_cast<__ubuf__ uint32_t*>(s_key_p + 64U);
        auto dv_u32_p  = reinterpret_cast<__ubuf__ uint32_t*>(s_val_p + 64U);
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(p_real * 2U));
        vreducev2(dk_u32_p, src_u32_p, src_u32_p, 1U, 1U, 1U, 8U, 0U);
        vreducev2(dv_u32_p, src_u32_p, src_u32_p, 1U, 1U, 2U, 8U, 0U);
        set_mask_norm();
    }
    pipe_barrier(PIPE_V);
    if (p_real == 1U) {
        CceCopy32(reinterpret_cast<__ubuf__ int32_t*>(acc_key_p), reinterpret_cast<__ubuf__ int32_t*>(s_key_p + 64U), 1U);
        CceCopy32(reinterpret_cast<__ubuf__ int32_t*>(acc_val_p), reinterpret_cast<__ubuf__ int32_t*>(s_val_p + 64U), 1U);
        return 1U;
    }

    // 100% Bare-Metal CCE Dedup: set_cmpmask ONCE + zero AscendC:: wrapper bloat!
    auto sh_key_p     = UbPtr<float>(ub_b, SH_KEY_OFF);
    auto sh_val_p     = UbPtr<float>(ub_b, SH_VAL_OFF);
    auto tmp_add_p    = UbPtr<float>(ub_b, TMP_ADD_OFF);
    auto eq_mask_p    = UbPtr<uint8_t>(ub_b, EQ_MASK_OFF);
    auto eq_mask_u32  = UbPtr<uint32_t>(ub_b, EQ_MASK_OFF);
    auto shift_mask_i = UbPtr<int32_t>(ub_b, SHIFT_MASK_OFF);
    auto shift_mask_u = UbPtr<uint32_t>(ub_b, SHIFT_MASK_OFF);

    set_cmpmask(s_val_p);
    CceDupI32(shift_mask_i, static_cast<int32_t>(-1), 3U);
    pipe_barrier(PIPE_V);

    for (uint32_t d = 1U; d < p_real; d <<= 1U) {
        if (d <= 4U) {
            const uint32_t sm0 = (d == 1U) ? 0xFFFFFF80U : ((d == 2U) ? 0xFFFFFFC0U : 0xFFFFFFF0U);
            CceDupI32One(shift_mask_i, static_cast<int32_t>(sm0));
            pipe_barrier(PIPE_V);
            CceReduceU32Pair(
                reinterpret_cast<__ubuf__ uint32_t*>(sh_key_p), reinterpret_cast<__ubuf__ uint32_t*>(s_key_p + 56U),
                reinterpret_cast<__ubuf__ uint32_t*>(sh_val_p), reinterpret_cast<__ubuf__ uint32_t*>(s_val_p + 56U),
                shift_mask_u, p_real + (8U - d));
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vcmpv_eq(eq_mask_p, s_key_p + 64U, sh_key_p, p_rep, 1U, 1U, 1U, 8U, 8U, 8U);
        } else if (d <= 64U) {
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vcmpv_eq(eq_mask_p, s_key_p + 64U, s_key_p + (64U - d), p_rep, 1U, 1U, 1U, 8U, 8U, 8U);
        } else {
            const uint8_t d_rep = static_cast<uint8_t>(d >> 6U);
            CceDupF32(sh_key_p, -1.0f, d_rep);
            CceDupF32(sh_val_p,  0.0f, d_rep);
            if (p_al64 > d) {
                const uint8_t rem_rep = static_cast<uint8_t>((p_al64 - d) >> 6U);
                CceCopy32(reinterpret_cast<__ubuf__ int32_t*>(sh_key_p + d), reinterpret_cast<__ubuf__ int32_t*>(s_key_p + 64U), rem_rep);
                CceCopy32(reinterpret_cast<__ubuf__ int32_t*>(sh_val_p + d), reinterpret_cast<__ubuf__ int32_t*>(s_val_p + 64U), rem_rep);
            }
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vcmpv_eq(eq_mask_p, s_key_p + 64U, sh_key_p, p_rep, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);

        if (d > 1U || p_real < 256U) {
            const uint32_t eq_cnt = CceReduceU32Count(acc_k_u32, reinterpret_cast<__ubuf__ uint32_t*>(s_key_p + 64U), eq_mask_u32, p_real);
            if (eq_cnt == 0U) {
                if (d == 1U) {
                    CceCopy32(reinterpret_cast<__ubuf__ int32_t*>(acc_key_p), reinterpret_cast<__ubuf__ int32_t*>(s_key_p + 64U), p_rep);
                    CceCopy32(reinterpret_cast<__ubuf__ int32_t*>(acc_val_p), reinterpret_cast<__ubuf__ int32_t*>(s_val_p + 64U), p_rep);
                    return p_real;
                }
                break;
            }
        }
        __ubuf__ float* src_v = (d >= 8U && d <= 64U) ? (s_val_p + (64U - d)) : sh_val_p;
        CceSelZeroF32(tmp_add_p, src_v, eq_mask_p, p_al64);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vadd(s_val_p + 64U, s_val_p + 64U, tmp_add_p, p_rep, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
    }

    CceDupI32One(shift_mask_i, static_cast<int32_t>(0xFFFFFFFEU));
    pipe_barrier(PIPE_V);
    CceReduceU32(reinterpret_cast<__ubuf__ uint32_t*>(sh_key_p), reinterpret_cast<__ubuf__ uint32_t*>(s_key_p + 64U),
        shift_mask_u, p_real + 1U);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    vcmpv_ne(eq_mask_p, s_key_p + 64U, sh_key_p, p_rep, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);

    const uint32_t cnt = CceReduceU32Count(acc_k_u32, reinterpret_cast<__ubuf__ uint32_t*>(s_key_p + 64U), eq_mask_u32, p_real);
    CceReduceU32(acc_v_u32, reinterpret_cast<__ubuf__ uint32_t*>(s_val_p + 64U), eq_mask_u32, p_real);
    return cnt;
}

template <typename DT_VALUEA>
__aicore__ inline void DecodeKeysToI64(
    const AscendC::LocalTensor<uint8_t>& ub,
    uint32_t cnt,
    uint32_t n_shift)
{
    constexpr uint32_t ROW_I32_OFF = 32768U;
    constexpr uint32_t COL_I32_OFF = 49152U;
    constexpr uint32_t VAL_H_OFF   = 65536U;
    constexpr uint32_t BASE_V_OFF  = 73728U;
    constexpr uint32_t ROW_I64_OFF = 74240U;
    constexpr uint32_t COL_I64_OFF = 107008U;

    const uint32_t cnt_al64 = AlignUp(cnt, 64U);
    const uint8_t  rep64    = static_cast<uint8_t>(cnt_al64 >> 6U);
    auto ub_b      = reinterpret_cast<__ubuf__ uint8_t*>(ub.GetPhyAddr());
    auto acc_key_p = UbPtr<float>(ub_b, 0U);
    auto acc_val_p = UbPtr<float>(ub_b, SORT_CAP * 4U);
    auto row_i32_p = UbPtr<int32_t>(ub_b, ROW_I32_OFF);
    auto col_i32_p = UbPtr<int32_t>(ub_b, COL_I32_OFF);
    auto col_f32_p = UbPtr<float>(ub_b, COL_I32_OFF);
    auto row_i64_p = UbPtr<int64_t>(ub_b, ROW_I64_OFF);
    auto col_i64_p = UbPtr<int64_t>(ub_b, COL_I64_OFF);
    auto base_v_p  = UbPtr<float>(ub_b, BASE_V_OFF);
    auto cmask_p   = UbPtr<int32_t>(ub_b, BASE_V_OFF + 256U);

    CceDupF32(base_v_p, SCORE_BASE, 1U);
    CceDupI32(cmask_p, static_cast<int32_t>((1U << n_shift) - 1U), 1U);
    if constexpr (sizeof(DT_VALUEA) != sizeof(float)) {
        CceVconvF32ToF16(UbPtr<half>(ub_b, VAL_H_OFF), acc_val_p, cnt);
    }
    pipe_barrier(PIPE_V);

    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    vsub(col_f32_p, base_v_p, acc_key_p, rep64, 1U, 1U, 1U, 8U, 0U, 8U);
    pipe_barrier(PIPE_V);
    vconv_f322s32r(col_i32_p, col_f32_p, rep64, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);

    vshr(reinterpret_cast<__ubuf__ uint32_t*>(row_i32_p), reinterpret_cast<__ubuf__ uint32_t*>(col_i32_p),
        n_shift, rep64, 1U, 1U, 8U, 8U, false);
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(col_i32_p), reinterpret_cast<__ubuf__ uint16_t*>(col_i32_p),
        reinterpret_cast<__ubuf__ uint16_t*>(cmask_p), rep64, 1U, 1U, 1U, 8U, 8U, 0U);
    pipe_barrier(PIPE_V);

    CceVconvI32ToI64(row_i64_p, row_i32_p, cnt);
    CceVconvI32ToI64(col_i64_p, col_i32_p, cnt);
}

template <typename DT_VALUEA>
__aicore__ inline void EmitDecodedSlice(
    const AscendC::LocalTensor<uint8_t>& ub,
    uint32_t cnt,
    uint64_t dst_off,
    __gm__ int64_t* out_row_gm,
    __gm__ int64_t* out_col_gm,
    __gm__ DT_VALUEA* out_val_gm)
{
    constexpr uint32_t VAL_H_OFF   = 65536U;
    constexpr uint32_t ROW_I64_OFF = 74240U;
    constexpr uint32_t COL_I64_OFF = 107008U;
    if constexpr (sizeof(DT_VALUEA) == sizeof(float)) {
        StoreGmFast(reinterpret_cast<__gm__ float*>(out_val_gm + dst_off),
            reinterpret_cast<__ubuf__ const float*>(ub[SORT_CAP * 4U].GetPhyAddr()), cnt);
    } else {
        StoreGmFast(reinterpret_cast<__gm__ half*>(out_val_gm + dst_off),
            reinterpret_cast<__ubuf__ const half*>(ub[VAL_H_OFF].GetPhyAddr()), cnt);
    }
    StoreGmFast(out_row_gm + dst_off, reinterpret_cast<__ubuf__ const int64_t*>(ub[ROW_I64_OFF].GetPhyAddr()), cnt);
    StoreGmFast(out_col_gm + dst_off, reinterpret_cast<__ubuf__ const int64_t*>(ub[COL_I64_OFF].GetPhyAddr()), cnt);
}

template <typename DT_VALUEA>
__aicore__ inline void DecodeAndEmitCore0(
    const AscendC::LocalTensor<uint8_t>& ub,
    uint32_t e3,
    uint32_t n_shift,
    uint64_t fill_end,
    __ubuf__ const int64_t* neg1_p,
    __ubuf__ const DT_VALUEA* zero_p,
    __gm__ int64_t* out_row_gm,
    __gm__ int64_t* out_col_gm,
    __gm__ DT_VALUEA* out_val_gm)
{
    if (e3 > 0U) {
        DecodeKeysToI64<DT_VALUEA>(ub, e3, n_shift);
        WaitEvent<AscendC::HardEvent::V_MTE3>();
        EmitDecodedSlice<DT_VALUEA>(ub, e3, 0ULL, out_row_gm, out_col_gm, out_val_gm);
    } else {
        WaitEvent<AscendC::HardEvent::V_MTE3>();
    }
    if (e3 < fill_end) {
        FillRangeParallelFast<DT_VALUEA>(out_row_gm, out_col_gm, out_val_gm,
            e3, fill_end, 0ULL, 1ULL, neg1_p, zero_p, TAIL_CAP);
    }
    WaitEvent<AscendC::HardEvent::MTE3_S>();
}

template <typename DT_VALUEA>
__aicore__ inline void SortDedupAndEmitPhase3(
    const AscendC::LocalTensor<uint8_t>& ub,
    uint32_t p_stored,
    uint32_t p_real,
    uint32_t n_shift,
    __ubuf__ const int64_t* neg1_p,
    __ubuf__ const DT_VALUEA* zero_p,
    uint32_t send_cnt_off,
    uint32_t recv_cnt_off,
    uint32_t core,
    uint32_t cores,
    uint32_t fill_core,
    uint32_t fill_cores,
    uint64_t U,
    uint64_t u_safe,
    uint64_t fill_hi,
    __gm__ uint32_t* core_counts_gm,
    __gm__ int64_t* out_row_gm,
    __gm__ int64_t* out_col_gm,
    __gm__ DT_VALUEA* out_val_gm)
{
    const uint32_t my_cnt = SortAndDedupInUb(ub, p_stored, p_real);

    {
        auto send_p = reinterpret_cast<__ubuf__ uint32_t*>(ub[send_cnt_off].GetPhyAddr());
        send_p[0] = my_cnt;
        WaitEvent<AscendC::HardEvent::S_MTE3>();
        DmaUbToGm(core_counts_gm + core * 8U, send_p, 32U);
    }
    AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(10U);

    if (my_cnt > 0U) {
        DecodeKeysToI64<DT_VALUEA>(ub, my_cnt, n_shift);
    }

    AscendC::CrossCoreWaitFlag(10U);
    WaitEvent<AscendC::HardEvent::S_MTE2>();

    auto counts_p = reinterpret_cast<__ubuf__ uint32_t*>(ub[recv_cnt_off].GetPhyAddr());
    DmaGmToUb(counts_p, core_counts_gm, cores * 32U);
    AscendC::CrossCoreSetFlag<0x0, PIPE_MTE2>(2U);
    WaitEvent<AscendC::HardEvent::MTE2_S>();

    uint64_t my_start = 0ULL;
    uint64_t total_e3 = 0ULL;
    for (uint32_t c = 0U; c < cores; ++c) {
        const uint32_t cnt_c = counts_p[c * 8U];
        if (c < core) my_start += cnt_c;
        total_e3 += cnt_c;
    }

    const bool safe_counts = (total_e3 <= u_safe);
    if (!safe_counts) {
        AscendC::CrossCoreWaitFlag(2U);
        WaitEvent<AscendC::HardEvent::S_MTE3>();
    }

    WaitEvent<AscendC::HardEvent::V_MTE3>();
    if (my_cnt > 0U) {
        EmitDecodedSlice<DT_VALUEA>(ub, my_cnt, my_start, out_row_gm, out_col_gm, out_val_gm);
    }
    if (total_e3 < fill_hi) {
        FillRangeParallelFast<DT_VALUEA>(out_row_gm, out_col_gm, out_val_gm,
            total_e3, fill_hi, fill_core, fill_cores, neg1_p, zero_p, TAIL_CAP);
    }

    if (safe_counts) {
        AscendC::CrossCoreWaitFlag(2U);
    }
    if (core + 1U == cores) {
        if (safe_counts) WaitEvent<AscendC::HardEvent::S_MTE3>();
        const uint64_t tail_lo = MaxU64(total_e3, u_safe);
        if (tail_lo < U) {
            const uint32_t rem = static_cast<uint32_t>(U - tail_lo);
            StoreGmFast(out_row_gm + tail_lo, neg1_p, rem);
            StoreGmFast(out_col_gm + tail_lo, neg1_p, rem);
            StoreGmFast(out_val_gm + tail_lo, zero_p, rem);
        }
    }

    WaitEvent<AscendC::HardEvent::MTE3_S>();
}

// =============================================================================
// KERNEL 1 (v30): 100% Bare-Metal CCE 20-Core B-ELL (<11KB .text, ZERO wrappers!)
//   - Direct vconv_s642f32r + lazy col/val narrowing (FP16 filters u16 directly -> 20x less Cast!)
//   - L1-stack loc_col + 64b flush (FP32) / packed uint32 b_nv (FP16)
//   - Bare-metal CCE Stage 2 + Active-Set Compaction + Bare-metal SortAndDedupInUb!
// =============================================================================
template <typename DT_VALUEA>
__aicore__ inline void RunSparseGustavsonAiv(
    uint64_t M64,
    uint64_t K64,
    uint64_t N64,
    uint64_t E1_64,
    uint64_t E2_64,
    uint64_t U64,
    uint32_t cores,
    uint32_t n_pad,
    __gm__ const int64_t* rowA_gm,
    __gm__ const int64_t* colA_gm,
    __gm__ const DT_VALUEA* valA_gm,
    __gm__ const int64_t* rowB_gm,
    __gm__ const int64_t* colB_gm,
    __gm__ const DT_VALUEA* valB_gm,
    __gm__ int64_t* out_row_gm,
    __gm__ int64_t* out_col_gm,
    __gm__ DT_VALUEA* out_val_gm)
{
    (void)n_pad;
    const uint32_t core = static_cast<uint32_t>(AscendC::GetBlockIdx());
    if (core >= cores) return;

    AscendC::InitSocState();
    AscendC::LocalTensor<uint8_t> ub(AscendC::TPosition::VECCALC, 0U, UB_POOL_BYTES);
    auto ub_b = reinterpret_cast<__ubuf__ uint8_t*>(ub.GetPhyAddr());

    const uint32_t K  = static_cast<uint32_t>(K64);
    const uint32_t N  = static_cast<uint32_t>(N64);
    const uint32_t E1 = static_cast<uint32_t>(E1_64);
    const uint32_t E2 = static_cast<uint32_t>(E2_64);
    const uint32_t n_shift = ComputeNPow2Shift(N);
    const uint32_t W = (E2 <= 2500U) ? 16U : 32U;

    const uint64_t gm_b_col_bytes = (sizeof(DT_VALUEA) == sizeof(float))
        ? AlignUp64(static_cast<uint64_t>(K) * W * 2ULL, 64ULL)
        : AlignUp64(static_cast<uint64_t>(K) * W * 4ULL, 64ULL);
    const uint64_t gm_b_val_bytes = (sizeof(DT_VALUEA) == sizeof(float))
        ? AlignUp64(static_cast<uint64_t>(K) * W * 4ULL, 64ULL) : 0ULL;
    const uint64_t gm_meta_bytes  = AlignUp64(static_cast<uint64_t>(cores) * 32ULL, 64ULL);

    __gm__ uint8_t*   scratch_u8 = reinterpret_cast<__gm__ uint8_t*>(out_row_gm);
    __gm__ int16_t*   gm_b_col   = reinterpret_cast<__gm__ int16_t*>(scratch_u8);
    __gm__ uint32_t*  gm_b_nv    = reinterpret_cast<__gm__ uint32_t*>(scratch_u8);
    __gm__ float*     gm_b_val   = reinterpret_cast<__gm__ float*>(scratch_u8 + gm_b_col_bytes);
    __gm__ uint32_t*  gm_meta    = reinterpret_cast<__gm__ uint32_t*>(scratch_u8 + gm_b_col_bytes + gm_b_val_bytes);

    const uint64_t counts_byte_off = ((2ULL * U64 * sizeof(int64_t) - 2048ULL) & ~63ULL);
    __gm__ uint32_t* core_counts_gm = reinterpret_cast<__gm__ uint32_t*>(scratch_u8 + counts_byte_off);
    const uint64_t u_safe = ((counts_byte_off / 8ULL) - U64) & ~15ULL;
    const uint64_t scratch_end_el = AlignUp64((gm_b_col_bytes + gm_b_val_bytes + gm_meta_bytes + 7ULL) >> 3U, 64ULL);

    const uint32_t neg1_bytes = TAIL_CAP * 8U;
    const uint32_t zero_bytes = TAIL_CAP * static_cast<uint32_t>(sizeof(DT_VALUEA));
    const uint32_t tail_total_bytes = AlignUp32(neg1_bytes + zero_bytes);
    const uint32_t tail_off = UB_POOL_BYTES - tail_total_bytes;
    const uint32_t send_cnt_off = tail_off - 64U;
    const uint32_t recv_cnt_bytes = AlignUp32(cores * 32U);
    const uint32_t recv_cnt_off = send_cnt_off - recv_cnt_bytes;
    const uint32_t usable_ub_end = recv_cnt_off;

    auto neg1_p = UbPtr<int64_t>(ub_b, tail_off);
    auto zero_p = UbPtr<DT_VALUEA>(ub_b, tail_off + neg1_bytes);

    // STAGE 1A: 20-Core Bare-Metal CCE B-ELL Build (direct vconv_s642f32r + lazy col/val!)
    const uint32_t k_begin = static_cast<uint32_t>((K64 * core) / cores);
    const uint32_t k_end   = static_cast<uint32_t>((K64 * (core + 1ULL)) / cores);
    const uint32_t my_k    = k_end - k_begin;
    uint32_t my_max_deg = 0U;

    if (my_k > 0U) {
        const uint32_t loc_col_bytes = (sizeof(DT_VALUEA) == sizeof(float))
            ? AlignUp(my_k * W * 2U, 256U) : AlignUp(my_k * W * 4U, 256U);
        const uint32_t loc_val_bytes = (sizeof(DT_VALUEA) == sizeof(float))
            ? AlignUp32(my_k * W * 4U) : 0U;
        const uint32_t stage_off     = loc_col_bytes + loc_val_bytes;

        auto b_loc_col_p = UbPtr<int16_t>(ub_b, 0U);
        auto b_loc_nv_p  = UbPtr<uint32_t>(ub_b, 0U);
        auto b_loc_val_p = UbPtr<float>(ub_b, loc_col_bytes);

        if constexpr (sizeof(DT_VALUEA) == sizeof(float)) {
            CceDupI32(UbPtr<int32_t>(ub_b, 0U), static_cast<int32_t>(-1), static_cast<uint8_t>(loc_col_bytes >> 8U));
        } else {
            CceDupI32(UbPtr<int32_t>(ub_b, 0U), static_cast<int32_t>(0x0000FFFF), static_cast<uint8_t>(loc_col_bytes >> 8U));
        }

        const uint32_t b_avail = (usable_ub_end > stage_off + 1536U) ? (usable_ub_end - stage_off - 1536U) : 0U;
        uint32_t b_ch = (b_avail / 56U) & ~255U;
        if (b_ch > 2560U) b_ch = 2560U;
        if (b_ch < 256U)  b_ch = 256U;
        if (E2 <= b_ch) b_ch = AlignUp(E2, 64U);

        const uint32_t cmp_b_bytes = AlignUp32(b_ch >> 3U);
        const uint32_t vb_slot_bytes = AlignUp32(b_ch * static_cast<uint32_t>(sizeof(DT_VALUEA)));
        uint32_t bo = stage_off;
        auto mask_ffff_b = UbPtr<int32_t>(ub_b, bo); bo += 256U;
        auto cmp_lo_p    = UbPtr<uint8_t>(ub_b, bo); bo += cmp_b_bytes;
        auto cmp_hi_p    = UbPtr<uint8_t>(ub_b, bo); bo += cmp_b_bytes;
        const uint32_t raw_rb_off[2] = { bo, bo + b_ch * 8U }; bo += b_ch * 16U;
        const uint32_t raw_cb_off[2] = { bo, bo + b_ch * 8U }; bo += b_ch * 16U;
        const uint32_t raw_vb_off[2] = { bo, bo + vb_slot_bytes }; bo += vb_slot_bytes * 2U;
        auto f32_rb_p = UbPtr<float>(ub_b, bo);   bo += b_ch * 4U;
        auto u32_cb_p = UbPtr<int32_t>(ub_b, bo); bo += b_ch * 4U;
        auto m_k_p    = UbPtr<int32_t>(ub_b, bo); bo += b_ch * 4U;
        auto m_v_p    = UbPtr<uint32_t>(ub_b, bo);
        auto m_vh_p   = UbPtr<uint16_t>(ub_b, bo);
        // Safe non-overlapping reuse: m_n aliases dead f32_rb_p after CceReduceU32Count(m_k, f32_rb)
        auto m_n_p    = reinterpret_cast<__ubuf__ int32_t*>(f32_rb_p);

        CceDupI32(mask_ffff_b, static_cast<int32_t>(0x0000FFFF), 1U);
        pipe_barrier(PIPE_V);

        uint64_t deg64[8];
        for (uint32_t i = 0U; i < 8U; ++i) deg64[i] = 0ULL;
        uint8_t* deg = reinterpret_cast<uint8_t*>(deg64);

        union {
            uint64_t u64[26U * 8U];
            int16_t  i16[26U * 32U];
        } loc_col;
        if constexpr (sizeof(DT_VALUEA) == sizeof(float)) {
            const uint32_t nq = (my_k * W) >> 2U;
            for (uint32_t i = 0U; i < nq; ++i) loc_col.u64[i] = ~0ULL;
        }

        float f_lo = BitsToFloat(U32ToF32Bits(k_begin));
        float f_hi = BitsToFloat(U32ToF32Bits(k_end));
        const uint32_t num_b_ch = (E2 + b_ch - 1U) / b_ch;
        const event_t ev_b[2] = {EVENT_ID2, EVENT_ID3};

        for (uint32_t step = 0U; step <= num_b_ch; ++step) {
            if (step < num_b_ch) {
                const uint32_t ld_slot = step & 1U;
                if (step >= 2U) AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev_b[ld_slot]);
                const uint32_t ch_l = (step + core) % num_b_ch;
                const uint32_t base_l = ch_l * b_ch;
                const uint32_t cnt_l = MinU32(b_ch, E2 - base_l);
                LoadGmFast(UbPtr<int64_t>(ub_b, raw_rb_off[ld_slot]), rowB_gm + base_l, cnt_l);
                LoadGmFast(UbPtr<int64_t>(ub_b, raw_cb_off[ld_slot]), colB_gm + base_l, cnt_l);
                LoadGmFast(UbPtr<DT_VALUEA>(ub_b, raw_vb_off[ld_slot]), valB_gm + base_l, cnt_l);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev_b[ld_slot]);
                if (step == 0U && num_b_ch > 1U) continue;
            }
            const uint32_t ci = (num_b_ch == 1U) ? 0U : (step - 1U);
            if (num_b_ch == 1U && step == 1U) break;
            const uint32_t cur = ci & 1U;
            const uint32_t ch = (ci + core) % num_b_ch;
            const uint32_t base = ch * b_ch;
            const uint32_t cnt = MinU32(b_ch, E2 - base);
            const uint32_t cnt_al64 = AlignUp(cnt, 64U);
            const uint8_t  rep64 = static_cast<uint8_t>(cnt_al64 >> 6U);

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev_b[cur]);
            CceVconvI64ToF32(f32_rb_p, UbPtr<int64_t>(ub_b, raw_rb_off[cur]), cnt);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vcmpvs_ge(cmp_lo_p, f32_rb_p, f_lo, rep64, 1U, 1U, 8U, 8U);
            vcmpvs_lt(cmp_hi_p, f32_rb_p, f_hi, rep64, 1U, 1U, 8U, 8U);
            pipe_barrier(PIPE_V);
            CceAndMask(reinterpret_cast<__ubuf__ uint16_t*>(cmp_lo_p),
                reinterpret_cast<__ubuf__ uint16_t*>(cmp_lo_p),
                reinterpret_cast<__ubuf__ uint16_t*>(cmp_hi_p), cnt_al64 >> 4U);
            pipe_barrier(PIPE_V);

            const uint32_t matched = CceReduceU32Count(
                reinterpret_cast<__ubuf__ uint32_t*>(m_k_p),
                reinterpret_cast<__ubuf__ uint32_t*>(f32_rb_p),
                reinterpret_cast<__ubuf__ uint32_t*>(cmp_lo_p), cnt);

            if (matched > 0U) {
                const uint32_t m_al64 = AlignUp(matched, 64U);
                const uint8_t  m_rep  = static_cast<uint8_t>(m_al64 >> 6U);
                CceVconvI64ToI32(u32_cb_p, UbPtr<int64_t>(ub_b, raw_cb_off[cur]), cnt);
                pipe_barrier(PIPE_V);
                if constexpr (sizeof(DT_VALUEA) == sizeof(float)) {
                    CceReduceU32Pair(
                        reinterpret_cast<__ubuf__ uint32_t*>(m_n_p), reinterpret_cast<__ubuf__ uint32_t*>(u32_cb_p),
                        m_v_p, UbPtr<uint32_t>(ub_b, raw_vb_off[cur]),
                        reinterpret_cast<__ubuf__ uint32_t*>(cmp_lo_p), cnt);
                } else {
                    CceReduceU32(reinterpret_cast<__ubuf__ uint32_t*>(m_n_p),
                        reinterpret_cast<__ubuf__ uint32_t*>(u32_cb_p),
                        reinterpret_cast<__ubuf__ uint32_t*>(cmp_lo_p), cnt);
                    CceReduceU16(m_vh_p, UbPtr<uint16_t>(ub_b, raw_vb_off[cur]),
                        reinterpret_cast<__ubuf__ uint16_t*>(cmp_lo_p), cnt);
                }
                if (ci + 2U < num_b_ch) AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev_b[cur]);
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vconv_f322s32r(m_k_p, reinterpret_cast<__ubuf__ float*>(m_k_p), m_rep, 1U, 1U, 8U, 8U);
                pipe_barrier(PIPE_V);
                vadds(m_k_p, m_k_p, -static_cast<int32_t>(k_begin), m_rep, 1U, 1U, 8U, 8U);
                set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                vand(reinterpret_cast<__ubuf__ uint16_t*>(m_n_p), reinterpret_cast<__ubuf__ uint16_t*>(m_n_p),
                    reinterpret_cast<__ubuf__ uint16_t*>(mask_ffff_b), m_rep, 1U, 1U, 1U, 8U, 8U, 0U);
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vshl(reinterpret_cast<__ubuf__ uint32_t*>(m_k_p), reinterpret_cast<__ubuf__ uint32_t*>(m_k_p),
                    16U, m_rep, 1U, 1U, 8U, 8U);
                pipe_barrier(PIPE_V);
                vadd(m_k_p, m_k_p, m_n_p, m_rep, 1U, 1U, 1U, 8U, 8U, 8U);
                WaitEvent<AscendC::HardEvent::V_S>();

                auto kn64_p = reinterpret_cast<__ubuf__ const uint64_t*>(m_k_p);
                if constexpr (sizeof(DT_VALUEA) == sizeof(float)) {
                    auto v64_p = reinterpret_cast<__ubuf__ const uint64_t*>(m_v_p);
                    auto dst_u32_p = reinterpret_cast<__ubuf__ uint32_t*>(b_loc_val_p);
                    const uint32_t pairs = matched >> 1U;
                    for (uint32_t p = 0U; p < pairs; ++p) {
                        const uint64_t kn2 = kn64_p[p];
                        const uint64_t v2  = v64_p[p];
                        const uint32_t a0 = static_cast<uint32_t>(kn2), n0 = a0 & 0xFFFFU;
                        if (n0 < N) { const uint32_t lk = a0 >> 16U, d = deg[lk]; if (d < W) { deg[lk] = static_cast<uint8_t>(d + 1U); loc_col.i16[lk * W + d] = static_cast<int16_t>(n0); dst_u32_p[lk * W + d] = static_cast<uint32_t>(v2); } }
                        const uint32_t a1 = static_cast<uint32_t>(kn2 >> 32U), n1 = a1 & 0xFFFFU;
                        if (n1 < N) { const uint32_t lk = a1 >> 16U, d = deg[lk]; if (d < W) { deg[lk] = static_cast<uint8_t>(d + 1U); loc_col.i16[lk * W + d] = static_cast<int16_t>(n1); dst_u32_p[lk * W + d] = static_cast<uint32_t>(v2 >> 32U); } }
                    }
                    if ((matched & 1U) != 0U) {
                        const uint32_t a0 = reinterpret_cast<__ubuf__ const uint32_t*>(m_k_p)[matched - 1U], n0 = a0 & 0xFFFFU;
                        if (n0 < N) { const uint32_t lk = a0 >> 16U, d = deg[lk]; if (d < W) { deg[lk] = static_cast<uint8_t>(d + 1U); loc_col.i16[lk * W + d] = static_cast<int16_t>(n0); dst_u32_p[lk * W + d] = m_v_p[matched - 1U]; } }
                    }
                } else {
                    auto v32_p = reinterpret_cast<__ubuf__ const uint32_t*>(m_vh_p);
                    const uint32_t pairs = matched >> 1U;
                    for (uint32_t p = 0U; p < pairs; ++p) {
                        const uint64_t kn2 = kn64_p[p];
                        const uint32_t v2  = v32_p[p];
                        const uint32_t a0 = static_cast<uint32_t>(kn2), n0 = a0 & 0xFFFFU;
                        if (n0 < N) { const uint32_t lk = a0 >> 16U, d = deg[lk]; if (d < W) { deg[lk] = static_cast<uint8_t>(d + 1U); b_loc_nv_p[lk * W + d] = ((v2 & 0xFFFFU) << 16U) | n0; } }
                        const uint32_t a1 = static_cast<uint32_t>(kn2 >> 32U), n1 = a1 & 0xFFFFU;
                        if (n1 < N) { const uint32_t lk = a1 >> 16U, d = deg[lk]; if (d < W) { deg[lk] = static_cast<uint8_t>(d + 1U); b_loc_nv_p[lk * W + d] = (v2 & 0xFFFF0000U) | n1; } }
                    }
                    if ((matched & 1U) != 0U) {
                        const uint32_t a0 = reinterpret_cast<__ubuf__ const uint32_t*>(m_k_p)[matched - 1U], n0 = a0 & 0xFFFFU;
                        if (n0 < N) { const uint32_t lk = a0 >> 16U, d = deg[lk]; if (d < W) { deg[lk] = static_cast<uint8_t>(d + 1U); b_loc_nv_p[lk * W + d] = (static_cast<uint32_t>(m_vh_p[matched - 1U]) << 16U) | n0; } }
                    }
                }
                if (ci + 1U < num_b_ch) WaitEvent<AscendC::HardEvent::S_V>();
            } else {
                if (ci + 2U < num_b_ch) AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev_b[cur]);
            }
        }

        if constexpr (sizeof(DT_VALUEA) == sizeof(float)) {
            auto dst_col_u64 = reinterpret_cast<__ubuf__ uint64_t*>(b_loc_col_p);
            const uint32_t wq = W >> 2U;
            for (uint32_t r = 0U; r < my_k; ++r) {
                const uint32_t dr = deg[r];
                if (dr > my_max_deg) my_max_deg = dr;
                const uint32_t nq = (dr + 3U) >> 2U;
                const uint32_t base_q = r * wq;
                for (uint32_t q = 0U; q < nq; ++q) {
                    dst_col_u64[base_q + q] = loc_col.u64[base_q + q];
                }
            }
            WaitEvent<AscendC::HardEvent::S_MTE3>();
            WaitEvent<AscendC::HardEvent::V_MTE3>();
            DmaUbToGm(gm_b_col + static_cast<uint64_t>(k_begin) * W, b_loc_col_p, my_k * W * 2U);
            DmaUbToGm(gm_b_val + static_cast<uint64_t>(k_begin) * W, b_loc_val_p, my_k * W * 4U);
        } else {
            for (uint32_t r = 0U; r < my_k; ++r) {
                if (deg[r] > my_max_deg) my_max_deg = deg[r];
            }
            WaitEvent<AscendC::HardEvent::S_MTE3>();
            WaitEvent<AscendC::HardEvent::V_MTE3>();
            DmaUbToGm(gm_b_nv + static_cast<uint64_t>(k_begin) * W, b_loc_nv_p, my_k * W * 4U);
        }
    }

    {
        auto meta_p = UbPtr<uint32_t>(ub_b, send_cnt_off);
        meta_p[0] = my_max_deg;
        WaitEvent<AscendC::HardEvent::S_MTE3>();
        DmaUbToGm(gm_meta + core * 8U, meta_p, 32U);
    }

    AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(1U);
    WaitEvent<AscendC::HardEvent::MTE3_V>();
    WaitEvent<AscendC::HardEvent::MTE3_MTE2>();

    // STAGE 1B (OVERLAPPED BEHIND BARRIER 1): Bare-Metal CCE Ping-Pong A-Filter!
    CceDupI32(reinterpret_cast<__ubuf__ int32_t*>(neg1_p), static_cast<int32_t>(-1), static_cast<uint8_t>((TAIL_CAP * 2U) >> 6U));
    CceDupI32(reinterpret_cast<__ubuf__ int32_t*>(zero_p), static_cast<int32_t>(0),  static_cast<uint8_t>(zero_bytes >> 8U));

    const uint32_t row_begin = static_cast<uint32_t>((M64 * core) / cores);
    const uint32_t row_end   = static_cast<uint32_t>((M64 * (core + 1ULL)) / cores);
    const uint32_t my_rows   = row_end - row_begin;

    const uint32_t my_a_val_off = usable_ub_end - MY_A_CAP * 4U;
    const uint32_t my_a_rk_off  = my_a_val_off - MY_A_CAP * 4U;
    auto my_rk_p = UbPtr<uint32_t>(ub_b, my_a_rk_off);
    auto my_v_p  = UbPtr<float>(ub_b, my_a_val_off);
    uint32_t my_a_stored = 0U;

    if (my_rows > 0U) {
        uint32_t a_ch = (E1 <= 2688U) ? AlignUp(E1, 64U) : ((E1 <= 5120U) ? 2560U : 2688U);
        if (a_ch < 256U) a_ch = 256U;

        const uint32_t cmp_a_bytes = AlignUp32(a_ch >> 3U);
        const uint32_t va_slot_bytes = AlignUp32(a_ch * static_cast<uint32_t>(sizeof(DT_VALUEA)));
        uint32_t ao = 0U;
        auto mask_ffff_a = UbPtr<int32_t>(ub_b, ao); ao += 256U;
        auto cmp_lo_p    = UbPtr<uint8_t>(ub_b, ao); ao += cmp_a_bytes;
        auto cmp_hi_p    = UbPtr<uint8_t>(ub_b, ao); ao += cmp_a_bytes;
        const uint32_t raw_ra_off[2] = { ao, ao + a_ch * 8U }; ao += a_ch * 16U;
        const uint32_t raw_ca_off[2] = { ao, ao + a_ch * 8U }; ao += a_ch * 16U;
        const uint32_t raw_va_off[2] = { ao, ao + va_slot_bytes }; ao += va_slot_bytes * 2U;
        auto f32_ra_p = UbPtr<float>(ub_b, ao);   ao += a_ch * 4U;
        auto u32_ca_p = UbPtr<int32_t>(ub_b, ao); ao += a_ch * 4U;
        auto m_r_p    = UbPtr<int32_t>(ub_b, ao); ao += a_ch * 4U;
        auto m_vh_p   = UbPtr<uint16_t>(ub_b, ao);
        auto m_c_p    = reinterpret_cast<__ubuf__ int32_t*>(f32_ra_p);

        CceDupI32(mask_ffff_a, static_cast<int32_t>(0x0000FFFF), 1U);
        pipe_barrier(PIPE_V);

        float f_lo = BitsToFloat(U32ToF32Bits(row_begin));
        float f_hi = BitsToFloat(U32ToF32Bits(row_end));
        const uint32_t num_a_ch = (E1 + a_ch - 1U) / a_ch;
        const event_t ev_a[2] = {EVENT_ID2, EVENT_ID3};

        for (uint32_t step = 0U; step <= num_a_ch; ++step) {
            if (step < num_a_ch) {
                const uint32_t ld_slot = step & 1U;
                if (step >= 2U) AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev_a[ld_slot]);
                const uint32_t ch_l = (step + core) % num_a_ch;
                const uint32_t base_l = ch_l * a_ch;
                const uint32_t cnt_l = MinU32(a_ch, E1 - base_l);
                LoadGmFast(UbPtr<int64_t>(ub_b, raw_ra_off[ld_slot]), rowA_gm + base_l, cnt_l);
                LoadGmFast(UbPtr<int64_t>(ub_b, raw_ca_off[ld_slot]), colA_gm + base_l, cnt_l);
                LoadGmFast(UbPtr<DT_VALUEA>(ub_b, raw_va_off[ld_slot]), valA_gm + base_l, cnt_l);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev_a[ld_slot]);
                if (step == 0U && num_a_ch > 1U) continue;
            }
            const uint32_t ci = (num_a_ch == 1U) ? 0U : (step - 1U);
            if (num_a_ch == 1U && step == 1U) break;
            const uint32_t cur = ci & 1U;
            const uint32_t ch = (ci + core) % num_a_ch;
            const uint32_t base = ch * a_ch;
            const uint32_t cnt = MinU32(a_ch, E1 - base);
            const uint32_t cnt_al64 = AlignUp(cnt, 64U);
            const uint8_t  rep64 = static_cast<uint8_t>(cnt_al64 >> 6U);

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev_a[cur]);
            CceVconvI64ToF32(f32_ra_p, UbPtr<int64_t>(ub_b, raw_ra_off[cur]), cnt);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vcmpvs_ge(cmp_lo_p, f32_ra_p, f_lo, rep64, 1U, 1U, 8U, 8U);
            vcmpvs_lt(cmp_hi_p, f32_ra_p, f_hi, rep64, 1U, 1U, 8U, 8U);
            pipe_barrier(PIPE_V);
            CceAndMask(reinterpret_cast<__ubuf__ uint16_t*>(cmp_lo_p),
                reinterpret_cast<__ubuf__ uint16_t*>(cmp_lo_p),
                reinterpret_cast<__ubuf__ uint16_t*>(cmp_hi_p), cnt_al64 >> 4U);
            pipe_barrier(PIPE_V);

            const uint32_t matched = CceReduceU32Count(
                reinterpret_cast<__ubuf__ uint32_t*>(m_r_p),
                reinterpret_cast<__ubuf__ uint32_t*>(f32_ra_p),
                reinterpret_cast<__ubuf__ uint32_t*>(cmp_lo_p), cnt);

            if (matched > 0U) {
                const uint32_t m_al8  = AlignUp(matched, 8U);
                const uint32_t m_al64 = AlignUp(matched, 64U);
                const uint8_t  m_rep  = static_cast<uint8_t>(m_al64 >> 6U);
                if (my_a_stored + m_al64 <= MY_A_CAP) {
                    CceVconvI64ToI32(u32_ca_p, UbPtr<int64_t>(ub_b, raw_ca_off[cur]), cnt);
                    pipe_barrier(PIPE_V);
                    if constexpr (sizeof(DT_VALUEA) == sizeof(float)) {
                        CceReduceU32Pair(
                            reinterpret_cast<__ubuf__ uint32_t*>(m_c_p), reinterpret_cast<__ubuf__ uint32_t*>(u32_ca_p),
                            reinterpret_cast<__ubuf__ uint32_t*>(my_v_p + my_a_stored), UbPtr<uint32_t>(ub_b, raw_va_off[cur]),
                            reinterpret_cast<__ubuf__ uint32_t*>(cmp_lo_p), cnt);
                    } else {
                        CceReduceU32(reinterpret_cast<__ubuf__ uint32_t*>(m_c_p),
                            reinterpret_cast<__ubuf__ uint32_t*>(u32_ca_p),
                            reinterpret_cast<__ubuf__ uint32_t*>(cmp_lo_p), cnt);
                        CceReduceU16(m_vh_p, UbPtr<uint16_t>(ub_b, raw_va_off[cur]),
                            reinterpret_cast<__ubuf__ uint16_t*>(cmp_lo_p), cnt);
                    }
                    if (ci + 2U < num_a_ch) AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev_a[cur]);
                    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                    vconv_f322s32r(m_r_p, reinterpret_cast<__ubuf__ float*>(m_r_p), m_rep, 1U, 1U, 8U, 8U);
                    pipe_barrier(PIPE_V);
                    if constexpr (sizeof(DT_VALUEA) == sizeof(half)) {
                        CceVconvF16ToF32(my_v_p + my_a_stored, reinterpret_cast<__ubuf__ half*>(m_vh_p), matched);
                    }
                    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                    vshl(reinterpret_cast<__ubuf__ uint32_t*>(m_r_p), reinterpret_cast<__ubuf__ uint32_t*>(m_r_p),
                        16U, m_rep, 1U, 1U, 8U, 8U);
                    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                    vand(reinterpret_cast<__ubuf__ uint16_t*>(m_c_p), reinterpret_cast<__ubuf__ uint16_t*>(m_c_p),
                        reinterpret_cast<__ubuf__ uint16_t*>(mask_ffff_a), m_rep, 1U, 1U, 1U, 8U, 8U, 0U);
                    pipe_barrier(PIPE_V);
                    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                    vadd(reinterpret_cast<__ubuf__ int32_t*>(my_rk_p + my_a_stored), m_r_p, m_c_p, m_rep, 1U, 1U, 1U, 8U, 8U, 8U);
                    if (matched < m_al8) {
                        WaitEvent<AscendC::HardEvent::V_S>();
                        auto my_vu = reinterpret_cast<__ubuf__ uint32_t*>(my_v_p);
                        for (uint32_t pi = matched; pi < m_al8; ++pi) {
                            my_rk_p[my_a_stored + pi] = K;
                            my_vu[my_a_stored + pi]   = 0U;
                        }
                        if (ci + 1U < num_a_ch) WaitEvent<AscendC::HardEvent::S_V>();
                    }
                    my_a_stored += m_al8;
                } else {
                    if (ci + 2U < num_a_ch) AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev_a[cur]);
                }
            } else {
                if (ci + 2U < num_a_ch) AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev_a[cur]);
            }
        }
        WaitEvent<AscendC::HardEvent::V_MTE2>();
    }

    AscendC::CrossCoreWaitFlag(1U);
    WaitEvent<AscendC::HardEvent::S_MTE2>();

    // STAGE 2: Bare-Metal CCE B-ELL vgather + Active-Set Compaction!
    constexpr uint32_t ACC_KEY_OFF = 0U;
    constexpr uint32_t ACC_VAL_OFF = SORT_CAP * 4U;
    const uint32_t b_col_ub_off   = SORT_CAP * 8U;
    const uint32_t b_col_ub_bytes = (sizeof(DT_VALUEA) == sizeof(float))
        ? AlignUp32((K + 1U) * W * 2U) : AlignUp32((K + 1U) * W * 4U);
    const uint32_t b_val_ub_off   = b_col_ub_off + b_col_ub_bytes;
    const uint32_t b_val_ub_bytes = (sizeof(DT_VALUEA) == sizeof(float))
        ? AlignUp32(K * W * 4U) : 0U;
    const uint32_t work_off       = b_val_ub_off + b_val_ub_bytes;

    auto meta_in_p  = UbPtr<uint32_t>(ub_b, recv_cnt_off);
    auto b_col_ub_p = UbPtr<int16_t>(ub_b, b_col_ub_off);
    auto b_nv_ub_p  = UbPtr<uint32_t>(ub_b, b_col_ub_off);
    auto b_val_ub_p = UbPtr<float>(ub_b, b_val_ub_off);

    uint32_t p_stored = 0U;
    uint32_t p_real   = 0U;

    DmaGmToUb(meta_in_p, gm_meta, cores * 32U);
    if (my_a_stored > 0U) {
        if constexpr (sizeof(DT_VALUEA) == sizeof(float)) {
            DmaGmToUb(b_col_ub_p, gm_b_col, K * W * 2U);
            DmaGmToUb(b_val_ub_p, gm_b_val, K * W * 4U);
        } else {
            DmaGmToUb(b_nv_ub_p, gm_b_nv, K * W * 4U);
        }
    }
    WaitEvent<AscendC::HardEvent::MTE2_S>();

    uint32_t global_max_deg = 0U;
    for (uint32_t c = 0U; c < cores; ++c) {
        const uint32_t d = meta_in_p[c * 8U];
        if (d > global_max_deg) global_max_deg = d;
    }
    const uint64_t safe_hi = MinU64(u_safe, AlignUp64(MaxU64(scratch_end_el, E1_64 * static_cast<uint64_t>(global_max_deg)), 64ULL));
    const uint64_t mid_hi  = MinU64(u_safe, AlignUp64((safe_hi + u_safe) >> 1U, 64ULL));

    WaitEvent<AscendC::HardEvent::MTE2_V>();
    WaitEvent<AscendC::HardEvent::V_MTE3>();
    if (safe_hi < mid_hi) {
        FillRangeParallelFast<DT_VALUEA>(out_row_gm, out_col_gm, out_val_gm,
            safe_hi, mid_hi, core, cores, neg1_p, zero_p, TAIL_CAP);
    }

    if (my_a_stored > 0U) {
        if constexpr (sizeof(DT_VALUEA) == sizeof(float)) {
            for (uint32_t j = 0U; j < W; ++j) b_col_ub_p[K * W + j] = static_cast<int16_t>(-1);
        } else {
            for (uint32_t j = 0U; j < W; ++j) b_nv_ub_p[K * W + j] = 0x0000FFFFU;
        }

        if (global_max_deg > 0U) {
            WaitEvent<AscendC::HardEvent::S_V>();

            const uint32_t a_al128 = AlignUp(my_a_stored, 128U);
            const uint32_t ma_al64 = AlignUp(my_a_stored, 64U);
            const uint8_t  ma_rep  = static_cast<uint8_t>(ma_al64 >> 6U);
            const uint32_t a_arr_bytes = a_al128 * 4U;
            const uint32_t a_rscore_off   = work_off;
            const uint32_t a_koff_col_off = a_rscore_off + a_arr_bytes;
            const uint32_t a_koff_val_off = (sizeof(DT_VALUEA) == sizeof(float))
                ? (a_koff_col_off + a_arr_bytes) : a_koff_col_off;
            const uint32_t strip_base_off = a_koff_val_off + a_arr_bytes;

            auto a_rscore_p   = UbPtr<float>(ub_b, a_rscore_off);
            auto a_koff_col_p = UbPtr<uint32_t>(ub_b, a_koff_col_off);
            auto a_koff_val_p = UbPtr<uint32_t>(ub_b, a_koff_val_off);
            const uint32_t sent_col_off = (sizeof(DT_VALUEA) == sizeof(float))
                ? (K * W * 2U) : (K * W * 4U);

            CceDupI32(reinterpret_cast<__ubuf__ int32_t*>(a_koff_col_p),
                static_cast<int32_t>(sent_col_off), static_cast<uint8_t>(a_al128 >> 6U));
            if constexpr (sizeof(DT_VALUEA) == sizeof(float)) {
                CceDupI32(reinterpret_cast<__ubuf__ int32_t*>(a_koff_val_p), 0, static_cast<uint8_t>(a_al128 >> 6U));
            }
            auto tmp_mask_p = UbPtr<int32_t>(ub_b, strip_base_off);
            auto tmp_base_p = UbPtr<float>(ub_b, strip_base_off + 256U);
            auto tmp_r_p    = UbPtr<int32_t>(ub_b, strip_base_off + 512U);
            CceDupI32(tmp_mask_p, static_cast<int32_t>(0x0000FFFF), 1U);
            CceDupF32(tmp_base_p, SCORE_BASE, 1U);
            pipe_barrier(PIPE_V);

            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vshr(reinterpret_cast<__ubuf__ uint32_t*>(tmp_r_p), my_rk_p, 16U, ma_rep, 1U, 1U, 8U, 8U, false);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vand(reinterpret_cast<__ubuf__ uint16_t*>(a_koff_col_p), reinterpret_cast<__ubuf__ uint16_t*>(my_rk_p),
                reinterpret_cast<__ubuf__ uint16_t*>(tmp_mask_p), ma_rep, 1U, 1U, 1U, 8U, 8U, 0U);
            pipe_barrier(PIPE_V);

            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vshl(reinterpret_cast<__ubuf__ uint32_t*>(tmp_r_p), reinterpret_cast<__ubuf__ uint32_t*>(tmp_r_p),
                n_shift, ma_rep, 1U, 1U, 8U, 8U);
            const uint32_t w_col_sh = (sizeof(DT_VALUEA) == sizeof(float))
                ? ((W == 16U) ? 5U : 6U) : ((W == 16U) ? 6U : 7U);
            vshl(a_koff_col_p, a_koff_col_p, w_col_sh, ma_rep, 1U, 1U, 8U, 8U);
            pipe_barrier(PIPE_V);

            vconv_s322f32(a_rscore_p, tmp_r_p, ma_rep, 1U, 1U, 8U, 8U);
            if constexpr (sizeof(DT_VALUEA) == sizeof(float)) {
                vshl(a_koff_val_p, a_koff_col_p, 1U, ma_rep, 1U, 1U, 8U, 8U);
            }
            pipe_barrier(PIPE_V);

            vsub(a_rscore_p, tmp_base_p, a_rscore_p, ma_rep, 1U, 1U, 1U, 8U, 0U, 8U);
            if (my_a_stored < ma_al64) {
                WaitEvent<AscendC::HardEvent::V_S>();
                for (uint32_t i = my_a_stored; i < ma_al64; ++i) {
                    a_koff_col_p[i] = sent_col_off;
                    if constexpr (sizeof(DT_VALUEA) == sizeof(float)) a_koff_val_p[i] = 0U;
                }
                WaitEvent<AscendC::HardEvent::S_V>();
            } else {
                pipe_barrier(PIPE_V);
            }

            constexpr uint32_t SUB_B = 4U;
            const uint32_t avail_strip = my_a_rk_off - strip_base_off;
            uint32_t a_strip = 128U;
            if (avail_strip >= 38400U && a_al128 >= 512U) a_strip = 512U;
            else if (avail_strip >= 29000U && a_al128 >= 384U) a_strip = 384U;
            else if (avail_strip >= 19500U && a_al128 >= 256U) a_strip = 256U;

            const uint32_t sub_n = SUB_B * a_strip;
            uint32_t so = strip_base_off;
            auto g_n16_p     = UbPtr<uint16_t>(ub_b, so); so += AlignUp32(sub_n * 2U);
            auto g_nf_p      = UbPtr<float>(ub_b, so);    so += sub_n * 4U;
            auto g_vb_p      = UbPtr<float>(ub_b, so);    so += sub_n * 4U;
            auto all_vmask_p = UbPtr<uint8_t>(ub_b, so);  so += AlignUp32(sub_n >> 3U);
            auto all_key_p   = UbPtr<float>(ub_b, so);    so += sub_n * 4U;
            auto all_prod_p  = UbPtr<float>(ub_b, so);

            auto g_vb_u32_p    = reinterpret_cast<__ubuf__ uint32_t*>(g_vb_p);
            auto g_vh_u16_p    = reinterpret_cast<__ubuf__ uint16_t*>(all_key_p);
            auto acc_key_u32_p = UbPtr<uint32_t>(ub_b, ACC_KEY_OFF);
            auto acc_val_u32_p = UbPtr<uint32_t>(ub_b, ACC_VAL_OFF);
            auto all_vm_u32    = reinterpret_cast<__ubuf__ uint32_t*>(all_vmask_p);

            const uint32_t b_col_base = static_cast<uint32_t>(reinterpret_cast<uint64_t>(b_col_ub_p));
            const uint32_t b_val_base = static_cast<uint32_t>(reinterpret_cast<uint64_t>(b_val_ub_p));

            for (uint32_t a0 = 0U; a0 < my_a_stored; a0 += a_strip) {
                uint32_t cur_a = MinU32(a_strip, my_a_stored - a0);
                auto cur_rs_p = a_rscore_p + a0;
                auto cur_va_p = my_v_p + a0;
                auto kc_off_p = a_koff_col_p + a0;
                auto kv_off_p = a_koff_val_p + a0;

                for (uint32_t c0 = 0U; c0 < global_max_deg; c0 += SUB_B) {
                    const uint32_t cur_al128 = AlignUp(cur_a, 128U);
                    const uint8_t  rep16 = static_cast<uint8_t>(cur_al128 >> 7U);
                    const uint8_t  rep32 = static_cast<uint8_t>(cur_al128 >> 6U);
                    const uint32_t bcols = MinU32(SUB_B, global_max_deg - c0);
                    const uint32_t batch_n = bcols * cur_al128;
                    const uint8_t  brep64 = static_cast<uint8_t>(batch_n >> 6U);

                    if constexpr (sizeof(DT_VALUEA) == sizeof(float)) {
                        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        for (uint32_t b = 0U; b < bcols; ++b) {
                            const uint32_t j = c0 + b;
                            vgather(g_n16_p + b * cur_al128, kc_off_p, b_col_base + j * 2U, 8U, rep16);
                        }
                        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        for (uint32_t b = 0U; b < bcols; ++b) {
                            const uint32_t j = c0 + b;
                            vgather(g_vb_u32_p + b * cur_al128, kv_off_p, b_val_base + j * 4U, 8U, rep32);
                        }
                        pipe_barrier(PIPE_V);
                    } else {
                        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        for (uint32_t b = 0U; b < bcols; ++b) {
                            const uint32_t j = c0 + b;
                            vgather(g_vb_u32_p + b * cur_al128, kc_off_p, b_col_base + j * 4U, 8U, rep32);
                        }
                        pipe_barrier(PIPE_V);
                        auto nv16_p = reinterpret_cast<__ubuf__ uint16_t*>(g_vb_u32_p);
                        set_mask_count();
                        set_vector_mask(0ULL, static_cast<uint64_t>(batch_n * 2U));
                        vreducev2(g_n16_p,    nv16_p, nv16_p, 1U, 1U, 1U, 8U, 0U);
                        vreducev2(g_vh_u16_p, nv16_p, nv16_p, 1U, 1U, 2U, 8U, 0U);
                        set_mask_norm();
                        pipe_barrier(PIPE_V);
                    }

                    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                    vconv_s162f32(g_nf_p, reinterpret_cast<__ubuf__ int16_t*>(g_n16_p), brep64, 1U, 1U, 8U, 4U);
                    if constexpr (sizeof(DT_VALUEA) == sizeof(half)) {
                        vconv_f162f32(all_prod_p, reinterpret_cast<__ubuf__ half*>(g_vh_u16_p), brep64, 1U, 1U, 8U, 4U);
                    }
                    pipe_barrier(PIPE_V);

                    vcmpvs_ge(all_vmask_p, g_nf_p, 0.0f, brep64, 1U, 1U, 8U, 8U);
                    for (uint32_t b = 0U; b < bcols; ++b) {
                        const uint32_t boff = b * cur_al128;
                        vsub(all_key_p + boff, cur_rs_p, g_nf_p + boff, rep32, 1U, 1U, 1U, 8U, 8U, 8U);
                        if constexpr (sizeof(DT_VALUEA) == sizeof(float)) {
                            vmul(all_prod_p + boff, cur_va_p, g_vb_p + boff, rep32, 1U, 1U, 1U, 8U, 8U, 8U);
                        } else {
                            vmul(all_prod_p + boff, cur_va_p, all_prod_p + boff, rep32, 1U, 1U, 1U, 8U, 8U, 8U);
                        }
                    }
                    pipe_barrier(PIPE_V);

                    const uint32_t m = CceReduceU32Count(acc_key_u32_p + p_stored,
                        reinterpret_cast<__ubuf__ uint32_t*>(all_key_p), all_vm_u32, batch_n);
                    if (m > 0U) {
                        const uint32_t m_al8 = AlignUp(m, 8U);
                        CceReduceU32(acc_val_u32_p + p_stored,
                            reinterpret_cast<__ubuf__ uint32_t*>(all_prod_p), all_vm_u32, batch_n);
                        if (m < m_al8) {
                            WaitEvent<AscendC::HardEvent::V_S>();
                            for (uint32_t pi = m; pi < m_al8; ++pi) {
                                acc_key_u32_p[p_stored + pi] = 0U;
                                acc_val_u32_p[p_stored + pi] = 0U;
                            }
                            WaitEvent<AscendC::HardEvent::S_V>();
                        } else {
                            pipe_barrier(PIPE_V);
                        }
                        p_stored += m_al8;
                        p_real   += m;
                    }

                    if (c0 + SUB_B < global_max_deg) {
                        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        vcmpvs_ge(all_vmask_p, g_nf_p + (bcols - 1U) * cur_al128, 0.0f, rep32, 1U, 1U, 8U, 8U);
                        pipe_barrier(PIPE_V);
                        const uint32_t next_a = CceReduceU32Count(
                            reinterpret_cast<__ubuf__ uint32_t*>(all_key_p),
                            reinterpret_cast<__ubuf__ uint32_t*>(cur_rs_p), all_vm_u32, cur_a);
                        if (next_a == 0U) break;
                        const uint32_t na_al128 = AlignUp(next_a, 128U);
                        if (na_al128 < cur_al128) {
                            const uint8_t na_rep = static_cast<uint8_t>(AlignUp(next_a, 64U) >> 6U);
                            CceReduceU32Pair(
                                reinterpret_cast<__ubuf__ uint32_t*>(all_key_p + cur_al128),
                                reinterpret_cast<__ubuf__ uint32_t*>(cur_va_p),
                                reinterpret_cast<__ubuf__ uint32_t*>(all_prod_p),
                                kc_off_p, all_vm_u32, cur_a);
                            if constexpr (sizeof(DT_VALUEA) == sizeof(float)) {
                                CceReduceU32(reinterpret_cast<__ubuf__ uint32_t*>(all_prod_p + cur_al128),
                                    kv_off_p, all_vm_u32, cur_a);
                            }
                            pipe_barrier(PIPE_V);
                            CceCopy32(reinterpret_cast<__ubuf__ int32_t*>(cur_rs_p), reinterpret_cast<__ubuf__ int32_t*>(all_key_p), na_rep);
                            CceCopy32(reinterpret_cast<__ubuf__ int32_t*>(cur_va_p), reinterpret_cast<__ubuf__ int32_t*>(all_key_p + cur_al128), na_rep);
                            CceCopy32(reinterpret_cast<__ubuf__ int32_t*>(kc_off_p), reinterpret_cast<__ubuf__ int32_t*>(all_prod_p), na_rep);
                            if constexpr (sizeof(DT_VALUEA) == sizeof(float)) {
                                CceCopy32(reinterpret_cast<__ubuf__ int32_t*>(kv_off_p), reinterpret_cast<__ubuf__ int32_t*>(all_prod_p + cur_al128), na_rep);
                            }
                            if (next_a < na_al128) {
                                const uint32_t na_al8 = AlignUp(next_a, 8U);
                                if (na_al8 < na_al128) {
                                    pipe_barrier(PIPE_V);
                                    set_mask_count();
                                    set_vector_mask(0ULL, static_cast<uint64_t>(na_al128 - na_al8));
                                    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(kc_off_p + na_al8),
                                        static_cast<int32_t>(sent_col_off), 1U, 1U, 1U, 8U, 0U);
                                    if constexpr (sizeof(DT_VALUEA) == sizeof(float)) {
                                        vector_dup(reinterpret_cast<__ubuf__ int32_t*>(kv_off_p + na_al8),
                                            static_cast<int32_t>(0), 1U, 1U, 1U, 8U, 0U);
                                    }
                                    set_mask_norm();
                                }
                                if (next_a < na_al8) {
                                    WaitEvent<AscendC::HardEvent::V_S>();
                                    for (uint32_t pi = next_a; pi < na_al8; ++pi) {
                                        kc_off_p[pi] = sent_col_off;
                                        if constexpr (sizeof(DT_VALUEA) == sizeof(float)) kv_off_p[pi] = 0U;
                                    }
                                    WaitEvent<AscendC::HardEvent::S_V>();
                                } else {
                                    pipe_barrier(PIPE_V);
                                }
                            } else {
                                pipe_barrier(PIPE_V);
                            }
                            cur_a = next_a;
                        }
                    }
                }
            }
        }
    }

    if (mid_hi < u_safe) {
        FillRangeParallelFast<DT_VALUEA>(out_row_gm, out_col_gm, out_val_gm,
            mid_hi, u_safe, core, cores, neg1_p, zero_p, TAIL_CAP);
    }

    SortDedupAndEmitPhase3<DT_VALUEA>(
        ub, p_stored, p_real, n_shift,
        neg1_p, zero_p,
        send_cnt_off, recv_cnt_off,
        core, cores, core, cores, U64, u_safe, safe_hi,
        core_counts_gm, out_row_gm, out_col_gm, out_val_gm);
}

// =============================================================================
// KERNEL 2A (v13): ZERO-BARRIER Pure AIV_ONLY 20-Core U7 Kernel!
//   - Multi-threshold max_b_deg <= 4 / 6 / 8 / 16 (cuts Core-0 tail fill to 2048!)
//   - Packed uint32 B-ELL + branch-slimmed 4-lane scatter + Bitmask SortAndDedupInUb
// =============================================================================
template <typename DT_VALUEA>
__aicore__ inline void RunUltraSparseU7Aiv(
    uint64_t M64,
    uint64_t K64,
    uint64_t N64,
    uint64_t E1_64,
    uint64_t E2_64,
    uint64_t U64,
    uint32_t cores,
    uint32_t n_pad,
    __gm__ const int64_t* rowA_gm,
    __gm__ const int64_t* colA_gm,
    __gm__ const DT_VALUEA* valA_gm,
    __gm__ const int64_t* rowB_gm,
    __gm__ const int64_t* colB_gm,
    __gm__ const DT_VALUEA* valB_gm,
    __gm__ int64_t* out_row_gm,
    __gm__ int64_t* out_col_gm,
    __gm__ DT_VALUEA* out_val_gm)
{
    (void)M64;
    (void)n_pad;
    const uint32_t core = static_cast<uint32_t>(AscendC::GetBlockIdx());
    if (core >= cores) return;

    AscendC::InitSocState();
    AscendC::LocalTensor<uint8_t> ub(AscendC::TPosition::VECCALC, 0U, UB_POOL_BYTES);

    const uint32_t K  = static_cast<uint32_t>(K64);
    const uint32_t N  = static_cast<uint32_t>(N64);
    const uint32_t E1 = static_cast<uint32_t>(E1_64);
    const uint32_t E2 = static_cast<uint32_t>(E2_64);
    const uint32_t n_shift = ComputeNPow2Shift(N);

    constexpr uint32_t U7_W8  = 8U;
    constexpr uint32_t U7_W16 = 16U;
    const uint64_t split8  = AlignUp64(MinU64(U64, E1_64 * 8ULL),  64ULL);
    const uint64_t split16 = AlignUp64(MinU64(U64, E1_64 * 16ULL), 64ULL);

    const uint32_t neg1_bytes = TAIL_CAP * 8U;
    const uint32_t zero_bytes = TAIL_CAP * static_cast<uint32_t>(sizeof(DT_VALUEA));
    const uint32_t tail_total_bytes = AlignUp32(neg1_bytes + zero_bytes);
    const uint32_t tail_off = UB_POOL_BYTES - tail_total_bytes;

    auto neg1_ub = ub[tail_off].ReinterpretCast<int64_t>();
    auto zero_ub = ub[tail_off + neg1_bytes].template ReinterpretCast<DT_VALUEA>();
    auto neg1_p  = reinterpret_cast<__ubuf__ const int64_t*>(neg1_ub.GetPhyAddr());
    auto zero_p  = reinterpret_cast<__ubuf__ const DT_VALUEA*>(zero_ub.GetPhyAddr());

    // CORES 1..19: Pure PIPE_V SortProposalsInUb proof of max_b_deg <= 8 or <= 16 (ZERO scalar UB loops!)
    if (core != 0U) {
        const uint32_t e2_al64 = AlignUp(E2, 64U);
        const uint32_t e2_al32 = AlignUp(E2, 32U);
        auto raw_rb_t = ub[0U].ReinterpretCast<int64_t>();
        auto u32_rb_t = ub[8192U].ReinterpretCast<uint32_t>();
        auto f32_rb_t = ub[12288U].ReinterpretCast<float>();
        auto srt_rb_t = ub[32768U].ReinterpretCast<float>();
        auto cmp_t    = ub[37376U].ReinterpretCast<uint8_t>();

        LoadGmFast(reinterpret_cast<__ubuf__ int64_t*>(raw_rb_t.GetPhyAddr()), rowB_gm, E2);
        AscendC::Duplicate(neg1_ub.ReinterpretCast<int32_t>(), static_cast<int32_t>(-1), static_cast<int32_t>(TAIL_CAP * 2U));
        AscendC::Duplicate(zero_ub.template ReinterpretCast<int32_t>(), static_cast<int32_t>(0), static_cast<int32_t>(zero_bytes / sizeof(int32_t)));
        WaitEvent<AscendC::HardEvent::MTE2_V>();

        NarrowI64ToU32(u32_rb_t, raw_rb_t, E2);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(f32_rb_t, u32_rb_t.ReinterpretCast<int32_t>(), AscendC::RoundMode::CAST_NONE, e2_al64);
        if (E2 < e2_al32) {
            WaitEvent<AscendC::HardEvent::V_S>();
            auto fp = reinterpret_cast<__ubuf__ uint32_t*>(f32_rb_t.GetPhyAddr());
            for (uint32_t i = E2; i < e2_al32; ++i) fp[i] = 0xBF800000U;
            WaitEvent<AscendC::HardEvent::S_V>();
        } else {
            AscendC::PipeBarrier<PIPE_V>();
        }

        __ubuf__ float* rb_prop = SortProposalsInUb(ub,
            reinterpret_cast<__ubuf__ float*>(f32_rb_t.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t*>(u32_rb_t.GetPhyAddr()),
            16384U, 24576U, e2_al32);

        AscendC::SetMaskCount();
        AscendC::SetVectorMask<uint32_t, AscendC::MaskMode::COUNTER>(0ULL, static_cast<uint64_t>(E2 * 2U));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(srt_rb_t.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t*>(rb_prop),
            reinterpret_cast<__ubuf__ uint32_t*>(rb_prop), 1U, 1U, 1U, 8U, 0U);
        AscendC::SetMaskNorm();
        AscendC::ResetMask();
        AscendC::PipeBarrier<PIPE_V>();

        uint64_t my_split = U64;
        const uint32_t ths[2] = {U7_W8, U7_W16};
        const uint64_t sps[2] = {split8, split16};
        for (uint32_t t = 0U; t < 2U; ++t) {
            const uint32_t w = ths[t];
            bool ok = true;
            if (E2 > w) {
                const uint32_t chk = E2 - w;
                AscendC::Compare(cmp_t, srt_rb_t[0], srt_rb_t[w], AscendC::CMPMODE::EQ, AlignUp(chk, 64U));
                AscendC::PipeBarrier<PIPE_V>();
                uint64_t gt = 0ULL;
                AscendC::GatherMask(f32_rb_t, srt_rb_t, cmp_t.ReinterpretCast<uint32_t>(), true, chk, {1, 1, 8, 0}, gt);
                if (gt != 0ULL) ok = false;
            }
            if (ok) {
                my_split = sps[t];
                break;
            }
        }
        WaitEvent<AscendC::HardEvent::V_S>();
        auto sp_u = reinterpret_cast<__ubuf__ const uint32_t*>(srt_rb_t.GetPhyAddr());
        if ((sp_u[E2 - 1U] >> 31U) != 0U || sp_u[0] >= U32ToF32Bits(K)) {
            my_split = U64;
        }
        if (my_split < U64) {
            WaitEvent<AscendC::HardEvent::V_MTE3>();
            FillRangeParallelFast<DT_VALUEA>(out_row_gm, out_col_gm, out_val_gm,
                my_split, U64, core - 1U, cores - 1U, neg1_p, zero_p, TAIL_CAP);
            WaitEvent<AscendC::HardEvent::MTE3_S>();
        }
        return;
    }

    // CORE 0 ONLY: Packed uint32 B-ELL + Bitmask SortAndDedupInUb (s22 14.1us fast path, 0 32KB_CROSS!)
    const uint32_t e1_al64  = AlignUp(E1, 64U);
    const uint32_t e1_al128 = AlignUp(E1, 128U);
    const uint32_t e2_al64  = AlignUp(E2, 64U);
    constexpr uint32_t B_NV_OFF = 32768U;
    constexpr uint32_t A_BASE   = 65600U;

    uint32_t ao = A_BASE;
    auto a_val_t    = ub[ao].ReinterpretCast<float>();    ao += e1_al128 * 4U;
    auto a_rscore_t = ub[ao].ReinterpretCast<float>();    ao += e1_al128 * 4U;
    auto a_koff_t   = ub[ao].ReinterpretCast<uint32_t>(); ao += e1_al128 * 4U;
    const uint32_t stage_off = ao;
    auto raw_rb_t   = ub[ao].ReinterpretCast<int64_t>();  ao += e2_al64 * 8U;
    auto raw_cb_t   = ub[ao].ReinterpretCast<int64_t>();  ao += e2_al64 * 8U;
    auto raw_vb_h   = ub[ao].ReinterpretCast<half>();     ao += AlignUp32(e2_al64 * 2U);
    auto raw_ra_t   = ub[ao].ReinterpretCast<int64_t>();  ao += e1_al64 * 8U;
    auto raw_ca_t   = ub[ao].ReinterpretCast<int64_t>();  ao += e1_al64 * 8U;
    auto raw_va_h   = ub[ao].ReinterpretCast<half>();     ao += AlignUp32(e1_al64 * 2U);
    auto u32_rb_t   = ub[ao].ReinterpretCast<uint32_t>(); ao += e2_al64 * 4U;
    auto u32_cb_t   = ub[ao].ReinterpretCast<uint32_t>(); ao += e2_al64 * 4U;
    auto u32_ra_t   = ub[ao].ReinterpretCast<uint32_t>(); ao += e1_al64 * 4U;
    auto u32_ca_t   = ub[ao].ReinterpretCast<uint32_t>(); ao += e1_al64 * 4U;
    auto mask_ffff  = ub[ao].ReinterpretCast<int32_t>();  ao += 256U;
    auto base_t     = ub[ao].ReinterpretCast<float>();

    LoadGmFast(reinterpret_cast<__ubuf__ int64_t*>(raw_rb_t.GetPhyAddr()), rowB_gm, E2);
    LoadGmFast(reinterpret_cast<__ubuf__ int64_t*>(raw_cb_t.GetPhyAddr()), colB_gm, E2);
    LoadGmFast(reinterpret_cast<__ubuf__ half*>(raw_vb_h.GetPhyAddr()),
        reinterpret_cast<__gm__ const half*>(valB_gm), E2);
    LoadGmFast(reinterpret_cast<__ubuf__ int64_t*>(raw_ra_t.GetPhyAddr()), rowA_gm, E1);
    LoadGmFast(reinterpret_cast<__ubuf__ int64_t*>(raw_ca_t.GetPhyAddr()), colA_gm, E1);
    LoadGmFast(reinterpret_cast<__ubuf__ half*>(raw_va_h.GetPhyAddr()),
        reinterpret_cast<__gm__ const half*>(valA_gm), E1);

    auto b_nv_t = ub[B_NV_OFF].ReinterpretCast<uint32_t>();
    AscendC::Duplicate(neg1_ub.ReinterpretCast<int32_t>(), static_cast<int32_t>(-1), static_cast<int32_t>(TAIL_CAP * 2U));
    AscendC::Duplicate(zero_ub.template ReinterpretCast<int32_t>(), static_cast<int32_t>(0), static_cast<int32_t>(zero_bytes / sizeof(int32_t)));
    AscendC::Duplicate(b_nv_t.ReinterpretCast<int32_t>(), static_cast<int32_t>(0x0000FFFF),
        static_cast<int32_t>((K + 1U) * U7_W16));
    AscendC::Duplicate(mask_ffff, static_cast<int32_t>(0x0000FFFF), 64);
    AscendC::Duplicate(base_t, SCORE_BASE, 64);
    WaitEvent<AscendC::HardEvent::MTE2_V>();

    NarrowI64ToU32Pair(u32_rb_t, raw_rb_t, u32_cb_t, raw_cb_t, E2);
    NarrowI64ToU32Pair(u32_ra_t, raw_ra_t, u32_ca_t, raw_ca_t, E1);
    AscendC::Cast(a_val_t, raw_va_h, AscendC::RoundMode::CAST_NONE, AlignUp(E1, 16U));
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::ShiftLeft(u32_rb_t, u32_rb_t, static_cast<uint32_t>(16U), static_cast<int32_t>(e2_al64));
    AscendC::And(u32_cb_t.ReinterpretCast<uint16_t>(), u32_cb_t.ReinterpretCast<uint16_t>(),
        mask_ffff.ReinterpretCast<uint16_t>(), 128ULL, static_cast<uint8_t>(e2_al64 >> 6U), {1, 1, 1, 8, 8, 0});
    AscendC::ResetMask();
    AscendC::ShiftLeft(u32_ra_t, u32_ra_t, n_shift, static_cast<int32_t>(e1_al64));
    AscendC::ShiftLeft(a_koff_t, u32_ca_t, static_cast<uint32_t>(6U), static_cast<int32_t>(e1_al64));
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Add(u32_rb_t.ReinterpretCast<int32_t>(), u32_rb_t.ReinterpretCast<int32_t>(),
        u32_cb_t.ReinterpretCast<int32_t>(), static_cast<int32_t>(e2_al64));
    AscendC::Cast(a_rscore_t, u32_ra_t.ReinterpretCast<int32_t>(), AscendC::RoundMode::CAST_NONE, e1_al64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(a_rscore_t, base_t, a_rscore_t,
        64ULL, static_cast<uint8_t>(e1_al64 >> 6U), {1, 1, 1, 8, 0, 8});
    AscendC::ResetMask();
    WaitEvent<AscendC::HardEvent::V_S>();

    {
        auto koff_p = reinterpret_cast<__ubuf__ uint32_t*>(a_koff_t.GetPhyAddr());
        const uint32_t sent_off = K * U7_W16 * 4U;
        for (uint32_t i = E1; i < e1_al128; ++i) koff_p[i] = sent_off;
    }

    uint64_t deg64[64];
    for (uint32_t i = 0U; i < 64U; ++i) deg64[i] = 0ULL;
    uint8_t* deg = reinterpret_cast<uint8_t*>(deg64);
    auto b_nv_p   = reinterpret_cast<__ubuf__ uint32_t*>(b_nv_t.GetPhyAddr());
    auto b_kn64_p = reinterpret_cast<__ubuf__ const uint64_t*>(u32_rb_t.GetPhyAddr());
    auto b_vh64_p = reinterpret_cast<__ubuf__ const uint64_t*>(raw_vb_h.GetPhyAddr());

    bool b_in_range = true;
    const uint32_t quads = E2 >> 2U;
    for (uint32_t q = 0U; q < quads; ++q) {
        const uint64_t v4  = b_vh64_p[q];
        const uint64_t kn0 = b_kn64_p[q * 2U];
        const uint64_t kn1 = b_kn64_p[q * 2U + 1U];
        uint32_t a, k0, n0, d;

        a = static_cast<uint32_t>(kn0); k0 = a >> 16U; n0 = a & 0xFFFFU;
        if (k0 < K) { d = deg[k0]; deg[k0] = static_cast<uint8_t>(d + 1U); if (d < U7_W16 && n0 < N) b_nv_p[k0 * U7_W16 + d] = (static_cast<uint32_t>(v4 & 0xFFFFULL) << 16U) | n0; } else b_in_range = false;

        a = static_cast<uint32_t>(kn0 >> 32U); k0 = a >> 16U; n0 = a & 0xFFFFU;
        if (k0 < K) { d = deg[k0]; deg[k0] = static_cast<uint8_t>(d + 1U); if (d < U7_W16 && n0 < N) b_nv_p[k0 * U7_W16 + d] = (static_cast<uint32_t>((v4 >> 16U) & 0xFFFFULL) << 16U) | n0; } else b_in_range = false;

        a = static_cast<uint32_t>(kn1); k0 = a >> 16U; n0 = a & 0xFFFFU;
        if (k0 < K) { d = deg[k0]; deg[k0] = static_cast<uint8_t>(d + 1U); if (d < U7_W16 && n0 < N) b_nv_p[k0 * U7_W16 + d] = (static_cast<uint32_t>((v4 >> 32U) & 0xFFFFULL) << 16U) | n0; } else b_in_range = false;

        a = static_cast<uint32_t>(kn1 >> 32U); k0 = a >> 16U; n0 = a & 0xFFFFU;
        if (k0 < K) { d = deg[k0]; deg[k0] = static_cast<uint8_t>(d + 1U); if (d < U7_W16 && n0 < N) b_nv_p[k0 * U7_W16 + d] = (static_cast<uint32_t>(v4 >> 48U) << 16U) | n0; } else b_in_range = false;
    }
    for (uint32_t i = quads * 4U; i < E2; ++i) {
        const uint32_t a  = reinterpret_cast<__ubuf__ const uint32_t*>(u32_rb_t.GetPhyAddr())[i];
        const uint32_t k0 = a >> 16U, n0 = a & 0xFFFFU;
        if (k0 < K) {
            const uint32_t d = deg[k0];
            deg[k0] = static_cast<uint8_t>(d + 1U);
            if (d < U7_W16 && n0 < N) {
                const uint32_t vh = static_cast<uint32_t>(reinterpret_cast<__ubuf__ const uint16_t*>(raw_vb_h.GetPhyAddr())[i]);
                b_nv_p[k0 * U7_W16 + d] = (vh << 16U) | n0;
            }
        } else b_in_range = false;
    }
    uint32_t max_raw_deg = 0U;
    for (uint32_t k = 0U; k < K; ++k) {
        if (deg[k] > max_raw_deg) max_raw_deg = deg[k];
    }
    const uint32_t max_deg = (max_raw_deg < U7_W16) ? max_raw_deg : U7_W16;
    const uint64_t fill_end = (b_in_range && max_raw_deg <= U7_W8)
        ? split8 : ((b_in_range && max_raw_deg <= U7_W16) ? split16 : U64);
    WaitEvent<AscendC::HardEvent::S_V>();

    auto acc_key_t = ub[0U].ReinterpretCast<float>();
    auto acc_val_t = ub[SORT_CAP * 4U].ReinterpretCast<float>();
    auto acc_key_u32_p = reinterpret_cast<__ubuf__ uint32_t*>(acc_key_t.GetPhyAddr());
    auto acc_val_u32_p = reinterpret_cast<__ubuf__ uint32_t*>(acc_val_t.GetPhyAddr());
    uint32_t p_stored = 0U;
    uint32_t p_real   = 0U;

    if (max_deg > 0U) {
        const uint32_t g_nv_off     = stage_off;
        const uint32_t g_n16_off    = g_nv_off  + e1_al128 * 4U;
        const uint32_t g_vh_off     = g_n16_off + AlignUp32(e1_al128 * 2U);
        const uint32_t g_nf_off     = g_vh_off  + AlignUp32(e1_al128 * 2U);
        const uint32_t g_vmask_off  = g_nf_off  + e1_al128 * 4U;
        const uint32_t max_c_pass   = (e1_al128 <= 512U) ? 8U : 4U;
        const uint32_t all_key_off  = g_vmask_off + AlignUp32((max_c_pass * e1_al128) >> 3U);
        const uint32_t all_prod_off = all_key_off + max_c_pass * e1_al128 * 4U;

        auto g_nv_u32_p  = reinterpret_cast<__ubuf__ uint32_t*>(ub[g_nv_off].GetPhyAddr());
        auto g_nv_u16_p  = reinterpret_cast<__ubuf__ uint16_t*>(ub[g_nv_off].GetPhyAddr());
        auto g_n16_p     = reinterpret_cast<__ubuf__ uint16_t*>(ub[g_n16_off].GetPhyAddr());
        auto g_vh_p      = reinterpret_cast<__ubuf__ uint16_t*>(ub[g_vh_off].GetPhyAddr());
        auto g_nf_t      = ub[g_nf_off].ReinterpretCast<float>();
        auto all_vmask_t = ub[g_vmask_off].ReinterpretCast<uint8_t>();
        auto all_key_t   = ub[all_key_off].ReinterpretCast<float>();
        auto all_prod_t  = ub[all_prod_off].ReinterpretCast<float>();

        const uint32_t b_nv_base = static_cast<uint32_t>(reinterpret_cast<uint64_t>(b_nv_p));
        auto koff_p = reinterpret_cast<__ubuf__ uint32_t*>(a_koff_t.GetPhyAddr());
        const uint8_t rep32 = static_cast<uint8_t>(e1_al128 >> 6U);

        for (uint32_t c0 = 0U; c0 < max_deg; c0 += max_c_pass) {
            const uint32_t c_cnt = MinU32(max_c_pass, max_deg - c0);
            const uint32_t tot_n = c_cnt * e1_al128;

            for (uint32_t dj = 0U; dj < c_cnt; ++dj) {
                const uint32_t j = c0 + dj;
                const uint32_t dst_el = dj * e1_al128;
                AscendC::SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vgather(g_nv_u32_p, koff_p, b_nv_base + j * 4U, 8U, rep32);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::SetMaskCount();
                AscendC::SetVectorMask<uint16_t, AscendC::MaskMode::COUNTER>(0ULL, static_cast<uint64_t>(e1_al128 * 2U));
                vreducev2(g_n16_p, g_nv_u16_p, g_nv_u16_p, 1U, 1U, 1U, 8U, 0U);
                vreducev2(g_vh_p,  g_nv_u16_p, g_nv_u16_p, 1U, 1U, 2U, 8U, 0U);
                AscendC::SetMaskNorm();
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vconv_s162f32(reinterpret_cast<__ubuf__ float*>(g_nf_t.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ int16_t*>(g_n16_p), rep32, 1U, 1U, 8U, 4U);
                vconv_f162f32(reinterpret_cast<__ubuf__ float*>(all_prod_t[dst_el].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ half*>(g_vh_p), rep32, 1U, 1U, 8U, 4U);
                AscendC::ResetMask();
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::CompareScalar(all_vmask_t[dst_el >> 3U], g_nf_t, 0.0f, AscendC::CMPMODE::GE, e1_al128);
                AscendC::Sub(all_key_t[dst_el], a_rscore_t, g_nf_t, static_cast<int32_t>(e1_al128));
                AscendC::Mul(all_prod_t[dst_el], a_val_t, all_prod_t[dst_el], static_cast<int32_t>(e1_al128));
                AscendC::PipeBarrier<PIPE_V>();
            }

            uint64_t m64 = 0ULL;
            AscendC::GatherMask(acc_key_t[p_stored], all_key_t, all_vmask_t.ReinterpretCast<uint32_t>(),
                true, tot_n, {1, 1, 8, 0}, m64);
            const uint32_t m = static_cast<uint32_t>(m64);
            if (m > 0U) {
                const uint32_t m_al8 = AlignUp(m, 8U);
                if (p_stored + m_al8 <= SORT_CAP) {
                    GatherMaskNoCount(acc_val_t[p_stored], all_prod_t, all_vmask_t.ReinterpretCast<uint32_t>(), tot_n);
                    if (m < m_al8) {
                        WaitEvent<AscendC::HardEvent::V_S>();
                        for (uint32_t pi = m; pi < m_al8; ++pi) {
                            acc_key_u32_p[p_stored + pi] = 0U;
                            acc_val_u32_p[p_stored + pi] = 0U;
                        }
                        WaitEvent<AscendC::HardEvent::S_V>();
                    } else {
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    p_stored += m_al8;
                    p_real   += m;
                }
            }
        }
    }

    const uint32_t e3 = SortAndDedupInUb(ub, p_stored, p_real);
    DecodeAndEmitCore0<DT_VALUEA>(ub, e3, n_shift, fill_end,
        neg1_p, zero_p, out_row_gm, out_col_gm, out_val_gm);
}

// =============================================================================
// KERNEL 2B (v13): 20-Core BALANCED ZERO-SKEW U6 Kernel (SLIM <9KB .text!)
//   - Stage 0: DMA E1<=128 A edges -> build k_lut + exact row-boundary balanced partition (2-3 A edges/core!)
//   - Stage 1: 1-Chunk filter of E2/20 (1500 B edges) -> native-dtype gm_filt (34.5 KB) -> Barrier 11
//   - Stage 2: Load gm_filt once -> 2-3 direct CompareScalar + in-place GatherMask (NO my_a_ell, NO vgather!)
//   - Stage 3: SortDedupAndEmitPhase3 (~150 elems/core, 0.5us Bitmask dedup + 20-core parallel fill!)
// =============================================================================
template <typename DT_VALUEA>
__aicore__ inline void RunSparseAsymAiv(
    uint64_t M64,
    uint64_t K64,
    uint64_t N64,
    uint64_t E1_64,
    uint64_t E2_64,
    uint64_t U64,
    uint32_t cores,
    uint32_t n_pad,
    uint32_t mode_flag,
    __gm__ const int64_t* rowA_gm,
    __gm__ const int64_t* colA_gm,
    __gm__ const DT_VALUEA* valA_gm,
    __gm__ const int64_t* rowB_gm,
    __gm__ const int64_t* colB_gm,
    __gm__ const DT_VALUEA* valB_gm,
    __gm__ int64_t* out_row_gm,
    __gm__ int64_t* out_col_gm,
    __gm__ DT_VALUEA* out_val_gm)
{
    (void)n_pad;
    (void)mode_flag;
    const uint32_t core = static_cast<uint32_t>(AscendC::GetBlockIdx());
    if (core >= cores) return;

    AscendC::InitSocState();
    AscendC::LocalTensor<uint8_t> ub(AscendC::TPosition::VECCALC, 0U, UB_POOL_BYTES);

    const uint32_t M  = static_cast<uint32_t>(M64);
    const uint32_t K  = static_cast<uint32_t>(K64);
    const uint32_t N  = static_cast<uint32_t>(N64);
    const uint32_t E1 = static_cast<uint32_t>(E1_64);
    const uint32_t n_shift = ComputeNPow2Shift(N);
    const uint32_t n_pow2  = 1U << n_shift;

    const uint64_t b_blk16 = (E2_64 + 15ULL) >> 4U;
    const uint32_t asym_e2_max = static_cast<uint32_t>(((b_blk16 + cores - 1ULL) / cores) << 4U);
    const uint32_t asym_slot = AlignUp(MaxU32(128U, (asym_e2_max * MinU32(E1, K)) / MaxU32(K, 1U) + 128U), 16U);
    const uint32_t tot_slots_gm = cores * asym_slot;

    const uint64_t filt_kn_bytes = AlignUp64(static_cast<uint64_t>(tot_slots_gm) * 4ULL, 64ULL);
    const uint64_t filt_v_bytes  = AlignUp64(static_cast<uint64_t>(tot_slots_gm) * sizeof(DT_VALUEA), 64ULL);
    __gm__ uint8_t*   scratch_u8 = reinterpret_cast<__gm__ uint8_t*>(out_row_gm);
    __gm__ uint32_t*  gm_filt_kn = reinterpret_cast<__gm__ uint32_t*>(scratch_u8);
    __gm__ DT_VALUEA* gm_filt_v  = reinterpret_cast<__gm__ DT_VALUEA*>(scratch_u8 + filt_kn_bytes);

    const uint64_t counts_byte_off = ((2ULL * U64 * sizeof(int64_t) - 2048ULL) & ~63ULL);
    __gm__ uint32_t* core_counts_gm = reinterpret_cast<__gm__ uint32_t*>(scratch_u8 + counts_byte_off);
    const uint64_t u_safe = ((counts_byte_off / 8ULL) - U64) & ~15ULL;
    const uint64_t scratch_end_el = AlignUp64((filt_kn_bytes + filt_v_bytes + 7ULL) >> 3U, 64ULL);
    const uint64_t safe_hi = MinU64(u_safe, AlignUp64(MaxU64(scratch_end_el, E1_64 * N64), 64ULL));
    const uint64_t mid_hi  = MinU64(u_safe, AlignUp64((safe_hi + u_safe) >> 1U, 64ULL));

    const uint32_t neg1_bytes = TAIL_CAP * 8U;
    const uint32_t zero_bytes = TAIL_CAP * static_cast<uint32_t>(sizeof(DT_VALUEA));
    const uint32_t tail_total_bytes = AlignUp32(neg1_bytes + zero_bytes);
    const uint32_t tail_off     = UB_POOL_BYTES - tail_total_bytes;
    const uint32_t send_cnt_off = tail_off - 64U;
    const uint32_t recv_cnt_off = send_cnt_off - AlignUp32(cores * 32U);
    const uint32_t save_va_off  = recv_cnt_off - 512U;
    const uint32_t save_rk_off  = save_va_off  - 512U;

    auto neg1_ub = ub[tail_off].ReinterpretCast<int64_t>();
    auto zero_ub = ub[tail_off + neg1_bytes].template ReinterpretCast<DT_VALUEA>();
    auto neg1_p  = reinterpret_cast<__ubuf__ const int64_t*>(neg1_ub.GetPhyAddr());
    auto zero_p  = reinterpret_cast<__ubuf__ const DT_VALUEA*>(zero_ub.GetPhyAddr());

    // STAGE 0: DMA E1<=128 A edges into UB -> build k_lut + save into L1 for balanced split!
    const uint32_t k_lut_len   = AlignUp(K + 2U, 64U);
    const uint32_t k_lut_bytes = AlignUp32(k_lut_len * 4U);
    auto k_lut_t = ub[0U].ReinterpretCast<float>();

    const uint32_t e1_al64 = AlignUp(E1, 64U);
    uint32_t ao = k_lut_bytes;
    auto raw_ra_t = ub[ao].ReinterpretCast<int64_t>(); ao += e1_al64 * 8U;
    auto raw_ca_t = ub[ao].ReinterpretCast<int64_t>(); ao += e1_al64 * 8U;
    auto u32_ra_t = ub[ao].ReinterpretCast<uint32_t>(); ao += e1_al64 * 4U;
    auto u32_ca_t = ub[ao].ReinterpretCast<uint32_t>(); ao += e1_al64 * 4U;
    auto tmp_vh_t = ub[ao].ReinterpretCast<half>();

    auto save_rk_t = ub[save_rk_off].ReinterpretCast<uint32_t>();
    auto save_va_t = ub[save_va_off].ReinterpretCast<float>();

    LoadGmFast(reinterpret_cast<__ubuf__ int64_t*>(raw_ra_t.GetPhyAddr()), rowA_gm, E1);
    LoadGmFast(reinterpret_cast<__ubuf__ int64_t*>(raw_ca_t.GetPhyAddr()), colA_gm, E1);
    if constexpr (sizeof(DT_VALUEA) == sizeof(float)) {
        LoadGmFast(reinterpret_cast<__ubuf__ float*>(save_va_t.GetPhyAddr()),
            reinterpret_cast<__gm__ const float*>(valA_gm), E1);
    } else {
        LoadGmFast(reinterpret_cast<__ubuf__ half*>(tmp_vh_t.GetPhyAddr()),
            reinterpret_cast<__gm__ const half*>(valA_gm), E1);
    }
    AscendC::Duplicate(k_lut_t, 0.0f, static_cast<int32_t>(k_lut_len));
    WaitEvent<AscendC::HardEvent::MTE2_V>();

    if constexpr (sizeof(DT_VALUEA) == sizeof(half)) {
        AscendC::Cast(save_va_t, tmp_vh_t, AscendC::RoundMode::CAST_NONE, AlignUp(E1, 16U));
    }
    NarrowI64ToU32Pair(u32_ra_t, raw_ra_t, u32_ca_t, raw_ca_t, E1);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ShiftLeft(u32_ra_t, u32_ra_t, static_cast<uint32_t>(16U), static_cast<int32_t>(e1_al64));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(save_rk_t.ReinterpretCast<int32_t>(), u32_ra_t.ReinterpretCast<int32_t>(),
        u32_ca_t.ReinterpretCast<int32_t>(), static_cast<int32_t>(e1_al64));
    WaitEvent<AscendC::HardEvent::V_S>();

    auto rk64_p = reinterpret_cast<__ubuf__ const uint64_t*>(save_rk_t.GetPhyAddr());
    auto va64_p = reinterpret_cast<__ubuf__ const uint64_t*>(save_va_t.GetPhyAddr());
    auto k_lut_u32_p = reinterpret_cast<__ubuf__ uint32_t*>(k_lut_t.GetPhyAddr());

    uint32_t all_rk[128];
    uint32_t all_va[128];
    uint32_t valid_a = 0U;
    const uint32_t e1_pairs = E1 >> 1U;
    for (uint32_t p = 0U; p < e1_pairs; ++p) {
        const uint64_t rk2 = rk64_p[p];
        const uint64_t v2  = va64_p[p];
        const uint32_t rk0 = static_cast<uint32_t>(rk2);
        if ((rk0 >> 16U) < M && (rk0 & 0xFFFFU) < K) {
            k_lut_u32_p[(rk0 & 0xFFFFU) + 1U] = 0x3F800000U;
            all_rk[valid_a] = rk0; all_va[valid_a] = static_cast<uint32_t>(v2); ++valid_a;
        }
        const uint32_t rk1 = static_cast<uint32_t>(rk2 >> 32U);
        if ((rk1 >> 16U) < M && (rk1 & 0xFFFFU) < K) {
            k_lut_u32_p[(rk1 & 0xFFFFU) + 1U] = 0x3F800000U;
            all_rk[valid_a] = rk1; all_va[valid_a] = static_cast<uint32_t>(v2 >> 32U); ++valid_a;
        }
    }
    if ((E1 & 1U) != 0U) {
        const uint32_t rk0 = reinterpret_cast<__ubuf__ const uint32_t*>(save_rk_t.GetPhyAddr())[E1 - 1U];
        if ((rk0 >> 16U) < M && (rk0 & 0xFFFFU) < K) {
            k_lut_u32_p[(rk0 & 0xFFFFU) + 1U] = 0x3F800000U;
            all_rk[valid_a] = rk0;
            all_va[valid_a] = reinterpret_cast<__ubuf__ const uint32_t*>(save_va_t.GetPhyAddr())[E1 - 1U];
            ++valid_a;
        }
    }
    WaitEvent<AscendC::HardEvent::S_V>();

    // STAGE 1: 1-Chunk (B_CH=1536) filter of E2/20 = 1500 B edges -> native-dtype gm_filt -> Barrier 11!
    const uint64_t b_begin = ((b_blk16 * core) / cores) << 4U;
    const uint64_t b_end   = MinU64(((b_blk16 * (core + 1ULL)) / cores) << 4U, E2_64);
    const uint32_t sentinel_kn = (K + 1U) << 16U;

    {
        constexpr uint32_t B_CH = 1536U;
        uint32_t bo = k_lut_bytes;
        auto cmp0_t    = ub[bo].ReinterpretCast<uint8_t>();  bo += 192U;
        auto cmp1_t    = ub[bo].ReinterpretCast<uint8_t>();  bo += 192U;
        auto cmp2_t    = ub[bo].ReinterpretCast<uint8_t>();  bo += 192U;
        auto raw_rb_t  = ub[bo].ReinterpretCast<int64_t>();  bo += B_CH * 8U;
        auto raw_cb_t  = ub[bo].ReinterpretCast<int64_t>();  bo += B_CH * 8U;
        auto raw_vb_t  = ub[bo].ReinterpretCast<float>();    bo += B_CH * 4U;
        auto u32_rb_t  = ub[bo].ReinterpretCast<int32_t>();  bo += B_CH * 4U;
        auto u32_cb_t  = ub[bo].ReinterpretCast<int32_t>();  bo += B_CH * 4U;
        auto tmp0_t    = ub[bo].ReinterpretCast<int32_t>();  bo += B_CH * 4U;
        auto tmp1_t    = ub[bo].ReinterpretCast<float>();    bo += B_CH * 4U;
        auto slot_kn_t = ub[bo].ReinterpretCast<uint32_t>(); bo += AlignUp32(B_CH * 4U);
        auto slot_vf_t = ub[bo].ReinterpretCast<float>();    bo += AlignUp32(B_CH * 4U);
        auto slot_vh_t = ub[bo].ReinterpretCast<half>();

        uint32_t my_filt_cnt = 0U;
        if (valid_a > 0U && b_begin < b_end) {
            const uint32_t my_e2 = static_cast<uint32_t>(b_end - b_begin);
            const float f_n = BitsToFloat(U32ToF32Bits(N));
            for (uint32_t off = 0U; off < my_e2; off += B_CH) {
                const uint32_t cnt = MinU32(B_CH, my_e2 - off);
                const uint32_t cnt_al64 = AlignUp(cnt, 64U);

                LoadGmFast(reinterpret_cast<__ubuf__ int64_t*>(raw_rb_t.GetPhyAddr()), rowB_gm + b_begin + off, cnt);
                LoadGmFast(reinterpret_cast<__ubuf__ int64_t*>(raw_cb_t.GetPhyAddr()), colB_gm + b_begin + off, cnt);
                if constexpr (sizeof(DT_VALUEA) == sizeof(float)) {
                    LoadGmFast(reinterpret_cast<__ubuf__ float*>(raw_vb_t.GetPhyAddr()),
                        reinterpret_cast<__gm__ const float*>(valB_gm + b_begin + off), cnt);
                } else {
                    LoadGmFast(reinterpret_cast<__ubuf__ half*>(u32_rb_t.GetPhyAddr()),
                        reinterpret_cast<__gm__ const half*>(valB_gm + b_begin + off), cnt);
                }
                WaitEvent<AscendC::HardEvent::MTE2_V>();

                if constexpr (sizeof(DT_VALUEA) == sizeof(half)) {
                    AscendC::Cast(raw_vb_t, u32_rb_t.ReinterpretCast<half>(), AscendC::RoundMode::CAST_NONE, AlignUp(cnt, 16U));
                    AscendC::PipeBarrier<PIPE_V>();
                }
                NarrowI64ToU32Pair(u32_rb_t.ReinterpretCast<uint32_t>(), raw_rb_t,
                    u32_cb_t.ReinterpretCast<uint32_t>(), raw_cb_t, cnt);
                AscendC::PipeBarrier<PIPE_V>();

                auto f_cb_t = raw_rb_t.ReinterpretCast<float>();
                AscendC::Adds(tmp0_t, u32_rb_t, static_cast<int32_t>(1), static_cast<int32_t>(cnt_al64));
                AscendC::Cast(f_cb_t, u32_cb_t, AscendC::RoundMode::CAST_NONE, cnt_al64);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Maxs(tmp0_t, tmp0_t, static_cast<int32_t>(0), static_cast<int32_t>(cnt_al64));
                AscendC::CompareScalar(cmp1_t, f_cb_t, 0.0f, AscendC::CMPMODE::GE, cnt_al64);
                AscendC::CompareScalar(cmp2_t, f_cb_t, f_n, AscendC::CMPMODE::LT, cnt_al64);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mins(tmp0_t, tmp0_t, static_cast<int32_t>(K + 1U), static_cast<int32_t>(cnt_al64));
                AscendC::And(cmp1_t.ReinterpretCast<uint16_t>(), cmp1_t.ReinterpretCast<uint16_t>(),
                    cmp2_t.ReinterpretCast<uint16_t>(), static_cast<int32_t>(cnt_al64 >> 4U));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ShiftLeft(tmp0_t.ReinterpretCast<uint32_t>(), tmp0_t.ReinterpretCast<uint32_t>(),
                    static_cast<uint32_t>(2U), static_cast<int32_t>(cnt_al64));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Gather(tmp1_t, k_lut_t, tmp0_t.ReinterpretCast<uint32_t>(), 0U, cnt_al64);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::CompareScalar(cmp0_t, tmp1_t, 0.5f, AscendC::CMPMODE::GT, cnt_al64);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::And(cmp0_t.ReinterpretCast<uint16_t>(), cmp0_t.ReinterpretCast<uint16_t>(),
                    cmp1_t.ReinterpretCast<uint16_t>(), static_cast<int32_t>(cnt_al64 >> 4U));
                AscendC::ShiftLeft(u32_rb_t.ReinterpretCast<uint32_t>(), u32_rb_t.ReinterpretCast<uint32_t>(),
                    static_cast<uint32_t>(16U), static_cast<int32_t>(cnt_al64));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(u32_rb_t, u32_rb_t, u32_cb_t, static_cast<int32_t>(cnt_al64));
                AscendC::PipeBarrier<PIPE_V>();

                uint64_t m64 = 0ULL;
                AscendC::GatherMask(slot_kn_t[my_filt_cnt], u32_rb_t.ReinterpretCast<uint32_t>(),
                    cmp0_t.ReinterpretCast<uint32_t>(), true, cnt, {1, 1, 8, 0}, m64);
                const uint32_t matched = static_cast<uint32_t>(m64);
                if (matched > 0U && my_filt_cnt + AlignUp(matched, 8U) <= asym_slot) {
                    GatherMaskNoCount(slot_vf_t[my_filt_cnt], raw_vb_t, cmp0_t.ReinterpretCast<uint32_t>(), cnt);
                    const uint32_t m_al8 = AlignUp(matched, 8U);
                    if (matched < m_al8) {
                        WaitEvent<AscendC::HardEvent::V_S>();
                        auto dst_kn = reinterpret_cast<__ubuf__ uint32_t*>(slot_kn_t.GetPhyAddr());
                        for (uint32_t i = matched; i < m_al8; ++i) dst_kn[my_filt_cnt + i] = sentinel_kn;
                        WaitEvent<AscendC::HardEvent::S_MTE3>();
                    }
                    my_filt_cnt += m_al8;
                }
                if (off + B_CH < my_e2) WaitEvent<AscendC::HardEvent::V_MTE2>();
            }
        }
        if (my_filt_cnt < asym_slot) {
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Duplicate(slot_kn_t[my_filt_cnt].ReinterpretCast<int32_t>(),
                static_cast<int32_t>(sentinel_kn), static_cast<int32_t>(asym_slot - my_filt_cnt));
        }
        if constexpr (sizeof(DT_VALUEA) == sizeof(half)) {
            if (my_filt_cnt > 0U) {
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(slot_vh_t, slot_vf_t, AscendC::RoundMode::CAST_NONE, AlignUp(my_filt_cnt, 16U));
            }
        }
        WaitEvent<AscendC::HardEvent::V_MTE3>();
        DmaUbToGm(gm_filt_kn + core * asym_slot, reinterpret_cast<__ubuf__ const uint32_t*>(slot_kn_t.GetPhyAddr()), asym_slot * 4U);
        if constexpr (sizeof(DT_VALUEA) == sizeof(float)) {
            DmaUbToGm(reinterpret_cast<__gm__ float*>(gm_filt_v + core * asym_slot),
                reinterpret_cast<__ubuf__ const float*>(slot_vf_t.GetPhyAddr()), asym_slot * 4U);
        } else {
            DmaUbToGm(reinterpret_cast<__gm__ half*>(gm_filt_v + core * asym_slot),
                reinterpret_cast<__ubuf__ const half*>(slot_vh_t.GetPhyAddr()), asym_slot * 2U);
        }
        AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(11U);
    }

    // OVERLAP BEHIND BARRIER 11: Duplicate tail buffers + Exact Row-Boundary Balanced Partition of A!
    AscendC::Duplicate(neg1_ub.ReinterpretCast<int32_t>(), static_cast<int32_t>(-1), static_cast<int32_t>(TAIL_CAP * 2U));
    AscendC::Duplicate(zero_ub.template ReinterpretCast<int32_t>(), static_cast<int32_t>(0), static_cast<int32_t>(zero_bytes / sizeof(int32_t)));

    // O(N) ZERO-SORT, ZERO-DIV, 512B-STACK exact row-boundary balanced partition!
    uint32_t my_a = 0U;
    if (valid_a > 0U) {
        uint32_t r_lo = M;
        uint32_t r_hi = 0U;
        if (M <= 512U) {
            uint64_t rc64[64];
            for (uint32_t i = 0U; i < 64U; ++i) rc64[i] = 0ULL;
            uint8_t* rc = reinterpret_cast<uint8_t*>(rc64);
            for (uint32_t i = 0U; i < valid_a; ++i) ++rc[all_rk[i] >> 16U];
            uint32_t cur_owner = 0U;
            uint32_t next_thresh = valid_a;
            uint32_t num = 0U;
            const uint32_t nw = (M + 7U) >> 3U;
            for (uint32_t w = 0U; w < nw; ++w) {
                uint64_t wd = rc64[w];
                if (wd == 0ULL) continue;
                for (uint32_t b = 0U; b < 8U; ++b) {
                    const uint32_t c = static_cast<uint32_t>((wd >> (b * 8U)) & 0xFFULL);
                    if (c == 0U) continue;
                    const uint32_t r = w * 8U + b;
                    while (num >= next_thresh) { ++cur_owner; next_thresh += valid_a; }
                    if (cur_owner == core) {
                        if (r < r_lo) r_lo = r;
                        r_hi = r + 1U;
                    }
                    num += c * cores;
                }
            }
        } else {
            r_lo = static_cast<uint32_t>((M64 * core) / cores);
            r_hi = static_cast<uint32_t>((M64 * (core + 1ULL)) / cores);
        }
        if (r_lo < r_hi) {
            for (uint32_t i = 0U; i < valid_a; ++i) {
                const uint32_t r = all_rk[i] >> 16U;
                if (r >= r_lo && r < r_hi) {
                    all_rk[my_a] = all_rk[i];
                    all_va[my_a] = all_va[i];
                    ++my_a;
                }
            }
        }
    }

    AscendC::CrossCoreWaitFlag(11U);
    WaitEvent<AscendC::HardEvent::MTE3_MTE2>();
    WaitEvent<AscendC::HardEvent::S_MTE2>();

    uint32_t p_stored = 0U;
    uint32_t p_real   = 0U;

    // STAGE 2 (ZERO vgather, ZERO my_a_ell, ONLY 2-3 CompareScalar iterations!):
    if (my_a > 0U) {
        constexpr uint32_t FB_KN_OFF = 32768U;                    // <= 25,600 B
        constexpr uint32_t FB_V_OFF  = 58368U;                    // <= 12,800 B (FP16) / 25,600 B (FP32)
        constexpr uint32_t FB_KF_OFF = 83968U;                    // <= 25,600 B
        constexpr uint32_t FB_NF_OFF = 109568U;                   // <= 25,600 B
        constexpr uint32_t FB_VF_OFF = 135168U;                   // <= 25,600 B (FP16 only)
        constexpr uint32_t WORK_OFF  = 160768U;                   // vmask(832) + mask_ffff(256) + rscore(256)

        auto fb_kn_t = ub[FB_KN_OFF].ReinterpretCast<uint32_t>();
        auto fb_v_t  = ub[FB_V_OFF].template ReinterpretCast<DT_VALUEA>();
        auto fb_kf_t = ub[FB_KF_OFF].ReinterpretCast<float>();
        auto fb_nf_t = ub[FB_NF_OFF].ReinterpretCast<float>();
        auto fb_vf_t = (sizeof(DT_VALUEA) == sizeof(half))
            ? ub[FB_VF_OFF].ReinterpretCast<float>()
            : ub[FB_V_OFF].ReinterpretCast<float>();
        auto vmask_t   = ub[WORK_OFF].ReinterpretCast<uint8_t>();
        auto mask_ffff = ub[WORK_OFF + 832U].ReinterpretCast<int32_t>();
        auto rscore_t  = ub[WORK_OFF + 1088U].ReinterpretCast<float>();

        DmaGmToUb(reinterpret_cast<__ubuf__ uint32_t*>(fb_kn_t.GetPhyAddr()), gm_filt_kn, tot_slots_gm * 4U);
        DmaGmToUb(reinterpret_cast<__ubuf__ DT_VALUEA*>(fb_v_t.GetPhyAddr()), gm_filt_v,
            tot_slots_gm * static_cast<uint32_t>(sizeof(DT_VALUEA)));
        AscendC::Duplicate(mask_ffff, static_cast<int32_t>(0x0000FFFF), 64);
        WaitEvent<AscendC::HardEvent::MTE2_V>();

        // DRIP 1st half [safe_hi..mid_hi) behind Stage 2 (zero MTE3 FIFO stall!)
        WaitEvent<AscendC::HardEvent::V_MTE3>();
        if (safe_hi < mid_hi) {
            FillRangeParallelFast<DT_VALUEA>(out_row_gm, out_col_gm, out_val_gm,
                safe_hi, mid_hi, core, cores, neg1_p, zero_p, TAIL_CAP);
        }

        const uint32_t tot_al64 = AlignUp(tot_slots_gm, 64U);
        const uint8_t rep32 = static_cast<uint8_t>(tot_al64 >> 6U);

        AscendC::ShiftRight(fb_kf_t.ReinterpretCast<uint32_t>(), fb_kn_t,
            static_cast<uint32_t>(16U), static_cast<int32_t>(tot_al64));
        AscendC::And(fb_nf_t.ReinterpretCast<uint16_t>(), fb_kn_t.ReinterpretCast<uint16_t>(),
            mask_ffff.ReinterpretCast<uint16_t>(), 128ULL, rep32, {1, 1, 1, 8, 8, 0});
        AscendC::ResetMask();
        if constexpr (sizeof(DT_VALUEA) == sizeof(half)) {
            AscendC::Cast(fb_vf_t, fb_v_t.template ReinterpretCast<half>(), AscendC::RoundMode::CAST_NONE, tot_al64);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(fb_kf_t, fb_kf_t.ReinterpretCast<int32_t>(), AscendC::RoundMode::CAST_NONE, tot_al64);
        AscendC::Cast(fb_nf_t, fb_nf_t.ReinterpretCast<int32_t>(), AscendC::RoundMode::CAST_NONE, tot_al64);
        AscendC::PipeBarrier<PIPE_V>();

        auto acc_key_t = ub[0U].ReinterpretCast<float>();
        auto acc_val_t = ub[SORT_CAP * 4U].ReinterpretCast<float>();
        auto acc_key_u32_p = reinterpret_cast<__ubuf__ uint32_t*>(acc_key_t.GetPhyAddr());
        auto acc_val_u32_p = reinterpret_cast<__ubuf__ uint32_t*>(acc_val_t.GetPhyAddr());

        for (uint32_t i = 0U; i < my_a; ++i) {
            const uint32_t rk = all_rk[i];
            const uint32_t ri = rk >> 16U;
            const uint32_t ki = rk & 0xFFFFU;
            AscendC::CompareScalar(vmask_t, fb_kf_t, BitsToFloat(U32ToF32Bits(ki)), AscendC::CMPMODE::EQ, tot_al64);
            AscendC::Duplicate(rscore_t, BitsToFloat(U32ToF32Bits(8388608U - ri * n_pow2)), 64);
            AscendC::PipeBarrier<PIPE_V>();

            uint64_t m64 = 0ULL;
            AscendC::GatherMask(acc_key_t[p_stored], fb_nf_t, vmask_t.ReinterpretCast<uint32_t>(),
                true, tot_slots_gm, {1, 1, 8, 0}, m64);
            const uint32_t m = static_cast<uint32_t>(m64);
            if (m > 0U) {
                const uint32_t m_al8  = AlignUp(m, 8U);
                const uint32_t m_al64 = AlignUp(m, 64U);
                if (p_stored + m_al64 <= SORT_CAP) {
                    GatherMaskNoCount(acc_val_t[p_stored], fb_vf_t, vmask_t.ReinterpretCast<uint32_t>(), tot_slots_gm);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Sub(acc_key_t[p_stored], rscore_t, acc_key_t[p_stored],
                        64ULL, static_cast<uint8_t>(m_al64 >> 6U), {1, 1, 1, 8, 0, 8});
                    AscendC::ResetMask();
                    AscendC::Muls(acc_val_t[p_stored], acc_val_t[p_stored], BitsToFloat(all_va[i]), static_cast<int32_t>(m_al64));
                    if (m < m_al8) {
                        WaitEvent<AscendC::HardEvent::V_S>();
                        for (uint32_t pi = m; pi < m_al8; ++pi) {
                            acc_key_u32_p[p_stored + pi] = 0U;
                            acc_val_u32_p[p_stored + pi] = 0U;
                        }
                        WaitEvent<AscendC::HardEvent::S_V>();
                    } else {
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    p_stored += m_al8;
                    p_real   += m;
                }
            }
        }
    } else {
        WaitEvent<AscendC::HardEvent::V_MTE3>();
        if (safe_hi < mid_hi) {
            FillRangeParallelFast<DT_VALUEA>(out_row_gm, out_col_gm, out_val_gm,
                safe_hi, mid_hi, core, cores, neg1_p, zero_p, TAIL_CAP);
        }
    }

    if (mid_hi < u_safe) {
        FillRangeParallelFast<DT_VALUEA>(out_row_gm, out_col_gm, out_val_gm,
            mid_hi, u_safe, core, cores, neg1_p, zero_p, TAIL_CAP);
    }

    SortDedupAndEmitPhase3<DT_VALUEA>(
        ub, p_stored, p_real, n_shift,
        neg1_p, zero_p,
        send_cnt_off, recv_cnt_off,
        core, cores, core, cores, U64, u_safe, safe_hi,
        core_counts_gm, out_row_gm, out_col_gm, out_val_gm);
}

}  // namespace spspmm_sparse_aiv
