// Specialized Ultra-Slim (<10KB) 20-AIV Bare-CCE B-ELL Kernel for Balanced Medium-Sparse SpSpMM (v4)
// Target morphology: M,K,N <= 512, 2500 <= E1,E2 <= 8192 (C3 FP32 & U1 FP16)
// Key v4 upgrades over s3 (30.91us):
//   - 1-Chunk E<=5120 Stage 1A & 1B (cuts V_S/S_V syncs, DMA count & code size in HALF; zero internal A holes!)
//   - 64-elem aligned Stage 2 (cur_al 320 instead of 384 -> -17..25% vgather/vconv/vsub/vmul!)
//   - Adaptive SUB_B (6/8 on first wave -> 4 on shrinking waves for fastest active-set collapse!)
//   - TAIL_CAP=1024 + direct aligned DmaOutBytes inside FillRangeParallel (4x fewer DMAs, -1.5KB .text!)
//   - Slim <10KB .text + BOTH 2048 & 2049 on ODD 4KB pages with ZERO 32KB_CROSS!
#pragma once

#include "kernel_operator.h"

namespace spspmm_c3_u1 {

constexpr uint32_t C3_UB_BYTES   = 184U * 1024U;
constexpr uint32_t C3_SORT_CAP   = 4096U;
constexpr uint32_t C3_MY_A_CAP   = 512U;
constexpr uint32_t C3_TAIL_CAP   = 1024U;
constexpr uint32_t C3_ELL_W      = 32U;
constexpr float    C3_SCORE_BASE = 8388608.0f;

union U32F32 { uint32_t u; float f; };
__aicore__ inline float BitsToF32(uint32_t u) { U32F32 x; x.u = u; return x.f; }

__aicore__ inline uint32_t AlignUp(uint32_t x, uint32_t a) { return ((x + a - 1U) / a) * a; }
__aicore__ inline uint32_t AlignUp32(uint32_t x) { return (x + 31U) & ~31U; }
__aicore__ inline uint64_t AlignUp64(uint64_t x, uint64_t a) { return ((x + a - 1ULL) / a) * a; }
__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b) { return a < b ? a : b; }
__aicore__ inline uint32_t MaxU32(uint32_t a, uint32_t b) { return a > b ? a : b; }
__aicore__ inline uint64_t MinU64(uint64_t a, uint64_t b) { return a < b ? a : b; }
__aicore__ inline uint64_t MaxU64(uint64_t a, uint64_t b) { return a > b ? a : b; }

__aicore__ inline uint32_t U32ToF32Bits(uint32_t x) {
    if (x == 0U) return 0U;
    const uint32_t msb = 31U - static_cast<uint32_t>(__builtin_clz(x));
    return ((msb + 127U) << 23U) | ((x << (23U - msb)) & 0x7FFFFFU);
}

__aicore__ inline uint32_t ComputeNShift(uint32_t n) {
    uint32_t sh = 6U;
    while ((1U << sh) < n && sh < 10U) ++sh;
    return sh;
}

template <typename T>
__aicore__ inline __ubuf__ T* UbPtr(__ubuf__ uint8_t* base, uint32_t off) {
    return reinterpret_cast<__ubuf__ T*>(base + off);
}

template <pipe_t SRC, pipe_t DST>
__aicore__ inline void PipeSync() {
    set_flag(SRC, DST, EVENT_ID0);
    wait_flag(SRC, DST, EVENT_ID0);
}

__aicore__ inline void SetMask32()  { set_mask_norm(); set_vector_mask(0ULL, 0xFFFFFFFFULL); }
__aicore__ inline void SetMask64()  { set_mask_norm(); set_vector_mask(0ULL, ~0ULL); }
__aicore__ inline void SetMask128() { set_mask_norm(); set_vector_mask(~0ULL, ~0ULL); }

template <typename T>
__aicore__ inline void DmaInBytes(__ubuf__ T* dst, __gm__ const T* src, uint32_t bytes) {
    if (bytes == 0U) return;
    copy_gm_to_ubuf(dst, const_cast<__gm__ T*>(src), 0, 1, static_cast<uint16_t>(bytes >> 5U), 0, 0);
}

template <typename T>
__aicore__ inline void DmaOutBytes(__gm__ T* dst, __ubuf__ const T* src, uint32_t bytes) {
    if (bytes == 0U) return;
    copy_ubuf_to_gm(dst, const_cast<__ubuf__ T*>(src), 0, 1, static_cast<uint16_t>(bytes >> 5U), 0, 0);
}

template <typename T>
__aicore__ inline void LoadGm(__ubuf__ T* dst, __gm__ const T* src, uint32_t cnt) {
    if (cnt == 0U) return;
    const uint32_t bytes = cnt * static_cast<uint32_t>(sizeof(T));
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
__aicore__ inline void StoreGm(__gm__ T* dst, __ubuf__ const T* src, uint32_t cnt) {
    if (cnt == 0U) return;
    const uint32_t bytes = cnt * static_cast<uint32_t>(sizeof(T));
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

__aicore__ inline void DupI32(__ubuf__ int32_t* p, int32_t val, uint32_t cnt_i32) {
    if (cnt_i32 == 0U) return;
    SetMask64();
    for (uint32_t off = 0U; off < cnt_i32; off += 16320U) {
        const uint32_t c = MinU32(16320U, cnt_i32 - off);
        vector_dup(p + off, val, static_cast<uint8_t>((c + 63U) >> 6U), 1U, 1U, 8U, 0U);
    }
}

__aicore__ inline void DupF32(__ubuf__ float* p, float val, uint8_t rep64) {
    SetMask64();
    vector_dup(p, val, rep64, 1U, 1U, 8U, 0U);
}

__aicore__ inline void CopyI32(__ubuf__ int32_t* dst, __ubuf__ int32_t* src, uint8_t rep64) {
    SetMask64();
    vadds(dst, src, static_cast<int32_t>(0), rep64, 1U, 1U, 8U, 8U);
}

__aicore__ inline void AndMaskU16(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* s0, __ubuf__ uint16_t* s1, uint32_t cnt_u16) {
    SetMask128();
    vand(dst, s0, s1, static_cast<uint8_t>((cnt_u16 + 127U) >> 7U), 1U, 1U, 1U, 8U, 8U, 8U);
}

__aicore__ inline uint32_t ReduceU32Count(
    __ubuf__ uint32_t* dst, __ubuf__ uint32_t* src, __ubuf__ uint32_t* mask_u32, uint32_t cnt)
{
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(cnt));
    vreducev2(dst, src, mask_u32, 1U, 1U, 0U, 8U, 0U);
    set_mask_norm();
    PipeSync<PIPE_V, PIPE_S>();
    return static_cast<uint32_t>(get_rsvd_cnt());
}

__aicore__ inline void ReduceU16NoCnt(
    __ubuf__ uint16_t* dst, __ubuf__ uint16_t* src, __ubuf__ uint16_t* mask_u16, uint32_t cnt)
{
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(cnt));
    vreducev2(dst, src, mask_u16, 1U, 1U, 0U, 8U, 0U);
    set_mask_norm();
}

__aicore__ inline void ReduceU32NoCnt(
    __ubuf__ uint32_t* dst, __ubuf__ uint32_t* src, __ubuf__ uint32_t* mask_u32, uint32_t cnt)
{
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(cnt));
    vreducev2(dst, src, mask_u32, 1U, 1U, 0U, 8U, 0U);
    set_mask_norm();
}

__aicore__ inline void ReduceU32PairNoCnt(
    __ubuf__ uint32_t* d0, __ubuf__ uint32_t* s0,
    __ubuf__ uint32_t* d1, __ubuf__ uint32_t* s1,
    __ubuf__ uint32_t* mask_u32, uint32_t cnt)
{
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(cnt));
    vreducev2(d0, s0, mask_u32, 1U, 1U, 0U, 8U, 0U);
    vreducev2(d1, s1, mask_u32, 1U, 1U, 0U, 8U, 0U);
    set_mask_norm();
}

template <typename DT_VAL>
__aicore__ inline void FillRangeParallel(
    __gm__ int64_t* out_row_gm,
    __gm__ int64_t* out_col_gm,
    __gm__ DT_VAL* out_val_gm,
    uint64_t begin,
    uint64_t end,
    uint64_t block,
    uint64_t blocks,
    __ubuf__ const int64_t* neg1_p,
    __ubuf__ const DT_VAL* zero_p)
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
    if ((lo & 15ULL) != 0ULL) {
        const uint64_t head_end = MinU64(first_al, hi);
        const uint32_t head_cnt = static_cast<uint32_t>(head_end - lo);
        StoreGm(out_row_gm + lo, neg1_p, head_cnt);
        StoreGm(out_col_gm + lo, neg1_p, head_cnt);
        StoreGm(out_val_gm + lo, zero_p, head_cnt);
        lo = head_end;
    }
    const uint64_t hi_al16 = hi & ~15ULL;
    for (uint64_t pos = lo; pos < hi_al16; pos += C3_TAIL_CAP) {
        const uint64_t rem = hi_al16 - pos;
        const uint32_t cnt = static_cast<uint32_t>(rem < C3_TAIL_CAP ? rem : C3_TAIL_CAP);
        DmaOutBytes(out_row_gm + pos, neg1_p, cnt * 8U);
        DmaOutBytes(out_col_gm + pos, neg1_p, cnt * 8U);
        DmaOutBytes(out_val_gm + pos, zero_p, cnt * static_cast<uint32_t>(sizeof(DT_VAL)));
    }
    if (hi_al16 < hi) {
        const uint32_t rem = static_cast<uint32_t>(hi - hi_al16);
        StoreGm(out_row_gm + hi_al16, neg1_p, rem);
        StoreGm(out_col_gm + hi_al16, neg1_p, rem);
        StoreGm(out_val_gm + hi_al16, zero_p, rem);
    }
}

// =============================================================================
// Bare-CCE Sort + Zero-Scalar Dedup (skips d=1,2 V_S stalls!)
// =============================================================================
__aicore__ inline uint32_t SortAndDedupBare(
    __ubuf__ uint8_t* ub_b,
    uint32_t p_stored,
    uint32_t p_real)
{
    if (p_real == 0U) return 0U;

    constexpr uint32_t ACC_KEY_OFF    = 0U;
    constexpr uint32_t ACC_VAL_OFF    = C3_SORT_CAP * 4U;
    constexpr uint32_t BUFA_OFF       = ACC_VAL_OFF + C3_SORT_CAP * 4U;
    constexpr uint32_t BUFB_OFF       = BUFA_OFF + C3_SORT_CAP * 8U;
    constexpr uint32_t SKEY_OFF       = BUFB_OFF + C3_SORT_CAP * 8U;
    constexpr uint32_t SVAL_OFF       = SKEY_OFF + 17408U;
    constexpr uint32_t SH_KEY_OFF     = 32768U;
    constexpr uint32_t SH_VAL_OFF     = 49152U;
    constexpr uint32_t TMP_ADD_OFF    = 65536U;
    constexpr uint32_t EQ_MASK_OFF    = 81920U;
    constexpr uint32_t SHIFT_MASK_OFF = 82432U;

    auto* acc_key_p = UbPtr<float>(ub_b, ACC_KEY_OFF);
    auto* acc_val_p = UbPtr<float>(ub_b, ACC_VAL_OFF);
    auto* bufA_p    = UbPtr<float>(ub_b, BUFA_OFF);
    auto* bufB_p    = UbPtr<float>(ub_b, BUFB_OFF);

    const uint32_t p_pad = AlignUp(MaxU32(p_stored, p_real), 32U);
    if (p_pad > p_stored) {
        const uint32_t d = p_pad - p_stored;
        set_mask_norm();
        set_vector_mask(0ULL, (1ULL << d) - 1ULL);
        vector_dup(acc_key_p + p_stored, 0.0f, 1U, 1U, 1U, 8U, 0U);
        vector_dup(acc_val_p + p_stored, 0.0f, 1U, 1U, 1U, 8U, 0U);
        pipe_barrier(PIPE_V);
    }

    const uint32_t num_blocks = p_pad >> 5U;
    vbitsort(bufA_p, acc_key_p, reinterpret_cast<__ubuf__ uint32_t*>(acc_val_p), static_cast<int32_t>(num_blocks));
    pipe_barrier(PIPE_V);

    __ubuf__ float* cur_src = bufA_p;
    __ubuf__ float* cur_dst = bufB_p;
    uint32_t n_runs   = num_blocks;
    uint32_t run_len  = 32U;
    uint32_t last_len = 32U;

    while (n_runs > 1U) {
        uint32_t full_groups = n_runs >> 2U;
        uint32_t rem = n_runs & 3U;
        if (rem == 0U && last_len < run_len) { --full_groups; rem = 4U; }
        if (full_groups > 0U) {
            __ubuf__ float* addr[4] = {
                cur_src, cur_src + run_len * 2U, cur_src + run_len * 4U, cur_src + run_len * 6U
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
                CopyI32(reinterpret_cast<__ubuf__ int32_t*>(d0),
                        reinterpret_cast<__ubuf__ int32_t*>(s0),
                        static_cast<uint8_t>((last_len * 2U + 63U) >> 6U));
                new_last_len = last_len;
            } else {
                __ubuf__ float* addr[4] = {
                    s0, s0 + run_len * 2U,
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
        pipe_barrier(PIPE_V);
        __ubuf__ float* tmp_p = cur_src; cur_src = cur_dst; cur_dst = tmp_p;
        n_runs = full_groups + ((rem > 0U) ? 1U : 0U);
        run_len <<= 2U;
        last_len = new_last_len;
    }

    const uint32_t p_al64 = AlignUp(p_real, 64U);
    const uint8_t  p_rep  = static_cast<uint8_t>(p_al64 >> 6U);
    auto* s_key_p = UbPtr<float>(ub_b, SKEY_OFF);
    auto* s_val_p = UbPtr<float>(ub_b, SVAL_OFF);
    DupF32(s_key_p, -1.0f, static_cast<uint8_t>((p_al64 + 128U) >> 6U));
    DupF32(s_val_p,  0.0f, 1U);
    pipe_barrier(PIPE_V);

    {
        auto* src_u32 = reinterpret_cast<__ubuf__ uint32_t*>(cur_src);
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(p_real * 2U));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(s_key_p + 64U), src_u32, src_u32, 1U, 1U, 1U, 8U, 0U);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(s_val_p + 64U), src_u32, src_u32, 1U, 1U, 2U, 8U, 0U);
        set_mask_norm();
    }
    pipe_barrier(PIPE_V);
    if (p_real == 1U) {
        CopyI32(reinterpret_cast<__ubuf__ int32_t*>(acc_key_p), reinterpret_cast<__ubuf__ int32_t*>(s_key_p + 64U), 1U);
        CopyI32(reinterpret_cast<__ubuf__ int32_t*>(acc_val_p), reinterpret_cast<__ubuf__ int32_t*>(s_val_p + 64U), 1U);
        return 1U;
    }

    auto* sh_key_p     = UbPtr<float>(ub_b, SH_KEY_OFF);
    auto* sh_val_p     = UbPtr<float>(ub_b, SH_VAL_OFF);
    auto* tmp_add_p    = UbPtr<float>(ub_b, TMP_ADD_OFF);
    auto* eq_mask_p    = UbPtr<uint8_t>(ub_b, EQ_MASK_OFF);
    auto* eq_mask_u32  = UbPtr<uint32_t>(ub_b, EQ_MASK_OFF);
    auto* shift_mask_i = UbPtr<int32_t>(ub_b, SHIFT_MASK_OFF);
    auto* shift_mask_u = UbPtr<uint32_t>(ub_b, SHIFT_MASK_OFF);

    set_cmpmask(s_val_p);
    DupI32(shift_mask_i, -1, 192U);
    pipe_barrier(PIPE_V);

    for (uint32_t d = 1U; d < p_real; d <<= 1U) {
        if (d <= 4U) {
            const uint32_t sm0 = (d == 1U) ? 0xFFFFFF80U : ((d == 2U) ? 0xFFFFFFC0U : 0xFFFFFFF0U);
            set_mask_norm();
            set_vector_mask(0ULL, 1ULL);
            vector_dup(shift_mask_i, static_cast<int32_t>(sm0), 1U, 1U, 1U, 8U, 0U);
            pipe_barrier(PIPE_V);
            ReduceU32PairNoCnt(
                reinterpret_cast<__ubuf__ uint32_t*>(sh_key_p), reinterpret_cast<__ubuf__ uint32_t*>(s_key_p + 56U),
                reinterpret_cast<__ubuf__ uint32_t*>(sh_val_p), reinterpret_cast<__ubuf__ uint32_t*>(s_val_p + 56U),
                shift_mask_u, p_real + (8U - d));
            pipe_barrier(PIPE_V);
            SetMask64();
            vcmpv_eq(eq_mask_p, s_key_p + 64U, sh_key_p, p_rep, 1U, 1U, 1U, 8U, 8U, 8U);
        } else if (d <= 64U) {
            SetMask64();
            vcmpv_eq(eq_mask_p, s_key_p + 64U, s_key_p + (64U - d), p_rep, 1U, 1U, 1U, 8U, 8U, 8U);
        } else {
            DupF32(sh_key_p, -1.0f, static_cast<uint8_t>(d >> 6U));
            DupF32(sh_val_p,  0.0f, static_cast<uint8_t>(d >> 6U));
            if (p_al64 > d) {
                const uint8_t cr = static_cast<uint8_t>((p_al64 - d) >> 6U);
                CopyI32(reinterpret_cast<__ubuf__ int32_t*>(sh_key_p + d),
                        reinterpret_cast<__ubuf__ int32_t*>(s_key_p + 64U), cr);
                CopyI32(reinterpret_cast<__ubuf__ int32_t*>(sh_val_p + d),
                        reinterpret_cast<__ubuf__ int32_t*>(s_val_p + 64U), cr);
            }
            pipe_barrier(PIPE_V);
            SetMask64();
            vcmpv_eq(eq_mask_p, s_key_p + 64U, sh_key_p, p_rep, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);

        if (d >= 4U) {
            const uint32_t eq_cnt = ReduceU32Count(
                reinterpret_cast<__ubuf__ uint32_t*>(acc_key_p),
                reinterpret_cast<__ubuf__ uint32_t*>(s_key_p + 64U), eq_mask_u32, p_real);
            if (eq_cnt == 0U) break;
        }
        __ubuf__ float* add_src = (d >= 8U && d <= 64U) ? (s_val_p + (64U - d)) : sh_val_p;
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(p_al64));
        vsel(tmp_add_p, add_src, eq_mask_p, 1U, 1U, 1U, 1U, 8U, 8U, 8U, 1U);
        set_mask_norm();
        pipe_barrier(PIPE_V);
        SetMask64();
        vadd(s_val_p + 64U, s_val_p + 64U, tmp_add_p, p_rep, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
    }

    set_mask_norm();
    set_vector_mask(0ULL, 1ULL);
    vector_dup(shift_mask_i, static_cast<int32_t>(0xFFFFFFFEU), 1U, 1U, 1U, 8U, 0U);
    pipe_barrier(PIPE_V);
    ReduceU32NoCnt(reinterpret_cast<__ubuf__ uint32_t*>(sh_key_p),
        reinterpret_cast<__ubuf__ uint32_t*>(s_key_p + 64U), shift_mask_u, p_real + 1U);
    pipe_barrier(PIPE_V);
    SetMask64();
    vcmpv_ne(eq_mask_p, s_key_p + 64U, sh_key_p, p_rep, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);

    const uint32_t uniq = ReduceU32Count(
        reinterpret_cast<__ubuf__ uint32_t*>(acc_key_p),
        reinterpret_cast<__ubuf__ uint32_t*>(s_key_p + 64U), eq_mask_u32, p_real);
    ReduceU32NoCnt(
        reinterpret_cast<__ubuf__ uint32_t*>(acc_val_p),
        reinterpret_cast<__ubuf__ uint32_t*>(s_val_p + 64U), eq_mask_u32, p_real);
    return uniq;
}

template <typename DT_VAL>
__aicore__ inline void DecodeKeysBare(
    __ubuf__ uint8_t* ub_b,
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
    const uint32_t cnt_al32 = AlignUp(cnt, 32U);
    const uint8_t  rep64    = static_cast<uint8_t>(cnt_al64 >> 6U);
    const uint8_t  rep32    = static_cast<uint8_t>(cnt_al32 >> 5U);

    auto* acc_key_p = UbPtr<float>(ub_b, 0U);
    auto* acc_val_p = UbPtr<float>(ub_b, C3_SORT_CAP * 4U);
    auto* row_i32_p = UbPtr<int32_t>(ub_b, ROW_I32_OFF);
    auto* col_i32_p = UbPtr<int32_t>(ub_b, COL_I32_OFF);
    auto* base_v_p  = UbPtr<float>(ub_b, BASE_V_OFF);
    auto* cmask_p   = UbPtr<int32_t>(ub_b, BASE_V_OFF + 256U);
    auto* row_i64_p = UbPtr<int64_t>(ub_b, ROW_I64_OFF);
    auto* col_i64_p = UbPtr<int64_t>(ub_b, COL_I64_OFF);

    DupF32(base_v_p, C3_SCORE_BASE, 1U);
    DupI32(cmask_p, static_cast<int32_t>((1U << n_shift) - 1U), 64U);
    if constexpr (sizeof(DT_VAL) == sizeof(half)) {
        SetMask64();
        vconv_f322f16r(UbPtr<half>(ub_b, VAL_H_OFF), acc_val_p, rep64, 1U, 1U, 4U, 8U);
    }
    pipe_barrier(PIPE_V);

    SetMask64();
    vsub(reinterpret_cast<__ubuf__ float*>(col_i32_p), base_v_p, acc_key_p, rep64, 1U, 1U, 1U, 8U, 0U, 8U);
    pipe_barrier(PIPE_V);
    vconv_f322s32r(col_i32_p, reinterpret_cast<__ubuf__ float*>(col_i32_p), rep64, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);

    vshr(reinterpret_cast<__ubuf__ uint32_t*>(row_i32_p),
         reinterpret_cast<__ubuf__ uint32_t*>(col_i32_p), n_shift, rep64, 1U, 1U, 8U, 8U, false);
    SetMask128();
    vand(reinterpret_cast<__ubuf__ uint16_t*>(col_i32_p),
         reinterpret_cast<__ubuf__ uint16_t*>(col_i32_p),
         reinterpret_cast<__ubuf__ uint16_t*>(cmask_p), rep64, 1U, 1U, 1U, 8U, 8U, 0U);
    pipe_barrier(PIPE_V);

    SetMask32();
    vconv_s322s64(row_i64_p, row_i32_p, rep32, 1U, 1U, 8U, 4U);
    vconv_s322s64(col_i64_p, col_i32_p, rep32, 1U, 1U, 8U, 4U);
}

// =============================================================================
// MAIN ENTRY: 20-AIV Ultra-Slim (<10KB) Bare-CCE B-ELL Specialist Kernel (v4)
// =============================================================================
template <typename DT_VAL>
__aicore__ inline void RunC3U1Spec(
    uint64_t M64,
    uint64_t K64,
    uint64_t N64,
    uint64_t E1_64,
    uint64_t E2_64,
    uint64_t U64,
    uint32_t cores,
    __gm__ const int64_t* rowA_gm,
    __gm__ const int64_t* colA_gm,
    __gm__ const DT_VAL* valA_gm,
    __gm__ const int64_t* rowB_gm,
    __gm__ const int64_t* colB_gm,
    __gm__ const DT_VAL* valB_gm,
    __gm__ int64_t* out_row_gm,
    __gm__ int64_t* out_col_gm,
    __gm__ DT_VAL* out_val_gm)
{
    constexpr bool IS_FP32 = (sizeof(DT_VAL) == sizeof(float));
    const uint32_t core = static_cast<uint32_t>(AscendC::GetBlockIdx());
    if (core >= cores) return;

    AscendC::InitSocState();
    AscendC::LocalTensor<uint8_t> ub(AscendC::TPosition::VECCALC, 0U, C3_UB_BYTES);
    auto* ub_b = reinterpret_cast<__ubuf__ uint8_t*>(ub.GetPhyAddr());

    const uint32_t K  = static_cast<uint32_t>(K64);
    const uint32_t N  = static_cast<uint32_t>(N64);
    const uint32_t E1 = static_cast<uint32_t>(E1_64);
    const uint32_t E2 = static_cast<uint32_t>(E2_64);
    const uint32_t n_shift = ComputeNShift(N);

    const uint32_t k_begin = static_cast<uint32_t>((K64 * core) / cores);
    const uint32_t k_end   = static_cast<uint32_t>((K64 * (core + 1ULL)) / cores);
    const uint32_t my_k    = k_end - k_begin;

    const uint32_t row_begin = static_cast<uint32_t>((M64 * core) / cores);
    const uint32_t row_end   = static_cast<uint32_t>((M64 * (core + 1ULL)) / cores);
    const uint32_t my_rows   = row_end - row_begin;

    const uint64_t gm_bcol_bytes = IS_FP32
        ? AlignUp64(K64 * C3_ELL_W * 2ULL, 64ULL)
        : AlignUp64(K64 * C3_ELL_W * 4ULL, 64ULL);
    const uint64_t gm_bval_bytes = IS_FP32
        ? AlignUp64(K64 * C3_ELL_W * 4ULL, 64ULL) : 0ULL;
    const uint64_t gm_meta_bytes = AlignUp64(static_cast<uint64_t>(cores) * 32ULL, 64ULL);

    auto* scratch_u8 = reinterpret_cast<__gm__ uint8_t*>(out_row_gm);
    auto* gm_b_col   = reinterpret_cast<__gm__ int16_t*>(scratch_u8);
    auto* gm_b_nv    = reinterpret_cast<__gm__ uint32_t*>(scratch_u8);
    auto* gm_b_val   = reinterpret_cast<__gm__ float*>(scratch_u8 + gm_bcol_bytes);
    auto* gm_meta    = reinterpret_cast<__gm__ uint32_t*>(scratch_u8 + gm_bcol_bytes + gm_bval_bytes);

    const uint64_t counts_byte_off = ((2ULL * U64 * 8ULL - 2048ULL) & ~63ULL);
    auto* core_counts_gm = reinterpret_cast<__gm__ uint32_t*>(scratch_u8 + counts_byte_off);
    const uint64_t u_safe = ((counts_byte_off / 8ULL) - U64) & ~15ULL;
    const uint64_t scratch_end_el = AlignUp64((gm_bcol_bytes + gm_bval_bytes + gm_meta_bytes + 7ULL) >> 3U, 64ULL);

    // Top persistent UB buffers (TAIL_CAP=1024 -> 2x fewer Fill DMAs!)
    const uint32_t neg1_bytes = C3_TAIL_CAP * 8U;
    const uint32_t zero_bytes = C3_TAIL_CAP * static_cast<uint32_t>(sizeof(DT_VAL));
    const uint32_t tail_off   = C3_UB_BYTES - AlignUp32(neg1_bytes + zero_bytes);
    const uint32_t send_off   = tail_off - 64U;
    const uint32_t recv_off   = send_off - AlignUp32(cores * 32U);
    const uint32_t usable_end = recv_off;

    auto* neg1_p = UbPtr<int64_t>(ub_b, tail_off);
    auto* zero_p = UbPtr<DT_VAL>(ub_b, tail_off + neg1_bytes);

    // -------------------------------------------------------------------------
    // STAGE 1A: 1-Chunk (E2<=5120) Ultra-Slim B-ELL Build!
    //   - 1 single burst LoadGm (40KB+40KB+20KB) -> halves V_S/S_V/MTE2_V syncs & code size!
    //   - Reuses raw_rb/raw_cb after vconv for m_kf/m_n/m_v!
    //   - FP16: 100% L1-Stack loc_nv (3.3KB); FP32: L1-Stack loc_col (1.6KB) + UB val!
    // -------------------------------------------------------------------------
    uint32_t my_max_deg = 0U;
    if (my_k > 0U) {
        const uint32_t loc_col_bytes = IS_FP32 ? AlignUp32(my_k * C3_ELL_W * 2U) : AlignUp32(my_k * C3_ELL_W * 4U);
        const uint32_t loc_val_bytes = IS_FP32 ? AlignUp32(my_k * C3_ELL_W * 4U) : 0U;
        const uint32_t stage_off     = loc_col_bytes + loc_val_bytes;

        auto* b_loc_col_p = UbPtr<int16_t>(ub_b, 0U);
        auto* b_loc_nv_p  = UbPtr<uint32_t>(ub_b, 0U);
        auto* b_loc_val_p = UbPtr<float>(ub_b, loc_col_bytes);

        if constexpr (IS_FP32) {
            DupI32(UbPtr<int32_t>(ub_b, 0U), -1, loc_col_bytes >> 2U);
        } else {
            DupI32(UbPtr<int32_t>(ub_b, 0U), 0x0000FFFF, loc_col_bytes >> 2U);
        }

        const uint32_t b_ch = (E2 <= 5120U) ? AlignUp(E2, 64U) : 4096U;
        const uint32_t cmp_b_bytes = AlignUp32(b_ch >> 3U);
        const uint32_t vb_bytes    = AlignUp32(b_ch * static_cast<uint32_t>(sizeof(DT_VAL)));

        uint32_t bo = stage_off;
        auto* cmp_lo_p = UbPtr<uint8_t>(ub_b, bo);  bo += cmp_b_bytes;
        auto* cmp_hi_p = UbPtr<uint8_t>(ub_b, bo);  bo += cmp_b_bytes;
        auto* raw_rb_p = UbPtr<int64_t>(ub_b, bo);  bo += b_ch * 8U;
        auto* raw_cb_p = UbPtr<int64_t>(ub_b, bo);  bo += b_ch * 8U;
        auto* raw_vb_p = UbPtr<DT_VAL>(ub_b, bo);   bo += vb_bytes;
        auto* f32_rb_p = UbPtr<float>(ub_b, bo);    bo += b_ch * 4U;
        auto* u32_cb_p = UbPtr<uint32_t>(ub_b, bo);

        // Reuse raw_rb (b_ch*8B) and raw_cb (b_ch*8B) after vconv for matched outputs!
        auto* m_kf_p = reinterpret_cast<__ubuf__ float*>(raw_rb_p);
        auto* m_n_p  = reinterpret_cast<__ubuf__ int32_t*>(raw_rb_p) + b_ch;
        auto* m_vf_p = reinterpret_cast<__ubuf__ float*>(raw_cb_p);
        auto* m_vh_p = reinterpret_cast<__ubuf__ uint16_t*>(raw_cb_p);

        uint64_t deg64[4] = {0ULL, 0ULL, 0ULL, 0ULL};
        uint8_t* deg = reinterpret_cast<uint8_t*>(deg64);
        union {
            union { uint64_t u64[26U * 8U];  int16_t  i16[26U * 32U]; } col; // 1664 B
            union { uint64_t u64[26U * 16U]; uint32_t u32[26U * 32U]; } nv;  // 3328 B
        } loc;

        float f_lo = BitsToF32(U32ToF32Bits(k_begin));
        float f_hi = BitsToF32(U32ToF32Bits(k_end));
        const uint32_t num_b_ch = (E2 + b_ch - 1U) / b_ch;

        for (uint32_t ci = 0U; ci < num_b_ch; ++ci) {
            const uint32_t ch   = (num_b_ch > 1U) ? ((ci + core) % num_b_ch) : 0U;
            const uint32_t base = ch * b_ch;
            const uint32_t cnt  = MinU32(b_ch, E2 - base);
            const uint32_t cnt_al64 = AlignUp(cnt, 64U);
            const uint8_t  rep32    = static_cast<uint8_t>(cnt_al64 >> 5U);
            const uint8_t  rep64    = static_cast<uint8_t>(cnt_al64 >> 6U);

            LoadGm(raw_rb_p, rowB_gm + base, cnt);
            LoadGm(raw_cb_p, colB_gm + base, cnt);
            LoadGm(raw_vb_p, valB_gm + base, cnt);
            PipeSync<PIPE_MTE2, PIPE_V>();

            SetMask32();
            vconv_s642f32z(f32_rb_p, raw_rb_p, rep32, 1U, 1U, 4U, 8U);
            vconv_s642s32(reinterpret_cast<__ubuf__ int32_t*>(u32_cb_p), raw_cb_p, rep32, 1U, 1U, 4U, 8U);
            pipe_barrier(PIPE_V);

            SetMask64();
            vcmpvs_ge(cmp_lo_p, f32_rb_p, f_lo, rep64, 1U, 1U, 8U, 8U);
            vcmpvs_lt(cmp_hi_p, f32_rb_p, f_hi, rep64, 1U, 1U, 8U, 8U);
            pipe_barrier(PIPE_V);
            AndMaskU16(reinterpret_cast<__ubuf__ uint16_t*>(cmp_lo_p),
                reinterpret_cast<__ubuf__ uint16_t*>(cmp_lo_p),
                reinterpret_cast<__ubuf__ uint16_t*>(cmp_hi_p), cnt_al64 >> 4U);
            pipe_barrier(PIPE_V);

            const uint32_t matched = ReduceU32Count(
                reinterpret_cast<__ubuf__ uint32_t*>(m_kf_p),
                reinterpret_cast<__ubuf__ uint32_t*>(f32_rb_p),
                reinterpret_cast<__ubuf__ uint32_t*>(cmp_lo_p), cnt);

            if (matched > 0U) {
                const uint32_t m_al64 = AlignUp(matched, 64U);
                const uint8_t  m_rep  = static_cast<uint8_t>(m_al64 >> 6U);
                if constexpr (IS_FP32) {
                    ReduceU32PairNoCnt(
                        reinterpret_cast<__ubuf__ uint32_t*>(m_n_p), u32_cb_p,
                        reinterpret_cast<__ubuf__ uint32_t*>(m_vf_p),
                        reinterpret_cast<__ubuf__ uint32_t*>(raw_vb_p),
                        reinterpret_cast<__ubuf__ uint32_t*>(cmp_lo_p), cnt);
                } else {
                    ReduceU32NoCnt(reinterpret_cast<__ubuf__ uint32_t*>(m_n_p), u32_cb_p,
                        reinterpret_cast<__ubuf__ uint32_t*>(cmp_lo_p), cnt);
                    ReduceU16NoCnt(m_vh_p, reinterpret_cast<__ubuf__ uint16_t*>(raw_vb_p),
                        reinterpret_cast<__ubuf__ uint16_t*>(cmp_lo_p), cnt);
                }
                pipe_barrier(PIPE_V);

                auto* m_ki_p = reinterpret_cast<__ubuf__ int32_t*>(m_kf_p);
                SetMask64();
                vconv_f322s32r(m_ki_p, m_kf_p, m_rep, 1U, 1U, 8U, 8U);
                pipe_barrier(PIPE_V);
                vadds(m_ki_p, m_ki_p, -static_cast<int32_t>(k_begin), m_rep, 1U, 1U, 8U, 8U);
                pipe_barrier(PIPE_V);
                vshl(reinterpret_cast<__ubuf__ uint32_t*>(m_ki_p),
                     reinterpret_cast<__ubuf__ uint32_t*>(m_ki_p), 16U, m_rep, 1U, 1U, 8U, 8U);
                pipe_barrier(PIPE_V);
                vadd(m_ki_p, m_ki_p, m_n_p, m_rep, 1U, 1U, 1U, 8U, 8U, 8U);
                PipeSync<PIPE_V, PIPE_S>();

                auto* kn64_p = reinterpret_cast<__ubuf__ const uint64_t*>(m_ki_p);
                auto* kn32_p = reinterpret_cast<__ubuf__ const uint32_t*>(m_ki_p);
                const uint32_t pairs = matched >> 1U;

                if constexpr (IS_FP32) {
                    auto* v64_p = reinterpret_cast<__ubuf__ const uint64_t*>(m_vf_p);
                    auto* v32_p = reinterpret_cast<__ubuf__ const uint32_t*>(m_vf_p);
                    auto* dst32 = reinterpret_cast<__ubuf__ uint32_t*>(b_loc_val_p);
                    for (uint32_t p = 0U; p < pairs; ++p) {
                        const uint64_t kn2 = kn64_p[p];
                        const uint64_t v2  = v64_p[p];
                        const uint32_t a0 = static_cast<uint32_t>(kn2), n0 = a0 & 0xFFFFU;
                        if (n0 < N) { const uint32_t lk = a0 >> 16U, d = deg[lk]; if (d < C3_ELL_W) { deg[lk] = static_cast<uint8_t>(d + 1U); loc.col.i16[lk * C3_ELL_W + d] = static_cast<int16_t>(n0); dst32[lk * C3_ELL_W + d] = static_cast<uint32_t>(v2); } }
                        const uint32_t a1 = static_cast<uint32_t>(kn2 >> 32U), n1 = a1 & 0xFFFFU;
                        if (n1 < N) { const uint32_t lk = a1 >> 16U, d = deg[lk]; if (d < C3_ELL_W) { deg[lk] = static_cast<uint8_t>(d + 1U); loc.col.i16[lk * C3_ELL_W + d] = static_cast<int16_t>(n1); dst32[lk * C3_ELL_W + d] = static_cast<uint32_t>(v2 >> 32U); } }
                    }
                    if ((matched & 1U) != 0U) {
                        const uint32_t a0 = kn32_p[matched - 1U], n0 = a0 & 0xFFFFU;
                        if (n0 < N) { const uint32_t lk = a0 >> 16U, d = deg[lk]; if (d < C3_ELL_W) { deg[lk] = static_cast<uint8_t>(d + 1U); loc.col.i16[lk * C3_ELL_W + d] = static_cast<int16_t>(n0); dst32[lk * C3_ELL_W + d] = v32_p[matched - 1U]; } }
                    }
                } else {
                    auto* v32_p = reinterpret_cast<__ubuf__ const uint32_t*>(m_vh_p);
                    for (uint32_t p = 0U; p < pairs; ++p) {
                        const uint64_t kn2 = kn64_p[p];
                        const uint32_t v2  = v32_p[p];
                        const uint32_t a0 = static_cast<uint32_t>(kn2), n0 = a0 & 0xFFFFU;
                        if (n0 < N) { const uint32_t lk = a0 >> 16U, d = deg[lk]; if (d < C3_ELL_W) { deg[lk] = static_cast<uint8_t>(d + 1U); loc.nv.u32[lk * C3_ELL_W + d] = ((v2 & 0xFFFFU) << 16U) | n0; } }
                        const uint32_t a1 = static_cast<uint32_t>(kn2 >> 32U), n1 = a1 & 0xFFFFU;
                        if (n1 < N) { const uint32_t lk = a1 >> 16U, d = deg[lk]; if (d < C3_ELL_W) { deg[lk] = static_cast<uint8_t>(d + 1U); loc.nv.u32[lk * C3_ELL_W + d] = (v2 & 0xFFFF0000U) | n1; } }
                    }
                    if ((matched & 1U) != 0U) {
                        const uint32_t a0 = kn32_p[matched - 1U], n0 = a0 & 0xFFFFU;
                        if (n0 < N) { const uint32_t lk = a0 >> 16U, d = deg[lk]; if (d < C3_ELL_W) { deg[lk] = static_cast<uint8_t>(d + 1U); loc.nv.u32[lk * C3_ELL_W + d] = (static_cast<uint32_t>(m_vh_p[matched - 1U]) << 16U) | n0; } }
                    }
                }
                if (ci + 1U < num_b_ch) PipeSync<PIPE_S, PIPE_MTE2>();
            } else if (ci + 1U < num_b_ch) {
                PipeSync<PIPE_V, PIPE_MTE2>();
            }
        }

        if constexpr (IS_FP32) {
            auto* dst_col64 = reinterpret_cast<__ubuf__ uint64_t*>(b_loc_col_p);
            for (uint32_t r = 0U; r < my_k; ++r) {
                const uint32_t dr = deg[r];
                if (dr > my_max_deg) my_max_deg = dr;
                if (dr == 0U) continue;
                const uint32_t dr_al4 = AlignUp(dr, 4U);
                for (uint32_t j = dr; j < dr_al4; ++j) loc.col.i16[r * C3_ELL_W + j] = static_cast<int16_t>(-1);
                const uint32_t nq = dr_al4 >> 2U;
                for (uint32_t q = 0U; q < nq; ++q) dst_col64[r * 8U + q] = loc.col.u64[r * 8U + q];
            }
            PipeSync<PIPE_S, PIPE_MTE3>();
            PipeSync<PIPE_V, PIPE_MTE3>();
            DmaOutBytes(gm_b_col + static_cast<uint64_t>(k_begin) * C3_ELL_W, b_loc_col_p, my_k * C3_ELL_W * 2U);
            DmaOutBytes(gm_b_val + static_cast<uint64_t>(k_begin) * C3_ELL_W, b_loc_val_p, my_k * C3_ELL_W * 4U);
        } else {
            auto* dst_nv64 = reinterpret_cast<__ubuf__ uint64_t*>(b_loc_nv_p);
            for (uint32_t r = 0U; r < my_k; ++r) {
                const uint32_t dr = deg[r];
                if (dr > my_max_deg) my_max_deg = dr;
                if (dr == 0U) continue;
                if ((dr & 1U) != 0U) loc.nv.u32[r * C3_ELL_W + dr] = 0x0000FFFFU;
                const uint32_t nq = (dr + 1U) >> 1U;
                for (uint32_t q = 0U; q < nq; ++q) dst_nv64[r * 16U + q] = loc.nv.u64[r * 16U + q];
            }
            PipeSync<PIPE_S, PIPE_MTE3>();
            PipeSync<PIPE_V, PIPE_MTE3>();
            DmaOutBytes(gm_b_nv + static_cast<uint64_t>(k_begin) * C3_ELL_W, b_loc_nv_p, my_k * C3_ELL_W * 4U);
        }
    }

    {
        auto* meta_p = UbPtr<uint32_t>(ub_b, send_off);
        meta_p[0] = my_max_deg;
        PipeSync<PIPE_S, PIPE_MTE3>();
        DmaOutBytes(gm_meta + core * 8U, meta_p, 32U);
    }

    // Split-Phase FFTS #1 (flag 13): 100% hidden behind tail init + Stage 1B 1-chunk A-filter!
    pipe_barrier(PIPE_MTE3);
    ffts_cross_core_sync(PIPE_MTE3, 0x0d01U);
    PipeSync<PIPE_MTE3, PIPE_V>();
    PipeSync<PIPE_MTE3, PIPE_MTE2>();

    // -------------------------------------------------------------------------
    // STAGE 1B (100% OVERLAPPED BEHIND FLAG 13): 1-Chunk Zero-Scalar PIPE_V A-Filter!
    // -------------------------------------------------------------------------
    DupI32(reinterpret_cast<__ubuf__ int32_t*>(neg1_p), -1, C3_TAIL_CAP * 2U);
    DupI32(reinterpret_cast<__ubuf__ int32_t*>(zero_p), 0, zero_bytes >> 2U);

    const uint32_t my_a_rs_off = usable_end - C3_MY_A_CAP * 4U;
    const uint32_t my_a_va_off = my_a_rs_off - C3_MY_A_CAP * 4U;
    const uint32_t my_a_kc_off = my_a_va_off - C3_MY_A_CAP * 4U;
    const uint32_t my_a_kv_off = IS_FP32 ? (my_a_kc_off - C3_MY_A_CAP * 4U) : my_a_kc_off;
    const uint32_t stage2_end  = my_a_kv_off;

    auto* a_rscore_p   = UbPtr<float>(ub_b, my_a_rs_off);
    auto* a_val_p      = UbPtr<float>(ub_b, my_a_va_off);
    auto* a_koff_col_p = UbPtr<uint32_t>(ub_b, my_a_kc_off);
    auto* a_koff_val_p = UbPtr<uint32_t>(ub_b, my_a_kv_off);

    const uint32_t sent_col_off = IS_FP32 ? (K * C3_ELL_W * 2U) : (K * C3_ELL_W * 4U);
    const uint32_t w_col_sh     = IS_FP32 ? 6U : 7U;

    uint32_t my_a_cnt = 0U;
    if (my_rows > 0U) {
        const uint32_t a_ch = (E1 <= 5120U) ? AlignUp(E1, 64U) : 4096U;
        const uint32_t cmp_a_bytes = AlignUp32(a_ch >> 3U);
        const uint32_t va_bytes    = AlignUp32(a_ch * static_cast<uint32_t>(sizeof(DT_VAL)));

        uint32_t ao = 0U;
        auto* base_p   = UbPtr<float>(ub_b, ao);    ao += 256U;
        auto* cmp_lo_p = UbPtr<uint8_t>(ub_b, ao);  ao += cmp_a_bytes;
        auto* cmp_hi_p = UbPtr<uint8_t>(ub_b, ao);  ao += cmp_a_bytes;
        auto* raw_ra_p = UbPtr<int64_t>(ub_b, ao);  ao += a_ch * 8U;
        auto* raw_ca_p = UbPtr<int64_t>(ub_b, ao);  ao += a_ch * 8U;
        auto* raw_va_p = UbPtr<DT_VAL>(ub_b, ao);   ao += va_bytes;
        auto* f32_ra_p = UbPtr<float>(ub_b, ao);    ao += a_ch * 4U;
        auto* u32_ca_p = UbPtr<uint32_t>(ub_b, ao);

        // Reuse raw_ra & raw_ca after vconv!
        auto* m_rf_p = reinterpret_cast<__ubuf__ float*>(raw_ra_p);
        auto* m_vh_p = reinterpret_cast<__ubuf__ uint16_t*>(raw_ca_p);

        DupF32(base_p, C3_SCORE_BASE, 1U);
        DupI32(reinterpret_cast<__ubuf__ int32_t*>(a_koff_col_p), static_cast<int32_t>(sent_col_off), C3_MY_A_CAP);
        if constexpr (IS_FP32) {
            DupI32(reinterpret_cast<__ubuf__ int32_t*>(a_koff_val_p), 0, C3_MY_A_CAP);
        }

        float f_lo      = BitsToF32(U32ToF32Bits(row_begin));
        float f_hi      = BitsToF32(U32ToF32Bits(row_end));
        float f_nstride = BitsToF32(U32ToF32Bits(1U << n_shift));
        const uint32_t num_a_ch = (E1 + a_ch - 1U) / a_ch;

        for (uint32_t ci = 0U; ci < num_a_ch; ++ci) {
            const uint32_t ch   = (num_a_ch > 1U) ? ((ci + core) % num_a_ch) : 0U;
            const uint32_t base = ch * a_ch;
            const uint32_t cnt  = MinU32(a_ch, E1 - base);
            const uint32_t cnt_al64 = AlignUp(cnt, 64U);
            const uint8_t  rep32    = static_cast<uint8_t>(cnt_al64 >> 5U);
            const uint8_t  rep64    = static_cast<uint8_t>(cnt_al64 >> 6U);

            LoadGm(raw_ra_p, rowA_gm + base, cnt);
            LoadGm(raw_ca_p, colA_gm + base, cnt);
            LoadGm(raw_va_p, valA_gm + base, cnt);
            PipeSync<PIPE_MTE2, PIPE_V>();

            SetMask32();
            vconv_s642f32z(f32_ra_p, raw_ra_p, rep32, 1U, 1U, 4U, 8U);
            vconv_s642s32(reinterpret_cast<__ubuf__ int32_t*>(u32_ca_p), raw_ca_p, rep32, 1U, 1U, 4U, 8U);
            pipe_barrier(PIPE_V);

            SetMask64();
            vcmpvs_ge(cmp_lo_p, f32_ra_p, f_lo, rep64, 1U, 1U, 8U, 8U);
            vcmpvs_lt(cmp_hi_p, f32_ra_p, f_hi, rep64, 1U, 1U, 8U, 8U);
            pipe_barrier(PIPE_V);
            AndMaskU16(reinterpret_cast<__ubuf__ uint16_t*>(cmp_lo_p),
                reinterpret_cast<__ubuf__ uint16_t*>(cmp_lo_p),
                reinterpret_cast<__ubuf__ uint16_t*>(cmp_hi_p), cnt_al64 >> 4U);
            pipe_barrier(PIPE_V);

            const uint32_t matched = ReduceU32Count(
                reinterpret_cast<__ubuf__ uint32_t*>(m_rf_p),
                reinterpret_cast<__ubuf__ uint32_t*>(f32_ra_p),
                reinterpret_cast<__ubuf__ uint32_t*>(cmp_lo_p), cnt);

            if (matched > 0U) {
                const uint32_t m_al64 = AlignUp(matched, 64U);
                if (my_a_cnt + m_al64 <= C3_MY_A_CAP) {
                    const uint8_t m_rep = static_cast<uint8_t>(m_al64 >> 6U);
                    if constexpr (IS_FP32) {
                        ReduceU32PairNoCnt(
                            a_koff_col_p + my_a_cnt, u32_ca_p,
                            reinterpret_cast<__ubuf__ uint32_t*>(a_val_p + my_a_cnt),
                            reinterpret_cast<__ubuf__ uint32_t*>(raw_va_p),
                            reinterpret_cast<__ubuf__ uint32_t*>(cmp_lo_p), cnt);
                    } else {
                        ReduceU32NoCnt(a_koff_col_p + my_a_cnt, u32_ca_p,
                            reinterpret_cast<__ubuf__ uint32_t*>(cmp_lo_p), cnt);
                        ReduceU16NoCnt(m_vh_p, reinterpret_cast<__ubuf__ uint16_t*>(raw_va_p),
                            reinterpret_cast<__ubuf__ uint16_t*>(cmp_lo_p), cnt);
                    }
                    pipe_barrier(PIPE_V);

                    SetMask64();
                    vmuls(a_rscore_p + my_a_cnt, m_rf_p, f_nstride, m_rep, 1U, 1U, 8U, 8U);
                    vshl(a_koff_col_p + my_a_cnt, a_koff_col_p + my_a_cnt, w_col_sh, m_rep, 1U, 1U, 8U, 8U);
                    if constexpr (!IS_FP32) {
                        vconv_f162f32(a_val_p + my_a_cnt, reinterpret_cast<__ubuf__ half*>(m_vh_p), m_rep, 1U, 1U, 8U, 4U);
                    }
                    pipe_barrier(PIPE_V);
                    vsub(a_rscore_p + my_a_cnt, base_p, a_rscore_p + my_a_cnt, m_rep, 1U, 1U, 1U, 8U, 0U, 8U);
                    if constexpr (IS_FP32) {
                        vshl(a_koff_val_p + my_a_cnt, a_koff_col_p + my_a_cnt, 1U, m_rep, 1U, 1U, 8U, 8U);
                    }
                    if (matched < m_al64) {
                        pipe_barrier(PIPE_V);
                        const uint32_t rem64 = matched & 63U;
                        const uint32_t blk64 = my_a_cnt + (matched & ~63U);
                        if (rem64 != 0U) {
                            set_mask_norm();
                            set_vector_mask(0ULL, ~((1ULL << rem64) - 1ULL));
                            vector_dup(reinterpret_cast<__ubuf__ int32_t*>(a_koff_col_p + blk64),
                                static_cast<int32_t>(sent_col_off), 1U, 1U, 1U, 8U, 0U);
                            if constexpr (IS_FP32) {
                                vector_dup(reinterpret_cast<__ubuf__ int32_t*>(a_koff_val_p + blk64),
                                    0, 1U, 1U, 1U, 8U, 0U);
                            }
                        }
                    }
                    my_a_cnt += (num_a_ch == 1U) ? matched : AlignUp(matched, 8U);
                }
            }
            if (ci + 1U < num_a_ch) PipeSync<PIPE_V, PIPE_MTE2>();
        }
        PipeSync<PIPE_V, PIPE_MTE2>();
    }

    wait_flag_dev(13);
    PipeSync<PIPE_S, PIPE_MTE2>();

    // -------------------------------------------------------------------------
    // STAGE 2: 64-Aligned Adaptive SUB_B (6/8 -> 4) B-ELL vgather!
    // -------------------------------------------------------------------------
    constexpr uint32_t ACC_KEY_OFF = 0U;
    constexpr uint32_t ACC_VAL_OFF = C3_SORT_CAP * 4U;
    const uint32_t b_col_ub_off    = C3_SORT_CAP * 8U;
    const uint32_t b_col_ub_bytes  = IS_FP32
        ? AlignUp32((K + 1U) * C3_ELL_W * 2U)
        : AlignUp32((K + 1U) * C3_ELL_W * 4U);
    const uint32_t b_val_ub_off    = b_col_ub_off + b_col_ub_bytes;
    const uint32_t b_val_ub_bytes  = IS_FP32 ? AlignUp32(K * C3_ELL_W * 4U) : 0U;
    const uint32_t strip_base_off  = b_val_ub_off + b_val_ub_bytes;

    auto* meta_in_p  = UbPtr<uint32_t>(ub_b, recv_off);
    auto* b_col_ub_p = UbPtr<int16_t>(ub_b, b_col_ub_off);
    auto* b_nv_ub_p  = UbPtr<uint32_t>(ub_b, b_col_ub_off);
    auto* b_val_ub_p = UbPtr<float>(ub_b, b_val_ub_off);

    DmaInBytes(meta_in_p, gm_meta, cores * 32U);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    if (my_a_cnt > 0U) {
        if constexpr (IS_FP32) {
            DmaInBytes(b_col_ub_p, gm_b_col, K * C3_ELL_W * 2U);
            DmaInBytes(b_val_ub_p, gm_b_val, K * C3_ELL_W * 4U);
        } else {
            DmaInBytes(b_nv_ub_p, gm_b_nv, K * C3_ELL_W * 4U);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    }

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    uint32_t global_max_deg = 0U;
    for (uint32_t c = 0U; c < cores; ++c) {
        const uint32_t d = meta_in_p[c * 8U];
        if (d > global_max_deg) global_max_deg = d;
    }
    const uint64_t safe_hi = MinU64(u_safe,
        AlignUp64(MaxU64(scratch_end_el, E1_64 * static_cast<uint64_t>(global_max_deg)), 64ULL));

    PipeSync<PIPE_V, PIPE_MTE3>();

    uint32_t p_stored = 0U;
    uint32_t p_real   = 0U;

    if (my_a_cnt > 0U) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        if (global_max_deg > 0U) {
            set_mask_norm();
            if constexpr (IS_FP32) {
                set_vector_mask(0ULL, 0xFFFFULL);
                vector_dup(reinterpret_cast<__ubuf__ int32_t*>(b_col_ub_p + K * C3_ELL_W), -1, 1U, 1U, 1U, 8U, 0U);
            } else {
                set_vector_mask(0ULL, 0xFFFFFFFFULL);
                vector_dup(reinterpret_cast<__ubuf__ int32_t*>(b_nv_ub_p + K * C3_ELL_W), 0x0000FFFF, 1U, 1U, 1U, 8U, 0U);
            }
            pipe_barrier(PIPE_V);

            constexpr uint32_t SUB_MAX = IS_FP32 ? 6U : 8U;
            const uint32_t avail_strip = stage2_end - strip_base_off;
            const uint32_t need320 = SUB_MAX * 320U * 18U + 512U;
            const uint32_t need256 = SUB_MAX * 256U * 18U + 512U;
            const uint32_t a_strip = (avail_strip >= need320) ? 320U : ((avail_strip >= need256) ? 256U : 128U);
            const uint32_t sub_n   = SUB_MAX * a_strip;

            uint32_t so = strip_base_off;
            auto* g_n16_p     = UbPtr<uint16_t>(ub_b, so); so += AlignUp32((sub_n + 64U) * 2U);
            auto* g_nf_p      = UbPtr<float>(ub_b, so);    so += sub_n * 4U;
            auto* g_vb_p      = UbPtr<float>(ub_b, so);    so += sub_n * 4U;
            auto* all_vmask_p = UbPtr<uint8_t>(ub_b, so);  so += AlignUp32(sub_n >> 3U);
            auto* all_key_p   = UbPtr<float>(ub_b, so);    so += sub_n * 4U;
            auto* all_prod_p  = UbPtr<float>(ub_b, so);

            auto* acc_key_p   = UbPtr<float>(ub_b, ACC_KEY_OFF);
            auto* acc_val_p   = UbPtr<float>(ub_b, ACC_VAL_OFF);
            auto* g_vb_u32_p  = reinterpret_cast<__ubuf__ uint32_t*>(g_vb_p);
            auto* g_vh_u16_p  = reinterpret_cast<__ubuf__ uint16_t*>(all_key_p);

            const uint32_t b_col_base = static_cast<uint32_t>(reinterpret_cast<uint64_t>(b_col_ub_p));
            const uint32_t b_val_base = static_cast<uint32_t>(reinterpret_cast<uint64_t>(b_val_ub_p));

            for (uint32_t a0 = 0U; a0 < my_a_cnt; a0 += a_strip) {
                uint32_t cur_a = MinU32(a_strip, my_a_cnt - a0);
                auto* cur_rs_p = a_rscore_p + a0;
                auto* cur_va_p = a_val_p + a0;
                auto* cur_kc_p = a_koff_col_p + a0;
                auto* cur_kv_p = a_koff_val_p + a0;

                for (uint32_t c0 = 0U; c0 < global_max_deg; ) {
                    const uint32_t sub_b   = (c0 == 0U) ? SUB_MAX : 4U;
                    const uint32_t cur_al  = AlignUp(cur_a, 64U);
                    const uint8_t  rep32   = static_cast<uint8_t>(cur_al >> 6U);
                    const uint8_t  rep16   = static_cast<uint8_t>((cur_al + 127U) >> 7U);
                    const uint32_t bcols   = MinU32(sub_b, global_max_deg - c0);
                    const uint32_t batch_n = bcols * cur_al;
                    const uint8_t  brep64  = static_cast<uint8_t>(batch_n >> 6U);

                    if constexpr (IS_FP32) {
                        set_mask_norm();
                        if (cur_al == 64U) set_vector_mask(0ULL, ~0ULL);
                        else set_vector_mask(~0ULL, ~0ULL);
                        for (uint32_t b = 0U; b < bcols; ++b) {
                            vgather(g_n16_p + b * cur_al, cur_kc_p, b_col_base + (c0 + b) * 2U, 8U, rep16);
                        }
                        SetMask64();
                        for (uint32_t b = 0U; b < bcols; ++b) {
                            vgather(g_vb_u32_p + b * cur_al, cur_kv_p, b_val_base + (c0 + b) * 4U, 8U, rep32);
                        }
                        pipe_barrier(PIPE_V);
                    } else {
                        SetMask64();
                        for (uint32_t b = 0U; b < bcols; ++b) {
                            vgather(g_vb_u32_p + b * cur_al, cur_kc_p, b_col_base + (c0 + b) * 4U, 8U, rep32);
                        }
                        pipe_barrier(PIPE_V);
                        auto* nv16_p = reinterpret_cast<__ubuf__ uint16_t*>(g_vb_u32_p);
                        set_mask_count();
                        set_vector_mask(0ULL, static_cast<uint64_t>(batch_n * 2U));
                        vreducev2(g_n16_p,    nv16_p, nv16_p, 1U, 1U, 1U, 8U, 0U);
                        vreducev2(g_vh_u16_p, nv16_p, nv16_p, 1U, 1U, 2U, 8U, 0U);
                        set_mask_norm();
                        pipe_barrier(PIPE_V);
                    }

                    SetMask64();
                    vconv_s162f32(g_nf_p, reinterpret_cast<__ubuf__ int16_t*>(g_n16_p), brep64, 1U, 1U, 8U, 4U);
                    if constexpr (!IS_FP32) {
                        vconv_f162f32(all_prod_p, reinterpret_cast<__ubuf__ half*>(g_vh_u16_p), brep64, 1U, 1U, 8U, 4U);
                    }
                    pipe_barrier(PIPE_V);

                    float fz = 0.0f;
                    vcmpvs_ge(all_vmask_p, g_nf_p, fz, brep64, 1U, 1U, 8U, 8U);
                    for (uint32_t b = 0U; b < bcols; ++b) {
                        const uint32_t boff = b * cur_al;
                        vsub(all_key_p + boff, cur_rs_p, g_nf_p + boff, rep32, 1U, 1U, 1U, 8U, 8U, 8U);
                        if constexpr (IS_FP32) {
                            vmul(all_prod_p + boff, cur_va_p, g_vb_p + boff, rep32, 1U, 1U, 1U, 8U, 8U, 8U);
                        } else {
                            vmul(all_prod_p + boff, cur_va_p, all_prod_p + boff, rep32, 1U, 1U, 1U, 8U, 8U, 8U);
                        }
                    }
                    pipe_barrier(PIPE_V);

                    const uint32_t m = ReduceU32Count(
                        reinterpret_cast<__ubuf__ uint32_t*>(acc_key_p + p_stored),
                        reinterpret_cast<__ubuf__ uint32_t*>(all_key_p),
                        reinterpret_cast<__ubuf__ uint32_t*>(all_vmask_p), batch_n);
                    if (m > 0U) {
                        const uint32_t m_al8 = AlignUp(m, 8U);
                        ReduceU32NoCnt(
                            reinterpret_cast<__ubuf__ uint32_t*>(acc_val_p + p_stored),
                            reinterpret_cast<__ubuf__ uint32_t*>(all_prod_p),
                            reinterpret_cast<__ubuf__ uint32_t*>(all_vmask_p), batch_n);
                        pipe_barrier(PIPE_V);
                        const uint32_t rem8 = m & 7U;
                        if (rem8 != 0U) {
                            const uint32_t blk8 = p_stored + (m & ~7U);
                            set_mask_norm();
                            set_vector_mask(0ULL, (0xFFULL << rem8) & 0xFFULL);
                            vector_dup(acc_key_p + blk8, 0.0f, 1U, 1U, 1U, 8U, 0U);
                            vector_dup(acc_val_p + blk8, 0.0f, 1U, 1U, 1U, 8U, 0U);
                            pipe_barrier(PIPE_V);
                        }
                        p_stored += m_al8;
                        p_real   += m;
                    }

                    c0 += bcols;
                    if (c0 < global_max_deg) {
                        SetMask64();
                        vcmpvs_ge(all_vmask_p, g_nf_p + (bcols - 1U) * cur_al, fz, rep32, 1U, 1U, 8U, 8U);
                        pipe_barrier(PIPE_V);
                        auto* last_vm_u32 = reinterpret_cast<__ubuf__ uint32_t*>(all_vmask_p);
                        const uint32_t next_a = ReduceU32Count(
                            reinterpret_cast<__ubuf__ uint32_t*>(all_key_p),
                            reinterpret_cast<__ubuf__ uint32_t*>(cur_rs_p), last_vm_u32, cur_a);
                        if (next_a == 0U) break;
                        const uint32_t next_al = AlignUp(next_a, 64U);
                        if (next_al < cur_al) {
                            const uint8_t na_rep = static_cast<uint8_t>(next_al >> 6U);
                            ReduceU32PairNoCnt(
                                reinterpret_cast<__ubuf__ uint32_t*>(all_key_p + cur_al),
                                reinterpret_cast<__ubuf__ uint32_t*>(cur_va_p),
                                reinterpret_cast<__ubuf__ uint32_t*>(all_prod_p),
                                cur_kc_p, last_vm_u32, cur_a);
                            if constexpr (IS_FP32) {
                                ReduceU32NoCnt(reinterpret_cast<__ubuf__ uint32_t*>(all_prod_p + cur_al),
                                    cur_kv_p, last_vm_u32, cur_a);
                            }
                            pipe_barrier(PIPE_V);
                            CopyI32(reinterpret_cast<__ubuf__ int32_t*>(cur_rs_p),
                                    reinterpret_cast<__ubuf__ int32_t*>(all_key_p), na_rep);
                            CopyI32(reinterpret_cast<__ubuf__ int32_t*>(cur_va_p),
                                    reinterpret_cast<__ubuf__ int32_t*>(all_key_p + cur_al), na_rep);
                            CopyI32(reinterpret_cast<__ubuf__ int32_t*>(cur_kc_p),
                                    reinterpret_cast<__ubuf__ int32_t*>(all_prod_p), na_rep);
                            if constexpr (IS_FP32) {
                                CopyI32(reinterpret_cast<__ubuf__ int32_t*>(cur_kv_p),
                                        reinterpret_cast<__ubuf__ int32_t*>(all_prod_p + cur_al), na_rep);
                            }
                            if (next_a < next_al) {
                                pipe_barrier(PIPE_V);
                                const uint32_t rem64 = next_a & 63U;
                                const uint32_t blk64 = next_a & ~63U;
                                set_mask_norm();
                                set_vector_mask(0ULL, ~((1ULL << rem64) - 1ULL));
                                vector_dup(reinterpret_cast<__ubuf__ int32_t*>(cur_kc_p + blk64),
                                    static_cast<int32_t>(sent_col_off), 1U, 1U, 1U, 8U, 0U);
                                if constexpr (IS_FP32) {
                                    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(cur_kv_p + blk64),
                                        0, 1U, 1U, 1U, 8U, 0U);
                                }
                            }
                            pipe_barrier(PIPE_V);
                            cur_a = next_a;
                        }
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // STAGE 3: Bare-CCE Sort & Dedup + Split-Phase Flag 10 Hiding 2.6MB Tail Fill!
    // -------------------------------------------------------------------------
    const uint32_t my_cnt = SortAndDedupBare(ub_b, p_stored, p_real);

    {
        auto* sc_p = UbPtr<uint32_t>(ub_b, send_off);
        sc_p[0] = my_cnt;
        PipeSync<PIPE_S, PIPE_MTE3>();
        DmaOutBytes(core_counts_gm + core * 8U, sc_p, 32U);
    }
    pipe_barrier(PIPE_MTE3);
    ffts_cross_core_sync(PIPE_MTE3, 0x0a01U);

    if (my_cnt > 0U) {
        DecodeKeysBare<DT_VAL>(ub_b, my_cnt, n_shift);
    }
    if (safe_hi < u_safe) {
        FillRangeParallel<DT_VAL>(out_row_gm, out_col_gm, out_val_gm,
            safe_hi, u_safe, core, cores, neg1_p, zero_p);
    }

    wait_flag_dev(10);
    PipeSync<PIPE_MTE3, PIPE_MTE2>();
    PipeSync<PIPE_S, PIPE_MTE2>();

    auto* counts_p = UbPtr<uint32_t>(ub_b, recv_off);
    DmaInBytes(counts_p, core_counts_gm, cores * 32U);
    pipe_barrier(PIPE_MTE2);
    ffts_cross_core_sync(PIPE_MTE2, 0x0b01U);
    PipeSync<PIPE_MTE2, PIPE_S>();

    uint64_t my_start = 0ULL;
    uint64_t total_e3 = 0ULL;
    for (uint32_t c = 0U; c < cores; ++c) {
        const uint32_t cnt_c = counts_p[c * 8U];
        if (c < core) my_start += cnt_c;
        total_e3 += cnt_c;
    }

    const bool safe_counts = (total_e3 <= u_safe);
    if (!safe_counts) {
        wait_flag_dev(11);
        PipeSync<PIPE_S, PIPE_MTE3>();
    }

    PipeSync<PIPE_V, PIPE_MTE3>();
    if (my_cnt > 0U) {
        if constexpr (IS_FP32) {
            StoreGm(reinterpret_cast<__gm__ float*>(out_val_gm + my_start),
                UbPtr<float>(ub_b, C3_SORT_CAP * 4U), my_cnt);
        } else {
            StoreGm(reinterpret_cast<__gm__ half*>(out_val_gm + my_start),
                UbPtr<half>(ub_b, 65536U), my_cnt);
        }
        StoreGm(out_row_gm + my_start, UbPtr<int64_t>(ub_b, 74240U), my_cnt);
        StoreGm(out_col_gm + my_start, UbPtr<int64_t>(ub_b, 107008U), my_cnt);
    }

    if (total_e3 < safe_hi) {
        FillRangeParallel<DT_VAL>(out_row_gm, out_col_gm, out_val_gm,
            total_e3, safe_hi, core, cores, neg1_p, zero_p);
    }

    if (safe_counts) {
        wait_flag_dev(11);
    }
    if (core + 1U == cores) {
        if (safe_counts) PipeSync<PIPE_S, PIPE_MTE3>();
        const uint64_t tail_lo = MaxU64(total_e3, u_safe);
        if (tail_lo < U64) {
            const uint32_t rem = static_cast<uint32_t>(U64 - tail_lo);
            StoreGm(out_row_gm + tail_lo, neg1_p, rem);
            StoreGm(out_col_gm + tail_lo, neg1_p, rem);
            StoreGm(out_val_gm + tail_lo, zero_p, rem);
        }
    }

    PipeSync<PIPE_MTE3, PIPE_S>();
}

}  // namespace spspmm_c3_u1
