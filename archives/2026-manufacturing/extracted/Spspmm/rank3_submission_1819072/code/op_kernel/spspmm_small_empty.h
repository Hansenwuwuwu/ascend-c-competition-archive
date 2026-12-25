// Ultra-lean zero-soft-float small-graph, 1x1x1, and high-bandwidth empty-intersection kernels
#pragma once

#include "kernel_operator.h"

namespace spspmm_small {

union FloatBitsSmall {
    float f;
    uint32_t u;
};

__aicore__ inline float BitsToFloatSmall(uint32_t u) {
    FloatBitsSmall fb;
    fb.u = u;
    return fb.f;
}

__aicore__ inline uint32_t AlignUp32Small(uint32_t x) {
    return (x + 31U) & ~31U;
}

__aicore__ inline uint32_t AlignUpSmall(uint32_t x, uint32_t a) {
    return ((x + a - 1U) / a) * a;
}

__aicore__ inline uint32_t MinU32Small(uint32_t a, uint32_t b) {
    return a < b ? a : b;
}

__aicore__ inline uint32_t MaxU32Small(uint32_t a, uint32_t b) {
    return a > b ? a : b;
}

__aicore__ inline uint32_t Popcnt64Small(uint64_t x) {
    return static_cast<uint32_t>(AscendC::GetBitCount<1>(x));
}

template <AscendC::HardEvent EVENT>
__aicore__ inline void SyncPipeSmall() {
    AscendC::SetFlag<EVENT>(EVENT_ID0);
    AscendC::WaitFlag<EVENT>(EVENT_ID0);
}

template <typename T>
__aicore__ inline void DmaGmToUbSmall(__ubuf__ T* dst, __gm__ const T* src, uint32_t bytes) {
    copy_gm_to_ubuf(dst, const_cast<__gm__ T*>(src), 0, 1, static_cast<uint16_t>(bytes >> 5U), 0, 0);
}

template <typename T>
__aicore__ inline void DmaUbToGmSmall(__gm__ T* dst, __ubuf__ const T* src, uint32_t bytes) {
    copy_ubuf_to_gm(dst, const_cast<__ubuf__ T*>(src), 0, 1, static_cast<uint16_t>(bytes >> 5U), 0, 0);
}

template <typename T>
__aicore__ inline void LoadGmRawSmall(__ubuf__ T* dst, __gm__ const T* src, uint32_t count) {
    if (count == 0U) return;
    const uint32_t bytes = count * static_cast<uint32_t>(sizeof(T));
    const uint64_t addr = reinterpret_cast<uint64_t>(src);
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
__aicore__ inline void StoreGmRawSmall(__gm__ T* dst, __ubuf__ const T* src, uint32_t count) {
    if (count == 0U) return;
    const uint32_t bytes = count * static_cast<uint32_t>(sizeof(T));
    const uint64_t addr = reinterpret_cast<uint64_t>(dst);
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

template <typename T>
__aicore__ inline void LoadGmSmall(const AscendC::LocalTensor<T>& dst, __gm__ const T* src_ptr, uint32_t count) {
    if (count == 0U) {
        return;
    }
    const uint64_t addr = reinterpret_cast<uint64_t>(src_ptr);
    const uint32_t bytes = count * static_cast<uint32_t>(sizeof(T));
    AscendC::GlobalTensor<T> gm;
    gm.SetGlobalBuffer(const_cast<__gm__ T*>(src_ptr), count);
    if ((addr & 31ULL) == 0ULL && (bytes & 31U) == 0U) {
        AscendC::DataCopy(dst, gm, count);
    } else {
        AscendC::DataCopyExtParams copy_params(1, bytes, 0, 0, 0);
        AscendC::DataCopyPadExtParams<T> pad_params(false, 0, 0, 0);
        AscendC::DataCopyPad(dst, gm, copy_params, pad_params);
    }
}

template <typename T>
__aicore__ inline void StoreGmSmall(__gm__ T* dst_ptr, const AscendC::LocalTensor<T>& src, uint32_t count) {
    if (count == 0U) {
        return;
    }
    const uint64_t addr = reinterpret_cast<uint64_t>(dst_ptr);
    const uint32_t bytes = count * static_cast<uint32_t>(sizeof(T));
    AscendC::GlobalTensor<T> gm;
    gm.SetGlobalBuffer(dst_ptr, count);
    if ((addr & 31ULL) == 0ULL && (bytes & 31U) == 0U) {
        AscendC::DataCopy(gm, src, count);
    } else {
        AscendC::DataCopyExtParams copy_params(1, bytes, 0, 0, 0);
        AscendC::DataCopyPad(gm, src, copy_params);
    }
}

__aicore__ inline void PackRKSmall(
    const AscendC::LocalTensor<int64_t>& raw_r,
    const AscendC::LocalTensor<int64_t>& raw_c,
    const AscendC::LocalTensor<uint32_t>& u32_r,
    const AscendC::LocalTensor<uint32_t>& u32_c,
    uint32_t cnt)
{
    const uint32_t cnt_al8 = AlignUpSmall(cnt, 8U);
    const uint32_t cnt_al64 = AlignUpSmall(cnt, 64U);
    auto r_i32 = u32_r.ReinterpretCast<int32_t>();
    auto c_i32 = u32_c.ReinterpretCast<int32_t>();
    AscendC::Cast(r_i32, raw_r, AscendC::RoundMode::CAST_NONE, cnt_al8);
    AscendC::Cast(c_i32, raw_c, AscendC::RoundMode::CAST_NONE, cnt_al8);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Maxs(c_i32, c_i32, static_cast<int32_t>(-1), static_cast<int32_t>(cnt_al64));
    AscendC::Maxs(r_i32, r_i32, static_cast<int32_t>(-1), static_cast<int32_t>(cnt_al64));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mins(c_i32, c_i32, static_cast<int32_t>(65535), static_cast<int32_t>(cnt_al64));
    AscendC::Mins(r_i32, r_i32, static_cast<int32_t>(32767), static_cast<int32_t>(cnt_al64));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ShiftLeft(u32_r, u32_r, 16U, static_cast<int32_t>(cnt_al64));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(r_i32, r_i32, c_i32, static_cast<int32_t>(cnt_al64));
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

template <typename T0>
__aicore__ inline void GatherMaskSingleSmall(
    const AscendC::LocalTensor<T0>& dst0,
    const AscendC::LocalTensor<T0>& src0,
    const AscendC::LocalTensor<uint32_t>& mask_u32,
    uint32_t count)
{
    if (count == 0U) {
        return;
    }
    AscendC::SetMaskCount();
    AscendC::SetVectorMask<uint32_t, AscendC::MaskMode::COUNTER>(0ULL, static_cast<uint64_t>(count));
    AscendC::GatherMask(dst0.template ReinterpretCast<uint32_t>(),
        src0.template ReinterpretCast<uint32_t>(), mask_u32,
        static_cast<uint8_t>(0), {1, 1, 8, 0});
    AscendC::SetMaskNorm();
    AscendC::ResetMask();
}

template <typename T0, typename T1>
__aicore__ inline void GatherMaskPairSmall(
    const AscendC::LocalTensor<T0>& dst0,
    const AscendC::LocalTensor<T0>& src0,
    const AscendC::LocalTensor<T1>& dst1,
    const AscendC::LocalTensor<T1>& src1,
    const AscendC::LocalTensor<uint32_t>& mask_u32,
    uint32_t count)
{
    if (count == 0U) {
        return;
    }
    AscendC::SetMaskCount();
    AscendC::SetVectorMask<uint32_t, AscendC::MaskMode::COUNTER>(0ULL, static_cast<uint64_t>(count));
    AscendC::GatherMask(dst0.template ReinterpretCast<uint32_t>(),
        src0.template ReinterpretCast<uint32_t>(), mask_u32,
        static_cast<uint8_t>(0), {1, 1, 8, 0});
    AscendC::GatherMask(dst1.template ReinterpretCast<uint32_t>(),
        src1.template ReinterpretCast<uint32_t>(), mask_u32,
        static_cast<uint8_t>(0), {1, 1, 8, 0});
    AscendC::SetMaskNorm();
    AscendC::ResetMask();
}

template <typename T0, typename T1, typename T2>
__aicore__ inline void GatherMaskTripleSmall(
    const AscendC::LocalTensor<T0>& dst0,
    const AscendC::LocalTensor<T0>& src0,
    const AscendC::LocalTensor<T1>& dst1,
    const AscendC::LocalTensor<T1>& src1,
    const AscendC::LocalTensor<T2>& dst2,
    const AscendC::LocalTensor<T2>& src2,
    const AscendC::LocalTensor<uint32_t>& mask_u32,
    uint32_t count)
{
    if (count == 0U) {
        return;
    }
    AscendC::SetMaskCount();
    AscendC::SetVectorMask<uint32_t, AscendC::MaskMode::COUNTER>(0ULL, static_cast<uint64_t>(count));
    AscendC::GatherMask(dst0.template ReinterpretCast<uint32_t>(),
        src0.template ReinterpretCast<uint32_t>(), mask_u32,
        static_cast<uint8_t>(0), {1, 1, 8, 0});
    AscendC::GatherMask(dst1.template ReinterpretCast<uint32_t>(),
        src1.template ReinterpretCast<uint32_t>(), mask_u32,
        static_cast<uint8_t>(0), {1, 1, 8, 0});
    AscendC::GatherMask(dst2.template ReinterpretCast<uint32_t>(),
        src2.template ReinterpretCast<uint32_t>(), mask_u32,
        static_cast<uint8_t>(0), {1, 1, 8, 0});
    AscendC::SetMaskNorm();
    AscendC::ResetMask();
}

template <typename T0>
__aicore__ inline void GatherMaskSingleU16Small(
    const AscendC::LocalTensor<T0>& dst0,
    const AscendC::LocalTensor<T0>& src0,
    const AscendC::LocalTensor<uint16_t>& mask_u16,
    uint32_t count)
{
    if (count == 0U) {
        return;
    }
    AscendC::SetMaskCount();
    AscendC::SetVectorMask<uint16_t, AscendC::MaskMode::COUNTER>(0ULL, static_cast<uint64_t>(count));
    AscendC::GatherMask(dst0.template ReinterpretCast<uint16_t>(),
        src0.template ReinterpretCast<uint16_t>(), mask_u16,
        static_cast<uint8_t>(0), {1, 1, 8, 0});
    AscendC::SetMaskNorm();
    AscendC::ResetMask();
}

template <typename T0, typename T1>
__aicore__ inline void GatherMaskPairU16Small(
    const AscendC::LocalTensor<T0>& dst0,
    const AscendC::LocalTensor<T0>& src0,
    const AscendC::LocalTensor<T1>& dst1,
    const AscendC::LocalTensor<T1>& src1,
    const AscendC::LocalTensor<uint16_t>& mask_u16,
    uint32_t count)
{
    if (count == 0U) {
        return;
    }
    AscendC::SetMaskCount();
    AscendC::SetVectorMask<uint16_t, AscendC::MaskMode::COUNTER>(0ULL, static_cast<uint64_t>(count));
    AscendC::GatherMask(dst0.template ReinterpretCast<uint16_t>(),
        src0.template ReinterpretCast<uint16_t>(), mask_u16,
        static_cast<uint8_t>(0), {1, 1, 8, 0});
    AscendC::GatherMask(dst1.template ReinterpretCast<uint16_t>(),
        src1.template ReinterpretCast<uint16_t>(), mask_u16,
        static_cast<uint8_t>(0), {1, 1, 8, 0});
    AscendC::SetMaskNorm();
    AscendC::ResetMask();
}

#pragma clang diagnostic pop

__aicore__ __attribute__((always_inline)) inline void BScatterPackedOne(
    uint32_t rk,
    uint32_t vb_u32,
    uint32_t K,
    uint32_t N,
    uint64_t* __restrict__ b_mask_s,
    __ubuf__ uint32_t* __restrict__ b_val_u32_p,
    uint16_t* __restrict__ dup_idx,
    uint32_t* __restrict__ dup_val,
    uint32_t& num_dups)
{
    const uint32_t k = rk >> 16U;
    const uint32_t n = rk & 0xFFFFU;
    if (k < K && n < N) {
        const uint64_t bit = 1ULL << n;
        const uint32_t idx = (k << 6U) | n;
        if ((b_mask_s[k] & bit) == 0ULL) {
            b_mask_s[k] |= bit;
            b_val_u32_p[idx] = vb_u32;
        } else {
            dup_idx[num_dups] = static_cast<uint16_t>(idx);
            dup_val[num_dups] = vb_u32;
            ++num_dups;
        }
    }
}

__aicore__ inline void FlushBDupsVec(
    __ubuf__ uint32_t* __restrict__ b_val_u32_p,
    const AscendC::LocalTensor<float>& dup_a_t,
    const AscendC::LocalTensor<float>& dup_b_t,
    const uint16_t* __restrict__ dup_idx,
    const uint32_t* __restrict__ dup_val,
    uint32_t num_dups)
{
    if (num_dups == 0U) {
        return;
    }
    auto* __restrict__ da_u32 = reinterpret_cast<__ubuf__ uint32_t*>(dup_a_t.GetPhyAddr());
    auto* __restrict__ db_u32 = reinterpret_cast<__ubuf__ uint32_t*>(dup_b_t.GetPhyAddr());
    uint32_t done = 0U;
    while (done < num_dups) {
        uint32_t batch = 0U;
        while (done + batch < num_dups && batch < 64U) {
            const uint16_t idx = dup_idx[done + batch];
            bool clash = false;
            for (uint32_t j = 0U; j < batch; ++j) {
                if (dup_idx[done + j] == idx) {
                    clash = true;
                    break;
                }
            }
            if (clash) {
                break;
            }
            da_u32[batch] = b_val_u32_p[idx];
            db_u32[batch] = dup_val[done + batch];
            ++batch;
        }
        SyncPipeSmall<AscendC::HardEvent::S_V>();
        AscendC::Add(dup_a_t, dup_a_t, dup_b_t, static_cast<int32_t>(AlignUpSmall(batch, 8U)));
        SyncPipeSmall<AscendC::HardEvent::V_S>();
        for (uint32_t j = 0U; j < batch; ++j) {
            b_val_u32_p[dup_idx[done + j]] = da_u32[j];
        }
        done += batch;
    }
}

__aicore__ __attribute__((always_inline)) inline void AAccumDualOne(
    __ubuf__ float* __restrict__ c_val0_p,
    __ubuf__ float* __restrict__ c_val1_p,
    __ubuf__ float* __restrict__ b_val_p,
    uint32_t rk,
    uint32_t va_u32,
    uint32_t r0,
    uint32_t my_rows,
    uint32_t K,
    const uint64_t* __restrict__ b_mask_s,
    uint64_t* __restrict__ c_mask_s,
    uint64_t& dirty0,
    uint64_t& dirty1)
{
    const uint32_t r = rk >> 16U;
    const uint32_t k = rk & 0xFFFFU;
    const uint32_t lr = r - r0;
    if (lr < my_rows && k < K) {
        const uint64_t bm = b_mask_s[k];
        if (bm != 0ULL) {
            c_mask_s[lr] |= bm;
            const uint64_t bit = 1ULL << lr;
            float va = BitsToFloatSmall(va_u32);
            if ((dirty0 & bit) == 0ULL) {
                dirty0 |= bit;
                vaxpy(c_val0_p + (lr << 6U), b_val_p + (k << 6U), va, 1U, 1U, 1U, 8U, 8U);
            } else if ((dirty1 & bit) == 0ULL) {
                dirty1 |= bit;
                vaxpy(c_val1_p + (lr << 6U), b_val_p + (k << 6U), va, 1U, 1U, 1U, 8U, 8U);
            } else {
                AscendC::PipeBarrier<PIPE_V>();
                dirty0 = bit;
                dirty1 = 0ULL;
                vaxpy(c_val0_p + (lr << 6U), b_val_p + (k << 6U), va, 1U, 1U, 1U, 8U, 8U);
            }
        }
    }
}

// =========================================================================
// 1. Ultra-tiny 1x1x1 (E1=1, E2=1) zero-PIPE_V direct fast path (~1.45 us)
// =========================================================================
template <typename DT_VALUEA>
__aicore__ inline void ProcessTiny1x1(
    const AscendC::LocalTensor<uint8_t>& ub,
    __gm__ const int64_t* rowA_gm,
    __gm__ const DT_VALUEA* valA_gm,
    __gm__ const int64_t* rowB_gm,
    __gm__ const DT_VALUEA* valB_gm,
    __gm__ int64_t* out_row_gm,
    __gm__ DT_VALUEA* out_val_gm)
{
    auto* raw_a_p   = reinterpret_cast<__ubuf__ int64_t*>(ub[0].GetPhyAddr());
    auto* raw_b_p   = reinterpret_cast<__ubuf__ int64_t*>(ub[32].GetPhyAddr());
    auto* va_p      = reinterpret_cast<__ubuf__ DT_VALUEA*>(ub[64].GetPhyAddr());
    auto* vb_p      = reinterpret_cast<__ubuf__ DT_VALUEA*>(ub[96].GetPhyAddr());
    auto* out_idx_p = reinterpret_cast<__ubuf__ int64_t*>(ub[128].GetPhyAddr());
    auto* out_val_p = reinterpret_cast<__ubuf__ DT_VALUEA*>(ub[160].GetPhyAddr());

    LoadGmRawSmall(raw_a_p, rowA_gm, 2U);
    LoadGmRawSmall(raw_b_p, rowB_gm, 2U);
    LoadGmRawSmall(va_p, valA_gm, 1U);
    LoadGmRawSmall(vb_p, valB_gm, 1U);
    SyncPipeSmall<AscendC::HardEvent::MTE2_S>();

    const int64_t rA = raw_a_p[0];
    const int64_t cA = raw_a_p[1];
    const int64_t rB = raw_b_p[0];
    const int64_t cB = raw_b_p[1];
    if (rA == 0 && cA == 0 && rB == 0 && cB == 0) {
        out_idx_p[0] = 0;
        out_idx_p[1] = 0;
        out_val_p[0] = static_cast<DT_VALUEA>(static_cast<float>(va_p[0]) * static_cast<float>(vb_p[0]));
    } else {
        out_idx_p[0] = -1;
        out_idx_p[1] = -1;
        out_val_p[0] = static_cast<DT_VALUEA>(0.0f);
    }
    SyncPipeSmall<AscendC::HardEvent::S_MTE3>();
    StoreGmRawSmall(out_row_gm, out_idx_p, 2U);
    StoreGmRawSmall(out_val_gm, out_val_p, 1U);
    SyncPipeSmall<AscendC::HardEvent::MTE3_S>();
}

__aicore__ __attribute__((always_inline)) inline void ZeroBarProcAOne(
    uint32_t p,
    uint32_t e,
    uint32_t K,
    uint32_t my_r0,
    const uint64_t* __restrict__ b_mask,
    uint64_t* __restrict__ c_mask,
    uint64_t& active_k,
    uint32_t* __restrict__ my_a,
    uint32_t& my_a_cnt,
    bool& my_a_ovf)
{
    const uint32_t r0 = (p >> 8U) - 1U;
    const uint32_t k0 = (p & 0xFFU) - 1U;
    if (r0 < 64U && k0 < K) {
        const uint64_t bm = b_mask[k0];
        if (bm != 0ULL) {
            c_mask[r0] |= bm;
            const uint32_t lr = r0 - my_r0;
            if (__builtin_expect(lr < 4U, 0)) {
                active_k |= (1ULL << k0);
                if (__builtin_expect(my_a_cnt < 128U, 1)) {
                    my_a[my_a_cnt++] = (e << 16U) | (lr << 6U) | k0;
                } else {
                    my_a_ovf = true;
                }
            }
        }
    }
}

__aicore__ __attribute__((always_inline)) inline void ZeroBarScatterBOne(
    uint32_t p,
    uint32_t e,
    uint32_t K,
    uint64_t active_k,
    const uint8_t* __restrict__ k_slot,
    uint64_t* __restrict__ b_mask,
    const __ubuf__ uint32_t* __restrict__ bv_u32_p,
    __ubuf__ uint32_t* __restrict__ b_comp_u32_p,
    uint16_t* __restrict__ dup_idx,
    uint32_t* __restrict__ dup_val,
    uint32_t& num_dups)
{
    const uint32_t k0 = (p >> 8U) - 1U;
    if (k0 < K && ((active_k >> k0) & 1ULL) != 0ULL) {
        const uint32_t n0 = (p & 0xFFU) - 1U;
        if (n0 < 64U) {
            const uint32_t idx = (static_cast<uint32_t>(k_slot[k0]) << 6U) | n0;
            const uint32_t vb = bv_u32_p[e];
            const uint64_t bit = 1ULL << n0;
            if ((b_mask[k0] & bit) == 0ULL) {
                b_mask[k0] |= bit;
                b_comp_u32_p[idx] = vb;
            } else {
                dup_idx[num_dups] = static_cast<uint16_t>(idx);
                dup_val[num_dups] = vb;
                ++num_dups;
            }
        }
    }
}

__aicore__ __attribute__((always_inline)) inline void ZeroBarAccumOne(
    uint32_t lr,
    uint32_t k0,
    uint32_t e,
    const uint8_t* __restrict__ k_slot,
    const __ubuf__ uint32_t* __restrict__ av_u32_p,
    __ubuf__ float* __restrict__ c0_p,
    __ubuf__ float* __restrict__ c1_p,
    __ubuf__ float* __restrict__ bc_p,
    uint32_t& dirty0,
    uint32_t& dirty1)
{
    const uint32_t bit = 1U << lr;
    float va = BitsToFloatSmall(av_u32_p[e]);
    const uint32_t slot = static_cast<uint32_t>(k_slot[k0]);
    if ((dirty0 & bit) == 0U) {
        dirty0 |= bit;
        vaxpy(c0_p + (lr << 6U), bc_p + (slot << 6U), va, 1U, 1U, 1U, 8U, 8U);
    } else if ((dirty1 & bit) == 0U) {
        dirty1 |= bit;
        vaxpy(c1_p + (lr << 6U), bc_p + (slot << 6U), va, 1U, 1U, 1U, 8U, 8U);
    } else {
        AscendC::PipeBarrier<PIPE_V>();
        dirty0 = bit;
        dirty1 = 0U;
        vaxpy(c0_p + (lr << 6U), bc_p + (slot << 6U), va, 1U, 1U, 1U, 8U, 8U);
    }
}

// =========================================================================
// 1B. 16-Core PURE AIV_ONLY Zero-Barrier Replicated-Bitmap Kernel (C1/C7)
//     - ZERO AIC, ZERO SyncAll, ZERO SetScheduleMode(1), ZERO CrossCoreSetFlag!
//     - 16 AIVs (40 AIVs all warm in 3 warmups -> 0 cold spike, blocks>=8 full DVFS!)
//     - Each core owns ONLY 4 rows (r0..r0+3, 256 slots, ~12 A edges, ~37 B edges)!
//     - Loop 1/2: software-pipelined 2-quad 16b UB reads -> L1-stack b_mask[64] +
//       c_mask[64] + active_k + b_kn_s[] (ZERO valB/valA reads, ZERO UB writes!)
//     - Exact zero-barrier global prefix sum (64 Popcnt64 in L1 stack!)
//     - Compact B scatter ONLY for active_k (<=12 rows, ~37 edges) + ~12 vaxpy
//       + 256-elem GatherMask + 100% 32B-aligned 16-core parallel tail fill!
// =========================================================================
template <typename DT_VALUEA>
__aicore__ inline void ProcessSmall64ZeroBarAiv(
    const AscendC::LocalTensor<uint8_t>& ub,
    uint32_t core,
    uint32_t M, uint32_t K, uint32_t N,
    uint32_t E1, uint32_t E2, uint32_t U,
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
    (void)M;
    (void)N;
    (void)U;
    (void)colA_gm;
    (void)colB_gm;
    if (core >= 16U) {
        return;
    }
    constexpr bool IS_FP32 = (sizeof(DT_VALUEA) == sizeof(float));
    const uint32_t my_r0 = core << 2U;
    const uint32_t my_r1 = my_r0 + 4U;

    const uint32_t e1_al64 = AlignUpSmall(MaxU32Small(E1, 1U), 64U);
    const uint32_t e2_al64 = AlignUpSmall(MaxU32Small(E2, 1U), 64U);
    const uint32_t e1_al16 = AlignUpSmall(MaxU32Small(E1, 1U), 16U);
    const uint32_t e2_al16 = AlignUpSmall(MaxU32Small(E2, 1U), 16U);
    const uint32_t e1_al8  = AlignUpSmall(MaxU32Small(E1, 1U), 8U);
    const uint32_t e2_al8  = AlignUpSmall(MaxU32Small(E2, 1U), 8U);

    // Compact UB layout (~48 KB total << 184 KB!)
    uint32_t off = 0U;
    const uint32_t c_val0_off    = off; off += 1024U;   // 4 * 64 * 4B
    const uint32_t c_val1_off    = off; off += 1024U;   // 4 * 64 * 4B
    const uint32_t row_grid_off  = off; off += 1024U;   // 256 * 4B
    const uint32_t col_grid_off  = off; off += 1024U;   // 256 * 4B
    const uint32_t neg1_off      = off; off += 2048U;   // 256 * 8B
    const uint32_t zero_off      = off; off += 1024U;   // 256 * 4B
    const uint32_t out_r_off     = off; off += 2048U;   // 256 * 8B
    const uint32_t out_c_off     = off; off += 2048U;   // 256 * 8B
    const uint32_t out_v_off     = off; off += 1024U;   // 256 * 4B
    const uint32_t comp_v_off    = off; off += 1024U;   // 256 * 4B
    const uint32_t comp_r_off    = off; off += 1024U;   // 256 * 4B
    const uint32_t comp_c_off    = off; off += 1024U;   // 256 * 4B
    const uint32_t c_mask_off    = off; off += 64U;     // 4 * 8B (32B aligned)
    const uint32_t dup_a_off     = off; off += 256U;
    const uint32_t dup_b_off     = off; off += 256U;
    const uint32_t b_compact_off = off; off += 16384U;  // up to 64 * 64 * 4B
    const uint32_t a_val_f_off   = off; off += AlignUp32Small(e1_al64 * 4U);
    const uint32_t b_val_f_off   = off; off += AlignUp32Small(e2_al64 * 4U);
    const uint32_t raw_va_h_off  = off; off += AlignUp32Small(e1_al64 * 2U);
    const uint32_t raw_vb_h_off  = off; off += AlignUp32Small(e2_al64 * 2U);
    const uint32_t b_kn16_off    = off; off += AlignUp32Small(e2_al64 * 2U);
    const uint32_t a_rk16_off    = off; off += AlignUp32Small(e1_al64 * 2U);
    const uint32_t raw_rb_off    = off; off += AlignUp32Small(e2_al64 * 16U);
    const uint32_t raw_ra_off    = off; off += AlignUp32Small(e1_al64 * 16U);
    const uint32_t u32_rb_off    = off; off += AlignUp32Small(e2_al64 * 4U);
    const uint32_t u32_cb_off    = off; off += AlignUp32Small(e2_al64 * 4U);
    const uint32_t u32_ra_off    = off; off += AlignUp32Small(e1_al64 * 4U);
    const uint32_t u32_ca_off    = off;

    auto c_val0_t    = ub[c_val0_off].ReinterpretCast<float>();
    auto c_val1_t    = ub[c_val1_off].ReinterpretCast<float>();
    auto row_grid_t  = ub[row_grid_off].ReinterpretCast<int32_t>();
    auto col_grid_t  = ub[col_grid_off].ReinterpretCast<int32_t>();
    auto neg1_t      = ub[neg1_off].ReinterpretCast<int32_t>();
    auto zero_t      = ub[zero_off].ReinterpretCast<int32_t>();
    auto b_compact_t = ub[b_compact_off].ReinterpretCast<float>();
    auto a_val_f_t   = ub[a_val_f_off].ReinterpretCast<float>();
    auto b_val_f_t   = ub[b_val_f_off].ReinterpretCast<float>();
    auto b_kn16_t    = ub[b_kn16_off].ReinterpretCast<int16_t>();
    auto a_rk16_t    = ub[a_rk16_off].ReinterpretCast<int16_t>();
    auto raw_rb_t    = ub[raw_rb_off].ReinterpretCast<int64_t>();
    auto raw_cb_t    = ub[raw_rb_off + E2 * 8U].ReinterpretCast<int64_t>();
    auto raw_ra_t    = ub[raw_ra_off].ReinterpretCast<int64_t>();
    auto raw_ca_t    = ub[raw_ra_off + E1 * 8U].ReinterpretCast<int64_t>();
    auto u32_rb_t    = ub[u32_rb_off].ReinterpretCast<uint32_t>();
    auto u32_cb_t    = ub[u32_cb_off].ReinterpretCast<uint32_t>();
    auto u32_ra_t    = ub[u32_ra_off].ReinterpretCast<uint32_t>();
    auto u32_ca_t    = ub[u32_ca_off].ReinterpretCast<uint32_t>();

    // 1. 4 pure 32B-aligned GM->UB loads (ZERO DataCopyPad, ZERO align_b16!)
    DmaGmToUbSmall(reinterpret_cast<__ubuf__ int64_t*>(raw_rb_t.GetPhyAddr()), rowB_gm, E2 * 16U);
    DmaGmToUbSmall(reinterpret_cast<__ubuf__ int64_t*>(raw_ra_t.GetPhyAddr()), rowA_gm, E1 * 16U);
    DmaGmToUbSmall(reinterpret_cast<__ubuf__ int32_t*>(ub[IS_FP32 ? b_val_f_off : raw_vb_h_off].GetPhyAddr()),
        reinterpret_cast<__gm__ const int32_t*>(valB_gm),
        AlignUp32Small(E2 * static_cast<uint32_t>(sizeof(DT_VALUEA))));
    DmaGmToUbSmall(reinterpret_cast<__ubuf__ int32_t*>(ub[IS_FP32 ? a_val_f_off : raw_va_h_off].GetPhyAddr()),
        reinterpret_cast<__gm__ const int32_t*>(valA_gm),
        AlignUp32Small(E1 * static_cast<uint32_t>(sizeof(DT_VALUEA))));
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    // Overlapped behind MTE2 (0 us critical path!): init c_val, b_compact[0..16), grids, tail bufs, stack masks!
    AscendC::Duplicate(c_val0_t, 0.0f, 256);
    AscendC::Duplicate(c_val1_t, 0.0f, 256);
    AscendC::Duplicate(b_compact_t, 0.0f, 1024);  // pre-zero 16 compact rows (4 KB)
    AscendC::Duplicate(neg1_t, static_cast<int32_t>(-1), 512);
    AscendC::Duplicate(zero_t, 0, 256);
    AscendC::Duplicate(row_grid_t[0],   static_cast<int32_t>(my_r0),      64);
    AscendC::Duplicate(row_grid_t[64],  static_cast<int32_t>(my_r0 + 1U), 64);
    AscendC::Duplicate(row_grid_t[128], static_cast<int32_t>(my_r0 + 2U), 64);
    AscendC::Duplicate(row_grid_t[192], static_cast<int32_t>(my_r0 + 3U), 64);
    {
        auto* seed64 = reinterpret_cast<__ubuf__ uint64_t*>(col_grid_t.GetPhyAddr());
        for (uint32_t i = 0U; i < 4U; ++i) {
            seed64[i] = (static_cast<uint64_t>(2U * i + 1U) << 32U) | (2U * i);
        }
    }
    uint64_t b_mask[64];
    uint64_t c_mask[64];
    for (uint32_t i = 0U; i < 64U; ++i) {
        b_mask[i] = 0ULL;
        c_mask[i] = 0ULL;
    }
    SyncPipeSmall<AscendC::HardEvent::S_V>();
    AscendC::Adds(col_grid_t[8], col_grid_t[0], 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(col_grid_t[16], col_grid_t[0], 16, 16);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(col_grid_t[32], col_grid_t[0], 32, 32);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(col_grid_t[64],  col_grid_t[0], 0, 64);
    AscendC::Adds(col_grid_t[128], col_grid_t[0], 0, 64);
    AscendC::Adds(col_grid_t[192], col_grid_t[0], 0, 64);

    // 2. Pack b_kn16 & a_rk16 + FP16->FP32 Cast on PIPE_V (~0.18 us!)
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    auto rb_i32 = u32_rb_t.ReinterpretCast<int32_t>();
    auto cb_i32 = u32_cb_t.ReinterpretCast<int32_t>();
    auto ra_i32 = u32_ra_t.ReinterpretCast<int32_t>();
    auto ca_i32 = u32_ca_t.ReinterpretCast<int32_t>();
    AscendC::Cast(rb_i32, raw_rb_t, AscendC::RoundMode::CAST_NONE, e2_al8);
    AscendC::Cast(cb_i32, raw_cb_t, AscendC::RoundMode::CAST_NONE, e2_al8);
    AscendC::Cast(ra_i32, raw_ra_t, AscendC::RoundMode::CAST_NONE, e1_al8);
    AscendC::Cast(ca_i32, raw_ca_t, AscendC::RoundMode::CAST_NONE, e1_al8);
    if constexpr (!IS_FP32) {
        AscendC::Cast(b_val_f_t, ub[raw_vb_h_off].ReinterpretCast<half>(), AscendC::RoundMode::CAST_NONE, e2_al16);
        AscendC::Cast(a_val_f_t, ub[raw_va_h_off].ReinterpretCast<half>(), AscendC::RoundMode::CAST_NONE, e1_al16);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Maxs(rb_i32, rb_i32, static_cast<int32_t>(-1), static_cast<int32_t>(e2_al64));
    AscendC::Maxs(cb_i32, cb_i32, static_cast<int32_t>(-1), static_cast<int32_t>(e2_al64));
    AscendC::Maxs(ra_i32, ra_i32, static_cast<int32_t>(-1), static_cast<int32_t>(e1_al64));
    AscendC::Maxs(ca_i32, ca_i32, static_cast<int32_t>(-1), static_cast<int32_t>(e1_al64));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mins(rb_i32, rb_i32, 64, static_cast<int32_t>(e2_al64));
    AscendC::Mins(cb_i32, cb_i32, 64, static_cast<int32_t>(e2_al64));
    AscendC::Mins(ra_i32, ra_i32, 64, static_cast<int32_t>(e1_al64));
    AscendC::Mins(ca_i32, ca_i32, 64, static_cast<int32_t>(e1_al64));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(rb_i32, rb_i32, 1, static_cast<int32_t>(e2_al64));
    AscendC::Adds(cb_i32, cb_i32, 1, static_cast<int32_t>(e2_al64));
    AscendC::Adds(ra_i32, ra_i32, 1, static_cast<int32_t>(e1_al64));
    AscendC::Adds(ca_i32, ca_i32, 1, static_cast<int32_t>(e1_al64));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ShiftLeft(u32_rb_t, u32_rb_t, 8U, static_cast<int32_t>(e2_al64));
    AscendC::ShiftLeft(u32_ra_t, u32_ra_t, 8U, static_cast<int32_t>(e1_al64));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(rb_i32, rb_i32, cb_i32, static_cast<int32_t>(e2_al64));
    AscendC::Add(ra_i32, ra_i32, ca_i32, static_cast<int32_t>(e1_al64));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(b_kn16_t, rb_i32, AscendC::RoundMode::CAST_NONE, e2_al64);
    AscendC::Cast(a_rk16_t, ra_i32, AscendC::RoundMode::CAST_NONE, e1_al64);
    SyncPipeSmall<AscendC::HardEvent::V_S>();

    // 3. ZERO-BARRIER Replicated Bitmap: Loop 1 (b_mask + L1 cache b_kn_s), Loop 2 (c_mask + active_k + my_a)!
    //    ZERO valB/valA UB reads, ZERO UB writes, 2-quad software-pipelined UB reads!
    uint64_t b_kn_s[128];  // <= 1 KB L1 stack (512 edges)
    const auto* __restrict__ b_kn64_p = reinterpret_cast<const __ubuf__ uint64_t*>(b_kn16_t.GetPhyAddr());
    const uint32_t b_quads = E2 >> 2U;
    {
        uint32_t q = 0U;
        for (; q + 1U < b_quads; q += 2U) {
            const uint64_t w0 = b_kn64_p[q];
            const uint64_t w1 = b_kn64_p[q + 1U];
            b_kn_s[q] = w0;
            b_kn_s[q + 1U] = w1;
            uint32_t p, k0, n0;
            p = static_cast<uint32_t>(w0 & 0xFFFFULL); k0 = (p >> 8U) - 1U; n0 = (p & 0xFFU) - 1U;
            if (k0 < K && n0 < 64U) b_mask[k0] |= (1ULL << n0);
            p = static_cast<uint32_t>((w0 >> 16U) & 0xFFFFULL); k0 = (p >> 8U) - 1U; n0 = (p & 0xFFU) - 1U;
            if (k0 < K && n0 < 64U) b_mask[k0] |= (1ULL << n0);
            p = static_cast<uint32_t>((w0 >> 32U) & 0xFFFFULL); k0 = (p >> 8U) - 1U; n0 = (p & 0xFFU) - 1U;
            if (k0 < K && n0 < 64U) b_mask[k0] |= (1ULL << n0);
            p = static_cast<uint32_t>(w0 >> 48U); k0 = (p >> 8U) - 1U; n0 = (p & 0xFFU) - 1U;
            if (k0 < K && n0 < 64U) b_mask[k0] |= (1ULL << n0);
            p = static_cast<uint32_t>(w1 & 0xFFFFULL); k0 = (p >> 8U) - 1U; n0 = (p & 0xFFU) - 1U;
            if (k0 < K && n0 < 64U) b_mask[k0] |= (1ULL << n0);
            p = static_cast<uint32_t>((w1 >> 16U) & 0xFFFFULL); k0 = (p >> 8U) - 1U; n0 = (p & 0xFFU) - 1U;
            if (k0 < K && n0 < 64U) b_mask[k0] |= (1ULL << n0);
            p = static_cast<uint32_t>((w1 >> 32U) & 0xFFFFULL); k0 = (p >> 8U) - 1U; n0 = (p & 0xFFU) - 1U;
            if (k0 < K && n0 < 64U) b_mask[k0] |= (1ULL << n0);
            p = static_cast<uint32_t>(w1 >> 48U); k0 = (p >> 8U) - 1U; n0 = (p & 0xFFU) - 1U;
            if (k0 < K && n0 < 64U) b_mask[k0] |= (1ULL << n0);
        }
        if (q < b_quads) {
            const uint64_t w0 = b_kn64_p[q];
            b_kn_s[q] = w0;
            uint32_t p, k0, n0;
            p = static_cast<uint32_t>(w0 & 0xFFFFULL); k0 = (p >> 8U) - 1U; n0 = (p & 0xFFU) - 1U;
            if (k0 < K && n0 < 64U) b_mask[k0] |= (1ULL << n0);
            p = static_cast<uint32_t>((w0 >> 16U) & 0xFFFFULL); k0 = (p >> 8U) - 1U; n0 = (p & 0xFFU) - 1U;
            if (k0 < K && n0 < 64U) b_mask[k0] |= (1ULL << n0);
            p = static_cast<uint32_t>((w0 >> 32U) & 0xFFFFULL); k0 = (p >> 8U) - 1U; n0 = (p & 0xFFU) - 1U;
            if (k0 < K && n0 < 64U) b_mask[k0] |= (1ULL << n0);
            p = static_cast<uint32_t>(w0 >> 48U); k0 = (p >> 8U) - 1U; n0 = (p & 0xFFU) - 1U;
            if (k0 < K && n0 < 64U) b_mask[k0] |= (1ULL << n0);
        }
    }

    uint64_t active_k = 0ULL;
    uint32_t my_a[128];  // (e << 16) | (lr << 6) | k  (512 B L1 stack)
    uint32_t my_a_cnt = 0U;
    bool my_a_ovf = false;
    const auto* __restrict__ a_rk64_p = reinterpret_cast<const __ubuf__ uint64_t*>(a_rk16_t.GetPhyAddr());
    const uint32_t a_quads = E1 >> 2U;
    {
        uint32_t q = 0U;
        for (; q + 1U < a_quads; q += 2U) {
            const uint64_t w0 = a_rk64_p[q];
            const uint64_t w1 = a_rk64_p[q + 1U];
            const uint32_t e0 = q << 2U;
            ZeroBarProcAOne(static_cast<uint32_t>(w0 & 0xFFFFULL), e0, K, my_r0, b_mask, c_mask, active_k, my_a, my_a_cnt, my_a_ovf);
            ZeroBarProcAOne(static_cast<uint32_t>((w0 >> 16U) & 0xFFFFULL), e0 + 1U, K, my_r0, b_mask, c_mask, active_k, my_a, my_a_cnt, my_a_ovf);
            ZeroBarProcAOne(static_cast<uint32_t>((w0 >> 32U) & 0xFFFFULL), e0 + 2U, K, my_r0, b_mask, c_mask, active_k, my_a, my_a_cnt, my_a_ovf);
            ZeroBarProcAOne(static_cast<uint32_t>(w0 >> 48U), e0 + 3U, K, my_r0, b_mask, c_mask, active_k, my_a, my_a_cnt, my_a_ovf);
            ZeroBarProcAOne(static_cast<uint32_t>(w1 & 0xFFFFULL), e0 + 4U, K, my_r0, b_mask, c_mask, active_k, my_a, my_a_cnt, my_a_ovf);
            ZeroBarProcAOne(static_cast<uint32_t>((w1 >> 16U) & 0xFFFFULL), e0 + 5U, K, my_r0, b_mask, c_mask, active_k, my_a, my_a_cnt, my_a_ovf);
            ZeroBarProcAOne(static_cast<uint32_t>((w1 >> 32U) & 0xFFFFULL), e0 + 6U, K, my_r0, b_mask, c_mask, active_k, my_a, my_a_cnt, my_a_ovf);
            ZeroBarProcAOne(static_cast<uint32_t>(w1 >> 48U), e0 + 7U, K, my_r0, b_mask, c_mask, active_k, my_a, my_a_cnt, my_a_ovf);
        }
        if (q < a_quads) {
            const uint64_t w0 = a_rk64_p[q];
            const uint32_t e0 = q << 2U;
            ZeroBarProcAOne(static_cast<uint32_t>(w0 & 0xFFFFULL), e0, K, my_r0, b_mask, c_mask, active_k, my_a, my_a_cnt, my_a_ovf);
            ZeroBarProcAOne(static_cast<uint32_t>((w0 >> 16U) & 0xFFFFULL), e0 + 1U, K, my_r0, b_mask, c_mask, active_k, my_a, my_a_cnt, my_a_ovf);
            ZeroBarProcAOne(static_cast<uint32_t>((w0 >> 32U) & 0xFFFFULL), e0 + 2U, K, my_r0, b_mask, c_mask, active_k, my_a, my_a_cnt, my_a_ovf);
            ZeroBarProcAOne(static_cast<uint32_t>(w0 >> 48U), e0 + 3U, K, my_r0, b_mask, c_mask, active_k, my_a, my_a_cnt, my_a_ovf);
        }
    }

    // Exact global prefix sum (64 Popcnt64 in L1 stack -> ~0.15 us, ZERO barrier!)
    uint32_t my_off = 0U, my_cnt = 0U, total_e3 = 0U;
    for (uint32_t r = 0U; r < my_r0; ++r) {
        my_off += Popcnt64Small(c_mask[r]);
    }
    for (uint32_t r = my_r0; r < my_r1; ++r) {
        my_cnt += Popcnt64Small(c_mask[r]);
    }
    total_e3 = my_off + my_cnt;
    for (uint32_t r = my_r1; r < 64U; ++r) {
        total_e3 += Popcnt64Small(c_mask[r]);
    }

    // 4. Compact B scatter ONLY for active_k (<=12 rows, ~37 edges!) + ~12 vaxpy + 256-slot GatherMask!
    if (my_cnt > 0U) {
        uint8_t k_slot[64];
        uint32_t num_ak = 0U;
        uint64_t ak = active_k;
        while (ak != 0ULL) {
            const uint32_t k = static_cast<uint32_t>(__builtin_ctzll(ak));
            ak &= ak - 1ULL;
            k_slot[k] = static_cast<uint8_t>(num_ak++);
            b_mask[k] = 0ULL;  // reuse dead b_mask[k] as first-write seen mask!
        }
        if (__builtin_expect(num_ak > 16U, 0)) {
            AscendC::Duplicate(b_compact_t[1024], 0.0f, static_cast<int32_t>((num_ak - 16U) * 64U));
            SyncPipeSmall<AscendC::HardEvent::V_S>();
        }

        auto* __restrict__ b_comp_u32_p = reinterpret_cast<__ubuf__ uint32_t*>(b_compact_t.GetPhyAddr());
        const auto* __restrict__ bv_u32_p = reinterpret_cast<const __ubuf__ uint32_t*>(b_val_f_t.GetPhyAddr());
        constexpr uint32_t DUP_CAP = 32U;
        uint16_t dup_idx[DUP_CAP];
        uint32_t dup_val[DUP_CAP];
        uint32_t num_dups = 0U;
        auto dup_a_t = ub[dup_a_off].ReinterpretCast<float>();
        auto dup_b_t = ub[dup_b_off].ReinterpretCast<float>();

        for (uint32_t q = 0U; q < b_quads; ++q) {
            const uint64_t w = b_kn_s[q];  // L1 STACK hit (~2 cycles)!
            const uint32_t e0 = q << 2U;
            ZeroBarScatterBOne(static_cast<uint32_t>(w & 0xFFFFULL), e0, K, active_k, k_slot, b_mask, bv_u32_p, b_comp_u32_p, dup_idx, dup_val, num_dups);
            ZeroBarScatterBOne(static_cast<uint32_t>((w >> 16U) & 0xFFFFULL), e0 + 1U, K, active_k, k_slot, b_mask, bv_u32_p, b_comp_u32_p, dup_idx, dup_val, num_dups);
            ZeroBarScatterBOne(static_cast<uint32_t>((w >> 32U) & 0xFFFFULL), e0 + 2U, K, active_k, k_slot, b_mask, bv_u32_p, b_comp_u32_p, dup_idx, dup_val, num_dups);
            ZeroBarScatterBOne(static_cast<uint32_t>(w >> 48U), e0 + 3U, K, active_k, k_slot, b_mask, bv_u32_p, b_comp_u32_p, dup_idx, dup_val, num_dups);
            if (__builtin_expect(num_dups >= DUP_CAP - 4U, 0)) {
                FlushBDupsVec(b_comp_u32_p, dup_a_t, dup_b_t, dup_idx, dup_val, num_dups);
                num_dups = 0U;
            }
        }
        if (num_dups > 0U) {
            FlushBDupsVec(b_comp_u32_p, dup_a_t, dup_b_t, dup_idx, dup_val, num_dups);
        }

        // Dual-accumulator vaxpy over ONLY our ~12 A edges!
        SyncPipeSmall<AscendC::HardEvent::S_V>();
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        auto* __restrict__ c0_p = reinterpret_cast<__ubuf__ float*>(c_val0_t.GetPhyAddr());
        auto* __restrict__ c1_p = reinterpret_cast<__ubuf__ float*>(c_val1_t.GetPhyAddr());
        auto* __restrict__ bc_p = reinterpret_cast<__ubuf__ float*>(b_compact_t.GetPhyAddr());
        const auto* __restrict__ av_u32_p = reinterpret_cast<const __ubuf__ uint32_t*>(a_val_f_t.GetPhyAddr());
        uint32_t dirty0 = 0U;
        uint32_t dirty1 = 0U;
        if (__builtin_expect(!my_a_ovf, 1)) {
            for (uint32_t i = 0U; i < my_a_cnt; ++i) {
                const uint32_t ent = my_a[i];
                ZeroBarAccumOne((ent >> 6U) & 3U, ent & 63U, ent >> 16U, k_slot, av_u32_p, c0_p, c1_p, bc_p, dirty0, dirty1);
            }
        } else {
            const auto* __restrict__ a_rk16_p = reinterpret_cast<const __ubuf__ uint16_t*>(a_rk16_t.GetPhyAddr());
            for (uint32_t e = 0U; e < E1; ++e) {
                const uint32_t p = a_rk16_p[e];
                const uint32_t r0 = (p >> 8U) - 1U;
                const uint32_t k0 = (p & 0xFFU) - 1U;
                const uint32_t lr = r0 - my_r0;
                if (lr < 4U && k0 < K && ((active_k >> k0) & 1ULL) != 0ULL) {
                    ZeroBarAccumOne(lr, k0, e, k_slot, av_u32_p, c0_p, c1_p, bc_p, dirty0, dirty1);
                }
            }
        }
        AscendC::ResetMask();

        // Write ONLY 4 uint64_t c_mask words + 256-slot GatherMaskTriple + Cast + Store!
        auto* __restrict__ cm_ub_p = reinterpret_cast<__ubuf__ uint64_t*>(ub[c_mask_off].GetPhyAddr());
        cm_ub_p[0] = c_mask[my_r0];
        cm_ub_p[1] = c_mask[my_r0 + 1U];
        cm_ub_p[2] = c_mask[my_r0 + 2U];
        cm_ub_p[3] = c_mask[my_r0 + 3U];
        SyncPipeSmall<AscendC::HardEvent::S_V>();
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(c_val0_t, c_val0_t, c_val1_t, 256);
        AscendC::PipeBarrier<PIPE_V>();

        auto comp_v_t = ub[comp_v_off].ReinterpretCast<float>();
        auto comp_r_t = ub[comp_r_off].ReinterpretCast<int32_t>();
        auto comp_c_t = ub[comp_c_off].ReinterpretCast<int32_t>();
        GatherMaskTripleSmall(comp_v_t, c_val0_t, comp_r_t, row_grid_t, comp_c_t, col_grid_t,
            ub[c_mask_off].ReinterpretCast<uint32_t>(), 256U);
        AscendC::PipeBarrier<PIPE_V>();

        auto out_r_t = ub[out_r_off].ReinterpretCast<int64_t>();
        auto out_c_t = ub[out_c_off].ReinterpretCast<int64_t>();
        const uint32_t cnt_al8 = AlignUpSmall(my_cnt, 8U);
        AscendC::Cast(out_r_t, comp_r_t, AscendC::RoundMode::CAST_NONE, cnt_al8);
        AscendC::Cast(out_c_t, comp_c_t, AscendC::RoundMode::CAST_NONE, cnt_al8);
        if constexpr (!IS_FP32) {
            AscendC::Cast(ub[out_v_off].ReinterpretCast<half>(), comp_v_t,
                AscendC::RoundMode::CAST_RINT, AlignUpSmall(my_cnt, 16U));
        }
        SyncPipeSmall<AscendC::HardEvent::V_MTE3>();

        StoreGmRawSmall(out_row_gm + my_off, reinterpret_cast<__ubuf__ const int64_t*>(out_r_t.GetPhyAddr()), my_cnt);
        StoreGmRawSmall(out_col_gm + my_off, reinterpret_cast<__ubuf__ const int64_t*>(out_c_t.GetPhyAddr()), my_cnt);
        if constexpr (IS_FP32) {
            StoreGmRawSmall(reinterpret_cast<__gm__ float*>(out_val_gm) + my_off,
                reinterpret_cast<__ubuf__ const float*>(comp_v_t.GetPhyAddr()), my_cnt);
        } else {
            StoreGmRawSmall(reinterpret_cast<__gm__ half*>(out_val_gm) + my_off,
                reinterpret_cast<__ubuf__ const half*>(ub[out_v_off].GetPhyAddr()), my_cnt);
        }
    } else {
        SyncPipeSmall<AscendC::HardEvent::V_MTE3>();
    }

    // 5. 16-Core 32B-Aligned Parallel Tail Fill [total_e3 .. 4096) (~3.5 KB/core!)
    if (total_e3 < 4096U) {
        const uint32_t tail_al16 = AlignUpSmall(total_e3, 16U);
        auto* neg1_p = reinterpret_cast<__ubuf__ const int64_t*>(neg1_t.GetPhyAddr());
        auto* zero_p = reinterpret_cast<__ubuf__ const DT_VALUEA*>(zero_t.GetPhyAddr());
        if (core == 0U && tail_al16 > total_e3) {
            const uint32_t hcnt = tail_al16 - total_e3;
            StoreGmRawSmall(out_row_gm + total_e3, neg1_p, hcnt);
            StoreGmRawSmall(out_col_gm + total_e3, neg1_p, hcnt);
            StoreGmRawSmall(out_val_gm + total_e3, zero_p, hcnt);
        }
        if (tail_al16 < 4096U) {
            const uint32_t nblk = (4096U - tail_al16) >> 4U;
            const uint32_t b0 = (nblk * core) >> 4U;
            const uint32_t b1 = (nblk * (core + 1U)) >> 4U;
            if (b1 > b0) {
                const uint32_t lo = tail_al16 + (b0 << 4U);
                const uint32_t cnt = (b1 - b0) << 4U;
                DmaUbToGmSmall(out_row_gm + lo, neg1_p, cnt * 8U);
                DmaUbToGmSmall(out_col_gm + lo, neg1_p, cnt * 8U);
                DmaUbToGmSmall(out_val_gm + lo, zero_p, cnt * static_cast<uint32_t>(sizeof(DT_VALUEA)));
            }
        }
    }
    SyncPipeSmall<AscendC::HardEvent::MTE3_S>();
}

__aicore__ __attribute__((always_inline)) inline void Par16ScatterBOne(
    uint32_t rk,
    uint32_t vb_u32,
    uint32_t K,
    const uint8_t* __restrict__ k_slot,
    uint64_t* __restrict__ b_mask,
    __ubuf__ uint32_t* __restrict__ b_comp_u32_p,
    uint16_t* __restrict__ dup_idx,
    uint32_t* __restrict__ dup_val,
    uint32_t& num_dups)
{
    const uint32_t k = rk >> 16U;
    const uint32_t n = rk & 0xFFFFU;
    if (k < K && n < 64U) {
        const uint32_t slot = static_cast<uint32_t>(k_slot[k]);
        const uint64_t bit = 1ULL << n;
        const uint32_t idx = (slot << 6U) | n;
        if ((b_mask[slot] & bit) == 0ULL) {
            b_mask[slot] |= bit;
            b_comp_u32_p[idx] = vb_u32;
        } else {
            dup_idx[num_dups] = static_cast<uint16_t>(idx);
            dup_val[num_dups] = vb_u32;
            ++num_dups;
        }
    }
}

__aicore__ __attribute__((always_inline)) inline void Par16AccumOne(
    uint32_t rk,
    uint32_t va_u32,
    uint32_t K,
    const uint8_t* __restrict__ k_slot,
    const uint64_t* __restrict__ b_mask,
    uint64_t* __restrict__ c_mask,
    __ubuf__ float* __restrict__ c0_p,
    __ubuf__ float* __restrict__ c1_p,
    __ubuf__ float* __restrict__ bc_p,
    uint32_t& dirty0,
    uint32_t& dirty1)
{
    const uint32_t lr = rk >> 16U;
    const uint32_t k = rk & 0xFFFFU;
    if (lr < 4U && k < K) {
        const uint32_t slot = static_cast<uint32_t>(k_slot[k]);
        const uint64_t bm = b_mask[slot];
        if (bm != 0ULL) {
            c_mask[lr] |= bm;
            const uint32_t bit = 1U << lr;
            float va = BitsToFloatSmall(va_u32);
            if ((dirty0 & bit) == 0U) {
                dirty0 |= bit;
                vaxpy(c0_p + (lr << 6U), bc_p + (slot << 6U), va, 1U, 1U, 1U, 8U, 8U);
            } else if ((dirty1 & bit) == 0U) {
                dirty1 |= bit;
                vaxpy(c1_p + (lr << 6U), bc_p + (slot << 6U), va, 1U, 1U, 1U, 8U, 8U);
            } else {
                AscendC::PipeBarrier<PIPE_V>();
                dirty0 = bit;
                dirty1 = 0U;
                vaxpy(c0_p + (lr << 6U), bc_p + (slot << 6U), va, 1U, 1U, 1U, 8U, 8U);
            }
        }
    }
}

// =========================================================================
// 1C. 16-Core MIX_AIV_1_0 Vector-Filtered Parallel-Stage-2 Kernel (C1/C7)
//     - ZERO AIC, ZERO Core-0 bottleneck, ONLY ~12 A edges + ~37 B edges in scalar!
//     - PIPE_V CompareScalar+GatherMask extracts ONLY our 4 rows' A (~12 edges) ->
//       k_lut Gather extracts ONLY matching B (~37 edges) -> ~18 UB reads total!
//     - Barrier #1 (512B counts in out_col[4032..4096)) overlapped with Add+GatherMask+Cast!
//     - Barrier #2 (PIPE_MTE2 after reading 512B counts) 100% hidden behind parallel MTE3!
// =========================================================================
template <typename DT_VALUEA>
__aicore__ inline void ProcessSmall64Par16(
    const AscendC::LocalTensor<uint8_t>& ub,
    uint32_t core,
    uint32_t M, uint32_t K, uint32_t N,
    uint32_t E1, uint32_t E2, uint32_t U,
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
    (void)M;
    (void)N;
    (void)U;
    (void)colA_gm;
    (void)colB_gm;
    if (core >= 16U) {
        return;
    }
    constexpr bool IS_FP32 = (sizeof(DT_VALUEA) == sizeof(float));
    const uint32_t my_r0 = core << 2U;
    const uint32_t my_r1 = my_r0 + 4U;

    const uint32_t e1_al64 = AlignUpSmall(MaxU32Small(E1, 1U), 64U);
    const uint32_t e2_al64 = AlignUpSmall(MaxU32Small(E2, 1U), 64U);
    const uint32_t e1_al16 = AlignUpSmall(MaxU32Small(E1, 1U), 16U);
    const uint32_t e2_al16 = AlignUpSmall(MaxU32Small(E2, 1U), 16U);
    const uint32_t e1_al8  = AlignUpSmall(MaxU32Small(E1, 1U), 8U);
    const uint32_t e2_al8  = AlignUpSmall(MaxU32Small(E2, 1U), 8U);

    uint32_t off = 0U;
    const uint32_t c_val0_off    = off; off += 1024U;
    const uint32_t c_val1_off    = off; off += 1024U;
    const uint32_t row_grid_off  = off; off += 1024U;
    const uint32_t col_grid_off  = off; off += 1024U;
    const uint32_t neg1_off      = off; off += 2048U;
    const uint32_t zero_off      = off; off += 1024U;
    const uint32_t out_r_off     = off; off += 2048U;
    const uint32_t out_c_off     = off; off += 2048U;
    const uint32_t out_v_off     = off; off += 1024U;
    const uint32_t comp_v_off    = off; off += 1024U;
    const uint32_t comp_r_off    = off; off += 1024U;
    const uint32_t comp_c_off    = off; off += 1024U;
    const uint32_t c_mask_off    = off; off += 64U;
    const uint32_t cnt_out_off   = off; off += 64U;
    const uint32_t all_cnt_off   = off; off += 512U;
    const uint32_t k_lut_off     = off; off += 320U;
    const uint32_t dup_a_off     = off; off += 256U;
    const uint32_t dup_b_off     = off; off += 256U;
    const uint32_t b_compact_off = off; off += 16384U;
    const uint32_t raw_ra_off    = off; off += AlignUp32Small(e1_al64 * 16U);
    const uint32_t raw_rb_off    = off; off += AlignUp32Small(e2_al64 * 16U);
    const uint32_t a_val_off     = off; off += AlignUp32Small(e1_al64 * 4U);
    const uint32_t b_val_in_off  = off; off += AlignUp32Small(e2_al64 * 4U);
    const uint32_t raw_va_h_off  = off; off += AlignUp32Small(e1_al64 * 2U);
    const uint32_t raw_vb_h_off  = off; off += AlignUp32Small(e2_al64 * 2U);
    const uint32_t a_row_off     = off; off += AlignUp32Small(e1_al64 * 4U);
    const uint32_t a_col_off     = off; off += AlignUp32Small(e1_al64 * 4U);
    const uint32_t b_row_off     = off; off += AlignUp32Small(e2_al64 * 4U);
    const uint32_t b_col_off     = off; off += AlignUp32Small(e2_al64 * 4U);
    const uint32_t tmp_f_off     = off; off += AlignUp32Small(MaxU32Small(e1_al64, e2_al64) * 4U);
    const uint32_t boff_off      = off; off += AlignUp32Small(e2_al64 * 4U);
    const uint32_t m0_off        = off; off += 256U;
    const uint32_t m1_off        = off; off += 256U;
    const uint32_t my_a_rk_off   = off; off += AlignUp32Small(e1_al64 * 4U);
    const uint32_t my_a_v_off    = off; off += AlignUp32Small(e1_al64 * 4U);
    const uint32_t my_b_rk_off   = off; off += AlignUp32Small(e2_al64 * 4U);
    const uint32_t my_b_v_off    = off;

    auto raw_ra_t    = ub[raw_ra_off].ReinterpretCast<int64_t>();
    auto raw_ca_t    = ub[raw_ra_off + E1 * 8U].ReinterpretCast<int64_t>();
    auto raw_rb_t    = ub[raw_rb_off].ReinterpretCast<int64_t>();
    auto raw_cb_t    = ub[raw_rb_off + E2 * 8U].ReinterpretCast<int64_t>();
    auto c_val0_t    = ub[c_val0_off].ReinterpretCast<float>();
    auto c_val1_t    = ub[c_val1_off].ReinterpretCast<float>();
    auto row_grid_t  = ub[row_grid_off].ReinterpretCast<int32_t>();
    auto col_grid_t  = ub[col_grid_off].ReinterpretCast<int32_t>();
    auto neg1_t      = ub[neg1_off].ReinterpretCast<int32_t>();
    auto zero_t      = ub[zero_off].ReinterpretCast<int32_t>();
    auto k_lut_t     = ub[k_lut_off].ReinterpretCast<float>();
    auto b_compact_t = ub[b_compact_off].ReinterpretCast<float>();
    auto a_row_t     = ub[a_row_off].ReinterpretCast<uint32_t>();
    auto a_col_t     = ub[a_col_off].ReinterpretCast<uint32_t>();
    auto a_val_t     = ub[a_val_off].ReinterpretCast<float>();
    auto b_row_t     = ub[b_row_off].ReinterpretCast<uint32_t>();
    auto b_col_t     = ub[b_col_off].ReinterpretCast<uint32_t>();
    auto b_val_in_t  = ub[b_val_in_off].ReinterpretCast<float>();
    auto tmp_f_t     = ub[tmp_f_off].ReinterpretCast<float>();
    auto boff_t      = ub[boff_off].ReinterpretCast<uint32_t>();
    auto my_a_rk_t   = ub[my_a_rk_off].ReinterpretCast<uint32_t>();
    auto my_a_v_t    = ub[my_a_v_off].ReinterpretCast<float>();
    auto my_b_rk_t   = ub[my_b_rk_off].ReinterpretCast<uint32_t>();
    auto my_b_v_t    = ub[my_b_v_off].ReinterpretCast<float>();

    // 1. 4 pure 32B-aligned GM->UB loads (A first -> EVENT_ID0, B second -> EVENT_ID1)
    DmaGmToUbSmall(reinterpret_cast<__ubuf__ int64_t*>(raw_ra_t.GetPhyAddr()), rowA_gm, E1 * 16U);
    DmaGmToUbSmall(reinterpret_cast<__ubuf__ int32_t*>(ub[IS_FP32 ? a_val_off : raw_va_h_off].GetPhyAddr()),
        reinterpret_cast<__gm__ const int32_t*>(valA_gm),
        AlignUp32Small(E1 * static_cast<uint32_t>(sizeof(DT_VALUEA))));
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    DmaGmToUbSmall(reinterpret_cast<__ubuf__ int64_t*>(raw_rb_t.GetPhyAddr()), rowB_gm, E2 * 16U);
    DmaGmToUbSmall(reinterpret_cast<__ubuf__ int32_t*>(ub[IS_FP32 ? b_val_in_off : raw_vb_h_off].GetPhyAddr()),
        reinterpret_cast<__gm__ const int32_t*>(valB_gm),
        AlignUp32Small(E2 * static_cast<uint32_t>(sizeof(DT_VALUEA))));
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

    // Overlapped behind MTE2 (0 us critical path!): init small UB buffers + row/col grids!
    AscendC::Duplicate(k_lut_t, 0.0f, 72);
    AscendC::Duplicate(b_compact_t, 0.0f, 1024);
    AscendC::Duplicate(c_val0_t, 0.0f, 256);
    AscendC::Duplicate(c_val1_t, 0.0f, 256);
    AscendC::Duplicate(neg1_t, static_cast<int32_t>(-1), 512);
    AscendC::Duplicate(zero_t, 0, 256);
    AscendC::Duplicate(row_grid_t[0],   static_cast<int32_t>(my_r0),      64);
    AscendC::Duplicate(row_grid_t[64],  static_cast<int32_t>(my_r0 + 1U), 64);
    AscendC::Duplicate(row_grid_t[128], static_cast<int32_t>(my_r0 + 2U), 64);
    AscendC::Duplicate(row_grid_t[192], static_cast<int32_t>(my_r0 + 3U), 64);
    {
        auto* seed64 = reinterpret_cast<__ubuf__ uint64_t*>(col_grid_t.GetPhyAddr());
        for (uint32_t i = 0U; i < 4U; ++i) {
            seed64[i] = (static_cast<uint64_t>(2U * i + 1U) << 32U) | (2U * i);
        }
    }
    SyncPipeSmall<AscendC::HardEvent::S_V>();
    AscendC::Adds(col_grid_t[8], col_grid_t[0], 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(col_grid_t[16], col_grid_t[0], 16, 16);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(col_grid_t[32], col_grid_t[0], 32, 32);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(col_grid_t[64],  col_grid_t[0], 0, 64);
    AscendC::Adds(col_grid_t[128], col_grid_t[0], 0, 64);
    AscendC::Adds(col_grid_t[192], col_grid_t[0], 0, 64);

    // 2. Vector-filter A to ONLY our 4 rows (~12 hits out of 200!)
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    {
        auto ar_i32 = a_row_t.ReinterpretCast<int32_t>();
        auto ac_i32 = a_col_t.ReinterpretCast<int32_t>();
        AscendC::Cast(ar_i32, raw_ra_t, AscendC::RoundMode::CAST_NONE, e1_al8);
        AscendC::Cast(ac_i32, raw_ca_t, AscendC::RoundMode::CAST_NONE, e1_al8);
        AscendC::Cast(tmp_f_t, raw_ra_t, AscendC::RoundMode::CAST_RINT, static_cast<int32_t>(E1));
        if constexpr (!IS_FP32) {
            AscendC::Cast(a_val_t, ub[raw_va_h_off].ReinterpretCast<half>(), AscendC::RoundMode::CAST_NONE, e1_al16);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::CompareScalar(ub[m0_off].ReinterpretCast<uint8_t>(), tmp_f_t,
            static_cast<float>(static_cast<int32_t>(my_r0)), AscendC::CMPMODE::GE, e1_al64);
        AscendC::CompareScalar(ub[m1_off].ReinterpretCast<uint8_t>(), tmp_f_t,
            static_cast<float>(static_cast<int32_t>(my_r1)), AscendC::CMPMODE::LT, e1_al64);
        if (my_r0 != 0U) {
            AscendC::Adds(ar_i32, ar_i32, -static_cast<int32_t>(my_r0), static_cast<int32_t>(e1_al64));
        }
        AscendC::Maxs(ac_i32, ac_i32, static_cast<int32_t>(-1), static_cast<int32_t>(e1_al64));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::And(ub[m0_off].ReinterpretCast<uint16_t>(), ub[m0_off].ReinterpretCast<uint16_t>(),
            ub[m1_off].ReinterpretCast<uint16_t>(), static_cast<int32_t>(e1_al64 >> 4U));
        AscendC::Mins(ac_i32, ac_i32, 65535, static_cast<int32_t>(e1_al64));
        AscendC::ShiftLeft(a_row_t, a_row_t, 16U, static_cast<int32_t>(e1_al64));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(ar_i32, ar_i32, ac_i32, static_cast<int32_t>(e1_al64));
        AscendC::PipeBarrier<PIPE_V>();
        GatherMaskPairSmall(my_a_rk_t, a_row_t, my_a_v_t, a_val_t,
            ub[m0_off].ReinterpretCast<uint32_t>(), E1);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

    // 3. Prep B overlapped behind A's V_S!
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
    {
        auto br_i32 = b_row_t.ReinterpretCast<int32_t>();
        auto bc_i32 = b_col_t.ReinterpretCast<int32_t>();
        auto bo_i32 = boff_t.ReinterpretCast<int32_t>();
        AscendC::Cast(br_i32, raw_rb_t, AscendC::RoundMode::CAST_NONE, e2_al8);
        AscendC::Cast(bc_i32, raw_cb_t, AscendC::RoundMode::CAST_NONE, e2_al8);
        if constexpr (!IS_FP32) {
            AscendC::Cast(b_val_in_t, ub[raw_vb_h_off].ReinterpretCast<half>(), AscendC::RoundMode::CAST_NONE, e2_al16);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(bo_i32, br_i32, 0, static_cast<int32_t>(e2_al64));
        AscendC::Maxs(bc_i32, bc_i32, static_cast<int32_t>(-1), static_cast<int32_t>(e2_al64));
        AscendC::Maxs(br_i32, br_i32, static_cast<int32_t>(-1), static_cast<int32_t>(e2_al64));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(bo_i32, bo_i32, 64, static_cast<int32_t>(e2_al64));
        AscendC::Mins(bc_i32, bc_i32, 65535, static_cast<int32_t>(e2_al64));
        AscendC::Mins(br_i32, br_i32, 32767, static_cast<int32_t>(e2_al64));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ShiftLeft(boff_t, boff_t, 2U, static_cast<int32_t>(e2_al64));
        AscendC::ShiftLeft(b_row_t, b_row_t, 16U, static_cast<int32_t>(e2_al64));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(br_i32, br_i32, bc_i32, static_cast<int32_t>(e2_al64));
    }

    uint64_t c_mask[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    const uint32_t my_e1 = static_cast<uint32_t>(AscendC::GetGatherMaskRemainCount());

    // 4. Tiny scalar (~12 A edges -> k_lut -> ~37 B edges -> ~12 vaxpy)! Only ~160B stack touched!
    if (my_e1 > 0U) {
        uint64_t b_mask[64];
        uint8_t k_slot[64];
        uint64_t active_k = 0ULL;
        uint32_t num_ak = 0U;
        auto* __restrict__ k_lut_u32_p = reinterpret_cast<__ubuf__ uint32_t*>(k_lut_t.GetPhyAddr());
        const auto* __restrict__ a_rk64_p = reinterpret_cast<const __ubuf__ uint64_t*>(my_a_rk_t.GetPhyAddr());
        const uint32_t a_pairs = my_e1 >> 1U;
        for (uint32_t p = 0U; p < a_pairs; ++p) {
            const uint64_t rkw = a_rk64_p[p];
            const uint32_t k0 = static_cast<uint32_t>(rkw) & 0xFFFFU;
            const uint32_t k1 = static_cast<uint32_t>(rkw >> 32U) & 0xFFFFU;
            if (k0 < K && ((active_k >> k0) & 1ULL) == 0ULL) {
                active_k |= (1ULL << k0);
                k_lut_u32_p[k0] = 0x3F800000U;
                k_slot[k0] = static_cast<uint8_t>(num_ak);
                b_mask[num_ak++] = 0ULL;
            }
            if (k1 < K && ((active_k >> k1) & 1ULL) == 0ULL) {
                active_k |= (1ULL << k1);
                k_lut_u32_p[k1] = 0x3F800000U;
                k_slot[k1] = static_cast<uint8_t>(num_ak);
                b_mask[num_ak++] = 0ULL;
            }
        }
        if ((my_e1 & 1U) != 0U) {
            const uint32_t k0 = reinterpret_cast<const __ubuf__ uint32_t*>(my_a_rk_t.GetPhyAddr())[my_e1 - 1U] & 0xFFFFU;
            if (k0 < K && ((active_k >> k0) & 1ULL) == 0ULL) {
                active_k |= (1ULL << k0);
                k_lut_u32_p[k0] = 0x3F800000U;
                k_slot[k0] = static_cast<uint8_t>(num_ak);
                b_mask[num_ak++] = 0ULL;
            }
        }
        if (num_ak > 0U) {
            SyncPipeSmall<AscendC::HardEvent::S_V>();
            if (__builtin_expect(num_ak > 16U, 0)) {
                AscendC::Duplicate(b_compact_t[1024], 0.0f, static_cast<int32_t>((num_ak - 16U) * 64U));
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Gather(tmp_f_t.ReinterpretCast<uint32_t>(), k_lut_t.ReinterpretCast<uint32_t>(),
                boff_t, 0U, e2_al64);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::CompareScalar(ub[m0_off].ReinterpretCast<uint8_t>(), tmp_f_t, 0.5f,
                AscendC::CMPMODE::GT, e2_al64);
            AscendC::PipeBarrier<PIPE_V>();
            GatherMaskPairSmall(my_b_rk_t, b_row_t, my_b_v_t, b_val_in_t,
                ub[m0_off].ReinterpretCast<uint32_t>(), E2);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            const uint32_t my_e2 = static_cast<uint32_t>(AscendC::GetGatherMaskRemainCount());

            if (my_e2 > 0U) {
                auto* __restrict__ b_comp_u32_p = reinterpret_cast<__ubuf__ uint32_t*>(b_compact_t.GetPhyAddr());
                constexpr uint32_t DUP_CAP = 32U;
                uint16_t dup_idx[DUP_CAP];
                uint32_t dup_val[DUP_CAP];
                uint32_t num_dups = 0U;
                auto dup_a_t = ub[dup_a_off].ReinterpretCast<float>();
                auto dup_b_t = ub[dup_b_off].ReinterpretCast<float>();
                const auto* __restrict__ b_rk64_p = reinterpret_cast<const __ubuf__ uint64_t*>(my_b_rk_t.GetPhyAddr());
                const auto* __restrict__ b_v64_p  = reinterpret_cast<const __ubuf__ uint64_t*>(my_b_v_t.GetPhyAddr());
                const uint32_t b_pairs = my_e2 >> 1U;
                for (uint32_t p = 0U; p < b_pairs; ++p) {
                    const uint64_t rk = b_rk64_p[p];
                    const uint64_t v = b_v64_p[p];
                    Par16ScatterBOne(static_cast<uint32_t>(rk), static_cast<uint32_t>(v),
                        K, k_slot, b_mask, b_comp_u32_p, dup_idx, dup_val, num_dups);
                    Par16ScatterBOne(static_cast<uint32_t>(rk >> 32U), static_cast<uint32_t>(v >> 32U),
                        K, k_slot, b_mask, b_comp_u32_p, dup_idx, dup_val, num_dups);
                    if (__builtin_expect(num_dups >= DUP_CAP - 2U, 0)) {
                        FlushBDupsVec(b_comp_u32_p, dup_a_t, dup_b_t, dup_idx, dup_val, num_dups);
                        num_dups = 0U;
                    }
                }
                if ((my_e2 & 1U) != 0U) {
                    const uint32_t rk = reinterpret_cast<const __ubuf__ uint32_t*>(my_b_rk_t.GetPhyAddr())[my_e2 - 1U];
                    const uint32_t v  = reinterpret_cast<const __ubuf__ uint32_t*>(my_b_v_t.GetPhyAddr())[my_e2 - 1U];
                    Par16ScatterBOne(rk, v, K, k_slot, b_mask, b_comp_u32_p, dup_idx, dup_val, num_dups);
                }
                if (__builtin_expect(num_dups > 0U, 0)) {
                    FlushBDupsVec(b_comp_u32_p, dup_a_t, dup_b_t, dup_idx, dup_val, num_dups);
                }

                SyncPipeSmall<AscendC::HardEvent::S_V>();
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                auto* __restrict__ c0_p = reinterpret_cast<__ubuf__ float*>(c_val0_t.GetPhyAddr());
                auto* __restrict__ c1_p = reinterpret_cast<__ubuf__ float*>(c_val1_t.GetPhyAddr());
                auto* __restrict__ bc_p = reinterpret_cast<__ubuf__ float*>(b_compact_t.GetPhyAddr());
                const auto* __restrict__ a_v64_p = reinterpret_cast<const __ubuf__ uint64_t*>(my_a_v_t.GetPhyAddr());
                uint32_t dirty0 = 0U, dirty1 = 0U;
                for (uint32_t p = 0U; p < a_pairs; ++p) {
                    const uint64_t rkw = a_rk64_p[p];
                    const uint64_t vw  = a_v64_p[p];
                    Par16AccumOne(static_cast<uint32_t>(rkw), static_cast<uint32_t>(vw),
                        K, k_slot, b_mask, c_mask, c0_p, c1_p, bc_p, dirty0, dirty1);
                    Par16AccumOne(static_cast<uint32_t>(rkw >> 32U), static_cast<uint32_t>(vw >> 32U),
                        K, k_slot, b_mask, c_mask, c0_p, c1_p, bc_p, dirty0, dirty1);
                }
                if ((my_e1 & 1U) != 0U) {
                    const uint32_t rk = reinterpret_cast<const __ubuf__ uint32_t*>(my_a_rk_t.GetPhyAddr())[my_e1 - 1U];
                    const uint32_t v  = reinterpret_cast<const __ubuf__ uint32_t*>(my_a_v_t.GetPhyAddr())[my_e1 - 1U];
                    Par16AccumOne(rk, v, K, k_slot, b_mask, c_mask, c0_p, c1_p, bc_p, dirty0, dirty1);
                }
                AscendC::ResetMask();
            }
        }
    }

    // 5. Publish my_cnt (32B) to out_col[4032..4096) -> Barrier #1 overlapped with Add+GatherMask+Cast!
    const uint32_t my_cnt = Popcnt64Small(c_mask[0]) + Popcnt64Small(c_mask[1])
                          + Popcnt64Small(c_mask[2]) + Popcnt64Small(c_mask[3]);
    __gm__ uint32_t* counts_gm = reinterpret_cast<__gm__ uint32_t*>(out_col_gm + 4032U);
    auto* cnt_out_p = reinterpret_cast<__ubuf__ uint32_t*>(ub[cnt_out_off].GetPhyAddr());
    cnt_out_p[0] = my_cnt;
    SyncPipeSmall<AscendC::HardEvent::S_MTE3>();
    DmaUbToGmSmall(counts_gm + core * 8U, cnt_out_p, 32U);
    AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(0U);

    // 100% overlapped behind Barrier #1!
    auto comp_v_t = ub[comp_v_off].ReinterpretCast<float>();
    auto comp_r_t = ub[comp_r_off].ReinterpretCast<int32_t>();
    auto comp_c_t = ub[comp_c_off].ReinterpretCast<int32_t>();
    auto out_r_t  = ub[out_r_off].ReinterpretCast<int64_t>();
    auto out_c_t  = ub[out_c_off].ReinterpretCast<int64_t>();
    if (my_cnt > 0U) {
        auto* __restrict__ cm_ub_p = reinterpret_cast<__ubuf__ uint64_t*>(ub[c_mask_off].GetPhyAddr());
        cm_ub_p[0] = c_mask[0];
        cm_ub_p[1] = c_mask[1];
        cm_ub_p[2] = c_mask[2];
        cm_ub_p[3] = c_mask[3];
        SyncPipeSmall<AscendC::HardEvent::S_V>();
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(c_val0_t, c_val0_t, c_val1_t, 256);
        AscendC::PipeBarrier<PIPE_V>();
        GatherMaskTripleSmall(comp_v_t, c_val0_t, comp_r_t, row_grid_t, comp_c_t, col_grid_t,
            ub[c_mask_off].ReinterpretCast<uint32_t>(), 256U);
        AscendC::PipeBarrier<PIPE_V>();
        const uint32_t cnt_al8 = AlignUpSmall(my_cnt, 8U);
        AscendC::Cast(out_r_t, comp_r_t, AscendC::RoundMode::CAST_NONE, cnt_al8);
        AscendC::Cast(out_c_t, comp_c_t, AscendC::RoundMode::CAST_NONE, cnt_al8);
        if constexpr (!IS_FP32) {
            AscendC::Cast(ub[out_v_off].ReinterpretCast<half>(), comp_v_t,
                AscendC::RoundMode::CAST_RINT, AlignUpSmall(my_cnt, 16U));
        }
    }

    AscendC::CrossCoreWaitFlag(0U);
    SyncPipeSmall<AscendC::HardEvent::S_MTE2>();

    // 6. Read 512B counts -> immediately launch Barrier #2 (0us hidden behind parallel MTE3 writes!)
    auto* all_cnt_p = reinterpret_cast<__ubuf__ uint32_t*>(ub[all_cnt_off].GetPhyAddr());
    DmaGmToUbSmall(all_cnt_p, counts_gm, 512U);
    AscendC::CrossCoreSetFlag<0x0, PIPE_MTE2>(1U);
    SyncPipeSmall<AscendC::HardEvent::MTE2_S>();

    uint32_t my_off = 0U, total_e3 = 0U;
    for (uint32_t c = 0U; c < 16U; ++c) {
        const uint32_t v = all_cnt_p[c * 8U];
        if (c < core) my_off += v;
        total_e3 += v;
    }

    SyncPipeSmall<AscendC::HardEvent::V_MTE3>();
    auto* out_r_p = reinterpret_cast<__ubuf__ const int64_t*>(out_r_t.GetPhyAddr());
    auto* out_c_p = reinterpret_cast<__ubuf__ const int64_t*>(out_c_t.GetPhyAddr());
    auto* neg1_p  = reinterpret_cast<__ubuf__ const int64_t*>(neg1_t.GetPhyAddr());
    auto* zero_p  = reinterpret_cast<__ubuf__ const DT_VALUEA*>(zero_t.GetPhyAddr());

    // Immediately write ALL of out_row, out_val, and out_col[0..4032) in parallel across 16 cores!
    if (my_cnt > 0U) {
        StoreGmRawSmall(out_row_gm + my_off, out_r_p, my_cnt);
        if constexpr (IS_FP32) {
            StoreGmRawSmall(reinterpret_cast<__gm__ float*>(out_val_gm) + my_off,
                reinterpret_cast<__ubuf__ const float*>(comp_v_t.GetPhyAddr()), my_cnt);
        } else {
            StoreGmRawSmall(reinterpret_cast<__gm__ half*>(out_val_gm) + my_off,
                reinterpret_cast<__ubuf__ const half*>(ub[out_v_off].GetPhyAddr()), my_cnt);
        }
        if (my_off < 4032U) {
            StoreGmRawSmall(out_col_gm + my_off, out_c_p, MinU32Small(my_cnt, 4032U - my_off));
        }
    }
    if (total_e3 < 4096U) {
        const uint32_t tail_al16 = AlignUpSmall(total_e3, 16U);
        if (core == 0U && tail_al16 > total_e3) {
            const uint32_t hcnt = tail_al16 - total_e3;
            StoreGmRawSmall(out_row_gm + total_e3, neg1_p, hcnt);
            StoreGmRawSmall(out_val_gm + total_e3, zero_p, hcnt);
            if (total_e3 < 4032U) {
                StoreGmRawSmall(out_col_gm + total_e3, neg1_p, MinU32Small(hcnt, 4032U - total_e3));
            }
        }
        if (tail_al16 < 4096U) {
            const uint32_t nblk = (4096U - tail_al16) >> 4U;
            const uint32_t b0 = (nblk * core) >> 4U;
            const uint32_t b1 = (nblk * (core + 1U)) >> 4U;
            if (b1 > b0) {
                const uint32_t lo = tail_al16 + (b0 << 4U);
                const uint32_t cnt = (b1 - b0) << 4U;
                DmaUbToGmSmall(out_row_gm + lo, neg1_p, cnt * 8U);
                DmaUbToGmSmall(out_val_gm + lo, zero_p, cnt * static_cast<uint32_t>(sizeof(DT_VALUEA)));
                if (lo < 4032U) {
                    DmaUbToGmSmall(out_col_gm + lo, neg1_p, MinU32Small(cnt, 4032U - lo) * 8U);
                }
            }
        }
    }

    // Drain Barrier #2 (already ready behind MTE3!) -> write final 512B out_col[4032..4096)!
    AscendC::CrossCoreWaitFlag(1U);
    SyncPipeSmall<AscendC::HardEvent::S_MTE3>();
    if (my_cnt > 0U && my_off + my_cnt > 4032U) {
        const uint32_t c_lo = MaxU32Small(my_off, 4032U);
        StoreGmRawSmall(out_col_gm + c_lo, out_c_p + (c_lo - my_off), (my_off + my_cnt) - c_lo);
    }
    if (core == 15U && total_e3 < 4096U) {
        const uint32_t t_lo = MaxU32Small(total_e3, 4032U);
        StoreGmRawSmall(out_col_gm + t_lo, neg1_p, 4096U - t_lo);
    }
    SyncPipeSmall<AscendC::HardEvent::MTE3_S>();
}

// =========================================================================
// 1D. 16-Core PURE AIV_ONLY Branchless Zero-Barrier Kernel v2 (C1/C7)
//     - Dedicated AIV_ONLY slot (1792/1793): <5 KB, ZERO 32KB_CROSS, ZERO MIX_AIC,
//       ZERO SyncAll, ZERO SetScheduleMode(1), ONLY 1.26 KB stack (<< 4 KB cliff!)
//     - Branchless Loop 1 (b_mask[p>>6] |= 1ULL<<(p&63)) & Branchless Loop 2
//       (c_mask[p>>7] |= b_mask[p&127]) with 4-quad software-pipelined UB loads!
//     - PIPE_V CompareScalar+GatherMask extracts ONLY ~12 A edges & k_lut ~37 B edges
//       (ZERO Loop 3, ZERO b_kn_s[], ZERO my_a[], ZERO full-B scatter!)
//     - Direct zero-barrier write to exact my_off + 16-core 32B-aligned tail fill!
// =========================================================================
template <typename DT_VALUEA>
__aicore__ inline void ProcessSmall64ZeroBarV2(
    const AscendC::LocalTensor<uint8_t>& ub,
    uint32_t core,
    uint32_t M, uint32_t K, uint32_t N,
    uint32_t E1, uint32_t E2, uint32_t U,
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
    (void)M;
    (void)N;
    (void)U;
    (void)colA_gm;
    (void)colB_gm;
    if (core >= 16U) {
        return;
    }
    constexpr bool IS_FP32 = (sizeof(DT_VALUEA) == sizeof(float));
    const uint32_t my_r0 = core << 2U;
    const uint32_t my_r1 = my_r0 + 4U;

    const uint32_t e1_al64 = AlignUpSmall(MaxU32Small(E1, 1U), 64U);
    const uint32_t e2_al64 = AlignUpSmall(MaxU32Small(E2, 1U), 64U);
    const uint32_t e1_al16 = AlignUpSmall(MaxU32Small(E1, 1U), 16U);
    const uint32_t e2_al16 = AlignUpSmall(MaxU32Small(E2, 1U), 16U);
    const uint32_t e1_al8  = AlignUpSmall(MaxU32Small(E1, 1U), 8U);
    const uint32_t e2_al8  = AlignUpSmall(MaxU32Small(E2, 1U), 8U);

    uint32_t off = 0U;
    const uint32_t c_val0_off    = off; off += 1024U;
    const uint32_t c_val1_off    = off; off += 1024U;
    const uint32_t row_grid_off  = off; off += 1024U;
    const uint32_t col_grid_off  = off; off += 1024U;
    const uint32_t neg1_off      = off; off += 2048U;
    const uint32_t zero_off      = off; off += 1024U;
    const uint32_t out_r_off     = off; off += 2048U;
    const uint32_t out_c_off     = off; off += 2048U;
    const uint32_t out_v_off     = off; off += 1024U;
    const uint32_t comp_v_off    = off; off += 1024U;
    const uint32_t comp_r_off    = off; off += 1024U;
    const uint32_t comp_c_off    = off; off += 1024U;
    const uint32_t c_mask_off    = off; off += 64U;
    const uint32_t k_lut_off     = off; off += 320U;
    const uint32_t dup_a_off     = off; off += 256U;
    const uint32_t dup_b_off     = off; off += 256U;
    const uint32_t b_compact_off = off; off += 16384U;
    const uint32_t raw_rb_off    = off; off += AlignUp32Small(e2_al64 * 16U);
    const uint32_t raw_ra_off    = off; off += AlignUp32Small(e1_al64 * 16U);
    const uint32_t b_val_in_off  = off; off += AlignUp32Small(e2_al64 * 4U);
    const uint32_t a_val_off     = off; off += AlignUp32Small(e1_al64 * 4U);
    const uint32_t raw_vb_h_off  = off; off += AlignUp32Small(e2_al64 * 2U);
    const uint32_t raw_va_h_off  = off; off += AlignUp32Small(e1_al64 * 2U);
    const uint32_t b_kn16_off    = off; off += AlignUp32Small(e2_al64 * 2U);
    const uint32_t a_rk16_off    = off; off += AlignUp32Small(e1_al64 * 2U);
    const uint32_t f32_rb_off    = off; off += AlignUp32Small(e2_al64 * 4U);
    const uint32_t f32_cb_off    = off; off += AlignUp32Small(e2_al64 * 4U);
    const uint32_t f32_ra_off    = off; off += AlignUp32Small(e1_al64 * 4U);
    const uint32_t f32_ca_off    = off; off += AlignUp32Small(e1_al64 * 4U);
    const uint32_t b_row_off     = off; off += AlignUp32Small(e2_al64 * 4U);
    const uint32_t b_col_off     = off; off += AlignUp32Small(e2_al64 * 4U);
    const uint32_t a_row_off     = off; off += AlignUp32Small(e1_al64 * 4U);
    const uint32_t a_col_off     = off; off += AlignUp32Small(e1_al64 * 4U);
    const uint32_t boff_off      = off; off += AlignUp32Small(e2_al64 * 4U);
    const uint32_t m0_off        = off; off += 256U;
    const uint32_t m1_off        = off; off += 256U;
    const uint32_t m2_off        = off; off += 256U;
    const uint32_t my_a_rk_off   = off; off += AlignUp32Small(e1_al64 * 4U);
    const uint32_t my_a_v_off    = off; off += AlignUp32Small(e1_al64 * 4U);
    const uint32_t my_b_rk_off   = off; off += AlignUp32Small(e2_al64 * 4U);
    const uint32_t my_b_v_off    = off;

    auto raw_rb_t    = ub[raw_rb_off].ReinterpretCast<int64_t>();
    auto raw_cb_t    = ub[raw_rb_off + E2 * 8U].ReinterpretCast<int64_t>();
    auto raw_ra_t    = ub[raw_ra_off].ReinterpretCast<int64_t>();
    auto raw_ca_t    = ub[raw_ra_off + E1 * 8U].ReinterpretCast<int64_t>();
    auto c_val0_t    = ub[c_val0_off].ReinterpretCast<float>();
    auto c_val1_t    = ub[c_val1_off].ReinterpretCast<float>();
    auto row_grid_t  = ub[row_grid_off].ReinterpretCast<int32_t>();
    auto col_grid_t  = ub[col_grid_off].ReinterpretCast<int32_t>();
    auto neg1_t      = ub[neg1_off].ReinterpretCast<int32_t>();
    auto zero_t      = ub[zero_off].ReinterpretCast<int32_t>();
    auto k_lut_t     = ub[k_lut_off].ReinterpretCast<float>();
    auto b_compact_t = ub[b_compact_off].ReinterpretCast<float>();
    auto b_kn16_t    = ub[b_kn16_off].ReinterpretCast<int16_t>();
    auto a_rk16_t    = ub[a_rk16_off].ReinterpretCast<int16_t>();
    auto f32_rb_t    = ub[f32_rb_off].ReinterpretCast<float>();
    auto f32_cb_t    = ub[f32_cb_off].ReinterpretCast<float>();
    auto f32_ra_t    = ub[f32_ra_off].ReinterpretCast<float>();
    auto f32_ca_t    = ub[f32_ca_off].ReinterpretCast<float>();
    auto b_row_t     = ub[b_row_off].ReinterpretCast<uint32_t>();
    auto b_col_t     = ub[b_col_off].ReinterpretCast<uint32_t>();
    auto a_row_t     = ub[a_row_off].ReinterpretCast<uint32_t>();
    auto a_col_t     = ub[a_col_off].ReinterpretCast<uint32_t>();
    auto b_val_in_t  = ub[b_val_in_off].ReinterpretCast<float>();
    auto a_val_t     = ub[a_val_off].ReinterpretCast<float>();
    auto boff_t      = ub[boff_off].ReinterpretCast<uint32_t>();
    auto my_a_rk_t   = ub[my_a_rk_off].ReinterpretCast<uint32_t>();
    auto my_a_v_t    = ub[my_a_v_off].ReinterpretCast<float>();
    auto my_b_rk_t   = ub[my_b_rk_off].ReinterpretCast<uint32_t>();
    auto my_b_v_t    = ub[my_b_v_off].ReinterpretCast<float>();

    // 1. Staggered 2-way pure 32B-aligned GM->UB loads (halves L2 slice broadcast collision!)
    if ((core & 1U) == 0U) {
        DmaGmToUbSmall(reinterpret_cast<__ubuf__ int64_t*>(raw_rb_t.GetPhyAddr()), rowB_gm, E2 * 16U);
        DmaGmToUbSmall(reinterpret_cast<__ubuf__ int64_t*>(raw_ra_t.GetPhyAddr()), rowA_gm, E1 * 16U);
        DmaGmToUbSmall(reinterpret_cast<__ubuf__ int32_t*>(ub[IS_FP32 ? b_val_in_off : raw_vb_h_off].GetPhyAddr()),
            reinterpret_cast<__gm__ const int32_t*>(valB_gm),
            AlignUp32Small(E2 * static_cast<uint32_t>(sizeof(DT_VALUEA))));
        DmaGmToUbSmall(reinterpret_cast<__ubuf__ int32_t*>(ub[IS_FP32 ? a_val_off : raw_va_h_off].GetPhyAddr()),
            reinterpret_cast<__gm__ const int32_t*>(valA_gm),
            AlignUp32Small(E1 * static_cast<uint32_t>(sizeof(DT_VALUEA))));
    } else {
        DmaGmToUbSmall(reinterpret_cast<__ubuf__ int64_t*>(raw_ra_t.GetPhyAddr()), rowA_gm, E1 * 16U);
        DmaGmToUbSmall(reinterpret_cast<__ubuf__ int64_t*>(raw_rb_t.GetPhyAddr()), rowB_gm, E2 * 16U);
        DmaGmToUbSmall(reinterpret_cast<__ubuf__ int32_t*>(ub[IS_FP32 ? a_val_off : raw_va_h_off].GetPhyAddr()),
            reinterpret_cast<__gm__ const int32_t*>(valA_gm),
            AlignUp32Small(E1 * static_cast<uint32_t>(sizeof(DT_VALUEA))));
        DmaGmToUbSmall(reinterpret_cast<__ubuf__ int32_t*>(ub[IS_FP32 ? b_val_in_off : raw_vb_h_off].GetPhyAddr()),
            reinterpret_cast<__gm__ const int32_t*>(valB_gm),
            AlignUp32Small(E2 * static_cast<uint32_t>(sizeof(DT_VALUEA))));
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    // Overlapped behind MTE2 (0 us!): init UB bufs + grids + ONLY 1.0 KB stack (b_mask[65] + c_mask[65])!
    AscendC::Duplicate(k_lut_t, 0.0f, 72);
    AscendC::Duplicate(b_compact_t, 0.0f, 1024);
    AscendC::Duplicate(c_val0_t, 0.0f, 256);
    AscendC::Duplicate(c_val1_t, 0.0f, 256);
    AscendC::Duplicate(neg1_t, static_cast<int32_t>(-1), 512);
    AscendC::Duplicate(zero_t, 0, 256);
    AscendC::Duplicate(row_grid_t[0],   static_cast<int32_t>(my_r0),      64);
    AscendC::Duplicate(row_grid_t[64],  static_cast<int32_t>(my_r0 + 1U), 64);
    AscendC::Duplicate(row_grid_t[128], static_cast<int32_t>(my_r0 + 2U), 64);
    AscendC::Duplicate(row_grid_t[192], static_cast<int32_t>(my_r0 + 3U), 64);
    {
        auto* seed64 = reinterpret_cast<__ubuf__ uint64_t*>(col_grid_t.GetPhyAddr());
        for (uint32_t i = 0U; i < 4U; ++i) {
            seed64[i] = (static_cast<uint64_t>(2U * i + 1U) << 32U) | (2U * i);
        }
    }
    uint64_t b_mask[65];
    uint64_t c_mask[65];
    for (uint32_t i = 0U; i <= 64U; ++i) {
        b_mask[i] = 0ULL;
        c_mask[i] = 0ULL;
    }
    SyncPipeSmall<AscendC::HardEvent::S_V>();
    AscendC::Adds(col_grid_t[8], col_grid_t[0], 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(col_grid_t[16], col_grid_t[0], 16, 16);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(col_grid_t[32], col_grid_t[0], 32, 32);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(col_grid_t[64],  col_grid_t[0], 0, 64);
    AscendC::Adds(col_grid_t[128], col_grid_t[0], 0, 64);
    AscendC::Adds(col_grid_t[192], col_grid_t[0], 0, 64);

    // 2. PIPE_V: build sentinel-clamped b_kn16 (4096=trash) & a_rk16 (8256=trash) + my_a (~12 hits) + B boff!
    const float f_K = static_cast<float>(static_cast<int32_t>(K));
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    auto br_i32 = b_row_t.ReinterpretCast<int32_t>();
    auto bc_i32 = b_col_t.ReinterpretCast<int32_t>();
    auto ar_i32 = a_row_t.ReinterpretCast<int32_t>();
    auto ac_i32 = a_col_t.ReinterpretCast<int32_t>();
    auto bo_i32 = boff_t.ReinterpretCast<int32_t>();
    AscendC::Cast(f32_rb_t, raw_rb_t, AscendC::RoundMode::CAST_RINT, static_cast<int32_t>(E2));
    AscendC::Cast(f32_cb_t, raw_cb_t, AscendC::RoundMode::CAST_RINT, static_cast<int32_t>(E2));
    AscendC::Cast(f32_ra_t, raw_ra_t, AscendC::RoundMode::CAST_RINT, static_cast<int32_t>(E1));
    AscendC::Cast(f32_ca_t, raw_ca_t, AscendC::RoundMode::CAST_RINT, static_cast<int32_t>(E1));
    AscendC::Cast(br_i32, raw_rb_t, AscendC::RoundMode::CAST_NONE, e2_al8);
    AscendC::Cast(bc_i32, raw_cb_t, AscendC::RoundMode::CAST_NONE, e2_al8);
    AscendC::Cast(ar_i32, raw_ra_t, AscendC::RoundMode::CAST_NONE, e1_al8);
    AscendC::Cast(ac_i32, raw_ca_t, AscendC::RoundMode::CAST_NONE, e1_al8);
    if constexpr (!IS_FP32) {
        AscendC::Cast(b_val_in_t, ub[raw_vb_h_off].ReinterpretCast<half>(), AscendC::RoundMode::CAST_NONE, e2_al16);
        AscendC::Cast(a_val_t, ub[raw_va_h_off].ReinterpretCast<half>(), AscendC::RoundMode::CAST_NONE, e1_al16);
    }
    AscendC::PipeBarrier<PIPE_V>();

    // Valid B mask -> b_kn16 = valid ? (k*64 + n) : 4096 (k=64, n=0)
    auto m0_u8  = ub[m0_off].ReinterpretCast<uint8_t>();
    auto m1_u8  = ub[m1_off].ReinterpretCast<uint8_t>();
    auto m2_u8  = ub[m2_off].ReinterpretCast<uint8_t>();
    auto m0_u16 = ub[m0_off].ReinterpretCast<uint16_t>();
    auto m1_u16 = ub[m1_off].ReinterpretCast<uint16_t>();
    auto m2_u16 = ub[m2_off].ReinterpretCast<uint16_t>();
    AscendC::CompareScalar(m0_u8, f32_rb_t, 0.0f, AscendC::CMPMODE::GE, e2_al64);
    AscendC::CompareScalar(m1_u8, f32_rb_t, f_K, AscendC::CMPMODE::LT, e2_al64);
    AscendC::Muls(f32_rb_t, f32_rb_t, 64.0f, static_cast<int32_t>(e2_al64));
    AscendC::Maxs(bo_i32, br_i32, 0, static_cast<int32_t>(e2_al64));
    AscendC::Maxs(bc_i32, bc_i32, static_cast<int32_t>(-1), static_cast<int32_t>(e2_al64));
    AscendC::Maxs(br_i32, br_i32, static_cast<int32_t>(-1), static_cast<int32_t>(e2_al64));
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::And(m0_u16, m0_u16, m1_u16, static_cast<int32_t>(e2_al64 >> 4U));
    AscendC::CompareScalar(m1_u8, f32_cb_t, 0.0f, AscendC::CMPMODE::GE, e2_al64);
    AscendC::CompareScalar(m2_u8, f32_cb_t, 64.0f, AscendC::CMPMODE::LT, e2_al64);
    AscendC::Add(f32_rb_t, f32_rb_t, f32_cb_t, static_cast<int32_t>(e2_al64));
    AscendC::Mins(bo_i32, bo_i32, 64, static_cast<int32_t>(e2_al64));
    AscendC::Mins(bc_i32, bc_i32, 65535, static_cast<int32_t>(e2_al64));
    AscendC::Mins(br_i32, br_i32, 32767, static_cast<int32_t>(e2_al64));
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::And(m1_u16, m1_u16, m2_u16, static_cast<int32_t>(e2_al64 >> 4U));
    AscendC::ShiftLeft(boff_t, boff_t, 2U, static_cast<int32_t>(e2_al64));
    AscendC::ShiftLeft(b_row_t, b_row_t, 16U, static_cast<int32_t>(e2_al64));
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::And(m0_u16, m0_u16, m1_u16, static_cast<int32_t>(e2_al64 >> 4U));
    AscendC::Add(br_i32, br_i32, bc_i32, static_cast<int32_t>(e2_al64));
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Select(f32_rb_t, m0_u8, f32_rb_t, 4096.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, e2_al64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(bc_i32, f32_rb_t, AscendC::RoundMode::CAST_RINT, e2_al64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(b_kn16_t, bc_i32, AscendC::RoundMode::CAST_NONE, e2_al64);

    // Valid A mask -> a_rk16 = valid ? (r*128 + k) : 8256 (r=64, k=64) AND my_a (~12 hits)!
    AscendC::CompareScalar(m0_u8, f32_ra_t, 0.0f, AscendC::CMPMODE::GE, e1_al64);
    AscendC::CompareScalar(m1_u8, f32_ra_t, 64.0f, AscendC::CMPMODE::LT, e1_al64);
    AscendC::CompareScalar(m2_u8, f32_ra_t, static_cast<float>(static_cast<int32_t>(my_r0)), AscendC::CMPMODE::GE, e1_al64);
    if (my_r0 != 0U) {
        AscendC::Adds(ar_i32, ar_i32, -static_cast<int32_t>(my_r0), static_cast<int32_t>(e1_al64));
    }
    AscendC::Maxs(ac_i32, ac_i32, static_cast<int32_t>(-1), static_cast<int32_t>(e1_al64));
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::And(m0_u16, m0_u16, m1_u16, static_cast<int32_t>(e1_al64 >> 4U));
    AscendC::CompareScalar(m1_u8, f32_ra_t, static_cast<float>(static_cast<int32_t>(my_r1)), AscendC::CMPMODE::LT, e1_al64);
    AscendC::Muls(f32_ra_t, f32_ra_t, 128.0f, static_cast<int32_t>(e1_al64));
    AscendC::Mins(ac_i32, ac_i32, 65535, static_cast<int32_t>(e1_al64));
    AscendC::ShiftLeft(a_row_t, a_row_t, 16U, static_cast<int32_t>(e1_al64));
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::And(m2_u16, m2_u16, m1_u16, static_cast<int32_t>(e1_al64 >> 4U));  // m2 = my_r0 <= r < my_r1!
    AscendC::CompareScalar(m1_u8, f32_ca_t, 0.0f, AscendC::CMPMODE::GE, e1_al64);
    AscendC::Add(f32_ra_t, f32_ra_t, f32_ca_t, static_cast<int32_t>(e1_al64));
    AscendC::Add(ar_i32, ar_i32, ac_i32, static_cast<int32_t>(e1_al64));
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::And(m0_u16, m0_u16, m1_u16, static_cast<int32_t>(e1_al64 >> 4U));
    AscendC::CompareScalar(m1_u8, f32_ca_t, f_K, AscendC::CMPMODE::LT, e1_al64);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::And(m0_u16, m0_u16, m1_u16, static_cast<int32_t>(e1_al64 >> 4U));  // m0 = valid A
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::And(m2_u16, m2_u16, m0_u16, static_cast<int32_t>(e1_al64 >> 4U));  // m2 = valid A in my 4 rows
    AscendC::Select(f32_ra_t, m0_u8, f32_ra_t, 8256.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, e1_al64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(ac_i32, f32_ra_t, AscendC::RoundMode::CAST_RINT, e1_al64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(a_rk16_t, ac_i32, AscendC::RoundMode::CAST_NONE, e1_al64);
    GatherMaskPairSmall(my_a_rk_t, a_row_t, my_a_v_t, a_val_t, ub[m2_off].ReinterpretCast<uint32_t>(), E1);
    SyncPipeSmall<AscendC::HardEvent::V_S>();
    const uint32_t my_e1 = static_cast<uint32_t>(AscendC::GetGatherMaskRemainCount());

    // 3. 100% BRANCHLESS 4-quad-pipelined Loop 1 (b_mask) & Loop 2 (c_mask) + 64 Popcnt64!
    const auto* __restrict__ b_kn64_p = reinterpret_cast<const __ubuf__ uint64_t*>(b_kn16_t.GetPhyAddr());
    const uint32_t b_quads = E2 >> 2U;
    {
        uint32_t q = 0U;
        for (; q + 3U < b_quads; q += 4U) {
            const uint64_t w0 = b_kn64_p[q], w1 = b_kn64_p[q + 1U], w2 = b_kn64_p[q + 2U], w3 = b_kn64_p[q + 3U];
            uint32_t p;
            p = static_cast<uint32_t>(w0 & 0xFFFFULL);        b_mask[p >> 6U] |= (1ULL << (p & 63U));
            p = static_cast<uint32_t>((w0 >> 16U) & 0xFFFFULL); b_mask[p >> 6U] |= (1ULL << (p & 63U));
            p = static_cast<uint32_t>((w0 >> 32U) & 0xFFFFULL); b_mask[p >> 6U] |= (1ULL << (p & 63U));
            p = static_cast<uint32_t>(w0 >> 48U);             b_mask[p >> 6U] |= (1ULL << (p & 63U));
            p = static_cast<uint32_t>(w1 & 0xFFFFULL);        b_mask[p >> 6U] |= (1ULL << (p & 63U));
            p = static_cast<uint32_t>((w1 >> 16U) & 0xFFFFULL); b_mask[p >> 6U] |= (1ULL << (p & 63U));
            p = static_cast<uint32_t>((w1 >> 32U) & 0xFFFFULL); b_mask[p >> 6U] |= (1ULL << (p & 63U));
            p = static_cast<uint32_t>(w1 >> 48U);             b_mask[p >> 6U] |= (1ULL << (p & 63U));
            p = static_cast<uint32_t>(w2 & 0xFFFFULL);        b_mask[p >> 6U] |= (1ULL << (p & 63U));
            p = static_cast<uint32_t>((w2 >> 16U) & 0xFFFFULL); b_mask[p >> 6U] |= (1ULL << (p & 63U));
            p = static_cast<uint32_t>((w2 >> 32U) & 0xFFFFULL); b_mask[p >> 6U] |= (1ULL << (p & 63U));
            p = static_cast<uint32_t>(w2 >> 48U);             b_mask[p >> 6U] |= (1ULL << (p & 63U));
            p = static_cast<uint32_t>(w3 & 0xFFFFULL);        b_mask[p >> 6U] |= (1ULL << (p & 63U));
            p = static_cast<uint32_t>((w3 >> 16U) & 0xFFFFULL); b_mask[p >> 6U] |= (1ULL << (p & 63U));
            p = static_cast<uint32_t>((w3 >> 32U) & 0xFFFFULL); b_mask[p >> 6U] |= (1ULL << (p & 63U));
            p = static_cast<uint32_t>(w3 >> 48U);             b_mask[p >> 6U] |= (1ULL << (p & 63U));
        }
        for (; q < b_quads; ++q) {
            const uint64_t w0 = b_kn64_p[q];
            uint32_t p;
            p = static_cast<uint32_t>(w0 & 0xFFFFULL);        b_mask[p >> 6U] |= (1ULL << (p & 63U));
            p = static_cast<uint32_t>((w0 >> 16U) & 0xFFFFULL); b_mask[p >> 6U] |= (1ULL << (p & 63U));
            p = static_cast<uint32_t>((w0 >> 32U) & 0xFFFFULL); b_mask[p >> 6U] |= (1ULL << (p & 63U));
            p = static_cast<uint32_t>(w0 >> 48U);             b_mask[p >> 6U] |= (1ULL << (p & 63U));
        }
    }
    b_mask[64] = 0ULL;

    const auto* __restrict__ a_rk64_p = reinterpret_cast<const __ubuf__ uint64_t*>(a_rk16_t.GetPhyAddr());
    const uint32_t a_quads = E1 >> 2U;
    {
        uint32_t q = 0U;
        for (; q + 3U < a_quads; q += 4U) {
            const uint64_t w0 = a_rk64_p[q], w1 = a_rk64_p[q + 1U], w2 = a_rk64_p[q + 2U], w3 = a_rk64_p[q + 3U];
            uint32_t p;
            p = static_cast<uint32_t>(w0 & 0xFFFFULL);        c_mask[p >> 7U] |= b_mask[p & 127U];
            p = static_cast<uint32_t>((w0 >> 16U) & 0xFFFFULL); c_mask[p >> 7U] |= b_mask[p & 127U];
            p = static_cast<uint32_t>((w0 >> 32U) & 0xFFFFULL); c_mask[p >> 7U] |= b_mask[p & 127U];
            p = static_cast<uint32_t>(w0 >> 48U);             c_mask[p >> 7U] |= b_mask[p & 127U];
            p = static_cast<uint32_t>(w1 & 0xFFFFULL);        c_mask[p >> 7U] |= b_mask[p & 127U];
            p = static_cast<uint32_t>((w1 >> 16U) & 0xFFFFULL); c_mask[p >> 7U] |= b_mask[p & 127U];
            p = static_cast<uint32_t>((w1 >> 32U) & 0xFFFFULL); c_mask[p >> 7U] |= b_mask[p & 127U];
            p = static_cast<uint32_t>(w1 >> 48U);             c_mask[p >> 7U] |= b_mask[p & 127U];
            p = static_cast<uint32_t>(w2 & 0xFFFFULL);        c_mask[p >> 7U] |= b_mask[p & 127U];
            p = static_cast<uint32_t>((w2 >> 16U) & 0xFFFFULL); c_mask[p >> 7U] |= b_mask[p & 127U];
            p = static_cast<uint32_t>((w2 >> 32U) & 0xFFFFULL); c_mask[p >> 7U] |= b_mask[p & 127U];
            p = static_cast<uint32_t>(w2 >> 48U);             c_mask[p >> 7U] |= b_mask[p & 127U];
            p = static_cast<uint32_t>(w3 & 0xFFFFULL);        c_mask[p >> 7U] |= b_mask[p & 127U];
            p = static_cast<uint32_t>((w3 >> 16U) & 0xFFFFULL); c_mask[p >> 7U] |= b_mask[p & 127U];
            p = static_cast<uint32_t>((w3 >> 32U) & 0xFFFFULL); c_mask[p >> 7U] |= b_mask[p & 127U];
            p = static_cast<uint32_t>(w3 >> 48U);             c_mask[p >> 7U] |= b_mask[p & 127U];
        }
        for (; q < a_quads; ++q) {
            const uint64_t w0 = a_rk64_p[q];
            uint32_t p;
            p = static_cast<uint32_t>(w0 & 0xFFFFULL);        c_mask[p >> 7U] |= b_mask[p & 127U];
            p = static_cast<uint32_t>((w0 >> 16U) & 0xFFFFULL); c_mask[p >> 7U] |= b_mask[p & 127U];
            p = static_cast<uint32_t>((w0 >> 32U) & 0xFFFFULL); c_mask[p >> 7U] |= b_mask[p & 127U];
            p = static_cast<uint32_t>(w0 >> 48U);             c_mask[p >> 7U] |= b_mask[p & 127U];
        }
    }

    uint32_t my_off = 0U, my_cnt = 0U, total_e3 = 0U;
    for (uint32_t r = 0U; r < my_r0; ++r) my_off += Popcnt64Small(c_mask[r]);
    for (uint32_t r = my_r0; r < my_r1; ++r) my_cnt += Popcnt64Small(c_mask[r]);
    total_e3 = my_off + my_cnt;
    for (uint32_t r = my_r1; r < 64U; ++r) total_e3 += Popcnt64Small(c_mask[r]);

    // 4. ONLY if my_cnt > 0: k_lut Gather (~12 A + ~37 B) + vaxpy + 256-slot GatherMask + direct Store!
    if (my_cnt > 0U && my_e1 > 0U) {
        uint8_t k_slot[64];
        uint64_t active_k = 0ULL;
        uint32_t num_ak = 0U;
        auto* __restrict__ k_lut_u32_p = reinterpret_cast<__ubuf__ uint32_t*>(k_lut_t.GetPhyAddr());
        const auto* __restrict__ my_ark64_p = reinterpret_cast<const __ubuf__ uint64_t*>(my_a_rk_t.GetPhyAddr());
        const uint32_t a_pairs = my_e1 >> 1U;
        for (uint32_t p = 0U; p < a_pairs; ++p) {
            const uint64_t rkw = my_ark64_p[p];
            const uint32_t k0 = static_cast<uint32_t>(rkw) & 0xFFFFU;
            const uint32_t k1 = static_cast<uint32_t>(rkw >> 32U) & 0xFFFFU;
            if (k0 < K && ((active_k >> k0) & 1ULL) == 0ULL) {
                active_k |= (1ULL << k0);
                k_lut_u32_p[k0] = 0x3F800000U;
                k_slot[k0] = static_cast<uint8_t>(num_ak);
                b_mask[num_ak++] = 0ULL;  // reuse dead b_mask as first-write seen mask!
            }
            if (k1 < K && ((active_k >> k1) & 1ULL) == 0ULL) {
                active_k |= (1ULL << k1);
                k_lut_u32_p[k1] = 0x3F800000U;
                k_slot[k1] = static_cast<uint8_t>(num_ak);
                b_mask[num_ak++] = 0ULL;
            }
        }
        if ((my_e1 & 1U) != 0U) {
            const uint32_t k0 = reinterpret_cast<const __ubuf__ uint32_t*>(my_a_rk_t.GetPhyAddr())[my_e1 - 1U] & 0xFFFFU;
            if (k0 < K && ((active_k >> k0) & 1ULL) == 0ULL) {
                active_k |= (1ULL << k0);
                k_lut_u32_p[k0] = 0x3F800000U;
                k_slot[k0] = static_cast<uint8_t>(num_ak);
                b_mask[num_ak++] = 0ULL;
            }
        }

        SyncPipeSmall<AscendC::HardEvent::S_V>();
        if (__builtin_expect(num_ak > 16U, 0)) {
            AscendC::Duplicate(b_compact_t[1024], 0.0f, static_cast<int32_t>((num_ak - 16U) * 64U));
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Gather(f32_rb_t.ReinterpretCast<uint32_t>(), k_lut_t.ReinterpretCast<uint32_t>(),
            boff_t, 0U, e2_al64);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::CompareScalar(m0_u8, f32_rb_t, 0.5f, AscendC::CMPMODE::GT, e2_al64);
        AscendC::PipeBarrier<PIPE_V>();
        GatherMaskPairSmall(my_b_rk_t, b_row_t, my_b_v_t, b_val_in_t,
            ub[m0_off].ReinterpretCast<uint32_t>(), E2);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        const uint32_t my_e2 = static_cast<uint32_t>(AscendC::GetGatherMaskRemainCount());

        if (my_e2 > 0U) {
            auto* __restrict__ b_comp_u32_p = reinterpret_cast<__ubuf__ uint32_t*>(b_compact_t.GetPhyAddr());
            constexpr uint32_t DUP_CAP = 32U;
            uint16_t dup_idx[DUP_CAP];
            uint32_t dup_val[DUP_CAP];
            uint32_t num_dups = 0U;
            auto dup_a_t = ub[dup_a_off].ReinterpretCast<float>();
            auto dup_b_t = ub[dup_b_off].ReinterpretCast<float>();
            const auto* __restrict__ b_rk64_p = reinterpret_cast<const __ubuf__ uint64_t*>(my_b_rk_t.GetPhyAddr());
            const auto* __restrict__ b_v64_p  = reinterpret_cast<const __ubuf__ uint64_t*>(my_b_v_t.GetPhyAddr());
            const uint32_t b_pairs = my_e2 >> 1U;
            for (uint32_t p = 0U; p < b_pairs; ++p) {
                const uint64_t rk = b_rk64_p[p];
                const uint64_t v = b_v64_p[p];
                Par16ScatterBOne(static_cast<uint32_t>(rk), static_cast<uint32_t>(v),
                    K, k_slot, b_mask, b_comp_u32_p, dup_idx, dup_val, num_dups);
                Par16ScatterBOne(static_cast<uint32_t>(rk >> 32U), static_cast<uint32_t>(v >> 32U),
                    K, k_slot, b_mask, b_comp_u32_p, dup_idx, dup_val, num_dups);
                if (__builtin_expect(num_dups >= DUP_CAP - 2U, 0)) {
                    FlushBDupsVec(b_comp_u32_p, dup_a_t, dup_b_t, dup_idx, dup_val, num_dups);
                    num_dups = 0U;
                }
            }
            if ((my_e2 & 1U) != 0U) {
                const uint32_t rk = reinterpret_cast<const __ubuf__ uint32_t*>(my_b_rk_t.GetPhyAddr())[my_e2 - 1U];
                const uint32_t v  = reinterpret_cast<const __ubuf__ uint32_t*>(my_b_v_t.GetPhyAddr())[my_e2 - 1U];
                Par16ScatterBOne(rk, v, K, k_slot, b_mask, b_comp_u32_p, dup_idx, dup_val, num_dups);
            }
            if (__builtin_expect(num_dups > 0U, 0)) {
                FlushBDupsVec(b_comp_u32_p, dup_a_t, dup_b_t, dup_idx, dup_val, num_dups);
            }

            SyncPipeSmall<AscendC::HardEvent::S_V>();
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            auto* __restrict__ c0_p = reinterpret_cast<__ubuf__ float*>(c_val0_t.GetPhyAddr());
            auto* __restrict__ c1_p = reinterpret_cast<__ubuf__ float*>(c_val1_t.GetPhyAddr());
            auto* __restrict__ bc_p = reinterpret_cast<__ubuf__ float*>(b_compact_t.GetPhyAddr());
            const auto* __restrict__ a_v64_p = reinterpret_cast<const __ubuf__ uint64_t*>(my_a_v_t.GetPhyAddr());
            uint32_t dirty0 = 0U, dirty1 = 0U;
            uint64_t dummy_cm[4] = {0ULL, 0ULL, 0ULL, 0ULL};
            for (uint32_t p = 0U; p < a_pairs; ++p) {
                const uint64_t rkw = my_ark64_p[p];
                const uint64_t vw  = a_v64_p[p];
                Par16AccumOne(static_cast<uint32_t>(rkw), static_cast<uint32_t>(vw),
                    K, k_slot, b_mask, dummy_cm, c0_p, c1_p, bc_p, dirty0, dirty1);
                Par16AccumOne(static_cast<uint32_t>(rkw >> 32U), static_cast<uint32_t>(vw >> 32U),
                    K, k_slot, b_mask, dummy_cm, c0_p, c1_p, bc_p, dirty0, dirty1);
            }
            if ((my_e1 & 1U) != 0U) {
                const uint32_t rk = reinterpret_cast<const __ubuf__ uint32_t*>(my_a_rk_t.GetPhyAddr())[my_e1 - 1U];
                const uint32_t v  = reinterpret_cast<const __ubuf__ uint32_t*>(my_a_v_t.GetPhyAddr())[my_e1 - 1U];
                Par16AccumOne(rk, v, K, k_slot, b_mask, dummy_cm, c0_p, c1_p, bc_p, dirty0, dirty1);
            }
            AscendC::ResetMask();
        }

        auto* __restrict__ cm_ub_p = reinterpret_cast<__ubuf__ uint64_t*>(ub[c_mask_off].GetPhyAddr());
        cm_ub_p[0] = c_mask[my_r0];
        cm_ub_p[1] = c_mask[my_r0 + 1U];
        cm_ub_p[2] = c_mask[my_r0 + 2U];
        cm_ub_p[3] = c_mask[my_r0 + 3U];
        SyncPipeSmall<AscendC::HardEvent::S_V>();
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(c_val0_t, c_val0_t, c_val1_t, 256);
        AscendC::PipeBarrier<PIPE_V>();

        auto comp_v_t = ub[comp_v_off].ReinterpretCast<float>();
        auto comp_r_t = ub[comp_r_off].ReinterpretCast<int32_t>();
        auto comp_c_t = ub[comp_c_off].ReinterpretCast<int32_t>();
        GatherMaskTripleSmall(comp_v_t, c_val0_t, comp_r_t, row_grid_t, comp_c_t, col_grid_t,
            ub[c_mask_off].ReinterpretCast<uint32_t>(), 256U);
        AscendC::PipeBarrier<PIPE_V>();

        auto out_r_t = ub[out_r_off].ReinterpretCast<int64_t>();
        auto out_c_t = ub[out_c_off].ReinterpretCast<int64_t>();
        const uint32_t cnt_al8 = AlignUpSmall(my_cnt, 8U);
        AscendC::Cast(out_r_t, comp_r_t, AscendC::RoundMode::CAST_NONE, cnt_al8);
        AscendC::Cast(out_c_t, comp_c_t, AscendC::RoundMode::CAST_NONE, cnt_al8);
        if constexpr (!IS_FP32) {
            AscendC::Cast(ub[out_v_off].ReinterpretCast<half>(), comp_v_t,
                AscendC::RoundMode::CAST_RINT, AlignUpSmall(my_cnt, 16U));
        }
        SyncPipeSmall<AscendC::HardEvent::V_MTE3>();

        StoreGmRawSmall(out_row_gm + my_off, reinterpret_cast<__ubuf__ const int64_t*>(out_r_t.GetPhyAddr()), my_cnt);
        StoreGmRawSmall(out_col_gm + my_off, reinterpret_cast<__ubuf__ const int64_t*>(out_c_t.GetPhyAddr()), my_cnt);
        if constexpr (IS_FP32) {
            StoreGmRawSmall(reinterpret_cast<__gm__ float*>(out_val_gm) + my_off,
                reinterpret_cast<__ubuf__ const float*>(comp_v_t.GetPhyAddr()), my_cnt);
        } else {
            StoreGmRawSmall(reinterpret_cast<__gm__ half*>(out_val_gm) + my_off,
                reinterpret_cast<__ubuf__ const half*>(ub[out_v_off].GetPhyAddr()), my_cnt);
        }
    } else {
        SyncPipeSmall<AscendC::HardEvent::V_MTE3>();
    }

    // 5. 16-Core 32B-Aligned Parallel Tail Fill [total_e3 .. 4096)
    if (total_e3 < 4096U) {
        const uint32_t tail_al16 = AlignUpSmall(total_e3, 16U);
        auto* neg1_p = reinterpret_cast<__ubuf__ const int64_t*>(neg1_t.GetPhyAddr());
        auto* zero_p = reinterpret_cast<__ubuf__ const DT_VALUEA*>(zero_t.GetPhyAddr());
        if (core == 0U && tail_al16 > total_e3) {
            const uint32_t hcnt = tail_al16 - total_e3;
            StoreGmRawSmall(out_row_gm + total_e3, neg1_p, hcnt);
            StoreGmRawSmall(out_col_gm + total_e3, neg1_p, hcnt);
            StoreGmRawSmall(out_val_gm + total_e3, zero_p, hcnt);
        }
        if (tail_al16 < 4096U) {
            const uint32_t nblk = (4096U - tail_al16) >> 4U;
            const uint32_t b0 = (nblk * core) >> 4U;
            const uint32_t b1 = (nblk * (core + 1U)) >> 4U;
            if (b1 > b0) {
                const uint32_t lo = tail_al16 + (b0 << 4U);
                const uint32_t cnt = (b1 - b0) << 4U;
                DmaUbToGmSmall(out_row_gm + lo, neg1_p, cnt * 8U);
                DmaUbToGmSmall(out_col_gm + lo, neg1_p, cnt * 8U);
                DmaUbToGmSmall(out_val_gm + lo, zero_p, cnt * static_cast<uint32_t>(sizeof(DT_VALUEA)));
            }
        }
    }
    SyncPipeSmall<AscendC::HardEvent::MTE3_S>();
}

// =========================================================================
// 2. 8-Core MIX_AIV_1_0 Pure-DMA + k_lut + 75% Parallel Pre-Fill 1-Barrier Kernel (C1/C7)
//    - 8 AIVs (minimal 8-core barrier, ZERO AIC, ONLY 768B stack!)
//    - 100% pure copy_gm_to_ubuf / copy_ubuf_to_gm (ZERO align_b16 / DataCopyPad mode-switch!)
//    - Packed a_rk32 -> GatherMaskPair (2 arrays instead of 3!) + PIPE_V k_lut B-filter
//    - Core 1..6 pre-fill 75% of indexC ([1024..4096)) overlapped behind Stage 1 MTE2!
//    - Stage 1 parallel FP16 Cast -> Core 0 loads 8KB & writes ONLY 24KB (32KB FP32)!
// =========================================================================
template <typename DT_VALUEA>
__aicore__ inline void ProcessSmall64Par4(
    const AscendC::LocalTensor<uint8_t>& ub,
    uint32_t core,
    uint32_t cores,
    uint32_t M, uint32_t K, uint32_t N,
    uint32_t E1, uint32_t E2, uint32_t U,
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
    (void)M;
    (void)N;
    (void)U;
    (void)colA_gm;
    (void)colB_gm;
    (void)out_col_gm;
    if (core >= cores) {
        return;
    }
    constexpr bool IS_FP32 = (sizeof(DT_VALUEA) == sizeof(float));
    const uint32_t my_rows = 64U / cores;     // 8 (8c)
    const uint32_t my_slots = my_rows * 64U;  // 512 (8c)
    const uint32_t r0 = core * my_rows;
    const uint32_t r1 = r0 + my_rows;

    const uint32_t e1_al64 = AlignUpSmall(MaxU32Small(E1, 1U), 64U);
    const uint32_t e2_al64 = AlignUpSmall(MaxU32Small(E2, 1U), 64U);
    const uint32_t e1_al16 = AlignUpSmall(MaxU32Small(E1, 1U), 16U);
    const uint32_t e2_al16 = AlignUpSmall(MaxU32Small(E2, 1U), 16U);
    const uint32_t e1_al8  = AlignUpSmall(MaxU32Small(E1, 1U), 8U);
    const uint32_t e2_al8  = AlignUpSmall(MaxU32Small(E2, 1U), 8U);

    // Stage 1 UB layout: c_val0 [0..2KB), c_mask [2KB..2.125KB), c_val_h [2.125KB..3.125KB) << 32KB Core-0 Stage 2!
    uint32_t off = 0U;
    const uint32_t c_val0_off    = off; off += 4096U;
    const uint32_t c_mask_off    = off; off += 128U;
    const uint32_t c_val_h_off   = off; off += 2048U;
    const uint32_t c_val1_off    = off; off += 4096U;
    const uint32_t pf_neg1_off   = off; off += 4096U;  // 512 int64 for Core 1..6 75% tail pre-fill!
    const uint32_t k_lut_off     = off; off += 320U;
    const uint32_t b_val_off     = off; off += AlignUp32Small(K * 64U * 4U);  // <= 16 KB
    const uint32_t raw_ra_off    = off; off += AlignUp32Small(e1_al64 * 16U);
    const uint32_t raw_rb_off    = off; off += AlignUp32Small(e2_al64 * 16U);
    const uint32_t a_val_off     = off; off += AlignUp32Small(e1_al64 * 4U);
    const uint32_t b_val_in_off  = off; off += AlignUp32Small(e2_al64 * 4U);
    const uint32_t raw_va_h_off  = off; off += AlignUp32Small(e1_al64 * 2U);
    const uint32_t raw_vb_h_off  = off; off += AlignUp32Small(e2_al64 * 2U);
    const uint32_t a_row_off     = off; off += AlignUp32Small(e1_al64 * 4U);
    const uint32_t a_col_off     = off; off += AlignUp32Small(e1_al64 * 4U);
    const uint32_t b_row_off     = off; off += AlignUp32Small(e2_al64 * 4U);
    const uint32_t b_col_off     = off; off += AlignUp32Small(e2_al64 * 4U);
    const uint32_t tmp_f_off     = off; off += AlignUp32Small(MaxU32Small(e1_al64, e2_al64) * 4U);
    const uint32_t boff_off      = off; off += AlignUp32Small(e2_al64 * 4U);
    const uint32_t m0_off        = off; off += 256U;
    const uint32_t m1_off        = off; off += 256U;
    const uint32_t my_a_rk_off   = off; off += AlignUp32Small(e1_al64 * 4U);
    const uint32_t my_a_v_off    = off; off += AlignUp32Small(e1_al64 * 4U);
    const uint32_t my_b_rk_off   = off; off += AlignUp32Small(e2_al64 * 4U);
    const uint32_t my_b_v_off    = off; off += AlignUp32Small(e2_al64 * 4U);
    const uint32_t dup_a_off     = off; off += 256U;
    const uint32_t dup_b_off     = off;

    auto raw_ra_t     = ub[raw_ra_off].ReinterpretCast<int64_t>();
    auto raw_ca_t     = ub[raw_ra_off + E1 * 8U].ReinterpretCast<int64_t>();
    auto raw_rb_t     = ub[raw_rb_off].ReinterpretCast<int64_t>();
    auto raw_cb_t     = ub[raw_rb_off + E2 * 8U].ReinterpretCast<int64_t>();
    auto c_val0_t     = ub[c_val0_off].ReinterpretCast<float>();
    auto c_val1_t     = ub[c_val1_off].ReinterpretCast<float>();
    auto c_val_h_t    = ub[c_val_h_off].ReinterpretCast<half>();
    auto c_mask_u32_t = ub[c_mask_off].ReinterpretCast<uint32_t>();
    auto k_lut_t      = ub[k_lut_off].ReinterpretCast<float>();
    auto b_val_t      = ub[b_val_off].ReinterpretCast<float>();
    auto b_row_t      = ub[b_row_off].ReinterpretCast<uint32_t>();
    auto b_col_t      = ub[b_col_off].ReinterpretCast<uint32_t>();
    auto b_val_in_t   = ub[b_val_in_off].ReinterpretCast<float>();
    auto a_row_t      = ub[a_row_off].ReinterpretCast<uint32_t>();
    auto a_col_t      = ub[a_col_off].ReinterpretCast<uint32_t>();
    auto a_val_t      = ub[a_val_off].ReinterpretCast<float>();
    auto tmp_f_t      = ub[tmp_f_off].ReinterpretCast<float>();
    auto boff_t       = ub[boff_off].ReinterpretCast<uint32_t>();
    auto my_a_rk_t    = ub[my_a_rk_off].ReinterpretCast<uint32_t>();
    auto my_a_v_t     = ub[my_a_v_off].ReinterpretCast<float>();
    auto my_b_rk_t    = ub[my_b_rk_off].ReinterpretCast<uint32_t>();
    auto my_b_v_t     = ub[my_b_v_off].ReinterpretCast<float>();

    // 1. 100% pure copy_gm_to_ubuf (ZERO DataCopyPad / align_b16 mode-switch!)
    DmaGmToUbSmall(reinterpret_cast<__ubuf__ int64_t*>(raw_ra_t.GetPhyAddr()), rowA_gm, E1 * 16U);
    const uint32_t va_bytes = E1 * static_cast<uint32_t>(sizeof(DT_VALUEA));
    const uint32_t va_al32  = va_bytes & ~31U;
    auto* va_dst_u8 = reinterpret_cast<__ubuf__ uint8_t*>(ub[IS_FP32 ? a_val_off : raw_va_h_off].GetPhyAddr());
    if (va_al32 > 0U) {
        DmaGmToUbSmall(reinterpret_cast<__ubuf__ int32_t*>(va_dst_u8),
            reinterpret_cast<__gm__ const int32_t*>(valA_gm), va_al32);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    DmaGmToUbSmall(reinterpret_cast<__ubuf__ int64_t*>(raw_rb_t.GetPhyAddr()), rowB_gm, E2 * 16U);
    const uint32_t vb_bytes = E2 * static_cast<uint32_t>(sizeof(DT_VALUEA));
    const uint32_t vb_al32  = vb_bytes & ~31U;
    auto* vb_dst_u8 = reinterpret_cast<__ubuf__ uint8_t*>(ub[IS_FP32 ? b_val_in_off : raw_vb_h_off].GetPhyAddr());
    if (vb_al32 > 0U) {
        DmaGmToUbSmall(reinterpret_cast<__ubuf__ int32_t*>(vb_dst_u8),
            reinterpret_cast<__gm__ const int32_t*>(valB_gm), vb_al32);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

    // Core 1..6: fire 75% indexC tail pre-fill [1024..4096) asynchronously behind MTE2 (0us critical path!)
    if (core >= 1U && core <= 6U) {
        const uint32_t pf_off = 1024U + (core - 1U) * 512U;
        AscendC::Duplicate(ub[pf_neg1_off].ReinterpretCast<int32_t>(), static_cast<int32_t>(-1), 1024);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
        auto* neg_p = reinterpret_cast<__ubuf__ const int64_t*>(ub[pf_neg1_off].GetPhyAddr());
        DmaUbToGmSmall(out_row_gm + pf_off, neg_p, 4096U);
        DmaUbToGmSmall(out_row_gm + 4096U + pf_off, neg_p, 4096U);
    }

    // Copy any <32B val tail (FP16 400B -> 2 u64 loads into disjoint 32B block!)
    const bool has_va_tail = (va_bytes > va_al32);
    const bool has_vb_tail = (vb_bytes > vb_al32);
    if (has_va_tail) {
        auto* dst64 = reinterpret_cast<__ubuf__ uint64_t*>(va_dst_u8 + va_al32);
        auto* src64 = reinterpret_cast<__gm__ const uint64_t*>(reinterpret_cast<__gm__ const uint8_t*>(valA_gm) + va_al32);
        const uint32_t nq = (va_bytes - va_al32) >> 3U;
        for (uint32_t i = 0U; i < nq; ++i) dst64[i] = src64[i];
    }
    if (has_vb_tail) {
        auto* dst64 = reinterpret_cast<__ubuf__ uint64_t*>(vb_dst_u8 + vb_al32);
        auto* src64 = reinterpret_cast<__gm__ const uint64_t*>(reinterpret_cast<__gm__ const uint8_t*>(valB_gm) + vb_al32);
        const uint32_t nq = (vb_bytes - vb_al32) >> 3U;
        for (uint32_t i = 0U; i < nq; ++i) dst64[i] = src64[i];
    }

    AscendC::Duplicate(k_lut_t, 0.0f, 72);
    AscendC::Duplicate(b_val_t, 0.0f, static_cast<int32_t>(K * 64U));
    AscendC::Duplicate(c_val0_t, 0.0f, static_cast<int32_t>(my_slots));
    AscendC::Duplicate(c_val1_t, 0.0f, static_cast<int32_t>(my_slots));

    uint64_t b_mask_s[64];
    uint64_t c_mask_s[8];
    for (uint32_t i = 0U; i < K; ++i) b_mask_s[i] = 0ULL;
    for (uint32_t i = 0U; i < my_rows; ++i) c_mask_s[i] = 0ULL;

    // 2. Filter A into packed a_rk32 + a_val (GatherMaskPair: 2 arrays instead of 3!)
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    if (has_va_tail) {
        SyncPipeSmall<AscendC::HardEvent::S_V>();
    }
    {
        auto ar_i32 = a_row_t.ReinterpretCast<int32_t>();
        auto ac_i32 = a_col_t.ReinterpretCast<int32_t>();
        AscendC::Cast(ar_i32, raw_ra_t, AscendC::RoundMode::CAST_NONE, e1_al8);
        AscendC::Cast(ac_i32, raw_ca_t, AscendC::RoundMode::CAST_NONE, e1_al8);
        AscendC::Cast(tmp_f_t, raw_ra_t, AscendC::RoundMode::CAST_RINT, static_cast<int32_t>(E1));
        if constexpr (!IS_FP32) {
            AscendC::Cast(a_val_t, ub[raw_va_h_off].ReinterpretCast<half>(), AscendC::RoundMode::CAST_NONE, e1_al16);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::CompareScalar(ub[m0_off].ReinterpretCast<uint8_t>(), tmp_f_t,
            static_cast<float>(static_cast<int32_t>(r0)), AscendC::CMPMODE::GE, e1_al64);
        AscendC::CompareScalar(ub[m1_off].ReinterpretCast<uint8_t>(), tmp_f_t,
            static_cast<float>(static_cast<int32_t>(r1)), AscendC::CMPMODE::LT, e1_al64);
        if (r0 != 0U) {
            AscendC::Adds(ar_i32, ar_i32, -static_cast<int32_t>(r0), static_cast<int32_t>(e1_al64));
        }
        AscendC::Maxs(ac_i32, ac_i32, static_cast<int32_t>(-1), static_cast<int32_t>(e1_al64));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::And(ub[m0_off].ReinterpretCast<uint16_t>(), ub[m0_off].ReinterpretCast<uint16_t>(),
            ub[m1_off].ReinterpretCast<uint16_t>(), static_cast<int32_t>(e1_al64 >> 4U));
        AscendC::Mins(ac_i32, ac_i32, 65535, static_cast<int32_t>(e1_al64));
        AscendC::ShiftLeft(a_row_t, a_row_t, 16U, static_cast<int32_t>(e1_al64));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(ar_i32, ar_i32, ac_i32, static_cast<int32_t>(e1_al64));
        AscendC::PipeBarrier<PIPE_V>();
        GatherMaskPairSmall(my_a_rk_t, a_row_t, my_a_v_t, a_val_t,
            ub[m0_off].ReinterpretCast<uint32_t>(), E1);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

    // Prep B overlapped behind A's V_S!
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
    if (has_vb_tail) {
        SyncPipeSmall<AscendC::HardEvent::S_V>();
    }
    {
        auto br_i32 = b_row_t.ReinterpretCast<int32_t>();
        auto bc_i32 = b_col_t.ReinterpretCast<int32_t>();
        auto bo_i32 = boff_t.ReinterpretCast<int32_t>();
        AscendC::Cast(br_i32, raw_rb_t, AscendC::RoundMode::CAST_NONE, e2_al8);
        AscendC::Cast(bc_i32, raw_cb_t, AscendC::RoundMode::CAST_NONE, e2_al8);
        if constexpr (!IS_FP32) {
            AscendC::Cast(b_val_in_t, ub[raw_vb_h_off].ReinterpretCast<half>(), AscendC::RoundMode::CAST_NONE, e2_al16);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(bo_i32, br_i32, 0, static_cast<int32_t>(e2_al64));
        AscendC::Maxs(bc_i32, bc_i32, static_cast<int32_t>(-1), static_cast<int32_t>(e2_al64));
        AscendC::Maxs(br_i32, br_i32, static_cast<int32_t>(-1), static_cast<int32_t>(e2_al64));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(bo_i32, bo_i32, 64, static_cast<int32_t>(e2_al64));
        AscendC::Mins(bc_i32, bc_i32, 65535, static_cast<int32_t>(e2_al64));
        AscendC::Mins(br_i32, br_i32, 32767, static_cast<int32_t>(e2_al64));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ShiftLeft(boff_t, boff_t, 2U, static_cast<int32_t>(e2_al64));
        AscendC::ShiftLeft(b_row_t, b_row_t, 16U, static_cast<int32_t>(e2_al64));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(br_i32, br_i32, bc_i32, static_cast<int32_t>(e2_al64));
    }

    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    const uint32_t my_e1 = static_cast<uint32_t>(AscendC::GetGatherMaskRemainCount());

    if (my_e1 > 0U) {
        auto* __restrict__ k_lut_u32_p = reinterpret_cast<__ubuf__ uint32_t*>(k_lut_t.GetPhyAddr());
        const auto* __restrict__ a_rk64_p = reinterpret_cast<const __ubuf__ uint64_t*>(my_a_rk_t.GetPhyAddr());
        const uint32_t a_pairs = my_e1 >> 1U;
        for (uint32_t p = 0U; p < a_pairs; ++p) {
            const uint64_t rkw = a_rk64_p[p];
            const uint32_t k0 = static_cast<uint32_t>(rkw) & 0xFFFFU;
            const uint32_t k1 = static_cast<uint32_t>(rkw >> 32U) & 0xFFFFU;
            if (k0 < K) k_lut_u32_p[k0] = 0x3F800000U;
            if (k1 < K) k_lut_u32_p[k1] = 0x3F800000U;
        }
        if ((my_e1 & 1U) != 0U) {
            const uint32_t k0 = reinterpret_cast<const __ubuf__ uint32_t*>(my_a_rk_t.GetPhyAddr())[my_e1 - 1U] & 0xFFFFU;
            if (k0 < K) k_lut_u32_p[k0] = 0x3F800000U;
        }
        SyncPipeSmall<AscendC::HardEvent::S_V>();
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Gather(tmp_f_t.ReinterpretCast<uint32_t>(), k_lut_t.ReinterpretCast<uint32_t>(),
            boff_t, 0U, e2_al64);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::CompareScalar(ub[m0_off].ReinterpretCast<uint8_t>(), tmp_f_t, 0.5f,
            AscendC::CMPMODE::GT, e2_al64);
        AscendC::PipeBarrier<PIPE_V>();
        GatherMaskPairSmall(my_b_rk_t, b_row_t, my_b_v_t, b_val_in_t,
            ub[m0_off].ReinterpretCast<uint32_t>(), E2);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        const uint32_t my_e2 = static_cast<uint32_t>(AscendC::GetGatherMaskRemainCount());

        if (my_e2 > 0U) {
            auto* __restrict__ b_val_u32_p = reinterpret_cast<__ubuf__ uint32_t*>(b_val_t.GetPhyAddr());
            constexpr uint32_t DUP_CAP = 32U;
            uint16_t dup_idx[DUP_CAP];
            uint32_t dup_val[DUP_CAP];
            uint32_t num_dups = 0U;
            auto dup_a_t = ub[dup_a_off].ReinterpretCast<float>();
            auto dup_b_t = ub[dup_b_off].ReinterpretCast<float>();
            const auto* __restrict__ b_rk64_p = reinterpret_cast<const __ubuf__ uint64_t*>(my_b_rk_t.GetPhyAddr());
            const auto* __restrict__ b_v64_p  = reinterpret_cast<const __ubuf__ uint64_t*>(my_b_v_t.GetPhyAddr());
            const uint32_t b_pairs = my_e2 >> 1U;
            for (uint32_t p = 0U; p < b_pairs; ++p) {
                const uint64_t rk = b_rk64_p[p];
                const uint64_t v = b_v64_p[p];
                BScatterPackedOne(static_cast<uint32_t>(rk), static_cast<uint32_t>(v),
                    K, 64U, b_mask_s, b_val_u32_p, dup_idx, dup_val, num_dups);
                BScatterPackedOne(static_cast<uint32_t>(rk >> 32U), static_cast<uint32_t>(v >> 32U),
                    K, 64U, b_mask_s, b_val_u32_p, dup_idx, dup_val, num_dups);
                if (num_dups >= DUP_CAP - 2U) {
                    FlushBDupsVec(b_val_u32_p, dup_a_t, dup_b_t, dup_idx, dup_val, num_dups);
                    num_dups = 0U;
                }
            }
            if ((my_e2 & 1U) != 0U) {
                const uint32_t rk = reinterpret_cast<const __ubuf__ uint32_t*>(my_b_rk_t.GetPhyAddr())[my_e2 - 1U];
                const uint32_t v = reinterpret_cast<const __ubuf__ uint32_t*>(my_b_v_t.GetPhyAddr())[my_e2 - 1U];
                BScatterPackedOne(rk, v, K, 64U, b_mask_s, b_val_u32_p, dup_idx, dup_val, num_dups);
            }
            if (num_dups > 0U) {
                FlushBDupsVec(b_val_u32_p, dup_a_t, dup_b_t, dup_idx, dup_val, num_dups);
            }

            SyncPipeSmall<AscendC::HardEvent::S_V>();
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            auto* __restrict__ c_val0_p = reinterpret_cast<__ubuf__ float*>(c_val0_t.GetPhyAddr());
            auto* __restrict__ c_val1_p = reinterpret_cast<__ubuf__ float*>(c_val1_t.GetPhyAddr());
            auto* __restrict__ b_val_p  = reinterpret_cast<__ubuf__ float*>(b_val_t.GetPhyAddr());
            const auto* __restrict__ a_v64_p = reinterpret_cast<const __ubuf__ uint64_t*>(my_a_v_t.GetPhyAddr());
            uint64_t dirty0 = 0ULL;
            uint64_t dirty1 = 0ULL;
            for (uint32_t p = 0U; p < a_pairs; ++p) {
                const uint64_t rkw = a_rk64_p[p];
                const uint64_t vw  = a_v64_p[p];
                AAccumDualOne(c_val0_p, c_val1_p, b_val_p, static_cast<uint32_t>(rkw),
                    static_cast<uint32_t>(vw), 0U, my_rows, K, b_mask_s, c_mask_s, dirty0, dirty1);
                AAccumDualOne(c_val0_p, c_val1_p, b_val_p, static_cast<uint32_t>(rkw >> 32U),
                    static_cast<uint32_t>(vw >> 32U), 0U, my_rows, K, b_mask_s, c_mask_s, dirty0, dirty1);
            }
            if ((my_e1 & 1U) != 0U) {
                const uint32_t rk = reinterpret_cast<const __ubuf__ uint32_t*>(my_a_rk_t.GetPhyAddr())[my_e1 - 1U];
                const uint32_t v  = reinterpret_cast<const __ubuf__ uint32_t*>(my_a_v_t.GetPhyAddr())[my_e1 - 1U];
                AAccumDualOne(c_val0_p, c_val1_p, b_val_p, rk, v,
                    0U, my_rows, K, b_mask_s, c_mask_s, dirty0, dirty1);
            }
            AscendC::ResetMask();
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(c_val0_t, c_val0_t, c_val1_t, static_cast<int32_t>(my_slots));
        }
    }

    if constexpr (!IS_FP32) {
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(c_val_h_t, c_val0_t, AscendC::RoundMode::CAST_RINT, my_slots);
    }
    auto* __restrict__ c_mask_ub_p = reinterpret_cast<__ubuf__ uint64_t*>(c_mask_u32_t.GetPhyAddr());
    for (uint32_t lr = 0U; lr < my_rows; ++lr) {
        c_mask_ub_p[lr] = c_mask_s[lr];
    }
    SyncPipeSmall<AscendC::HardEvent::V_MTE3>();
    SyncPipeSmall<AscendC::HardEvent::S_MTE3>();

    // Write c_val into valueC (16KB f32 / 8KB f16) and c_mask into indexC[0..512) -> disjoint from [1024..4096)!
    __gm__ uint8_t* base_u8 = reinterpret_cast<__gm__ uint8_t*>(out_row_gm);
    __gm__ uint8_t* val_u8  = reinterpret_cast<__gm__ uint8_t*>(out_val_gm);
    if constexpr (IS_FP32) {
        DmaUbToGmSmall(reinterpret_cast<__gm__ float*>(val_u8) + core * my_slots,
            reinterpret_cast<__ubuf__ const float*>(c_val0_t.GetPhyAddr()), my_slots * 4U);
    } else {
        DmaUbToGmSmall(reinterpret_cast<__gm__ half*>(val_u8) + core * my_slots,
            reinterpret_cast<__ubuf__ const half*>(c_val_h_t.GetPhyAddr()), my_slots * 2U);
    }
    DmaUbToGmSmall(reinterpret_cast<__gm__ uint32_t*>(base_u8) + core * my_rows * 2U,
        reinterpret_cast<__ubuf__ const uint32_t*>(c_mask_u32_t.GetPhyAddr()), my_rows * 8U);
    AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(0U);

    if (core != 0U) {
        AscendC::CrossCoreWaitFlag(0U);
        SyncPipeSmall<AscendC::HardEvent::MTE3_S>();
        return;
    }

    // Core 0 ONLY: prep rc_grid + 1024-elem head of out_r/out_c + final_val behind CrossCoreWaitFlag(0)!
    constexpr uint32_t RC_GRID_OFF   = 32768U;  // 16 KB [32..48KB)
    constexpr uint32_t OUT_ALL_R_OFF = 49152U;  // 32 KB [48..80KB)
    constexpr uint32_t OUT_ALL_C_OFF = 81920U;  // 32 KB [80..112KB)
    constexpr uint32_t FINAL_VAL_OFF = 114688U; // 16 KB [112..128KB)
    constexpr uint32_t ALL_CVAL_OFF  = 131072U; // 16 KB [128..144KB)
    constexpr uint32_t ALL_CMASK_OFF = 147456U; // 512 B
    constexpr uint32_t MASK63_OFF    = 148480U; // 256 B
    constexpr uint32_t ROWS_U32_OFF  = 149504U; // 16 KB [146..162KB)

    auto rc_grid_t   = ub[RC_GRID_OFF].ReinterpretCast<int32_t>();
    auto out_r_t     = ub[OUT_ALL_R_OFF].ReinterpretCast<int64_t>();
    auto out_c_t     = ub[OUT_ALL_C_OFF].ReinterpretCast<int64_t>();
    auto final_val_t = ub[FINAL_VAL_OFF].template ReinterpretCast<DT_VALUEA>();
    auto all_cval_f  = ub[ALL_CVAL_OFF].ReinterpretCast<float>();
    auto all_cval_h  = ub[ALL_CVAL_OFF].ReinterpretCast<half>();
    auto all_cmask_t = ub[ALL_CMASK_OFF].ReinterpretCast<uint32_t>();

    {
        auto* seed64 = reinterpret_cast<__ubuf__ uint64_t*>(rc_grid_t.GetPhyAddr());
        for (uint32_t i = 0U; i < 4U; ++i) {
            seed64[i] = (static_cast<uint64_t>(2U * i + 1U) << 32U) | (2U * i);
        }
    }
    AscendC::Duplicate(out_r_t.ReinterpretCast<int32_t>(), static_cast<int32_t>(-1), 2048);
    AscendC::Duplicate(out_c_t.ReinterpretCast<int32_t>(), static_cast<int32_t>(-1), 2048);
    AscendC::Duplicate(final_val_t.template ReinterpretCast<int32_t>(), 0,
        static_cast<int32_t>(4096U * static_cast<uint32_t>(sizeof(DT_VALUEA)) / 4U));
    AscendC::Duplicate(ub[MASK63_OFF].ReinterpretCast<int32_t>(), 63, 64);
    SyncPipeSmall<AscendC::HardEvent::S_V>();
    for (uint32_t len = 8U; len < 4096U; len <<= 1U) {
        AscendC::Adds(rc_grid_t[len], rc_grid_t, static_cast<int32_t>(len), static_cast<int32_t>(len));
        if ((len << 1U) < 4096U) {
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    AscendC::CrossCoreWaitFlag(0U);
    SyncPipeSmall<AscendC::HardEvent::S_MTE2>();
    SyncPipeSmall<AscendC::HardEvent::MTE3_V>();

    DmaGmToUbSmall(reinterpret_cast<__ubuf__ int32_t*>(ub[ALL_CVAL_OFF].GetPhyAddr()),
        reinterpret_cast<__gm__ const int32_t*>(val_u8), 4096U * static_cast<uint32_t>(sizeof(DT_VALUEA)));
    DmaGmToUbSmall(reinterpret_cast<__ubuf__ uint32_t*>(all_cmask_t.GetPhyAddr()),
        reinterpret_cast<__gm__ const uint32_t*>(base_u8), 512U);
    SyncPipeSmall<AscendC::HardEvent::MTE2_V>();

    auto comp_v_t  = ub[0U].ReinterpretCast<float>();
    auto comp_vh_t = ub[0U].ReinterpretCast<half>();
    auto comp_rc_t = ub[16384U].ReinterpretCast<int32_t>();
    if constexpr (IS_FP32) {
        GatherMaskPairSmall(comp_v_t, all_cval_f, comp_rc_t, rc_grid_t, all_cmask_t, 4096U);
    } else {
        GatherMaskSingleU16Small(comp_vh_t, all_cval_h, ub[ALL_CMASK_OFF].ReinterpretCast<uint16_t>(), 4096U);
        GatherMaskSingleSmall(comp_rc_t, rc_grid_t, all_cmask_t, 4096U);
    }
    SyncPipeSmall<AscendC::HardEvent::V_S>();
    const uint32_t e3 = static_cast<uint32_t>(AscendC::GetGatherMaskRemainCount());

    if (e3 > 0U) {
        if (__builtin_expect(e3 > 1024U, 0)) {
            AscendC::Duplicate(out_r_t[1024].ReinterpretCast<int32_t>(), static_cast<int32_t>(-1), 6144);
            AscendC::Duplicate(out_c_t[1024].ReinterpretCast<int32_t>(), static_cast<int32_t>(-1), 6144);
            AscendC::PipeBarrier<PIPE_V>();
        }
        const uint32_t e3_al64 = AlignUpSmall(e3, 64U);
        auto rows_u32_t = ub[ROWS_U32_OFF].ReinterpretCast<uint32_t>();
        auto cols_u32_t = all_cval_f.ReinterpretCast<uint32_t>();
        AscendC::ShiftRight(rows_u32_t, comp_rc_t.ReinterpretCast<uint32_t>(), 6U, static_cast<int32_t>(e3_al64));
        AscendC::And(cols_u32_t.ReinterpretCast<uint16_t>(), comp_rc_t.ReinterpretCast<uint16_t>(),
            ub[MASK63_OFF].ReinterpretCast<uint16_t>(), 128ULL,
            static_cast<uint8_t>(e3_al64 >> 6U), {1, 1, 1, 8, 8, 0});
        AscendC::ResetMask();
        if constexpr (IS_FP32) {
            AscendC::Adds(final_val_t.template ReinterpretCast<float>(), comp_v_t, 0.0f, static_cast<int32_t>(e3));
        } else {
            AscendC::Adds(final_val_t.template ReinterpretCast<half>(), comp_vh_t, static_cast<half>(0.0f), static_cast<int32_t>(e3));
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(out_r_t, rows_u32_t.ReinterpretCast<int32_t>(), AscendC::RoundMode::CAST_NONE, e3);
        AscendC::Cast(out_c_t, cols_u32_t.ReinterpretCast<int32_t>(), AscendC::RoundMode::CAST_NONE, e3);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);

        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        DmaUbToGmSmall(out_val_gm, reinterpret_cast<__ubuf__ const DT_VALUEA*>(final_val_t.GetPhyAddr()),
            4096U * static_cast<uint32_t>(sizeof(DT_VALUEA)));
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        if (__builtin_expect(e3 <= 1024U, 1)) {
            DmaUbToGmSmall(out_row_gm, reinterpret_cast<__ubuf__ const int64_t*>(out_r_t.GetPhyAddr()), 8192U);
            DmaUbToGmSmall(out_row_gm + 4096U, reinterpret_cast<__ubuf__ const int64_t*>(out_c_t.GetPhyAddr()), 8192U);
        } else {
            DmaUbToGmSmall(out_row_gm, reinterpret_cast<__ubuf__ const int64_t*>(out_r_t.GetPhyAddr()), 65536U);
        }
    } else {
        SyncPipeSmall<AscendC::HardEvent::V_MTE3>();
        DmaUbToGmSmall(out_val_gm, reinterpret_cast<__ubuf__ const DT_VALUEA*>(final_val_t.GetPhyAddr()),
            4096U * static_cast<uint32_t>(sizeof(DT_VALUEA)));
        DmaUbToGmSmall(out_row_gm, reinterpret_cast<__ubuf__ const int64_t*>(out_r_t.GetPhyAddr()), 8192U);
        DmaUbToGmSmall(out_row_gm + 4096U, reinterpret_cast<__ubuf__ const int64_t*>(out_c_t.GetPhyAddr()), 8192U);
    }
    SyncPipeSmall<AscendC::HardEvent::MTE3_S>();
}

__aicore__ inline void FlushBDupsHalfVec(
    __ubuf__ uint16_t* __restrict__ mat_u16_p,
    const AscendC::LocalTensor<half>& dup_ha_t,
    const AscendC::LocalTensor<half>& dup_hb_t,
    const AscendC::LocalTensor<float>& dup_fa_t,
    const AscendC::LocalTensor<float>& dup_fb_t,
    const uint16_t* __restrict__ dup_idx,
    const uint16_t* __restrict__ dup_val,
    uint32_t num_dups)
{
    if (num_dups == 0U) {
        return;
    }
    auto* __restrict__ da_u16 = reinterpret_cast<__ubuf__ uint16_t*>(dup_ha_t.GetPhyAddr());
    auto* __restrict__ db_u16 = reinterpret_cast<__ubuf__ uint16_t*>(dup_hb_t.GetPhyAddr());
    uint32_t done = 0U;
    while (done < num_dups) {
        uint32_t batch = 0U;
        while (done + batch < num_dups && batch < 64U) {
            const uint16_t idx = dup_idx[done + batch];
            bool clash = false;
            for (uint32_t j = 0U; j < batch; ++j) {
                if (dup_idx[done + j] == idx) {
                    clash = true;
                    break;
                }
            }
            if (clash) {
                break;
            }
            da_u16[batch] = mat_u16_p[idx];
            db_u16[batch] = dup_val[done + batch];
            ++batch;
        }
        const uint32_t al16 = AlignUpSmall(batch, 16U);
        SyncPipeSmall<AscendC::HardEvent::S_V>();
        AscendC::Cast(dup_fa_t, dup_ha_t, AscendC::RoundMode::CAST_NONE, al16);
        AscendC::Cast(dup_fb_t, dup_hb_t, AscendC::RoundMode::CAST_NONE, al16);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(dup_fa_t, dup_fa_t, dup_fb_t, static_cast<int32_t>(al16));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(dup_ha_t, dup_fa_t, AscendC::RoundMode::CAST_RINT, al16);
        SyncPipeSmall<AscendC::HardEvent::V_S>();
        for (uint32_t j = 0U; j < batch; ++j) {
            mat_u16_p[dup_idx[done + j]] = da_u16[j];
        }
        done += batch;
    }
}

__aicore__ inline void FlushDupSingleF32(
    __ubuf__ uint32_t* __restrict__ mat_u32_p,
    const AscendC::LocalTensor<float>& dup_a_t,
    const AscendC::LocalTensor<float>& dup_b_t,
    uint32_t idx,
    uint32_t v_u32)
{
    auto* da = reinterpret_cast<__ubuf__ uint32_t*>(dup_a_t.GetPhyAddr());
    auto* db = reinterpret_cast<__ubuf__ uint32_t*>(dup_b_t.GetPhyAddr());
    da[0] = mat_u32_p[idx];
    db[0] = v_u32;
    SyncPipeSmall<AscendC::HardEvent::S_V>();
    AscendC::Add(dup_a_t, dup_a_t, dup_b_t, 8);
    SyncPipeSmall<AscendC::HardEvent::V_S>();
    mat_u32_p[idx] = da[0];
}

__aicore__ inline void FlushDupSingleF16(
    __ubuf__ uint16_t* __restrict__ mat_u16_p,
    const AscendC::LocalTensor<half>& dup_ha_t,
    const AscendC::LocalTensor<half>& dup_hb_t,
    const AscendC::LocalTensor<float>& dup_fa_t,
    const AscendC::LocalTensor<float>& dup_fb_t,
    uint32_t idx,
    uint16_t v_u16)
{
    auto* da = reinterpret_cast<__ubuf__ uint16_t*>(dup_ha_t.GetPhyAddr());
    auto* db = reinterpret_cast<__ubuf__ uint16_t*>(dup_hb_t.GetPhyAddr());
    da[0] = mat_u16_p[idx];
    db[0] = v_u16;
    SyncPipeSmall<AscendC::HardEvent::S_V>();
    AscendC::Cast(dup_fa_t, dup_ha_t, AscendC::RoundMode::CAST_NONE, 16);
    AscendC::Cast(dup_fb_t, dup_hb_t, AscendC::RoundMode::CAST_NONE, 16);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(dup_fa_t, dup_fa_t, dup_fb_t, 16);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(dup_ha_t, dup_fa_t, AscendC::RoundMode::CAST_RINT, 16);
    SyncPipeSmall<AscendC::HardEvent::V_S>();
    mat_u16_p[idx] = da[0];
}

__aicore__ __attribute__((always_inline)) inline void ScatterNz16BranchlessF32One(
    uint32_t packed_u16,
    uint32_t v_u32,
    uint64_t* __restrict__ seen_s,
    __ubuf__ uint32_t* __restrict__ mat_u32_p,
    __ubuf__ uint16_t* __restrict__ pat_u16_p,
    uint16_t* __restrict__ dup_idx,
    uint32_t* __restrict__ dup_val,
    uint32_t& num_dups)
{
    const uint32_t ld0 = packed_u16 >> 6U;
    const uint32_t d1  = packed_u16 & 63U;
    const uint64_t bit = 1ULL << d1;
    const uint32_t idx = ((d1 & 56U) << 4U) | (ld0 << 3U) | (d1 & 7U);
    if (__builtin_expect((seen_s[ld0] & bit) == 0ULL, 1)) {
        seen_s[ld0] |= bit;
        mat_u32_p[idx] = v_u32;
        pat_u16_p[((d1 & 48U) << 4U) | (ld0 << 4U) | (d1 & 15U)] = 0x3C00U;
    } else {
        dup_idx[num_dups] = static_cast<uint16_t>(idx);
        dup_val[num_dups] = v_u32;
        ++num_dups;
    }
}

__aicore__ __attribute__((always_inline)) inline void ScatterNz16BranchlessF16One(
    uint32_t packed_u16,
    uint16_t v_u16,
    uint64_t* __restrict__ seen_s,
    __ubuf__ uint16_t* __restrict__ mat_u16_p,
    __ubuf__ uint16_t* __restrict__ pat_u16_p,
    uint16_t* __restrict__ dup_idx,
    uint16_t* __restrict__ dup_val,
    uint32_t& num_dups)
{
    const uint32_t ld0 = packed_u16 >> 6U;
    const uint32_t d1  = packed_u16 & 63U;
    const uint64_t bit = 1ULL << d1;
    const uint32_t idx = ((d1 & 48U) << 4U) | (ld0 << 4U) | (d1 & 15U);
    if (__builtin_expect((seen_s[ld0] & bit) == 0ULL, 1)) {
        seen_s[ld0] |= bit;
        mat_u16_p[idx] = v_u16;
        pat_u16_p[idx] = 0x3C00U;
    } else {
        dup_idx[num_dups] = static_cast<uint16_t>(idx);
        dup_val[num_dups] = v_u16;
        ++num_dups;
    }
}

// =========================================================================
// 2B. Cube v13: BlockDim=5 (20/5=4 groups -> 0 spike!), 8-Active-AIV
//     Branchless Direct-Pat Stage 1 (ZERO Maxs/Mins/Adds(+1)/Select/bounds!)
//     + Back-to-Back Mmad + flag-3 Early Pre-Fill + Balanced 2-AIV 8KB S3!
// =========================================================================
template <typename DT_VALUEA>
__aicore__ inline void ProcessSmall64Cube1x2(
    uint32_t M, uint32_t K, uint32_t N,
    uint32_t E1, uint32_t E2, uint32_t U,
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
    (void)M;
    (void)N;
    (void)U;
    (void)colA_gm;
    (void)colB_gm;
    (void)out_col_gm;
    constexpr bool IS_FP32 = (sizeof(DT_VALUEA) == sizeof(float));
    constexpr uint32_t STRIP_VAL_BYTES = 16U * 64U * static_cast<uint32_t>(sizeof(DT_VALUEA)); // 4KB f32 / 2KB f16
    constexpr uint32_t STRIP_PAT_BYTES = 16U * 64U * static_cast<uint32_t>(sizeof(half));      // 2KB
    constexpr uint32_t STRIP_BYTES = STRIP_VAL_BYTES + STRIP_PAT_BYTES;                        // 6KB f32 / 4KB f16
    constexpr uint32_t SIDE_BYTES = 4U * STRIP_BYTES;                                          // 24KB f32 / 16KB f16
    constexpr uint32_t C_PAT_GM_OFF = 57344U;                                                  // indexC[56KB..64KB)

    __gm__ uint8_t* base_u8 = reinterpret_cast<__gm__ uint8_t*>(out_row_gm);
    __gm__ uint8_t* val_u8 = reinterpret_cast<__gm__ uint8_t*>(out_val_gm);

    if ASCEND_IS_AIC {
        const uint32_t aic = static_cast<uint32_t>(AscendC::GetBlockIdx());
        if (aic >= 5U) {
            return;
        }
        AscendC::InitSocState();

        AscendC::CrossCoreWaitFlag(0U);
        AscendC::CrossCoreSetFlag<0x0, PIPE_FIX>(1U);
        AscendC::CrossCoreWaitFlag(1U);
        if (aic != 0U) {
            return;
        }
        if constexpr (IS_FP32) {
            AscendC::SetHF32Mode(false);
        }
        SyncPipeSmall<AscendC::HardEvent::S_MTE2>();

        AscendC::LocalTensor<half>      l1_all(AscendC::TPosition::A1, 0U, SIDE_BYTES);
        AscendC::LocalTensor<DT_VALUEA> l1_a_base_val(AscendC::TPosition::A1, 0U, SIDE_BYTES / static_cast<uint32_t>(sizeof(DT_VALUEA)));
        AscendC::LocalTensor<half>      l1_a_base_pat(AscendC::TPosition::A1, STRIP_VAL_BYTES, SIDE_BYTES / 2U);
        AscendC::LocalTensor<DT_VALUEA> l1_b_base_val(AscendC::TPosition::B1, SIDE_BYTES, SIDE_BYTES / static_cast<uint32_t>(sizeof(DT_VALUEA)));
        AscendC::LocalTensor<half>      l1_b_base_pat(AscendC::TPosition::B1, SIDE_BYTES + STRIP_VAL_BYTES, SIDE_BYTES / 2U);

        AscendC::LocalTensor<DT_VALUEA> l0a_val(AscendC::TPosition::A2, 0U, 4096U);
        AscendC::LocalTensor<half>      l0a_pat(AscendC::TPosition::A2, 16384U, 4096U);
        AscendC::LocalTensor<DT_VALUEA> l0b_val(AscendC::TPosition::B2, 0U, 4096U);
        AscendC::LocalTensor<half>      l0b_pat(AscendC::TPosition::B2, 16384U, 4096U);
        AscendC::LocalTensor<float>     l0c_val(AscendC::TPosition::CO1, 0U, 4096U);
        AscendC::LocalTensor<float>     l0c_pat(AscendC::TPosition::CO1, 16384U, 4096U);

        AscendC::GlobalTensor<half> ab_all_gt, c_pat_gt;
        AscendC::GlobalTensor<DT_VALUEA> c_val_gt;
        ab_all_gt.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(base_u8), SIDE_BYTES);
        c_val_gt.SetGlobalBuffer(reinterpret_cast<__gm__ DT_VALUEA*>(val_u8), 4096ULL);
        c_pat_gt.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(base_u8 + C_PAT_GM_OFF), 4096ULL);

        AscendC::DataCopy(l1_all, ab_all_gt, SIDE_BYTES);
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(3U);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);

        constexpr uint32_t C0_VAL = 32U / static_cast<uint32_t>(sizeof(DT_VALUEA));
        constexpr uint32_t K_BLK_VAL = 64U / C0_VAL;
        constexpr uint32_t FRAC_VAL = 16U * C0_VAL;
        constexpr uint32_t STRIP_ELEMS_VAL = STRIP_BYTES / static_cast<uint32_t>(sizeof(DT_VALUEA));
        constexpr uint32_t STRIP_ELEMS_PAT = STRIP_BYTES / 2U;

        // Load C_pat FIRST -> fire flag 4 right after Fixpipe(C_pat) -> fire flag 7 right after Fixpipe(C_val) (ZERO wait on flag 5!)
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
        {
            AscendC::LoadData2DParams pa;
            pa.startIndex = 0U;
            pa.repeatTimes = 4U;
            pa.srcStride = 1U;
            pa.sid = 0U;
            pa.dstGap = 0U;
            pa.ifTranspose = false;
            pa.addrMode = 0U;
            for (uint32_t m1 = 0U; m1 < 4U; ++m1) {
                AscendC::LoadData(l0a_pat[m1 * 1024U], l1_a_base_pat[m1 * STRIP_ELEMS_PAT], pa);
            }

            AscendC::LoadData2DParams pb;
            pb.startIndex = 0U;
            pb.repeatTimes = 4U;
            pb.srcStride = 1U;
            pb.sid = 0U;
            pb.dstGap = 3U;
            pb.ifTranspose = false;
            pb.addrMode = 0U;
            for (uint32_t n1 = 0U; n1 < 4U; ++n1) {
                AscendC::LoadData(l0b_pat[n1 * 256U], l1_b_base_pat[n1 * STRIP_ELEMS_PAT], pb);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);

        {
            AscendC::LoadData2DParams pa;
            pa.startIndex = 0U;
            pa.repeatTimes = static_cast<uint8_t>(K_BLK_VAL);
            pa.srcStride = 1U;
            pa.sid = 0U;
            pa.dstGap = 0U;
            pa.ifTranspose = false;
            pa.addrMode = 0U;
            for (uint32_t m1 = 0U; m1 < 4U; ++m1) {
                AscendC::LoadData(l0a_val[m1 * 1024U], l1_a_base_val[m1 * STRIP_ELEMS_VAL], pa);
            }

            AscendC::LoadData2DParams pb;
            pb.startIndex = 0U;
            pb.repeatTimes = static_cast<uint8_t>(K_BLK_VAL);
            pb.srcStride = 1U;
            pb.sid = 0U;
            pb.dstGap = 3U;
            pb.ifTranspose = false;
            pb.addrMode = 0U;
            for (uint32_t n1 = 0U; n1 < 4U; ++n1) {
                AscendC::LoadData(l0b_val[n1 * FRAC_VAL], l1_b_base_val[n1 * STRIP_ELEMS_VAL], pb);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);

        AscendC::MmadParams mp;
        mp.m = 64U;
        mp.n = 64U;
        mp.k = 64U;
        mp.cmatrixInitVal = true;
        mp.cmatrixSource = false;
        mp.isBias = false;
        mp.unitFlag = 0U;
        mp.kDirectionAlign = false;

        AscendC::FixpipeParamsV220 fp_val;
        fp_val.nSize = 64U;
        fp_val.mSize = 64U;
        fp_val.srcStride = 64U;
        fp_val.dstStride = 64U;
        fp_val.quantPre = IS_FP32 ? QuantMode_t::NoQuant : QuantMode_t::F322F16;
        fp_val.ndNum = 1U;
        fp_val.srcNdStride = 0U;
        fp_val.dstNdStride = 0U;
        fp_val.reluEn = false;
        fp_val.unitFlag = 0U;
        fp_val.isChannelSplit = false;

        AscendC::FixpipeParamsV220 fp_pat = fp_val;
        fp_pat.quantPre = QuantMode_t::F322F16;

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
        AscendC::Mmad(l0c_pat, l0a_pat, l0b_pat, mp);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);
        AscendC::Mmad(l0c_val, l0a_val, l0b_val, mp);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);

        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
        AscendC::Fixpipe<half, float, AscendC::CFG_ROW_MAJOR>(c_pat_gt, l0c_pat, fp_pat);
        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(4U);

        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
        AscendC::Fixpipe<DT_VALUEA, float, AscendC::CFG_ROW_MAJOR>(c_val_gt, l0c_val, fp_val);
        // Independent flag 7 (C_val ready immediately for AIV 0!) -> then flag 5 -> flag 6 (C_pat free for AIV 1!)
        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(7U);
        AscendC::CrossCoreWaitFlag(5U);
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(6U);
        return;
    }

    if ASCEND_IS_AIV {
        const uint32_t core = static_cast<uint32_t>(AscendC::GetBlockIdx());
        if (core >= 10U) {
            return;
        }
        if (core >= 8U) {
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(0U);
            return;
        }
        AscendC::InitSocState();
        AscendC::LocalTensor<uint8_t> ub(AscendC::TPosition::VECCALC, 0U, 184U * 1024U);

        // Stage 1: 8 Active AIVs, Branchless Direct-Pat (ZERO Maxs/Mins/Adds(+1)/Select/bounds!)
        const bool is_b = (core >= 4U);
        const uint32_t strip = core & 3U;
        const uint32_t d0_begin = strip * 16U;
        const uint32_t d0_end = d0_begin + 16U;
        const uint32_t E = is_b ? E2 : E1;
        __gm__ const int64_t* r_gm = is_b ? rowB_gm : rowA_gm;
        __gm__ const DT_VALUEA* v_gm = is_b ? valB_gm : valA_gm;

        const uint32_t e_al64 = AlignUpSmall(MaxU32Small(E, 1U), 64U);
        const uint32_t e_al8  = AlignUpSmall(MaxU32Small(E, 1U), 8U);

        constexpr uint32_t MAT_OFF   = 0U;
        constexpr uint32_t PAT_H_OFF = STRIP_VAL_BYTES;  // 4KB f32 / 2KB f16

        uint32_t s1o = 8192U;
        const uint32_t raw0_off   = s1o; s1o += AlignUp32Small(e_al64 * 16U);
        const uint32_t d0_u32_off = s1o; s1o += AlignUp32Small(e_al64 * 4U);
        const uint32_t d1_u32_off = s1o; s1o += AlignUp32Small(e_al64 * 4U);
        const uint32_t f32_d0_off = s1o; s1o += AlignUp32Small(e_al64 * 4U);
        const uint32_t f32_d1_off = s1o; s1o += AlignUp32Small(e_al64 * 4U);
        const uint32_t val_in_off = s1o; s1o += AlignUp32Small(e_al64 * 4U);
        const uint32_t rc_u16_off = s1o; s1o += AlignUp32Small(e_al64 * 2U);
        const uint32_t my_rc_off  = s1o; s1o += AlignUp32Small(e_al64 * 2U);
        const uint32_t my_v_off   = s1o; s1o += AlignUp32Small(e_al64 * 4U);
        const uint32_t m0_off     = s1o; s1o += 256U;
        const uint32_t m1_off     = s1o; s1o += 256U;
        const uint32_t m2_off     = s1o; s1o += 256U;
        const uint32_t m3_off     = s1o; s1o += 256U;
        const uint32_t dup_a_off  = s1o; s1o += 256U;
        const uint32_t dup_b_off  = s1o; s1o += 256U;
        const uint32_t dup_fa_off = s1o; s1o += 256U;
        const uint32_t dup_fb_off = s1o;

        auto raw0_t      = ub[raw0_off].ReinterpretCast<int64_t>();
        auto raw1_t      = ub[raw0_off + E * 8U].ReinterpretCast<int64_t>();
        auto d0_u32_t    = ub[d0_u32_off].ReinterpretCast<uint32_t>();
        auto d1_u32_t    = ub[d1_u32_off].ReinterpretCast<uint32_t>();
        auto f32_d0_t    = ub[f32_d0_off].ReinterpretCast<float>();
        auto f32_d1_t    = ub[f32_d1_off].ReinterpretCast<float>();
        auto rc_i16_t    = ub[rc_u16_off].ReinterpretCast<int16_t>();
        auto my_rc_u16_t = ub[my_rc_off].ReinterpretCast<uint16_t>();

        const uint32_t v_bytes_al32 = AlignUp32Small(E * static_cast<uint32_t>(sizeof(DT_VALUEA)));
        if ((core & 1U) == 0U) {
            DmaGmToUbSmall(reinterpret_cast<__ubuf__ int64_t*>(raw0_t.GetPhyAddr()), r_gm, E * 16U);
            DmaGmToUbSmall(reinterpret_cast<__ubuf__ int32_t*>(ub[val_in_off].GetPhyAddr()),
                reinterpret_cast<__gm__ const int32_t*>(v_gm), v_bytes_al32);
        } else {
            DmaGmToUbSmall(reinterpret_cast<__ubuf__ int32_t*>(ub[val_in_off].GetPhyAddr()),
                reinterpret_cast<__gm__ const int32_t*>(v_gm), v_bytes_al32);
            DmaGmToUbSmall(reinterpret_cast<__ubuf__ int64_t*>(raw0_t.GetPhyAddr()), r_gm, E * 16U);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        AscendC::Duplicate(ub[MAT_OFF].ReinterpretCast<int32_t>(), 0, static_cast<int32_t>(STRIP_BYTES / 4U));
        uint64_t seen_s[16];
        for (uint32_t i = 0U; i < 16U; ++i) seen_s[i] = 0ULL;

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        auto d0_i32_t = d0_u32_t.ReinterpretCast<int32_t>();
        auto d1_i32_t = d1_u32_t.ReinterpretCast<int32_t>();
        auto raw_d0_t = is_b ? raw1_t : raw0_t;
        auto raw_d1_t = is_b ? raw0_t : raw1_t;
        AscendC::Cast(d0_i32_t, raw_d0_t, AscendC::RoundMode::CAST_NONE, e_al8);
        AscendC::Cast(d1_i32_t, raw_d1_t, AscendC::RoundMode::CAST_NONE, e_al8);
        AscendC::Cast(f32_d0_t, raw_d0_t, AscendC::RoundMode::CAST_RINT, static_cast<int32_t>(E));
        AscendC::Cast(f32_d1_t, raw_d1_t, AscendC::RoundMode::CAST_RINT, static_cast<int32_t>(E));
        AscendC::PipeBarrier<PIPE_V>();
        // Filter BOTH d0 in [d0_begin, d0_end) AND d1 in [0, K) in 4 barriers -> ZERO scalar bounds branches!
        AscendC::CompareScalar(ub[m0_off].ReinterpretCast<uint8_t>(), f32_d0_t,
            static_cast<float>(static_cast<int32_t>(d0_begin)), AscendC::CMPMODE::GE, e_al64);
        AscendC::CompareScalar(ub[m1_off].ReinterpretCast<uint8_t>(), f32_d0_t,
            static_cast<float>(static_cast<int32_t>(d0_end)), AscendC::CMPMODE::LT, e_al64);
        AscendC::CompareScalar(ub[m2_off].ReinterpretCast<uint8_t>(), f32_d1_t, 0.0f, AscendC::CMPMODE::GE, e_al64);
        AscendC::CompareScalar(ub[m3_off].ReinterpretCast<uint8_t>(), f32_d1_t,
            static_cast<float>(static_cast<int32_t>(K)), AscendC::CMPMODE::LT, e_al64);
        if (d0_begin != 0U) {
            AscendC::Adds(d0_i32_t, d0_i32_t, -static_cast<int32_t>(d0_begin), static_cast<int32_t>(e_al64));
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::And(ub[m0_off].ReinterpretCast<uint16_t>(), ub[m0_off].ReinterpretCast<uint16_t>(),
            ub[m1_off].ReinterpretCast<uint16_t>(), static_cast<int32_t>(e_al64 >> 4U));
        AscendC::And(ub[m2_off].ReinterpretCast<uint16_t>(), ub[m2_off].ReinterpretCast<uint16_t>(),
            ub[m3_off].ReinterpretCast<uint16_t>(), static_cast<int32_t>(e_al64 >> 4U));
        AscendC::ShiftLeft(d0_u32_t, d0_u32_t, 6U, static_cast<int32_t>(e_al64));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::And(ub[m0_off].ReinterpretCast<uint16_t>(), ub[m0_off].ReinterpretCast<uint16_t>(),
            ub[m2_off].ReinterpretCast<uint16_t>(), static_cast<int32_t>(e_al64 >> 4U));
        AscendC::Add(d0_i32_t, d0_i32_t, d1_i32_t, static_cast<int32_t>(e_al64));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rc_i16_t, d0_i32_t, AscendC::RoundMode::CAST_NONE, e_al64);
        AscendC::PipeBarrier<PIPE_V>();

        if constexpr (IS_FP32) {
            GatherMaskSingleU16Small(my_rc_u16_t, rc_i16_t.ReinterpretCast<uint16_t>(),
                ub[m0_off].ReinterpretCast<uint16_t>(), E);
            GatherMaskSingleSmall(ub[my_v_off].ReinterpretCast<float>(), ub[val_in_off].ReinterpretCast<float>(),
                ub[m0_off].ReinterpretCast<uint32_t>(), E);
        } else {
            GatherMaskPairU16Small(my_rc_u16_t, rc_i16_t.ReinterpretCast<uint16_t>(),
                ub[my_v_off].ReinterpretCast<uint16_t>(), ub[val_in_off].ReinterpretCast<uint16_t>(),
                ub[m0_off].ReinterpretCast<uint16_t>(), E);
        }
        SyncPipeSmall<AscendC::HardEvent::V_S>();
        const uint32_t my_e = static_cast<uint32_t>(AscendC::GetGatherMaskRemainCount());

        if (my_e > 0U) {
            constexpr uint32_t DUP_CAP = 32U;
            uint16_t dup_idx[DUP_CAP];
            const auto* __restrict__ rc_64_p = reinterpret_cast<const __ubuf__ uint64_t*>(my_rc_u16_t.GetPhyAddr());
            const auto* __restrict__ rc_16_p = reinterpret_cast<const __ubuf__ uint16_t*>(my_rc_u16_t.GetPhyAddr());
            auto* __restrict__ pat_u16_p = reinterpret_cast<__ubuf__ uint16_t*>(ub[PAT_H_OFF].GetPhyAddr());
            const uint32_t quads = my_e >> 2U;

            if constexpr (IS_FP32) {
                auto* __restrict__ mat_u32_p = reinterpret_cast<__ubuf__ uint32_t*>(ub[MAT_OFF].GetPhyAddr());
                uint32_t dup_val[DUP_CAP];
                uint32_t num_dups = 0U;
                auto dup_a_t = ub[dup_a_off].ReinterpretCast<float>();
                auto dup_b_t = ub[dup_b_off].ReinterpretCast<float>();
                const auto* __restrict__ v_64_p = reinterpret_cast<const __ubuf__ uint64_t*>(ub[my_v_off].GetPhyAddr());
                const auto* __restrict__ v_32_p = reinterpret_cast<const __ubuf__ uint32_t*>(ub[my_v_off].GetPhyAddr());
                for (uint32_t q = 0U; q < quads; ++q) {
                    const uint64_t r0 = rc_64_p[q], va0 = v_64_p[q * 2U], va1 = v_64_p[q * 2U + 1U];
                    ScatterNz16BranchlessF32One(static_cast<uint32_t>(r0 & 0xFFFFULL), static_cast<uint32_t>(va0), seen_s, mat_u32_p, pat_u16_p, dup_idx, dup_val, num_dups);
                    ScatterNz16BranchlessF32One(static_cast<uint32_t>((r0 >> 16U) & 0xFFFFULL), static_cast<uint32_t>(va0 >> 32U), seen_s, mat_u32_p, pat_u16_p, dup_idx, dup_val, num_dups);
                    ScatterNz16BranchlessF32One(static_cast<uint32_t>((r0 >> 32U) & 0xFFFFULL), static_cast<uint32_t>(va1), seen_s, mat_u32_p, pat_u16_p, dup_idx, dup_val, num_dups);
                    ScatterNz16BranchlessF32One(static_cast<uint32_t>(r0 >> 48U), static_cast<uint32_t>(va1 >> 32U), seen_s, mat_u32_p, pat_u16_p, dup_idx, dup_val, num_dups);
                    if (__builtin_expect(num_dups >= DUP_CAP - 4U, 0)) {
                        for (uint32_t d = 0U; d < num_dups; ++d) FlushDupSingleF32(mat_u32_p, dup_a_t, dup_b_t, dup_idx[d], dup_val[d]);
                        num_dups = 0U;
                    }
                }
                for (uint32_t e = quads << 2U; e < my_e; ++e) {
                    ScatterNz16BranchlessF32One(rc_16_p[e], v_32_p[e], seen_s, mat_u32_p, pat_u16_p, dup_idx, dup_val, num_dups);
                }
                for (uint32_t d = 0U; d < num_dups; ++d) {
                    FlushDupSingleF32(mat_u32_p, dup_a_t, dup_b_t, dup_idx[d], dup_val[d]);
                }
            } else {
                auto* __restrict__ mat_u16_p = reinterpret_cast<__ubuf__ uint16_t*>(ub[MAT_OFF].GetPhyAddr());
                uint16_t dup_val[DUP_CAP];
                uint32_t num_dups = 0U;
                auto dup_ha_t = ub[dup_a_off].ReinterpretCast<half>();
                auto dup_hb_t = ub[dup_b_off].ReinterpretCast<half>();
                auto dup_fa_t = ub[dup_fa_off].ReinterpretCast<float>();
                auto dup_fb_t = ub[dup_fb_off].ReinterpretCast<float>();
                const auto* __restrict__ vh_64_p = reinterpret_cast<const __ubuf__ uint64_t*>(ub[my_v_off].GetPhyAddr());
                const auto* __restrict__ vh_16_p = reinterpret_cast<const __ubuf__ uint16_t*>(ub[my_v_off].GetPhyAddr());
                for (uint32_t q = 0U; q < quads; ++q) {
                    const uint64_t r0 = rc_64_p[q], v0 = vh_64_p[q];
                    ScatterNz16BranchlessF16One(static_cast<uint32_t>(r0 & 0xFFFFULL), static_cast<uint16_t>(v0 & 0xFFFFULL), seen_s, mat_u16_p, pat_u16_p, dup_idx, dup_val, num_dups);
                    ScatterNz16BranchlessF16One(static_cast<uint32_t>((r0 >> 16U) & 0xFFFFULL), static_cast<uint16_t>((v0 >> 16U) & 0xFFFFULL), seen_s, mat_u16_p, pat_u16_p, dup_idx, dup_val, num_dups);
                    ScatterNz16BranchlessF16One(static_cast<uint32_t>((r0 >> 32U) & 0xFFFFULL), static_cast<uint16_t>((v0 >> 32U) & 0xFFFFULL), seen_s, mat_u16_p, pat_u16_p, dup_idx, dup_val, num_dups);
                    ScatterNz16BranchlessF16One(static_cast<uint32_t>(r0 >> 48U), static_cast<uint16_t>(v0 >> 48U), seen_s, mat_u16_p, pat_u16_p, dup_idx, dup_val, num_dups);
                    if (__builtin_expect(num_dups >= DUP_CAP - 4U, 0)) {
                        for (uint32_t d = 0U; d < num_dups; ++d) FlushDupSingleF16(mat_u16_p, dup_ha_t, dup_hb_t, dup_fa_t, dup_fb_t, dup_idx[d], dup_val[d]);
                        num_dups = 0U;
                    }
                }
                for (uint32_t e = quads << 2U; e < my_e; ++e) {
                    ScatterNz16BranchlessF16One(rc_16_p[e], vh_16_p[e], seen_s, mat_u16_p, pat_u16_p, dup_idx, dup_val, num_dups);
                }
                for (uint32_t d = 0U; d < num_dups; ++d) {
                    FlushDupSingleF16(mat_u16_p, dup_ha_t, dup_hb_t, dup_fa_t, dup_fb_t, dup_idx[d], dup_val[d]);
                }
            }
        }

        SyncPipeSmall<AscendC::HardEvent::S_MTE3>();
        const uint32_t dst_off = (is_b ? SIDE_BYTES : 0U) + strip * STRIP_BYTES;
        DmaUbToGmSmall(reinterpret_cast<__gm__ int32_t*>(base_u8 + dst_off),
            reinterpret_cast<__ubuf__ const int32_t*>(ub[MAT_OFF].GetPhyAddr()), STRIP_BYTES);
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(0U);

        if (core >= 2U) {
            SyncPipeSmall<AscendC::HardEvent::MTE3_S>();
            return;
        }

        // Stage 2 overlap + flag-3 Early Tail Pre-Fill + BALANCED 2-AIV Stage 3:
        //   AIV 0: valueC ONLY! (ZERO row_grid, ZERO Cast i32->i64, ZERO out_row store!)
        //   AIV 1: out_row + out_col ONLY! (ZERO C_val load, ZERO valueC store, ONLY 1 GatherMask!)
        constexpr uint32_t GRID_OFF      = 32768U;  // 16 KB [32..48KB)
        constexpr uint32_t OUT_IDX_OFF   = 49152U;  // 32 KB [48..80KB) (AIV 1: out_r; AIV 0: 24KB -1 buf)
        constexpr uint32_t OUT_COL_OFF   = 81920U;  // 32 KB [80..112KB) (AIV 1: out_c; AIV 0: final_val 16KB)
        constexpr uint32_t C_VAL_OFF     = 114688U; // 16 KB [112..128KB) (AIV 0: c_val; AIV 1: rows_u32)
        constexpr uint32_t C_PAT_OFF     = 131072U; // 8 KB  [128..136KB)
        constexpr uint32_t C_MASK_OFF    = 139264U; // 1 KB  [136..137KB)
        constexpr uint32_t MASK63_OFF    = 140288U; // 256 B
        constexpr uint32_t COLS_U32_OFF  = 141312U; // 16 KB [138..154KB) (AIV 1: cols_u32)

        auto c_pat_h_t    = ub[C_PAT_OFF].ReinterpretCast<half>();
        auto c_mask_u8_t  = ub[C_MASK_OFF].ReinterpretCast<uint8_t>();
        auto c_mask_u32_t = ub[C_MASK_OFF].ReinterpretCast<uint32_t>();

        if (core == 0U) {
            // AIV 0: pre-fill out_row[1024..4096) (24KB) at flag 3, then compute & emit valueC ONLY!
            auto neg_buf_t   = ub[OUT_IDX_OFF].ReinterpretCast<int64_t>();
            auto final_val_t = ub[OUT_COL_OFF].template ReinterpretCast<DT_VALUEA>();
            auto c_val_f_t   = ub[C_VAL_OFF].ReinterpretCast<float>();
            auto c_val_h_t   = ub[C_VAL_OFF].ReinterpretCast<half>();

            AscendC::Duplicate(neg_buf_t.ReinterpretCast<int32_t>(), static_cast<int32_t>(-1), 6144);
            SyncPipeSmall<AscendC::HardEvent::V_MTE3>();
            AscendC::CrossCoreWaitFlag(3U);
            SyncPipeSmall<AscendC::HardEvent::S_MTE3>();
            DmaUbToGmSmall(out_row_gm + 1024U, reinterpret_cast<__ubuf__ const int64_t*>(neg_buf_t.GetPhyAddr()), 24576U);

            AscendC::Duplicate(final_val_t.template ReinterpretCast<int32_t>(), 0,
                static_cast<int32_t>(4096U * static_cast<uint32_t>(sizeof(DT_VALUEA)) / 4U));

            // Wake at flag 4 (C_pat ready!) -> load C_pat + CompareScalar OVERLAPPED behind AIC 0 Fixpipe(C_val)!
            AscendC::CrossCoreWaitFlag(4U);
            SyncPipeSmall<AscendC::HardEvent::S_MTE2>();
            SyncPipeSmall<AscendC::HardEvent::MTE3_MTE2>();
            SyncPipeSmall<AscendC::HardEvent::MTE3_V>();

            DmaGmToUbSmall(reinterpret_cast<__ubuf__ half*>(c_pat_h_t.GetPhyAddr()),
                reinterpret_cast<__gm__ const half*>(base_u8 + C_PAT_GM_OFF), 8192U);
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(5U);
            SyncPipeSmall<AscendC::HardEvent::MTE2_V>();

            AscendC::CompareScalar(c_mask_u8_t, c_pat_h_t, static_cast<half>(0.5f), AscendC::CMPMODE::GT, 4096U);

            // Wait INDEPENDENT flag 7 (C_val ready immediately, ZERO wait on AIV 1!) -> load C_val & emit valueC!
            AscendC::CrossCoreWaitFlag(7U);
            SyncPipeSmall<AscendC::HardEvent::S_MTE2>();
            DmaGmToUbSmall(reinterpret_cast<__ubuf__ int32_t*>(ub[C_VAL_OFF].GetPhyAddr()),
                reinterpret_cast<__gm__ const int32_t*>(val_u8), 4096U * static_cast<uint32_t>(sizeof(DT_VALUEA)));
            SyncPipeSmall<AscendC::HardEvent::MTE2_V>();
            AscendC::PipeBarrier<PIPE_V>();

            auto comp_v_t  = ub[0U].ReinterpretCast<float>();
            auto comp_vh_t = ub[0U].ReinterpretCast<half>();
            if constexpr (IS_FP32) {
                GatherMaskSingleSmall(comp_v_t, c_val_f_t, c_mask_u32_t, 4096U);
            } else {
                GatherMaskSingleU16Small(comp_vh_t, c_val_h_t, ub[C_MASK_OFF].ReinterpretCast<uint16_t>(), 4096U);
            }
            SyncPipeSmall<AscendC::HardEvent::V_S>();
            const uint32_t e3 = static_cast<uint32_t>(AscendC::GetGatherMaskRemainCount());

            if (e3 > 0U) {
                if constexpr (IS_FP32) {
                    AscendC::Adds(final_val_t.template ReinterpretCast<float>(), comp_v_t, 0.0f, static_cast<int32_t>(e3));
                } else {
                    AscendC::Adds(final_val_t.template ReinterpretCast<half>(), comp_vh_t, static_cast<half>(0.0f), static_cast<int32_t>(e3));
                }
            }
            SyncPipeSmall<AscendC::HardEvent::V_MTE3>();
            DmaUbToGmSmall(out_val_gm, reinterpret_cast<__ubuf__ const DT_VALUEA*>(final_val_t.GetPhyAddr()),
                4096U * static_cast<uint32_t>(sizeof(DT_VALUEA)));
            AscendC::CrossCoreWaitFlag(6U);
            SyncPipeSmall<AscendC::HardEvent::MTE3_S>();
        } else {
            // AIV 1: pre-fill out_col[1024..3072) (16KB) at flag 3, then compute & emit BOTH out_row & out_col!
            auto rc_grid_t = ub[GRID_OFF].ReinterpretCast<int32_t>();
            auto out_r_t   = ub[OUT_IDX_OFF].ReinterpretCast<int64_t>();
            auto out_c_t   = ub[OUT_COL_OFF].ReinterpretCast<int64_t>();

            AscendC::Duplicate(out_r_t.ReinterpretCast<int32_t>(), static_cast<int32_t>(-1), 16384);  // fills BOTH out_r & out_c!
            SyncPipeSmall<AscendC::HardEvent::V_MTE3>();
            AscendC::CrossCoreWaitFlag(3U);
            SyncPipeSmall<AscendC::HardEvent::S_MTE3>();
            DmaUbToGmSmall(out_row_gm + 5120U, reinterpret_cast<__ubuf__ const int64_t*>(out_r_t.GetPhyAddr()), 16384U);

            {
                auto* seed64 = reinterpret_cast<__ubuf__ uint64_t*>(rc_grid_t.GetPhyAddr());
                for (uint32_t i = 0U; i < 4U; ++i) {
                    seed64[i] = (static_cast<uint64_t>(2U * i + 1U) << 32U) | (2U * i);
                }
            }
            AscendC::Duplicate(ub[MASK63_OFF].ReinterpretCast<int32_t>(), 63, 64);
            SyncPipeSmall<AscendC::HardEvent::S_V>();
            for (uint32_t len = 8U; len < 4096U; len <<= 1U) {
                AscendC::Adds(rc_grid_t[len], rc_grid_t, static_cast<int32_t>(len), static_cast<int32_t>(len));
                if ((len << 1U) < 4096U) {
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }

            // Wake at flag 4 (C_pat ready!) -> 100% independent of C_val!
            AscendC::CrossCoreWaitFlag(4U);
            SyncPipeSmall<AscendC::HardEvent::S_MTE2>();
            SyncPipeSmall<AscendC::HardEvent::MTE3_V>();

            DmaGmToUbSmall(reinterpret_cast<__ubuf__ half*>(c_pat_h_t.GetPhyAddr()),
                reinterpret_cast<__gm__ const half*>(base_u8 + C_PAT_GM_OFF), 8192U);
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(5U);
            SyncPipeSmall<AscendC::HardEvent::MTE2_V>();

            AscendC::CompareScalar(c_mask_u8_t, c_pat_h_t, static_cast<half>(0.5f), AscendC::CMPMODE::GT, 4096U);
            AscendC::PipeBarrier<PIPE_V>();

            auto comp_rc_t = ub[16384U].ReinterpretCast<int32_t>();
            GatherMaskSingleSmall(comp_rc_t, rc_grid_t, c_mask_u32_t, 4096U);
            SyncPipeSmall<AscendC::HardEvent::V_S>();
            const uint32_t e3 = static_cast<uint32_t>(AscendC::GetGatherMaskRemainCount());

            if (e3 > 0U) {
                const uint32_t e3_al64 = AlignUpSmall(e3, 64U);
                auto rows_u32_t = ub[C_VAL_OFF].ReinterpretCast<uint32_t>();
                auto cols_u32_t = ub[COLS_U32_OFF].ReinterpretCast<uint32_t>();
                AscendC::ShiftRight(rows_u32_t, comp_rc_t.ReinterpretCast<uint32_t>(), 6U, static_cast<int32_t>(e3_al64));
                AscendC::And(cols_u32_t.ReinterpretCast<uint16_t>(), comp_rc_t.ReinterpretCast<uint16_t>(),
                    ub[MASK63_OFF].ReinterpretCast<uint16_t>(), 128ULL,
                    static_cast<uint8_t>(e3_al64 >> 6U), {1, 1, 1, 8, 8, 0});
                AscendC::ResetMask();
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(out_r_t, rows_u32_t.ReinterpretCast<int32_t>(), AscendC::RoundMode::CAST_NONE, e3);
                AscendC::Cast(out_c_t, cols_u32_t.ReinterpretCast<int32_t>(), AscendC::RoundMode::CAST_NONE, e3);
            }
            SyncPipeSmall<AscendC::HardEvent::V_MTE3>();
            auto* out_r_p = reinterpret_cast<__ubuf__ const int64_t*>(out_r_t.GetPhyAddr());
            auto* out_c_p = reinterpret_cast<__ubuf__ const int64_t*>(out_c_t.GetPhyAddr());
            if (__builtin_expect(e3 <= 1024U, 1)) {
                DmaUbToGmSmall(out_row_gm, out_r_p, 8192U);
                DmaUbToGmSmall(out_row_gm + 4096U, out_c_p, 8192U);
                AscendC::CrossCoreWaitFlag(7U);
                AscendC::CrossCoreWaitFlag(6U);
                SyncPipeSmall<AscendC::HardEvent::S_MTE3>();
                DmaUbToGmSmall(out_row_gm + 7168U, out_c_p + 1024U, 8192U);
            } else {
                AscendC::CrossCoreWaitFlag(7U);
                AscendC::CrossCoreWaitFlag(6U);
                SyncPipeSmall<AscendC::HardEvent::S_MTE3>();
                DmaUbToGmSmall(out_row_gm, out_r_p, 65536U);
            }
            SyncPipeSmall<AscendC::HardEvent::MTE3_S>();
        }
    }
}

// =========================================================================
// 2C. 1-Core AIV_ONLY Zero-Barrier B-ELL + vgather + vbitsort Kernel (C1/C7)
//     - ZERO AIC, ZERO barriers, ZERO SetScheduleMode, ZERO GM scratch!
//     - ZERO A scalar loop! ONLY B (E2=200) scattered into B-ELL (1 store/edge!)
//     - FP32: uint64_t B-ELL (1 64b store/edge, direct vgather -> 0 vreducev2!)
//     - FP16: uint32_t B-ELL (1 32b store/edge, 4 edges/64b read!)
//     - Hardware vbitsort + vmrgsort4 + L1 64-bit exact bitmask dedup!
//     - Single contiguous 64KB copy_ubuf_to_gm for out_row+out_col + valueC!
// =========================================================================
__aicore__ inline void BuildIotaByteOffSmall(
    const AscendC::LocalTensor<int32_t>& dst_i32,
    uint32_t start_elem,
    uint32_t count_al64)
{
    SyncPipeSmall<AscendC::HardEvent::V_S>();
    auto seed64 = reinterpret_cast<__ubuf__ uint64_t*>(dst_i32.GetPhyAddr());
    for (uint32_t i = 0U; i < 8U; ++i) {
        const uint32_t v0 = (start_elem + 2U * i) * 4U;
        const uint32_t v1 = v0 + 4U;
        seed64[i] = (static_cast<uint64_t>(v1) << 32U) | static_cast<uint64_t>(v0);
    }
    SyncPipeSmall<AscendC::HardEvent::S_V>();
    AscendC::Adds(dst_i32[16], dst_i32[0], static_cast<int32_t>(64), 16);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(dst_i32[32], dst_i32[0], static_cast<int32_t>(128), 32);
    AscendC::PipeBarrier<PIPE_V>();
    for (uint32_t len = 64U; len < count_al64; len <<= 2U) {
        for (uint32_t k = 1U; k <= 3U; ++k) {
            const uint32_t off = k * len;
            if (off >= count_al64) break;
            const uint32_t step = MinU32Small(len, count_al64 - off);
            AscendC::Adds(dst_i32[off], dst_i32[0], static_cast<int32_t>(off * 4U), static_cast<int32_t>(step));
        }
        AscendC::PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline __ubuf__ float* SortProposalsSmall(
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
                const uint32_t dst_ub_off = (cur_dst == bufA_p) ? bufA_off : bufB_off;
                const uint32_t src_ub_off = (cur_src == bufA_p) ? bufA_off : bufB_off;
                AscendC::Adds(ub[dst_ub_off + off_prop * 8U].ReinterpretCast<int32_t>(),
                    ub[src_ub_off + off_prop * 8U].ReinterpretCast<int32_t>(),
                    static_cast<int32_t>(0), static_cast<int32_t>(last_len * 2U));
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

__aicore__ inline uint32_t SortAndDedupSmall2048(
    const AscendC::LocalTensor<uint8_t>& ub,
    uint32_t p_stored,
    uint32_t p_real)
{
    if (p_real == 0U) return 0U;

    constexpr uint32_t ACC_KEY_OFF    = 0U;      // 8 KB [0..8KB)
    constexpr uint32_t ACC_VAL_OFF    = 8192U;   // 8 KB [8..16KB)
    constexpr uint32_t BUFA_OFF       = 16384U;  // 16 KB [16..32KB)
    constexpr uint32_t BUFB_OFF       = 32768U;  // 16 KB [32..48KB)
    constexpr uint32_t SKEY_OFF       = 49152U;  // 8.5 KB [48..56.5KB)
    constexpr uint32_t SVAL_OFF       = 57600U;  // 8.5 KB [56.25..64.5KB)
    constexpr uint32_t MASK_SLOTS_OFF = 66560U;  // 12 * 256 B = 3072 B
    constexpr uint32_t IS_LAST_OFF    = 69632U;  // 256 B

    auto acc_key_t = ub[ACC_KEY_OFF].ReinterpretCast<float>();
    auto acc_val_t = ub[ACC_VAL_OFF].ReinterpretCast<float>();

    const uint32_t p_pad = AlignUpSmall(MaxU32Small(p_stored, p_real), 32U);
    if (p_pad > p_stored) {
        SyncPipeSmall<AscendC::HardEvent::V_S>();
        auto kp = reinterpret_cast<__ubuf__ uint32_t*>(acc_key_t.GetPhyAddr());
        auto vp = reinterpret_cast<__ubuf__ uint32_t*>(acc_val_t.GetPhyAddr());
        for (uint32_t i = p_stored; i < p_pad; ++i) {
            kp[i] = 0U;
            vp[i] = 0U;
        }
        SyncPipeSmall<AscendC::HardEvent::S_V>();
    }

    __ubuf__ float* cur_src = SortProposalsSmall(ub,
        reinterpret_cast<__ubuf__ float*>(acc_key_t.GetPhyAddr()),
        reinterpret_cast<__ubuf__ uint32_t*>(acc_val_t.GetPhyAddr()),
        BUFA_OFF, BUFB_OFF, p_pad);

    const uint32_t p_al64 = AlignUpSmall(p_real, 64U);
    auto s_key_t = ub[SKEY_OFF].ReinterpretCast<float>();
    auto s_val_t = ub[SVAL_OFF].ReinterpretCast<float>();
    AscendC::Duplicate(s_key_t, -1.0f, static_cast<int32_t>(p_al64 + 64U));
    AscendC::Duplicate(s_val_t, 0.0f, 64);
    AscendC::PipeBarrier<PIPE_V>();

    {
        auto src_u32_p = reinterpret_cast<__ubuf__ uint32_t*>(cur_src);
        auto dk_u32_p  = reinterpret_cast<__ubuf__ uint32_t*>(s_key_t[64].GetPhyAddr());
        auto dv_u32_p  = reinterpret_cast<__ubuf__ uint32_t*>(s_val_t[64].GetPhyAddr());
        AscendC::SetMaskCount();
        AscendC::SetVectorMask<uint32_t, AscendC::MaskMode::COUNTER>(0ULL, static_cast<uint64_t>(p_real * 2U));
        vreducev2(dk_u32_p, src_u32_p, src_u32_p, 1U, 1U, 1U, 8U, 0U);
        vreducev2(dv_u32_p, src_u32_p, src_u32_p, 1U, 1U, 2U, 8U, 0U);
        AscendC::SetMaskNorm();
        AscendC::ResetMask();
    }
    AscendC::PipeBarrier<PIPE_V>();

    if (p_real == 1U) {
        AscendC::Adds(acc_key_t.ReinterpretCast<int32_t>(), s_key_t[64].ReinterpretCast<int32_t>(), 0, 64);
        AscendC::Adds(acc_val_t.ReinterpretCast<int32_t>(), s_val_t[64].ReinterpretCast<int32_t>(), 0, 64);
        return 1U;
    }

    auto base_off_t = ub[0U].ReinterpretCast<int32_t>();
    auto sh_off_t   = ub[8192U].ReinterpretCast<int32_t>();
    auto sh_key_t   = ub[16384U].ReinterpretCast<float>();
    auto sh_val_t   = ub[24576U].ReinterpretCast<float>();
    auto tmp_add_t  = ub[32768U].ReinterpretCast<float>();
    auto mask0_t    = ub[MASK_SLOTS_OFF].ReinterpretCast<uint8_t>();

    BuildIotaByteOffSmall(base_off_t, 64U, p_al64);

    AscendC::Adds(sh_off_t, base_off_t, static_cast<int32_t>(-4), static_cast<int32_t>(p_al64));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Gather(sh_key_t, s_key_t, sh_off_t.ReinterpretCast<uint32_t>(), 0U, p_al64);
    AscendC::Gather(sh_val_t, s_val_t, sh_off_t.ReinterpretCast<uint32_t>(), 0U, p_al64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Compare(mask0_t, s_key_t[64], sh_key_t, AscendC::CMPMODE::EQ, p_al64);
    SyncPipeSmall<AscendC::HardEvent::V_S>();

    const uint32_t n_words = p_al64 >> 6U;
    uint64_t eq_cur[32];
    auto mask0_u64 = reinterpret_cast<__ubuf__ uint64_t*>(mask0_t.GetPhyAddr());
    uint64_t any_eq1 = 0ULL;
    const uint32_t last_w = p_real >> 6U;
    const uint32_t rem_b  = p_real & 63U;
    for (uint32_t w = 0U; w < n_words; ++w) {
        uint64_t v = mask0_u64[w];
        if (w == last_w) {
            v &= (rem_b != 0U) ? ((1ULL << rem_b) - 1ULL) : 0ULL;
            mask0_u64[w] = v;
        } else if (w > last_w) {
            v = 0ULL;
            mask0_u64[w] = 0ULL;
        }
        eq_cur[w] = v;
        any_eq1 |= v;
    }

    if (any_eq1 == 0ULL) {
        AscendC::Adds(acc_key_t.ReinterpretCast<int32_t>(), s_key_t[64].ReinterpretCast<int32_t>(), 0, static_cast<int32_t>(p_al64));
        AscendC::Adds(acc_val_t.ReinterpretCast<int32_t>(), s_val_t[64].ReinterpretCast<int32_t>(), 0, static_cast<int32_t>(p_al64));
        return p_real;
    }

    auto is_last_u64 = reinterpret_cast<__ubuf__ uint64_t*>(ub[IS_LAST_OFF].GetPhyAddr());
    for (uint32_t w = 0U; w < n_words; ++w) {
        const uint64_t hi_bit = (w + 1U < n_words) ? ((eq_cur[w + 1U] & 1ULL) << 63U) : 0ULL;
        is_last_u64[w] = ~((eq_cur[w] >> 1U) | hi_bit);
    }

    uint32_t num_lv = 1U;
    uint32_t d_prev = 1U;
    while (num_lv < 12U && (d_prev << 1U) < p_real) {
        uint64_t any_nxt = 0ULL;
        auto dst_u64 = reinterpret_cast<__ubuf__ uint64_t*>(ub[MASK_SLOTS_OFF + num_lv * 256U].GetPhyAddr());
        if (d_prev < 64U) {
            const uint32_t rsh = 64U - d_prev;
            uint64_t prev_w = 0ULL;
            for (uint32_t w = 0U; w < n_words; ++w) {
                const uint64_t cur_w = eq_cur[w];
                const uint64_t nw = cur_w & ((cur_w << d_prev) | (prev_w >> rsh));
                prev_w = cur_w;
                eq_cur[w] = nw;
                dst_u64[w] = nw;
                any_nxt |= nw;
            }
        } else {
            const uint32_t ws = d_prev >> 6U;
            for (uint32_t w = n_words; w > 0U; --w) {
                const uint32_t wi = w - 1U;
                const uint64_t nw = (wi >= ws) ? (eq_cur[wi] & eq_cur[wi - ws]) : 0ULL;
                eq_cur[wi] = nw;
                dst_u64[wi] = nw;
                any_nxt |= nw;
            }
        }
        if (any_nxt == 0ULL) break;
        ++num_lv;
        d_prev <<= 1U;
    }
    SyncPipeSmall<AscendC::HardEvent::S_V>();

    for (uint32_t lv = 0U; lv < num_lv; ++lv) {
        const uint32_t d = 1U << lv;
        auto cur_mask_t = ub[MASK_SLOTS_OFF + lv * 256U].ReinterpretCast<uint8_t>();
        if (lv == 0U) {
            AscendC::Select(tmp_add_t, cur_mask_t, sh_val_t, 0.0f,
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, p_al64);
        } else if (d >= 8U && d <= 64U) {
            AscendC::Select(tmp_add_t, cur_mask_t, s_val_t[64U - d], 0.0f,
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, p_al64);
        } else {
            AscendC::Adds(sh_off_t, base_off_t, -static_cast<int32_t>(d * 4U), static_cast<int32_t>(p_al64));
            AscendC::PipeBarrier<PIPE_V>();
            if (d > 64U) {
                AscendC::Maxs(sh_off_t, sh_off_t, static_cast<int32_t>(0), static_cast<int32_t>(p_al64));
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Gather(sh_val_t, s_val_t, sh_off_t.ReinterpretCast<uint32_t>(), 0U, p_al64);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Select(tmp_add_t, cur_mask_t, sh_val_t, 0.0f,
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, p_al64);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(s_val_t[64], s_val_t[64], tmp_add_t, static_cast<int32_t>(p_al64));
        AscendC::PipeBarrier<PIPE_V>();
    }

    auto is_last_mask_t = ub[IS_LAST_OFF].ReinterpretCast<uint32_t>();
    uint64_t cnt64 = 0ULL;
    AscendC::GatherMask(acc_key_t, s_key_t[64], is_last_mask_t,
        true, p_real, {1, 1, 8, 0}, cnt64);
    GatherMaskSingleSmall(acc_val_t, s_val_t[64], is_last_mask_t, p_real);
    return static_cast<uint32_t>(cnt64);
}

template <typename DT_VALUEA>
__aicore__ inline void ProcessSmall64Bell1Core(
    const AscendC::LocalTensor<uint8_t>& ub,
    uint32_t M, uint32_t K, uint32_t N,
    uint32_t E1, uint32_t E2, uint32_t U,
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
    (void)M;
    (void)N;
    (void)U;
    (void)out_col_gm;
    constexpr bool IS_FP32 = (sizeof(DT_VALUEA) == sizeof(float));
    constexpr uint32_t BELL_W = 16U;
    constexpr uint32_t SORT_CAP = 2048U;
    constexpr float SCORE_BASE = 8388608.0f;

    const uint32_t e1_al64  = AlignUpSmall(MaxU32Small(E1, 1U), 64U);
    const uint32_t e1_al128 = AlignUpSmall(MaxU32Small(E1, 1U), 128U);
    const uint32_t e2_al64  = AlignUpSmall(MaxU32Small(E2, 1U), 64U);
    const uint32_t e1_al8   = AlignUpSmall(MaxU32Small(E1, 1U), 8U);
    const uint32_t e2_al8   = AlignUpSmall(MaxU32Small(E2, 1U), 8U);

    // Persistent top-of-UB output buffers [96KB..181KB), pre-initialized overlapped behind MTE2!
    constexpr uint32_t OUT_ALL_R_OFF = 98304U;   // 32 KB [96..128KB)
    constexpr uint32_t OUT_ALL_C_OFF = 131072U;  // 32 KB [128..160KB) (contiguous!)
    constexpr uint32_t FINAL_VAL_OFF = 163840U;  // 16 KB [160..176KB)
    constexpr uint32_t MASK63_OFF    = 180224U;  // 256 B
    constexpr uint32_t BASE_OFF      = 180480U;  // 256 B

    constexpr uint32_t ACC_KEY_OFF = 0U;      // 8 KB
    constexpr uint32_t ACC_VAL_OFF = 8192U;   // 8 KB
    constexpr uint32_t B_ELL_OFF   = 16384U;  // <= 8.5 KB (65 * 16 * 8 = 8320 B f32 / 4160 B f16)
    constexpr uint32_t A_BASE_OFF  = 25600U;

    uint32_t ao = A_BASE_OFF;
    const uint32_t a_val_off    = ao; ao += e1_al128 * 4U;
    const uint32_t a_rscore_off = ao; ao += e1_al128 * 4U;
    const uint32_t a_koff_off   = ao; ao += e1_al128 * 4U;
    const uint32_t stage_off    = ao;
    const uint32_t raw_rb_off   = ao; ao += AlignUp32Small(e2_al64 * 16U);
    const uint32_t raw_ra_off   = ao; ao += AlignUp32Small(e1_al64 * 16U);
    const uint32_t raw_vb_off   = ao; ao += AlignUp32Small(e2_al64 * 4U);
    const uint32_t raw_va_h_off = ao; ao += AlignUp32Small(e1_al64 * 2U);
    const uint32_t u32_rb_off   = ao; ao += e2_al64 * 4U;
    const uint32_t u32_cb_off   = ao; ao += e2_al64 * 4U;
    const uint32_t f32_ra_off   = ao; ao += e1_al64 * 4U;
    const uint32_t f32_ca_off   = ao; ao += e1_al64 * 4U;
    const uint32_t b_kn16_off   = ao; ao += AlignUp32Small(e2_al64 * 2U);
    const uint32_t vm0_off      = ao; ao += 256U;
    const uint32_t vm1_off      = ao;

    const bool coal_b = ((E2 & 3U) == 0U);
    const bool coal_a = ((E1 & 3U) == 0U);
    auto raw_rb_t = ub[raw_rb_off].ReinterpretCast<int64_t>();
    auto raw_cb_t = ub[raw_rb_off + (coal_b ? (E2 * 8U) : (e2_al64 * 8U))].ReinterpretCast<int64_t>();
    auto raw_ra_t = ub[raw_ra_off].ReinterpretCast<int64_t>();
    auto raw_ca_t = ub[raw_ra_off + (coal_a ? (E1 * 8U) : (e1_al64 * 8U))].ReinterpretCast<int64_t>();

    // 1. Issue all input loads via raw DMA (ZERO DataCopyPad C++ bloat!)
    if (coal_b) {
        LoadGmRawSmall(reinterpret_cast<__ubuf__ int64_t*>(raw_rb_t.GetPhyAddr()), rowB_gm, E2 * 2U);
    } else {
        LoadGmRawSmall(reinterpret_cast<__ubuf__ int64_t*>(raw_rb_t.GetPhyAddr()), rowB_gm, E2);
        LoadGmRawSmall(reinterpret_cast<__ubuf__ int64_t*>(raw_cb_t.GetPhyAddr()), colB_gm, E2);
    }
    LoadGmRawSmall(reinterpret_cast<__ubuf__ DT_VALUEA*>(ub[raw_vb_off].GetPhyAddr()), valB_gm, E2);
    if (coal_a) {
        LoadGmRawSmall(reinterpret_cast<__ubuf__ int64_t*>(raw_ra_t.GetPhyAddr()), rowA_gm, E1 * 2U);
    } else {
        LoadGmRawSmall(reinterpret_cast<__ubuf__ int64_t*>(raw_ra_t.GetPhyAddr()), rowA_gm, E1);
        LoadGmRawSmall(reinterpret_cast<__ubuf__ int64_t*>(raw_ca_t.GetPhyAddr()), colA_gm, E1);
    }
    if constexpr (IS_FP32) {
        LoadGmRawSmall(reinterpret_cast<__ubuf__ float*>(ub[a_val_off].GetPhyAddr()),
            reinterpret_cast<__gm__ const float*>(valA_gm), E1);
    } else {
        LoadGmRawSmall(reinterpret_cast<__ubuf__ half*>(ub[raw_va_h_off].GetPhyAddr()),
            reinterpret_cast<__gm__ const half*>(valA_gm), E1);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    // 2. Overlapped behind MTE2: init output buffers (-1 / 0) + B-ELL sentinels + constants!
    auto out_r_t     = ub[OUT_ALL_R_OFF].ReinterpretCast<int64_t>();
    auto out_c_t     = ub[OUT_ALL_C_OFF].ReinterpretCast<int64_t>();
    auto final_val_t = ub[FINAL_VAL_OFF].template ReinterpretCast<DT_VALUEA>();
    auto base_t      = ub[BASE_OFF].ReinterpretCast<float>();

    AscendC::Duplicate(out_r_t.ReinterpretCast<int32_t>(), static_cast<int32_t>(-1), 16384);
    AscendC::Duplicate(final_val_t.template ReinterpretCast<int32_t>(), 0,
        static_cast<int32_t>(4096U * static_cast<uint32_t>(sizeof(DT_VALUEA)) / 4U));
    AscendC::Duplicate(ub[MASK63_OFF].ReinterpretCast<int32_t>(), 63, 64);
    AscendC::Duplicate(base_t, SCORE_BASE, 64);
    if constexpr (IS_FP32) {
        auto b_ell_i32 = ub[B_ELL_OFF].ReinterpretCast<int32_t>();
        uint64_t mask_even[2] = {0x5555555555555555ULL, 0ULL};
        AscendC::Duplicate(b_ell_i32, 0, static_cast<int32_t>((K + 1U) * BELL_W * 2U));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Duplicate(b_ell_i32, static_cast<int32_t>(-1), mask_even,
            static_cast<uint8_t>((AlignUpSmall((K + 1U) * BELL_W * 2U, 64U)) >> 6U), 1U, 8U);
        AscendC::ResetMask();
    } else {
        AscendC::Duplicate(ub[B_ELL_OFF].ReinterpretCast<int32_t>(), static_cast<int32_t>(0x0000FFFF),
            static_cast<int32_t>((K + 1U) * BELL_W));
    }

    uint64_t deg64[8];
    for (uint32_t i = 0U; i < 8U; ++i) deg64[i] = 0ULL;
    uint8_t* deg = reinterpret_cast<uint8_t*>(deg64);

    // 3. PIPE_V prep for BOTH B (pack uint16_t kn) and A (a_rscore + a_koff with bounds check) in 1 pass!
    auto u32_rb_t   = ub[u32_rb_off].ReinterpretCast<uint32_t>();
    auto u32_cb_t   = ub[u32_cb_off].ReinterpretCast<uint32_t>();
    auto b_kn16_t   = ub[b_kn16_off].ReinterpretCast<int16_t>();
    auto f32_ra_t   = ub[f32_ra_off].ReinterpretCast<float>();
    auto f32_ca_t   = ub[f32_ca_off].ReinterpretCast<float>();
    auto a_val_t    = ub[a_val_off].ReinterpretCast<float>();
    auto a_rscore_t = ub[a_rscore_off].ReinterpretCast<float>();
    auto a_koff_t   = ub[a_koff_off].ReinterpretCast<uint32_t>();
    auto vm0_t      = ub[vm0_off].ReinterpretCast<uint8_t>();
    auto vm1_t      = ub[vm1_off].ReinterpretCast<uint8_t>();
    auto rb_i32     = u32_rb_t.ReinterpretCast<int32_t>();
    auto cb_i32     = u32_cb_t.ReinterpretCast<int32_t>();

    constexpr uint32_t ROW_STRIDE_BYTES = IS_FP32 ? (BELL_W * 8U) : (BELL_W * 4U);  // 128B f32 / 64B f16
    const uint32_t sent_off = K * ROW_STRIDE_BYTES;

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Cast(rb_i32, raw_rb_t, AscendC::RoundMode::CAST_NONE, e2_al8);
    AscendC::Cast(cb_i32, raw_cb_t, AscendC::RoundMode::CAST_NONE, e2_al8);
    AscendC::Cast(f32_ra_t, raw_ra_t, AscendC::RoundMode::CAST_RINT, static_cast<int32_t>(E1));
    AscendC::Cast(f32_ca_t, raw_ca_t, AscendC::RoundMode::CAST_RINT, static_cast<int32_t>(E1));
    if constexpr (!IS_FP32) {
        AscendC::Cast(a_val_t, ub[raw_va_h_off].ReinterpretCast<half>(), AscendC::RoundMode::CAST_NONE, AlignUpSmall(E1, 16U));
    }
    AscendC::PipeBarrier<PIPE_V>();

    // Pack B (k, n) -> uint16_t ((k_clamp+1)<<8)|(n_clamp+1) AND compute valid_a mask in parallel!
    AscendC::Maxs(rb_i32, rb_i32, static_cast<int32_t>(-1), static_cast<int32_t>(e2_al64));
    AscendC::Maxs(cb_i32, cb_i32, static_cast<int32_t>(-1), static_cast<int32_t>(e2_al64));
    AscendC::CompareScalar(vm0_t, f32_ra_t, 0.0f, AscendC::CMPMODE::GE, e1_al64);
    AscendC::CompareScalar(vm1_t, f32_ra_t, 64.0f, AscendC::CMPMODE::LT, e1_al64);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Mins(rb_i32, rb_i32, 64, static_cast<int32_t>(e2_al64));
    AscendC::Mins(cb_i32, cb_i32, 64, static_cast<int32_t>(e2_al64));
    AscendC::And(vm0_t.ReinterpretCast<uint16_t>(), vm0_t.ReinterpretCast<uint16_t>(),
        vm1_t.ReinterpretCast<uint16_t>(), static_cast<int32_t>(e1_al64 >> 4U));
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Adds(rb_i32, rb_i32, 1, static_cast<int32_t>(e2_al64));
    AscendC::Adds(cb_i32, cb_i32, 1, static_cast<int32_t>(e2_al64));
    AscendC::CompareScalar(vm1_t, f32_ca_t, 0.0f, AscendC::CMPMODE::GE, e1_al64);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::ShiftLeft(u32_rb_t, u32_rb_t, 8U, static_cast<int32_t>(e2_al64));
    AscendC::And(vm0_t.ReinterpretCast<uint16_t>(), vm0_t.ReinterpretCast<uint16_t>(),
        vm1_t.ReinterpretCast<uint16_t>(), static_cast<int32_t>(e1_al64 >> 4U));
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Add(rb_i32, rb_i32, cb_i32, static_cast<int32_t>(e2_al64));
    AscendC::CompareScalar(vm1_t, f32_ca_t, static_cast<float>(static_cast<int32_t>(K)), AscendC::CMPMODE::LT, e1_al64);
    AscendC::Muls(f32_ra_t, f32_ra_t, 64.0f, static_cast<int32_t>(e1_al64));
    AscendC::Muls(f32_ca_t, f32_ca_t, static_cast<float>(static_cast<int32_t>(ROW_STRIDE_BYTES)), static_cast<int32_t>(e1_al64));
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Cast(b_kn16_t, rb_i32, AscendC::RoundMode::CAST_NONE, e2_al64);
    AscendC::And(vm0_t.ReinterpretCast<uint16_t>(), vm0_t.ReinterpretCast<uint16_t>(),
        vm1_t.ReinterpretCast<uint16_t>(), static_cast<int32_t>(e1_al64 >> 4U));
    AscendC::Sub(a_rscore_t, base_t, f32_ra_t,
        64ULL, static_cast<uint8_t>(e1_al64 >> 6U), {1, 1, 1, 8, 0, 8});
    AscendC::ResetMask();
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Select(f32_ca_t, vm0_t, f32_ca_t, static_cast<float>(static_cast<int32_t>(sent_off)),
        AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, e1_al64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(a_koff_t.ReinterpretCast<int32_t>(), f32_ca_t, AscendC::RoundMode::CAST_RINT, e1_al64);
    SyncPipeSmall<AscendC::HardEvent::V_S>();

    // Pad tail [E1..e1_al128) of a_koff with sent_off
    {
        auto koff_p = reinterpret_cast<__ubuf__ uint32_t*>(a_koff_t.GetPhyAddr());
        for (uint32_t i = E1; i < e1_al128; ++i) koff_p[i] = sent_off;
    }

    // 4. THE ONLY SCALAR LOOP: scatter B (E2=200) into B-ELL[K+1][16] (1 store/edge, 4 kn/64b read!)
    const auto* __restrict__ kn64_p = reinterpret_cast<const __ubuf__ uint64_t*>(b_kn16_t.GetPhyAddr());
    const auto* __restrict__ kn16_p = reinterpret_cast<const __ubuf__ uint16_t*>(b_kn16_t.GetPhyAddr());
    const uint32_t quads = E2 >> 2U;
    uint32_t max_deg = 0U;
    bool overflow = false;

    if constexpr (IS_FP32) {
        auto* __restrict__ b_nv64_p = reinterpret_cast<__ubuf__ uint64_t*>(ub[B_ELL_OFF].GetPhyAddr());
        const auto* __restrict__ vb64_p = reinterpret_cast<const __ubuf__ uint64_t*>(ub[raw_vb_off].GetPhyAddr());
        const auto* __restrict__ vb32_p = reinterpret_cast<const __ubuf__ uint32_t*>(ub[raw_vb_off].GetPhyAddr());
        for (uint32_t q = 0U; q < quads; ++q) {
            const uint64_t kn4 = kn64_p[q];
            const uint64_t v01 = vb64_p[q * 2U];
            const uint64_t v23 = vb64_p[q * 2U + 1U];
            uint32_t p, k0, n0, d;

            p = static_cast<uint32_t>(kn4 & 0xFFFFULL); k0 = (p >> 8U) - 1U; n0 = (p & 0xFFU) - 1U;
            if (k0 < K && n0 < 64U) { d = deg[k0]; if (d < BELL_W) { deg[k0] = static_cast<uint8_t>(d + 1U); if (d + 1U > max_deg) max_deg = d + 1U; b_nv64_p[(k0 << 4U) | d] = (static_cast<uint64_t>(static_cast<uint32_t>(v01)) << 32U) | n0; } else overflow = true; }

            p = static_cast<uint32_t>((kn4 >> 16U) & 0xFFFFULL); k0 = (p >> 8U) - 1U; n0 = (p & 0xFFU) - 1U;
            if (k0 < K && n0 < 64U) { d = deg[k0]; if (d < BELL_W) { deg[k0] = static_cast<uint8_t>(d + 1U); if (d + 1U > max_deg) max_deg = d + 1U; b_nv64_p[(k0 << 4U) | d] = (v01 & 0xFFFFFFFF00000000ULL) | n0; } else overflow = true; }

            p = static_cast<uint32_t>((kn4 >> 32U) & 0xFFFFULL); k0 = (p >> 8U) - 1U; n0 = (p & 0xFFU) - 1U;
            if (k0 < K && n0 < 64U) { d = deg[k0]; if (d < BELL_W) { deg[k0] = static_cast<uint8_t>(d + 1U); if (d + 1U > max_deg) max_deg = d + 1U; b_nv64_p[(k0 << 4U) | d] = (static_cast<uint64_t>(static_cast<uint32_t>(v23)) << 32U) | n0; } else overflow = true; }

            p = static_cast<uint32_t>(kn4 >> 48U); k0 = (p >> 8U) - 1U; n0 = (p & 0xFFU) - 1U;
            if (k0 < K && n0 < 64U) { d = deg[k0]; if (d < BELL_W) { deg[k0] = static_cast<uint8_t>(d + 1U); if (d + 1U > max_deg) max_deg = d + 1U; b_nv64_p[(k0 << 4U) | d] = (v23 & 0xFFFFFFFF00000000ULL) | n0; } else overflow = true; }
        }
        for (uint32_t i = quads << 2U; i < E2; ++i) {
            const uint32_t p = kn16_p[i];
            const uint32_t k0 = (p >> 8U) - 1U;
            const uint32_t n0 = (p & 0xFFU) - 1U;
            if (k0 < K && n0 < 64U) {
                const uint32_t d = deg[k0];
                if (d < BELL_W) {
                    deg[k0] = static_cast<uint8_t>(d + 1U);
                    if (d + 1U > max_deg) max_deg = d + 1U;
                    b_nv64_p[(k0 << 4U) | d] = (static_cast<uint64_t>(vb32_p[i]) << 32U) | n0;
                } else overflow = true;
            }
        }
    } else {
        auto* __restrict__ b_nv32_p = reinterpret_cast<__ubuf__ uint32_t*>(ub[B_ELL_OFF].GetPhyAddr());
        const auto* __restrict__ vh64_p = reinterpret_cast<const __ubuf__ uint64_t*>(ub[raw_vb_off].GetPhyAddr());
        const auto* __restrict__ vh16_p = reinterpret_cast<const __ubuf__ uint16_t*>(ub[raw_vb_off].GetPhyAddr());
        for (uint32_t q = 0U; q < quads; ++q) {
            const uint64_t kn4 = kn64_p[q];
            const uint64_t vh4 = vh64_p[q];
            uint32_t p, k0, n0, d;

            p = static_cast<uint32_t>(kn4 & 0xFFFFULL); k0 = (p >> 8U) - 1U; n0 = (p & 0xFFU) - 1U;
            if (k0 < K && n0 < 64U) { d = deg[k0]; if (d < BELL_W) { deg[k0] = static_cast<uint8_t>(d + 1U); if (d + 1U > max_deg) max_deg = d + 1U; b_nv32_p[(k0 << 4U) | d] = (static_cast<uint32_t>(vh4 & 0xFFFFULL) << 16U) | n0; } else overflow = true; }

            p = static_cast<uint32_t>((kn4 >> 16U) & 0xFFFFULL); k0 = (p >> 8U) - 1U; n0 = (p & 0xFFU) - 1U;
            if (k0 < K && n0 < 64U) { d = deg[k0]; if (d < BELL_W) { deg[k0] = static_cast<uint8_t>(d + 1U); if (d + 1U > max_deg) max_deg = d + 1U; b_nv32_p[(k0 << 4U) | d] = (static_cast<uint32_t>((vh4 >> 16U) & 0xFFFFULL) << 16U) | n0; } else overflow = true; }

            p = static_cast<uint32_t>((kn4 >> 32U) & 0xFFFFULL); k0 = (p >> 8U) - 1U; n0 = (p & 0xFFU) - 1U;
            if (k0 < K && n0 < 64U) { d = deg[k0]; if (d < BELL_W) { deg[k0] = static_cast<uint8_t>(d + 1U); if (d + 1U > max_deg) max_deg = d + 1U; b_nv32_p[(k0 << 4U) | d] = (static_cast<uint32_t>((vh4 >> 32U) & 0xFFFFULL) << 16U) | n0; } else overflow = true; }

            p = static_cast<uint32_t>(kn4 >> 48U); k0 = (p >> 8U) - 1U; n0 = (p & 0xFFU) - 1U;
            if (k0 < K && n0 < 64U) { d = deg[k0]; if (d < BELL_W) { deg[k0] = static_cast<uint8_t>(d + 1U); if (d + 1U > max_deg) max_deg = d + 1U; b_nv32_p[(k0 << 4U) | d] = (static_cast<uint32_t>(vh4 >> 48U) << 16U) | n0; } else overflow = true; }
        }
        for (uint32_t i = quads << 2U; i < E2; ++i) {
            const uint32_t p = kn16_p[i];
            const uint32_t k0 = (p >> 8U) - 1U;
            const uint32_t n0 = (p & 0xFFU) - 1U;
            if (k0 < K && n0 < 64U) {
                const uint32_t d = deg[k0];
                if (d < BELL_W) {
                    deg[k0] = static_cast<uint8_t>(d + 1U);
                    if (d + 1U > max_deg) max_deg = d + 1U;
                    b_nv32_p[(k0 << 4U) | d] = (static_cast<uint32_t>(vh16_p[i]) << 16U) | n0;
                } else overflow = true;
            }
        }
    }
    SyncPipeSmall<AscendC::HardEvent::S_V>();

    // 5. 100% Vector vgather + vmul + GatherMask proposal generation!
    auto acc_key_t = ub[ACC_KEY_OFF].ReinterpretCast<float>();
    auto acc_val_t = ub[ACC_VAL_OFF].ReinterpretCast<float>();
    uint32_t p_stored = 0U;
    uint32_t p_real   = 0U;

    if (!overflow && max_deg > 0U) {
        const uint32_t g_n_off      = stage_off;
        const uint32_t g_n16_off    = g_n_off   + e1_al128 * 4U;
        const uint32_t g_vh_off     = g_n16_off + AlignUp32Small(e1_al128 * 2U);
        const uint32_t g_nf_off     = g_vh_off  + AlignUp32Small(e1_al128 * 2U);
        const uint32_t g_vmask_off  = g_nf_off  + e1_al128 * 4U;
        const uint32_t max_c_pass   = (e1_al128 <= 256U) ? 8U : 4U;
        const uint32_t all_key_off  = g_vmask_off + AlignUp32Small((max_c_pass * e1_al128) >> 3U);
        const uint32_t all_prod_off = all_key_off + max_c_pass * e1_al128 * 4U;

        auto g_n_u32_p   = reinterpret_cast<__ubuf__ uint32_t*>(ub[g_n_off].GetPhyAddr());
        auto g_n_u16_p   = reinterpret_cast<__ubuf__ uint16_t*>(ub[g_n_off].GetPhyAddr());
        auto g_n16_p     = reinterpret_cast<__ubuf__ uint16_t*>(ub[g_n16_off].GetPhyAddr());
        auto g_vh_p      = reinterpret_cast<__ubuf__ uint16_t*>(ub[g_vh_off].GetPhyAddr());
        auto g_nf_t      = ub[g_nf_off].ReinterpretCast<float>();
        auto all_vmask_t = ub[g_vmask_off].ReinterpretCast<uint8_t>();
        auto all_key_t   = ub[all_key_off].ReinterpretCast<float>();
        auto all_prod_t  = ub[all_prod_off].ReinterpretCast<float>();

        const uint32_t b_ell_base = static_cast<uint32_t>(reinterpret_cast<uint64_t>(ub[B_ELL_OFF].GetPhyAddr()));
        auto koff_p = reinterpret_cast<__ubuf__ uint32_t*>(a_koff_t.GetPhyAddr());
        const uint8_t rep32 = static_cast<uint8_t>(e1_al128 >> 6U);

        for (uint32_t c0 = 0U; c0 < max_deg && !overflow; c0 += max_c_pass) {
            const uint32_t c_cnt = MinU32Small(max_c_pass, max_deg - c0);
            const uint32_t tot_n = c_cnt * e1_al128;

            for (uint32_t dj = 0U; dj < c_cnt; ++dj) {
                const uint32_t j = c0 + dj;
                const uint32_t dst_el = dj * e1_al128;
                if constexpr (IS_FP32) {
                    AscendC::SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                    vgather(g_n_u32_p, koff_p, b_ell_base + j * 8U, 8U, rep32);
                    vgather(reinterpret_cast<__ubuf__ uint32_t*>(all_prod_t[dst_el].GetPhyAddr()),
                        koff_p, b_ell_base + j * 8U + 4U, 8U, rep32);
                    AscendC::ResetMask();
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(g_nf_t, ub[g_n_off].ReinterpretCast<int32_t>(), AscendC::RoundMode::CAST_NONE, e1_al128);
                    AscendC::PipeBarrier<PIPE_V>();
                } else {
                    AscendC::SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                    vgather(g_n_u32_p, koff_p, b_ell_base + j * 4U, 8U, rep32);
                    AscendC::PipeBarrier<PIPE_V>();

                    AscendC::SetMaskCount();
                    AscendC::SetVectorMask<uint16_t, AscendC::MaskMode::COUNTER>(0ULL, static_cast<uint64_t>(e1_al128 * 2U));
                    vreducev2(g_n16_p, g_n_u16_p, g_n_u16_p, 1U, 1U, 1U, 8U, 0U);
                    vreducev2(g_vh_p,  g_n_u16_p, g_n_u16_p, 1U, 1U, 2U, 8U, 0U);
                    AscendC::SetMaskNorm();
                    AscendC::PipeBarrier<PIPE_V>();

                    AscendC::SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                    vconv_s162f32(reinterpret_cast<__ubuf__ float*>(g_nf_t.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ int16_t*>(g_n16_p), rep32, 1U, 1U, 8U, 4U);
                    vconv_f162f32(reinterpret_cast<__ubuf__ float*>(all_prod_t[dst_el].GetPhyAddr()),
                        reinterpret_cast<__ubuf__ half*>(g_vh_p), rep32, 1U, 1U, 8U, 4U);
                    AscendC::ResetMask();
                    AscendC::PipeBarrier<PIPE_V>();
                }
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
                const uint32_t m_al8 = AlignUpSmall(m, 8U);
                if (p_stored + m_al8 <= SORT_CAP) {
                    GatherMaskSingleSmall(acc_val_t[p_stored], all_prod_t, all_vmask_t.ReinterpretCast<uint32_t>(), tot_n);
                    if (m < m_al8) {
                        SyncPipeSmall<AscendC::HardEvent::V_S>();
                        auto kp = reinterpret_cast<__ubuf__ uint32_t*>(acc_key_t.GetPhyAddr());
                        auto vp = reinterpret_cast<__ubuf__ uint32_t*>(acc_val_t.GetPhyAddr());
                        for (uint32_t pi = m; pi < m_al8; ++pi) {
                            kp[p_stored + pi] = 0U;
                            vp[p_stored + pi] = 0U;
                        }
                        SyncPipeSmall<AscendC::HardEvent::S_V>();
                    } else {
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    p_stored += m_al8;
                    p_real   += m;
                } else {
                    overflow = true;
                }
            }
        }
    }

    if (__builtin_expect(overflow, 0)) {
        // Ultra-rare cold fallback (deg > 16 or >2048 proposals on 64^3): exact scalar GM compute into UB!
        auto* acc_p = reinterpret_cast<__ubuf__ float*>(ub[0U].GetPhyAddr());
        auto* pres_p = reinterpret_cast<__ubuf__ uint8_t*>(ub[16384U].GetPhyAddr());
        for (uint32_t i = 0U; i < 4096U; ++i) {
            acc_p[i] = 0.0f;
            pres_p[i] = 0U;
        }
        for (uint32_t e1 = 0U; e1 < E1; ++e1) {
            const int64_t r = rowA_gm[e1];
            const int64_t k = colA_gm[e1];
            if (r < 0 || r >= 64 || k < 0 || k >= static_cast<int64_t>(K)) continue;
            const float va = static_cast<float>(valA_gm[e1]);
            for (uint32_t e2 = 0U; e2 < E2; ++e2) {
                if (rowB_gm[e2] == k) {
                    const int64_t n = colB_gm[e2];
                    if (n >= 0 && n < 64) {
                        const uint32_t pos = (static_cast<uint32_t>(r) << 6U) | static_cast<uint32_t>(n);
                        pres_p[pos] = 1U;
                        acc_p[pos] += va * static_cast<float>(valB_gm[e2]);
                    }
                }
            }
        }
        SyncPipeSmall<AscendC::HardEvent::V_S>();
        auto* or_p = reinterpret_cast<__ubuf__ int64_t*>(out_r_t.GetPhyAddr());
        auto* oc_p = reinterpret_cast<__ubuf__ int64_t*>(out_c_t.GetPhyAddr());
        auto* ov_p = reinterpret_cast<__ubuf__ DT_VALUEA*>(final_val_t.GetPhyAddr());
        uint32_t cnt = 0U;
        for (uint32_t pos = 0U; pos < 4096U; ++pos) {
            if (pres_p[pos]) {
                or_p[cnt] = static_cast<int64_t>(pos >> 6U);
                oc_p[cnt] = static_cast<int64_t>(pos & 63U);
                ov_p[cnt] = static_cast<DT_VALUEA>(acc_p[pos]);
                ++cnt;
            }
        }
        SyncPipeSmall<AscendC::HardEvent::S_MTE3>();
        DmaUbToGmSmall(out_val_gm, ov_p, 4096U * static_cast<uint32_t>(sizeof(DT_VALUEA)));
        DmaUbToGmSmall(out_row_gm, or_p, 65536U);
        SyncPipeSmall<AscendC::HardEvent::MTE3_S>();
        return;
    }

    // 6. Hardware vbitsort + vmrgsort4 + L1 64-bit exact bitmask dedup!
    const uint32_t e3 = SortAndDedupSmall2048(ub, p_stored, p_real);

    // 7. Decode (row, col) + contiguous 64KB out_row+out_col & valueC DMA!
    if (e3 > 0U) {
        const uint32_t e3_al64 = AlignUpSmall(e3, 64U);
        auto rc_f_t     = ub[16384U].ReinterpretCast<float>();
        auto rc_i32_t   = ub[24576U].ReinterpretCast<int32_t>();
        auto rows_u32_t = ub[32768U].ReinterpretCast<uint32_t>();
        auto cols_u32_t = ub[40960U].ReinterpretCast<uint32_t>();

        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(rc_f_t, base_t, acc_key_t,
            64ULL, static_cast<uint8_t>(e3_al64 >> 6U), {1, 1, 1, 8, 0, 8});
        AscendC::ResetMask();
        if constexpr (IS_FP32) {
            AscendC::Adds(final_val_t.template ReinterpretCast<float>(), acc_val_t, 0.0f, static_cast<int32_t>(e3));
        } else {
            AscendC::Cast(final_val_t.template ReinterpretCast<half>(), acc_val_t, AscendC::RoundMode::CAST_NONE, e3);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Cast(rc_i32_t, rc_f_t, AscendC::RoundMode::CAST_RINT, e3_al64);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::ShiftRight(rows_u32_t, rc_i32_t.ReinterpretCast<uint32_t>(), 6U, static_cast<int32_t>(e3_al64));
        AscendC::And(cols_u32_t.ReinterpretCast<uint16_t>(), rc_i32_t.ReinterpretCast<uint16_t>(),
            ub[MASK63_OFF].ReinterpretCast<uint16_t>(), 128ULL,
            static_cast<uint8_t>(e3_al64 >> 6U), {1, 1, 1, 8, 8, 0});
        AscendC::ResetMask();
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Cast(out_r_t, rows_u32_t.ReinterpretCast<int32_t>(), AscendC::RoundMode::CAST_NONE, e3);
        AscendC::Cast(out_c_t, cols_u32_t.ReinterpretCast<int32_t>(), AscendC::RoundMode::CAST_NONE, e3);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);

        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        DmaUbToGmSmall(out_val_gm, reinterpret_cast<__ubuf__ const DT_VALUEA*>(final_val_t.GetPhyAddr()),
            4096U * static_cast<uint32_t>(sizeof(DT_VALUEA)));
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        DmaUbToGmSmall(out_row_gm, reinterpret_cast<__ubuf__ const int64_t*>(out_r_t.GetPhyAddr()), 65536U);
    } else {
        SyncPipeSmall<AscendC::HardEvent::V_MTE3>();
        DmaUbToGmSmall(out_val_gm, reinterpret_cast<__ubuf__ const DT_VALUEA*>(final_val_t.GetPhyAddr()),
            4096U * static_cast<uint32_t>(sizeof(DT_VALUEA)));
        DmaUbToGmSmall(out_row_gm, reinterpret_cast<__ubuf__ const int64_t*>(out_r_t.GetPhyAddr()), 65536U);
    }
    SyncPipeSmall<AscendC::HardEvent::MTE3_S>();
}

// =========================================================================
// 3. 1-Core Zero-Soft-Float Small Fallback (M < 16, e.g. 4x4x4 coverage)
// =========================================================================
template <typename DT_VALUEA>
__aicore__ inline void ProcessFast64Turbo1Core(
    const AscendC::LocalTensor<uint8_t>& ub,
    uint32_t M, uint32_t K, uint32_t N,
    uint32_t E1, uint32_t E2, uint32_t U,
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
    const uint32_t mn_pad = M * 64U;
    const uint32_t kn_pad = K * 64U;
    const uint32_t e1_al64 = AlignUpSmall(MaxU32Small(E1, 1U), 64U);
    const uint32_t e2_al64 = AlignUpSmall(MaxU32Small(E2, 1U), 64U);
    const uint32_t e1_al16 = AlignUpSmall(MaxU32Small(E1, 1U), 16U);
    const uint32_t e2_al16 = AlignUpSmall(MaxU32Small(E2, 1U), 16U);

    uint32_t po = 0U;
    const uint32_t c_val0_off = po; po += AlignUp32Small(mn_pad * 4U);
    const uint32_t c_val1_off = po; po += AlignUp32Small(mn_pad * 4U);
    const uint32_t c_mask_off = po; po += AlignUp32Small(64U * 8U);
    const uint32_t mask63_off = po; po += 256U;
    const uint32_t rc_grid_off = po; po += AlignUp32Small(mn_pad * 4U);
    const uint32_t out_all_r_off = po; po += AlignUp32Small(AlignUpSmall(U, 32U) * 8U);
    const uint32_t out_all_c_off = po; po += AlignUp32Small(AlignUpSmall(U, 32U) * 8U);
    const uint32_t final_val_off = po; po += AlignUp32Small(AlignUpSmall(U, 16U) * static_cast<uint32_t>(sizeof(DT_VALUEA)));
    const uint32_t dup_a_off = po; po += 256U;
    const uint32_t dup_b_off = po; po += 256U;
    const uint32_t reuse_off = po;

    uint32_t ao = reuse_off;
    const uint32_t b_val_off = ao; ao += AlignUp32Small(kn_pad * 4U);
    const uint32_t b_row_off = ao; ao += AlignUp32Small(e2_al64 * 4U);
    const uint32_t b_col_off = ao; ao += AlignUp32Small(e2_al64 * 4U);
    const uint32_t b_val_in_off = ao; ao += AlignUp32Small(e2_al64 * 4U);
    const uint32_t a_row_off = ao; ao += AlignUp32Small(e1_al64 * 4U);
    const uint32_t a_col_off = ao; ao += AlignUp32Small(e1_al64 * 4U);
    const uint32_t a_val_off = ao; ao += AlignUp32Small(e1_al64 * 4U);
    const uint32_t raw_rb_off = ao; ao += AlignUp32Small(e2_al64 * 16U);
    const uint32_t raw_ra_off = ao; ao += AlignUp32Small(e1_al64 * 16U);
    const uint32_t raw_vb_h_off = ao; ao += AlignUp32Small(e2_al64 * 2U);
    const uint32_t raw_va_h_off = ao;

    auto c_val0_t = ub[c_val0_off].ReinterpretCast<float>();
    auto c_val1_t = ub[c_val1_off].ReinterpretCast<float>();
    auto c_mask_u32_t = ub[c_mask_off].ReinterpretCast<uint32_t>();
    auto rc_grid_t = ub[rc_grid_off].ReinterpretCast<int32_t>();
    auto out_all_r_t = ub[out_all_r_off].ReinterpretCast<int64_t>();
    auto out_all_c_t = ub[out_all_c_off].ReinterpretCast<int64_t>();
    auto final_val_t = ub[final_val_off].template ReinterpretCast<DT_VALUEA>();
    auto b_val_t = ub[b_val_off].ReinterpretCast<float>();
    auto b_row_t = ub[b_row_off].ReinterpretCast<uint32_t>();
    auto b_col_t = ub[b_col_off].ReinterpretCast<uint32_t>();
    auto b_val_in_t = ub[b_val_in_off].ReinterpretCast<float>();
    auto a_row_t = ub[a_row_off].ReinterpretCast<uint32_t>();
    auto a_col_t = ub[a_col_off].ReinterpretCast<uint32_t>();
    auto a_val_t = ub[a_val_off].ReinterpretCast<float>();

    auto raw_rb_t = ub[raw_rb_off].ReinterpretCast<int64_t>();
    auto raw_cb_t = ub[raw_rb_off + e2_al64 * 8U].ReinterpretCast<int64_t>();
    auto raw_ra_t = ub[raw_ra_off].ReinterpretCast<int64_t>();
    auto raw_ca_t = ub[raw_ra_off + e1_al64 * 8U].ReinterpretCast<int64_t>();

    LoadGmSmall(raw_rb_t, rowB_gm, E2);
    LoadGmSmall(raw_cb_t, colB_gm, E2);
    if constexpr (sizeof(DT_VALUEA) == sizeof(float)) {
        LoadGmSmall(b_val_in_t, reinterpret_cast<__gm__ const float*>(valB_gm), E2);
    } else {
        LoadGmSmall(ub[raw_vb_h_off].ReinterpretCast<half>(), reinterpret_cast<__gm__ const half*>(valB_gm), E2);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    LoadGmSmall(raw_ra_t, rowA_gm, E1);
    LoadGmSmall(raw_ca_t, colA_gm, E1);
    if constexpr (sizeof(DT_VALUEA) == sizeof(float)) {
        LoadGmSmall(a_val_t, reinterpret_cast<__gm__ const float*>(valA_gm), E1);
    } else {
        LoadGmSmall(ub[raw_va_h_off].ReinterpretCast<half>(), reinterpret_cast<__gm__ const half*>(valA_gm), E1);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

    AscendC::Duplicate(b_val_t, 0.0f, static_cast<int32_t>(kn_pad));
    AscendC::Duplicate(c_val0_t, 0.0f, static_cast<int32_t>(mn_pad));
    AscendC::Duplicate(c_val1_t, 0.0f, static_cast<int32_t>(mn_pad));
    AscendC::Duplicate(out_all_r_t.ReinterpretCast<int32_t>(), static_cast<int32_t>(-1), static_cast<int32_t>(U * 2U));
    AscendC::Duplicate(out_all_c_t.ReinterpretCast<int32_t>(), static_cast<int32_t>(-1), static_cast<int32_t>(U * 2U));
    AscendC::Duplicate(final_val_t.template ReinterpretCast<int32_t>(), 0,
        static_cast<int32_t>(AlignUpSmall(U, 16U) * static_cast<uint32_t>(sizeof(DT_VALUEA)) / 4U));
    AscendC::Duplicate(ub[mask63_off].ReinterpretCast<int32_t>(), 63, 64);

    uint64_t b_mask_s[64];
    uint64_t c_mask_s[64];
    for (uint32_t i = 0U; i < K; ++i) b_mask_s[i] = 0ULL;
    for (uint32_t i = 0U; i < M; ++i) c_mask_s[i] = 0ULL;
    {
        auto* grid_seed = reinterpret_cast<__ubuf__ uint64_t*>(rc_grid_t.GetPhyAddr());
        for (uint32_t i = 0U; i < 4U; ++i) {
            grid_seed[i] = (static_cast<uint64_t>(2U * i + 1U) << 32U) | (2U * i);
        }
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    if (E2 > 0U) {
        if constexpr (sizeof(DT_VALUEA) == sizeof(half)) {
            AscendC::Cast(b_val_in_t, ub[raw_vb_h_off].ReinterpretCast<half>(), AscendC::RoundMode::CAST_NONE, e2_al16);
        }
        PackRKSmall(raw_rb_t, raw_cb_t, b_row_t, b_col_t, E2);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
    if (E1 > 0U) {
        if constexpr (sizeof(DT_VALUEA) == sizeof(half)) {
            AscendC::Cast(a_val_t, ub[raw_va_h_off].ReinterpretCast<half>(), AscendC::RoundMode::CAST_NONE, e1_al16);
        }
        PackRKSmall(raw_ra_t, raw_ca_t, a_row_t, a_col_t, E1);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

    SyncPipeSmall<AscendC::HardEvent::S_V>();
    for (uint32_t len = 8U; len < mn_pad; len <<= 1U) {
        AscendC::Adds(rc_grid_t[len], rc_grid_t, static_cast<int32_t>(len),
            static_cast<int32_t>(MinU32Small(len, mn_pad - len)));
        if ((len << 1U) < mn_pad) {
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    auto* __restrict__ b_val_u32_p = reinterpret_cast<__ubuf__ uint32_t*>(b_val_t.GetPhyAddr());
    {
        constexpr uint32_t DUP_CAP = 32U;
        uint16_t dup_idx[DUP_CAP];
        uint32_t dup_val[DUP_CAP];
        uint32_t num_dups = 0U;
        auto dup_a_t = ub[dup_a_off].ReinterpretCast<float>();
        auto dup_b_t = ub[dup_b_off].ReinterpretCast<float>();
        const auto* b_rk_p = reinterpret_cast<const __ubuf__ uint32_t*>(b_row_t.GetPhyAddr());
        const auto* b_v_p = reinterpret_cast<const __ubuf__ uint32_t*>(b_val_in_t.GetPhyAddr());
        for (uint32_t e = 0U; e < E2; ++e) {
            BScatterPackedOne(b_rk_p[e], b_v_p[e], K, N, b_mask_s, b_val_u32_p, dup_idx, dup_val, num_dups);
            if (num_dups >= DUP_CAP - 1U) {
                FlushBDupsVec(b_val_u32_p, dup_a_t, dup_b_t, dup_idx, dup_val, num_dups);
                num_dups = 0U;
            }
        }
        if (num_dups > 0U) {
            FlushBDupsVec(b_val_u32_p, dup_a_t, dup_b_t, dup_idx, dup_val, num_dups);
        }
    }

    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    SyncPipeSmall<AscendC::HardEvent::S_V>();
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetVectorMask<float>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    {
        auto* __restrict__ c_val0_p = reinterpret_cast<__ubuf__ float*>(c_val0_t.GetPhyAddr());
        auto* __restrict__ c_val1_p = reinterpret_cast<__ubuf__ float*>(c_val1_t.GetPhyAddr());
        auto* __restrict__ b_val_p = reinterpret_cast<__ubuf__ float*>(b_val_t.GetPhyAddr());
        const auto* a_rk_p = reinterpret_cast<const __ubuf__ uint32_t*>(a_row_t.GetPhyAddr());
        const auto* a_v_p = reinterpret_cast<const __ubuf__ uint32_t*>(a_val_t.GetPhyAddr());
        uint64_t dirty0 = 0ULL, dirty1 = 0ULL;
        for (uint32_t e = 0U; e < E1; ++e) {
            AAccumDualOne(c_val0_p, c_val1_p, b_val_p, a_rk_p[e], a_v_p[e],
                0U, M, K, b_mask_s, c_mask_s, dirty0, dirty1);
        }
    }
    AscendC::ResetMask();

    auto* c_mask_u64_p = reinterpret_cast<__ubuf__ uint64_t*>(c_mask_u32_t.GetPhyAddr());
    for (uint32_t r = 0U; r < M; ++r) c_mask_u64_p[r] = c_mask_s[r];
    uint32_t pbo = reuse_off;
    const uint32_t comp_val_off = pbo; pbo += AlignUp32Small(MaxU32Small(mn_pad, U) * 4U);
    const uint32_t comp_rc_off = pbo;
    auto comp_val_t = ub[comp_val_off].ReinterpretCast<float>();
    auto comp_rc_t = ub[comp_rc_off].ReinterpretCast<int32_t>();

    SyncPipeSmall<AscendC::HardEvent::S_V>();
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(c_val0_t, c_val0_t, c_val1_t, static_cast<int32_t>(mn_pad));
    AscendC::PipeBarrier<PIPE_V>();

    GatherMaskPairSmall(comp_val_t, c_val0_t, comp_rc_t, rc_grid_t, c_mask_u32_t, mn_pad);
    SyncPipeSmall<AscendC::HardEvent::V_S>();
    const uint32_t e3 = static_cast<uint32_t>(AscendC::GetGatherMaskRemainCount());
    if (e3 != 0U) {
        const uint32_t e3_al64 = AlignUpSmall(e3, 64U);
        auto rows = rc_grid_t.ReinterpretCast<uint32_t>();
        auto cols = c_val0_t.ReinterpretCast<uint32_t>();
        AscendC::ShiftRight(rows, comp_rc_t.ReinterpretCast<uint32_t>(), 6U, static_cast<int32_t>(e3_al64));
        AscendC::And(cols.ReinterpretCast<uint16_t>(), comp_rc_t.ReinterpretCast<uint16_t>(),
            ub[mask63_off].ReinterpretCast<uint16_t>(), 128ULL,
            static_cast<uint8_t>(e3_al64 >> 6U), {1, 1, 1, 8, 8, 0});
        AscendC::ResetMask();
        if constexpr (sizeof(DT_VALUEA) == sizeof(float)) {
            AscendC::Adds(final_val_t.template ReinterpretCast<float>(), comp_val_t, 0.0f, static_cast<int32_t>(e3));
        } else {
            AscendC::Cast(final_val_t.template ReinterpretCast<half>(), comp_val_t, AscendC::RoundMode::CAST_NONE, e3);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        StoreGmSmall(out_val_gm, final_val_t, U);

        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(out_all_r_t, rows.ReinterpretCast<int32_t>(), AscendC::RoundMode::CAST_NONE, e3);
        AscendC::Cast(out_all_c_t, cols.ReinterpretCast<int32_t>(), AscendC::RoundMode::CAST_NONE, e3);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        StoreGmSmall(out_row_gm, out_all_r_t, U);
        StoreGmSmall(out_col_gm, out_all_c_t, U);
    } else {
        SyncPipeSmall<AscendC::HardEvent::V_MTE3>();
        StoreGmSmall(out_row_gm, out_all_r_t, U);
        StoreGmSmall(out_col_gm, out_all_c_t, U);
        StoreGmSmall(out_val_gm, final_val_t, U);
    }
    SyncPipeSmall<AscendC::HardEvent::MTE3_S>();
}

// =========================================================================
// 4. Ultra-Lean Zero-Sync Disjoint-K Empty Path (case02/case08)
//    - 20-AIV with SetScheduleMode(1), 128B-aligned teams (ni=16/18, nv=4/2)
//    - Minimal code size (no WholeReduce bloat -> low I-cache miss!)
//    - Non-midpoint / non-empty falls cleanly into CheckDisjointKFast + ComputeSmallEdgesOwned
// =========================================================================
template <typename DT_VALUEA>
__aicore__ inline bool TryDisjointKParallel(
    const AscendC::LocalTensor<uint8_t>& ub,
    uint32_t core,
    uint32_t ni,
    uint32_t istride,
    uint32_t vstride,
    uint64_t K,
    uint32_t e1,
    uint32_t e2,
    uint64_t U,
    __gm__ const int64_t* colA_gm,
    __gm__ const int64_t* rowB_gm,
    __gm__ int64_t* out_row_gm,
    __gm__ DT_VALUEA* out_val_gm)
{
    const bool index_owner = core < ni;
    const uint32_t owner_stride = index_owner ? istride : vstride;
    const uint32_t elem_bytes = index_owner ? 8U : static_cast<uint32_t>(sizeof(DT_VALUEA));
    const uint32_t buf_bytes = MinU32Small(AlignUp32Small(owner_stride * elem_bytes), 98304U);
    const uint32_t buf_elems = buf_bytes / elem_bytes;

    const uint32_t pa = AlignUpSmall(MaxU32Small(e1, 1U), 64U);
    const uint32_t pb = AlignUpSmall(MaxU32Small(e2, 1U), 64U);

    uint32_t off = buf_bytes;
    const uint32_t raw_a_off = off; off += pa * 8U;
    const uint32_t raw_b_off = off; off += pb * 8U;
    const uint32_t fa_off = off; off += pa * 4U;
    const uint32_t fb_off = off; off += pb * 4U;
    const uint32_t wrong_a_off = off; off += AlignUp32Small(pa / 8U);
    const uint32_t wrong_b_off = off;

    auto raw_a_t = ub[raw_a_off].ReinterpretCast<int64_t>();
    auto raw_b_t = ub[raw_b_off].ReinterpretCast<int64_t>();
    auto fa_t = ub[fa_off].ReinterpretCast<float>();
    auto fb_t = ub[fb_off].ReinterpretCast<float>();
    auto wrong_a_t = ub[wrong_a_off].ReinterpretCast<uint8_t>();
    auto wrong_b_t = ub[wrong_b_off].ReinterpretCast<uint8_t>();

    // 1. Staggered 2-way raw 32B-aligned DMA for colA & rowB (halves L2 slice broadcast collision!)
    if ((core & 1U) == 0U) {
        DmaGmToUbSmall(reinterpret_cast<__ubuf__ int64_t*>(raw_a_t.GetPhyAddr()), colA_gm, e1 * 8U);
        DmaGmToUbSmall(reinterpret_cast<__ubuf__ int64_t*>(raw_b_t.GetPhyAddr()), rowB_gm, e2 * 8U);
    } else {
        DmaGmToUbSmall(reinterpret_cast<__ubuf__ int64_t*>(raw_b_t.GetPhyAddr()), rowB_gm, e2 * 8U);
        DmaGmToUbSmall(reinterpret_cast<__ubuf__ int64_t*>(raw_a_t.GetPhyAddr()), colA_gm, e1 * 8U);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    // 2. Single 80KB Duplicate + raw copy_ubuf_to_gm burst overlapped with MTE2!
    const uint64_t lo = static_cast<uint64_t>(index_owner ? core : (core - ni)) * owner_stride;
    const uint64_t limit = index_owner ? (U * 2ULL) : U;
    if (lo < limit) {
        const uint32_t total_cnt = static_cast<uint32_t>(
            (limit - lo < owner_stride) ? (limit - lo) : owner_stride);
        const uint32_t dup_bytes = MinU32Small(buf_bytes, AlignUp32Small(total_cnt * elem_bytes));
        AscendC::Duplicate(ub[0].ReinterpretCast<int32_t>(), index_owner ? -1 : 0,
            static_cast<int32_t>(dup_bytes / 4U));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
        auto* fill_i32_p = reinterpret_cast<__ubuf__ const int32_t*>(ub[0].GetPhyAddr());
        __gm__ uint8_t* dst_base_p = index_owner
            ? reinterpret_cast<__gm__ uint8_t*>(out_row_gm + lo)
            : reinterpret_cast<__gm__ uint8_t*>(out_val_gm + lo);
        for (uint32_t done = 0U; done < total_cnt; done += buf_elems) {
            const uint32_t cnt = MinU32Small(buf_elems, total_cnt - done);
            DmaUbToGmSmall(reinterpret_cast<__gm__ int32_t*>(dst_base_p + done * elem_bytes),
                fill_i32_p, cnt * elem_bytes);
        }
    }

    // 3. Cast colA & rowB to exact FP32 + 0.02us CompareScalar/Or/GatherMask (overlapped behind MTE3!)
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Cast(fa_t, raw_a_t, AscendC::RoundMode::CAST_RINT, static_cast<int32_t>(e1));
    AscendC::Cast(fb_t, raw_b_t, AscendC::RoundMode::CAST_RINT, static_cast<int32_t>(e2));
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
    const int64_t first_a64 = reinterpret_cast<__ubuf__ const int64_t*>(raw_a_t.GetPhyAddr())[0];
    const int64_t first_b64 = reinterpret_cast<__ubuf__ const int64_t*>(raw_b_t.GetPhyAddr())[0];
    if (first_a64 < 0 || first_a64 >= static_cast<int64_t>(K) ||
        first_b64 < 0 || first_b64 >= static_cast<int64_t>(K) ||
        first_a64 == first_b64) {
        SyncPipeSmall<AscendC::HardEvent::MTE3_S>();
        return false;
    }
    const int32_t first_a = static_cast<int32_t>(first_a64);
    const int32_t first_b = static_cast<int32_t>(first_b64);
    const bool forward = first_a < first_b;
    const int32_t low = forward ? first_a : first_b;
    const int32_t high = forward ? first_b : first_a;
    int32_t start = 0;
    int32_t stop = static_cast<int32_t>(K);
    int32_t mid = (start + stop) >> 1;
    while (stop - start > 1 && (low >= mid || high < mid)) {
        if (low >= mid) start = mid;
        else stop = mid;
        mid = (start + stop) >> 1;
    }
    const float pivot = static_cast<float>(mid);
    AscendC::CompareScalar(wrong_a_t, fa_t, pivot,
        forward ? AscendC::CMPMODE::GE : AscendC::CMPMODE::LT, pa);
    AscendC::CompareScalar(wrong_b_t, fb_t, pivot,
        forward ? AscendC::CMPMODE::LT : AscendC::CMPMODE::GE, pb);
    AscendC::PipeBarrier<PIPE_V>();
    if (e1 == e2) {
        AscendC::Or(wrong_a_t.ReinterpretCast<uint16_t>(), wrong_a_t.ReinterpretCast<uint16_t>(),
            wrong_b_t.ReinterpretCast<uint16_t>(), static_cast<int32_t>(pa / 16U));
        AscendC::PipeBarrier<PIPE_V>();
        uint64_t violations = 0ULL;
        AscendC::GatherMask(raw_a_t.ReinterpretCast<float>(), fa_t,
            wrong_a_t.ReinterpretCast<uint32_t>(), true, e1, {1, 1, 8, 0}, violations);
        SyncPipeSmall<AscendC::HardEvent::MTE3_S>();
        return violations == 0ULL;
    }
    uint64_t va = 0ULL, vb = 0ULL;
    AscendC::GatherMask(raw_a_t.ReinterpretCast<float>(), fa_t,
        wrong_a_t.ReinterpretCast<uint32_t>(), true, e1, {1, 1, 8, 0}, va);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::GatherMask(raw_b_t.ReinterpretCast<float>(), fb_t,
        wrong_b_t.ReinterpretCast<uint32_t>(), true, e2, {1, 1, 8, 0}, vb);
    SyncPipeSmall<AscendC::HardEvent::MTE3_S>();
    return (va | vb) == 0ULL;
}

}  // namespace spspmm_small
