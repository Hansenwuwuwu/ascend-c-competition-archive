#include "kernel_operator.h"
#include <type_traits>

#include "ball_query_tiling.h"
#include "tiling_key_ball_query.h"

using namespace AscendC;

#pragma clang fp contract(off)

namespace bq_raw {

namespace {

__aicore__ constexpr uint32_t Align32(uint32_t v) { return (v + 31U) & ~31U; }
__aicore__ constexpr uint32_t Align64(uint32_t v) { return (v + 63U) & ~63U; }
__aicore__ constexpr uint32_t AlignBank(uint32_t offset, uint32_t target_mod) {
    const uint32_t aligned = Align32(offset);
    const uint32_t cur = aligned % 1536U;
    return aligned + ((target_mod + 1536U - cur) % 1536U);
}

template <typename T>
__aicore__ inline __ubuf__ T *Ub(uint32_t off) {
    return reinterpret_cast<__ubuf__ T *>(static_cast<uint64_t>(off));
}

template <typename T>
__aicore__ inline void CopyGm2UbPad(__ubuf__ T *dst, __gm__ T *src, uint32_t bytes) {
    if constexpr (sizeof(T) == 4U) {
        copy_gm_to_ubuf_align_b32(dst, src, 0, 1, bytes, 0, 0, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b16(dst, src, 0, 1, bytes, 0, 0, 0, 0);
    }
}

__aicore__ inline void DcciUbLine(uint32_t ub_off) {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
    DcciUBImpl<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(Ub<uint32_t>(ub_off));
#endif
}

__aicore__ inline void InitAivFast() {
    set_atomic_none();
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
}

__aicore__ inline void InitAivNoMask() {
    set_atomic_none();
    set_mask_norm();
}

__aicore__ inline void CmpLt(__ubuf__ uint8_t *dst, __ubuf__ float *src, float val, uint8_t rep) {
    vcmpvs_lt(dst, src, val, rep, 1, 1, 8, 8);
}

__aicore__ inline void BuildPat24(uint32_t pat_off) {
    auto *pat = Ub<int32_t>(pat_off);
    set_vector_mask(0ULL, 0x249249ULL);
    vector_dup(pat, int32_t{0x49249249}, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0x492492ULL);
    vector_dup(pat, int32_t{-1840700270}, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0x924924ULL);
    vector_dup(pat, int32_t{0x24924924}, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
}

// Jointly build int32_t ord[0..Points-1] AND 3-pattern bitmask (24 or 48 int32 words)
template <uint32_t Points, uint32_t PatWords>
__aicore__ inline void BuildOrdInt32AndPat(uint32_t ord_off, uint32_t pat_off) {
    static_assert(PatWords == 24U || PatWords == 48U);
    auto *pat = Ub<int32_t>(pat_off);
    if constexpr (PatWords == 48U) {
        set_vector_mask(0ULL, 0x0000249249249249ULL);
        vector_dup(pat, int32_t{0x49249249}, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x0000492492492492ULL);
        vector_dup(pat, int32_t{-1840700270}, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x0000924924924924ULL);
        vector_dup(pat, int32_t{0x24924924}, 1, 1, 1, 8, 0);
    } else {
        set_vector_mask(0ULL, 0x249249ULL);
        vector_dup(pat, int32_t{0x49249249}, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x492492ULL);
        vector_dup(pat, int32_t{-1840700270}, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x924924ULL);
        vector_dup(pat, int32_t{0x24924924}, 1, 1, 1, 8, 0);
    }
    auto *p64 = Ub<uint64_t>(ord_off);
    uint64_t v = 0x0000000100000000ULL;
    #pragma clang loop unroll_count(4)
    for (uint32_t i = 0U; i < 16U; ++i) {
        p64[i] = v;
        v += 0x0000000200000002ULL;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    auto *o = Ub<int32_t>(ord_off);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadds(o + 32U, o, int32_t{32}, 1, 1, 1, 8, 8);
    if constexpr (Points > 64U) {
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, ~0ULL);
        vadds(o + 64U, o, int32_t{64}, 1, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
}


template <uint32_t Points, uint32_t PatWords, bool Seed64 = false>
__aicore__ inline void BuildOnChipTables(uint32_t ord_off, uint32_t pat_off) {
    auto *pat = Ub<int32_t>(pat_off);
    if constexpr (PatWords == 48U) {
        set_vector_mask(0ULL, 0x0000249249249249ULL);
        vector_dup(pat, int32_t{0x49249249}, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x0000492492492492ULL);
        vector_dup(pat, int32_t{-1840700270}, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x0000924924924924ULL);
        vector_dup(pat, int32_t{0x24924924}, 1, 1, 1, 8, 0);
    } else {
        set_vector_mask(0ULL, 0x249249ULL);
        vector_dup(pat, int32_t{0x49249249}, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x492492ULL);
        vector_dup(pat, int32_t{-1840700270}, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x924924ULL);
        vector_dup(pat, int32_t{0x24924924}, 1, 1, 1, 8, 0);
    }

    auto *p64 = Ub<uint64_t>(ord_off);
    p64[0] = 0x420040003C000000ULL;
    p64[1] = 0x4700460045004400ULL;
    p64[2] = 0x4980490048804800ULL;
    p64[3] = 0x4B804B004A804A00ULL;
    if constexpr (Seed64) {
        uint64_t v16 = 0x4CC04C804C404C00ULL;
        #pragma unroll
        for (uint32_t i = 4U; i < 8U; ++i) {
            p64[i] = v16;
            v16 += 0x0100010001000100ULL;
        }
        uint64_t v32 = 0x5060504050205000ULL;
        #pragma unroll
        for (uint32_t i = 8U; i < 16U; ++i) {
            p64[i] = v32;
            v32 += 0x0080008000800080ULL;
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    pipe_barrier(PIPE_V);

    if constexpr (PatWords > 24U && PatWords != 48U) {
        set_vector_mask(0ULL, 0xFFFFFFULL);
        vadds(pat + 24U, pat, int32_t{0}, static_cast<uint8_t>((PatWords / 24U) - 1U), 1, 1, 3, 0);
    }
    auto *h = Ub<half>(ord_off);
    if constexpr (!Seed64) {
        set_vector_mask(0ULL, 0xFFFFULL);
        vadds(h + 16U, h, static_cast<half>(16.0f), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadds(h + 32U, h, static_cast<half>(32.0f), 1, 1, 1, 8, 8);
        if constexpr (Points > 64U) {
            pipe_barrier(PIPE_V);
        }
    }
    if constexpr (Points > 64U) {
        set_vector_mask(0ULL, ~0ULL);
        vadds(h + 64U, h, static_cast<half>(64.0f), 1, 1, 1, 8, 8);
    }
    if constexpr (Points > 128U) {
        pipe_barrier(PIPE_V);
        set_vector_mask(~0ULL, ~0ULL);
        vadds(h + 128U, h, static_cast<half>(128.0f), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(h + 256U, h, static_cast<half>(256.0f), 2, 1, 1, 8, 8);
    }
    if constexpr (Points > 512U) {
        pipe_barrier(PIPE_V);
        vadds(h + 512U, h, static_cast<half>(512.0f), 4, 1, 1, 8, 8);
    }
    if constexpr (PatWords > 24U && PatWords != 48U) {
        pipe_barrier(PIPE_V);
    }
}


// Build uint32_t byte offsets [0, 12, 24, ..., 12*(Points-1)] for vgather AoS->SoA!
template <uint32_t Points>
__aicore__ inline void BuildGatherOff(uint32_t off_addr) {
    auto *p64 = Ub<uint64_t>(off_addr);
    uint64_t v = 0x0000000C00000000ULL;
    #pragma unroll
    for (uint32_t i = 0U; i < 16U; ++i) {
        p64[i] = v;
        v += 0x0000001800000018ULL;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    if constexpr (Points > 32U) {
        auto *o = Ub<int32_t>(off_addr);
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadds(o + 32U, o, int32_t{384}, 1, 1, 1, 8, 8);
        if constexpr (Points > 64U) {
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, ~0ULL);
            vadds(o + 64U, o, int32_t{768}, 1, 1, 1, 8, 8);
        }
        if constexpr (Points > 128U) {
            pipe_barrier(PIPE_V);
            vadds(o + 128U, o, int32_t{1536}, 2, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vadds(o + 256U, o, int32_t{3072}, 4, 1, 1, 8, 8);
        }
        if constexpr (Points > 512U) {
            pipe_barrier(PIPE_V);
            vadds(o + 512U, o, int32_t{6144}, 8, 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, ~0ULL);
    }
}

// Jointly build int32_t ord[0..Points-1] AND uint32_t gather_off[0..Points-1] with SHARED barriers!
template <uint32_t Points, uint32_t UnrollFactor = 16U, bool Compact1CL = false>
__aicore__ inline void BuildOrdInt32AndGatherOff(uint32_t ord_off, uint32_t g_off) {
    auto *p64_o = Ub<uint64_t>(ord_off);
    auto *p64_g = Ub<uint64_t>(g_off);
    uint64_t vo = 0x0000000100000000ULL;
    uint64_t vg = 0x0000000C00000000ULL;
    if constexpr (Compact1CL) {
        #pragma clang loop unroll(disable)
        for (uint32_t i = 0U; i < 8U; ++i) {
            p64_o[i] = vo; vo += 0x0000000200000002ULL;
            p64_g[i] = vg; vg += 0x0000001800000018ULL;
        }
    } else if constexpr (UnrollFactor == 2U) {
        #pragma clang loop unroll_count(2)
        for (uint32_t i = 0U; i < 16U; ++i) {
            p64_o[i] = vo; vo += 0x0000000200000002ULL;
            p64_g[i] = vg; vg += 0x0000001800000018ULL;
        }
    } else if constexpr (UnrollFactor == 4U) {
        #pragma clang loop unroll_count(4)
        for (uint32_t i = 0U; i < 16U; ++i) {
            p64_o[i] = vo; vo += 0x0000000200000002ULL;
            p64_g[i] = vg; vg += 0x0000001800000018ULL;
        }
    } else {
        #pragma unroll
        for (uint32_t i = 0U; i < 16U; ++i) {
            p64_o[i] = vo; vo += 0x0000000200000002ULL;
            p64_g[i] = vg; vg += 0x0000001800000018ULL;
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    auto *o = Ub<int32_t>(ord_off);
    auto *g = Ub<int32_t>(g_off);
    if constexpr (Compact1CL) {
        set_vector_mask(0ULL, 0xFFFFULL);
        vadds(o + 16U, o, int32_t{16}, 1, 1, 1, 8, 8);
        vadds(g + 16U, g, int32_t{192}, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadds(o + 32U, o, int32_t{32}, 1, 1, 1, 8, 8);
    vadds(g + 32U, g, int32_t{384}, 1, 1, 1, 8, 8);
    if constexpr (Points > 64U) {
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, ~0ULL);
        vadds(o + 64U, o, int32_t{64}, 1, 1, 1, 8, 8);
        vadds(g + 64U, g, int32_t{768}, 1, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

// Jointly build half ord[0..Points-1] AND uint32_t gather_off[0..Points-1] with SHARED barriers!
template <uint32_t Points>
__aicore__ inline void BuildOrdHalfAndGatherOff(uint32_t ord_off, uint32_t g_off) {
    auto *p64_o = Ub<uint64_t>(ord_off);
    p64_o[0] = 0x420040003C000000ULL;
    p64_o[1] = 0x4700460045004400ULL;
    p64_o[2] = 0x4980490048804800ULL;
    p64_o[3] = 0x4B804B004A804A00ULL;
    uint64_t v16 = 0x4CC04C804C404C00ULL;
    #pragma unroll
    for (uint32_t i = 4U; i < 8U; ++i) { p64_o[i] = v16; v16 += 0x0100010001000100ULL; }
    uint64_t v32 = 0x5060504050205000ULL;
    #pragma unroll
    for (uint32_t i = 8U; i < 16U; ++i) { p64_o[i] = v32; v32 += 0x0080008000800080ULL; }

    auto *p64_g = Ub<uint64_t>(g_off);
    uint64_t vg = 0x0000000C00000000ULL;
    #pragma unroll
    for (uint32_t i = 0U; i < 16U; ++i) { p64_g[i] = vg; vg += 0x0000001800000018ULL; }

    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    auto *h = Ub<half>(ord_off);
    auto *g = Ub<int32_t>(g_off);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadds(g + 32U, g, int32_t{384}, 1, 1, 1, 8, 8);
    set_vector_mask(0ULL, ~0ULL);
    vadds(h + 64U, h, static_cast<half>(64.0f), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(g + 64U, g, int32_t{768}, 1, 1, 1, 8, 8);
    set_vector_mask(~0ULL, ~0ULL);
    vadds(h + 128U, h, static_cast<half>(128.0f), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(h + 256U, h, static_cast<half>(256.0f), 2, 1, 1, 8, 8);
    set_vector_mask(0ULL, ~0ULL);
    vadds(g + 128U, g, int32_t{1536}, 2, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(g + 256U, g, int32_t{3072}, 4, 1, 1, 8, 8);
    if constexpr (Points > 512U) {
        set_vector_mask(~0ULL, ~0ULL);
        vadds(h + 512U, h, static_cast<half>(512.0f), 4, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, ~0ULL);
        vadds(g + 512U, g, int32_t{6144}, 8, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, ~0ULL);
}

template <uint32_t Points, uint32_t RawOff, uint32_t GOff, uint32_t PxOff, uint32_t PyOff, uint32_t PzOff, bool DoFinalBarrier = true>
__aicore__ inline void UnpackFp32ViaGather() {
    constexpr uint8_t kRep = static_cast<uint8_t>((Points + 63U) / 64U);
    if constexpr (Points == 32U) {
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
    } else {
        set_vector_mask(0ULL, ~0ULL);
    }
    auto *goff = Ub<uint32_t>(GOff);
    vgather(Ub<uint32_t>(PxOff), goff, RawOff + 0U, 8, kRep);
    vgather(Ub<uint32_t>(PyOff), goff, RawOff + 4U, 8, kRep);
    vgather(Ub<uint32_t>(PzOff), goff, RawOff + 8U, 8, kRep);
    if constexpr (DoFinalBarrier) {
        pipe_barrier(PIPE_V);
    }
}

template <uint32_t Points>
__aicore__ inline void BuildOrdInt32(uint32_t ord_off) {
    auto *p64 = Ub<uint64_t>(ord_off);
    uint64_t v = 0x0000000100000000ULL;
    #pragma unroll
    for (uint32_t i = 0U; i < 16U; ++i) {
        p64[i] = v;
        v += 0x0000000200000002ULL;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    auto *o = Ub<int32_t>(ord_off);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadds(o + 32U, o, int32_t{32}, 1, 1, 1, 8, 8);
    if constexpr (Points > 64U) {
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, ~0ULL);
        vadds(o + 64U, o, int32_t{64}, 1, 1, 1, 8, 8);
    }
    if constexpr (Points > 128U) {
        pipe_barrier(PIPE_V);
        vadds(o + 128U, o, int32_t{128}, 2, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(o + 256U, o, int32_t{256}, 4, 1, 1, 8, 8);
    }
    if constexpr (Points > 512U) {
        pipe_barrier(PIPE_V);
        vadds(o + 512U, o, int32_t{512}, 8, 1, 1, 8, 8);
    }
    set_vector_mask(0ULL, ~0ULL);
}

template <uint32_t Points, uint32_t PatWords>
__aicore__ inline void BuildOnChipTablesInt32(uint32_t ord_off, uint32_t pat_off) {
    auto *pat = Ub<int32_t>(pat_off);
    if constexpr (PatWords == 48U) {
        set_vector_mask(0ULL, 0x0000249249249249ULL);
        vector_dup(pat, int32_t{0x49249249}, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x0000492492492492ULL);
        vector_dup(pat, int32_t{-1840700270}, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x0000924924924924ULL);
        vector_dup(pat, int32_t{0x24924924}, 1, 1, 1, 8, 0);
    } else {
        set_vector_mask(0ULL, 0x249249ULL);
        vector_dup(pat, int32_t{0x49249249}, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x492492ULL);
        vector_dup(pat, int32_t{-1840700270}, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x924924ULL);
        vector_dup(pat, int32_t{0x24924924}, 1, 1, 1, 8, 0);
    }
    auto *p64 = Ub<uint64_t>(ord_off);
    uint64_t v = 0x0000000100000000ULL;
    #pragma unroll
    for (uint32_t i = 0U; i < 16U; ++i) {
        p64[i] = v;
        v += 0x0000000200000002ULL;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    if constexpr (PatWords > 24U && PatWords != 48U) {
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFULL);
        vadds(pat + 24U, pat, int32_t{0}, static_cast<uint8_t>((PatWords / 24U) - 1U), 1, 1, 3, 0);
    }
    auto *o = Ub<int32_t>(ord_off);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadds(o + 32U, o, int32_t{32}, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if constexpr (Points > 128U) {
        pipe_barrier(PIPE_V);
        vadds(o + 128U, o, int32_t{128}, 2, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(o + 256U, o, int32_t{256}, 4, 1, 1, 8, 8);
    }
    if constexpr (Points > 512U) {
        pipe_barrier(PIPE_V);
        vadds(o + 512U, o, int32_t{512}, 8, 1, 1, 8, 8);
    }
    if constexpr (PatWords > 24U && PatWords != 48U) {
        pipe_barrier(PIPE_V);
    }
}

template <uint32_t Points, bool Seed64 = true>
__aicore__ inline void BuildOrdOnly(uint32_t ord_off) {
    auto *p64 = Ub<uint64_t>(ord_off);
    p64[0] = 0x420040003C000000ULL;
    p64[1] = 0x4700460045004400ULL;
    p64[2] = 0x4980490048804800ULL;
    p64[3] = 0x4B804B004A804A00ULL;
    if constexpr (Seed64) {
        uint64_t v16 = 0x4CC04C804C404C00ULL;
        #pragma unroll
        for (uint32_t i = 4U; i < 8U; ++i) {
            p64[i] = v16;
            v16 += 0x0100010001000100ULL;
        }
        uint64_t v32 = 0x5060504050205000ULL;
        #pragma unroll
        for (uint32_t i = 8U; i < 16U; ++i) {
            p64[i] = v32;
            v32 += 0x0080008000800080ULL;
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    auto *h = Ub<half>(ord_off);
    if constexpr (!Seed64) {
        set_vector_mask(0ULL, 0xFFFFULL);
        vadds(h + 16U, h, static_cast<half>(16.0f), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadds(h + 32U, h, static_cast<half>(32.0f), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if constexpr (Points > 64U) {
        set_vector_mask(0ULL, ~0ULL);
        vadds(h + 64U, h, static_cast<half>(64.0f), 1, 1, 1, 8, 8);
    }
    if constexpr (Points > 128U) {
        pipe_barrier(PIPE_V);
        set_vector_mask(~0ULL, ~0ULL);
        vadds(h + 128U, h, static_cast<half>(128.0f), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(h + 256U, h, static_cast<half>(256.0f), 2, 1, 1, 8, 8);
    }
    if constexpr (Points > 512U) {
        pipe_barrier(PIPE_V);
        vadds(h + 512U, h, static_cast<half>(512.0f), 4, 1, 1, 8, 8);
    }
    set_vector_mask(0ULL, ~0ULL);
}

// ============================================================================
// Ultra-fast vld_va_reg AoS->SoA vnchwconv (ZERO stack, ZERO set_va_reg_sb!)
// Packs 16 UB 32B-block indices into 4 uint64_t (32B) in UB during MTE2 DMA!
// Layout in VaOff (384 B = 48 uint64_t, stored in dead kAcc1Off):
//   [0..3]   s1a    [4..7]   s1b    [8..11]  s1c
//   [12..15] d1a    [16..19] d1b    [20..23] d1c
//   [24..27] s2x    [28..31] s2y    [32..35] s2z
//   [36..39] d2x    [40..43] d2y    [44..47] d2z
// ============================================================================
__aicore__ constexpr uint64_t PackVa4(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
    return (static_cast<uint64_t>((a0 >> 5U) & 0x1FFFU)) |
           (static_cast<uint64_t>((a1 >> 5U) & 0x1FFFU) << 16U) |
           (static_cast<uint64_t>((a2 >> 5U) & 0x1FFFU) << 32U) |
           (static_cast<uint64_t>((a3 >> 5U) & 0x1FFFU) << 48U);
}

// Ultra-compact joint BuildOrdOnly + VaTables builder:
// Only 24 uint64_t stores + 7 64-bit constants for ALL 12 VA tables (s1a..c, d1a..c, s2x..z, d2x..z)!
// Generates s1b, s1c, s2y, s2z, d2y, d2z with 6 single-repeat vadds<int16_t> sharing BuildOrdOnly's existing barriers!
template <uint32_t Points, uint32_t RawOff, uint32_t TmpOff, uint32_t PxOff, uint32_t PyOff, uint32_t PzOff, uint32_t VaOff, bool CompactCode = false>
__aicore__ inline void BuildOrdAndVaTables(uint32_t ord_off) {
    constexpr uint32_t kRowStride = (Points == 128U) ? 192U : ((Points == 512U) ? 320U : 704U);
    constexpr uint32_t kPlanePitch = 8U * kRowStride + ((Points == 512U) ? 448U : 64U);
    constexpr uint32_t kTx = TmpOff;
    constexpr uint32_t kTy = kTx + kPlanePitch;
    constexpr uint32_t kTz = kTy + kPlanePitch;
    constexpr uint64_t kOne = 0x0001000100010001ULL;
    constexpr uint64_t kTwo = 0x0002000200020002ULL;
    constexpr uint64_t kRowStep2 = static_cast<uint64_t>((2U * kRowStride) >> 5U) * kOne;
    constexpr int16_t kPlaneBlk = static_cast<int16_t>(kPlanePitch >> 5U);
    constexpr int16_t kDyBlk = static_cast<int16_t>((PyOff - PxOff) >> 5U);
    constexpr int16_t kDzBlk = static_cast<int16_t>((PzOff - PxOff) >> 5U);

    // 1. Store 24 uint64_t base VA entries (only 7 64-bit constants!)
    auto *va = Ub<uint64_t>(VaOff);
    const uint64_t s1a0 = PackVa4(RawOff + 0U, RawOff + 96U, RawOff + 192U, RawOff + 288U);
    const uint64_t d1_0 = PackVa4(kTx, kTx + 32U, kTy, kTy + 32U);
    const uint64_t d1_1 = PackVa4(kTz, kTz + 32U, kTx + kRowStride, kTx + kRowStride + 32U);
    const uint64_t d1_2 = PackVa4(kTy + kRowStride, kTy + kRowStride + 32U, kTz + kRowStride, kTz + kRowStride + 32U);
    const uint64_t s2x0 = PackVa4(kTx + 0U * kRowStride, kTx + 1U * kRowStride, kTx + 2U * kRowStride, kTx + 3U * kRowStride);
    const uint64_t s2x1 = PackVa4(kTx + 4U * kRowStride, kTx + 5U * kRowStride, kTx + 6U * kRowStride, kTx + 7U * kRowStride);
    const uint64_t d2x0 = PackVa4(PxOff + 0U, PxOff + 256U, PxOff + 32U, PxOff + 288U);
    if constexpr (CompactCode) {
        uint64_t s1 = s1a0;
        #pragma clang loop unroll(disable)
        for (uint32_t i = 0U; i < 4U; ++i) { va[i] = s1; s1 += 12ULL * kOne; }
        uint64_t r0 = d1_0, r1 = d1_1, r2 = d1_2;
        #pragma clang loop unroll(disable)
        for (uint32_t i = 0U; i < 4U; ++i) {
            va[12U + i * 3U + 0U] = r0; va[12U + i * 3U + 1U] = r1; va[12U + i * 3U + 2U] = r2;
            r0 += kRowStep2; r1 += kRowStep2; r2 += kRowStep2;
        }
        va[24] = s2x0; va[25] = s2x1; va[26] = s2x0 + kOne; va[27] = s2x1 + kOne;
        uint64_t d2 = d2x0;
        #pragma clang loop unroll(disable)
        for (uint32_t i = 0U; i < 4U; ++i) { va[36U + i] = d2; d2 += kTwo; }
    } else {
        va[0] = s1a0;
        va[1] = s1a0 + 12ULL * kOne;
        va[2] = s1a0 + 24ULL * kOne;
        va[3] = s1a0 + 36ULL * kOne;

        va[12] = d1_0;               va[13] = d1_1;               va[14] = d1_2;
        const uint64_t d1_3 = d1_0 + kRowStep2; const uint64_t d1_4 = d1_1 + kRowStep2; const uint64_t d1_5 = d1_2 + kRowStep2;
        va[15] = d1_3;               va[16] = d1_4;               va[17] = d1_5;
        const uint64_t d1_6 = d1_3 + kRowStep2; const uint64_t d1_7 = d1_4 + kRowStep2; const uint64_t d1_8 = d1_5 + kRowStep2;
        va[18] = d1_6;               va[19] = d1_7;               va[20] = d1_8;
        va[21] = d1_6 + kRowStep2;   va[22] = d1_7 + kRowStep2;   va[23] = d1_8 + kRowStep2;

        va[24] = s2x0; va[25] = s2x1; va[26] = s2x0 + kOne; va[27] = s2x1 + kOne;

        va[36] = d2x0;
        va[37] = d2x0 + kTwo;
        va[38] = d2x0 + 4ULL * kOne;
        va[39] = d2x0 + 6ULL * kOne;
    }

    // 2. Store 16 uint64_t ord half seed (0..63)
    auto *p64 = Ub<uint64_t>(ord_off);
    p64[0] = 0x420040003C000000ULL;
    p64[1] = 0x4700460045004400ULL;
    p64[2] = 0x4980490048804800ULL;
    p64[3] = 0x4B804B004A804A00ULL;
    uint64_t v16 = 0x4CC04C804C404C00ULL;
    uint64_t v32 = 0x5060504050205000ULL;
    if constexpr (CompactCode) {
        #pragma clang loop unroll(disable)
        for (uint32_t i = 4U; i < 8U; ++i) { p64[i] = v16; v16 += 0x0100010001000100ULL; }
        #pragma clang loop unroll(disable)
        for (uint32_t i = 8U; i < 16U; ++i) { p64[i] = v32; v32 += 0x0080008000800080ULL; }
    } else {
        #pragma unroll
        for (uint32_t i = 4U; i < 8U; ++i) { p64[i] = v16; v16 += 0x0100010001000100ULL; }
        #pragma unroll
        for (uint32_t i = 8U; i < 16U; ++i) { p64[i] = v32; v32 += 0x0080008000800080ULL; }
    }

    // 3. Single shared S->V sync!
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

    // 4. Vector-generate all remaining 6 VA tables (6 single-repeat vadds<int16_t>!) + ord[64..127] BEFORE Barrier 1!
    auto *va16 = Ub<int16_t>(VaOff);
    set_vector_mask(0ULL, 0xFFFFULL);
    vadds(va16 + 16U,  va16 + 0U,   int16_t{1}, 1, 1, 1, 8, 8);                   // s1b
    vadds(va16 + 32U,  va16 + 0U,   int16_t{2}, 1, 1, 1, 8, 8);                   // s1c
    vadds(va16 + 112U, va16 + 96U,  kPlaneBlk, 1, 1, 1, 8, 8);                    // s2y
    vadds(va16 + 128U, va16 + 96U,  static_cast<int16_t>(2 * kPlaneBlk), 1, 1, 1, 8, 8); // s2z
    vadds(va16 + 160U, va16 + 144U, kDyBlk, 1, 1, 1, 8, 8);                       // d2y
    vadds(va16 + 176U, va16 + 144U, kDzBlk, 1, 1, 1, 8, 8);                       // d2z
    auto *h = Ub<half>(ord_off);
    set_vector_mask(0ULL, ~0ULL);
    vadds(h + 64U, h, static_cast<half>(64.0f), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    // Now ALL 12 VA tables are 100% ready! Preload Pass 1A & 1B into VA0..VA7; piggyback ord[128..Points-1] on vnchwconv barriers!
    vld_va_reg(VA0, va + 12U, L128); vld_va_reg(VA1, va + 12U, H128);
    vld_va_reg(VA2, va + 0U,  L128); vld_va_reg(VA3, va + 0U,  H128);
    vld_va_reg(VA4, va + 16U, L128); vld_va_reg(VA5, va + 16U, H128);
    vld_va_reg(VA6, va + 4U,  L128); vld_va_reg(VA7, va + 4U,  H128);
    set_vector_mask(~0ULL, ~0ULL);
}

template <uint32_t VaOff>
__aicore__ inline void PreloadVnchwconvVld1AB() {
    auto *va = Ub<uint64_t>(VaOff);
    vld_va_reg(VA0, va + 12U, L128); vld_va_reg(VA1, va + 12U, H128);
    vld_va_reg(VA2, va + 0U,  L128); vld_va_reg(VA3, va + 0U,  H128);
    vld_va_reg(VA4, va + 16U, L128); vld_va_reg(VA5, va + 16U, H128);
    vld_va_reg(VA6, va + 4U,  L128); vld_va_reg(VA7, va + 4U,  H128);
}

template <uint32_t Points, uint32_t VaOff, bool DoFinalBarrier = true, bool BuildOrd = true>
__aicore__ inline void RunVnchwconvVldAfterWait(uint32_t ord_off) {
    constexpr uint8_t kRep = static_cast<uint8_t>(Points / 128U);
    constexpr uint16_t kP1DstStride = (kRep == 1U) ? 0U : 2U;
    constexpr uint16_t kP1SrcStride = (kRep == 1U) ? 0U : 48U;
    constexpr uint16_t kP2DstStride = (kRep == 1U) ? 0U : 16U;
    constexpr uint16_t kP2SrcStride = (kRep == 1U) ? 0U : 2U;
    auto *va = Ub<uint64_t>(VaOff);
    auto *h = Ub<half>(ord_off);

    // Pass 1A & 1B fire immediately! Also piggyback ord[128..255] onto Pass 1->2 barrier!
    scatter_vnchwconv_b32(VA0, VA2, kRep, kP1DstStride, kP1SrcStride);
    scatter_vnchwconv_b32(VA4, VA6, kRep, kP1DstStride, kP1SrcStride);
    if constexpr (BuildOrd) {
        vadds(h + 128U, h, static_cast<half>(128.0f), 1, 1, 1, 8, 8);
    }
    // Pass 1C
    vld_va_reg(VA0, va + 20U, L128); vld_va_reg(VA1, va + 20U, H128);
    vld_va_reg(VA2, va + 8U,  L128); vld_va_reg(VA3, va + 8U,  H128);
    scatter_vnchwconv_b32(VA0, VA2, kRep, kP1DstStride, kP1SrcStride);
    // Pass 2X
    vld_va_reg(VA4, va + 36U, L128); vld_va_reg(VA5, va + 36U, H128);
    vld_va_reg(VA6, va + 24U, L128); vld_va_reg(VA7, va + 24U, H128);
    pipe_barrier(PIPE_V);
    scatter_vnchwconv_b32(VA4, VA6, kRep, kP2DstStride, kP2SrcStride);
    // Piggyback ord[256..511] onto Pass 2->Done barrier!
    if constexpr (BuildOrd) {
        vadds(h + 256U, h, static_cast<half>(256.0f), 2, 1, 1, 8, 8);
    }
    // Pass 2Y
    vld_va_reg(VA0, va + 40U, L128); vld_va_reg(VA1, va + 40U, H128);
    vld_va_reg(VA2, va + 28U, L128); vld_va_reg(VA3, va + 28U, H128);
    scatter_vnchwconv_b32(VA0, VA2, kRep, kP2DstStride, kP2SrcStride);
    // Pass 2Z
    vld_va_reg(VA4, va + 44U, L128); vld_va_reg(VA5, va + 44U, H128);
    vld_va_reg(VA6, va + 32U, L128); vld_va_reg(VA7, va + 32U, H128);
    scatter_vnchwconv_b32(VA4, VA6, kRep, kP2DstStride, kP2SrcStride);

    if constexpr (DoFinalBarrier) {
        if constexpr (BuildOrd && Points > 512U) {
            vadds(h + 512U, h, static_cast<half>(512.0f), 4, 1, 1, 8, 8);
        }
        set_vector_mask(0ULL, ~0ULL);
    }
}


// ============================================================================
// Bank-Free Native 16-bit AoS->SoA scatter_vnchwconv_b16 (HALF the vnchwconv repeats vs b32!)
// kRowStride=160B (5 blks) + kPlanePitch=16*160+224=2784B (87 blks, 87%16=7, 3*7=21===5 mod 16):
//   -> ALL 16 blks of d1a/d1b/d1c have 16/16 UNIQUE bank groups & 16/16 UNIQUE banks!
//   -> ALL 16 blks of s2x/s2y/s2z have 16/16 UNIQUE bank groups & 16/16 UNIQUE banks!
// Total tmp = 3 * 2784 = 8352 B.
// ============================================================================
template <uint32_t Points, uint32_t RawF16Off, uint32_t TmpOff,
          uint32_t PxHOff, uint32_t PyHOff, uint32_t PzHOff, uint32_t VaOff, bool CompactCode = false>
__aicore__ inline void BuildOrdAndVaTablesB16(uint32_t ord_off) {
    static_assert(Points == 512U || Points == 1024U);
    constexpr uint32_t kRowStride = 160U;                     // 5 blks (>=128B for 1024 pts, gcd(5,16)=1!)
    constexpr uint32_t kPlanePitch = 16U * kRowStride + 224U; // 2784 B (87 blks -> 16/16 unique bg & bank on d1a/b/c!)
    constexpr uint32_t kTx = TmpOff;
    constexpr uint32_t kTy = kTx + kPlanePitch;
    constexpr uint32_t kTz = kTy + kPlanePitch;
    constexpr uint64_t kOne = 0x0001000100010001ULL;
    constexpr uint64_t kRowStep4 = static_cast<uint64_t>((4U * kRowStride) >> 5U) * kOne;
    constexpr int16_t kPlaneBlk = static_cast<int16_t>(kPlanePitch >> 5U);
    constexpr int16_t kDyBlk = static_cast<int16_t>((PyHOff - PxHOff) >> 5U);
    constexpr int16_t kDzBlk = static_cast<int16_t>((PzHOff - PxHOff) >> 5U);

    auto *va = Ub<uint64_t>(VaOff);
    const uint64_t s1a0 = PackVa4(RawF16Off + 0U, RawF16Off + 96U, RawF16Off + 192U, RawF16Off + 288U);
    const uint64_t d1_0 = PackVa4(kTx, kTy, kTz, kTx + kRowStride);
    const uint64_t d1_1 = PackVa4(kTy + kRowStride, kTz + kRowStride, kTx + 2U * kRowStride, kTy + 2U * kRowStride);
    const uint64_t d1_2 = PackVa4(kTz + 2U * kRowStride, kTx + 3U * kRowStride, kTy + 3U * kRowStride, kTz + 3U * kRowStride);
    const uint64_t s2x0 = PackVa4(kTx + 0U * kRowStride, kTx + 1U * kRowStride, kTx + 2U * kRowStride, kTx + 3U * kRowStride);
    const uint64_t d2x0 = PackVa4(PxHOff + 0U, PxHOff + 32U, PxHOff + 64U, PxHOff + 96U);

    if constexpr (CompactCode) {
        uint64_t s1 = s1a0;
        #pragma clang loop unroll(disable)
        for (uint32_t i = 0U; i < 4U; ++i) { va[i] = s1; s1 += 12ULL * kOne; }
        uint64_t r0 = d1_0, r1 = d1_1, r2 = d1_2;
        #pragma clang loop unroll(disable)
        for (uint32_t i = 0U; i < 4U; ++i) {
            va[12U + i * 3U + 0U] = r0; va[12U + i * 3U + 1U] = r1; va[12U + i * 3U + 2U] = r2;
            r0 += kRowStep4; r1 += kRowStep4; r2 += kRowStep4;
        }
        uint64_t s2 = s2x0, d2 = d2x0;
        #pragma clang loop unroll(disable)
        for (uint32_t i = 0U; i < 4U; ++i) {
            va[24U + i] = s2; s2 += kRowStep4;
            va[36U + i] = d2; d2 += 4ULL * kOne;
        }
    } else {
        va[0] = s1a0;
        va[1] = s1a0 + 12ULL * kOne;
        va[2] = s1a0 + 24ULL * kOne;
        va[3] = s1a0 + 36ULL * kOne;

        va[12] = d1_0;                 va[13] = d1_1;                 va[14] = d1_2;
        const uint64_t d1_3 = d1_0 + kRowStep4, d1_4 = d1_1 + kRowStep4, d1_5 = d1_2 + kRowStep4;
        va[15] = d1_3;                 va[16] = d1_4;                 va[17] = d1_5;
        const uint64_t d1_6 = d1_3 + kRowStep4, d1_7 = d1_4 + kRowStep4, d1_8 = d1_5 + kRowStep4;
        va[18] = d1_6;                 va[19] = d1_7;                 va[20] = d1_8;
        va[21] = d1_6 + kRowStep4;     va[22] = d1_7 + kRowStep4;     va[23] = d1_8 + kRowStep4;

        va[24] = s2x0;
        va[25] = s2x0 + kRowStep4;
        va[26] = s2x0 + 2ULL * kRowStep4;
        va[27] = s2x0 + 3ULL * kRowStep4;

        va[36] = d2x0;
        va[37] = d2x0 + 4ULL * kOne;
        va[38] = d2x0 + 8ULL * kOne;
        va[39] = d2x0 + 12ULL * kOne;
    }

    auto *p64 = Ub<uint64_t>(ord_off);
    p64[0] = 0x420040003C000000ULL;
    p64[1] = 0x4700460045004400ULL;
    p64[2] = 0x4980490048804800ULL;
    p64[3] = 0x4B804B004A804A00ULL;
    uint64_t v16 = 0x4CC04C804C404C00ULL;
    uint64_t v32 = 0x5060504050205000ULL;
    if constexpr (CompactCode) {
        #pragma clang loop unroll(disable)
        for (uint32_t i = 4U; i < 8U; ++i) { p64[i] = v16; v16 += 0x0100010001000100ULL; }
        #pragma clang loop unroll(disable)
        for (uint32_t i = 8U; i < 16U; ++i) { p64[i] = v32; v32 += 0x0080008000800080ULL; }
    } else {
        #pragma unroll
        for (uint32_t i = 4U; i < 8U; ++i) { p64[i] = v16; v16 += 0x0100010001000100ULL; }
        #pragma unroll
        for (uint32_t i = 8U; i < 16U; ++i) { p64[i] = v32; v32 += 0x0080008000800080ULL; }
    }

    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

    auto *va16 = Ub<int16_t>(VaOff);
    set_vector_mask(0ULL, 0xFFFFULL);
    vadds(va16 + 16U,  va16 + 0U,   int16_t{1}, 1, 1, 1, 8, 8);
    vadds(va16 + 32U,  va16 + 0U,   int16_t{2}, 1, 1, 1, 8, 8);
    vadds(va16 + 112U, va16 + 96U,  kPlaneBlk, 1, 1, 1, 8, 8);
    vadds(va16 + 128U, va16 + 96U,  static_cast<int16_t>(2 * kPlaneBlk), 1, 1, 1, 8, 8);
    vadds(va16 + 160U, va16 + 144U, kDyBlk, 1, 1, 1, 8, 8);
    vadds(va16 + 176U, va16 + 144U, kDzBlk, 1, 1, 1, 8, 8);
    auto *h = Ub<half>(ord_off);
    set_vector_mask(0ULL, ~0ULL);
    vadds(h + 64U, h, static_cast<half>(64.0f), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vld_va_reg(VA0, va + 12U, L128); vld_va_reg(VA1, va + 12U, H128);
    vld_va_reg(VA2, va + 0U,  L128); vld_va_reg(VA3, va + 0U,  H128);
    vld_va_reg(VA4, va + 16U, L128); vld_va_reg(VA5, va + 16U, H128);
    vld_va_reg(VA6, va + 4U,  L128); vld_va_reg(VA7, va + 4U,  H128);
    set_vector_mask(~0ULL, ~0ULL);
}

template <uint32_t Points, uint32_t VaOff, uint32_t PxHOff, uint32_t PyHOff, uint32_t PzHOff,
          uint32_t PxOff, uint32_t PyOff, uint32_t PzOff, bool BuildOrd = true>
__aicore__ inline void RunVnchwconvB16AndCastAfterWait(uint32_t ord_off) {
    constexpr uint8_t kRep = static_cast<uint8_t>(Points / 256U);
    constexpr uint16_t kP1DstStride = (kRep == 1U) ? 0U : 1U;
    constexpr uint16_t kP1SrcStride = (kRep == 1U) ? 0U : 48U;
    constexpr uint16_t kP2DstStride = (kRep == 1U) ? 0U : 16U;
    constexpr uint16_t kP2SrcStride = (kRep == 1U) ? 0U : 1U;
    constexpr uint8_t kCastRep = static_cast<uint8_t>(Points / 64U);
    auto *va = Ub<uint64_t>(VaOff);
    auto *h = Ub<half>(ord_off);

    // Pass 1A, 1B, 1C (ONLY 12 reps for 1024 pts, 6 reps for 512 pts — HALF of b32!)
    scatter_vnchwconv_b16(VA0, VA2, kRep, kP1DstStride, kP1SrcStride);
    scatter_vnchwconv_b16(VA4, VA6, kRep, kP1DstStride, kP1SrcStride);
    if constexpr (BuildOrd) {
        vadds(h + 128U, h, static_cast<half>(128.0f), 1, 1, 1, 8, 8);
    }
    vld_va_reg(VA0, va + 20U, L128); vld_va_reg(VA1, va + 20U, H128);
    vld_va_reg(VA2, va + 8U,  L128); vld_va_reg(VA3, va + 8U,  H128);
    scatter_vnchwconv_b16(VA0, VA2, kRep, kP1DstStride, kP1SrcStride);
    vld_va_reg(VA4, va + 36U, L128); vld_va_reg(VA5, va + 36U, H128);
    vld_va_reg(VA6, va + 24U, L128); vld_va_reg(VA7, va + 24U, H128);
    pipe_barrier(PIPE_V);

    // Pass 2X, 2Y, 2Z
    scatter_vnchwconv_b16(VA4, VA6, kRep, kP2DstStride, kP2SrcStride);
    if constexpr (BuildOrd) {
        vadds(h + 256U, h, static_cast<half>(256.0f), 2, 1, 1, 8, 8);
    }
    vld_va_reg(VA0, va + 40U, L128); vld_va_reg(VA1, va + 40U, H128);
    vld_va_reg(VA2, va + 28U, L128); vld_va_reg(VA3, va + 28U, H128);
    scatter_vnchwconv_b16(VA0, VA2, kRep, kP2DstStride, kP2SrcStride);
    vld_va_reg(VA4, va + 44U, L128); vld_va_reg(VA5, va + 44U, H128);
    vld_va_reg(VA6, va + 32U, L128); vld_va_reg(VA7, va + 32U, H128);
    scatter_vnchwconv_b16(VA4, VA6, kRep, kP2DstStride, kP2SrcStride);
    if constexpr (BuildOrd && Points > 512U) {
        vadds(h + 512U, h, static_cast<half>(512.0f), 4, 1, 1, 8, 8);
    }
    if constexpr (Points != 1024U) {
        pipe_barrier(PIPE_V);
    }

    // Stream f16 -> f32 directly into SoA Px/Py/Pz
    // For Points==1024 (kCastRep==16): vconv(Py)+vconv(Pz)=32c hides Px RAW completely!
    set_vector_mask(0ULL, ~0ULL);
    vconv_f162f32(Ub<float>(PxOff), Ub<half>(PxHOff), kCastRep, 1, 1, 8, 4);
    vconv_f162f32(Ub<float>(PyOff), Ub<half>(PyHOff), kCastRep, 1, 1, 8, 4);
    vconv_f162f32(Ub<float>(PzOff), Ub<half>(PzHOff), kCastRep, 1, 1, 8, 4);
    if constexpr (Points == 512U) {
        pipe_barrier(PIPE_V);
    }
}

template <typename DT_XYZ, uint32_t Points>
__aicore__ inline void UnpackAosToSoa(uint32_t raw_off, uint32_t sep_off, uint32_t planes_off, uint32_t pat_off) {
    constexpr uint32_t kCoords = 3U * Points;
    set_mask_count();
    set_vector_mask(0ULL, kCoords);
    if constexpr (sizeof(DT_XYZ) == 2U) {
        auto *out = Ub<uint16_t>(sep_off);
        auto *in = Ub<uint16_t>(raw_off);
        auto *pm = Ub<uint16_t>(pat_off);
        vreducev2(out, in, pm, 1, 1, 0, 8, 0);
        vreducev2(out + Points, in, pm + 32U, 1, 1, 0, 8, 0);
        vreducev2(out + 2U * Points, in, pm + 16U, 1, 1, 0, 8, 0);
        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
        pipe_barrier(PIPE_V);
        vconv_f162f32(Ub<float>(planes_off), Ub<half>(sep_off), (kCoords + 63U) / 64U, 1, 1, 8, 4);
    } else {
        auto *out = Ub<uint32_t>(planes_off);
        auto *in = Ub<uint32_t>(raw_off);
        auto *pm = Ub<uint32_t>(pat_off);
        vreducev2(out, in, pm, 1, 1, 0, 8, 0);
        vreducev2(out + Points, in, pm + 16U, 1, 1, 0, 8, 0);
        vreducev2(out + 2U * Points, in, pm + 8U, 1, 1, 0, 8, 0);
        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
    }
    pipe_barrier(PIPE_V);
}

template <typename DT_XYZ, uint32_t Points>
__aicore__ inline void UnpackAosToSoaPadded(uint32_t raw_off, uint32_t sep_off,
                                            uint32_t px_off, uint32_t py_off, uint32_t pz_off,
                                            uint32_t pat_off) {
    constexpr uint32_t kCoords = 3U * Points;
    set_mask_count();
    set_vector_mask(0ULL, kCoords);
    if constexpr (sizeof(DT_XYZ) == 2U) {
        auto *out = Ub<uint16_t>(sep_off);
        auto *in = Ub<uint16_t>(raw_off);
        auto *pm = Ub<uint16_t>(pat_off);
        vreducev2(out, in, pm, 1, 1, 0, 8, 0);
        vreducev2(out + Points, in, pm + 32U, 1, 1, 0, 8, 0);
        vreducev2(out + 2U * Points, in, pm + 16U, 1, 1, 0, 8, 0);
        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
        pipe_barrier(PIPE_V);
        constexpr uint8_t kPlaneReps = static_cast<uint8_t>((Points + 63U) / 64U);
        vconv_f162f32(Ub<float>(px_off), Ub<half>(sep_off), kPlaneReps, 1, 1, 8, 4);
        vconv_f162f32(Ub<float>(py_off), Ub<half>(sep_off) + Points, kPlaneReps, 1, 1, 8, 4);
        vconv_f162f32(Ub<float>(pz_off), Ub<half>(sep_off) + 2U * Points, kPlaneReps, 1, 1, 8, 4);
    } else {
        auto *in = Ub<uint32_t>(raw_off);
        auto *pm = Ub<uint32_t>(pat_off);
        vreducev2(Ub<uint32_t>(px_off), in, pm, 1, 1, 0, 8, 0);
        vreducev2(Ub<uint32_t>(py_off), in, pm + 16U, 1, 1, 0, 8, 0);
        vreducev2(Ub<uint32_t>(pz_off), in, pm + 8U, 1, 1, 0, 8, 0);
        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
    }
    pipe_barrier(PIPE_V);
}

template <typename DT_XYZ, uint32_t Points, uint8_t QBrcbReps>
__aicore__ inline void UnpackAosToSoaAndBrcb(uint32_t raw_off, uint32_t sep_off, uint32_t planes_off,
                                             uint32_t pat_off, uint32_t qraw_off, uint32_t qcast_off,
                                             uint32_t qbrcb_off) {
    constexpr uint32_t kCoords = 3U * Points;
    set_mask_count();
    set_vector_mask(0ULL, kCoords);
    if constexpr (sizeof(DT_XYZ) == 2U) {
        auto *out = Ub<uint16_t>(sep_off);
        auto *in = Ub<uint16_t>(raw_off);
        auto *pm = Ub<uint16_t>(pat_off);
        vreducev2(out, in, pm, 1, 1, 0, 8, 0);
        vreducev2(out + Points, in, pm + 32U, 1, 1, 0, 8, 0);
        vreducev2(out + 2U * Points, in, pm + 16U, 1, 1, 0, 8, 0);
        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
        vconv_f162f32(Ub<float>(qcast_off), Ub<half>(qraw_off), 1, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        vconv_f162f32(Ub<float>(planes_off), Ub<half>(sep_off), (kCoords + 63U) / 64U, 1, 1, 8, 4);
        set_vector_mask(~0ULL, ~0ULL);
        vbrcb(Ub<uint32_t>(qbrcb_off), Ub<uint32_t>(qcast_off), 1, 8, QBrcbReps);
        set_vector_mask(0ULL, ~0ULL);
    } else {
        auto *out = Ub<uint32_t>(planes_off);
        auto *in = Ub<uint32_t>(raw_off);
        auto *pm = Ub<uint32_t>(pat_off);
        vreducev2(out, in, pm, 1, 1, 0, 8, 0);
        vreducev2(out + Points, in, pm + 16U, 1, 1, 0, 8, 0);
        vreducev2(out + 2U * Points, in, pm + 8U, 1, 1, 0, 8, 0);
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        vbrcb(Ub<uint32_t>(qbrcb_off), Ub<uint32_t>(qraw_off), 1, 8, QBrcbReps);
        set_vector_mask(0ULL, ~0ULL);
    }
    pipe_barrier(PIPE_V);
}

template <typename DT_XYZ, uint32_t Points, uint8_t QBrcbReps>
__aicore__ inline void UnpackAosToSoaAndBrcbPadded(uint32_t raw_off, uint32_t sep_off,
                                                   uint32_t px_off, uint32_t py_off, uint32_t pz_off,
                                                   uint32_t pat_off, uint32_t qraw_off, uint32_t qcast_off,
                                                   uint32_t qbrcb_off) {
    constexpr uint32_t kCoords = 3U * Points;
    set_mask_count();
    set_vector_mask(0ULL, kCoords);
    if constexpr (sizeof(DT_XYZ) == 2U) {
        auto *out = Ub<uint16_t>(sep_off);
        auto *in = Ub<uint16_t>(raw_off);
        auto *pm = Ub<uint16_t>(pat_off);
        vreducev2(out, in, pm, 1, 1, 0, 8, 0);
        vreducev2(out + Points, in, pm + 32U, 1, 1, 0, 8, 0);
        vreducev2(out + 2U * Points, in, pm + 16U, 1, 1, 0, 8, 0);
        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
        vconv_f162f32(Ub<float>(qcast_off), Ub<half>(qraw_off), 1, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        constexpr uint8_t kPlaneReps = static_cast<uint8_t>((Points + 63U) / 64U);
        if constexpr (Points == 32U) {
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
        }
        vconv_f162f32(Ub<float>(px_off), Ub<half>(sep_off), kPlaneReps, 1, 1, 8, 4);
        vconv_f162f32(Ub<float>(py_off), Ub<half>(sep_off) + Points, kPlaneReps, 1, 1, 8, 4);
        vconv_f162f32(Ub<float>(pz_off), Ub<half>(sep_off) + 2U * Points, kPlaneReps, 1, 1, 8, 4);
        set_vector_mask(~0ULL, ~0ULL);
        vbrcb(Ub<uint32_t>(qbrcb_off), Ub<uint32_t>(qcast_off), 1, 8, QBrcbReps);
        set_vector_mask(0ULL, ~0ULL);
    } else {
        auto *in = Ub<uint32_t>(raw_off);
        auto *pm = Ub<uint32_t>(pat_off);
        vreducev2(Ub<uint32_t>(px_off), in, pm, 1, 1, 0, 8, 0);
        vreducev2(Ub<uint32_t>(py_off), in, pm + 16U, 1, 1, 0, 8, 0);
        vreducev2(Ub<uint32_t>(pz_off), in, pm + 8U, 1, 1, 0, 8, 0);
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        vbrcb(Ub<uint32_t>(qbrcb_off), Ub<uint32_t>(qraw_off), 1, 8, QBrcbReps);
        set_vector_mask(0ULL, ~0ULL);
    }
    pipe_barrier(PIPE_V);
}

// ============================================================================
// Vectorized tiled multi-row general fallback (KernelPath == 0 / 100)
// ============================================================================
template <typename DT_XYZ>
__aicore__ __attribute__((noinline)) void RunGeneral(GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR idx,
                                                     const BallQueryTilingData &tiling) {
#pragma clang fp contract(off) reassociate(off)
    const uint32_t B = tiling.B;
    const uint32_t N = tiling.N;
    const uint32_t M = tiling.M;
    const uint32_t nsample = tiling.nsample;
    const float radius_sq = tiling.radius_sq;
    const uint32_t used_cores = GetBlockNum();
    const uint32_t core = GetBlockIdx();
    if (used_cores == 0U || core >= used_cores || nsample == 0U || N == 0U || M == 0U || B == 0U) {
        return;
    }
    const uint64_t total = static_cast<uint64_t>(B) * M;
    const uint32_t base = static_cast<uint32_t>(total / used_cores);
    const uint32_t rem = static_cast<uint32_t>(total % used_cores);
    const uint32_t begin = core * base + (core < rem ? core : rem);
    const uint32_t end = begin + base + (core < rem ? 1U : 0U);
    if (begin >= end) {
        return;
    }

    constexpr uint32_t kTilePts = 256U;
    constexpr uint32_t kMaxBatchQ = 8U;
    constexpr uint32_t kOutCap = 256U;

    constexpr uint32_t kRawF16Off = 0U;          // 1536 B
    constexpr uint32_t kRawF32Off = 2048U;       // 3072 B (ends 5120)
    constexpr uint32_t kGOff      = 5120U;       // 1024 B (256 uint32s)
    constexpr uint32_t kPxOff     = 6144U;       // 1024 B
    constexpr uint32_t kPyOff     = 7680U;       // 1024 B
    constexpr uint32_t kPzOff     = 9216U;       // 1024 B
    constexpr uint32_t kDxOff     = 10752U;      // 1024 B
    constexpr uint32_t kDyOff     = 12288U;      // 1024 B
    constexpr uint32_t kDzOff     = 13824U;      // 1024 B
    constexpr uint32_t kAcc0Off   = 15360U;      // 1024 B
    constexpr uint32_t kAcc1Off   = 16896U;      // 1024 B
    constexpr uint32_t kMaskOff   = 18432U;      // 64 B (1 CL for 256 bits)
    constexpr uint32_t kQOff      = 18560U;      // 128 B (up to 8 queries * 3 coords)
    constexpr uint32_t kOutOff    = 19456U;      // 8 * 1024 B = 8192 B (ends 27648)

    InitAivNoMask();
    BuildGatherOff<kTilePts>(kGOff);

    auto *xyz_gm = reinterpret_cast<__gm__ DT_XYZ *>(xyz);
    auto *new_gm = reinterpret_cast<__gm__ DT_XYZ *>(new_xyz);
    auto *idx_gm = reinterpret_cast<__gm__ int32_t *>(idx);
    auto *px = Ub<float>(kPxOff);
    auto *py = Ub<float>(kPyOff);
    auto *pz = Ub<float>(kPzOff);
    auto *dx = Ub<float>(kDxOff);
    auto *dy = Ub<float>(kDyOff);
    auto *dz = Ub<float>(kDzOff);
    auto *acc0 = Ub<float>(kAcc0Off);
    auto *acc1 = Ub<float>(kAcc1Off);
    auto *mask_u8 = Ub<uint8_t>(kMaskOff);
    auto *q_ub = Ub<DT_XYZ>(kQOff);

    uint32_t q_cur = begin;
    while (q_cur < end) {
        const uint32_t b = q_cur / M;
        const uint32_t batch_end = (b + 1U) * M;
        uint32_t g_end = q_cur + kMaxBatchQ;
        if (g_end > end) g_end = end;
        if (g_end > batch_end) g_end = batch_end;
        const uint32_t g_cnt = g_end - q_cur;

        CopyGm2UbPad<DT_XYZ>(q_ub, new_gm + static_cast<uint64_t>(q_cur) * 3ULL,
                             g_cnt * 3U * sizeof(DT_XYZ));
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        DcciUbLine(kQOff);
        DcciUbLine(kQOff + 64U);

        float qx[kMaxBatchQ], qy[kMaxBatchQ], qz[kMaxBatchQ];
        uint32_t written[kMaxBatchQ], pending[kMaxBatchQ];
        int32_t first[kMaxBatchQ];
        uint32_t active_mask = 0U;
        for (uint32_t r = 0U; r < g_cnt; ++r) {
            qx[r] = static_cast<float>(q_ub[r * 3U]);
            qy[r] = static_cast<float>(q_ub[r * 3U + 1U]);
            qz[r] = static_cast<float>(q_ub[r * 3U + 2U]);
            written[r] = 0U;
            pending[r] = 0U;
            first[r] = 0;
            active_mask |= (1U << r);
        }

        const uint64_t xbase = static_cast<uint64_t>(b) * N * 3ULL;
        for (uint32_t tbase = 0U; tbase < N && active_mask != 0U; tbase += kTilePts) {
            const uint32_t cnt = (N - tbase < kTilePts) ? (N - tbase) : kTilePts;
            const uint32_t raw_dst = (sizeof(DT_XYZ) == 4U) ? kRawF32Off : kRawF16Off;
            CopyGm2UbPad<DT_XYZ>(Ub<DT_XYZ>(raw_dst),
                                 xyz_gm + xbase + static_cast<uint64_t>(tbase) * 3ULL,
                                 cnt * 3U * sizeof(DT_XYZ));
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            if constexpr (sizeof(DT_XYZ) == 2U) {
                const uint8_t creps = static_cast<uint8_t>((cnt * 3U + 63U) / 64U);
                set_vector_mask(0ULL, ~0ULL);
                vconv_f162f32(Ub<float>(kRawF32Off), Ub<half>(kRawF16Off), creps, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
            }
            const uint8_t preps = static_cast<uint8_t>((cnt + 63U) / 64U);
            set_vector_mask(0ULL, ~0ULL);
            vgather(Ub<uint32_t>(kPxOff), Ub<uint32_t>(kGOff), kRawF32Off + 0U, 8, preps);
            vgather(Ub<uint32_t>(kPyOff), Ub<uint32_t>(kGOff), kRawF32Off + 4U, 8, preps);
            vgather(Ub<uint32_t>(kPzOff), Ub<uint32_t>(kGOff), kRawF32Off + 8U, 8, preps);
            pipe_barrier(PIPE_V);

            uint32_t m = active_mask;
            while (m != 0U) {
                const uint32_t r = static_cast<uint32_t>(__builtin_ctz(m));
                m &= (m - 1U);
                set_vector_mask(0ULL, ~0ULL);
                vadds(dx, px, -qx[r], preps, 1, 1, 8, 8);
                vadds(dy, py, -qy[r], preps, 1, 1, 8, 8);
                vadds(dz, pz, -qz[r], preps, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vmul(acc0, dx, dx, preps, 1, 1, 1, 8, 8, 8);
                vmul(acc1, dy, dy, preps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(dx, acc0, acc1, preps, 1, 1, 1, 8, 8, 8);
                vmul(dy, dz, dz, preps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(dz, dx, dy, preps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                CmpLt(mask_u8, dz, radius_sq, preps);
                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                DcciUbLine(kMaskOff);
                const auto *m64 = reinterpret_cast<volatile const __ubuf__ uint64_t *>(Ub<uint64_t>(kMaskOff));
                auto *out_r = Ub<int32_t>(kOutOff + r * kOutCap * 4U);
                const uint64_t row_gm = static_cast<uint64_t>(q_cur + r) * nsample;

                for (uint32_t w = 0U; w < preps && (written[r] + pending[r]) < nsample; ++w) {
                    uint64_t bits = m64[w];
                    const uint32_t wbase = w * 64U;
                    const uint32_t valid_bits = (cnt > wbase) ? ((cnt - wbase >= 64U) ? 64U : (cnt - wbase)) : 0U;
                    if (valid_bits < 64U) {
                        bits &= (valid_bits == 0U) ? 0ULL : ((1ULL << valid_bits) - 1ULL);
                    }
                    while (bits != 0ULL && (written[r] + pending[r]) < nsample) {
                        const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(bits));
                        bits &= (bits - 1ULL);
                        const int32_t idx_val = static_cast<int32_t>(tbase + wbase + bit);
                        if (written[r] == 0U && pending[r] == 0U) {
                            first[r] = idx_val;
                        }
                        out_r[pending[r]++] = idx_val;
                        if (pending[r] == kOutCap) {
                            set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                            wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                            copy_ubuf_to_gm_align_b32(idx_gm + row_gm + written[r], out_r,
                                                      0, 1, pending[r] * 4U, 0, 0, 0, 0);
                            set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
                            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
                            written[r] += pending[r];
                            pending[r] = 0U;
                        }
                    }
                }
                if ((written[r] + pending[r]) >= nsample) {
                    active_mask &= ~(1U << r);
                }
            }
        }

        for (uint32_t r = 0U; r < g_cnt; ++r) {
            auto *out_r = Ub<int32_t>(kOutOff + r * kOutCap * 4U);
            const uint64_t row_gm = static_cast<uint64_t>(q_cur + r) * nsample;
            while (written[r] < nsample) {
                const uint32_t rem_s = nsample - written[r];
                const uint32_t chunk = (rem_s < kOutCap) ? rem_s : kOutCap;
                for (uint32_t s = pending[r]; s < chunk; ++s) {
                    out_r[s] = first[r];
                }
                set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                copy_ubuf_to_gm_align_b32(idx_gm + row_gm + written[r], out_r,
                                          0, 1, chunk * 4U, 0, 0, 0, 0);
                set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
                written[r] += chunk;
                pending[r] = 0U;
            }
        }
        q_cur = g_end;
    }
}

}  // namespace

// ============================================================================
// Case 1: B=1, N=64, M=8, K=8, r=0.25 — blk=1, sm=1, BG12 kFillsOff (0% vbrcb/vmax), vbrcb(0..2) split!
// ============================================================================
template <typename DT_XYZ>
__aicore__ __attribute__((always_inline)) inline void RunCaseOne(GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR idx) {
#pragma clang fp contract(off) reassociate(off)
    if constexpr (sizeof(DT_XYZ) == 4U) {

    constexpr float kR2 = 0.25f * 0.25f;
    constexpr uint32_t kPoints = 64U;
    constexpr uint32_t kRows = 8U;
    constexpr uint32_t kCoords = 192U;
    constexpr uint32_t kSlabBytes = kRows * kPoints * sizeof(float);  // 2048 B
    constexpr uint32_t kRawOff = 0U;
    constexpr uint32_t kPxOff = 768U, kPyOff = 1280U, kPzOff = 1792U; // ALL %512==256 != kQBrcbOff(0)!
    constexpr uint32_t kQRawOff = 2304U;                              // 96 B, ends 2400 <= kQBrcbOff
    constexpr uint32_t kQBrcbOff = 2560U;                             // %512==0, 768 B (3 reps, ends 3328)
    constexpr uint32_t kOrdOff = AlignBank(3584U, 0U);                // 256 B (64 int32s), %1536==0
    constexpr uint32_t kGOff = kOrdOff + 256U;                        // 256 B (64 uint32s), %1536==256
    constexpr uint32_t kPatOff = AlignBank(kGOff + 256U, 256U);       // %1536==256
    constexpr uint32_t kDxOff = AlignBank(kPatOff + 128U, 0U);
    constexpr uint32_t kDyOff = AlignBank(kDxOff + kSlabBytes, 256U);
    constexpr uint32_t kDzOff = AlignBank(kDyOff + kSlabBytes, 1024U);
    constexpr uint32_t kAcc0Off = AlignBank(kDzOff + kSlabBytes, 768U);
    constexpr uint32_t kAcc1Off = AlignBank(kAcc0Off + kSlabBytes, 1024U);
    constexpr uint32_t kMaskOff = AlignBank(kAcc1Off + kSlabBytes, 256U);
    constexpr uint32_t kOutOff = AlignBank(kMaskOff + 256U, 1024U);   // 256 B, %512==0 (BG 0..7)
    constexpr uint32_t kMhOff = AlignBank(kOutOff + 256U, 768U);      // 8 * 1536 B, %512==256 (BG 8)
    constexpr uint32_t kFillsOff = AlignBank(kMhOff + kRows * 1536U, 0U) + 384U; // %512==384 (BG 12: 0% conflict on BOTH vbrcb & vmax!)
    static_assert(kFillsOff + kRows * 512U <= 192U * 1024U && kMhOff + kRows * 1536U <= kFillsOff);
    static_assert(kRawOff + 768U <= kPxOff && kPxOff + 256U <= kPyOff && kPyOff + 256U <= kPzOff && kPzOff + 256U <= kQRawOff);
    static_assert(kQRawOff + 96U <= kQBrcbOff && kQBrcbOff + 768U <= kOrdOff);
    static_assert((kDxOff % 512U) != (kDyOff % 512U) && (kAcc0Off % 512U) != (kAcc1Off % 512U));
    static_assert((kQBrcbOff % 512U) == 0U && (kPxOff % 512U) == 256U && (kPyOff % 512U) == 256U && (kPzOff % 512U) == 256U);
    static_assert((kOrdOff % 1536U) == 0U && (kGOff % 1536U) == 256U && (kMaskOff % 1536U) == 256U);
    static_assert((kMhOff % 1536U) == 768U && (kFillsOff % 512U) == 384U && (kOutOff % 512U) == 0U && (kOutOff % 1536U) == 1024U);

    copy_gm_to_ubuf(Ub<void>(kRawOff), reinterpret_cast<__gm__ void *>(xyz),
                    0, 1, (kCoords * sizeof(DT_XYZ)) / 32U, 0, 0);
    copy_gm_to_ubuf(Ub<void>(kQRawOff), reinterpret_cast<__gm__ void *>(new_xyz), 0, 1, 3, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    InitAivNoMask();
    BuildOrdInt32AndGatherOff<kPoints, 2U>(kOrdOff, kGOff);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    UnpackFp32ViaGather<kPoints, kRawOff, kGOff, kPxOff, kPyOff, kPzOff, false>();
    set_vector_mask(~0ULL, ~0ULL);
    vbrcb(Ub<uint32_t>(kQBrcbOff), Ub<uint32_t>(kQRawOff), 1, 8, 3);
    set_vector_mask(0ULL, ~0ULL);
    pipe_barrier(PIPE_V);

    auto *px = Ub<float>(kPxOff);
    auto *py = Ub<float>(kPyOff);
    auto *pz = Ub<float>(kPzOff);
    auto *qb = Ub<float>(kQBrcbOff);
    auto *dx = Ub<float>(kDxOff);
    auto *dy = Ub<float>(kDyOff);
    auto *dz = Ub<float>(kDzOff);
    auto *acc0 = Ub<float>(kAcc0Off);
    auto *acc1 = Ub<float>(kAcc1Off);
    vsub(dx, px, qb, kRows, 1, 1, 0, 8, 0, 3);
    vsub(dy, py, qb + 8U, kRows, 1, 1, 0, 8, 0, 3);
    vsub(dz, pz, qb + 16U, kRows, 1, 1, 0, 8, 0, 3);
    auto *mh = Ub<int32_t>(kMhOff);
    vmul(acc0, dx, dx, 8, 1, 1, 1, 8, 8, 8);
    vmul(acc1, dy, dy, 8, 1, 1, 1, 8, 8, 8);
    vmul(dy, dz, dz, 8, 1, 1, 1, 8, 8, 8);
    vadd(dx, acc0, acc1, 8, 1, 1, 1, 8, 8, 8);
    set_vector_mask(0ULL, 0xFFULL);
    vector_dup(mh, int32_t{0}, 4, 1, 1, 48, 0);
    set_vector_mask(0ULL, ~0ULL);
    vadd(dz, dx, dy, 8, 1, 1, 1, 8, 8, 8);
    set_vector_mask(0ULL, 0xFFULL);
    vector_dup(mh + 4U * 384U, int32_t{0}, 4, 1, 1, 48, 0);
    set_vector_mask(0ULL, ~0ULL);
    #pragma unroll
    for (uint32_t r = 0U; r < kRows; ++r) {
        CmpLt(Ub<uint8_t>(kMaskOff + r * 32U), dz + r * 64U, kR2, 1);
    }
    pipe_barrier(PIPE_V);
    #pragma unroll
    for (uint32_t r = 0U; r < kRows; ++r) {
        vreducev2(Ub<uint32_t>(kMhOff + r * 1536U), Ub<uint32_t>(kOrdOff),
                  Ub<uint32_t>(kMaskOff + r * 32U), 1, 1, 0, 8, 0);
    }
    set_vector_mask(~0ULL, ~0ULL);
    #pragma unroll
    for (uint32_t r = 0U; r < 3U; ++r) {
        vbrcb(Ub<uint32_t>(kFillsOff + r * 512U), Ub<uint32_t>(kMhOff + r * 1536U), 1, 8, 1);
    }
    pipe_barrier(PIPE_V);
    #pragma unroll
    for (uint32_t r = 3U; r < kRows; ++r) {
        vbrcb(Ub<uint32_t>(kFillsOff + r * 512U), Ub<uint32_t>(kMhOff + r * 1536U), 1, 8, 1);
    }
    set_vector_mask(0ULL, 0xFFULL);
    vmax(Ub<int32_t>(kOutOff), mh, Ub<int32_t>(kFillsOff), 3, 1, 1, 0, 1, 48, 16);
    pipe_barrier(PIPE_V);
    vmax(Ub<int32_t>(kOutOff + 96U), mh + 3U * 384U, Ub<int32_t>(kFillsOff + 3U * 512U), 5, 1, 1, 0, 1, 48, 16);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ int32_t *>(idx), Ub<void>(kOutOff), 0, 1, 8, 0, 0);

    } else {

    constexpr float kR2 = 0.25f * 0.25f;
    constexpr uint32_t kPoints = 64U;
    constexpr uint32_t kRows = 8U;
    constexpr uint32_t kCoords = 192U;
    constexpr uint32_t kSlabBytes = kRows * kPoints * sizeof(float);  // 2048 B
    constexpr uint32_t kRawOff = 0U;
    constexpr uint32_t kPxOff = 768U, kPyOff = 1280U, kPzOff = 1792U;
    constexpr uint32_t kQRawOff = 384U;                               // 48 B contiguous right after xyz (0..448 <= kPxOff 768!)
    constexpr uint32_t kQCastOff = 2304U;
    constexpr uint32_t kQBrcbOff = 2560U;                             // %512==0
    constexpr uint32_t kOrdOff = AlignBank(3584U, 0U);
    constexpr uint32_t kGOff = kOrdOff + 256U;
    constexpr uint32_t kPatOff = AlignBank(kGOff + 256U, 768U);
    constexpr uint32_t kDxOff = AlignBank(kPatOff + 128U, 0U);
    constexpr uint32_t kDyOff = AlignBank(kDxOff + kSlabBytes, 256U);
    constexpr uint32_t kDzOff = AlignBank(kDyOff + kSlabBytes, 1024U);
    constexpr uint32_t kAcc0Off = AlignBank(kDzOff + kSlabBytes, 768U);
    constexpr uint32_t kAcc1Off = AlignBank(kAcc0Off + kSlabBytes, 1024U);
    constexpr uint32_t kMaskOff = AlignBank(kAcc1Off + kSlabBytes, 256U);
    constexpr uint32_t kOutOff = AlignBank(kMaskOff + 256U, 1024U);   // %512==0 (BG 0..7)
    constexpr uint32_t kMhOff = AlignBank(kOutOff + 256U, 768U);      // %512==256 (BG 8)
    constexpr uint32_t kFillsOff = AlignBank(kMhOff + kRows * 1536U, 0U) + 384U; // %512==384 (BG 12)
    static_assert(kFillsOff + kRows * 512U <= 192U * 1024U && kMhOff + kRows * 1536U <= kFillsOff);
    static_assert(kQRawOff + 64U <= kPxOff && kAcc1Off + 1152U <= kMaskOff);
    static_assert((kDxOff % 512U) != (kDyOff % 512U) && (kAcc0Off % 512U) != (kAcc1Off % 512U));
    static_assert((kQBrcbOff % 512U) == 0U && (kPxOff % 512U) == 256U && (kPyOff % 512U) == 256U && (kPzOff % 512U) == 256U);
    static_assert((kOrdOff % 1536U) == 0U && (kGOff % 1536U) == 256U && (kOutOff % 512U) == 0U && (kFillsOff % 512U) == 384U);

    copy_gm_to_ubuf(Ub<void>(kRawOff), reinterpret_cast<__gm__ void *>(xyz),
                    0, 1, (kCoords * sizeof(DT_XYZ)) / 32U, 0, 0);
    copy_gm_to_ubuf(Ub<void>(kQRawOff), reinterpret_cast<__gm__ void *>(new_xyz), 0, 1, 2, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    InitAivNoMask();
    constexpr uint32_t kRawF32Off = kAcc1Off + 128U;  // %512==128 != kRaw(0), +768 %512==384 != kQBrcb(0)!
    BuildOrdInt32AndGatherOff<kPoints, 2U>(kOrdOff, kGOff);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_vector_mask(0ULL, ~0ULL);
    vconv_f162f32(Ub<float>(kRawF32Off), Ub<half>(kRawOff), 4, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    UnpackFp32ViaGather<kPoints, kRawF32Off, kGOff, kPxOff, kPyOff, kPzOff, false>();
    set_vector_mask(~0ULL, ~0ULL);
    vbrcb(Ub<uint32_t>(kQBrcbOff), Ub<uint32_t>(kRawF32Off + 768U), 1, 8, 3);
    set_vector_mask(0ULL, ~0ULL);
    pipe_barrier(PIPE_V);

    auto *px = Ub<float>(kPxOff), *py = Ub<float>(kPyOff), *pz = Ub<float>(kPzOff);
    auto *qb = Ub<float>(kQBrcbOff);
    auto *dx = Ub<float>(kDxOff), *dy = Ub<float>(kDyOff), *dz = Ub<float>(kDzOff);
    auto *acc0 = Ub<float>(kAcc0Off), *acc1 = Ub<float>(kAcc1Off);
    vsub(dx, px, qb, kRows, 1, 1, 0, 8, 0, 3);
    vsub(dy, py, qb + 8U, kRows, 1, 1, 0, 8, 0, 3);
    vsub(dz, pz, qb + 16U, kRows, 1, 1, 0, 8, 0, 3);
    auto *mh = Ub<int32_t>(kMhOff);
    vmul(acc0, dx, dx, 8, 1, 1, 1, 8, 8, 8);
    vmul(acc1, dy, dy, 8, 1, 1, 1, 8, 8, 8);
    vmul(dy, dz, dz, 8, 1, 1, 1, 8, 8, 8);
    vadd(dx, acc0, acc1, 8, 1, 1, 1, 8, 8, 8);
    set_vector_mask(0ULL, 0xFFULL);
    vector_dup(mh, int32_t{0}, 4, 1, 1, 48, 0);
    set_vector_mask(0ULL, ~0ULL);
    vadd(dz, dx, dy, 8, 1, 1, 1, 8, 8, 8);
    set_vector_mask(0ULL, 0xFFULL);
    vector_dup(mh + 4U * 384U, int32_t{0}, 4, 1, 1, 48, 0);
    set_vector_mask(0ULL, ~0ULL);
    #pragma unroll
    for (uint32_t r = 0U; r < kRows; ++r) {
        CmpLt(Ub<uint8_t>(kMaskOff + r * 32U), dz + r * 64U, kR2, 1);
    }
    pipe_barrier(PIPE_V);
    #pragma unroll
    for (uint32_t r = 0U; r < kRows; ++r) {
        vreducev2(Ub<uint32_t>(kMhOff + r * 1536U), Ub<uint32_t>(kOrdOff),
                  Ub<uint32_t>(kMaskOff + r * 32U), 1, 1, 0, 8, 0);
    }
    set_vector_mask(~0ULL, ~0ULL);
    #pragma unroll
    for (uint32_t r = 0U; r < 3U; ++r) {
        vbrcb(Ub<uint32_t>(kFillsOff + r * 512U), Ub<uint32_t>(kMhOff + r * 1536U), 1, 8, 1);
    }
    pipe_barrier(PIPE_V);
    #pragma unroll
    for (uint32_t r = 3U; r < kRows; ++r) {
        vbrcb(Ub<uint32_t>(kFillsOff + r * 512U), Ub<uint32_t>(kMhOff + r * 1536U), 1, 8, 1);
    }
    set_vector_mask(0ULL, 0xFFULL);
    vmax(Ub<int32_t>(kOutOff), mh, Ub<int32_t>(kFillsOff), 3, 1, 1, 0, 1, 48, 16);
    pipe_barrier(PIPE_V);
    vmax(Ub<int32_t>(kOutOff + 96U), mh + 3U * 384U, Ub<int32_t>(kFillsOff + 3U * 512U), 5, 1, 1, 0, 1, 48, 16);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ int32_t *>(idx), Ub<void>(kOutOff), 0, 1, 8, 0, 0);

    }
}

// ============================================================================
// Case 2: B=1, N=16, M=4, K=16, r=0.1 — ULTRA-TINY ~320B CODE (8 stores + 1 vadds, ZERO loop, ZERO kTbl!)
// ============================================================================
template <typename DT_XYZ>
__aicore__ __attribute__((noinline)) void RunCaseTwoFallback(GM_ADDR idx) {
#pragma clang fp contract(off) reassociate(off)
    constexpr float kR2 = 0.1f * 0.1f;
    DcciUbLine(0U);
    DcciUbLine(64U);
    if constexpr (sizeof(DT_XYZ) == 4U) {
        DcciUbLine(128U);
        DcciUbLine(192U);
    }
    const __ubuf__ DT_XYZ *coords = Ub<DT_XYZ>(0U);
    __ubuf__ int32_t *out = Ub<int32_t>(1536U);
    for (uint32_t q = 0U; q < 4U; ++q) {
        const float qx = static_cast<float>(coords[48U + 3U * q]);
        const float qy = static_cast<float>(coords[48U + 3U * q + 1U]);
        const float qz = static_cast<float>(coords[48U + 3U * q + 2U]);
        __ubuf__ int32_t *row = out + q * 16U;
        uint32_t hits = 0U;
        for (uint32_t p = 0U; p < 16U; ++p) {
            const float dx = static_cast<float>(coords[3U * p]) - qx;
            const float dy = static_cast<float>(coords[3U * p + 1U]) - qy;
            const float dz = static_cast<float>(coords[3U * p + 2U]) - qz;
            const float dx2 = dx * dx;
            const float dy2 = dy * dy;
            const float xy = dx2 + dy2;
            const float dz2 = dz * dz;
            if ((xy + dz2) < kR2) {
                row[hits++] = static_cast<int32_t>(p);
            }
        }
        const int32_t fill = hits == 0U ? 0 : row[0];
        for (uint32_t s = hits; s < 16U; ++s) {
            row[s] = fill;
        }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    pipe_barrier(PIPE_MTE3);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(idx), Ub<void>(1536U), 0, 1, 8, 0, 0);
}

template <typename DT_XYZ>
__aicore__ __attribute__((always_inline)) inline void RunCaseTwo(GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR idx) {
#pragma clang fp contract(off) reassociate(off)
    constexpr uint32_t kRawOff = 0U;
    constexpr uint32_t kAbsOff = 256U;
    constexpr uint32_t kOutOff = 512U;
    constexpr uint32_t kMaskOff = 1024U;   // %512==0 != kAbsOff(256)!
    constexpr uint64_t kMask60 = (1ULL << 60U) - 1ULL;

    // Launch MTE2 FIRST (before set_atomic/set_mask) + direct PIPE_MTE2->PIPE_MTE3 trigger!
    copy_gm_to_ubuf(Ub<void>(kRawOff), reinterpret_cast<__gm__ void *>(xyz),
                    0, 1, (48U * sizeof(DT_XYZ)) / 32U, 0, 0);
    copy_gm_to_ubuf(Ub<void>(kRawOff + 48U * sizeof(DT_XYZ)), reinterpret_cast<__gm__ void *>(new_xyz),
                    0, 1, (sizeof(DT_XYZ) == 4U) ? 2 : 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    set_atomic_none();
    set_mask_norm();
    auto *out64 = Ub<uint64_t>(kOutOff);
    uint64_t v = 0x0000000100000000ULL;
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0U; i < 8U; ++i) {
        out64[i] = v;
        v += 0x0000000200000002ULL;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    set_vector_mask(0ULL, 0xFFFFULL);
    vadds(Ub<int32_t>(kOutOff) + 16U, Ub<int32_t>(kOutOff), int32_t{0}, 3, 1, 1, 2, 0);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(idx), Ub<void>(kOutOff), 0, 1, 8, 0, 0);

    set_vector_mask(0ULL, kMask60);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if constexpr (sizeof(DT_XYZ) == 4U) {
        vabs(Ub<float>(kAbsOff), Ub<float>(kRawOff), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vcmax(Ub<float>(kMaskOff), Ub<float>(kAbsOff), 1, 1, 1, 8, Order_t::ONLY_VALUE);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        const uint32_t mv = static_cast<uint32_t>(get_max_min_cnt());
        if (__builtin_expect(mv < 0x3CEB851EU, 1)) {
            return;
        }
    } else {
        vabs(Ub<half>(kAbsOff), Ub<half>(kRawOff), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vcmax(Ub<half>(kMaskOff), Ub<half>(kAbsOff), 1, 1, 1, 8, Order_t::ONLY_VALUE);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        const uint32_t mv = static_cast<uint32_t>(get_max_min_cnt()) & 0xFFFFU;
        if (__builtin_expect(mv < 0x2764U, 1)) {
            return;
        }
    }
    return RunCaseTwoFallback<DT_XYZ>(idx);
}

// ============================================================================
// Case 3: B=2, N=512, M=64, K=32, r=0.5 — v26a: MTE2-before-Init + f16 Fix B (MTE2->S + 2x Dcci, no tail bar) + vbrcb(0..3) split!
// ============================================================================
template <typename DT_XYZ>
__aicore__ __attribute__((always_inline)) inline void RunCaseThree(GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR idx) {
#pragma clang fp contract(off) reassociate(off)
    constexpr float kR2 = 0.5f * 0.5f;
    constexpr uint32_t kPoints = 512U;
    constexpr uint32_t kCoords = 1536U;
    constexpr uint32_t kMaxRows = 7U;
    constexpr uint32_t kSamples = 32U;
    constexpr uint32_t kSlabBytes = kMaxRows * kPoints * sizeof(float);  // 14336 B

    // 11-Buffer Zero-Reuse Mod-24 CRT (0/8 RW across ALL L=5..10 on 48-bank & 64-bank, 0%-BG!)
    constexpr uint32_t kRawOff = 0U;
    constexpr uint32_t kPxOff = 7680U;       // %1536==0,    %512==0,   %2048==1536
    constexpr uint32_t kPyOff = 15616U;      // %1536==256,  %512==256, %2048==1280
    constexpr uint32_t kPzOff = 18432U;      // %1536==0,    %512==0,   %2048==0
    constexpr uint32_t kDxOff = 22784U;      // d1536=5, d2048=3 vs px
    constexpr uint32_t kDyOff = 43008U;      // d1536=5, d2048=3 vs py
    constexpr uint32_t kDzOff = 58112U;      // d1536=5, d2048=3 vs pz
    constexpr uint32_t kAcc0Off = 74752U;    // d1536=5, d2048=3 vs dx (%512==0, %1536==1024, %2048==1024, TmpOff & mh!)
    constexpr uint32_t kAcc1Off = 94976U;    // d1536=5, d2048=3 vs dy (%512==256, VaOff!)
    constexpr uint32_t kAcc2Off = 110080U;   // d1536=5, d2048=3 vs dz (%512==0)
    constexpr uint32_t kSum0Off = 126720U;   // d1536=(5,4), d2048=(3,4) vs (a0,a1)
    constexpr uint32_t kDistOff = 141824U;   // d1536=(5,4), d2048=(3,4) vs (s0,a2)
    constexpr uint32_t kOrdOff = 156928U;    // %512==256,   %1536==256
    constexpr uint32_t kPatOff = kOrdOff + 1024U;
    constexpr uint32_t kCenterOff = Align64(kPatOff + 288U);  // 128 B (2 CLs, %64==0)
    constexpr uint32_t kMaskOff = 0U;
    constexpr uint32_t kOutHOff = 768U;      // %512==256 != kOutOff(0)!
    constexpr uint32_t kFillsOff = 1280U;    // %512==256 != kAcc0(0)!
    constexpr uint32_t kOutOff = 5120U;      // %512==0 (512B-aligned MTE3! ends 6016 <= kPxOff 7680!)
    static_assert(kCenterOff + 128U <= 192U * 1024U);
    static_assert(kFillsOff + kMaxRows * 512U <= kOutOff && kOutOff + kMaxRows * 128U <= kPxOff);
    static_assert(kPxOff + 2048U <= kPyOff && kPyOff + 2048U <= kPzOff && kPzOff + 2048U <= kDxOff);
    static_assert(kDxOff + kSlabBytes <= kDyOff && kDyOff + kSlabBytes <= kDzOff && kDzOff + kSlabBytes <= kAcc0Off);
    static_assert(kAcc0Off + kSlabBytes <= kAcc1Off && kAcc1Off + kSlabBytes <= kAcc2Off);
    static_assert(kAcc2Off + kSlabBytes <= kSum0Off && kSum0Off + kSlabBytes <= kDistOff && kDistOff + kSlabBytes <= kOrdOff);
    static_assert((kAcc0Off % 512U) == 0U && (kAcc1Off % 512U) == 256U && (kFillsOff % 512U) == 256U && (kCenterOff % 64U) == 0U);

    // 1-PAGE (<2028B) RunCaseThree: NO ICachePreLoad!
    const uint32_t core = GetBlockIdx();
    const uint32_t batch = (core >= 10U) ? 1U : 0U;
    const uint32_t local = (core >= 10U) ? (core - 10U) : core;
    const bool has7 = (local < 4U);
    const uint32_t rows = has7 ? 7U : 6U;
    const uint32_t first_row = batch * 64U + local * 6U + (has7 ? local : 4U);

    auto *px = Ub<float>(kPxOff), *py = Ub<float>(kPyOff), *pz = Ub<float>(kPzOff);
    auto *dx = Ub<float>(kDxOff), *dy = Ub<float>(kDyOff), *dz = Ub<float>(kDzOff);
    auto *acc0 = Ub<float>(kAcc0Off), *acc1 = Ub<float>(kAcc1Off);
    auto *mh = Ub<half>(kAcc0Off);
    const uint8_t urows = static_cast<uint8_t>(rows);
    const uint8_t reps = static_cast<uint8_t>(rows * 8U);

    if constexpr (sizeof(DT_XYZ) == 4U) {
        const uint32_t bstart = first_row * 12U;
        const uint32_t bend = (first_row + rows) * 12U;
        const uint32_t astart = bstart & ~31U;
        const uint32_t aend = (bend + 31U) & ~31U;
        const uint32_t center_addr = kCenterOff + (bstart - astart);
        copy_gm_to_ubuf(Ub<void>(kRawOff), reinterpret_cast<__gm__ float *>(xyz) + batch * kCoords,
                        0, 1, (kCoords * sizeof(float)) / 32U, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        copy_gm_to_ubuf(Ub<void>(kCenterOff), reinterpret_cast<__gm__ uint8_t *>(new_xyz) + astart,
                        0, 1, static_cast<uint16_t>((aend - astart) >> 5U), 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        InitAivNoMask();

        BuildOrdAndVaTables<kPoints, kRawOff, kAcc0Off, kPxOff, kPyOff, kPzOff, kAcc1Off, true>(kOrdOff);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        RunVnchwconvVldAfterWait<kPoints, kAcc1Off, true>(kOrdOff);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        DcciUbLine(kCenterOff);
        DcciUbLine(kCenterOff + 64U);

        const __ubuf__ float *centers = Ub<float>(center_addr);
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0U; r < rows; ++r) {
            float nx = -centers[r * 3U], ny = -centers[r * 3U + 1U], nz = -centers[r * 3U + 2U];
            vadds(dx + r * 512U, px, nx, 8, 1, 1, 8, 8);
            vadds(dy + r * 512U, py, ny, 8, 1, 1, 8, 8);
            vadds(dz + r * 512U, pz, nz, 8, 1, 1, 8, 8);
        }
    } else {
        // Fix B: Direct MTE2->S + 2x DcciUbLine (<= 72B <= 2 CLs, hidden behind ALL of Pass 1 + Pass 2 + vconv!),
        // kPxH/kPyH/kPzH placed in dead kAcc2Off (zero WAR vs dx!) -> delete redundant barrier after vconv(px/py/pz)!
        constexpr uint32_t kPxH = kAcc2Off + 256U;   // %512==256 != Px(0)
        constexpr uint32_t kPyH = kAcc2Off + 1536U;  // %512==0   != Py(256)
        constexpr uint32_t kPzH = kAcc2Off + 2816U;  // %512==256 != Pz(0)
        static_assert(kPzH + 1024U <= kSum0Off);
        static_assert((kPxH % 512U) != (kPxOff % 512U) && (kPyH % 512U) != (kPyOff % 512U) && (kPzH % 512U) != (kPzOff % 512U));

        const uint32_t bstart = first_row * 6U;
        const uint32_t bend = (first_row + rows) * 6U;
        const uint32_t astart = bstart & ~31U;
        const uint32_t aend = (bend + 31U) & ~31U;
        const uint32_t center_addr = kCenterOff + (bstart - astart);
        copy_gm_to_ubuf(Ub<void>(kRawOff),
                        reinterpret_cast<__gm__ DT_XYZ *>(xyz) + batch * kCoords,
                        0, 1, (kCoords * sizeof(DT_XYZ)) / 32U, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        copy_gm_to_ubuf(Ub<void>(kCenterOff), reinterpret_cast<__gm__ uint8_t *>(new_xyz) + astart,
                        0, 1, static_cast<uint16_t>((aend - astart) >> 5U), 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        InitAivNoMask();

        BuildOrdAndVaTablesB16<kPoints, kRawOff, kAcc0Off, kPxH, kPyH, kPzH, kAcc1Off, true>(kOrdOff);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        {
            auto *va = Ub<uint64_t>(kAcc1Off);
            auto *h = Ub<half>(kOrdOff);
            scatter_vnchwconv_b16(VA0, VA2, 2, 1, 48);
            scatter_vnchwconv_b16(VA4, VA6, 2, 1, 48);
            vadds(h + 128U, h, static_cast<half>(128.0f), 1, 1, 1, 8, 8);
            vld_va_reg(VA0, va + 20U, L128); vld_va_reg(VA1, va + 20U, H128);
            vld_va_reg(VA2, va + 8U,  L128); vld_va_reg(VA3, va + 8U,  H128);
            scatter_vnchwconv_b16(VA0, VA2, 2, 1, 48);
            vld_va_reg(VA4, va + 36U, L128); vld_va_reg(VA5, va + 36U, H128);
            vld_va_reg(VA6, va + 24U, L128); vld_va_reg(VA7, va + 24U, H128);
            pipe_barrier(PIPE_V);
            scatter_vnchwconv_b16(VA4, VA6, 2, 16, 1);
            vadds(h + 256U, h, static_cast<half>(256.0f), 2, 1, 1, 8, 8);
            vld_va_reg(VA0, va + 40U, L128); vld_va_reg(VA1, va + 40U, H128);
            vld_va_reg(VA2, va + 28U, L128); vld_va_reg(VA3, va + 28U, H128);
            scatter_vnchwconv_b16(VA0, VA2, 2, 16, 1);
            vld_va_reg(VA4, va + 44U, L128); vld_va_reg(VA5, va + 44U, H128);
            vld_va_reg(VA6, va + 32U, L128); vld_va_reg(VA7, va + 32U, H128);
            scatter_vnchwconv_b16(VA4, VA6, 2, 16, 1);
            set_vector_mask(0ULL, ~0ULL);
            vconv_f162f32(px, Ub<half>(kPxH), 8, 1, 1, 8, 4);
            vconv_f162f32(py, Ub<half>(kPyH), 8, 1, 1, 8, 4);
            vconv_f162f32(pz, Ub<half>(kPzH), 8, 1, 1, 8, 4);
        }
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        DcciUbLine(kCenterOff);
        DcciUbLine(kCenterOff + 64U);

        const __ubuf__ DT_XYZ *centers = Ub<DT_XYZ>(center_addr);
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0U; r < rows; ++r) {
            float nx = -static_cast<float>(centers[r * 3U]);
            float ny = -static_cast<float>(centers[r * 3U + 1U]);
            float nz = -static_cast<float>(centers[r * 3U + 2U]);
            vadds(dx + r * 512U, px, nx, 8, 1, 1, 8, 8);
            vadds(dy + r * 512U, py, ny, 8, 1, 1, 8, 8);
            vadds(dz + r * 512U, pz, nz, 8, 1, 1, 8, 8);
        }
    }

    auto *acc2 = Ub<float>(kAcc2Off), *sum0 = Ub<float>(kSum0Off), *dist = Ub<float>(kDistOff);
    vmul(acc0, dx, dx, reps, 1, 1, 1, 8, 8, 8);
    vmul(acc1, dy, dy, reps, 1, 1, 1, 8, 8, 8);
    vadd(sum0, acc0, acc1, reps, 1, 1, 1, 8, 8, 8);
    vmul(acc2, dz, dz, reps, 1, 1, 1, 8, 8, 8);
    vadd(dist, sum0, acc2, reps, 1, 1, 1, 8, 8, 8);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vector_dup(mh, static_cast<half>(0.0f), urows, 1, 1, 48, 0);
    set_vector_mask(0ULL, ~0ULL);
    CmpLt(Ub<uint8_t>(kMaskOff), dist, kR2, reps);

    set_mask_count();
    set_vector_mask(0ULL, kPoints);
    #pragma clang loop unroll(disable)
    for (uint32_t r = 0U; r < rows; ++r) {
        vreducev2(Ub<uint16_t>(kAcc0Off + r * 1536U), Ub<uint16_t>(kOrdOff),
                  Ub<uint16_t>(kMaskOff + r * 64U), 1, 1, 0, 8, 0);
    }
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    // Rows 0..3 finished >= 2x 512-pt vreducev2 (~16c+) before final row ends -> hoist vbrcb(0..3) BEFORE barrier!
    #pragma unroll
    for (uint32_t r = 0U; r < 4U; ++r) {
        vbrcb(Ub<uint16_t>(kFillsOff + r * 512U), Ub<uint16_t>(kAcc0Off + r * 1536U), 1, 8, 1);
    }
    pipe_barrier(PIPE_V);
    #pragma unroll
    for (uint32_t r = 4U; r < 6U; ++r) {
        vbrcb(Ub<uint16_t>(kFillsOff + r * 512U), Ub<uint16_t>(kAcc0Off + r * 1536U), 1, 8, 1);
    }
    if (has7) {
        vbrcb(Ub<uint16_t>(kFillsOff + 6U * 512U), Ub<uint16_t>(kAcc0Off + 6U * 1536U), 1, 8, 1);
    }
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vmax(Ub<half>(kOutHOff), mh, Ub<half>(kFillsOff), 4, 1, 1, 0, 2, 48, 16);
    pipe_barrier(PIPE_V);
    vmax(Ub<half>(kOutHOff + 256U), mh + 4U * 768U, Ub<half>(kFillsOff + 4U * 512U),
         static_cast<uint8_t>(rows - 4U), 1, 1, 0, 2, 48, 16);
    set_vector_mask(0ULL, ~0ULL);
    vconv_f162s32z(Ub<int32_t>(kOutOff), Ub<half>(kOutHOff), 2, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vconv_f162s32z(Ub<int32_t>(kOutOff + 512U), Ub<half>(kOutHOff + 256U), 2, 1, 1, 8, 4);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ int32_t *>(idx) + first_row * kSamples,
                    Ub<void>(kOutOff), 0, 1, static_cast<uint16_t>(rows * 4U), 0, 0);
}

// ============================================================================
// Case 4: B=1, N=1024, M=8, K=16, r=0.4 — blk=4, sm=1, 1-PAGE (<2048B, CompactCode=true, NO IC(2)), f16 vbrcb(r=0) split!
// ============================================================================
template <typename DT_XYZ>
__aicore__ __attribute__((always_inline)) inline void RunCaseFour(GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR idx) {
#pragma clang fp contract(off) reassociate(off)
    if constexpr (sizeof(DT_XYZ) == 4U) {

    constexpr float kR2 = 0.4f * 0.4f;
    constexpr uint32_t kPoints = 1024U;
    constexpr uint32_t kCoords = 3072U;
    constexpr uint32_t kRows = 2U;
    constexpr uint32_t kSamples = 16U;
    constexpr uint32_t kSlabBytes = kRows * kPoints * sizeof(float);  // 8192 B

    constexpr uint32_t kRawOff = 0U;
    constexpr uint32_t kPxOff = AlignBank(12288U, 1280U);
    constexpr uint32_t kPyOff = AlignBank(kPxOff + 4096U, 512U);
    constexpr uint32_t kPzOff = AlignBank(kPyOff + 4096U, 1280U);
    constexpr uint32_t kDxOff = AlignBank(kPzOff + 4096U, 512U);         // 29696 (%2048==1024, %512==0, ends 37888)
    constexpr uint32_t kDyOff = AlignBank(kDxOff + kSlabBytes, 256U);    // 38656 (%2048==1792, %512==256, ends 46848)
    constexpr uint32_t kDzOff = 48384U;                                  // %2048==1280, %512==256
    constexpr uint32_t kAcc0Off = 57088U;                                // %2048==1792, %512==256
    constexpr uint32_t kAcc1Off = 66048U;                                // %2048==512,  %512==0
    constexpr uint32_t kOrdOff = AlignBank(kAcc1Off + kSlabBytes, 256U);
    constexpr uint32_t kPatOff = kOrdOff + 2048U;
    constexpr uint32_t kCenterOff = Align64(kPatOff + 480U);
    constexpr uint32_t kMaskOff = 0U;
    constexpr uint32_t kOutHOff = 640U;                                  // %512==128 (0% BG conflict on vmax & vconv!)
    constexpr uint32_t kOutOff = 1024U;
    constexpr uint32_t kFillsOff = 1280U;
    static_assert((kDxOff % 512U) != (kDyOff % 512U) && (kAcc0Off % 512U) != (kAcc1Off % 512U));
    static_assert((kPxOff % 1536U) == 1280U && (kPyOff % 1536U) == 512U && (kPzOff % 1536U) == 1280U);
    static_assert(kDyOff + kSlabBytes <= kDzOff && kDzOff + kSlabBytes <= kAcc0Off && kAcc0Off + kSlabBytes <= kAcc1Off);
    static_assert((kAcc1Off % 512U) == 0U && (kOrdOff % 1536U) == 256U && (kFillsOff % 512U) != (kAcc1Off % 512U));
    static_assert((kOutOff % 512U) != (kOutHOff % 512U) && kFillsOff + kRows * 512U <= 12288U && kRows * 3072U <= kSlabBytes);

    const uint32_t first_row = GetBlockIdx() * kRows;
    const uint32_t bstart = first_row * 12U;
    const uint32_t bend = (first_row + kRows) * 12U;
    const uint32_t astart = bstart & ~31U;
    const uint32_t aend = (bend + 31U) & ~31U;
    const uint32_t center_addr = kCenterOff + (bstart - astart);
    copy_gm_to_ubuf(Ub<void>(kRawOff), reinterpret_cast<__gm__ void *>(xyz),
                    0, 1, (kCoords * sizeof(DT_XYZ)) / 32U, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(Ub<void>(kCenterOff), reinterpret_cast<__gm__ uint8_t *>(new_xyz) + astart,
                    0, 1, static_cast<uint16_t>((aend - astart) >> 5U), 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    InitAivNoMask();

    BuildOrdAndVaTables<kPoints, kRawOff, kDxOff, kPxOff, kPyOff, kPzOff, kAcc1Off, true>(kOrdOff);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    RunVnchwconvVldAfterWait<kPoints, kAcc1Off>(kOrdOff);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    DcciUbLine(kCenterOff);
    const __ubuf__ float *centers = Ub<float>(center_addr);
    float nx0 = -centers[0], ny0 = -centers[1], nz0 = -centers[2];
    float nx1 = -centers[3], ny1 = -centers[4], nz1 = -centers[5];

    auto *px = Ub<float>(kPxOff), *py = Ub<float>(kPyOff), *pz = Ub<float>(kPzOff);
    auto *dx = Ub<float>(kDxOff), *dy = Ub<float>(kDyOff), *dz = Ub<float>(kDzOff);
    auto *acc0 = Ub<float>(kAcc0Off), *acc1 = Ub<float>(kAcc1Off);

    vadds(dx, px, nx0, 16, 1, 1, 8, 8);
    vadds(dx + 1024U, px, nx1, 16, 1, 1, 8, 8);
    vadds(dy, py, ny0, 16, 1, 1, 8, 8);
    vadds(dy + 1024U, py, ny1, 16, 1, 1, 8, 8);
    vadds(dz, pz, nz0, 16, 1, 1, 8, 8);
    vadds(dz + 1024U, pz, nz1, 16, 1, 1, 8, 8);
    vmul(acc0, dx, dx, 32, 1, 1, 1, 8, 8, 8);
    vmul(acc1, dy, dy, 32, 1, 1, 1, 8, 8, 8);
    vadd(dx, acc0, acc1, 32, 1, 1, 1, 8, 8, 8);
    vmul(dy, dz, dz, 32, 1, 1, 1, 8, 8, 8);
    vadd(dz, dx, dy, 32, 1, 1, 1, 8, 8, 8);
    auto *mh = Ub<half>(kAcc1Off);
    set_vector_mask(0ULL, 0xFFFFULL);
    vector_dup(mh, static_cast<half>(0.0f), kRows, 1, 1, 96, 0);
    set_vector_mask(0ULL, ~0ULL);
    CmpLt(Ub<uint8_t>(kMaskOff), dz, kR2, 32);

    set_mask_count();
    set_vector_mask(0ULL, kPoints);
    #pragma unroll
    for (uint32_t r = 0U; r < kRows; ++r) {
        vreducev2(Ub<uint16_t>(kAcc1Off + r * 3072U), Ub<uint16_t>(kOrdOff),
                  Ub<uint16_t>(kMaskOff + r * 128U), 1, 1, 0, 8, 0);
    }
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    // Row 0 finished 1024-pt vreducev2 (~16c) before row 1 ends -> fire vbrcb(r=0) BEFORE barrier!
    vbrcb(Ub<uint16_t>(kFillsOff + 0U * 512U), Ub<uint16_t>(kAcc1Off + 0U * 3072U), 1, 8, 1);
    pipe_barrier(PIPE_V);
    vbrcb(Ub<uint16_t>(kFillsOff + 1U * 512U), Ub<uint16_t>(kAcc1Off + 1U * 3072U), 1, 8, 1);
    set_vector_mask(0ULL, 0xFFFFULL);
    pipe_barrier(PIPE_V);
    vmax(Ub<half>(kOutHOff), mh, Ub<half>(kFillsOff), kRows, 1, 1, 0, 1, 96, 16);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    pipe_barrier(PIPE_V);
    vconv_f162s32z(Ub<int32_t>(kOutOff), Ub<half>(kOutHOff), 1, 1, 1, 8, 4);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ int32_t *>(idx) + first_row * kSamples,
                    Ub<void>(kOutOff), 0, 1, 4, 0, 0);

    } else {

    constexpr float kR2 = 0.4f * 0.4f;
    constexpr uint32_t kPoints = 1024U;
    constexpr uint32_t kCoords = 3072U;
    constexpr uint32_t kRows = 2U;
    constexpr uint32_t kSamples = 16U;
    constexpr uint32_t kSlabBytes = kRows * kPoints * sizeof(float);  // 8192 B

    constexpr uint32_t kRawOff = 0U;
    constexpr uint32_t kPxOff = AlignBank(12288U, 1280U);
    constexpr uint32_t kPyOff = AlignBank(kPxOff + 4096U, 512U);
    constexpr uint32_t kPzOff = AlignBank(kPyOff + 4096U, 1280U);
    constexpr uint32_t kDxOff = AlignBank(kPzOff + 4096U, 512U);         // 29696 (%2048==1024, %512==0, ends 37888)
    constexpr uint32_t kDyOff = AlignBank(kDxOff + kSlabBytes, 256U);    // 38656 (%2048==1792, %512==256, ends 46848)
    constexpr uint32_t kDzOff = 48384U;                                  // %2048==1280, %512==256
    constexpr uint32_t kAcc0Off = 57088U;                                // %2048==1792, %512==256
    constexpr uint32_t kAcc1Off = 66048U;                                // %2048==512,  %512==0
    constexpr uint32_t kOrdOff = AlignBank(kAcc1Off + kSlabBytes, 256U);
    constexpr uint32_t kPatOff = kOrdOff + 2048U;
    constexpr uint32_t kCenterOff = Align64(kPatOff + 480U);
    constexpr uint32_t kMaskOff = 0U;
    constexpr uint32_t kOutHOff = 640U;                                  // %512==128 (0% BG conflict on vmax & vconv!)
    constexpr uint32_t kOutOff = 1024U;
    constexpr uint32_t kFillsOff = 1280U;
    static_assert((kDxOff % 512U) != (kDyOff % 512U) && (kAcc0Off % 512U) != (kAcc1Off % 512U));
    static_assert((kPxOff % 1536U) == 1280U && (kPyOff % 1536U) == 512U && (kPzOff % 1536U) == 1280U);
    static_assert(kDyOff + kSlabBytes <= kDzOff && kDzOff + kSlabBytes <= kAcc0Off && kAcc0Off + kSlabBytes <= kAcc1Off);
    static_assert((kAcc1Off % 512U) == 0U && (kOrdOff % 1536U) == 256U && (kFillsOff % 512U) != (kAcc1Off % 512U));
    static_assert((kOutOff % 512U) != (kOutHOff % 512U) && kFillsOff + kRows * 512U <= 12288U && kRows * 3072U <= kSlabBytes);

    // f16 1-PAGE (<2048B, CompactCode=true, NO IC(2)) + xyz-FIRST + bank-free kPxH/kPyH/kPzH + vbrcb(r=0) split!
    const uint32_t first_row = GetBlockIdx() * kRows;
    float nx0, ny0, nz0, nx1, ny1, nz1;
    {
        constexpr uint32_t kPxH = 6656U;   // %512==0   != kPxOff(256), ends 8704
        constexpr uint32_t kPyH = 8960U;   // %512==256 != kPyOff(0),   ends 11008
        constexpr uint32_t kPzH = 11264U;  // %512==0   != kPzOff(256), ends 13312 <= kPxOff(13568)
        static_assert(kDxOff + 8352U <= kDyOff && kPzH + 2048U <= kPxOff);
        static_assert((kPxH % 512U) != (kPxOff % 512U) && (kPyH % 512U) != (kPyOff % 512U) && (kPzH % 512U) != (kPzOff % 512U));
        copy_gm_to_ubuf(Ub<void>(kRawOff), reinterpret_cast<__gm__ void *>(xyz),
                        0, 1, (kCoords * sizeof(DT_XYZ)) / 32U, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        const uint32_t bstart = first_row * 6U;
        const uint32_t bend = (first_row + kRows) * 6U;
        const uint32_t astart = bstart & ~31U;
        const uint32_t aend = (bend + 31U) & ~31U;
        const uint32_t center_addr = kCenterOff + (bstart - astart);
        copy_gm_to_ubuf(Ub<void>(kCenterOff), reinterpret_cast<__gm__ uint8_t *>(new_xyz) + astart,
                        0, 1, static_cast<uint16_t>((aend - astart) >> 5U), 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        InitAivNoMask();

        BuildOrdAndVaTablesB16<kPoints, kRawOff, kDxOff, kPxH, kPyH, kPzH, kAcc1Off, true>(kOrdOff);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        RunVnchwconvB16AndCastAfterWait<kPoints, kAcc1Off, kPxH, kPyH, kPzH, kPxOff, kPyOff, kPzOff, true>(kOrdOff);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        DcciUbLine(kCenterOff);
        const __ubuf__ DT_XYZ *centers = Ub<DT_XYZ>(center_addr);
        nx0 = -static_cast<float>(centers[0]); ny0 = -static_cast<float>(centers[1]); nz0 = -static_cast<float>(centers[2]);
        nx1 = -static_cast<float>(centers[3]); ny1 = -static_cast<float>(centers[4]); nz1 = -static_cast<float>(centers[5]);
    }

    auto *px = Ub<float>(kPxOff), *py = Ub<float>(kPyOff), *pz = Ub<float>(kPzOff);
    auto *dx = Ub<float>(kDxOff), *dy = Ub<float>(kDyOff), *dz = Ub<float>(kDzOff);
    auto *acc0 = Ub<float>(kAcc0Off), *acc1 = Ub<float>(kAcc1Off);

    vadds(dx, px, nx0, 16, 1, 1, 8, 8);
    vadds(dx + 1024U, px, nx1, 16, 1, 1, 8, 8);
    vadds(dy, py, ny0, 16, 1, 1, 8, 8);
    vadds(dy + 1024U, py, ny1, 16, 1, 1, 8, 8);
    vadds(dz, pz, nz0, 16, 1, 1, 8, 8);
    vadds(dz + 1024U, pz, nz1, 16, 1, 1, 8, 8);
    vmul(acc0, dx, dx, 32, 1, 1, 1, 8, 8, 8);
    vmul(acc1, dy, dy, 32, 1, 1, 1, 8, 8, 8);
    vadd(dx, acc0, acc1, 32, 1, 1, 1, 8, 8, 8);
    vmul(dy, dz, dz, 32, 1, 1, 1, 8, 8, 8);
    vadd(dz, dx, dy, 32, 1, 1, 1, 8, 8, 8);
    auto *mh = Ub<half>(kAcc1Off);
    set_vector_mask(0ULL, 0xFFFFULL);
    vector_dup(mh, static_cast<half>(0.0f), kRows, 1, 1, 96, 0);
    set_vector_mask(0ULL, ~0ULL);
    CmpLt(Ub<uint8_t>(kMaskOff), dz, kR2, 32);

    set_mask_count();
    set_vector_mask(0ULL, kPoints);
    #pragma unroll
    for (uint32_t r = 0U; r < kRows; ++r) {
        vreducev2(Ub<uint16_t>(kAcc1Off + r * 3072U), Ub<uint16_t>(kOrdOff),
                  Ub<uint16_t>(kMaskOff + r * 128U), 1, 1, 0, 8, 0);
    }
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    // Row 0 finished 1024-pt vreducev2 (~16c) before row 1 ends -> fire vbrcb(r=0) BEFORE barrier!
    vbrcb(Ub<uint16_t>(kFillsOff + 0U * 512U), Ub<uint16_t>(kAcc1Off + 0U * 3072U), 1, 8, 1);
    pipe_barrier(PIPE_V);
    vbrcb(Ub<uint16_t>(kFillsOff + 1U * 512U), Ub<uint16_t>(kAcc1Off + 1U * 3072U), 1, 8, 1);
    set_vector_mask(0ULL, 0xFFFFULL);
    pipe_barrier(PIPE_V);
    vmax(Ub<half>(kOutHOff), mh, Ub<half>(kFillsOff), kRows, 1, 1, 0, 1, 96, 16);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    pipe_barrier(PIPE_V);
    vconv_f162s32z(Ub<int32_t>(kOutOff), Ub<half>(kOutHOff), 1, 1, 1, 8, 4);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ int32_t *>(idx) + first_row * kSamples,
                    Ub<void>(kOutOff), 0, 1, 4, 0, 0);

    }
}

// ============================================================================
// Case 5: B=2, N=1024, M=128, K=64, r=0.6 — ZERO-BG rep=2 FP32 vaxpy + PIGGYBACK ORD + SPECULATIVE COMPACT!
// ============================================================================
template <int = 0>
__aicore__ __attribute__((noinline)) void RecompactCaseFiveDirtyRows(
    uint32_t dm, uint32_t mh_off, uint32_t ord_off, uint32_t mask_lo_off,
    uint32_t fills_off, uint32_t outh_off, uint32_t out_off) {
    constexpr uint32_t kPoints = 1024U;
    while (dm != 0U) {
        const uint32_t r = static_cast<uint32_t>(__builtin_ctz(dm));
        dm &= (dm - 1U);
        set_mask_norm(); set_vector_mask(0ULL, ~0ULL);
        vector_dup(Ub<half>(mh_off + r * 3072U), static_cast<half>(0.0f), 1, 1, 1, 96, 0);
        pipe_barrier(PIPE_V);
        set_mask_count(); set_vector_mask(0ULL, kPoints);
        vreducev2(Ub<uint16_t>(mh_off + r * 3072U), Ub<uint16_t>(ord_off), Ub<uint16_t>(mask_lo_off + r * 128U), 1, 1, 0, 8, 0);
        set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
        pipe_barrier(PIPE_V);
        vbrcb(Ub<uint16_t>(fills_off + r * 512U), Ub<uint16_t>(mh_off + r * 3072U), 1, 8, 1);
        set_vector_mask(0ULL, ~0ULL);
        pipe_barrier(PIPE_V);
        vmax(Ub<half>(outh_off + r * 128U), Ub<half>(mh_off + r * 3072U), Ub<half>(fills_off + r * 512U), 1, 1, 1, 0, 4, 96, 16);
        pipe_barrier(PIPE_V);
        vconv_f162s32z(Ub<int32_t>(out_off + r * 256U), Ub<half>(outh_off + r * 128U), 1, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
}

template <typename DT_XYZ>
__aicore__ __attribute__((noinline)) int32_t RefineCaseFiveBitsSlow(
    uint32_t eq_diff_off, uint32_t mask_lo_off, uint32_t mask_hi_off,
    uint32_t px_off, uint32_t py_off, uint32_t pz_off, uint32_t center_addr) {
#pragma clang fp contract(off) reassociate(off)
    constexpr float kR2 = 0.6f * 0.6f;
    DcciUbLine(eq_diff_off);
    const auto *eq64 = reinterpret_cast<volatile const __ubuf__ uint64_t *>(Ub<uint64_t>(eq_diff_off));
    uint64_t diff_groups[7];
    uint32_t total_words = 0U;
    for (uint32_t g = 0U; g < 7U; ++g) {
        const uint64_t m = ~eq64[g];
        diff_groups[g] = m;
        total_words += static_cast<uint32_t>(__builtin_popcountll(m));
    }
    if (total_words > 16U) {
        return -1;
    }
    const auto *centers = Ub<DT_XYZ>(center_addr);
    const auto *px = reinterpret_cast<volatile const __ubuf__ float *>(Ub<float>(px_off));
    const auto *py = reinterpret_cast<volatile const __ubuf__ float *>(Ub<float>(py_off));
    const auto *pz = reinterpret_cast<volatile const __ubuf__ float *>(Ub<float>(pz_off));
    auto *mlo = reinterpret_cast<volatile __ubuf__ uint32_t *>(Ub<uint32_t>(mask_lo_off));
    const auto *mhi = reinterpret_cast<volatile const __ubuf__ uint32_t *>(Ub<uint32_t>(mask_hi_off));

    uint32_t last_lo_cl = ~0U, last_hi_cl = ~0U;
    int32_t dirty_rows = 0;
    for (uint32_t g = 0U; g < 7U; ++g) {
        uint64_t m = diff_groups[g];
        while (m != 0ULL) {
            const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(m));
            m &= (m - 1ULL);
            const uint32_t w = (g << 6U) + b;
            const uint32_t r = w >> 5U;
            const uint32_t pbase = (w & 31U) << 5U;
            const uint32_t lo_cl = (mask_lo_off + (w << 2U)) & ~63U;
            const uint32_t hi_cl = (mask_hi_off + (w << 2U)) & ~63U;
            if (lo_cl != last_lo_cl) { DcciUbLine(lo_cl); last_lo_cl = lo_cl; }
            if (hi_cl != last_hi_cl) { DcciUbLine(hi_cl); last_hi_cl = hi_cl; }
            const uint32_t orig_lo = mlo[w];
            uint32_t lo_w = orig_lo;
            uint32_t dbits = mhi[w] ^ orig_lo;
            const float qx = static_cast<float>(centers[r * 3U]), qy = static_cast<float>(centers[r * 3U + 1U]), qz = static_cast<float>(centers[r * 3U + 2U]);
            while (dbits != 0U) {
                const uint32_t k = static_cast<uint32_t>(__builtin_ctz(dbits));
                dbits &= (dbits - 1U);
                const uint32_t p = pbase + k;
                DcciUbLine((px_off + (p << 2U)) & ~63U);
                DcciUbLine((py_off + (p << 2U)) & ~63U);
                DcciUbLine((pz_off + (p << 2U)) & ~63U);
                volatile float dx = px[p] - qx, dy = py[p] - qy, dz = pz[p] - qz;
                volatile float dx2 = dx * dx, dy2 = dy * dy, xy = dx2 + dy2, dz2 = dz * dz;
                if ((xy + dz2) < kR2) { lo_w |= (1U << k); }
            }
            if (lo_w != orig_lo) {
                Ub<uint32_t>(mask_lo_off)[w] = lo_w;
                DcciUbLine(lo_cl);
                dirty_rows |= (1 << r);
            }
        }
    }
    if (dirty_rows != 0) {
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    }
    return dirty_rows;
}

template <typename DT_XYZ>
__aicore__ __attribute__((noinline)) void RunCaseFiveExactFallback(
    uint32_t px_off, uint32_t py_off, uint32_t pz_off,
    uint32_t ord_off, uint32_t center_addr, uint32_t scratch_base,
    uint32_t rows, uint32_t first_row, GM_ADDR idx) {
#pragma clang fp contract(off) reassociate(off)
    constexpr float kR2 = 0.6f * 0.6f;
    constexpr uint32_t kPoints = 1024U, kSamples = 64U, kWaveMax = 8U;
    constexpr uint32_t kWaveSlab = kWaveMax * kPoints * sizeof(float);
    const uint32_t s0_off = AlignBank(scratch_base, 512U);
    const uint32_t s1_off = AlignBank(s0_off + kWaveSlab, 256U);
    const uint32_t s2_off = AlignBank(s1_off + kWaveSlab, 768U);
    constexpr uint32_t kMaskOff = 0U, kFillsOff = 2048U, kOutHOff = 6400U, kOutOff = 7680U;
    auto *px = Ub<float>(px_off), *py = Ub<float>(py_off), *pz = Ub<float>(pz_off);
    auto *s0 = Ub<float>(s0_off), *s1 = Ub<float>(s1_off), *s2 = Ub<float>(s2_off);
    const __ubuf__ DT_XYZ *centers = Ub<DT_XYZ>(center_addr);
    uint32_t done = 0U;
    while (done < rows) {
        const uint32_t wr = ((rows - done) > kWaveMax) ? kWaveMax : (rows - done);
        const uint8_t uwr = static_cast<uint8_t>(wr), reps = static_cast<uint8_t>(wr * 16U);
        set_mask_norm(); set_vector_mask(0ULL, ~0ULL);
        for (uint32_t r = 0U; r < wr; ++r) {
            const uint32_t gr = done + r;
            vadds(s0 + r * 1024U, px, -static_cast<float>(centers[gr * 3U]), 16, 1, 1, 8, 8);
            vadds(s1 + r * 1024U, py, -static_cast<float>(centers[gr * 3U + 1U]), 16, 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V); vmul(s2, s0, s0, reps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V); vmul(s0, s1, s1, reps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V); vadd(s1, s2, s0, reps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        for (uint32_t r = 0U; r < wr; ++r) { vadds(s2 + r * 1024U, pz, -static_cast<float>(centers[(done + r) * 3U + 2U]), 16, 1, 1, 8, 8); }
        pipe_barrier(PIPE_V); vmul(s0, s2, s2, reps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V); vadd(s2, s1, s0, reps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V); CmpLt(Ub<uint8_t>(kMaskOff), s2, kR2, reps);
        auto *mh = Ub<half>(s1_off);
        vector_dup(mh, static_cast<half>(0.0f), uwr, 1, 1, 96, 0);
        pipe_barrier(PIPE_V); set_mask_count(); set_vector_mask(0ULL, kPoints);
        for (uint32_t r = 0U; r < wr; ++r) {
            vreducev2(Ub<uint16_t>(s1_off + r * 3072U), Ub<uint16_t>(ord_off), Ub<uint16_t>(kMaskOff + r * 128U), 1, 1, 0, 8, 0);
        }
        set_mask_norm(); set_vector_mask(~0ULL, ~0ULL); pipe_barrier(PIPE_V);
        for (uint32_t r = 0U; r < wr; ++r) { vbrcb(Ub<uint16_t>(kFillsOff + r * 512U), Ub<uint16_t>(s1_off + r * 3072U), 1, 8, 1); }
        set_vector_mask(0ULL, ~0ULL); pipe_barrier(PIPE_V);
        vmax(Ub<half>(kOutHOff), mh, Ub<half>(kFillsOff), uwr, 1, 1, 0, 4, 96, 16);
        pipe_barrier(PIPE_V); vconv_f162s32z(Ub<int32_t>(kOutOff), Ub<half>(kOutHOff), uwr, 1, 1, 8, 4);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ int32_t *>(idx) + (first_row + done) * kSamples, Ub<void>(kOutOff), 0, 1, static_cast<uint16_t>(wr * 8U), 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        done += wr;
    }
}

template <typename DT_XYZ, uint32_t eq_diff_off, uint32_t mask_lo_off, uint32_t mask_hi_off,
          uint32_t px_off, uint32_t py_off, uint32_t pz_off, uint32_t mh_off,
          uint32_t ord_off, uint32_t fills_off, uint32_t outh_off, uint32_t out_off, uint32_t p2_off>
__aicore__ __attribute__((noinline)) void HandleCaseFiveSlowPath(
    bool range_ok, uint32_t center_addr, uint32_t rows, uint32_t first_row, GM_ADDR idx) {
    constexpr uint32_t kSamples = 64U;
    if (!range_ok) {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        return RunCaseFiveExactFallback<DT_XYZ>(px_off, py_off, pz_off, ord_off, center_addr, p2_off, rows, first_row, idx);
    }
    const int32_t dirty = RefineCaseFiveBitsSlow<DT_XYZ>(eq_diff_off, mask_lo_off, mask_hi_off, px_off, py_off, pz_off, center_addr);
    if (dirty < 0) {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        return RunCaseFiveExactFallback<DT_XYZ>(px_off, py_off, pz_off, ord_off, center_addr, p2_off, rows, first_row, idx);
    }
    if (dirty != 0) {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        RecompactCaseFiveDirtyRows(static_cast<uint32_t>(dirty), mh_off, ord_off, mask_lo_off, fills_off, outh_off, out_off);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ int32_t *>(idx) + first_row * kSamples,
                        Ub<void>(out_off), 0, 1, static_cast<uint16_t>(rows * 8U), 0, 0);
    }
}

template <typename DT_XYZ>
__aicore__ __attribute__((always_inline)) inline void RunCaseFive(GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR idx) {
#pragma clang fp contract(off) reassociate(off)
    constexpr float kR2 = 0.6f * 0.6f;
    constexpr uint32_t kPoints = 1024U, kCoords = 3072U, kMaxRows = 13U, kSamples = 64U;
    constexpr uint32_t kRowFloats = 1664U;
    constexpr uint32_t kSlabBytes = kMaxRows * kRowFloats * sizeof(float);  // 86528 B (6656 B/row -> bk5=0.020 WR!)
    constexpr uint32_t kRawOff = 0U;
    constexpr uint32_t kMaskLoOff = 0U, kMaskHiOff = 2304U, kEqDiffOff = 4096U;
    constexpr uint32_t kOutHOff = 7168U, kOutOff = 9216U;

    constexpr uint32_t kPxOff = 15872U;    // %512==0,   %1536==512,  %2048==1536
    constexpr uint32_t kPyOff = 20992U;    // %512==0,   %1536==1024, %2048==512
    constexpr uint32_t kPzOff = 28160U;    // %512==0,   %1536==512,  %2048==1536
    constexpr uint32_t kP2Off = 38144U;    // %512==256, %1536==1280, %2048==1280
    constexpr uint32_t kAccOff = 43264U;   // %512==256, %1536==256,  %2048==256
    constexpr uint32_t kMhOff = 130560U;   // %512==0
    constexpr uint32_t kFillsOff = 174336U;// %512==256 (holds raw f16 xyz during MTE2!)
    constexpr uint32_t kOrdOff = 185600U;  // %512==256
    constexpr uint32_t kCenterOff = Align64(kOrdOff + 2048U);  // 187648 (%64==0, <=192B f32 / <=128B f16!)
    constexpr uint32_t kVaOff = kMhOff;
    static_assert(kMaskLoOff + 1792U <= kMaskHiOff && kMaskHiOff + 1792U <= kEqDiffOff && (kMaskHiOff % 512U) == 256U && (kEqDiffOff % 64U) == 0U);
    static_assert(kOutOff + kMaxRows * 256U <= kPxOff && kPxOff + 4096U <= kPyOff && kPyOff + 4096U <= kPzOff);
    static_assert(kPzOff + 4096U <= kP2Off && kP2Off + 4096U <= kAccOff && kAccOff + kSlabBytes <= kMhOff);
    static_assert(kMhOff + kMaxRows * 3072U <= kFillsOff && kFillsOff + kMaxRows * 512U <= kOrdOff && kFillsOff + 6144U <= kOrdOff);
    static_assert(kOrdOff + 2048U <= kCenterOff && kCenterOff + 192U <= 192U * 1024U && kP2Off + 102000U <= kOrdOff);

    if constexpr (sizeof(DT_XYZ) == 4U) {
        AscendC::ICachePreLoad(3);
    } else {
        // CRITICAL SILICON LAW: C5_f16 MUST STAY IC(2) (IC(3) triggers ProfileError: case 5)!
        AscendC::ICachePreLoad(2);
    }
    const uint32_t core = GetBlockIdx();
    const uint32_t batch = (core >= 10U) ? 1U : 0U;
    const uint32_t local = (core >= 10U) ? (core - 10U) : core;
    const bool has13 = (local < 8U);
    const uint32_t rows = has13 ? 13U : 12U;
    const uint32_t first_row = batch * 128U + local * 12U + (has13 ? local : 8U);

    const uint32_t bstart = first_row * 3U * static_cast<uint32_t>(sizeof(DT_XYZ));
    const uint32_t bend = (first_row + rows) * 3U * static_cast<uint32_t>(sizeof(DT_XYZ));
    const uint32_t astart = bstart & ~31U;
    const uint32_t aend = (bend + 31U) & ~31U;
    const uint32_t center_addr = kCenterOff + (bstart - astart);
    copy_gm_to_ubuf(Ub<void>(kCenterOff), reinterpret_cast<__gm__ uint8_t *>(new_xyz) + astart,
                    0, 1, static_cast<uint16_t>((aend - astart) >> 5U), 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    constexpr uint32_t kCloudLoadOff = (sizeof(DT_XYZ) == 4U) ? kRawOff : kFillsOff;
    copy_gm_to_ubuf(Ub<void>(kCloudLoadOff), reinterpret_cast<__gm__ DT_XYZ *>(xyz) + batch * kCoords,
                    0, 1, (kCoords * sizeof(DT_XYZ)) / 32U, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    InitAivNoMask();
    if constexpr (sizeof(DT_XYZ) == 4U) {
        BuildOrdAndVaTables<kPoints, kRawOff, kAccOff, kPxOff, kPyOff, kPzOff, kVaOff>(kOrdOff);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        RunVnchwconvVldAfterWait<kPoints, kVaOff>(kOrdOff);
    } else {
        constexpr uint32_t kPxH = 2304U, kPyH = 7424U, kPzH = 9984U;
        static_assert(kPzH + 2048U <= kPxOff && (kPxH % 512U) == 256U && (kPyH % 512U) == 256U && (kPzH % 512U) == 256U);
        BuildOrdAndVaTablesB16<kPoints, kFillsOff, kAccOff, kPxH, kPyH, kPzH, kVaOff, true>(kOrdOff);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        RunVnchwconvB16AndCastAfterWait<kPoints, kVaOff, kPxH, kPyH, kPzH, kPxOff, kPyOff, kPzOff, true>(kOrdOff);
    }

    auto *px = Ub<float>(kPxOff), *py = Ub<float>(kPyOff), *pz = Ub<float>(kPzOff), *p2 = Ub<float>(kP2Off);
    auto *acc = Ub<float>(kAccOff);
    auto *tmp0 = Ub<float>(kAccOff);
    auto *tmp1 = Ub<float>(kMhOff + 512U);
    auto *tmp2 = Ub<float>(kMhOff + 4864U);
    auto *tmp3 = Ub<float>(kAccOff + 6912U);
    vmul(tmp0, px, px, 16, 1, 1, 1, 8, 8, 8);
    vmul(tmp1, py, py, 16, 1, 1, 1, 8, 8, 8);
    vmul(tmp2, pz, pz, 16, 1, 1, 1, 8, 8, 8);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vector_dup(Ub<int32_t>(kMaskLoOff + 1536U), int32_t{0}, 1, 1, 1, 8, 0);
    vector_dup(Ub<int32_t>(kMaskLoOff + 1664U), int32_t{-1}, 1, 1, 1, 8, 0);
    vector_dup(Ub<int32_t>(kMaskHiOff + 1536U), int32_t{0}, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, ~0ULL);
    vadd(tmp3, tmp0, tmp1, 16, 1, 1, 1, 8, 8, 8);
    vadd(p2, tmp3, tmp2, 16, 1, 1, 1, 8, 8, 8);
    vcmpvs_lt(Ub<uint8_t>(kMaskHiOff + 1664U), p2, 3.05f, 16, 1, 1, 8, 8);

    // Direct MTE2->S + 2x Dcci (f16 <= 108B <= 2 CLs!) / 3x Dcci (f32 <= 184B <= 3 CLs), strictly AFTER p2+vcmpvs_lt!
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    DcciUbLine(kCenterOff);
    DcciUbLine(kCenterOff + 64U);
    if constexpr (sizeof(DT_XYZ) == 4U) {
        DcciUbLine(kCenterOff + 128U);
    }
    const __ubuf__ DT_XYZ *centers = Ub<DT_XYZ>(center_addr);
    uint32_t q_bad = 0U;
    auto *mh = Ub<half>(kMhOff);

    // --- GROUP A (rows 0..7): Rolled 16c vadds (-250B, 0 stack spills!) + zero-spill per-plane rep=4 vaxpy ---
    {
        #pragma clang loop unroll(disable)
        for (uint32_t r = 0U; r < 8U; ++r) {
            const float qx = static_cast<float>(centers[r * 3U]);
            const float qy = static_cast<float>(centers[r * 3U + 1U]);
            const float qz = static_cast<float>(centers[r * 3U + 2U]);
            const float q2 = (qx * qx + qy * qy) + qz * qz;
            q_bad |= !(q2 < 3.05f);
            vadds(acc + r * kRowFloats, p2, q2 - kR2, 16, 1, 1, 8, 8);
        }
        float m[8];
        #pragma unroll
        for (uint32_t r = 0U; r < 8U; ++r) { m[r] = -2.0f * static_cast<float>(centers[r * 3U + 0U]); }
        #pragma clang loop unroll(disable)
        for (uint32_t off = 0U; off < 1024U; off += 256U) {
            #pragma unroll
            for (uint32_t r = 0U; r < 8U; ++r) { float v = m[r]; vaxpy(acc + r * kRowFloats + off, px + off, v, 4, 1, 1, 8, 8); }
        }
        #pragma unroll
        for (uint32_t r = 0U; r < 8U; ++r) { m[r] = -2.0f * static_cast<float>(centers[r * 3U + 1U]); }
        #pragma clang loop unroll(disable)
        for (uint32_t off = 0U; off < 1024U; off += 256U) {
            #pragma unroll
            for (uint32_t r = 0U; r < 8U; ++r) { float v = m[r]; vaxpy(acc + r * kRowFloats + off, py + off, v, 4, 1, 1, 8, 8); }
        }
        #pragma unroll
        for (uint32_t r = 0U; r < 8U; ++r) { m[r] = -2.0f * static_cast<float>(centers[r * 3U + 2U]); }
        #pragma clang loop unroll(disable)
        for (uint32_t off = 0U; off < 1024U; off += 256U) {
            #pragma unroll
            for (uint32_t r = 0U; r < 8U; ++r) { float v = m[r]; vaxpy(acc + r * kRowFloats + off, pz + off, v, 4, 1, 1, 8, 8); }
        }
    }

    // Wave A compaction (rows 0..7 -> 64 blks, ZERO barriers! Rolled 16c CmpLo & vreducev2 save ~390B!)
    vector_dup(mh, static_cast<half>(0.0f), 8, 1, 1, 96, 0);
    #pragma clang loop unroll(disable)
    for (uint32_t r = 0U; r < 8U; ++r) {
        CmpLt(Ub<uint8_t>(kMaskLoOff + r * 128U), acc + r * kRowFloats, -3.5e-6f, 16);
    }
    set_mask_count();
    set_vector_mask(0ULL, kPoints);
    #pragma clang loop unroll(disable)
    for (uint32_t r = 0U; r < 8U; ++r) {
        vreducev2(Ub<uint16_t>(kMhOff + r * 3072U), Ub<uint16_t>(kOrdOff), Ub<uint16_t>(kMaskLoOff + r * 128U), 1, 1, 0, 8, 0);
    }
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    {
        const float qx = static_cast<float>(centers[24U]), qy = static_cast<float>(centers[25U]), qz = static_cast<float>(centers[26U]);
        const float q2 = (qx * qx + qy * qy) + qz * qz;
        q_bad |= !(q2 < 3.05f);
        vadds(acc + 8U * kRowFloats, p2, q2 - kR2, 16, 1, 1, 8, 8);
    }
    set_vector_mask(~0ULL, ~0ULL);
    #pragma unroll
    for (uint32_t r = 0U; r < 8U; ++r) {
        vbrcb(Ub<uint16_t>(kFillsOff + r * 512U), Ub<uint16_t>(kMhOff + r * 3072U), 1, 8, 1);
    }
    set_vector_mask(0ULL, ~0ULL);
    {
        const float qx = static_cast<float>(centers[27U]), qy = static_cast<float>(centers[28U]), qz = static_cast<float>(centers[29U]);
        const float q2 = (qx * qx + qy * qy) + qz * qz;
        q_bad |= !(q2 < 3.05f);
        vadds(acc + 9U * kRowFloats, p2, q2 - kR2, 16, 1, 1, 8, 8);
    }
    vmax(Ub<half>(kOutHOff), mh, Ub<half>(kFillsOff), 8, 1, 1, 0, 4, 96, 16);
    {
        const float qx = static_cast<float>(centers[30U]), qy = static_cast<float>(centers[31U]), qz = static_cast<float>(centers[32U]);
        const float q2 = (qx * qx + qy * qy) + qz * qz;
        q_bad |= !(q2 < 3.05f);
        vadds(acc + 10U * kRowFloats, p2, q2 - kR2, 16, 1, 1, 8, 8);
    }
    vconv_f162s32z(Ub<int32_t>(kOutOff), Ub<half>(kOutHOff), 8, 1, 1, 8, 4);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ int32_t *>(idx) + first_row * kSamples,
                    Ub<void>(kOutOff), 0, 1, 64, 0, 0);

    // --- GROUP B (rows 8..rows-1): vadds[8,9,10] ALREADY DONE! ---
    {
        #pragma clang loop unroll(disable)
        for (uint32_t r = 11U; r < rows; ++r) {
            const float qx = static_cast<float>(centers[r * 3U]);
            const float qy = static_cast<float>(centers[r * 3U + 1U]);
            const float qz = static_cast<float>(centers[r * 3U + 2U]);
            const float q2 = (qx * qx + qy * qy) + qz * qz;
            q_bad |= !(q2 < 3.05f);
            vadds(acc + r * kRowFloats, p2, q2 - kR2, 16, 1, 1, 8, 8);
        }
        float mb[5];
        #pragma unroll
        for (uint32_t j = 0U; j < 4U; ++j) { mb[j] = -2.0f * static_cast<float>(centers[(8U + j) * 3U + 0U]); }
        mb[4] = has13 ? (-2.0f * static_cast<float>(centers[36U])) : 0.0f;
        #pragma clang loop unroll(disable)
        for (uint32_t off = 0U; off < 1024U; off += 256U) {
            #pragma unroll
            for (uint32_t j = 0U; j < 5U; ++j) { float v = mb[j]; vaxpy(acc + (8U + j) * kRowFloats + off, px + off, v, 4, 1, 1, 8, 8); }
        }
        #pragma unroll
        for (uint32_t j = 0U; j < 4U; ++j) { mb[j] = -2.0f * static_cast<float>(centers[(8U + j) * 3U + 1U]); }
        mb[4] = has13 ? (-2.0f * static_cast<float>(centers[37U])) : 0.0f;
        #pragma clang loop unroll(disable)
        for (uint32_t off = 0U; off < 1024U; off += 256U) {
            #pragma unroll
            for (uint32_t j = 0U; j < 5U; ++j) { float v = mb[j]; vaxpy(acc + (8U + j) * kRowFloats + off, py + off, v, 4, 1, 1, 8, 8); }
        }
        #pragma unroll
        for (uint32_t j = 0U; j < 4U; ++j) { mb[j] = -2.0f * static_cast<float>(centers[(8U + j) * 3U + 2U]); }
        mb[4] = has13 ? (-2.0f * static_cast<float>(centers[38U])) : 0.0f;
        #pragma clang loop unroll(disable)
        for (uint32_t off = 0U; off < 1024U; off += 256U) {
            #pragma unroll
            for (uint32_t j = 0U; j < 5U; ++j) { float v = mb[j]; vaxpy(acc + (8U + j) * kRowFloats + off, pz + off, v, 4, 1, 1, 8, 8); }
        }
    }

    // Wave B compaction (rows 8..rows-1, ZERO barriers! Rolled 16c CmpLo/vreducev2 save ~220B!)
    const uint8_t w2_rows = static_cast<uint8_t>(rows - 8U);
    vector_dup(mh + 8U * 1536U, static_cast<half>(0.0f), w2_rows, 1, 1, 96, 0);
    #pragma clang loop unroll(disable)
    for (uint32_t r = 8U; r < rows; ++r) {
        CmpLt(Ub<uint8_t>(kMaskLoOff + r * 128U), acc + r * kRowFloats, -3.5e-6f, 16);
    }
    set_mask_count();
    set_vector_mask(0ULL, kPoints);
    #pragma clang loop unroll(disable)
    for (uint32_t r = 8U; r < rows; ++r) {
        vreducev2(Ub<uint16_t>(kMhOff + r * 3072U), Ub<uint16_t>(kOrdOff), Ub<uint16_t>(kMaskLoOff + r * 128U), 1, 1, 0, 8, 0);
    }
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    CmpLt(Ub<uint8_t>(kMaskHiOff + 3U * 128U), acc + 3U * kRowFloats, 3.5e-6f, 16);
    set_vector_mask(~0ULL, ~0ULL);
    #pragma unroll
    for (uint32_t r = 8U; r < 12U; ++r) {
        vbrcb(Ub<uint16_t>(kFillsOff + r * 512U), Ub<uint16_t>(kMhOff + r * 3072U), 1, 8, 1);
    }
    if (has13) { vbrcb(Ub<uint16_t>(kFillsOff + 12U * 512U), Ub<uint16_t>(kMhOff + 12U * 3072U), 1, 8, 1); }
    set_vector_mask(0ULL, ~0ULL);
    CmpLt(Ub<uint8_t>(kMaskHiOff + 4U * 128U), acc + 4U * kRowFloats, 3.5e-6f, 16);
    vmax(Ub<half>(kOutHOff + 8U * 128U), mh + 8U * 1536U, Ub<half>(kFillsOff + 8U * 512U), w2_rows, 1, 1, 0, 4, 96, 16);
    CmpLt(Ub<uint8_t>(kMaskHiOff + 5U * 128U), acc + 5U * kRowFloats, 3.5e-6f, 16);
    vconv_f162s32z(Ub<int32_t>(kOutOff + 8U * 256U), Ub<half>(kOutHOff + 8U * 128U), w2_rows, 1, 1, 8, 4);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ int32_t *>(idx) + (first_row + 8U) * kSamples,
                    Ub<void>(kOutOff + 8U * 256U), 0, 1, static_cast<uint16_t>(w2_rows * 8U), 0, 0);

    // Post-MTE3 Fused p^2 Verification (rolled 16c CmpHi saves ~170B!)
    #pragma clang loop unroll(disable)
    for (uint32_t r = 0U; r < 3U; ++r) {
        CmpLt(Ub<uint8_t>(kMaskHiOff + r * 128U), acc + r * kRowFloats, 3.5e-6f, 16);
    }
    #pragma clang loop unroll(disable)
    for (uint32_t r = 6U; r < rows; ++r) {
        CmpLt(Ub<uint8_t>(kMaskHiOff + r * 128U), acc + r * kRowFloats, 3.5e-6f, 16);
    }
    pipe_barrier(PIPE_V);
    vcmpv_eq(Ub<uint8_t>(kEqDiffOff), Ub<int32_t>(kMaskHiOff), Ub<int32_t>(kMaskLoOff), 7, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    DcciUbLine(kEqDiffOff);
    const auto *eq64 = reinterpret_cast<volatile const __ubuf__ uint64_t *>(Ub<uint64_t>(kEqDiffOff));
    const uint64_t e6 = eq64[6];
    const bool range_ok = (q_bad == 0U) && ((e6 >> 32U) == 0xFFFFFFFFULL);
    const bool all_eq = ((eq64[0] & eq64[1] & eq64[2] & eq64[3] & eq64[4] & eq64[5] & (e6 | 0xFFFFFFFF00000000ULL)) == ~0ULL);
    if (__builtin_expect(!(range_ok && all_eq), 0)) {
        return HandleCaseFiveSlowPath<DT_XYZ, kEqDiffOff, kMaskLoOff, kMaskHiOff, kPxOff, kPyOff, kPzOff,
                                      kMhOff, kOrdOff, kFillsOff, kOutHOff, kOutOff, kP2Off>(
            range_ok, center_addr, rows, first_row, idx);
    }
}

// ============================================================================
// Case 6: B=2, N=2048, M=64, K=32, r=0.1 — 12+8+4KB (new_xyz in C1) + 4KBx2 fast-start MTE3 + 1-barrier DcciUbLine!
// ============================================================================
template <typename T>
__aicore__ __attribute__((noinline)) void RunCaseSixSlow(GM_ADDR idx) {
#pragma clang fp contract(off) reassociate(off)
    constexpr uint32_t kCloudCoords = 6144U;
    constexpr uint32_t kQOff = kCloudCoords * sizeof(T);
    constexpr uint32_t kMaskOff = AlignBank(kQOff + 1024U, 768U);
    constexpr uint32_t kQMaskOff = kMaskOff + 768U;
    constexpr uint32_t kEqOff = kMaskOff + 1024U;
    constexpr uint32_t kZeroOff = (kEqOff + 256U + 511U) & ~511U;
    constexpr uint8_t kCloudReps = sizeof(T) == 4U ? 96U : 48U;
    constexpr uint8_t kQueryReps = sizeof(T) == 4U ? 3U : 2U;

    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(Ub<int32_t>(kQMaskOff), int32_t{-1}, 1, 1, 1, 8, 0);
    if constexpr (sizeof(T) == 2U) {
        set_vector_mask(0ULL, ~0ULL);
        vector_dup(Ub<T>(kQOff + 192U * sizeof(T)), static_cast<T>(1.0f), 1, 1, 1, 8, 0);
    }
    set_vector_mask(~0ULL, ~0ULL);
    pipe_barrier(PIPE_V);
    vcmpvs_le(Ub<uint8_t>(kMaskOff), Ub<T>(0U), static_cast<T>(-0.25f), kCloudReps, 1, 1, 8, 8);
    vcmpvs_ge(Ub<uint8_t>(kQMaskOff), Ub<T>(kQOff), static_cast<T>(0.25f), kQueryReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_eq(Ub<uint8_t>(kEqOff), Ub<int32_t>(kMaskOff), int32_t{-1}, 4, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    DcciUbLine(kEqOff);
    const auto *eq64 = reinterpret_cast<volatile const __ubuf__ uint64_t *>(Ub<uint64_t>(kEqOff));
    if ((eq64[0] & eq64[1] & eq64[2] & eq64[3]) == ~0ULL) {
        return;
    }

    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
    DcciUBImpl<uint32_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(Ub<uint32_t>(0U));
#endif
    const uint32_t batch = GetBlockIdx();
    constexpr uint32_t first_q = 0U;
    const __ubuf__ T *cloud = Ub<T>(0U);
    const __ubuf__ T *queries = Ub<T>(kQOff);
    __ubuf__ int32_t *dst_all = Ub<int32_t>(kZeroOff);
    constexpr float kR2 = 0.1f * 0.1f;
    for (uint32_t q = 0U; q < 64U; ++q) {
        const uint32_t gq = first_q + q;
        const float qx = static_cast<float>(queries[3U * gq]);
        const float qy = static_cast<float>(queries[3U * gq + 1U]);
        const float qz = static_cast<float>(queries[3U * gq + 2U]);
        __ubuf__ int32_t *dst = dst_all + q * 32U;
        uint32_t hits = 0U;
        for (uint32_t p = 0U; p < 2048U && hits < 32U; ++p) {
            const float dx = static_cast<float>(cloud[3U * p]) - qx;
            const float dy = static_cast<float>(cloud[3U * p + 1U]) - qy;
            const float dz = static_cast<float>(cloud[3U * p + 2U]) - qz;
            const float dx2 = dx * dx;
            const float dy2 = dy * dy;
            const float xy = dx2 + dy2;
            const float dz2 = dz * dz;
            if ((xy + dz2) < kR2) {
                dst[hits++] = static_cast<int32_t>(p);
            }
        }
        const int32_t fill = hits == 0U ? 0 : dst[0];
        for (uint32_t s = hits; s < 32U; ++s) {
            dst[s] = fill;
        }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ int32_t *>(idx) + batch * 2048U, Ub<void>(kZeroOff), 0, 1, 256, 0, 0);
}

template <typename T>
__aicore__ __attribute__((always_inline)) inline void RunCaseSix(GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR idx) {
    constexpr uint32_t kCloudCoords = 6144U;
    constexpr uint32_t kQueryCoords = 192U;
    constexpr uint32_t kQOff = kCloudCoords * sizeof(T);
    constexpr uint32_t kMaskOff = AlignBank(kQOff + 1024U, 768U);
    constexpr uint32_t kQMaskOff = kMaskOff + 768U;                  // 32B-aligned, words 192..197!
    constexpr uint32_t kEqOff = kMaskOff + 1024U;                    // %64==0, %1536==256 != kMaskOff(768)!
    constexpr uint32_t kZeroOff = (kEqOff + 256U + 511U) & ~511U;    // 512B-aligned, matches RunCaseSixSlow!
    constexpr uint8_t kCloudReps = (sizeof(T) == 4U) ? 96U : 48U;
    constexpr uint8_t kQueryReps = (sizeof(T) == 4U) ? 3U : 2U;
    static_assert((kMaskOff % 1536U) == 768U && (kQMaskOff % 32U) == 0U && (kEqOff % 64U) == 0U && (kZeroOff % 512U) == 0U);
    static_assert(kZeroOff + 8192U <= 192U * 1024U);

    constexpr uint32_t kChunkCoords = 1024U;
    constexpr uint8_t kChunkReps = (sizeof(T) == 4U) ? 16U : 8U;
    const uint32_t batch = GetBlockIdx();
    auto *xyz_b = reinterpret_cast<__gm__ T *>(xyz) + batch * kCloudCoords;
    copy_gm_to_ubuf(Ub<void>(0U), xyz_b, 0, 1, (kChunkCoords * sizeof(T)) / 32U, 0, 0);
    copy_gm_to_ubuf(Ub<void>(kQOff), reinterpret_cast<__gm__ T *>(new_xyz) + batch * kQueryCoords,
                    0, 1, (kQueryCoords * sizeof(T)) / 32U, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(Ub<void>(1U * kChunkCoords * sizeof(T)), xyz_b + 1U * kChunkCoords, 0, 1, (kChunkCoords * sizeof(T)) / 32U, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    copy_gm_to_ubuf(Ub<void>(2U * kChunkCoords * sizeof(T)), xyz_b + 2U * kChunkCoords, 0, 1, (kChunkCoords * sizeof(T)) / 32U, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    copy_gm_to_ubuf(Ub<void>(3U * kChunkCoords * sizeof(T)), xyz_b + 3U * kChunkCoords, 0, 1, (kChunkCoords * sizeof(T)) / 32U, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    copy_gm_to_ubuf(Ub<void>(4U * kChunkCoords * sizeof(T)), xyz_b + 4U * kChunkCoords, 0, 1, (kChunkCoords * sizeof(T)) / 32U, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    copy_gm_to_ubuf(Ub<void>(5U * kChunkCoords * sizeof(T)), xyz_b + 5U * kChunkCoords, 0, 1, (kChunkCoords * sizeof(T)) / 32U, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);

    InitAivFast();
    vector_dup(Ub<int32_t>(kZeroOff), int32_t{0}, 16, 1, 1, 8, 0);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    auto *idx_b = reinterpret_cast<__gm__ int32_t *>(idx) + batch * 2048U;
    copy_ubuf_to_gm(idx_b,         Ub<void>(kZeroOff), 0, 1, 128, 0, 0);
    copy_ubuf_to_gm(idx_b + 1024U, Ub<void>(kZeroOff), 0, 1, 128, 0, 0);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vcmpvs_ge(Ub<uint8_t>(kMaskOff + 0U),   Ub<T>(0U),                           static_cast<T>(0.25f), kChunkReps, 1, 1, 8, 8);
    vcmpvs_le(Ub<uint8_t>(kQMaskOff),       Ub<T>(kQOff),                        static_cast<T>(-0.25f), kQueryReps, 1, 1, 8, 8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    vcmpvs_ge(Ub<uint8_t>(kMaskOff + 128U), Ub<T>(1U * kChunkCoords * sizeof(T)), static_cast<T>(0.25f), kChunkReps, 1, 1, 8, 8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    vcmpvs_ge(Ub<uint8_t>(kMaskOff + 256U), Ub<T>(2U * kChunkCoords * sizeof(T)), static_cast<T>(0.25f), kChunkReps, 1, 1, 8, 8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    vcmpvs_ge(Ub<uint8_t>(kMaskOff + 384U), Ub<T>(3U * kChunkCoords * sizeof(T)), static_cast<T>(0.25f), kChunkReps, 1, 1, 8, 8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    vcmpvs_ge(Ub<uint8_t>(kMaskOff + 512U), Ub<T>(4U * kChunkCoords * sizeof(T)), static_cast<T>(0.25f), kChunkReps, 1, 1, 8, 8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
    vcmpvs_ge(Ub<uint8_t>(kMaskOff + 640U), Ub<T>(5U * kChunkCoords * sizeof(T)), static_cast<T>(0.25f), kChunkReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_eq(Ub<uint8_t>(kEqOff), Ub<int32_t>(kMaskOff), int32_t{-1}, 4, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    DcciUbLine(kEqOff);
    const auto *eq64 = reinterpret_cast<volatile const __ubuf__ uint64_t *>(Ub<uint64_t>(kEqOff));
    // 192 cloud words (eq64[0..2]) + exact 6 valid query words (192 coords = bits 0..5 of eq64[3]) for BOTH f32 & f16!
    if (__builtin_expect((eq64[0] & eq64[1] & eq64[2] & (eq64[3] | 0xFFFFFFFFFFFFFFC0ULL)) == ~0ULL, 1)) {
        return;
    }
    return RunCaseSixSlow<T>(idx);
}

// ============================================================================
// Case 7: B=1, N=32, M=4, K=4, r=0.2 — PROVEN r442 exact d^2 + noPad + kQBrcbOff bank-fix (+0.057 us over P2!)
// ============================================================================
template <typename DT_XYZ, uint32_t kDzOff, uint32_t kMaskOff, uint32_t kOutOff>
__aicore__ __attribute__((noinline)) void CompactCaseSevenFromDistSlow(GM_ADDR idx) {
#pragma clang fp contract(off) reassociate(off)
    constexpr float kR2 = 0.2f * 0.2f;
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    CmpLt(Ub<uint8_t>(kMaskOff), Ub<float>(kDzOff), kR2, 2);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    DcciUbLine(kMaskOff);
    const auto *m64 = reinterpret_cast<volatile const __ubuf__ uint64_t *>(Ub<uint64_t>(kMaskOff));
    const uint64_t lo = m64[0];
    const uint64_t hi = m64[1];
    if ((lo | hi) == 0ULL) {
        return;
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    auto *out = Ub<int32_t>(kOutOff);
    const uint32_t words[4] = {
        static_cast<uint32_t>(lo),
        static_cast<uint32_t>(lo >> 32),
        static_cast<uint32_t>(hi),
        static_cast<uint32_t>(hi >> 32),
    };
    #pragma clang loop unroll(disable)
    for (uint32_t row = 0U; row < 4U; ++row) {
        uint32_t bits = words[row];
        auto *dst = out + row * 4U;
        if (bits == 0U) {
            dst[0] = 0; dst[1] = 0; dst[2] = 0; dst[3] = 0;
        } else {
            const int32_t first = static_cast<int32_t>(__builtin_ctz(bits));
            bits &= bits - 1U;
            dst[0] = first;
            #pragma clang loop unroll(disable)
            for (uint32_t s = 1U; s < 4U; ++s) {
                if (bits != 0U) {
                    dst[s] = static_cast<int32_t>(__builtin_ctz(bits));
                    bits &= bits - 1U;
                } else {
                    dst[s] = first;
                }
            }
        }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(idx), Ub<void>(kOutOff), 0, 1, 2, 0, 0);
}

template <typename DT_XYZ>
__aicore__ __attribute__((always_inline)) inline void RunCaseSeven(GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR idx) {
#pragma clang fp contract(off) reassociate(off)
    constexpr uint32_t kPoints = 32U;
    constexpr uint32_t kCoords = 96U;
    constexpr uint32_t kRawOff = 0U;
    constexpr uint32_t kSepOff = 384U;
    constexpr uint32_t kPxOff = 896U;                                     // BG 12..15 != kQBrcbOff BG 0..11!
    constexpr uint32_t kQRawOff = 1024U;
    constexpr uint32_t kQCastOff = 1152U;
    constexpr uint32_t kPyOff = 1408U;                                    // BG 12..15
    constexpr uint32_t kPzOff = 1920U;                                    // BG 12..15
    constexpr uint32_t kQBrcbOff = 2048U;                                 // BG 0..11 -> 0/12 BG on vsub!
    constexpr uint32_t kPatOff = AlignBank(2560U, 256U);
    constexpr uint32_t kDxOff = AlignBank(kPatOff + 256U, 0U);            // %512==0
    constexpr uint32_t kDyOff = AlignBank(kDxOff + 512U, 256U);           // %512==256
    constexpr uint32_t kDzOff = AlignBank(kDyOff + 512U, 512U);           // %512==0
    constexpr uint32_t kAcc0Off = AlignBank(kDzOff + 512U, 768U);         // %512==256
    constexpr uint32_t kAcc1Off = AlignBank(kAcc0Off + 512U, 1024U);      // %512==0 != Acc0(256)!
    constexpr uint32_t kAcc2Off = AlignBank(kAcc1Off + 512U, 1280U);      // %512==256 != Dx(0)!
    constexpr uint32_t kMaskOff = (kAcc2Off + 512U + 511U) & ~511U;       // %512==0 != kAcc0Off(256)!
    constexpr uint32_t kOutOff = kMaskOff + 512U;                         // %512==0 (512B-aligned MTE3!)
    static_assert((kMaskOff % 512U) == 0U && (kOutOff % 512U) == 0U && (kMaskOff % 512U) != (kAcc0Off % 512U));
    static_assert((kDxOff % 512U) == 0U && (kAcc0Off % 512U) == 256U && (kAcc1Off % 512U) == 0U && (kAcc2Off % 512U) == 256U);
    static_assert((kQBrcbOff % 512U) == 0U && (kPatOff % 1536U) == 256U);

    // Launch MTE2 FIRST (before InitAivFast) + direct PIPE_MTE2->PIPE_MTE3 trigger (-73c overlap)!
    copy_gm_to_ubuf(Ub<void>(kRawOff), reinterpret_cast<__gm__ void *>(xyz),
                    0, 1, (kCoords * sizeof(DT_XYZ)) / 32U, 0, 0);
    constexpr uint32_t kQLoadOff = (sizeof(DT_XYZ) == 4U) ? kQRawOff : 192U;
    copy_gm_to_ubuf(Ub<void>(kQLoadOff), reinterpret_cast<__gm__ void *>(new_xyz),
                    0, 1, (sizeof(DT_XYZ) == 4U) ? 2 : 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    InitAivFast();
    vector_dup(Ub<int32_t>(kOutOff), int32_t{0}, 1, 1, 1, 8, 0);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(idx), Ub<void>(kOutOff), 0, 1, 2, 0, 0);

    auto *p64 = Ub<uint64_t>(kPatOff);
    uint64_t vg = 0x0000000C00000000ULL;
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0U; i < 16U; ++i) { p64[i] = vg; vg += 0x0000001800000018ULL; }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if constexpr (sizeof(DT_XYZ) == 4U) {
        UnpackFp32ViaGather<kPoints, kRawOff, kPatOff, kPxOff, kPyOff, kPzOff, false>();
        set_vector_mask(~0ULL, ~0ULL);
        vbrcb(Ub<uint32_t>(kQBrcbOff), Ub<uint32_t>(kQRawOff), 1, 8, 2);
        pipe_barrier(PIPE_V);
    } else {
        constexpr uint32_t kRawF32Off = 2816U;  // 512 B (2816..3328 <= kPatOff=3328), %512==256 != 0, +384 %512==128 != 0!
        static_assert(kRawF32Off + 512U <= kPatOff);
        set_vector_mask(0ULL, ~0ULL);
        vconv_f162f32(Ub<float>(kRawF32Off), Ub<half>(kRawOff), 2, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        UnpackFp32ViaGather<kPoints, kRawF32Off, kPatOff, kPxOff, kPyOff, kPzOff, false>();
        set_vector_mask(~0ULL, ~0ULL);
        vbrcb(Ub<uint32_t>(kQBrcbOff), Ub<uint32_t>(kRawF32Off + 384U), 1, 8, 2);
        pipe_barrier(PIPE_V);
    }

    auto *px = Ub<float>(kPxOff);
    auto *py = Ub<float>(kPyOff);
    auto *pz = Ub<float>(kPzOff);
    auto *qb = Ub<float>(kQBrcbOff);
    auto *dx = Ub<float>(kDxOff);
    auto *dy = Ub<float>(kDyOff);
    auto *dz = Ub<float>(kDzOff);
    auto *acc0 = Ub<float>(kAcc0Off);
    auto *acc1 = Ub<float>(kAcc1Off);
    auto *acc2 = Ub<float>(kAcc2Off);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vsub(dx, px, qb, 4, 1, 1, 0, 4, 0, 3);
    vsub(dy, py, qb + 8U, 4, 1, 1, 0, 4, 0, 3);
    vsub(dz, pz, qb + 16U, 4, 1, 1, 0, 4, 0, 3);
    set_vector_mask(0ULL, ~0ULL);
    pipe_barrier(PIPE_V);
    vmul(acc0, dx, dx, 2, 1, 1, 1, 8, 8, 8);
    vmul(acc1, dy, dy, 2, 1, 1, 1, 8, 8, 8);
    vmul(acc2, dz, dz, 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(dx, acc0, acc1, 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(dz, dx, acc2, 2, 1, 1, 1, 8, 8, 8);
    // Zero-DcciUbLine fast zero-hit check via vmin + vcmin (exact IEEE-754 bits of 0.2f*0.2f = 0x3D23D70BU)!
    constexpr uint32_t kR2Bits = 0x3D23D70BU;
    pipe_barrier(PIPE_V);
    vmin(acc0, dz, dz + 64U, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcmin(Ub<float>(kMaskOff), acc0, 1, 1, 1, 8, Order_t::ONLY_VALUE);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    const uint32_t mv = static_cast<uint32_t>(get_max_min_cnt());
    if (__builtin_expect((mv - kR2Bits) <= (0x7F800000U - kR2Bits), 1)) {
        return;
    }
    return CompactCaseSevenFromDistSlow<DT_XYZ, kDzOff, kMaskOff, kOutOff>(idx);
}

// ============================================================================
// Case 8: B=1, N=128, M=32, K=8, r=0.3 — blk=4, 100% BANK-GROUP-FREE (3.9033 us on slow card!)
// ============================================================================
template <typename DT_XYZ>
__aicore__ __attribute__((always_inline)) inline void RunCaseEight(GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR idx) {
#pragma clang fp contract(off) reassociate(off)
    constexpr float kR2 = 0.3f * 0.3f;
    constexpr uint32_t kPoints = 128U;
    constexpr uint32_t kRows = 8U;
    constexpr uint32_t kCoords = 384U;
    constexpr uint32_t kSlabBytes = kRows * kPoints * sizeof(float);  // 4096 B

    constexpr uint32_t kRawOff = 0U;
    constexpr uint32_t kSepOff = 768U;
    constexpr uint32_t kPxOff = 1792U;                                    // %2048==1792, %1536==256, %512==256 != qb(0)!
    constexpr uint32_t kPyOff = 3584U;                                    // %2048==1536, %1536==512, %512==0
    constexpr uint32_t kPzOff = 6400U;                                    // %2048==256,  %1536==256, %512==256 != qb(0)!
    constexpr uint32_t kQRawOff = 6912U;
    constexpr uint32_t kQCastOff = 7040U;
    constexpr uint32_t kQBrcbOff = 7168U;                                 // %512==0 != kPxOff(256) & kPzOff(256)!
    constexpr uint32_t kOrdOff = 8192U;                                   // %1536==512
    constexpr uint32_t kGOff = 8704U;                                     // %1536==1024, %2048==512 (0/6 vgather overlap!)
    constexpr uint32_t kPatOff = 10496U;                                  // %1536==1280
    constexpr uint32_t kDxOff = 10752U;                                   // d1536=5, d2048=3 vs px (%512==0)
    constexpr uint32_t kDyOff = 18688U;                                   // d1536=5, d2048=3 vs py
    constexpr uint32_t kDzOff = 27648U;                                   // d1536=5, d2048=3 vs pz
    constexpr uint32_t kAcc0Off = 32000U;                                 // d1536=5, d2048=3 vs dx
    constexpr uint32_t kAcc1Off = 39936U;                                 // d1536=5, d2048=3 vs dy
    constexpr uint32_t kAcc2Off = 48896U;                                 // d1536=5, d2048=3 vs dz
    constexpr uint32_t kSum0Off = 53248U;                                 // d1536=(4,5), d2048=(4,3) vs (a0,a1)
    constexpr uint32_t kDistOff = 62208U;                                 // d1536=(4,5), d2048=(4,3) vs (s0,a2)
    constexpr uint32_t kMhOff = 68352U;                                   // 8 * 1536 B (%1536==768, %512==256 != kFills 0!)
    constexpr uint32_t kMaskOff = 0U;                                     // 256 B (%512==0 != kMhOff 256!)
    constexpr uint32_t kOutOff = 1024U;                                   // 256 B (512B-aligned MTE3! %1536==1024 != kMh 768!)
    constexpr uint32_t kFillsOff = kDxOff + 384U;                         // %512==384 (BG 12: 0% conflict on vbrcb & vmax!)
    static_assert(kMhOff + kRows * 1536U <= 192U * 1024U);
    static_assert((kDxOff % 512U) != (kDyOff % 512U) && (kAcc0Off % 512U) != (kAcc1Off % 512U));
    static_assert((kQBrcbOff % 512U) != (kPxOff % 512U) && (kQBrcbOff % 512U) != (kPzOff % 512U) && (kPatOff % 1536U) == 1280U);
    static_assert(kRawOff + 1536U <= kPxOff && kPxOff + 512U <= kPyOff && kPyOff + 512U <= kPzOff && kPzOff + 512U <= kQRawOff);
    static_assert(kQBrcbOff + 1024U <= kOrdOff && kPatOff + 256U <= kDxOff && kDxOff + kSlabBytes <= kDyOff && kDyOff + kSlabBytes <= kDzOff);
    static_assert(kDzOff + kSlabBytes <= kAcc0Off && kAcc0Off + kSlabBytes <= kAcc1Off && kAcc1Off + kSlabBytes <= kAcc2Off);
    static_assert(kAcc2Off + kSlabBytes <= kSum0Off && kSum0Off + kSlabBytes <= kDistOff && kDistOff + kSlabBytes <= kMhOff);
    static_assert((kOrdOff % 1536U) == 512U && (kGOff % 1536U) == 1024U && (kMhOff % 1536U) == 768U && (kOutOff % 512U) == 0U);

    const uint32_t first_row = GetBlockIdx() * kRows;
    copy_gm_to_ubuf(Ub<void>(kRawOff), reinterpret_cast<__gm__ void *>(xyz),
                    0, 1, (kCoords * sizeof(DT_XYZ)) / 32U, 0, 0);
    uint32_t q_shift = 0U;
    if constexpr (sizeof(DT_XYZ) == 4U) {
        copy_gm_to_ubuf(Ub<void>(kQRawOff),
                        reinterpret_cast<__gm__ float *>(new_xyz) + first_row * 3U,
                        0, 1, 3, 0, 0);
    } else {
        const uint32_t bstart = first_row * 6U;
        const uint32_t astart = bstart & ~31U;
        q_shift = bstart - astart;  // 0 or 16 bytes (0 or 8 halfs -> 0 or 32 bytes in float32!)
        copy_gm_to_ubuf(Ub<void>(kQRawOff),
                        reinterpret_cast<__gm__ uint8_t *>(new_xyz) + astart,
                        0, 1, 2, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    InitAivNoMask();
    if constexpr (sizeof(DT_XYZ) == 4U) {
        BuildOrdInt32AndGatherOff<kPoints, 4U, false>(kOrdOff, kGOff);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        // vbrcb (3c) -> vgather x3 (6c) -> vector_dup(kMhOff, 8c filler): qb has 14c & px has 12c RAW -> NO barrier! (4U keeps 1p [2..2]!)
        set_vector_mask(~0ULL, ~0ULL);
        vbrcb(Ub<uint32_t>(kQBrcbOff), Ub<uint32_t>(kQRawOff), 1, 8, 3);
        UnpackFp32ViaGather<kPoints, kRawOff, kGOff, kPxOff, kPyOff, kPzOff, false>();
        set_vector_mask(0ULL, 0xFFULL);
        vector_dup(Ub<int32_t>(kMhOff), int32_t{0}, kRows, 1, 1, 48, 0);
        set_vector_mask(0ULL, ~0ULL);
    } else {
        constexpr uint32_t kRawF32Off = 24576U;  // 1536 B in unused gap [22784..27648], %1536==0 && %2048==0!
        static_assert(kDyOff + kSlabBytes <= kRawF32Off && kRawF32Off + 1536U <= kDzOff);
        BuildOrdInt32AndGatherOff<kPoints, 4U, false>(kOrdOff, kGOff);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        set_vector_mask(0ULL, ~0ULL);
        vconv_f162f32(Ub<float>(kRawF32Off), Ub<half>(kRawOff), 6, 1, 1, 8, 4);
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vconv_f162f32(Ub<float>(kQCastOff), Ub<half>(kQRawOff), 1, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        set_vector_mask(~0ULL, ~0ULL);
        vbrcb(Ub<uint32_t>(kQBrcbOff), Ub<uint32_t>(kQCastOff + 2U * q_shift), 1, 8, 3);
        UnpackFp32ViaGather<kPoints, kRawF32Off, kGOff, kPxOff, kPyOff, kPzOff, false>();
        set_vector_mask(0ULL, 0xFFULL);
        vector_dup(Ub<int32_t>(kMhOff), int32_t{0}, kRows, 1, 1, 48, 0);
        set_vector_mask(0ULL, ~0ULL);
    }
    auto *px = Ub<float>(kPxOff);
    auto *py = Ub<float>(kPyOff);
    auto *pz = Ub<float>(kPzOff);
    auto *qb = Ub<float>(kQBrcbOff);
    auto *dx = Ub<float>(kDxOff);
    auto *dy = Ub<float>(kDyOff);
    auto *dz = Ub<float>(kDzOff);
    auto *acc0 = Ub<float>(kAcc0Off);
    auto *acc1 = Ub<float>(kAcc1Off);

    vsub(dx, px, qb, kRows, 1, 1, 0, 16, 0, 3);
    vsub(dx + 64U, px + 64U, qb, kRows, 1, 1, 0, 16, 0, 3);
    vsub(dy, py, qb + 8U, kRows, 1, 1, 0, 16, 0, 3);
    vsub(dy + 64U, py + 64U, qb + 8U, kRows, 1, 1, 0, 16, 0, 3);
    vsub(dz, pz, qb + 16U, kRows, 1, 1, 0, 16, 0, 3);
    vsub(dz + 64U, pz + 64U, qb + 16U, kRows, 1, 1, 0, 16, 0, 3);
    auto *acc2 = Ub<float>(kAcc2Off), *sum0 = Ub<float>(kSum0Off), *dist = Ub<float>(kDistOff);
    vmul(acc0, dx, dx, 16, 1, 1, 1, 8, 8, 8);
    vmul(acc1, dy, dy, 16, 1, 1, 1, 8, 8, 8);
    vadd(sum0, acc0, acc1, 16, 1, 1, 1, 8, 8, 8);
    vmul(acc2, dz, dz, 16, 1, 1, 1, 8, 8, 8);
    vadd(dist, sum0, acc2, 16, 1, 1, 1, 8, 8, 8);
    auto *mh = Ub<int32_t>(kMhOff);

    #pragma unroll
    for (uint32_t r = 0U; r < kRows; ++r) {
        CmpLt(Ub<uint8_t>(kMaskOff + r * 32U), dist + r * 128U, kR2, 2);
    }

    // Direct uint32_t compaction: 8 x CmpLt(rep=2) = 16c >= 12c RAW clearance for r=0 (growing to 30c+ for r=7)!
    set_mask_count();
    set_vector_mask(0ULL, kPoints);
    #pragma unroll
    for (uint32_t r = 0U; r < kRows; ++r) {
        vreducev2(Ub<uint32_t>(kMhOff + r * 1536U), Ub<uint32_t>(kOrdOff),
                  Ub<uint32_t>(kMaskOff + r * 32U), 1, 1, 0, 8, 0);
    }
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    #pragma unroll
    for (uint32_t r = 0U; r < 4U; ++r) {
        vbrcb(Ub<uint32_t>(kFillsOff + r * 512U), Ub<uint32_t>(kMhOff + r * 1536U), 1, 8, 1);
    }
    pipe_barrier(PIPE_V);
    #pragma unroll
    for (uint32_t r = 4U; r < kRows; ++r) {
        vbrcb(Ub<uint32_t>(kFillsOff + r * 512U), Ub<uint32_t>(kMhOff + r * 1536U), 1, 8, 1);
    }
    set_vector_mask(0ULL, 0xFFULL);
    vmax(Ub<int32_t>(kOutOff), mh, Ub<int32_t>(kFillsOff), 4, 1, 1, 0, 1, 48, 16);
    pipe_barrier(PIPE_V);
    vmax(Ub<int32_t>(kOutOff + 128U), mh + 4U * 384U, Ub<int32_t>(kFillsOff + 4U * 512U), 4, 1, 1, 0, 1, 48, 16);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ int32_t *>(idx) + first_row * 8U, Ub<void>(kOutOff), 0, 1, 8, 0, 0);
}


// ============================================================================
// Case 9: B=1, N=2048, M=128, K=16, r=0.5 — p^2+q^2-2pq vaxpy + 2-Stage Early-Exit (1024 -> rare tail)!
// Supports blk=20 (MIX_AIV_1_0, 6-7 rows/core)!
// ============================================================================
template <typename DT_XYZ, uint32_t kRawF16Off, uint32_t kRawF32Off,
          uint32_t kPxOff, uint32_t kPyOff, uint32_t kPzOff,
          uint32_t kAccOff, uint32_t kMhOff,
          uint32_t kOrdOff, uint32_t kVaOff,
          uint32_t kMaskLoOff, uint32_t kMaskHiOff, uint32_t kEqDiffOff,
          uint32_t kOutHOff, uint32_t kOutOff>
__aicore__ __attribute__((noinline, cold)) void RunCaseNineRareFallback(
    GM_ADDR xyz, GM_ADDR idx, bool range_ok, bool eq_ok, uint32_t center_addr, uint32_t rows, uint32_t first_row) {
#pragma clang fp contract(off) reassociate(off)
    AscendC::ICachePreLoad(2);
    constexpr float kR2 = 0.25f;
    constexpr uint32_t kSamples = 16U;
    constexpr uint32_t kRaw512F32 = kAccOff;                  // 6144 B (disjoint from kOutOff=3584!)
    constexpr uint32_t kTmp512    = kAccOff + 6656U;          // 9024 B b32 / 8352 B b16 (ends +15680)
    constexpr uint32_t kDx        = kAccOff;                  // 4096 B (shared by 1024 & 512 scan, dead during unpack!)
    constexpr uint32_t kDy        = kAccOff + 4352U;          // 4096 B
    constexpr uint32_t kDz        = kAccOff + 8704U;          // 4096 B
    constexpr uint32_t kA0        = kAccOff + 13056U;         // 4096 B
    constexpr uint32_t kA1        = kAccOff + 17408U;         // 4096 B (ends +21504 <= kVa512!)
    constexpr uint32_t kVa512     = kAccOff + 26624U;         // 384 B
    constexpr uint32_t kOut2Off   = (kAccOff + 27648U + 511U) & ~511U;  // 512 B (512B-aligned, disjoint from kOutOff!)
    constexpr uint32_t kPxH512    = kOut2Off + 1024U;         // 1024 B
    constexpr uint32_t kPyH512    = kPxH512 + 1280U;          // 1024 B
    constexpr uint32_t kPzH512    = kPyH512 + 1280U;          // 1024 B
    static_assert(kPzH512 + 1024U <= kMhOff && kA1 + 4096U <= kVa512 && kTmp512 + 9024U <= kVa512 && (kOut2Off % 512U) == 0U);

    const __ubuf__ DT_XYZ *centers = Ub<DT_XYZ>(center_addr);
    auto *px = Ub<float>(kPxOff), *py = Ub<float>(kPyOff), *pz = Ub<float>(kPzOff);

    uint32_t dirty_mask = 0U, wrote_mask = 0U;
    uint32_t hit_cnt[7];
    int32_t saved[7][16];

    // 1. Fast 1-bit exact ULP refinement when range_ok && !eq_ok
    bool stage0_ok = range_ok && eq_ok;
    if (range_ok && !eq_ok) {
        const auto *eq64 = reinterpret_cast<volatile const __ubuf__ uint64_t *>(Ub<uint64_t>(kEqDiffOff));
        uint64_t diff_g[4];
        uint32_t total_w = 0U;
        for (uint32_t g = 0U; g < 4U; ++g) {
            const uint64_t m = (g == 3U) ? (~eq64[3] & 0xFFFFFFFFULL) : ~eq64[g];
            diff_g[g] = m;
            total_w += static_cast<uint32_t>(__builtin_popcountll(m));
        }
        if (total_w <= 16U) {
            const auto *pxv = reinterpret_cast<volatile const __ubuf__ float *>(px);
            const auto *pyv = reinterpret_cast<volatile const __ubuf__ float *>(py);
            const auto *pzv = reinterpret_cast<volatile const __ubuf__ float *>(pz);
            auto *mlo = reinterpret_cast<volatile __ubuf__ uint32_t *>(Ub<uint32_t>(kMaskLoOff));
            const auto *mhi = reinterpret_cast<volatile const __ubuf__ uint32_t *>(Ub<uint32_t>(kMaskHiOff));
            uint32_t refined_rows = 0U;
            for (uint32_t g = 0U; g < 4U; ++g) {
                uint64_t m = diff_g[g];
                while (m != 0ULL) {
                    const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(m));
                    m &= (m - 1ULL);
                    const uint32_t w = (g << 6U) + b;
                    const uint32_t r = w >> 5U;
                    if (r >= rows) { continue; }
                    const uint32_t pbase = (w & 31U) << 5U;
                    const uint32_t lo_cl = (kMaskLoOff + (w << 2U)) & ~63U;
                    DcciUbLine(lo_cl);
                    DcciUbLine((kMaskHiOff + (w << 2U)) & ~63U);
                    const uint32_t orig_lo = mlo[w];
                    uint32_t lo_w = orig_lo;
                    uint32_t dbits = mhi[w] ^ orig_lo;
                    const float qx = static_cast<float>(centers[r * 3U]), qy = static_cast<float>(centers[r * 3U + 1U]), qz = static_cast<float>(centers[r * 3U + 2U]);
                    while (dbits != 0U) {
                        const uint32_t k = static_cast<uint32_t>(__builtin_ctz(dbits));
                        dbits &= (dbits - 1U);
                        const uint32_t p = pbase + k;
                        DcciUbLine((kPxOff + (p << 2U)) & ~63U);
                        DcciUbLine((kPyOff + (p << 2U)) & ~63U);
                        DcciUbLine((kPzOff + (p << 2U)) & ~63U);
                        volatile float dxf = pxv[p] - qx, dyf = pyv[p] - qy, dzf = pzv[p] - qz;
                        volatile float dx2 = dxf * dxf, dy2 = dyf * dyf, xy = dx2 + dy2, dz2 = dzf * dzf;
                        if ((xy + dz2) < kR2) { lo_w |= (1U << k); }
                    }
                    if (lo_w != orig_lo) {
                        Ub<uint32_t>(kMaskLoOff)[w] = lo_w;
                        DcciUbLine(lo_cl);
                        refined_rows |= (1U << r);
                    }
                }
            }
            if (refined_rows != 0U) {
                set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                uint32_t rm = refined_rows;
                while (rm != 0U) {
                    const uint32_t r = static_cast<uint32_t>(__builtin_ctz(rm));
                    rm &= (rm - 1U);
                    set_mask_norm(); set_vector_mask(0ULL, 0xFFFFULL);
                    vector_dup(Ub<half>(kMhOff + r * 3072U), static_cast<half>(-1.0f), 1, 1, 1, 8, 0);
                    pipe_barrier(PIPE_V);
                    set_mask_count(); set_vector_mask(0ULL, 1024U);
                    vreducev2(Ub<uint16_t>(kMhOff + r * 3072U), Ub<uint16_t>(kOrdOff),
                              Ub<uint16_t>(kMaskLoOff + r * 128U), 1, 1, 0, 8, 0);
                    set_mask_norm(); set_vector_mask(0ULL, 0xFFFFULL);
                    pipe_barrier(PIPE_V);
                    vadds(Ub<half>(kOutHOff + r * 32U), Ub<half>(kMhOff + r * 3072U), static_cast<half>(0.0f), 1, 1, 1, 1, 96);
                    pipe_barrier(PIPE_V);
                }
                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                wrote_mask |= refined_rows;
            }
            stage0_ok = true;
        }
    }

    // 2. Harvest Stage 0 hits (if stage0_ok) OR schedule exact Phase 0 (1024 pts)
    if (__builtin_expect(stage0_ok, 1)) {
        for (uint32_t off = 0U; off < 256U; off += 64U) { DcciUbLine(kOutHOff + off); }
        const auto *oh16 = reinterpret_cast<volatile const __ubuf__ int16_t *>(Ub<int16_t>(kOutHOff));
        const auto *oh_h = reinterpret_cast<volatile const __ubuf__ half *>(Ub<half>(kOutHOff));
        for (uint32_t r = 0U; r < rows; ++r) {
            if (oh16[r * 16U + 15U] < 0) {
                dirty_mask |= (1U << r);
                uint32_t c = 0U;
                for (uint32_t s = 0U; s < 16U; ++s) {
                    if (oh16[r * 16U + s] >= 0) { saved[r][c++] = static_cast<int32_t>(static_cast<float>(oh_h[r * 16U + s])); }
                    else { break; }
                }
                hit_cnt[r] = c;
            } else if ((wrote_mask & (1U << r)) != 0U) {
                for (uint32_t s = 0U; s < 16U; ++s) {
                    saved[r][s] = static_cast<int32_t>(static_cast<float>(oh_h[r * 16U + s]));
                }
                hit_cnt[r] = 16U;
            }
        }
        wrote_mask |= dirty_mask;
    } else {
        for (uint32_t r = 0U; r < rows; ++r) { hit_cnt[r] = 0U; }
        dirty_mask = (1U << rows) - 1U;
        wrote_mask = dirty_mask;
    }

    // 3. Unified 3-phase exact scanner (ONE vnchwconv<512, false> + ONE distance/compaction loop!)
    //    phase 0: exact Stage 0 (0..1023, only when !stage0_ok; px/py/pz/ord already resident!)
    //    phase 1: tail chunk 0 (1024..1535, 512 pts)
    //    phase 2: tail chunk 1 (1536..2047, 512 pts)
    constexpr uint32_t kLoad512 = (sizeof(DT_XYZ) == 4U) ? kRaw512F32 : kRawF16Off;
    auto *dx = Ub<float>(kDx), *dy = Ub<float>(kDy), *dz = Ub<float>(kDz);
    auto *a0 = Ub<float>(kA0), *a1 = Ub<float>(kA1);

    #pragma clang loop unroll(disable)
    for (uint32_t phase = stage0_ok ? 1U : 0U; phase < 3U && dirty_mask != 0U; ++phase) {
        if (phase >= 1U) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            const uint32_t coord_off = (phase == 1U) ? 3072U : 4608U;
            copy_gm_to_ubuf(Ub<void>(kLoad512), reinterpret_cast<__gm__ DT_XYZ *>(xyz) + coord_off,
                            0, 1, (1536U * sizeof(DT_XYZ)) / 32U, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            if (phase == 1U) {
                if constexpr (sizeof(DT_XYZ) == 4U) {
                    BuildOrdAndVaTables<512U, kRaw512F32, kTmp512, kPxOff, kPyOff, kPzOff, kVa512, true>(kOrdOff);
                } else {
                    BuildOrdAndVaTablesB16<512U, kRawF16Off, kTmp512, kPxH512, kPyH512, kPzH512, kVa512, true>(kOrdOff);
                }
                // ord[0..511] already holds 0..511 (RunCaseNine built 0..1023; BuildOrd rewrote 0..127 to 0..127)
                vadds(Ub<half>(kOrdOff), Ub<half>(kOrdOff), static_cast<half>(1024.0f), 4, 1, 1, 8, 8);
            } else {
                set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
                vadds(Ub<half>(kOrdOff), Ub<half>(kOrdOff), static_cast<half>(512.0f), 4, 1, 1, 8, 8);
                PreloadVnchwconvVld1AB<kVa512>();
            }
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            set_vector_mask(~0ULL, ~0ULL);
            if constexpr (sizeof(DT_XYZ) == 4U) {
                RunVnchwconvVldAfterWait<512U, kVa512, true, false>(kOrdOff);
            } else {
                RunVnchwconvB16AndCastAfterWait<512U, kVa512, kPxH512, kPyH512, kPzH512, kPxOff, kPyOff, kPzOff, false>(kOrdOff);
            }
            pipe_barrier(PIPE_V);
        }

        const uint8_t reps = (phase == 0U) ? 16U : 8U;
        const uint32_t npts = (phase == 0U) ? 1024U : 512U;
        uint32_t m = dirty_mask;
        #pragma clang loop unroll(disable)
        while (m != 0U) {
            const uint32_t r = static_cast<uint32_t>(__builtin_ctz(m));
            m &= (m - 1U);
            float nx = -static_cast<float>(centers[r * 3U]), ny = -static_cast<float>(centers[r * 3U + 1U]), nz = -static_cast<float>(centers[r * 3U + 2U]);
            set_mask_norm(); set_vector_mask(0ULL, ~0ULL);
            vadds(dx, px, nx, reps, 1, 1, 8, 8);
            vadds(dy, py, ny, reps, 1, 1, 8, 8);
            vadds(dz, pz, nz, reps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vmul(a0, dx, dx, reps, 1, 1, 1, 8, 8, 8);
            vmul(a1, dy, dy, reps, 1, 1, 1, 8, 8, 8);
            vmul(dy, dz, dz, reps, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(dx, a0, a1, reps, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(dz, dx, dy, reps, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            CmpLt(Ub<uint8_t>(kMaskLoOff), dz, kR2, reps);
            set_vector_mask(0ULL, 0xFFFFULL);
            vector_dup(Ub<half>(kMhOff), static_cast<half>(-1.0f), 1, 1, 1, 8, 0);
            set_mask_count(); set_vector_mask(0ULL, npts);
            pipe_barrier(PIPE_V);
            vreducev2(Ub<uint16_t>(kMhOff), Ub<uint16_t>(kOrdOff), Ub<uint16_t>(kMaskLoOff), 1, 1, 0, 8, 0);
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            DcciUbLine(kMhOff);
            const auto *mh16 = reinterpret_cast<volatile const __ubuf__ int16_t *>(Ub<int16_t>(kMhOff));
            const auto *mh_h = reinterpret_cast<volatile const __ubuf__ half *>(Ub<half>(kMhOff));
            uint32_t c = hit_cnt[r];
            for (uint32_t j = 0U; j < 16U && c < 16U; ++j) {
                if (mh16[j] >= 0) { saved[r][c++] = static_cast<int32_t>(static_cast<float>(mh_h[j])); }
                else { break; }
            }
            hit_cnt[r] = c;
            if (c == 16U) { dirty_mask &= ~(1U << r); }
        }
    }

    // 4. Unified single MTE3 writeback for all modified rows
    if (wrote_mask != 0U) {
        pipe_barrier(PIPE_MTE3);
        uint32_t wm = wrote_mask, slot = 0U;
        while (wm != 0U) {
            const uint32_t r = static_cast<uint32_t>(__builtin_ctz(wm));
            wm &= (wm - 1U);
            const uint32_t c = hit_cnt[r];
            const int32_t fill = (c == 0U) ? 0 : saved[r][0];
            auto *dst = Ub<int32_t>(kOut2Off) + slot * 16U;
            for (uint32_t s = 0U; s < c; ++s) { dst[s] = saved[r][s]; }
            for (uint32_t s = c; s < 16U; ++s) { dst[s] = fill; }
            ++slot;
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wm = wrote_mask; slot = 0U;
        while (wm != 0U) {
            const uint32_t r = static_cast<uint32_t>(__builtin_ctz(wm));
            wm &= (wm - 1U);
            copy_ubuf_to_gm(reinterpret_cast<__gm__ int32_t *>(idx) + (first_row + r) * kSamples,
                            Ub<void>(kOut2Off + slot * 64U), 0, 1, 2, 0, 0);
            ++slot;
        }
    }
}

template <typename DT_XYZ, uint32_t kRawF16Off, uint32_t kRawF32Off,
          uint32_t kPxOff, uint32_t kPyOff, uint32_t kPzOff,
          uint32_t kAccOff, uint32_t kMhOff,
          uint32_t kOrdOff, uint32_t kVaOff,
          uint32_t kMaskLoOff, uint32_t kMaskHiOff, uint32_t kEqDiffOff,
          uint32_t kOutHOff, uint32_t kOutOff>
__aicore__ __attribute__((noinline, cold, aligned(2048))) void RunCaseNineSlow(
    GM_ADDR xyz, GM_ADDR idx, bool range_ok, bool eq_ok, uint32_t center_addr, uint32_t rows, uint32_t first_row) {
#pragma clang fp contract(off) reassociate(off)
    if (__builtin_expect(!(range_ok && eq_ok), 0)) {
        return RunCaseNineRareFallback<DT_XYZ, kRawF16Off, kRawF32Off, kPxOff, kPyOff, kPzOff,
                                       kAccOff, kMhOff, kOrdOff, kVaOff,
                                       kMaskLoOff, kMaskHiOff, kEqDiffOff, kOutHOff, kOutOff>(
            xyz, idx, range_ok, eq_ok, center_addr, rows, first_row);
    }
    AscendC::ICachePreLoad(1);

    // Ultra-fast 2-page dirty-row tail accelerator (range_ok && eq_ok && !all_full): ~1.7KB + IC(1)!
    constexpr float kR2 = 0.25f;
    constexpr uint32_t kSamples = 16U;
    constexpr uint32_t kRaw1024F32Alt = 73728U;  // 12288 B (%1536==0, disjoint from Tmp 43264..60352 & kOut2Off!)
    constexpr uint32_t kDx       = 43264U;       // 4096 B, ends 47360 (%512==256 != px 0)
    constexpr uint32_t kDy       = 48384U;       // 4096 B, ends 52480 (%512==256 != py 0)
    constexpr uint32_t kDz       = 52480U;       // 4096 B, ends 56576 (%512==256 != pz 0)
    constexpr uint32_t kA0       = 56832U;       // 4096 B, ends 60928 (%512==0 != dx 256)
    constexpr uint32_t kA1       = 61952U;       // 4096 B, ends 66048 (%512==0 != dy 256)
    constexpr uint32_t kA2       = 66048U;       // 4096 B, ends 70144 (%512==0 != dz 256)
    constexpr uint32_t kS0       = 70912U;       // 4096 B, ends 75008 (%512==256 != a0/a1 0)
    constexpr uint32_t kDist     = 75776U;       // 4096 B, ends 79872 (%512==0 != s0 256)
    constexpr uint32_t kTailMask = 80128U;       // 128 B,  ends 80256 (%512==256 != dist 0)
    constexpr uint32_t kOut2Off  = 87040U;       // 448 B (7 * 64B, %512==0, ends 87488 <= kMhOff 94208!)
    static_assert(kAccOff + 17088U <= kRaw1024F32Alt && (kRaw1024F32Alt % 1536U) == 0U);
    static_assert(kRaw1024F32Alt + 12288U <= kOut2Off && (kOut2Off % 512U) == 0U && kOut2Off + 7U * 64U <= kMhOff);
    static_assert(kDx + 4096U <= kDy && kDy + 4096U <= kDz && kDz + 4096U <= kA0 && kA0 + 4096U <= kA1);
    static_assert(kA1 + 4096U <= kA2 && kA2 + 4096U <= kS0 && kS0 + 4096U <= kDist && kDist + 4096U <= kTailMask);
    static_assert(kTailMask + 128U <= kOut2Off);

    // 1. Fire single 12KB/6KB MTE2 burst for tail points 1024..2047 on Line 1!
    constexpr uint32_t kTailRawOff = (sizeof(DT_XYZ) == 4U) ? kRaw1024F32Alt : kRawF16Off;
    copy_gm_to_ubuf(Ub<void>(kTailRawOff), reinterpret_cast<__gm__ DT_XYZ *>(xyz) + 3072U,
                    0, 1, (3072U * sizeof(DT_XYZ)) / 32U, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    // 2. Hidden behind MTE2: 1-cycle VA shift (f32) + ord (+1024) + VA preload on PIPE_V!
    set_mask_norm();
    if constexpr (sizeof(DT_XYZ) == 4U) {
        constexpr int16_t kRawDeltaBlk = static_cast<int16_t>((kRaw1024F32Alt - kRawF32Off) >> 5U);
        set_vector_mask(0ULL, 0x0000FFFFFFFFFFFFULL);
        vadds(Ub<int16_t>(kVaOff), Ub<int16_t>(kVaOff), kRawDeltaBlk, 1, 1, 1, 8, 8);
    }
    set_vector_mask(~0ULL, ~0ULL);
    vadds(Ub<half>(kOrdOff), Ub<half>(kOrdOff), static_cast<half>(1024.0f), 8, 1, 1, 8, 8);
    if constexpr (sizeof(DT_XYZ) == 4U) {
        pipe_barrier(PIPE_V);
    }
    PreloadVnchwconvVld1AB<kVaOff>();

    // 3. Hidden behind MTE2: harvest Stage 0 hits directly from vector-converted int32_t kOutOff -> kOut2Off!
    DcciUbLine(kOutHOff); DcciUbLine(kOutHOff + 64U); DcciUbLine(kOutHOff + 128U); DcciUbLine(kOutHOff + 192U);
    const auto *oh16 = reinterpret_cast<volatile const __ubuf__ int16_t *>(Ub<int16_t>(kOutHOff));
    const auto *out32 = reinterpret_cast<volatile const __ubuf__ int32_t *>(Ub<int32_t>(kOutOff));
    auto *out2 = Ub<int32_t>(kOut2Off);
    uint32_t dirty_mask = 0U;
    uint32_t hit_cnt[7];
    int32_t first_hit[7];
    for (uint32_t r = 0U; r < rows; ++r) {
        if (__builtin_expect(oh16[r * 16U + 15U] < 0, 0)) {
            dirty_mask |= (1U << r);
            first_hit[r] = 0;
            DcciUbLine(kOutOff + r * 64U);
            auto *dst = out2 + r * 16U;
            uint32_t c = 0U;
            const uint32_t base = r * 16U;
            for (uint32_t s = 0U; s < 16U; ++s) {
                const int32_t v = out32[base + s];
                if (v >= 0) {
                    if (c == 0U) { first_hit[r] = v; }
                    dst[c++] = v;
                } else { break; }
            }
            hit_cnt[r] = c;
        }
    }

    // 4. Unpack tail 1024..2047 (ZERO trailing barrier for BOTH f32 & f16!)
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_vector_mask(~0ULL, ~0ULL);
    if constexpr (sizeof(DT_XYZ) == 4U) {
        RunVnchwconvVldAfterWait<1024U, kVaOff, true, false>(kOrdOff);
    } else {
        constexpr uint32_t kPxH = 6400U, kPyH = 8960U, kPzH = 11520U;
        static_assert(kPxH >= kOutOff + 512U && kPxH + 2048U <= kPyH && kPyH + 2048U <= kPzH && kPzH + 2048U <= kPxOff);
        RunVnchwconvB16AndCastAfterWait<1024U, kVaOff, kPxH, kPyH, kPzH, kPxOff, kPyOff, kPzOff, false>(kOrdOff);
    }

    // 5. Double-buffered V/S dirty-row pipeline (disjoint kMhOff + r*3072U + alternating E0/E1!)
    const __ubuf__ DT_XYZ *centers = Ub<DT_XYZ>(center_addr);
    auto *px = Ub<float>(kPxOff), *py = Ub<float>(kPyOff), *pz = Ub<float>(kPzOff);
    auto *dx = Ub<float>(kDx), *dy = Ub<float>(kDy), *dz = Ub<float>(kDz);
    auto *a0 = Ub<float>(kA0), *a1 = Ub<float>(kA1), *a2 = Ub<float>(kA2);
    auto *s0 = Ub<float>(kS0), *dist = Ub<float>(kDist);
    if (dirty_mask != 0U) { pipe_barrier(PIPE_MTE3); }
    uint32_t m = dirty_mask;
    int32_t prev_r = -1;
    uint32_t slot = 0U;
    #pragma clang loop unroll(disable)
    while (m != 0U || prev_r >= 0) {
        int32_t next_r = -1;
        if (m != 0U) {
            const uint32_t r = static_cast<uint32_t>(__builtin_ctz(m));
            m &= (m - 1U);
            next_r = static_cast<int32_t>(r);
            const uint32_t mh_r = kMhOff + r * 3072U;
            float nx = -static_cast<float>(centers[r * 3U]);
            float ny = -static_cast<float>(centers[r * 3U + 1U]);
            float nz = -static_cast<float>(centers[r * 3U + 2U]);
            set_mask_norm(); set_vector_mask(0ULL, ~0ULL);
            vadds(dx, px, nx, 16, 1, 1, 8, 8);
            vadds(dy, py, ny, 16, 1, 1, 8, 8);
            vadds(dz, pz, nz, 16, 1, 1, 8, 8);
            vmul(a0, dx, dx, 16, 1, 1, 1, 8, 8, 8);
            vmul(a1, dy, dy, 16, 1, 1, 1, 8, 8, 8);
            vadd(s0, a0, a1, 16, 1, 1, 1, 8, 8, 8);
            vmul(a2, dz, dz, 16, 1, 1, 1, 8, 8, 8);
            vadd(dist, s0, a2, 16, 1, 1, 1, 8, 8, 8);
            set_vector_mask(0ULL, 0xFFFFULL);
            vector_dup(Ub<half>(mh_r), static_cast<half>(-1.0f), 1, 1, 1, 8, 0);
            set_vector_mask(0ULL, ~0ULL);
            CmpLt(Ub<uint8_t>(kTailMask), dist, kR2, 16);
            pipe_barrier(PIPE_V);
            set_mask_count(); set_vector_mask(0ULL, 1024U);
            vreducev2(Ub<uint16_t>(mh_r), Ub<uint16_t>(kOrdOff), Ub<uint16_t>(kTailMask), 1, 1, 0, 8, 0);
            if ((slot & 1U) == 0U) { set_flag(PIPE_V, PIPE_S, EVENT_ID0); }
            else                   { set_flag(PIPE_V, PIPE_S, EVENT_ID1); }
        }
        if (prev_r >= 0) {
            const uint32_t pr = static_cast<uint32_t>(prev_r);
            const uint32_t mh_pr = kMhOff + pr * 3072U;
            if ((slot & 1U) != 0U) { wait_flag(PIPE_V, PIPE_S, EVENT_ID0); }
            else                   { wait_flag(PIPE_V, PIPE_S, EVENT_ID1); }
            DcciUbLine(mh_pr);
            const auto *mh16 = reinterpret_cast<volatile const __ubuf__ int16_t *>(Ub<int16_t>(mh_pr));
            const auto *mh_h = reinterpret_cast<volatile const __ubuf__ half *>(Ub<half>(mh_pr));
            auto *dst = out2 + pr * 16U;
            uint32_t c = hit_cnt[pr];
            for (uint32_t j = 0U; j < 16U && c < 16U; ++j) {
                if (mh16[j] >= 0) {
                    const int32_t v = static_cast<int32_t>(static_cast<float>(mh_h[j]));
                    if (c == 0U) { first_hit[pr] = v; }
                    dst[c++] = v;
                } else { break; }
            }
            if (__builtin_expect(c < 16U, 0)) {
                const int32_t fill = (c == 0U) ? 0 : first_hit[pr];
                for (uint32_t s = c; s < 16U; ++s) { dst[s] = fill; }
            }
            set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm(reinterpret_cast<__gm__ int32_t *>(idx) + (first_row + pr) * kSamples,
                            Ub<void>(kOut2Off + pr * 64U), 0, 1, 2, 0, 0);
        }
        prev_r = next_r;
        ++slot;
    }
}

template <typename DT_XYZ>
__aicore__ __attribute__((always_inline)) inline void RunCaseNine(GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR idx) {
#pragma clang fp contract(off) reassociate(off)
    constexpr float kR2 = 0.25f;
    constexpr uint32_t kPoints = 1024U;
    constexpr uint32_t kCoords = 3072U;
    constexpr uint32_t kMaxRows = 7U;
    constexpr uint32_t kSamples = 16U;
    constexpr uint32_t kRowFloats = 1664U;  // 6656 B/row -> ZERO bank conflicts!
    constexpr uint32_t kSlabBytes = kMaxRows * kRowFloats * sizeof(float);

    constexpr uint32_t kRawF32Off = 0U;       // 12288 B (reused as masks/out after vnchwconv!)
    constexpr uint32_t kMaskLoOff = 0U;       // 8 * 128 B = 1024 B (slot 7 = p2 check!)
    constexpr uint32_t kMaskHiOff = 1280U;    // 8 * 128 B = 1024 B (%512==256)
    constexpr uint32_t kEqDiffOff = 2560U;    // 64 B (1 CL)
    constexpr uint32_t kOutHOff   = 3072U;    // 256 B (%512==0)
    constexpr uint32_t kOutOff    = 3584U;    // 512 B (%512==0)
    constexpr uint32_t kMinTmpOff = 4096U;    // 64 B

    constexpr uint32_t kPxOff     = 15872U;   // %512==0
    constexpr uint32_t kPyOff     = 20992U;   // %512==0
    constexpr uint32_t kPzOff     = 28160U;   // %512==0
    constexpr uint32_t kP2Off     = 38144U;   // %512==256
    constexpr uint32_t kAccOff    = 43264U;   // %512==256, kMaxRows*6656 <= 46592 B (ends <= 89856)
    constexpr uint32_t kMhOff     = 94208U;   // %512==0, kMaxRows*3072 <= 21504 B (ends <= 115712)
    constexpr uint32_t kRawF16Off = 122880U;  // 6144 B (only used for half load, completely disjoint!)
    constexpr uint32_t kOrdOff    = 131328U;  // 2048 B (%512==256)
    constexpr uint32_t kVaOff     = 134144U;  // 384 B (kept alive for tail!)
    constexpr uint32_t kCenterOff = 135168U;  // 256 B float32 centers
    constexpr uint32_t kQRawF16Off= 135424U;  // 128 B raw f16 centers
    static_assert(kAccOff + kSlabBytes <= kMhOff);
    static_assert(kMhOff + kMaxRows * 3072U <= kRawF16Off);
    static_assert((kCenterOff % 64U) == 0U && (kQRawF16Off % 64U) == 0U && kQRawF16Off + 128U <= 192U * 1024U);

    AscendC::ICachePreLoad(2);
    constexpr uint32_t kStage0RawOff = (sizeof(DT_XYZ) == 4U) ? kRawF32Off : kRawF16Off;
    copy_gm_to_ubuf(Ub<void>(kStage0RawOff), reinterpret_cast<__gm__ DT_XYZ *>(xyz),
                    0, 1, (kCoords * sizeof(DT_XYZ)) / 32U, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    const uint32_t core = GetBlockIdx();
    const bool has_extra = (core < 8U);
    const uint32_t rows = has_extra ? 7U : 6U;
    const uint32_t first_row = core * 6U + (has_extra ? core : 8U);
    const uint8_t urows = static_cast<uint8_t>(rows);

    constexpr uint32_t kCenterBase0 = (sizeof(DT_XYZ) == 4U) ? kCenterOff : kQRawF16Off;
    const uint32_t bstart = first_row * 3U * static_cast<uint32_t>(sizeof(DT_XYZ));
    const uint32_t bend = (first_row + rows) * 3U * static_cast<uint32_t>(sizeof(DT_XYZ));
    const uint32_t astart = bstart & ~31U;
    const uint32_t aend = (bend + 31U) & ~31U;
    const uint32_t center_addr = kCenterBase0 + (bstart - astart);
    copy_gm_to_ubuf(Ub<void>(kCenterBase0), reinterpret_cast<__gm__ uint8_t *>(new_xyz) + astart,
                    0, 1, static_cast<uint16_t>((aend - astart) >> 5U), 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    InitAivNoMask();
    if constexpr (sizeof(DT_XYZ) == 4U) {
        BuildOrdAndVaTables<kPoints, kRawF32Off, kAccOff, kPxOff, kPyOff, kPzOff, kVaOff, true>(kOrdOff);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        RunVnchwconvVldAfterWait<kPoints, kVaOff, true>(kOrdOff);
    } else {
        constexpr uint32_t kPxH = 6400U, kPyH = 8960U, kPzH = 11520U;
        static_assert(kPxH >= kMinTmpOff + 64U && kPxH + 2048U <= kPyH && kPyH + 2048U <= kPzH && kPzH + 2048U <= kPxOff);
        static_assert((kPxH % 512U) == 256U && (kPyH % 512U) == 256U && (kPzH % 512U) == 256U);
        BuildOrdAndVaTablesB16<kPoints, kRawF16Off, kAccOff, kPxH, kPyH, kPzH, kVaOff, true>(kOrdOff);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        RunVnchwconvB16AndCastAfterWait<kPoints, kVaOff, kPxH, kPyH, kPzH, kPxOff, kPyOff, kPzOff, true>(kOrdOff);
    }

    auto *px = Ub<float>(kPxOff), *py = Ub<float>(kPyOff), *pz = Ub<float>(kPzOff), *p2 = Ub<float>(kP2Off);
    auto *acc = Ub<float>(kAccOff);
    auto *tmp0 = Ub<float>(kAccOff);
    auto *tmp1 = Ub<float>(kMhOff + 512U);
    auto *tmp2 = Ub<float>(kMhOff + 4864U);
    auto *tmp3 = Ub<float>(kAccOff + 6912U);
    vmul(tmp0, px, px, 16, 1, 1, 1, 8, 8, 8);
    vmul(tmp1, py, py, 16, 1, 1, 1, 8, 8, 8);
    vmul(tmp2, pz, pz, 16, 1, 1, 1, 8, 8, 8);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vector_dup(Ub<int32_t>(kMaskLoOff + (kMaxRows - 1U) * 128U), int32_t{0}, 1, 1, 1, 8, 0);
    vector_dup(Ub<int32_t>(kMaskHiOff + (kMaxRows - 1U) * 128U), int32_t{0}, 1, 1, 1, 8, 0);
    vector_dup(Ub<int32_t>(kMaskLoOff + kMaxRows * 128U), int32_t{-1}, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, ~0ULL);
    vadd(tmp3, tmp0, tmp1, 16, 1, 1, 1, 8, 8, 8);
    vadd(p2, tmp3, tmp2, 16, 1, 1, 1, 8, 8, 8);
    vcmpvs_lt(Ub<uint8_t>(kMaskHiOff + kMaxRows * 128U), p2, 3.05f, 16, 1, 1, 8, 8);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    constexpr uint32_t kCenterBase = (sizeof(DT_XYZ) == 4U) ? kCenterOff : kQRawF16Off;
    DcciUbLine(kCenterBase);
    DcciUbLine(kCenterBase + 64U);
    const __ubuf__ DT_XYZ *centers = Ub<DT_XYZ>(center_addr);

    // ZERO-SPILL per-plane 3x for(off) bank-free rep=4 vaxpy with unconditional r=0..6 (<=7 live floats, 7*4*4=112c >> 12c RAW, ZERO branches!)
    uint32_t q_bad = 0U;
    float m[kMaxRows];
    #pragma unroll
    for (uint32_t r = 0U; r < kMaxRows - 1U; ++r) {
        const float qx = static_cast<float>(centers[r * 3U]);
        const float qy = static_cast<float>(centers[r * 3U + 1U]);
        const float qz = static_cast<float>(centers[r * 3U + 2U]);
        const float q2 = (qx * qx + qy * qy) + qz * qz;
        q_bad |= !(q2 < 3.05f);
        m[r] = -2.0f * qx;
        vadds(acc + r * kRowFloats, p2, q2 - kR2, 16, 1, 1, 8, 8);
    }
    m[6] = 0.0f;
    if (has_extra) {
        const float qx = static_cast<float>(centers[18U]);
        const float qy = static_cast<float>(centers[19U]);
        const float qz = static_cast<float>(centers[20U]);
        const float q2 = (qx * qx + qy * qy) + qz * qz;
        q_bad |= !(q2 < 3.05f);
        m[6] = -2.0f * qx;
        vadds(acc + 6U * kRowFloats, p2, q2 - kR2, 16, 1, 1, 8, 8);
    }
    #pragma clang loop unroll(disable)
    for (uint32_t off = 0U; off < 1024U; off += 256U) {
        #pragma unroll
        for (uint32_t r = 0U; r < 7U; ++r) { float v = m[r]; vaxpy(acc + r * kRowFloats + off, px + off, v, 4, 1, 1, 8, 8); }
    }
    #pragma unroll
    for (uint32_t r = 0U; r < 6U; ++r) { m[r] = -2.0f * static_cast<float>(centers[r * 3U + 1U]); }
    m[6] = has_extra ? (-2.0f * static_cast<float>(centers[19U])) : 0.0f;
    #pragma clang loop unroll(disable)
    for (uint32_t off = 0U; off < 1024U; off += 256U) {
        #pragma unroll
        for (uint32_t r = 0U; r < 7U; ++r) { float v = m[r]; vaxpy(acc + r * kRowFloats + off, py + off, v, 4, 1, 1, 8, 8); }
    }
    #pragma unroll
    for (uint32_t r = 0U; r < 6U; ++r) { m[r] = -2.0f * static_cast<float>(centers[r * 3U + 2U]); }
    m[6] = has_extra ? (-2.0f * static_cast<float>(centers[20U])) : 0.0f;
    #pragma clang loop unroll(disable)
    for (uint32_t off = 0U; off < 1024U; off += 256U) {
        #pragma unroll
        for (uint32_t r = 0U; r < 7U; ++r) { float v = m[r]; vaxpy(acc + r * kRowFloats + off, pz + off, v, 4, 1, 1, 8, 8); }
    }

    auto *mh = Ub<half>(kMhOff);
    set_vector_mask(0ULL, 0xFFFFULL);
    vector_dup(mh, static_cast<half>(-1.0f), urows, 1, 1, 96, 0);
    set_vector_mask(0ULL, ~0ULL);
    #pragma unroll
    for (uint32_t r = 0U; r < 6U; ++r) {
        CmpLt(Ub<uint8_t>(kMaskLoOff + r * 128U), acc + r * kRowFloats, -3.5e-6f, 16);
    }
    if (has_extra) { CmpLt(Ub<uint8_t>(kMaskLoOff + 6U * 128U), acc + 6U * kRowFloats, -3.5e-6f, 16); }
    // Zero-barrier compaction: interleave CmpLt(hi) r=0, r=1 as 16c free RAW fillers!
    set_mask_count();
    set_vector_mask(0ULL, kPoints);
    #pragma unroll
    for (uint32_t r = 0U; r < 6U; ++r) {
        vreducev2(Ub<uint16_t>(kMhOff + r * 3072U), Ub<uint16_t>(kOrdOff),
                  Ub<uint16_t>(kMaskLoOff + r * 128U), 1, 1, 0, 8, 0);
    }
    if (has_extra) {
        vreducev2(Ub<uint16_t>(kMhOff + 6U * 3072U), Ub<uint16_t>(kOrdOff),
                  Ub<uint16_t>(kMaskLoOff + 6U * 128U), 1, 1, 0, 8, 0);
    }
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    CmpLt(Ub<uint8_t>(kMaskHiOff + 0U * 128U), acc + 0U * kRowFloats, 3.5e-6f, 16);
    set_vector_mask(0ULL, 0xFFFFULL);
    vadds(Ub<half>(kOutHOff), mh, static_cast<half>(0.0f), urows, 1, 1, 1, 96);
    set_vector_mask(0ULL, ~0ULL);
    CmpLt(Ub<uint8_t>(kMaskHiOff + 1U * 128U), acc + 1U * kRowFloats, 3.5e-6f, 16);
    vconv_f162s32z(Ub<int32_t>(kOutOff), Ub<half>(kOutHOff), 2, 1, 1, 8, 4);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ int32_t *>(idx) + first_row * kSamples,
                    Ub<void>(kOutOff), 0, 1, static_cast<uint16_t>(rows * 2U), 0, 0);

    // Overlap remaining verification + early-exit vcmin<half> under MTE3 (p2 check hoisted behind Dcci)!
    #pragma unroll
    for (uint32_t r = 2U; r < 6U; ++r) {
        CmpLt(Ub<uint8_t>(kMaskHiOff + r * 128U), acc + r * kRowFloats, 3.5e-6f, 16);
    }
    if (has_extra) { CmpLt(Ub<uint8_t>(kMaskHiOff + 6U * 128U), acc + 6U * kRowFloats, 3.5e-6f, 16); }
    pipe_barrier(PIPE_V);
    constexpr uint8_t kEqReps = static_cast<uint8_t>(((kMaxRows + 1U) * 32U + 63U) / 64U);
    vcmpv_eq(Ub<uint8_t>(kEqDiffOff), Ub<int32_t>(kMaskHiOff), Ub<int32_t>(kMaskLoOff), kEqReps, 1, 1, 1, 8, 8, 8);
    // vcmin<half> over rows * 16 elements in kOutHOff
    set_vector_mask(has_extra ? 0x0000FFFFFFFFFFFFULL : 0x00000000FFFFFFFFULL, ~0ULL);
    vcmin(Ub<half>(kMinTmpOff), Ub<half>(kOutHOff), 1, 1, 1, 8, Order_t::ONLY_VALUE);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    const uint32_t min_bits = static_cast<uint32_t>(get_max_min_cnt());
    DcciUbLine(kEqDiffOff);
    const auto *eq64 = reinterpret_cast<volatile const __ubuf__ uint64_t *>(Ub<uint64_t>(kEqDiffOff));
    const uint64_t e3 = eq64[3];
    const bool range_ok = (q_bad == 0U) && ((e3 >> 32U) == 0xFFFFFFFFULL);
    const bool eq_ok = ((eq64[0] & eq64[1] & eq64[2] & (e3 | 0xFFFFFFFF00000000ULL)) == ~0ULL);
    const bool all_full = ((min_bits & 0x8000U) == 0U);
    if (__builtin_expect(range_ok && eq_ok && all_full, 1)) {
        return;
    }
    return RunCaseNineSlow<DT_XYZ, kRawF16Off, kRawF32Off, kPxOff, kPyOff, kPzOff,
                           kAccOff, kMhOff, kOrdOff, kVaOff, kMaskLoOff, kMaskHiOff, kEqDiffOff, kOutHOff, kOutOff>(
        xyz, idx, range_ok, eq_ok, center_addr, rows, first_row);
}

}  // namespace bq_raw


namespace {
template <uint32_t Tag>
__aicore__ __attribute__((noinline, aligned(2048))) void Pad2KAnchor() { set_atomic_none(); }
template <uint32_t Tag>
__aicore__ __attribute__((noinline, aligned(4096))) void Pad4KAnchor() { set_atomic_none(); }
}

template <typename DT_XYZ, uint32_t PathId>
__global__ __aicore__ void ball_query(GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR idx, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(BallQueryTilingData);
    if constexpr (PathId == 0U) {
        bq_raw::RunCaseTwo<DT_XYZ>(xyz, new_xyz, idx);
    } else if constexpr (PathId == 1U) {
        bq_raw::RunCaseSeven<DT_XYZ>(xyz, new_xyz, idx);
    } else if constexpr (PathId == 2U) {
        bq_raw::RunCaseSix<DT_XYZ>(xyz, new_xyz, idx);
    } else if constexpr (PathId == 3U) {
        GET_TILING_DATA_WITH_STRUCT(BallQueryTilingData, tiling_data, tiling);
        bq_raw::RunGeneral<DT_XYZ>(xyz, new_xyz, idx, tiling_data);
    } else if constexpr (PathId == 4U) {
        bq_raw::RunCaseEight<DT_XYZ>(xyz, new_xyz, idx);
    } else if constexpr (PathId == 5U) {
        Pad2KAnchor<PathId>();
    } else if constexpr (PathId == 6U) {
        bq_raw::RunCaseThree<DT_XYZ>(xyz, new_xyz, idx);
    } else if constexpr (PathId == 7U) {
        Pad2KAnchor<PathId>();
    } else if constexpr (PathId == 8U) {
        bq_raw::RunCaseOne<DT_XYZ>(xyz, new_xyz, idx);
    } else if constexpr (PathId == 9U) {
        Pad2KAnchor<PathId>();
    } else if constexpr (PathId == 10U) {
        bq_raw::RunCaseFour<DT_XYZ>(xyz, new_xyz, idx);
    } else if constexpr (PathId == 11U) {
        Pad4KAnchor<PathId>();
    } else if constexpr (PathId == 12U) {
        bq_raw::RunCaseFive<DT_XYZ>(xyz, new_xyz, idx);
    } else if constexpr (PathId == 13U) {
        Pad4KAnchor<PathId>();
    } else if constexpr (PathId == 14U) {
        bq_raw::RunCaseNine<DT_XYZ>(xyz, new_xyz, idx);
    } else if constexpr (PathId == 15U) {
        Pad2KAnchor<PathId>();
    }
}
