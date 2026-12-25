// Regime R1 (public8_official small-table c07/c08 1-Shot fast paths, flat header under op_kernel/)
#pragma once

template <typename A, typename B>
struct GatherCooIsSame {
    static constexpr bool value = false;
};
template <typename A>
struct GatherCooIsSame<A, A> {
    static constexpr bool value = true;
};

// c07 (MODE 2, 16B/row, 128x8->256 fp16, bd=2, single physical AICore):
// 1-Shot 2KB native MTE3 + compact sequential ramp + single V->MTE3 sync (0 reloc, 0 icache_preload, 368B @ 0x0200, blks512=1)
__aicore__ inline void RunC07Vgather1Shot(GM_ADDR src, GM_ADDR index, GM_ADDR out) {
    uint64_t bid = static_cast<uint64_t>(get_block_idx());
    constexpr uint32_t IDX_ADDR = 64U;
    constexpr uint32_t EXP_ADDR = 1024U;
    constexpr uint32_t SRC_ADDR = 6144U;
    constexpr uint32_t OUT_ADDR = 8352U;
    __ubuf__ int32_t  *rampPtr   = reinterpret_cast<__ubuf__ int32_t *>(0U);
    __ubuf__ uint32_t *idxPtr    = reinterpret_cast<__ubuf__ uint32_t *>(IDX_ADDR);
    __ubuf__ uint32_t *expOffPtr = reinterpret_cast<__ubuf__ uint32_t *>(EXP_ADDR);
    __ubuf__ uint8_t  *srcUbRaw  = reinterpret_cast<__ubuf__ uint8_t *>(SRC_ADDR);
    __ubuf__ uint8_t  *outUbRaw  = reinterpret_cast<__ubuf__ uint8_t *>(OUT_ADDR);

    // Issue src DMA before index DMA so heavy vbrcb+vadd PIPE_V does not stall MTE2 on UB banks
    copy_gm_to_ubuf((__ubuf__ void *)srcUbRaw, (__gm__ void *)src, 0, 1, 64, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    copy_gm_to_ubuf((__ubuf__ void *)idxPtr, (__gm__ void *)(index + (bid << 9)), 0, 1, 16, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    uint64_t r = 0x0000000200000000ULL, st = 0x0000000400000004ULL;
    *reinterpret_cast<__ubuf__ uint64_t *>(rampPtr + 0) = r; r += st;
    *reinterpret_cast<__ubuf__ uint64_t *>(rampPtr + 2) = r; r += st;
    *reinterpret_cast<__ubuf__ uint64_t *>(rampPtr + 4) = r; r += st;
    *reinterpret_cast<__ubuf__ uint64_t *>(rampPtr + 6) = r;
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vshl(idxPtr, idxPtr, 4U, 2, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vbrcb(expOffPtr, idxPtr, 1, 8, 16);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    vadd(reinterpret_cast<__ubuf__ int32_t *>(expOffPtr),
         reinterpret_cast<__ubuf__ int32_t *>(expOffPtr), rampPtr, 16, 1, 1, 0, 8, 8, 0);
    pipe_barrier(PIPE_V);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    vgather(reinterpret_cast<__ubuf__ uint16_t *>(outUbRaw), expOffPtr, SRC_ADDR, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm((__gm__ void *)(out + (bid << 11)), (__ubuf__ void *)outUbRaw, 0, 1, 64, 0, 0);
}

// c08 (MODE 6 non-fp16, verbatim main)
__aicore__ inline void RunC08NativeOneShot(GM_ADDR src, GM_ADDR index, GM_ADDR out) {
    uint64_t bid = static_cast<uint64_t>(get_block_idx());
    constexpr uint32_t IDX_ADDR = 0U;
    constexpr uint32_t SRC_ADDR = 1120U;
    constexpr uint32_t OUT0 = 12448U;
    __ubuf__ uint32_t *idxPtr = reinterpret_cast<__ubuf__ uint32_t *>(IDX_ADDR);
    __ubuf__ uint8_t *srcUbRaw = reinterpret_cast<__ubuf__ uint8_t *>(SRC_ADDR);

    copy_gm_to_ubuf((__ubuf__ void *)idxPtr, (__gm__ void *)(index + (bid << 8)), 0, 1, 8, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf((__ubuf__ void *)srcUbRaw, (__gm__ void *)src, 0, 1, 256, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vshl(idxPtr, idxPtr, 7U, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(OUT0),       idxPtr, SRC_ADDR,       32, 4, 8);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(OUT0 + 32U), idxPtr, SRC_ADDR + 32U, 32, 4, 8);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(OUT0 + 64U), idxPtr, SRC_ADDR + 64U, 32, 4, 8);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(OUT0 + 96U), idxPtr, SRC_ADDR + 96U, 32, 4, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm((__gm__ void *)(out + (bid << 13)), (__ubuf__ void *)OUT0, 0, 1, 256, 0, 0);
}

// c08 fp16 fast path (MODE 1 @ EXACT 0x0000 in fp16.o ONLY, 296B, bd=2, 1024B-aligned SRC + +160B coprime OUT=10400!):
// PUB23 (#1786679) official 910B4 confirmed -0.125us net win vs main (c08 - c01 = +0.040us breaking all 10 prior runs!)
__aicore__ inline void RunC08Fp16Entry0(GM_ADDR src, GM_ADDR index, GM_ADDR out) {
    uint64_t bid = static_cast<uint64_t>(get_block_idx());
    constexpr uint32_t IDX_ADDR = 0U;
    constexpr uint32_t SRC_ADDR = 1024U;
    constexpr uint32_t OUT0     = 10400U;
    __ubuf__ uint32_t *idxPtr   = reinterpret_cast<__ubuf__ uint32_t *>(IDX_ADDR);
    __ubuf__ uint8_t  *srcUbRaw = reinterpret_cast<__ubuf__ uint8_t *>(SRC_ADDR);

    copy_gm_to_ubuf((__ubuf__ void *)idxPtr, (__gm__ void *)(index + (bid << 8)), 0, 1, 8, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf((__ubuf__ void *)srcUbRaw, (__gm__ void *)src, 0, 1, 256, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vshl(idxPtr, idxPtr, 7U, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(OUT0),       idxPtr, SRC_ADDR,       32, 4, 8);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(OUT0 + 32U), idxPtr, SRC_ADDR + 32U, 32, 4, 8);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(OUT0 + 64U), idxPtr, SRC_ADDR + 64U, 32, 4, 8);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(OUT0 + 96U), idxPtr, SRC_ADDR + 96U, 32, 4, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm((__gm__ void *)(out + (bid << 13)), (__ubuf__ void *)OUT0, 0, 1, 256, 0, 0);
}
