// Regime small-table Entry-0 / Page-0 ultra-compact 1-Shot kernels (flat header under op_kernel/)
#pragma once

// Ultra-compact generic 64B/row UB-resident 2-pass vgatherb 1-Shot for 1B-element Entry-0 (addr=0x0000, <=296B, <=5 I-Cache lines):
//   - Covers any 64B/row table with src_bytes <= 61440B (M <= 960), E in [16..512], E % 16 == 0, bd in {1, 2}.
//   - Single 64-bit GM tiling load (pk = tp->packedSmall: [31:0] = srcDmaCfg, [63:32] = idxDmaCfg, [63:48] = eBlk = eCount >> 3)
//     keeps scalar GM stalls minimal (1 load) while pre-packed DMA + shared vgatherb config keeps code <= 288B (<=5 I-Cache lines),
//     paired with 1024B-aligned SRC_ADDR and +160B coprime 16-bit OUT_ADDR (0xF4A0).
__aicore__ inline void RunUb64BInt8Entry0(GM_ADDR src, GM_ADDR index, GM_ADDR out, const __gm__ GatherCooTilingData *tp) {
    const uint64_t pk = tp->packedSmall;
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    const uint64_t idxCfg = pk >> 32;
    const uint64_t srcCfg = static_cast<uint32_t>(pk);
    const uint64_t eBlk = pk >> 48;
    const uint64_t coreBlk = static_cast<uint64_t>(get_block_idx()) * eBlk;

    constexpr uint32_t IDX_ADDR = 0U;
    constexpr uint32_t SRC_ADDR = 1024U;
    constexpr uint32_t OUT_ADDR = 62624U;  // 61*1024 + 160 (0xF4A0: 16-bit imm + +160B UB bank coprime, covers src <= 60KB)

    __ubuf__ uint32_t *const idxPtr = reinterpret_cast<__ubuf__ uint32_t *>(IDX_ADDR);
    copy_gm_to_ubuf((__ubuf__ void *)idxPtr, (__gm__ void *)(index + (coreBlk << 5)), idxCfg);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf((__ubuf__ void *)SRC_ADDR, (__gm__ void *)src, srcCfg);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vshl(idxPtr, idxPtr, 6U, 4, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    const uint64_t vg0Cfg = (eBlk << 56) | 0x0000021000000400ULL;
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(OUT_ADDR),       idxPtr, vg0Cfg);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(OUT_ADDR + 32U), idxPtr, vg0Cfg + 32ULL);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm((__gm__ void *)(out + (coreBlk << 9)), (__ubuf__ void *)OUT_ADDR, (eBlk << 20) | 0x10ULL);
}

// Ultra-compact generic 8B/row UB-resident 1-Shot for 1B-element Page-0 MODE 2 (addr=0x0200, ~372B, blks512=1, <=6 I-Cache lines):
//   - Covers any 8B/row table with src_bytes <= 131072B (32B-aligned), E in [64..512], E % 64 == 0, bd in {1, 2}.
//   - Single 64-bit GM tiling load (pk = tp->packedSmall: [31:0] = srcDmaCfg, [63:32] = idxDmaCfg, [63:48] = eBlk = eCount >> 3).
//   - Norm-mode vreducev2(pattern=3 -> 2x broadcast) + masked odd-lane vadds(+4) + native 32-bit vgather<uint32_t>:
//     eliminates set_mask_count/set_mask_norm transitions, scalar ramp stores, and PIPE_S->PIPE_V sync, while pairing
//     1024B-aligned SRC_ADDR with +160B coprime OUT_ADDR (12*1024 + 160).
__aicore__ inline void RunUb8BInt8Page0(GM_ADDR src, GM_ADDR index, GM_ADDR out, const __gm__ GatherCooTilingData *tp) {
    const uint64_t pk = tp->packedSmall;
    const uint64_t idxCfg = pk >> 32;
    const uint64_t srcCfg = static_cast<uint32_t>(pk);
    const uint64_t eBlk = pk >> 48;
    const uint64_t coreBlk = static_cast<uint64_t>(get_block_idx()) * eBlk;

    constexpr uint32_t IDX_ADDR = 0U;
    constexpr uint32_t EXP_ADDR = 1024U;
    constexpr uint32_t TMP_ADDR = 3072U;
    constexpr uint32_t OUT_ADDR = 12448U;   // 12*1024 + 160 (+160B UB bank coprime, covers <=256 rows = 2KB)
    constexpr uint32_t SRC_ADDR = 15360U;   // 15*1024 (1024B-aligned, covers src <= 128KB)

    __ubuf__ uint32_t *const idxPtr = reinterpret_cast<__ubuf__ uint32_t *>(IDX_ADDR);
    __ubuf__ uint32_t *const expPtr = reinterpret_cast<__ubuf__ uint32_t *>(EXP_ADDR);
    __ubuf__ uint32_t *const tmpPtr = reinterpret_cast<__ubuf__ uint32_t *>(TMP_ADDR);

    // Issue src DMA before index DMA so heavy vbrcb+vreducev2+vadds PIPE_V does not stall MTE2 on UB banks
    copy_gm_to_ubuf((__ubuf__ void *)SRC_ADDR, (__gm__ void *)src, srcCfg);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    copy_gm_to_ubuf((__ubuf__ void *)idxPtr, (__gm__ void *)(index + (coreBlk << 5)), idxCfg);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    const uint8_t rptE = static_cast<uint8_t>(eBlk);
    const uint8_t rptQ = static_cast<uint8_t>(eBlk >> 2);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vshl(idxPtr, idxPtr, 3U, 4, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vbrcb(tmpPtr, idxPtr, 1, 8, rptE);
    pipe_barrier(PIPE_V);
    vreducev2(expPtr, tmpPtr, tmpPtr, rptE, 1, 3, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xAAAAAAAAAAAAAAAAULL);
    vadds(reinterpret_cast<__ubuf__ int32_t *>(expPtr),
          reinterpret_cast<__ubuf__ int32_t *>(expPtr), 4, rptQ, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(OUT_ADDR), expPtr, (eBlk << 54) | (8ULL << 32) | SRC_ADDR);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm((__gm__ void *)(out + (coreBlk << 6)), (__ubuf__ void *)OUT_ADDR, (eBlk << 17) | 0x10ULL);
}
