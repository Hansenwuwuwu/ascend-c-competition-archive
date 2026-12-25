// Zero-Radius Output Fill Kernel (FP32 / FP16)
#ifndef RADIUS_ZERO_R_H
#define RADIUS_ZERO_R_H

#include "kernel_operator.h"

using namespace AscendC;

__aicore__ inline void RunZeroRadiusFill(
    __gm__ int64_t *outRow0,
    __gm__ int64_t *outRow1,
    uint64_t E,
    uint32_t bid,
    uint32_t numCores)
{
    if (bid >= numCores || E == 0ULL) return;

    // Partition E in 4-element (32B) blocks so adjacent cores never share a 32B cache line.
    const uint64_t nBlk  = (E + 3ULL) >> 2;
    const uint64_t baseB = nBlk / static_cast<uint64_t>(numCores);
    const uint64_t remB  = nBlk - baseB * static_cast<uint64_t>(numCores);
    const uint64_t b0    = static_cast<uint64_t>(bid) * baseB +
                           ((static_cast<uint64_t>(bid) < remB) ? static_cast<uint64_t>(bid) : remB);
    const uint64_t b1    = b0 + baseB + ((static_cast<uint64_t>(bid) < remB) ? 1ULL : 0ULL);
    const uint64_t s0    = b0 << 2;
    const uint64_t s1    = ((b1 << 2) < E) ? (b1 << 2) : E;
    if (s0 >= s1) return;

    const uint64_t cnt = s1 - s0;
    constexpr uint64_t CHUNK = 2048ULL; // 16 KB (2048 int64 = 4096 int32 = 64 repeats)
    __ubuf__ int32_t *neg32 = reinterpret_cast<__ubuf__ int32_t *>(0);
    __ubuf__ int64_t *neg64 = reinterpret_cast<__ubuf__ int64_t *>(0);

    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(neg32, static_cast<int32_t>(-1), 64, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    for (uint64_t off = 0ULL; off < cnt; off += CHUNK) {
        const uint64_t rem = cnt - off;
        const uint64_t c   = (rem < CHUNK) ? rem : CHUNK;
        if ((c & 3ULL) == 0ULL) {
            const uint16_t blks = static_cast<uint16_t>(c >> 2);
            copy_ubuf_to_gm(outRow0 + s0 + off, neg64, 0, 1, blks, 0, 0);
            copy_ubuf_to_gm(outRow1 + s0 + off, neg64, 0, 1, blks, 0, 0);
        } else {
            const uint32_t bytes = static_cast<uint32_t>(c * 8ULL);
            copy_ubuf_to_gm_align_b8(outRow0 + s0 + off, neg64, 0, 1, bytes, 0, 0, 0, 0);
            copy_ubuf_to_gm_align_b8(outRow1 + s0 + off, neg64, 0, 1, bytes, 0, 0, 0, 0);
        }
    }
}

#endif // RADIUS_ZERO_R_H
