// Tiling struct definition for RandomWalk v6 (exact 64 bytes = 1 cacheline)
#pragma once

#include <cstdint>

struct RandomWalkTilingData {
    int64_t numNodes;        // 0..7   N = rowptr.size() - 1
    int64_t numEdges;        // 8..15  E = col.size() (may be 0)
    uint64_t invPBits;       // 16..23 exact IEEE 754 binary64 bits of 1.0 / double(p)
    uint64_t invQBits;       // 24..31 exact IEEE 754 binary64 bits of 1.0 / double(q)
    uint32_t batchSize;      // 32..35 B = seed.size()
    uint32_t walkLength;     // 36..39 walk_length in [1, 64]
    uint32_t flags;          // 40..43 bit0: UB_FULL_GRAPH; bit1: UB_ROWPTR_ONLY; bit2: GM_BITSET;
                             //        bit3: LPT_BALANCE; bit4: Q_IS_ONE; bit5: DYADIC_WEIGHTS
    uint32_t gmBitsetWords;  // 44..47 per-core uint32_t words in GM bitset workspace (multiple of 128 => 512B aligned)
    uint32_t intWP;          // 48..51 exact dyadic integer weight for x == prev (when RW_FLAG_DYADIC_WEIGHTS)
    uint32_t intW1;          // 52..55 exact dyadic integer weight for x in N(prev) (when RW_FLAG_DYADIC_WEIGHTS)
    uint32_t intWQ;          // 56..59 exact dyadic integer weight for otherwise (when RW_FLAG_DYADIC_WEIGHTS)
    uint32_t reserved;       // 60..63 pad to exact 64 bytes
};

static_assert(sizeof(RandomWalkTilingData) == 64, "RandomWalkTilingData must be exact 64 bytes");
