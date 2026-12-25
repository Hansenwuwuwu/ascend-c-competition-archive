#pragma once

#include <cstdint>

struct BallQueryTilingData {
    // Bytes 0..7: single 64-bit L1D-cached GM load yields exact radius (lo32) + packedMeta (hi32)!
    float radius;           // 0..3
    uint32_t packedMeta;    // 4..7: queries[0..11] | baseRows[12..17] | extraRows[18..23] | kLog2[24..27] | batchMode[28..31]
    float radiusSquared;    // 8..11 (used by DynamicBallQuery fallback)
    uint32_t queries;       // 12..15
    uint32_t batchCount;    // 16..19
    uint32_t cpb;           // 20..23
    uint32_t kSamples;      // 24..27
    uint32_t flags;         // 28..31
    // Generic DynamicBallQuery fallback fields (unchanged bytes 32..87)
    uint64_t rows;          // 32..39
    uint64_t dynQueries;    // 40..47
    uint64_t points;        // 48..55
    uint64_t samples;       // 56..63
    uint64_t groupsPerCore; // 64..71
    uint32_t extraGroups;   // 72..75
    uint32_t coresPerBatch; // 76..79
    uint32_t rowsPerGroup;  // 80..83
    uint32_t pad;           // 84..87
};
