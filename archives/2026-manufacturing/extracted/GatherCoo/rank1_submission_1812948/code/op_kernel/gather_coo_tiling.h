// Tiling结构体定义的头文件（W10：严格48B单缓存线 opParaSize=56，彻底清除已弃用 smallOffsetRamp 48B 冗余！）
#pragma once

#include <cstdint>

struct GatherCooTilingData {
    uint64_t packedSmall;   // 小表(M1/M2/M6/M10): [15:0]=M, [31:16]=ePerCore, [43:32]=rowBytes, [47:44]=rowShift, [55:48]=usedCores
                            // c04(M5):            [11:0]=upc, [19:12]=rem, [27:20]=ru, [47:28]=E
    uint32_t M;
    uint32_t E;
    uint32_t unitsPerCore;
    uint32_t remUnits;
    uint32_t rowBytes;
    uint32_t rowStrideBytes;
    uint32_t rowUnit;
    uint32_t idxChunk;
    uint32_t maxBatch;
    uint32_t packedMeta;    // [7:0]=usedCores, [15:8]=ringNum, [23:16]=rowShift, [31:24]=flags
};
static_assert(sizeof(GatherCooTilingData) == 48);
