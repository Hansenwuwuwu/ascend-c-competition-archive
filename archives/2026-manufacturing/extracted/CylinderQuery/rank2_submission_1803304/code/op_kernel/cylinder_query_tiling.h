// Tiling结构体定义（精确 40B POD，前 32B 热字段 100% 同处首个 32B Scalar D-Cache Sector + bit30 Host预计算均分快路）
#pragma once

#if defined(__AICORE__) && !defined(K_MAX_SHAPE_DIM)
#define K_MAX_SHAPE_DIM 0
#endif

#include <cstdint>

#ifndef CQ_R44_VARIANT
#define CQ_R44_VARIANT 0
#endif

#ifndef CQ_R49_VARIANT
#define CQ_R49_VARIANT 0
#endif

#ifndef CQ_R50_VARIANT
#define CQ_R50_VARIANT 0
#endif

constexpr uint32_t CQ_HDR_SUBNORMAL_RAD_BIT = (1U << 31U);
constexpr uint32_t CQ_HDR_HUGE_OFFSET_BIT   = (1U << 29U);

enum CylinderQuerySchMode : uint32_t {
    CQ_SCH_FALLBACK        = 0U,
    CQ_SCH_MICRO_16        = 1U,   // P2: (1, 16, 4, 16), BD=1 -> Cycle-0 MTE2 + MTE2-shadowed tiling prefetch
    CQ_SCH_MICRO_32        = 2U,   // P7: (1, 32, 4, 4),  BD=1 -> Cycle-0 MTE2 + MTE2-shadowed tiling prefetch
    CQ_SCH_MICRO_64        = 3U,   // P1: (1, 64, 8, 8),  BD=4 -> Cycle-0 MTE2 + MTE2-shadowed tiling prefetch (IC=0)
    CQ_SCH_SMALL_128       = 4U,   // P8: (1, 128, M, K)  -> Cycle-0 Dual-Event xyz MTE2!
    CQ_SCH_FULL_512        = 5U,   // P3: (2, 512, M, K)  -> Cycle-0 Pre-Tiling xyz MTE2!
    CQ_SCH_FULL_1024       = 6U,   // P5: (2, 1024, M, K) -> Cycle-0 Pre-Tiling xyz MTE2!
    CQ_SCH_PRECHECK_2048   = 7U,   // P6: (<=2, 2048, M, K), r<=0.25 -> Cycle-0 24KB xyz MTE2!
    CQ_SCH_FULL_1024_LE4   = 8U,   // P4: (1, 1024, M, K), maxCoreM<=2 -> Cycle-0 12KB xyz MTE2!
    CQ_SCH_FULL_2048       = 9U,   // Case9 & G8: (B, 2048, M, K<=256), routed via SCH_KEY=0 fastHdr
    CQ_SCH_SMALL_GEN       = 10U,  // General N<=128 (incl. B>1 N=128), routed via SCH_KEY=0 fastHdr
    CQ_SCH_FULL_256        = 11U,  // G2: N==256, maxCoreM<=16, routed via SCH_KEY=0 fastHdr
    CQ_SCH_FULL_512_MULTI  = 12U,  // G7 & B!=2 N==512: MAX_SLOT_M=8 via SCH_KEY=0 fastHdr (0 extra .text bytes!)
    CQ_SCH_FULL_1024_M64   = 13U   // G5 & B!=2 N==1024: MAX_SLOT_M=4 LARGE_M64=true via SCH_KEY=0 fastHdr (0 extra .text bytes!)
};

struct CylinderQueryTilingData {
    uint32_t fastHdr;     // +0B: [3:0]=mode, [7:4]=B-1, [12:8]=cpb, [21:13]=M-1, [27:22]=K/4-1, [29:28]=qShift, [30]=homogSlice
    uint32_t packedSlice; // +4B: (recipCpb16 << 16) | (remG << 8) | baseG_or_homogM [paired single-LDP with fastHdr!]
    float radiusSq;       // +8B: exact radius * radius
    float hmin;           // +12B
    float hmax;           // +16B
    uint32_t numPoints;   // +20B
    uint32_t packedCore;  // +24B: (qAlign << 24) | (remG << 16) | (coresPerBatch << 8) | usedCoreNum
    uint32_t batch;       // +28B: [End of first 32B Scalar D-Cache sector!]
    uint32_t numQueries;  // +32B: Fallback only
    uint32_t nsample;     // +36B: Fallback only
};
