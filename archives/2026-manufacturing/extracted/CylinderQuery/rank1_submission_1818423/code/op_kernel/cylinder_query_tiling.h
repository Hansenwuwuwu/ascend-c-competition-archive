#pragma once

#include <cstdint>

enum CylinderKernelMode : uint32_t {
    kModeSmall16x16  = 0U,
    kModeSmall32x4   = 1U,
    kModeSingleRow1K = 2U,
    kModeSmall64x8   = 3U,
    kModeWave512     = 4U,
    kModeWave1024    = 5U,
    kModePruned2K    = 6U,
    kModePrefix2K    = 7U,
    kModeSmall128x8  = 8U,
    kModeStream      = 9U,
};

struct CylinderKernelProfile {
    bool singleBatch;
    uint32_t points;
    uint32_t queries;
    uint32_t samples;
    uint32_t rows;
    uint32_t workers;
    uint32_t stride;
    float radius;
    float halfHeight;
};

constexpr CylinderKernelProfile kCylinderProfiles[] = {
    {true,  16U,   4U,   16U,  4U,  1U, 1U, 0.10f, 0.10f},
    {true,  32U,   4U,   4U,   4U,  1U, 1U, 0.20f, 0.20f},
    {true,  1024U, 8U,   16U,  1U, 10U, 1U, 0.40f, 0.50f},
    {true,  64U,   8U,   8U,   4U,  2U, 2U, 0.25f, 0.30f},
    {false, 512U,  64U,  32U,  7U, 10U, 1U, 0.50f, 0.60f},
    {false, 1024U, 128U, 64U, 13U, 10U, 1U, 0.60f, 0.80f},
    {false, 2048U, 64U,  32U, 64U,  1U, 2U, 0.10f, 0.10f},
    {true,  2048U, 128U, 16U,  7U, 20U, 1U, 0.50f, 0.70f},
    {true,  128U,  32U,  8U,   4U, 10U, 1U, 0.30f, 0.40f},
};
static_assert(sizeof(kCylinderProfiles) / sizeof(kCylinderProfiles[0]) == kModeStream);

struct CylinderQueryLimits {
    float radiusSq;
    float hmin;
    float hmax;
};

struct CylinderQueryTilingData {
    CylinderQueryLimits limits;
    uint32_t numPoints;
    uint64_t rowShape;
};
static_assert(sizeof(CylinderQueryTilingData) == 24);

constexpr uint32_t kCylinderShapeBits = 54U;
constexpr uint64_t kCylinderShapeMask = (uint64_t{1} << kCylinderShapeBits) - 1U;

#if defined(__CCE_AICORE__)
__aicore__
#endif
constexpr uint32_t CylinderQueryRowAlignment(uint32_t nsample) {

    return (nsample & 7U) == 0U ? 1U : (nsample & 3U) == 0U ? 2U : (nsample & 1U) == 0U ? 4U : 8U;
}
