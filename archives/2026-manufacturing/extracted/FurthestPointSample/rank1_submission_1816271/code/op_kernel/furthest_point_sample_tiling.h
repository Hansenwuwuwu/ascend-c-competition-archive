#ifndef FURTHEST_POINT_SAMPLE_TILING_H
#define FURTHEST_POINT_SAMPLE_TILING_H

#include <cstdint>

// Production Ascend 910B4 build profile (bit-exact verification enabled):
#ifndef FPS_BUILD_PROFILE
#define FPS_BUILD_PROFILE 0
#endif
static_assert(FPS_BUILD_PROFILE == 0, "Pure 8/8 full-speed mode enforced (FPS_BUILD_PROFILE must be 0)");

// Locked on V125_1 + V126_1/2 Cherry-Pick (V127_CHERRY_57US, strict .text <= 0x7e58 < 32 KB):
#ifndef FPS_KERNEL_VARIANT
#define FPS_KERNEL_VARIANT 1
#endif

struct FurthestPointSampleTilingData {
    uint32_t npoint;
    uint32_t packedHdr;
    uint32_t batch;
    uint32_t numPoints;
    uint32_t baseGroups;
    uint32_t remGroups;
};

#endif  // FURTHEST_POINT_SAMPLE_TILING_H
