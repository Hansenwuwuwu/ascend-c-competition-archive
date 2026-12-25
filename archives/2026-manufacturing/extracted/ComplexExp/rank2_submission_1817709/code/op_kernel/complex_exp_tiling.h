#pragma once

#include <cstdint>

constexpr uint32_t kComplexExpTileElements = 2944;
constexpr uint32_t kComplexExpWideTileElements = 3072;
constexpr uint32_t kComplexExpExtendedTileElements = 3328;
constexpr uint32_t kRealExpTileElements = 8192;
constexpr uint32_t kRealExpSingleTileElements = 4096;
constexpr uint32_t kRealExpWideHalfTileElements = 14336;
constexpr uint32_t kRealExpMidPrefetchHalfTileElements = 12288;
constexpr uint32_t kRealExpPrefetchHalfTileElements = 22528;

constexpr uint32_t kRealSingletonKey = 0;
constexpr uint32_t kRealNinetyOneKey = 1;
constexpr uint32_t kRealSingleTileKey = 2;
constexpr uint32_t kFloatMediumStaticKey = 3;
constexpr uint32_t kFloatGroupedRingKey = 4;
constexpr uint32_t kHalfUniformTileKey = 6;
constexpr uint32_t kFloatSingleWideTileKey = 7;
constexpr uint32_t kRealDefaultKey = 16;
constexpr uint32_t kRealShortAlignedKey = 17;
constexpr uint32_t kHalfEightMiBKey = 18;
constexpr uint32_t kHalfGroupedRingKey = 19;
constexpr uint32_t kHalfHalfMiBKey = 20;
constexpr uint32_t kHalfTwoMiBKey = 21;
constexpr uint32_t kHalfMediumStaticKey = 22;
constexpr uint32_t kFloatSingleTailKey = 23;
constexpr uint32_t kFloatOneMiBKey = 24;
constexpr uint32_t kFloatFourMiBKey = 25;
constexpr uint32_t kFloatSixteenMiBKey = 26;
constexpr uint32_t kComplexTwoMiBKey = 8;
constexpr uint32_t kComplexEightMiBKey = 9;
constexpr uint32_t kComplexThirtyTwoMiBKey = 10;

constexpr uint64_t kRealNinetyOneElements = 91ULL;
constexpr uint32_t kHalfShortAlignedElements = 40960;
constexpr uint32_t kFloatShortAlignedElements = 32768;
constexpr uint32_t kRealShortAlignedBlocks = 8;
constexpr uint32_t kComplexExpDmaAlignment = 512;
constexpr uint32_t kRealExpDmaAlignment = 128;
constexpr uint32_t kHalfCopyBlockElements = 32 / sizeof(uint16_t);
constexpr uint32_t kFloatCopyBlockElements = 32 / sizeof(float);

// 20-core 2-group (10 lanes/group) 8-slot static-UB rings for large FP16 & FP32 tensors.
constexpr uint32_t kHalfGroupedRingBlocks = 20;
constexpr uint32_t kHalfGroupedRingGroupCores = 10;
constexpr uint32_t kHalfGroupedRingTile = 8192;
constexpr uint32_t kHalfEightMiBTile = 8192;
constexpr uint32_t kFloatGroupedRingTile = 4096;
constexpr uint32_t kHalfGroupedRingSlots = 8;
constexpr uint32_t kHalfGroupedRingWindow = 6;
constexpr uint64_t kHalfEightMiBElements = 2048ULL * 2048ULL;
constexpr uint64_t kHalfGroupedRingMinElements = 1400000ULL;
constexpr uint64_t kFloatMediumStaticMinElements = 20ULL * kRealExpTileElements + 1ULL;
constexpr uint64_t kFloatMediumStaticMaxElements = 524288ULL;
constexpr uint64_t kFloatGroupedRingMinElements = kFloatMediumStaticMaxElements + 1ULL;
constexpr uint64_t kRealRingL2DisableBytes = 16ULL * 1024ULL * 1024ULL;
static_assert(kHalfGroupedRingBlocks % kHalfGroupedRingGroupCores == 0);
static_assert(kHalfGroupedRingSlots == 8 && kHalfGroupedRingWindow < kHalfGroupedRingSlots);
static_assert(kHalfGroupedRingSlots * kHalfGroupedRingTile * sizeof(uint16_t) <= 192 * 1024);
static_assert(kHalfGroupedRingSlots * kFloatGroupedRingTile * sizeof(float) <= 192 * 1024);

// Full-UB static-pipelined native FP16 paths for 512 KiB (Case 3), 2 MiB (Case 4), and medium [81921..1399999] band.
constexpr uint64_t kHalfHalfMiBElements = 512ULL * 512ULL;
constexpr uint64_t kHalfTwoMiBElements = 1024ULL * 1024ULL;
constexpr uint64_t kFloatOneMiBElements = 512ULL * 512ULL;
constexpr uint64_t kFloatFourMiBElements = 1024ULL * 1024ULL;
constexpr uint64_t kFloatSixteenMiBElements = 2048ULL * 2048ULL;
constexpr uint64_t kComplexTwoMiBElements = 512ULL * 512ULL;
constexpr uint64_t kComplexEightMiBElements = 1024ULL * 1024ULL;
constexpr uint64_t kComplexThirtyTwoMiBElements = 2048ULL * 2048ULL;
constexpr uint64_t kHalfMediumStaticMinElements = 20ULL * kRealExpSingleTileElements + 1ULL;
constexpr uint64_t kHalfMediumStaticMaxElements = kHalfGroupedRingMinElements - 1ULL;
constexpr uint64_t kHalfMediumStaticSplitElements = 524288ULL;
constexpr uint32_t kHalfHalfMiBBlocks = 20;
constexpr uint32_t kHalfTwoMiBBlocks = 20;
constexpr uint32_t kHalfMediumSmallBlocks = 16;
constexpr uint32_t kHalfMediumLargeBlocks = 20;
static_assert(kHalfMediumStaticMinElements == 81921ULL && kHalfMediumStaticMaxElements == 1399999ULL);

struct ComplexExpTilingData {
    uint64_t length;
    uint32_t groupsPerCore;
    uint32_t extraGroups;
};
