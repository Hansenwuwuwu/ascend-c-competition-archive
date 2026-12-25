#pragma once

#include <cstddef>
#include <cstdint>

struct ComplexExpTilingData {
    uint64_t readBypassOffset;
    uint64_t length;
};

static_assert(sizeof(ComplexExpTilingData) == 16, "Keep the fallback tiling ABI");
static_assert(offsetof(ComplexExpTilingData, readBypassOffset) == 0);

enum KernelPath : uint32_t {
    kFb0 = 0,
    kFloatMed64kTo256k = 1,
    kFloatMed256kTo1M = 2,
    kFloatLargeDualVectorRelease = 3,
    kComplex64SingletonNoTiling = 4,
    kComplex64ShortNoTiling = 5,
    kHalfWhole512RotatingOutput = 6,
    kC64MedB28 = 7,
    kC64MedB29 = 8,
    kHalfSingletonNoTiling = 9,
    kHalfShortNoTiling = 10,
    kC64LargeDualVectorRelease = 11,
    kFloatSingletonNoTiling = 12,
    kFloatShortNoTiling = 13,
    kHalfMatrixRotatingOutput = 14,
    kHalfLargeDualVectorRelease = 15,
};

constexpr uint32_t kHalfMed64kWorkers = 20;
constexpr uint32_t kHalfMed256kWorkers = 20;
constexpr uint32_t kHalfLargeWorkers = 20;

constexpr uint32_t kFloatMed64kWorkers = 20;
constexpr uint32_t kFloatMed256kWorkers = 20;
constexpr uint32_t kFloatMedRequiredUb = 184320U;

constexpr uint32_t kC64LargeWorkers = 40;
constexpr uint32_t kC64LargeRequiredUb = 195328U;
constexpr uint64_t kC64LargeMinLength = 1048577ULL;
constexpr uint64_t kC64LargeMaxLength = 4194304ULL;


// Bucket 18: FP32 2D, 1M < length <= 4M, length % 64 == 0 (KERNEL_PATH = 3).
constexpr uint32_t kFloatLargeMinElements = 1048576U;
constexpr uint32_t kFloatLargeMaxElements = 4194304U;
constexpr uint32_t kFloatLargeWorkers = 20;
constexpr bool kFloatLargeStriped = false;
constexpr bool kFloatLargeBlockStore = true;
constexpr bool kFloatLargeSplitTwo = false;
constexpr uint32_t kFloatLargeRingDepth = 4;
constexpr uint32_t kFloatLargeSubRepeats = 124;  // 31 KiB odd-1KiB tile: In0/1 in S0, In2/3 in S1, Out0/1 in S2 (+256B BG1)
constexpr uint32_t kFloatLargeSubElems = kFloatLargeSubRepeats * 64U;
constexpr uint32_t kFloatLargeTripleElems = kFloatLargeSubElems;
constexpr uint32_t kFloatLargeSubBytes = kFloatLargeSubElems * sizeof(float);  // 31,744 B
constexpr uint32_t kFloatLargeTripleBytes = kFloatLargeSubBytes;
constexpr uint32_t kFloatLargeOut0Ub = 131328U;  // S2 + 256 B (BG1)
constexpr uint32_t kFloatLargeOut1Ub = kFloatLargeOut0Ub + kFloatLargeSubBytes;  // 163,072 B (BG1)
constexpr uint32_t kFloatLargeRequiredUb = kFloatLargeOut1Ub + kFloatLargeSubBytes;  // 194,816 B
static_assert(kFloatLargeWorkers >= 1 && kFloatLargeWorkers <= 40);
static_assert(kFloatLargeSubRepeats >= 1 && kFloatLargeSubRepeats <= 255);
static_assert(kFloatLargeSubBytes % 512U == 0 && kFloatLargeRequiredUb <= 195584U);
