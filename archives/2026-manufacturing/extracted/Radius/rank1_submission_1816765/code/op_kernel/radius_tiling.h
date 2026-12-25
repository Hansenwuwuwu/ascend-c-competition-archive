// Tiling结构体定义的头文件
#pragma once

#include <cstddef>
#include <cstdint>

enum RadiusMode : uint32_t {
    MODE_GENERAL = 0,
    MODE_EMPTY_FILL = 1,
    MODE_SMALL_D2 = 2,
    MODE_SMALL_D3 = 3,
    MODE_SMALL_GENERIC_D2 = 4,
    MODE_SMALL_GENERIC_D3 = 5,
    MODE_RESIDENT_D2 = 6,
    MODE_BRICK_D2 = 7,
    MODE_BRICK_D3 = 8,
    MODE_WIDE_D3 = 9,
    MODE_NSPLIT_D2 = 10,
    MODE_NSPLIT_D3 = 11,
    MODE_EARLY_D3 = 12,
    MODE_ZSLAB_3D = 13,
    MODE_BRICK_D3_SELF8 = 14,
    MODE_CERT_D2 = 15,
    MODE_SMALL_D3_LOCAL = 16,
    MODE_BATCH_BRICK = 17,
    MODE_COOP_WIDE_D3 = 19,
    MODE_MB3D_B24 = 21,
    MODE_PULL_FP16_D3 = 24,
    MODE_PRODHALO_WIDE_D3 = 25,
    MODE_PULL_WIDE_D3 = 28,
};

constexpr uint32_t RADIUS_SLAB_CORES = 40;
constexpr uint32_t RADIUS_Z_SLABS = 8;
constexpr uint32_t RADIUS_SLAB_INPUT_PER_CORE = 2560;
constexpr uint32_t RADIUS_SLAB_QUERY_CAP = 640;
constexpr uint32_t RADIUS_SLAB_HIT_CAP = 4608;

// Brick kernels keep only the shared geometry and launch parameters in their local state.
struct RadiusGeometry {
    int64_t n;
    int64_t m;
    int64_t d;
    int64_t rx;
    int64_t ry;
    int64_t max_num_neighbors;
    float r;
    float r2;
    uint32_t ignore_same_index;
    uint32_t used_cores;
};

struct RadiusTilingData : RadiusGeometry {
    union {
        uint32_t slab_chunk;
        uint32_t staged_grid;
        uint32_t singleton_mode;
    };
};

constexpr int RADIUS_CERT_GRID = 32;
constexpr int RADIUS_CERT_PREFIX = 1664;
constexpr int RADIUS_CERT_PAGE = 16;
constexpr int RADIUS_CERT_QUERIES = 256;
constexpr int RADIUS_CERT_CELLS = RADIUS_CERT_GRID * RADIUS_CERT_GRID;
// Expanded squared-radius tolerances must stay above the 910B FP32 flush threshold.
constexpr float RADIUS_CERT_MIN_R2 = 1.175495e-32f;
constexpr int RADIUS_CERT_BYTES =
    RADIUS_CERT_CELLS * (RADIUS_CERT_PAGE * sizeof(int16_t) + RADIUS_CERT_PAGE * sizeof(int16_t)) + 1280;

struct RadiusCertLookup {
    uint32_t words[3][256];
    int32_t ramp64[64];
    float halfGrid[32];
    int16_t seq128[128];
};
struct RadiusCertTiling {
    RadiusTilingData data;
    alignas(32) RadiusCertLookup firstFour;
};
static_assert(sizeof(RadiusCertLookup) % 32 == 0);

static_assert(sizeof(RadiusGeometry) == 64 && sizeof(RadiusTilingData) == 72);

constexpr int RADIUS_EARLY_DX = 4;
constexpr int RADIUS_EARLY_DY = 3;
constexpr int RADIUS_EARLY_DZ = 2;
constexpr int RADIUS_EARLY_BRICKS = RADIUS_EARLY_DX * RADIUS_EARLY_DY * RADIUS_EARLY_DZ;
constexpr int RADIUS_EARLY_TILE = 2048;
constexpr int RADIUS_EARLY_RGB_WORDS = 3 * RADIUS_EARLY_TILE / 32 + 16;
constexpr int RADIUS_EARLY_LANES = 256;

// Geometry-independent SIMD lane and permutation tables for short 3D query groups.
struct RadiusEarlyTilingData {
    RadiusTilingData data;
    alignas(32) uint32_t rgb[RADIUS_EARLY_RGB_WORDS];
    int32_t lanes[RADIUS_EARLY_LANES];
    uint32_t merge[32 * 32];
};

// Compact scalar thresholds for resident multi-batch 3D queries (fits in 80 B, zero MTE2 tiling read).
constexpr uint32_t RADIUS_MB3D_RGB_WORDS = 400; // 12800 bits >= 4096*3 + 512 phase offset
struct RadiusMB3DTilingData {
    RadiusTilingData data;
    uint16_t r2LoBits;
    uint16_t r2HiBits;
    uint32_t pad;
};
static_assert(sizeof(RadiusMB3DTilingData) == 80);
static_assert(sizeof(RadiusMB3DTilingData) <= sizeof(RadiusEarlyTilingData));

struct RadiusPullFP16TilingData {
    RadiusTilingData data;
    uint16_t r2LoBits;
    uint16_t r2HiBits;
    uint32_t pad;
};
static_assert(sizeof(RadiusPullFP16TilingData) == 80);
static_assert(sizeof(RadiusPullFP16TilingData) <= sizeof(RadiusEarlyTilingData));

// Leave room in the 191 KiB UB for query waves, their masks and both output rows.
constexpr uint32_t RadiusResidentLimit(uint32_t d) { return d == 2 ? 8192 : 5504; }

constexpr uint32_t RADIUS_SMALL_QUERIES = 64;
constexpr uint32_t RADIUS_SHORT_WIDTH = 320;
constexpr uint32_t RADIUS_SHORT_ROWS = 16;
constexpr uint32_t RADIUS_SHORT_K = 16;
constexpr uint32_t RADIUS_SHORT_X_PREFIX = RADIUS_SHORT_WIDTH - 64;
constexpr uint32_t RADIUS_SMALL_PLANE = 5376; // 3 planes fit in 252 vector repeats.

constexpr uint32_t RADIUS_SMALL_D3_PLANE = 7 * 1024;

// One cache line contains all scalar parameters for a resident small problem.
struct RadiusSmallTilingData {
    uint32_t n, m;
    uint16_t k, width, rx, ry;
    uint16_t base, extra, max_queries, ignore_same_index;
    float r2;
};

// Three 32-byte-aligned views of one period-three RGB mask and a 256-lane index seed serve all D3 inputs.
constexpr uint32_t RADIUS_RGB_WORDS = 3 * 1024 / 32 + 16;
constexpr uint32_t RADIUS_SMALL_LANES = 256;
struct RadiusSmallLookupTilingData {
    RadiusSmallTilingData data;
    uint32_t pad;
    uint32_t rgb[RADIUS_RGB_WORDS];
    int32_t lanes[RADIUS_SMALL_LANES];
};

static_assert(offsetof(RadiusSmallLookupTilingData, rgb) == 32);
static_assert(offsetof(RadiusSmallLookupTilingData, lanes) == 32 + RADIUS_RGB_WORDS * sizeof(uint32_t));
static_assert(sizeof(RadiusEarlyTilingData) >= sizeof(RadiusCertTiling));
static_assert(sizeof(RadiusEarlyTilingData) >= sizeof(RadiusSmallLookupTilingData));

struct RadiusEmptyTilingData {
    uint32_t slots;
    uint32_t per_core;
};
