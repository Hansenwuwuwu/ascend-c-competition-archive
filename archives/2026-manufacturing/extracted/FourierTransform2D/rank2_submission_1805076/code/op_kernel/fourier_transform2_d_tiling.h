// Shape-only metadata is prepared once by Host and copied into per-core UB.
#pragma once
#include <cstdint>

enum FourierGeometry : uint32_t {
    FG_MAX_LEN, FG_COLUMN_STRIDE, FG_ROW_FLOATS, FG_PLANE_FLOATS,
    FG_SCALAR_UB_FLOATS, FG_SCALAR_UB_BYTES, FG_SCALAR_ROW_BASE,
    FG_SCALAR_COL_BASE, FG_SCALAR_PLAN_BASE,
    FG_TW_OFFSET, FG_TW_BYTES,
    FG_SCALAR_ROW_OFFSET, FG_SCALAR_ROW_BYTES,
    FG_SCALAR_COL_OFFSET, FG_SCALAR_COL_BYTES,
    FG_ROW_CHUNK, FG_ROW_CHUNKS, FG_ROW_GM_STRIDE,
    FG_ROW_INDEX_OFFSET, FG_ROW_INDEX_BYTES, FG_ROW_RESIDUE_OFFSET,
    FG_COL_CHUNK, FG_COL_CHUNKS, FG_COL_GM_STRIDE,
    FG_COL_INDEX_OFFSET, FG_COL_INDEX_BYTES, FG_COL_RESIDUE_OFFSET,
    FG_ROW_PACK_OFFSET, FG_COL_PACK_OFFSET, FG_PACK_BYTES,
    FG_ROW_OUTPUT_COUNT, FG_ROW_GATHER_PART, FG_ROW_GATHER_FLOATS,
    FG_COL_OUTPUT_COUNT, FG_COL_GATHER_PART, FG_COL_GATHER_FLOATS,
    FG_COL_FULL_CHUNKS, FG_COL_TAIL_COUNT, FG_COL_OUTPUT_STEP,
    FG_ROW_OUTPUT_BYTES, FG_COL_OUTPUT_GM_STRIDE,
    FG_VECTOR_UB_FLOATS, FG_VECTOR_UB_BYTES,
    FG_VECTOR_RE_BASE, FG_VECTOR_IM_BASE, FG_VECTOR_TW_BASE,
    FG_VECTOR_INDEX_BASE, FG_VECTOR_RESIDUE_BASE,
    FG_VECTOR_PACK_BASE, FG_VECTOR_PLAN_BASE, FG_SCALAR_TW_BASE,
    FG_ROW_PACK_BYTES, FG_ROW_OUTPUT_FLOATS,
    FG_PRECISION_ROW_GROUP, FG_PRECISION_COL_GROUP,
    FG_PRECISION_PATTERN_OFFSET, FG_PRECISION_PATTERN_BYTES, FG_PRECISION_CACHE_COEFF,
    FG_NOCOMP_COLUMN_CACHE,
    FG_SMALL_SPLITS, FG_SMALL_BATCH_GROUP, FG_SMALL_TASKS,
    FG_COUNT
};
constexpr uint32_t kFourierGeometryWords = 64;
constexpr uint32_t kFourierMetadataWords = 22064;
constexpr uint32_t kFourierMetadataOffsetWords = 8 + kFourierGeometryWords;
constexpr uint32_t kSquare32TwiddleSeedWords = 192U;
// Two packed axis planes with 128-byte padding between rows and between 4-point groups.
constexpr uint32_t kSquare32InputRowWords = 96U;
constexpr uint32_t kSquare32InputGroupWords = 4U*kSquare32InputRowWords+32U;
constexpr uint32_t kSquare32InputWords = 8U*kSquare32InputGroupWords;
constexpr uint32_t kSquare32AxisScratchWords = 5120U;
constexpr uint32_t kSquare32AxisUbWords =
    4096U+2U*kSquare32InputWords+kSquare32AxisScratchWords+1536U+kSquare32TwiddleSeedWords;
static_assert(FG_COUNT <= kFourierGeometryWords, "geometry header capacity");

constexpr uint32_t kWholeBatchLogicalRows = 64U;
constexpr uint32_t kWholeBatchSplit = 4U;
constexpr uint32_t kWholeBatchRows = kWholeBatchLogicalRows/kWholeBatchSplit;
constexpr uint32_t kSquareFrequencyRows = 128U;
constexpr uint32_t kSquareFrequencySplit = kSquareFrequencyRows/kWholeBatchRows;
constexpr uint32_t kWholeBatchCols = 128U;
constexpr uint32_t kWholeBatchPoints = kWholeBatchRows*kWholeBatchCols;
constexpr uint32_t kWholeBatchWords = 2U*kWholeBatchPoints;
constexpr uint32_t kWholeBatchInputPitch = 2U*kWholeBatchCols+8U;
constexpr uint32_t kWholeBatchInputWords = kWholeBatchLogicalRows*kWholeBatchInputPitch;
// A TransDataTo5HD repeat unpacks four complex columns across sixteen rows.
constexpr uint32_t kWholeBatchGroups = kWholeBatchCols/4U;
constexpr uint32_t kWholeBatchGroupBlocks = 4U*kWholeBatchRows*sizeof(float)/32U;
constexpr uint32_t kWholeBatchSeedOffsetBases = kWholeBatchGroupBlocks;
constexpr uint32_t kWholeBatchRowTwiddle = 8U*kWholeBatchGroups;
constexpr uint32_t kWholeBatchColumnTwiddle = kWholeBatchRowTwiddle+2U*8U*(8U+16U+32U+64U);
constexpr uint32_t kWholeBatchFoldTwiddle = kWholeBatchColumnTwiddle+2U*16U*3U*4U;
constexpr uint32_t kWholeBatchFoldWords = 2U*16U*kWholeBatchRows;
constexpr uint32_t kWholeBatchSeedRowTwiddle = kWholeBatchSeedOffsetBases+kWholeBatchGroups;
constexpr uint32_t kWholeBatchSeedColumnTwiddle = kWholeBatchSeedRowTwiddle+2U*(8U+16U+32U+64U);
constexpr uint32_t kWholeBatchSeedFold = kWholeBatchSeedColumnTwiddle+2U*3U*4U;
constexpr uint32_t kWholeBatchFoldSeedWords = 2U*kWholeBatchRows;
constexpr uint32_t kSquarePhaseSeedWords = kWholeBatchSeedFold-kWholeBatchSeedColumnTwiddle+
    kWholeBatchFoldSeedWords;
static_assert(kSquarePhaseSeedWords%8U==0U &&
    kSquareFrequencySplit*kSquarePhaseSeedWords<=kFourierMetadataWords,
    "square column seed packet must be aligned and fit tiling");
constexpr uint32_t kWholeBatchSeedWords = kWholeBatchSeedFold+(kWholeBatchSplit-1U)*kWholeBatchFoldSeedWords;
constexpr uint32_t kSquareAddressWords = 16U;
constexpr uint32_t kSquareAddressTableWords = 11U*kSquareAddressWords;
constexpr uint32_t kSquarePacketWords = kSquareAddressTableWords+kSquarePhaseSeedWords;
static_assert(kSquarePacketWords%8U==0U &&
    kSquarePacketWords*kSquareFrequencySplit<=kFourierMetadataWords,"square DMA packet capacity");
constexpr uint32_t kSquareFoldedHalfGap = 64U;
constexpr uint32_t kSquareSlabWords = 32U*kWholeBatchInputPitch;       // 8448 (EVEN)
constexpr uint32_t kSquareSlabHi = kSquareSlabWords+64U;               // 8512 (ODD)
constexpr uint32_t kSquareHalfWords = 2U*kSquareSlabWords+128U;        // 17024 (EVEN)
constexpr uint32_t kSquareSkewInputWords = 2U*kSquareHalfWords;        // 34048 (EVEN)
constexpr uint32_t kSquareOddFoldReal = kSquareSlabHi+64U;             // 8576 (EVEN)
constexpr uint32_t kSquareColRowPitch = kWholeBatchCols+64U;           // 192 (ODD!)
constexpr uint32_t kSquareColPlane = kWholeBatchRows*kSquareColRowPitch; // 3072 (EVEN)
constexpr uint32_t kSquareColImagStart = kSquareColPlane+64U;          // 3136 (ODD!)
constexpr uint32_t kSquareColBufWords = kSquareColImagStart+kSquareColPlane+64U; // 6272 (EVEN)
constexpr uint32_t kWhole64SlabHi = 16U*kWholeBatchInputPitch+64U;     // 4288 (ODD!)
constexpr uint32_t kSquareOddPairPitch = 2U*kWholeBatchPoints+64U;
constexpr uint32_t kSquareOddPartnerGap = 128U;
constexpr uint32_t kSquareDirectPrefixWords = 2U*3U*8U;
constexpr uint32_t kSquareDirectMergeWords = 2U*3U*(kWholeBatchCols/4U);
constexpr uint32_t kSquareDirectRowWords = kSquareDirectPrefixWords+kSquareDirectMergeWords+
    kSquareDirectMergeWords/2U;
constexpr uint32_t kSquareDirectPacketWords = kSquarePacketWords+kSquareDirectRowWords;
static_assert(kSquareOddFoldReal+kSquareOddPairPitch+2U*kWholeBatchPoints+kSquareOddPartnerGap<=
    kSquareHalfWords,"both odd input branches fit in each skewed retired half");
constexpr uint32_t kSquareFoldMetadataWords = kSquareFrequencySplit*kSquareDirectPacketWords;
constexpr uint32_t kWhole64DirectMetadataWords = kWholeBatchSplit*kSquareDirectPacketWords;
static_assert(kSquareDirectPacketWords%8U==0U && kSquareFoldMetadataWords<=kFourierMetadataWords,
    "square batched fold packet fits the tiling");
constexpr uint32_t kWholeBatchExpandedWords = kWholeBatchFoldTwiddle+kWholeBatchFoldWords;
constexpr uint32_t kWholeBatchUbWords = kWholeBatchInputWords+kWholeBatchWords+kWholeBatchPoints+
    kWholeBatchExpandedWords+kWholeBatchSeedWords+96U+8U*96U;
static_assert(kWholeBatchColumnTwiddle==8U*(kWholeBatchSeedColumnTwiddle-kWholeBatchSeedOffsetBases),
    "block permutation and row twiddles must expand by eight");
static_assert(kWholeBatchFoldTwiddle-kWholeBatchColumnTwiddle==16U*(kWholeBatchSeedFold-kWholeBatchSeedColumnTwiddle),
    "column twiddles must expand by sixteen");
static_assert(kWholeBatchFoldWords==16U*kWholeBatchFoldSeedWords && kWholeBatchSeedWords%8U==0U,
    "fold coefficients and DMA length must be aligned");
static_assert(kWholeBatchUbWords*sizeof(float) <= 192U*1024U, "whole batch exceeds UB");

struct FourierTransform2DTilingData {
    uint32_t batch;
    uint32_t rows;
    uint32_t cols;
    uint32_t logRows;
    uint32_t logCols;
    uint32_t inverse;
    uint32_t blocks;
    float invScale;
    uint32_t geometry[kFourierGeometryWords];
    uint32_t metadata[kFourierMetadataWords];
};
static_assert(__builtin_offsetof(FourierTransform2DTilingData, metadata) == 288, "metadata ABI offset");
static_assert(sizeof(FourierTransform2DTilingData) == 88544, "metadata ABI size");

struct FourierTransform2DTilingHeader {
    uint32_t batch;
    uint32_t rows;
    uint32_t cols;
    uint32_t logRows;
    uint32_t logCols;
    uint32_t inverse;
    uint32_t blocks;
    float invScale;
    uint32_t geometry[kFourierGeometryWords];
};
static_assert(sizeof(FourierTransform2DTilingHeader) == kFourierMetadataOffsetWords * sizeof(uint32_t),
    "tiling header must match the raw metadata offset");
#define FOURIER_ASSERT_HEADER_FIELD(field) \
    static_assert(__builtin_offsetof(FourierTransform2DTilingHeader, field) == \
        __builtin_offsetof(FourierTransform2DTilingData, field), "tiling header ABI: " #field)
FOURIER_ASSERT_HEADER_FIELD(batch);
FOURIER_ASSERT_HEADER_FIELD(rows);
FOURIER_ASSERT_HEADER_FIELD(cols);
FOURIER_ASSERT_HEADER_FIELD(logRows);
FOURIER_ASSERT_HEADER_FIELD(logCols);
FOURIER_ASSERT_HEADER_FIELD(inverse);
FOURIER_ASSERT_HEADER_FIELD(blocks);
FOURIER_ASSERT_HEADER_FIELD(invScale);
FOURIER_ASSERT_HEADER_FIELD(geometry);
#undef FOURIER_ASSERT_HEADER_FIELD

// Geometry and blocking are known at the entry for these small-plane tiles.
constexpr uint32_t kSmallSingle8x8Path=12U,kSmall4x16TilePath=13U;

constexpr uint32_t kSmall4x16PairPath=14U;

constexpr uint32_t kCase8Native8x8x8Path = 15U;
constexpr uint32_t kSmallSingle2x2Path = 16U;

// Native N=8x32, M=1x512 (8x8x8) V6: zero-PreStage3 + 4-buffer W512/W64 + 0%-cflt W64 + out-of-place Muls + cyclic publish.
constexpr uint32_t kN8W512Words = 896U;     // 2 x 448 floats (cr, ci; q0=1..7, u0=0..63)
constexpr uint32_t kN8W64Words = 128U;      // 2 x 64 floats (cr, ci; 56 active + 8 pad each for ODD parity)
constexpr uint32_t kN8W256CoreWords = 16U;  // 2 x 8 floats per consumer core a (7 active + 1 pad each)
constexpr uint32_t kN8W32Words = 336U;      // 2 x 21*8 floats (Brcb -> 21*64 W32 Cr/Ci)
constexpr uint32_t kN8W512Offset = 0U;
constexpr uint32_t kN8W64Offset = kN8W512Offset + kN8W512Words;
constexpr uint32_t kN8W32Offset = kN8W64Offset + kN8W64Words;
constexpr uint32_t kN8AxisVaOffset = kN8W32Offset + kN8W32Words;
constexpr uint32_t kN8AxisVaWords = 96U;
constexpr uint32_t kN8W256Offset = kN8AxisVaOffset + kN8AxisVaWords;
constexpr uint32_t kN8MetadataWords = kN8W256Offset + 32U * kN8W256CoreWords;
static_assert(kN8MetadataWords <= kFourierMetadataWords, "native 8x8x8 metadata fits tiling");

constexpr uint32_t kBatch16Fold128InvPath = 17U;

constexpr uint32_t kH2_8x256x256Path = 21U;
constexpr uint32_t kH2W256SeedWords = 896U; // 2 x (7 * 32 * 2) floats for Brcb x8 -> 16 rows
constexpr uint32_t kH2W32SeedWords = 112U;  // 2 x (7 * 4 * 2) floats for Brcb x8 -> 16 rows
constexpr uint32_t kH2VaOffsetWords = kH2W256SeedWords + kH2W32SeedWords;
constexpr uint32_t kH2VaWords       = 22U * 8U;
constexpr uint32_t kH2MetadataWords = kH2VaOffsetWords + kH2VaWords;
static_assert(kH2MetadataWords % 8U == 0U && kH2MetadataWords <= kFourierMetadataWords, "H2 metadata fits tiling");

constexpr uint32_t kH3_16x256x256Path = 20U;
constexpr uint32_t kH3W256SeedWords = 896U; // 2 x (7 * 32 * 2) floats for Brcb x8 -> 16 rows
constexpr uint32_t kH3W32SeedWords = 112U;  // 2 x (7 * 4 * 2) floats for Brcb x8 -> 16 rows
constexpr uint32_t kH3VaOffsetWords = kH3W256SeedWords + kH3W32SeedWords;
constexpr uint32_t kH3VaWords       = 22U * 8U;
constexpr uint32_t kH3MetadataWords = kH3VaOffsetWords + kH3VaWords;
static_assert(kH3MetadataWords % 8U == 0U && kH3MetadataWords <= kFourierMetadataWords, "H2 metadata fits tiling");

constexpr uint32_t kH4_1x1024x1024Path = 19U;
constexpr uint32_t kH4W256SeedWords = 896U;
constexpr uint32_t kH4W32SeedWords = 112U;
constexpr uint32_t kH4W1024Offset = kH4W256SeedWords + kH4W32SeedWords; // 1008
constexpr uint32_t kH4W1024Words = 512U;                                // W1 only
constexpr uint32_t kH4VaOffset = kH4W1024Offset + kH4W1024Words;        // 1520
constexpr uint32_t kH4VaWords = 46U * 8U;                               // 368
constexpr uint32_t kH4MetadataWords = kH4VaOffset + kH4VaWords;         // 1888
static_assert(kH4MetadataWords % 8U == 0U && kH4MetadataWords <= kFourierMetadataWords,
    "h4 1x1024x1024 s256 8x8x4 metadata fits tiling");

constexpr uint32_t kH5_4x512x512Path = 23U;
constexpr uint32_t kH5W256SeedHalfWords = 448U;
constexpr uint32_t kH5W256SeedWords = 896U;
constexpr uint32_t kH5W32SeedOffset = kH5W256SeedWords;
constexpr uint32_t kH5W32SeedHalfWords = 56U;
constexpr uint32_t kH5W32SeedWords = 112U;
constexpr uint32_t kH5W512SeedOffset = kH5W32SeedOffset + kH5W32SeedWords;
constexpr uint32_t kH5W512SeedHalfWords = 256U;
constexpr uint32_t kH5W512SeedWords = 512U;
constexpr uint32_t kH5VaOffset = kH5W512SeedOffset + kH5W512SeedWords;
constexpr uint32_t kH5VaWords = 192U;
constexpr uint32_t kH5MetadataWords = kH5VaOffset + kH5VaWords;
static_assert(kH5MetadataWords % 8U == 0U && kH5MetadataWords <= kFourierMetadataWords,
              "H5 8x8x4 metadata fits tiling");

constexpr uint32_t kPath2x512x1024Inv = 22U;
constexpr uint32_t kH6S2W256SeedHalfWords = 448U;
constexpr uint32_t kH6S2W256SeedWords = 896U;
constexpr uint32_t kH6S2W32SeedOffset = kH6S2W256SeedWords;
constexpr uint32_t kH6S2W32SeedHalfWords = 56U;
constexpr uint32_t kH6S2W32SeedWords = 112U;
constexpr uint32_t kH6S2W1024Offset = kH6S2W32SeedOffset + kH6S2W32SeedWords;
constexpr uint32_t kH6S2W1024Words = 512U;
constexpr uint32_t kH6S2VaOffset = kH6S2W1024Offset + kH6S2W1024Words;
constexpr uint32_t kH6S2VaWords = 352U;
constexpr uint32_t kH6S2BulkMetaWords = kH6S2VaOffset + kH6S2VaWords;
constexpr uint32_t kH6S2MetaStride = ((kH6S2BulkMetaWords + 127U) & ~127U);
constexpr uint32_t kH6S2MetaReplicas = 8U;
constexpr uint32_t kH6S2W512Offset = kH6S2MetaReplicas * kH6S2MetaStride;
constexpr uint32_t kH6S2W512Words = 512U;
constexpr uint32_t kH6S2MetadataWords = kH6S2W512Offset + kH6S2W512Words;
static_assert(kH6S2MetadataWords <= kFourierMetadataWords, "h6 split256 metadata fits tiling");

constexpr uint32_t kPath2x256x2048Inverse = 24U;
constexpr uint32_t kH7W2048CrOff    = 0U;     // W2048^1 Cr: 256 floats (7x compressed!)
constexpr uint32_t kH7W2048CiOff    = 256U;   // W2048^1 Ci: 256 floats
constexpr uint32_t kH7W256SeedCrOff = 512U;   // 7*32*2 = 448 floats (pre-scaled by 1/sqrt(524288)!)
constexpr uint32_t kH7W256SeedCiOff = 960U;   // 448 floats
constexpr uint32_t kH7W32SeedCrOff  = 1408U;  // 7*4*2 = 56 floats (Brcb x8 -> 448)
constexpr uint32_t kH7W32SeedCiOff  = 1464U;  // 56 floats
constexpr uint32_t kH7VaOff         = 1520U;  // 12*8 = 96 words (12 prepacked VA descs)
constexpr uint32_t kR4MetaWords     = 1616U;  // 6464 B (was 18752 B, -12.3 KiB!)
static_assert(kR4MetaWords % 8U == 0U && kR4MetaWords <= kFourierMetadataWords, "path24 8x8x4 metadata fits tiling");
