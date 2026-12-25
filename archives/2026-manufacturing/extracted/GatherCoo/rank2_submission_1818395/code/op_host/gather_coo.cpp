// Host侧Tiling实现
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/gather_coo_tiling.h"
#include "../op_kernel/tiling_key_gather_coo.h"

namespace optiling {
    static ge::graphStatus TilingFunc(gert::TilingContext *context) {
        const auto *src = context->GetRequiredInputTensor(0);
        const auto *srcShape = context->GetInputShape(0);
        const auto *indexShape = context->GetInputShape(1);
        if (!src || !srcShape || !indexShape) return ge::GRAPH_FAILED;
        const auto &x = srcShape->GetStorageShape();
        const auto &i = indexShape->GetStorageShape();
        if (x.GetDimNum() != 2 || i.GetDimNum() != 1 || x.GetDim(0) <= 0 ||
            x.GetDim(1) <= 0 || i.GetDim(0) <= 0)
            return ge::GRAPH_FAILED;

        auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        uint64_t ubBytes = 0;
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
        uint32_t cores = platform.GetCoreNumAiv();
        if (cores == 0) cores = 1;
        const uint32_t origCores = cores;
        const uint32_t rowBytes = x.GetDim(1) * ge::GetSizeByDataType(src->GetDataType());
        const uint32_t rows = i.GetDim(0);
        const uint32_t stride = (rowBytes + 31) / 32 * 32;
        if (!rowBytes || ubBytes <= 8192 + stride + 32) return ge::GRAPH_FAILED;

        const uint64_t tableRows = x.GetDim(0);
        const uint64_t tableBytes = tableRows * rowBytes;
        const uint64_t outBytes = uint64_t(rows) * rowBytes;
        const uint64_t tableAligned = (tableBytes + 31) / 32 * 32;

        // Each non-final core ends at a 32-byte output boundary.
        uint32_t gcd = 32;
        for (uint32_t b = rowBytes; b;) {
            uint32_t rem = gcd % b;
            gcd = b;
            b = rem;
        }
        const uint32_t rowGroup = 32 / gcd;
        const uint32_t groups = (rows + rowGroup - 1) / rowGroup;
        if (tableBytes <= 32 * 1024 && rowBytes >= 64 && rowBytes <= 256 && rowBytes == stride) {
            for (uint32_t budget = 1; budget <= 4 && budget < cores; budget *= 2) {
                const uint32_t perCore = ((groups + budget - 1) / budget) * rowGroup;
                if (perCore <= 16 && uint64_t(perCore) * rowBytes <= 8192) { cores = budget; break; }
            }
        }
        constexpr uint32_t directTileRows = 16;
        const uint32_t alignedDirectRows = rowBytes == 32 ? 32 : directTileRows;
        if (cores > 8 && groups > 8 &&
            rowBytes >= 32 && rowBytes <= 256 && rowBytes == stride) {
            const uint32_t rowsThatFit = (ubBytes - 8192 - 32) / (stride + sizeof(int32_t));
            const uint32_t directGroups = (rowsThatFit < alignedDirectRows ? rowsThatFit : alignedDirectRows) / rowGroup;
            // Favor fewer blocks while keeping all output within one direct tile per core.
            if (groups <= 8 * directGroups) {
                cores = 8;
            } else if (cores > 16 && groups > 16 && groups <= 16 * directGroups) {
                cores = 16;
            }
        }
        // A resident vector partition amortizes initialization over 16--64 rows.
        // Select its core budget only after checking source replication and UB.
        // Bound per-core gather work while avoiding redundant source replicas.
        uint32_t residentCores = cores < 8 ? cores : 8;
        bool adaptiveShort = false;
        if ((rowBytes == 16 || rowBytes == 32) && rows <= 1024 && tableBytes <= 32 * 1024) {
            for (uint32_t budget = 1; budget <= 8 && budget <= cores; budget *= 2) {
                const uint32_t perCore = ((groups + budget - 1) / budget) * rowGroup;
                const uint32_t first = rows < perCore ? rows : perCore;
                const uint64_t scratch = 4 * ((uint64_t(first) * rowBytes + 31) / 32 * 32) +
                    ((uint64_t(first) * 4 + 31) / 32 * 32);
                if (first >= 16 && perCore <= 128 &&
                    tableRows <= uint64_t(first) * 32 &&
                    (rowBytes != 32 || tableBytes <= uint64_t(first) * 128) &&
                    tableAligned + scratch + 8192 + 96 < ubBytes) {
                    residentCores = budget;
                    adaptiveShort = true;
                    break;
                }
            }
            // Keep single-core launch for compact 16B resident tables to minimize launch overhead.
        }
        if (adaptiveShort && rowBytes == 32) cores = residentCores;
        const uint32_t residentRows = ((groups + residentCores - 1) / residentCores) * rowGroup;
        const uint32_t residentFirst = rows < residentRows ? rows : residentRows;
        const uint64_t residentScratch = ((uint64_t(residentFirst) * 4 + 31) / 32 * 32) +
            4 * ((uint64_t(residentFirst) * 16 + 31) / 32 * 32);
        const bool resident16Partition = rowBytes == 16 && residentFirst >= 16 &&
            residentRows <= (adaptiveShort ? 128U : 64U) && tableBytes <= 32 * 1024 &&
            tableRows <= uint64_t(residentFirst) * (adaptiveShort ? 128U : 32U) &&
            tableAligned + residentScratch + 8192 + 384 < ubBytes;
        if (resident16Partition) cores = residentCores;
        if (rowBytes >= 256 && rowBytes == stride && tableBytes <= 64 * 1024) {
            for (uint32_t budget = 1; budget < cores; budget *= 2) {
                const uint32_t perCore = (rows + budget - 1) / budget;
                if (perCore <= 8 && uint64_t(perCore) * rowBytes <= 8 * 1024) {
                    cores = budget;
                    break;
                }
            }
        }
        if (rowBytes >= 256 && rowBytes == stride && tableBytes > 64 * 1024) {
            for (uint32_t budget = 4; budget <= 8 && budget < cores; budget *= 2) {
                const uint32_t perCore = (rows + budget - 1) / budget;
                if (perCore <= 4 && uint64_t(perCore) * rowBytes <= 4096) {
                    cores = budget;
                    break;
                }
            }
        }
        const bool midAlignedRegion = tableBytes >= 128 * 1024 &&
            rowBytes >= 64 && rowBytes <= 224 && rowBytes == stride &&
            (rows + origCores - 1) / origCores > directTileRows;
        const uint32_t partition32 = ((groups + 31) / 32) * rowGroup;
        const bool midAlignedStream = midAlignedRegion && partition32 <= 128 &&
            uint64_t(partition32) * rowBytes <= 32 * 1024;
        if (midAlignedStream) cores = 20U;
        const uint32_t aicCores = platform.GetCoreNumAic() > 0 ? uint32_t(platform.GetCoreNumAic()) : 20U;
        const bool allow20cCap = !(rows >= 32768U && rowBytes < 256U && (tableBytes > 128ULL * 1024 || rows >= 131072U));
        if (cores > aicCores && allow20cCap && (
                (rowBytes == stride && ((rowBytes < 160 && outBytes <= 4ULL * 1024 * 1024) || (rowBytes >= 160 && outBytes <= 8ULL * 1024 * 1024))) ||
                (rowBytes != stride && ((rowBytes < 128 && outBytes <= 4ULL * 1024 * 1024) || (rowBytes >= 128 && outBytes <= 2ULL * 1024 * 1024))))) {
            const uint32_t budget = aicCores < 20U ? aicCores : 20U;
            if (rowBytes < 256 || rowBytes != stride) cores = budget;
        }
        if (rowBytes >= 256 && rowBytes == stride && outBytes <= 8ULL * 1024 * 1024 && cores > 20) {
            const uint32_t budget = 20;
            const uint32_t candidateRows = ((groups + budget - 1) / budget) * rowGroup;
            const uint32_t firstRows = rows < candidateRows ? rows : candidateRows;
            uint32_t candidateTile = ((16 * 1024) / rowBytes) & ~7U;
            if (candidateTile < 8) candidateTile = 8;
            if (candidateTile > 128) candidateTile = 128;
            const uint32_t doubleRoom = (ubBytes - 8192 - 32) / (2 * stride + sizeof(int32_t));
            if (candidateTile > doubleRoom) candidateTile = doubleRoom;
            if (candidateTile > firstRows) candidateTile = firstRows;
            if (candidateTile > 8) candidateTile &= ~7U;
            const uint64_t mult = (3ULL * candidateTile * stride + 8192 + 96 < ubBytes) ? 3ULL : 2ULL;
            const uint64_t reserve = mult * uint64_t(candidateTile) * stride + 8192 + 96;
            const uint64_t candidateIndex = (uint64_t(firstRows) * 4 + 31) / 32 * 32;
            if (candidateTile && reserve < ubBytes && candidateIndex < ubBytes - reserve) cores = budget;
        }
        if (rowBytes >= 160 && rowBytes == stride && tableBytes > 128ULL * 1024 &&
            outBytes > 8ULL * 1024 * 1024 && cores > 32 && (rows + cores - 1) / cores > directTileRows) cores = 28;
        // Unified short aligned output rule, after other launch heuristics.
        if (rowBytes >= 64 && rowBytes == stride && outBytes <= 16384 && rows <= 256) {
            uint32_t shortBudget = origCores;
            for (uint32_t budget = 1; budget <= 16 && budget <= origCores; budget *= 2) {
                const uint32_t perCore = ((groups + budget - 1) / budget) * rowGroup;
                if (perCore <= 16 && uint64_t(perCore) * rowBytes <= 8192) {
                    shortBudget = budget;
                    break;
                }
            }
            cores = shortBudget;
        }
        // Tiny/small non-resident launch cap for narrow (<64B) & unaligned shapes
        if ((rowBytes < 64 || rowBytes != stride) && outBytes <= 16384 && rows <= 512 &&
            !resident16Partition && !(adaptiveShort && rowBytes == 32)) {
            const uint32_t minRowsPerCore = rowBytes < 32 ? 32U : 16U;
            uint32_t tinyBudget = 1U;
            for (uint32_t budget : {1U, 2U, 4U, 8U}) {
                if (budget > origCores) break;
                const uint32_t perCore = ((groups + budget - 1) / budget) * rowGroup;
                tinyBudget = budget;
                if (perCore <= minRowsPerCore * 2U && uint64_t(perCore) * rowBytes <= 4096) break;
            }
            if (tinyBudget < cores) cores = tinyBudget;
        }
        // Medium-short cap: bound launch blocks for 16KiB..64KiB aligned outputs.
        if (outBytes > 16384 && outBytes <= 65536 && rows <= 512 && rowBytes >= 64 && rowBytes == stride) {
            for (uint32_t budget = 1; budget <= 16 && budget <= origCores; budget *= 2) {
                const uint32_t perCore = ((groups + budget - 1) / budget) * rowGroup;
                if (perCore <= (rowBytes < 256 ? 32U : 16U) && uint64_t(perCore) * rowBytes <= 8192) { cores = budget; break; }
            }
        }
        // One source replica and one launch for resident short tables.
        const bool smallTable = tableBytes <= 65536 && outBytes <= 32768 && rows >= 32 && rows <= 512;
        bool smallResidentLocal = false;
        if (smallTable && rowBytes <= 32 && (rowBytes == 1 || rowBytes % 2 == 0) && !resident16Partition && !(adaptiveShort && rowBytes == 32)) {
            const uint64_t scratch = ((uint64_t(rows) * 4 + 31) & ~31ULL) +
                4 * ((uint64_t(rows) * rowBytes + 31) & ~31ULL);
            if (tableAligned + scratch + 8192 + 96 < ubBytes) { cores = 1; smallResidentLocal = true; }
        }
        if (rowBytes % 32 && tableBytes <= 65536 && outBytes <= 32768 && rows <= 512 &&
            !smallResidentLocal && !resident16Partition) {
            for (uint32_t budget : {1U, 2U, 4U}) {
                const uint32_t perCore = ((groups + budget - 1) / budget) * rowGroup;
                if (perCore <= 64 && uint64_t(perCore) * rowBytes <= 8192) { cores = budget; break; }
            }
        }
        if (rowBytes < 32 && tableBytes <= 128 * 1024 && outBytes <= 65536 && rows > 512 &&
            !smallResidentLocal && !resident16Partition) {
            for (uint32_t budget : {2U, 4U, 8U}) {
                if (budget > origCores) break;
                const uint32_t perCore = ((groups + budget - 1) / budget) * rowGroup;
                if (perCore >= 64 && perCore <= 256 && uint64_t(perCore) * rowBytes <= 8192) { cores = budget; break; }
            }
        }
        const uint32_t shortPad = (rows + 7) & ~7U;
        const bool wideDirect4c = rowBytes == 256 && rowBytes == stride && rows >= 64 && rows <= 256 &&
            outBytes <= 32768 && tableBytes >= 64 * 1024 && tableBytes > outBytes && origCores >= 4;
        const bool short1c = !wideDirect4c && rowBytes >= 64 && rowBytes <= 992 && rowBytes == stride &&
            tableBytes <= 144 * 1024 && rows >= 32 &&
            ((rows <= 256 && outBytes <= 32768) || (rows <= 512 && outBytes <= 65536 && tableBytes <= 128 * 1024 && tableBytes <= outBytes * 2)) &&
            tableBytes + uint64_t(shortPad) * rowBytes + ((uint64_t(shortPad) * 4 + 31) & ~31ULL) +
            (rowBytes >= 96 ? 3ULL * shortPad * (rowBytes / 32) * 4 : 0ULL) + 8192 + 384 < ubBytes;
        if (short1c) cores = ((rowBytes == 256 || rowBytes == 128) && rows >= 64 && origCores >= 2) ? 2U : 1U;
        else if (wideDirect4c) cores = 4;
        uint32_t rowsPerCore = ((groups + cores - 1) / cores) * rowGroup;
        if (rowBytes == stride && rows >= 64 && cores > 1 && outBytes <= 8ULL * 1024 * 1024 && (rowsPerCore & 7U) != 0U) {
            const uint32_t alignedRpc = (rowsPerCore + 7U) & ~7U;
            if ((rows + alignedRpc - 1U) / alignedRpc == cores) rowsPerCore = alignedRpc;
        }
        uint32_t tileRows = (ubBytes - 8192 - 32) / (stride + sizeof(int32_t));
        // Larger aligned narrow streaming tiles keep both DMA slots productive.
        uint32_t tileCap = (rowBytes >= 32 && rowBytes < 128 &&
            rowBytes % 32 == 0 && rowsPerCore > 512) ? (rowBytes == 96 ? 256U : 512U) : 128U;
        if (rowBytes >= 256 && outBytes <= 8ULL * 1024 * 1024) {
            tileCap = rowBytes == 256 ? 128U : ((16 * 1024) / rowBytes) & ~7U;
            if (tileCap < 8) tileCap = 8;
            if (tileCap > 128) tileCap = 128;
        }
        if (rowBytes >= 256 && rowBytes == stride && outBytes > 8ULL * 1024 * 1024) {
            const uint64_t completeIndexBytes = (uint64_t(rowsPerCore) * 4 + 31) / 32 * 32;
            if (completeIndexBytes + 8192 + 96 + 2 * uint64_t(stride) < ubBytes) {
                const uint32_t maxDoubleTile = (ubBytes - completeIndexBytes - 8192 - 96) / (2 * stride);
                if (maxDoubleTile >= 8) tileCap = maxDoubleTile & ~7U;
            }
        }
        const bool midAlignedDirect = midAlignedStream && tableBytes <= INT32_MAX && rowsPerCore <= 256U &&
            uint64_t(rowsPerCore) * stride + ((uint64_t(rowsPerCore) * 4 + 31) & ~31ULL) + 8192 + 96 < ubBytes;
        if (midAlignedStream) tileCap = midAlignedDirect ? rowsPerCore : 64U;
        if (smallTable && cores == 1) tileCap = rows;
        if (tileRows > tileCap) tileRows = tileCap;
        if (tileRows > rowsPerCore) tileRows = rowsPerCore;
        if (tileRows > rows) tileRows = rows;

        const uint32_t rowsOnFirstCore = rows < rowsPerCore ? rows : rowsPerCore;
        const uint32_t doubleTile = (ubBytes - 8192 - 32) / (2 * stride + sizeof(int32_t));
        bool OVERLAP_DMA = (rowBytes >= 128 || rowBytes % 32 != 0 || (rowBytes >= 32 && rowBytes % 32 == 0 && rowsOnFirstCore > 128U)) && rowsOnFirstCore > tileRows && doubleTile > 0;
        if (midAlignedStream && !midAlignedDirect && doubleTile > 0) OVERLAP_DMA = true;
        // Retain the officially measured scalar-resident short region when
        // the larger vector partition fails its stricter replication budget.
        const bool shortRow16 = !resident16Partition && rowBytes == 16 &&
            rowsPerCore <= directTileRows && rowsOnFirstCore == tileRows && rowsOnFirstCore >= 4;
        const bool shortRow32 = rowBytes == 32 && ((smallResidentLocal && rowsOnFirstCore == tileRows) ||
            (!smallResidentLocal && rowsPerCore <= (adaptiveShort ? 128U : alignedDirectRows) && rowsOnFirstCore == tileRows));
        // Replicate at most four 32-byte source blocks per requested short row.
        const bool residentCopyBudget = !shortRow32 || smallResidentLocal || tableBytes <= uint64_t(rowsOnFirstCore) * 128;
        bool USE_LOCAL_TABLE = false;
        const bool bigRes32 = rowBytes == 32 && !shortRow32 && rowsOnFirstCore >= 64 && tableBytes <= 128 * 1024 && tableBytes <= uint64_t(rowsOnFirstCore) * 64;
        const bool unal32Res = rowBytes > 32 && rowBytes <= 60 && (rowBytes & 3U) == 0U && rowBytes != stride &&
            rowsOnFirstCore >= 64 && tableBytes <= 128ULL * 1024 &&
            tableBytes <= uint64_t(rowsOnFirstCore) * (rowBytes <= 52U ? uint64_t(rowBytes) * 2ULL : uint64_t(rowBytes));
        const uint64_t localMaxTable = (rowBytes % 2 != 0) ? (48ULL * 1024) : (128ULL * 1024);
        if (residentCopyBudget && !bigRes32 && rowBytes >= 1 && (rowBytes <= 32 || smallResidentLocal || unal32Res) &&
            (rowsOnFirstCore >= 32 || resident16Partition || shortRow16) && tableBytes <= localMaxTable &&
            (smallResidentLocal || unal32Res || resident16Partition || shortRow16 || shortRow32 || (cores == 1 ? tableRows <= uint64_t(rowsOnFirstCore) * 128 : tableBytes <= uint64_t(rowsOnFirstCore) * ((rowBytes < 32U) ? 64ULL : uint64_t(rowBytes) * 2ULL))) && tableAligned + 8192 + 96 < ubBytes) {
            // The table is replicated per core. Reserve space for aligned index,
            // word offset and packed output buffers before selecting this path.
            const uint32_t localTile = (ubBytes - tableAligned - 8192 - 96) / (2 * rowBytes + 4);
            if (localTile > 0) {
                USE_LOCAL_TABLE = true;
                OVERLAP_DMA = false;
                if (rowBytes <= 16 && tableBytes <= 128 * 1024) {
                    uint32_t want = rowsOnFirstCore < 1024U ? rowsOnFirstCore : 1024U;
                    if (want > tileRows) tileRows = want;
                }
                if (localTile < tileRows) tileRows = localTile;
            }
        }
        const uint32_t ltMax = (rowBytes <= 16) ? 1024U : (rowBytes <= 32 ? 256U : 128U);
        if (USE_LOCAL_TABLE && tileRows > ltMax && !(smallTable && cores == 1)) tileRows = ltMax;
        if (OVERLAP_DMA && doubleTile < tileRows) tileRows = doubleTile;
        if (OVERLAP_DMA && tileRows > 8) tileRows &= ~7U;
        else if (OVERLAP_DMA && tileRows >= 2) tileRows &= ~1U;
        // A 128KiB window covers at least half the source rows. Require
        // enough requests per core to amortize its copy, plus every UB scratch.
        constexpr uint32_t partialTile = 128;
        constexpr uint64_t partialScratch = 3 * partialTile * 128 +
            6 * partialTile * 4 + 2 * partialTile * 4 * 4 + 256 + 32;
        const bool partial128 = !USE_LOCAL_TABLE && OVERLAP_DMA && rowBytes == 128 &&
            rowsOnFirstCore > 2048 && tableBytes > 128 * 1024 &&
            tableBytes <= 256 * 1024 && tileRows == partialTile &&
            128 * 1024 + partialScratch + 8192 + 96 < ubBytes;
        const bool partial128_off = false;
        if (partial128_off) USE_LOCAL_TABLE = true;
        bool residentAligned = false;
        const uint32_t res1Pad = (rowsOnFirstCore + 7U) & ~7U;
        const bool residentMid128 = !USE_LOCAL_TABLE && !midAlignedStream && rowBytes == 128U && tableBytes <= 128ULL * 1024 &&
            rowsOnFirstCore >= 64U && rowsOnFirstCore <= 256U && rows < (1U << 20) &&
            tableBytes + uint64_t(res1Pad) * 180ULL + 288ULL + 8192ULL + 384ULL < ubBytes;
        const bool residentMid256 = !USE_LOCAL_TABLE && rowBytes == 256U && tableBytes <= 128ULL * 1024 &&
            rowsOnFirstCore >= 64U && rowsOnFirstCore <= 160U && rows < (1U << 20) &&
            tableBytes + uint64_t(res1Pad) * 292ULL + 256ULL + 8192ULL + 384ULL < ubBytes;
        if (residentMid128 || residentMid256) {
            tileRows = rowsOnFirstCore;
            residentAligned = true;
            USE_LOCAL_TABLE = true;
            OVERLAP_DMA = true;
        }
        if (!USE_LOCAL_TABLE && (short1c || rowsOnFirstCore >= 64) && rowBytes >= 32 && rowBytes <= 992 && rowBytes == stride &&
            tableBytes <= 144 * 1024 && (short1c || (tableBytes <= 128 * 1024 && (tableBytes <= uint64_t(rowsOnFirstCore) * rowBytes || (rowBytes == 32 && tableBytes <= uint64_t(rowsOnFirstCore) * 64))))) {
            uint32_t selected = short1c ? rowsOnFirstCore : (tileRows >= 8 ? tileRows & ~7U : tileRows);
            for (; selected > 0; selected = selected > 8 ? selected - 8 : 0) {
                const uint32_t pad = (selected + 7) & ~7U;
                const uint32_t slots = rowsOnFirstCore <= selected ? 1 : 2;
                const uint64_t need = tableBytes + slots * uint64_t(pad) * rowBytes +
                    ((uint64_t(pad) * 4 + 31) & ~31ULL) +
                    (rowBytes >= 96 ? 3ULL * pad * (rowBytes / 32) * 4 : 0ULL) + 8192 + 384;
                if (pad * (rowBytes >= 96 ? rowBytes / 32 : 1U) <= 2040 && need < ubBytes) {
                    tileRows = selected; residentAligned = true; USE_LOCAL_TABLE = true; OVERLAP_DMA = true; break;
                }
            }
        }
        const uint32_t directKeepRows = (rowBytes >= 64 && rowBytes <= 256 && rowBytes == stride) ? 32U : alignedDirectRows;
        if (!USE_LOCAL_TABLE && !midAlignedDirect && !wideDirect4c && rowBytes == stride && rowsOnFirstCore > directKeepRows &&
            rowsOnFirstCore <= tileRows && doubleTile > 0 && rowsOnFirstCore >= 16) {
            tileRows = (rowsOnFirstCore / 2) & ~7U;
            if (tileRows < 8) tileRows = 8;
            OVERLAP_DMA = true;
        }
        const uint32_t packRepeats = (tileRows * stride + 255) / 256;
        const uint32_t packBytes = packRepeats * (256 + 32) +
            (tileRows * rowBytes + 31) / 32 * 32 + (tileRows * 4 + 31) / 32 * 32;
        const uint64_t tiledPackBytes = 2ULL * (packRepeats * 256 +
            (tileRows * rowBytes + 31) / 32 * 32) + packRepeats * 32 +
            (tileRows * 4 + 31) / 32 * 32;
        (void)packBytes; (void)tiledPackBytes;
        if (!USE_LOCAL_TABLE && rowBytes % 32 != 0 && rowsOnFirstCore > alignedDirectRows && doubleTile > 0) {
            OVERLAP_DMA = true;
            if (doubleTile < tileRows) tileRows = doubleTile;
            if (tileRows > 8) tileRows &= ~7U;
            else if (tileRows >= 2) tileRows &= ~1U;
            if (tileRows >= rowsOnFirstCore && rowsOnFirstCore >= 16) {
                tileRows = (rowsOnFirstCore / 2) & ~7U;
                if (tileRows < 8) tileRows = 8;
            }
        }
        const bool PACK_ROWS = false;
        const bool vectorResident16 = USE_LOCAL_TABLE && resident16Partition;
        bool DIRECT_INDEX = vectorResident16 || (!USE_LOCAL_TABLE && !OVERLAP_DMA &&
            rowsPerCore <= ((rowBytes >= 64 && rowBytes <= 224 && rowBytes == stride) ? 256U : directKeepRows) && rowsOnFirstCore == tileRows);
        if (!USE_LOCAL_TABLE && !OVERLAP_DMA && !PACK_ROWS && !DIRECT_INDEX) {
            if (rowsOnFirstCore == tileRows && uint64_t(rowsOnFirstCore) * stride + ((uint64_t(rowsOnFirstCore) * 4 + 31) & ~31ULL) + 8192 + 96 < ubBytes) {
                DIRECT_INDEX = true;
            } else if (doubleTile > 0) {
                OVERLAP_DMA = true;
                if (doubleTile < tileRows) tileRows = doubleTile;
                if (tileRows > 8) tileRows &= ~7U;
            else if (tileRows >= 2) tileRows &= ~1U;
            }
        }
        // Budget complete indices for every paired width. Preserve the original
        // tiled fallback when the whole partition does not fit in UB.
        const uint64_t full128IndexBytes = (uint64_t(rowsOnFirstCore) * 4 + 31) / 32 * 32;
        bool PAIRED_READ = !partial128_off && !residentAligned && OVERLAP_DMA && stride == rowBytes && tableBytes <= INT32_MAX;
        const uint64_t featureReserve = 2 * uint64_t(tileRows) * stride + 8192 + 96;
        const uint64_t indexRoom = ubBytes > featureReserve ? ubBytes - featureReserve : 0;
        const bool entireIndexFits = full128IndexBytes <= indexRoom;
        const bool long128Index = OVERLAP_DMA && !USE_LOCAL_TABLE && rowBytes == 128 &&
            rowsOnFirstCore > 8192 / sizeof(int32_t) && entireIndexFits;
        const bool narrowAlignedToK256 = ((rowBytes == 32U || rowBytes == 64U) &&
            outBytes > 4ULL * 1024 * 1024 && tableBytes > 128ULL * 1024 && rowsOnFirstCore >= 2048U) ||
            (rowBytes == 128U && tableBytes > 128ULL * 1024 && rowsOnFirstCore >= 2048U &&
             (tableBytes <= 512ULL * 1024 || tableBytes + outBytes > 160ULL * 1024 * 1024));
        const bool groupedFullIndex = !narrowAlignedToK256 && OVERLAP_DMA && PAIRED_READ && !USE_LOCAL_TABLE &&
            (rowBytes != 128 || rowsOnFirstCore > 2048) && entireIndexFits;
        const bool FULL_INDEX = !partial128_off && !residentAligned && !narrowAlignedToK256 && OVERLAP_DMA && entireIndexFits &&
            stride == rowBytes && tableBytes <= INT32_MAX && rows < (1U << 22) && (rowsOnFirstCore <= 2048 || groupedFullIndex);
        if (!FULL_INDEX) PAIRED_READ = false;
        if (groupedFullIndex) DIRECT_INDEX = true;
        const bool groupedWindow256 = outBytes <= 8ULL * 1024 * 1024 && groupedFullIndex && rowBytes == 256 &&
            rowsOnFirstCore <= 8192 / sizeof(int32_t);
        const bool windowEnabled = tableBytes <= INT32_MAX && !midAlignedStream && ((USE_LOCAL_TABLE && shortRow32) ||
            (FULL_INDEX && PAIRED_READ && rowBytes == 128 && !long128Index) || groupedWindow256);
        const bool singleRes256 = residentAligned && rowsOnFirstCore <= tileRows && rowBytes == 256U;
        const bool singleRes128 = residentAligned && rowsOnFirstCore <= tileRows && rowBytes == 128U;
        if (singleRes256) DIRECT_INDEX = true;
        else if (!singleRes128 && residentAligned) OVERLAP_DMA = false;
        const bool WINDOW_TABLE = singleRes128 || (USE_LOCAL_TABLE && shortRow32 && windowEnabled);
        if (OVERLAP_DMA && FULL_INDEX && PAIRED_READ) DIRECT_INDEX = false;
        uint32_t DT_SRC = static_cast<uint32_t>(ge::DT_FLOAT);
        // Vector offsets are amortized only by a long128B complete-index partition.
        const bool BYTE_OFFSETS = !midAlignedStream && groupedFullIndex && rowBytes == 128 &&
            rowsOnFirstCore > 2048 && tableBytes <= INT32_MAX;
        // BYTE_OFFSETS already proves rowBytes128, complete indices and
        // signed32 byte offsets. Preserve tiling and specialize only arithmetic.
        const bool threeSlot = rowBytes >= 256 && outBytes <= 8ULL * 1024 * 1024 && OVERLAP_DMA && !USE_LOCAL_TABLE && FULL_INDEX && PAIRED_READ &&
            3 * uint64_t(tileRows) * stride + full128IndexBytes + 8192 + 96 < ubBytes;
        if (BYTE_OFFSETS && tileRows == 128) {
            uint32_t DT_SRC = static_cast<uint32_t>(ge::DT_FLOAT);
            bool PACK_ROWS = true;
            bool DIRECT_INDEX = true;
            const uint32_t rpc8 = (rowsPerCore + 7U) & ~7U;
            const uint32_t origBlk = (rows + rowsPerCore - 1U) / rowsPerCore;
            const uint32_t useRpc = (((rows + rpc8 - 1U) / rpc8) == origBlk) ? rpc8 : rowsPerCore;
            ASCENDC_TPL_SEL_PARAM(context, DT_SRC, OVERLAP_DMA, USE_LOCAL_TABLE, DIRECT_INDEX,
                                 PACK_ROWS, FULL_INDEX, PAIRED_READ, WINDOW_TABLE, BYTE_OFFSETS);
            auto *raw = context->GetRawTilingData();
            *reinterpret_cast<uint64_t *>(raw->GetData()) =
                uint64_t(rows) | (uint64_t(useRpc) << 32);
            raw->SetDataSize(8);
            context->SetBlockDim((rows + useRpc - 1U) / useRpc);
            context->SetScheduleMode(1U);
            context->GetWorkspaceSizes(1)[0] = 0;
            return ge::GRAPH_SUCCESS;
        }
        const bool wideAivOnly = OVERLAP_DMA && !USE_LOCAL_TABLE && FULL_INDEX && PAIRED_READ &&
            !BYTE_OFFSETS && !windowEnabled && outBytes > 8ULL * 1024 * 1024 &&
            !(4ULL * tileRows * stride + full128IndexBytes + 8192 + 96 < ubBytes);
        if (wideAivOnly) {
            uint32_t DT_SRC_W = static_cast<uint32_t>(ge::DT_FLOAT);
            bool DIRECT_INDEX_W = true, PACK_ROWS_W = false, WINDOW_TABLE_W = false;
            ASCENDC_TPL_SEL_PARAM(context, DT_SRC_W, OVERLAP_DMA, USE_LOCAL_TABLE, DIRECT_INDEX_W,
                                 PACK_ROWS_W, FULL_INDEX, PAIRED_READ, WINDOW_TABLE_W, BYTE_OFFSETS);
            const uint64_t bypBit = (outBytes >= 96ULL * 1024 * 1024 ||
                (outBytes >= 32ULL * 1024 * 1024 && tableBytes + outBytes > 160ULL * 1024 * 1024)) ? 1ULL : 0ULL;
            auto *raw = context->GetRawTilingData();
            *reinterpret_cast<uint64_t *>(raw->GetData()) =
                uint64_t(rows) | (uint64_t(rowsPerCore) << 22) |
                (uint64_t(rowBytes >> 5) << 38) | (uint64_t(tileRows) << 50) | (bypBit << 63);
            raw->SetDataSize(8);
            const uint32_t finalBlocks = (rows + rowsPerCore - 1) / rowsPerCore;
            context->SetBlockDim(finalBlocks);
            if (finalBlocks >= 40U) context->SetScheduleMode(1U);
            context->GetWorkspaceSizes(1)[0] = 0;
            return ge::GRAPH_SUCCESS;
        }
        ASCENDC_TPL_SEL_PARAM(context, DT_SRC, OVERLAP_DMA, USE_LOCAL_TABLE, DIRECT_INDEX,
                             PACK_ROWS, FULL_INDEX, PAIRED_READ, WINDOW_TABLE, BYTE_OFFSETS);
        const bool vectorUnaligned = OVERLAP_DMA && !USE_LOCAL_TABLE && FULL_INDEX && !PAIRED_READ &&
            rowBytes <= 16384 && rowBytes != stride && tableBytes <= INT32_MAX;
        const bool vectorPair = OVERLAP_DMA && !USE_LOCAL_TABLE && FULL_INDEX && PAIRED_READ && !WINDOW_TABLE && !BYTE_OFFSETS &&
            tableBytes <= INT32_MAX;
        const bool wordPair = OVERLAP_DMA && !USE_LOCAL_TABLE && FULL_INDEX && PAIRED_READ &&
            tableBytes > INT32_MAX && tableBytes <= uint64_t(INT32_MAX) * 4;
        const bool chunkWordOffsets = OVERLAP_DMA && !USE_LOCAL_TABLE && !FULL_INDEX && rowBytes == stride && tableBytes > INT32_MAX && tableBytes <= uint64_t(INT32_MAX) * 4;
        const bool isShortRes = USE_LOCAL_TABLE && (DIRECT_INDEX || WINDOW_TABLE);
        const bool isDirect = !USE_LOCAL_TABLE && DIRECT_INDEX && !PACK_ROWS && !OVERLAP_DMA;
        const bool isFullPair = OVERLAP_DMA && !USE_LOCAL_TABLE && FULL_INDEX && PAIRED_READ && !BYTE_OFFSETS;
        if (isShortRes) {
            auto *raw = context->GetRawTilingData();
            const uint64_t packed = uint64_t(rows) | (uint64_t(rowsPerCore) << 20) |
                ((uint64_t(tableBytes) >> 4) << 36) | (uint64_t(rowBytes) << 52);
            *reinterpret_cast<uint64_t *>(raw->GetData()) = packed;
            raw->SetDataSize(8);
        } else if (isDirect) {
            auto *raw = context->GetRawTilingData();
            const uint64_t safe = (rowBytes == stride && tableBytes <= INT32_MAX) ? 1ULL : 0ULL;
            const uint64_t packed = uint64_t(rows) | (uint64_t(rowsPerCore) << 22) |
                (uint64_t(rowBytes) << 38) | (safe << 56);
            *reinterpret_cast<uint64_t *>(raw->GetData()) = packed;
            raw->SetDataSize(8);
        } else if (isFullPair) {
            auto *raw = context->GetRawTilingData();
            const uint64_t modeTag = (windowEnabled && !USE_LOCAL_TABLE) ? (rowBytes == 256 ? 3ULL : 2ULL)
                : (vectorPair && 4ULL * tileRows * stride + full128IndexBytes + 8192 + 96 < ubBytes) ? 1ULL : 0ULL;
            const uint64_t bypBit = (outBytes >= 96ULL * 1024 * 1024 ||
                (outBytes >= 32ULL * 1024 * 1024 && tableBytes + outBytes > 160ULL * 1024 * 1024)) ? 1ULL : 0ULL;
            const uint64_t packed = uint64_t(rows) | (uint64_t(rowsPerCore) << 22) |
                (uint64_t(rowBytes >> 5) << 38) | (uint64_t(tileRows) << 50) |
                (modeTag << 60) | (bypBit << 63);
            *reinterpret_cast<uint64_t *>(raw->GetData()) = packed;
            raw->SetDataSize(8);
        } else {
            const bool multiPassNarrow = OVERLAP_DMA && !USE_LOCAL_TABLE && !FULL_INDEX &&
                tableRows >= 1U && tableRows <= 1048576U && rows >= 65536U &&
                ((rowBytes == 1U && tableBytes <= 4ULL * 1024 * 1024 && outBytes >= tableBytes) ||
                 ((rowBytes == 2U || rowBytes == 4U) &&
                  tableBytes <= 4ULL * 1024 * 1024 && outBytes >= 2ULL * tableBytes) ||
                 ((rowBytes == 8U || rowBytes == 16U) &&
                  tableBytes <= 512ULL * 1024 && outBytes >= 7ULL * tableBytes) ||
                 (rowBytes == 3U &&
                  tableBytes <= 512ULL * 1024 && outBytes >= 10ULL * tableBytes));
            uint32_t tagVal = multiPassNarrow ? (uint32_t(tableRows) | 0x80000000U) : wordPair ? 0U : chunkWordOffsets ? 6U : (windowEnabled && !USE_LOCAL_TABLE) ? (rowBytes == 256 ? 8U : 4U) : (vectorPair && 4ULL * tileRows * stride + full128IndexBytes + 8192 + 96 < ubBytes) ? 9U : (vectorPair || vectorUnaligned || (OVERLAP_DMA && !USE_LOCAL_TABLE && !FULL_INDEX && tableBytes <= INT32_MAX)) ? 7U :
                USE_LOCAL_TABLE ? uint32_t(tableBytes) : 0U;
            if (!multiPassNarrow &&
                (outBytes >= 96ULL * 1024 * 1024 ||
                 (outBytes >= 32ULL * 1024 * 1024 && tableBytes <= 192ULL * 1024 * 1024 &&
                  tableBytes + outBytes > 160ULL * 1024 * 1024)) &&
                (USE_LOCAL_TABLE || (OVERLAP_DMA && !FULL_INDEX && !DIRECT_INDEX && !PACK_ROWS))) {
                tagVal |= 0x20000000U;
            }
            auto *tiling = context->GetTilingData<GatherCooTilingData>();
            *tiling = {rowBytes, rows, rowsPerCore, tileRows, tagVal};
        }
        const uint32_t finalBlocks = (rows + rowsPerCore - 1) / rowsPerCore;
        context->SetBlockDim(finalBlocks);
        if (finalBlocks >= 40U) context->SetScheduleMode(1U);
        context->GetWorkspaceSizes(1)[0] = 0;
        return ge::GRAPH_SUCCESS;
    }
}  // namespace optiling

namespace ge {
    static graphStatus InferShape(gert::InferShapeContext *context) {
        const auto *src = context->GetInputShape(0);
        const auto *index = context->GetInputShape(1);
        auto *out = context->GetOutputShape(0);
        if (!src || !index || !out || src->GetDimNum() != 2 || index->GetDimNum() != 1)
            return GRAPH_FAILED;
        out->SetDimNum(2);
        out->SetDim(0, index->GetDim(0));
        out->SetDim(1, src->GetDim(1));
        return GRAPH_SUCCESS;
    }
    static graphStatus InferDataType(gert::InferDataTypeContext *context) {
        context->SetOutputDataType(0, context->GetInputDataType(0));
        return ge::GRAPH_SUCCESS;
    }
}  // namespace ge

namespace ops {
    class GatherCoo : public OpDef {
    public:
        explicit GatherCoo(const char *name) : OpDef(name) {
            this->Input("src")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT32, ge::DT_INT8})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
            this->Input("index")
                .ParamType(REQUIRED)
                .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
            this->Output("out")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT32, ge::DT_INT8})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
            this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
            ops::OpAICoreConfig cfg;
            cfg.DynamicCompileStaticFlag(false)
               .DynamicFormatFlag(false)
               .DynamicRankSupportFlag(false)
               .DynamicShapeSupportFlag(true)
               .NeedCheckSupportFlag(false)
               .PrecisionReduceFlag(false);
            this->AICore()
                .SetTiling(optiling::TilingFunc)
                .AddConfig("ascend910b", cfg);
        }
    };
    OP_ADD(GatherCoo);
}  // namespace ops
