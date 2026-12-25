// Host侧Tiling实现
#include <algorithm>
#include <cmath>
#include <cstring>
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/radius_tiling.h"
#include "../op_kernel/tiling_key_radius.h"

namespace optiling {
// Four packed byte offsets select the first four set bits in a 16-bit
// hit mask (2-byte offsets into 16-entry half ID pages), plus constant index ramps.
static RadiusCertLookup MakeCertLookup() {
    RadiusCertLookup table{};
    for (uint32_t mask = 0; mask < 256; ++mask) {
        uint32_t low = 0, high = 0, count = 0;
        for (uint32_t i = 0; i < 8 && count < 4; ++i) {
            if ((mask & (1u << i)) == 0) continue;
            low |= (i * 2) << (8 * count);
            high |= ((8 + i) * 2) << (8 * count);
            ++count;
        }
        for (uint32_t k = count; k < 4; ++k) high |= 0xc0u << (8 * k);
        table.words[0][mask] = low;
        table.words[1][mask] = count * 256 * sizeof(uint32_t);
        table.words[2][mask] = high;
    }
    for (int i = 0; i < 64; ++i) table.ramp64[i] = i;
    for (int i = 0; i < 32; ++i) table.halfGrid[i] = static_cast<float>(i) + 0.5f;
    for (int i = 0; i < 128; ++i) table.seq128[i] = static_cast<int16_t>(i);
    return table;
}

static const auto kCertLookup = MakeCertLookup();

static uint16_t FloatToHalfBits(float f, bool roundUp) {
    if (f <= 0.0f) return 0u;
    if (f >= 65504.0f) return 0x7BFFu;
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const int exp32 = static_cast<int>((u >> 23) & 0xFFu) - 127;
    const uint32_t mant32 = u & 0x7FFFFFu;
    if (exp32 < -14) return roundUp ? 0x0400u : 0x0000u;
    const uint32_t exp16 = static_cast<uint32_t>(exp32 + 15);
    uint32_t mant16 = mant32 >> 13;
    const uint32_t rem = mant32 & 0x1FFFu;
    if (roundUp && rem != 0u) {
        ++mant16;
        if (mant16 == 0x400u) {
            mant16 = 0u;
            return static_cast<uint16_t>((exp16 + 1u) << 10);
        }
    }
    return static_cast<uint16_t>((exp16 << 10) | mant16);
}

static bool EnableBatchSchedule(gert::TilingContext *context) {
    // All MIX_AIV_1_0 kernels executing SyncAll<true>() require batch scheduling
    // to prevent multi-stream concurrent execution deadlocks.
    return context->SetScheduleMode(1) == ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingFunc(gert::TilingContext *context) {
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t num_cores_aiv = platform.GetCoreNumAiv();
    if (num_cores_aiv == 0) {
        return ge::GRAPH_FAILED;
    }

    const auto *x_shape_ptr = context->GetInputShape(0);
    const auto *y_shape_ptr = context->GetInputShape(1);
    const auto *ptr_x_shape_ptr = context->GetInputShape(2);
    const auto *ptr_y_shape_ptr = context->GetInputShape(3);
    const auto *x_desc = context->GetInputDesc(0);
    const auto *y_desc = context->GetInputDesc(1);
    if (!x_shape_ptr || !y_shape_ptr || !ptr_x_shape_ptr || !ptr_y_shape_ptr || !x_desc || !y_desc) {
        return ge::GRAPH_FAILED;
    }

    const auto &x_shape = x_shape_ptr->GetStorageShape();
    const auto &y_shape = y_shape_ptr->GetStorageShape();
    const auto &ptr_x_shape = ptr_x_shape_ptr->GetStorageShape();
    const auto &ptr_y_shape = ptr_y_shape_ptr->GetStorageShape();

    if (x_shape.GetDimNum() != 2 || y_shape.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const int64_t n = x_shape.GetDim(0);
    const int64_t d = x_shape.GetDim(1);
    const int64_t m = y_shape.GetDim(0);
    if (y_shape.GetDim(1) != d || (d != 2 && d != 3) || n < 0 || m < 0) {
        return ge::GRAPH_FAILED;
    }

    const int64_t rx = ptr_x_shape.GetShapeSize();
    const int64_t ry = ptr_y_shape.GetShapeSize();
    if (rx < 2 || ry < 2) {
        return ge::GRAPH_FAILED;
    }

    const ge::DataType dtype_x = x_desc->GetDataType();
    if ((dtype_x != ge::DT_FLOAT && dtype_x != ge::DT_FLOAT16) || y_desc->GetDataType() != dtype_x) {
        return ge::GRAPH_FAILED;
    }

    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    const float *attr_r = attrs ? attrs->GetFloat(0) : nullptr;
    const int64_t *attr_k = attrs ? attrs->GetInt(1) : nullptr;
    const bool *attr_ign = attrs ? attrs->GetBool(2) : nullptr;

    const float r = attr_r ? *attr_r : 1.0f;
    const int64_t max_num_neighbors = attr_k ? *attr_k : 32;
    const bool ignore_same_index = attr_ign ? *attr_ign : false;
    if (max_num_neighbors < 0) {
        return ge::GRAPH_FAILED;
    }

    const uint32_t width = (n + 63) & ~63;
    const float r2 = r * r;
    RadiusMode mode = MODE_GENERAL;
    int64_t blocks = m;
    const bool certGeometry = (dtype_x == ge::DT_FLOAT || dtype_x == ge::DT_FLOAT16) &&
                              max_num_neighbors == 4 && !ignore_same_index &&
                              n >= RADIUS_CERT_PREFIX && n <= 6144 &&
                              m >= int64_t(RADIUS_CERT_QUERIES) * num_cores_aiv && m * 64 >= RADIUS_CERT_BYTES &&
                              r2 >= RADIUS_CERT_MIN_R2 && r2 < 3.0e38f;
    // Positive radii remain valid when their FP32 square overflows to infinity.
    if (m == 0 || max_num_neighbors == 0 || n == 0 || !(r > 0.0f)) {
        mode = MODE_EMPTY_FILL;
        const int64_t slots = 2 * m * max_num_neighbors;
        constexpr int64_t EMPTY_CHUNK = 2560;
        if (slots <= EMPTY_CHUNK) {
            blocks = 1;
        } else {
            const int64_t maxEmptyBlk = slots <= 24 * 65536 ? 24 : static_cast<int64_t>(num_cores_aiv);
            blocks = std::min<int64_t>(maxEmptyBlk, (slots + EMPTY_CHUNK - 1) / EMPTY_CHUNK);
        }
    } else if ((d == 2 || d == 3) && n <= 1024 && m <= 2048 && rx <= 17 && ry <= 17 &&
               max_num_neighbors <= 64 && m <= int64_t(num_cores_aiv) * RADIUS_SMALL_QUERIES &&
               r > 0.0f && std::isfinite(r2)) {
        const int64_t work = n * m;
        const int64_t cap = work <= 16384 ? 4 : work <= 100000 ? 12 : num_cores_aiv;
        blocks = std::max(std::min(m, cap), (m + RADIUS_SMALL_QUERIES - 1) / RADIUS_SMALL_QUERIES);
        const int64_t cores = std::min<int64_t>(blocks, num_cores_aiv);
        const int64_t perCore = (m + cores - 1) / cores;
        if (d == 2) {
            const bool firstNeighbor = n >= 64 && n <= 128 && m >= 16 && (m & 15) == 0 &&
                                       m <= int64_t(num_cores_aiv) * 16 &&
                                       max_num_neighbors == 1 && rx == ry && rx <= 3 && !ignore_same_index;
            mode = firstNeighbor ? MODE_SMALL_D2 : MODE_SMALL_GENERIC_D2;
            if (firstNeighbor) {
                // Aligned 16-row tiles guarantee all cores prefetch Y at cycle 0 with zero tail tile.
                blocks = m / 16;
            }
        } else {
            const bool singleBatch = perCore * width <= RADIUS_SMALL_PLANE &&
                                     rx == 2 && ry == 2 && !ignore_same_index;
            mode = singleBatch ? MODE_SMALL_D3 : MODE_SMALL_GENERIC_D3;
        }
        if (mode == MODE_SMALL_D3 && work > 16384 && work <= 100000) {
            // Keep each core's compact IDs and coordinate planes in one UB wave.
            const int64_t capacity = std::min<int64_t>(RADIUS_SMALL_QUERIES, RADIUS_SMALL_D3_PLANE / width);
            blocks = std::max(std::min<int64_t>(m, 8), (m + capacity - 1) / capacity);
        }
    } else if (r > 0.0f && std::isfinite(r2) && rx == 2 && ry == 2 && m > 0 && m <= 8 && n >= 2048 &&
               max_num_neighbors > 0 && max_num_neighbors <= 256) {
        if (EnableBatchSchedule(context)) {
            // Few queries leave most AIVs idle. Give each AIV an ordered slice of N.
            mode = d == 2 ? MODE_NSPLIT_D2 : MODE_NSPLIT_D3;
            // Each shard stages one count inside the current query's first output row.
            blocks = std::min<int64_t>(num_cores_aiv, 2 * max_num_neighbors);
        } else {
            mode = MODE_GENERAL;
            blocks = std::min<int64_t>(m, static_cast<int64_t>(num_cores_aiv));
        }
    } else if (d == 3 && n >= RADIUS_EARLY_TILE && m <= RADIUS_EARLY_TILE &&
               num_cores_aiv >= RADIUS_EARLY_BRICKS &&
               rx <= 17 && ry <= 17 && max_num_neighbors <= 32 && r2 >= 1.17549435e-38f && r2 < 3.40282346e38f) {
        // The query batch fits in one UB tile. Each brick owns its output rows.
        mode = MODE_EARLY_D3;
        blocks = RADIUS_EARLY_BRICKS;
    } else if (d == 2 && m >= 1024 && rx <= 9 && ry <= 9 &&
               max_num_neighbors > 0 && max_num_neighbors <= 64 && n <= (rx - 1) * RadiusResidentLimit(2) &&
               std::isfinite(r2)) {
        const bool cert = rx == 2 && ry == 2 && certGeometry;
        if (cert && EnableBatchSchedule(context)) {
            mode = MODE_CERT_D2;
            blocks = std::min<int64_t>(num_cores_aiv, 32);
        } else {
            mode = MODE_RESIDENT_D2;
        }
    } else if (d == 3 && n <= 4096 && m >= 128 && rx <= 17 && ry <= 17 &&
               num_cores_aiv >= 16 && max_num_neighbors > 0 && max_num_neighbors <= 32 &&
               r > 0.0f && std::isfinite(r2)) {
        // Resident multi-batch 3D path (AIV_ONLY, zero SyncAll, contiguous out writes).
        mode = MODE_MB3D_B24;
        blocks = std::min<int64_t>(m, std::min<int64_t>(24, num_cores_aiv));
    } else if (d == 3 && rx == 2 && ry == 2 && num_cores_aiv >= 40 &&
               n >= 16384 && n <= 65535 && m > RADIUS_EARLY_TILE && m <= 8192 &&
               max_num_neighbors > 0 && max_num_neighbors <= 16 && !ignore_same_index &&
               r > 0.0f && r2 >= 1.17549435e-38f && r2 < 3.40282346e38f) {
        // Pure AIV_ONLY zero-SyncAll 40-brick pull with UB subcell exact FP32 scoring.
        mode = MODE_PULL_WIDE_D3;
        blocks = 40;
    } else if (d == 3 && rx == 2 && ry == 2 && max_num_neighbors == 8 && ignore_same_index &&
               n >= 8192 && n <= 32768 && m >= 8192 && m <= 32768 && num_cores_aiv >= 40 &&
               r > 0.0f && (dtype_x == ge::DT_FLOAT ? (r2 >= 1.17549435e-38f && r2 < 3.40282346e38f)
                                                    : (r2 >= 1e-3f && r2 < 30000.0f))) {
        // Pure AIV_ONLY zero-SyncAll 40-brick pull with 2x3x4 subcell 3-plane scoring.
        mode = MODE_PULL_FP16_D3;
        blocks = 40;
    } else if (rx <= 17 && ry <= 17 && max_num_neighbors > 0 && max_num_neighbors <= (d == 3 ? 64 : 32) &&
               r > 0.0f && r2 >= 1.17549435e-38f && r2 < 3.40282346e38f &&
               n > 1024 && m >= 128 && n * m > 150000) {
        // Wide single-batch 3D cooperative producer-halo path when `out` holds packed halo records.
        const bool prodHalo = d == 3 && rx == 2 && ry == 2 && num_cores_aiv >= 40 &&
                              max_num_neighbors <= 16 && n > 4096 && n <= 65534 &&
                              m > RADIUS_EARLY_TILE && m <= 5120 &&
                              16 * m * max_num_neighbors >= 14 * n + 4096;
        if (prodHalo && EnableBatchSchedule(context)) {
            mode = MODE_PRODHALO_WIDE_D3;
            blocks = 40;
        } else {
            // Short query groups leave UB space for a wider reference tile.
            const bool wide = d == 3 && max_num_neighbors <= 16 && m <= 128 * num_cores_aiv;
            mode = d == 2 ? MODE_BRICK_D2 : (wide ? MODE_WIDE_D3 : MODE_BRICK_D3);
        }
    } else if (max_num_neighbors <= 64 && r2 >= 1.17549435e-38f && r2 < 3.40282346e38f &&
               (rx > 17 || ry > 17 || (d == 2 && max_num_neighbors > 32 && n > 1024 && m >= 128 && n * m > 150000))) {
        mode = EnableBatchSchedule(context) ? MODE_BATCH_BRICK : MODE_GENERAL;
    } else if (max_num_neighbors > 64 &&
               m > 8 && n > 1024 && std::isfinite(r2)) {
        mode = EnableBatchSchedule(context) ? MODE_BATCH_BRICK : MODE_GENERAL;
    } else if (m <= 512 && n <= 1024) {
        // Retain the v3 fallback's block distribution.
        const int64_t work = n * m;
        blocks = std::min<int64_t>(m, work <= 16384 ? 4 : work <= 100000 ? 8 : num_cores_aiv);
    }
    if (mode == MODE_BRICK_D3 && max_num_neighbors == 8 && ignore_same_index) mode = MODE_BRICK_D3_SELF8;
    // Five 64-lane reference vectors and two 8-index output blocks per query.
    if (mode == MODE_SMALL_D3 && width == RADIUS_SHORT_WIDTH && m <= 256 &&
        max_num_neighbors == RADIUS_SHORT_K) {
        constexpr int64_t rows = RADIUS_SHORT_ROWS;
        if (m <= int64_t(num_cores_aiv) * rows) {
            blocks = (m + rows - 1) / rows;
            mode = MODE_SMALL_D3_LOCAL;
        }
    }
    const uint32_t used_cores = static_cast<uint32_t>(std::min<int64_t>(blocks, num_cores_aiv));
    // A padded singleton can reuse the ordinary launch tables. The device
    // checks the actual X/Y cuts before selecting the prepared implementation.
    RadiusMode singleton = MODE_BATCH_BRICK;
    if (mode == MODE_BATCH_BRICK && (rx > 17 || ry > 17) && max_num_neighbors <= 64 && n > 1024) {
        if (d == 3 && n >= RADIUS_EARLY_TILE && m <= RADIUS_EARLY_TILE &&
            used_cores == RADIUS_EARLY_BRICKS && max_num_neighbors <= 32)
            singleton = MODE_EARLY_D3;
        else if (d == 2 && dtype_x == ge::DT_FLOAT && certGeometry)
            singleton = MODE_CERT_D2;
        else if (d == 3 && max_num_neighbors <= 16 && m <= 128 * used_cores)
            singleton = MODE_WIDE_D3;
        else if (d == 3 && ignore_same_index && max_num_neighbors == 8)
            singleton = MODE_BRICK_D3_SELF8;
    }
    const RadiusMode tableMode = mode == MODE_BATCH_BRICK ? singleton : mode;
    ASCENDC_TPL_SEL_PARAM(context, static_cast<uint32_t>(mode));

    size_t tiling_bytes;
    if (mode == MODE_EMPTY_FILL) {
        auto *tiling = context->GetTilingData<RadiusEmptyTilingData>();
        if (!tiling) return ge::GRAPH_FAILED;
        const uint32_t slots = static_cast<uint32_t>(2 * m * max_num_neighbors);
        tiling->slots = slots;
        tiling->per_core = used_cores == 1 ? slots : (((slots + used_cores - 1) / used_cores) + 3u) & ~3u;
        tiling_bytes = sizeof(RadiusEmptyTilingData);
    } else if ((mode >= MODE_SMALL_D2 && mode <= MODE_SMALL_GENERIC_D3) || mode == MODE_SMALL_D3_LOCAL) {
        auto *tiling = context->GetTilingData<RadiusSmallTilingData>();
        if (!tiling) return ge::GRAPH_FAILED;
        tiling_bytes = sizeof(RadiusSmallTilingData);
        tiling->n = n;
        tiling->m = m;
        tiling->k = max_num_neighbors;
        tiling->width = width;
        tiling->rx = rx;
        tiling->ry = ry;
        tiling->base = m / used_cores;
        tiling->extra = m % used_cores;
        // Four queries always occupy an integral number of 32-byte mask blocks.
        tiling->max_queries = (RADIUS_SMALL_PLANE / tiling->width) & ~3u;
        tiling->ignore_same_index = ignore_same_index;
        tiling->r2 = r2;
    } else {
        RadiusTilingData *tiling;
        if (tableMode == MODE_CERT_D2) {
            auto *cert = context->GetTilingData<RadiusCertTiling>();
            if (!cert) return ge::GRAPH_FAILED;
            tiling = &cert->data;
            std::memcpy(&cert->firstFour, &kCertLookup, sizeof(kCertLookup));
        } else if (tableMode == MODE_EARLY_D3) {
            auto *early = context->GetTilingData<RadiusEarlyTilingData>();
            if (!early) return ge::GRAPH_FAILED;
            tiling = &early->data;
            const uint32_t phases[] = {0x49249249u, 0x92492492u, 0x24924924u};
            for (int i = 0; i < RADIUS_EARLY_RGB_WORDS; ++i) early->rgb[i] = phases[i % 3];
            for (int i = 0; i < RADIUS_EARLY_LANES; ++i) early->lanes[i] = i;
            // A packet holds previous hits at 0 and newly compacted hits at 32.
            const int pitch = (max_num_neighbors + 7) & ~7;
            for (int old = 0; old < max_num_neighbors; ++old) {
                for (int j = 0; j < pitch; ++j)
                    early->merge[old * pitch + j] = (j < old ? j : 32 + j - old) * sizeof(int32_t);
            }
        } else if (tableMode == MODE_MB3D_B24) {
            auto *mb3d = context->GetTilingData<RadiusMB3DTilingData>();
            if (!mb3d) return ge::GRAPH_FAILED;
            tiling = &mb3d->data;
            mb3d->r2LoBits = FloatToHalfBits(r2 * 0.9974f - 1.25e-4f, false);
            mb3d->r2HiBits = FloatToHalfBits(r2 * 1.0026f + 1.0e-6f, true);
            mb3d->pad = 0u;
        } else if (tableMode == MODE_PULL_FP16_D3) {
            auto *pull = context->GetTilingData<RadiusPullFP16TilingData>();
            if (!pull) return ge::GRAPH_FAILED;
            tiling = &pull->data;
            pull->r2LoBits = FloatToHalfBits(r2 * 0.9970f - 1.30e-4f, false);
            pull->r2HiBits = FloatToHalfBits(r2 * 1.0030f + 1.0e-5f, true);
            pull->pad = 0u;
        } else if (tableMode == MODE_PRODHALO_WIDE_D3) {
            auto *ph = context->GetTilingData<RadiusMB3DTilingData>();
            if (!ph) return ge::GRAPH_FAILED;
            tiling = &ph->data;
            ph->r2LoBits = FloatToHalfBits(r2 * 0.9974f - 1.25e-4f, false);
            ph->r2HiBits = FloatToHalfBits(r2 * 1.0026f + 1.0e-6f, true);
            ph->pad = 0u;
        } else {
            tiling = context->GetTilingData<RadiusTilingData>();
        }
        if (!tiling) return ge::GRAPH_FAILED;
        tiling->n = n;
        tiling->m = m;
        tiling->d = d;
        tiling->rx = rx;
        tiling->ry = ry;
        tiling->max_num_neighbors = max_num_neighbors;
        tiling->r = r;
        tiling->r2 = r2;
        tiling->ignore_same_index = ignore_same_index ? 1u : 0u;
        tiling->used_cores = used_cores;
        if (mode == MODE_BATCH_BRICK) {
            tiling->singleton_mode = singleton;
        } else if (mode == MODE_RESIDENT_D2) {
            tiling->staged_grid = max_num_neighbors <= 8 && n <= (rx - 1) * 6144;
        } else {
            tiling->staged_grid = 0;
        }
        tiling_bytes = tableMode == MODE_EARLY_D3
            ? offsetof(RadiusEarlyTilingData, merge) + max_num_neighbors * ((max_num_neighbors + 7) & ~7) * sizeof(uint32_t)
            : (tableMode == MODE_MB3D_B24 || tableMode == MODE_PRODHALO_WIDE_D3) ? sizeof(RadiusMB3DTilingData)
            : tableMode == MODE_PULL_FP16_D3 ? sizeof(RadiusPullFP16TilingData)
            : tableMode == MODE_CERT_D2 ? sizeof(RadiusCertTiling) : sizeof(RadiusTilingData);
    }

    context->GetRawTilingData()->SetDataSize(tiling_bytes);
    context->SetBlockDim(used_cores);
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context) {
    const gert::Shape *y_shape = context->GetInputShape(1);
    gert::Shape *out_shape = context->GetOutputShape(0);
    if (!y_shape || !out_shape || y_shape->GetDimNum() != 2) {
        return GRAPH_FAILED;
    }
    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    const int64_t *attr_k = attrs ? attrs->GetInt(1) : nullptr;
    const int64_t k = attr_k ? *attr_k : 32;
    out_shape->SetDimNum(2);
    out_shape->SetDim(0, 2);
    out_shape->SetDim(1, y_shape->GetDim(0) * k);
    return GRAPH_SUCCESS;
}
static graphStatus InferDataType(gert::InferDataTypeContext *context) {
    context->SetOutputDataType(0, ge::DT_INT64);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class Radius : public OpDef {
public:
    explicit Radius(const char *name) : OpDef(name) {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("ptr_x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("ptr_y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("r").AttrType(OPTIONAL).Float(1.0);
        this->Attr("max_num_neighbors").AttrType(OPTIONAL).Int(32);
        this->Attr("ignore_same_index").AttrType(OPTIONAL).Bool();
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};
OP_ADD(Radius);
}  // namespace ops
