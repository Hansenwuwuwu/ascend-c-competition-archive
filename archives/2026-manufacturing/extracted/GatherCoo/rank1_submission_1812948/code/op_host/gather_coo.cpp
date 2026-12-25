// Host侧Tiling实现（Opt37 Champion：全纯VectorCore + c01 bd=1 + c02 Zero-Barrier vshl0 bd=2 + c03 HYBRID b=48 r=6 + c04 bd=24 u64 Seg32+Taper + c05 b=160 r=6 +0B + c06 HYBRID b=24 r=6 +0B）
#include <algorithm>
#include <cstdint>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/gather_coo_tiling.h"
#include "../op_kernel/tiling_key_gather_coo.h"

namespace optiling {

static inline uint64_t AlignUp64(uint64_t x, uint64_t a) {
    return ((x + a - 1ULL) / a) * a;
}

static inline uint32_t GetElemSize(ge::DataType dt) {
    switch (dt) {
        case ge::DT_FLOAT:
        case ge::DT_INT32:
            return 4U;
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
            return 2U;
        case ge::DT_INT8:
            return 1U;
        default:
            return 4U;
    }
}

static ge::graphStatus TilingFunc(gert::TilingContext *context) {
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t num_cores_aiv = static_cast<uint32_t>(platform.GetCoreNumAiv());
    if (num_cores_aiv == 0U) {
        num_cores_aiv = 1U;
    }
    uint64_t ub_size = 196608ULL;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
    if (ub_size < 32768ULL) {
        ub_size = 32768ULL;
    }
    const uint64_t safe_ub = (ub_size > 4096ULL) ? (ub_size - 4096ULL) : (ub_size - 1024ULL);

    const gert::StorageShape *src_shape = context->GetInputShape(0);
    const gert::StorageShape *idx_shape = context->GetInputShape(1);
    const auto &src_dims = src_shape->GetStorageShape();
    const auto &idx_dims = idx_shape->GetStorageShape();

    const uint64_t M = static_cast<uint64_t>(src_dims.GetDim(0));
    const uint64_t K = static_cast<uint64_t>(src_dims.GetDim(1));
    const uint64_t E = static_cast<uint64_t>(idx_dims.GetDim(0));

    const ge::DataType src_dt = context->GetInputDesc(0)->GetDataType();
    const uint32_t elem_size = GetElemSize(src_dt);
    const uint64_t row_bytes64 = K * static_cast<uint64_t>(elem_size);
    const uint32_t row_bytes = static_cast<uint32_t>(row_bytes64);
    const uint32_t is_aligned32 = ((row_bytes & 31U) == 0U && row_bytes > 0U) ? 1U : 0U;
    const uint32_t row_stride_bytes = static_cast<uint32_t>(AlignUp64(std::max<uint64_t>(row_bytes64, 1ULL), 32ULL));
    const uint64_t src_bytes = M * row_bytes64;
    const uint64_t out_bytes = E * row_bytes64;

    uint32_t row_shift = 0U;
    if (row_bytes > 0U && (row_bytes & (row_bytes - 1U)) == 0U) {
        uint32_t tmp = row_bytes;
        while (tmp > 1U) {
            tmp >>= 1;
            ++row_shift;
        }
    }

    // 严格 512B 最小核间对齐（c05=4行512B, c03=1行512B, c06=1行1024B；严禁8KB/32KB对齐触发910B4 96MiB L2 Slice冲突！）
    uint32_t row_unit = 1U;
    if (is_aligned32 == 1U) {
        uint32_t align_rows = (row_bytes < 512U && (512U % row_bytes) == 0U) ? (512U / row_bytes) : ((row_bytes <= 2048U) ? 2U : 1U);
        if (align_rows > 1U && E >= 1024ULL && (out_bytes / 512ULL) >= 32ULL) {
            row_unit = align_rows;
        }
    } else if (row_bytes > 0U) {
        uint32_t g = row_bytes;
        uint32_t b = 32U;
        while (b != 0U) {
            uint32_t t = g % b;
            g = b;
            b = t;
        }
        row_unit = 32U / g;
    }

    uint64_t total_units = (E > 0ULL) ? ((E + static_cast<uint64_t>(row_unit) - 1ULL) / static_cast<uint64_t>(row_unit)) : 0ULL;

    uint32_t mode = 0U;
    uint32_t used_cores = 1U;
    uint32_t idx_chunk = 8U;
    uint32_t max_batch = 1U;
    uint32_t ring_num = 2U;
    uint32_t flags = 0U;

    if (E == 0ULL || M == 0ULL || K == 0ULL) {
        mode = 0U;
        used_cores = 1U;
    } else {
        // 1) Zero-Tiling-GM Ultra-Low-Latency Small-Table Fast Paths (all other small shapes route to MODE 3 use_vgb!)
        if (row_bytes == 32U && M == 128ULL && E == 256ULL && src_dt != ge::DT_FLOAT16 && src_dt != ge::DT_INT8 && num_cores_aiv >= 2U) {
            mode = 1U;
            used_cores = 2U;
            row_unit = 1U;
            total_units = E;
            idx_chunk = 128U;
            max_batch = 128U;
        } else if (row_bytes == 16U && M == 128ULL && E == 256ULL && src_dt != ge::DT_INT8 && num_cores_aiv >= 2U) {
            mode = 2U;
            used_cores = 2U;
            row_unit = 1U;
            total_units = E;
            idx_chunk = 128U;
            max_batch = 128U;
        } else if (row_bytes == 128U && M == 64ULL && E == 128ULL && num_cores_aiv >= 2U) {
            mode = (src_dt == ge::DT_FLOAT16) ? 1U : 6U;
            used_cores = 2U;
            row_unit = 1U;
            total_units = E;
            idx_chunk = 64U;
            max_batch = 64U;
        } else if (row_bytes == 256U && M == 64ULL && E == 128ULL && num_cores_aiv >= 2U) {
            mode = 10U;
            used_cores = 2U;
            row_unit = 1U;
            total_units = E;
            idx_chunk = 64U;
            max_batch = 64U;
        }

        // 2) Generic Compact Small-Table UB-Resident 1-Shot Paths (zero loop, <= 1 I-Cache block, bd <= 2):
        //   - MODE 18: 8B/row uint16 vgather (src_bytes <= 128KB, 32B-aligned src, E % 64 == 0, E <= 512)
        //   - MODE 22: 64B/row 2-pass vgatherb (src_bytes <= 128KB, E % 16 == 0, E <= 512)
        if (mode == 0U && row_bytes == 8U && src_bytes > 0ULL && src_bytes <= 131072ULL &&
            (src_bytes & 31ULL) == 0ULL && E >= 64ULL && E <= 512ULL && (E & 63ULL) == 0ULL && M <= 65535ULL) {
            uint32_t uc = (num_cores_aiv >= 2U) ? 2U : 1U;
            if ((E / uc) <= 256ULL) {
                mode = (src_dt == ge::DT_INT8) ? 2U : 18U;
                used_cores = uc;
                row_unit = 1U;
                total_units = E;
                idx_chunk = static_cast<uint32_t>(E / uc);
                max_batch = idx_chunk;
            }
        }
        if (mode == 0U && row_bytes == 64U && src_bytes > 0ULL && src_bytes <= 131072ULL &&
            E >= 16ULL && E <= 512ULL && (E & 15ULL) == 0ULL && M <= 65535ULL) {
            uint32_t uc = (num_cores_aiv >= 2U && E >= 32ULL) ? 2U : 1U;
            if ((E / uc) <= 256ULL) {
                mode = (src_dt == ge::DT_INT8 && src_bytes <= 61440ULL) ? 1U : 22U;
                used_cores = uc;
                row_unit = 1U;
                total_units = E;
                idx_chunk = static_cast<uint32_t>(E / uc);
                max_batch = idx_chunk;
            }
        }

        // 3) MODE 3: 多核流式 UB 常驻引擎（src <= 136KB，覆盖其他小表及大 E 至 4e6）
        const uint64_t src_ub_bytes = M * static_cast<uint64_t>(row_stride_bytes);
        if (mode == 0U && src_ub_bytes <= 139264ULL && src_ub_bytes + 8192ULL <= safe_ub) {
            uint64_t ub_rem = safe_ub - src_ub_bytes;
            bool use_vgb = (row_stride_bytes <= 512U && row_bytes >= 8U);
            uint64_t denom = 2ULL * (static_cast<uint64_t>(row_stride_bytes) + 4ULL);
            uint64_t chunk_max = ub_rem / std::max<uint64_t>(denom, 1ULL);
            if (use_vgb) {
                chunk_max = std::min<uint64_t>(chunk_max, 2040ULL);
                chunk_max = (chunk_max / 8ULL) * 8ULL;
                if (chunk_max < 8ULL) {
                    use_vgb = false;
                }
            }
            if (!use_vgb) {
                chunk_max = std::min<uint64_t>(chunk_max, 4096ULL);
                chunk_max = (chunk_max / 8ULL) * 8ULL;
            }
            if (chunk_max >= 8ULL) {
                uint64_t per_core_target = std::max<uint64_t>(16384ULL, src_ub_bytes);
                uint64_t max_c = std::min<uint64_t>(static_cast<uint64_t>(num_cores_aiv), 32ULL);
                if (out_bytes < 262144ULL && E < 4096ULL) {
                    max_c = std::min<uint64_t>(max_c, 8ULL);
                } else if (out_bytes < 4194304ULL && E < 32768ULL) {
                    max_c = std::min<uint64_t>(max_c, 20ULL);
                }
                uint64_t c_by_out = std::max<uint64_t>(1ULL, (out_bytes + per_core_target - 1ULL) / per_core_target);
                uint64_t c_by_e = std::max<uint64_t>(1ULL, (E + 255ULL) / 256ULL);
                uint64_t want_c = std::max<uint64_t>(c_by_out, c_by_e);
                used_cores = static_cast<uint32_t>(std::min<uint64_t>(total_units, std::min<uint64_t>(max_c, want_c)));
                if (used_cores == 0U) used_cores = 1U;
                uint64_t max_u = (total_units + used_cores - 1ULL) / used_cores;
                uint64_t max_rows = std::min<uint64_t>(E, max_u * static_cast<uint64_t>(row_unit));
                uint64_t chunk = std::min<uint64_t>(chunk_max, AlignUp64(std::max<uint64_t>(max_rows, 8ULL), 8ULL));
                if (use_vgb) {
                    uint64_t c_pad64 = AlignUp64(chunk, 64ULL);
                    while (chunk >= 8ULL && src_ub_bytes + 2ULL * c_pad64 * 4ULL + 2ULL * chunk * row_stride_bytes > safe_ub) {
                        chunk -= 8ULL;
                        c_pad64 = AlignUp64(chunk, 64ULL);
                    }
                } else {
                    while (chunk >= 8ULL && src_ub_bytes + 2ULL * AlignUp64(chunk * 4ULL, 32ULL) + 2ULL * chunk * row_stride_bytes > safe_ub) {
                        chunk -= 8ULL;
                    }
                }
                if (chunk >= 8ULL) {
                    mode = 3U;
                    max_batch = static_cast<uint32_t>(chunk);
                    idx_chunk = static_cast<uint32_t>(chunk);
                    if (use_vgb) {
                        flags |= 2U;
                    }
                }
            }
        }

        // 4) 纯 AIV 流式 DMA 矩阵：MODE 5 (c04), MODE 9 (c03 512B), MODE 7 (c05 128B), MODE 8 (c06 1024B), MODE 4 (通用对齐), MODE 0 (通用回退)
        if (mode == 0U) {
            uint64_t core_cap = std::min<uint64_t>(static_cast<uint64_t>(num_cores_aiv), 20ULL);
            if (static_cast<uint64_t>(num_cores_aiv) > 20ULL) {
                if (E >= 32768ULL || out_bytes >= 16777216ULL) {
                    // c05 / c06: Wave-1 满 32 AIV（16 物理 AICore）
                    core_cap = std::min<uint64_t>(static_cast<uint64_t>(num_cores_aiv), 32ULL);
                } else if (out_bytes >= 2097152ULL || E >= 8192ULL) {
                    // c03 (E=16384, out=8MB): bd=24（不变量标尺 #2，与 Probe-A/B/C 完全一致！）
                    core_cap = std::min<uint64_t>(static_cast<uint64_t>(num_cores_aiv), 24ULL);
                } else {
                    // Probe-D c04 (E=4096, out=512KB): 首次官测 Seg16+Taper+256B错位 @ bd=24（每核176/160行，减负15.4%！）
                    core_cap = std::min<uint64_t>(static_cast<uint64_t>(num_cores_aiv), 24ULL);
                }
            }
            uint64_t c_bytes = std::max<uint64_t>(1ULL, (out_bytes + 16383ULL) / 16384ULL);
            uint64_t c_rows = std::max<uint64_t>(1ULL, (E + 255ULL) / 256ULL);
            if (is_aligned32 == 1U && row_shift > 0U && row_bytes >= 256U && E <= 512ULL) {
                uint64_t c_tiny = std::min<uint64_t>(4ULL, std::max<uint64_t>(1ULL, (out_bytes + 8191ULL) / 8192ULL));
                c_bytes = std::max<uint64_t>(c_bytes, c_tiny);
            }
            uint64_t c_work = std::max<uint64_t>(c_bytes, c_rows);

            // 4a) MODE 5: 零分支全预取 Direct-GM u64 seg4(512B) + 单次64b加载（c04 @ bd=20, ru=16！）
            if (is_aligned32 == 1U && row_bytes == 128U && src_bytes <= 2097152ULL &&
                E >= 16ULL && E <= 1048575ULL && (E % 16ULL) == 0ULL) {
                uint64_t tu16 = E / 16ULL;
                uint32_t uc5 = static_cast<uint32_t>(std::min<uint64_t>(tu16, std::min<uint64_t>(core_cap, c_work)));
                if (uc5 == 0U) uc5 = 1U;
                uint64_t max_u16 = (tu16 + uc5 - 1ULL) / uc5;
                uint64_t max_r16 = max_u16 * 16ULL;
                if (E == 4096ULL && uc5 == 24U && max_r16 <= 256ULL && 3072ULL + max_u16 * 2560ULL <= safe_ub &&
                    (tu16 / uc5) <= 4095ULL && (tu16 % uc5) <= 255ULL) {
                    mode = 11U;
                    row_unit = 16U;
                    total_units = tu16;
                    used_cores = uc5;
                    idx_chunk = 16U;
                    max_batch = 4U;
                    ring_num = 4U;
                }
            }

            if (mode == 0U) {
                used_cores = static_cast<uint32_t>(std::min<uint64_t>(total_units, std::min<uint64_t>(core_cap, c_work)));
                if (used_cores == 0U) used_cores = 1U;

                uint64_t max_u = (total_units + used_cores - 1ULL) / used_cores;
                uint64_t max_core_rows = std::min<uint64_t>(E, max_u * row_unit);

                // 4b) MODE 9: 512B/row <=2MiB medium-table engine (bd=24, src <= 2 MiB)
                if (is_aligned32 == 1U && row_bytes == 512U && E == 16384ULL && used_cores == 24U && src_bytes <= 2097152ULL &&
                    ((total_units / used_cores) * row_unit) >= 66ULL && max_core_rows <= 8184ULL) {
                    uint64_t sc_chunk = AlignUp64(max_core_rows + 7ULL, 64ULL);
                    uint64_t sc_idx_ub = AlignUp64(sc_chunk * 4ULL, 256ULL);
                    uint32_t b_spec = 48U;
                    uint32_t r_spec = 6U;
                    if (sc_idx_ub <= 40960ULL &&
                        sc_idx_ub + static_cast<uint64_t>(r_spec) * (static_cast<uint64_t>(b_spec) * 512ULL + 128ULL) <= safe_ub) {
                        mode = 9U;
                        idx_chunk = static_cast<uint32_t>(sc_chunk);
                        max_batch = b_spec;
                        ring_num = r_spec;
                        flags |= (1U | 4U);
                    }
                }

                // 4c) MODE 12: Opt81 Zero-TP + switch(slot) + +256B 256B-aligned 24KB ring c05 (E==200000, bd=32)
                if (mode == 0U && is_aligned32 == 1U && row_bytes == 128U && row_unit == 4U && E == 200000ULL && used_cores == 32U && src_bytes < 0x7FFFFFFFULL &&
                    ((total_units / used_cores) * row_unit) >= 200ULL && max_core_rows >= 256ULL && max_core_rows <= 7104ULL) {
                    uint64_t sc_chunk = AlignUp64(max_core_rows + 7ULL, 64ULL);
                    uint64_t sc_idx_ub = AlignUp64(sc_chunk * 4ULL, 256ULL);
                    uint32_t b_spec = 192U;
                    uint32_t r_spec = 6U;
                    if (sc_idx_ub <= 28672ULL &&
                        sc_idx_ub + static_cast<uint64_t>(r_spec) * (static_cast<uint64_t>(b_spec) * 128ULL + 160ULL) <= safe_ub) {
                        mode = 12U;
                        idx_chunk = static_cast<uint32_t>(sc_chunk);
                        max_batch = b_spec;
                        ring_num = r_spec;
                        flags |= (1U | 4U);
                    }
                }

                // 4d) MODE 8: Opt85 E3 Zero-TP + switch(slot) + +96B coprime 3-sector c06 (E==50000, bd=32)
                if (mode == 0U && is_aligned32 == 1U && row_bytes == 1024U && E == 50000ULL && used_cores == 32U && src_bytes < 0x7FFFFFFFULL &&
                    ((total_units / used_cores) * row_unit) >= 42ULL && max_core_rows <= 8184ULL) {
                    uint64_t sc_chunk = AlignUp64(max_core_rows + 7ULL, 64ULL);
                    uint64_t sc_idx_ub = AlignUp64(sc_chunk * 4ULL, 256ULL);
                    uint32_t b_spec = 24U;
                    uint32_t r_spec = 6U;
                    if (sc_idx_ub <= 40960ULL &&
                        sc_idx_ub + static_cast<uint64_t>(r_spec) * (static_cast<uint64_t>(b_spec) * 1024ULL + 96ULL) <= safe_ub) {
                        mode = 8U;
                        idx_chunk = static_cast<uint32_t>(sc_chunk);
                        max_batch = b_spec;
                        ring_num = r_spec;
                        flags |= (1U | 4U);
                    }
                }

                // 4d2) Generic Small-Medium L2 Fast Paths (row_bytes in {32, 64, 128}):
                //   - MODE 19 (32B, src <= 2MiB): Compact True-ZB 2-Stage Native Pair VMM @ bd=24 (<= 256 rows/core)
                //   - MODE 20 (64B, src <= 2MiB): Compact True-ZB 2-Stage Native Pair VMM @ bd=24 (<= 256 rows/core)
                //   - MODE 21 (128B): Uniform 0-Bank Single-Call vgatherb + 4-in/3-out 10KB Native-Pair VMM Ring @ bd=24 (<= 2048 rows/core)
                if (mode == 0U && is_aligned32 == 1U && row_bytes == 32U &&
                    src_bytes <= 2097152ULL && E >= 1024ULL && E <= 32768ULL) {
                    uint32_t uc = static_cast<uint32_t>(std::min<uint64_t>(static_cast<uint64_t>(num_cores_aiv), 24ULL));
                    uint64_t tu = (E + 15ULL) / 16ULL;
                    if (uc > tu) uc = static_cast<uint32_t>(tu);
                    if (uc == 0U) uc = 1U;
                    uint64_t max_u = (tu + uc - 1ULL) / uc;
                    uint64_t max_r = std::min<uint64_t>(E, max_u * 16ULL);
                    if (max_r <= 256ULL && (tu / uc) <= 4095ULL && (tu % uc) <= 255ULL && E <= 1048575ULL) {
                        mode = 19U;
                        row_unit = 16U;
                        total_units = tu;
                        used_cores = uc;
                        idx_chunk = static_cast<uint32_t>(max_r);
                        max_batch = 48U;
                        ring_num = 2U;
                    }
                }
                if (false && mode == 0U && is_aligned32 == 1U && row_bytes == 64U &&
                    src_bytes <= 2097152ULL && E >= 1024ULL && E <= 32768ULL) {
                    uint32_t uc = static_cast<uint32_t>(std::min<uint64_t>(static_cast<uint64_t>(num_cores_aiv), 24ULL));
                    uint64_t tu = (E + 15ULL) / 16ULL;
                    if (uc > tu) uc = static_cast<uint32_t>(tu);
                    if (uc == 0U) uc = 1U;
                    uint64_t max_u = (tu + uc - 1ULL) / uc;
                    uint64_t max_r = std::min<uint64_t>(E, max_u * 16ULL);
                    if (max_r <= 256ULL && (tu / uc) <= 4095ULL && (tu % uc) <= 255ULL && E <= 1048575ULL) {
                        mode = 20U;
                        row_unit = 16U;
                        total_units = tu;
                        used_cores = uc;
                        idx_chunk = static_cast<uint32_t>(max_r);
                        max_batch = 48U;
                        ring_num = 2U;
                    }
                }
                if (mode == 0U && is_aligned32 == 1U && row_bytes == 128U &&
                    src_bytes > 0ULL && src_bytes <= 524288ULL && out_bytes >= 1048576ULL && E >= 1024ULL && E <= 32768ULL) {
                    const uint32_t uc = static_cast<uint32_t>(std::min<uint64_t>(static_cast<uint64_t>(num_cores_aiv), 24ULL));
                    const uint32_t ru30 = 4U;  // 512B L2-slice coprime unit
                    const uint64_t tu = (E + static_cast<uint64_t>(ru30) - 1ULL) / static_cast<uint64_t>(ru30);
                    const uint32_t use_c = (uc > tu) ? static_cast<uint32_t>(std::max<uint64_t>(1ULL, tu)) : std::max<uint32_t>(1U, uc);
                    const uint64_t upc30 = tu / use_c;
                    const uint64_t max_u = (tu + use_c - 1ULL) / use_c;
                    const uint64_t max_r = std::min<uint64_t>(E, max_u * static_cast<uint64_t>(ru30));
                    if (max_r <= 768ULL && upc30 <= 4095ULL && (tu % use_c) <= 255ULL && E <= 1048575ULL) {
                        mode = 31U;
                        row_unit = ru30;
                        total_units = tu;
                        used_cores = use_c;
                        idx_chunk = static_cast<uint32_t>(max_r);
                        max_batch = 256U;
                        ring_num = 4U;
                    }
                }
                if (mode == 0U && is_aligned32 == 1U && row_bytes == 128U &&
                    src_bytes <= 2097152ULL && E >= 1024ULL && E <= 32768ULL) {
                    uint32_t target_cores = (out_bytes >= 1048576ULL) ? 24U : 20U;
                    uint32_t ru21 = (out_bytes >= 1048576ULL) ? 4U : 8U;  // 512B L2-slice coprime unit for >=1MB out!
                    uint32_t uc = static_cast<uint32_t>(std::min<uint64_t>(static_cast<uint64_t>(num_cores_aiv), target_cores));
                    uint64_t tu = (E + static_cast<uint64_t>(ru21) - 1ULL) / static_cast<uint64_t>(ru21);
                    if (uc > tu) uc = static_cast<uint32_t>(tu);
                    if (uc == 0U) uc = 1U;
                    uint64_t upc21 = tu / uc;
                    uint64_t max_u = (tu + uc - 1ULL) / uc;
                    uint64_t max_r = std::min<uint64_t>(E, max_u * static_cast<uint64_t>(ru21));
                    if (max_r <= 2048ULL && upc21 <= 4095ULL && (tu % uc) <= 255ULL && E <= 1048575ULL) {
                        mode = 21U;
                        row_unit = ru21;
                        total_units = tu;
                        used_cores = uc;
                        idx_chunk = static_cast<uint32_t>(max_r);
                        max_batch = 160U;
                        ring_num = 4U;
                    }
                }

                // 4d-ext1) Generic 256B Compact Native 0.50 cmd/row VMM + Single-vbrcb 0-Bank vgatherb (MODE 28, src <= 2 MiB, bd=24, ru=2 coprime)
                if (mode == 0U && is_aligned32 == 1U && row_bytes == 256U &&
                    src_bytes >= 262144ULL && src_bytes <= 2097120ULL && E >= 1024ULL && E <= 1048575ULL) {
                    const uint64_t cap_vmm = std::min<uint64_t>(static_cast<uint64_t>(num_cores_aiv), 24ULL);
                    const uint32_t ru_f = 2U;  // 512B L2-cacheline granularity -> 16-way L2-slice coprime!
                    const uint64_t tu_f = (E + static_cast<uint64_t>(ru_f) - 1ULL) / static_cast<uint64_t>(ru_f);
                    uint32_t vmm_cores = static_cast<uint32_t>(std::min<uint64_t>(tu_f, std::min<uint64_t>(cap_vmm, c_work)));
                    if (vmm_cores == 0U) vmm_cores = 1U;
                    const uint64_t upc_f = tu_f / vmm_cores;
                    const uint64_t rem_f = tu_f % vmm_cores;
                    const uint64_t max_u_f = (tu_f + static_cast<uint64_t>(vmm_cores) - 1ULL) / static_cast<uint64_t>(vmm_cores);
                    const uint64_t max_r_f = std::min<uint64_t>(E, max_u_f * static_cast<uint64_t>(ru_f));
                    const uint64_t rem_f_rows = (max_r_f > 64ULL) ? (max_r_f - 64ULL) : 0ULL;
                    const uint64_t p_rpts_f = ((rem_f_rows >> 1) + 63ULL) >> 6;
                    const uint64_t meta_f = std::max<uint64_t>(256ULL, p_rpts_f * 256ULL);
                    const uint64_t ring_base_f = AlignUp64(meta_f * 3ULL + 3328ULL, 256ULL);
                    const uint64_t ring_tot_f = 6ULL * (64ULL * 256ULL + 160ULL) + 64ULL * 256ULL;
                    if (max_r_f >= 80ULL && p_rpts_f >= 1ULL && p_rpts_f <= 255ULL &&
                        ring_base_f + ring_tot_f <= safe_ub && upc_f <= 4095ULL && rem_f <= 255ULL) {
                        mode = 28U;
                        row_unit = ru_f;
                        total_units = tu_f;
                        used_cores = vmm_cores;
                        idx_chunk = static_cast<uint32_t>(AlignUp64(max_r_f, 64ULL));
                        max_batch = 64U;
                        ring_num = 4U;
                        flags |= (1U | 4U);
                    }
                }

                // 4d-ext1b) Generic 256B / 512B wide-row branchless 0.50 cmd/row VecMinMaxPair + Single-vbrcb 0-bank vgatherb (MODE 24 / 25)
                // Uniform 24 AIV (12 groups 0..11, ZERO Group-12 +1.35us cliff!) + 512B L2-slice coprime row_unit.
                if (mode == 0U && is_aligned32 == 1U && (row_bytes == 256U || row_bytes == 512U) &&
                    src_bytes >= 262144ULL && src_bytes < 0x7FFFFFFFULL && E >= 1024ULL) {
                    const uint64_t cap_wide = std::min<uint64_t>(static_cast<uint64_t>(num_cores_aiv), 24ULL);
                    const uint32_t ru_s = 2U;  // 512B/1024B even-row unit -> 16-way L2-slice coprime & zero odd startRow!
                    const uint64_t tu_s = (E + static_cast<uint64_t>(ru_s) - 1ULL) / static_cast<uint64_t>(ru_s);
                    uint32_t stream_cores = static_cast<uint32_t>(std::min<uint64_t>(tu_s, std::min<uint64_t>(cap_wide, c_work)));
                    if (stream_cores == 0U) stream_cores = 1U;
                    const uint64_t max_u_s = (tu_s + static_cast<uint64_t>(stream_cores) - 1ULL) / static_cast<uint64_t>(stream_cores);
                    const uint64_t max_r_s = std::min<uint64_t>(E, max_u_s * static_cast<uint64_t>(ru_s));
                    const uint32_t b_s = (row_bytes == 256U) ? 80U : 48U;
                    const uint32_t h_s = (row_bytes == 256U) ? 32U : 16U;
                    const uint64_t n_slots_s = 6ULL;  // 4-in / 2-out
                    const uint64_t slot_stride_s = static_cast<uint64_t>(b_s) * static_cast<uint64_t>(row_bytes) + 160ULL;
                    const uint64_t rem_max = (max_r_s > static_cast<uint64_t>(h_s)) ? (max_r_s - static_cast<uint64_t>(h_s)) : 0ULL;
                    const uint64_t p_rpts_max = ((rem_max >> 1) + 63ULL) >> 6;
                    const uint64_t meta_bytes_max = std::max<uint64_t>(256ULL, p_rpts_max * 256ULL);
                    const uint64_t exp_bytes_s = (row_bytes == 256U) ? 1280ULL : 768ULL;
                    const uint64_t ring_base_max = AlignUp64(meta_bytes_max * 3ULL + 1280ULL + exp_bytes_s * 2ULL, 256ULL);
                    const uint64_t ring_total = n_slots_s * slot_stride_s + static_cast<uint64_t>(h_s) * static_cast<uint64_t>(row_bytes);
                    const uint64_t idx_tmp_need = AlignUp64(rem_max * 4ULL, 256ULL) + 2ULL * meta_bytes_max;
                    if (max_r_s >= static_cast<uint64_t>(h_s) + 16ULL &&
                        p_rpts_max >= 1ULL && p_rpts_max <= 255ULL &&
                        idx_tmp_need <= n_slots_s * slot_stride_s &&
                        ring_base_max + ring_total <= safe_ub) {
                        mode = (row_bytes == 256U) ? 24U : 25U;
                        row_unit = ru_s;
                        total_units = tu_s;
                        used_cores = stream_cores;
                        idx_chunk = static_cast<uint32_t>(AlignUp64(max_r_s, 64ULL));
                        max_batch = b_s;
                        ring_num = 4U;
                        flags |= (1U | 4U);
                    }
                }

                // 4d-ext2) Generic 32B / 64B narrow-row large-stream 0.50 cmd/row VecMinMaxPair + vgatherb (MODE 26 / MODE 27)
                // Zero workspace; 28 AIV (14 groups + Group-12/13 late-wakeup waterfill) + 4-in/2-out 16KB ring + HROWS=64.
                if (mode == 0U && is_aligned32 == 1U && (row_bytes == 32U || row_bytes == 64U) &&
                    src_bytes > 139264ULL && src_bytes < 0x7FFFFFFFULL && E >= 32768ULL) {
                    const uint64_t cap_narrow = std::min<uint64_t>(static_cast<uint64_t>(num_cores_aiv), 28ULL);
                    const uint32_t ru_n = (row_bytes == 32U) ? 16U : 8U;  // exact 512B L2 cacheline ownership per core!
                    const uint64_t tu_n = (E + static_cast<uint64_t>(ru_n) - 1ULL) / static_cast<uint64_t>(ru_n);
                    uint32_t narrow_cores = static_cast<uint32_t>(std::min<uint64_t>(tu_n, std::min<uint64_t>(cap_narrow, c_work)));
                    if (narrow_cores == 0U) narrow_cores = 1U;
                    const uint64_t upc_n = tu_n / static_cast<uint64_t>(narrow_cores);
                    uint64_t wf_extra_u = 0ULL;
                    if (narrow_cores == 28U) {
                        const uint64_t wf_f = (row_bytes == 32U) ? 4ULL : 8ULL;
                        if (upc_n >= 6ULL * wf_f + 16ULL) wf_extra_u = wf_f;
                    } else if (narrow_cores == 32U) {
                        const uint64_t wf_u = (row_bytes == 32U) ? 1ULL : 2ULL;
                        if (upc_n >= 32ULL * wf_u + 16ULL) wf_extra_u = 9ULL * wf_u;
                    }
                    const uint64_t max_u_n = (tu_n + static_cast<uint64_t>(narrow_cores) - 1ULL) / static_cast<uint64_t>(narrow_cores) + wf_extra_u;
                    const uint64_t max_r_n = std::min<uint64_t>(E, max_u_n * static_cast<uint64_t>(ru_n));
                    const uint32_t b_n = (row_bytes == 32U) ? 512U : 256U;
                    const uint32_t h_n = 64U;
                    const uint64_t slot_stride_n = static_cast<uint64_t>(b_n) * static_cast<uint64_t>(row_bytes) + 160ULL;
                    const uint64_t rem_max = (max_r_n > static_cast<uint64_t>(h_n)) ? (max_r_n - static_cast<uint64_t>(h_n)) : 0ULL;
                    const uint64_t p_rpts_max = ((rem_max >> 1) + 63ULL) >> 6;
                    const uint64_t meta_bytes_max = std::max<uint64_t>(256ULL, p_rpts_max * 256ULL);
                    const uint64_t vec_tbl_bytes = static_cast<uint64_t>(b_n >> 1) * 4ULL;
                    const uint64_t ring_base_max = AlignUp64(meta_bytes_max * 3ULL + vec_tbl_bytes * 4ULL, 256ULL);
                    const uint64_t ring_total = 6ULL * slot_stride_n + static_cast<uint64_t>(h_n) * static_cast<uint64_t>(row_bytes);
                    const uint64_t idx_tmp_need = AlignUp64(rem_max * 4ULL, 256ULL) + 2ULL * meta_bytes_max;
                    if (max_r_n >= static_cast<uint64_t>(h_n) + 16ULL &&
                        p_rpts_max >= 1ULL && p_rpts_max <= 255ULL &&
                        idx_tmp_need <= 6ULL * slot_stride_n &&
                        ring_base_max + ring_total <= safe_ub) {
                        mode = (row_bytes == 32U) ? 26U : 27U;
                        row_unit = ru_n;
                        total_units = tu_n;
                        used_cores = narrow_cores;
                        idx_chunk = static_cast<uint32_t>(AlignUp64(max_r_n, 64ULL));
                        max_batch = b_n;
                        ring_num = 4U;
                        flags |= (1U | 4U);
                    }
                }

                uint32_t pref_ring = (is_aligned32 == 1U) ? 6U : 2U;
                uint32_t target_bytes = (is_aligned32 == 1U) ? ((row_stride_bytes >= 512U) ? 28672U : 24576U) : 32768U;
                const uint64_t slot_pad = 160ULL;

                // 4e) MODE 4: 通用对齐单块干净 2-stage u64 + +256B 槽错位 6 槽环
                if (mode == 0U && is_aligned32 == 1U && src_bytes < 0x7FFFFFFFULL && max_core_rows <= 8184ULL) {
                    uint64_t sc_chunk = AlignUp64(std::max<uint64_t>(max_core_rows + 7ULL, 1ULL), 64ULL);
                    uint64_t sc_idx_ub = AlignUp64(sc_chunk * 4ULL, 256ULL);
                    uint64_t min_data_need = std::min<uint64_t>(
                        static_cast<uint64_t>(pref_ring) * (std::max<uint64_t>(target_bytes, row_stride_bytes * 2ULL) + slot_pad),
                        safe_ub - 32768ULL);
                    if (sc_idx_ub <= 40960ULL && sc_idx_ub + min_data_need <= safe_ub) {
                        uint64_t data_budget = safe_ub - sc_idx_ub;
                        ring_num = pref_ring;
                        while (ring_num > 2U && (data_budget / ring_num) < static_cast<uint64_t>(row_stride_bytes) * 2ULL + slot_pad) {
                            --ring_num;
                        }
                        uint64_t per_slot = (data_budget / ring_num > slot_pad) ? (data_budget / ring_num - slot_pad) : 0ULL;
                        uint32_t max_batch_ub = static_cast<uint32_t>(per_slot / static_cast<uint64_t>(row_stride_bytes));
                        if (max_batch_ub < 1U) max_batch_ub = 1U;
                        if (max_batch_ub > 1024U) max_batch_ub = 1024U;
                        uint32_t batch_by_bytes = std::max<uint32_t>(8U, target_bytes / row_stride_bytes);
                        max_batch = std::min<uint32_t>(max_batch_ub, batch_by_bytes);
                        if (max_core_rows >= 32ULL) {
                            uint32_t div_n = (ring_num >= 6U) ? 9U : (ring_num * 2U);
                            uint32_t desired = static_cast<uint32_t>((max_core_rows + div_n - 1ULL) / div_n);
                            desired = static_cast<uint32_t>(AlignUp64(std::max<uint32_t>(8U, desired), 8ULL));
                            if (desired < max_batch) {
                                max_batch = desired;
                            }
                        }
                        if (max_batch >= 2U) max_batch &= ~1U;
                        if (max_batch < 1U) max_batch = 1U;
                        while (sc_idx_ub + static_cast<uint64_t>(ring_num) * (static_cast<uint64_t>(max_batch) * row_stride_bytes + slot_pad) > safe_ub && max_batch > 2U) {
                            max_batch -= 2U;
                        }
                        if (sc_idx_ub + static_cast<uint64_t>(ring_num) * (static_cast<uint64_t>(max_batch) * row_stride_bytes + slot_pad) <= safe_ub) {
                            mode = 4U;
                            idx_chunk = static_cast<uint32_t>(sc_chunk);
                            flags |= (1U | 4U);
                        }
                    }
                }

                // 4f) Fallback MODE 0: 通用多块 / >2GB / 非对齐流式 DMA
                if (mode == 0U) {
                    bool use_vec_off = (is_aligned32 == 1U && src_bytes < 0x7FFFFFFFULL && max_core_rows >= 256ULL);
                    if (use_vec_off) {
                        flags |= 1U;
                    }
                    bool single_chunk = false;
                    if (max_core_rows <= 8192ULL) {
                        uint64_t sc_chunk = AlignUp64(std::max<uint64_t>(max_core_rows, 1ULL), use_vec_off ? 64ULL : 8ULL);
                        uint64_t sc_idx_ub = AlignUp64(sc_chunk * 4ULL, 256ULL);
                        uint64_t min_data_need = std::min<uint64_t>(
                            static_cast<uint64_t>(pref_ring) * std::max<uint64_t>(target_bytes, row_stride_bytes * 2ULL),
                            safe_ub - 32768ULL);
                        if (sc_idx_ub + min_data_need <= safe_ub && sc_idx_ub <= 40960ULL) {
                            single_chunk = true;
                            idx_chunk = static_cast<uint32_t>(sc_chunk);
                            flags |= 4U;
                        }
                    }
                    if (!single_chunk) {
                        uint64_t want_idx_chunk = (max_core_rows < 2048ULL)
                                                      ? AlignUp64(std::max<uint64_t>(max_core_rows, 1ULL), use_vec_off ? 64ULL : 8ULL)
                                                      : 2048ULL;
                        if (row_stride_bytes >= 4096U) {
                            want_idx_chunk = std::min<uint64_t>(want_idx_chunk, 256ULL);
                        } else if (row_stride_bytes >= 1024U) {
                            want_idx_chunk = std::min<uint64_t>(want_idx_chunk, 1024ULL);
                        }
                        if (use_vec_off) {
                            want_idx_chunk = AlignUp64(std::max<uint64_t>(want_idx_chunk, 64ULL), 64ULL);
                        } else {
                            want_idx_chunk = AlignUp64(std::max<uint64_t>(want_idx_chunk, 8ULL), 8ULL);
                        }
                        idx_chunk = static_cast<uint32_t>(want_idx_chunk);
                    }

                    uint64_t idx_ub_bytes = single_chunk
                                                ? AlignUp64(static_cast<uint64_t>(idx_chunk) * 4ULL, 256ULL)
                                                : 2ULL * AlignUp64(static_cast<uint64_t>(idx_chunk) * 4ULL, 256ULL);
                    while (!single_chunk && idx_ub_bytes + static_cast<uint64_t>(row_stride_bytes) * 4ULL > safe_ub && idx_chunk > 64U) {
                        idx_chunk >>= 1;
                        idx_ub_bytes = 2ULL * AlignUp64(static_cast<uint64_t>(idx_chunk) * 4ULL, 256ULL);
                    }
                    uint64_t data_budget = (safe_ub > idx_ub_bytes) ? (safe_ub - idx_ub_bytes) : static_cast<uint64_t>(row_stride_bytes) * 2ULL;

                    ring_num = pref_ring;
                    while (ring_num > 2U && (data_budget / ring_num) < static_cast<uint64_t>(row_stride_bytes) * 2ULL) {
                        --ring_num;
                    }
                    if (data_budget < static_cast<uint64_t>(row_stride_bytes) * 2ULL) {
                        ring_num = 1U;
                    }
                    uint64_t per_slot = data_budget / ring_num;
                    uint32_t max_batch_ub = static_cast<uint32_t>(per_slot / static_cast<uint64_t>(row_stride_bytes));
                    if (max_batch_ub < 1U) max_batch_ub = 1U;
                    if (max_batch_ub > 1024U) max_batch_ub = 1024U;
                    if (is_aligned32 == 1U) {
                        uint32_t batch_by_bytes = std::max<uint32_t>(8U, target_bytes / row_stride_bytes);
                        max_batch = std::min<uint32_t>(max_batch_ub, batch_by_bytes);
                        if (max_core_rows >= 32ULL) {
                            uint32_t div_n = (ring_num >= 6U) ? 9U : (ring_num * 2U);
                            uint32_t desired = static_cast<uint32_t>((max_core_rows + div_n - 1ULL) / div_n);
                            desired = static_cast<uint32_t>(AlignUp64(std::max<uint32_t>(8U, desired), 8ULL));
                            if (desired < max_batch) {
                                max_batch = desired;
                            }
                        }
                        if (max_batch >= 2U) {
                            max_batch &= ~1U;
                        }
                    } else {
                        max_batch = max_batch_ub;
                        if (max_batch > 64U) max_batch = 64U;
                        if (max_core_rows < static_cast<uint64_t>(max_batch) * ring_num) {
                            uint32_t desired = static_cast<uint32_t>((max_core_rows + ring_num - 1ULL) / ring_num);
                            if (desired >= 1U && desired < max_batch) {
                                max_batch = desired;
                            }
                        }
                    }
                    if (max_batch < 1U) max_batch = 1U;
                    if (max_batch > idx_chunk) {
                        max_batch = idx_chunk;
                    }
                    while (idx_ub_bytes + static_cast<uint64_t>(ring_num) * max_batch * row_stride_bytes > safe_ub && max_batch > 1U) {
                        --max_batch;
                    }
                }
            }
        }
    }

    if (mode == 8U && num_cores_aiv >= 28U) { used_cores = 28U; }
    else if (mode == 11U && num_cores_aiv >= 20U) { used_cores = 20U; }
    else if (mode == 12U && num_cores_aiv >= 28U) { used_cores = 28U; }
    uint32_t units_per_core = (used_cores > 0U) ? static_cast<uint32_t>(total_units / used_cores) : 0U;
    uint32_t rem_units = (used_cores > 0U) ? static_cast<uint32_t>(total_units % used_cores) : 0U;

    uint64_t packed_small = 0ULL;
    if (mode == 11U) {
        packed_small = (static_cast<uint64_t>((rem_units << 4) & 0xFFFFU) << 16) |
                       static_cast<uint64_t>((units_per_core << 4) & 0xFFFFU);
    } else if (mode == 5U || mode == 19U || mode == 20U || mode == 21U || mode == 28U || mode == 30U || mode == 31U) {
        packed_small = (static_cast<uint64_t>(used_cores & 0xFFU) << 48) |
                       (static_cast<uint64_t>(E & 0xFFFFFULL) << 28) |
                       (static_cast<uint64_t>(row_unit & 0xFFU) << 20) |
                       (static_cast<uint64_t>(rem_units & 0xFFU) << 12) |
                       static_cast<uint64_t>(units_per_core & 0xFFFU);
    } else if (mode == 1U && src_dt == ge::DT_INT8) {
        const uint64_t e_blk = static_cast<uint64_t>(units_per_core >> 3);
        const uint64_t idx_cfg = (e_blk << 16) | 0x10ULL;
        const uint64_t src_cfg = ((M << 1) << 16) | 0x10ULL;
        packed_small = (idx_cfg << 32) | src_cfg;
    } else if (mode == 2U && src_dt == ge::DT_INT8) {
        const uint64_t e_blk = static_cast<uint64_t>(units_per_core >> 3);
        const uint64_t idx_cfg = (e_blk << 16) | 0x10ULL;
        const uint64_t src_cfg = ((M >> 2) << 16) | 0x10ULL;
        packed_small = (idx_cfg << 32) | src_cfg;
    } else if ((mode == 1U || mode == 2U || mode == 6U || mode == 10U || mode == 18U || mode == 22U) &&
               rem_units == 0U && row_unit == 1U &&
               M <= 65535ULL && units_per_core <= 65535U && row_bytes <= 4095U && used_cores <= 255U) {
        packed_small = (static_cast<uint64_t>(used_cores & 0xFFU) << 48) |
                       (static_cast<uint64_t>(row_shift & 0xFU) << 44) |
                       (static_cast<uint64_t>(row_bytes & 0xFFFU) << 32) |
                       (static_cast<uint64_t>(units_per_core & 0xFFFFU) << 16) |
                       static_cast<uint64_t>(M & 0xFFFFULL);
    }

    uint32_t packed_meta = (used_cores & 0xFFU) |
                           ((ring_num & 0xFFU) << 8) |
                           ((row_shift & 0xFFU) << 16) |
                           ((flags & 0xFFU) << 24);

    auto *tiling = context->GetTilingData<GatherCooTilingData>();
    *tiling = {};
    tiling->packedSmall = packed_small;
    tiling->M = static_cast<uint32_t>(M);
    tiling->E = static_cast<uint32_t>(E);
    tiling->unitsPerCore = units_per_core;
    tiling->remUnits = rem_units;
    tiling->rowBytes = row_bytes;
    tiling->rowStrideBytes = row_stride_bytes;
    tiling->rowUnit = row_unit;
    tiling->idxChunk = idx_chunk;
    tiling->maxBatch = max_batch;
    tiling->packedMeta = packed_meta;

    context->SetBlockDim(used_cores);

    const uint32_t key_aligned32 = (mode == 2U || mode == 18U) ? 1U : is_aligned32;
    uint32_t dt_key = C_DT_UINT32;
    if (key_aligned32 == 0U) {
        if (elem_size == 1U) {
            dt_key = C_DT_UINT8;
        } else if (elem_size == 2U) {
            dt_key = C_DT_UINT16;
        } else {
            dt_key = C_DT_UINT32;
        }
    }
    const uint32_t selected_mode = mode;
    const uint64_t tiling_key = GET_TPL_TILING_KEY(dt_key, key_aligned32, selected_mode);
    context->SetTilingKey(tiling_key);

    size_t *workspaces = context->GetWorkspaceSizes(1);
    workspaces[0] = 0U;
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static graphStatus InferShape(gert::InferShapeContext *context) {
    const gert::Shape *src_shape = context->GetInputShape(0);
    const gert::Shape *idx_shape = context->GetInputShape(1);
    gert::Shape *out_shape = context->GetOutputShape(0);
    if (src_shape == nullptr || idx_shape == nullptr || out_shape == nullptr) {
        return GRAPH_FAILED;
    }
    out_shape->SetDimNum(2);
    out_shape->SetDim(0, idx_shape->GetDim(0));
    out_shape->SetDim(1, src_shape->GetDim(1));
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context) {
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class GatherCoo : public OpDef {
public:
    explicit GatherCoo(const char *name) : OpDef(name) {
        this->Input("src")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_INT32, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("index")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_INT32, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(GatherCoo);

}  // namespace ops
