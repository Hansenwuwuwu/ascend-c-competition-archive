// Host侧Tiling实现
#include <algorithm>
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/spspmm_tiling.h"
#include "../op_kernel/tiling_key_spspmm.h"

#ifndef SPSPMM_P2_MODE
#define SPSPMM_P2_MODE 0
#endif

#ifndef SPSPMM_ENABLE_CUBE
#define SPSPMM_ENABLE_CUBE 1
#endif

namespace optiling {
    static inline uint64_t AlignUp(uint64_t x, uint64_t a) {
        return ((x + a - 1ULL) / a) * a;
    }

    static ge::graphStatus TilingFunc(gert::TilingContext *context) {
        auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        int32_t aiv_cores = platform.GetCoreNumAiv();
        if (aiv_cores <= 0) {
            aiv_cores = 1;
        }
        int32_t aic_cores = platform.GetCoreNumAic();
        if (aic_cores < 0) {
            aic_cores = 0;
        }
        uint64_t ub_bytes = 0;
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_bytes);
        if (ub_bytes == 0) {
            ub_bytes = 192ULL * 1024ULL;
        }
        uint64_t l1_bytes = 0;
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1_bytes);
        if (l1_bytes == 0) {
            l1_bytes = 512ULL * 1024ULL;
        }
        uint64_t l0c_bytes = 0;
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0c_bytes);
        if (l0c_bytes == 0) {
            l0c_bytes = 128ULL * 1024ULL;
        }
        uint64_t l0a_bytes = 0;
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, l0a_bytes);
        if (l0a_bytes == 0) {
            l0a_bytes = 64ULL * 1024ULL;
        }
        uint64_t l0b_bytes = 0;
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, l0b_bytes);
        if (l0b_bytes == 0) {
            l0b_bytes = 64ULL * 1024ULL;
        }
        const uint64_t sys_ws_bytes = platform.GetLibApiWorkSpaceSize();

        const gert::Tensor* tensor_valueA = context->GetRequiredInputTensor(1);
        const gert::Tensor* tensor_valueB = context->GetRequiredInputTensor(3);

        ge::DataType dtype_valueA = tensor_valueA->GetDataType();

        uint64_t E1 = 0;
        if (context->GetInputShape(1) != nullptr) {
            E1 = static_cast<uint64_t>(context->GetInputShape(1)->GetStorageShape().GetShapeSize());
        }
        if (E1 == 0 && tensor_valueA != nullptr) {
            E1 = static_cast<uint64_t>(tensor_valueA->GetShapeSize());
        }

        uint64_t E2 = 0;
        if (context->GetInputShape(3) != nullptr) {
            E2 = static_cast<uint64_t>(context->GetInputShape(3)->GetStorageShape().GetShapeSize());
        }
        if (E2 == 0 && tensor_valueB != nullptr) {
            E2 = static_cast<uint64_t>(tensor_valueB->GetShapeSize());
        }

        const gert::RuntimeAttrs *attrs = context->GetAttrs();
        const int64_t *attr_m = (attrs != nullptr) ? attrs->GetInt(0) : nullptr;
        const int64_t *attr_k = (attrs != nullptr) ? attrs->GetInt(1) : nullptr;
        const int64_t *attr_n = (attrs != nullptr) ? attrs->GetInt(2) : nullptr;

        uint64_t M = (attr_m != nullptr && *attr_m > 0) ? static_cast<uint64_t>(*attr_m) : 64ULL;
        uint64_t K = (attr_k != nullptr && *attr_k > 0) ? static_cast<uint64_t>(*attr_k) : 64ULL;
        uint64_t N = (attr_n != nullptr && *attr_n > 0) ? static_cast<uint64_t>(*attr_n) : 64ULL;

        uint64_t U = M * N;
        const gert::StorageShape *valueC_shape = context->GetOutputShape(1);
        if (valueC_shape != nullptr) {
            uint64_t out_u = static_cast<uint64_t>(valueC_shape->GetStorageShape().GetShapeSize());
            if (out_u > 0) {
                U = out_u;
            }
        }

        uint64_t hash_mod = 1024ULL;
        uint64_t target_buckets = E2 * 2ULL;
        while (hash_mod < target_buckets && hash_mod < 524288ULL) {
            hash_mod <<= 1ULL;
        }

        const uint64_t n_pad = AlignUp(N, 64ULL);
        const uint64_t b_mask_gm_bytes = AlignUp(n_pad / 8ULL, 32ULL);
        const uint64_t b_row_bytes = n_pad * sizeof(float) + b_mask_gm_bytes;
        const uint64_t index_c_bytes = 2ULL * U * sizeof(int64_t);

        // Path 0 (IS_FAST_AIV=1, IS_ALT=0, IS_CUBE=0): Ultra-slim <=5.3KB single-core UB-resident path (M,K,N<=64, U<=4096).
        bool can_ub_resident = (M > 0 && K > 0 && N > 0 && E1 > 0 && E2 > 0) &&
            (U == M * N) && (U <= 4096ULL) &&
            (M <= 64ULL && K <= 64ULL && N <= 64ULL && n_pad == 64ULL) &&
            (E1 <= 512ULL) && (E2 <= 512ULL);

        // Path 1 (IS_FAST_AIV=1, IS_ALT=1, IS_CUBE=0): Ultra-slim <5KB AIV_ONLY zero-workspace path for aligned small-edge graphs.
        const uint64_t val_sz_h = (dtype_valueA == ge::DT_FLOAT) ? 4ULL : 2ULL;
        bool can_small_edges = !can_ub_resident && (U == M * N) &&
            (E1 > 0ULL && E2 > 0ULL && E1 <= 2048ULL && E2 <= 2048ULL &&
             ((E1 & 3ULL) == 0ULL) && ((E2 & 3ULL) == 0ULL) &&
             K <= (1ULL << 24) && N <= 8192ULL && U > 8192ULL &&
             (((U * val_sz_h) & 31ULL) == 0ULL) && (((2ULL * U * 8ULL) & 31ULL) == 0ULL));

        // Path 2C (IS_FAST_AIV=0, IS_ALT=0, IS_CUBE=1): MIX_AIC_1_2 Level-0 Cube Mmad + Fixpipe + 40 AIV (ws_size=0).
        // Strictly derived from hardware AIC/AIV counts, L1/L0C/UB capacities, and indexC scratch capacity.
        const uint32_t cube_aic = (aic_cores > 0)
            ? static_cast<uint32_t>(std::min<int32_t>(aic_cores, 24))
            : 0U;
        const uint32_t cube_aiv = cube_aic * 2U;
        const uint64_t m_al16 = AlignUp(M, 16ULL);
        const uint64_t k_al16 = AlignUp(K, 16ULL);
        const uint64_t cube_tile_n = std::min<uint64_t>(n_pad, 128ULL);
        const uint64_t cube_grid_n = (cube_tile_n > 0ULL) ? ((n_pad + cube_tile_n - 1ULL) / cube_tile_n) : 999ULL;
        const uint64_t cube_max_gm = (cube_aic > 0U && cube_grid_n > 0ULL && cube_grid_n <= cube_aic)
            ? (cube_aic / cube_grid_n)
            : 0ULL;
        const uint64_t cube_tile_m = (cube_max_gm > 0ULL)
            ? AlignUp((m_al16 + cube_max_gm - 1ULL) / cube_max_gm, 16ULL)
            : 9999ULL;
        const uint64_t num_in_mats = (dtype_valueA == ge::DT_FLOAT) ? 3ULL : 2ULL;
        const uint64_t a_mat_bytes_h = AlignUp(m_al16 * k_al16 * sizeof(uint16_t), 64ULL);
        const uint64_t b_mat_bytes_h = AlignUp(k_al16 * n_pad * sizeof(uint16_t), 64ULL);
        const uint64_t c_mat_bytes_h = AlignUp(m_al16 * n_pad * sizeof(float), 64ULL);
        const uint64_t valc_bytes = U * ((dtype_valueA == ge::DT_FLOAT) ? sizeof(float) : sizeof(uint16_t));
        const uint64_t p1_idx_with_valc = AlignUp(2ULL * a_mat_bytes_h + 3ULL * b_mat_bytes_h, 64ULL);
        const bool a_pat_in_valc = (dtype_valueA == ge::DT_FLOAT) &&
            (a_mat_bytes_h <= valc_bytes) &&
            (p1_idx_with_valc + c_mat_bytes_h + 8192ULL <= index_c_bytes) &&
            (c_mat_bytes_h <= p1_idx_with_valc);
        const uint64_t cube_p1_gm_bytes = a_pat_in_valc
            ? (p1_idx_with_valc + c_mat_bytes_h + 8192ULL)
            : (AlignUp(num_in_mats * (m_al16 * k_al16 + k_al16 * n_pad) * sizeof(uint16_t), 64ULL) + 8192ULL);
        const uint64_t cube_val_mats = (dtype_valueA == ge::DT_FLOAT) ? 2ULL : 1ULL;
        const uint64_t cube_p2_gm_bytes = AlignUp((m_al16 * n_pad) * sizeof(float), 64ULL)
            + ((dtype_valueA == ge::DT_FLOAT) ? AlignUp((m_al16 * n_pad) * sizeof(uint16_t), 64ULL) : 0ULL)
            + AlignUp((m_al16 * n_pad) * sizeof(uint16_t), 64ULL) + 8192ULL;

        uint32_t mc_cores = static_cast<uint32_t>(std::min<uint64_t>(static_cast<uint64_t>(aiv_cores), 48ULL));
        if (mc_cores < 1U) {
            mc_cores = 1U;
        }
        const uint64_t my_rows_max = (M + mc_cores - 1ULL) / mc_cores;
        const uint64_t c_slice_elems = my_rows_max * n_pad;
        const uint64_t c_slice_bytes = c_slice_elems * sizeof(float);
        const uint64_t c_mask_bytes = AlignUp((c_slice_elems + 7ULL) / 8ULL, 32ULL);
        const uint64_t b_val_total_bytes = AlignUp(K * n_pad * sizeof(float), 64ULL);
        const uint64_t b_mask_total_bytes = AlignUp(K * b_mask_gm_bytes, 64ULL);
        const uint64_t shared_gm_bytes = b_val_total_bytes + b_mask_total_bytes + 4096ULL;
        const bool fits_in_index_c = (shared_gm_bytes <= index_c_bytes);

        const uint64_t ub_cap = std::min<uint64_t>(ub_bytes, 188416ULL);
        const uint64_t max_slice_elems_ub = std::min<uint64_t>(
            (ub_cap > 60416ULL) ? (((ub_cap - 60416ULL) / 6ULL) & ~127ULL) : 0ULL, 28672ULL);
        const uint64_t fast_slice_cap = std::min<uint64_t>(
            (ub_cap > 75776ULL) ? (((ub_cap - 75776ULL) / 4ULL) & ~127ULL) : 0ULL, 28672ULL);
        const uint64_t fast_rows_a = (k_al16 > 0ULL && fast_slice_cap >= k_al16) ? (fast_slice_cap / k_al16) : 0ULL;
        const uint64_t fast_rows_b = (n_pad > 0ULL && fast_slice_cap >= n_pad) ? (fast_slice_cap / n_pad) : 0ULL;
        const uint64_t fast_min_ca = (fast_rows_a > 0ULL) ? ((m_al16 + fast_rows_a - 1ULL) / fast_rows_a) : 9999ULL;
        const uint64_t fast_min_cb = (fast_rows_b > 0ULL) ? ((k_al16 + fast_rows_b - 1ULL) / fast_rows_b) : 9999ULL;

        const uint64_t max_rows_a = (k_al16 > 0ULL && max_slice_elems_ub >= 128ULL) ? ((max_slice_elems_ub - 128ULL) / k_al16) : 0ULL;
        const uint64_t max_rows_b = (n_pad > 0ULL && max_slice_elems_ub >= 128ULL) ? ((max_slice_elems_ub - 128ULL) / n_pad) : 0ULL;
        const uint64_t min_cores_a = (max_rows_a > 0ULL) ? ((m_al16 + max_rows_a - 1ULL) / max_rows_a) : 9999ULL;
        const uint64_t min_cores_b = (max_rows_b > 0ULL) ? ((k_al16 + max_rows_b - 1ULL) / max_rows_b) : 9999ULL;
        uint32_t cube_cores_a = 0U;
        if (cube_aiv > 0U && E1 > 0ULL && E2 > 0ULL) {
            const uint64_t raw_ca = (static_cast<uint64_t>(cube_aiv) * E1 + (E1 + E2) / 2ULL) / (E1 + E2);
            if (fast_min_ca >= 1ULL && fast_min_cb >= 1ULL && (fast_min_ca + fast_min_cb <= cube_aiv)) {
                const uint64_t clamped_ca = std::max<uint64_t>(fast_min_ca, std::min<uint64_t>(raw_ca, cube_aiv - fast_min_cb));
                cube_cores_a = static_cast<uint32_t>(clamped_ca);
            } else if (min_cores_a >= 1ULL && min_cores_b >= 1ULL && (min_cores_a + min_cores_b <= cube_aiv)) {
                const uint64_t clamped_ca = std::max<uint64_t>(min_cores_a, std::min<uint64_t>(raw_ca, cube_aiv - min_cores_b));
                cube_cores_a = static_cast<uint32_t>(clamped_ca);
            }
        }

        const uint64_t my_ma_max = (cube_aiv > 0U) ? ((m_al16 + cube_aiv - 1ULL) / cube_aiv) : 9999ULL;
        const uint64_t my_kb_max = (cube_aiv > 0U) ? ((k_al16 + cube_aiv - 1ULL) / cube_aiv) : 9999ULL;
        const uint64_t max_ab_elems = AlignUp(std::max<uint64_t>(my_ma_max * k_al16, my_kb_max * n_pad), 128ULL);
        const uint64_t my_rows_cube_max = (cube_aiv > 0U) ? ((M + cube_aiv - 1ULL) / cube_aiv) : 9999ULL;
        const uint64_t cube_slice_elems = my_rows_cube_max * n_pad;
        const uint64_t cube_slice_mask_bytes = AlignUp((AlignUp(cube_slice_elems, 128ULL) + 7ULL) / 8ULL, 32ULL);

        bool can_cube_mm = (SPSPMM_ENABLE_CUBE != 0) &&
            !can_ub_resident && !can_small_edges &&
            (cube_aic > 0U) && (static_cast<uint32_t>(aiv_cores) >= cube_aiv) &&
            (M > 0 && K > 0 && N > 0) && (U == M * N) && (U >= 512ULL) &&
            (E1 > 0ULL && E2 > 0ULL) && (E1 + E2 >= 3000ULL) &&
            (M <= 4096ULL && K <= 4096ULL && N <= 4096ULL) &&
            (cube_tile_m <= 128ULL) && (cube_tile_n <= 128ULL) &&
            (cube_p1_gm_bytes <= index_c_bytes) &&
            (cube_p2_gm_bytes <= index_c_bytes) &&
            fits_in_index_c &&
            (3ULL * std::max<uint64_t>(cube_tile_m, cube_tile_n) * k_al16 * sizeof(uint16_t) + 16384ULL <= l1_bytes) &&
            (cube_val_mats * cube_tile_m * cube_tile_n * sizeof(float) <= l0c_bytes) &&
            (max_ab_elems * 6ULL + 60416ULL <= ub_cap) &&
            (cube_slice_elems <= 9216ULL) &&
            (cube_slice_elems * sizeof(float) + cube_slice_mask_bytes <= 36864ULL) &&
            (cube_slice_elems * sizeof(float) * cube_val_mats + AlignUp(cube_slice_elems, 128ULL) * sizeof(uint16_t) + cube_slice_mask_bytes <= 176128ULL);

        // Path 2V (IS_FAST_AIV=0, IS_ALT=0, IS_CUBE=0): Multi-AIV Sparse-A x Dense-B.
        bool can_mc_dense_b = !can_ub_resident && !can_small_edges && !can_cube_mm &&
            (M > 0 && K > 0 && N > 0) &&
            (U == M * N) &&
            (N <= 4096ULL) &&
            (c_slice_elems <= 9216ULL) &&
            (c_slice_bytes + c_mask_bytes <= 36864ULL) &&
            (b_row_bytes <= 18432ULL) &&
            (fits_in_index_c || shared_gm_bytes <= 8ULL * 1024ULL * 1024ULL);

        // Cube v11.1 (FP32: c_pat-First AIC-AIV overlap + ND 40-core balanced St1B)
        //          & Cube v9.3 (FP16: Pre-NZ + 20-even-AIV single-shot Stage 3)
        const bool is_f32_v2 = (dtype_valueA == ge::DT_FLOAT);
        const uint64_t val_b_v2 = is_f32_v2 ? 4ULL : 2ULL;
        const uint64_t v2_a_val_b = AlignUp(m_al16 * k_al16 * val_b_v2, 256ULL);
        const uint64_t v2_b_val_b = AlignUp(n_pad  * k_al16 * val_b_v2, 256ULL);
        const uint64_t v2_a_pat_b = AlignUp(m_al16 * k_al16 * 2ULL, 256ULL);
        const uint64_t v2_b_pat_b = AlignUp(n_pad  * k_al16 * 2ULL, 256ULL);
        const uint64_t v2_c_val_b = AlignUp(m_al16 * n_pad  * val_b_v2, 256ULL);
        const uint64_t v2_c_pat_b = AlignUp(m_al16 * n_pad  * 2ULL, 256ULL);

        uint32_t v2_ca = 0U;
        uint32_t v2_packed_arg = 0U;
        bool can_cube_v2 = false;
        if (can_cube_mm && cube_aic >= 2U && cube_aiv <= 48U &&
            M <= 32767ULL && K <= 32767ULL && N <= 32767ULL &&
            k_al16 > 0ULL && k_al16 <= 512ULL && (k_al16 % 16ULL == 0ULL) &&
            (M * k_al16 < 16777216ULL) && (N * k_al16 < 16777216ULL) &&
            cube_tile_m > 0ULL && cube_tile_n > 0ULL &&
            (cube_tile_m * 64ULL * 4ULL <= 32768ULL) &&
            (cube_tile_n * 64ULL * 4ULL <= 32768ULL) &&
            (2ULL * cube_tile_m * cube_tile_n * 4ULL <= l0c_bytes)) {
            const uint64_t l1_need = is_f32_v2
                ? (AlignUp(cube_tile_m * k_al16 * 4ULL, 32ULL) + AlignUp(cube_tile_n * k_al16 * 4ULL, 32ULL))
                : (2ULL * (AlignUp(cube_tile_m * k_al16 * 2ULL, 32ULL) + AlignUp(cube_tile_n * k_al16 * 2ULL, 32ULL)));
            const bool l1_ok = (l1_need <= l1_bytes);

            uint32_t v2_arg_lo16 = 0U;
            bool bkt_ok = false;
            if (is_f32_v2) {
                const uint64_t max_rows_core = 16384ULL / k_al16;
                const uint64_t min_a_1x = (max_rows_core > 0ULL) ? ((M + max_rows_core - 1ULL) / max_rows_core) : 9999ULL;
                const uint64_t min_a_2x = (max_rows_core > 0ULL) ? ((M + 2ULL * max_rows_core - 1ULL) / (2ULL * max_rows_core)) : 9999ULL;
                const uint64_t min_b    = (max_rows_core > 0ULL) ? ((N + max_rows_core - 1ULL) / max_rows_core) : 9999ULL;
                const bool wk_ok = (min_a_2x >= 1ULL && min_b >= 1ULL && min_a_2x + min_b <= cube_aiv);
                uint64_t a_wk = min_a_1x;
                uint64_t b_wk = (cube_aiv > min_a_1x) ? (cube_aiv - min_a_1x) : 1ULL;
                if (wk_ok) {
                    const uint64_t raw_a = (static_cast<uint64_t>(cube_aiv) * E1 + (E1 + E2) / 2ULL) / (E1 + E2);
                    const uint64_t a_lo  = (E2 >= E1 * 2ULL) ? std::max<uint64_t>(min_a_2x, (cube_aiv / 4ULL)) : min_a_1x;
                    a_wk = std::max<uint64_t>(a_lo, std::min<uint64_t>(raw_a, static_cast<uint64_t>(cube_aiv) - min_b));
                    b_wk = static_cast<uint64_t>(cube_aiv) - a_wk;
                }
                bkt_ok = wk_ok && (a_wk <= 255ULL && b_wk <= 255ULL) &&
                    ((M + a_wk - 1ULL) / a_wk <= 2ULL * max_rows_core) &&
                    ((N + b_wk - 1ULL) / b_wk <= max_rows_core);
                v2_arg_lo16 = (static_cast<uint32_t>(b_wk) << 8U) | static_cast<uint32_t>(a_wk);
            } else {
                uint32_t bsh_a = (m_al16 <= 256ULL) ? 4U : 5U;
                uint32_t bsh_b = (n_pad  <= 256ULL) ? 4U : 5U;
                if (E2 * 2ULL >= E1 * 3ULL && (n_pad >> 4U) <= 32ULL &&
                    (((m_al16 + (1ULL << bsh_a) - 1ULL) >> bsh_a) + 1ULL) / 2ULL + ((n_pad + 15ULL) >> 4U) <= cube_aiv) {
                    bsh_b = 4U;
                }
                const uint64_t br_a = 1ULL << bsh_a;
                const uint64_t br_b = 1ULL << bsh_b;
                const uint64_t nb_a = (m_al16 + br_a - 1ULL) / br_a;
                const uint64_t nb_b = (n_pad  + br_b - 1ULL) / br_b;
                const uint64_t a_wk = (nb_a + nb_b > cube_aiv) ? ((nb_a + 1ULL) >> 1U) : nb_a;
                bkt_ok = (nb_a <= 32ULL && nb_b <= 32ULL) &&
                    (a_wk + nb_b <= cube_aiv) &&
                    (br_a * k_al16 <= 16384ULL) && (br_b * k_al16 <= 16384ULL);
                v2_arg_lo16 = (bsh_b << 8U) | bsh_a;
            }

            const uint64_t p_tot = cube_aic;
            uint64_t p_num_a = std::max<uint64_t>(1ULL, std::min<uint64_t>(p_tot - 1ULL,
                (p_tot * E1 + (E1 + E2) / 2ULL) / (E1 + E2)));
            uint64_t p_num_b = p_tot - p_num_a;
            const uint64_t a_pstride = AlignUp((E1 + p_num_a - 1ULL) / p_num_a + 16ULL, 32ULL);
            const uint64_t b_pstride = AlignUp((E2 + p_num_b - 1ULL) / p_num_b + 16ULL, 32ULL);
            const bool s1a_cap_ok = (p_tot >= 2ULL) && (a_pstride <= 2048ULL) && (b_pstride <= 2048ULL);
            const uint64_t s1a_scr_b = AlignUp(AlignUp(E1, 64ULL) * 4ULL, 256ULL)
                + AlignUp(AlignUp(E1, 64ULL) * val_b_v2, 256ULL)
                + AlignUp(AlignUp(E2, 64ULL) * 4ULL, 256ULL)
                + AlignUp(AlignUp(E2, 64ULL) * val_b_v2, 256ULL);

            uint64_t v2_split = m_al16;
            bool gm_ok = false;
            if (is_f32_v2) {
                const uint64_t valc_free = (valc_bytes >= v2_a_pat_b) ? (valc_bytes - v2_a_pat_b) : 0ULL;
                const uint64_t hi_tiles = valc_free / (cube_tile_m * n_pad * 2ULL);
                v2_split = std::min<uint64_t>(m_al16, hi_tiles * cube_tile_m);
                const uint64_t lo_rows = (m_al16 > v2_split) ? (m_al16 - v2_split) : 0ULL;
                const uint64_t c_pat_lo_b = AlignUp(lo_rows * n_pad * 2ULL, 256ULL);
                const uint64_t s1b_idx_b = v2_a_val_b + v2_b_val_b + v2_b_pat_b;
                gm_ok = (v2_split > 0ULL) &&
                    (U * 8ULL <= s1b_idx_b) &&
                    (v2_a_pat_b + v2_split * n_pad * 2ULL <= valc_bytes) &&
                    (s1b_idx_b + v2_c_val_b + c_pat_lo_b + 4096ULL <= index_c_bytes) &&
                    (s1b_idx_b + s1a_scr_b + 4096ULL <= index_c_bytes);
            } else {
                const uint64_t s1b_idx_b = v2_a_val_b + v2_b_val_b + v2_a_pat_b + v2_b_pat_b;
                gm_ok = (s1b_idx_b + v2_c_val_b + v2_c_pat_b + 4096ULL <= index_c_bytes) &&
                    (s1b_idx_b + s1a_scr_b + 4096ULL <= index_c_bytes);
            }

            const uint64_t s3_cores = cube_aic;
            const uint64_t s3_rows = (M + s3_cores - 1ULL) / s3_cores;
            const uint64_t s3_h_al128 = AlignUp(std::max<uint64_t>(((s3_rows + 1ULL) >> 1U) * n_pad, 128ULL), 128ULL);
            const uint64_t s3_tot_al64 = AlignUp(std::max<uint64_t>(s3_rows * n_pad, 64ULL), 64ULL) + 32ULL;
            const uint64_t s3_base_b = AlignUp(s3_tot_al64 * val_b_v2, 32ULL) + AlignUp(s3_tot_al64 * 4ULL, 32ULL);
            const uint64_t s3_pa_b = is_f32_v2
                ? (AlignUp(s3_h_al128 * 2ULL, 32ULL) + AlignUp(s3_h_al128 * 4ULL, 32ULL))
                : (AlignUp(s3_h_al128 * val_b_v2, 32ULL) + AlignUp(s3_h_al128 * 2ULL, 32ULL)
                    + AlignUp(s3_h_al128 * 4ULL, 32ULL) + AlignUp(s3_h_al128 >> 3U, 32ULL));
            const uint64_t s3_cval_tot_b = AlignUp(s3_rows * n_pad * val_b_v2, 32ULL) + 64ULL;
            const uint64_t s3_pb_b = is_f32_v2 ? std::max<uint64_t>(3072ULL * 20ULL, s3_cval_tot_b) : (3072ULL * 20ULL);
            const uint64_t s3_masks_b = is_f32_v2 ? (2ULL * AlignUp(s3_h_al128 >> 3U, 32ULL)) : 0ULL;
            const uint64_t tail_elem_b = 8ULL + val_b_v2;
            const uint64_t st3_ub_need = s3_base_b + std::max<uint64_t>(s3_pa_b, s3_pb_b) + s3_masks_b
                + AlignUp(s3_cores * 32ULL, 32ULL) + 256ULL + AlignUp(512ULL * tail_elem_b, 32ULL);
            const bool st3_ok = (st3_ub_need <= 188416ULL);

            v2_ca = static_cast<uint32_t>(v2_split);
            v2_packed_arg = (static_cast<uint32_t>(p_num_b) << 24U) | (static_cast<uint32_t>(p_num_a) << 16U)
                | v2_arg_lo16;
            can_cube_v2 = l1_ok && bkt_ok && s1a_cap_ok && gm_ok && st3_ok;
        }

        // Pure 20-AIV All-Vector B-ELL + Bitmask Sort/Dedup + Segmented-Scan (IS_FAST_AIV=1, IS_ALT=0, IS_CUBE=1: C3/C4/U1/U2)
        // & Ultra-Sparse Zero-B1 / Balanced Row-Split Asymmetric (IS_FAST_AIV=1, IS_ALT=1, IS_CUBE=1: U7/U6), ws_size=0.
        const uint64_t sp_val_sz = (dtype_valueA == ge::DT_FLOAT) ? 4ULL : 2ULL;
        const uint64_t sp_top_reserve = AlignUp(1024ULL * (8ULL + sp_val_sz), 32ULL)
            + 64ULL + AlignUp(static_cast<uint64_t>(mc_cores) * 32ULL, 32ULL);
        const uint64_t sp_usable_ub = (ub_cap > sp_top_reserve) ? (ub_cap - sp_top_reserve) : 0ULL;
        uint64_t sp_n_pow2 = 64ULL;
        while (sp_n_pow2 < N && sp_n_pow2 < 4096ULL) sp_n_pow2 <<= 1ULL;
        const bool sp_score_ok = (N <= 1024ULL) && (M * sp_n_pow2 <= 4194304ULL) && (sp_usable_ub >= 143360ULL);
        const uint64_t sp_cores = (mc_cores >= 20U) ? 20ULL : static_cast<uint64_t>(mc_cores);
        const uint64_t sp_max_my_k = (K + sp_cores - 1ULL) / sp_cores;
        const uint64_t sp_ell_w = (E2 <= 2500ULL) ? 16ULL : 32ULL;
        const uint64_t sp_b_col_ub = AlignUp((K + 1ULL) * sp_ell_w * 2ULL, 32ULL);
        const uint64_t sp_b_val_ub = AlignUp(K * sp_ell_w * sp_val_sz, 32ULL);
        const uint64_t sp_gm_scratch = AlignUp(K * sp_ell_w * 2ULL, 64ULL)
            + AlignUp(K * sp_ell_w * sp_val_sz, 64ULL)
            + AlignUp(sp_cores * 32ULL, 64ULL);
        const uint64_t sp_klut_bytes = AlignUp(AlignUp(K + 2ULL, 64ULL) * 4ULL, 32ULL);

        const bool can_ultra_sparse_zb1 = !can_ub_resident && sp_score_ok &&
            (dtype_valueA == ge::DT_FLOAT16) &&
            (mc_cores >= 4U) &&
            (M > 0 && K > 0 && N > 0 && E1 > 0 && E2 > 0) &&
            (U == M * N) && (U > 65536ULL) &&
            ((E1 & 3ULL) == 0ULL) && ((E2 & 3ULL) == 0ULL) && ((U & 15ULL) == 0ULL) &&
            (M <= 4096ULL && K <= 512ULL && N <= 1024ULL) &&
            (E1 <= 1024ULL && E2 <= 1024ULL);

        const uint64_t c3_cores = (mc_cores >= 20U) ? 20ULL : static_cast<uint64_t>(mc_cores);
        const uint64_t c3_my_rows = (M + c3_cores - 1ULL) / c3_cores;
        const uint64_t c3_my_k    = (K + c3_cores - 1ULL) / c3_cores;
        const uint64_t c3_gm_need = AlignUp(K * 32ULL * 2ULL, 64ULL)
            + AlignUp(K * 32ULL * 4ULL, 64ULL)
            + AlignUp(c3_cores * 32ULL, 64ULL) + 4096ULL;
        const bool can_c3_u1_spec = !can_ub_resident && !can_ultra_sparse_zb1 &&
            (c3_cores >= 4ULL && c3_cores <= 24ULL) &&
            (M > 0ULL && K > 0ULL && N > 0ULL) &&
            (M <= 512ULL && K <= 512ULL && N <= 512ULL) &&
            (U == M * N) && (U > 65536ULL) &&
            (E1 >= 2500ULL && E2 >= 2500ULL && E1 <= 8192ULL && E2 <= 8192ULL) &&
            (c3_my_rows <= 26ULL && c3_my_k <= 26ULL) &&
            (c3_gm_need <= index_c_bytes);

        const bool can_sparse_gustavson = !can_ub_resident && !can_ultra_sparse_zb1 && !can_c3_u1_spec && sp_score_ok &&
            (mc_cores >= 4U && mc_cores <= 48U) &&
            (M > 0 && K > 0 && N > 0 && E1 > 0 && E2 > 0) &&
            (U == M * N) && (U > 65536ULL) &&
            (M <= 4096ULL && K <= 1024ULL && N <= 1024ULL) &&
            (sp_max_my_k <= 64ULL) &&
            (E2 <= 8192ULL && E1 <= 16384ULL) &&
            (sp_gm_scratch + 8192ULL <= index_c_bytes) &&
            (32768ULL + sp_b_col_ub + sp_b_val_ub + 16384ULL <= sp_usable_ub);

        const uint64_t asym_cores = (mc_cores >= 20U) ? 20ULL : static_cast<uint64_t>(mc_cores);
        const uint64_t asym_e2_max = (((E2 + 15ULL) >> 4ULL) + asym_cores - 1ULL) / asym_cores * 16ULL;
        const uint64_t asym_slot = AlignUp(std::max<uint64_t>(128ULL,
            (asym_e2_max * std::min<uint64_t>(E1, K)) / std::max<uint64_t>(K, 1ULL) + 128ULL), 16ULL);
        const uint64_t asym_tot_gm_slots = asym_cores * asym_slot;
        const bool can_sparse_asym_a = !can_ub_resident && !can_ultra_sparse_zb1 && !can_sparse_gustavson && sp_score_ok &&
            (mc_cores >= 4U && mc_cores <= 48U) &&
            (M > 0 && K > 0 && N > 0 && E1 > 0 && E2 > 0) &&
            (U == M * N) && (U > 65536ULL) &&
            (M <= 4096ULL && K <= 512ULL && N <= 1024ULL) &&
            (E1 <= 128ULL) &&
            (asym_tot_gm_slots <= 6400ULL) &&
            (asym_tot_gm_slots * (4ULL + sp_val_sz) + 8192ULL <= index_c_bytes);
        uint32_t IS_FAST_AIV = 0U;
        uint32_t IS_ALT = 0U;
        uint32_t IS_CUBE = 0U;
        uint32_t IS_EXT = 0U;
        uint32_t used_cores = 1U;
        uint32_t launch_block_dim = 1U;
        uint32_t use_index_c_scratch = 0U;
        uint32_t use_radix_pack = 0U;
        uint32_t use_active_b = 0U;
        uint32_t small_fill_stride = 0U;
        uint32_t index_writers = 0U;
        uint32_t value_stride = 0U;
        size_t ws_size = 0;

        if (can_ub_resident) {
            IS_FAST_AIV = 1U;
            IS_ALT = 0U;
            IS_CUBE = 0U;
            const bool is_tiny_1x1 = (M == 1ULL && K == 1ULL && N == 1ULL && E1 == 1ULL && E2 == 1ULL);
            const bool is_small64_cube = !is_tiny_1x1 &&
                (M == 64ULL && K > 0ULL && K <= 64ULL && N == 64ULL && n_pad == 64ULL &&
                 E1 > 0ULL && E1 <= 512ULL && E2 > 0ULL && E2 <= 512ULL &&
                 ((E1 & 3ULL) == 0ULL) && ((E2 & 3ULL) == 0ULL) &&
                 U == 4096ULL && aic_cores >= 5 && aiv_cores >= 10);
            if (is_small64_cube) {
                IS_CUBE = 1U;
                IS_EXT = 1U;
                used_cores = 10U;
                launch_block_dim = 5U;
            } else {
                used_cores = 1U;
                launch_block_dim = 1U;
            }
            ws_size = 0;
        } else if (can_ultra_sparse_zb1) {
            IS_FAST_AIV = 1U;
            IS_ALT = 1U;
            IS_CUBE = 1U;
            IS_EXT = 1U;
            used_cores = std::min<uint32_t>(mc_cores, 20U);
            launch_block_dim = used_cores;
            use_index_c_scratch = 0U;
            use_active_b = 1U;
            ws_size = 0;
        } else if (can_c3_u1_spec) {
            IS_FAST_AIV = 0U;
            IS_ALT = 0U;
            IS_CUBE = 0U;
            IS_EXT = 1U;
            used_cores = static_cast<uint32_t>(c3_cores);
            launch_block_dim = used_cores;
            use_index_c_scratch = 1U;
            ws_size = 0;
        } else if (can_sparse_gustavson) {
            IS_FAST_AIV = 1U;
            IS_ALT = 0U;
            IS_CUBE = 1U;
            used_cores = (mc_cores >= 20U) ? 20U : mc_cores;
            launch_block_dim = used_cores;
            use_index_c_scratch = 1U;
            ws_size = 0;
        } else if (can_sparse_asym_a) {
            IS_FAST_AIV = 1U;
            IS_ALT = 1U;
            IS_CUBE = 1U;
            used_cores = (mc_cores >= 20U) ? 20U : mc_cores;
            launch_block_dim = used_cores;
            use_index_c_scratch = 1U;
            use_active_b = 0U;
            ws_size = 0;
        } else if (can_small_edges) {
            IS_FAST_AIV = 1U;
            IS_ALT = 1U;
            IS_CUBE = 0U;
            const uint64_t val_sz_est = (dtype_valueA == ge::DT_FLOAT) ? 4ULL : 2ULL;
            const uint64_t core_cap = 10ULL;
            used_cores = static_cast<uint32_t>(std::min<uint64_t>(static_cast<uint64_t>(aiv_cores), core_cap));
            if (used_cores < 1U) {
                used_cores = 1U;
            }
            if (E1 > 0 && E2 > 0 && E1 <= 2048ULL && E2 <= 2048ULL &&
                ((E1 & 3ULL) == 0ULL) && ((E2 & 3ULL) == 0ULL) &&
                K <= (1ULL << 24) && U >= 256ULL &&
                (((U * val_sz_est) & 31ULL) == 0ULL) && (((2ULL * U * 8ULL) & 31ULL) == 0ULL)) {
                const uint64_t value_size = (dtype_valueA == ge::DT_FLOAT) ? 4ULL : 2ULL;
                const uint32_t nv = (used_cores >= 4U) ? 2U : 1U;
                const uint32_t ni = (used_cores > nv) ? (used_cores - nv) : 0U;
                const uint64_t v_align = 512ULL / value_size;
                const uint64_t istride = (ni > 0U) ? AlignUp((2ULL * U + ni - 1ULL) / ni, 64ULL) : 0ULL;
                const uint64_t vstride = AlignUp((U + nv - 1ULL) / nv, v_align);
                if (ni > 0U && ni + nv <= used_cores) {
                    small_fill_stride = static_cast<uint32_t>(istride);
                    value_stride = static_cast<uint32_t>(vstride);
                    index_writers = ni;
                    used_cores = ni + nv;
                }
            }
            launch_block_dim = used_cores;
            ws_size = 0;
        } else if (can_cube_mm && can_cube_v2) {
            IS_FAST_AIV = 0U;
            IS_ALT = 1U;
            IS_CUBE = 1U;
            used_cores = cube_aiv;
            launch_block_dim = cube_aic;
            use_index_c_scratch = 1U;
            use_radix_pack = v2_packed_arg;
            cube_cores_a = v2_ca;
            use_active_b = static_cast<uint32_t>(SPSPMM_P2_MODE);
            ws_size = 0;
        } else {
            IS_FAST_AIV = 0U;
            IS_ALT = 1U;
            IS_CUBE = 0U;
            used_cores = mc_cores;
            launch_block_dim = mc_cores;
            uint64_t u_aligned = AlignUp(U, 16ULL);
            uint64_t e2_aligned = AlignUp(E2, 16ULL);
            uint64_t ws_bytes = 4096ULL
                + u_aligned * sizeof(float)
                + u_aligned * sizeof(int32_t)
                + hash_mod * sizeof(int32_t)
                + e2_aligned * sizeof(int32_t);
            ws_size = static_cast<size_t>(AlignUp(ws_bytes, 256ULL));
        }

        if (ws_size > 0) {
            ws_size += static_cast<size_t>(sys_ws_bytes);
        }

        uint32_t DT_VALUEA = static_cast<uint32_t>(dtype_valueA);
        ASCENDC_TPL_SEL_PARAM(context, DT_VALUEA, IS_FAST_AIV, IS_ALT, IS_CUBE, IS_EXT);

        SpspmmTilingData* tiling = context->GetTilingData<SpspmmTilingData>();
        tiling->M = M;
        tiling->K = K;
        tiling->N = N;
        tiling->E1 = E1;
        tiling->E2 = E2;
        tiling->U = U;
        tiling->hash_mod = hash_mod;
        tiling->pack_mode = (IS_CUBE << 2U) | (IS_FAST_AIV << 1U) | IS_ALT;
        tiling->num_cores = used_cores;
        tiling->n_pad = static_cast<uint32_t>(n_pad);
        tiling->b_mask_gm_bytes = static_cast<uint32_t>(b_mask_gm_bytes);
        tiling->b_row_bytes = static_cast<uint32_t>(b_row_bytes);
        tiling->use_index_c_scratch = use_index_c_scratch;
        tiling->use_radix_pack = use_radix_pack;
        tiling->use_active_b = use_active_b;
        tiling->cube_tile_m = index_writers ? index_writers : static_cast<uint32_t>(cube_tile_m);
        tiling->cube_tile_n = index_writers ? value_stride : static_cast<uint32_t>(cube_tile_n);
        tiling->reserved_pad = (IS_CUBE == 1U) ? cube_cores_a : small_fill_stride;

        context->SetBlockDim(launch_block_dim);
        if (!can_ultra_sparse_zb1 && (IS_CUBE == 1U || (IS_FAST_AIV == 0U && launch_block_dim > 1U))) {
            context->SetScheduleMode(1);
        }

        size_t *currentWorkspace = context->GetWorkspaceSizes(1);
        if (currentWorkspace != nullptr) {
            currentWorkspace[0] = ws_size;
        }
        return ge::GRAPH_SUCCESS;
    }
}  // namespace optiling

namespace ge {
    static graphStatus InferShape(gert::InferShapeContext *context) {
        const gert::RuntimeAttrs *attrs = context->GetAttrs();
        const int64_t *attr_m = (attrs != nullptr) ? attrs->GetInt(0) : nullptr;
        const int64_t *attr_n = (attrs != nullptr) ? attrs->GetInt(2) : nullptr;
        int64_t m = (attr_m != nullptr && *attr_m > 0) ? *attr_m : 64;
        int64_t n = (attr_n != nullptr && *attr_n > 0) ? *attr_n : 64;
        int64_t u = m * n;
        gert::Shape *out_shape0 = context->GetOutputShape(0);
        if (out_shape0 != nullptr) {
            out_shape0->SetDimNum(2);
            out_shape0->SetDim(0, 2);
            out_shape0->SetDim(1, u);
        }
        gert::Shape *out_shape1 = context->GetOutputShape(1);
        if (out_shape1 != nullptr) {
            out_shape1->SetDimNum(1);
            out_shape1->SetDim(0, u);
        }
        return GRAPH_SUCCESS;
    }
    static graphStatus InferDataType(gert::InferDataTypeContext *context) {
        context->SetOutputDataType(0, ge::DT_INT64);
        context->SetOutputDataType(1, context->GetInputDataType(1));
        return ge::GRAPH_SUCCESS;
    }
}  // namespace ge

namespace ops {
    class Spspmm : public OpDef {
    public:
        explicit Spspmm(const char *name) : OpDef(name) {
            this->Input("indexA")
                .ParamType(REQUIRED)
                .DataType({ge::DT_INT64, ge::DT_INT64})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Input("valueA")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Input("indexB")
                .ParamType(REQUIRED)
                .DataType({ge::DT_INT64, ge::DT_INT64})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Input("valueB")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Output("indexC")
                .ParamType(REQUIRED)
                .DataType({ge::DT_INT64, ge::DT_INT64})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Output("valueC")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Attr("m").AttrType(OPTIONAL).Int(64);
            this->Attr("k").AttrType(OPTIONAL).Int(64);
            this->Attr("n").AttrType(OPTIONAL).Int(64);
            this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
            this->AICore()
                .SetTiling(optiling::TilingFunc)
                .AddConfig("ascend910b");
        }
    };
    OP_ADD(Spspmm);
}  // namespace ops
