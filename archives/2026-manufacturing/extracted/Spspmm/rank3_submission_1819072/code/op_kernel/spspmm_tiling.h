// Tiling结构体定义的头文件
#pragma once

#include <cstdint>

struct SpspmmTilingData {
    uint64_t M;
    uint64_t K;
    uint64_t N;
    uint64_t E1;
    uint64_t E2;
    uint64_t U;
    uint64_t hash_mod;
    uint64_t pack_mode;
    uint32_t num_cores;
    uint32_t n_pad;
    uint32_t b_mask_gm_bytes;
    uint32_t b_row_bytes;
    uint32_t use_index_c_scratch;
    uint32_t use_radix_pack;
    uint32_t use_active_b;
    uint32_t cube_tile_m;
    uint32_t cube_tile_n;
    uint32_t reserved_pad;
};
