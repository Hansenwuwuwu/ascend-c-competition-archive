#ifndef FUSED_PROP_STEP_TILING_H
#define FUSED_PROP_STEP_TILING_H

#include <cstdint>

struct FusedPropStepTilingData {
    uint32_t B;
    uint32_t N;
    uint32_t M;
    uint32_t Bh;
    uint32_t log2N;
    uint32_t log2M;
    uint32_t norm;       // 0 = unnormalized IFFT2, 1 = 1/(N*M) normalized IFFT2
    uint32_t mode;       // 0 = UB AIV_ONLY, 1 = GM MIX_AIV_1_0, 2 = Streaming Direct/Bailey Cube MIX_AIC_1_2
    uint32_t batchMode;  // Mode 1: 0 = ws cross-core, 1 = 1 batch/core, 2 = ws=0 in-place outGm
    uint32_t chunkB;     // batches per wave
    uint32_t usedCores;  // active AIV cores (mode 0/1) or AIC cores (mode 2)
    uint32_t wsStride;   // Mode 1: floats per ws plane; Mode 2: perCoreElems
    uint32_t tileM;      // Mode 2: tileR (Pass 1/3 row tile)
    uint32_t tileN;      // Mode 2: tileC (Pass 2 col tile)
    uint32_t n1;         // Mode 2: N = n1 * n2 (n2 == 1 -> direct)
    uint32_t n2;
    uint32_t m1;         // Mode 2: mEff = m1 * m2 (m2 == 1 -> direct)
    uint32_t m2;
};

#endif  // FUSED_PROP_STEP_TILING_H
