// Tiling结构体定义的头文件
#pragma once

#include <cstdint>

struct FusedPropStepTilingHeader {
  uint32_t B;
  uint32_t Bh;
  uint32_t N;
  uint32_t M;
  uint32_t norm;       // 0 = False, 1 = True
  uint32_t mode;       // Regime submode
  uint32_t usedCores;
  uint32_t sysWsBytes;
};

// Total max size: 32 B header + 256 KiB precomputed constant payload (SetDataSize trims per path).
struct FusedPropStepTilingData {
  FusedPropStepTilingHeader base;
  uint32_t payload[65536];
};
