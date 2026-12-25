#pragma once

#include <cstdint>

struct ComplexExpTilingData {
    int64_t total;
    int64_t blockFactor;
    int32_t bypassL2;
    int32_t pad; // Exact 24B struct -> opParaSize = 32B (hardware 32B cacheline aligned!)
};
