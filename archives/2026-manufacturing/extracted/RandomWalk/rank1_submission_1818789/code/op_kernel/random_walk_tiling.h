#pragma once
#include <cstdint>

struct RandomWalkTilingData {
    uint32_t walkers;
    uint32_t steps;
    uint32_t rows;
    uint32_t edges;
    uint32_t groupsPerCore;
    uint32_t extraGroupCores;
    uint32_t membershipWords;
    uint64_t returnWeightBits;
    uint64_t outwardWeightBits;
    uint32_t returnMass;
    uint32_t outwardMass;
    uint32_t nearMass;
};

namespace RandomWalkRangeConfig {
constexpr uint32_t kGenericPath = 15u;
constexpr uint32_t kMaxCores = 40u;
constexpr uint32_t kGenericGroupWalkers = 8u;
constexpr uint32_t kUbMembershipWords = 32768u;

enum KernelPlan : uint32_t {
    kUbBias = 2u,
    kGmBias = 3u,
    kEmptyGraph = 4u,
    kIntegerBias = 9u,
    kTaggedIntegerBias = 10u,
    kFourLarge = 36u,
};
enum CsrStorage : uint32_t { kReadGm, kCacheRows, kCacheCsr };
}

namespace MicroUniformShort { constexpr uint32_t kBlockDim = 4u; }
namespace MicroUniformStep1 { constexpr uint32_t kBlockDim = 2u; }
namespace MediumUniformFloat { constexpr uint32_t kBlockDim = 16u; }
namespace SmallReturnWide { constexpr uint32_t kBlockDim = 20u; }
namespace LargeUniformFloat { constexpr uint32_t kBlockDim = 22u; }
namespace MediumOutwardBatch {
constexpr uint32_t kBlockDim = 40u;
constexpr uint32_t kSharedWorkspaceBytes = 120192u;
}
namespace MediumUniformHalf { constexpr uint32_t kBlockDim = 20u; }
namespace SmallUniformWide { constexpr uint32_t kBlockDim = 4u; }

namespace LargeReturnHalf { constexpr uint32_t kBlockDim = 40u; }
namespace MediumUniformSingle { constexpr uint32_t kBlockDim = 1u; }
namespace SmallOutwardStep1 { constexpr uint32_t kBlockDim = 4u; }
namespace MicroReturnHalf { constexpr uint32_t kBlockDim = 4u; }
namespace MediumUniformBatch { constexpr uint32_t kBlockDim = 20u; }
namespace MicroUniformDeep { constexpr uint32_t kBlockDim = 8u; }
namespace SmallOutwardDeep { constexpr uint32_t kBlockDim = 16u; }
