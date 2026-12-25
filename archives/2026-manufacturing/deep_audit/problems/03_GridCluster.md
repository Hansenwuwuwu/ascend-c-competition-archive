# 03 GridCluster · 源码证据

[设计对照](03_GridCluster_REVIEW.md) · [原题](../../problems/03_GridCluster.md) · [范围记录](../coverage/03_GridCluster.json) · [审读口径](../README.md)

三份提交共 24 个文件，9,035 行。下列说明是重点路径的语义复核，完整逐行静态检查按提交链接到行段表。各行段可能来自不同分支，具体调用关系以分派条件为准。

## Rank 1

**识别可折叠的起点偏移**　锄大地之圆头耗子再出征 · [1817360](../../extracted/GridCluster/rank1_submission_1817360/code/) · [连续行段](../ledger/1817360.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L123–153](../../extracted/GridCluster/rank1_submission_1817360/code/op_host/grid_cluster.cpp#L123-L153) | 按维数、核负载、L2 策略和 AIV 数选模式。 |
| [Kernel L2222–2247](../../extracted/GridCluster/rank1_submission_1817360/code/op_kernel/grid_cluster.cpp#L2222-L2247) | 半精度路径区分极小规模、单块与通用流式，D2/D3 分开。 |
| [Kernel L526–537](../../extracted/GridCluster/rank1_submission_1817360/code/op_kernel/grid_cluster.cpp#L526-L537) | 先判断格宽能否按二的幂处理，再检查负起点乘倒数能否无损转成有界整数，得到 useFloorBias。 |

**移植检查**　若偏移是整数，可研究合并缩放与编号偏置。需分别证明负坐标下 floor 与向零截断的区别，不可仅凭偏移可表示就替换。

## Rank 2

**对可精确缩放的格宽走乘法**　qunzhongjia 的队伍 · [1810223](../../extracted/GridCluster/rank2_submission_1810223/code/) · [连续行段](../ledger/1810223.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L53–91](../../extracted/GridCluster/rank2_submission_1810223/code/op_host/grid_cluster.cpp#L53-L91) | 小规模路径固定块数，其他形状保留按负载划分的入口。 |
| [Kernel L3041–3057](../../extracted/GridCluster/rank2_submission_1810223/code/op_kernel/grid_cluster.cpp#L3041-L3057) | 按维数和类型拆单块、流式和极小路径。 |
| [Kernel L367–386](../../extracted/GridCluster/rank2_submission_1810223/code/op_kernel/grid_cluster.cpp#L367-L386) | 对两轴格宽位模式做掩码和范围判断，命中则构造倒数，失败走直接除法。两支都用同一计算约定构造 nv0，再合并 c0 与 c1。 |

**移植检查**　倒数乘法的门槛要同时约束指数和尾数。这里还是检查 start、end、pos 是否使用一致的缩放方式的好例子。

## Rank 3

**按网格总体积决定合成精度**　dududu121 的队伍 · [1813992](../../extracted/GridCluster/rank3_submission_1813992/code/) · [连续行段](../ledger/1813992.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L150–173](../../extracted/GridCluster/rank3_submission_1813992/code/op_host/grid_cluster.cpp#L150-L173) | 选择形状类别、对齐组和核数，单独处理标量与小块。 |
| [Kernel L2676–2716](../../extracted/GridCluster/rank3_submission_1813992/code/op_kernel/grid_cluster.cpp#L2676-L2716) | 固定块的三维转置与双缓冲分开实例化，通用路径再按维数和精度分流。 |
| [Kernel L2539–2554](../../extracted/GridCluster/rank3_submission_1813992/code/op_kernel/grid_cluster.cpp#L2539-L2554) | 用 64 位乘积比较 2²⁴，floatAsm 为假时准备整数步长向量。查表转置还按是否需要减起点选择中间区域。 |

**移植检查**　FP32 可连续精确表示该界以内的整数。需另验每轴截断、步长乘积和中间编号的范围，不能用最终输出类型替代这些检查。
