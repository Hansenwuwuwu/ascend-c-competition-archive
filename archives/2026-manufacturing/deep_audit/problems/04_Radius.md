# 04 Radius · 源码证据

[设计对照](04_Radius_REVIEW.md) · [原题](../../problems/04_Radius.md) · [范围记录](../coverage/04_Radius.json) · [审读口径](../README.md)

三份提交共 48 个文件，45,151 行。下列说明是重点路径的语义复核，完整逐行静态检查按提交链接到行段表。各行段可能来自不同分支，具体调用关系以分派条件为准。

## Rank 1

**按容量选择拉取或协作分发**　无根 · [1816765](../../extracted/Radius/rank1_submission_1816765/code/) · [连续行段](../ledger/1816765.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L203–225](../../extracted/Radius/rank1_submission_1816765/code/op_host/radius.cpp#L203-L225) | 三维单批有 pull 和 prodHalo 等路径。后者要求至少 40 个 AIV、K≤16，且 16mK≥14n+4096。 |
| [Kernel L72–88](../../extracted/Radius/rank1_submission_1816765/code/op_kernel/radius.cpp#L72-L88) | 入口把协作路径、宽块拉取和短行砖块实现分离。 |
| [radius_prodhalo_wide.h L1570–1585](../../extracted/Radius/rank1_submission_1816765/code/op_kernel/radius_prodhalo_wide.h#L1570-L1585) | 协作阶段经过 SyncAll 后可转精确查询或空查询填充。这里要连同此前暂存的生命周期一起审核。 |

**移植检查**　先核算暂存容量，再决定是否值得复制边缘点。借用输出空间时须证明所有读者完成后才覆盖，且每个核都能到达屏障。

## Rank 2

**三维位图按字提取前 K 项**　nikonikoni · [1811106](../../extracted/Radius/rank2_submission_1811106/code/) · [连续行段](../ledger/1811106.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L173–193](../../extracted/Radius/rank2_submission_1811106/code/op_host/radius.cpp#L173-L193) | 对符合条件的三维查询用 K 选择 7 或 8，其他情况保留一般模式。 |
| [Kernel L6708–6724](../../extracted/Radius/rank2_submission_1811106/code/op_kernel/radius.cpp#L6708-L6724) | 二维体素、小 M 三维、均匀三维位图和通用计算分别实例化。 |
| [radius_unif3d_bitmap.h L1868–1884](../../extracted/Radius/rank2_submission_1811106/code/op_kernel/radius_unif3d_bitmap.h#L1868-L1884) | 遍历到最后一个字时先掩掉无效位，再用 FastCtz64 取最低位，用 xBase 加字偏移恢复原索引。排除自身发生在计数之前。 |

**移植检查**　只要位序与点序一致，就可避免对命中集合再排序。复用时检查各块的 xBase 单调性与尾字掩码。

## Rank 3

**把每核输出容量纳入空间索引选择**　魔法火焰 · [1817896](../../extracted/Radius/rank3_submission_1817896/code/) · [连续行段](../ledger/1817896.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L288–309](../../extracted/Radius/rank3_submission_1817896/code/op_host/radius.cpp#L288-L309) | 三维单批、N 和 M 在给定区间且每核查询数乘补齐 K 不超过 4096 时，启用子模式 4 并分配直方图与分轴坐标空间。 |
| [Kernel L7299–7349](../../extracted/Radius/rank3_submission_1817896/code/op_kernel/radius.cpp#L7299-L7349) | 不同键和子模式连接 KD、Morton 或双网格，入口还保留其他处理分支。 |
| [Kernel L4386–4424](../../extracted/Radius/rank3_submission_1817896/code/op_kernel/radius.cpp#L4386-L4424) | Morton 流式实现单独建立每核工作区与坐标布局，结合 Host 的 padK 预算阅读。 |

**移植检查**　空间局部性收益需扣除直方图、重排与索引恢复开销。优先测试 K 刚跨对齐边界、点高度聚集和多批输入。
