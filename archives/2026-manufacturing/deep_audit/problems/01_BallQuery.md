# 01 BallQuery · 源码证据

[设计对照](01_BallQuery_REVIEW.md) · [原题](../../problems/01_BallQuery.md) · [范围记录](../coverage/01_BallQuery.json) · [审读口径](../README.md)

三份提交共 24 个文件，11,288 行。下列说明是重点路径的语义复核，完整逐行静态检查按提交链接到行段表。各行段可能来自不同分支，具体调用关系以分派条件为准。

## Rank 1

**由点数和查询密度决定分工**　m0_74028872 的队伍 · [1788131](../../extracted/BallQuery/rank1_submission_1788131/code/) · [连续行段](../ledger/1788131.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L92–158](../../extracted/BallQuery/rank1_submission_1788131/code/op_host/ball_query.cpp#L92-L158) | 按 N 的幂次、每批核数和每核查询行数筛选专路，batchMode 与 K 等字段压入参数，少数模式只传 8 字节。 |
| [Kernel L2064–2086](../../extracted/BallQuery/rank1_submission_1788131/code/op_kernel/ball_query.cpp#L2064-L2086) | 小规模直接处理，512 和 1024 走不同的范数计算，大规模分为批内独占或多核协作。 |
| [Kernel L1871–1900](../../extracted/BallQuery/rank1_submission_1788131/code/op_kernel/ball_query.cpp#L1871-L1900) | 批处理分支对两组坐标做相反方向的阈值检查，把坏位合并。全部通过才提前返回，否则调用 RunBatchFallback。 |

**移植检查**　先设计代价低的充分条件，再为不确定输入保留完整距离计算。改变半径或坐标范围后要重证阈值及提前返回前的输出初始化。

## Rank 2

**按形状专门化，局部修正掩码**　南工喵喵 · [1809062](../../extracted/BallQuery/rank2_submission_1809062/code/) · [连续行段](../ledger/1809062.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L44–102](../../extracted/BallQuery/rank2_submission_1809062/code/op_host/ball_query.cpp#L44-L102) | path 默认为 3，多组 B、N、M、K 和半径条件改写路径与核数。 |
| [Kernel L3400–3436](../../extracted/BallQuery/rank2_submission_1809062/code/op_kernel/ball_query.cpp#L3400-L3436) | 路径 3 读取动态 tiling，其他键分发到各 Case，部分键仅有对齐占位代码。 |
| [Kernel L1915–1942](../../extracted/BallQuery/rank2_submission_1809062/code/op_kernel/ball_query.cpp#L1915-L1942) | 把比较结果取反后统计不同的字，超过 16 就返回失败标志。较少时用 ctz 和清最低位定位需要处理的位置。 |

**移植检查**　若两条计算路线通常一致，可先比位图再修正差异。必须追踪失败返回值的处理，不能把占位键当作独立可用实现。

## Rank 3

**为短输出预置零，再覆盖命中行**　太乙玄御 · [1814911](../../extracted/BallQuery/rank3_submission_1814911/code/) · [连续行段](../ledger/1814911.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L65–107](../../extracted/BallQuery/rank3_submission_1814911/code/op_host/ball_query.cpp#L65-L107) | 匹配批次、查询数、样本数及半径，固定几何规格可以省掉通用循环。 |
| [Kernel L4710–4769](../../extracted/BallQuery/rank3_submission_1814911/code/op_kernel/ball_query.cpp#L4710-L4769) | 入口保留一般处理，还把参考点驻留片上和大 N 分块扫描分开。 |
| [Kernel L841–862](../../extracted/BallQuery/rank3_submission_1814911/code/op_kernel/ball_query.cpp#L841-L862) | 先对两个 64 位字做或，非零时逐行从低位取索引。清完首位后若掩码为空，后续位置复用 i0。 |

**移植检查**　适合少量查询和小 K。检查全零掩码时输出是否已写好，以及跨块后首命中和计数是否仍有效。
