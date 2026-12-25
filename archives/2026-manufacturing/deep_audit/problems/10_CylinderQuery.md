# 10 CylinderQuery · 源码证据

[设计对照](10_CylinderQuery_REVIEW.md) · [原题](../../problems/10_CylinderQuery.md) · [范围记录](../coverage/10_CylinderQuery.json) · [审读口径](../README.md)

三份提交共 27 个文件，18,878 行。下列说明是重点路径的语义复核，完整逐行静态检查按提交链接到行段表。各行段可能来自不同分支，具体调用关系以分派条件为准。

## Rank 1

**轴向排除成功才跳过后续搜索**　gcw_OTnEiQgj 的队伍 · [1818423](../../extracted/CylinderQuery/rank1_submission_1818423/code/) · [连续行段](../ledger/1818423.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L44–80](../../extracted/CylinderQuery/rank1_submission_1818423/code/op_host/cylinder_query.cpp#L44-L80) | 以流式模式为默认值，匹配固定规格时换成专用模式并设置块数。 |
| [Kernel L1898–1907](../../extracted/CylinderQuery/rank1_submission_1818423/code/op_kernel/cylinder_query.cpp#L1898-L1907) | kModePruned2K 先调用 OutsideAxialRange，未通过则进入 SearchLoadedCloud 复用已加载的点。 |
| [Kernel L1570–1586](../../extracted/CylinderQuery/rank1_submission_1818423/code/op_kernel/cylinder_query.cpp#L1570-L1586) | 把多组比较掩码按位与，所有位通过且 hmax≤0.375 才返回真。失败时还要执行搬运与向量栅栏。 |

**移植检查**　几何排除需覆盖允许的全部变换矩阵。这里只能确认判定与回退结构，阈值充分性需要结合上游坐标和矩阵范围证明。

## Rank 2

**短行位图成对打包写出**　尼古喵喵 · [1803304](../../extracted/CylinderQuery/rank2_submission_1803304/code/) · [连续行段](../ledger/1803304.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L799–809](../../extracted/CylinderQuery/rank2_submission_1803304/code/op_host/cylinder_query.cpp#L799-L809) | 某专路从打包参数恢复点数、批次、查询数与 K，并请求零字节 tiling。 |
| [Kernel L6769–6788](../../extracted/CylinderQuery/rank2_submission_1803304/code/op_kernel/cylinder_query.cpp#L6769-L6788) | 末端分发还会读取快速头，按模式进入专门分发或常规回退。不能把零参数假定扩展到其他键。 |
| [Kernel L5744–5764](../../extracted/CylinderQuery/rank2_submission_1803304/code/op_kernel/cylinder_query.cpp#L5744-L5764) | 零掩码写八个零字。非空时用首索引生成 padPair，按低位先后弹出两个索引，拼成 64 位；末个不足一对时用首索引补高位。 |

**移植检查**　可用于成对写 int32 的固定宽度输出。要重查字节序、地址对齐，以及 K 为奇数时尾部是否会覆盖相邻行。

## Rank 3

**跨点块压缩未完成的查询列表**　m0_64484797 的队伍 · [1796827](../../extracted/CylinderQuery/rank3_submission_1796827/code/) · [连续行段](../ledger/1796827.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L114–133](../../extracted/CylinderQuery/rank3_submission_1796827/code/op_host/cylinder_query.cpp#L114-L133) | 由对齐、每核查询数和每核输出容量选择一般快路 9 或回退 10。 |
| [Kernel L2702–2716](../../extracted/CylinderQuery/rank3_submission_1796827/code/op_kernel/cylinder_query.cpp#L2702-L2716) | 固定模式包含 RunH9，后面另有 RunFastGen 与 RunGeneral。H9 的名字不等同于通用 MODE 9。 |
| [Kernel L2255–2276](../../extracted/CylinderQuery/rank3_submission_1796827/code/op_kernel/cylinder_query.cpp#L2255-L2276) | 逐字用 chunkBase 加位号恢复全局位置，写回 cnt。只有 cnt 小于 NS 才把 q 留给下一块，遍历后更新 nRem。 |

**移植检查**　查询一旦命中足额就能退出，因为后续索引更大。若改为最近邻，或块次序不再单调，该停止条件失效。
