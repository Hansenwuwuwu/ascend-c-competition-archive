# 10 CylinderQuery · 有限圆柱内的按序选点

[原题](../../problems/10_CylinderQuery.md) · [打印版](../../problems/10_CylinderQuery.pdf) · [逐提交证据](10_CylinderQuery.md) · [跨题方法](../DESIGN_CLASSIFICATION.md)

## 核心约束

使用 rot 的转置作用于坐标差。局部 x 轴满足严格高度区间，y、z 平面的平方半径同样严格。矩阵不保证正交。

## 三份实现怎么选

第 1 名试图整批判空，第 2 名把短行结果成对写出，第 3 名只继续扫描尚未填满的查询。后两者可与 BallQuery 的位图提取对照，不能共用几何判定。

| 公示名次与队伍 | 重点设计 | 先看这段 |
|---|---|---|
| 第 1 名 · gcw_OTnEiQgj 的队伍 | [轴向排除成功才跳过后续搜索](10_CylinderQuery.md#rank-1) | [Kernel L1570–1586](../../extracted/CylinderQuery/rank1_submission_1818423/code/op_kernel/cylinder_query.cpp#L1570-L1586) |
| 第 2 名 · 尼古喵喵 | [短行位图成对打包写出](10_CylinderQuery.md#rank-2) | [Kernel L5744–5764](../../extracted/CylinderQuery/rank2_submission_1803304/code/op_kernel/cylinder_query.cpp#L5744-L5764) |
| 第 3 名 · m0_64484797 的队伍 | [跨点块压缩未完成的查询列表](10_CylinderQuery.md#rank-3) | [Kernel L2255–2276](../../extracted/CylinderQuery/rank3_submission_1796827/code/op_kernel/cylinder_query.cpp#L2255-L2276) |

### 第 1 名 · 轴向排除成功才跳过后续搜索

以流式模式为默认值，匹配固定规格时换成专用模式并设置块数。kModePruned2K 先调用 OutsideAxialRange，未通过则进入 SearchLoadedCloud 复用已加载的点。

把多组比较掩码按位与，所有位通过且 hmax≤0.375 才返回真。失败时还要执行搬运与向量栅栏。

**复用条件**　几何排除需覆盖允许的全部变换矩阵。这里只能确认判定与回退结构，阈值充分性需要结合上游坐标和矩阵范围证明。

[源码证据与行段表](10_CylinderQuery.md#rank-1)

### 第 2 名 · 短行位图成对打包写出

某专路从打包参数恢复点数、批次、查询数与 K，并请求零字节 tiling。末端分发还会读取快速头，按模式进入专门分发或常规回退。不能把零参数假定扩展到其他键。

零掩码写八个零字。非空时用首索引生成 padPair，按低位先后弹出两个索引，拼成 64 位；末个不足一对时用首索引补高位。

**复用条件**　可用于成对写 int32 的固定宽度输出。要重查字节序、地址对齐，以及 K 为奇数时尾部是否会覆盖相邻行。

[源码证据与行段表](10_CylinderQuery.md#rank-2)

### 第 3 名 · 跨点块压缩未完成的查询列表

由对齐、每核查询数和每核输出容量选择一般快路 9 或回退 10。固定模式包含 RunH9，后面另有 RunFastGen 与 RunGeneral。H9 的名字不等同于通用 MODE 9。

逐字用 chunkBase 加位号恢复全局位置，写回 cnt。只有 cnt 小于 NS 才把 q 留给下一块，遍历后更新 nRem。

**复用条件**　查询一旦命中足额就能退出，因为后续索引更大。若改为最近邻，或块次序不再单调，该停止条件失效。

[源码证据与行段表](10_CylinderQuery.md#rank-3)

## 最小复核样例

查询在原点，旋转矩阵行依次为 [1,2,0]、[0,1,0]、[0,0,1]，点为 (1,0,0)。高度区间 (0,2)、半径 1.5，正确变换为 (1,2,0)，应排除。另测高度恰在端点。

## 如何做对照实验

制造全空、首块全满与末块才命中三种分布。另测非对称高度和非正交矩阵，记录活跃查询数、回退率与输出顺序。

[独立数学算例](../test_contracts.py) · [返回全部题目](../README.md)

以上是静态阅读与测试建议。未编译或执行提交，未测量各项优化的独立加速比。
