# 08 FourierTransform2D · 二维傅里叶变换的分解与重排

[原题](../../problems/08_FourierTransform2D.md) · [打印版](../../problems/08_FourierTransform2D.pdf) · [逐提交证据](08_FourierTransform2D.md) · [跨题方法](../DESIGN_CLASSIFICATION.md)

## 核心约束

按批做二维复数变换。正变换指数为负，逆变换指数为正且除以 N×M。两轴长度为二的幂。

## 三份实现怎么选

一个实现把重排和阶段交接放在一起，一个提前构造旋转因子，一个在片上缓冲间切换蝶形基数。应先核算每一层读写次数，再判断减少的蝶形是否抵消转置和同步。

| 公示名次与队伍 | 重点设计 | 先看这段 |
|---|---|---|
| 第 1 名 · ZC325 | [向量阶段与矩阵阶段通过分片交接](08_FourierTransform2D.md#rank-1) | [Kernel L2295–2318](../../extracted/FourierTransform2D/rank1_submission_1813812/code/op_kernel/fourier_transform2_d.cpp#L2295-L2318) |
| 第 2 名 · 大梦仙尊 | [把特定旋转因子的生成前移](08_FourierTransform2D.md#rank-2) | [Kernel L16–34](../../extracted/FourierTransform2D/rank2_submission_1805076/code/op_kernel/fourier_transform2_d.cpp#L16-L34) |
| 第 3 名 · ┊ฅ(=◕ω◕=) | [按连续通道宽度选择 Stockham 首级](08_FourierTransform2D.md#rank-3) | [Kernel L435–486](../../extracted/FourierTransform2D/rank3_submission_1818871/code/op_kernel/fourier_transform2_d.cpp#L435-L486) |

### 第 1 名 · 向量阶段与矩阵阶段通过分片交接

按 B、N、M 和变换方向选择 key。128 逆变换与 256 正变换的分工不同。入口分别接到 256、512 非对称、混合变换和 AIV 回退实现。

混合正变换的一阶段将重排块写入 y，再用 4+(h&1) 发跨核标记，同时处理搬运槽回收。

**复用条件**　中间结果可直接写成消费者需要的布局。读者未完成前不能把 y 当最终结果覆盖，奇数分片要核对退出信号。

[源码证据与行段表](08_FourierTransform2D.md#rank-1)

### 第 2 名 · 把特定旋转因子的生成前移

逆变换元数据按整数模识别四个轴向角，直接填 0 或 ±1，其他角度以 double 计算再转 float。fastH6 调用准备函数并设置元数据长度。相邻分支的复制次数和长度不同。

通用蝶形先算复乘，再分别做和差。单位旋转分支可直接加减。此处用于对照通用路线，不能当作 H6 的调用链。

**复用条件**　固定几何参数可缓存系数，但要把上传体积与 Host 计算计入成本。正逆符号和缩放位置应写入缓存键。

[源码证据与行段表](08_FourierTransform2D.md#rank-2)

### 第 3 名 · 按连续通道宽度选择 Stockham 首级

根据 mode 与 subMode 确定 variant、核数和所需 tiling 大小。在纯矩阵、小中平面、大平面、分带和通用内核间分流。

Stockham 外维实现分配当前和下一层的实虚缓冲。在宽基数、L≥32、8≤W≤256 时先做基 8，再按长度决定是否合成基 16 并转置。

**复用条件**　把层间置换融入写出能减少独立重排。需保留每层数据在哪个缓冲的状态，并为宽基数计算额外临时容量。

[源码证据与行段表](08_FourierTransform2D.md#rank-3)

## 最小复核样例

对非方形 4×8 的原点单位脉冲，正变换应全为 1。把脉冲移到 (1,2)，检查相位方向与轴顺序。常量输入检查直流分量和归一化。

## 如何做对照实验

分开计量 Host 准备、首轮执行与重复调用。比较方形、窄长、正逆变换及末批，不能只验正逆串联，两个相反的置换错误可能抵消。

[独立数学算例](../test_contracts.py) · [返回全部题目](../README.md)

以上是静态阅读与测试建议。未编译或执行提交，未测量各项优化的独立加速比。
