# 08 FourierTransform2D · 源码证据

[设计对照](08_FourierTransform2D_REVIEW.md) · [原题](../../problems/08_FourierTransform2D.md) · [范围记录](../coverage/08_FourierTransform2D.json) · [审读口径](../README.md)

三份提交共 31 个文件，28,755 行。下列说明是重点路径的语义复核，完整逐行静态检查按提交链接到行段表。各行段可能来自不同分支，具体调用关系以分派条件为准。

## Rank 1

**向量阶段与矩阵阶段通过分片交接**　ZC325 · [1813812](../../extracted/FourierTransform2D/rank1_submission_1813812/code/) · [连续行段](../ledger/1813812.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L48–65](../../extracted/FourierTransform2D/rank1_submission_1813812/code/op_host/fourier_transform2_d.cpp#L48-L65) | 按 B、N、M 和变换方向选择 key。128 逆变换与 256 正变换的分工不同。 |
| [Kernel L6990–7069](../../extracted/FourierTransform2D/rank1_submission_1813812/code/op_kernel/fourier_transform2_d.cpp#L6990-L7069) | 入口分别接到 256、512 非对称、混合变换和 AIV 回退实现。 |
| [Kernel L2295–2318](../../extracted/FourierTransform2D/rank1_submission_1813812/code/op_kernel/fourier_transform2_d.cpp#L2295-L2318) | 混合正变换的一阶段将重排块写入 y，再用 4+(h&1) 发跨核标记，同时处理搬运槽回收。 |

**移植检查**　中间结果可直接写成消费者需要的布局。读者未完成前不能把 y 当最终结果覆盖，奇数分片要核对退出信号。

## Rank 2

**把特定旋转因子的生成前移**　大梦仙尊 · [1805076](../../extracted/FourierTransform2D/rank2_submission_1805076/code/) · [连续行段](../ledger/1805076.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L1069–1086](../../extracted/FourierTransform2D/rank2_submission_1805076/code/op_host/fourier_transform2_d.cpp#L1069-L1086) | 逆变换元数据按整数模识别四个轴向角，直接填 0 或 ±1，其他角度以 double 计算再转 float。 |
| [Host L1539–1549](../../extracted/FourierTransform2D/rank2_submission_1805076/code/op_host/fourier_transform2_d.cpp#L1539-L1549) | fastH6 调用准备函数并设置元数据长度。相邻分支的复制次数和长度不同。 |
| [Kernel L16–34](../../extracted/FourierTransform2D/rank2_submission_1805076/code/op_kernel/fourier_transform2_d.cpp#L16-L34) | 通用蝶形先算复乘，再分别做和差。单位旋转分支可直接加减。此处用于对照通用路线，不能当作 H6 的调用链。 |

**移植检查**　固定几何参数可缓存系数，但要把上传体积与 Host 计算计入成本。正逆符号和缩放位置应写入缓存键。

## Rank 3

**按连续通道宽度选择 Stockham 首级**　┊ฅ(=◕ω◕=) · [1818871](../../extracted/FourierTransform2D/rank3_submission_1818871/code/) · [连续行段](../ledger/1818871.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L257–278](../../extracted/FourierTransform2D/rank3_submission_1818871/code/op_host/fourier_transform2_d.cpp#L257-L278) | 根据 mode 与 subMode 确定 variant、核数和所需 tiling 大小。 |
| [Kernel L5557–5574](../../extracted/FourierTransform2D/rank3_submission_1818871/code/op_kernel/fourier_transform2_d.cpp#L5557-L5574) | 在纯矩阵、小中平面、大平面、分带和通用内核间分流。 |
| [Kernel L435–486](../../extracted/FourierTransform2D/rank3_submission_1818871/code/op_kernel/fourier_transform2_d.cpp#L435-L486) | Stockham 外维实现分配当前和下一层的实虚缓冲。在宽基数、L≥32、8≤W≤256 时先做基 8，再按长度决定是否合成基 16 并转置。 |

**移植检查**　把层间置换融入写出能减少独立重排。需保留每层数据在哪个缓冲的状态，并为宽基数计算额外临时容量。
