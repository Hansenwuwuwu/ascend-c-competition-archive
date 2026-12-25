# 09 FusedPropStep · 频域传播把乘子放在哪一层

[原题](../../problems/09_FusedPropStep.md) · [打印版](../../problems/09_FusedPropStep.pdf) · [逐提交证据](09_FusedPropStep.md) · [跨题方法](../DESIGN_CLASSIFICATION.md)

## 核心约束

先 FFT2，再乘按批广播的 h，最后 IFFT2。norm 为假时逆变换本身不除以 N×M。实数和复数的表示不同。

## 三份实现怎么选

先看频域乘子可以在几批之间复用，再看能否和中间变换合并。实数成对打包需要证明拆分和共轭索引关系；一般复数乘子不能直接沿用实数假设。

| 公示名次与队伍 | 重点设计 | 先看这段 |
|---|---|---|
| 第 1 名 · 无根 | [通用批槽复用与专用分解变换](09_FusedPropStep.md#rank-1) | [fps_cube_factored.h L5242–5264](../../extracted/FusedPropStep/rank1_submission_1816766/code/op_kernel/fps_cube_factored.h#L5242-L5264) |
| 第 2 名 · 软糯 的队伍 | [按处理单元拆开场与乘子的读取](09_FusedPropStep.md#rank-2) | [Kernel L217–253](../../extracted/FusedPropStep/rank2_submission_1814241/code/op_kernel/fused_prop_step.cpp#L217-L253) |
| 第 3 名 · 瘫坐眩晕看椅子爆炸 | [Host 搜索可行因子对](09_FusedPropStep.md#rank-3) | [Kernel L3241](../../extracted/FusedPropStep/rank3_submission_1817698/code/op_kernel/fused_prop_step.cpp#L3241) |

### 第 1 名 · 通用批槽复用与专用分解变换

通用分支在实数共享 h 时按两批一组计算逻辑批数。槽数不超过 8，keepH 取决于共享、轮次与平面上限。另外的专用键选择 1024 或 2048 的分解实现及不同模板。要区分这条分支与前面的通用槽规划。

外层正向扫描后同步，中心扫描接入 h 与 norm，再同步并做反向外层扫描。紧凑系数模式会重新展开旋转因子。

**复用条件**　反复读同一乘子时，先算它的占用会挤掉多少批槽。缩短系数存期可能换来二次展开成本。

[源码证据与行段表](09_FusedPropStep.md#rank-1)

### 第 2 名 · 按处理单元拆开场与乘子的读取

压缩 Host 在少数长行内完成尺寸分类，小边≤16 且面积受限的长条形输入另设子模式。MODE 12 的 Cube 端传 field 和 out，向量端传 h 和 out。两端都传 20，需连同实际发射核数核对。

RunCube512Bh2Aiv 的实现混排变换、频域数据与跨核协调。与 193–208 行的 AIC 端对照，尤其注意共用输出区域。

**复用条件**　按硬件分开读取两类输入可避免重复搬运。复用前画出每个共享块的生产者、消费完成信号和最后覆盖点。压缩长行需在本地展开阅读。

[源码证据与行段表](09_FusedPropStep.md#rank-2)

### 第 3 名 · Host 搜索可行因子对

枚举 N 的因子，按整除性、第二因子的上限和并行度挑选候选，找不到时返回失败。对 Mc 的因子对累加两个方向的估价，限制第二因子及宽度。成功时写 mode=16，另选实数 8 或复数 10 的执行键。

宏展开后可见 EXEC_MODE 分支、RunCube2F_Ws0 与最后的 RunMode1Raw。tiling 结构中的 mode 和模板 EXEC_MODE 属于不同层次。

**复用条件**　小规模枚举比硬编码单个因子更易迁移。代价函数是对宽度与计算长度的经验估计，换芯片后应重新测量，保留搜索失败分支。

[源码证据与行段表](09_FusedPropStep.md#rank-3)

## 最小复核样例

用复数输入和 h 全 1 验证 norm 为真时恒等、为假时放大 N×M。用 h 全 1/(N×M) 复核未归一化分支。取奇数批并分别测试共享与逐批 h。

## 如何做对照实验

固定平面大小，改变 Bh、批数奇偶、norm 和 dtype。把系数构造、跨核等待、工作区大小以及中间结果读写分别记录。

[独立数学算例](../test_contracts.py) · [返回全部题目](../README.md)

以上是静态阅读与测试建议。未编译或执行提交，未测量各项优化的独立加速比。
