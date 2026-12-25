# 09 FusedPropStep · 源码证据

[设计对照](09_FusedPropStep_REVIEW.md) · [原题](../../problems/09_FusedPropStep.md) · [范围记录](../coverage/09_FusedPropStep.json) · [审读口径](../README.md)

三份提交共 36 个文件，28,851 行。下列说明是重点路径的语义复核，完整逐行静态检查按提交链接到行段表。各行段可能来自不同分支，具体调用关系以分派条件为准。

## Rank 1

**通用批槽复用与专用分解变换**　无根 · [1816766](../../extracted/FusedPropStep/rank1_submission_1816766/code/) · [连续行段](../ledger/1816766.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L2046–2061](../../extracted/FusedPropStep/rank1_submission_1816766/code/op_host/fused_prop_step.cpp#L2046-L2061) | 通用分支在实数共享 h 时按两批一组计算逻辑批数。槽数不超过 8，keepH 取决于共享、轮次与平面上限。 |
| [Kernel L2393–2418](../../extracted/FusedPropStep/rank1_submission_1816766/code/op_kernel/fused_prop_step.cpp#L2393-L2418) | 另外的专用键选择 1024 或 2048 的分解实现及不同模板。要区分这条分支与前面的通用槽规划。 |
| [fps_cube_factored.h L5242–5264](../../extracted/FusedPropStep/rank1_submission_1816766/code/op_kernel/fps_cube_factored.h#L5242-L5264) | 外层正向扫描后同步，中心扫描接入 h 与 norm，再同步并做反向外层扫描。紧凑系数模式会重新展开旋转因子。 |

**移植检查**　反复读同一乘子时，先算它的占用会挤掉多少批槽。缩短系数存期可能换来二次展开成本。

## Rank 2

**按处理单元拆开场与乘子的读取**　软糯 的队伍 · [1814241](../../extracted/FusedPropStep/rank2_submission_1814241/code/) · [连续行段](../ledger/1814241.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L10–14](../../extracted/FusedPropStep/rank2_submission_1814241/code/op_host/fused_prop_step.cpp#L10-L14) | 压缩 Host 在少数长行内完成尺寸分类，小边≤16 且面积受限的长条形输入另设子模式。 |
| [Kernel L604–612](../../extracted/FusedPropStep/rank2_submission_1814241/code/op_kernel/fused_prop_step.cpp#L604-L612) | MODE 12 的 Cube 端传 field 和 out，向量端传 h 和 out。两端都传 20，需连同实际发射核数核对。 |
| [Kernel L217–253](../../extracted/FusedPropStep/rank2_submission_1814241/code/op_kernel/fused_prop_step.cpp#L217-L253) | RunCube512Bh2Aiv 的实现混排变换、频域数据与跨核协调。与 193–208 行的 AIC 端对照，尤其注意共用输出区域。 |

**移植检查**　按硬件分开读取两类输入可避免重复搬运。复用前画出每个共享块的生产者、消费完成信号和最后覆盖点。压缩长行需在本地展开阅读。

## Rank 3

**Host 搜索可行因子对**　瘫坐眩晕看椅子爆炸 · [1817698](../../extracted/FusedPropStep/rank3_submission_1817698/code/) · [连续行段](../ledger/1817698.md)

| 源码位置 | 语义复核 |
|---|---|
| [Host L52–75](../../extracted/FusedPropStep/rank3_submission_1817698/code/op_host/fused_prop_step.cpp#L52-L75) | 枚举 N 的因子，按整除性、第二因子的上限和并行度挑选候选，找不到时返回失败。 |
| [Host L76–115](../../extracted/FusedPropStep/rank3_submission_1817698/code/op_host/fused_prop_step.cpp#L76-L115) | 对 Mc 的因子对累加两个方向的估价，限制第二因子及宽度。成功时写 mode=16，另选实数 8 或复数 10 的执行键。 |
| [Kernel L3241](../../extracted/FusedPropStep/rank3_submission_1817698/code/op_kernel/fused_prop_step.cpp#L3241) | 宏展开后可见 EXEC_MODE 分支、RunCube2F_Ws0 与最后的 RunMode1Raw。tiling 结构中的 mode 和模板 EXEC_MODE 属于不同层次。 |

**移植检查**　小规模枚举比硬编码单个因子更易迁移。代价函数是对宽度与计算长度的经验估计，换芯片后应重新测量，保留搜索失败分支。
