# 从优化问题找源码

[审读导航](README.md) · [题目规则](SPEC_CONTRACTS.md) · [电力专场方法](../../2026-electric-power/deep_audit/DESIGN_CLASSIFICATION.md)

## 跨题选择

| 问题 | 从哪里读 | 迁移时最容易出错的地方 |
|---|---|---|
| 按序截断候选 | [BallQuery 第2名](problems/01_BallQuery.md#rank-2) · [Radius 第2名](problems/04_Radius.md#rank-2) · [CylinderQuery 第3名](problems/10_CylinderQuery.md#rank-3) | 把首 K 换成最近 K 会改变答案。位序、批内外索引和不足 K 的填法须单列。 |
| 先判断能否省去完整搜索 | [BallQuery 第1名](problems/01_BallQuery.md#rank-1) · [CylinderQuery 第1名](problems/10_CylinderQuery.md#rank-1) · [Spspmm 第1名](problems/15_Spspmm.md#rank-1) | 只允许充分条件触发提前退出。验证误判率不能代替证明，失败后必须仍可执行完整路径。 |
| 缩小尚需处理的集合 | [FurthestPointSample 第2名](problems/02_FurthestPointSample.md#rank-2) · [CylinderQuery 第3名](problems/10_CylinderQuery.md#rank-3) · [SegmentMinCsr 第1名](problems/13_SegmentMinCsr.md#rank-1) | 分别跟踪候选上界、未完成的查询、摘要失效的段。被移走的项不能在后续重新成为答案。 |
| 把数据排成下一步需要的顺序 | [ComplexAbs 第1名](problems/05_ComplexAbs.md#rank-1) · [FourierTransform2D 第3名](problems/08_FourierTransform2D.md#rank-3) · [GatherCoo 第1名](problems/11_GatherCoo.md#rank-1) | 先确认物理布局，再算节省的重排与恢复原序的代价。 |
| 借助数值范围降低成本 | [GridCluster 第3名](problems/03_GridCluster.md#rank-3) · [ComplexDiv 第3名](problems/06_ComplexDiv.md#rank-3) · [ComplexExp 第2名](problems/07_ComplexExp.md#rank-2) | 把整数精确表示、分母下溢和小相位近似分别验证。阈值不能跨 dtype 套用。 |
| 减少重复取数 | [ComplexDiv 第1名](problems/06_ComplexDiv.md#rank-1) · [FusedPropStep 第1名](problems/09_FusedPropStep.md#rank-1) · [RandomWalk 第2名](problems/12_RandomWalk.md#rank-2) | 行广播、批间共享和标签化缓存的有效期不同。先证明索引命中，再估算空间。 |
| 控制片上缓冲轮换 | [ComplexAbs 第2名](problems/05_ComplexAbs.md#rank-2) · [ComplexAbs 第3名](problems/05_ComplexAbs.md#rank-3) · [FourierTransform2D 第1名](problems/08_FourierTransform2D.md#rank-1) | 分开标出最后读取、允许覆写与写回完成，首尾块和奇数轮次要单测。 |
| 按可用容量决定分解 | [Radius 第1名](problems/04_Radius.md#rank-1) · [FusedPropStep 第3名](problems/09_FusedPropStep.md#rank-3) · [SegmentMinCsr 第2名](problems/13_SegmentMinCsr.md#rank-2) | 静态预算包含对齐、表项、临时区和工作区。换设备重新计算，超预算要有可达回退。 |
| 选择区间聚合 | [RandomWalk 第1名](problems/12_RandomWalk.md#rank-1) · [SegmentMinCsr 第2名](problems/13_SegmentMinCsr.md#rank-2) · [SpmmSum 第3名](problems/14_SpmmSum.md#rank-3) | 采样权重要求边界一致，最小值允许重叠，求和的前缀差存在舍入误差。 |
| 保留结构信息 | [GatherCoo 第3名](problems/11_GatherCoo.md#rank-3) · [SpmmSum 第2名](problems/14_SpmmSum.md#rank-2) · [Spspmm 第2名](problems/15_Spspmm.md#rank-2) · [Spspmm 第3名](problems/15_Spspmm.md#rank-3) | 合法零值、无贡献和填充位置不能只靠数值区分。位或合并还要求其他片贡献全零。 |

## 逐提交迁移条件

每行给出一处实现证据。点击题名查看完整对照，点击行号回到原提交。

| 题目 | 公示名次 | 优化表述 | 迁移条件 |
|---|---:|---|---|
| [BallQuery](problems/01_BallQuery_REVIEW.md) | 1 | 由点数和查询密度决定分工 · [Kernel L1871–1900](../extracted/BallQuery/rank1_submission_1788131/code/op_kernel/ball_query.cpp#L1871-L1900) | 先设计代价低的充分条件，再为不确定输入保留完整距离计算。改变半径或坐标范围后要重证阈值及提前返回前的输出初始化。 |
| [BallQuery](problems/01_BallQuery_REVIEW.md) | 2 | 按形状专门化，局部修正掩码 · [Kernel L1915–1942](../extracted/BallQuery/rank2_submission_1809062/code/op_kernel/ball_query.cpp#L1915-L1942) | 若两条计算路线通常一致，可先比位图再修正差异。必须追踪失败返回值的处理，不能把占位键当作独立可用实现。 |
| [BallQuery](problems/01_BallQuery_REVIEW.md) | 3 | 为短输出预置零，再覆盖命中行 · [Kernel L841–862](../extracted/BallQuery/rank3_submission_1814911/code/op_kernel/ball_query.cpp#L841-L862) | 适合少量查询和小 K。检查全零掩码时输出是否已写好，以及跨块后首命中和计数是否仍有效。 |
| [FurthestPointSample](problems/02_FurthestPointSample_REVIEW.md) | 1 | 小范围快速判定与精确重算 · [Kernel L6071–6086](../extracted/FurthestPointSample/rank1_submission_1816271/code/op_kernel/furthest_point_sample.cpp#L6071-L6086) | 只有可由输入范围证明归约结果一致时才使用快速判定。阈值涉及浮点下溢、舍入和硬件非正规数处理，换芯片或精度需重推。 |
| [FurthestPointSample](problems/02_FurthestPointSample_REVIEW.md) | 2 | 流式更新与小候选集切换 · [Kernel L1500–1543](../extracted/FurthestPointSample/rank2_submission_1816459/code/op_kernel/furthest_point_sample.cpp#L1500-L1543) | 把筛选成本限制为固定轮数。需要核对候选不足或超限时如何恢复全局选择，特别是多个点同时落在阈值上。 |
| [FurthestPointSample](problems/02_FurthestPointSample_REVIEW.md) | 3 | 缓存候选距离矩阵，轮换最小值缓冲 · [Kernel L524–545](../extracted/FurthestPointSample/rank3_submission_1817642/code/op_kernel/furthest_point_sample.cpp#L524-L545) | 用片上空间换逐轮坐标差计算。候选矩阵按候选数平方增长，压缩后需保持原始并列顺序。 |
| [GridCluster](problems/03_GridCluster_REVIEW.md) | 1 | 识别可折叠的起点偏移 · [Kernel L526–537](../extracted/GridCluster/rank1_submission_1817360/code/op_kernel/grid_cluster.cpp#L526-L537) | 若偏移是整数，可研究合并缩放与编号偏置。需分别证明负坐标下 floor 与向零截断的区别，不可仅凭偏移可表示就替换。 |
| [GridCluster](problems/03_GridCluster_REVIEW.md) | 2 | 对可精确缩放的格宽走乘法 · [Kernel L367–386](../extracted/GridCluster/rank2_submission_1810223/code/op_kernel/grid_cluster.cpp#L367-L386) | 倒数乘法的门槛要同时约束指数和尾数。这里还是检查 start、end、pos 是否使用一致的缩放方式的好例子。 |
| [GridCluster](problems/03_GridCluster_REVIEW.md) | 3 | 按网格总体积决定合成精度 · [Kernel L2539–2554](../extracted/GridCluster/rank3_submission_1813992/code/op_kernel/grid_cluster.cpp#L2539-L2554) | FP32 可连续精确表示该界以内的整数。需另验每轴截断、步长乘积和中间编号的范围，不能用最终输出类型替代这些检查。 |
| [Radius](problems/04_Radius_REVIEW.md) | 1 | 按容量选择拉取或协作分发 · [radius_prodhalo_wide.h L1570–1585](../extracted/Radius/rank1_submission_1816765/code/op_kernel/radius_prodhalo_wide.h#L1570-L1585) | 先核算暂存容量，再决定是否值得复制边缘点。借用输出空间时须证明所有读者完成后才覆盖，且每个核都能到达屏障。 |
| [Radius](problems/04_Radius_REVIEW.md) | 2 | 三维位图按字提取前 K 项 · [radius_unif3d_bitmap.h L1868–1884](../extracted/Radius/rank2_submission_1811106/code/op_kernel/radius_unif3d_bitmap.h#L1868-L1884) | 只要位序与点序一致，就可避免对命中集合再排序。复用时检查各块的 xBase 单调性与尾字掩码。 |
| [Radius](problems/04_Radius_REVIEW.md) | 3 | 把每核输出容量纳入空间索引选择 · [Kernel L4386–4424](../extracted/Radius/rank3_submission_1817896/code/op_kernel/radius.cpp#L4386-L4424) | 空间局部性收益需扣除直方图、重排与索引恢复开销。优先测试 K 刚跨对齐边界、点高度聚集和多批输入。 |
| [ComplexAbs](problems/05_ComplexAbs_REVIEW.md) | 1 | 原地平方与四槽预取 · [Kernel L260–301](../extracted/ComplexAbs/rank1_submission_1793979/code/op_kernel/complex_abs.cpp#L260-L301) | 平方后原值不再使用时可覆盖输入缓冲。首轮填充和最后排空需要单独检查，尤其是不足四块的核。 |
| [ComplexAbs](problems/05_ComplexAbs_REVIEW.md) | 2 | 先释放输入，再等待输出可写 · [Kernel L495–519](../extracted/ComplexAbs/rank2_submission_1783913/code/op_kernel/complex_abs.cpp#L495-L519) | 输入的最后读与输出的第一次写是两个不同同步点。把等待提到循环顶部会压缩重叠窗口，改为原地计算时又必须重画依赖。 |
| [ComplexAbs](problems/05_ComplexAbs_REVIEW.md) | 3 | 用不同槽数适配每核工作量 · [Kernel L160–209](../extracted/ComplexAbs/rank3_submission_1757502/code/op_kernel/complex_abs.cpp#L160-L209) | 四槽缩小单次搬运，双槽减少调度轮数。按每元素输入加输出 12 字节计算，两者主要数据均占 184320 B，还要另核对临时区。 |
| [ComplexDiv](problems/06_ComplexDiv_REVIEW.md) | 1 | 按广播方向预载并保留运算顺序 · [Kernel L277–289](../extracted/ComplexDiv/rank1_submission_1816137/code/op_kernel/complex_div.cpp#L277-L289) | 当一行能长期驻留时复用小张量。要区分列广播与行广播，并检查标量在左侧时没有误算成除以标量。 |
| [ComplexDiv](problems/06_ComplexDiv_REVIEW.md) | 2 | 按维度拆内核，共享分母倒数 · [complex_div_common.h L458–476](../extracted/ComplexDiv/rank2_submission_1818919/code/op_kernel/complex_div_common.h#L458-L476) | 如果倒数能稳定表示，这一安排可缩短两路除法。对极小除数应同时比较直接相除、缩放复除和倒数乘法的误差。 |
| [ComplexDiv](problems/06_ComplexDiv_REVIEW.md) | 3 | 窄行批量展开，分母异常时回退 · [Kernel L7371–7384](../extracted/ComplexDiv/rank3_submission_1816062/code/op_kernel/complex_div.cpp#L7371-L7384) | 把廉价检查置于批量计算之前，保留精度路径。门槛针对这里的中间量，不能直接照搬到 FP16。 |
| [ComplexExp](problems/07_ComplexExp_REVIEW.md) | 1 | 分离幅值与相位的依赖链 · [Kernel L1932–1998](../extracted/ComplexExp/rank1_submission_1817214/code/op_kernel/complex_exp.cpp#L1932-L1998) | 不相互依赖的向量可以交错排布。要确认两条链汇合前的屏障以及象限交换和符号修正。 |
| [ComplexExp](problems/07_ComplexExp_REVIEW.md) | 2 | 先判相位范围，再选多项式 · [Kernel L2051–2091](../extracted/ComplexExp/rank2_submission_1817709/code/op_kernel/complex_exp.cpp#L2051-L2091) | 同一状态生命周期内，一次超界会改变后续块的路线。输入分布有序时要测顺序效应，检查尾部无效值是否参加最大值。 |
| [ComplexExp](problems/07_ComplexExp_REVIEW.md) | 3 | 角度常数拆分与符号位重构 · [Kernel L657–686](../extracted/ComplexExp/rank3_submission_1794590/code/op_kernel/complex_exp.cpp#L657-L686) | 拆常数可减轻相消，不能补回 k 已丢失的低位。大角度还要确认整数转换范围与更高精度路径。 |
| [FourierTransform2D](problems/08_FourierTransform2D_REVIEW.md) | 1 | 向量阶段与矩阵阶段通过分片交接 · [Kernel L2295–2318](../extracted/FourierTransform2D/rank1_submission_1813812/code/op_kernel/fourier_transform2_d.cpp#L2295-L2318) | 中间结果可直接写成消费者需要的布局。读者未完成前不能把 y 当最终结果覆盖，奇数分片要核对退出信号。 |
| [FourierTransform2D](problems/08_FourierTransform2D_REVIEW.md) | 2 | 把特定旋转因子的生成前移 · [Kernel L16–34](../extracted/FourierTransform2D/rank2_submission_1805076/code/op_kernel/fourier_transform2_d.cpp#L16-L34) | 固定几何参数可缓存系数，但要把上传体积与 Host 计算计入成本。正逆符号和缩放位置应写入缓存键。 |
| [FourierTransform2D](problems/08_FourierTransform2D_REVIEW.md) | 3 | 按连续通道宽度选择 Stockham 首级 · [Kernel L435–486](../extracted/FourierTransform2D/rank3_submission_1818871/code/op_kernel/fourier_transform2_d.cpp#L435-L486) | 把层间置换融入写出能减少独立重排。需保留每层数据在哪个缓冲的状态，并为宽基数计算额外临时容量。 |
| [FusedPropStep](problems/09_FusedPropStep_REVIEW.md) | 1 | 通用批槽复用与专用分解变换 · [fps_cube_factored.h L5242–5264](../extracted/FusedPropStep/rank1_submission_1816766/code/op_kernel/fps_cube_factored.h#L5242-L5264) | 反复读同一乘子时，先算它的占用会挤掉多少批槽。缩短系数存期可能换来二次展开成本。 |
| [FusedPropStep](problems/09_FusedPropStep_REVIEW.md) | 2 | 按处理单元拆开场与乘子的读取 · [Kernel L217–253](../extracted/FusedPropStep/rank2_submission_1814241/code/op_kernel/fused_prop_step.cpp#L217-L253) | 按硬件分开读取两类输入可避免重复搬运。复用前画出每个共享块的生产者、消费完成信号和最后覆盖点。压缩长行需在本地展开阅读。 |
| [FusedPropStep](problems/09_FusedPropStep_REVIEW.md) | 3 | Host 搜索可行因子对 · [Kernel L3241](../extracted/FusedPropStep/rank3_submission_1817698/code/op_kernel/fused_prop_step.cpp#L3241) | 小规模枚举比硬编码单个因子更易迁移。代价函数是对宽度与计算长度的经验估计，换芯片后应重新测量，保留搜索失败分支。 |
| [CylinderQuery](problems/10_CylinderQuery_REVIEW.md) | 1 | 轴向排除成功才跳过后续搜索 · [Kernel L1570–1586](../extracted/CylinderQuery/rank1_submission_1818423/code/op_kernel/cylinder_query.cpp#L1570-L1586) | 几何排除需覆盖允许的全部变换矩阵。这里只能确认判定与回退结构，阈值充分性需要结合上游坐标和矩阵范围证明。 |
| [CylinderQuery](problems/10_CylinderQuery_REVIEW.md) | 2 | 短行位图成对打包写出 · [Kernel L5744–5764](../extracted/CylinderQuery/rank2_submission_1803304/code/op_kernel/cylinder_query.cpp#L5744-L5764) | 可用于成对写 int32 的固定宽度输出。要重查字节序、地址对齐，以及 K 为奇数时尾部是否会覆盖相邻行。 |
| [CylinderQuery](problems/10_CylinderQuery_REVIEW.md) | 3 | 跨点块压缩未完成的查询列表 · [Kernel L2255–2276](../extracted/CylinderQuery/rank3_submission_1796827/code/op_kernel/cylinder_query.cpp#L2255-L2276) | 查询一旦命中足额就能退出，因为后续索引更大。若改为最近邻，或块次序不再单调，该停止条件失效。 |
| [GatherCoo](problems/11_GatherCoo_REVIEW.md) | 1 | 把索引排序成本摊到多次读取上 · [regime_med128_v4.h L295–321](../extracted/GatherCoo/rank1_submission_1812948/code/op_kernel/regime_med128_v4.h#L295-L321) | 优先在索引有局部性、行较宽时比较收益。恢复原位置的映射必须保留重复项，不能把排序等同于去重。 |
| [GatherCoo](problems/11_GatherCoo_REVIEW.md) | 2 | 按行宽选择局部表与多次扫描 · [Kernel L1444–1464](../extracted/GatherCoo/rank2_submission_1818395/code/op_kernel/gather_coo.cpp#L1444-L1464) | 局部表要和索引、掩码、输出同时装入 UB。遍数上升时重复扫描索引的成本可能超过随机搬运收益。 |
| [GatherCoo](problems/11_GatherCoo_REVIEW.md) | 3 | 源表切片与零哨兵合并 · [Kernel L1382–1405](../extracted/GatherCoo/rank3_submission_1802603/code/op_kernel/gather_coo.cpp#L1382-L1405) | 每个输出元素必须恰有一片提供有效数据，其他片读到全零位模式。检查最后不足一片时的前后哨兵和跨片偏移。 |
| [RandomWalk](problems/12_RandomWalk_REVIEW.md) | 1 | 先选边块，再定位块内位置 · [Kernel L2619–2645](../extracted/RandomWalk/rank1_submission_1818789/code/op_kernel/random_walk.cpp#L2619-L2645) | 适用于长离散分布采样。整数化权重、目标缩放与小于等于判断共同决定边界归属，避免改变 CDF 恰好命中时的选择。 |
| [RandomWalk](problems/12_RandomWalk_REVIEW.md) | 2 | 按上一节点缓存邻接成员信息 · [Kernel L2353–2376](../extracted/RandomWalk/rank2_submission_1798331/code/op_kernel/random_walk.cpp#L2353-L2376) | 相同 prev 有复用才值得建立索引。哈希冲突时必须核对完整标签，区间起止应按原值处理，不能推定全图有序。 |
| [RandomWalk](problems/12_RandomWalk_REVIEW.md) | 3 | 按权重和规模拆分，提前完成停留轨迹 · [random_walk_large_biased.h L2032–2055](../extracted/RandomWalk/rank3_submission_1813632/code/op_kernel/random_walk_large_biased.h#L2032-L2055) | 静态图中停留后出度仍为零。独立索引随机流允许省掉后续物理读取；共享有状态随机数生成器需额外推进状态。 |
| [SegmentMinCsr](problems/13_SegmentMinCsr_REVIEW.md) | 1 | 粗粒度摘要失效后只细查未决行 · [smcsr_fp16_large.h L2672–2700](../extracted/SegmentMinCsr/rank1_submission_1819137/code/op_kernel/smcsr_fp16_large.h#L2672-L2700) | 把二次查询集中在无法由粗摘要确认的段。使用 e−1 前要保证空段已处理，修正确认时同时比较值和最早行号。 |
| [SegmentMinCsr](problems/13_SegmentMinCsr_REVIEW.md) | 2 | 用容量不等式约束分层区间表 · [segment_top_block.h L1648–1665](../extracted/SegmentMinCsr/rank2_submission_1819085/code/op_kernel/segment_top_block.h#L1648-L1665) | 在 Host 和设备两端同步改变分块，尤其检查 16 位局部索引的可表示范围。零工作区仍可能有输出暂存与同步成本。 |
| [SegmentMinCsr](problems/13_SegmentMinCsr_REVIEW.md) | 3 | 将并列比较显式写成掩码 · [ub_rmq_8_fp16.h L7–10](../extracted/SegmentMinCsr/rank3_submission_1818015/code/op_kernel/ub_rmq_8_fp16.h#L7-L10) | 验证有限值、正负零和跨块并列。入口末尾另有系统工作区宏替换，依赖生成包装代码，不作为可直接迁移的算法步骤。 |
| [SpmmSum](problems/14_SpmmSum_REVIEW.md) | 1 | 局部和与跨块部分分别作差 · [spmm_mid_prefix.h L2035–2071](../extracted/SpmmSum/rank1_submission_1815121/code/op_kernel/spmm_mid_prefix.h#L2035-L2071) | 分层求差能把局部项与跨块项分开。注意局部半精度相消，特别要测两个相邻大端点只差一个小贡献的行。 |
| [SpmmSum](problems/14_SpmmSum_REVIEW.md) | 2 | 把空行判断独立于数值差 · [spmm_sum_tiling.h L3579–3590](../extracted/SpmmSum/rank2_submission_1816580/code/op_kernel/spmm_sum_tiling.h#L3579-L3590) | 结构空行用长度判断，可避免依赖数值消去。非空但和为零也须正常计算，不能反过来用数值判断结构。 |
| [SpmmSum](problems/14_SpmmSum_REVIEW.md) | 3 | 从检查点补齐端点再求差 · [Kernel L8006–8018](../extracted/SpmmSum/rank3_submission_1816157/code/op_kernel/spmm_sum.cpp#L8006-L8018) | 适合稀疏边界共享较多的分块。检查点间距决定局部重算量和累加误差，carry 需要与对应边区间严格配对。 |
| [Spspmm](problems/15_Spspmm_REVIEW.md) | 1 | 先证中间维不相交，再决定是否展开 · [spspmm_tiling.h L1456–1475](../extracted/Spspmm/rank1_submission_1819180/code/op_kernel/spspmm_tiling.h#L1456-L1475) | 值域相交只说明可能有匹配。把区间检查作为第一层，再用精确集合兜底。成员表必须覆盖键域，空输出也要按规格填满。 |
| [Spspmm](problems/15_Spspmm_REVIEW.md) | 2 | 把结构掩码与稠密数值分别传递 · [Kernel L6909–6939](../extracted/Spspmm/rank2_submission_1818496/code/op_kernel/spspmm.cpp#L6909-L6939) | 稠密化后不能仅由乘积是否非零推回结构。稠密准备、有效位置恢复与稀疏输出压缩都要纳入成本。 |
| [Spspmm](problems/15_Spspmm_REVIEW.md) | 3 | 按行展开、排序去重与并行写回 · [spspmm_sparse_aiv.h L1367–1379](../extracted/Spspmm/rank3_submission_1819072/code/op_kernel/spspmm_sparse_aiv.h#L1367-L1379) | 按行组织可保持输出所有权。去重与压缩必须按坐标进行，检查临时容量耗尽时的处理及各核有效输出和填充区是否相交。 |
