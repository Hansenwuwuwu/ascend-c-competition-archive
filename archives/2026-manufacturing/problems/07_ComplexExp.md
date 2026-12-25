# ComplexExp 算子赛题

## 算子说明

### 算子功能

复指数是频域分析的基本算子：信号相位旋转、传递函数生成、矩阵指数谱分解等都依赖 `e^(a+b·i)`。

`ComplexExp` 算子逐点计算 `e^(a + b·i) = e^a·(cos b + i·sin b)`，与 CPU `torch.exp` 完全等价：复数输入输出同宽度复数；实数输入（float32/float64）输出同宽度实数（torch.exp 原生行为）。

计算规则：

```
复数输入:  out = e^a · cos(b) + i · e^a · sin(b)
实数输入:  out = e^a                            （torch.exp 原生行为）
```

### 输入输出规格

| 张量 | 形状 | 数据类型 | 含义 |
|------|------|---------|------|
| self | [N, M] | complex64 / complex128 / float32 / float64 | 输入指数 |
| out | [N, M] | complex64 / complex128 / float32 / float64 | 逐点指数，dtype 与输入同宽度同族（复入复出、实入实出） |

维度约束：N, M ∈ [1, 65536]。输入分量取值有限，不支持 NaN、+Inf、-Inf；`e^a` 溢出分量上界（float32 约 a > 88.7，float64 约 a > 709.8）时输出 inf，与 torch 一致。

### 属性参数

无。

### 功能示例

大幅角缩减：self = (0 + 1e10·i)（complex128）。b = 1e10 rad 远超单周期，直接以 float32 精度做参数缩减会丢失相位有效位；正确实现需在更高精度中缩减幅角（如提升到 float64 后调用 libm 的 sin/cos，其内部做 Payne-Hanek 级缩减），结果模长为 1、幅角等于 1e10 mod 2π 的精确三角函数值。

### 任务要求

针对不同 shape，设计算子逻辑，保证精度正确（complex64 满足 rtol = 1e-4、atol = 1e-4；complex128 满足 rtol = 1e-6、atol = 1e-6），且大 |b|（可达 1e10 量级）下幅角缩减正确。

充分发挥 NPU 带宽能力（逐点算子），向量化处理、多核均分元素。

**禁止事项**：禁止调用覆盖完整语义的现成复数 exp 接口，禁止回退到 CPU，禁止在 float32 精度内直接对大 b 做三角函数求值（相位精度错误）。