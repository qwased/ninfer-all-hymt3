# HY-MT3 候选 8 探针：residual + 下一层 input RMSNorm 融合（2026-12-29）

> 目标：按 [串行链候选调研](../analysis/HY-MT3-APEX-串行链候选调研-2026-12-28.md) §8 先做独立 Op 探针。先确认 residual 的其他消费者与 BF16 舍入边界，再决定是否做产品接线。

## 1. 结论

**No-Go。** 两制品结果一致：

- 正确性通过：fused kernel 写出的 residual 字节与生产 `residual_kernel` 完全一致（0 diffs），fused norm 与生产 `rmsnorm_d2048_bf16x2_kernel<Plain,float>` 完全一致（0 diffs）；FP64 norm oracle rel-L2 1.60e-3（BF16 输出量化尺度内）。
- **decode 纯 kernel 收益远低于门槛**：nsys 纯 kernel 时长下，T=7 两核合计 1.60 µs vs fused 1.50 µs（−0.10 µs，−6.3%）；T=8 1.63 vs 1.50（−0.13 µs，−8.0%）；T=12 1.69 vs 1.50（−0.19 µs，−11.2%）。Go 门槛要求 ≥25% 且 ≥0.6 µs/层，**不通过**。
- **prefill 退化**：T=1433 两核 18.62 µs vs fused 27.62 µs（**+48.4%**）；T=2048 67.52 vs 74.75（**+10.7%**）。原报告要求 prefill 路径无退化，**不通过**。
- 未做产品接线，未跑服务 A/B。

## 2. residual 消费者与 BF16 舍入边界

- `Experts::run` 末尾的 `ffn_residual` 把 `residual` 从 BF16 旧值更新为 `BF16(float(residual_old) + (routed + shared))`，其中 `routed = float(int64 fixed) * 2^-32`。
- 写出的 residual 后续有三个消费者：下一层开头的 input RMSNorm（本候选的融合对象）、下一层 attention 后的 `ops::linear_add`（读取 residual 做残差相加）、最后一层的 final RMSNorm / `selected` 拷贝。因此融合核**必须原样写回 residual 的 BF16 字节**，不能只在寄存器里保留新值；否则 `linear_add` 与末层拷贝会改变。
- 融合核在一个 512-thread CTA 内：每线程按生产 `residual_kernel` 的标量顺序计算并写回 4 个 residual 值（pair0 的 2 个 + pair1 的 2 个），再把这些 BF16 值转回 float，按生产 `rmsnorm_d2048_bf16x2_kernel` 的 `local_sum` 顺序、`block_reduce_sum<512>` 归约树、`rsqrtf`、FP32 gain、`__floats2bfloat162_rn` 写 norm。任何一步换序都会破坏逐字节一致。

## 3. 探针与正确性

源码（临时、未跟踪）：`tests/models/hyv3/residual_rmsnorm_probe.cu`、`residual_rmsnorm_probe.h`；由 `tests/models/hyv3/test_weight_oracle.cpp` 的 `NINFER_HYV3_RESIDUAL_RMSNORM_PROBE=1` 模式调用。norm gain 使用 artifact 的真实 FP32 `[2048]` gain；fixed/shared/residual 为确定性合成数据（fixed 为 ±3 的定点表示，shared/residual 为均值 0、方差 1）。

- 参考路径：逐字复制生产 `residual_kernel` + 生产 D=2048 Plain/FP32-gain `rmsnorm_d2048_bf16x2_kernel`。
- 覆盖宽度：T=1..12、805、1239、1433、2048；两制品均 PASS。
- 字节比对：residual 与 norm 全部 0 diffs；FP64 norm oracle（从 residual BF16 字节重建）rel-L2 1.601e-3，阈值 1e-2（BF16 量化）。
- 计时：256 MiB 只读流冲刷 L2，25 轮 AB/BA；直接事件计时与 nsys 纯 kernel 时长均已采集。直接事件计时把两次 kernel 的 launch 间隙也算入，decode 的 −37%～−49% 是**被 launch 开销放大的表象**；门槛判定使用 nsys 纯 kernel 时长。

### 过程披露与验收复核（2026-12-30 补充）

- 证据目录保留 4 份探针开发中期的失败日志 `flaky1.log`～`flaky4.log`（02:57:52–02:58:15）：在 T=1239/T=805 上出现 fused residual 字节不一致（例如 T=1239 有 279,535 diffs、norm 首次差异在 row 1098）。这些日志早于探针源码最后修改（`residual_rmsnorm_probe.cu`，02:58:39）和测试二进制重建（`ninfer_hyv3_weight_oracle_test.exe`，02:59:02）。
- 最终源码/二进制对应的原始日志（`iq2-run1..3.log`、`compact.log`）全部 PASS；验收复核用当前二进制继续重跑 IQ2 16 次、Compact 3 次，19/19 全部 PASS（日志在 `docs/hy-mt3/data/verify-accept-20261229/residual-iq2-{1..15,final}.log`、`residual-compact-{1..3}.log`）。上述失败日志不删除；No-Go 结论基于最终二进制的 nsys 纯 kernel 数据与逐字节结果。

## 4. nsys 纯 kernel 时长（IQ2；Compact 数值一致）

| T | residual µs | rmsnorm µs | 两核合计 µs | fused µs | Δ |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.58 | 0.99 | 1.57 | 1.47 | −6.4% |
| 7 | 0.61 | 0.99 | 1.60 | 1.50 | **−6.3%** |
| 8 | 0.64 | 0.99 | 1.63 | 1.50 | **−8.0%** |
| 12 | 0.67 | 1.02 | 1.69 | 1.50 | **−11.2%** |
| 805 | 7.30 | 3.94 | 11.24 | 9.54 | −15.1% |
| 1239 | 10.82 | 5.54 | 16.36 | 13.66 | −16.5% |
| 1433 | 12.35 | 6.27 | 18.62 | 27.62 | **+48.4%** |
| 2048 | 58.72 | 8.80 | 67.52 | 74.75 | **+10.7%** |

（nsys 每形状每 kernel 约 401 个样本，p50；residual gridX=2048*T/256，rmsnorm/fused gridX=T。）

直接事件计时的 decode 结果（仅供参考，不作为门槛）：T=7 两核 11.26 µs vs fused 5.79 µs（−46.2%），T=8 10.95 vs 5.66（−47.3%），T=12 11.05 vs 5.72（−47.2%）；prefill T=1433 +47.4%、T=2048 +2.1%。直接计时的绝对值是 launch 间隙主导，不能当端到端收益。

## 5. 门槛判定与后续

原报告 Go 门槛：融合核中位 <0 且 p90<0，较两核之和 ≥25%（≥0.6 µs/层）；服务 5×100 ABAB 中位 <0 且 ≥2σ；prefill 路径无退化。

- decode：纯 kernel 仅 −6%～−11%（0.10–0.19 µs），**低于 25% / 0.6 µs**。
- prefill：T=1433 +48.4%、T=2048 +10.7%，**明确退化**。
- 因此不进行产品接线，不跑服务 A/B，不改 `program.cpp`/`experts.cpp`/`rmsnorm.cuh`。

未测项：未做 Graph 回放下的端到端层组合（因 Op 门槛已失败）；未做服务配对；未对 5k/20k 长上下文单独测试（融合核本身与 T 的依赖已由 805–2048 覆盖）。

原始日志：`docs/hy-mt3/data/probe-20261229-residual/iq2-run3.log`、`compact.log`、`report.sqlite`；验收重跑日志：`docs/hy-mt3/data/verify-accept-20261229/residual-*.log`。

复现：

```bash
NINFER_HYV3_ARTIFACT=models/hyv3/validated/Hy-MT3-30B-A3B-IQ2.ninfer \
NINFER_HYV3_RESIDUAL_RMSNORM_PROBE=1 ./build-hyv3-ab/tests/Release/ninfer_hyv3_weight_oracle_test.exe
NINFER_HYV3_ARTIFACT=models/hyv3/validated/Hy-MT3-30B-A3B-APEX-I-Compact.ninfer \
NINFER_HYV3_RESIDUAL_RMSNORM_PROBE=1 ./build-hyv3-ab/tests/Release/ninfer_hyv3_weight_oracle_test.exe
```

nsys 纯 kernel 时长复现：

```bash
NINFER_HYV3_ARTIFACT=models/hyv3/validated/Hy-MT3-30B-A3B-IQ2.ninfer \
NINFER_HYV3_RESIDUAL_RMSNORM_PROBE=1 "C:/Program Files/NVIDIA Corporation/Nsight Systems 2026.1.3/target-windows-x64/nsys.exe" \
  profile --trace=cuda --sample=none --cpuctxsw=none --duration=180 \
  -o docs/hy-mt3/data/probe-20261229-residual/report \
  ./build-hyv3-ab/tests/Release/ninfer_hyv3_weight_oracle_test.exe
```
