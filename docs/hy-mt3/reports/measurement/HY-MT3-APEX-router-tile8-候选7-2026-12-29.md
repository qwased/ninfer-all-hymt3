# HY-MT3 候选 7 探针：router tile8 与 prefill 多 expert/x 复用（2026-12-29）

> 目标：按 [串行链候选调研](../analysis/HY-MT3-APEX-串行链候选调研-2026-12-28.md) §7 先做独立 Op 探针，优先检查 prefill 多 expert/x 复用，而不只看 decode T≤8。未过探针不跑服务。

## 1. 结论

**No-Go。** 两制品（IQ2、APEX-I-Compact）结果一致：

- **decode tile8 明显退化**：T=7 中位 +53.7%～+53.8%、T=8 +59.5%～+59.7%（25/25 全部变慢），T=1–3 持平，T=4–6 +6%～+29%，T=9–12 +51%～+60%。原因是 128 线程下每个 block 要顺序归约 8 列，单 block 工作量翻倍而并行度减半。
- **prefill 多 expert/x 复用最好也只有 −12.6%～−12.9%**：`multi<4,32>` 在 T=1433 为 −12.6%（p90：IQ2 −12.6%，Compact −12.4%）、T=2048 为 IQ2 −12.9% / Compact −12.8%（p90：IQ2 −12.8%，Compact −12.6%），25/25 胜出，但低于原报告 ≥20% 的 Go 门槛；`multi<4,16>` 为 −10.4%～−11.2%。`multi<8,*>` 全部退化（+9.5%～+24.7%）。
- 未跑服务 A/B，未改产品路径。

## 2. 探针与正确性

源码（临时、未跟踪）：`tests/models/hyv3/router_tile_probe.cu`、`router_tile_probe.h`；由 `tests/models/hyv3/test_weight_oracle.cpp` 的 `NINFER_HYV3_ROUTER_TILE_PROBE=1` 模式调用，读取 artifact 的真实 FP32 router 权重 `[2048,128]`。x 为确定性 BF16 随机激活（`mt19937`，均值 0、方差 1），覆盖 T=1..12 与 805/1239/1433/2048。

- 基线 `tile4` 逐字复制生产 `src/models/hyv3/router_tile.cuh` 的 16 步 fmaf 与 stride-halving 归约树；`tile8` 仅把列数扩到 8，归约仍由同一 4 个 warp 分两轮完成，因此每个输出列的加法顺序与基线相同。
- prefill `multi<Columns,ExpertsPerBlock>`：一个 block 把 `Columns` 个 token 的 2048 个 BF16 值先放入 shared，再逐个 expert 用同一累加/归约树计算；每列仍是同样的 16 步 fmaf。
- 正确性：`tile8` 与 `tile4` 在 T=1..12 全部逐字节 0 diffs；所有 `multi` 变体在 T=805/1239/1433/2048 与 `tile4` 逐字节 0 diffs（两制品均通过）。FP64 oracle 对 `tile4` 的 max_rel ≤ 1.67e-4（T=1433 中点 token 最大）。
- 计时：256 MiB 只读流冲刷 L2（计时窗外），25 轮 AB/BA 配对，事件计时；报告 p10/p50/p90/min/max 与胜对数。

## 3. 结果（IQ2 与 Compact 数值一致到 0.1%，下表取 IQ2 日志）

### decode tile8 vs tile4（冷 L2，25 对）

| T | tile4 µs | tile8 µs | Δ p50 | Δ p90 | 胜对 |
|---:|---:|---:|---:|---:|---:|
| 1 | 4.28 | 4.28 | +0.0% | +0.2% | 6/25 |
| 2 | 4.28 | 4.28 | +0.0% | +0.7% | 8/25 |
| 3 | 4.28 | 4.27 | +0.0% | +0.2% | 10/25 |
| 4 | 4.28 | 4.53 | +6.0% | +6.2% | 0/25 |
| 5 | 4.28 | 4.53 | +6.0% | +6.2% | 0/25 |
| 6 | 4.28 | 5.29 | +23.8% | +33.6% | 0/25 |
| 7 | 4.28 | 6.57 | **+53.7%** | +54.3% | 0/25 |
| 8 | 4.28 | 6.83 | **+59.7%** | +60.2% | 0/25 |
| 9 | 4.28 | 6.84 | +54.1% | +60.0% | 0/25 |
| 10 | 4.52 | 6.83 | +50.9% | +59.6% | 0/25 |
| 11 | 4.52 | 6.83 | +51.0% | +52.2% | 0/25 |
| 12 | 4.52 | 6.83 | +50.8% | +54.8% | 0/25 |

注：探针冷 L2 的 tile4 绝对值（4.28 µs）高于生产 nsys 的 2.8 µs（探针单次计时含更冷的权重/激活），因此只使用相对差；但 tile8 的退化幅度远大于任何合理冷热差异。

### prefill 多 expert/x 复用（25 对）

| T | 变体 | tile4 µs | 变体 µs | Δ p50 | Δ p90 | 胜对 |
|---:|---|---:|---:|---:|---:|---:|
| 1433 | multi<4,32> | 203.8 | 178.2 | **−12.6%** | −12.6% | 25/25 |
| 1433 | multi<4,16> | 203.8 | 182.6 | −10.4% | −10.4% | 25/25 |
| 1433 | multi<4,8> | 203.8 | 193.7 | −4.9% | −4.7% | 25/25 |
| 2048 | multi<4,32> | 289.3 | 252.0 | **−12.9%** | −12.8% | 25/25 |
| 2048 | multi<4,16> | 289.3 | 256.6 | −11.2% | −11.0% | 25/25 |
| 2048 | multi<4,8> | 289.3 | 275.0 | −4.7% | −4.7% | 25/25 |
| 805 | multi<4,16> | 117.0 | 106.7 | −8.9% | −8.7% | 25/25 |
| 1239 | multi<4,16> | 176.9 | 158.3 | −10.6% | −10.4% | 25/25 |

`multi<4,4>` 为 +8.5%～+8.9%；`multi<8,4>` 为 +24.5%～+24.7%；`multi<8,8>` 为 +9.8%～+10.1%。表列取 IQ2 日志；Compact 的 `multi<4,32>` 为 T=1433 p50/p90 −12.6%/−12.4%、T=2048 −12.8%/−12.6%（见 `compact.log`）。

## 4. 门槛判定与后续

原报告 Go 门槛：decode 与 prefill 各自 Op 中位 <0 且 p90<0，且 ≥20%；服务 5×100 ABAB 中位 <0 且 ≥2σ。

- decode：tile8 方向相反，**不通过**。
- prefill：最好 −12.8%，**低于 20%，不通过**。
- 因此不进行产品接线，不跑服务 A/B，不修改 `router_tile.cuh`、`moe_ops.cu` 或设备 profile。

未测项：未做 tile16；未做真实 prefill 路由下的端到端（因 Op 门槛已失败）；未测服务配对（按规则未过探针不跑）。

原始日志：`docs/hy-mt3/data/probe-20261229-router/iq2.log`、`compact.log`。

复现：

```bash
NINFER_HYV3_ARTIFACT=models/hyv3/validated/Hy-MT3-30B-A3B-IQ2.ninfer \
NINFER_HYV3_ROUTER_TILE_PROBE=1 ./build-hyv3-ab/tests/Release/ninfer_hyv3_weight_oracle_test.exe
NINFER_HYV3_ARTIFACT=models/hyv3/validated/Hy-MT3-30B-A3B-APEX-I-Compact.ninfer \
NINFER_HYV3_ROUTER_TILE_PROBE=1 ./build-hyv3-ab/tests/Release/ninfer_hyv3_weight_oracle_test.exe
```
