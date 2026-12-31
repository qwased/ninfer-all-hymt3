# HY-MT3-APEX N6 收尾：两制品 24 条回归与轻量 CUDA Graph 节点级 profile

日期：2026-12-31。范围：N1（BF16 行复用覆盖）与 N2（D=2048 norm→q8 融合）已采用后的 N2 构建（`d444a960…`）；N3 已判停 No-Go（见 [N3 报告](HY-MT3-APEX-路由分派插桩-候选N3-2026-12-31.md)）。N4 Q3_K 4-pair 与 N5 是在本 N6 运行之后完成的独立任务（N4 No-Go；N5 Q3_K Go、Q6_K No-Go），不在本报告的 profile 覆盖范围内；最终产品构建为 N5 Q3_K 封存 `79fd6532…`，其验证见 N5 报告及验收报告补充。结论：**本 N6 运行的两制品 24 条回归与轻量 nsys profile 均通过**，采用后的新核在真实负载中命中，运行态、显存与数值一致性检查无异常；本轮为单次 24 条回归，不替代已有 N1/N2 的 5×100 配对证据。

## 1. 构建与条件

- 服务二进制：本 N6 运行使用 N2 采用构建 `ninfer-serve-n2-freeze-20261231-d444a960.exe`，SHA-256 `d444a960fcfe5dc9f3dbb8a3234d8a7c9ca1656bec4d678e8aa101d100224187`（当次 `ninfer-serve.exe` 与它相同；验收时当前 `ninfer-serve.exe` 已更新为 N5 Q3_K 封存 `79fd6532…`，不是本 N6 的 profile 对象）；基线参考为旧封存 `ninfer-serve-freeze-20261229-ef7cd450.exe`（`ef7cd45072d642bc60b97708e7d4074787889e0c237b5b47ac3c280ec1182a58`）。
- 环境：RTX 5070 Ti 16 GB，Windows，CUDA 13.3.33，`sm_120a`；测量前后 GPU 无其它计算进程。
- 负载：`docs/hy-mt3/workload-suite/data/workload_20261210.jsonl`，24 条，temperature 0.0、top-k 64、max_tokens 1024、INT8-G64 KV，与 2026-12-29 基线 profile 的源与并发一致；IQ2 使用 `configs/hyv3-iq2-12lane.ini`（12 路），Compact 使用 `configs/hyv3-apex-compact.ini`（8 路）。
- 回归目录：`docs/hy-mt3/data/n6-final-20261231/{iq2,compact}/regress/`；轻量 profile：同目录下 `profile/`（nsys `--trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node --duration=65 --export=sqlite`）。两制品均 24/24 `stop`、`failed=0`，服务日志无 ERROR/FATAL/OOM 行。

## 2. 24 条回归结果（正常启动，无 nsys）

| 指标 | IQ2 基线（2026-12-29 profile） | IQ2 N6 最终构建 | Compact 基线（2026-12-29 profile） | Compact N6 最终构建 |
|---|---:|---:|---:|---:|
| wall（s） | 25.032 | **23.873** | 28.107 | **27.311** |
| 服务端 prefill（tok/s） | 8,978.6 | **9,154.1** | 7,615.0 | **7,568.3** |
| 客户端 agg decode（tok/s） | 663.22 | **696.14** | 589.99 | **607.85** |
| decode_window（tok/s） | 666.26 | 702.55 | 595.37 | 610.92 |
| TTFT p95（s） | 1.81 | 1.74 | 1.25 | 1.37 |
| power avg / max（W） | 255.3 / 280.7 | 248.8 / 277.6 | 261.2 / 280.1 | 250.2 / 270.9 |
| VRAM max（MiB） | 15,003 | 14,957 | 15,391 | 15,343 |
| 峰值 KV 页 / 池 | 483 / 488 | 483 / 488 | 334 / 352 | 334 / 352 |
| 结束 `active_kv_tokens` | 0 | 0 | 0 | 0 |
| 峰值 active requests | 12 | 12 | 8 | 8 |
| `requests_deferred` | 0 | 0 | 0 | 0 |
| CUDA Graphs | 24 | 24 | 16 | 16 |
| 加载后 free（MiB） | 613.0 | 647.0 | 161.0 | 197.0 |

说明：这是单次 24 条回归与基线 profile 的对照，不构成配对统计结论；基线本身的验收复核已出现 24.415 s（IQ2）/27.64 s（Compact）的运行波动。因果性能结论以 N1/N2 报告中的 5×100 配对为准。Compact 的 prefill 与 TTFT p95 相对基线没有改善（prefill −0.6%，TTFT +0.12 s，单次运行）；N2 的服务配对结论来自 5×100，不来自本表。

## 3. 轻量 nsys 节点级 profile

两制品均在 24/24 `stop`、`failed=0` 下完成捕获；profile 运行自身有开销（profile 臂 wall：IQ2 24.516 s / Compact 28.147 s，agg decode：676.95 / 591.11 tok/s），不作为性能基线。

### 3.1 CUDA Graph 与运行态

| 项目 | IQ2 | Compact |
|---|---:|---:|
| `cudaGraphInstantiate_v12000` | 24 | 16 |
| `cudaGraphDestroy_v10000` | 24 | 16 |
| `cudaGraphUpload_v10000` | 24 | 16 |
| `cudaGraphLaunch_v10000` | 1,932 | 2,708 |
| `CUDA_GRAPH_NODE_EVENTS` 行数 | 76,392 | 47,904 |
| distinct `graphNodeId` | 51,312 | 32,192 |
| 结束 `active_kv_tokens`（回归） | 0 | 0 |

### 3.2 采用核命中（SQLite 节点级归因）

- IQ2 **N1 BF16 行复用**：`bf16_general_row_reuse_kernel` 在真实负载中命中。主要实例：`P=2,768x2048` T=12 22,795 次 / 239.49 ms，T=11 23,500 次 / 238.07 ms；`P=1,2048x768` T=12 22,795 次 / 143.02 ms，T=11 23,500 次 / 139.74 ms；另有 T=9、7、1 等实例。Compact 无该核（其 shared/dense 不是 BF16，符合 N1 范围）。
- **N2 D=2048 norm→q8 融合**：`rmsnorm_d2048_bf16x2_kernel<Plain, float, Quantize=true>` IQ2 121,752 次 / 197.52 ms，Compact 260,736 次 / 425.37 ms；未融合 `Quantize=false` 实例 IQ2 69,047 次 / 95.17 ms、Compact 5,141 次 / 19.96 ms。`quantize_vector_kernel` 仍在剩余路径命中：IQ2 184,774 次 / 159.14 ms，Compact 391,223 次 / 318.40 ms。
- 两制品 profile 的 kernel 行均通过 `StringIds` 正确解析（含 CUDA Graph 节点）；未观察到 CUDA Graph 关闭或 eager 回退。

## 4. 服务 5×100 配对证据与限制

本轮没有重复跑最终构建对旧基线的直接 5×100；沿用已完成的配对证据：

- N1（IQ2）：`ef7cd450…` → `09cc6ee1…`，5×100 配对 Δwall 中位 −0.458%（5/5 胜，σ 0.204%，2σ 0.408%），两臂 500/500 stop、completion 差 −0.005%。
- N2（Compact 与 IQ2）：`09cc6ee1…` → `d444a960…`，Compact Δwall 中位 −0.598%（5/5 胜，σ 0.110%，2σ 0.219%）、IQ2 Δwall 中位 −0.232%（5/5 胜，σ 0.131%，2σ 0.261%），两制品两臂 500/500 stop，completion 差均在 ±0.05% 内。
- 因此本 N6 运行构建 `d444a960…` 是 N2 5×100 的 B 臂，N1+N2 的净效果可由两步配对链解释（IQ2 约 −0.69% wall，两步非同一对直接测量，不能当作单次配对估计；Compact 主要由 N2 的 −0.598% 贡献）。N1/N2 的原始运行目录与完整表见各自报告。
- 最终 N5 Q3_K 构建 `79fd6532…` 的 65 s 节点级 nsys 补充 profile 已在验收阶段完成（IQ2/Compact 24/24 stop、无错误、Launch 1,932/2,695、Instantiate 24/16、events 76,392/47,904，见验收报告 §2.1 与 `docs/hy-mt3/data/accept-20261231/n6-n5/`）；本报告 §1–§3 的 N6 原始运行仍只覆盖 N1/N2 的 N2 构建，两者不可混为同一次采集。

## 5. 证据路径

- 回归：`docs/hy-mt3/data/n6-final-20261231/{iq2,compact}/regress/`（`bench.stdout.txt`、`per_request.json`、`requests.jsonl`、`service.err`、`after.metrics`）
- 轻量 profile：`docs/hy-mt3/data/n6-final-20261231/{iq2,compact}/profile/`（`report.nsys-rep`、`report.sqlite`、`bench.stdout.txt`、`per_request.json`、`service.log`）
- N6 运行脚本与日志：`docs/hy-mt3/data/n6-final-20261231/{run_regress.sh,run_profile.sh,regress.log,profile-iq2.log,profile-compact.log}`
- N1 报告：[HY-MT3-APEX-bf16行复用-候选N1-2026-12-31.md](HY-MT3-APEX-bf16行复用-候选N1-2026-12-31.md)
- N2 报告：[HY-MT3-APEX-norm-q8融合-候选N2-2026-12-31.md](HY-MT3-APEX-norm-q8融合-候选N2-2026-12-31.md)
