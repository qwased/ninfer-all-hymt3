# HY-MT3-30B-A3B 端到端性能优化交接（2026-12-29）

**（已归档，2026-12-30；后续在行工作见 [handoff.md](../../handoff.md)，验收结果见[验收报告](../review/HY-MT3-APEX性能提升验收报告-2026-12-30.md)）**

**本轮目标：继续推进 NInfer 的 HY-MT3-30B-A3B 端到端性能优化，覆盖 IQ2（12 并发）与 APEX-I-Compact（8 并发）。本轮优先验证“共享专家与 router/routed 的图内并行”，而不是原定的候选 7/8；候选 7/8 保留为后备任务。**

仓库根目录是字面路径 `<workspace>\ninfer-all`，路径中的 `\n` 不是换行。硬件为 RTX 5070 Ti 16 GB、Windows、CUDA 13.3、`sm_120a`；主构建目录 `build-hyv3-ab`。本轮不提交代码。

## 1. 必读与当前状态

必读：`AGENTS.md`、本页、[串行链候选调研](../analysis/HY-MT3-APEX-串行链候选调研-2026-12-28.md)、[剩余优化空间评估](../analysis/HY-MT3-APEX-剩余优化空间评估-2026-12-29.md)。上一轮 handoff 已归档为 [HY-MT3-APEX性能提升2026-12-28handoff.md](HY-MT3-APEX性能提升2026-12-28handoff.md)。

**开轮工作树（2026-12-29 01:07）**：分支 `hymt3`，HEAD `4c9ca4f1a5b1bd467b3782f34bd134d7bd77062b`（`fix(hyv3): route and verify single-token Q3_K`）。未提交：`docs/hy-mt3/handoff.md`（已归档到上述文件后重写为本页）、两份未跟踪报告（[剩余优化空间评估](../analysis/HY-MT3-APEX-剩余优化空间评估-2026-12-29.md)、[候选 6 报告](../measurement/HY-MT3-candidate6-qk-append-2026-12-28.md)）。已有封存二进制全部保留，不覆盖。

**已知状态与边界**：保留共享 route-sort、P3 Q3_K gate/up、D128 Q 预量化；不重开 route-sort 验收或 Q3_K down G4/T2。候选 6（prepare_qk + INT8-G64 KV append）已撤回，不接回，也不把 Op 收益当服务收益。q8 复用候选已撤回且未达 2σ，不作为默认前提。现有 profile 都早于最近落地改动，不能直接拿旧百分比当当前实测。

## 2. 本轮任务与验收条件

### 2.1 冻结当前构建并刷新基线账本

用与 HEAD 一致的 `ninfer-serve` 分别对 `models/hyv3/validated/Hy-MT3-30B-A3B-IQ2.ninfer`（12 路，`configs/hyv3-iq2-12lane.ini`，31,232 INT8 池）与 `models/hyv3/validated/Hy-MT3-30B-A3B-APEX-I-Compact.ninfer`（8 路，`configs/hyv3-apex-compact.ini`，22,528 INT8 池）做轻量 nsys 节点级捕获和 NVTX 客户窗测量。必须核对：实际 decode 批宽分布、实际命中的 router / route-sort / shared expert / routed expert / D128 核名、CUDA Graphs、峰值页、加载后 free、结束时 `active_kv_tokens=0`。记录真实 wall、prefill、decode、TTFT 和功耗。未命中当前核名时不得沿用旧归因。

#### 2.1 执行结果（2026-12-29，已完成）

**构建冻结**：分支 `hymt3`，HEAD `4c9ca4f1a`（`fix(hyv3): route and verify single-token Q3_K`），`build-hyv3-ab` 已按 HEAD 重建；`apps/Release/ninfer-serve.exe` SHA-256 `ef7cd45072d642bc60b97708e7d4074787889e0c237b5b47ac3c280ec1182a58`（nvcc 13.3.33，120a），封存副本 `build-hyv3-ab/apps/Release/ninfer-serve-freeze-20261229-ef7cd450.exe`（同一哈希，不覆盖旧封存）；`tests/Release/ninfer_tests.exe` 同批重建。

**捕获条件**：24 请求（`docs/hy-mt3/workload-suite/data/workload_20261210.jsonl`），INT8-G64 KV，temperature 0，top-k 64，max 1024；nsys 节点级 + NVTX 客户窗；两制品各一条 `bench.stdout.txt`。证据：`docs/hy-mt3/data/profile-20261229-iq2-12/`、`docs/hy-mt3/data/profile-20261229-compact8/`（各含 `report.nsys-rep`、`report.sqlite`、`bench.stdout.txt`、`startup.err`）。

| 指标（本轮 sqlite/bench 实测） | IQ2 12 路 | Compact 8 路 |
|---|---:|---:|
| wall（s） | 25.032 | 28.107 |
| prompt tokens | 34,499 | 34,499 |
| completion tokens | 16,602 | 16,583 |
| prefill（tok/s） | 8,978.6 | 7,615.0 |
| prompt 处理时间（s） | 3.842 | 4.530 |
| agg decode（tok/s） | 663.22 | 589.99 |
| decode 窗口（tok/s） | 666.26 | 595.37 |
| TTFT p95（s） | 1.81 | 1.25 |
| 功耗 avg / max（W） | 255.3 / 280.7 | 261.2 / 280.1 |
| VRAM max（MiB） | 15,003 | 15,391 |
| peak KV pages | 483 / 488 | 334 / 352 |
| 结束 `active_kv_tokens` | 0 | 0 |
| CUDA Graphs | 24 | 16 |
| 加载后 free（MiB） | 613.0 | 161.0 |
| INT8 池 | 31,232（488 页） | 22,528（352 页） |
| weights / KV / workspace（MiB） | 12,472.8 / 1,509.8 / 323.0 | 13,387.9 / 1,089.0 / 318.8 |

**实际 decode 批宽**（按 `d128_attention` 的 decode graph `graphId` 非空、`gridZ` 统计；每轮 48 层各 1 次调用）：IQ2 为 T=1..12 全部出现，其中 T=2 为 432 次 graph 调用（约 9 轮），T=11/12 最多（24,096/23,136 次调用，约 502/482 轮）；Compact 为 T=1..8，T=8 最多（81,216 次，约 1,692 轮），T=2 为 6,240 次（约 130 轮尾批）。各宽度另有 48 次非 graph 调用（预热/准备阶段）未计入。

**当前实测核名（sqlite，top 总时长）**：
- IQ2：`compact_expert_kernel<(ggml_type)22,true,2,2,1>` 5,876 ms（IQ2_S）；`compact_expert_down_3w_kernel<(ggml_type)12,false>` 1,756 ms（Q4_K；Q6_K 是 1,595 ms 的 `mul_mat_q<Q6_K,J16>`）；`d128_attention<true,16,1,true,true>` 2,133 ms；`fused_route_sort_kernel` 446 ms；`logits_tile_kernel<4>` 521 ms；shared expert：`bf16_general_gemv_kernel<11>` 520 ms + `bf16_general_gemv_together_kernel<11>` 422 ms，T=12 的 `bf16_general_fp32_rows_kernel<2,768,2048,...>` 239 ms + `<1,2048,768,...>` 142 ms。
- Compact：`compact_expert_kernel<Q3_K,true,2,2,6>` 5,698 ms；`compact_expert_down_3w_kernel<Q3_K,false>` 3,341 ms；`d128_attention<true,16,1,true,true>` 2,258 ms；`vec::moe_kernel<Q4_K,2,...>` 1,520 ms；`vec::jobs_kernel<Q4_K,8,...>` 1,029 ms；`fused_route_sort_kernel` 614 ms；`logits_tile_kernel<4>` 589 ms；shared expert：`vec::kernel<Q6_K,8,...>` 1,852 ms（245,485 次调用）。

**记录规则**：旧 profile（12-23/12-27/12-28）的百分比一律不作为本轮当前归因；2.2 探针形状与基线以本表及两份 sqlite 为准。

### 2.2 独立探针/层银行验证共享专家与 router/routed 并行（先不改产品路径）

先读 `src/models/hyv3/{program.cpp,experts.cpp}` 与已有 graph 内 side-stream 先例 `models/weight_read_ahead.cpp`，确认：共享专家只读取 norm 的只读输入、router/routed 链的依赖、`DeviceArena` workspace 生命周期、PDL 语义，以及 eager/Graph 捕获/回放边界。

用真实权重和真实路由分布分别做 IQ2 T=12 与 Compact T=7/T=8（并覆盖实际尾批，如 T=1）的独立层银行 A/B：A 为当前串行 `dense(shared) → experts.run`；B 为 side stream fork/join。两侧都必须完整包含共享 gate/up/中间激活/down、router logits + route-sort、routed gate/up/中间量化/down 和 `ffn_residual`；计入事件与同步成本。

正确性必须对串行路径逐位一致（含 ±0、fixed-point 和 BF16 边界），并与独立 oracle 核对共享输出、路由输出、残差；覆盖 Graph 捕获/回放输入变化、乱序路由、重复专家、尾批和空/偏斜路由；对新增 side-stream 代码做 memcheck/racecheck/synccheck。

性能用交错 AB/BA 配对比较完整层银行或 MoE 段净时间，报告各形状中位、范围、p90、胜对数和最差退化。若 DRAM 争用或 fork/join 成本抵消收益、或不能证明 arena/stream 生命周期安全，记录反例并判 No-Go，不进入产品。

#### 2.2 执行结果（2026-12-29，No-Go）

独立 probe 已实现并跑完两制品 25 对 AB/BA：IQ2 L1/L20 T=1/12、Compact L1/L20 T=1/7/8，另覆盖空/偏斜/重复/乱序路由。A/B 的 shared FP32、fixed uint64、routed middle BF16、residual BF16 全部逐字节 0 diffs；同 trace 路由下复刻链与产品 `Experts::run` 的 residual 逐字节相同；shared/routed/router FP64 oracle 与 residual 精确重建通过；memcheck/racecheck/synccheck 均 0。

性能结论：B **没有赢过主形状**。IQ2 T=12 为 +0.40%～+1.31%（L20 9/25 胜、L1 2/25 胜），Compact T=7/T=8 为 +0.20%～+5.21%（最好 L20 T=8 11/25 胜），T=1 为 +20.9%～+34.1%，四个边界路由 +17.3%～+60.1%。分解显示 B≈max(shared,routed)+16.8～34.4 µs 的 fork/join/事件开销，而 shared 本身仅 10.5～26.1 µs，开销恒大于可重叠收益。判定 **No-Go，不进入 2.3 产品接线**；原始报告见 [共享专家并行层银行报告](../measurement/HY-MT3-APEX-共享专家并行层银行-2026-12-29.md)。

### 2.3 最小产品接线候选（仅正确性和 Op 配对过关后）

保留原串行路径作为回退；核对真实 artifact eager/Graph、1/8/12 路 logits 与受影响测试，再做服务 A/B。A/B 只差本候选，留存源码 diff、二进制 SHA-256，并核对每轮实际启动命令和运行参数。用同一 RTX 5070 Ti、两制品各自固定模型和 INI、INT8 KV、温度 0、top-k 64、输出上限 1024。八路沿用 `docs/hy-mt3/workload-suite/data/real_cand3_minbs5_workload.jsonl` 的 100 条有效 `stop`，各做 5 对 × 100 条 AB/BA；分制品报告墙钟和 decode ms/token 的配对中位、范围、胜对数和最差退化，以及 TTFT p95、prefill、完成和 `stop` 数、输出 token 差、Graphs、KV 页归零、峰值显存与功率。一款制品稳定变慢就不设为共享默认。只有主张单路收益才另做同机单路服务配对；若 TTFT 尾部退化可重复且足以改变采用决定，再做针对性归因。

### 2.4 NVTX 输出提交/发布关键路径只读归因

量化 sample 后的 D2H/wait、preview/stop/feed、commit/publish 与下一次 graph launch 之间的真实 GPU 空窗；只有可干预段有明确 wall 尺度才立项流水化实现，否则只记录数据，不在本轮改 runtime。

#### 2.4 只读归因结果（2026-12-29，已完成）

从两份基线 `report.sqlite` 的 `cudaGraphLaunch` / `cudaStreamSynchronize` / `cudaMemcpyAsync` API 时间与完整核时间线（跳过启动 graph prepare 的 30/20 次 launch）计算 decode 轮次：

| 制品 | 轮数 | host interval p50 | GPU busy p50 | GPU idle p50（占比） | idle p90（占比） | host tail p50/p90 | memcpy API p50（全部类型） | graph launch API p50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IQ2 12 路 | 1,878 | 12,643.8 µs | 12,043.4 µs | 550.0 µs（4.66%） | 727.9 µs（6.20%） | 212.5 / 304.2 µs | 72.2 µs | 274.1 µs |
| Compact 8 路 | 2,656 | 10,143.4 µs | 9,794.9 µs | 330.6 µs（3.98%） | 527.7 µs（6.23%） | 78.3 / 212.3 µs | 50.9 µs | 195.3 µs |

`GPU idle ≈ memcpy API（全部类型）+ graph launch API + host tail`（IQ2 72.2+274.1+212.5=558.8 µs vs 550.0；Compact 50.9+195.3+78.3=324.5 vs 330.6），说明空窗基本可由这三段解释，没有大的未解释段。表中 72.2/50.9 µs 是每轮全部 `cudaMemcpyAsync` API 时间（以 H2D 为主），不是 D2H；按 copyKind 拆分的 D2H-only API p50 约 6.0/5.5 µs（设备侧 D2H copy 约 0.86/0.64 µs）。host tail 是 `cudaStreamSynchronize` 返回后到下一次 `cudaGraphLaunch` 之间的 host-only 时间，包含 preview/stop/feed 与 commit/publish，但当前 sqlite 无法再细分。

**临时 NVTX 分段（已完成）**：在 `sample()` 的 `preview_model`/`preview_terminal` 外包 `hyv3.sample.preview`、`r.commit()` 外包 `hyv3.sample.commit`，重建临时 `ninfer-serve`（SHA-256 `375d94b5…`），用 `run_nvtx2.sh` 以 `curl /health` 轮询（上次错误地等 `service.err` 中的 `HYV3:`，空等 300 s 超过 nsys `--duration=120`，本次已修正），两制品各重跑一次 24 请求捕获。decode 轮（host interval < 30 ms）结果：

| 分段（p50） | IQ2 12 路（1,875 轮） | Compact 8 路（2,645 轮） |
|---|---:|---:|
| host tail | 204.8 µs（p90 332.1） | 116.4 µs（p90 258.7） |
| preview | 21.6 µs（11.4%） | 14.2 µs（12.2%） |
| commit | 100.5 µs（45.1%，p90 177.8） | 26.6 µs（24.2%，p90 109.7） |
| other host-only | 81.9 µs（43.6%） | 63.3 µs（61.4%） |

单次 preview p50 1.1/1.0 µs、p90 7.1 µs；单次 commit p50 2.8/2.5 µs、p90 15.0/9.8 µs、p99 120.8/92.1 µs（每轮 IQ2 约 8.7 次、Compact 约 6.2 次）。口径说明：基线表使用跳过 30/20 次 launch（IQ2 1,878 轮、Compact 2,656 轮）；NVTX 捕获统一跳过 30 次 launch（IQ2 1,875 轮、Compact 2,645 轮）。临时 NVTX 捕获的绝对 tail 受插桩/运行波动影响（Compact 116.4 vs 基线 78.3 µs），跨构建只比较同次捕获内占比，绝对 tail 以基线 sqlite 为准。可干预段只有 commit/publish：若完全从关键路径消除，wall 上界 IQ2 100.5/12,644.9 = **0.79%**、Compact 26.6/10,235.0 = **0.26%**；preview 不可绕过且仅 0.17%/0.14%。该上界未扣客户端写入阻塞（commit 长尾），实际可重叠比例更低。**本轮只记录，不改 runtime**；deferred commit 若后续立项，需另行服务 A/B，且上界 <1%。证据：`docs/hy-mt3/data/probe-20261229-nvtx/{gap-analysis-2.txt,iq2-12/,compact8/}`。源码与封存 exe 已恢复：`src/runtime/engine/hyv3_core.cpp` git clean，`ninfer-serve.exe` SHA-256 回到 `ef7cd450…82a58`（干净源码重建哈希因版本串 dirty 状态不同，产品 exe 直接用封存副本还原）。

### 2.5 后备：候选 7，再到候选 8

如果共享并行在层银行阶段被证明无净收益或工程阻塞，再按原规则转候选 7：先用刷新后的 profile 核对两制品实际 router dispatch、批宽和 router→route-sort 串行成本，判断 tile8 能替换哪些步（优先检查 prefill 多 expert/x 复用，不只看 decode T≤8）；只有现有证据和独立探针都显示收益能与波动区分，才做完整 Op 配对和服务 A/B。候选 8（residual + RMSNorm）仅在候选 7 有结论后启动，先确认 residual 的其他消费者和 BF16 舍入边界，按同样的独立 oracle → Op 配对 → 两制品服务顺序验证。任何未过探针门槛的候选不跑服务；已接入但服务不通过则撤回接线。

#### 2.5 候选 7 探针结果（2026-12-29，No-Go）

独立 probe（`tests/models/hyv3/router_tile_probe.cu`，真实 router 权重，冷 L2，25 轮 AB/BA，两制品）：

- decode tile8：T=7 中位 +53.7%～+53.8%、T=8 +59.5%～+59.7%（0/25 胜），T=1–3 持平，T=4–6 +6%～+29%，T=9–12 +51%～+60%；方向相反。
- prefill 多 expert/x 复用：最好 `multi<4,32>` 在 T=1433/T=2048 为 IQ2 −12.6%/−12.9%、Compact −12.6%/−12.8%（25/25 胜，p90：IQ2 −12.6%/−12.8%、Compact −12.4%/−12.6%），低于 ≥20% 门槛；`multi<4,16>` −10.4%～−11.2%；`multi<8,*>` +9.5%～+24.7%。
- 正确性：tile8 T=1..12 与 tile4 逐字节 0 diffs；全部 multi 变体在 805/1239/1433/2048 与 tile4 逐字节 0 diffs；FP64 oracle max_rel ≤1.67e-4。

判定 **No-Go**：decode 与 prefill 均未达 ≥20%；不接线、不跑服务。报告：[router tile8 候选 7](../measurement/HY-MT3-APEX-router-tile8-候选7-2026-12-29.md)，原始日志 `data/probe-20261229-router/{iq2.log,compact.log}`。

#### 2.5b 候选 8 探针结果（2026-12-29，No-Go）

独立 probe（`tests/models/hyv3/residual_rmsnorm_probe.cu`，真实 FP32 norm gain，冷 L2，25 轮 AB/BA，两制品）：

- 正确性：fused 写出的 residual 字节与生产 `residual_kernel` 0 diffs，fused norm 与生产 `rmsnorm_d2048_bf16x2_kernel<Plain,float>` 0 diffs（T=1..12、805、1239、1433、2048）；FP64 norm oracle rel-L2 1.601e-3（BF16 量化尺度内）。
- 过程披露（验收补充）：证据目录保留 4 份探针早期失败日志 `data/probe-20261229-residual/flaky1..4.log`（02:57:52–02:58:15，T=1239/T=805 fused residual 字节不一致）；探针源码 02:58:39 修改、测试二进制 02:59:02 重建后 `iq2-run1..3.log`/`compact.log` PASS，验收复核当前二进制 IQ2 16 次 + Compact 3 次全部 PASS（日志 `data/verify-accept-20261229/residual-*.log`）。
- nsys 纯 kernel 时长（IQ2，Compact 一致）：T=7 两核 1.60 µs vs fused 1.50（−6.3%）；T=8 1.63 vs 1.50（−8.0%）；T=12 1.69 vs 1.50（−11.2%）——均低于 ≥25% / ≥0.6 µs 门槛。prefill T=1433 18.62 vs 27.62（+48.4%）、T=2048 67.52 vs 74.75（+10.7%），明确退化。
- 方法提示：直接事件计时把两次 kernel 的 launch 间隙算入，decode 曾显示 −37%～−49%，但那是 launch 开销放大；门槛必须用 nsys 纯 kernel 时长。

判定 **No-Go**：decode 纯 kernel 仅 −6%～−11%（0.10–0.19 µs），prefill 在 1433/2048 退化；不接线、不跑服务。报告：[residual+RMSNorm 候选 8](../measurement/HY-MT3-APEX-residual-rmsnorm-候选8-2026-12-29.md)，原始日志 `data/probe-20261229-residual/`。

### 2.6 禁止项

不修改 `third_party`；Q6_K/Q3_K padded `cp.async` 等需要 `third_party` 授权的候选只写清待授权项和证据，不在本轮自行实施。不重开已判停项：route-sort、P3 IQ2_S/Q4_K 单 token、Q4_K gate/up 专用核、Q3_K down G4/T2、Q6_K/宽向量已否决变体、D128 ring3/4w/2w、dense vec min4、候选 6、9 路以上扩容、host/disk 吞吐路线、前缀缓存默认开启。

## 3. 记录规则

把采用、判停或证据不足的结论和原始报告准确路径写回本页；未测项目、不利结果和平台限制明确披露。完成后报告目标、硬件/工具链、负载、命令和可解释结果，不以 Op 微基准代替端到端收益。证据目录按既有约定放在 `docs/hy-mt3/data/` 与 `docs/hy-mt3/workload-suite/runs/`（均被 gitignore）；报告写在 `docs/hy-mt3/reports/`。

## 4. 执行账本

| 项 | 状态 | 证据/结论 |
|---|---|---|
| 当前构建冻结与基线刷新（2.1） | 已完成 | `ninfer-serve` SHA-256 `ef7cd450…82a58`，封存 `ninfer-serve-freeze-20261229-ef7cd450.exe`；IQ2 12 路 wall 25.032 s / decode 663.22 tok/s；Compact 8 路 wall 28.107 s / decode 589.99 tok/s；证据 `docs/hy-mt3/data/profile-20261229-iq2-12/`、`docs/hy-mt3/data/profile-20261229-compact8/` |
| 共享专家/router 并行层银行（2.2） | 已完成（No-Go） | 两制品 25 对：主宽度 B +0.20%～+5.21%，T=1 +20.9%～+34.1%，边界 +17.3%～+60.1%；fork/join 16.8～34.4 µs > shared 10.5～26.1 µs；证据 [报告](../measurement/HY-MT3-APEX-共享专家并行层银行-2026-12-29.md)、`data/probe-20261229-layerbank/` |
| 最小产品接线与服务 A/B（2.3） | 未开始（2.2 No-Go，不接线） | — |
| 输出提交/发布 NVTX 归因（2.4） | 已完成（只读，不改 runtime） | NVTX 分段：IQ2 12 路 tail p50 204.8 µs，preview 21.6（11.4%）/commit 100.5（45.1%）/other 81.9 µs；Compact 8 路 tail 116.4 µs，preview 14.2（12.2%）/commit 26.6（24.2%）/other 63.3 µs；commit 全消除上界 0.79%/0.26% wall；证据 `data/probe-20261229-nvtx/gap-analysis-2.txt` |
| 候选 7（router tile8） | 已完成（No-Go） | decode tile8 T=7/8 +53.7%/+59.7%；prefill multi<4,32> IQ2 −12.6%/−12.9%、Compact −12.6%/−12.8%（<20%）；逐字节一致；证据 [报告](../measurement/HY-MT3-APEX-router-tile8-候选7-2026-12-29.md)、`data/probe-20261229-router/` |
| 候选 8（residual + RMSNorm） | 已完成（No-Go） | residual/norm 逐字节 0 diffs；nsys 纯 kernel decode −6.3%～−11.2%（0.10–0.19 µs，<25%/0.6 µs）；prefill T=1433 +48.4%、T=2048 +10.7%；最终二进制复核 19/19 PASS（含早期 flaky 日志披露）；证据 [报告](../measurement/HY-MT3-APEX-residual-rmsnorm-候选8-2026-12-29.md)、`data/probe-20261229-residual/` |

## 5. 进度日志

- **2026-12-29 01:07** 开轮：旧 handoff 归档，新账本建立；分支 `hymt3`，HEAD `4c9ca4f1a`，保留全部未提交改动与封存二进制。
- **2026-12-29 01:20** 2.1 完成：IQ2 12 路与 Compact 8 路各做一次 24 请求 nsys + NVTX 捕获；wall 25.032/28.107 s，decode 663.22/589.99 tok/s，TTFT p95 1.81/1.25 s，结束 `active_kv_tokens=0`；证据见上表。
- **2026-12-29 01:2x** 2.2 开始：读取 `program.cpp`/`experts.cpp`/`weight_read_ahead.cpp` 与现有 `test_weight_oracle.cpp`，准备真实路由 trace 的独立层银行 A/B probe。
- **2026-12-29 02:xx** 2.2 完成并判 **No-Go**：独立 probe（`tests/models/hyv3/test_weight_oracle.cpp` 环境变量门控 + `layer_bank_burn.cu`）跑两制品 25 对；A/B 逐位一致、oracle 与 sanitizer 通过；B 在主宽度 +0.20%～+5.21%、T=1 +20.9%～+34.1%、边界 +17.3%～+60.1%。fork/join 开销 16.8～34.4 µs 大于 shared 10.5～26.1 µs。不进入 2.3，转 2.4。
- **2026-12-29 02:5x** 候选 7 探针完成并判 **No-Go**：tile8 decode T=7/8 +53.7%/+59.7%；prefill multi<4,32> −12.6%/−12.8%，低于 20% 门槛；两制品逐字节一致；不接线、不跑服务。
- **2026-12-29 03:0x** 候选 8 探针完成并判 **No-Go**：residual/norm 逐字节 0 diffs；nsys 纯 kernel decode 仅 −6.3%～−11.2%（0.10–0.19 µs），prefill T=1433 +48.4%、T=2048 +10.7%；直接事件计时因 launch 间隙高估到 −37%～−49%，已在报告中披露；不接线、不跑服务。
- **2026-12-29 03:1x** 回归：不带 probe 环境变量的 `ninfer_hyv3_weight_oracle_test`（IQ2）PASS；产品 exe 哈希保持 `ef7cd450…82a58`；`src/`、`include/`、`third_party/` 无 diff；新增 probe 均为 tests 下未跟踪文件，未接线产品。

## 6. 参考入口

- 上一轮归档：[HY-MT3-APEX性能提升2026-12-28handoff.md](HY-MT3-APEX性能提升2026-12-28handoff.md)
- 串行链候选调研：[HY-MT3-APEX-串行链候选调研-2026-12-28.md](../analysis/HY-MT3-APEX-串行链候选调研-2026-12-28.md)
- 剩余优化空间评估：[HY-MT3-APEX-剩余优化空间评估-2026-12-29.md](../analysis/HY-MT3-APEX-剩余优化空间评估-2026-12-29.md)
- 候选 6 判停报告：[HY-MT3-candidate6-qk-append-2026-12-28.md](../measurement/HY-MT3-candidate6-qk-append-2026-12-28.md)
- 共享专家并行层银行（2.2 No-Go）：[HY-MT3-APEX-共享专家并行层银行-2026-12-29.md](../measurement/HY-MT3-APEX-共享专家并行层银行-2026-12-29.md)
- 候选 7 探针（No-Go）：[HY-MT3-APEX-router-tile8-候选7-2026-12-29.md](../measurement/HY-MT3-APEX-router-tile8-候选7-2026-12-29.md)
- 候选 8 探针（No-Go）：[HY-MT3-APEX-residual-rmsnorm-候选8-2026-12-29.md](../measurement/HY-MT3-APEX-residual-rmsnorm-候选8-2026-12-29.md)
- 验收报告：[HY-MT3-APEX性能提升验收报告-2026-12-30.md](../review/HY-MT3-APEX性能提升验收报告-2026-12-30.md)
- 下一轮计划：[HY-MT3-APEX下一轮性能优化计划-2026-12-30.md](../../plans/HY-MT3-APEX下一轮性能优化计划-2026-12-30.md)
- 下一轮执行账本：[handoff.md](../../handoff.md)
- 本轮结束时的下一会话提示词已过期，仅作为历史数据保留：`docs/hy-mt3/data/handoff/next-window-prompt-2026-12-29b.md`
