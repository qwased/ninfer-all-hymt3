# HY-MT3 APEX-I-Compact 22,528 池 100 请求 soak 确认（2026-12-28）

本报告是 [APEX 性能提升计划](../../plans/HY-MT3-APEX性能提升计划-2026-12-27.md) §2.2 P1 的实测确认：在同一 exe、同一模型、同一配置下只改 `--kv-capacity`，用 100 条真实翻译负载做 5 对交错 ABAB，核对 22,528 相对 20,480 是否满足全部 Go 条件。

## 1. 结论

**No-Go（按计划 §2.2/§3.6 的 Go 条件未满足；不是性能退化，而是本 100 请求负载下差异未证实）**。

- 安全类条件全部通过：10/10 次服务 `CUDA Graphs` 开启、无 `eager decode`、加载后 free 161.0 MiB（22,528）/ 259.0 MiB（20,480）、无 OOM、两臂各 500/500 `stop` 且 `failed=0`、completion 总量差 +0.013%（≤1%）、峰值 KV 页 280（≤352）、结束后 `active_kv_tokens=0`。
- **未通过项是 Go 条件 3**：22,528 相对 20,480 的配对 wall 中位为 **+0.013%**（σ 0.51%，|Δ| < 2σ，未达到“中位 <0 且 ≥2σ”）；第二分支要求“wall 不劣于 +0.5% 且 TTFT p95 中位改善 ≥1.0 s”，wall 满足（+0.013%），但 **TTFT p95 中位改善 = 0.0 s**（两臂均为 0.39 s），未达到 1.0 s 门槛。
- 计划 §3.6 的 Hold 仅适用于“单次运行或 free 在 100–140 MiB”，本次为完整 5 对且 free=161 MiB，故不适用；按决策表落入 No-Go。计划 §2.2 的 No-Go 触发条件写的是“wall 退化超过 1% 且 TTFT 无改善”，本次 wall 仅 +0.013%（噪声内），因此更准确的表述是“未证实/未达 Go 门槛”，而非性能回归。
- 与 2026-12-27 的 24 请求结果（20,480 峰值 316/320 页、TTFT p95 3.32 s；22,528 为 1.39 s）不同，本 100 请求负载峰值只有 **280 页**，低于 20,480 的 320 页容量，20,480 未触发准入等待，因此 TTFT 无差异。原因是该负载平均 prompt 995.6 token（24 请求负载为 1,437.5）、平均 completion 317.2 token（24 请求负载为 691.8），8 路预约未超过 320 页。
- 未修改任何配置/源码/文档；`configs/hyv3-apex-compact.ini` 仍为当前仓库状态（默认 `kv-capacity = 22528`，来自基线提交 `031898606`）。是否按计划 §2.2 No-Go 措辞回退到 20,480 由主 agent 决定。

## 2. 环境与对象

- 主机：Windows 11，RTX 5070 Ti 16 GB（驱动 621.47，CUDA UMD 13.5；空闲 0 MiB / 0% / P8 约 11 W；运行期间 SM 3037–3052 MHz、显存 14301 MHz、平均功耗约 252–253 W）。
- 分支/工作树：`hymt3`，HEAD `2bb50cb26`（`docs(hy-mt3): archive the APEX handoff and open the performance round`），工作树干净；基线提交 `031898606`。
- 服务端 exe：`<repo>/build-hyv3-ab/apps/Release/ninfer-serve.exe`，130,282,496 B，修改时间 2026-12-27 04:54:32，SHA-256 `c53067d722447df002abc76eeeb538ddcf65cc3442cc564908429d1f9fd002ee`；启动日志 `build 2026-12-14.1+2026-12-14.1-50-gbb024307d-dirty (nvcc 13.3.33, 120a)`。
- 模型：`<repo>/models/hyv3/validated/Hy-MT3-30B-A3B-APEX-I-Compact.ninfer`，14,047,939,584 B，SHA-256 `9bfb51cb33b24225f5e439c72a58665b650de6e4abe837b4a338e3f545b78844`。
- 配置：`<repo>/configs/hyv3-apex-compact.ini`（`max-context 20480`、`max-concurrency 8`、`kv-capacity 22528`、`kv-dtype int8`、`thinking false`、`decode-rounds-per-prefill 1`）。
- 负载：`docs/hy-mt3/workload-suite/data/real_cand3_minbs5_workload.jsonl`（110 行，其中 100 条有效 `stop` 样本；`--count 100 --only-stop`）。计划示例中的 `workload_20261210.jsonl` 只有 36 行 / 24 条有效，不适用。
- 采样：temperature 0、top-p 1.0、top-k 64、min-p 0、presence/frequency penalty 0、`--max-tokens 1024`、并发 8、5 对交错。

## 3. 精确命令与 dry-run 核对

- 臂 A（默认）：config 默认 `kv-capacity = 22528`，无额外服务端参数。
- 臂 B（20,480）：同一 exe/config，额外 `--server-arg-b '--kv-capacity 20480'`。
- `abab.py` 语义：每对按 A→B / B→A 交替；`Δ = B/A - 1`（负值表示 B 更快），因此本报告中 **B = 20,480、A = 22,528**；下文另列 `22,528 相对 20,480` 的方向（≈ `-(B/A-1)`）。

dry-run（输出已保存，确认两臂服务端命令仅差 `--kv-capacity 20480`）：

```powershell
$py = '<repo>/.venv-hyv3/Scripts/python.exe'
$suite = '<repo>/docs/hy-mt3/workload-suite'
& $py -B -X utf8 "$suite/scripts/abab.py" `
  --server-a '<repo>/build-hyv3-ab/apps/Release/ninfer-serve.exe' `
  --server-b '<repo>/build-hyv3-ab/apps/Release/ninfer-serve.exe' `
  --model '<repo>/models/hyv3/validated/Hy-MT3-30B-A3B-APEX-I-Compact.ninfer' `
  --config '<repo>/configs/hyv3-apex-compact.ini' `
  --server-arg-b '--kv-capacity 20480' `
  --source "$suite/data/real_cand3_minbs5_workload.jsonl" `
  --count 100 --concurrency 8 --temperature 0 --max-tokens 1024 --pairs 5 `
  --run-dir '<repo>/docs/hy-mt3/data/verify-20261228-p1' `
  --label p1-22528-vs-20480 --dry-run
```

dry-run 中 A 臂服务端命令结尾为 `... --cors`，B 臂为 `... --cors --kv-capacity 20480`；其余参数（模型、config、host、model-id、采样参数）完全一致。正式运行时去掉 `--dry-run`，同一命令、同一 run-dir。

## 4. 结果

### 4.1 每臂中位/汇总（5 次运行）

| 指标 | A = 22,528（默认） | B = 20,480（覆盖） |
|---|---:|---:|
| wall 中位 (s) | 55.875 | 55.888 |
| TTFT p95 中位 (s) | 0.39 | 0.39 |
| E2E p95 中位 (s) | 6.24 | 6.25 |
| 聚合 decode 中位 (tok/s) | 567.74（均值 567.90） | 567.58（均值 568.32） |
| 服务端 decode 中位 (tok/s) | 779.00（均值 778.48） | 779.17（均值 779.21） |
| prefill 中位 (s) | 15.219 | 15.240 |
| decode 中位 (s) | 40.573 | 40.583 |
| completion 总量（5 次） | 158,590 | 158,610 |
| prompt 总量（5 次） | 497,785 | 497,785 |
| 峰值占用 KV 页 | 280 | 280 |
| 峰值活动请求 | 8 | 8 |
| 加载后 free (MiB) | 161.0 | 259.0 |
| KV payload / 页数 | 1089.0 MiB / 352 | 990.0 MiB / 320 |
| CUDA Graphs | 5/5 开 | 5/5 开 |
| 结束后 active_kv_tokens | 0（5/5） | 0（5/5） |

### 4.2 逐对结果（Δ 为 B 相对 A，即 20,480 相对 22,528）

| 对 | 顺序 | A wall (s) | B wall (s) | Δwall % | Δdecode % | TTFT p95 A→B (s) | E2E p95 A→B (s) | completion A/B |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | A→B | 55.823 | 55.816 | -0.013 | -0.065 | 0.39→0.39 | 6.24→6.23 | 31,712 / 31,722 |
| 2 | B→A | 55.985 | 55.484 | -0.895 | -0.653 | 0.39→0.40 | 6.28→6.22 | 31,723 / 31,715 |
| 3 | A→B | 55.678 | 55.940 | +0.471 | +0.369 | 0.40→0.39 | 6.23→6.25 | 31,703 / 31,724 |
| 4 | B→A | 55.899 | 55.888 | -0.020 | -0.244 | 0.39→0.39 | 6.23→6.25 | 31,730 / 31,721 |
| 5 | A→B | 55.875 | 55.961 | +0.154 | +0.190 | 0.48→0.39 | 6.25→6.25 | 31,722 / 31,728 |

配对统计（`summary.json`，B 相对 A）：

- Δwall：中位 **-0.013%**，均值 -0.060%，σ **0.507%**，范围 -0.895%…+0.471%，约 2σ = 1.014%。
- Δdecode：中位 **-0.065%**，σ **0.397%**，范围 -0.653%…+0.369%，约 2σ = 0.794%。
- 换算为 `22,528 相对 20,480`：wall 中位 **+0.013%**（σ 0.510%），decode 中位 **+0.065%**（σ 0.398%）；逐对 wall 为 +0.013%、+0.903%、-0.468%、+0.020%、-0.154%。
- TTFT p95 差值（22,528 − 20,480）：中位 **0.000 s**，σ 0.041 s，范围 -0.01…+0.09 s；E2E p95 差值中位 0.00 s（σ 0.033 s）。

### 4.3 逐次运行明细（中位/范围）

| 运行 | wall (s) | TTFT p95 (s) | E2E p95 (s) | 聚合 tok/s | 服务端 tok/s | completion | 峰值页 | 峰值请求 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| a1 (22,528) | 55.823 | 0.39 | 6.24 | 568.09 | 779.13 | 31,712 | 280 | 8 |
| b1 (20,480) | 55.816 | 0.39 | 6.23 | 568.34 | 779.88 | 31,722 | 280 | 8 |
| a2 (22,528) | 55.985 | 0.39 | 6.28 | 566.64 | 777.39 | 31,723 | 280 | 8 |
| b2 (20,480) | 55.484 | 0.40 | 6.22 | 571.61 | 782.30 | 31,715 | 280 | 8 |
| a3 (22,528) | 55.678 | 0.40 | 6.23 | 569.40 | 779.00 | 31,703 | 280 | 8 |
| b3 (20,480) | 55.940 | 0.39 | 6.25 | 567.11 | 776.65 | 31,724 | 280 | 8 |
| a4 (22,528) | 55.899 | 0.39 | 6.23 | 567.63 | 777.49 | 31,730 | 280 | 8 |
| b4 (20,480) | 55.888 | 0.39 | 6.25 | 567.58 | 779.17 | 31,721 | 280 | 8 |
| a5 (22,528) | 55.875 | 0.48 | 6.25 | 567.74 | 779.38 | 31,722 | 280 | 8 |
| b5 (20,480) | 55.961 | 0.39 | 6.25 | 566.97 | 778.05 | 31,728 | 280 | 8 |

## 5. Go 条件逐项核对

1. **运行态与显存**：**通过**。10/10 次 `service.err` 同时出现 `CUDA graphs ready` 与 `HYV3: 8 lanes, context 20480, prefill 2048, device experts, CUDA Graphs, ...`，0 次 `eager decode`；加载后 free 分别为 22,528 臂 161.0 MiB、20,480 臂 259.0 MiB（均 ≥100 MiB）；全部 `service.err` 中 OOM/ERROR/FATAL/panic 计数为 0；每次 `after.metrics` 的 `llamacpp:requests_deferred=0`、`ninfer:requests_failed_total=0`、`ninfer:requests_rejected_total=0`、`ninfer:kv_lease_cut_requests_total=0`、`ninfer:kv_lease_parked_requests_total=0`。仅 b3 有一条 5 s `throughput` 行出现瞬时 `waiting 1`，其余运行/时段为 0，无持续增长。
2. **完成性与 completion 一致性**：**通过**。A 臂 500/500 `stop`、`failed=0`；B 臂 500/500 `stop`、`failed=0`；completion 总量 A=158,590、B=158,610，差 +20（**+0.013%**，阈值 ≤1%）；两臂 prompt 总量均为 497,785（逐对完全一致）。
3. **性能 Go 条件**：**未通过**。
   - “配对 wall 中位 <0 且 |Δ| ≥2σ”（按 22,528 相对 20,480）：wall 中位 **+0.013%**，σ 0.510%，约 2σ ≈ 1.02%，中位不为负且远小于 2σ → 不满足。
   - “wall 不劣于 +0.5% 且 TTFT p95 中位改善 ≥1.0 s”：wall 满足（+0.013% ≤ +0.5%），但 TTFT p95 中位为 0.39 s 对 0.39 s，**改善 0.0 s < 1.0 s** → 不满足。
   - 结论：差异在噪声内，写“未证实”；不能作为 22,528 的收益证据。
4. **KV 页与收尾状态**：**通过**。全部 10 次峰值占用 KV 页均为 **280 ≤ 352**（也低于 20,480 池的 320 页），峰值活动请求 8；每次运行结束后 `ninfer:active_kv_tokens=0`，峰值 `peak_active_kv_tokens` 为 10,956–11,031。

## 6. 证据目录

以下均在 gitignored 的 `docs/hy-mt3/data/` 下：

- `docs/hy-mt3/data/verify-20261228-p1/`：`summary.json`、`summary.md`、`a1..a5/`、`b1..b5/`（每次含 `bench.json`、`per_request.json`、`service.err`、`service.log`、`before.metrics`、`after.metrics`、`server_info.json`、`run.json`）。
- `docs/hy-mt3/data/verify-20261228-p1-dryrun.txt`：dry-run 完整命令序列。
- `docs/hy-mt3/data/verify-20261228-p1-run.log`：正式运行日志。

## 7. 处置

- 本次未改动源码、配置、计划或 `handoff.md`；仅新增本报告。
- 按计划 §2.2/§3.6，Go 条件 3 未满足，判 **No-Go**；由于 wall 仅 +0.013%（未超过 1% 退化线）、free 161 MiB 满足 ≥100 MiB，本次结果实质是“22,528 在本 100 请求负载上相对 20,480 性能等价、未证实收益”，而非安全或性能回归。若主 agent 选择保留 22,528 为默认，应视为产品决策而非 P1 Go 结论；若严格按 §2.2 No-Go 措辞，则回退到 20,480，并把 22,528 仅作为手工备选记录（24 请求负载下的 TTFT 改善仍为 2026-12-27 的证据）。
