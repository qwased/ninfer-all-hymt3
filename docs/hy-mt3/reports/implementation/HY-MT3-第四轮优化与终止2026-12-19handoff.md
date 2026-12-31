# HY-MT3 第四轮优化交接文档（已归档）

> **状态：已归档（2026-12-19 23:31 +08:00）。第四轮计划已终止；本文件不再更新。**
> 终止与后续：[第五轮优化计划](../../plans/HY-MT3-30B-A3B-第五轮优化计划-2026-12-19.md) · [第五轮交接（已归档）](HY-MT3-第五轮优化2026-12-20handoff.md)
> 归档前更新时间：2026-12-19 22:07 +08:00（第四轮第 1 周收口：P0 Day 1、P0/P3 探针、P1-1 d128 探针与 ncu 归档全部完成并判停；产品源码 0 改动）
> 计划依据：[HY-MT3-30B-A3B 第四轮优化计划（v3 定稿，已终止）](../../plans/HY-MT3-30B-A3B-第四轮优化计划-2026-12-19.md)
> 归档历史：[第三轮归档](HY-MT3-第三轮算子探针与门控优化2026-12-19handoff.md) | [第二轮归档](HY-MT3-第二轮算子极限优化2026-12-19handoff.md) | [第一轮归档](../measurement/HY-MT3-HEAD基线-Roofline账本2026-12-19handoff.md)

## 1. 基线、环境与保留产物

- **分支 / 基线**：`hymt3` 第三轮交付态（**严禁改动** `third_party/` 与 `src/ops/linear/gguf/ggml_bridge_vec.cuh`；第 1 周禁止修改 compact 产品源码或触发 26 分钟 `ggml_bridge.cu` 重编）。
- **硬件 / 工具链**：RTX 5070 Ti（16 GB, `sm_120a`, 70 SMs, 48 MB L2）、CUDA `v13.3.33`、VS2022、`ncu 2025.1.1`、`nsys 2026.1.3`。
- **保留可执行文件（`build-hyv3-ab/apps/Release/`，严禁覆盖）**：
  - `ninfer-serve-r3.exe`（第三轮交付基线，SHA-256 `EF6407C426A93952BE876A923AC2E771127EAA844A0C5EAA0B123CAA4382FC55`）
  - `ninfer-serve.exe`（已从 `ninfer-serve-r3.exe` 恢复一致，SHA-256 `EF6407C4...`；`src/models/hyv3/experts.cpp` 与 `ninfer_model_runtime.lib` 已还原干净）
  - `ninfer-serve-4w-b2.exe`（HEAD `538cdf2b7` 干净基线）
  - `ninfer-serve-trace.exe`（Day 1 临时 trace 构建，已用毕）
- **真实负载基线（`hyv3-real-12lane.ini`，temp 0 两轮均值）**：24 条 wall `25.653 s`（`644.45 tok/s`）、100 条 wall `49.579 s`（`644.59 tok/s`）。

## 2. 第 1 周进度跟踪

- **P0 Day 1（真实 `E=128` 逐层路由采集与 Go/No-Go）**：**已完成**（`ninfer-serve-trace.exe` + `cuda-graph = false`；`trace_replay24.bin` 84,882 条、`trace_replay100.bin` 137,616 条，47 个 MoE 层 `L01..L47`）
- **P0 / P3 探针（`probe_r4_compact_e128.cu` 矩阵扫描与逐层加权评估）**：**已完成并判停**（`0 diffs`、`STACK:0`；全部候选未过 ≥5% 判停线；`ncu_p0_summary.txt` 已重采完成）
- **P1-1（1 天 d128 快速探针：1w `SegmentKeys=128/64` + 3–10 路 4w）**：**已完成并判停**（`probe_r4_d128.cu` FP64 oracle 全项 `PASS`、`STACK:0`、`ncu_p1_d128_summary.txt` 已采集；所有候选未过 ≥5% 与 8K/16K/20K ≤1% 双判停线，产品代码保持未修改）

## 3. 关键发现与门控决策记录

- **Day 1 真实 `E=128` 路由分布（Go/No-Go 警示）**：
  - `HYV3` 含 1 个 dense 首层 + 47 个 MoE 层（`L01..L47`）。
  - `replay24`（`pairs=88` 占 27.69%、`pairs=96` 占 26.69%）：`pairs=88` `active_count` p50/p90/p99 = `43/52/57`（`>=40` 占 **67.23%**）；`pairs=96` p50/p90/p99 = `44/53/59`（`>=40` 占 **74.41%**）。
  - `replay100`（`pairs=88` 占 3.59%、`pairs=96` 占 83.13%）：`pairs=88` `active_count` p50/p90/p99 = `41/49/55`（`>=40` 占 **63.10%**）；`pairs=96` p50/p90/p99 = `44/51/57`（`>=40` 占 **75.35%**，单个活跃专家含 `1/2/3/4/5+` pairs 占比 `53.1% / 20.7% / 9.9% / 5.6% / 10.7%`）。
  - **门控结论**：真实 12 路混合翻译请求下 `active` 远高于计划预设的 `16..24 (p90 <= 28)`，`active >= 40` 占 ~75%，触发 Day 1 No-Go 条件（不引入核内双路径或 conditional node 拖入第 2 周）。
- **P0 / P3 探针实测结果（`probe_r4_compact_e128.exe`, 25 轮冷 L2 交错, `0 diffs` vs CPU scalar & baseline, `cuobjdump` 全核 `STACK:0`）**：
  - **`IQ2_S up`**（基线 `up_r2_t2_base` `64r` 47 层加权 `77.56 / 78.96 µs`）：`R=2,T=4`（`96r`）加权退化 **`+10.91% (r24) / +10.74% (r100)`**（仅 `active=20..24` 胜，真实 `active=32..52` 最高退化 `+16.96%`）；`R=1,T=4` `+11.69% / +11.94%`；`R=1,T=2` `+6.81% / +7.51%`；`R=2,T=3` `+0.71% / +0.50%`；`R=1,T=3` `+2.45% / +2.82%`；`R=1,T=6` `+41.71% / +41.94%`。**判停**。（`low_p8_a8` 1 路下 `R=1,T=2` 获 `-10.54%`，留待第 2 周 P1-2 参考）。
  - **`IQ3_S down_3w`**（基线 `p96` `dn_g8_t2_smem` `55.49 µs`，`p88` `dn_g8_t2_nosmem` `56.29 µs`）：`dn_g4_t4_nosmem`（`72r`）在 47 层 `p88+p96` 加权仅 **`-5.38% (r24) / -3.29% (r100)`**（active-bin 为 `-4.19% / -1.19%`，`p96` 47 层 `-3.11%`，`p96` active-bin `-0.91%`），`r100` 主判据未过 ≥5% 判停线；`dn_g4_t4_smem` 退化 `+1.73% / +3.66%`（`active=32..52` `+10.89%`）；`dn_g8_t4_nosmem` `-3.97% / -2.24%`；`G=4/8, T=3` 均未过线。**判停**。
  - **`Q4_K down_3w`**（基线 `dn_g8_t2_nosmem` `60.32 / 60.15 µs`）：`dn_g4_t4_nosmem` 退化 `+6.14% / +6.12%`；`dn_g8_t4_nosmem` `-0.32% / -0.43%`（`active=32..52` 最高 `+20.40%`）；`G=4/8, T=3` `+1.77% ~ +5.17%`。**判停**。
  - **`P3 IQ3_S p88`（2 KB SMEM LUT vs nosmem）**：`47` 层 `p88` 加权 `-3.26%`，`active=20..52` 均有 `-0.81% ~ -8.35%`，但 `bin_p88_a56` 退化 **`+2.52% > +0.5%`**，且 `p88` 在 `r100` 仅占 3.59%，**判停**。
  - **P0 `ncu` 硬件证据（`ncu_p0_summary.txt`）**：`IQ2_S up` `bin_p96_a44` 下 `up_r2_t2_base`（`64r`）warp occupancy `62.97%`、DRAM `59.06%`、`84.70 µs`；升至 `up_r2_t4`（`96r`）后 occupancy 跌至 `39.47%`、DRAM `51.59%`、`96.26 µs`（仅 `a20` 小批次 `72.74` 胜 `81.31 µs`）。`IQ3_S down` `bin_p96_a44` 下 `dn_g8_t2_smem`（`56r`）occupancy `64.91%`、`52.54 µs` vs `dn_g4_t4_nosmem`（`72r`）`52.56%`、`53.54 µs`。`Q4_K down` `bin_p96_a44` 基线已达 DRAM `75.29%`、occupancy `69.45%`（`57.70 µs`），`dn_g4_t4/dn_g8_t4` 均降速。
- **P1-1 d128 探针实测结果（`probe_r4_d128.exe`, 25 轮冷 L2 交错, `d128_attention + d128_reduce` 联合耗时, `cuobjdump` `STACK:0`, FP64 oracle 全部 `PASS`）**：
  - **Oracle 验证**：`(B=6, vis=1450)`、`(B=10, vis=1450)`、`(B=1, vis=20480)` 下 `1w_s256/128/64` 与 `4w_s256` 全部 `PASS`（`rms_abs=0.00002..0.00009`, `rms_rel=0.0067..0.0071`, `max_abs=0.0001..0.0004`）。
  - **1w `SegmentKeys=128 / 64` vs `256`**：`B=11..12, vis=1450` 下 `1w_s128` 仅 `+0.09% / -0.17%`（`env=20480`: `0.00%`），`1w_s64` 退化 **`+23.19% / +21.79%`**；`vis=2200` 下 `1w_s128` 退化 `+10.08% / +12.32%`，`1w_s64` `+19.03% / +21.43%`。长上下文 `8K / 16K / 20K` 下 `1w_s128` 退化 **`+0.66% ~ +14.77%`**、`1w_s64` 退化 **`+3.39% ~ +24.71%`**（均超 `≤1%` 判停线）。`ncu`（`B=12, vis=1450`）：`1w_s256 -> s128 -> s64` 时 `d128_reduce` 从 `4.83 -> 6.85 -> 10.14 µs`，`vis=20480` 时 `d128_reduce` 从 `25.86 -> 39.55 µs`，加之 `splits` 倍增的冗余 `load_query_int8`，完全吞噬分段收益。**判停**。
  - **3–10 路 `4w_s256` vs `1w_s256`**：仅 `B <= 4` 且 `vis <= 1450`（或 `B=6..8, vis=800`）因总 CTA < 70 SM 有 `-9.94% ~ -17.89%` 收益；进入真实 `vis=1450`（`B=6/8/10` tight 为 **`+13.02% / +20.36% / +18.37%`**；`env=20480` 下 `B=6` `-11.12%`，但 `B=8/10` 仍退化 **`+4.92% / +5.77%`**）、`vis=2200`（`B=4/6/8/10` 全线退化 **`+12.36% ~ +23.95%`**）及 `8K/16K/20K`（`B=4` 退化 **`+8.95% ~ +14.12%`**）。`ncu`：`4w` 达 `161 regs` + `36,352 B` smem（每 SM 上限 2 CTA），`B=6, vis=1450` 时 `31.71 µs`（DRAM `32.04%`）慢于 `1w` 的 `26.30 µs`（DRAM `38.61%`）。**判停**（未修改 `d128_attention.h/.cu` 与 `causal_softmax_attention.cpp`）。

## 4. 归档产物与续接动作

- **第 1 周已归档产物（`docs/hy-mt3/data/probe-20261219-r4/`）**：
  - 路由采样：`hyv3-real-12lane-nograph.ini`、`trace_replay24.bin`、`trace_replay100.bin`、`trace-replay24/`、`trace-replay100/`、`analyze_route_trace.py`、`route_stats_stdout.txt`、`route_stats_summary.json`、`export_real_routing.py`、`probe_scenarios.bin`、`probe_scenarios_meta.json`
  - P0/P3 探针：`probe_r4_compact_e128.cu`、`probe_r4_compact_e128.exe`、`cuobjdump_probe_r4.txt`、`probe_r4_stdout.txt`、`probe_r4_results.csv`、`analyze_probe_r4.py`、`weighted_eval_r4.txt`、`ncu_p0_summary.txt`
  - P1-1 d128 探针：`probe_r4_d128.cu`、`probe_r4_d128.exe`、`cuobjdump_d128_r4.txt`、`probe_r4_d128_stdout.txt`、`probe_r4_d128.csv`、`ncu_p1_d128_summary.txt`

## 5. 终止记录（2026-12-19 23:31 +08:00）

**第四轮计划正式终止。** 终止依据：

1. **P0 / P3 / P1-1 全部判停**：真实 `E=128` 路由下 `active p50=43–44`，`T=4` 高寄存器配置 occupancy 坍塌；`IQ3_S down` 的 `-3.29% (r100)`、`Q4_K` 的 `+6.12%` 均未过 ≥5% 门；P3 `p88` 在 `a56` 退化 `+2.52%`；P1-1 长上下文与 6–10 路 4w 全线退化。
2. **P1-2 上限约 0.1% wall**：按 Day 1 trace 的真实时间权重，低并发段仅占 up 核 `6.4% / 3.9%`、down 核 `17.9% / 4.7%`；即使按分箱挑最优变体（oracle），全核上限也只有 up `-0.31% / -0.15%`、down `-0.31% / -0.13%`，折 wall 约 `0.1%`。
3. **P1-3 的 ROI 基于过期画像**：
   - `53.8%` 是 **pre-async**（`nsys-head-12lane`，`4,648 ms`）下**全部 `moe_mul_mat_q`**（`IQ2_S 987 + IQ3_S 504 + Q4_K 483`）的占比，不是 `IQ2_S`；
   - post-async（`nsys-exp2b-12lane`，`4,202.6 ms`）下 `IQ2_S J=128` 为 `1,271.5 ms`（**30.3%** prefill），`IQ2_S` 合计 `1,345.8 ms`（**32.0%**）；
   - `IQ2_S` 单次 `1,352.7 µs` vs `2 × Q4_K` `1,338 µs`，只差 **1.1%**；
   - `J=64` 在 `tok=2048` 实测 `1,954.86 µs` vs J=128 `1,866.03 µs`（**+4.76% 慢**），`ptxas` J=64 仍为 `254 regs / 1 CTA/SM`；全轮约 **0.06% wall**；
   - P1-3 物理上限约 **0.6% wall**，不是 `1.4–2.1%`。
4. **第四轮现实上限约 0.2–1.0% wall**，低于 `100 条 ≥1.0%` 总验收；继续施工只会消耗验证窗口。**正式终止，产品源码保持 0 改动，`ninfer-serve-r3.exe` 仍为唯一基线。**
5. **后续**：见 [第五轮优化计划](../../plans/HY-MT3-30B-A3B-第五轮优化计划-2026-12-19.md) 与 [第五轮交接（已归档）](HY-MT3-第五轮优化2026-12-20handoff.md)。
