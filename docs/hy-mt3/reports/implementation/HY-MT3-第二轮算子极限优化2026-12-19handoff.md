# HY-MT3 第二轮算子极限优化工作交接文档（已归档快照）

> 归档时间：2026-12-19 14:21 +08:00（原第二轮 `handoff.md`，由 [第三轮实测版交接](HY-MT3-第三轮算子探针与门控优化2026-12-19handoff.md) 接替）
> 用途：归档第二轮（`39fe0d388` → `538cdf2b7` + `verify-20261219`）阶段记录与口径核正快照。
> 上一轮归档：[HY-MT3-HEAD基线-Roofline账本2026-12-19handoff.md](../measurement/HY-MT3-HEAD基线-Roofline账本2026-12-19handoff.md)
> 上一轮闭环报告：[HY-MT3-HEAD基线-Roofline账本与P1P2闭环报告-2026-12-19.md](../measurement/HY-MT3-HEAD基线-Roofline账本与P1P2闭环报告-2026-12-19.md)
> 第二轮报告：[HY-MT3-第二轮算子极限优化与审阅闭环报告-2026-12-19.md](HY-MT3-第二轮算子极限优化与审阅闭环报告-2026-12-19.md)

## 0. 外部只读审阅结论（阶段一 + 阶段二，2026-12-19 11:12）

> 全程只读、未触碰 GPU；核心事实已在本地复核属实。

- **P0-1（重大定性纠正：§4.2「12 路 decode `ncu`」实为 `prepare_graphs` warmup 误采）**：
  - `src/models/hyv3/program.cpp:470-497` 的 `prepare_graphs()` 对 `n=1..12` 全填 `token 0 / pos 0`（每宽度发射 `282` 次 `compact_expert`、`144` 次 `d128_attention`、`141` 次 `logits_kernel`）。
  - `ncu_followup.py` `--launch-skip 2300` 落在 `n=9` warmup（`active_count=8`，所以 `dram__bytes_read.sum=8.12 MB` 正好 8 个 `IQ2_S` 专家 + 激活，不是 replay 假象！）；`d128_attention` skip 1250 也是 `n=9` warmup（`visible=1`，`19.8 µs` vs 真实 9 路 `38.01 µs`）；`logits_kernel` skip 1000 是 `n=8` warmup。
  - **废弃基线报告 §4.2 中基于 warmup 的「SM/L1 受限」和「d128 SM=2.8%/DRAM=0.64%」判断**；后续 12 路 `ncu` 必须跳过 warmup（`compact_expert` `--launch-skip > 3384`，校验 `gridY=96`、`dram` `55–70 MB`）。
  - 本地复核 `nsys-head-12lane/nsys.sqlite`（`141,980` 次调用，均匀去重估算）：`IQ2_S` **`914–959 GB/s`**、`Q4_K` **`1,003–1,024 GB/s`**、`IQ3_S` **`676–699 GB/s`**（唯一显著低于峰值）。
- **P0-2（负载与遥测可比性漏洞）**：
  - 严格同负载 **`comp=1572, avg_busy=11.471`**：`step-p2`（无 clk）、`exp2`（有 clk）、`exp4a`（有 clk）、`exp2a`（无 clk）、`exp2b`（有 clk）→ **`3309ba468`、`7e9af3596`、`#2b` 结论稳固**。
  - 负载漂移：`exp4b`（`1583/11.637`，实际范围 `13.5121–13.5548`）、`exp4c`（`1565–1567/11.504–11.604`，实际范围 `12.5127–12.5718`）、`exp1` r1/r2（`1567/11.519`）；replay `telemetry.json` 缺 `pynvml`。后续 A/B 一律带 `gpu_clocks.csv` 并核对 `comp/avg_busy/n_decode`。
- **P1-1（已修复并提交 `a15e75040`）**：`d128_attention.cu` L113/L128/L173/L190/L280/L348/L373 在 `Warps==1` 下已补齐 `__syncwarp()`，`ninfer_softmax_attention_test --d128-only` + `compute-sanitizer --tool racecheck` **0 hazards**；同负载 `exp4-p11-syncwarp-r10-3r`（`1572/11.471/136`, `SM=2790/3007/3075 MHz`, `MEM=14301`, `PWR=234.1/281.4 W`, `TEMP_MAX=64.6°C`）：`ms/round=12.0991 / 12.0936 / 12.0979 ms`（中位 `12.0979 ms`，`engine_decode=948.1–948.5 tok/s`），无回退。
- **P1-2（`#2b` 低 `active` occupancy/wave 风险，待测）**：`3w G=8` 在 1 路（`active=8`）仅 `512 CTA × 3w = 1,536 warps`（~0.61 波）；**必须补测 1 / 4 / 8 路低并发**，必要时按 `active` 门控。
- **P1-3（`#2b` `s_red` 读阶段 8-way SMEM bank conflict，可优化）**：`s_red[2][32][24]`（`6,144 B`）读 `r*24 mod 32 ∈ {0,24,16,8}` 形成 8-way 冲突；可试改为 `s_red[T][S][Rows+1]`（`6,336 B`，读写双向无冲突）。
- **P1-4 / P1-5 / P1-6 / P1-7 / P2**：
  - `#2b` 归约树与 `fixed_product` 已核实 bit-exact（`gguf_moe_compact: OK` 已通过）；建议内层补 `p.rows % 32` 断言。
  - 独立探针无 L2 flush、无归档 stdout，`sched` 探针内核与提交版不同；后续探针加 256 MB L2 flush 并存档 stdout。
  - `test_gguf_mmq_store.cu` `kAsyncCases` 缺 `IQ2_S` `k=2048` 异步 vs 编译逐字节单测（待补）。
  - WDDM 气泡旧 `nsys` 口径区分：`nsys-head-12lane` 为 `591.2 µs`（简写 `609 µs`；1 路 `282.9 µs`），`nsys-exp2b-12lane` 为 `654.5 µs`；最终 `verify-20261219/e1-stepgap` CUDA Event 实测 `12.012 − 11.814 ≈ 0.198 ms/step`（~1.7%），低于 `0.3 ms` 门槛 → **`#3` 已关闭**。
  - **P2-1**：`ggml_bridge_compact.cuh` 为 `CRLF 195/195`，提交 `#2b` 前必须转回 **LF**。
  - **P2-3**：`ncu-iq2s-*` 抓的是 `772-token` `J=64`（`grid=(12,225)`），而 12 路 replay prefill 是 `2048-token` `J=128`（`1,980 µs`）；待补 `J=128` 实测确认加速比。
  - **P2-5 / P2-6**：`39fe0d388` `rope.cuh` 对 `axes==0` 行为变化（合法 1/2/3 不变）；`3309ba468` `exp2` R10 decode 较 `step-p2` 三轮同向 `+0.017~+0.025 ms`（待备注/排查）。

## 1. 当前环境与基线身份

- **分支 / 提交**：`hymt3` @ **`538cdf2b7`**（第二轮收口提交；第三轮工作区未提交改动与验证进度已移交 [第三轮交接归档](HY-MT3-第三轮算子探针与门控优化2026-12-19handoff.md)；此前提交依次为 `d10ef269e` P1-6、`d2ed9738e` `#4d-pad`、`054fa97d9` `#4d`、`a15e75040` P1-1、`e4bce4044` `#2b`、`7e9af3596` `#4a`、`3309ba468` `EXP1+EXP2`、`39fe0d388` P2）。
- 硬件 / 驱动：`NVIDIA GeForce RTX 5070 Ti`（70 SM，`sm_120a`，16,303 MiB，驱动 `621.47`，功耗墙 `279.00 W`，WDDM，HAGS unset）。
- **GPU 时钟状态**：**已于重启后恢复正常**（空载 P8 `195 / 405 MHz`，上限 `3090 MHz`；`R10` 12 路满载 `SM med=3022 / max=3097 MHz`，`MEM=14301 MHz`，均功 `198.5 W` / 峰 `269.7 W`，最高温 `62.3°C`）。
- 工具链：CUDA `v13.3`（`nvcc 13.3.33`），`nsys 2026.1.3`，`ncu.exe 2025.1.1`。
- 模型：`models/hyv3/validated/Hy-MT3-30B-A3B-IQ2.ninfer`（`13,088,435,200 B`，SHA-256 `9A01A0A6...2CD1546423`）。
- 当前可执行文件：`build-hyv3-ab\apps\Release\ninfer-serve.exe`（build id `2026-12-14.1-22-g7acdf7c1a-dirty`，编译脚本 `.build-hyv3-ab.bat`）。
- **最新 boost 时钟基线锚点**（`step-p2-r10-boost-verified-3r`，`R10`，12 路，`limit=400`，`pool=31232`，INT8 KV，3 轮）：
  - `prefill_s`: `1.1521–1.1542 s`（`8,026–8,041 tok/s`）
  - `ms/round`: **`12.8139–12.8201 ms`**（中位 `12.8197 ms`）
  - `engine_decode_tok_s`: **`894.7–895.2 tok/s`**
  - 对比 pre-P2 `step-aa-12lane`（5 轮）：`1.1535–1.1563 s` / `12.8695–12.9162 ms`（中位 `12.8865 ms`），无回退。
  - 备注：首轮 2-round 预检 `step-p2-r10-boost-verified` 为 `12.8133 / 13.0043 ms`、`prefill=1.1654 / 1.1099 s`（round 1 `completion_tokens=1567` vs `1572`）。

## 2. 工作区状态

- **EXP1/EXP2/EXP3（历史记录，已完成）**：`EXP1+EXP2` 已提交为 `3309ba468`（3 文件 `+88/-25`，详细数据见 §3）；`EXP3` 已判平回退；`task-696` 已结束。
- **#2 独立探针突破（`task-1154` + `task-1169`，均为 100% bit-exact 校验）**：
  - `probe_compact_exp2b.cu`（`task-1154`, 21s）：证伪 `#2a`（`l1_T4` `IQ2_S` 慢 `+4.8%~+9.8%`）、`coop`（`IQ2_S` `+15.8%`, `64→80 regs`）、`sel4k_g/smem`（`+4%~+10%`）、`2b_g/smem`（`+10%~+14%`）、`IQ3_S 12b_g/smem`（平或慢）；`IQ2_S base (W=4,R=2,T=2)` 已达 **`762 GB/s`（85% 峰值）**。
  - `probe_compact_sched.cu`（`task-1169`, 37s）：
    - **`IQ3_S` `3w`（96 线程 = 4 行 × 24 slice，0% 死 lane，精确 `16→8→4→2→1` 蝶形树，0/196,608 bytes differ）**：
      - `active=64`（`43.3 MB`）：`68.22 µs`（`635 GB/s`）→ **`53.92 µs`（`803 GB/s`, `-21.0%`!!）**；`56 regs, 4096 B SMEM`（`8 B` stack 待消）。
      - `active=48`（`32.4 MB`）：`62.42 µs`（`519 GB/s`）→ **`49.43 µs`（`656 GB/s`, `-20.8%`!!）**。
    - `IQ2_S` 其余 11 个调度变体（`R=1`, `b=64/256`, `T=1`, `s_a SMEM`, `__ldg`, `sel4k_g`, `grid ILP`, `n==1`, `trans grid`, `T=4+s_a`）全部输给 `base (W=4,R=2,T=2)`（`84.69 µs`）。
  - **历史待测（已由 HEAD `538cdf2b7` 及 [第三轮优化计划](../../plans/HY-MT3-30B-A3B-第三轮优化计划-2026-12-19.md) 接管）**：下述 `#2b` 已合入 `e4bce4044`，后续计划以第三轮优化计划为准。
- **已提交 `e4bce4044`（`#2b` `compact_expert_down_3w_kernel` for `IQ3_S` & `Q4_K`, `1 file +86/-10`, LF）**：
  - `task-1214` 编译 `rc=0`（`39m43s`）；`task-1263`（`15s`）：`gguf_moe_compact: OK`（全部 `0` 差异），`ninfer_hyv3_real_artifact_test.exe` INT8-G64 & BF16 PASS。
  - **严格同负载 `R10` 12 路 3 轮**（`exp2b-compact-3w-r10-3r`, `1572/11.471/136`, `SM=2452/3007/3105, MEM=14301, pwr_max=282.6W, 63.4°C`）：
    - `ms/round`: `12.6281–12.6440` → **`12.0902 / 12.1336 / 12.2828 ms`**（中位 **`-0.504 ms`**，最佳 **`-0.548 ms`**）。
    - `engine_decode_tok_s`: `907.2–908.3` → **`933.9 / 945.4 / 948.8 tok/s`**；`wall_s`: `2.754–2.756` → **`2.682–2.708 s`**（`580.6–586.1 tok/s`，相对 `39fe0d388` `541.2–542.4` 总计 **`+7.3% ~ +8.1%`**）。
  - **`replay-24`**（`exp2b-compact-3w-replay-24`, `SM=2452/3015/3105, MEM=14301, pwr_max=283.6W, 68.3°C`）：
    - `ms/round`: `12.7122` → **`12.4520 ms`**（**`-0.260 ms`**）；`tokens_predicted_seconds`: `23.3269` → **`22.6128 s`**；`wall_s`: `27.2219` → **`26.5666 s`**（**`-0.655 s`**）；`output_tok_s`: **`621.83 tok/s`**；`e2e_p50/p95`: **`12.7144 / 15.6530 s`**。
  - **`nsys-exp2b-12lane` 按 `mod 47` 真实 12 路稳态拆解**（`gridY=96, graphId!=0`, 对照 `IQ2_S` `74.45 → 75.12 µs`）：
    - **`Q4_K`（23 层）**：`58.72 →` **`50.95 µs`**（**`-7.76 µs/层`, `-0.179 ms/step`**，推翻均匀去重“已打满 DRAM”假设，真实路由更偏斜）。
    - **`IQ3_S`（24 层）**：`67.78 →` **`55.07 µs`**（**`-12.71 µs/层`, `-0.305 ms/step`**）。
    - 合计 **`-0.484 ms/step`**（与 R10 端到端 `-0.504 ms/round` 量级接近，但注意 `-0.484` 来自 `replay-24` `nsys` 混跑 `avg_busy=9.476`，属于跨工作负载对比；1 路 `gy=8`: `11.68–11.87 → 10.02 µs` **`-15%`**）。
  - **低并发端到端无回退**（`exp2b-compact-3w-lowlanes`, `limit=256`, 2 轮）：`lanes=1` **`6.543–6.570 ms` (`152.2–152.8 tok/s`)**、`lanes=4` `8.035–8.061 ms`、`lanes=8` `10.274–10.361 ms`。
  - **1 路冷 L2 `ncu`**（`ncu-compact-3w`, `--clock-control none --cache-control all`）：`IQ3_S` `15.58 →` **`13.86 µs`**（`-11.1%`）、`Q4_K` `15.52 →` **`14.72 µs`**（`-5.2%`），同时暴露 **`LDS bank conflict = 12,288`（8-way）** 与轻微 **`local_ld=512 / local_st=3,072`**（待独立 L2-cold 探针评估是否值 40m 重编）。
  - **热点拆解（口径修正，`nsys-exp2b-12lane`）**：全步/混合并发 `replay-24`（`24 req, max-conc=12, avg_busy≈9.48, gz=1..12`, `est_steps=1746.8`）均值为 `IQ2_S up` `2.957 ms/step`（报告旧算 `2.947`）、`3w down` `2.107 ms/step`（旧算 `2.101`）、`d128_attention` `1.839 ms/step`（旧算 `1.836`），**并非 12 路稳态**；真实 12 路稳态（`graphId=71`, `gz=12`/`gy=96`, 含 1 个冷步）为 `IQ2_S up` **`3.531–3.533 ms/step`**（25.9%）、`3w down` **`2.486–2.489 ms/step`**（18.3%；`IQ3_S 1.317 + Q4_K 1.169`）、`d128_attention` **`1.952–1.956 ms/step`**（14.4%）；`graphId=71` 其余全步均值项：`mul_mat_q` `1.231`、`bf16_general_gemv` `1.126`、`bf16_general_gemv_together` `0.876`、`logits` `0.413`、`jobs` `0.381`、`rmsnorm` `0.380 ms/step`（早期 `1.049 / 0.686 / 0.596 / 0.381` 为早期混合口径，以 `plan` `graphId=71` 复算值为准）。
  - **后续执行收敛**：原计划队列中的 P1-1（`a15e75040`）、`#4d`（`054fa97d9`）、`#4d-pad`（`d2ed9738e`）、P1-6（`d10ef269e`）、`#4d-3`（`538cdf2b7`）已合入，`#3` WDDM 空泡已由 `verify-20261219/e1-stepgap` 实测关闭（`~0.198 ms/step`），现由 [第三轮优化计划](../../plans/HY-MT3-30B-A3B-第三轮优化计划-2026-12-19.md) 与第三轮工作接管。
  - 已回退 `#2a`（`IQ2_S` 维持 `W=4, R=2, T=2` 最优）。
  - 新增 `compact_expert_down_3w_kernel<type>`（96 线程 = 4 行 × 24 slice，0% 死 lane，`G=8` = 32 行/CTA，`grid=(64, active)`，`s_red[2][32][24]` = `6,144 B` SMEM，精确 `16→8→4→2→1` 蝶形规约树，与 `gguf_expert_cpu` 逐 bit 一致）。
  - **`task-1200`（`probe_compact_oldred.cu`, 16s, 0/196,608 bytes differ, `56 regs`, `0 spill`）**：
    - `IQ3_S` `active=80`（`54.1 MB`, DRAM-cold）：`80.51 →` **`58.24 µs`（`928 GB/s`, `-27.7%`!!）**；`active=64`: `69.96 →` **`44.31 µs`（`-36.7%`）**；`active=48`: `64.21 →` **`39.67 µs`（`-38.2%`）**。
    - `Q4_K` `active=80`（`70.8 MB`, DRAM-cold）：`97.47 →` **`86.88 µs`（`815 GB/s`, `-11.0%`）**；`active=64`: `75.93 →` **`53.84 µs`（`1,052 GB/s`, `-29.1%`）**；`active=48`（L2-warm 提示）: `61.86 →` **`25.26 µs`（`-59.2%`）**。
  - 注：`task-1189` 解释了为何 `old-red`（`56 regs`）大胜 `fast-red`（`72-80 regs`，跨 `g` 携带 `b0[G][T]`）：`IQ3_S` `64.36 → 50.55 µs`（`-13.8 µs`）；`IQ2_S` `R/T` 扫查无一超越 `W=4, R=2, T=2`（`82.54/62.20 µs`）。
- **#2a `compact_expert` `T=2 → T=4`（已判负并回退）**：
  - 将 `T` 从 `2` 升至 `4` 并把 `p.qs`/`p.ds` 加载移入 `for (r)` 内流式读（`d128_attention.h` 已回退为 `256`）。
  - `ninfer_linear_gguf_moe_compact_test`：**100% bit-exact**（`gguf_moe_compact: OK`）。
  - `exp2a-compact-t4-r10-3r`（3 轮均 `1572` tok，未采时钟）：`ms/round` **`12.5995 / 12.6277 / 12.6196 ms`**（较 `7e9af3596` `12.6281–12.6440` `-0.018~-0.029 ms`），`engine_decode` `908.37–910.40 tok/s`，`wall_s` `2.7418–2.7450 s`，`prompt_s` `1.0235–1.0246 s`。
  - `exp2a-compact-t4-replay-24`（未采时钟）：`ms/round` **`12.7816 ms`**（`n_decode_total=1825`，`tokens_predicted_seconds=23.3265 s`，`wall_s=27.2463 s`，`output_tok_s=606.69`），vs `exp4a-d128-replay-24`（`12.7122 ms`，`n_decode_total=1835`，`tokens_predicted_seconds=23.3269 s`，`wall_s=27.2219 s`）— `ms/round` `+0.069 ms` 但总 decode 秒数几乎相同。
  - **`ncu`（`task-1103`, `--clock-control none`, `ncu-compact-t4` vs `ncu-compact-attr`, 1-lane）揭示副作用**：
    - `IQ2_S <22>`: `18.72 → 18.34 µs`，但 **`l1tex` `140.8 → 181.1 MB` (`+28.6%`)**，`l1tex%` `38.0% → 49.3%`，`global_ld` `313K → 375K`，**`REG 64 → 70`（occupancy `8 → 7`，`active_warps 57.6% → 52.0%`）**！
    - `Q4_K <12>`: `15.68 → 15.14 µs`，但 **`l1tex` `27.0 → 47.3 MB` (`+75.2%`)**，`global_ld` `156K → 201K`。
    - `IQ3_S <21>`: `15.58 → 15.10 µs`，但 **`l1tex` `119.0 → 139.3 MB` (`+17.1%`)**，`l1tex%` `33.8% → 45.2%`，`lg_throttle 0.17 → 0.63` (`3.7×`)，`mio_throttle 0.10 → 0.45` (`4.5×`)，`REG 56 → 48`（occupancy `9 → 10`）。
    - **结论**：不应单纯把 `p.qs/p.ds` 放进 `for(r)` 内重读 `4×`；应先解决真正的根因（`#2b`：`IQ3_S` `2 KiB` / `IQ2_S` `4 KiB` SMEM 查表 + 8-lane warp 协作对齐 `LDG.32`，并评估 `T=4` 下用 SMEM 或寄存器保留 `a/ds`）。
- **已提交**：`7e9af3596`（`#4a` `d128_attention.cu`）、`3309ba468`（`EXP1+EXP2` `IQ2_S` prefill MMQ）、`39fe0d388`（4 个 P2 文件 + 闭环报告）。
- **原有未动改动**（勿擅自修改或提交）：
  - `M docs/README.md`
  - `M docs/hy-mt3/README.md`
  - `?? .codebase-memory/`
- **交接文件（均未提交）**：
  - `?? docs/hy-mt3/handoff.md`（本文件）
  - `?? docs/hy-mt3/reports/measurement/HY-MT3-HEAD基线-Roofline账本2026-12-19handoff.md`（已归档）
- **常用临时脚本**（`<user-home>\.gemini\antigravity\brain\d1c6fd43-1982-41ef-b04c-9a4b62f5f790\scratch\`）：
  - `hyv3_baseline_harness.py`、`ncu_roofline.py`、`ncu_followup.py`、`ncu_iq2s_attr.py`、`parse_iq2s_attr.py`、`parse_iq2s_sass.py`、`dump_iq2s_sass_hot.py`、`dump_iq2s_sass_hot2.py`、`reconcile_nsys.py`、`dump_ncu.py`、`dump_baseline.py`
- **已提交 `a15e75040`（P1-1 `d128_attention.cu` `__syncwarp()`, `+9/-6`）**：`--d128-only` + `racecheck` **0 hazards**；`exp4-p11-syncwarp-r10-3r`（`1572/11.471/136`）：`12.0936–12.0991 ms`（中位 `12.0979 ms`），无回退。
- **真实 12 路稳态 `d128_attention` 冷 L2 `ncu`**（`ncu-d128-steady/d128_r10_gz12.stdout.txt`, 跳过 warmup `--launch-skip 3000`, 真实 R10 提示词, `--clock-control none --cache-control all`）：
  - `grid=(1,320,12)`: `dram=10.18 MB` (`32.5%` 峰，有效 `~297 GB/s`), 3 样本 `34.27 / 34.40 / 35.78 µs`（ID=2 受扰），`l2_hit=5.9–6.2%`, `warps_active=5.5–5.6%`, `sm=8.3–8.7%`, `wait=1.85`, `long_sb=1.45`, `short_sb=0.96`, `bank_ld=486/452/400`, `bank_st=6,742/6,814/6,824`, `REG=148`（`occ_limit_reg=12`）, `SMEM=12,672 B`（探针/`cuobjdump`: `occ_limit_smem=7`, `local=64`）。
  - 另采集 `grid=(1,320,2)` (`d128_steady.stdout.txt`): `25.73 µs`, `dram=2.26 MB (9.6%)`, `l2_hit=10.9%`, `wait=1.81`, `long_sb=1.59–1.75`, `short_sb=1.03`。
- **冷 L2 独立探针 `probe_d128` + `probe_d128_v2`**（存档 `docs/hy-mt3/data/baseline-20261219/probe-d128/stdout*.txt`，256 MB L2 flush）：
  - 探针复现真实 `ncu`：`R10 12L v800 s80` `33.92 µs` vs `ncu` `34.27 µs`（差 `1.0%`）；另 `s80 → s4` 为 `33.92 → 28.70 µs`（空 CTA 开销 `5.22 µs/层`）。
  - **关键发现**：去 `k_buf[cur]` 运行时指针数组（消 `local=64→0`）+ 单 token 去 `v_fp16` 寄存器直算（`1w_db_regv`, **`max_abs=0, diff_bf16=0/49152` 逐位一致**, `SMEM 12,672→8,576 B`, `occ_blks 7→10`）：
    - `R10 12L v800`: `33.92 →` **`27.26 µs`（`-19.6%`）**；`REP 12L v2200`: `55.62 →` **`45.44 µs`（`-18.3%`）**；`LNG 12L v4096`: `85.15 → 81.73 µs` (`-4.0%`)；`1L v900`: `23.20 →` **`21.09 µs`（`-9.1%`）**。
    - 另测 `2w_db_regv`（`R10 25.22 µs`, `1L 15.42 µs`, 但 `REP v2200 49.82 µs`）与 `4w_db_regv`（`1L 13.02 µs -38.4%`, 但 12L 因 `regs=162 / occ_blks=2` 变慢），后续可仅在 `batch<=2` 评估多 warp。
- **已提交 `054fa97d9`（`#4d` `d128_attention.cu` reg-V `SingleToken` + 消 `local=64`, `+110/-22`）**：
  - `task-1482`（`1m39s`）：构建 `rc=0`；`ninfer_softmax_attention_test --d128-only`（含 Zero/TinyScales/ExtremeQuery）PASS；`compute-sanitizer --tool racecheck` **0 hazards**。
  - `task-1486`：`ninfer_hyv3_real_artifact_test.exe` **INT8-G64 & BF16 全过**。
  - **`exp4d-d128-regv-r10-3r`**（严格同负载 `1572/11.471/136`, `SM=2460/3007/3105 MHz, MEM=14301, PWR=234.1/280.8 W, TEMP_MAX=64.3°C`）：
    - `ms/round`: `12.0936–12.0991` → **`11.8865 / 11.9653 / 11.7058 ms`**（中位 **`-0.211 ms`**, 最佳 **`-0.392 ms`**）。
    - `engine_decode_tok_s`: `948.1–948.5` → **`965.01 / 958.66 / 979.91 tok/s`**；`wall_s`: **`2.6558 / 2.6637 / 2.6253 s`**（`591.92 / 590.16 / 598.79 tok/s`，相对 `39fe0d388` `541.2–542.4` 总计 **`+9.0% ~ +10.6%`**）。
  - **`exp4d-d128-regv-replay-24`**（`n_decode=1824, comp=16538`, `SM=2677/3015/3097 MHz, MEM=14301, PWR=249.9/283.3 W, TEMP_MAX=68.0°C`）：
    - `ms/round`: `12.4520` → **`12.0394 ms`（`-0.413 ms/round`, `-3.3%`）**；`tokens_predicted_seconds`: `22.6128` → **`21.9599 s`（`-0.653 s`）**。
    - `wall_s`: `26.5666` → **`25.9045 s`（`-0.662 s` vs `exp2b`, `-1.709 s` / `-6.2%` vs `replay-aa2` `27.6134 s`）**；`output_tok_s`: **`638.42 tok/s`**；`e2e_p50/p95`: **`12.4217 / 15.3212 s`**。
  - **`exp4d-d128-regv-lowlanes`**（`limit=256`, 2 轮, `SM=2452/3045/3105 MHz`）— 全并发正收益：
    - `lanes=1`: `6.543–6.570` → **`6.333–6.369 ms/round`（`-0.20 ms`, `157.0–157.9 tok/s`）**。
    - `lanes=4`: `8.035–8.061` → **`7.854–7.890 ms/round`（`-0.18 ms`, `496.5–498.8 tok/s`）**。
    - `lanes=8`: `10.274–10.361` → **`9.923–10.018 ms/round`（`-0.35 ms`, `777.1–784.6 tok/s`）**。
  - **冷 L2 `ncu` 复核 `054fa97d9`**（`ncu-d128-steady/d128_4d_r10_gz12.stdout.txt`, `grid=(1,320,12)`, `dram=10.17 MB`, `l2_hit=5.2%`）：
    - `34.27–35.78 µs` → **`24.77–27.26 µs`**；`DRAM%` `32.5% →` **`40.9–45.0%`**；`local_ld/st=0`；`REG 148→128`；`SMEM 12,672→8,576 B`；`occ_limit_reg=16 / smem=10`；`inst 2.366M → 2.074M`；`bank_st 6,742–6,824 → 39`。
    - **新暴露热点**：**`bank_ld` `400–486 → 461,085`**（`short_sb 0.96 → 1.43`），因 `SingleToken` `v` 未 swizzle、`D=128 B` 4-way 同 bank。
- **已否决 `#4d-swz`（动态 `offset<D>` XOR）**：`task-1516` 功能/`racecheck`（0 hazards）/实模型全过；冷 L2 `ncu`（`task-1572`）`bank_ld` 从 `461,085` 降至 `360–388`，但动态 XOR 使 `inst_executed` 暴涨 **`+18.3%`**（`2.074M → 2.454M`）、`REG 128 → 133`，耗时 `27.07–27.42 µs` 无改善，已替换为 `#4d-pad`。
- **已提交 `d2ed9738e`（`#4d-pad` `d128_attention.cu` `VRowBytes=144` 行填充, `+23/-16`）**：
  - `task-1594`（`1m37s`）：构建 `rc=0`；`--d128-only` PASS；`racecheck` **0 hazards**；`real_artifact_test` INT8-G64 & BF16 全过。
  - **冷 L2 `ncu`**（`ncu-d128-steady/d128_4dpad_r10_gz12.stdout.txt`, `grid=(1,320,12)`, `dram=10.17–10.18 MB`）：`bank_ld` `461,085 →` **`277–403`（`-99.9%`）**，`short_sb` `1.43 →` **`1.30`**，`REG=128`（`occ_reg=16`），`SMEM=9,088 B`（仍 `occ_smem=10`），`inst=2.108M`（仅 `+1.6%` vs `054fa97d9`）；注：`lts__t_sector_hit_rate` 样本 `5.2% → 21.86–21.88%`（在 `#4d-3` 同样复现 `21.82–21.85%`）属不可解释的采集状态差异，非缓存收益（单核计时受未锁频波动影响为 `27.78–30.59 µs`，以端到端为准）。
  - **`exp4dpad-d128-r10-3r`**（严格同负载 `1572/11.471/136`, `SM=2700/3007/3105 MHz, MEM=14301, PWR=237.2/277.0 W, TEMP_MAX=64.2°C`）：
    - `ms/round`: `11.8865 / 11.9653 / 11.7058` → **`11.7118 / 11.7451 / 11.7199 ms`**（中位 `11.7199 ms`, 累计 `-1.100 ms / -8.58%` vs `39fe0d388`，波动收窄至 `0.033 ms`）。**因果修正**：`verify-20261219/e2-d2ed-ab` 交错干净 A/B（每臂 `n=7` 轮，`comp=1572/nd=136`）实测均值仅 **`-0.0582 ms`**（`11.8225 → 11.7644`）、中位 **`-0.0224 ms`**（`11.7718 → 11.7494`）；旧 r2 `054fa97d9`（`11.7058 ms`）低于全部 3 轮 `d2ed9738e`。保留代码（`bank_ld 461,085→277/403`），撤回“稳定 `-0.167 ms/round` 来自消 `bank_ld`”。
    - `engine_decode_tok_s`: 中位 `965.01` → **`978.73 tok/s`**（`976.63–979.40`）；`wall_s`: **`2.6283–2.6322 s`**（`597.22–598.11 tok/s`，相对 `39fe0d388` `541.2–542.4` **`+10.3%`**）。
  - **`exp4dpad-d128-replay-24`**（`n_decode=1823, comp=16528`, `SM=2910/3007/3105 MHz, MEM=14301, PWR=252.4/283.8 W, TEMP_MAX=68.7°C`）：
    - `ms/round`: `12.0394` → **`11.9841 ms`（`-0.055 ms`）**；`tokens_predicted_seconds`: `21.9599` → **`21.8471 s`（`-0.113 s`）**。
    - `wall_s`: `25.9045` → **`25.7932 s`（`-1.820 s / -6.6%` vs `replay-aa2`）**；`output_tok_s`: **`640.79 tok/s`（`+7.1%` vs `replay-aa2`）**；`e2e_p50/p95`: **`12.3715 / 15.2633 s`**。
  - **`exp4dpad-d128-lowlanes`**（`limit=256`, 2 轮, `SM=2632/3022/3082 MHz`）：`lanes=1` **`6.3280–6.3454 ms`**（平/微降 `-0.015 ms`），`lanes=4` **`7.8086 ms`**（r0 同负载 `525/133`, `-0.046~-0.082 ms`；r1 `516/130`: `7.7950 ms`），`lanes=8` **`9.9537–9.9681 ms`**（平/更稳）。
- **已提交 `d10ef269e`（P1-6 `tests/ops/linear/test_gguf_mmq_store.cu`, `+52/-4`）**：`compare_iq2s_async()` 覆盖 `k∈{2048,4096,8192}` dense + `k=2048` MoE async-vs-compiled 逐字节对齐、`k=2560`/`base=8` 对齐拒绝、默认空 schedule 启用检验；`ninfer_linear_gguf_mmq_store_test` 全过（`task-1634`）。
- **已归档 `#2b-2` 冷 L2 探针**（`docs/hy-mt3/data/baseline-20261219/probe-compact-3w2/stdout.txt`, `256 MB` L2 flush, `task-1667`）：
  - 消除 `int pair[2]` 局部内存溢出（`local: 8 → 0 B`, 标量 `pair0`/`pair1`）在 `active >= 40` 稳定提速：`IQ3_S` `-2.1% ~ -2.6%`（`active=64: 78.43 → 76.42 µs`），`Q4_K` **`-2.2% ~ -4.7%`**（`active=64: 94.91 → 90.62 µs`, `active=80: 112.45 → 107.17 µs`），按真实 12 路稳态 `down 3w = 2.489 ms/step × 2.1%–4.7%` 估计上界 **`~0.05–0.12 ms/step`**（需与 up 改动打包 40m 重编 `ggml_bridge.cu`，暂未落地）。
  - `s_red` 转置（`[2][24][33]`）相对 `nopair` 差异 `0.0–0.2 µs`（在 DRAM 受限下 8-way LDS 冲突已被掩盖）。
- **已关闭 `#3` WDDM 步间空泡**：旧 `nsys` 口径区分：`nsys-head-12lane` `591.2 µs`（简写 `609 µs`）vs `nsys-exp2b-12lane/nsys.sqlite` `gz12->gz12` gap `P50=654.5 µs`（`p10=538.6, p90=1223.1 µs`），`cudaGraphLaunch` `med=327.2 µs / mean=431.5 µs`，图内 `intra_gap=0.228–0.249 ms`；带/不带 `nsys` 的 `replay-24`（`23.009 s / n=1741` vs `22.613 s / n=1816`）证实 `nsys` 显著放大 CPU 侧耗时。最终 **`verify-20261219/e1-stepgap`** 独立 CUDA Event 实测：单事件周期 `12.012 ms` − 双事件窗口 `11.814 ms` ≈ **`0.198 ms/step`（~1.7%）**，低于 `0.3 ms` 门槛 → **`#3` 已关闭**。
- **已提交 `538cdf2b7`（`#4d-3` `d128_attention.cu` `batch <= 2` 专用 `4w_db_regv + 144 B`, `+193/-2`）**：
  - `task-1689`（`1m49s`）：`--d128-only` PASS（`B=1 W=1 base=20479 max_abs=2.72e-5`, `B=2 W=1 base=512 max_abs=6.12e-5`）；`racecheck` **0 hazards**；`real_artifact_test` INT8-G64 & BF16 全过。
  - `cuobjdump`：`d128_attention<1,16,1,1>` 维持 `REG:128, STACK:0, SHARED:10112`；`d128_attention_decode_4w<16,4>` 为 `REG:160, STACK:0, SHARED:37376`。
  - **`exp4d3-d128-4w-lowlanes`**（`limit=256`, `SM=2677/3045/3082 MHz`, `Tmax=65.9°C`）：
    - **`lanes=1`**：`6.3280–6.3454` → **`5.8989 / 5.9125 / 5.9015 ms/round`（`-0.435 ms / -6.9%`!!）**，`engine_decode` `157.8 →` **`169.1–169.5 tok/s`（`+7.4%`）**，`wall` `0.941–0.944 → 0.8975–0.9054 s`（多出 2 个 token 仍快 43 ms！）。
    - `lanes=2`：`6.5558–6.5805 ms/round`（`301.6–302.8 tok/s`）。
    - `lanes=4`（同负载 `525/133`）：`7.7721–7.8073 ms`（vs `d2ed9738e` `7.8086 ms`，持平/微快）。
    - `lanes=8`（同负载 `1059/135`）：`9.8904–10.0247 ms`（持平）。
  - **12 路与 `batch <= 2` 保留口径**：
    - 合成同提示词 `R10` 12 路（`exp4d3-d128-4w-r10-3r` + `retest`）直接观测到 greedy 输出分叉（round 0 `comp=1573` 为 `req#2`, `batch=1`, `131→132`；round 1 与 retest round 0 `comp=1566` 涉及最早 `batch=2` 到达 `128/130`；`lanes=1` 为 `131→133`）；“1-ULP / 打破 MoE 路由共享”属未验证推测。`ms/round` 为 `11.7982–11.9720 ms`（vs `d2ed9738e` `11.7118–11.7451 ms`）。
    - `verify-20261219/e3-4w` 补齐 2 路对照后保留 `batch <= 2`：干净 `lanes=1` `6.3349 → 5.8957 ms`（`-6.93%` 为 4w 路径总收益，因 `V2 batch==1` 已达 `5.9259 ms / -6.46%`），**`batch <= 2` 相对 `batch == 1` 的干净依据为 `lanes=2`**（`6.8448 → 6.4914 ms`, `-5.16%`；`batch==1` 退回 `6.8821 ms`，V1 vs V2 `-5.68%`）。注：`e3-4w` `replay-24`（`v0` 1w: `25.75/25.91 s`, `nd=1791/1815, busy=9.25/9.10`；`v1` `batch<=2`: `25.45/25.60 s`, `nd=1732/1776, busy=9.55/9.35`；`v2` `batch==1`: `25.20 s`, `nd=1711, busy=9.66`）**受 greedy 输出长度 / 并发打包变化混杂**（`nd` 降 80–104 轮、`busy` 升 0.3–0.56），不作纯核加速依据。
    - `exp4d3-d128-4w-replay-24`（`Tmax=69.8°C, SM max=3067`）：`12.0032 ms` / `25.8663 s` / `638.67 tok/s`（vs `d2ed9738e` `11.9841 ms` / `25.7932 s` / `640.79 tok/s`, `n_decode=1826 vs 1823`, 噪声内持平）。
    - 冷 L2 `ncu`（`ncu-d128-steady/d128_4d3_r10_gz12.stdout.txt`）仅采集 10 个指标且 DRAM `+1.25%`（非同输入，仅作旁证）：`REG=128, SMEM=9,088 B, inst=2.098M, 27.62–30.88 µs` vs `d2ed9738e` `27.78–30.59 µs`。
- **原有未动改动**（勿擅自修改或提交）：

## 3. 历史阶段归档（#1 Prefill `moe_mul_mat_q<IQ2_S>` 等过程记录）

> **状态提示**：本节保留早期实验过程数值供归档查证；当前分支已推进至 HEAD **`538cdf2b7`**，最新热点口径、`e4-ncu` 结论与下一步行动以 [第三轮优化计划](../../plans/HY-MT3-30B-A3B-第三轮优化计划-2026-12-19.md) 为准。

- **已提交**：`39fe0d388`（4 个 P2 文件 + 闭环报告；跳过 `docs/README.md`、`docs/hy-mt3/README.md`、`.codebase-memory/`）。
- **已完成 `ncu.exe --clock-control none` 源码/SASS 级精确归因**（数据在 `docs/hy-mt3/data/baseline-20261219/ncu-iq2s-attr/`）：
  - boost 时钟下对比：`moe_mul_mat_q<22 (IQ2_S), 64, 0, 30>` **`1,117.3 µs`**（`17.1%` DRAM，`82.2%` L1 hit，`53.5 KiB` SMEM，`254 REG`，`0` spill） vs `Q4_K` `<12, 64, 16, 30>` **`327.0 µs`**（`52.7%` DRAM，`8.5%` L1 hit，`77.1 KiB` SMEM，`248 REG`）。
  - 归一化 FLOP：`gate+up` (`1536×2048`) 较 `down` (`2048×768`) 慢 **`1.71×`** per-FLOP（总耗时 `3.42×`）。
  - **关键数字**：
    - `LDG` 指令数：**`7.80M`** vs `115.8K`（**`67.4×`**）；L1TEX global read `2.886 GB` vs `0.412 GB`（`7.0×`）。
    - **`stall_long_sb`（50,646 样本 = 44.2% warp 周期）精确归因**：
      - **`54.6%`** (`27,675`)：`IMAD.SHL R28, R43, 0x100` 等 `bxi->qh[kqsx]` (`LD.E.U8`)
      - **`26.7%`** (`13,524`)：`LOP3.LUT ..., 0xf` 等 `bxi->scales`/`bxi->d`
      - **`5.8%`** (`2,939`)：等 `LDG.E.64.CONSTANT`（`iq2s_grid[1024]`，已融合为 64-bit 加载）
      - **`4.6%`** (`2,362`)：`STS` 等 `tile_y` 加载
    - **总计 `81.3%` 的 `long_scoreboard` 源于 `IQ2_S` 无 `cp.async`（`async=0`）导致 `bxi` 同步长延迟读取！**
    - **`L2 Theoretical Sectors Global Excessive`（59.25M = 65%）**：`72.0%`（`42.64M`）来自 16 条 `LDG.E.64.CONSTANT` 读取 8 KiB `__device__ iq2s_grid[1024]`；另 `10.95M` 来自 `bxi` 的 16-bit/8-bit 非对齐读取。
    - **`shared_st` bank conflict**：`4.98M` wavefronts（`STS.128 [R13+...]` 写 `x_qs`）。
    - **`Tensor` 指令数**：`15.93M` vs `3.98M`（`4.0×` vs `2.0×` FLOP，因 per-16 scale 走 `IMMA.16816`）；`ALU` `118.9M` vs `30.7M`（`3.87×`，`__vcmpne4` 展开约 35 条/次）；`FMA` `111.8M` vs `63.0M`。
    - **额外发现**：`iq2s_grid[1024]`（8 KiB）全部 8,192 字节**仅含 3 个值 `{8, 25, 43}`**（可无损压为 2 KiB / 2 bit 每元素）。
- **实验 1（已验证通过，未提交，3 文件 `+51/-16`）**：为 `GGML_TYPE_IQ2_S` 开启 **padded-96 `cp.async.cg.16` 异步双缓冲 staging**（`task-696` 编译 `rc=0`；`task-739` 全部正确性测试通过；`ncu-iq2s-exp1` + boost 频率 `R10` 与 `replay-24` 实测大幅收益，见下）：
  - **`ncu`（`--clock-control none`）**：`moe_mul_mat_q<22, 64, 0, 30>` → `<22, 64, 16, 30>`，单核耗时 **`1,117.3 µs → 723.1 µs`（`-35.3%`, `1.55×`）**（`Q4_K` 对照 `327.0 → 327.6 µs`）。
    - `dram__throughput`: `17.10% → 26.45%`（读流量不变 `143.35 → 143.36 MB`）。
    - `global_ld` 指令: `7.80M → 2.08M`（`-73.4%`）；`stall_long_sb`: **`50,646 → 5,396`（`-89.3%`）**；Total stall samples `114,450 → 71,328`（`-37.7%`）；Not-issued `76,153 → 30,897`（`-59.4%`）。
    - `smsp__issue_active`: `29.66% → 48.89%`；`cycles/inst`: `6.7 → 4.09`。
    - `REG`: `254 → 255`（出现轻微 `STL/LDL` 1 寄存器溢出，`15,552` 次），`SMEM`: `53,504 → 75,008 B`（仍小于 `Q4_K` 的 `77,056 B`）。
    - **残余热点**（`EXP1` `iq2s_sass.csv`）：`stall_math = 16,426`（`__vcmpne4` 展开 ~20 insts/字节，`pipe_alu = 124.7M`）、`stall_wait = 10,965`、`LDG.E.64.CONSTANT` 读 `iq2s_grid[1024]` 仍占 **`42.6M / 53.1M`（`80.3%`）** `L2 excessive sectors`、`STS.128` 仍 `4.98M` bank conflict（另 `LDGSTS.E.BYPASS.128` 因 96B 行跨步产生 `13.3M` shared excessive wavefronts，但采样仅 `30–288`）。
  - **端到端 `R10` 12 路 3 轮**（`exp1-iq2s-async-r10-3r`, `SM=2752/3007/3105 MHz`, `MEM=14301 MHz`, `pwr=221.9/281.4 W`, `temp_max=63.1°C`）：
    - `prefill_s`: `1.1521–1.1542 s` → **`1.0067–1.0350 s`**（`8,026–8,041 → 8,951–9,203 tok/s`，**`-10.3% ~ -12.8%`**）
    - `wall_s`: `2.8985–2.9048 s` → **`2.7535–2.7780 s`**（`output_tok_s`: `541.2–542.4 → 565.9–569.1 tok/s`, **`+4.6% ~ +4.9%`**）
    - 注：round 1/2 `completion_tokens=1567` vs 基线 `1572`（`avg_busy=11.519 vs 11.471`, `ms/round=12.895–12.970`；round 0 `1572` 时 `12.773 ms` vs `12.820 ms`）。
  - **端到端真实 24 请求回放**（`exp1-iq2s-async-replay-24` vs 同 `n_decode_total=1825` 的 `replay-aa2`）：
    - `prompt_seconds`: `4.3711 s →` **`3.9400 s`（`-9.9%`，`7,892 → 8,756 tok/s`）**
    - `wall_s`: `27.6134 s →` **`27.1470 s`（`-1.7%`）**；`output_tok_s`: `598.33 → 609.05`
    - `ttft_p50/p95`: `0.8716 / 2.0326 s →` **`0.8494 / 1.9088 s`**；`e2e_p50/p95`: `13.1683 / 16.2980 s →` **`12.9161 / 15.7487 s`**。
- **实验 2（已验证，未提交）**：在实验 1 基础上加入 `sign_mask4` + `iq2s_grid_smem`（4 KiB SMEM 预编码 `__byte_perm`）：
  - **`ncu`（`--clock-control none`, `ncu-iq2s-exp2`）**：单核 **`723.1 → 713.5 µs`（`-9.6 µs` / `-1.3%`）**；`global_ld` **`2.08M → 0.149M`（`-92.8%`）**；`L2 excessive` **`53.1M → 10.4M`（`-80.3%`）**；`L1 global read bytes` **`2.455 GB → 0.598 GB`（`-75.6%`）**；`SMEM` `75,008 → 79,104 B`，`REG=255`（仍 1 寄存器溢出 `15,552` 次）。
  - 抵消说明：`grid_smem` 引入 `4.78M` 随机 `LDS.32` bank conflict 与 `2× PRMT`；且 `EXP2` SASS 全部 Top 15 `stall_math` 均为 **`IMMA.16816.S8.S8`**（Tensor pipe `44.35% = 316 µs` vs `2×Q4_K` `IMMA.16832` `163 µs`），Top 15 `stall_wait` 均为 **`I2FP.F32.S32`**。
  - **端到端 `R10` 12 路 3 轮**（`exp2-iq2s-r10-3r`，3 轮均 `1572` tokens）：
    - `prefill_s`: **`1.0274–1.0293 s`**（`9,000–9,017 tok/s`，较基线 `1.152–1.154 s` **`-10.8%`**，较 `EXP1` round 0 `1.0350 s` 再降 `-6~-7 ms`）。
    - `wall_s`: **`2.7777–2.7797 s`**（`565.5–565.9 tok/s`，`+4.4%`）；`ms/round`: `12.836–12.845 ms`。
- **实验 3（已实测并回退）**：`IQ2_S` async 分支 `packed_scales`（`int32` 内核合并 `C[0]*s0 + C[1]*s1`）：
  - **`ncu`（`--clock-control none`, `ncu-iq2s-exp3`）**：单核 **`713.2 µs` vs `EXP2` `713.5 µs`（`-0.3 µs` / `0.04%`）**。
  - 虽消除 `STL/LDL` 溢出（`15,552 → 0`）、降 `pipe_alu` `-13.4%`（`124.2M → 107.5M`）、降 `L2 excessive` `10.45M → 7.46M`，但 `IMAD` 走 `FMA` pipe 令 `pipe_fma` 反升 `+26.1M`（`112.5M → 138.7M`），净收益为零。
  - **处置**：已完整回退 `mmq-vec-dot.cuh` 与 `mmq-load-tiles.cuh`/`mmq.cuh` 中 `packed_scales` 改动，保留 **`EXP1+EXP2`**（3 文件 `+88/-25`：`1,117.3 → 713.5 µs`，**`-36.1%`**；距 `2×Q4_K` `654 µs` 仅差 `9%`，主因是 `IMMA.16816` Tensor pipe `44.4%` vs `IMMA.16832`）。
- **已提交 `3309ba468`（`EXP1+EXP2`）**：`IQ2_S` prefill `moe_mul_mat_q<22, 64, 16, 30>` 全链路收口：
  - `task-924` 全 4 目标编译 `rc=0`；`task-982` 全量正确性测试通过（`ninfer_linear_gguf_test`、`mmq_store`、`mmq_limits`、`hyv3_executor`、`hyv3_real_artifact_test`）。
  - `exp2-iq2s-replay-24`（`SM=2452/3007/3105 MHz`, `MEM=14301 MHz`, `pwr=243.9/281.4 W`, `temp_max=66.0°C`）vs `replay-aa2`：
    - `prompt_seconds_total`: `4.3711 →` **`3.9220 s`（`-10.3%`, `-0.449 s`, `7,892 → 8,796 tok/s`）**
    - `ttft_p50 / p95`: `0.8716 / 2.0326 →` **`0.7798 / 1.8452 s`（`-10.5% / -9.2%`）**
    - `e2e_p50 / p95`: `13.1683 / 16.2980 →` **`12.9556 / 15.9814 s`**；`wall_s`: `27.6134 → 27.2897 s`（注：`n_decode_total=1833 vs 1825`）。
  - `EXP3` 已验证无净收益（`-0.3 µs`）并回退。
- **已提交 `7e9af3596`（`#4a` `d128_attention.cu`）**：
  - 跳过 `load_query` `token>=live` 空半块 Hadamard、跳过 `accumulate` 空 `h=1` softmax、`Warps==1` 去冗余 `BAR.SYNC`、INT8 1-warp 双缓冲 `cp.async` 流水线（`+115/-46`，编译 `1m14s`）。
  - `task-1017` 全部 `d128_int8` + `HYV3` 实模型测试通过。
  - `exp4a-d128-r10-3r`（3 轮均 `1572` tokens）：`ms/round` `12.836–12.845 →` **`12.628–12.644 ms`（`-0.200 ms/round`）**，`engine_decode` `893.5 →` **`907.7 tok/s`**，`wall_s` `2.779 →` **`2.755 s`**（较 `39fe0d388` 总计 `+5.3%`）。
  - `exp4a-d128-replay-24`：`ms/round` `12.741 →` **`12.712 ms`**（`SM=2767/3007/3090 MHz`）。
- **`#4b`/`#4c` `D128Plan::SegmentKeys` U 型曲线（已回退保持 `256`）**：
  - `512` (`#4b`): `R10` `13.537–13.555 ms`（`+0.90 ms`），`replay-24` `13.168 ms`（`+0.456 ms`）— 饿死 280 warp schedulers 且串行环翻倍。
  - `256` (`#4a`, 最优): `R10` `12.628–12.644 ms`，`replay-24` `12.712 ms`。
  - `128` (`#4c`): `R10` `12.545–12.572 ms`（`-0.08 ms`），`replay-24` `12.855 ms`（`+0.143 ms`）— `splits: 80 → 128` 放大空 CTA 与 `d128_reduce` 开销。
- **下一步：切入 `#2` `compact_expert<IQ2_S/IQ3_S/Q4_K>`（`5.762 ms/step` = 12 路 decode `44.0%`）**。
- **#2 `compact_expert` [早期历史归因 `nsys-head-12lane`，非 `graphId=71` 稳态口径]**（来源：`nsys-head-12lane/nsys.sqlite` + `ncu-12lane-steady/12lane_compact_expert.stdout.txt`）：
  - `compact_expert<Q4_K>` (`0.885 MB/expert`): `52.5 µs` (`1.208 ms/step`, **`59.3 µs/MB`**)，`reg=48`, `l1tex=47.9%`, `lg_throttle=0.03`, `mio=0.13`。
  - `compact_expert<IQ2_S>` (`1.008 MB/expert`): `66.3 µs` (`3.114 ms/step`, **`65.8 µs/MB` = `1.11×`**)，`reg=64`, `l1tex=68.5%`, `l1_hit=96.7%`, `lg_throttle=0.64`, `mio=0.71`（`11` 条碎 `LDG`/slice + 8 KiB `iq2s_grid`）。
  - **`compact_expert<IQ3_S>` (`0.676 MB/expert`)**: **`60.0 µs`** (`1.440 ms/step`, **`88.8 µs/MB` = `1.50×`!!**)，比 `Q4_K` 字节少 `24%` 却慢 `14.3%`（`17` 条碎 `LDG`/slice + 2 KiB `iq3s_grid`）。
  - 共性问题：`ggml_bridge_compact.cuh` 硬编码 `T=2`（`experts.cpp` 传 `chunk = tokens<=1?1:2`），12 路（96 pairs）热点专家 `count>=3` 时会重复读取并解码整个专家权重 `ceil(count/2)` 次；`u32_a2` 将每个 32-bit 读拆成 2× `LDG.U16`，且未用 8-lane warp 协作加载。
  - 待 `task-924` 完成后：先对 `IQ3_S`/`IQ2_S` 跑 `ncu --clock-control none` 并统计 12 路 `count` 分布，再做 warp 协作 `LDG.32` + `T=4`（从 L1 流式读 `a` 保寄存器）单变量 A/B（须保 `test_gguf_moe_compact.cu` 逐 bit 一致）。
- **#4 `d128_attention` [早期历史归因 `nsys-head-12lane`，非 `graphId=71` 稳态口径]**（旧全步 `1.907 + 0.105 = 15.4%`；最新 `graphId=71` 稳态为 `1.952–1.956 ms/step = 14.4%`）：
  - `g=(1, 4, 12)`: `11.3 µs`；`g=(1, 320, 1)`（仅 1 条 seq！）: **`29.7 µs`**；`g=(1, 320, 9)`: `38.1 µs`；`g=(1, 320, 11)`: `42.6 µs`；`g=(1, 320, 12)`: `40.9 µs`。
  - 三大问题：① `SegmentKeys = 256`（`4 * Page`）在 `max_context=20480` 下产生 `splits = 80`（`3,520–3,840` 个 1-warp CTA，约 `90%` 在第 280 行空退，但 `ncu` 仅 `4.6%` active warps、`0.64%` DRAM、`19.9 µs`）；② `d128_attention<true, 16, 1>` **单缓冲 `cp.async`** + 每 16-key 一次 `cp_wait<0>()` 与 `__syncthreads()`，无流水线，且 1-warp 下仍把 `V` 写 SMEM → 读回解量化 FP16 → 写回 SMEM → `ldmatrix`；③ `load_query` 对 `token >= live`（`i=8..15`）仍执行 8 次空 Hadamard 变换和量化。
  - 好消息：`d128_attention.cu` 是独立小文件，编译仅数秒，验证成本极低！
- **收口注记**：`ggml_bridge_mmq.cuh` 暂用硬件门控（`IQ2_S` 空 schedule 在 `sm_80+` 默认启用 async），未改 `route_catalog.cpp` 与 `device_profiles.json`（避免对未测的 39 张卡编造条目）。
- **历史候选队列（`#3` 已于 `verify-20261219/e1-stepgap` 关闭，其余以第三轮优化计划为准）**：
  - #1c：`STS.128` 写 `x_qs` `4.98M` bank conflict（+ 评估 `LDGSTS` 跨步）。
  - #2：12 路 `compact_expert<IQ2_S/IQ3_S>`（见 [第三轮优化计划](../../plans/HY-MT3-30B-A3B-第三轮优化计划-2026-12-19.md)）。
  - ~~#3：WDDM 步间 `609 µs` 气泡无 `nsys` 复核~~（**已关闭**：实测 `~0.198 ms/step`）。
  - #4：D128 Attention 分段/波次。
  - #5：Prefill `mul_mat_q<14,128>` & 12 路 `logits_kernel`。
- **止损清单（无新证据不重启）**：flight bucketing、D128 staging 复用、盲目重启旧 decode IQ3_S/IQ2_S SMEM LUT、`logits_tile_kernel<4>` prefill 调优。

## 4. 关键操作约束

- **避免再次锁频**：对 `ncu.exe` 务必传 `--clock-control none`；避免用 `taskkill /T /F` 杀死持有 CUPTI 锁频的 `ncu.exe`。
- **PowerShell 引号**：避免在 `pwsh` 下写带内联嵌套引号的 `python -c`，改写到 scratch `.py` 文件执行。
- **对比口径**：严格区分 `1-lane`（`pool=omit`）vs `12-lane`，以及 `ncu` cold-L2 base 时钟 vs boost 时钟（`--clock-control none`）。
- **当前恢复步骤（`538cdf2b7` 已提交，以 [第三轮优化计划](../../plans/HY-MT3-30B-A3B-第三轮优化计划-2026-12-19.md) 与 [第三轮交接归档](HY-MT3-第三轮算子探针与门控优化2026-12-19handoff.md) 为准）**：
  1. **打包重编候选（40m `ggml_bridge.cu`）**：`IQ2_S up`（`graphId=71` 稳态 `3.531–3.533 ms/step`, 25.9%）与 `#2b-2` 消 `pair[2]`（`down 3w` `2.486–2.489 ms × 2.1%–4.7%` ≈ `0.05–0.12 ms/step`）待探针通过后合并一次重编。
  2. **已关闭 / 可选低优先级**：`#3` WDDM 步间空泡已由 `verify-20261219/e1-stepgap` 实测关闭（`~0.198 ms/step`）；可选项为 `P2-3`（`J=128 / 2048-token` `ncu`）与 `P2-5`（`rope.cuh` `axes==0`）。
  3. **已知数据修正备忘**：`#4b` R10 `13.5121–13.5548`、`#4c` R10 `12.5127–12.5718`；`ncu-12lane-steady`/`ncu-followup` §4.2 为 `prepare_graphs` warmup（仅历史存档）；`#4d-3` `R10` greedy 输出分叉为实测（`req#2` round 0 `131→132`, round 1/retest `comp=1566` 涉 `batch=2` `128/130`, `lanes=1` `131→133`），“1-ULP / 打破 MoE 路由共享”为未验证推测；`d2ed9738e` 干净 A/B 均值仅 `-0.0582 ms` / 中位 `-0.0224 ms`。
