# HY‑MT3‑30B‑A3B 在 RTX 5070 Ti 16 GB / Windows 11 上的 NInfer 运行方案

> 来源：子代理 `01a25176-5fec-752d-8c5e-afcf8ce75247`（会话 `<user-home>\.pi\agent\sessions\--D--ninfer--\2026-12-07T17-04-02-028Z_01a25176-5fec-752d-8c5e-afcf8ce75247.jsonl`），2026-12-07T17:31:32Z 完成；主会话 v0.2 收口时并入 `HY-MT3-30B-A3B-ninfer-Windows-兼容适配计划.md` §10。
> 证据等级：**B/C** —— 源码 file:line 为只读分析；显存/带宽/非专家权重为估算，必须用 `server_start` 实测替换。
> 阅读注意：本报告早于数值语义报告，正文中“HY-MT3 若是 softmax router”的条件句已被 `HY-MT3-30B-A3B-llama.cpp数值语义对照.md` 否定——HYV3 实际是 **sigmoid + exp_probs_b + route_norm + ×2.826**。显存/瓶颈/启动命令仍有效；sink 的“存 -inf 哨兵”只是备选，主计划 §9.2 优先让 kernel 接受 `sinks == nullptr`。
> 上下文注意：本报告的 1536 上下文 / 735 MiB KV 对应 synthetic 1100 prompt + 400 output；真实 96 条 replay（prompt 最大 1448、completion 最大 496）在主计划 §10.1 改用 **2048 / `max_tokens=512`**，KV 945 MiB。
> 主计划 v0.2 的差异：D 建议 IQ2 device 先试；按 200 MiB 推荐线，§10.1 的保守估算只剩 187 MiB（1536）/ −23 MiB（2048），所以主计划把 **IQ2 默认改为 host**；S0 ≥128 MiB 可试 device（≥200 MiB 才推荐）。
> v0.3 目标变更：主计划已改为 **C8 / 20K / INT8 KV**；APEX 在该目标下**不能全上卡**，host cache 仅约 4.0 GiB/33.6%。本报告的 C16/1536 分析保留为历史对照；新的预算见主计划 §0.2。

> 只读分析。`list_projects` 已确认 `ninfer-all`（<repo>）可查询；本次未改文件、未重建索引。  
> 结论均给 `file:line`。数值预算按“48 层全 full‑attention、4 个 KV head、head_dim 128、128 experts top‑8、dense layer0”推导；凡依赖尚未落地的适配，均标注为**前置条件**。

---

## 0. 结论摘要

1. **当前代码树没有 HY‑MT3 家族**：注册表只有 Qwen3.5/Qwen4/Gemma4/Flint/DeepSeek‑V4.1/Inkling2/Hy4‑Flash（`src/models/registry.cpp:8-43`），文档与 `configs/` 也没有 HY‑MT3/30B‑A3B（全仓 grep 无命中）。因此“直接给一条 `ninfer-serve` 就能跑”不成立，必须先做转换/家族适配。
2. **几何上最接近的载体是 Flint**：head_dim 128、`num_attention_heads == 8 × kv_heads`（32/4 正好）、hidden 2048、experts ≤256、top‑k ≤8、MoE/shared 宽度 768（%32=0）都通过 Flint 的校验（`src/models/flint/config.cpp:81-85`）；`dense_layers=1` 正好表达“第 0 层 dense、其余 MoE”（`src/models/flint/config.h:30-40`、`src/models/flint/model.cpp:176,213`）。
3. **但 Flint 不是 drop‑in**：它的 router 硬编码为 sigmoid + 重归一化（`tools/convert/flint.py:62-63`、`src/models/flint/kernels.cu:701-731`），每个 query head 必须有 sink（`src/models/flint/model.cpp:209`、`tools/convert/flint.py:272`），且 full‑attention 块默认不转 RoPE（`docs/flint.md:10-14`）。HY‑MT3 若是 softmax router、无 sink、全层 RoPE，则需改 router/sink/RoPE 三处；否则只能另立家族。
4. **16 并发下，三种量化的命运不同**：
   - **IQ2 12.18 GiB**：可在 16 GB 上做到 **device‑resident**，但只在 `rk4v4 + 1536 ctx + prefill chunk 512 + 关 CUDA graph + 桌面 ≤1.0–1.3 GB` 时成立，余量约 0.2–0.4 GiB；否则退 host experts，缓存仍可装下约全部 6,016 个专家。
   - **APEX‑I‑Compact 13.07 GiB**：C16 device‑resident 差约 0.7–0.9 GiB，**必须 host experts**；host 缓存约 10.9 GiB 可装 92% 专家，接近全命中。
   - **Q4_K_M 18.16 GiB**：永不 device‑resident；host 缓存约 10.9 GiB 只能装 64% 专家，C16 会明显受 PCIe 总线约束，建议作为质量基线/C8 配置，而非 C16 性能主力。
5. **16 并发的真实加速点不是 CUDA graph**：Flint 路径只在 `b ≤ 8` 行时按批大小回放 graph，`b=16` 直接 eager 启动内核（`src/models/flint/executor.cpp:2636-2643`、`docs/performance.md:798-800`）。同样，shared‑expert 旁路与专家 read‑ahead 只覆盖 ≤8 行/单行（`docs/flint.md:52-60`），C16 失效。C16 的胜负手是 **expert cache + CPU share + fused MoE/GGUF in‑place + 一次 16 行遍历**。
6. **目标判定**：建议按量化分档设阈值——IQ2 ≥1.15× llama.cpp 配对中位数、绝对 ≥280 tok/s；APEX/Q4 ≥1.30×、绝对 ≥150/100 tok/s，并要求配对 bootstrap 95% CI 下界 >1.0（“显著”档 >1.10）。

---

## 1. 显存预算表与启动配置

### 1.1 每 token KV 的精确字节

48 层全 full‑attention，每层 4 个 KV head × 128 维，K 与 V 各一份。Flint 的 `full_row_bytes()` 是“一个 sequence、一个 KV head、一个 position 的 K+V 字节”（`src/models/flint/executor.cpp:895-900`），行编码见 `src/ops/kv_cache/kv_row.h:51-80`：

| `--kv-dtype` | 每行 K+V 字节 | 48 层×4 head 每 token | 14 层对照（Flint） |
|---|---:|---:|---:|
| `bf16`/`fp16` | 512 | **96 KiB** | 28 KiB |
| `int8` | 264 | **49.5 KiB** | 14.4 KiB |
| `rk8v4` | 204 | **38.25 KiB** | 11.2 KiB |
| `rk4v4` | 140（Lloyd4 68 + Int4G32 72） | **26.25 KiB** | 7.7 KiB |

推导：`full_row_bytes = 2*head_dim*2 = 512`（F16）；`int8 = 128+4` 每侧；`rk8v4 = 132 + 72`；`rk4v4 = 68 + 72`。乘以 4 个 KV head、48 层。Flint 文档的 28/14.4/11.2/7.7 KiB 是 14 个 full 块的结果（`docs/flint.md:207-217`），可按比例外推验证。

**每个 sequence 的实际分配不是 1536，而是 1792 槽**：`global_slots = round_up(max_context + 1, 256)`（`src/models/flint/executor.cpp:317-320`），且 Flint 类执行器给每个 sequence 预分配整个窗口（`src/runtime/engine/session_slots.h:158-166`、`src/models/flint/executor.cpp:348-370`）。因此：

| `--max-context 1536` | 每 sequence | 8 并发 | **16 并发** | 32 并发 |
|---|---:|---:|---:|---:|
| F16 | 168.0 MiB | 1,344 MiB | **2,688 MiB** | 5,376 MiB |
| `int8` | 86.6 MiB | 693 MiB | **1,386 MiB** | 2,772 MiB |
| `rk8v4` | 66.9 MiB | 536 MiB | **1,071 MiB** | 2,142 MiB |
| `rk4v4` | 45.9 MiB | 368 MiB | **735 MiB** | 1,470 MiB |

量化 KV 另有一次性 F16 staging `1792×4×512 ≈ 3.5 MiB`（`src/models/flint/executor.cpp:548-558`），可忽略。  
**16 并发 ×（约 1100 prompt + 400 output = 1500 位置）的结论**：F16 约 2.63 GiB，`rk4v4` 约 720 MiB；F16 在 16 GB 上不是“够不够”的问题，而是会挤掉约 2 GiB 专家缓存。若最终载体是 Qwen3.5 那种分页 KV（`--kv-capacity` 真正生效），物理占用约为上述值的 84%（1500/1792），预算表是保守上界。

### 1.2 三种量化的 device/host 预算（C16，`rk4v4`，MiB）

假设：可用显存 **14,200 MiB**（16,384 − 桌面约 1,300（`docs/performance/field-reports.md:31-33`）− 驱动/上下文余量）；非专家权重（attention、shared expert、router/norm、embedding/head、dense layer0）**约 1,330 MiB**（按 48 层 hidden 2048、32/4×128、shared 768、~150k vocab 估算；必须用 `server_start.engine` 实测替换）；workspace 按 `plan_workspace` 公式估算（`src/models/flint/executor.cpp:1097-1160`）：chunk 512 ≈ 350、1024 ≈ 550、2048 ≈ 900 MiB；图预留 256（关图）/320（开图）（`src/models/flint/executor.cpp:874-890`）；安全余量 200 MiB。

| 量化 | 总权重 | 其中非专家 | 其中 routed | KV | WS | 预留 | 余量 | 合计 | 判定（14.2–14.6 GiB 可用） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| IQ2 | 12,472 | ~1,330 | 11,142 | 735 | 350（chunk512） | 256 | 200 | **14,013** | **可 device‑resident**（余 0.2–0.6 GiB） |
| IQ2 | 同上 | 同上 | 同上 | 735 | 550（chunk1024） | 256 | 200 | **14,213** | 临界；桌面 ≥1.3 GB 时失败 |
| APEX‑I‑Compact | 13,384 | ~1,330 | 12,054 | 735 | 350 | 256 | 200 | **14,925** | **不可**，差 0.7–0.9 GiB |
| Q4_K_M | 18,596 | ~1,330 | 17,266 | 735 | 350 | 256 | 200 | **20,137** | **永不**（权重已超物理显存） |
| IQ2 + F16 KV | 12,472 | — | — | 2,688 | 550 | 256 | 200 | 16,166 | 不可 |
| APEX + F16 KV | 13,384 | — | — | 2,688 | 550 | 256 | 200 | 17,078 | 不可 |
| Q4 + F16 KV | 18,596 | — | — | 2,688 | 550 | 256 | 200 | 22,290 | 不可 |

**host experts 的缓存容量**（`cache = 可用 14,200 − 非专家 1,330 − KV − WS 550 − 预留 256 − 余量 200`，C16 `rk4v4`）：

| 量化 | 每专家 MiB（routed/6016） | host cache | 可装专家 | 命中上限 |
|---|---:|---:|---:|---:|
| IQ2 | 1.85 | **11,128 MiB** | 约 6,009 / 6,016 | ≈100% |
| APEX | 2.00 | **11,128 MiB** | 约 5,564 / 6,016 | ≈92% |
| Q4_K_M | 2.87 | **11,128 MiB** | 约 3,877 / 6,016 | ≈64% |

若 `--kv-dtype bf16`，C16 缓存上限统一降到 **9,175 MiB**：IQ2 约 82%、APEX 约 76%、Q4 约 53%。所以 **`rk4v4` 不是“省显存的可选项”，而是 C16 能否把缓存装到接近全命中的分水岭**；其质量代价在 Flint 上实测为 −0.20%（长文本，甚至略低于 F16 的 NLL 波动），`int8` −0.011%、`rk8v4` −0.009%（`docs/flint.md:207-217`）。

### 1.3 推荐启动组合

> 下面的 `--expert-residency host` 与 `--expert-cache-mib` 语义按 Flint 文档（`docs/flint.md:403-440`）；若最终走 Qwen3.5 分页 KV，`--kv-capacity` 才真正是池容量，`--max-context` 仍是逻辑上限，其余标志一致。

**A. IQ2 — 首选 device‑resident C16（性能上限最高）**

```powershell
.\build-ninja\apps\ninfer-serve.exe models\HY-MT3-30B-A3B-IQ2.ninfer `
  --model-id hy-mt3 --host 127.0.0.1 --port 8080 `
  --max-context 1536 --kv-capacity 24576 --kv-dtype rk4v4 `
  --max-concurrency 16 --expert-residency device `
  --no-cuda-graph --wddm-evictable-budget `
  --host-cache-mib 2048 --max-pending-requests 32 `
  --no-thinking --greedy `
  --request-log-jsonl logs\iq2-device-c16.requests.jsonl `
  --log-stats-interval-ms 1000
```

- `--prefill-chunk 512` 在 Flint 路径会被启动器的 2048→1024→512 回退逻辑覆盖（`src/runtime/engine/flint_core.cpp:246-259`）；把它写上也只在“新家族尊重该选项”时有意义。device‑resident IQ2 要成功，实际会落在 512。
- **不要开 `--cuda-graph`**：C16 的 `b=16 > 8`，graph 根本不会回放（`src/models/flint/executor.cpp:2636-2643`），却仍占 320 MiB 并增加首次捕获/挂死风险（`docs/build-windows.md:143-155`、`docs/performance/field-reports.md:510-520`）。关图后只留 256 MiB。
- `--wddm-evictable-budget` 把 KV 按“总显存 − 权重 − 512 MiB 桌面地板”记账并提交 arena（`docs/cli.md:432`）；它不能阻止别的进程抢显存，但能让预算可预测。

**B. IQ2 / APEX — C16 host experts（更稳，接近全命中）**

```powershell
.\build-ninja\apps\ninfer-serve.exe models\HY-MT3-30B-A3B-APEX.ninfer `
  --model-id hy-mt3 --max-context 1536 --kv-capacity 24576 --kv-dtype rk4v4 `
  --max-concurrency 16 --expert-residency host `
  --expert-cache-mib 10880 --expert-host-mib 12288 `
  --expert-dma-share auto --expert-cpu-threads 10 `
  --host-cache-mib 4096 --no-cuda-graph --wddm-evictable-budget `
  --decode-rounds-per-prefill 16 --prefill-stall-budget-ms round `
  --no-thinking --greedy --max-pending-requests 32 `
  --request-log-jsonl logs\apex-host-c16.requests.jsonl
```

- `--expert-host-mib`：IQ2 用 11264，APEX 用 12288；默认“能锁多少锁多少”，Windows/WSL2 是“约一半 RAM − 4 GiB”（48 GB → 约 20 GiB），Q4 的 16.9 GiB 也放得下（`docs/cli.md:371`、`docs/build-windows.md:99-107`）。
- `--expert-cpu-threads 10`：i5‑14600K 的默认是 `min(物理核, 可用 CPU/2)`，6P+8E/20 线程 → 10（`docs/cli.md:378`）。**C16 下 CPU share 可能反成瓶颈**，必须与 `--expert-dma-share 1` 对照测（见 §2）。
- `--prefill-stall-budget-ms round` 目前只对 Qwen3.5 家族默认生效（`docs/serving.md:2745-2746`）；Flint 路径要显式给数字（如 `250`）或给新家族打开该默认。

**C. Q4_K_M — 质量基线 / C8，不建议作为 C16 主力**

```powershell
... --expert-residency host --expert-cache-mib 10880 --expert-host-mib 17408 `
    --host-cache-mib 2048 --kv-dtype rk4v4 --max-context 1536 `
    --max-concurrency 8 --no-cuda-graph --expert-dma-share auto
```

Q4 的 routed 专家 16.9 GiB，host 缓存只能装 64%；C16 每步要搬约 3.8 GB（见 §2），除非 `--expert-route-bias 0.005` 把命中率抬到约 75%（Qwen3.6 实测 +13.4% 速度 / +1.27% PPL，`docs/cli.md:528-536`），否则它更适合做“同权重质量对照”。

---

## 2. 16 并发 decode 的瓶颈画像

以 C16、1500 上下文、每 token 8 experts 计：每层 16×8=128 个 pair，落在 128 个专家上的**期望不同专家数 ≈ 128×(1−e⁻¹)=81**。每步是 47 个 MoE 层（dense layer0 另算）。

| 瓶颈 | 量的估算（C16 每 decode step） | 对应代码/参数 | 缓解 |
|---|---|---|---|
| **MoE 专家权重流量（device）** | 每层 81 个专家 × 每专家 1.85/2.0/2.87 MiB × 47 = **7.0 / 7.6 / 10.9 GB**；896 GB/s 下 7.8/8.5/12.2 ms → 理论上限约 2,000/1,880/1,310 tok/s | 矩阵核按 expert 分组、每专家读一次；`docs/gguf.md:141-155` | IQ2/APEX 尽量 device；Q4 不要 C16 |
| **host 专家总线流量** | 命中 100/92/64% 时，每步 miss = **0 / 0.6 / 3.8 GB**；PCIe 5.0 x16 实际约 50 GB/s → 0/12/76 ms | `--expert-cache-mib`、`--expert-dma-share`、`--expert-route-bias`（`docs/flint.md:403-440`） | 提高缓存/命中；CPU share 只对“miss 的一部分”有效 |
| **无缓存时的地板** | miss 100%：7.0/7.6/10.9 GB/步 → 约 140/152/218 ms → **114/105/73 tok/s** | 同上 | 这是“host 缓存失败”时的最坏值 |
| **shared expert** | 只在 ≤8 行时与 router/ routed 并行；C16 串行 | `docs/flint.md:52-56` | C16 无解；C8 可回收这部分 |
| **attention KV** | F16 2.36 GB/步、`rk4v4` 0.65 GB/步；约 2.6/0.7 ms | KV 行编码 `src/ops/kv_cache/kv_row.h:51-80` | `rk4v4` 把 attention 从“次要”压到“很小” |
| **CUDA graph 批大小** | `b≤8` 才图回放；C16 的 16 行直接 eager；预热也只捕获 1..8 | `src/models/flint/executor.cpp:2588-2620,2636-2643,2740-2755`；`docs/performance.md:798-800` | C16 用 `--no-cuda-graph`；只有 C8/混合批次才考虑 `--cuda-graph` |
| **WDDM / 桌面** | 桌面约 1.3 GB；host/disk experts 在 Windows 默认关图（串行复制队列） | `docs/build-windows.md:99-155`、`src/runtime/engine/cuda_graph_mode.h:9-30` | 关图、`--wddm-evictable-budget`、降低桌面分辨率/关硬件加速 |
| **CPU share** | 16 行 × 128 pair/层 × 3 矩阵 ≈ 57 GFLOP/步；10 线程若分到 30% ≈ 17 GFLOP → 约 0.17 s，反而只有 ~90 tok/s | `--expert-dma-share`、`--expert-cpu-threads`；`src/core/expert_delivery.h:52-60` | 先测 `auto` vs `1`（无 CPU）vs `0.25`；PCIe 5.0 下少分甚至不分可能更快 |
| **投机/lookup** | `round_drafts()` 在 decoding>3 时返回 0 | `src/runtime/engine/flint_core.cpp:2377-2384` | C16 直接 `--spec none`、`--lookup-ngram 0`，不要浪费启动与验证列 |
| **前缀缓存/并发抢占** | 16 条 1100 prompt 可共享 prefill pass；host KV 默认 8 GiB，WDDM 下只 pin 剩余共享段 | `docs/flint.md:229-241`、`docs/build-windows.md:107-113`、`docs/serving.md:3435-3470` | `--host-cache-mib 4096`（Q4 2048）；开 `--decode-rounds-per-prefill 16` 与 stall budget |

**结论**：IQ2/APEX 的 C16 是“权重带宽 + host 命中率”主导；Q4 是“PCIe 总线”主导；attention KV 与 graph 都不是主瓶颈。若 IQ2 device‑resident 成功，C16 的理论上限远高于 host，但实际会被 16 行向量核的 8 列分组、shared expert 串行、桌面/WDDM 吃掉一截。

---

## 3. 与 llama.cpp 的架构差异，以及哪些在 16 GB / 16 并发真正起作用

| 差异点 | NInfer 依据 | C1 是否有效 | C16 是否有效 | 说明 |
|---|---|---|---|---|
| **GGUF 块原位相乘** | `docs/gguf.md:3-11,28-35`；Flint 转换逐块保留 | 是 | 是 | 不重新量化，混合格式逐 tensor 保留；对“同 GGUF 对比”是保真优势，不直接加速 |
| **一次 16 行遍历** | `ops::kMaximumDecodeRows=64`（`src/ops/batch_rows.h:8-16`）；Flint decode 一次多 sequence | 是 | 是 | llama.cpp continuous batching 也做多行；C16 差距缩小 |
| **fused [gate;up]+SwiGLU** | 一个 launch 写 `silu(gate)*up`（`docs/gguf.md:44-47`） | 是 | 是 | 减少 launch 与重复读；llama.cpp 也有 MoE 融合算子，需实测而非假设 |
| **专家 cache + 路由 profile** | `--expert-cache-mib`、`--expert-profile`（`docs/flint.md:403-425`） | 是 | **最大优势** | llama.cpp 的 `-ncmoe` 是静态“整层专家在 CPU”，没有动态最热专家缓存 |
| **CPU share（miss 的一部分给 CPU）** | bit‑for‑bit 复现 GPU 乘积（`docs/flint.md:426-440`、`src/core/expert_delivery.h:52-60`） | 是（9–64 列） | **是，但受 10 线程限制** | Qwen3.6 在 3090 上 64 并发从 101→206 tok/s（`docs/performance.md:1004`），但那是 12 核/多线程主机 |
| **CUDA graph** | 按 batch size 捕获/回放（`src/models/flint/executor.cpp:2588-2620`） | 是 | **否**（>8 行 eager） | 只有 C8 或混合批次有意义 |
| **shared expert 旁路 / read‑ahead / PDL** | `docs/flint.md:40-60` | 是 | **否**（≤8 行/单行） | C16 全丢 |
| **prefix cache / 共享 prefill pass** | `docs/flint.md:229-269`；`docs/serving.md:3435-3470` | 是 | 是（TTFT） | 16 条 1100 prompt 可合成约 9 个 2048 pass，降低首 token 与专家搬运 |
| **n‑gram lookup** | `docs/cli.md:411-412` | 是（C1 自动 8） | **否**（>3 请求直接 0） | C16 不要开 |

**可验证假设清单**（每条都可用日志证伪）：

- **H1**：IQ2 device‑resident C16（`rk4v4/chunk512/无图`）的 `steady_tps` 比 IQ2 host 高 ≥1.5×，且 `throughput.experts.transferred_bytes=0`。
- **H2**：IQ2/APEX host 在 C16 的 `experts.hits/routes` ≥0.92（接近缓存上限）；Q4 在 0.60–0.68。
- **H3**：C16/C8 的聚合比 >1.5；若 <1.3，说明 16 行分组（8 列一组的向量核，`docs/gguf.md:141-155`）或专家碎片化吃掉了批收益。
- **H4**：同一 1500 上下文下 `rk4v4` vs F16 的 decode 差 ≤3%；若 >5%，先查 KV 平面加载内核而非模型。
- **H5**：C16 下 `--cuda-graph` 与 `--no-cuda-graph` 的 `steady_tps` 差 ≤2%，且 `decode_batch.average_size≈16`；若图回放显著，说明实际批 <8（请求不同步）。
- **H6**：IQ2/APEX host 的 `--expert-dma-share auto` 比 `1` 快 ≥5%；若否，固定 `1`（PCIe 5.0 复制便宜、CPU 只有 10 线程）。
- **H7**：16 条 1100 prompt 冷启动 prefill 总时长 ≤2.5× 单条；若 >4×，共享 prefill 未生效。
- **H8**：NInfer/llama.cpp 的 C16 配对中位数 ≥1.15（IQ2）/≥1.30（APEX、Q4）；若 <1.10，先查缓存 profile 与 `-ncmoe` 是否公平。

---

## 4. 基准矩阵、筛选顺序与验收

### 4.1 筛选顺序（先跑什么，何时淘汰）

| 阶段 | 配置 | 运行 | 淘汰标准 |
|---|---|---|---|
| **S0 启动可行性**（不发货） | 3 量化 × {device, host}，C16，`rk4v4` | 6 次启动，只读 `server_start` | OOM / `free_after_startup < 200 MiB` / host pin 失败 |
| **S1 C16 主筛** | 存活组合，`document` profile 1100/400，16 clients，2 reps | ≤6 点 | `steady_tps` <100（host）或 <250（device）；p99 gap >1 s；`hits/routes` <0.5 |
| **S2 并发曲线** | 存活者 × C8/C16/C32，`rk4v4` | ≤3 组合 ×3 =9 点 | C32 若比 C16 <1.2× 或 OOM，淘汰 C32 |
| **S3 KV 对照** | 前二名 × {F16, `rk4v4`}，C8/C16 | ≤8 点 | F16 在 C16 若使 host cache <8 GiB 或 device 启动失败，F16 仅保留 C8 |
| **S4 llama.cpp 配对** | 前二名 × llama.cpp，同机同载荷，C16，6 对交替 | 24 次 burst | 配对中位数低于 §4.4 阈值；CI 下界 ≤1.0 |
| **S5 质量** | 3 量化 × {`bf16`,`rk4v4`}，quick + held‑out | 6 次 | PPL 超阈值（§5.2） |

**为什么先 S1 再 S2**：C16 的成败由 host 命中/总线决定；C8/C32 只是验证扩展性，先筛掉“C16 就崩”的组合，避免 36 点全跑。**为什么 F16 放 S3**：F16 在 C16 基本只影响 host 缓存大小；device IQ2 用 F16 直接不可行（§1.2）。

### 4.2 命令模板

**NInfer device（IQ2）**

```powershell
.\build-ninja\apps\ninfer-serve.exe models\HY-MT3-30B-A3B-IQ2.ninfer `
  --model-id hy-mt3 --max-context 1536 --kv-capacity 24576 --kv-dtype rk4v4 `
  --max-concurrency 16 --expert-residency device --no-cuda-graph `
  --wddm-evictable-budget --host-cache-mib 2048 `
  --no-thinking --greedy --max-pending-requests 32 `
  --request-log-jsonl logs\s1-iq2-device-c16.requests.jsonl `
  --log-stats-interval-ms 1000
```

**NInfer host（APEX/Q4）**

```powershell
.\build-ninja\apps\ninfer-serve.exe models\HY-MT3-30B-A3B-APEX.ninfer `
  --model-id hy-mt3 --max-context 1536 --kv-capacity 24576 --kv-dtype rk4v4 `
  --max-concurrency 16 --expert-residency host `
  --expert-cache-mib 10880 --expert-host-mib 12288 `
  --expert-dma-share auto --expert-cpu-threads 10 `
  --host-cache-mib 4096 --no-cuda-graph --wddm-evictable-budget `
  --decode-rounds-per-prefill 16 --prefill-stall-budget-ms round `
  --no-thinking --greedy --max-pending-requests 32 `
  --request-log-jsonl logs\s1-apex-host-c16.requests.jsonl
```

**统一载荷（16 条新文档，1100 prompt + 400 output）**

```bash
python tools/bench/serve_load.py --base-url http://127.0.0.1:8080 \
  --out results/s1-iq2-device-c16 \
  --profile document --prompt-tokens 1100 --max-tokens 400 --clients 16
# 再跑 --clients 8,32；每点 2 次，换 server 重启
```

**llama.cpp 配对（同 GGUF，C16，KV 取该引擎能启动的最接近格式）**

```bash
llama-server.exe -m models/HY-MT3-30B-A3B-IQ2.gguf \
  -c 24576 -np 16 -b 1536 -ub 512 -fa \
  -ngl 99 -ncmoe 0 -ctk q4_0 -ctv q4_0 \
  --temp 0 -n 400 --metrics --host 127.0.0.1 --port 8081
```

- `-c 24576 = 16 × 1536`：llama.cpp 的 `-c` 是总上下文，`-np 16` 会按 slot 分；`-b/-ub` 与 NInfer 的 16 行批对齐。
- 每个量化记录实际 `-ncmoe`：IQ2 0；APEX 2–4；Q4 6–10。**这是公平性的一部分**——llama.cpp 没有动态专家缓存，只能整层 offload。
- 若 llama.cpp 的 F16 KV 放不下，用 `-ctk q4_0 -ctv q4_0`，同时在 NInfer 侧用 `rk4v4` 对照；不要把 NInfer 的 `rk4v4` 对 llama.cpp 的 F16 混比。

### 4.3 必须记录的日志字段

| 来源 | 字段 | 用途 |
|---|---|---|
| `server_start` | `engine.weights/sequence/workspace/expert_cache/bank`、`available_after_weights/startup`、`kv_capacity/payload`、CUDA graph allowance/cost、driver/WDDM/HAGS | 替换本报告的 1,330/350/550/900 估算；确认 graph 是否真的关 |
| `throughput` | `decode_batch.rounds/row_rounds/average_size`、`throughput_tokens_per_second`、`experts.routes/hits/cpu_routes/admitted/transferred_bytes/slots`、`host_work`、`paced_prefill_*` | 验证 16 行批、缓存命中、总线字节、CPU share、prefill 抢占（`src/serve/request_log.cpp:1298-1311`） |
| `request_done` | `timings_seconds.ttft/prefill/decode/total`、`prompt/completion/cached tokens`、`finish_reason`、`kv_parks` | 单请求延迟与 park；`docs/serving.md:3027-3060` |
| `/metrics` | `llamacpp:predicted_tokens_seconds`、`n_busy_slots_per_decode`、`kv_cache_usage_ratio`、`ninfer:gpu_utilization/memory_utilization/power/clocks`、`context_occupancy` | 外部可比的吞吐与 GPU 饱和（`docs/serving.md:1075-1140`） |
| `serve_load.py` | `steady_tps`、`round_ms`、TTFT p50/p99、inter‑token gap p50/p99/max、device memory peak、`ninfer:` metrics | 主判定指标（`tools/bench/README.md:236-257`） |
| 外部 | `nvidia-smi --query-gpu=memory.used,power.draw,clocks.sm --format=csv -l 1` | 区分“显存紧”与“功耗/降频” |

### 4.4 验收指标与统计方法

- **主指标**：`steady_tps`（所有 16 条同时 decode 的区间），即 `serve_load.py` 的 steady 字段；同时看 `round_ms = 1000×16/steady_tps`。
- **配对方法**：同一台机器、同一 1100/400 载荷、同一 `kv` 类；A/B 两个引擎各起新进程，顺序交替（A→B→B→A…）至少 **6 对**；每对算 `ratio = steady_tps_NInfer / steady_tps_llama`；报告**配对中位数**与 bootstrap 10,000 次重采样的 95% CI（参考 `tools/bench/run_interleaved_ab.py` 的配对哲学：不做“全部 A 再全部 B”，`tools/bench/README.md:8-30`）。
- **分档阈值**：

| 量化 | 绝对下限（C16 聚合） | 相对 llama.cpp（配对中位数） | CI 下界 | 附加 |
|---|---:|---:|---:|---|
| IQ2 device | ≥280 tok/s | ≥1.15× | >1.00 | `transferred_bytes=0`；TTFT p50 ≤1.3× |
| IQ2/APEX host | ≥150 tok/s | ≥1.30× | >1.10 | `hits/routes` ≥0.90；p99 gap ≤1.5× llama |
| Q4 host | ≥100 tok/s | ≥1.30× | >1.10 | `hits/routes` ≥0.60；否则只作为 C8 质量基线 |

- **质量/稳定性否决**：任何一次 OOM、stall watch 触发（`NINFER_DEVICE_STALL_SECONDS` 默认 120 s，`docs/cli.md:689-710`）、PPL 超 §5.2、或 3 次重启中一次失败 → 不通过。
- **注意**：C16 的 `average_size` 应接近 16；若只有 8–12，说明 admission/排队把 burst 拆散，需设 `--max-pending-requests 32` 并让 16 条同批到达（`submit_group` 语义，`docs/serving.md:3406-3412`）。

---

## 5. 质量保障

### 5.1 同一 GGUF 的贪心 token 等价性（NInfer vs llama.cpp）

**目的**：区分“实现 bug”与“量化/批处理数值差”，不要一上来就要求 100% token 相等。

1. **转换保真**：用同一 GGUF 转 `.ninfer`，逐 tensor 比对块字节；NInfer 的转换契约是“block 原位、逐块保留”（`docs/gguf.md:3-11`、`docs/weight-conversion.md:470-480`）。对 HY‑MT3 新 recipe，先用 `gguf_blocks.py` dump 每个 tensor 的 type/shape/字节数，确认 routed gate/up/down 与 shared expert 未被重排。
2. **固定 token ids**：两边都先 `/tokenize`，把同一串 token ids 喂给 `/completion`（raw prompt，绕过 chat template；`docs/serving.md:1777-1795`）。
3. **贪心 + 单请求 + 无投机 + 关前缀复用**：
   - NInfer：`--max-concurrency 1 --kv-dtype bf16 --spec none --lookup-ngram 0`，请求体 `{"prompt":[ids], "n_predict":128, "temperature":0, "return_tokens":true, "cache_prompt":false}`。
   - llama.cpp：`-np 1 --temp 0 -n 128 -ctk f16 -ctv f16`，其 `/completion` 同样支持 `return_tokens:true`。
4. **比较**：`tokens` 数组逐位比；记录**首个分叉位置**、分叉前的公共前缀长度、以及重复 5 次是否稳定。
5. **数值距离**：`/completion` 不接受 `n_probs`（`docs/serving.md:1800-1810`），所以不要用 logprobs；改用同一 512‑token 文本的 `ninfer-perplexity` 与 `llama-perplexity` 比 mean NLL（`docs/perplexity.md:188-230`）。
6. **判定**：首 token 必须一致；128 token 内若仅末端少数分叉，且 PPL 差 <0.05%，可接受为“批/内核舍入”；若首 token 或前 8 token 分叉，按 §5.3 定位到 router/sink/RoPE。

### 5.2 跨量化质量

对同一份 `ninfer-ppl-1m-v1`、同一 `--kv-dtype`（先 `bf16` 排除 KV 影响）：

```powershell
.\build-ninja\apps\ninfer-perplexity.exe models\HY-MT3-IQ2.ninfer `
  --corpus eval\corpora\perplexity-1m\manifest.json --quick --kv-dtype bf16
```

- 先 `--quick`（每个域一条流），前三名再跑全量 + held‑out（`docs/perplexity.md:8-30,86-120`）。
- **门槛建议**：Q4_K_M 为质量基线；APEX 相对 Q4 的 PPL 上升 ≤1.0%；IQ2 上升 ≤3–5%（2‑bit 混合本身有损）；同一量化下 `rk4v4` 相对 `bf16` 上升 ≤0.3%（Flint 实测 −0.20%~−0.01%，`docs/flint.md:207-217`）。
- 任务侧再跑 10–20 条代码/翻译/工具调用样本，避免只看 PPL 选了一个“快但退化”的量化。

### 5.3 数值差异定位表

| 症状 | 第一嫌疑 | 验证 | 依据 |
|---|---|---|---|
| **首 token 就不同** | sink 缺失被写成 0、router 激活函数、QK norm | 检查 sink 是否应存 `-inf`；检查 router `router_score_function` 是否 sigmoid + `norm_topk_prob`；用同一 8‑token prompt 比首行 logits | `tools/convert/flint.py:62-63,272`、`src/models/flint/model.cpp:209`、`src/models/flint/kernels.cu:701-731` |
| **分叉随位置增长** | RoPE（theta、partial factor、NeoX vs 交错 MRoPE） | 在 position 0/100/1000 各取一次 logits，拟合误差随位置斜率；确认 full‑attention 层的 `rope_layers` 与 theta | `docs/flint.md:10-14`；`src/models/flint/config.cpp:81-85` |
| **只在长上下文、只在量化 KV** | KV 量化 | 同 artifact `bf16` vs `rk4v4`，同 1500 上下文，比 PPL 与首分叉位置 | `docs/flint.md:207-217` |
| **只在批 ≥9 时不同** | 批舍入/批宽改变 kernel 路线 | C1 vs C16 同 prompt；`--device-profile off` + `NINFER_PREFILL_ALIGN=0` 再比 | `docs/device-profiles.md:149-163`、`docs/flint.md:326-355` |
| **prompt 与 decode 不一致** | prefill 整数核 vs decode 向量核的最后位舍入 | 同 prompt 的 last-token logits vs 逐 token decode 到同一位置 | `docs/gguf.md:181-184`、`docs/flint.md:326-355` |
| **只在 host experts 不同** | CPU share 的分割 | `--expert-dma-share 1`（全 GPU）vs `auto` 应逐 bit 相同；不同即 bug | `docs/flint.md:426-440` |

**批不变性建议**：若该家族支持 `--invariant-attention`，开；否则在“答案必须与批无关”的评测里用 `--device-profile off` + `NINFER_PREFILL_ALIGN=0`，并接受近 tie 处可能变化（`docs/device-profiles.md:149-163`）。

---

## 6. 风险与回退（按优先级）

| 优先级 | 动作 | 预期收益 | 触发条件 |
|---|---|---|---|
| **P0** | 完成 HY‑MT3 → Flint 类执行器的适配：sigmoid/softmax router 选择、sink（缺失存 `-inf`）、full‑attention RoPE、dense layer0、sliding_window 占位 >0 | 从“不能跑”到“能跑” | 当前无家族（`src/models/registry.cpp:8-43`、`src/models/flint/config.cpp:81-85`） |
| **P1** | IQ2 device‑resident C16：`rk4v4 + maxctx 1536 + chunk 512 + --no-cuda-graph` | 去掉全部专家总线流量，C16 可到 280–450 tok/s | S0 启动失败或 `free_after_startup <0.2 GiB` |
| **P2** | host experts + 缓存 profile：先 `--expert-profile-out` 跑 32–64 条多样请求，再 `--expert-profile` 重启 | 命中率 +5–25%，尤其 Q4 | `hits/routes` 低于 §4.4 |
| **P3** | CPU share 三档对照：`auto` / `1` / `0.25`，线程 8/10/12 | ±10–20% | `cpu_routes` 占比高但 `steady_tps` 不升 |
| **P4** | 固定 `rk4v4`，放弃 F16（除 C8 质量对照） | 多出 1.9 GiB 缓存/更小 attention 带宽 | C16 F16 启动失败或缓存 <8 GiB |
| **P5** | prefill 调度：`--decode-rounds-per-prefill 16`、`--prefill-stall-budget-ms 250/round`、共享 pass | 降 TTFT/p99，不牺牲稳态 | 16 条同时到达时 p99 间隔 >1 s |
| **P6** | `--expert-route-bias 0.005`（Q4 优先试） | +10–30% 速度，+1–14% PPL | 命中率 <0.7 且吞吐不达标；必须过 §5.2 |
| **P7** | 把 C16 降为 C12/C8，或 Q4 降到 C8 | 先保可用性 | P1–P6 后仍低于绝对下限 |
| **P8** | Q4 溢出部分改 `--expert-residency disk` / `--expert-mirror` | 避免 OOM，但 C16 会抖 | host RAM/WDDM pin 不足；不建议作 C16 主力 |
| **P9** | `--cuda-graph` | 仅 C8/混合批可能 +；C16 无回放 | 只有 `average_size ≤8` 且 WDDM 不挂（`docs/performance/field-reports.md:510-520`） |
| **P10** | `--lookup-ngram` | C16 无效 | `round_drafts` 在 >3 请求时为 0（`src/runtime/engine/flint_core.cpp:2377-2384`） |

**最后的风险提示**：

- 本报告所有“总显存”都建立在 **非专家 1,330 MiB** 与 **workspace 350/550/900 MiB** 的估算上；这两个数必须用 `server_start` 的 `engine.weights / sequence / workspace / expert_cache / available_after_weights` 替换（`src/runtime/engine/flint_core.cpp:3335-3385`）。非专家若到 1.6 GiB，IQ2 device C16 直接失败；若低到 1.0 GiB，APEX device C16 才有一线可能。
- **driver 621.47 比文档中的 610.47/617.42 新**；WDDM 下 host/disk experts 的 graph 挂死是否仍在，必须用 `NINFER_DEVICE_STALL_SECONDS=30` 的短跑先验证，再决定是否开图（`docs/cli.md:689-710`、`docs/build-windows.md:143-155`）。
- **16 并发不是“16 倍单请求”**：C16 下 graph、shared expert 旁路、read‑ahead、PDL、投机全部失效；真正要守住的是 host 命中率、PCIe 5.0 复制效率与 10 线程 CPU share 的平衡。