# Hy-MT3-30B-A3B-Q4_K_M × 新版 llama.cpp（b12675 / b12679）调优方案

> 机器：RTX 5070 Ti 16 GB（`nvidia-smi` 16303 MiB，llama 视角 16275）／i5-14600K（6 P-core + 8 E-core）／48 GB **DDR4-3200**（2×8G + 2×16G 四条混插）／D 盘 NVMe。
> 引擎：现有二进制 **build 12675 / commit `c212d25ad`**；源码已 pull 到 `40fe9164f`（`b12679-20`）。
> 负载口径：批量扫描 `llama-batched-bench`；端到端用上一版留下的真实套件 `<workspace>\hy-mt2-tune-16k\e2e.py`（`jp魔法失败后.epub` 日译中，170 块、每块 ~900 字符 ≈ 599 prompt token、8 并发、丢首轮取中位）。
> 日期：2026-11-24

---

## 一、结论速览

### 1.1 推荐配置（三档，按显存余量选）

| 档位 | `--moe-cache-mib` | 端到端 8 路聚合 decode | 单路 | TTFT | 峰值显存 | 余量 |
|---|---:|---:|---:|---:|---:|---:|
| 保守 | 10240 | 193.3 t/s | 31.9 t/s | 2.33 s | 14750 | 1553 |
| **推荐** | **11264** | **218.8 t/s** | **36.9 t/s** | **2.10 s** | **15764** | **539** |
| 激进（桌面要干净） | 11520 | 229.9 t/s | 39.0 t/s | 2.00 s | 15956 | 347 |

三档共用：

```
-m model\Hy-MT3-30B-A3B-Q4_K_M.gguf
-c 16384 -np 8 --kv-unified
-ngl all -ncmoe 47 --moe-cache-mib 11264 --moe-cache-cpu-share 0
-lm none                      # 必须；mmap 会慢一大截
-ctk f16 -ctv f16 -fa on
-b 4096 -ub 2048 -t 12 -tb 12
--fit off --cache-ram 4096 --jinja
```

**`--moe-cache-cpu-share` 保持默认 0**，本机实测它是负收益（见 §5.3）。

### 1.2 相对上一版（Hy-MT2 Quality / b11677 / `-ncmoe 47 --moe-cache-mib 10496`）的对比

同一台机器、同一套 epub 日译中脚本、同样是 8 并发：

| 指标 | 旧（Hy-MT2 Quality, b11677） | 新（Hy-MT3 Q4_K_M, b12675, cache 11264） | 变化 |
|---|---:|---:|---:|
| 聚合 decode | 120.6 ～ 122.7 t/s | **218.8 t/s** | **+78%** |
| 解码窗口 decode | 155.4 ～ 157.3 t/s | **254.3 t/s** | **+63%** |
| 单路 decode | 22.0 ～ 22.6 t/s | **36.9 t/s** | **+64%** |
| TTFT | 6.43 ～ 6.61 s | **2.10 s** | **−68%** |
| 峰值显存 | ~15183 MiB | 15764 MiB | +581 |

> 两个模型不同（Hy-MT2 Quality 19.05 GiB vs Hy-MT3 Q4_K_M 18.12 GiB），这组数字说明的是「新版引擎 + Hy-MT3 这台配置的绝对水平」，不能当成纯引擎升级幅度。

### 1.3 你要核实的那条更新记录：**确有其事，而且是新参数**

`--moe-cache-cpu-share F`（PR #30966，`e95426f16`，2026-11-08）。默认 `0.00`，**默认值时行为与旧版完全一致**（全部上传）。详见 §2。

---

## 二、核实：「未命中缓存的专家在 CPU 计算」

### 2.1 旧版（build 11677 / `e707790c7`，2026-10-15）没有这个行为

```text
$ git show e707790c7:src/llama-graph.cpp | grep moe_cache
1665:        ggml_mul_mat_id(ctx0, moe_cache->get_experts(w), cur, slots);
```

只有一条路径：把未命中的专家**上传进显存槽位**，再在 GPU 上算 `mul_mat_id`。那一版没有「CPU 从 host 专家算 miss」的图分支，也没有任何 CLI 开关。

> ⚠️ 因此上一版《调优介绍》§1.2 那张「未命中 → CPU 用内存中的专家权重计算」的流程图，**对 b11677 不成立**。它描述的是 11-08 之后才有的行为。

### 2.2 新版：PR #30966「run missed experts on CPU, add tuning script」

提交说明原文（`git log -1 e95426f16`）：

> `--moe-cache-cpu-share F` computes a share F of the MoE cache misses on the CPU from the host experts instead of uploading them. The graph builds the expert FFN twice: on the device from the cache slots, where the misses left to the CPU read zero slots, and on the CPU from the host experts, where the experts computed on the device have id -1. The two results are added before the down bias.

同一提交还新增了 `scripts/moe-cache-tune.py` 与 `docs/moe-cache.md`。

### 2.3 实现要点（源码取证）

| 要点 | 证据 |
|---|---|
| 参数定义 | `common/arg.cpp:2761-2771`，`[0,1]` 闭区间校验，env `LLAMA_ARG_MOE_CACHE_CPU_SHARE` |
| **只在缓存槽填满后生效** | `src/llama-moe-cache.cpp:813` `share_q = has_cpu && lru.n_filled == lru.n_slots ? cpu_share_q : 0;` —— 未填满前 miss 一律上传，保证预热速度 |
| 图里跑两遍 FFN 再相加 | `llama-moe-cache.cpp::build_experts`：设备侧用缓存槽（CPU 那部分 miss 读恒零槽），CPU 侧用 host 专家（设备算过的 id 置 −1），`ggml_add` 合并 |
| 比例按 1/65536 量化 | `cpu_share_q = lround(cpu_share*65536)`，便于模拟器复现 |
| `F>0` 会多吃显存 | 每层多留 `n_zero = min(n_expert_used, 64)` 个恒零槽（本模型 8 个/组），实测峰值 +10 MiB 量级 |
| 启动日志会写明 | `CUDA0 MoE cache size = ... MiB for ... MiB of host experts, F% of the misses on the CPU` |

### 2.4 顺带发现：缓存策略在这两个版本之间换了两次

| 提交 | 日期 | 内容 |
|---|---|---|
| `d6cf9acb2` (#29887) | 10-07 | 初版 GPU 专家缓存（纯 LRU），引入 `--moe-cache-mib` |
| `33d6135cb` (#30637) | 10-19 | LRU → **50/50 SLRU** |
| `c4fb57969` (#31233) | 11-06 | SLRU → **ClassLRU**（LRFU/MQ 混合，按使用频次分级 + 半衰期衰减） |
| `e95426f16` (#30966) | 11-08 | 未命中可在 CPU 计算 + 调优脚本 |

你现在这个二进制已经是 **ClassLRU + CPU 分担**。命中率会受这次策略替换影响，但抓不到对数了（原因见 §8.2）。

---

## 三、模型画像（自写 GGUF 解析器读出，`tools/gguf_info.py`）

| 项 | 值 |
|---|---|
| 架构 | `hy_v3`（llama.cpp 原生支持：`src/models/hy-v3.cpp`） |
| 参数 | 30.06 B（Q4_K 23.76B / Q6_K 5.44B / BF16 0.76B / Q8_0 0.10B / F32 0.01B） |
| 权重 | **18.12 GiB**（18554 MiB） |
| 层数 / hidden | 48 / 2048 |
| 专家 | **128 个/层，每 token 选 8**；专家 FFN 768；路由 `ffn_gate_inp` + `exp_probs_b`，SIGMOID 门控 |
| 共享专家 | 每层一个，`ffn_*_shexp`，**无 gate、恒激活**，直接加到 MoE 输出上 |
| 注意力 | 32 头 / 4 KV 头、head_dim 128、QK-norm；上下文上限 262144 |
| MTP/NextN | **本 GGUF 没有**（无 `nextn_predict_layers`、无 `nextn.*` 张量）→ `--spec-type draft-mtp` 用不上 |

### 3.1 每层专家占用（决定 `-ncmoe`）

| 层 | 每层专家 | 说明 |
|---|---:|---|
| L0 | 0 | 纯 dense（ffn 81 MiB，BF16） |
| L1–L3、L28–L47 | **372 MiB** | gate/up = Q4_K（108+108），**down = Q6_K（156）** |
| L4–L27 | **324 MiB** | 三个都是 Q4_K |

- 专家总计 **16332 MiB**；非专家 **2222 MiB**（含 BF16 embedding/LM head 各 472 MiB、attn 726 MiB、shared expert 423 MiB）。
- `-ncmoe 47` → 下沉 L1–L46 = **15960 MiB**（引擎日志实测 15993 MiB），L47 的 372 MiB 常驻 GPU 当缓冲。
- `-ncmoe 48` → 15993+372 = 全下沉，多腾 372 MiB 显存但少一层缓冲。

### 3.2 显存账（实测值，`-v` 日志）

| 项 | 大小 |
|---|---:|
| `CUDA0 model buffer`（非专家 + L47 专家，embedding 落在 host） | **2129.33 MiB** |
| `CUDA_Host model buffer`（下沉专家 15993 + 472） | 16465 MiB |
| KV（f16/f16，**96 KiB/token**） | 16K → **1536**；20480 → 1920；32768 → 3072 |
| `CUDA0 compute buffer`（`-b 4096 -ub 2048`） | **1160.05 MiB** |
| `CUDA_Host compute buffer` | 72.08 MiB |

> ⚠️ 与上一版最大差异：**compute buffer 从 ~536 MiB 涨到 1160 MiB**。同样 16K 上下文，能留给专家缓存的预算比旧版少约 620 MiB，这是「新引擎下 cache 上限反而更低」的直接原因。

---

## 四、性能陡降区：缓存不是越大越好

批量口径（`-npp 512 -ntg 384 -npl 8`，16K、f16 KV、`-ub 2048`、`-t 12`、`-lm none`）：

| `--moe-cache-mib` | 峰值显存 | 8 路 prefill | 8 路 decode |
|---:|---:|---:|---:|
| 9728 | 14914 | 1474.4 | 212.7 |
| 10240 | 15428 | 1509.8 | 231.5 |
| 11008 | 15956 | **383.4 ⚠** | 280.5 |
| 11264 | 15954 | **398.2 ⚠** | 299.6 |

**规则**：峰值一旦顶到 ~15950 MiB（余量 <350 MiB），预填充从 ~1500 t/s 掉到 ~390 t/s（4 倍塌陷），解码却还在变快——所以「只看解码」会把配置挑到陡降区里去。

但**服务端真实负载下峰谷不同**：8 路 × 600 token 的并发预填充只会把显存推到 15764（cache 11264），并没有触发塌陷（TTFT 2.10 s）。所以：

- 批量/长文批量导入 → 峰值按 15428（cache 10240）算；
- 交互式翻译服务（每请求几百 token）→ cache 11264 可用，11520 也能跑但只剩 347 MiB。

---

## 五、实测数据

### 5.1 端到端（真实 epub 日译中，8 并发）

| 配置 | 聚合 decode | 解码窗口 | 单路 | TTFT | 峰值 |
|---|---:|---:|---:|---:|---:|
| cache 10240, share 0 | 193.3 | 221.8 | 31.9 | 2.33 | 14750 |
| **cache 11264, share 0** | **218.8** | **254.3** | **36.9** | **2.10** | **15764** |
| cache 11264, share 0.50 | 191.5 | 215.3 | 31.2 | 2.04 | 15774 |
| cache 11264, share 0.95 | 190.9 | 214.3 | 31.8 | 2.09 | 15774 |
| cache 11520, share 0 | **229.9** | **266.2** | **39.0** | **2.00** | 15956 |
| `-ub 1024` + cache 11800 | 198.8 | 262.8 | 37.6 | **4.03 ⚠** | 15950 |

### 5.2 缓存大小 → 解码速度：单调，但被显存夹住

10240 → 11264：聚合 +13.2%（193.3 → 218.8）；11264 → 11520：再 +5.1%（→229.9）。代价是余量从 1553 → 539 → 347 MiB。

### 5.3 `--moe-cache-cpu-share`：本机是**负收益**

| F | 聚合 decode | 相对 F=0 |
|---:|---:|---:|
| 0 | 218.8 | 基准 |
| 0.50 | 191.5 | **−12.5%** |
| 0.95 | 190.9 | **−12.7%** |

原因可以用两侧速度算出来：

- **上传**：PCIe **Gen5 x16**，pinned 内存 H2D 实测级 ~45～50 GB/s → 一个专家（2.9 MiB）≈ **60 µs**；
- **CPU 算**：纯 CPU 解码实测有效带宽只有 ~20 GB/s（见 §7）→ 同一专家 ≈ **145 µs**。

上传本来就比 CPU 算快 2 倍多，只有在「CPU 读 host 专家比设备上传更快」时 F>0 才有意义（官方文档原话：fast RAM / PCIe 4 / 非 pinned 专家）。本机是 PCIe 5 + DDR4-3200，恰好是反例。

**结论**：`--moe-cache-cpu-share 0`，这个参数对你没用。想验证自己的机器，直接跑 `python llama.cpp/scripts/moe-cache-tune.py -- <你的 server 命令>`（官方会拟合上传与 CPU 速度再给建议）。

### 5.4 把并发降到 4，CPU 分担会变划算吗？——不会，只是负得少一点

同一套 epub 负载，`-np 4`（其余同推荐配置，cache 11264）：

| F | 聚合 decode | 解码窗口 | 单路 | TTFT | 相对 F=0 |
|---:|---:|---:|---:|---:|---:|
| 0 | **164.5** | **195.9** | **54.6** | 1.67 | 基准 |
| 0.50 | 149.1 | 171.3 | 46.4 | 1.49 | **−9.3%** |
| 0.95 | 151.9 | 174.7 | 47.7 | 1.51 | **−7.7%** |

对比 `-np 8` 时的 −12.5%/−12.7%：惩罚确实轻了一半多，但**方向没变**。

原因：并发数只改变「每步有多少个 miss」，不改变**单个 miss 的两种算法成本**——上传一个专家（2.9 MiB / PCIe 5.0 ≈ 60 µs）本来就比 CPU 算同一个专家（≈145 µs）快 2.4 倍。并发降到 4，miss 数量减少、命中率上升，整体解码会变慢（聚合 218.8→164.5）但**每个专家仍然该走上传**。

附带一个有用的取舍：

| 并发 | 聚合 decode | 单路 decode | 适用 |
|---:|---:|---:|---|
| `-np 8` | 218.8 | 36.9 | 批量翻译，总吞吐优先 |
| `-np 4` | 164.5 | **54.6** | 单篇长文档/交互式，单请求延迟优先 |

### 5.5 `-ub` 的取舍

`-ub 2048` 让 8 路并发预填充能合并成大 ubatch，TTFT 2.0～2.3 s；降到 `-ub 1024` 虽然省下 ~290 MiB 给缓存，但 TTFT 涨到 4.03 s（预填充被拆成更多批）。**保持 `-ub 2048`**。

---

## 六、参数逐项说明（新版为准）

| 参数 | 建议值 | 作用与理由 |
|---|---|---|
| `-ngl all` | 固定 | 专家以外的层全部上卡 |
| `-ncmoe 47` | 47 | 前 47 层的专家下沉（L1–L46，15960 MiB）；L47 留 GPU 当缓冲。`48` 可多腾 372 MiB，但少一层缓冲、预填充略抖 |
| `--moe-cache-mib` | 11264 | 显存里的专家缓存，**本方案的主开关**。覆盖率 = 11264/15993 ≈ **70.4%** |
| `--moe-cache-cpu-share` | **0** | 见 §5.3，本机负收益 |
| `-lm none` | 必须 | 下沉专家读进进程私有内存；mmap 下缺页访问会把预填充拖垮（旧版实测 2.2～2.8× 差距）。本机 18 GB 内存无压力 |
| `-c 16384` | 16K | KV f16 = 1536 MiB。要 20K+ 就把 cache 往下调（每 4K 上下文 ≈ 384 MiB ↔ cache），或改 `-ctk/-ctv q8_0`（96→51 KiB/token） |
| `-np 8 --kv-unified` | 8 | 8 路总吞吐最高；`--kv-unified` 是显式 `-np` 时必须手写的 |
| `-ctk/-ctv f16` + `-fa on` | 固定 | 旧版实测 f16 比 q8_0 更快（少一次转换） |
| `-b 4096 -ub 2048` | 固定 | `-ub 2048` 在 `-b 4096` 内不被切开，8 路并发预填充合并效率最高；见 §5.4 |
| `-t 12 -tb 12` | 12 | 6 P-core + HT；`-t 20` 会因超线程抖动（纯 CPU 解码 6.95→7.18→4.97 t/s） |
| `--fit off` | 必须 | `--fit` 默认开，会自动改你没显式给的参数；给了 `-ncmoe` 它其实会放弃，但脚本里显式关掉才可复现 |
| `--cache-ram 4096` | 4096 | 提示词缓存（重复前缀不重新预填充），省 TTFT |
| `--jinja` | 必须 | 用模型内置 chat template |
| `-dt/--defrag-thold` | **已删除** | 新版不再接受这个参数，旧脚本里若有要删掉 |
| `--spec-type draft-mtp` | 用不了 | 本 GGUF 无 NextN 层；要 MTP 得换带 `nextn.*` 的权重 |

### 6.1 可复现的调优流程（本机下一步照这个走）

1. `llama-batched-bench -v` 先跑一次，从日志拿到 `CUDA0 model buffer`、`compute buffer`、`KV buffer` 三个数。
2. 按 `cache 上限 ≈ 16255 − model − KV − compute − 余量(500)` 估一个初值。
3. 用 `--moe-cache-mib` 做 ±512 MiB 细扫，**同时看峰值和 prefill**：prefill 掉到 1/4 就是进了陡降区。
4. 拿候选配置跑 `e2e.py`（真实负载），按聚合 decode / TTFT 定档。
5. 交付前用同一台机器的干净桌面状态复测一次峰值。

---

## 七、CPU 侧跑的是什么指令集？要不要找 AVX2/AVX-VNNI 专家加速 PR？

### 7.1 实际用的指令集

- 运行时加载的后端（进程模块表实证）：**`ggml-cpu-alderlake.dll`**。i5-14600K = Raptor Lake → 最高 **AVX2 + AVX-VNNI**，没有 AVX-512。
- 该变体编译项：`ggml_add_cpu_backend_variant(alderlake SSE42 AVX F16C FMA AVX2 BMI2 AVX_VNNI)`（`ggml/src/CMakeLists.txt:516`），MSVC 下会定义 `__AVXVNNI__`。
- **但专家的点积用不到 VNNI**：专家张量是 `gate/up = Q4_K`、`down = Q6_K`；
  - `ggml_vec_dot_q4_K_q8_K`（`ggml-cpu/arch/x86/quants.c:2102`）只有 `#if defined __AVX2__` / `#elif defined __AVX__` / `#else` 三个分支 —— **既没有 `__AVXVNNI__` 分支，也没有 AVX512 分支**，AVX2 路径是 `vpmaddubsw` + `vpmaddwd`；
  - `ggml_vec_dot_q6_K_q8_K` 同理（只有 AVX2 的 `_mm256_maddubs_epi16`）。
  - VNNI 只用在 q4_0/q5_0/q8_0/IQ4_NL 那条 `mul_sum_us8_pairs_float` 上。
- **大批次（单专家 ≥8 行）走的是新 tiled K-quant 内核**（#27851），它有 AVX512 `_mm512_dpbusd_epi32` 版；AVX2 机器回落到 maddubs 版。默认开启（`GGML_CPU_TILED_MM` 未设即 on），`ggml_tiled_min_batch()` 门槛 `rows >= 8`。

### 7.2 值不值得去找 VNNI 优化 PR：**解码路径上不值得**

纯 CPU（`-ngl 0`）实测线程伸缩：

| 线程 | 解码 t/s | prefill(pp512) |
|---|---:|---:|
| 6 | 6.95 | — |
| 12 | 7.18 | 191.0 |
| 20 | 4.97 | — |

6 线程就饱和、20 线程反而更慢 → 这条路径是**内存延迟/带宽受限**，不是 int8 ALU 受限。按每 token 约 2.8 GB 权重流量算，实测有效带宽只有 **~20 GB/s**（DDR4-3200 四条混插的实际水平），而 AVX2 的点积核在不缺数据时能跑到约 1 TFLOP/s（`pp512=191 t/s` 对应这点）。

- VNNI 提升的是 ALU 吞吐 → 对这种「数据搬不过来」的路径几乎**零收益**；
- 真正限制 CPU 侧的是**内存子系统**（DDR4 vs DDR5、四槽混插、双通道），换 VNNI 内核解决不了；
- 而且 CPU 侧在我们的推荐配置里根本**不参与计算**（`cpu-share=0`，miss 全部上传），所以更没有优化动机。

> 如果哪天要跑「全部专家在 CPU」（`-ncmoe 48` 或 `-cmoe`），那时 CPU 侧才算力受限，VNNI/AVX-512 版 K-quant gemv 才值得考虑——但本机 CPU 全下沉后只有 ~7 t/s，本来就不是可用配置。

---

## 八、坑与注意事项

1. **compute buffer 变大了**（536 → 1160 MiB）。照搬旧版 `cache 11008/11520` 会踩陡降区：批量仿真跑到 383 t/s 就是塌陷态。
2. **`-lv 2` 的 server 日志抓不到命中率**：`llama_moe_cache: hits/misses` 只在 context 析构时打印，而 `kill` 服务端不会优雅析构。要么用 `llama-batched-bench -v`，要么让一次 `-lv 4` 的短跑自然退出（`-lv 4` 本身会压 35% 速度，只用来取证）。
3. **`CUDA0 model buffer = 2129 MiB` ≠ 非专家 2222 + L47 372**：embedding（472 MiB）实际落在 `CUDA_Host`，做显存预算时用日志实测值，别用纸面加总。
4. **`--fit` 默认是开的**，且一旦给了 `-ncmoe/-ot/-ngl` 它会静默放弃（只 warning）。标定和生产都写 `--fit off`。
5. **`-dt/--defrag-thold` 已被删除**，旧脚本要清理。
6. **解码样本不能太短**：缓存在冷启动阶段命中率低，用 32 token 的样本会把配置测出「假慢」，至少 128 token。
7. **`-ncmoe` 认的是「前 N 层」不是「后 N 层」**，且 L0 没有专家（`-ncmoe 47` = L1–L46 下沉）。
8. **陡降区是全局的**：峰值余量 <350 MiB 时，跌的是 prefill（4 倍），不是 decode。别只盯 decode。
9. **本模型无 MTP**：`--spec-type draft-mtp` 会失败（要求 `n_layer_nextn > 0`）。要投机解码只能上 ngram 系（`--spec-type ngram-simple` 等），翻译场景收益很小。

---

## 九、复现命令

```bat
rem 批量口径（与本文表格一致）
llama-batched-bench.exe -m model\Hy-MT3-30B-A3B-Q4_K_M.gguf ^
  -c 16384 -b 4096 -ub 2048 -npp 512 -ntg 384 -npl 8 ^
  -ngl all -ncmoe 47 --moe-cache-mib 11264 --moe-cache-cpu-share 0 ^
  -ctk f16 -ctv f16 -fa on -t 12 -tb 12 -lm none -v

rem 端到端（先生起服务，再压测）
llama-server.exe -m model\Hy-MT3-30B-A3B-Q4_K_M.gguf -c 16384 -np 8 --kv-unified ^
  -ngl all -ncmoe 47 --moe-cache-mib 11264 --moe-cache-cpu-share 0 -lm none ^
  -ctk f16 -ctv f16 -fa on -b 4096 -ub 2048 -t 12 -tb 12 --fit off --cache-ram 4096 --jinja ^
  --port 24548
python <workspace>\hy-mt2-tune-16k\e2e.py --port 24548 --np 8 --chunk 900 --reps 4 --max-tokens 1024 --tag mt3
```

配套脚本（本目录 `tools/`）：

| 文件 | 用途 |
|---|---|
| `gguf_info.py` | 不依赖 `gguf` 包的 GGUF 元数据/张量解析器 |
| `sweep.sh` | 跑一次 batched-bench + 外部 nvidia-smi 采峰值显存 |
| `e2e_run.sh` | 起 server → 跑 `e2e.py` → 收峰值 → 关服务，一条命令一个配置 |

原始日志：`tools/out/*.log`、`*.vram`、`e2e_*.json`。
