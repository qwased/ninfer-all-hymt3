# HY-MT3-30B-A3B WSL SGLang 参考部署与评测方法

> 文档状态：v1.0（只读调研报告落盘）
> 编写日期：2026-12-08
> 适用：`<repo>` × HY-MT3-30B-A3B × Windows RTX 5070 Ti 16 GB
> 参考机：WSL2 `Ubuntu`，`<hymt3-workdir>`，SGLang 1.0.0 + FlashInfer 0.7.4 + torch 2.14.1+cu130
> 关联计划：`<workspace>/HY-MT3-30B-A3B-ninfer-Windows-兼容适配计划.md`（v0.2；§3.4/§11.4 引用本报告）

> ⚠️ 版本提醒：`DEPLOYMENT.md` §5 与 `TUNING_LOG.md` §5.1 是早期/中间配置（K=88、KV=24576、`max-running-requests 12`、`chunked-prefill-size 3072` 等），不是最终配置。最终以 `start_hymt3_sglang.sh`、`TUNING_LOG.md` §7.3–7.4、`logs/proxy_ab_20261207/proxy_ab.server.log` 为准。

---

## 1. 参考部署完整参数

### 1.1 模型、架构与量化

| 项目 | 实测值 | 证据 |
|---|---|---|
| 模型 | `afanasjev/Hy-MT3-30B-A3B-W4A16-Marlin`，基模 `tencent/Hy-MT3-30B-A3B` | `README.md:20-31` |
| 架构 | `HYV3ForCausalLM` / `hy_v3`；30B 总参数、约 3B 激活；48 层，第 0 层 Dense，1–47 层 Sparse MoE | `config.json:2-22,74-85` |
| MoE | 每层 128 路由专家 + 1 共享专家，Top-8；`moe_intermediate_size=768`，hidden 2048 | `config.json:15,75,79-83` |
| Attention | 32 Q heads / 4 KV heads，head_dim 128，QK-RMSNorm，RoPE theta `11158840` | `config.json:17,78-82,169-171`；`hunyuan_v3.py:225-298` |
| 上下文 / 词表 | 最大 `262144`；vocab `120832` | `config.json:22,180` |
| 量化 | `compressed-tensors` `pack-quantized`，W4A16 GPTQ，group_size 128，symmetric，actorder static；scale 实际为 BF16 | `config.json:87-166`；`recipe.yaml:1-12` |
| 不量化层 | `lm_head` + 全部 47 层 `mlp.router.gate` 保持原精度 | `config.json:110-158` |
| 权重文件 | `model.safetensors` 16,262,596,240 B ≈ **15.14 GiB**；55,441 个 tensor；专家为 `weight_packed I32` / `weight_scale BF16` / `weight_shape I64` | 文件头实测；`DEPLOYMENT.md:25-27` |
| 单专家/单层 | 每专家约 2.32 MiB；每层 47 层专家缓存文件 311,431,168 B | `.cache/sglang/paged_experts` 实测 |
| 校准 | OPUS-100 train，6144 对、12 个语对/24 方向，max_seq 2048，444,533 tokens | `calibration.json:3-14,66-69` |

> 真正 Marlin MoE 执行路径由日志确认是 `CompressedTensorsWNA16MarlinMoEMethod`（`logs/proxy_ab_20261207/proxy_ab.server.log:9`）。这不是普通 GPTQ 的 `qweight/qzeros/g_idx` 布局，而是 compressed-tensors 的 packed 布局，**通用 GPTQ loader 不能直接读**。

### 1.2 最终服务参数（`start_hymt3_sglang.sh`）

| 类别 | 参数 |
|---|---|
| Paged Experts | `--enable-paged-experts`、`--paged-experts-enable-disk`、`--paged-experts-host-memory-gb 15`、`--disable-shared-experts-fusion` |
| KV | `--kv-cache-dtype fp8_e4m3`、`--max-total-tokens 12288` |
| 并发/调度 | `--max-running-requests 6`、`--schedule-conservativeness 0.4` |
| Prefill | `--chunked-prefill-size 6144`、`--prefill-decode-interval 360`、`--prefill-decode-interval-min-bs 2`、`--disable-prefill-cuda-graph` |
| Decode CUDA Graph | `--cuda-graph-bs-decode 1 2 3 4 5 6`；`backend=full` |
| 流式/分词 | `--stream-interval 16`、`--enable-tokenizer-batch-encode` |
| 显存预算 | `--mem-fraction-static 0.96` |
| 环境变量 | `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=1024`（防止客户端省略 `max_tokens` 时按 4096 预留 KV，不截断输出） |

证据：`start_hymt3_sglang.sh:13-42`；最终配置说明 `TUNING_LOG.md:166-181`。日志显示自动 K 为 **106/128**（`proxy_ab.server.log:17`），可用 `--paged-experts-num-resident 106` 固定以复现实验。

### 1.3 显存分布与启动数据

| 项目 | 实测 |
|---|---|
| 非专家权重 + 运行时基线 | `mem usage=3.10 GB`（`proxy_ab.server.log:14`） |
| Paged Experts 常驻 | K=106 / 128，**11.29 GiB**（`proxy_ab.server.log:17`）；K=107 时为 11.40 GiB（`logs/sglang_server.log:17`） |
| FP8 KV Cache | 12,288 tokens，K 0.28 GB + V 0.28 GB（`proxy_ab.server.log:15`），约 48 KiB/token |
| Decode Full CUDA Graph | bs=[1..6]，捕获 7.84 s，占用 0.18 GB（`proxy_ab.server.log:19-21`） |
| Prefill CUDA Graph | 最终关闭；早期基线为 42 shapes、0.68 GB（`DEPLOYMENT.md:134`） |
| 初始化后可用显存 | `available_gpu_mem=0.25 GB`（`proxy_ab.server.log:23`） |
| 运行态显存峰值 | 16,057–16,183 MiB / 16,303 MiB（约 98.5%–99.2%） |
| 主机内存 | 15 GB host expert 预算；全专家缓存约 13.6 GiB；运行中可用 RAM 约 2.5–3.4 GiB，Swap 约 0.68–0.72 GiB |
| 启动耗时 | `load_weight=42.53 s`（分片读取 14.76 s）、`kv_cache_allocation=3.49 s`、`scheduler_e2e=64.93 s`、`tokenizer_e2e=74.99 s`（`proxy_ab.server.log:10-23`） |
| 专家缓存 | `<home>/.cache/sglang/paged_experts/hymt3-c5e38985-44c3e31ee8849dcf54407559`，47 层，`du` 约 14 GB；每层 311,431,168 B |
| 其他缓存 | `<home>/.cache/sglang/jit/sm120f`、`<home>/.cache/flashinfer_cu13_v2`（14 MB） |

### 1.4 实测性能

| 场景 | 配置 | 结果 |
|---|---|---|
| 真实负载基线 | K=88、KV=24576、Prefill CG 开启 | 37/49 完成，`164.96 s` / `13,993 tokens`，系统输出 **84.82 tok/s**；引擎 decode 均值 114.13 tok/s；PCIe 均值 5957 MB/s；VRAM 峰值约 15005 MiB（`TUNING_LOG.md:53-61`） |
| Config B | K=100、KV=16384 | 44/52 完成，`139.85 s` / `18,027 tokens`，**128.90 tok/s（+52%）**；引擎 decode 均值 168.91；单路 23.47；TTFT P50 659 ms；ITL p95 P50 79.54 ms；PCIe 4354 MB/s；VRAM 15409 MiB（`TUNING_LOG.md:53-61`） |
| 24 条连续回放 | K=107、`prefill-decode-interval 240`、chunk 3072、c=6 | `40.91 s`，**241.47 tok/s**，单路 43.27，功耗 135.8/153.9 W，PCIe 3523.8 MB/s（`TUNING_LOG.md:63-80`） |
| Stage4 终验 | K=106、chunk 6144、interval 360、min-bs 2、c=16 | `103.19 s`，**296.63 tok/s**（系统输出，含 prefill/排队），总吞吐 1228.29，Prefill 24 次，功耗均值 157.3 W，PCIe 4120 MB/s（`TUNING_LOG.md:166-177`） |
| 背靠背真实 `sampling={}` | 同配置 c=16，对比旧基线 | **252.94 vs 243.23 tok/s（+4.0%）**；Prefill 24 vs 38（−36.8%）；PCIe 3324.6 vs 3735.4 MB/s（−11.0%）；功耗 142.9 vs 140.7 W（`TUNING_LOG.md:175-177`） |
| 直连代理 A/B `direct_c16_t0` | 最终配置、96 条、c=16 | `120.60 s`，**253.92 tok/s**，96/96 stop；prompt 96,139 / completion 30,623；cache 9.11%；TTFT 均值 13.67 s（被 c16>max6 排队放大）；单路 e2e 18.14 tok/s；引擎 decode 均值 290.9 / 峰值 448.8；VRAM 16057 MiB；功耗 143.3/189.7 W；PCIe 3279.7 MB/s（`logs/proxy_ab_20261207/proxy_ab.results.json:3-40`） |

> ⚠️ `bench_throughput.py` 的 `agg_decode_tok_s` 实际是 `total_completion_tokens / wall_s`，**不是纯 decode**，包含 prefill 和排队；真正的引擎 decode 是日志字段 `decode_gen_tps_avg`（290.9）。`TUNING_LOG` 的“系统输出/总 Decode”同样是这个口径。
> ⚠️ 296.63 与 253.92 的差异主要来自功耗窗口（157.3 W vs 143.3 W），不要跨窗口比较（`TUNING_LOG.md:221`）。

### 1.5 源码层面的关键实现

- **HYV3 MoE 双流补丁**：`HYV3MoEFused.forward` 在 capture 模式下会走 `_forward_dual_stream`；为避免 `breakable_cuda_graph` 在副流中断失败，安装了补丁：导入 `is_in_breakable_cuda_graph` 并增加 `and not is_in_breakable_cuda_graph()`（`hunyuan_v3.py:44-46,166-175`；`DEPLOYMENT.md:60-67`）。
- **单流/双流计算**：共享专家在主 stream，路由专家在 alt stream；断图时退回单流，计算结果一致（`hunyuan_v3.py:177-222`）。
- **Attention**：GQA，QK-RMSNorm 在 RoPE 之前，`RadixAttention`；`qk_norm_policy=2`（`hunyuan_v3.py:225-377`）。
- **Paged Experts**：`PagedExpertsMoEMethod` 用 GPU 上 K 行专家表，host store 保存全部 E 个专家；磁盘 tier 用 `--paged-experts-enable-disk`；`LRUPolicy` 按专家粒度维护 slot，`plan_waves` 将一步的不同专家拆成 ≤K 的 wave（`paged_experts/method.py:63-96`；`residency.py:23-66`）。
- **K 自动 sizing**：KV 分配后，用剩余 static budget 按“每层同时加一个 slot”的整轮方式扩 K，并预留 prefill step 的工作区（`paged_experts/sizing.py:220-284`）。
- **SGLang 1.0.0 的 paged experts 是纯 LRU**，没有 LFU/热点锁定/异步预取；prefill 几乎命中全部 128 专家，K=106 时每层约换入 22 个，47 层约 2.34 GiB（`TUNING_LOG.md:135`）。

---

## 2. 可复用到 Windows 的部分

### 2.1 真实负载数据集

主数据集：`<hymt3-workdir>/logs/real_cand3_minbs5_workload.jsonl`

| 指标 | 值 |
|---|---|
| 总条数 / 正常 `stop` | 110 / **100** |
| 基准子集 | 文件顺序前 **96 条** `status=200 && !aborted && finish_reason=="stop"` |
| 96 条 prompt tokens | 总 **96,139**，均值 1001.4，范围 452–1448 |
| 96 条 completion tokens | 服务端 usage 总 **30,623**（约 319/条）；离线 tokenizer 估算约 30.3k，范围 13–496 |
| 输入字符 | P10 1059 / P50 1297 / P90 1505；最大 1824 |
| 输出字符 | P10 334 / P50 457 / P90 607；最大 755 |
| 请求结构 | `messages` 固定 2 条：`system`（110 字符，约 62 tokens）+ `user`（术语表 + 日文原文）；全部 SSE 流式 |

其他可备用：

| 文件 | 总/stop | prompt 均值 | completion 均值 |
|---|---:|---:|---:|
| `logs/real_configB_workload.jsonl` | 52 / 44 | 1123.3 | 409.7 |
| `logs/baseline_workload.jsonl` | 49 / 37 | 1055.1 | 378.2 |
| `logs/real_cand3_minbs3_12c_workload.jsonl` | 77 / 61 | 981.9 | 313.0 |

字段要点：`messages`、`sampling`、`status`、`aborted`、`finish_reason`、`response_text`、`usage`、`ttft_ms`、`e2e_ms`、`itl_p95_ms`、`peak_inflight`。
⚠️ 这些历史 JSONL 的 `usage` 全部为 `null`（真实客户端没发 `stream_options.include_usage`），`analyze.py` 会用 tokenizer 离线补齐；新基准应显式加 `stream_options: {"include_usage": true}`。

### 2.2 脚本复用与 Windows 迁移改动

| 脚本 | 可复用部分 | WSL/硬编码与迁移改动 |
|---|---|---|
| `record/proxy.py` | 透明 SSE 录制：请求体、chunk 时间、TTFT、E2E、ITL、finish_reason、inflight/peak、后台线程写 JSONL | 默认 `LOG_DIR=<hymt3-workdir>/logs`、`UPSTREAM_URL=127.0.0.1:30001`；改环境变量即可。Windows 上 `aiohttp` 可用；建议增加 `stream_options.include_usage` 注入、按 token 记录时间戳、退出时 flush 队列 |
| `record/sys_sampler.py` | NVML 采 VRAM/GPU util/mem util/PCIe；`/metrics` 解析；2 s 采样 | `/proc/meminfo`、`/proc/vmstat` 是 WSL/Linux 专用；Windows 改 `psutil.virtual_memory()`、`psutil.Process().memory_info()`、页面文件统计。**未采功耗/频率**，建议补 `nvmlDeviceGetPowerUsage`、`nvmlDeviceGetClockInfo` |
| `record/analyze.py` | 负载形状、prefix 共享、并发、TTFT/E2E/ITL、系统指标统计；缺失 usage 时用 `AutoTokenizer` 离线补 | 默认 `--log-dir`/`--model-dir` 为 WSL 路径；CLI 已可覆盖。`build_recommendations()` 仍按 K=88/24576 旧假设，迁移后要改；`decode_tok_s` 不会从离线补的 usage 重算 |
| `record/bench_throughput.py` | 96 条真实负载回放、warmup、`/flush_cache`、ThreadPoolExecutor、SSE 首 token、usage、VRAM/功耗/PCIe 采样 | 硬编码 `model="hy-mt3-30b-a3b"`（第 39 行）和默认 `--source` WSL 路径（第 92 行）；Windows 改 model 名/source，增加 per-token 时间戳和 window decode；`urllib` 在 Windows 可用 |
| `record/start_with_recorder.sh` | 服务 + sampler + proxy 编排思路 | 硬编码 `<hymt3-workdir>/start_hymt3_sglang.sh`、`<home>/sglang-env/bin/python`、`curl`、`kill`；Windows 应改写为 PowerShell `.ps1` 或用 Python 启动器 |
| `record/run_proxy_ab.py`（归档） | 六组 A/B 的流程 | `SCRATCH=<home>/.gemini/...`、`os.killpg`、`start_new_session=True` 均为 Linux 专用；Windows 需 `CREATE_NEW_PROCESS_GROUP`/`taskkill` 或 PowerShell job |
| `record/orchestrator_proxy.py` | 仅作为“外部 wave 编排”的反例 | **不要接入生产**：六组代理全部负收益，最好 `proxy_tight` 仍 −1.38%，`wave_lpt` −1.95%~−4.33%；根因是外部 `max_upstream_inflight=6` + `replenish=1/2` 把引擎队列挡在门外，Prefill 反而从 24 次增加到 27–29 次（`TUNING_LOG.md:214-223`；`logs/proxy_ab_20261207/README.md:9-22`） |

### 2.3 SSE 计时口径

`proxy.py` 的实际口径：

- `t_start_ns` 在读完请求体后、发上游请求前记录（`proxy.py:288-290`）。
- `t_first_byte_ns` 是第一个上游 chunk 到达时间；但 `ttft_ms` 优先用第一个包含 `delta.content` 或 `delta.reasoning_content` 的 SSE chunk 时间（`proxy.py:184-185`），所以是“首内容 token/chunk”而不是首字节。
- 每个 chunk 在 `await stream_resp.write(chunk)` **之后**记时间（`proxy.py:331-336`），包含代理转发给客户端的写延迟，但无客户端 ACK 等待。
- `e2e_ms = t_end_ns - t_start_ns`，`t_end_ns` 在流结束/`write_eof` 后 finally 记录（`proxy.py:343-357`）。
- `itl_*` 是相邻“内容 chunk”间隔（`proxy.py:188`），**不是逐 token**；若服务端 `--stream-interval > 1`，ITL 会被放大为 chunk 间隔。延迟测试应设 `--stream-interval 1`，或明确标注为 “chunk-ITL”。
- `decode_tok_s = (completion_tokens-1)/(t_end - first_token)`，但只有 SSE 且 usage 存在时才计算（`proxy.py:193-194`）；真实客户端 `sampling={}` 时 usage 为 null，历史日志中该字段全为 null。

`bench_throughput.py` 的 warmup/flush：`send_one` 用 `stream_options.include_usage`，先发 1 条 `max_tokens=64` 热身，再可选 `POST /flush_cache`（`bench_throughput.py:32-86,117-125`）。这个逻辑可直接搬 Windows，只需改 endpoint/model。

### 2.4 系统采样指标

`sys_sampler.py` 当前采：`vram_used_mib`、`vram_total_mib`、`gpu_util_pct`、`mem_util_pct`、`pcie_rx_mbs`、`pcie_tx_mbs`、`ram_available_mib`、`swap_used_mib`、`pswpin_delta`、`pswpout_delta`，以及 SGLang `/metrics` 的 `num_running_reqs`、`num_queue_reqs`、`token_usage`、`cache_hit_rate`、`gen_throughput` 等（`sys_sampler.py:81-130`）。
`bench_throughput.py` 额外采 `power_w`、`mem_pct`、`pcie_rx_mbs`（`bench_throughput.py:127-149`）。

建议 Windows 基准补充：

- `power.draw` 平均值/峰值、`clocks.sm`、`temperature.gpu`、`pcie.link.gen/width`；
- 进程 `WorkingSet` / `PrivateBytes` / `Commit`；
- 系统可用物理内存、页面文件使用；
- 磁盘读 MB/s（expert disk tier）；
- 采样周期 0.5–1 s（`sys_sampler.py` 的 2 s 可能漏掉 VRAM 峰值；`bench_throughput` 是 1 s）。

### 2.5 输出质量检查现状

**WSL 里没有 BLEU/COMET/chrF 质量评测脚本或结果。** 具体证据：

- `<hymt3-workdir>` 下只有 `record/{proxy,sys_sampler,analyze,bench_throughput,orchestrator_proxy}.py`，没有 eval/quality/bleu/comet 脚本。
- `TUNING_LOG.md` / `DEPLOYMENT.md` 全文没有 BLEU/chrF/COMET 指标；`DEPLOYMENT.md:149-152` 只验证 `/health`、`/v1/models`、中英/英中请求能正常结束且无乱码/截断。
- `<home>/sglang-env` 未安装 `sacrebleu`、`comet`、`evaluate`、`jieba`、`bert_score`、`datasets`；系统 Python 也没有。
- `sacrebleu` 只出现在 llama.cpp 的 OCR 测试依赖中（`/mnt/d/ninfer/llama-master/llama.cpp/tools/mtmd/tests/tests-requirements.txt:2`），不是 Hy-MT3 翻译评测。
- Windows llama.cpp 调优报告明确写了“三个模型的译文质量未做定量对比”，只验证“通顺中文 + `finish_reason=stop` + 不含 ``”，建议后续跑人工评分或 BLEU/COMET（`model/hy-mt2-tune/调优结果-Hy-MT2-Compact-Quality-16K-F16.md:752`；`model/hy-mt3-tune/notes/previous-tuning-digest.md:315`）。
- HF cache 只有 `models--hexgrad--Kokoro-82M`，没有 FLORES/OPUS/WMT 数据集。

现有可用作“回归参考”的只有历史输出：

- `real_cand3_minbs5_workload.jsonl` 中 100 条 `response_text`；
- `baseline_workload.jsonl` 37 条；
- `real_configB_workload.jsonl` 44 条。

这些不是人工参考答案，且历史 `sampling={}` 不是贪心，不能当质量真值；只能用于“同 prompt 输出漂移/chrF 回归”检查。

---

## 3. 建议的 16 并发基准协议

### 3.1 请求来源与样本数

- **主数据集**：`logs/real_cand3_minbs5_workload.jsonl` 前 96 条 `stop` 样本，和 `run_proxy_ab.py` 的 `--count 96 --only-stop` 完全一致。
- 96 条合计 prompt 96,139 tokens、completion 30,623 tokens（服务端 usage；离线估算约 30.3k）。
- 快速筛选可先用 24 条；正式对比用 96 条；需要置信区间时重复 3 次。
- 不要混用 `baseline`/`real_configB` 的 37/44 条，否则 prompt 总 token 不同，无法和 WSL 归档对齐。

### 3.2 采样参数

- **可控主口径**：`temperature=0.0`、`top_p=1.0`、`top_k=1`、`max_tokens=1024`、`stream=true`、`stream_options.include_usage=true`。
- **复现真实客户端口径**：`sampling={}`（省略 `temperature`/`max_tokens`），只用于产品代表性运行，需明确标注“非贪心、非固定输出长度”。
- 如果测 ITL，服务端 `--stream-interval 1`；如果测吞吐，沿用 WSL 的 `--stream-interval 16` 也可以，但 ITL 只能叫 “chunk-ITL”。

### 3.3 流程

1. 冷启动服务，等 `/health` 200；预热 1 条完整 prompt，`max_tokens=64`，丢弃。
2. `POST /flush_cache`（SGLang）或新起进程（ninfer，若没有 flush 接口），确保 Radix/prefix cache 冷。
3. 16 个 worker 用 `ThreadPoolExecutor`/`asyncio` 同时提交全部 96 条，不人为 sleep；记录每条 `send/first_token/last_token/end` 的 monotonic 时间。
4. 重复 **3 次**，丢弃第 1 次，取后两次中位数；A/B 两组交替顺序，保持同一功耗窗口。
5. SGLang 参考：客户端 c=16、服务端 `max-running-requests=6`（即 6 个 active + 10 排队）。ninfer：`--max-concurrency 16` 真 16 路，同时补测 c=6、c=8、c=32，避免把 SGLang 的 c=16 结果直接当 ninfer 目标。

### 3.4 统计指标（建议固定定义）

| 指标 | 定义 / 公式 | 说明 |
|---|---|---|
| 聚合输出 tok/s | `Σ completion_tokens / wall_s`，wall=第一条发出→最后一条结束 | 对应 WSL `agg_decode_tok_s`，**含 prefill/排队** |
| 窗口 decode tok/s | `Σ completion_tokens / (max_i last_token_i − min_i first_token_i)` | 去掉首条 prefill 前的时间；需客户端 per-token 时间戳 |
| 单路 decode tok/s | 每条 `(ct_i − 1)/(last_i − first_i)`，取中位数/均值 | 不要用 `e2e_tok_s` 代替 |
| TTFT | `first_content_token_i − send_i`，报 P50/P95/Max | 流式首内容 token；不是首字节 |
| ITL | 每条相邻 token 间隔，报 P50/P95/Max；可汇总所有间隔或“每条 P95 的中位数” | 只有 `stream_interval=1` 才是真 token ITL |
| VRAM 峰值 | NVML `memory.used` 0.5–1 s 采样的最大值 | 同时记录 idle baseline |
| 功耗 | NVML `power.draw` 在测量窗口的均值/峰值；`J/token = 平均功率×wall/Σct` | 必须同功耗窗口比较 |
| PCIe RX | 均值 / P95 / 峰值 MB/s | paged experts 的关键瓶颈指标 |
| 队列/批大小 | SGLang `num_running_reqs`、`num_queue_reqs`；ninfer `decode_batch` 均值/最大 | 用来解释吞吐差异 |

### 3.5 噪声控制

- **丢弃首轮**：WSL/llama.cpp 都采用“第 0 轮预热丢弃，后 3 轮取中位”（例如 `e2e_n47_c11264_s0.json` 的 `steady_median_*` 就是丢掉 rep0 后对 rep1–3 取中位）。
- **同功耗窗口**：WSL 143 W 时 253.92 tok/s，157 W 时 296.63 tok/s，差 17%；A/B 必须背靠背，记录功耗，功率差 >5% 重跑。
- 关闭桌面/浏览器/下载；Windows 桌面空载可能占 1.3 GB VRAM（`docs/performance/field-reports.md:32-34`），WSL 空载仅 85 MiB，二者不可直接比峰值。
- 固定请求顺序、`max_tokens`、tokenizer/chat template、`flush_cache` 策略；记录 GPU 时钟/温度。
- 失败/超时/被截断请求要单独列出，不能静默丢弃；报告 `finish_reason` 分布。

---

## 4. 翻译质量评测建议

### 4.1 第一层：同权重引擎等价性（贪心 token 对比）

目标：证明 ninfer 的 HYV3 实现、kernel、batch 调度没有改变模型语义。

1. **Frontend 对齐**：用 96 条消息分别走 SGLang 和 ninfer 的 `apply_chat_template(tokenize=True, add_generation_prompt=True)`，比较输入 `input_ids` 是否逐 token 相同。
   必须复现 `chat_template.jinja` 的细节：默认 `reasoning_effort='no_think'`，会在 system prompt 后追加 `<｜reasoning_mode｜>reasoning_effort:no_think`；生成提示以 `<｜hy_Assistant｜>` 结束（`chat_template.jinja:74-76,106-109,220-231`）。特殊 token：BOS 120000、user 120006、assistant 120007、EOS 120025、pad 120002。
2. **权重对齐**：最理想是 ninfer 直接读同一份 `model.safetensors` 的 compressed-tensors `pack-quantized` 布局（`weight_packed I32` + `weight_scale BF16` + `weight_shape I64`）。如果 ninfer 只能读 `q4_g64_fp16` 或 GGUF，则这不再是“同权重”，只能算“跨量化+跨引擎”，必须分开报告。
3. **贪心生成**：`temperature=0`、`top_k=1`、`top_p=1`、`max_tokens=512/1024`、`stream=false`；同一 96 条 prompt、同一顺序、冷 prefix cache。
   两边都支持 `logprobs=true` / `top_logprobs=20`（SGLang `protocol.py:992-997`；ninfer `docs/serving.md:1565-1568`），因此可比较：
   - 生成 token 序列完全一致率；
   - 首个不一致位置；
   - top-1 token 一致率；
   - top-20 token 集合重叠率；
   - 每步 logprob 的 MAE / KL。

   验收建议：96 条全部 token-exact 才叫“引擎等价”；若 >99.9% 但少量分歧，定位到具体 layer/attention/MoE 实现；若差异大，先查 chat template、RoPE、QK-norm、router gate 精度和 BF16/FP16 计算。
4. **先做同引擎消融**：SGLang 内部 baseline vs 开 CUDA Graph vs 开 paged experts，三者贪心输出应完全一致；这是验证 paged experts/CUDA graph 不改变计算的最便宜方法（`DEPLOYMENT.md:66` 也声称补丁“计算结果与精度完全一致”，但没有留下 token 对比日志）。

### 4.2 第二层：跨量化质量（BLEU/chrF/COMET 或 LLM-judge）

1. **参考集**：
   - FLORES-200 devtest：建议 `eng_Latn→zho_Hans`、`jpn_Jpan→zho_Hans`、`zho_Hans→eng_Latn`、`eng_Latn→jpn_Jpan`，每方向 300–1012 条。
   - WMT24++ / OPUS-100 作为补充；WSL 里没有缓存，需要下载。
   - 领域集：从 `real_cand3_minbs5_workload.jsonl` 抽 50–100 条轻小说段落，人工翻译或由高质量参考模型生成参考；这是最接近实际业务的测试集。
2. **指标**：
   - **chrF++（主）**：对中文/日文比 BLEU 稳，`sacrebleu -m chrf --chrf-word-order 2 --tokenize zh`。
   - **COMET-22（主）**：`comet-score -s src -t hyp -r ref --model Unbabel/wmt22-comet-da`；无参考可用 `CometKiwi`。
   - **BLEU（辅）**：中文必须用 `--tokenize zh`；BLEU 对分词/标点敏感，不作为唯一指标。
   - **TER / 长度比 / 重复 n-gram / 术语命中率**：术语表可从 prompt 的 `source => target` 行解析，检查指定译名是否出现。
   - **LLM-judge**：A/B 随机顺序，rubric 固定为“准确性/完整性、流畅度、术语一致性、无增删”，3 次投票，报 win/tie/loss；30–50 条人工复核。
3. **统计**：
   - 每个方向、每个量化档位报告 mean ± 95% bootstrap CI；
   - 与 BF16 参考比 `ΔchrF/ΔCOMET`，与 W4A16 参考比“量化退化增量”；
   - 不能用单条样本或单次生成下结论；温度 0 只生成一次，但需固定 prompt/tokenizer。
4. **建议的量化对照**：
   - SGLang W4A16（参考实现）；
   - ninfer `q4_g64_fp16`（4.25 bpw，最接近 W4A16）；
   - ninfer `q5_g64_fp16` / `q6_g64_fp16`（质量/显存折中）；
   - 若使用 GGUF：Q4_K_M（4.5 bpw）、Q3_K_M、IQ2_S/IQ2_M 分别测，不要只报“4-bit”。
5. **重要细节**：参考 W4A16 的 `lm_head` 和 47 层 `router.gate` 均为 BF16（`config.json:110-158`，`recipe.yaml:5`）。ninfer 的转换 recipe 必须显式把这些设为 BF16/高精度，否则路由和输出头误差会污染质量对比。

### 4.3 WSL 已有/缺失的工具与数据

| 项目 | 状态 |
|---|---|
| `sacrebleu` | **未安装**；只出现在 llama.cpp OCR 测试 requirements |
| `unbabel-comet` / `COMET` | **未安装** |
| `jieba` / `opencc` / `bert_score` / `datasets` | **未安装** |
| FLORES-200 / OPUS-100 / WMT | **未缓存**；HF cache 只有 Kokoro-82M |
| 可用的领域文本 | `real_cand3_minbs5_workload.jsonl` 的 96 条 messages + 100 条 response_text；`baseline`/`real_configB` 的历史输出 |
| ninfer 自带 eval | `/mnt/d/ninfer/ninfer-all/eval` 是 evalscope 的 Qwen 评测框架（`requirements.txt` 只有 `evalscope[bfcl,ifbench,needle-haystack]`），**没有 Hy-MT3/翻译配置**，需要新增自定义数据集和 metric |

安装建议：在 Windows 上单独建 eval venv，避免污染 `sglang-env`：
`sacrebleu`、`unbabel-comet`、`jieba`、`opencc`、`datasets`；COMET 模型首次下载 `Unbabel/wmt22-comet-da`。

---

## 5. 参考实现与 ninfer 的差异

| 维度 | WSL SGLang 参考 | ninfer | 迁移含义 |
|---|---|---|---|
| 模型族 | `HYV3ForCausalLM`，GQA + 128 专家非 latent MoE | 全仓库未发现 `hy_v3`/`HYV3ForCausalLM`；最近的 `hy4_flash` 是 `HYV4FlashForCausalLM`，4-stream iHC、MLA、latent MoE 512 experts top-16，架构不同 | 需要新增 HYV3 模型族；`hy4_flash` 只能作为 Tencent MoE 家族的工程模板，不能直接复用 |
| 权重格式 | compressed-tensors W4A16 `pack-quantized`，group 128，BF16 scale，Marlin MoE | 原生 `q2/q4/q5/q6_g64_fp16`（4.25/5.25/6.25 bpw），或 GGUF block（Q4_K/Q5_K/Q6_K/IQ 系列）按字节读取 | 没有现成 W4A16 group128 reader；要么新增 compressed-tensors reader，要么 dequantize→q4_g64/GGUF，后者不是“同权重” |
| 专家驻留 | 每层 K 个 GPU slot，host store 持全部 128 专家，磁盘 tier 缓存；纯 LRU，按专家粒度换页 | `--expert-residency device/host/disk` + `--expert-cache-mib`；native MoE 是 per-expert cache + **whole-layer device bank**，带 routing profile、prompt 计数缩放、KV 页面 loan、`--expert-dma-share` CPU 分担 | K=106/11.29GiB 不能直接照搬；但“热专家容量决定吞吐、prefill 会冲刷 decode 工作集”可迁移；ninfer 的 cache 机制更复杂，需重新标定 |
| 批处理 | SGLang continuous batching，`max-running-requests=6`，`prefill-decode-interval=360`，chunk 6144，按 token 连续调度 | `max_concurrency=1..64`，FIFO，每个 decode round 只收 decode-ready 请求，**exact B、不 padding**；无抢占；prefill/decode 用 `--decode-rounds-per-prefill` 交替 | 296 tok/s、K=106、chunk 6144 都是 SGLang 参数；ninfer 要重新扫 c=1/2/4/8/16/64。ninfer >8 的 decode round 不走 CUDA Graph（`engine-architecture.md:648`），不能假设 16 路有图加速 |
| CUDA Graph | Decode full graph bs=[1..6]，0.18GB；Prefill graph 关闭 | Exact-B graph 仅 B≤8；更宽 ordinary decode 直接 launch kernels；Windows/WSL2 host/disk experts 默认可能关闭 graph，需要 `--cuda-graph`（`serving.md:2855-2856`） | SGLang 的 graph 收益不能线性外推；16 并发时 ninfer 可能没有 full graph，需实测 B=8 vs 16 |
| KV Cache | FP8 e4m3，12288 tokens，K/V 各 0.28GB；`max_total_num_tokens` 固定 | `--kv-dtype bf16/fp16/int8/fp8/rk*`，容量由 `--max-context`/`--kv-capacity` 规划（`serving.md:2802`） | 同权重/同质量对比应使用 `bf16`/`fp16` KV；FP8 KV 会额外改变输出，不要把“FP8 KV + W4A16”与“BF16 KV + q4_g64”混为一项 |
| 内存/OS | WSL2 headless，GPU idle 85 MiB，23 GiB RAM；host expert 15 GB；桌面占用几乎 0 | Windows WDDM：桌面可占 1.3 GB VRAM；pinned host memory 计入 GPU shared segment，默认受“约一半 Windows 内存”限制（`serving.md:2766`；`qwen3_5-model.md:239-240`） | Windows 实际可用 VRAM 约少 1–1.5 GB；参考配置的 K=106/KV=12288 可能需降到 K≈100–104 或 KV≈10–12K；`--expert-host-mib` 要显式设 |

### 5.1 可迁移的结论

1. **专家容量是第一阶变量**：WSL 从 K=88→100→106，系统输出 84.8→128.9→252.9 tok/s；K 不足时 PCIe 换页是主瓶颈（`TUNING_LOG.md:25-36,53-61`）。ninfer 应优先保证热专家 device cache 足够大，别先调小 KV。
2. **Prefill 会冲刷 decode 工作集**：SGLang 用 `prefill-decode-interval 360` + chunked prefill 保护 decode；ninfer 可用 `--decode-rounds-per-prefill`、`--expert-dma-share`、expert profile 达到类似效果。
3. **真实负载是 6–16 并发、约 1K prompt、约 300 输出 token**：不要用合成 4K/32K prompt 作为唯一基准；96 条真实样本是很好的固定集。
4. **KV 与专家缓存是零和**：WSL 24K KV 只允许 K=88，12K KV 允许 K=106/107；8K/9K KV 虽提高 K 但并发批下降，吞吐反而掉（`TUNING_LOG.md:159-160,183-184`）。ninfer 要在 `--max-context`/`--kv-capacity` 与 `--expert-cache-mib` 之间做同样权衡。
5. **不要用外部 wave 调度替代引擎队列**：`orchestrator_proxy.py` 六组全部负收益，external inflight 限制会让 Prefill 变小、running batch 变低（`TUNING_LOG.md:200-223`）。ninfer 应让自身 FIFO/批量调度填满，不要在网关层再做固定水位。
6. **测量必须同功耗窗口、重复取中位**：143 W vs 157 W 可差 17%；至少 3 次、丢首轮、报中位数/范围。

### 5.2 不可直接迁移的结论

1. **绝对 tok/s**：SGLang continuous batching + Paged Experts + Marlin 与 ninfer exact-B batched decode 是不同引擎；296.63 tok/s 不是 ninfer 的目标值。
2. **K=106、KV=12288、chunk=6144、interval=360、min-bs=2**：都是 SGLang 调度器/显存布局下的最优点，ninfer 参数名和含义不同。
3. **Paged Experts 的 per-expert LRU**：ninfer 是 per-expert cache + whole-layer bank + routing profile；SGLang 的 K 值和 `paged_experts_gather` 行为不能直接复现。
4. **W4A16 vs GGUF/q4_g64 的数值等价**：同一“4-bit”标签不代表同一误差；W4A16 group128 + BF16 scale 与 GGUF Q4_K（256 值 superblock）误差分布不同，必须按量化档位分别做质量评测。
5. **CUDA Graph 的 batch 上限**：SGLang 1..6 全图；ninfer 只有 B≤8 图，B=16/64 直接 launch kernels，性能曲线不同。
6. **WSL headless 的显存预算**：Windows 桌面/WDDM 会额外占用 1–1.5 GB，WSL 的 16,057 MiB 峰值不能直接当 Windows 可用预算。

---

## 6. 建议的最小落地顺序

1. **先补 HYV3 模型族**：实现 `HYV3ForCausalLM` 的 GQA、QK-RMSNorm、RoPE、dense layer0 + 47 层 MoE、sigmoid router + expert bias + `router_scaling_factor=2.826`；直接复用原 `chat_template.jinja` 和 tokenizer 特殊 token。
2. **确定权重路径**：优先给 ninfer 增加 compressed-tensors `pack-quantized` W4A16 reader（真正同权重）；否则先用 `q4_g64_fp16` 做工程验证，但质量/性能结论标注“跨量化”。
3. **先跑小规模正确性**：96 条 prompt 的 tokenization 必须与 SGLang 完全一致；再用 `logprobs` 做 greedy token 对比，先排除 frontend 错误。
4. **再跑 16 并发基准**：`c=8` 与 `c=16` 各 3 次，记录聚合/窗口/单路/TTFT/ITL/VRAM/功耗/PCIe；先找 ninfer 的 CUDA Graph 甜点（B≤8）。
5. **最后做质量**：FLORES-200 四方向 + 100 条领域集；chrF++/COMET 为主，BLEU 为辅，LLM-judge 做补充；所有输出、命令、模型 hash、随机种子归档。