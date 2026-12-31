# HY-MT3-30B-A3B NInfer 测试汇总与 SGLang 对比（下一轮调优参考）

- 整理日期：2026-12-16
- 位置：`<workspace>\HY-MT3-30B-A3B-ninfer-测试汇总与SGLang对比-2026-12-16.md`
- 数据截至：NInfer 真实浏览器负载第二轮结束（2026-12-16 09:10:58）；SGLang 数据仅使用 WSL 工作区已有记录，本次没有重新启动或测试 SGLang。
- 范围：`<workspace>\hymt3-real-workload-suite` 的测试工具、两轮真实浏览器负载、24 条标准回放，以及同机 WSL SGLang 的已有性能数据。
- 本次任务没有修改 NInfer 源码、没有提交 commit，也没有改动 SGLang 部署目录或服务。

## 0. 一页结论

| 结论 | 证据 |
|---|---|
| NInfer 12 路运行点已完成真实浏览器负载验证：两轮共 361 条请求，169 + 168 条完整 `stop`，其余 12 + 12 条为用户主动结束时的取消，不是服务端错误。 | 第 4.2、4.3 节；`round1_summary.json`、`round2_summary.json` |
| 当前 NInfer 二进制在官方采样 24 条标准回放中：24/24 `stop`，墙钟 28.745 s，完成输出吞吐 574.53 tok/s，TTFT p95 2.14 s，E2E p95 16.83 s。 | `validation/replay-24-official/bench.json` |
| 现有 SGLang 同数据集 12 路记录：IQ2（2026-12-13）568.23 tok/s、墙钟 29.49 s；W4A16 历史记录 565.82–571.59 tok/s、墙钟 29.21–29.54 s。均为 24/24 `stop`。 | WSL Stage 7 部署报告、NInfer 调优计划 §2.3 |
| 温度 0、24 条、12 路的配对比较中，2026-12-15 的 NInfer B 臂为 576.0–590.5 tok/s，高于上述两组 SGLang；TTFT p95 2.09–2.14 s、E2E p95 16.66–16.99 s，也低于 SGLang。 | 第二轮调优记录；NInfer 调优计划 §2.3、`docs/hyv3.md` |
| 上述 B 臂结果来自二进制 SHA-256 `2D19D06F…`；当前套件使用的 `build-hyv3-ab` 二进制是 SHA-256 `EB2E218D…`（2026-12-16 07:55 重建）。两者没有证明为同一可执行文件；下一轮若引用 B 臂数值，必须先固定二进制身份或补一次当前二进制的温度 0 基线。 | 第 1.2 节 |
| 真实负载两轮的有效生成吞吐分别为 **550.8** 和 **618.5 tok/s**，差异主要来自负载形状：第二轮平均输出 478 token（第一轮 235），预填充占比由 32.6% 降到 23.6%。 | 第 4.2、4.3 节 |
| 真实负载第二轮 KV 页峰值 484/488（99%）；这里的页数是包含 full-frontier 预留的占用口径，不等同于已写入 KV token。当前 12 路 × 默认 1024 输出预算已经贴近 31,232 池上限；任何提高 `max_tokens`、上下文或并发的尝试都必须重新核算容量和准入。 | 第 4.2 节、调优计划 §5.2 |
| 目前没有与两轮真实浏览器负载匹配的 SGLang 运行记录；真实轮次与 SGLang 的 24 条固定回放不能直接混比。SGLang 现有可比数据全部是固定 24 条、温度 0 的回放。 | 第 5 节 |
| 下一轮调优应先冻结基线并补齐测量口径，再按调优计划推进预填充/解码内核；在当前证据下，最值得关注的是“真实到达率 + 较短输出”时的预填充干扰、首波 12 条同发造成的 TTFT 尾部，以及 full-frontier KV 预留对并发余量的限制。 | 第 6 节 |

## 1. 环境、版本与运行点

### 1.1 硬件与系统

| 项目 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Ti，16,303 MiB，驱动 621.47，功耗上限 279 W |
| NInfer 主机 | Windows 11 26300.10251（原生，不是 WSL） |
| NInfer 工具链 | Visual Studio 2022 Build Tools 17.14.45，CUDA 13.3.33，Release，`sm_120a` |
| SGLang 参考环境 | WSL2 `Ubuntu`，`<hymt3-workdir>`；SGLang 1.0.0，检出 `eec293d3`，含本地 IQ2/GGUF 补丁；FlashInfer 0.7.4 / torch 2.14.1+cu130 |
| 同卡条件 | 两侧都是同一块 RTX 5070 Ti；SGLang 在 WSL2 中运行，NInfer 在 Windows 原生运行。跨 OS 差异是明确存在的比较限制 |

### 1.2 NInfer 版本与二进制身份

| 项目 | 值 |
|---|---|
| 仓库 | `<workspace>\ninfer-all`，分支 `hymt3` |
| HEAD | `6817827ae7a0e6ac5bd80507e2355e2c48872768`（`perf(hyv3): add wide K/V decode and router tile-4 routes`） |
| 测试期间工作区 | 未修改源码；既有未提交项为 `AGENTS.md` 和 `.codebase-memory/` |
| 当前套件二进制 | `build-hyv3-ab\apps\Release\ninfer-serve.exe`，129,156,096 字节，修改时间 2026-12-16 07:55:34，SHA-256 `EB2E218D77C638AB0CCE72C9E79C4DEEBB9F9ECA9A4DEB3AD2D9C38A50B53587` |
| 当前二进制的版本横幅 | `ninfer-serve 2026-12-14.1+2026-12-14.1-16-gc11ae0d45-dirty (nvcc 13.3.33, 120a)`。横幅早于 HEAD，不能单独作为源码版本依据 |
| 2026-12-15 B 臂二进制 | `<workspace>\hyv3-tuning-20261215\run\kv-wide\ninfer-serve.exe`，129,155,584 字节，2026-12-15 18:30:52，SHA-256 `2D19D06F3612A139CC8E6B8BBA3749EE13F53AE3D1A9D17F50440D8AC73C13D7` |
| B 臂报告的说法 | 当时 `run/kv-wide/ninfer-serve.exe` 与 `build-hyv3-ab/.../ninfer-serve.exe` 相同；该结论对应 2026-12-15 的文件，不覆盖 2026-12-16 的重建 |
| 本次 24 条官方回放与两轮真实负载 | 使用当前 `EB2E218D…` 二进制 |
| 模型 | `<workspace>\ninfer-all\models\hyv3\validated\Hy-MT3-30B-A3B-IQ2.ninfer`；30,064,725,888 参数，词表 120,818，文件大小 13,078,707,712 字节 |

**使用纪律**：下一轮的 A/A 或 A/B 对照必须记录实际可执行文件 SHA-256。当前二进制、B 臂二进制和源码 HEAD 是三个不同标识；不能仅凭 `--version` 横幅或 `git HEAD` 认定性能数据属于同一构建。

### 1.3 当前运行点

套件配置：`<workspace>\hymt3-real-workload-suite\configs\hyv3-real-12lane.ini`

| 参数 | 值 |
|---|---|
| 最大并发 / 槽位 | 12 |
| 最大上下文 | 20,480 |
| KV 池 | 31,232 token，INT8，488 页；每页 64 token |
| 专家驻留 | 设备常驻 |
| 预填充分块 | 2,048 token（同时是单请求 chunk 和单趟总预算） |
| 每轮预填充前后的解码轮次 | `decode-rounds-per-prefill = 1` |
| 思考模式 | 关闭 |
| 前缀留存 | 关闭（NInfer HYV3 当前行为；工作负载 `cache 0`） |
| CUDA Graph | 开启 |
| 默认输出上限 | 1,024 token（客户端省略 `max_tokens` 时生效；显式更大的请求不被封顶） |
| 对外模型别名 | `hy-mt3-30b-a3b` |
| 端口 | 引擎 `127.0.0.1:30001`；录制代理 `127.0.0.1:30000` |
| CORS | 开启（浏览器客户端必需；`--cors`） |

NInfer 对官方采样的映射：

| 官方参数 | NInfer 实际值 | 说明 |
|---|---|---|
| `temperature=0.7` | `0.7` | 同名 |
| `top_p=1.0` | `1.0` | 同名 |
| `top_k=-1` | `64` | NInfer 采样器最多 64 个候选，不接受负数；64 是最大值兼 HYV3 默认值 |
| `min_p=0.0` | `0.0` | 同名 |
| `repeat_penalty=1.0` | 不发送 | 中性无操作；NInfer 没有重复惩罚控制，启动器只接受 1.0 |
| `presence_penalty` / `frequency_penalty` | 0.0 | 显式关闭 |

### 1.4 SGLang 参考数据的环境与版本

| 项目 | IQ2（最新生产数据） | W4A16（历史同卡数据） |
|---|---|---|
| 日期/来源 | 2026-12-13 Stage 7 部署报告及 `logs/prod_iq2_20261213/bench_c12.json` | NInfer 调优计划 §2.2–2.3 引用的历史 SGLang 记录 |
| 模型 | `gguf_iq2_sidecar/Hy-MT3-30B-A3B-IQ2.gguf`，SGLang 全 GPU IQ2 路径 | W4A16-Marlin，paged experts K=106 |
| SGLang 版本 | 1.0.0，检出 `eec293d3`，本地 IQ2/GGUF 补丁 | 1.0.0，生产 W4A16 栈 |
| KV | `fp8_e4m3`，24,576 token | `fp8_e4m3`，24,576 token |
| 并发 | `max_running_requests=12`，decode CUDA Graph 1..12 | 12 路 |
| 预填充 | chunk 2,048，`max_prefill_tokens=16384`，`schedule_conservativeness=0.7` | chunk 2,048，`max_prefill_tokens=16384`，schedule conservativeness 0.7（调优计划引用的 c12 配置；不是当前 `start_hymt3_sglang.sh` 早期脚本的 c6/6,144/interval 360 配置） |
| 路由检查 | `SGLANG_GGUF_CHECK_ROUTE_BOUNDS=0`（用户 2026-12-13 接受） | 不适用同一 IQ2 开关 |
| 质量例外 | 已接受：样本 `33657c80dab24bcf` 的 `#6` 写成 `#16`，1010 个标签中缺失 1 个/重复 1 个 | 有一条已接受的结构质量例外 |
| 服务状态 | 2026-12-13 06:26 按用户要求停止；本次没有重启 | 历史数据，不代表当前在线服务 |

### 1.5 可比性提醒

1. **操作系统不同**：NInfer 为 Windows 原生，SGLang 为 WSL2。因此跨引擎差值包含 OS 与驱动栈差异。
2. **KV 格式与池不同**：NInfer 为 INT8 KV / 31,232 token，SGLang 为 FP8 E4M3 / 24,576 token。
3. **准入规则不同**：NInfer 按 prompt + 完整 `max_tokens` frontier 预留，不能抢占；SGLang 按 `min(max_tokens, 1024) × new_token_ratio` 估计并支持回撤。这会直接影响 12 路能否同时驻留和排队行为。
4. **采样温度不同**：SGLang 的 24 条固定回放使用温度 0；NInfer 的 24 条官方验证和两轮真实负载使用官方温度 0.7。直接对比只能用 NInfer 的温度 0 B 臂数据，且仍需注意二进制差异。
5. **质量例外不同**：SGLang IQ2 数据在关闭路由边界检查并接受一条结构质量例外的条件下取得；SGLang W4A16 历史数据也有一条已接受的结构质量例外。NInfer 没有对应的已接受例外，但本次也没有对两轮真实负载做人工/COMET 语义质量评估。
6. **服务端流式粒度不同**：SGLang 启动脚本设置 `--stream-interval 16`；NInfer 的可见 chunk 粒度由引擎/协议决定。`itl_p95_ms` 或 `chunk_gap` 不能跨引擎当逐 token ITL 比较。
7. **测试形态不同**：SGLang 的 565.82–571.59 / 568.23 是固定 24 条回放；NInfer 两轮真实负载是浏览器实际到达、真实取消与真实会话。两组不能混为同一口径。

## 2. 测试工具、数据与测量口径

### 2.1 工具清单

套件位于 `<workspace>\hymt3-real-workload-suite`，由 WSL `hymt3/recorder/` 移植并适配 NInfer。Python 使用 `<workspace>\ninfer-all\.venv-hyv3\Scripts\python.exe`（3.11.18）。

| 工具 | 位置 | 用途与关键行为 |
|---|---|---|
| 固定回放客户端 | `recorder/bench_throughput.py` | 读取真实负载 JSONL，按 `max_tokens`、温度、并发发送；默认官方采样；记录 TTFT/E2E/chunk 间隔、完成原因、per-request 时点；支持 `--dump-per-request`；采集引擎 `/metrics` 增量；失败显式记入 `errors`，退出码非 0 |
| 录制代理 | `recorder/proxy.py` | 透明转发 `127.0.0.1:30000 → 30001`；记录真实浏览器请求的消息/采样/状态/aborted/finish_reason、到达时间、TTFT、E2E、可见 chunk 间隔、inflight/peak_inflight；每个请求 JSONL 落盘；可选 `--inject-usage` 注入 `stream_options.include_usage`（会多一个 usage 尾块，需客户端兼容） |
| 系统/引擎采样 | `recorder/sys_sampler.py` | 默认 1 s：GPU 利用率、功耗、温度、时钟、PCIe、VRAM；Windows 内存/提交内存；NInfer `/metrics` 原始指标（`ninfer:`、`llamacpp:`） |
| 离线分析 | `recorder/analyze.py` | 读取 `workload_*.jsonl` 与 `sys_metrics_*.jsonl`，输出负载/时延/系统统计和 NInfer 建议；其 `system` 平均值包含空闲样本，多轮混合时需按活跃窗口重算 |
| 编排/进程管理 | `scripts/ninfer_suite.py`，以及 `scripts/run_replay.ps1`、`start_with_recorder.ps1`、`start_ninfer.ps1`、`stop.ps1`、`bench.ps1`、`analyze.ps1` | 选择二进制/模型/配置、校验 `/props` 中实际采样默认值、启动引擎与代理/采样器、保存 `session.json`；`replay` 使用全新服务并自动停止；`serve --record` 服务真实客户端；`stop` 负责回收并可选分析 |
| 24 条验证归档 | `validation/replay-24-official/` | 2026-12-16 08:43–08:44 的官方采样验证，包含 `bench.json`、逐请求、前后 `/metrics`、服务日志；`validation/record-proxy-1req/` 是单请求代理链路验证 |
| 当前真实负载证据 | `runs/live-20261216-085643/` | 同一个服务会话中连续录制了两轮浏览器负载；包含 361 行录制、1 s 系统采样、引擎日志和 `round1_summary.json`、`round2_summary.json`、`analysis.json` |

测试工具的关键实现细节：

- `--properties`/`/props` 校验：启动器会检查 `temperature=0.7`、`top_p=1.0`、`top_k=64`、`min_p=0.0`、`presence_penalty=0.0`、`frequency_penalty=0.0` 等实际默认值；回放客户端也会在每个请求中显式发送采样字段，避免依赖服务端默认值。
- CORS：浏览器客户端会先发 `OPTIONS /v1/chat/completions`。没有 `--cors` 时 NInfer 返回 404 且无 `Access-Control-*` 头，前端只显示通用 `Connection error`，代理可能看起来完全没有请求。当前套件默认并显式传入 `--cors`；已实测 `OPTIONS` 返回 204、`Access-Control-Allow-Origin: *` 等响应头。
- 端口：真实客户端必须指向代理 `http://127.0.0.1:30000`，不能直连引擎；代理默认只监听 `127.0.0.1`，当前未做局域网暴露，防火墙由用户另行处理。
- 默认 `max_tokens`：配置的 `default-max-tokens=1024` 仅作用于客户端省略该字段的请求；显式更大的请求不会被这个默认值封顶。所有真实负载和 24 条回放均实际观测到 `max output 1,024`（服务端）或客户端显式 `max_tokens=1024`。
- 前缀留存：当前 NInfer 关闭；真实轮次检查到 `cache 0 (0.0%)`；固定 24 条本工作负载共同前缀约 74 token，本机此前的估算是最多节省约 4.27% 预填充 token，因此当前证据不支持开启前缀缓存，详见调优计划 §5.3。

### 2.2 负载数据集

| 数据集 | 位置 | 规模与用途 |
|---|---|---|
| 标准 24 条 | `data/workload_20261210.jsonl` | 36 行，其中 24 条有效 `stop`；输入合计 34,499 token；本套件及 SGLang 历史对比的共用数据集；NInfer 官方 24 条回放、B 臂六对确认均基于这 24 条 |
| 备份集 A | `data/workload_20261207.jsonl` | 77 行，61 条有效 `stop`；尚未由本套件回归 |
| 备份集 B | `data/real_cand3_minbs5_workload.jsonl` | 110 行，100 条有效 `stop`；输入合计 96,139 token；尚未由 NInfer 本轮回归 |
| 两轮真实浏览器负载 | `runs/live-20261216-085643/workload_20261216.jsonl` | 第一轮 181 条、第二轮 180 条；均为真实客户端通过代理发送；客户端没有请求 usage，`sampling={}`，由服务端官方默认生效 |
| SGLang 原始真实负载 | WSL `<hymt3-workdir>/logs/` 下的 `workload_20261210.jsonl` 等 | 上面的 24/61/100 条数据均从该工作区复制；SGLang 的 24 条固定回放也使用同一数据 |

真实负载字段中，`ts_iso`、`arrival_gap_ms`、`peak_inflight`、`ttft_ms`、`e2e_ms`、`itl_p95_ms`、`finish_reason`、`aborted`、`status` 和 `sampling` 可用于客户端侧分析；代理记录了响应/消息但未对每个请求写入 usage。第二次运行时的 `ts_iso` 是到达时间，而 JSONL 的落盘顺序按完成顺序，不是严格时间顺序；分析时只按时间排序，不能把文件行号当作请求序号。

### 2.3 指标口径

| 指标 | 定义 | 注意 |
|---|---|---|
| `wall_s` / 本文“墙钟” | 第一批请求到达至最后一个请求结束（含队列、预填充、取消请求的结束） | 不同工具取法略不同；本文值由逐请求 `ts_iso`/`e2e_ms` 重新计算，不直接沿用旧工具的四舍五入值 |
| `agg_decode_tok_s` / 完成输出吞吐 | `Σ completion_tokens / wall_s` | 名称是历史兼容字段，**不是纯 decode 速度**；包含预填充和排队。NInfer 和 SGLang 旧套件同口径 |
| 有效生成吞吐 | `服务端 Δtokens_predicted_total / wall_s` | 含取消请求已经生成的 token；与“完成输出”只差取消样本；不是纯 decode |
| 引擎内部 decode / prefill | `Δtokens_predicted_total / Δtokens_predicted_seconds_total`，以及 `Δprompt_tokens_total / Δprompt_seconds_total` | 只反映引擎执行该阶段的时间，不含排队/空闲；不可与客户端墙钟吞吐混用 |
| TTFT | 发出请求到第一个包含可见内容（含 reasoning，若存在）的 SSE chunk | 不是首字节；真实负载与固定回放都由客户端/代理的可见内容时点计算 |
| E2E | 发出请求到流结束/请求结束 | 包含预填充、排队、生成；固定回放的 `wall` 与逐请求 E2E 是不同统计单位 |
| `chunk_gap` / `itl_p95_ms` | 相邻可见内容 chunk 的间隔 | NInfer 的 chunk 可能合并多个 token；SGLang 的 `--stream-interval 16` 会改变 chunk 粒度，不能跨引擎比较 |
| KV 页（`peak_occupied_kv_pages` / `kv_cache_usage_ratio`） | 当前分配/预留的 KV 页及其峰值；页大小 64 token | NInfer 按 prompt + 完整 `max_tokens` frontier 预留，因此页数包含未来输出预算；不等同于已写 KV token |
| active KV token | 已在该时刻活跃的 KV token 数（`active_kv_tokens` / `peak_active_kv_tokens`） | 与“页占用”不是同一口径，也不能直接相减推出碎片 |
| 队列 / 拒绝 | `requests_deferred`/`requests_processing` 和 `requests_rejected_total` 等 | 取消请求可能与引擎失败计数重叠；真实两轮的 12 条取消由用户主动发起，不能当作服务端拒绝 |

固定回放的引擎统计以回放前后 `/metrics` 计数器增量为准；真实负载以 `sys_metrics` 的活跃窗口采样和引擎日志为主。两轮真实负载的引擎请求号连续（第一轮 `req#1–181`，第二轮 `req#182–361`），所以第二轮按 `req# >181` 筛选。

## 3. 测试方法

### 3.1 24 条固定回放与官方采样验证

**NInfer 当前二进制，官方采样（`validation/replay-24-official/`）：**

1. 使用当前 `build-hyv3-ab` 二进制和 `configs/hyv3-real-12lane.ini` 启动全新服务；配置为 12 路/20K/31,232 INT8 池/2,048 chunk/每轮 1 次解码/设备专家/无 thinking/关闭前缀留存/CUDA Graph。
2. `scripts/ninfer_suite.py replay --count 24 --concurrency 12 --label real-24-official`：从 `data/workload_20261210.jsonl` 取 24 条有效 `stop` 样本，显式 `max_tokens=1024`；先发一条 `max_tokens=64` 的热身（不计入统计），再并发 12 发送 24 条；默认官方采样（温度 0.7、top_p 1、top_k 64、min_p 0、penalty 0、repeat penalty 1.0 中性）。
3. 计时从提交第一批到全部完成；逐条记录 TTFT/E2E、chunk 间隔和结束原因；回放前后读取引擎 `/metrics`、`/props`；24/24 `stop` 为完成性检查，`length` 会告警。
4. 24 条回放的样本总量固定校验 prompt=34,499；失败/拒绝会让脚本显式报告并非零退出。当前验证 `errors` 为空。

**NInfer 温度 0 B 臂（2026-12-15 第二轮调优确认）：**

- 使用 `hyv3-tuning-20261215/run/tools/replay.py` 和封存二进制，在相同 24 条、12 路、`max_tokens=1024`、`--max-context 20480 --kv-capacity 31232 --kv-dtype int8 --prefill-chunk 2048 --decode-rounds-per-prefill 1 --no-thinking` 条件下，温度 0，无前缀缓存。
- B 臂与 A 臂按 `BA/BA/AB/BA/AB/AB` 六对执行，每对独立启动服务；结果以整批墙钟和 completion-token 吞吐统计，不以单请求样本推断。
- 该协议只对 B 臂（`2D19D06F…`）负责；当前 `EB2E218D…` 二进制的温度 0 结果尚未单独归档。

**SGLang 已有 24 条数据：**

- IQ2 生产数据（2026-12-13）：`bench_throughput.py --source logs/workload_20261210.jsonl --count 24 --concurrency 12` 体系，`max_tokens=1024`、温度 0、24 条 stop；SGLang 配置见 §1.4；`bench_c12.json` 记录 24/24 `stop`、0 OOM、`cache_hit_pct=0`。这是当前部署的一次回放记录。
- W4A16 历史数据：同一 24 条、12 路、温度 0、`max_running_requests=12`、24,576 池、FP8 KV；取自调优计划 §2.3 的历史表。其 SGLang 配置和路由/质量条件见 §1.4。
- 这两个 SGLang 数据都不是浏览器真实到达模式，也不是官方 0.7 采样；不能在未经说明的情况下与 NInfer 真实两轮直接比较。

### 3.2 真实浏览器负载与轮次切分

1. 用 `scripts/start_with_recorder.ps1` 启动引擎（`30001`）和录制代理（`30000`）；代理和引擎都启用 CORS。
2. 浏览器翻译客户端把 OpenAI 兼容地址设置为 `http://127.0.0.1:30000`，模型别名 `hy-mt3-30b-a3b`。客户端未传采样字段，服务端官方默认生效；未传 `max_tokens`，服务端默认 1,024。
3. 两轮之间不重启服务：第一轮 2026-12-16 08:59:04–09:00:18，第二轮 09:08:44–09:10:58。两轮之间约 8 分钟空闲；录制 JSONL 持续追加，系统采样也持续运行。
4. 两轮末尾各有 12 条请求被用户主动取消（12 是客户端在途并发数）；引擎记录 `cancelled`/HTTP 499。第一轮 12 条均为传输层直接取消；第二轮 7 条在取消前已有引擎 `done(cancelled)` 输出、5 条只在传输层取消。这些取消不计为服务端错误，但为完整统计仍保留取消计数及已生成 token。
5. 由于客户端没有请求 usage，真实轮次没有逐请求 `usage`；完成请求的 prompt/output 从引擎 `done` 日志按 `req#` 汇总，取消部分通过服务端计数器差与日志补齐。`analysis.json` 的 169/181 提示对应第一轮的 12 条取消，不是 HTTP /服务端错误。
6. 两轮按请求时间切分：第一轮 181 条，第二轮 180 条；第二轮引擎号 `req#182–361`。第一轮/第二轮分别用 `round1_summary.json`、`round2_summary.json`。

**轮次统计的分母约定：**

- “完成输出吞吐”只计完整 `stop` 的完成输出，分母是首请求到达至最后请求结束的墙钟；取消请求不进入分子。
- “有效生成吞吐”分子包含取消请求已经生成的 token，分母同上；它衡量服务端实际产出的算力，但不代表用户拿到的完整译文。
- “首波 12 条”按到达时间最早 12 条；“稳态”排除首波 12 条并只取完成请求。这样可以把“开波同时提交”与“稳定到达”区分开。

### 3.3 活跃窗口与资源统计

- 活跃窗口起点：第一条请求的 `ts_iso`；终点：最后一条请求结束或最后一次取消，取较晚者。GPU/功耗/温度只统计位于该开区间内的 1 s 采样，不含启动空闲、两轮之间空闲和运行尾部空闲。
- 基线/结束采样：取第一条到达之前最近的一个采样作为计数器基线；取最后一次取消之后第一个采样作为结束，用 `server_metrics` 计数器增量计算服务端总生成量、prefill/decode 时间和内部速率。
- 采样中 `ninfer:peak_*` / `llamacpp:*` 指标是服务端当前窗口/峰值口径；本文资源数字均来自对应轮次的活跃窗口，不复用包含空闲的全量 `analysis.json` 平均值。
- 真实轮次的 GPU 功耗/温度读取 NVML；空载 GPU 功耗不计入平均，最大值为活跃窗口采样最大值。

### 3.4 SGLang 对照方法

- 仅使用 WSL 工作区已有数据。IQ2 使用 2026-12-13 Stage 7 部署报告与 `logs/prod_iq2_20261213/bench_c12.json`；W4A16 使用 NInfer 调优计划 §2.2–2.3 及 `docs/hyv3.md` 中引用的历史同卡 SGLang 记录。
- 直接比较只取“同一 24 条数据、12 并发、温度 0、`max_tokens=1024`”这一组：NInfer B 臂（`2D19D06F…`）对 SGLang IQ2 / W4A16。比较指标为 completion-token 吞吐、墙钟、TTFT p95、E2E p95 和结束完整性。
- 不把 NInfer 官方 0.7 采样、两轮真实负载与 SGLang 温度 0 / 固定 24 条的数值做等级比较；只把它们作为各自工作负载下的生产观察。
- 不把 SGLang 早期优化（Stage 1/2）前或旧 W4A16 的 paged-experts/6 活动槽数据当作当前基线；这些数据在 §5.4 单列说明原因。

## 4. 测试结果

### 4.1 NInfer 当前二进制：官方采样 24 条固定回放

证据：`validation/replay-24-official/bench.json` 和 `session.json`；二进制 `EB2E218D…`；官方采样；模型 `Hy-MT3-30B-A3B-IQ2.ninfer`。

| 指标 | 结果 |
|---|---:|
| 请求 / 完成 | 24 / 24，全部 `stop` |
| 输入 / 输出 token | 34,499 / 16,515 |
| 墙钟 | 28.745 s |
| 完成输出吞吐（completion / wall） | **574.53 tok/s** |
| 总 token 吞吐（prompt+completion / wall） | 1,774.70 tok/s |
| 客户端窗口 decode 吞吐 | 577.50 tok/s |
| 引擎内部 decode 速度 | 683.84 tok/s |
| 引擎内部 prefill 速度 | 7,504.23 tok/s |
| 引擎 prefill / decode 时间 | 4.597 s / 24.115 s（合计约 28.71 s） |
| TTFT p50 / p95 / max | 0.92 s / 2.14 s / 2.51 s |
| E2E p50 / p95 | 13.61 s / 16.83 s |
| 可见 chunk 间隔 p50 / p95 | 14.63 ms / 15.63 ms |
| 峰值活跃请求 / 峰值 KV 页 | 12 / 488（满池 488 页） |
| 峰值活跃 KV token | 24,271 |
| 峰值 VRAM / 功耗 | 15,017 MiB；平均 238.3 W，最大 273.9 W |
| 质量/错误 | 无失败、无拒绝；24/24 `stop`；未做本轮语义质量评估 |

说明：

- 488 页是“full-frontier 预留”口径的峰值，包含 12 路输入和未生成的输出预算；实际活跃 KV token 峰值为 24,271。两者不能当作同一数量。
- 该轮是**单次**官方采样回放；工具文档记录的同一配置上一轮官方回放为 28.18 s / 590.27 tok/s / completion 16,634，说明官方采样存在运行波动，不能把单轮值当作固定输出比较。
- 该轮不能与温度 0 的 B 臂或 SGLang 数值直接逐字节比较；它说明当前二进制的完成性和官方采样下的表现位于 B 臂数值附近。

### 4.2 NInfer 两轮真实浏览器负载

#### 请求与吞吐

| 指标 | 第一轮 | 第二轮 |
|---|---:|---:|
| 时间窗 | 2026-12-16 08:59:04.696–09:00:18.156 | 2026-12-16 09:08:44.406–09:10:58.697 |
| 墙钟 | 73.46 s | 134.29 s |
| 录制请求 | 181 | 180 |
| 完成 / 用户取消 | 169 / 12 | 168 / 12 |
| 状态 | 代理记录全部 HTTP 200；取消 12 条 `aborted=true` | 同左 |
| 完成结束原因 | 169 `stop` | 168 `stop` |
| 平均 prompt / output（完成） | 804.0 / 235.1 token | 1,200.7 / 477.8 token |
| 完成输入 / 完成输出 token | 135,869 / 39,735 | 201,713 / 80,277 |
| 服务端总输入 / 总生成 token（含取消） | 145,623 / 40,459 | 216,884 / 83,056 |
| 取消请求已产生 token（估算/日志） | 9,754 prompt / 724 output | 15,171 prompt / 2,779 output |
| 完成输出吞吐 | **540.90 tok/s** | **597.78 tok/s** |
| 有效生成吞吐 | **550.76 tok/s** | **618.48 tok/s** |
| 到达率 / 完成率 | 2.46 / 2.30 req/s | 1.34 / 1.25 req/s |
| 引擎内部 decode | 817.69 tok/s | 809.73 tok/s |
| 引擎内部 prefill | 6,072.61 tok/s | 6,844.63 tok/s |
| prefill / decode 时间 | 23.98 s / 49.48 s | 31.69 s / 102.57 s |
| prefill 占忙碌时间 | 32.6% | 23.6% |
| 完成输出 max | 365 token | 852 token |
| 成功/失败/拒绝 | 169 完成；12 用户取消；0 拒绝 | 168 完成；12 用户取消；0 拒绝 |

#### 延迟与资源

| 指标 | 第一轮 | 第二轮 |
|---|---:|---:|
| TTFT p50 / p95（完成请求） | 147.15 / 1,015.87 ms | 196.98 / 783.74 ms |
| TTFT max | 1,599.02 ms | 1,907.70 ms |
| 首波 12 条 TTFT p95 | 1,459.83 ms | 1,674.54 ms |
| 去除首波后的 TTFT p95 | 275.57 ms | 381.32 ms |
| E2E p50 / p95 / max（完成） | 5.09 / 6.58 / 7.77 s | 9.62 / 13.72 / 17.10 s |
| 可见 chunk 间隔 p95（各请求 p95 的中位/外层 p95） | 16.39 ms / 121.5 ms | 15.56 ms / 16.12 ms |
| GPU 利用率（活跃采样均值 / p95） | 98.3% / 99% | 98.7% / 99% |
| 功耗均值 / 峰值 | 246.87 / 261.76 W | 254.90 / 276.25 W |
| 最高温度 | 70°C | 73°C |
| VRAM 峰值 | 15,053 MiB | 15,053 MiB |
| KV 页峰值 | 370 / 488（75.8%） | 484 / 488（99.2%） |
| KV 使用率 p95 / 峰值 | 0.74 / 0.76 | 0.97 / 0.99 |
| 峰值活跃 KV token | 13,097 | 23,346 |
| 处理中请求（`llamacpp:requests_processing`）峰值 / 均值 | 12 / 11.81 | 12 / 11.86 |
| 准入队列峰值 | 2 | 3 |
| 活跃窗口采样数 | 73 | 134 |

说明：

- 第一轮到达与结束时点来自逐请求 `ts_iso` 的最早/最晚；最后一轮的引擎取消时间为 09:00:18.185。第二轮首条到达时间为 09:08:44.406（按时间排序后），末条请求结束 09:10:58.697，最后取消 09:10:58.715。
- 两轮都使用官方采样、客户端 `sampling={}`、服务端默认 1024 输出上限。所有请求的引擎 `max output=1,024`，完成请求没有 `length`，没有 thinking 文本；第一轮完成输出 13–365 token，第二轮 22–852 token。
- 第一轮的首波 12 条 TTFT p95 约 1.46 s，去首波后 p95 约 276 ms；第二轮第一批同样是最早 12 条，首波 p95 约 1.67 s，去首波后 p95 约 381 ms，且稳态中有一条 1.856 s 的离群 TTFT。首波同发是整体 p95 尾部的主要来源之一。
- 流式 chunk 间隔第一轮显著更差（外层 p95 121.5 ms），第二轮接近 16 ms。第一轮的预填充占比更高（32.6% vs 23.6%），且到达更密、输出更短；第二轮输出更长、解码占比更高。两轮只有各一次，不能据此单独断定因果关系，但这与“预填充干扰解码流”方向一致，值得作为下一轮固定到达率试验的变量。
- 第二轮 KV 页峰值 484/488，KV 使用率 p95 0.97、峰值 0.99；准入队列峰值 3、拒绝 0。第一轮 KV 页峰值 370/488。两轮的实际活跃 KV token 峰值分别为 13,097 和 23,346，说明页占用口径和实际已写 KV 截然不同。第二轮的长 prompt（平均 1,201 token，最大 1,903）几乎吃掉了 12 路 full-frontier 预留的池上限。
- 第二轮取消请求中有 7 条在取消时已有引擎 `done(cancelled)` 输出，5 条只在传输层取消；服务端 `requests_total` 增量为 175（含这 7 条），`requests_failed_total` 增量为 5，客户端 `aborted` 为 12。所有 12 条均为用户主动结束；这不是服务端错误、拒绝或 OOM。

### 4.3 从两轮真实负载得到的结论

1. **12 路运行点能够支撑真实浏览器翻译负载**：两轮服务端均无拒绝、无 OOM、无引擎恢复；完成请求全部 `stop`；活跃窗口内 GPU 利用率约 98%–99%，引擎 prefill+decode 时间基本覆盖整个窗口（第一轮 73.46 s 忙碌/73.46 s 窗口，第二轮 134.26 s/134.31 s）。
2. **有效吞吐受负载形状影响很大**：第二轮平均输出从 235 提高到 478、预填充占比从 32.6% 降到 23.6%，有效生成吞吐从 550.8 提高到 618.5 tok/s；这不是同一负载上的“优化收益”，而是工作负载变化。
3. **首波同发是 TTFT 尾部的主因**：去首波后两轮 TTFT p95 分别 276 ms/381 ms；首波 12 条同时填充则达到 1.46 s/1.67 s。下一轮若要改善用户体验，应把“首波冷突发”和“稳定到达”分开验收。
4. **KV 容量已到当前运行点的边界**：第二轮/KV 页峰值 99%，这是 full-frontier 预留的结果；当前 12 路 × 1,024 输出预算在平均 prompt 1,201–1,437 时已接近池上限。不能据此直接外推 12 路 + 2,048/4,096 输出或更长 prompt。
5. **当前证据没有 SGLang 的真实浏览器对照**：SGLang 的现有数据是固定 24 条回放（温度 0）；本节的真实负载数字只用于 NInfer 自身的基线和回归，不与 SGLang 数字做等级比较。

## 5. SGLang 已有数据与对比

### 5.1 可用的 SGLang 记录

| 记录 | 数据来源 | 口径与条件 | 结果 |
|---|---|---|---|
| SGLang IQ2，2026-12-13 生产部署 c12 | WSL `reports/stage7/stage7_deploy_report_2026-12-13.md` §2.4；`logs/prod_iq2_20261213/bench_c12.json` | IQ2 GGUF、SGLang 1.0.0 `eec293d3` + 本地补丁；FP8 E4M3 KV、24,576 token；`max_running_requests=12`；chunk 2,048；`SGLANG_GGUF_CHECK_ROUTE_BOUNDS=0`；24 条固定回放、温度 0、`max_tokens=1024`、c12；已接受质量例外 | **568.23 tok/s**，wall **29.49 s**，completion 16,757，TTFT p50/p95 1.24/2.38 s，E2E p50/p95 14.33/17.24 s，24/24 stop，0 OOM，VRAM 峰值 15,498 MiB，功耗均值/峰值 257.8/279.5 W，cache_hit 0% |
| SGLang W4A16，12 路历史数据 | NInfer 调优计划 §2.2–2.3；`docs/hyv3.md` 的对照表 | W4A16-Marlin 生产栈；FP8 E4M3 KV、24,576 token；12 路；24 条固定回放、温度 0；历史配置按调优计划的 c12 对照（不是当前 `start_hymt3_sglang.sh` 早期的 c6/12,288 配置）；已接受结构质量例外 | **565.82–571.59 tok/s**，wall **29.21–29.54 s**，completion 16,698–16,771，TTFT p95 2.36–2.54 s，E2E p95 16.92–17.38 s，24/24 stop |
| SGLang W4A16，8 路历史数据 | NInfer 调优计划 §2.3、`docs/hyv3.md` 对照表 | 同一 24 条、客户端 c8，服务端上限 12；24,576 池；温度 0 | 401.98 tok/s，wall 41.73 s，TTFT p95 1.72 s；只用于并发缩放参考 |

注意：`start_hymt3_sglang.sh` 在 WSL 当前文件里仍是较早的 W4A16 参数（`max_running_requests=6`、12,288 池、chunk 6,144、prefill-decode interval 360）。NInfer 调优计划中用于对照的 W4A16 12 路数据来自后来 c12/24,576/2,048 配置的历史记录。不要把这两个 W4A16 版本混用；本文主对照以 IQ2 生产 c12 记录为准，W4A16 只作历史参照。

### 5.2 温度 0、同 24 条、12 路直接对比

| 指标 | NInfer B 臂 temp0 | SGLang IQ2 c12（2026-12-13） | SGLang W4A16 c12（历史） |
|---|---:|---:|---:|
| 完成输出吞吐（completion / wall） | **576.0–590.5 tok/s** | **568.23 tok/s** | **565.82–571.59 tok/s** |
| 墙钟 | **27.985–28.758 s** | 29.49 s | 29.21–29.54 s |
| TTFT p95 | **2.09–2.14 s** | 2.38 s | 2.36–2.54 s |
| E2E p95 | **16.66–16.99 s** | 17.24 s | 16.92–17.38 s |
| 输出 token | 约 16.5K（由速率×墙钟推算的 16.5K 量级） | 16,757 | 16,698–16,771 |
| 完成性 | 24/24 stop（六对） | 24/24 stop | 24/24 stop |
| 峰值 KV 页 / 池 | 483/488 页（B 臂报告） | 24,576 token 池，FP8 | 24,576 token 池，FP8 |
| 参考二进制/版本 | `2D19D06F…` | SGLang 1.0.0 + IQ2 补丁 | SGLang 1.0.0 + W4A16 栈 |
| 采样 / 客户端 | 温度 0；24 条；c12；`max_tokens=1024` | 温度 0；24 条；c12；`max_tokens=1024` | 温度 0；24 条；c12；`max_tokens=1024` |

按表内数值计算（仅代表这组固定 24 条、温度 0 的结果）：

- 对 SGLang IQ2：NInfer B 臂的 completion-token 吞吐高 **约 1.4%–3.9%**；墙钟短 **约 2.5%–5.1%**；TTFT p95 低 **约 0.24–0.29 s**；E2E p95 低 **约 0.25–0.58 s**。
- 对 SGLang W4A16 历史范围：NInfer B 臂的吞吐范围为 576.0–590.5，整体高于 565.82–571.59；墙钟、TTFT p95、E2E p95 也整体低于该区间。
- NInfer B 臂输出比 SGLang IQ2 的 16,757 token 略少（约 16.5K）；比较使用 completion token / wall，可部分消除生成长度差异，但不能完全消除输出内容和结束位置差异。

**当前 NInfer 二进制的官方采样值（574.53 tok/s，墙钟 28.745 s）** 不能进这张表的温度 0 对照行。它说明当前 `EB2E218D…` 二进制在官方采样下表现正常；与 SGLang 的 568.23 相差约 1.1%，但温度、二进制和运行批次都不同，不能作为“当前二进制已稳定超过 SGLang”的证据。

### 5.3 证据强度与限制

| 限制 | 影响 |
|---|---|
| NInfer B 臂使用 `2D19D06F…`，当前套件使用 `EB2E218D…` | B 臂对 SGLang 的 ±1–4% 差值不能自动归到当前二进制；下一轮必须固定当前二进制或重跑温度 0 24 条基线 |
| SGLang IQ2 是单次 c12 固定回放，SGLang W4A16 是历史区间；NInfer B 是六对配对 | 不同运行的方差、配对数量和测试日期不同；1%–4% 的差值接近单机运行波动，应把它当参考而非统计显著结论 |
| 温度 0 与官方 0.7 不同 | 官方采样的输出长度和吞吐不能用 SGLang 温度 0 数据直接判定；若验收必须按生产采样，需要同温度 SGLang 对照 |
| WSL2 与 Windows 原生 | 跨 OS 差异包含调度/驱动栈，不全是引擎内核差异 |
| KV 格式/容量/准入不同 | NInfer 31,232 INT8 KV 与 full-frontier 预留；SGLang 24,576 FP8 KV + 可回撤估计；两侧可用并发与排队不同 |
| SGLang 质量例外与 route-bound 检查关闭 | IQ2 数据不适用于“完整质量/运行时检查全开”的严格对等比较；NInfer 也没有对应例外，但本次未做语义质量对照 |
| 流式粒度不同 | SGLang `--stream-interval 16`，NInfer chunk 可合并 token；不比较 chunk/ITL |
| 没有真实浏览器到达模式的 SGLang 记录 | 两轮真实负载的 550.8/618.5 tok/s 不能与 SGLang 固定 24 条直接比较，也不能用此证明真实负载下谁更快 |

### 5.4 为什么不使用其他 SGLang 历史数字

WSL 工作区还有更早的数据，但不能作为下一轮基线：

- `GGUF_IQ2_PERF_OPT.md` §5 的“优化前 SGLang IQ2 真实负载”是 24 stop / 12 aborted、墙钟 111.24 s、145.93 tok/s、TTFT 均值 16.19 s；早于 Stage 1/2/7 的 IQ2 内核与调度优化，不能代表当前 SGLang。
- 同文档 §4 的 Stage 2 winner c12 为 388.97 tok/s、墙钟 43.05 s、TTFT 均值 2.29 s；后续 Stage 7 生产 c12 已达到 568.23 tok/s、29.49 s。两者之间已有多次内核/图/调度变更，不能混用。
- 96 条、客户端 c16、服务端 `max_running_requests=6` 的历史数据（例如 253.92 tok/s）与当前 c12/12 路不是同一并发合同；不要与 24 条 c12 对照。
- 2026-12-08 的 W4A16 部署说明是早期 c6/12,288 参数；NInfer 调优计划中的 W4A16 12 路对照是后续 c12/24,576 配置。引用时必须带配置和时间。

## 6. 下一轮调优建议

### 6.1 先做 P0：锁定基线，补齐对照

1. **固定可执行文件和构建来源**：记录 `build-hyv3-ab\apps\Release\ninfer-serve.exe` 的 SHA-256（当前 `EB2E218D…`），确认下一轮要比较的 A/B 都是从这个文件或明确重建且哈希一致的文件启动。不要再用 `--version` 横幅或 HEAD 代替 SHA-256。
2. **补当前二进制的温度 0、24 条、12 路基线**：B 臂的 576.0–590.5 是 `2D19D06F…` 的结果；下一轮开始前，用当前二进制跑一次或成对跑一次 `--temperature 0 --count 24 --concurrency 12`，确认是否与 B 臂处于同一水平。若准备做 A/B，保留这个当前二进制为 A 基线。
3. **固定报告口径**：每轮使用独立的 run 目录（或明确记录轮次边界）；不要像本次一样把两轮写入同一 `workload_20261216.jsonl` 后再按时间切分。保留原始 per-request JSONL、引擎日志、前后 `/metrics`。
4. **保留官方采样验证**：每轮改动后至少跑一次官方 0.7 的 24 条验证，确认 24/24 `stop`、无拒绝/OOM、无意外截断；正式性能结论使用预先冻结的指标和配对协议。

### 6.2 流量/能力约束：不要在没有依据时提高输出上限或并发

- 当前运行点的完整 frontier 预留是按 `max_tokens=1024` 设计的。真实第二轮平均 prompt 1,201、最大 1,903，KV 页峰值 484/488；24 条官方回放也达到 488/488。此时 12 路已经占满池；`max_tokens` 提高到 2,048/4,096 或 prompt 更长时，预期先出现排队或有效并发下降，甚至拒绝/更长 TTFT。
- 对翻译网关继续推荐：在客户端省略 `max_tokens` 时使用服务端 `default-max-tokens=1024`；不要透传 4,096 等通用默认值。若业务必须支持更大的输出，需要把输出预算、KV 池、并发与准入失败语义一起重新设计，并为“无法扩展时以 length 结束还是重排队”定义合同。
- 当前证据不足以支持提高 16 路；调优计划显示 12 路已是带宽/利用率平台。当前 GPU 峰值功耗已接近 279 W（第二轮 276.25 W），继续增加并发也没有余量证据。
- 如果下一轮仍看到队列、长 TTFT 或拒绝，先记录“所需页/已写/已预留/可用页”与队首等待原因，再判断是否值得做有界 KV lease growth；不要直接改 FIFO 或静默缩短输出。

### 6.3 性能方向：按“真实负载形状”分别验证预填充和解码

当前证据支持两个不同瓶颈面，下一轮应分别做固定负载试验，而不是只看一个混合基准：

| 证据 | 更可能受益的方向 | 对应调优计划 |
|---|---|---|
| 第一轮到达间隔短、平均输出 235 token、预填充占忙碌时间 32.6%，chunk 间隔外层 p95 121.5 ms；首波 12 条同发 TTFT p95 约 1.46 s | 预填充内核/首字延迟；尤其是路由投影和预填充专家计算；改善预填充对解码流的干扰 | P1b：预填充路由（已做 tile4 后的剩余工作）、P2：预填充矩阵专家/共享专家等，见计划 §4.3、§4.4 |
| 第二轮平均输出 478 token、解码占忙碌时间 76.4%，内部 decode 约 810 tok/s，24 条官方回放至少 574.53 tok/s（当前二进制） | 解码专家乘积、K/V 投影、图内固定开销；目标是保持/扩大相对 SGLang 的小幅优势，同时降低 E2E | P1a：IQ2_S 等 decode 专家内核；P2 的 Q8_0 K/V、共享专家/BF16 词表头，见计划 §4.2、§4.4 |
| 第二轮 99% KV 页占用但拒绝 0；12 路 average prompt 已到 1.2K；真实 SGLang 对照只有固定 24 条 | 先解决容量/准入的可观测性，再考虑增长输出预算；不要用更大的 `max_tokens` 去看“纯内核收益” | 计划 §5.2；历史兼容计划的输出预算/lease growth 方向 |

补充判断：

- 预填充和解码阶段的本机内核分解已经由调优计划给出（解码 IQ2_S 约占解码核时 24.36%，三种专家解码合计约 45%；预填充路由投影约占 14%，预填充专家矩阵约 48.7%；见计划 §3）。这些是下一次内核试验的优先级依据，但优化后必须用同负载无探针服务结果确认，不要用核时占比直接推算端到端百分比。
- 流式平滑度不能仅靠第一轮两轮对比归因：第二轮 chunk p95 只有 16 ms，第一轮 121.5 ms；可能的变量包括到达率、预填充占比、输出长度和请求并发。若英语流式体验重要，下一轮应固定到达间隔做两档（例如 24 条密集重放 vs 真实到达重放）并记录预填充/解码时间线与 chunk 间隙；现有的 `--decode-rounds-per-prefill 1` 先保持不变，除非有同负载对照支持调整。
- 首波 12 条同发是用户侧行为。若下一轮目标是改善“打开页面/开始翻译”的体感，可以先做客户端错峰提交或预填充优先的对照试验，同时检查是否牺牲总完成时间；不要把它与服务器稳态吞吐混为一个指标。

### 6.4 测试与观测改进

1. **usage**：真实客户端不请求 usage，因此 token 口径依赖引擎日志。下一轮如果客户端能容忍末尾多一个空 choices + usage 块，可在录制启动时加 `--inject-usage`；否则继续以引擎日志/计数器回填，并在报告中明确“逐请求 token 非客户端 usage”。在决定前先用单个真实客户端验证兼容性。
2. **取消与完成分开**：保留 `aborted`、取消时已生成 token、`done(cancelled)` 与传输层 cancel 的区别；分析吞吐时同时报告“完成输出”和“含取消生成”，不要把取消当服务端失败。
3. **资源口径**：在报告里同时保留 allocated+reserved 页、实际写入 KV、活跃请求/队列、GPU 利用率/功耗/温度/VRAM，以及窗口起止和采样次数；不要用空闲期平均值替代活跃窗口。
4. **完整覆盖面**：本轮未重跑 8 路官方采样、96/100 条全集、4K/20K、BF16 KV、host/disk 专家、长时间真实会话和多客户端；NInfer 的前端、排队/取消/预算测试也未在本轮执行。下一轮若改默认，按调优计划 §6 扩到相应边界。
5. **SGLang 官方采样对照**：现有 SGLang 数据全部是温度 0。如果上线验收需要“同时用官方 0.7 采样与 SGLang 比”，需要另跑同温度、同客户端、同 24 条（或同真实录制）的 SGLang；当前文档不应代替这一步。

### 6.5 建议的验收门槛（沿用调优计划）

- **配对确认**：改变默认路径时使用独立六对，预先安排 3 对 AB + 3 对 BA；主指标预先冻结。当前计划建议“六对主指标均改善、任务速率中位至少 +2% 或 TTFT p95 至少下降 5%”才考虑切换默认；本文 B 臂相对 SGLang 的差值不自动满足 NInfer 内部候选的切换门槛，C++ 路径改动仍需自己的配对对照。
- **保护其他场景**：1/8/12 路主项任务速率中位回退不超过 1%，TTFT/E2E p95 中位回退不超过 5%；不得以 OOM、拒绝、截断、隐式降档或性能依赖池缩减换取增益。
- **资源和完成性**：24/24 `stop`、无失败/拒绝/engine recovery/KV lease cut、无 OOM；记录峰值 KV 页、实际 KV、VRAM、功耗和温度。
- **质量**：如果修改数值路径，按调优计划 §6.2 做 8 条固定集、真实 24 条和长文 50 条；本次真实两轮没有做语义质量裁定，不能将其结果当成质量通过。

## 7. 复现入口与证据索引

### 7.1 复现命令

以下命令在 NInfer 服务空闲时串行执行；每次回放会启动全新服务。若当前服务仍在运行，先按 `scripts/stop.ps1 --run-dir <当前运行目录>` 停止，或使用不同的空闲端口。

```powershell
Set-Location -LiteralPath '<workspace>\hymt3-real-workload-suite'

# 官方采样、24 条、12 路；全新服务，结束后自动停止
.\scripts\run_replay.ps1 --count 24 --concurrency 12 --label real-24-official

# 温度 0 的同口径基线（下一轮补当前二进制的 2D19 对照）
.\scripts\run_replay.ps1 --count 24 --concurrency 12 --temperature 0 --label real-24-temp0

# 真实浏览器录制：客户端指向 http://127.0.0.1:30000
.\scripts\start_with_recorder.ps1
# 若客户端能容忍 usage 尾块，可改为：
# .\scripts\start_with_recorder.ps1 --inject-usage

# 手动分析某个运行目录
.\scripts\analyze.ps1 --log-dir "<workspace>\hymt3-real-workload-suite\runs\live-20261216-085643"
```

真实客户端应使用 `http://127.0.0.1:30000`，模型别名 `hy-mt3-30b-a3b`。保持监听 `127.0.0.1`；如要局域网访问再单独评估端口暴露、CORS 和鉴权，这些不在本轮范围内。

### 7.2 关键证据

- 套件说明：`<workspace>\hymt3-real-workload-suite\README.md`
- 运行点配置：`<workspace>\hymt3-real-workload-suite\configs\hyv3-real-12lane.ini`
- 工具说明：`<workspace>\hymt3-real-workload-suite\recorder\README.md`
- 官方采样 24 条回放：`<workspace>\hymt3-real-workload-suite\validation\replay-24-official\bench.json`（原始逐请求在 `per_request.json`）
- 真实两轮数据：`<workspace>\hymt3-real-workload-suite\runs\live-20261216-085643\`
  - 请求记录：`workload_20261216.jsonl`（两轮 361 行）
  - 系统采样：`sys_metrics_20261216.jsonl`
  - 引擎日志：`service.err`
  - 第一轮汇总：`round1_summary.json`（`round_summary.json` 同内容）
  - 第二轮汇总：`round2_summary.json`
  - 通用分析器输出：`analysis.json`（第一轮时点生成，system 字段包含空闲期，不能直接替代活跃窗口统计）
- NInfer 调优计划与记录：
  - `<workspace>\HY-MT3-30B-A3B-ninfer-Windows-性能调优改进计划.md`
  - `<workspace>\hyv3-tuning-20261215\run\reports\HY-MT3-Windows-tuning-round2-2026-12-15.md`
  - `<workspace>\ninfer-all\docs\hyv3.md`
- SGLang WSL 工作区：
  - `<wsl-home>\hymt3\reports\stage7\stage7_deploy_report_2026-12-13.md`
  - `<wsl-hymt3-logs>\prod_iq2_20261213\bench_c12.json`
  - `<wsl-home>\hymt3\docs\performance\GGUF_IQ2_PERF_OPT.md`
  - `<wsl-home>\hymt3\docs\tuning\TUNING_LOG.md`
  - `<wsl-home>\hymt3\scripts\start\start_hymt3_iq2_gguf.sh`
  - `<wsl-home>\hymt3\recorder\bench_throughput.py`

### 7.3 版本记录

- 2026-12-16：初版；汇总工具/方法、两轮真实负载、24 条官方回放、NInfer B 臂与 WSL SGLang 已有 c12/IQ2 数据，并区分二进制身份、温度、KV 口径和未验证项。
