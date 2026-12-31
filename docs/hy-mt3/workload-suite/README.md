# HY-MT3-30B-A3B NInfer 真实任务性能测试套件

本目录把早期 WSL `hymt3` 的 SGLang 真实任务性能测试套件（`recorder/` + 翻译负载回放/录制工具）
适配到 NInfer HYV3 的 Windows 真实任务测试。

> 脱敏说明：本分支**不包含**真实翻译语料、录制请求原文或本机绝对路径；文档中的 `<repo>`、
> `<workspace>`、`<user-home>` 等为占位符，请按本机环境替换。真实负载需由使用者在 `data/` 下
> 自行准备（见 [data/README.md](data/README.md)）。

**状态口径（历史）**：`<repo>\docs\hy-mt3\plans\HY-MT3-30B-A3B-ninfer-Windows-性能调优改进计划.md`（第二轮，2026-12-15）是该套件的初始依据；**当前优化状态与验收口径以 `docs/hy-mt3/handoff.md` 和 `docs/hy-mt3/product/hyv3.md` 为准**。
运行点固定为：**12 路、20,480 上下文、31,232 token INT8 KV 池（488 页）、2,048 预填充分块、
每轮 1 次解码、设备常驻专家、关闭 thinking、关闭前缀留存、CUDA Graph**。

## 1. 官方采样参数的 NInfer 映射

HY-MT3 官方推荐参数：

```text
--temp 0.7 --top-p 1.0 --top-k -1 --min-p 0.0 --repeat-penalty 1.0
```

套件启动器、`configs/hyv3-real-12lane.ini` 和回放客户端都按以下方式显式设置：

| 官方参数 | NInfer 实际设置 | 说明 |
|---|---|---|
| `--temp 0.7` | `--temperature 0.7` | 同名语义 |
| `--top-p 1.0` | `--top-p 1.0` | 同名语义 |
| `--top-k -1` | `--top-k 64` | NInfer 采样器最多保留 64 个候选，且不接受负数；64 是最大/最宽候选集，也是 HYV3 为该模型注册的默认值。 |
| `--min-p 0.0` | `--min-p 0.0` | 同名语义 |
| `--repeat-penalty 1.0` | 不发送/不设置 | NInfer 没有重复惩罚控制；1.0 是中性无操作值。启动器只接受 1.0，其他值直接报错；`presence_penalty` / `frequency_penalty` 显式设为 0。 |

启动器会在服务就绪后用 `GET /props` 检查实际生效的默认采样参数（temperature、top_p、top_k、min_p、
presence_penalty、frequency_penalty），不一致就拒绝继续。回放客户端也会在每个请求里显式发送
`temperature/top_p/top_k/min_p`，所以即使服务端被手动改过，回放仍按官方口径执行。

另外，`configs/hyv3-real-12lane.ini` 设置了 `default-max-tokens = 1024`：这是调优计划对“客户端省略
`max_tokens` 的翻译服务”的推荐值。回放客户端本身仍显式发送 `max_tokens=1024`；显式大额请求不会被这个默认值封顶。

## 2. 环境与依赖

已验证路径：

- Python：`<repo>\.venv-hyv3\Scripts\python.exe`（3.11.18）
- 服务：`<repo>\build-hyv3-ab\apps\Release\ninfer-serve.exe`
  （该套件最初验证的 2026-12-16 构建，`hymt3` 分支提交 `6817827ae`；当前最佳与 SHA 见 `handoff.md`）
- 模型：`<repo>\models\hyv3\validated\Hy-MT3-30B-A3B-IQ2.ninfer`
- 配置：`configs\hyv3-real-12lane.ini`（本套件内）

依赖（`requirements.txt`）：

- `orjson`（bench 快速 JSON；缺失时自动退回标准库）
- `nvidia-ml-py`（提供 `pynvml`，bench/sampler 采集 GPU 指标；缺失时跳过 GPU 采样）
- `aiohttp`（仅录制代理需要；`ninfer-all/.venv-hyv3` 已补装）
- 可选 `transformers`（仅 `analyze.py --model-dir` 离线补 token 计数时使用）

Windows 上 `sys_sampler.py` 使用 Win32 `GlobalMemoryStatusEx` 读取内存/提交内存，不依赖 `/proc`。

## 3. 快速使用

所有路径均可用相对/绝对参数覆盖；脚本默认自动向上定位仓库根 `<repo>`，
也可用 `NINFER_ROOT` / `HYV3_PYTHON` 环境变量覆盖。

### 3.1 一键真实负载回放（推荐先验证）

```powershell
Set-Location '<repo>\docs\hy-mt3\workload-suite'
.\scripts\run_replay.ps1
```

等价于：

```powershell
& '<repo>\.venv-hyv3\Scripts\python.exe' -B -X utf8 `
  '<repo>\docs\hy-mt3\workload-suite\scripts\ninfer_suite.py' replay
```

默认行为：启动一个全新的 NInfer 服务（自动挑选空闲端口、服务日志写入本次运行目录），运行一次
预热，然后并发 12 回放 `data/workload_20261210.jsonl` 的前 24 条有效 `stop` 样本，显式
`max_tokens=1024`、官方采样参数，结束后停止服务。该数据文件不随仓库分发，请先按
[data/README.md](data/README.md) 放到 `data/`。

默认校验：完成 24/24 条、`failed=0`、`total_prompt_tokens=34499`；结束原因会原样打印，
`length` 会告警（官方采样下输出长度可变，是否截断需结合 `--max-tokens`/`--default-max-tokens` 判断）。
每次运行生成 `runs\replay-<时间戳>\`：

- `bench.json`：完整汇总（客户端时延/吞吐 + 服务端指标增量）
- `per_request.json`：逐请求 `ok`、`source_index`、TTFT/E2E、窗口解码率、token 数、finish_reason、chunk 间隔
- `before.metrics` / `after.metrics`：引擎 Prometheus 原始文本
- `server_info.json`：启动时的 `/props` 与 `/v1/models`（含当日采样参数）
- `service.log` / `service.err`、`bench.stdout.txt` / `bench.stderr.txt`、`session.json`

可调参数示例：

```powershell
.\scripts\run_replay.ps1 --count 100 --source data\real_cand3_minbs5_workload.jsonl --concurrency 12 --label real-100
.\scripts\run_replay.ps1 --count 2 --concurrency 2 --temperature 0 --label greedy-smoke
```

`--temperature 0` 仅用于和调优计划里的旧温度 0 对照；默认仍是官方 `0.7`。`--top-k -1` 会被
自动映射为 NInfer 的 64；`--top-k` 也可直接给 0..64。`--repeat-penalty` 只接受 1.0。
`--expected-prompt-tokens N` 可覆盖默认的 34,499 校验；非标准源/条数默认不做 token 总数校验。

### 3.2 真实客户端测试（带录制代理）

```powershell
Set-Location '<repo>\docs\hy-mt3\workload-suite'
.\scripts\start_with_recorder.ps1
```

启动后：

- 引擎：`http://127.0.0.1:30001`（`--port` 可改）
- 录制代理：`http://127.0.0.1:30000` → 引擎（`--proxy-port` 可改）
- **真实客户端请求地址请指向代理 `http://127.0.0.1:30000`**（与原 WSL 生产布局一致）
- 运行目录：`runs\serve-<时间戳>\`，其中 `workload_YYYYMMDD.jsonl` 为录制请求，
  `sys_metrics_YYYYMMDD.jsonl` 为系统/GPU/引擎指标，`session.json` 记录 PID/端口/参数

按 `Ctrl+C` 结束；或在另一终端：

```powershell
.\scripts\stop.ps1 --run-dir "<repo>\docs\hy-mt3\workload-suite\runs\serve-20261216-090000"
```

停止后自动执行分析，生成 `analysis.json`（`stop --no-analyze` 可跳过；也可随时手动运行）：

```powershell
.\scripts\analyze.ps1 --log-dir "D:\...\runs\serve-..."
```

注意：

- 真实客户端若发送 `sampling={}`（不传 temperature 等），会使用服务端已校验的官方默认值。
  若客户端自己发送了 `temperature/top_p/top_k/min_p`，会覆盖服务端默认值；请检查录制行里的 `sampling`。
- 代理默认**不改写**客户端请求。若客户端未请求 `stream_options.include_usage`，录制的 `usage` 可能为空；
  可加 `--inject-usage`（启动时）让代理为流式请求注入 `stream_options.include_usage`，客户端会多收到一个
  `choices` 为空、带 `usage` 的尾块。是否启用取决于真实客户端能否容忍这个尾块。
- 即使不注入 usage，`sys_metrics_*.jsonl` 里的引擎指标仍可给出总输出 token 与解码耗时；
  `analysis.json` 会报告 `records_without_usage`。
- 浏览器客户端（例如 OpenAI 兼容的翻译扩展）会先发 CORS 预检。NInfer 必须带 `--cors`；
  本套件默认启动参数和 `configs/hyv3-real-12lane.ini` 都已开启。缺少时 NInfer 对 `OPTIONS`
  返回 404 且没有 `Access-Control-*` 响应头，前端常只显示 `Connection error`，而服务端日志
  看起来完全没有请求。需要关闭时传 `--no-cors`。注意：`--cors` 是宽松 CORS，服务默认也没有
  API key，若再对外开放端口需自行评估访问控制。
- 需要局域网其他机器访问时传 `--host 0.0.0.0`（回显地址仍用 127.0.0.1 供本机检查）。

### 3.3 只启动服务

```powershell
.\scripts\start_ninfer.ps1                 # 引擎监听 30001，官方采样，12 路/31,232 池
.\scripts\start_ninfer.ps1 --port 30000    # 改端口
```

进程保持前台，日志在 `runs\serve-<时间戳>\`；`Ctrl+C` 或 `stop.ps1` 停止。
不加 `--record` 时不启动代理/采样器。

### 3.4 对已运行服务做回放

```powershell
.\scripts\bench.ps1 --base-url http://127.0.0.1:30000 --source data\workload_20261210.jsonl `
  --count 24 --concurrency 12 --max-tokens 1024 --metrics-url http://127.0.0.1:30001/metrics `
  --dump-per-request runs\manual.json
```

`bench_throughput.py` 默认使用官方采样参数；`--temp/--temperature` 可改（<0 表示不发送该字段），
`--top-k -1` 映射为 64，`--repeat-penalty` 只接受 1.0，`--flush-cache` 在 NInfer 无
`/flush_cache` 时会打印警告并继续（当前配置关闭前缀留存，本来也不需要 flush）。

### 3.5 A/B 配对性能对比（`abab.py`）

`scripts/abab.py` 用于同一真实负载上两个**显式指定**的 `ninfer-serve.exe` 的配对性能比较。
每对交替执行 A→B / B→A（第 1 对 A→B，第 2 对 B→A，依次交替），每次运行独立启动服务，
并在 `a1..bN` 子目录中保留该次运行的 `bench.json`、`per_request.json`、`service.log`、
`service.err`、`before.metrics`、`after.metrics` 与 `run.json`。结束时写 `summary.json` 和
`summary.md`：逐对 wall/decode/prefill 差、两臂 wall 与 decode 的 `ms/token`、completion token
差，以及配对差的中位数/均值/标准差和有效性判断。

必填参数是 `--server-a` 与 `--server-b`（两个 exe 的显式路径，不自动挑选）；`--source` 默认沿用
套件的真实负载。常用参数：`--count 100 --concurrency 12 --pairs 5 --temperature 0`。
`--max-tokens` 默认沿用套件的 1024。`--server-arg-a` / `--server-arg-b` 可重复，用于只给
指定臂追加服务端参数（每个值按 shell 规则拆分），例如
`--server-arg-b '--prefix-cache-mib 1'`；这样同一 exe 的前缀缓存特性也能做 CLI 对照，不依赖环境变量。
`--dry-run` 只打印每个配对的 server/bench 命令序列，不创建运行目录、不启动进程、不占用 GPU。

```powershell
& '<repo>\.venv-hyv3\Scripts\python.exe' -B -X utf8 `
  '<repo>\docs\hy-mt3\workload-suite\scripts\abab.py' `
  --server-a '<repo>\build-hyv3-ab\apps\Release\ninfer-serve-p1r1.exe' `
  --server-b '<repo>\build-hyv3-ab\apps\Release\<新产物>.exe' `
  --source '<repo>\docs\hy-mt3\workload-suite\data\real_cand3_minbs5_workload.jsonl' `
  --count 100 --concurrency 12 --pairs 5 --temperature 0 --label <标签>
```

**有效性口径**：两臂都必须 100% 完成（`failed=0` 且成功数等于 `count × pairs`），且所有请求的
`finish_reason` 都必须是 `stop`（`abab.py` 已把 `all_stop` 纳入不可用原因）；两臂
**completion token 总量差异 >1% 时结论不可用**。报告中的 decode/prefill 分别取
`bench.json` 的 `metrics_delta.counters["llamacpp:tokens_predicted_seconds_total"]` 与
`metrics_delta.counters["llamacpp:prompt_seconds_total"]`，缺失键直接报错，不写 `null`。所有
Δ 均为 B 相对 A（`(B/A-1)×100%`，负值表示 B 更快/更少）。`validity` 还会给出配对差样本标准
差 σ 与约 2σ 的检出下限；效应小于约 2σ 时只能记为“未证实”，不能当作性能差异。

## 4. 复制与改编清单

### 4.1 从 WSL `hymt3` 复制的内容

| 来源（原始 WSL `hymt3` 套件） | 本套件 | 状态 |
|---|---|---|
| `recorder/bench_throughput.py` | `recorder/bench_throughput.py` | 适配 NInfer：官方采样、模型别名、ninfer 指标、逐请求时点/窗口解码、失败显式上报 |
| `recorder/proxy.py` | `recorder/proxy.py` | 适配 Windows 默认路径/端口，新增可选 usage 注入、可选的 `repeat_penalty` 等采样字段记录、每条记录落盘 flush |
| `recorder/sys_sampler.py` | `recorder/sys_sampler.py` | 用标准库 HTTP + Win32 内存 API 替代 Linux `/proc`/`httpx`；增加功耗/温度/频率；解析 `ninfer:`/`llamacpp:` |
| `recorder/analyze.py` | `recorder/analyze.py` | 适配 NInfer 指标和高门槛建议，移除 SGLang K=88/RadixCache 旧建议 |
| `logs/workload_20261210.jsonl` | `data/workload_20261210.jsonl` | 36 行，24 条有效 `stop`；固定 24 条合计 34,499 prompt tokens（调优计划使用的同源集）；真实语料不随仓库分发 |
| `logs/workload_20261207.jsonl` | `data/workload_20261207.jsonl` | 77 行，61 条有效 `stop`；真实语料不随仓库分发 |
| `logs/real_cand3_minbs5_workload.jsonl` | `data/real_cand3_minbs5_workload.jsonl` | 110 行，100 条有效 `stop`（WSL 文档建议的 96/100 真实集）；真实语料不随仓库分发 |
| `scripts/recorder/start_with_recorder.sh` | `scripts/start_with_recorder.ps1` + `ninfer_suite.py serve --record` | 改写成 Windows/PowerShell + Python 进程管理 |
| 最新 `configs/hyv3-iq2-12lane.ini` + 调优计划 | `configs/hyv3-real-12lane.ini` | 固定 12 路/20K/31,232 池/2,048 块/轮次 1/INT8/设备专家；加官方采样与 default-max-tokens |

未复制：

- `recorder/orchestrator_proxy.py`：WSL 索引与参考文档明确标注“未接入生产”，且外部 wave 编排的
  六组实验全部负收益；适配它只会带来错误引导。
- `tools/quality_capture.py` / `quality/quality_set_50.jsonl`：属于质量门禁，不属于本次“真实任务
  性能测试套件”；如需做质量回归，可另行从 WSL 复制。

### 4.2 新增的启动/编排文件

- `scripts/ninfer_suite.py`：`serve` / `replay` / `stop` 子命令，负责启动最新构建、校验采样、
  写 session、回收子进程、调用分析。
- `scripts/abab.py`：两个显式 server 的交替配对 harness，逐 run 独立启动服务并输出
  `summary.json` / `summary.md`（含 completion token >1% 与 `all_stop` 的有效性判断、各 run 的功耗/显存/时钟遥测汇总）。
- `scripts/start_with_recorder.ps1`、`start_ninfer.ps1`、`run_replay.ps1`、`stop.ps1`、
  `bench.ps1`、`analyze.ps1`：PowerShell 薄包装，自动选择 `.venv-hyv3` Python。
- `configs/hyv3-real-12lane.ini`：本套件独立使用的运行配置。
- `requirements.txt`、本 README、`recorder/README.md`、`data/README.md`。

## 5. 指标口径

`bench.json` 保留原 SGLang 套件的兼容字段，同时补充精确时点：

| 字段 | 含义 |
|---|---|
| `count` / `attempted` / `failed` / `all_ok` | 成功数、发出数、失败数、是否全部成功；失败请求会进 `errors`，进程退出码为 1 |
| `finish_reasons` | 成功请求的结束原因计数（`stop` / `length` / ...） |
| `wall_s` | 从提交第一批到最后一个请求完成的墙钟时间（含队列/预填充） |
| `agg_decode_tok_s` | 旧套件字段名，实际是 `总 completion_tokens / wall_s`；不是纯解码速率 |
| `agg_total_tok_s` | `(总 prompt + 总 completion) / wall_s` |
| `decode_window_tok_s` | `总 completion / (最晚最后可见片段 - 最早首可见片段)`；`decode_window_s/tokens` 给出分母 |
| `per_req_decode_tok_s_avg/median` | 单请求 `(completion_tokens-1)/(最后可见片段-首可见片段)` 的均值/中位数 |
| `ttft_s_p50/p95/max` | 首个可见内容（含 reasoning，若存在）相对发送的时延 |
| `e2e_s_p50/p95` | 请求 E2E |
| `chunk_gap_ms_p50/p95` | 可见流片段的相邻间隔（注意 ninfer 的 chunk 可能合并 token；不是精确 token ITL） |
| `metrics_delta.decode_tok_s` | 引擎指标 `Δllamacpp:tokens_predicted_total / Δllamacpp:tokens_predicted_seconds_total`，只反映解码执行时间，通常高于客户端墙钟吞吐 |
| `metrics_delta.prefill_tok_s` | 引擎预填充速率 |
| `metrics_delta.counters/gauges` | 本次计时窗口的计数器增量与结束时仪表值（含 `ninfer:requests_*`、`ninfer:peak_*`、`llamacpp:kv_cache_tokens` 等） |

`sys_metrics_*.jsonl` / `analysis.json`：

- 采样间隔默认 1 s（`--sample-interval` 可调），写入 `vram_used_mib`、`gpu_util_pct`、`mem_util_pct`、
  `power_w`、`temperature_c`、`sm_clock_mhz`、`mem_clock_mhz`、`pcie_rx_mbs`、`pcie_tx_mbs`、
  `ram_avail_mib`、`ram_total_mib`、`commit_used_mib`、`commit_limit_mib`、`server_metrics`。
- `analysis.json` 的 `system` 会给出各指标 `_stats`、`server_counter_deltas`、
  `server_decode_tok_s`、`server_prefill_tok_s`、`ninfer:peak_active_requests`、
  `ninfer:peak_occupied_kv_pages`、`llamacpp:requests_deferred` 等。
- `recommendations` 会提示 `length` 截断、缺少 usage、峰值并发 >12、KV 页接近 488、准入排队、
  PCIe 高读取、提交内存 >95% 等；前缀留存为 0 会作为预期行为提示，不建议开启 SGLang 风格前缀缓存。

**不要把官方采样（temperature 0.7）的结果直接和调优计划里 temperature 0 的六对配对数逐位对比**：
采样会改变生成长度和随机轨迹；本套件默认按官方采样运行，`--temperature 0` 仅用于对照旧口径。

## 6. 本轮验证记录

验证环境：Windows 11 原生，RTX 5070 Ti 16 GB，CUDA 13.3，NInfer `build-hyv3-ab`（测试时构建；当前最佳见 `handoff.md`）。

1. **编译检查**：`bench_throughput.py`、`proxy.py`、`sys_sampler.py`、`analyze.py`、
   `ninfer_suite.py` 全部通过 `python -m py_compile`。
2. **官方采样 24 条真实回放**（`validation/replay-24-official/`）：
   - 命令：`scripts/ninfer_suite.py replay --count 24 --concurrency 12 --label real-24-official`
   - 结果：**24/24 `stop`，failed=0，prompt=34,499，completion=16,515，wall=28.745 s，
     `agg_decode_tok_s`=574.53 tok/s，`decode_window_tok_s`=577.5 tok/s，
     TTFT p95=2.14 s，E2E p95=16.83 s**。
   - 服务端指标：`Δllamacpp:tokens_predicted_total=16,491`，
     `Δllamacpp:tokens_predicted_seconds_total=24.115 s`，内部解码率 683.84 tok/s；
     `ninfer:requests_total` 增量 24；所有请求经 `/props` 校验为 `temperature=0.7,
     top_p=1.0, top_k=64, min_p=0.0, presence_penalty=0.0, frequency_penalty=0.0`。
   - 同一配置的上一轮官方采样回放为 28.18 s / 590.27 tok/s / completion 16,634，两轮均
     24/24 `stop`；差异来自官方采样的随机输出与运行波动，不能按固定输出比较。
   - 注意：这是官方采样下的一轮验证，不是调优计划里 temperature 0 的六对确认结果；
     输出长度/随机轨迹会不同，但调度与完成性正常。
3. **录制代理 + 系统采样 + 分析链路**（`validation/record-proxy-1req/`）：
   - 通过代理 `http://127.0.0.1:33000` 发送一条不带 `stream_options` 的真实样本请求（`max_tokens=64`），
     代理以 `--inject-usage` 启动；录制 JSONL 含 `usage.completion_tokens=64`、`prompt_tokens=753`、
     `injected_usage=true`；`sys_metrics_*.jsonl` 含 GPU 功耗/温度/频率、Windows commit/内存和
     `ninfer:`/`llamacpp:` 指标；`stop` 后成功生成 `analysis.json`。
   - 该条因测试上限 64 以 `length` 结束，分析器正确给出输出预算提示。
4. **PowerShell 包装**：在仓库内运行 `scripts/run_replay.ps1` 完成 2 条冒烟并以 0 退出；
   最终 24 条全量也由该包装脚本执行并以 0 退出。
5. **浏览器 CORS**：未带 `--cors` 时 `OPTIONS /v1/chat/completions` 预检返回 404；
   加入后代理与引擎均返回 204，并带 `Access-Control-Allow-Origin: *`、
   `Access-Control-Allow-Headers` 等响应头；`GET /v1/models` 也带 CORS 头。
   该问题会在客户端侧表现为 `openai-completions：Connection error`，同时代理的
   `total_recorded` 保持 0（与当前真实客户端现象一致）。

可复现的验证产物保存在 `validation/`（录制请求原文与真实语料已移除，日志中的本机路径已脱敏）；
`runs/` 留给后续真实测试使用。

## 7. 已知边界与未验证项

- NInfer 的 `top-k` 上限是 64，因此官方 `--top-k -1`（真正不限）只能映射到最宽的 64 候选集；
  这是当前引擎的采样器契约，不是本套件遗漏。官方 `--repeat-penalty 1.0` 是中性值，NInfer 不需要也无法
  表示其他重复惩罚。
- 回放工具按“突发提交全部 24 条 + 线程池补位”执行，不模拟 WSL 代理记录里的真实到达间隔、取消或长时间稳态；
  需要真实到达分布时请用 `start_with_recorder.ps1` + 真实客户端录制。
- 代理默认不注入 `include_usage`；注入会改变客户端收到的 SSE 尾块，需确认客户端兼容。
- 离线 `analyze.py --model-dir` 的 token 计数需要 `transformers`，当前 `.venv-hyv3` 未安装；
  常规路径用录制里的 `usage` 或引擎指标，不依赖它。
- `orchestrator_proxy.py` 与质量套件不在本次复制/适配范围内（原因见 4.1）。
- 本轮只验证了 24 条标准集与 1 条录制链路；未重跑 96/100 全集、单路、8 路、4K/20K、取消等回归；
  用户进行真实工作负载测试时可以覆盖。
