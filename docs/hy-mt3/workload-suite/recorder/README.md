# recorder — NInfer 真实负载录制/回放工具

从早期 WSL `hymt3/recorder/` 复制并适配。Python 3.11；在仓库的 `.venv-hyv3` 下已验证
（`orjson`、`pynvml`、`aiohttp`）。所有脚本默认路径都相对本套件根目录；示例中的 `<repo>`
需替换为本机仓库根。真实翻译负载不随仓库分发，运行前请先按 [../data/README.md](../data/README.md) 准备。

| 脚本 | 用途 | 关键适配 |
|---|---|---|
| [`bench_throughput.py`](bench_throughput.py) | 回放真实翻译请求，统计吞吐/TTFT/逐请求时点 | 默认官方采样、模型别名 `hy-mt3-30b-a3b`、NInfer 指标增量、失败显式上报、可选 `--dump-per-request` |
| [`proxy.py`](proxy.py) | 透明 HTTP/SSE 录制代理（默认 `127.0.0.1:30000 -> 30001`） | Windows 默认日志目录、可选 usage 注入、每条记录 flush、记录更多采样字段 |
| [`sys_sampler.py`](sys_sampler.py) | 采样 GPU/系统/NInfer Prometheus 指标 | Win32 内存/提交内存、标准库 HTTP、功耗/温度/频率、`server_metrics` 保留完整指标名 |
| [`analyze.py`](analyze.py) | 离线汇总 `workload_*.jsonl` + `sys_metrics_*.jsonl` | 适配 `server_metrics`、NInfer 指标与 12 路调优建议；保留旧 SGLang 行解析 |
| [`kv_queue_observe.py`](kv_queue_observe.py) | 只读 KV 页口径 / 队列等待原因 / 时间线观测（离线回放或在线轮询） | 逐请求 `prompt_tokens/max_tokens/required_pages/reserved_pages/written_kv_tokens/peak_pages`、队列 episode、prefill/decode 时间线；有界缓冲，不改调度与引擎 |

## 直接运行示例

```powershell
$py = '<repo>\.venv-hyv3\Scripts\python.exe'
& $py -B -X utf8 recorder\bench_throughput.py --base-url http://127.0.0.1:30001 `
  --source data\workload_20261210.jsonl --count 24 --concurrency 12 --max-tokens 1024 `
  --metrics-url http://127.0.0.1:30001/metrics --dump-per-request runs\rows.json
```

`bench_throughput.py` 默认：`--temperature 0.7 --top-p 1.0 --top-k -1 --min-p 0.0
--repeat-penalty 1.0`。`--top-k -1` 映射为 NInfer 的 64；`--top-k` 也接受 0..64；`--repeat-penalty`
只接受 1.0（NInfer 没有重复惩罚控制）。`--temperature -1` 会省略温度字段让服务端默认值生效。
`--flush-cache` 只在服务端提供 `/flush_cache` 时执行；NInfer 返回 404/405 时打印警告并继续。

输出字段说明见根目录 [README.md](../README.md) 第 5 节。失败请求不会静默丢弃：`failed`/`errors`
会记录，脚本退出码为 1；`all_ok=false`。

## 环境变量

| 变量 | 脚本 | 默认 |
|---|---|---|
| `PROXY_HOST` | proxy | `127.0.0.1` |
| `PROXY_PORT` | proxy | `30000` |
| `UPSTREAM_URL` | proxy | `http://127.0.0.1:30001` |
| `WORKLOAD_LOG_DIR` | proxy/sys_sampler | 套件 `logs/`（launcher 会指向运行目录） |
| `RECORDER_INJECT_USAGE` | proxy | `0`；`1` 为流式请求注入 `stream_options.include_usage` |
| `METRICS_URL` | sys_sampler | `http://127.0.0.1:30001/metrics` |
| `SAMPLE_INTERVAL_SEC` | sys_sampler | `1.0` |
| `GPU_INDEX` | sys_sampler/bench | `0` |

`proxy.py` 的 `/_recorder/stats` 返回 `inflight`、`total_recorded`、`queue_size`、`dropped`、`upstream`、
`inject_usage`，便于确认录制代理已就绪。

## 分析

```powershell
& $py -B -X utf8 recorder\analyze.py --log-dir runs\serve-20261216-090000 --out runs\serve-20261216-090000\analysis.json
```

默认读取 `workload_*.jsonl` 与 `sys_metrics_*.jsonl`。`--model-dir` 可选（需要 `transformers`，仅用于
离线估算缺少的 token 数）；不影响 NInfer 指标汇总。

## KV 页与队列观测（只读）

`kv_queue_observe.py` 不改引擎、准入、FIFO 或 lease，只解析现有日志/指标或只读 GET：

- 离线回放已有运行目录（不启动服务、不用 GPU）：

```powershell
$py = '<repo>\.venv-hyv3\Scripts\python.exe'
& $py -B -X utf8 recorder\kv_queue_observe.py `
  --run-dir runs\live-20261216-085643 `
  --since 2026-12-16T09:08:44 --until 2026-12-16T09:11:01 `
  --out runs\kv_queue_report.json --print-summary
```

- 在线轮询（只调用 `/metrics`、`/stats`、`/v1/load`、`/slots` 只读端点，并可选 tail 服务日志；
  内存用有界 deque/固定上限字典，结束时汇总）：

```powershell
& $py -B -X utf8 recorder\kv_queue_observe.py --live `
  --base-url http://127.0.0.1:30001 --interval 0.5 --duration 300 `
  --service-log runs\serve-YYYYMMDD-HHMMSS\service.err `
  --workload runs\serve-YYYYMMDD-HHMMSS\workload_YYYYMMDD.jsonl `
  --samples-out runs\serve-YYYYMMDD-HHMMSS\observe_YYYYMMDD.jsonl `
  --out runs\serve-YYYYMMDD-HHMMSS\kv_queue_report.json
```

页口径按 HYV3 源码：`page_tokens=64`；`capacity=min(max_tokens, max_context-prompt+1)`；
`frontier=prompt+capacity-1`；`required_pages=ceil(frontier/64)`；
`reserved_pages/peak_pages` 是由完整 frontier 预留推导（引擎尚未暴露逐请求字段），
`written_kv_tokens=prompt+max(0,output-1)`。离线证据缺逐请求 `device_main_kv_lease_pages`，
用 `occupied_pages - written_pages_bounds` 给出 lease 区间；在线模式直接读 `/stats` 中的
`context_cache.occupancy.device_main_kv_lease_pages`。输出 JSON 的 `missing_engine_fields`
列出引擎侧仍需补齐的字段与源码位置（只列出，不实施）。

## 已知口径

- `chunk_gap_ms_*` 是 SSE 可见片段间隔；NInfer 的 chunk 可能合并 token，不是逐 token ITL。
- 旧 `agg_decode_tok_s` 实际是 `总 completion / wall`；`decode_window_tok_s` 与
  `metrics_delta.decode_tok_s` 分别给出客户端窗口口径和引擎解码执行口径。
- 录制代理只记录 `/v1/chat/completions`、`/v1/completions`、`/v1/responses`、`/generate` 的 POST。
