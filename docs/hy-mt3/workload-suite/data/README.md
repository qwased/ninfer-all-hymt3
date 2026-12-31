# data — 真实翻译负载（不随仓库分发）

本目录用于放置使用者自行准备的真实翻译负载 JSONL；公开仓库**不包含**任何真实语料或录制请求原文。
原私有工作区中的录制文件已从此分支移除。

每条记录一行 JSON，至少包含 `messages`（system + user 两段）；回放只读取 `messages`。可保留或提供
`status`、`aborted`、`finish_reason`、`sampling` 等旧字段，但回放客户端会显式发送官方采样参数与
`max_tokens=1024`，不依赖这些字段。

建议的本地文件名（均可用 `--source` 覆盖）：

| 文件 | 说明 |
|---|---|
| `workload_20261210.jsonl` | 默认集；原 24 条真实轻小说日译中回放，固定 24 条 prompt 合计约 34,499 tokens（含模板） |
| `workload_20261207.jsonl` | 早期真实录制集 |
| `real_cand3_minbs5_workload.jsonl` | 较大真实集（常用 96/100 条） |

回放时默认按“HTTP 200、未中止、有 messages、finish_reason==stop”过滤；`bench_throughput.py`
的 `--only-stop` 控制最后一项，`ninfer_suite.py replay` 默认开启，`--allow-non-stop` 可关闭。

> 注意：真实翻译请求可能包含受版权保护的原文、术语表和用户数据。请勿将这些文件提交到公开仓库或重新分发。
