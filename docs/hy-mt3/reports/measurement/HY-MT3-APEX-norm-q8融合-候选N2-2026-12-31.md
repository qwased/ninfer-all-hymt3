# HY-MT3-APEX N2：D=2048 norm→q8_1 融合测量报告（2026-12-31）

**结论：Go，已采用。** 在 RTX 5070 Ti（16 GB、Windows、CUDA 13.3.33、`sm_120a`）上，N2 对
Compact 8 路配对墙钟中位 −0.598%（5/5 胜，2σ=0.219%），IQ2 12 路中位 −0.232%（5/5 胜，
2σ=0.261%），无稳定退化。基线 A 为已采用的 N1 封存 `ninfer-serve-n1-freeze-20261231-09cc6ee1.exe`
（SHA-256 `09cc6ee14721436bcc1c776cb15bce2a00b3c8c1efd004085b86db4b56f1c6f6`），候选 B 为
`ninfer-serve-n2-freeze-20261231-d444a960.exe`（SHA-256
`d444a960fcfe5dc9f3dbb8a3234d8a7c9ca1656bec4d678e8aa101d100224187`）。

## 1. 改动范围

- `src/ops/kernel/rmsnorm.cuh`：`rmsnorm_d2048_bf16x2_kernel<Epilogue, Weight, Quantize>` 增加
  `gguf::Q8Sink`，通过 `RmsQ8Pairs<2>` 一次写入两个 pair 的 q8 块，保持 512 线程 CTA、FP32 gain、
  单 FP32 归约和 BF16 round-to-nearest-even；q8 编码读取的正是存入 BF16 输出的值，方法学与既有
  `rmsnorm_quantize` 路由一致。
- `src/ops/launcher/rmsnorm.cu`、`src/ops/wrapper/rmsnorm.cpp`、`include/ninfer/ops/rmsnorm.h`：
  `q8_route()` 开放 D=2048 plain，`rmsnorm_quantize_supported()` 在 FP32 gain D=2048 plain 上返回真；
  其他 FP32-gain 形状仍拒绝。
- `include/ninfer/ops/linear.h`、`src/ops/linear/linear.cpp`：`linear_together()` 增加可选
  `vector_input`；仅当某个 GGUF 组内全部产品都命名同一非 None 的 `gguf_vector_input` 形式时才转发，
  避免混合形式误用。
- `src/models/hyv3/{program.cpp,experts.h,experts.cpp}`：
  - `Scratch` 新增 `norm_q8` 区域，大小 `vector_activation_bytes(2048, sequences)`（IQ2 27,648 B，
    Compact 18,432 B）。
  - input norm：当 `t <= sequences` 且 Q/K/V 的 `gguf_vector_input` 形式非 None 且一致、norm 路由受支持时，
    `rmsnorm_quantize` 同时写 BF16 norm 与 q8，并把 q8 传给 `linear_together`；因此 Compact 解码
    T<=8、IQ2 T<=8 走融合，T=9..12 的特殊 `GgufColumnsAlone` 分支保持原路径。
  - FFN norm：MoE 层在 `t <= min(sequences,16)` 且路由受支持时融合 q8 供 `Experts::run` 向量路径复用
    （两制品）；Compact shared/dense GGUF gate/up 在形式为 Planar 时复用同一 q8。IQ2 的 BF16 shared
    不消费 q8，但 routed 仍复用；router 仍读取 BF16 norm。prefill/matrix（t>16 或形式不匹配）不产出 q8。
  - `Experts::run` 增加默认 `nullptr` 的 `quantized_input`；非空时跳过自身
    `quantize_vector_activation`，直接使用调用方的平面 q8 激活。
- 未改 `third_party/`、量化格式、舍入或数学；报告编写时未创建 git commit（验收后已提交）。

## 2. Op 逐字节/oracle 与冷 L2 计时

独立探针 `tests/models/hyv3/norm_q8_probe.{h,cu}`（`NINFER_HYV3_NORM_Q8_PROBE=1`）在两制品上均
`PASS`；日志：`docs/hy-mt3/data/probe-20261230-norm-q8/{compact.log,iq2.log}`。T=1..12 全部
`out_diffs=0 q8_diffs=0 host_q8_diffs=0`：融合 BF16 输出与 `rmsnorm` 逐字节一致，融合 q8 与
`gguf::quantize_vector_activation` 及独立 host q8 编码逐字节一致。测试输入含全 +0 行、全 -0 行、
零块+离群值 3000 行、混合 ±0 块；独立 FP64 RMSNorm oracle 全部 max_ulp=0（T=1/2 全零行
rel_l2=0；异常行 T=3..6 rel_l2 2.552e-3/2.100e-3/1.964e-3/1.886e-3，T=7..12 1.835e-3～1.733e-3，
均低于 BF16 存储上界 2^-8）。

冷 L2、25 轮 AB/BA（`rmsnorm + quantize_vector` 两核 vs 融合一核，事件计时）：

| T | Compact p50 | Compact p90 | Compact min..max | Compact 胜 | IQ2 p50 | IQ2 p90 | IQ2 min..max | IQ2 胜 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | -46.9% | -31.4% | -68.5..-26.7% | 25/25 | -45.0% | -33.0% | -64.9..-21.7% | 25/25 |
| 2 | -39.4% | -22.0% | -62.9..-13.9% | 25/25 | -37.6% | -22.6% | -61.5..+1.6% | 24/25 |
| 3 | -37.8% | -26.6% | -51.7..-5.6% | 25/25 | -40.7% | -23.8% | -56.4..-15.0% | 25/25 |
| 4 | -46.4% | -36.1% | -61.4..-30.3% | 25/25 | -41.3% | -30.5% | -57.1..-14.8% | 25/25 |
| 5 | -39.7% | -31.0% | -56.5..-13.3% | 25/25 | -35.9% | -28.6% | -67.0..-25.7% | 25/25 |
| 6 | -40.9% | -27.9% | -59.5..-20.9% | 25/25 | -41.3% | -29.2% | -72.4..-14.1% | 25/25 |
| 7 | -39.1% | -27.2% | -57.3..-14.3% | 25/25 | -49.5% | -32.4% | -61.3..-11.4% | 25/25 |
| 8 | -48.8% | -36.8% | -73.3..-34.0% | 25/25 | -45.9% | -31.1% | -64.9..-27.6% | 25/25 |
| 9 | -52.7% | -36.2% | -66.1..-20.8% | 25/25 | -41.4% | -27.8% | -56.3..-16.1% | 25/25 |
| 10 | -49.2% | -38.9% | -64.4..-24.8% | 25/25 | -40.2% | -31.9% | -56.2..-27.7% | 25/25 |
| 11 | -44.7% | -35.3% | -63.2..-3.3% | 25/25 | -42.2% | -35.8% | -56.3..-30.2% | 25/25 |
| 12 | -43.9% | -32.7% | -66.0..-17.5% | 25/25 | -42.7% | -28.9% | -60.6..-1.7% | 25/25 |

两制品 `[gate] widths WIN=12/12 NO-GO=0/12`。探针基线包含公共 API 校验与两次 kernel 启动，服务
CUDA Graph 回放下这部分主循环开销被移除，因此服务增益（下节）低于探针相对差；服务配对是采用依据。

单测：`ninfer_rmsnorm_quantize_test` 输出 `OK`（新增 FP32-gain D=2048 plain T=1..12、转置布局、T=8
graph 捕获重放及不支持形状的 `rmsnorm_quantize_supported` 拒绝；日志 `unit-rmsnorm-quantize.log`），
`ninfer_rmsnorm_test` 输出 `OK`（`unit-rmsnorm.log`）。默认真实权重 oracle 在 IQ2 下 PASS
（`weight-oracle-iq2.log`）；真实制品测试 Compact/IQ2 均 PASS（`real-artifact-{compact,iq2}.log`），
eager/Graph 与默认/P1-P4 profile 路由的公共 logits 逐位一致。

## 3. 服务 5 对 × 100 条配对

同一 GPU、`real_cand3_minbs5_workload.jsonl`、temperature 0、top-k 64、max 1024、INT8-G64 KV；
两臂各 500/500 `stop`、failed=0，completion 差均 ≤0.05%。报告与原始日志在
`docs/hy-mt3/data/probe-20261230-norm-q8/service/{abab-n2-compact,abab-n2-iq2}/`。

| 指标 | Compact 8 路 | IQ2 12 路 |
|---|---:|---:|
| 配对 Δwall 中位 | **-0.598%**（σ 0.110%，2σ 0.219%，range -0.738..-0.448%，5/5 胜） | **-0.232%**（σ 0.131%，2σ 0.261%，range -0.457..-0.144%，5/5 胜） |
| 配对 Δdecode 中位 | -0.809%（σ 0.122%，2σ 0.244%） | -0.296%（σ 0.098%，2σ 0.197%） |
| 配对 Δprefill 中位 | -0.152%（σ 0.311%，range -0.517..+0.185%） | -0.357%（σ 0.342%，range -0.642..+0.275%） |
| 配对 Δwall ms/token | -0.608% | -0.188% |
| 配对 Δdecode ms/token | -0.862% | -0.311% |
| completion 总量 A→B | 158565→158634（+69，+0.043%） | 159762→159709（-53，-0.033%） |
| power avg A/B | 256.66 / 258.46 W | 262.12 / 262.60 W |
| VRAM max A/B | 15379 / 15343 MiB | 14993 / 14959 MiB |

24 条 Compact 烟测（同一源、`smoke-compact/`）：Δwall -0.604%、Δdecode -0.857%、completion -3，
两臂 24/24 stop、failed=0。A/B 单请求确定性输出比较（`compare_outputs.py`、`output-compare.{log,json}`）
在 Compact 与 IQ2 上均为 `same_text=True`（64 completion tokens，prompt 944）。

## 4. 限制与后续

- 翻译质量盲测见 [验收报告](../review/HY-MT3-APEX下一轮性能优化验收报告-2026-12-31.md) §2.2（整轮净对比）；未改量化语义，输出等价性依据 Op 逐字节/oracle、真实制品 eager/Graph 与单请求文本对比。
- N2 的 prefill 配对中位为负但范围跨 0（Compact +0.185%，IQ2 +0.275% 的最差配对），未声称 prefill 显著改善；
  N2 的主要作用在 decode。
- 服务功耗均值 B 略高（Compact +0.70%，IQ2 +0.18%），属测量波动范围且墙钟更快；未做能效专项测量。
- 采用后的 N6 轻量两制品 profile（CUDA Graph 节点级）已在 N2 构建上完成，见 [N6 报告](HY-MT3-APEX-N6收尾两制品profile回归-2026-12-31.md)；最终 N5 Q3_K 构建的验证见 N5 报告与验收报告。
- 旧封存二进制保留；验收后已提交代码。
