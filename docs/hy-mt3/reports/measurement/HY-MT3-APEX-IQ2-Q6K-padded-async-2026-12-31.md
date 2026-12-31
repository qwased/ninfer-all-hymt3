# HY-MT3-APEX N5 第二项：IQ2 Q6_K dense MMQ padded 224 B cp.async（判停报告，2026-12-31）

**结论：No-Go，未接产品，不运行服务配对，第三项 Q6_K J16 fixup 不启动。** 在 RTX 5070 Ti
（16 GB、Windows、CUDA 13.3.33、`sm_120a`）上，Q6_K 210 B block 的 16 B 对齐 224 B span 加载器
逐位正确（tile/full 0 diffs，独立 FP64 oracle `rel_rms` 7.1e-8～9.7e-8，三项 sanitizer 0 errors），
但 IQ2 实际 decode 路径的 **J=16 主核中位收益为 0.00%（48/100 胜）**，完整产品（含 fixup）
−0.34% / +0.00%；prefill 实际选用的 **J=128 async shared 候选 104,960 B 超过设备 101,376 B 上限**，
无法启用。改用 J64 async 代替 J128 sync 在 1,443 列上 query 慢 +4.08%（0/25 胜）、output 仅快
−1.27%（22/25 胜），不是净收益。产品源码与封存 exe 保持 N5 第一项状态：
`ninfer-serve-n5q3k-freeze-20261231-79fd6532.exe`（SHA-256
`79fd6532e359759c9aaafafedbad63a25b389ec48c8d0f5be18a84cd17b7d9e0`）为当前产品 exe。

## 1. 目标、范围与真实权重

- 目标：N5 第二项 IQ2 Q6_K dense Q/O MMQ padded `cp.async`（210 B→224 B），不改变 GGUF block
  存储、量化数学、舍入或 tie-break；Op 门槛通过才接产品。
- 真实制品：`models/hyv3/validated/Hy-MT3-30B-A3B-IQ2.ninfer`（单文件，`payload_offset=188416`）。
  Q6_K 共 96 个张量（48 层 × query/output）。探针取 L0 真实张量（`extract.py` 由 artifact 对象表
  取绝对偏移，`manifest.txt`）：
  - `Q_L0` = `weight/000051` `text/layers/0/attention/query`：`[4096, 2048]`，8 blocks/行，
    `row_bytes=1680`，文件偏移 `1351912960`，6,881,280 B。
  - `O_L0` = `weight/000054` `text/layers/0/attention/output`：`[2048, 4096]`，16 blocks/行，
    `row_bytes=3360`，文件偏移 `1361022464`，6,881,280 B。
  - 两形状 `row_bytes` 均为 16 倍数；block 相位 `(row_block*210)&15=(2*row_block)&15`，
    随 kbx0 覆盖 0,2,4,…,14。
- 探针目录：`docs/hy-mt3/data/probe-20261231-q6k-async/`（`probe_q6k_async.cu`、`build.bat`、
  `build.log`、`extract.py`、`manifest.txt`、`info.log`、`check.log`、`timing.log`、`detail.log`、
  `sanitize-{memcheck,synccheck,racecheck}.{log,rc}`、`q6k-async.patch`、`probe_q6k_async.exe`）。
- 测试过的 `third_party` 补丁（`q6k-async.patch`）：`mmq.cuh` 增加 Q6_K `async_row_bytes=224`、
  16 B copy、`async_tiles_supported` 仅 J=16/32/64、`stage_tile_x` padded span 与尾行 clamp
  `ceil((delta+210)/16)`；`mmq-load-tiles.cuh` 增加 `ggml_cuda_mmq_load_tiles_q6_K_impl<...,raw_padded>`
  按 `phase_stride` 取相位，sync 包装器保持原路径。**No-Go 后补丁已从产品源码还原**
  （`git apply --check q6k-async.patch` 通过，第三方当前 diff 仅含 N5 Q3_K 已采用改动）；
  `src/ops/linear/gguf/ggml_bridge_mmq.cuh` 未改（未增加 `gguf_matrix/q6_k` key 或默认路由）。

## 2. Op 正确性（check.log / sanitize-*.log）

- **Tile loader**：真实 Q/O 权重，Q kbx0=0..7、O kbx0=0..15，J=16/32/64/128 全部
  `total_diffs=0`（sync vs padded，tile 全 int 逐位比较）。
- **完整 dense product（生产 launch 几何，含 stream-k 与 fixup）**：sync vs padded 全部
  `out_diffs=0 fixup_diffs=0 partial_diffs=0`：
  - J16：Q/O T=12（float store、BF16 store、BF16 accumulate；`fixup=1 partial_only=1`），
    Q/O T=16，Q T=64（`fixup=0`）。
  - J32：Q T=24（float/BF16）、Q T=64、O T=24。
  - J64：Q T=48（float/BF16）、Q/O T=128（Q `fixup=0`；O accumulate）、Q T=1443。
  - J128：Q T=128 仅同步基线（async 不可启动，见 §3），float 输出用于 oracle。
  - 权重均按精确大小 `cudaMalloc`（无额外 tail padding），memcheck 可捕获尾行越界。
- **独立 CPU FP64 Q6_K oracle**（按 210 B block 的 `ql/qh/scales/d` 独立解码 × D4 q8_1 激活）：
  - Q_L0 T=12（J16）：`checked=32 max_abs=4.47e-8 max_ref=0.849 rel_max=5.26e-8 rel_rms=7.07e-8`
  - O_L0 T=12（J16）：`max_abs=8.13e-8 max_ref=0.940 rel_max=8.65e-8 rel_rms=9.71e-8`
  - Q_L0 J128 T=128（同步基线）：`max_abs=3.91e-8 max_ref=0.762 rel_max=5.13e-8 rel_rms=7.57e-8`
- **compute-sanitizer（最终探针构建）**：memcheck/synccheck/racecheck 均 rc=0，
  `ERROR SUMMARY: 0 errors` ×2、`RACECHECK SUMMARY: 0 hazards`；覆盖 tile 全相位与 J16 T=12/64、
  J64 T=48 的 sync/async、float/BF16、fixup/partials_only 路径。

## 3. 资源：shared / 占用 / 寄存器（info.log）

设备 `sm=70`，`shared_optin=101376` B（99 KiB）。Q6_K config：`nthreads=256, I=128, K_vram=256,
stream_k=true, fallback=false`。

| J | sync shared (B) | async shared (B) | 101,376 上限 | async float/bf16 regs | async local (B) | sync regs/local (B) | occupancy |
|---:|---:|---:|---|---:|---:|---|---:|
| 16 | 42,048 | 73,792 | 放得下 | 228 / 230 | 0 | 222/234, 0 | 1 CTA/SM |
| 32 | 44,160 | 77,952 | 放得下 | 255 / 255 | 24 | 254/252, 0 | 1 CTA/SM |
| 64 | 48,384 | 86,272 | 放得下 | 255 / 255 | 40 | 255/255, 72 | 1 CTA/SM |
| 128 | 57,856 | 候选 **104,960** | **超出 3,584 B** | 未编译/未开放 | — | 255, 64 | 1 CTA/SM |

- J=128 的 `nbs_async` 需额外 `nbs_y_padded=18,432 B` 与 `I*224=28,672 B`，总 104,960 B，大于
  101,376 B；设备上无法启动。补丁将 `async_tiles_supported(Q6_K)` 限制为 J=16/32/64，J=128 保持
  同步路径（fallback=sync），未修改 config I 或其他占用档。async J16 无 spill；J64 sync 原有 72 B
  local，async 为 40 B。

## 4. Op 冷 L2 计时（timing.log 25 轮 / detail.log 100 轮）

条件：真实 IQ2 Q/O 权重；确定性合成 D4 `block_q8_1_mmq` 激活（与生产矩阵激活同布局与 scale
形式，未经过 BF16 量化核）；每次计时前 128 MiB flush 冷 L2；AB/BA 交错；覆盖 `main` 与完整产品
（main+fixup；生产 BF16 `partials_only` 为 float 主核 + BF16 fixup）。

| 用例 | sync p50 | async p50 | 配对中位 Δ / 胜对 | p90 sync→async | 范围 / 备注 |
|---|---:|---:|---|---|---|
| J16 Q T=12 full（25 轮） | 23.20 µs | 23.14 µs | **−0.28%**，15/25 | 23.76→23.62 | −10.77..+2.26%；min/max 22.69/24.80→21.22/23.71 |
| J16 O T=12 full（25 轮） | 23.17 µs | 23.14 µs | **−0.28%**，14/25 | 23.27→23.20 | −8.85..+1.54%；min/max 22.85/23.71→21.09/23.42 |
| J16 Q T=12 full（100 轮） | 23.33 µs | 23.18 µs | **−0.34%**，60/100 | 23.71→23.71 | −12.53..+5.85% |
| J16 O T=12 full（100 轮） | 23.20 µs | 23.20 µs | **+0.00%**，45/100 | 23.71→23.71 | −8.78..+8.27% |
| J16 Q T=12 main only（100 轮） | 19.10 µs | 19.07 µs | **0.00%**，48/100 | 19.14→19.11 | −10.72..+8.88% |
| J16 O T=12 main only（100 轮） | 19.10 µs | 19.10 µs | **0.00%**，48/100 | 19.62→19.59 | −12.36..+11.07% |
| J32 Q T=24 full（25 轮） | 25.25 µs | 24.99 µs | −1.01%，16/25 | 25.76→25.44 | pct +359% 单轮离群（max 116.19 µs） |
| J32 Q T=24 main only（100 轮） | 21.15 µs | 19.62 µs | −8.02%，79/100 | 21.66→21.15 | −12.44..+10.44% |
| J64 Q T=48 full（25 轮） | 35.65 µs | 32.80 µs | −0.45% 中位，13/25 | 37.54→35.49 | pct −28.73..+20.98%（分布波动） |
| J64 Q T=48 full（100 轮） | 36.00 µs | 31.90 µs | −11.23%，51/100 | 37.63→35.09 | −29.91..+21.07% |
| J64 Q T=128 main only（100 轮） | 38.05 µs | 33.41 µs | −14.52%，100/100 | 39.58→33.50 | −21.10..−6.05% |
| J128 Q T=1443 full（25 轮） | 275.07 µs | 不支持 | async shared 超限 | 275.55 | min/max 272.99/276.61 |
| J128 O T=1443 full（25 轮） | 322.24 µs | 不支持 | async shared 超限 | 327.17 | min/max 316.06/328.35 |
| J128 Q T=1443 main only（100 轮） | 277.15 µs | 不支持 | async shared 超限 | 279.20 | min/max 274.78/279.71 |
| J128 Q T=128 full（25 轮） | 47.78 µs | 不支持 | async shared 超限 | 49.82 | min/max 47.10/56.48 |
| J128 O T=128 full（25 轮） | 53.92 µs | 不支持 | async shared 超限 | 55.84 | min/max 53.54/64.67 |
| J128 sync vs J64 async Q T=1443 | 276.58 µs | 287.39 µs | **+4.08%**，0/25 | 277.66→287.90 | pct +3.09..+5.24% |
| J128 sync vs J64 async O T=1443 | 323.58 µs | 320.13 µs | **−1.27%**，22/25 | 326.30→320.16 | pct −3.12..+0.65% |

- **IQ2 decode 路径（T=12，J16）没有可用收益**：主核配对中位 0.00%（48/100 胜），完整产品
  −0.34% / 0.00%（60/100、45/100 胜），p90 不变。N6 IQ2 24 条 profile 中 J16 主核 1,598 ms +
  fixup 455 ms（wall 23.84 s 的 8.6%）；即便主核 1% 收益也只约 0.07% wall，无法达到服务
  2σ 门槛，且探针未测到 1% 主核收益。J16 经 async 后 shared 42→74 KB、occupancy 仍 1 CTA/SM，
  与该核已接近带宽上限的判断一致。
- J32/J64 的完整列 tile async 有收益（J32 main −8.02%、J64 T=128 main −14.52%、100/100），
  但 IQ2 12 路 decode 选 J16；J128 prefill async 因 shared 超限不可用。J64 async 替代 J128 sync
  在 1,443 列上 query 退化 +4.08%（0/25 胜）、output 仅 −1.27%（22/25 胜），不是可采用的净收益，
  且会牵动选择器与 Compact dense/shared Q6_K 路径，故不实施。

## 5. 判定、产品状态与未验证项

- **判定 No-Go**：Op 门槛（IQ2 生产 decode J16 与 prefill J128 的逐位/计时）未显示可转化为服务
  wall 的收益；按计划“Op 通过才接产品”，未改 `ggml_bridge_mmq.cuh`、未构建产品、未运行服务
  5×100。N5 第三项 Q6_K J16 stream-k fixup（上界约 0.96% wall，依赖前项 Go 且仍显著）按条件
  **不启动**。
- 产品状态：`build-hyv3-ab/apps/Release/ninfer-serve.exe` 仍为 N5 Q3_K 封存
  `ninfer-serve-n5q3k-freeze-20261231-79fd6532.exe`（SHA-256 `79fd6532…`）；N2 封存
  `ninfer-serve-n2-freeze-20261231-d444a960.exe`（`d444a960…`）及更早封存保留；验收后工作树改动已提交。
- 限制：仅 RTX 5070 Ti / `sm_120a` / CUDA 13.3 实测，未做非 120a 运行或跨族编译（补丁已还原）；
  探针使用合成 D4 激活而非 BF16→q8 量化核产物；J128 async 未编译/未运行（shared 超限），其
  J128 同步基线用同步路径验证；未做 NCU 归因（J16 仅 0% 收益且 J128 资源直接不闭合，已足够
  判停）；未评估 Compact 服务影响（无产品接线，Compact Q6_K dense J128 仍同步）。
