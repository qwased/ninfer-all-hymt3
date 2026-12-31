# HY-MT3-APEX Compact Q3_K gate/up 4-pair 资源检查（N4 条件项）

日期：2026-12-31。范围：N4“Compact Q3_K gate/up 4-pair 复用”的第一步——ptxas 寄存器/占用/spill 资源检查。结论：**资源不闭合，按计划直接停止（No-Go）**；未进入独立探针计时、逐字节验证或产品接线，未修改产品源码。

## 1. 目标与判定口径

- 现产品多 token Q3_K gate/up compact 核为 `compact_expert_kernel<GGML_TYPE_Q3_K, true, R=2, T=2, MinBlocks=6>`：一个 warp 负责 2 个 gate/up 行对，每次权重解码服务 T=2 个 routed pair；`__launch_bounds__(128, 6)` 使其为 **80 registers、0 spill、6 blocks/SM（24 warps/SM）**（2026-12-27 占用率实验以此相对 4 blocks/SM 获得 10–19% 改善）。
- “4-pair 复用”候选：把 T 从 2 扩到 4，让同一遍 Q3_K 权重解码服务最多 4 个 routed pair，从而减少高复用专家上的完整权重遍历次数。
- 计划 §3 N4 要求：**先看 ptxas 寄存器/占用与 spill；资源不闭合直接停止**。本检查将“闭合”定义为保持现产品的 **6 blocks/SM / 80-register 档且 0 spill**，并同时记录较低占用档以判断是否存在无 spill 的替代资源点。

## 2. 方法与证据

- 独立探针：`docs/hy-mt3/data/probe-20261231-q3k-t4/resource_check.cu`（本地模板体为生产 `compact_expert_kernel` 的逐行副本，仅把 `static_assert(T == 1 || T == 2)` 放宽到允许 T=4；未改产品源码）。
- 编译：CUDA 13.3.33，`nvcc -std=c++20 -O3 -arch=sm_120a -DNINFER_TIER_BLACKWELL=1 -Xptxas -v`；完整 ptxas 日志 `build.log`，运行时属性与 occupancy 输出 `occupancy.log`。
- 机器：RTX 5070 Ti 16 GB（70 SM，cc 12.0），Windows。

## 3. 结果

| 模板配置 | ptxas registers | stack / local | spill stores / loads | blocks/SM | warps/SM |
|---|---:|---:|---:|---:|---:|
| 生产基线 T2 R2 min6 | 80 | 0 B | 0 / 0 | **6** | **24** |
| T4 R2 min6（同占用档） | 80 | 104 B | **248 / 360 B** | 6 | 24 |
| T4 R2 min5 | 96 | 40 B | 64 / 64 B | 5 | 20 |
| T4 R2 min4 | 128 | 0 B | 0 / 0 | 4 | 16 |
| T4 R2 min1（无占用下限） | 189 | 0 B | 0 / 0 | 2 | 8 |
| T4 R4 min6 | 80 | 176 B | 568 / 616 B | 6 | 24 |
| T4 R4 min1 | 248 | 0 B | 0 / 0 | 2 | 8 |

（参考：生产 T2 R2 min1 为 253 registers、0 spill、2 blocks/SM；生产多 token Q3_K 实际使用 min6 档。）

## 4. 判定与后续

- T=4 在保持 6 blocks/SM 的 80-register 上限下出现 **104 B stack、248 B spill stores、360 B spill loads**；放宽到 min5 仍有 40 B stack 与 64 B spills，且占用降到 5 blocks/SM。
- 唯一无 spill 的 T4 R2 配置需要 **128 registers / 4 blocks/SM**（或 189 regs / 2 blocks/SM），放弃现产品 min6 占用档；这正是 2026-12-27 已证明会损失 10–19% 的低占用形态。T4 R4 更差（min6 176 B stack、568/616 B spills）。
- 因此按计划“资源不闭合直接停止”：**不实现产品 T=4 路径、不编写/运行独立计时探针、不做逐字节验证**；本轮不产生性能收益声明，也不把此结果外推到已判停的其它 Q3_K 变体。
- 证据（gitignored）：`docs/hy-mt3/data/probe-20261231-q3k-t4/{resource_check.cu,build.bat,build.log,occupancy.log,resource_check.exe}`。
