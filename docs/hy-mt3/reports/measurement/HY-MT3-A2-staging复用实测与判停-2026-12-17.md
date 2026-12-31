# HY-MT3 A2（`d128_attention` staging 复用）实测与判停 2026-12-17

- 目标（复核报告 §5 Phase 1 A2）：`staging` 8192→6400 B，occupancy 10→12 blk/SM，主核 40.7→35–37 µs/层，−0.18~0.27 ms/step；停止条件 **<2 µs/层即停**。
- 结论：**前提成立、收益不成立 → 回退**。实测 **−0.0145 ms/step（−0.11%，14/20）＝ 0.30 µs/层**，低于停止线两个数量级。

## 1. 先测前提（10 分钟探针，`run/tools/d128_diag_probe.cu --layouts`）

| 实例 | HEAD | A2 新布局 |
|---|---|---|
| `int8 16x1`（解码） | REG 146, SMEM 8448, **10 blk/SM** | REG 156, SMEM 6400, **12 blk/SM** |
| `int8 32x4`（预填充） | REG 198, SMEM 17152, 2 blk/SM | REG 211, SMEM 13056, 2 blk/SM |
| `f16 16x1` / `f16 32x4` | REG 152/205, 8192/16384, 11/2 | 不变 |

- 本卡 SMEM/SM = 102,400 B、reserved/block = 1,024 B、REG/SM = 65,536：146 寄存器允许 **14** blk/SM，而 8,448+1,024=9,472 → **10** blk/SM ⇒ **确实是 SMEM 卡住，不是寄存器**。复核报告的 occupancy 判断成立。
- 代价：多一组指针与一个 barrier，**146→156 REG**（仍够 13 blk/SM）。

## 2. 布局实现中的一处险

复核给的布局（K `[0,2048)`、codes `[4096,6144)`、fp16 V 叠到 `[0,4096)`）是对的，我最初以为「Int8 只用到 6144、其余 2048 是空洞」，只把数组声明改成 `3*Tile*Bytes` 就完事——**错**：`accumulate` 的 fp16 V 基址是 `v + Tile*D` = `staging+4096`，写到 `[4096,8192)`，声明 6144 会越界写 shared。正确做法是把 codes 挪到 `2*Tile*D`、把解量化拆成 `unpack_values()` 放到 `query_key` 之后（fp16 V 叠在已死的 K 上），并对 `Int8` 段加一个 `__syncthreads()`。`Int8 && Tile=32/Warps=4` 的预填充实例同样适用（SMEM 17152→13056，但该实例寄存器受限，blk/SM 仍 2）。

## 3. 逐字节

`run/tools/probe_d128.cmd` 现在构建两个探针：工作树版与 `d128_attention_head.cu`（`git show HEAD:…`，`-DD128_HEAD=1`）。`--dump` 写 12 条记录（4 个场景 × splits 80/16/12/8/1，batch 12 与 1，int8、非连续页表），`--check` 重算并逐字节比较（`memcmp`；先前用 bf16 语义比较会被 NaN≠NaN 误导）。

```text
OK 12 layout records identical
```

**诚实标注**：该探针的合成输入让输出全为 NaN（`0x7fff`，唯一值只有 1 个），所以这条证据只证明「两个布局做的是同一件事」，不能单独证明数值正确。数值正确由真模型门保证：`hyv3_weight_oracle`（FP64 链式 oracle，覆盖 attention 全路径）PASS、`hyv3_real_artifact`（graph/eager 位相等、12/13 路）PASS。跨构建的严格 golden 仍未建立（见 A1 报告 §2 的方法学）。

## 4. 性能（`pair_probe.py`，ABBA，4 探针 × 5 轮，12 路 × 400 token）

| 臂 | 中位数 | 均值 | min | max |
|---|---:|---:|---:|---:|
| `C-a1`（F=8、staging 8192） | 13.0255 | 13.0396 | 12.9780 | 13.1640 |
| `G-a2`（staging 6400, 12 blk/SM） | 13.0110 | 13.0174 | 12.9560 | 13.1640 |
| **Δ** | **−0.0145 ms/round（−0.11%）** | −0.0222 | | 14/20 更优 |

## 5. 为什么 12 blk/SM 换不到速度

占空比上限是一回事，**实际填了多少块**是另一回事。12 路 × 4 个 KV head × 活跃 split 数才是真实 CTA 数：20K 上下文、`segment_keys=2048` 时活跃 splits ≈ 11，即 12×4×11 = **528 个 CTA / 70 SM ≈ 7.5 blk/SM**，本来就没到旧的 10 blk/SM 上限——SMEM 限制在真实负载下**从未生效**。（复核报告 §5 提到的「356 活跃 CTA < 700」是同一现象的另一处记录。）所以 +20% 的理论驻留是空转。

这与 A1 的 `kGemvFlight` 负结果同型：**先算驻留，再问驻留是不是瓶颈**。两条都证明「occupancy 类改造」在这个 workload 上必须先测活跃 CTA/占用率，而不是从寄存器/SMEM 上限反推。

## 6. 处置

- `src/ops/softmax_attention/dense/causal_cache/d128_attention.cu` 已 `git checkout` 回退，源码回到 `C-a1` 状态（9 文件 diff 与 A1 阶段一致）。
- 探针保留：`d128_diag_probe.exe --layouts` 现在是「任何 attention 驻留类假设」的 10 分钟前置门，`--dump/--check` 可做跨布局字节对照；`probe_d128.cmd` 会从 HEAD 自动生成对照源。
- 未验证：预填充路径（`int8 32x4`）的 A2 影响未单独测——它在寄存器受限（2 blk/SM）下不会变快，且多了一个 barrier，因此不构成保留理由；`f16` KV 路径完全未动。