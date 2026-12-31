# HY-MT3 A1 实施报告：共享专家 gate/up 打包（含 `kGemvFlight` 分桶的负结果）2026-12-17

- **任务**：复核报告 §5 Phase 1 A1 第 1 步 —— 把共享专家的 gate/up 两次 `linear()` 合成一次 `linear_together()`。
- **A/B 臂**：`A-head6817827ae`（HEAD，`e6c7136b…`）→ `B-a0`（A0，`1647fb3e…`）→ `C-a1`（A0+A1，`6454be30…`）→ `D-a1f`（A1 + `kGemvFlight` 分桶，`e2ab872b…`，**已回退**）→ `E-revert`（回退后重建）。
- 环境同 A0 报告（RTX 5070 Ti、CUDA 13.3.33、`120a`、`build-hyv3-ab`）。

## 1. 改动

`src/ops/wrapper/linear_swiglu.cpp`（非 GGUF 两父分支，原第 342-343 行）：

```cpp
    const LinearInto into[2] = {{.weight = &gate_weight, .out = &gate, .policy = policy},
                                {.weight = &up_weight, .out = &up, .policy = policy}};
    linear_together(x, std::span<const LinearInto>(into, 2), ws, stream);
    silu_mul(gate, up, out, stream);
```

依据是 `include/ninfer/ops/linear.h:127-152` 的既有契约：*"Every `out` receives the bytes that `linear(x, *weight, *out, policy, workspace, stream)` writes"*。BF16 GEMV 形态（≤16 列）下两个产品落进同一次发射（`bf16_general_vector_together`，`kGemvTogether=4`），其余格式仍各走自己的 `dispatch_linear`（与改动前同序、同 workspace 峰值）。workspace 容量函数 `linear_swiglu_pair_workspace_capacity_bytes` 的 `max(gate, up)` 口径不变。

## 2. 逐字节（同一构建内的参考路径，A0 用过的同一手法）

`tests/ops/linear_swiglu/test_pair_rowsplit.cpp` 新增 `run_pair_bits()`：直接跑 `linear_swiglu` 与「手写 `linear(gate)` + `linear(up)` + `silu_mul`」两条路径并比较 BF16 字节，覆盖 HYV3 的两个真实形状（共享专家 `[768,2048]`、稠密层 `[6912,2048]`）、`T ∈ {1,8,12,16,17,33}`、eager 与 CUDA Graph、workspace 归零与峰值。

```text
OK LinearSwiGLU pair bits BF16 [768,2048]
OK LinearSwiGLU pair bits BF16 [6912,2048]
```

同时 `tests/ops/linear/test_bf16_a16.cpp` 的 `run_linear_together()` 增加了同几何用例（`{2048, {{768,true},{768,true},{6912}}}`），验证 `linear_together` 在 HYV3 形状上等于各自的 `linear()` 调用（含 FP32 结果与 T=12）：`OK BF16_A16 Linear`。

真模型门（全部 PASS）：`hyv3_weight_oracle`（FP64 链式）、`hyv3_real_artifact`（eager/graph 位相等、12/13 路）、`hyv3_engine_real`（host/disk 专家路由、scoring）。

## 3. 性能

方法：`run/tools/pair_probe.py`（新增）以 ABBA 顺序交替启动整套 `ninfer-serve`，每次 5 轮 × 12 路 × 400 token，取 `ms_per_round`（不受剖面影响的 engine 计时器）。

| 对照 | A 中位数 | B 中位数 | Δ | B 优于 A 中位数的样本 |
|---|---:|---:|---:|---:|
| `B-a0` → `C-a1`（A1 第 1 步，第一轮 3 探针×3 轮） | 13.0740 | 12.9970 | **−0.077 ms（−0.59%）** | 8/9 |
| `B-a0` → `C-a1`（第二轮 4 探针×5 轮） | 13.0950 | 13.0255 | **−0.070 ms（−0.53%）** | 15/20 |
| 合计 | | | **−0.07 ms/step（−0.55%）** | **23/29**（符号检验 p≈0.002） |

- 机制：BF16 GEMV 每层省一次发射（微基准实测单次固定开销 2.168 µs，`linear_together` 两产品 351.3→399.7 GB/s）。47 个 MoE 层 + 稠密层 + MTP 折算上限 −0.104 ms/step，实测 −0.07 说明其中约 1/3 的 ramp 本来就被前一个内核掩盖。
- **诚实标注**：−0.55% 低于任务书自定的 0.69% 噪声线，但两轮独立配对共 29 样本、方向一致（23/29），因此判为可测量。
- `C-a1` → `E-revert`（源码完全相同后重建）为 **+0.0045 ms（+0.03%，4/8）**，即回退精确、A1 的收益在回退后仍保留（两臂均 ≈13.00，而 A1 前是 13.09）。

## 4. 负结果：`kGemvFlight` 按 K 分桶（已回退）

子代理的推荐是：down 产品 `K=768` 每 lane 只有 3 个有效向量，却付 `F=8` 的 126 寄存器（驻留 16 warp/SM 而工作需要 29），改为 `F=3`（≈66 寄存器 → 31 warp/SM）可得一波。实现方式：`kGemvFlight` 由 `#if __CUDA_ARCH__` 常量改为模板参数，由 host 侧按 `ceil((K/8)/32)` 选 `{1,3,8}`（`gemv_flight_for`），并加 `bf16_general_vector_flight()` 测试入口与 `run_gemv_flight_identity()`（在 `(2048,768)`,`(768,2048)`,`(5120,512)`、`T∈{1,12}`、BF16/FP32 上证明 `F=1 ≡ F=3 ≡ F=8` 字节相同，且生产路由自选的档与之一致）。

**逐位确认成立，但性能反向**：

| `C-a1`（F=8） | `D-a1f`（K≤768 用 F=3） | Δ | 样本 |
|---:|---:|---:|---|
| 13.0375 ms | 13.0640 ms | **+0.0265 ms（+0.20%）** | B 更好 5/20 |

原因判读：`K=768` 时 `F=8` 的无效槽被 `first + 32*i < vectors` 守卫掉，**两个档发出的加载完全相同**（每 lane 3 个 uint4）；F=3 唯一改变的是寄存器 126→66 与驻留 16→31 warp/SM。实测说明该内核**不是驻留受限**——更多 warp 同时飞行反而让权重行的读取更分散（DRAM/L2 行局部性变差），净损。这与子代理的 `regs(F)≈12F+30` 驻留模型预测相反，已回退（`git checkout` 三个文件），回退后重建与 `C-a1` 功能等价（+0.03%），相关测试入口一并删除，只把结论留档。

## 5. 结论与遗留

- **保留**：A0（−29.3 µs/层，预填充链路 −22%）与 A1 第 1 步（−0.07 ms/step，−0.55%）。两者都逐字节中性、有同构建参考路径的字节证据、真模型三门全绿。
- **不做**：`kGemvFlight` 分桶（实测 +0.20%）；A1 第 1b/3 步（节点间隙实测总量 0.269 ms/step，天花板 0.14%）。
- 未验证：其它家族的 BF16 GEMV 形态未逐个测（改动对它们逐位中性、只在 ≤16 列时把成对的 BF16 产品并进一次发射；`linear_together` 的既有套件 K=2560/5120 已覆盖）；`--expert-residency host|disk` 只走 eager，未测 A1 的影响（A1 属 dense/共享专家链路，与专家驻留无关）。
- 尚未提交 commit。