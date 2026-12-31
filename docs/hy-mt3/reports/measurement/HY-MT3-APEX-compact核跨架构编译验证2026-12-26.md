# compact 专家核跨架构编译验证报告

- 日期：2026-12-26 23:59 +08:00
- 范围：仅编译验证（`nvcc -c`，不链接、不运行 GPU），验证对象为 `src/ops/linear/gguf/ggml_bridge_compact.cuh` 的 7 个模板实例。
- 结论：**10/10 个“CUDA 版本 × 架构”组合全部编译通过，7 个实例在每个架构上都生成了设备代码（ptxas 有对应 entry function），全部 0 spill stores / 0 spill loads。没有失败项。**

## 1. 验证对象与仓库状态

| 项目 | 值 |
|---|---|
| 仓库 | `<repo>` |
| Git HEAD | `73ba442c657431dd1d43c42b805735ec5819a850` |
| `ggml_bridge_compact.cuh`（工作树，含本轮未提交改动 +60/−22） | SHA256 `C030D7EAE5622DBAD162BFE4B138CB48C84A13B9C9DCCBB0A699E13739565420` |
| `ggml_bridge_vec.cuh`（未改动的依赖） | SHA256 `F2CA385296E4BD29C2BEED8CEDFEC491CACF4CF29BB7ACA1D77B5B31D7C9DBDE` |
| 探针 `<workspace>/probe-compact-crossarch/probe_compact.cu` | SHA256 `EA94BF0DE19993B47F2497D95307FFDBE9D9116EC6E90A3AE72212DE6A1380C0`，2081 字节 |

本轮新增实例涉及的头文件关系（已核对）：

- `ggml_bridge_compact.cuh` → `ggml_bridge_vec.cuh` → `ggml_bridge_vec_launch.cuh` → `ggml_bridge_internal.cuh`（`ggml-cuda/common.cuh`、`mmq.cuh`、`vecdotq.cuh`）。
- `compact_expert_kernel<type, Up, R, T>`：`Up` 决定 K/N/H（gate/up 为 2048/768/2，down 为 768/2048/1）；`compact_expert_down_3w_kernel<type, UseSmemLut>` 的 K=768、N=2048、S=24。
- `vec::Decoder<GGML_TYPE_Q3_K>`：110 B/块、`kTableWords = 0`；`Decoder<GGML_TYPE_IQ2_S>`：82 B/块、`kTableWords = 2048`；`Decoder<GGML_TYPE_IQ3_S>`：110 B/块、512 words；`Decoder<GGML_TYPE_Q4_K>`：144 B/块、0 words。四个 decoder 的 `dot()` 均按 CPU 的逐步舍入形式写。
- 本次只读：除在仓库外创建探针/日志/本报告外，未修改仓库文件。

## 2. 方法与工具链

探针在仓库外显式实例化以下模板（`namespace ninfer::ops::gguf::detail` 内的 `template __global__ void ...`），并额外编译 `compact_expert_product()` 的 Q3_K / IQ2_S 分派分支，确保 dispatch 代码本身也参与编译：

1. `compact_expert_kernel<GGML_TYPE_Q3_K, true, 2, 2>`（新，gate/up 多 token）
2. `compact_expert_kernel<GGML_TYPE_Q3_K, true, 4, 1>`（新，gate/up 单 token R=4/T=1）
3. `compact_expert_down_3w_kernel<GGML_TYPE_Q3_K, false>`（新，down）
4. `compact_expert_down_3w_kernel<GGML_TYPE_IQ2_S, false>`（新，down）
5. `compact_expert_kernel<GGML_TYPE_IQ2_S, true, 2, 2>`（回归对照）
6. `compact_expert_down_3w_kernel<GGML_TYPE_IQ3_S, false>`（回归对照）
7. `compact_expert_down_3w_kernel<GGML_TYPE_Q4_K, false>`（回归对照）

每个架构的编译命令（实际写在 `run_cuda12.bat` / `run_cuda13.bat` 中）：

```
nvcc -c probe_compact.cu -o buildXX/sm_XX.obj \
  -std=c++20 --extended-lambda \
  -Xcompiler=/O2 -Xcompiler=/bigobj -Xcompiler=/MD -Xcompiler=/wd4819 \
  -Xptxas -v -gencode "arch=compute_XX,code=sm_XX" \
  -I<repo>/third_party/ggml-quants/include \
  -I<repo>/third_party/ggml-quants/src \
  -I<repo>/src
```

- CUDA 13.3：`C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.3/bin/nvcc.exe`，release 13.3, V13.3.33（build 2026-04-24）。
- CUDA 12.8：`C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8/bin/nvcc.exe`，release 12.8, V12.8.93（build 2025-02-21）。注意：本机 **PATH 上的 `nvcc` 实际是 13.3**，不是任务描述假设的 12.8；12.8 通过绝对路径调用。
- 编译器环境：**Visual Studio 2022 Build Tools 17.14.45（vcvars64）**。VS 2026 18.12.1 + CUDA 13.3 / 12.8 在最小 `__global__` 文件上也会让 `cudafe++` 以 `0xC0000005 (ACCESS_VIOLATION)` 崩溃，属于本机工具链组合问题，与产品代码无关；切换 VS2022 后所有编译正常。
- 任务建议的字面写法 `-arch=compute_XX,code=[sm_XX]` 被本机 nvcc 拒绝（`nvcc fatal: Unsupported gpu architecture 'compute_86,code=[sm_86]'`），改用语义等价的 `-gencode "arch=compute_XX,code=sm_XX"`。
- 编译日志保存在 `<workspace>/probe-compact-crossarch/build13/*.log` 与 `build12/*.log`；逐架构退出码另存于 `matrix13.txt`、`matrix12.txt`。

## 3. 编译矩阵结果

| CUDA | `-gencode` | 退出码 | 结果 | 备注 |
|---|---|---|---|---|
| 12.8 | `arch=compute_60,code=sm_60` | 0 | 通过 | CUDA 12.8 提示 75 以下离线目标将来会移除；`common.cuh` 有 #221-D 浮点常量警告（所有架构都有） |
| 12.8 | `arch=compute_61,code=sm_61` | 0 | 通过 | 同上 |
| 12.8 | `arch=compute_70,code=sm_70` | 0 | 通过 | 同上 |
| 12.8 | `arch=compute_75,code=sm_75` | 0 | 通过 | 同上 |
| 12.8 | `arch=compute_86,code=sm_86` | 0 | 通过 | 同上 |
| 13.3 | `arch=compute_75,code=sm_75` | 0 | 通过 | — |
| 13.3 | `arch=compute_80,code=sm_80` | 0 | 通过 | — |
| 13.3 | `arch=compute_86,code=sm_86` | 0 | 通过 | — |
| 13.3 | `arch=compute_89,code=sm_89` | 0 | 通过 | — |
| 13.3 | `arch=compute_120a,code=sm_120a` | 0 | 通过 | 当前产物架构对照 |

- 每个组合都生成了独立的 `.obj`（约 410–559 KB）。
- 每个组合的日志里 7 个目标实例都出现了 `ptxas info : Compiling entry function '<mangled>'`，说明不是仅仅完成语法分析，而是真正生成了设备代码。

## 4. 每架构 × 每实例的 ptxas 资源

格式：**寄存器数 / 静态 shared 字节 / spill stores/spill loads**（均为 `-Xptxas -v` 原始值；未列出的 stack frame 在这些实例上为 0）。

| CUDA | 架构 | up Q3_K `<2,2>` | up Q3_K `<4,1>` | down Q3_K | down IQ2_S | up IQ2_S `<2,2>`（对照） | down IQ3_S（对照） | down Q4_K（对照） |
|---|---|---|---|---|---|---|---|---|
| 12.8 | sm_60 | 201 / 0 / 0/0 | 145 / 0 / 0/0 | 189 / 6144 / 0/0 | 78 / 6144 / 0/0 | 122 / 0 / 0/0 | 77 / 6144 / 0/0 | 78 / 6144 / 0/0 |
| 12.8 | sm_61 | 128 / 0 / 0/0 | 128 / 0 / 0/0 | 128 / 6144 / 0/0 | 56 / 6144 / 0/0 | 96 / 0 / 0/0 | 56 / 6144 / 0/0 | 56 / 6144 / 0/0 |
| 12.8 | sm_70 | 128 / 0 / 0/0 | 168 / 0 / 0/0 | 128 / 6144 / 0/0 | 56 / 6144 / 0/0 | 123 / 0 / 0/0 | 56 / 6144 / 0/0 | 56 / 6144 / 0/0 |
| 12.8 | sm_75 | 128 / 0 / 0/0 | 148 / 0 / 0/0 | 127 / 6144 / 0/0 | 62 / 6144 / 0/0 | 72 / 0 / 0/0 | 64 / 6144 / 0/0 | 61 / 6144 / 0/0 |
| 12.8 | sm_86 | 128 / 0 / 0/0 | 182 / 0 / 0/0 | 128 / 6144 / 0/0 | 56 / 6144 / 0/0 | 96 / 0 / 0/0 | 56 / 6144 / 0/0 | 56 / 6144 / 0/0 |
| 13.3 | sm_75 | 128 / 0 / 0/0 | 128 / 0 / 0/0 | 127 / 6144 / 0/0 | 62 / 6144 / 0/0 | 72 / 0 / 0/0 | 64 / 6144 / 0/0 | 61 / 6144 / 0/0 |
| 13.3 | sm_80 | 128 / 0 / 0/0 | 168 / 0 / 0/0 | 128 / 6144 / 0/0 | 56 / 6144 / 0/0 | 96 / 0 / 0/0 | 56 / 6144 / 0/0 | 56 / 6144 / 0/0 |
| 13.3 | sm_86 | 128 / 0 / 0/0 | 168 / 0 / 0/0 | 128 / 6144 / 0/0 | 56 / 6144 / 0/0 | 96 / 0 / 0/0 | 56 / 6144 / 0/0 | 56 / 6144 / 0/0 |
| 13.3 | sm_89 | 128 / 0 / 0/0 | 168 / 0 / 0/0 | 128 / 6144 / 0/0 | 56 / 6144 / 0/0 | 96 / 0 / 0/0 | 56 / 6144 / 0/0 | 56 / 6144 / 0/0 |
| 13.3 | sm_120a | 127 / 0 / 0/0 | 127 / 0 / 0/0 | 72 / 6144 / 0/0 | 54 / 6144 / 0/0 | 64 / 0 / 0/0 | 56 / 6144 / 0/0 | 56 / 6144 / 0/0 |

说明：

- up 核无静态 shared memory（0）；down 核固定 6144 字节 `s_red[T][Rows][S]` 共享内存（每架构一致）。
- **所有 7 个目标实例在所有架构上均为 0 bytes spill stores / 0 bytes spill loads、0 bytes stack frame。**
- `sm_60` 的 up Q3_K `<2,2>`（201）与 down Q3_K（189）寄存器占用明显高于其它架构，但无 spill；是否影响占用率/性能未测。

## 5. 失败、告警与未覆盖项

- **编译失败项：无。**
- 未链接、未运行任何 GPU 代码；本报告不能证明这些架构上的运行正确性或性能。Q3_K/IQ2_S 的数值正确性目前只有 RTX 5070 Ti（sm_120a）的实测依据（来自任务背景，本次未复验）。
- 这里只证明编译器能为每个架构生成该实例的机器码，不证明运行时行为、数值一致性和速度。
- 附带观察（不影响结论）：
  - 所有架构都出现第三方 `third_party/ggml-quants/src/ggml-cuda/common.cuh(632/634): warning #221-D: floating-point value does not fit in required floating-point type`，属既有头文件的告警，与本次新增实例无关。
  - CUDA 12.8 对 sm_60/61/70 提示 `Support for offline compilation for architectures prior to '<compute/sm/lto>_75' will be removed in a future release`。
  - 分派点还顺带实例化了既有 `compact_expert_kernel<IQ2_S, true, 4, 1>`；在 sm_120a 上该既有实例报告 `8 bytes cumulative stack size`（无 spill），不在本次 7 个目标实例内，仅记录。
- 覆盖范围：本矩阵覆盖文档列出的构建目标 sm_60/61/70/75/80/86/89/120a；未编译 sm_90/sm_100 等非本产品目标（也未要求）。

## 6. 结论与限制

- 新增的 Q3_K gate/up（`<2,2>`、`<4,1>`）和 Q3_K / IQ2_S down compact 实例，在 CUDA 12.8 的 sm_60/61/70/75/86 与 CUDA 13.3 的 sm_75/80/86/89/120a 上均能编译并生成设备代码。
- 既有 IQ2_S gate/up、IQ3_S/Q4_K down 对照实例同样全部通过，说明本次模板重构没有破坏既有实例的编译。
- 限制：**编译通过 ≠ 运行正确 ≠ 性能达标**。上述架构上的数值一致性与速度均未在本次验证中测量；未进行链接，也未启动任何 GPU 推理。
