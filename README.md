# NInfer HY-MT3 适配版（hyv3 / hymt3）

本仓库是 [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all) 的 fork，`hymt3` 分支只针对
**HY-MT3-30B-A3B**（NInfer 模型族 **HYV3**）做适配、调优与验证。NInfer 最初由
[Neroued/ninfer](https://github.com/Neroued/ninfer) 发展而来；上游项目与贡献者署名见
[CONTRIBUTORS.md](CONTRIBUTORS.md)，许可证见 [LICENSE](LICENSE)（Apache-2.0）。

> [!IMPORTANT]
> **本分支只适配 HY-MT3。** 上游仓库中的其他模型族（Qwen、Gemma、Flint、DeepSeek、Inkling 等）、
> 视觉/视频、投机解码、流水线并行等能力可能仍保留在源码树或历史文档中，但本分支未对它们做适配、
> 测试或性能验证，不保证可运行，也不提供支持。需要其他模型请使用上游 NInfer-all。

## 验证状态

| 环境 | 状态 |
|---|---|
| RTX 50 系（`sm_120a`），Windows 11 x64，CUDA 13.3（nvcc 13.3.33），Visual Studio 2022 Build Tools（MSVC 14.44） | **实际运行验证**，测试卡为 RTX 5070 Ti 16 GB |
| 其他 GPU 架构（`sm_60`/`sm_61`/`sm_70`/`sm_75`/`sm_80`/`sm_86`/`sm_89`） | 只通过编译测试，**没有实际运行过** |
| 其他 CUDA 版本（如 CUDA 12.8） | 只通过编译测试，**没有实际运行过** |
| Linux、其他 Windows/驱动组合 | 未验证 |

- 编译测试覆盖范围与限制见 [HYV3 产品文档](docs/hy-mt3/product/hyv3.md) 和
  [跨架构编译验证报告](docs/hy-mt3/reports/measurement/HY-MT3-APEX-compact核跨架构编译验证2026-12-26.md)；
  编译通过不代表 GPU 运行、数值或性能可用。
- 现有测量均围绕 RTX 5070 Ti 16 GB / Windows / CUDA 13.3 / `sm_120a`；其他显卡、其他 CUDA 版本和
  Linux 上的表现未测量。
- 翻译质量验证是有限样本（24 条真实负载、110 题盲评等），不等同于大规模人工或 COMET 质量认证；
  已知限制见产品文档的 “Not yet verified”。

## 预编译 Release

[Releases](https://github.com/qwased/ninfer-all-hymt3/releases) 提供 Windows x64 预编译产物；模型权重
不包含在 Release 中。

- `ninfer-serve.exe`：NInfer HYV3 HTTP 服务端，N5 构建（RTX 50 系 `sm_120a`，CUDA 13.3），
  SHA-256 `79fd6532e359759c9aaafafedbad63a25b389ec48c8d0f5be18a84cd17b7d9e0`。
  `--version` 报告 `ninfer-serve 2026-12-14.1+2026-12-14.1-57-g4c9ca4f1a-dirty (nvcc 13.3.33, 120a)`。
- `ninfer-all-hymt3-win-x64-cuda13.3-sm120a.zip`：可直接解压的完整运行包，包含
  `ninfer-serve.exe`、FFmpeg/压缩相关 DLL、`cublas64_13.dll`/`cublasLt64_13.dll`、许可证文件和
  发布说明。建议普通用户直接使用这个包。

Release 运行要求：Windows 11 x64、RTX 50 系显卡（其他架构未验证）、支持 CUDA 13 的 NVIDIA 驱动、
Microsoft Visual C++ 2022 x64 运行库。模型需自行转换，见下节。

## 快速开始

### 1. 准备模型制品

转换脚本需要 HY-MT3-30B-A3B 的 Hugging Face 发布目录（`config.json`、`tokenizer.json`、
`tokenizer_config.json`、`chat_template.jinja`、`generation_config.json`）以及 llama.cpp 格式的
GGUF 文件。仓库不包含权重，也不包含真实翻译语料。在仓库根目录用 Python 3.11（本机构建使用
`.venv-hyv3`）执行：

```powershell
# IQ2 制品
.venv-hyv3\Scripts\python.exe -m tools.convert --model <release-dir> --recipe hyv3_gguf `
  --source gguf=<gguf> --name Hy-MT3-30B-A3B-IQ2 --out models/hyv3/validated/Hy-MT3-30B-A3B-IQ2.ninfer

# APEX-I-Mini 制品
.venv-hyv3\Scripts\python.exe -m tools.convert --model <release-dir> --recipe hyv3_gguf `
  --source gguf=<gguf> --name Hy-MT3-30B-A3B-APEX-I-Mini --out models/hyv3/validated/Hy-MT3-30B-A3B-APEX-I-Mini.ninfer

# APEX-I-Compact 制品
.venv-hyv3\Scripts\python.exe -m tools.convert --model <release-dir> --recipe hyv3_gguf `
  --source gguf=<gguf> --name Hy-MT3-30B-A3B-APEX-I-Compact --out models/hyv3/validated/Hy-MT3-30B-A3B-APEX-I-Compact.ninfer
```

三种制品使用相同张量名和形状，只改变存储格式；逐字节校验方式、显存和已知数值行为见
[产品文档](docs/hy-mt3/product/hyv3.md)。

### 2. 启动服务

使用仓库内的启动脚本（默认从仓库根解析 `build-hyv3-ab\apps\Release\ninfer-serve.exe` 和
`models\hyv3\validated\`，可用 `-Server` / `-Model` 覆盖；`-DryRun` 只打印命令）：

```powershell
# IQ2 12 路（默认端口 30000，prefix cache 1 MiB）
.\docs\hy-mt3\reference\launch\start-ninfer-iq2.cmd

# APEX-I-Compact 8 路（默认端口 30000，prefix cache 1 MiB）
.\docs\hy-mt3\reference\launch\start-ninfer-apex-i-compact.cmd

# APEX-I-Mini 12 路（默认端口 30000，prefix cache 默认关闭）
.\docs\hy-mt3\reference\launch\start-ninfer-apex-i-mini.cmd
```

使用 Release 包时可直接传路径：

```powershell
.\docs\hy-mt3\reference\launch\start-ninfer-iq2.cmd `
  -Server <解压目录>\ninfer-serve.exe `
  -Model <模型目录>\Hy-MT3-30B-A3B-IQ2.ninfer
```

也可以用 `ninfer-serve.exe --config` 直接加载配置（从仓库根目录运行）：

```powershell
ninfer-serve.exe models\hyv3\validated\Hy-MT3-30B-A3B-IQ2.ninfer --config configs\hyv3-iq2-12lane.ini `
  --host 127.0.0.1 --port 30000
```

启动脚本默认监听 `http://127.0.0.1:30000/v1`（OpenAI 兼容）；直接运行 `ninfer-serve.exe` 且未传 `--port`
时默认端口为 8080。启动脚本的模型 id 为 `hy-mt3-30b-a3b`，配置文件内为 `hyv3`。这是一个开放端口无内置鉴权，
绑定 `0.0.0.0` 前请自行加访问控制。
采样参数按官方推荐映射为 `temperature=0.7, top_p=1.0, top_k=64, min_p=0`（NInfer 最宽候选数为 64）。

### 3. 运行配置

| 配置 | 制品 | 并发 | 上下文 | INT8 KV 池 | 前缀缓存 |
|---|---|---:|---:|---:|---|
| [`configs/hyv3-iq2.ini`](configs/hyv3-iq2.ini) | IQ2 | 8 | 20,480 | 24,576 | 关（`0`） |
| [`configs/hyv3-iq2-12lane.ini`](configs/hyv3-iq2-12lane.ini) | IQ2 | 12 | 20,480 | 31,232 | 1 MiB |
| [`configs/hyv3-apex-mini.ini`](configs/hyv3-apex-mini.ini) | APEX-I-Mini | 12 | 20,480 | 31,232 | 关（`0`） |
| [`configs/hyv3-apex-compact.ini`](configs/hyv3-apex-compact.ini) | APEX-I-Compact | 8 | 20,480 | 22,528 | 1 MiB |

这些工作点按 RTX 5070 Ti 16 GB 显存标定：
- IQ2 权重约占 12,472.8 MiB，16 GB 卡最多容纳约 31,232 token INT8 池；
- APEX-I-Mini 权重约占 10,749.1 MiB，余量较大；
- APEX-I-Compact 权重约占 13,387.9 MiB，22,528 池加载后仅余约 161 MiB，不建议再增大池。

其它显存大小、并发和上下文组合请先按产品文档估算；显存不足时可用
`--expert-residency host|disk` 作为内存回退（吞吐会下降，且默认不走 CUDA Graphs）。

## 模型与能力范围

HY-MT3-30B-A3B 是 30B 参数翻译混合专家模型：48 个 block、hidden 2048、32 个 query head / 4 个 KV
head、head_dim 128；block 0 为 dense SwiGLU，block 1–47 每 token 路由到 128 个专家中的 8 个并带一个
共享专家。NInfer 以独立 HYV3 模型族运行它，权重保持 GGUF 的块格式不重排；支持 IQ2、APEX-I-Mini、
APEX-I-Compact 三种制品布局和 D128 INT8-G64 / BF16 分页 KV。

当前支持范围：
- 文本翻译对话（OpenAI 兼容 `/v1/chat/completions` 等 NInfer 服务接口）；推荐 `--no-thinking`。
- `--kv-dtype int8`（INT8-G64）或 `bf16`；`--max-concurrency` 最高 64，但 16 GB 卡按上表工作点运行。
- 设备/主机/磁盘专家驻留（`--expert-residency device|host|disk`），默认 `device`。
- 共享 64-token KV 前缀缓存（`--prefix-cache-mib N`；IQ2 12 路和 Compact 默认 1 MiB，Mini 和全局默认关闭）。
- **不支持** MTP、视觉、视频、草稿模型、旋转位置缩放、流水线并行；`--spec` 等上游其他族能力未适配。
- 前缀缓存/自回归生成不保证逐字可复现；已知质量边界（例如 Compact 的前缀缓存质量未单独做大样本复核）
  见产品文档。

更完整的几何、显存表、逐轮优化和测量数据见 [`docs/hy-mt3/product/hyv3.md`](docs/hy-mt3/product/hyv3.md)。

## 从源码构建

本分支的实际验证环境为 Windows 11 x64 + Visual Studio 2022 Build Tools（MSVC 14.44）+ CUDA 13.3 +
CMake + vcpkg（提供 FFmpeg）。通用前置条件和工具链约束见 [docs/build-windows.md](docs/build-windows.md)。

本机使用的构建目录为 `build-hyv3-ab`，架构 `120a`：
```powershell
# 配置（按 docs/build-windows.md 设置 vcpkg/FFmpeg 路径）
cmake -S . -B build-hyv3-ab -G "Visual Studio 17 2022" -A x64 `
  -DCMAKE_CUDA_ARCHITECTURES=120a -DNINFER_VCPKG_TREE=<vcpkg_installed\x64-windows>

# 构建服务端
cmake --build build-hyv3-ab --config Release -j --target ninfer-serve
# 或（脚本只适用于已配置好的本机构建树，需已安装 VS 2022 BuildTools）
.\.build-hyv3-ab.bat ninfer-serve
```

产物位于 `build-hyv3-ab\apps\Release\ninfer-serve.exe`，同目录需有随构建部署的 FFmpeg/压缩 DLL；
运行时还需要 CUDA 13 的 `cublas64_13.dll` / `cublasLt64_13.dll`（Release 包中已附带）。
其他架构（`sm_86` 等）的编译支持以 CMake 选项为准，但本分支未在实际 GPU 上运行过。

## 文档与目录

- [`docs/hy-mt3/README.md`](docs/hy-mt3/README.md) — HY-MT3 / HYV3 文档与实验索引（当前入口、历史计划与报告）。
- [`docs/hy-mt3/product/hyv3.md`](docs/hy-mt3/product/hyv3.md) — **当前产品事实来源**：模型几何、制品格式、
  转换、运行配置、显存、测量、已知限制。
- [`docs/hy-mt3/reference/launch/`](docs/hy-mt3/reference/launch/) — IQ2 / APEX-I-Mini / APEX-I-Compact 启动脚本。
- [`docs/hy-mt3/reference/`](docs/hy-mt3/reference/) — llama.cpp 数值语义对照、WSL/SGLang 参考部署（外部基线）。
- [`docs/hy-mt3/workload-suite/`](docs/hy-mt3/workload-suite/) — 真实负载回放/录制/分析工具（真实翻译语料不随仓库分发，
  需按 [`data/README.md`](docs/hy-mt3/workload-suite/data/README.md) 自行准备）。
- [`docs/hy-mt3/reports/`](docs/hy-mt3/reports/) — 优化历程、测量和审阅报告（历史证据，部分候选已判停/回退）。
- `src/models/hyv3/`、`src/runtime/engine/hyv3_core*`、`tools/convert/hyv3.py`、`tests/models/hyv3/` — HYV3 实现、
  转换器与测试。
- 上游引擎文档（仅作参考，本分支只验证 HYV3 路径）：[Engine 架构](docs/maintainer/engine-architecture.md)、
  [CLI](docs/cli.md)、[HTTP 服务](docs/serving.md)、[Windows 构建](docs/build-windows.md)。

## 数据脱敏

本公开分支的文档、配置、日志和脚本已做脱敏处理：
- 移除了本机绝对路径、用户名、WSL 私有工作目录和本机主机信息；文档中的 `<repo>`、`<workspace>`、
  `<user-home>`、`<wsl-*>` 等是占位符，请在使用时替换。
- 移除了真实翻译语料、录制请求原文（含受版权保护的小说原文和用户数据）；`docs/hy-mt3/workload-suite/data/`
  只保留数据格式说明，`docs/hy-mt3/MANIFEST.csv` 只保留分类、归档相对路径、状态、大小和修改时间。
- 仓库中未包含 API key、token 或密码；公开的示例中只有 `127.0.0.1` 本机地址。

如果发现仍有个别脱敏遗漏，欢迎通过 issue 指出。

## 许可证与署名

本项目沿用上游的 [Apache License 2.0](LICENSE)。NInfer-all 及多个 fork 的贡献者署名见
[CONTRIBUTORS.md](CONTRIBUTORS.md)。Release 包内附带的 FFmpeg、zlib、zstd、mbedTLS 等第三方组件遵循
各自许可证，NVIDIA cuBLAS 运行库遵循 NVIDIA CUDA Toolkit EULA（详见 Release 包内许可证文件）。
