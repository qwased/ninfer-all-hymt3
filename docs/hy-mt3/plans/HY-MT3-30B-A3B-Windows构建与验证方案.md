# ninfer-all 本机构建/验证方案（只读核对）

> 来源：子代理 `01a25176-5ff1-752d-8c5e-afd19194aa65`（会话 `<user-home>\.pi\agent\sessions\--D--ninfer--\2026-12-07T17-04-02-034Z_01a25176-5ff1-752d-8c5e-afd19194aa65.jsonl`），2026-12-07T17:47:52Z 完成；主会话 v0.2 收口时并入 `HY-MT3-30B-A3B-ninfer-Windows-兼容适配计划.md` §2.4/§12/§14。
> 证据等级：**B** —— 最小 CMake/NVCC 探针已验证 `sm_120a`；项目尚未执行全量 configure/build/ctest。

> 本次未修改 `<repo>`；临时 CMake/NVCC 探针均放在 `%TEMP%` 并已清理。  
> 结论先行：**推荐路线 B：手工 CMake + Ninja + VS2022 14.44 + CUDA 13.3.33 + `-DCMAKE_CUDA_ARCHITECTURES=120a`**。已用最小工程验证该组合能生成并链接 `sm_120a` 设备代码。

---

## 0. 本机实际环境

| 项目 | 实测值 |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Ti，16303 MiB，compute capability **12.0**，WDDM；驱动 **621.47**，CUDA UMD 13.5 |
| CPU / RAM / OS | i5-14600K，14C/20T；48 GB；Windows 11 专业版 10.0.26300 |
| CUDA | `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8`（V12.8.93，PATH 中排第一）；`v13.3`（V13.3.33）；另有 v12.3；**没有 v12.9 / v13.4** |
| VS2022 | `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools`，17.14.45，MSVC toolset **14.44.35207**（`cl` 报告 19.44.35230） |
| VS2026 | 实际也存在：`C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools`，18.12.1，MSVC **14.52.37025**（不是脚本默认的 Community 路径） |
| CMake | 不在 PATH。VS2022 自带 **3.31.6-msvc6**；vcpkg 工具目录有 **4.4.3**；两者都能处理 `120a`（已做最小配置验证） |
| Ninja | 不在 PATH。VS2022: `...\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe`，**1.12.1**；VS2026: 同位置 **1.13.2** |
| vcpkg | `D:\vcpkg`，vcpkg 版本 2026-09-26；**`D:\vcpkg\installed\x64-windows` 实际不存在**，`vcpkg list` 显示未安装任何包；`packages` 下只有 staging 产物 |
| Mbed TLS | `third_party\media-sources` 不存在，需首次下载；GitHub / MacPorts 两个 URL 均返回 HTTP 200，文件约 7.55 MB |
| Python | 默认 `python` 是 3.15.2；Python **3.11.18** 位于 `<user-home>\AppData\Roaming\uv\python\cpython-3.11.18-windows-x86_64-none\python.exe`；目前无 `jinja2`/`numpy`/`torch` 等测试依赖 |
| 其他 | LongPathsEnabled=1；7-Zip 在 `C:\Program Files\7-Zip\7z.exe`（不在 PATH） |

关键探针结果：

- `nvcc 13.3.33` + VS2022 14.44 编译 `-arch=sm_120a`，并用 CMake 3.31.6 / Ninja 配置、构建、链接、运行成功。
- CMake 生成的编译参数为：  
  `--generate-code=arch=compute_120a,code=[sm_120a]`
- 对生成物执行 `cuobjdump --list-elf` 得到：  
  `ELF file 1: probe.1.sm_120a.cubin`
- 但 `nvcc 13.3.33` + **VS2026 14.52** 的同类探针失败：`nvcc error : 'cudafe++' died with status 0xC0000005 (ACCESS_VIOLATION)`。因此本机不要把 VS2026 作为 CUDA 13.3 的主路线。

---

## 1. 文档要求与本机差异

### 1.1 `120a` 的版本/架构守卫

- `<repo>/CMakeLists.txt:32-35` 只接受精确的 `70|75|80|86|89|120a`。  
  **命令行必须写 `-DCMAKE_CUDA_ARCHITECTURES=120a`；写 `120a-real` 会在这里直接 `FATAL_ERROR`。**
- `CMakeLists.txt:11-13` 默认是 `86`；`CMakePresets.json:6-15` 也没有设置 CUDA 架构，所以使用 preset 时必须额外覆盖。
- `CMakeLists.txt:68-78`：`120a` 要求 CUDA **>= 13.1**；13.3.33 通过，CUDA 12.8 被拒绝。
- `CMakeLists.txt:80-95`：拒绝 CUDA 13.2.0 / 13.2.1；13.3.33 不在拒绝范围。
- `CMakeLists.txt:283-289`：MSVC 最低 19.44；本机 19.44.35230 通过。
- `CMakeLists.txt:166-194`：`NINFER_CUDA_PTX` 的 PTX 架构候选列表是 `89 86 80 75 70`，**不含 120a**。因此：
  - 命令行输入 `120a`
  - CMakeLists 内部把它转成 `120a-real`
  - 最终只生成 `sm_120a` SASS，不生成 `compute_120a` PTX；这是项目有意的行为，不是配置错误。

### 1.2 文档自身的矛盾

- `docs/build-windows.md:34-35` 声称 `120a` 需要 **VS2026 + CUDA 13.1+**；
- 但同文件 `docs/build-windows.md:208-213` 又写明 Native release workflow 使用 **VS2022 + Ninja** 构建 CUDA 13.4 的 `75;80;86;89;120a` 包；
- 代码本身只检查 `MSVC >= 19.44` 与 `CUDA >= 13.1`（`CMakeLists.txt:74-78,283-289`），并不要求 VS2026。  
  **本机实测 VS2022 14.44 + CUDA 13.3.33 可以构建 `120a`；文档第 34-35 行应增加这一兼容组合，或注明“未列入官方支持矩阵但本机验证可用”。**

### 1.3 构建脚本默认值与本机不符

`scripts/build-native.bat`：

```text
16: NINFER_VCVARS = C:\Program Files\Microsoft Visual Studio\18\Community\...
17: NINFER_GENERATOR = Visual Studio 18 2026
18: NINFER_CUDA_PATH = ...\CUDA\v13.4
19: NINFER_VCPKG_ROOT = C:\vcpkg
```

本机实际：

- VS2026 BuildTools 在 `C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools`，不是 `C:\Program Files\Microsoft Visual Studio\18\Community`；
- 没有 CUDA v13.4，只有 v13.3；
- 没有 `C:\vcpkg`，只有 `D:\vcpkg`；
- `build-native.bat:43-44` 固定使用 `-A x64` 和 `-T "cuda=%CUDA_PATH%"`。这两个参数只适用于 Visual Studio 生成器；若把 `NINFER_GENERATOR` 改为 `Ninja`，CMake 会报“Ninja does not support platform/toolset specification”。

`scripts/build.ps1`：

- `build.ps1:33` 的 `ValidateSet` 只有 `75/80/86/89`，**不能传入 `120a`**；
- `build.ps1:67-70` 只查找 CUDA 12.8 / 12.9，不支持 13.3；
- `build.ps1:117-118` 没有传 `NINFER_VCPKG_TREE`，而 `cmake/Dependencies.cmake:78-90` 要求 Windows 构建必须有 vcpkg toolchain 或 triplet tree；
- 当前环境没有 `VCPKG_ROOT`/`VCPKG_TARGET_TRIPLET`，且 `D:\vcpkg\installed\x64-windows` 不存在，所以 **build.ps1 当前连配置阶段都过不去**。

`docs/build-windows.md:10-15` 和 `AGENTS.md:160` 的 **“no Windows test host”** 与当前本机事实不符；`docs/build-windows.md:155` 也有类似表述。这是本次 AGENTS 本地化的重点。

---

## 2. 三条构建路线与推荐

### 路线 A：`scripts\build.ps1`（VS2022 + CUDA 12.8 + Ninja）

可用命令形态：

```bat
set "VCPKG_ROOT=D:\vcpkg"
set "VCPKG_TARGET_TRIPLET=x64-windows"
powershell -ExecutionPolicy Bypass -File .\scripts\build.ps1 -Arch 89 -Target ninfer-serve
```

但：

- `-Arch 120a` 在 PowerShell 参数绑定阶段就被 `ValidateSet` 拒绝（`build.ps1:33`）；
- 即使改脚本允许 120a，`CudaCandidates` 仍会选 CUDA 12.8，CMakeLists 在 `CMakeLists.txt:74-78` 拒绝；
- `D:\vcpkg\installed\x64-windows` 不存在，必须先用 classic 模式安装，或改脚本传 `NINFER_VCPKG_TREE`；
- 因此 A **不能产出本机需要的 120a 二进制**。`-Arch 89` 只能作为兼容性 smoke；89 build 即使带 compute_89 PTX 能在 12.0 卡上 JIT，也不是 native 120a，且缺少 Blackwell FP8/NVFP4 路由。

**结论：不推荐 A 作为 5070 Ti 的正式构建路线。**

### 路线 B：手工 CMake/Ninja + VS2022 14.44 + CUDA 13.3 + 120a（推荐）

前置步骤：

```bat
cd /d <workspace>\ninfer-all
D:\vcpkg\vcpkg.exe install --triplet x64-windows
```

然后建立 `build-120a.cmd`（可放在临时目录或仓库根，仓库根下 `build-*` 已被 `.gitignore` 忽略）：

```bat
@echo off
setlocal
set "VS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.44
if errorlevel 1 exit /b 1

set "CUDACXX=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\nvcc.exe"
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3"
set "CMAKE=%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
set "NINJA=%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja"
set "PATH=%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;%NINJA%;%PATH%"

cd /d <workspace>\ninfer-all

"%CMAKE%" -DNINFER_MEDIA_SOURCES_DIR="third_party/media-sources" ^
  -DNINFER_MEDIA_SOURCES_ONLY=MBEDTLS -P cmake\FetchMediaSources.cmake
if errorlevel 1 exit /b 1

"%CMAKE%" -S . -B build-120a -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_CUDA_ARCHITECTURES=120a ^
  -DCMAKE_CUDA_COMPILER="%CUDACXX%" ^
  -DCUDAToolkit_ROOT="%CUDA_PATH%" ^
  -DNINFER_VCPKG_TREE="%CD%\vcpkg_installed\x64-windows" ^
  -DNINFER_MEDIA_SOURCES_DIR="%CD%\third_party\media-sources" ^
  -DBUILD_TESTING=ON ^
  -DNINFER_BUILD_BENCHMARKS=OFF ^
  -DNINFER_SHARED_RUNTIME=OFF ^
  -DNINFER_SM120_NATIVE=OFF ^
  -DPython3_EXECUTABLE="<user-home>\AppData\Roaming\uv\python\cpython-3.11.18-windows-x86_64-none\python.exe"
if errorlevel 1 exit /b 1

"%CMAKE%" --build build-120a --target ninfer-serve --parallel 8
```

说明：

- `-DCMAKE_CUDA_ARCHITECTURES=120a` 是用户输入值；CMakeLists 内部生成 `120a-real`，最终 `build.ninja` 中应看到 `arch=compute_120a,code=[sm_120a]`。
- `-DNINFER_SM120_NATIVE=OFF` 是默认值。首次不要开 `ON`：120a 默认走 `NINFER_SM8X_COMPAT` 兼容路径（`CMakeLists.txt:102-117`），这是项目当前测试过的路径；native 120a 路由是独立未完全验证的路径。
- `-DNINFER_SHARED_RUNTIME=OFF` 时产物在 `build-120a\apps\ninfer-serve.exe`；若改为 `ON`，产物在 `build-120a\portable\ninfer-serve.exe`，适合后续打包。
- 首次构建只用 `ninfer-serve` 目标，避免同时编译全部 tests/benchmarks。

后续测试目标：

```bat
"%CMAKE%" --build build-120a --parallel 8
```

### 路线 C：包装/修改 `scripts\build-native.bat`

#### C1：不改脚本，只用环境变量切到 VS2022 生成器（可用，但不是 Ninja）

```bat
set "NINFER_VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set "NINFER_GENERATOR=Visual Studio 17 2022"
set "NINFER_CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3"
set "NINFER_VCPKG_ROOT=D:\vcpkg"
set "PATH=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;%PATH%"

scripts\build-native.bat configure
scripts\build-native.bat target ninfer-serve
```

我用最小 VS 2022 工程验证了：`Visual Studio 17 2022 + -T cuda=...v13.3 + CMAKE_CUDA_ARCHITECTURES=120a-real` 能配置成功并生成 `sm_120a`。所以 C1 可行，但它是 **MSBuild** 路线，不如 B 的 Ninja 可控。

#### C2：改成 Ninja（必须改脚本第 43-44 行）

不能只设置 `NINFER_GENERATOR=Ninja`，因为 `build-native.bat:43-44` 的 `-A x64` / `-T "cuda=..."` 与 Ninja 冲突。需要：

1. 删除 `-A x64` 和 `-T "cuda=%CUDA_PATH%"`；
2. 增加 `set "CUDACXX=%NINFER_CUDA_PATH%\bin\nvcc.exe"`（否则 PATH 中 v12.8 的 nvcc 会被选中）；
3. 保留 `-DNINFER_VCPKG_TREE=...` 与 `-DCMAKE_CUDA_ARCHITECTURES=120a`。

**推荐顺序：B > C1 > C2 > A。**

### 预期耗时（本机 i5-14600K / 48 GB）

- vcpkg：若命中 `%LOCALAPPDATA%\vcpkg\archives` 中的 FFmpeg 8.1.2#3 缓存，约 **1–5 分钟**；若需源码重建 FFmpeg，约 **20–60 分钟**。
- Mbed TLS 下载 + 编译：**1–3 分钟**。
- CMake configure：**10–30 秒**。
- `ninfer-serve` 首次构建：建议预留 **3–8 小时**。仓库明确不给整体编译时间上界（`docs/build-windows.md:217-220`）；重型 attention 单元单个就可能 66–75 分钟（`docs/maintainer/build-system.md:429`）。
- 全量 tests / benchmarks：再加 **3–10 小时**；`ninfer_tests` 是单个大 bundle（`tests/README.md:32-35`），链接池又是单槽串行（`CMakeLists.txt:351-353`）。

建议先 `--parallel 8`，内存压力大时降到 `4`；可加 `-DNINFER_NVCC_SPLIT_COMPILE=2` 让单个重单元用 2 线程，但会乘上并行数。

### 常见错误与修复

| 错误 | 原因 / 修复 |
|---|---|
| `nvcc fatal : Cannot find compiler 'cl.exe' in PATH` | 没有进入 VS 环境；先 `call vcvars64.bat -vcvars_ver=14.44` |
| `C1189: unsupported Microsoft Visual Studio version!` | 用 CUDA 12.8 配了 VS2026 v145；改用 VS2022 14.44，或改用 CUDA 13.3 |
| `cudafe++ died with status 0xC0000005` | 本机实测：**VS2026 14.52 + CUDA 13.3.33** 失败；改用 VS2022 14.44 |
| `A build with 120a needs CUDA 13.1 or newer` | `CUDACXX`/`CUDA_PATH` 仍指向 v12.8；显式设置到 v13.3 |
| `NInfer supports CMAKE_CUDA_ARCHITECTURES ... got '120a-real'` | 命令行误写 `120a-real`；只写 `120a` |
| `A Windows build takes FFmpeg from vcpkg` | 没有 `NINFER_VCPKG_TREE` 或环境变量；先 `vcpkg install`，再传 tree |
| `... mbedtls-4.3.0.tar.bz2 is missing` | 运行 `cmake -P cmake/FetchMediaSources.cmake` 或手动放归档 |
| 运行时报 `0xC0000135` / 找不到 `z.dll` | FFmpeg 运行时 DLL 没被 staging；确认 `NINFER_VCPKG_TREE` 指向完整 `vcpkg_installed\x64-windows`，不要指向 `packages\ffmpeg_x64-windows`（该 staging 目录没有 zlib 的 `z.dll`） |
| 找不到 `cublas64_13.dll` | 把 `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\x64` 加入 PATH；或考虑 `NINFER_STATIC_CUDA_LIBS=ON` |
| `cmake` / `ninja` 找不到 | 使用上文 VS2022 完整路径，或加入 PATH |
| C1060 / ptxas / LNK1102 内存不足 | 降低 `--parallel`；关闭其他占用内存的程序；链接池本身已单槽串行 |
| 长路径错误 | 本机 LongPathsEnabled=1；仍出错时把 build 目录缩短为 `<workspace>\build120a` |

---

## 3. vcpkg 已安装包核对

### 3.1 现状

- `D:\vcpkg` 存在，版本 `2026-09-26`；
- **`D:\vcpkg\installed\x64-windows` 实际不存在**；`D:\vcpkg\installed` 只有 `vcpkg\info`、`updates` 等元数据；
- `D:\vcpkg\vcpkg.exe list --triplet x64-windows` 输出：`No packages are installed.`
- `D:\vcpkg\packages` 有 11 个 staging 目录，其中：
  - `ffmpeg_x64-windows`：170 MB，包含 `include/libavformat/avformat.h`、`lib/avformat.lib`、`avcodec.lib`、`avutil.lib`、`swscale.lib`、`bin/avformat-62.dll` 等；
  - `zlib_x64-windows`：有 `bin/z.dll`、`lib/z.lib`；
  - `pkgconf_x64-windows`：有 `pkgconf-8.dll`。
- `D:\vcpkg\buildtrees\ffmpeg` 的源码目录是 `n8.1.2-...`，说明 staging 包来自 FFmpeg **8.1.2**；
- `%LOCALAPPDATA%\vcpkg\archives\35\...zip` 与 `97\...zip` 的 `CONTROL` 均显示：`Package: ffmpeg; Version: 8.1.2; Port-Version: 3`。

`vcpkg install --dry-run` 解析结果为：

```text
ffmpeg[avcodec,avdevice,avfilter,avformat,core,swresample,swscale,zlib]:x64-windows@8.1.2#3
ffmpeg-bin2c:x64-windows@8.1.1
pkgconf:x64-windows@3.0.3
zlib:x64-windows@1.3.2#1
...
```

这与 `vcpkg.json:5` 的 baseline `4bca8fd8654e5ba76f92661db7bfe954768ad8ef` 对应，且与已有 cache/package 版本一致。

### 3.2 需要执行的安装命令

推荐 manifest 模式（在仓库中执行）：

```bat
cd /d <workspace>\ninfer-all
D:\vcpkg\vcpkg.exe install --triplet x64-windows
```

安装后应存在：

```text
<workspace>\ninfer-all\vcpkg_installed\x64-windows\include\libavformat\avformat.h
<workspace>\ninfer-all\vcpkg_installed\x64-windows\lib\avformat.lib
<workspace>\ninfer-all\vcpkg_installed\x64-windows\bin\avformat-62.dll
<workspace>\ninfer-all\vcpkg_installed\x64-windows\bin\z.dll
```

如果希望使用你原来的 classic 树 `D:\vcpkg\installed\x64-windows`：

```bat
D:\vcpkg\vcpkg.exe install --classic --triplet x64-windows "ffmpeg[zlib]" pkgconf
```

然后把 `NINFER_VCPKG_TREE` 指向 `D:\vcpkg\installed\x64-windows`。但 classic 模式会使用当前 vcpkg 工作树的 FFmpeg 9.0.2 端口，和项目 baseline 的 8.1.2#3 不完全一致；**优先用 manifest 模式**。

### 3.3 网络/镜像建议

- `vcpkg` 的 FFmpeg 源码已缓存在 `D:\vcpkg\downloads\ffmpeg-ffmpeg-n8.1.2.tar.gz`，通常不需要再下载；二进制缓存也已有 FFmpeg 8.1.2#3，正常安装大概率很快。
- 如需代理：设置 `HTTP_PROXY` / `HTTPS_PROXY`；vcpkg 会读取（其输出已提示 `Using %HTTP(S)_PROXY%`）。
- Mbed TLS 归档：`cmake/MediaSources.cmake:30-35` 已配置 GitHub 和 MacPorts 两个 URL，均返回 200：
  - `https://github.com/Mbed-TLS/mbedtls/releases/download/mbedtls-4.3.0/mbedtls-4.3.0.tar.bz2`
  - `https://distfiles.macports.org/mbedtls4/mbedtls-4.3.0.tar.bz2`
  - 若 CMake 下载失败，手动下载其中任一文件到 `<workspace>\ninfer-all\third_party\media-sources\mbedtls-4.3.0.tar.bz2`，并确认 SHA-256 为 `1c87cba094cb40f097ebe0eba440a74939b71dab4e1d0d566bc90749ff381d18`。
- 不建议升级/切换 `D:\vcpkg` 到最新 master；项目 `vcpkg.json` 已固定 baseline，避免 FFmpeg 版本漂移。

---

## 4. 构建最小目标与验证计划

### 4.1 构建 `ninfer-serve`

使用路线 B。

```bat
cd /d <workspace>\ninfer-all
build-120a.cmd
```

预期产物：

```text
<workspace>\ninfer-all\build-120a\apps\ninfer-serve.exe
```

如果配置了 `NINFER_SHARED_RUNTIME=ON`，产物在：

```text
<workspace>\ninfer-all\build-120a\portable\ninfer-serve.exe
```

### 4.2 `--help` / `--version`

```bat
build-120a\apps\ninfer-serve.exe --help
build-120a\apps\ninfer-serve.exe --version
```

- `--help` 可在没有 NVIDIA 驱动时运行：`src/core/CMakeLists.txt:24-30` 对 `nvcuda.dll` 使用 `/DELAYLOAD`；`docs/build-windows.md:24-25` 也说明这一点。
- `--version` 在 `apps/serve/main.cpp:236-241` 打印：`ninfer-serve <NINFER_VERSION>+<NINFER_BUILD_ID> (NINFER_TOOLCHAIN)`。
- 正常值应类似：`(nvcc 13.3.33, 120a)`；如果出现 `12.8` 或 `86`，说明选错了 CUDA 或架构。
- 同样检查 `build-120a\generated\ninfer_build_id.h`，其中应有 `NINFER_VERSION`、`NINFER_BUILD_ID`、`NINFER_TOOLCHAIN`（`cmake/GenerateBuildId.cmake:115`）。

### 4.3 确认 `sm_120a` 设备镜像

使用 **CUDA 13.3 的 cuobjdump**，不要用 PATH 上可能先找到的 12.8：

```bat
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\cuobjdump.exe" ^
  --list-elf build-120a\apps\ninfer-serve.exe | findstr /i "sm_120a"
```

预期看到类似：

```text
ELF file 1: <...>.sm_120a.cubin
```

如果启用了 `NINFER_WINDOWS_KERNEL_DLL=ON`，同时检查：

```bat
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\cuobjdump.exe" --list-elf build-120a\portable\backends\cuda13\ninfer_kernels.dll | findstr /i "sm_120a"
```

另外可用 `dumpbin /headers` 检查 PE `SizeOfImage` 不超过 `0x77000000`（1904 MiB）；`docs/build-windows.md:226-235` 说明超过时 Windows 加载会报 error 193。

### 4.4 GPU 启动

工作区目前 **没有 `.ninfer` artifact**，需要先下载/转换。最直接：

```bat
cd /d <workspace>\ninfer-all
scripts\download-model.bat qwen38-27b
```

该脚本下载 19.0 GiB 的 `models\qwen3_8_27b.ninfer`（`download-model.bat:84`），并校验 SHA-256。

16 GB 卡上官方 Qwen3.8-27B 需要 `--embedding-q4 --lm-head-q4`（文档给出 14.7 GiB 权重：`docs/build-linux.md:286-288`）；`--lm-head-q4` 不能与 DFlash/DFlash2 同用（`src/models/qwen3_5/load/storage_trades.cpp:49`）。首次先小上下文、无 draft：

```bat
build-120a\apps\ninfer-serve.exe models\qwen3_8_27b.ninfer ^
  --model-id qwen3.8-27b ^
  --embedding-q4 --lm-head-q4 ^
  --max-context 4096 --kv-capacity 4096 ^
  --kv-dtype rk8v4 --gdn-state-fp16 ^
  --host 127.0.0.1 --port 8080
```

如果 OOM：关闭桌面程序、把 context 降到 2048；或改用 RTX 5070 Ti 已实测的 Qwen3.8-27B GSQ-RCO IQ3_S（`docs/gpus.md:48`，`docs/performance/field-reports.md:27-70`）及 `configs\qwen3.8-27b-iq3s-12gb.ini` 的小上下文配置。

启动成功时日志应出现：

```text
engine ready | ... | CUDA sync ... | driver WDDM, hardware-accelerated GPU scheduling ...
```

来源：`src/product/logging/startup_log.cpp:303-311`。

然后检查：

```bat
curl.exe -s http://127.0.0.1:8080/health
curl.exe -s http://127.0.0.1:8080/v1/chat/completions ^
  -H "Content-Type: application/json" ^
  -d "{\"model\":\"qwen3.8-27b\",\"messages\":[{\"role\":\"user\",\"content\":\"1+1=?\"}],\"max_tokens\":8}"
```

### 4.5 必须运行的测试

先构建测试：

```bat
cmake --build build-120a --target ninfer_tests --parallel 8
cmake --build build-120a --target ninfer_jinja_test ninfer_artifact_materialization_test --parallel 8
ctest --test-dir build-120a -N
```

`ctest -N` 才是测试数量的准确来源；`ninfer_tests --list` 可列出 bundle 内程序名（`tests/README.md:32-35`）。

首批必须单独跑：

```bat
ctest --test-dir build-120a -R "^ninfer_wide_math_test$" --output-on-failure
ctest --test-dir build-120a -R "^ninfer_device_test$" --output-on-failure
ctest --test-dir build-120a -R "^ninfer_linear_gguf_test$" --output-on-failure
ctest --test-dir build-120a -R "^ninfer_softmax_attention_test$" --output-on-failure
ctest --test-dir build-120a -R "^ninfer_decode_graph_test$" --output-on-failure
```

各项目的：

- `ninfer_wide_math_test`：验证 MSVC 19.44 的 `core::wide_add` 溢出行为（`CMakeLists.txt:279-288` 明确要求 >=19.44）。
- `ninfer_device_test`：验证 12.0 设备被识别为 `DeviceTier::Blackwell`，并检查 `current_device_blackwell()`（`tests/test_device.cu:56-71`，`src/ops/common/device_tier.cu:21-30`）。
- `ninfer_linear_gguf_test`：验证 GGUF IQ1_S/IQ2_S/IQ3_S 等整数张量核结果；这是 CUDA 13.2.0/13.2.1 曾经翻车的测试（`docs/build-linux.md:31-54`），13.3.33 应通过。
- `ninfer_softmax_attention_test`：基础 attention 覆盖，包括 Blackwell 上 NVFP4/FP8 相关路径。
- `ninfer_decode_graph_test`：CUDA Graph 捕获/重放基础。

全量：

```bat
ctest --test-dir build-120a -j2 --output-on-failure
```

- `-j2` 与 `scripts/build.ps1:126-129` 的单 GPU 并行策略一致；真实模型 GPU 集成测试建议 `-j1` 或按 `tests/README.md:484-485` 串行执行。
- 未设置 artifact 的真实模型测试会按 `SKIP_RETURN_CODE 77` 跳过；这是预期的，不代表通过 GPU 推理。要用真实 artifact：

```bat
set "NINFER_TEST_ARTIFACT=<workspace>\ninfer-all\models\qwen3_8_27b.ninfer"
ctest --test-dir build-120a -R "ninfer_qwen3_5_(prefix|score)_real_test" --output-on-failure
```

Python 相关：

- `ninfer_chat_templates_test` 需要 `jinja2`；当前 Python 3.11 没有安装，全量 ctest 会失败。
- 建议：

```bat
uv venv <workspace>\ninfer-all\.venv --python 3.11
uv pip install --python <workspace>\ninfer-all\.venv\Scripts\python.exe jinja2
```

- `dflash`/`dspine`/`qwen4_exp ngram` 的 Python 测试缺少 `numpy/safetensors/torch/pytest` 时会自行返回 77 跳过；要完整跑再安装这些依赖。
- 配置时把 `-DPython3_EXECUTABLE` 指向 `.venv\Scripts\python.exe`。

### 4.6 `BUILD-INFO.json`

- **本地普通构建不会生成 `BUILD-INFO.json`**；它只在 `scripts\package-release.ps1` 打包时生成（`scripts/package-release.ps1:169-174`）。
- 本地构建的等价信息：
  - `build-120a\generated\ninfer_build_id.h` 中的 `NINFER_VERSION` / `NINFER_BUILD_ID` / `NINFER_TOOLCHAIN`；
  - `ninfer-serve.exe --version` 的输出。
- 若要生成包：

```bat
rem 需要 NINFER_SHARED_RUNTIME=ON；建议同时打开 benchmarks 和 kernel DLL
cmake -S . -B build-120a-pkg -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_CUDA_ARCHITECTURES=120a ^
  -DCMAKE_CUDA_COMPILER="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\nvcc.exe" ^
  -DCUDAToolkit_ROOT="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3" ^
  -DNINFER_VCPKG_TREE="<workspace>\ninfer-all\vcpkg_installed\x64-windows" ^
  -DNINFER_MEDIA_SOURCES_DIR="<workspace>\ninfer-all\third_party\media-sources" ^
  -DBUILD_TESTING=OFF ^
  -DNINFER_BUILD_BENCHMARKS=ON ^
  -DNINFER_SHARED_RUNTIME=ON ^
  -DNINFER_WINDOWS_KERNEL_DLL=ON
cmake --build build-120a-pkg --parallel 8

set "PATH=C:\Program Files\7-Zip;%PATH%"
set "NINFER_BUILD_ROOT=<workspace>\ninfer-all\build-120a-pkg"
powershell -ExecutionPolicy Bypass -File scripts\package-release.ps1
```

打包脚本要求：

- `NINFER_SHARED_RUNTIME=ON`（`package-release.ps1:45-47`）；
- 六个产品 EXE 都存在，包括 `ninfer_bench`（`package-release.ps1:49-53`），所以 `NINFER_BUILD_BENCHMARKS=ON`；
- `cuobjdump` 在构建 CUDA Toolkit 中（`package-release.ps1:108`）；
- `7z` 在 PATH（`package-release.ps1:45`）。

生成位置类似：

```text
<workspace>\ninfer-all\dist\ninfer-windows-x64-cuda13.3-sm120a-<commit12>\BUILD-INFO.json
```

检查：

```powershell
$info = Get-Content <workspace>\ninfer-all\dist\ninfer-windows-x64-cuda13.3-sm120a-<commit12>\BUILD-INFO.json -Raw | ConvertFrom-Json
$info.architectures      # 应为 @('120a')
$info.cuda               # 应为 '13.3'
$info.cuda_compiler      # 应包含 nvcc V13.3.33
$info.validation         # 只说明 device image/--help，不含 GPU inference
```

注意 `package-release.ps1:173` 的 `validation` 明确写着 GPU inference 未测试；`BUILD-INFO.json` 不能代替 4.4 的 GPU 启动和 4.5 的测试。

---

## 5. `AGENTS.md` 本地化修正草案

以下只给草案，不写文件。建议同时修正 `docs/build-windows.md` 的对应段落。

### 5.1 平台范围：`AGENTS.md:28-30`

原文：

> “Every change follows the engineering rules: lossless by default, every model family, every platform, the best measured default, comparable measurements, documentation of the current state, and the test and tooling conventions.”

建议改为：

> “Every change follows the engineering rules: lossless by default, every supported model family, the supported platform matrix, the best measured default, comparable measurements, documentation of the current state, and the test and tooling conventions. The local priority of this checkout is Windows 11 x64 with an RTX 5070 Ti (`sm_120a`); Linux and the other CUDA architectures remain compatibility and CI targets.”

### 5.2 硬件优先级：`AGENTS.md:144-155`

原文摘录：

> “This line builds for **`sm_86`** ... It was tuned on the **NVIDIA GeForce RTX 3090** (24 GB) first ...”

建议改为：

> “This checkout's primary local target is **`sm_120a`** on an RTX 5070 Ti 16 GB (16303 MiB, driver 621.47, CUDA UMD 13.5) with an i5-14600K and 48 GB RAM on Windows 11 26300. `sm_86`, `sm_89`, `sm_75`, `sm_80` and `sm_70` remain supported build and compatibility targets. The RTX 3090 tuning history is provenance, not the local priority: local route and performance claims start from the RTX 5070 Ti. A `120a` build defaults to `NINFER_SM120_NATIVE=OFF` (`NINFER_SM8X_COMPAT` path, including the Blackwell FP8/NVFP4 units); upstream native 120a routes are opt-in and require separate qualification.”

### 5.3 Windows test host 声明：`AGENTS.md:159-161`

原文：

> “Windows builds and their toolchain constraints are in `docs/build-windows.md`; this repository has no Windows test host and the Native release workflow builds native multi-architecture executables but does not run GPU inference.”

建议改为：

> “Windows builds and their toolchain constraints are in `docs/build-windows.md`; this checkout has a Windows 11 x64 test host with an RTX 5070 Ti 16 GB (WDDM, driver 621.47) and runs native Windows builds and CTest locally. The CI host-compile check builds no device code and is not a substitute for device-code or GPU validation; the Native release workflow still does not run GPU inference.”

同步修改 `docs/build-windows.md:13` 和 `docs/build-windows.md:155` 的“no Windows test host / no Windows or WSL2 host”表述。

### 5.4 构建命令与本地操作：`AGENTS.md:317-324`

原文摘录：

> “Use `cmake --build <build-dir> -j` by default. ... the toolchain is CUDA 12.8 or newer, and 13.1 or newer for `120a` ...”

建议补充/改写：

> “Use `cmake --build <build-dir> -j` by default. On this Windows host use Visual Studio 2022 BuildTools 17.14.45 / MSVC 14.44 (`vcvars64.bat -vcvars_ver=14.44`), CUDA 13.3.33 (`CUDACXX=...\CUDA\v13.3\bin\nvcc.exe`, `CUDA_PATH=...\v13.3`), Ninja 1.12.1 from the VS2022 BuildTools, CMake 3.31.6, and `-DCMAKE_CUDA_ARCHITECTURES=120a`; CMakeLists normalizes this to `120a-real`. `scripts\build.ps1` is limited to `75/80/86/89` with CUDA 12.8/12.9 and cannot build `120a`; use the manual configure/build in `docs/build-windows.md` or a local wrapper. The vcpkg triplet tree is `<workspace>\ninfer-all\vcpkg_installed\x64-windows`; use Python 3.11.18 at `<user-home>\AppData\Roaming\uv\python\cpython-3.11.18-windows-x86_64-none\python.exe` (the default `python` is 3.15.2).”

### 5.5 pods / GPU 验证：`AGENTS.md:329-330`

原文：

> “Compilation needs no GPU. Executing CUDA tests, benchmarks or perplexity runs needs a free GPU; the [pods harness](../../../scripts/pods/README.md) runs them on rented hosts.”

建议改为：

> “Compilation needs no GPU. On this host, execute CUDA tests, benchmarks and perplexity runs on the local RTX 5070 Ti (WDDM) before falling back to the pods harness; the pods harness is for other architectures, additional cards, or when the local GPU is unavailable.”

### 5.6 验证记录规则：`AGENTS.md:257-261`

原文摘录：

> “Record the target, relevant hardware/toolchain, workload or command, and summarized result needed to interpret a material claim.”

建议补充：

> “For local Windows work record: Windows 11 build 26300; RTX 5070 Ti 16 GB, driver 621.47; i5-14600K; Visual Studio 2022 17.14.45 / MSVC 14.44; CUDA 13.3.33; Ninja 1.12.1; `-DCMAKE_CUDA_ARCHITECTURES=120a`; vcpkg baseline `4bca8fd...`; and the exact CTest subset/full command. State skips of real-model tests that have no `NINFER_TEST_ARTIFACT`.”

### 5.7 `docs/build-windows.md` 状态段：`docs/build-windows.md:10-15`

建议把“last full native build ... no Windows test host”改成：

> “本机（2026-12-08）已在 Windows 11 x64 + RTX 5070 Ti 16 GB 上用 VS2022 17.14.45 / MSVC 14.44 + CUDA 13.3.33 + Ninja 1.12.1 构建 `120a`，并运行 CTest。CI 的 host-compile 检查仍只检查 host 语法，不构建设备代码；Native release workflow 仍不执行 GPU 推理。”

### 5.8 `docs/build-windows.md:27-29`/`34-35`

建议改成：

> “Native release 使用 VS2022 + Ninja 构建 CUDA 13.4 的 120a 包（本文件 208-213 行）；本机使用 VS2022 14.44 + CUDA 13.3.33 + Ninja 的等价组合，已用最小 CUDA 工程验证 `sm_120a`。`build-native.bat` 的默认 VS2026/CUDA13.4 路径在本机不存在，需按 `NINFER_VCVARS` / `NINFER_CUDA_PATH` / `NINFER_VCPKG_ROOT` 覆盖或使用手工 CMake。”

---

## 6. 主要剩余风险

1. **VS2022 + CUDA 13.3 + 120a 不在文档声明的正式 VS2026 组合内**：本机最小探针成功，但项目尚未完整构建验证；第一次完整编译仍需观察 `CMakeLists` 之外的工具链问题。
2. **VS2026 BuildTools + CUDA 13.3 本机实测 `cudafe++` 崩溃**：不要用 `build-native.bat` 的默认 VS2026 路线；本机也没有 CUDA 13.4。
3. **vcpkg installed tree 缺失**：必须先安装；若二进制缓存 ABI 不匹配，FFmpeg 源码构建可能较慢。
4. **无 `.ninfer` 模型**：GPU 启动前必须下载 19 GiB 官方 Qwen3.8-27B 或准备 IQ3_S；16 GB 卡上官方 27B 需要 `--embedding-q4 --lm-head-q4`，空间仍紧。
5. **全量构建/测试时间不确定**：仓库明确不提供编译时间上界；重型 attention 单元单个可达 66–75 分钟。建议先 `ninfer-serve`，再 `ninfer_tests`，最后全量 ctest。
6. **Python 测试依赖不全**：当前 Python 3.11 无 `jinja2` 等；全量 ctest 前需准备环境，否则 `ninfer_chat_templates_test` 会失败，部分 Python 测试会返回 77 跳过。
7. **本次未执行项目 configure/build**：按只读要求仅做了环境探测和 `%TEMP%` 下的最小 CMake/NVCC 探针；实际项目配置结果、完整设备镜像数量和链接大小需在首次构建时确认。