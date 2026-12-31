@echo off
title Hy-MT3-30B-A3B-Q4_K_M.gguf (16384 / F16-KV / 8 并发 / 专家缓存 11264)
setlocal
chcp 65001 > nul
cd /d "%~dp0"

rem ================= 自动定位 llama.cpp 根目录 =================
rem 本 bat 放在根目录、或放在根的任意一级/两级子目录都能正确运行。
set "ROOT=%~dp0"
if exist "%ROOT%llama-server.exe" goto :rootok
set "ROOT=%~dp0.."
if exist "%ROOT%\llama-server.exe" goto :rootok
set "ROOT=%~dp0..\.."
if exist "%ROOT%\llama-server.exe" goto :rootok

echo [错误] 找不到 llama-server.exe
echo         当前目录 : %~dp0
echo         已查找   : %~dp0
echo                    %~dp0..
echo                    %~dp0..\..
echo.
pause
exit /b 1

:rootok
set "MODEL=%ROOT%\model\Hy-MT3-30B-A3B-Q4_K_M.gguf"
if not exist "%MODEL%" goto :nomodel
goto :run

:nomodel
echo [错误] 找不到模型文件
echo         %MODEL%
echo         请确认 %ROOT%\model 下有 Hy-MT3-30B-A3B-Q4_K_M.gguf
pause
exit /b 1

:run
echo =======================================================================
echo  Hy-MT3-30B-A3B-Q4_K_M  -  16K / F16-KV / 8 并发 / 专家缓存 11264
echo -----------------------------------------------------------------------
echo  结论来源 : model\hy-mt3-tune\调优方案-Hy-MT3-30B-A3B-Q4_K_M-新版.md
echo  引擎     : llama.cpp build 12675+ (含 --moe-cache-cpu-share)
echo -----------------------------------------------------------------------
echo  上下文    : 16384 (总池, --kv-unified 全池共享, 8 路各 ~2K)
echo  KV 精度   : F16 / F16 (1536 MiB)  -- 实测比 q8_0 更快
echo  并发      : -np 8  (8 路总吞吐最高)
echo  专家      : -ncmoe 47  (L1-L46 专家 15960 MiB 下沉; L47 留卡当缓冲)
echo               --moe-cache-mib 11264  覆盖率 ~70%, GPU 侧专家缓存
echo               --moe-cache-cpu-share 0  <-- 实测本机 F=0.5/0.95 会掉 12%%, 必须保持 0
echo  加载      : -lm none  [必须]  下沉专家读进私有内存; mmap 会把预填充拖垮
echo  批量      : -b 4096 -ub 2048 -t 12 -tb 12  (ub 降到 1024 会让 TTFT 从 2.1s 涨到 4.0s)
echo  实测      : 8 并发 epub 日译中  聚合 decode 218.8 t/s / 窗口 254.3 / 单路 36.9
echo              TTFT 2.10 s,  峰值显存 15764 MiB (余量 ~539 MiB)
echo  采样      : temp 0.7 / top_p 1.0 / top_k -1(禁用) / min_p 0 / rep 1.0 + DRY
echo  模板      : 模型内置 chat template (官方原版, 必须 --jinja)
echo  地址      : http://127.0.0.1:24548
echo =======================================================================
echo.

"%ROOT%\llama-server.exe" -m "%MODEL%" ^
  -c 16384 -np 8 --kv-unified -lv 3 ^
  -ngl all -ncmoe 47 --moe-cache-mib 11264 --moe-cache-cpu-share 0 ^
  -lm none ^
  -ctk f16 -ctv f16 -fa on ^
  -b 4096 -ub 2048 -t 12 -tb 12 ^
  --fit off --cache-ram 4096 ^
  --temp 0.7 --top-p 1.0 --top-k -1 --min-p 0.0 --repeat-penalty 1.0 ^
  --dry-multiplier 0.8 --dry-base 1.75 --dry-allowed-length 10 --dry-penalty-last-n 16 ^
  --jinja ^
  --host 127.0.0.1 --port 24548

echo.
echo [服务已退出]
echo   显存吃紧 : --moe-cache-mib 11264 降为 10240 (解码 -13%%, 峰值降到 14750)
echo   显存更紧 : 再降到 9728 (解码 212.7 t/s 量级)
echo   想更快   : 11520 可到 229.9 t/s, 但峰值 15956, 桌面必须干净
echo   要长上下文: 每多 4K 上下文约吃掉 384 MiB, 请同步降低 --moe-cache-mib
echo   不要加 -dt/--defrag-thold (新版已删除该参数)
echo   不要开 --moe-cache-cpu-share (本机实测负收益)
pause
exit /b 0
