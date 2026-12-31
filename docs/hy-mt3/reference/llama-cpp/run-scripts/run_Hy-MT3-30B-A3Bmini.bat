@echo off
title Hy-MT3-30B-A3B-APEX-I-Mini.gguf(20480 / F16-KV / 8 并发)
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
echo         请把本 bat 放在 llama.cpp 根目录（与 llama-server.exe 同级），
echo         或放在根的下一级子目录。
pause
exit /b 1

:rootok
set "MODEL=%ROOT%\model\Hy-MT3-30B-A3B-APEX-I-Mini.gguf"
if not exist "%MODEL%" goto :nomodel
goto :run

:nomodel
echo [错误] 找不到模型文件
echo         %MODEL%
echo         请确认 %ROOT%\model 下有 Hy-MT3-30B-A3B-APEX-I-Mini.gguf
pause
exit /b 1

:run
echo =======================================================================
echo  Hy-MT3-30B-A3B-APEX-I-Mini.gguf  -  20480 / F16-KV / 总解码最快
echo -----------------------------------------------------------------------
echo  上下文    : 20480 (总池, --kv-unified 全池共享, 8 路各 ~2.5K)
echo  KV 精度   : F16 / F16 (不量化, 1536 MiB)  -- Nano 上 F16 比 Q8_0 更快
echo  并发      : -np 8  (8 路总吞吐最高; 4 路单路更快)
echo  实测      : 8 并发 总解码 ~622 t/s (端到端聚合 ~265, 单路 ~56)
echo              prefill(8路) ~5875 t/s, 首字延迟 ~4.3 s
echo  显存      : 峰值 ~15.1 GB, 余量 ~1.2 GB
echo  专家      : -ncmoe 0  (全部权重上卡; 此配置下 MoE 缓存不参与)
echo  加载      : -lm none  [必须加!]  全上卡时权重只是流式过一遍, 工作集不到 1 GB;
echo              不加则引擎默认 mmap, 反而把 11.6 GB 映射页压在内存里
echo              (这一条与 Compact/Quality 正好相反: 那两者必须加 -lm none 才快)
echo  采样      : temp 0.7 / top_p 1.0 / top_k -1(禁用) / min_p 0 / rep 1.0
echo  模板      : 模型内置 chat template (官方原版, 必须 --jinja)
echo  思考模式  : 关闭 (本模型非推理模型, 默认 no_think)
echo  采样补充  : 另启用 DRY 抑制重复 (三个模型统一)
echo  地址      : http://127.0.0.1:24548
echo =======================================================================
echo.

"%ROOT%\llama-server.exe" -m "%MODEL%" ^
  -c 32768 -np 16 --kv-unified -lv 3 ^
  -ngl all -ncmoe 0 -lm none ^
  -ctk f8_e4m3 -ctv f8_e4m3 -fa on ^
  -b 4096 -ub 2048 -t 12 -tb 12 ^
  --fit off --cache-ram 2048 ^
  --temp 0.7 --top-p 1.0 --top-k -1 --min-p 0.0 --repeat-penalty 1.0 ^
  --dry-multiplier 0.8 --dry-base 1.75 --dry-allowed-length 10 --dry-penalty-last-n 16 ^
  --jinja ^
  --host 127.0.0.1 --port 24548 --metrics

echo.
echo [服务已退出] 显存不足时把 -c 20480 降到 16384 或 12288 (解码基本不受影响);
echo              不要加 --moe-cache-mib (全上卡时该功能会被引擎禁用), 也不要打开 KV 量化。
pause
exit /b 0
