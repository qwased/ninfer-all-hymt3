#!/usr/bin/env python3
"""NInfer HY-MT3 real-workload suite launcher.

Subcommands
-----------
serve   Start the latest tuned HYV3 NInfer server (optionally with the
        sys_sampler + recording proxy for a live client).
replay  Start a fresh tuned server, replay the recorded real workload through
        bench_throughput.py, save metrics/results and stop the server.
stop    Stop a serve session written by this script and analyze its records.

Defaults follow <workspace>/HY-MT3-30B-A3B-ninfer-Windows-性能调优改进计划.md:
12 lanes, 20K context, 31,232-token INT8 KV pool, 2,048-token prefill chunks,
1 decode round per prefill, device experts, no thinking, CUDA Graphs, and the
official HY-MT3 sampling parameters (temperature 0.7, top_p 1.0, top_k -1 ->
NInfer's 64-candidate 64 value, min_p 0.0, repeat_penalty 1.0 neutral).
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.request

SUITE_ROOT = Path(__file__).resolve().parents[1]


def _default_ninfer_root() -> Path:
    """Find the NInfer checkout without relying on the suite's old location."""
    env_root = os.environ.get("NINFER_ROOT")
    if env_root:
        return Path(env_root)
    for parent in SUITE_ROOT.parents:
        if (parent / "configs" / "hyv3-iq2.ini").is_file():
            return parent
    return SUITE_ROOT.parent / "ninfer-all"


NINFER_ROOT = _default_ninfer_root()
DEFAULT_SERVER = NINFER_ROOT / "build-hyv3-ab" / "apps" / "Release" / "ninfer-serve.exe"
DEFAULT_MODEL = NINFER_ROOT / "models" / "hyv3" / "validated" / "Hy-MT3-30B-A3B-IQ2.ninfer"
DEFAULT_CONFIG = SUITE_ROOT / "configs" / "hyv3-real-12lane.ini"
DEFAULT_SOURCE = SUITE_ROOT / "data" / "workload_20261210.jsonl"
DEFAULT_MODEL_ID = "hy-mt3-30b-a3b"
EXPECTED_DEFAULT_PROMPT_TOKENS = 34499
MAX_TOP_K = 64

_STOP = False
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _log(message: str) -> None:
    print(message, flush=True)


def _on_signal(_signum: int, _frame: Any) -> None:
    global _STOP
    _STOP = True


def _utc_stamp() -> str:
    return dt.datetime.now().strftime("%Y%m%d-%H%M%S")


def _new_run_dir(runs_dir: Path, prefix: str) -> Path:
    runs_dir.mkdir(parents=True, exist_ok=True)
    base = f"{prefix}-{_utc_stamp()}"
    candidate = runs_dir / base
    suffix = 1
    while candidate.exists():
        candidate = runs_dir / f"{base}-{suffix}"
        suffix += 1
    candidate.mkdir(parents=True)
    return candidate


def _local_host(host: str) -> str:
    return "127.0.0.1" if host in ("0.0.0.0", "::", "[::]") else host


def _free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _get(url: str, timeout: float = 5.0) -> bytes:
    with _OPENER.open(url, timeout=timeout) as response:
        return response.read()


def _get_json(url: str, timeout: float = 5.0) -> dict[str, Any]:
    return json.loads(_get(url, timeout).decode("utf-8"))


def _wait_health(base_url: str, proc: subprocess.Popen | None, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"process exited with code {proc.returncode} during startup")
        try:
            with _OPENER.open(f"{base_url}/health", timeout=2) as response:
                if response.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.25)
    raise RuntimeError(f"server not healthy within {timeout_s:.0f}s at {base_url}")


def _wait_http(url: str, proc: subprocess.Popen | None, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"process exited with code {proc.returncode} during startup")
        try:
            with _OPENER.open(url, timeout=2) as response:
                if response.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.25)
    raise RuntimeError(f"endpoint not ready within {timeout_s:.0f}s: {url}")


def _tail(path: Path, lines: int = 25) -> str:
    if not path.exists():
        return ""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""
    return "\n".join(text.splitlines()[-lines:])


def _spawn(
    command: list[str],
    out_path: Path,
    err_path: Path,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> subprocess.Popen:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = {
        "env": env,
        "cwd": str(cwd) if cwd else None,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        kwargs["start_new_session"] = True
    with open(out_path, "wb") as out_f, open(err_path, "wb") as err_f:
        return subprocess.Popen(command, stdout=out_f, stderr=err_f, **kwargs)


def _stop_proc(proc: subprocess.Popen | None, graceful: bool = False) -> None:
    if proc is None or proc.poll() is not None:
        return
    if graceful and os.name == "nt":
        try:
            proc.send_signal(signal.CTRL_BREAK_EVENT)
            proc.wait(timeout=8)
            return
        except Exception:
            pass
    try:
        proc.terminate()
        proc.wait(timeout=8)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _kill_pid(pid: int | None) -> bool:
    if not pid or pid <= 0 or pid == os.getpid():
        return False
    if os.name == "nt":
        try:
            result = subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            return result.returncode == 0
        except Exception:
            return False
    try:
        os.kill(pid, signal.SIGTERM)
        return True
    except OSError:
        return False


def _sampling_from_args(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    if abs(args.repeat_penalty - 1.0) > 1e-12:
        raise SystemExit(
            "NInfer 没有 repeat-penalty 参数；只接受官方中性值 --repeat-penalty 1.0。"
        )
    if args.temperature < 0:
        raise SystemExit("--temperature 必须 >= 0（当前启动器不省略温度字段）。")
    if not (0.0 <= args.top_p <= 1.0):
        raise SystemExit("--top-p 必须在 [0, 1]。")
    if args.top_k < -1 or args.top_k > MAX_TOP_K:
        raise SystemExit(f"--top-k 必须为 -1（官方不限）或 [0, {MAX_TOP_K}]。")
    if not (0.0 <= args.min_p <= 1.0):
        raise SystemExit("--min-p 必须在 [0, 1]。")
    top_k_sent = MAX_TOP_K if args.top_k in (-1, 0) else args.top_k
    server_sampling = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": top_k_sent,
        "min_p": args.min_p,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
    }
    bench_sampling = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": top_k_sent,
        "min_p": args.min_p,
    }
    info = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k_requested": args.top_k,
        "top_k_sent": top_k_sent,
        "min_p": args.min_p,
        "repeat_penalty": args.repeat_penalty,
        "note": "NInfer 采样候选上限为 64，top_k=-1 映射为 64；repeat_penalty=1.0 中性且不发送。",
    }
    return server_sampling, bench_sampling, info


def _add_sampling_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--temperature", "--temp", dest="temperature", type=float, default=0.7,
                        help="官方推荐 0.7")
    parser.add_argument("--top-p", dest="top_p", type=float, default=1.0)
    parser.add_argument("--top-k", dest="top_k", type=int, default=-1,
                        help="官方推荐 -1（不限）；启动器按 NInfer 最宽候选集映射为 64")
    parser.add_argument("--min-p", dest="min_p", type=float, default=0.0)
    parser.add_argument("--repeat-penalty", dest="repeat_penalty", type=float, default=1.0,
                        help="官方推荐 1.0（中性无操作；NInfer 不支持其他值）")


def _server_command(
    server: Path,
    model: Path,
    config: Path,
    host: str,
    port: int,
    model_id: str,
    sampling: dict[str, Any],
    cors: bool,
    extra_args: list[str] | None = None,
) -> list[str]:
    command = [
        str(server),
        str(model),
        "--config",
        str(config),
        "--host",
        host,
        "--port",
        str(port),
        "--model-id",
        model_id,
        "--temperature",
        str(sampling["temperature"]),
        "--top-p",
        str(sampling["top_p"]),
        "--top-k",
        str(sampling["top_k"]),
        "--min-p",
        str(sampling["min_p"]),
        "--presence-penalty",
        str(sampling["presence_penalty"]),
        "--frequency-penalty",
        str(sampling["frequency_penalty"]),
    ]
    # Browser clients (for example an OpenAI-compatible translation extension)
    # send a CORS preflight; NInfer answers OPTIONS with 404 and no
    # Access-Control-* headers unless --cors is enabled, which surfaces in the
    # client as a generic "Connection error" even though TCP works.
    command.append("--cors" if cors else "--no-cors")
    if extra_args:
        command.extend(extra_args)
    return command


def _verify_server_props(base_url: str, expected: dict[str, Any]) -> dict[str, Any]:
    props = _get_json(f"{base_url}/props")
    params = (props.get("default_generation_settings") or {}).get("params") or {}
    mismatches: dict[str, Any] = {}
    for key, want in expected.items():
        got = params.get(key)
        if got is None:
            mismatches[key] = {"expected": want, "actual": None}
            continue
        try:
            if abs(float(got) - float(want)) > 1e-4:
                mismatches[key] = {"expected": want, "actual": got}
        except (TypeError, ValueError):
            mismatches[key] = {"expected": want, "actual": got}
    if mismatches:
        raise RuntimeError(
            "NInfer 默认采样参数与要求的官方推荐不一致: "
            + json.dumps(mismatches, ensure_ascii=False)
        )
    return props


def _start_server(
    args: argparse.Namespace,
    run_dir: Path,
    port: int,
    model_id: str,
    server_sampling: dict[str, Any],
) -> tuple[subprocess.Popen, str, list[str], dict[str, Any]]:
    server = Path(args.server).resolve()
    model = Path(args.model).resolve()
    config = Path(args.config).resolve()
    for label, path in (("server", server), ("model", model), ("config", config)):
        if not path.exists():
            raise SystemExit(f"{label} 不存在: {path}")
    command = _server_command(
        server,
        model,
        config,
        args.host,
        port,
        model_id,
        server_sampling,
        getattr(args, "cors", True),
        getattr(args, "server_args", None),
    )
    _log("[suite] 启动 NInfer: " + subprocess.list2cmdline(command))
    proc = _spawn(command, run_dir / "service.log", run_dir / "service.err", cwd=NINFER_ROOT)
    base_url = f"http://{_local_host(args.host)}:{port}"
    try:
        _wait_health(base_url, proc, args.startup_timeout)
        props = _verify_server_props(base_url, server_sampling)
    except Exception as exc:
        tail = _tail(run_dir / "service.err")
        _stop_proc(proc)
        raise RuntimeError(f"服务启动失败: {exc}\n--- service.err 尾部 ---\n{tail}") from exc
    _log(f"[suite] 服务就绪: {base_url} (model={model_id})")
    return proc, base_url, command, props


def _analyze_run(run_dir: Path) -> Path | None:
    if not list(run_dir.glob("workload_*.jsonl")):
        return None
    out = run_dir / "analysis.json"
    command = [
        sys.executable,
        "-B",
        "-X",
        "utf8",
        str(SUITE_ROOT / "recorder" / "analyze.py"),
        "--log-dir",
        str(run_dir),
        "--out",
        str(out),
    ]
    result = subprocess.run(
        command, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if result.returncode != 0:
        _log("[suite] 分析失败:\n" + (result.stderr or result.stdout)[-2000:])
        return None
    _log(f"[suite] 分析报告: {out}")
    return out


def _session_fields(run_dir: Path, args: argparse.Namespace, **extra: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "run_dir": str(run_dir),
        "started": dt.datetime.now().isoformat(timespec="seconds"),
        "host": args.host,
    }
    fields.update(extra)
    return fields


def _write_session(run_dir: Path, fields: dict[str, Any]) -> None:
    _write_json(run_dir / "session.json", fields)


def _serve(args: argparse.Namespace) -> int:
    global _STOP
    for signame in ("SIGTERM", "SIGINT", "SIGBREAK"):
        sig = getattr(signal, signame, None)
        if sig is not None:
            try:
                signal.signal(sig, _on_signal)
            except (ValueError, OSError):
                pass

    server_sampling, _, sampling_info = _sampling_from_args(args)
    run_dir = Path(args.run_dir).resolve() if args.run_dir else _new_run_dir(
        Path(args.runs_dir).resolve(), "serve"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    model_id = args.model_id
    host = args.host
    local_host = _local_host(host)
    engine_port = args.port if args.port else _free_port(local_host)
    proxy_port = args.proxy_port if args.proxy_port else _free_port(local_host)

    server_proc: subprocess.Popen | None = None
    sampler_proc: subprocess.Popen | None = None
    proxy_proc: subprocess.Popen | None = None
    session: dict[str, Any] = {}
    exit_code = 0
    try:
        server_proc, engine_url, command, props = _start_server(
            args, run_dir, engine_port, model_id, server_sampling
        )
        server_info = {
            "props": props,
            "models": _get_json(f"{engine_url}/v1/models"),
        }
        _write_json(run_dir / "server_info.json", server_info)

        proxy_url = None
        if args.record:
            if importlib.util.find_spec("aiohttp") is None:
                raise RuntimeError(
                    "录制代理需要 aiohttp；请用已安装 aiohttp 的 Python 运行，"
                    "例如 ninfer-all/.venv-hyv3（已补装），或 pip install -r requirements.txt。"
                )
            sampler_env = dict(os.environ)
            sampler_env.update(
                {
                    "METRICS_URL": f"{engine_url}/metrics",
                    "WORKLOAD_LOG_DIR": str(run_dir),
                    "SAMPLE_INTERVAL_SEC": str(args.sample_interval),
                }
            )
            sampler_proc = _spawn(
                [sys.executable, "-B", "-X", "utf8", str(SUITE_ROOT / "recorder" / "sys_sampler.py")],
                run_dir / "sampler.log",
                run_dir / "sampler.err",
                env=sampler_env,
            )
            proxy_env = dict(os.environ)
            proxy_env.update(
                {
                    "PROXY_HOST": host,
                    "PROXY_PORT": str(proxy_port),
                    "UPSTREAM_URL": engine_url,
                    "WORKLOAD_LOG_DIR": str(run_dir),
                    "RECORDER_INJECT_USAGE": "1" if args.inject_usage else "0",
                }
            )
            proxy_proc = _spawn(
                [sys.executable, "-B", "-X", "utf8", str(SUITE_ROOT / "recorder" / "proxy.py")],
                run_dir / "proxy.log",
                run_dir / "proxy.err",
                env=proxy_env,
            )
            proxy_url = f"http://{local_host}:{proxy_port}"
            try:
                _wait_http(f"{proxy_url}/_recorder/stats", proxy_proc, 30)
            except Exception:
                raise RuntimeError(
                    "录制代理启动失败:\n" + _tail(run_dir / "proxy.err")
                )
            session = _session_fields(
                run_dir,
                args,
                mode="record",
                launcher_pid=os.getpid(),
                server_pid=server_proc.pid,
                sampler_pid=sampler_proc.pid if sampler_proc else None,
                proxy_pid=proxy_proc.pid if proxy_proc else None,
                engine_port=engine_port,
                proxy_port=proxy_port,
                engine_url=engine_url,
                proxy_url=proxy_url,
                server=str(Path(args.server).resolve()),
                model=str(Path(args.model).resolve()),
                config=str(Path(args.config).resolve()),
                model_id=model_id,
                command=command,
                sampling=sampling_info,
                inject_usage=bool(args.inject_usage),
            )
        else:
            session = _session_fields(
                run_dir,
                args,
                mode="serve",
                launcher_pid=os.getpid(),
                server_pid=server_proc.pid,
                sampler_pid=None,
                proxy_pid=None,
                engine_port=engine_port,
                proxy_port=None,
                engine_url=engine_url,
                proxy_url=None,
                server=str(Path(args.server).resolve()),
                model=str(Path(args.model).resolve()),
                config=str(Path(args.config).resolve()),
                model_id=model_id,
                command=command,
                sampling=sampling_info,
                inject_usage=False,
            )
        _write_session(run_dir, session)
        _log(
            f"[suite] 运行目录: {run_dir}\n"
            f"[suite] 引擎地址: {engine_url}  (model={model_id})\n"
            + (
                f"[suite] 录制代理: {proxy_url} -> {engine_url}\n"
                f"[suite] 真实客户端请指向 {proxy_url}；按 Ctrl+C 结束，"
                f"或在另一终端执行 scripts\\stop.ps1 --run-dir \"{run_dir}\"\n"
                if args.record
                else f"[suite] 直连地址: {engine_url}；按 Ctrl+C 结束，"
                f"或在另一终端执行 scripts\\stop.ps1 --run-dir \"{run_dir}\"\n"
            )
            + "[suite] 生效采样: "
            + json.dumps(sampling_info, ensure_ascii=False)
        )

        while not _STOP:
            for name, proc in (
                ("ninfer-serve", server_proc),
                ("sys_sampler", sampler_proc),
                ("proxy", proxy_proc),
            ):
                if proc is not None and proc.poll() is not None:
                    _log(f"[suite] {name} 提前退出，退出码 {proc.returncode}")
                    log_name = {
                        "ninfer-serve": "service.err",
                        "sys_sampler": "sampler.err",
                        "proxy": "proxy.err",
                    }.get(name, f"{name}.err")
                    tail = _tail(run_dir / log_name)
                    if tail:
                        _log(f"--- {name} 日志尾部 ---\n{tail}")
                    exit_code = 1
                    _STOP = True
                    break
            if _STOP:
                break
            time.sleep(0.25)
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        _log(f"[suite] 错误: {exc}")
        exit_code = 1
    finally:
        _stop_proc(proxy_proc, graceful=True)
        _stop_proc(sampler_proc, graceful=True)
        _stop_proc(server_proc, graceful=True)
        if session:
            session["stopped"] = dt.datetime.now().isoformat(timespec="seconds")
            session["exit_code"] = exit_code
            try:
                _write_session(run_dir, session)
            except Exception:
                pass
        if args.record:
            _analyze_run(run_dir)
    return exit_code


def _run_bench(
    args: argparse.Namespace,
    run_dir: Path,
    base_url: str,
    model_id: str,
    bench_sampling: dict[str, Any],
    source: Path,
    expected_prompt_tokens: int | None,
) -> int:
    dump = run_dir / "per_request.json"
    command = [
        sys.executable,
        "-B",
        "-X",
        "utf8",
        str(SUITE_ROOT / "recorder" / "bench_throughput.py"),
        "--base-url",
        base_url,
        "--source",
        str(source),
        "--model",
        model_id,
        "--count",
        str(args.count),
        "--concurrency",
        str(args.concurrency),
        "--max-tokens",
        str(args.max_tokens),
        "--temperature",
        str(bench_sampling["temperature"]),
        "--top-p",
        str(bench_sampling["top_p"]),
        "--top-k",
        str(args.top_k),
        "--min-p",
        str(bench_sampling["min_p"]),
        "--repeat-penalty",
        "1.0",
        "--metrics-url",
        f"{base_url}/metrics",
        "--label",
        args.label or run_dir.name,
        "--dump-per-request",
        str(dump),
    ]
    if not args.allow_non_stop:
        command.append("--only-stop")
    _log("[suite] 开始真实负载回放: " + subprocess.list2cmdline(command))
    result = subprocess.run(
        command, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    (run_dir / "bench.stdout.txt").write_text(result.stdout, encoding="utf-8")
    (run_dir / "bench.stderr.txt").write_text(result.stderr, encoding="utf-8")
    if result.stderr.strip():
        _log("[suite] bench stderr:\n" + result.stderr.strip()[-2000:])
    try:
        summary = json.loads(result.stdout.strip().splitlines()[-1])
    except Exception as exc:
        _log(f"[suite] 无法解析 bench 输出: {exc}\n{result.stdout[-2000:]}")
        return 1
    _write_json(run_dir / "bench.json", summary)

    errors: list[str] = []
    if result.returncode != 0:
        errors.append(f"bench exit code {result.returncode}")
    if summary.get("failed", 0) or summary.get("count", 0) != args.count:
        errors.append(
            f"完成 {summary.get('count')}/{args.count} 条，失败 {summary.get('failed')} 条 "
            f"{summary.get('errors', '')}"
        )
    if expected_prompt_tokens is not None and summary.get("total_prompt_tokens") != expected_prompt_tokens:
        errors.append(
            f"prompt token 总数 {summary.get('total_prompt_tokens')} 与预期 "
            f"{expected_prompt_tokens} 不一致"
        )
    finish = summary.get("finish_reasons") or {}
    if finish.get("length", 0):
        _log(
            f"[suite] 注意: 有 {finish['length']} 条请求以 length 结束（官方采样下输出长度可变；"
            "如不应截断请检查 --max-tokens / --default-max-tokens）。"
        )
    _log(
        f"[suite] 回放完成: {summary.get('count')}/{args.count} 条，失败 {summary.get('failed')}，"
        f"finish_reasons={finish}\n"
        f"[suite] wall={summary.get('wall_s')} s, 输出 tok/s(agg_decode_tok_s)="
        f"{summary.get('agg_decode_tok_s')}, 窗口解码tok/s={summary.get('decode_window_tok_s')}, "
        f"TTFT p95={summary.get('ttft_s_p95')} s, E2E p95={summary.get('e2e_s_p95')} s, "
        f"prompt={summary.get('total_prompt_tokens')}, completion={summary.get('total_completion_tokens')}\n"
        f"[suite] 结果: {run_dir / 'bench.json'}；逐请求: {dump}"
    )
    metrics = summary.get("metrics_delta") or {}
    if metrics:
        _log(
            f"[suite] 服务端指标: decode_tok_s={metrics.get('decode_tok_s')}, "
            f"prefill_tok_s={metrics.get('prefill_tok_s')}, "
            f"counters={metrics.get('counters')}"
        )
    if errors:
        for error in errors:
            _log(f"[suite] 校验失败: {error}")
        return 1
    return 0


def _replay(args: argparse.Namespace) -> int:
    global _STOP
    _STOP = False
    server_sampling, bench_sampling, sampling_info = _sampling_from_args(args)
    run_dir = Path(args.run_dir).resolve() if args.run_dir else _new_run_dir(
        Path(args.runs_dir).resolve(), "replay"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    host = args.host
    local_host = _local_host(host)
    port = args.port if args.port else _free_port(local_host)
    model_id = args.model_id
    source = Path(args.source).resolve()
    if not source.exists():
        raise SystemExit(f"source 不存在: {source}")

    expected = args.expected_prompt_tokens
    if expected is None and args.count == 24 and source == DEFAULT_SOURCE.resolve():
        expected = EXPECTED_DEFAULT_PROMPT_TOKENS

    server_proc: subprocess.Popen | None = None
    base_url = ""
    exit_code = 1
    session: dict[str, Any] = {}
    try:
        server_proc, base_url, command, props = _start_server(
            args, run_dir, port, model_id, server_sampling
        )
        try:
            models = _get_json(f"{base_url}/v1/models")
            _write_json(run_dir / "server_info.json", {"props": props, "models": models})
            (run_dir / "before.metrics").write_bytes(_get(f"{base_url}/metrics"))
        except Exception:
            pass
        exit_code = _run_bench(args, run_dir, base_url, model_id, bench_sampling, source, expected)
    except Exception as exc:
        _log(f"[suite] 回放错误: {exc}")
        exit_code = 1
    finally:
        if server_proc is not None and server_proc.poll() is None:
            try:
                if base_url:
                    (run_dir / "after.metrics").write_bytes(_get(f"{base_url}/metrics", timeout=2))
            except Exception:
                pass
        _stop_proc(server_proc, graceful=True)
        session = _session_fields(
            run_dir,
            args,
            mode="replay",
            server_pid=server_proc.pid if server_proc else None,
            engine_port=port,
            engine_url=f"http://{local_host}:{port}",
            server=str(Path(args.server).resolve()),
            model=str(Path(args.model).resolve()),
            config=str(Path(args.config).resolve()),
            model_id=model_id,
            command=locals().get("command"),
            sampling=sampling_info,
            source=str(source),
            count=args.count,
            concurrency=args.concurrency,
            max_tokens=args.max_tokens,
            exit_code=exit_code,
        )
        session["stopped"] = dt.datetime.now().isoformat(timespec="seconds")
        _write_session(run_dir, session)
        _log(f"[suite] 运行目录: {run_dir}")
    return exit_code


def _stop(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir).resolve()
    session_path = run_dir / "session.json"
    if not session_path.exists():
        _log(f"[suite] session.json 不存在: {session_path}")
        return 1
    session = json.loads(session_path.read_text(encoding="utf-8"))
    for key in ("proxy_pid", "sampler_pid", "server_pid", "launcher_pid"):
        pid = session.get(key)
        if pid and _kill_pid(int(pid)):
            _log(f"[suite] 已停止 {key}={pid}")
        elif pid:
            _log(f"[suite] {key}={pid} 已不在运行")
    time.sleep(0.5)
    session["stopped"] = dt.datetime.now().isoformat(timespec="seconds")
    _write_session(run_dir, session)
    if not args.no_analyze:
        _analyze_run(run_dir)
    return 0


def _add_common_server_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--server", default=str(DEFAULT_SERVER), help="ninfer-serve.exe 路径")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="HYV3 .ninfer 产物路径")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="套件配置文件")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="对外模型别名")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument(
        "--cors",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="发送宽松 CORS 响应头（浏览器客户端需要；--no-cors 可关闭）",
    )
    parser.add_argument("--runs-dir", default=str(SUITE_ROOT / "runs"))
    parser.add_argument("--run-dir", default="", help="指定本次运行目录（默认按时间创建）")
    parser.add_argument("--startup-timeout", type=float, default=240.0)
    _add_sampling_args(parser)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NInfer HY-MT3 real-workload suite launcher")
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve_parser = subparsers.add_parser("serve", help="启动常驻服务（可同时开启录制代理）")
    _add_common_server_args(serve_parser)
    serve_parser.add_argument("--port", type=int, default=30001, help="引擎端口（0 表示自动）")
    serve_parser.add_argument("--proxy-port", type=int, default=30000, help="录制代理端口（0 表示自动）")
    serve_parser.add_argument("--record", action="store_true", help="同时启动 sys_sampler 与录制代理")
    serve_parser.add_argument("--inject-usage", action="store_true",
                              help="代理为流式请求注入 stream_options.include_usage")
    serve_parser.add_argument("--sample-interval", type=float, default=1.0)

    replay_parser = subparsers.add_parser("replay", help="启动新服务并回放真实负载，结束后停止")
    _add_common_server_args(replay_parser)
    replay_parser.add_argument("--port", type=int, default=0, help="引擎端口（默认自动选择空闲端口）")
    replay_parser.add_argument("--source", default=str(DEFAULT_SOURCE), help="真实负载 JSONL")
    replay_parser.add_argument("--count", type=int, default=24)
    replay_parser.add_argument("--concurrency", type=int, default=12)
    replay_parser.add_argument("--max-tokens", type=int, default=1024)
    replay_parser.add_argument("--label", default="real-24")
    replay_parser.add_argument("--allow-non-stop", action="store_true",
                               help="不限制源数据只取 finish_reason==stop 的样本")
    replay_parser.add_argument("--expected-prompt-tokens", type=int, default=None,
                               help="校验总 prompt token；默认 24 条标准集校验 34499")

    stop_parser = subparsers.add_parser("stop", help="停止 serve 会话并生成分析报告")
    stop_parser.add_argument("--run-dir", required=True)
    stop_parser.add_argument("--no-analyze", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "serve":
        return _serve(args)
    if args.command == "replay":
        return _replay(args)
    if args.command == "stop":
        return _stop(args)
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
