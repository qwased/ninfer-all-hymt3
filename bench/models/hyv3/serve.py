"""Measure HY-MT3 through a local OpenAI-compatible server on GPU zero.

Use a separate output file per configuration. Server-specific arguments go
behind --. Only the server started by this invocation is stopped. The input
weights are explicit paths and are never copied or modified.
"""

import argparse
import concurrent.futures
import ctypes as ct
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request


QUALITY = (
    "Translate to English: 你好。",
    "Translate to Chinese: The train leaves at seven o’clock.",
    "Translate to English: 雨停了，我们去散步吧。",
    "Translate to Japanese: Thank you for your help.",
    "Translate to Chinese: Bonjour tout le monde !",
    "Translate to French: The meeting starts tomorrow.",
    "Translate to English: 本日の営業時間は午後五時までです。",
    "Translate to Chinese: The file contains exactly 42 entries.",
)
TEXT = (
    "The river runs through the valley, where local farmers grow rice and vegetables. ",
    "Each train stops at three stations before reaching the city center. ",
    "Please review the revised agreement and return a signed copy by Friday. ",
    "Wind turbines provide clean electricity to these small coastal villages. ",
    "The new library opens next Monday and will remain open until eight each evening. ",
    "The research team recorded the temperature every hour for a whole year. ",
    "Guests should keep their tickets and take their seats before the concert begins. ",
    "Before you leave the house, check the windows and turn off the lights. ",
)


def load(args, port):
    cmd = [str(args.server.resolve())]
    if args.llama:
        kv = "q8_0" if args.kv == "int8" else "bf16"
        cmd.extend(("-m", str(args.model.resolve()), "-ngl", "all", "-lm", "none",
                    "-np", str(args.lanes), "-c", str(args.pool), "--kv-unified",
                    "--kv-unified-per-slot", str(args.context), "-fa", "on", "--fit", "off",
                    "-ctk", kv, "-ctv", kv, "--no-cache-prompt", "--cache-reuse", "0",
                    "--no-warmup", "--metrics", "--alias", "hyv3"))
    else:
        cmd.extend((str(args.model.resolve()), "--model-id", "hyv3", "--no-thinking",
                    "--max-context", str(args.context), "--max-concurrency", str(args.lanes),
                    "--kv-capacity", str(args.pool), "--kv-dtype", args.kv))
    cmd.extend(("--host", "127.0.0.1", "--port", str(port)))
    cmd.extend(args.extra[1:] if args.extra[:1] == ["--"] else args.extra)
    return cmd


def win_memory():
    """GetPerformanceInfo page counts and the OS's actual page-file occupancy."""
    class Info(ct.Structure):
        _fields_ = [("cb", ct.c_ulong), ("total", ct.c_size_t), ("limit", ct.c_size_t),
                    ("other", ct.c_size_t * 7), ("page_size", ct.c_size_t),
                    ("counts", ct.c_ulong * 3)]

    class File(ct.Structure):
        _fields_ = [("size", ct.c_ulong), ("reserved", ct.c_ulong), ("total", ct.c_size_t),
                    ("used", ct.c_size_t), ("peak", ct.c_size_t)]

    psapi = ct.WinDLL("psapi", use_last_error=True)
    info = Info()
    info.cb = ct.sizeof(info)
    pages = 0

    @ct.WINFUNCTYPE(ct.c_int, ct.c_void_p, ct.POINTER(File), ct.c_wchar_p)
    def visit(_, file, name):
        nonlocal pages
        pages += file.contents.used
        return 1

    if not psapi.GetPerformanceInfo(ct.byref(info), info.cb) or not psapi.EnumPageFilesW(visit, None):
        raise ct.WinError(ct.get_last_error())
    return {"commit_mib": info.total * info.page_size / 2**20,
            "commit_limit_mib": info.limit * info.page_size / 2**20,
            "pagefile_mib": pages * info.page_size / 2**20}


class Memory:
    """Sample whole-adapter and whole-system usage, including server startup."""
    def __enter__(self):
        self.proc = subprocess.Popen(
            ["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
             "--loop-ms=200"], stdout=subprocess.PIPE, text=True)
        self.samples = []
        self.error = None
        self.thread = threading.Thread(target=self.record, daemon=True)
        self.thread.start()
        return self

    def record(self):
        try:
            for line in self.proc.stdout:
                reading = {"at": time.perf_counter(), "vram_mib": int(line.strip())}
                if os.name == "nt":
                    reading.update(win_memory())
                self.samples.append(reading)
        except Exception as exc:
            self.error = str(exc)

    def __exit__(self, *args):
        self.proc.terminate()
        self.proc.wait(timeout=10)
        self.thread.join(timeout=10)
        self.proc.stdout.close()

    def summary(self):
        if not self.samples:
            return {"error": self.error or "no telemetry samples"}
        return {"samples": len(self.samples), "error": self.error, "initial": self.samples[0],
                "peak": {key: max(row[key] for row in self.samples)
                         for key in self.samples[0] if key != "at"}}


def fetch(url, payload=None, timeout=360):
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode()
    req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code} {exc.read()[:512]!r}") from exc


def metrics(url):
    with fetch(url + "/metrics", timeout=10) as response:
        return {line.rsplit(" ", 1)[0]: float(line.rsplit(" ", 1)[1])
                for line in response.read().decode().splitlines() if line and not line.startswith("#")}


def chat(text, limit, **other):
    return dict(model="hyv3", messages=[dict(role="user", content=text)],
                temperature=0, max_tokens=limit, **other)


def quality(url, prompts=QUALITY):
    results = []
    for text in prompts:
        start = time.perf_counter()
        with fetch(url + "/v1/chat/completions", chat(text, 64, logprobs=True, top_logprobs=5)) as r:
            response = json.load(r)
        choice = response["choices"][0]
        if not choice.get("logprobs", {}).get("content") or choice.get("finish_reason") != "stop":
            raise RuntimeError(f"Missing quality logprobs or stop: {choice!r}")
        results.append({"prompt": text, "response": response, "wall_s": time.perf_counter() - start})
        print(choice["message"]["content"], flush=True)
    return results


def stream(url, text, limit, barrier):
    body = chat(text, limit, stream=True, stream_options={"include_usage": True})
    barrier.wait(timeout=60)
    start = time.perf_counter()
    stamps = []
    output = []
    finish = usage = None
    done = False
    with fetch(url + "/v1/chat/completions", body) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError(event["error"])
            if event.get("usage"):
                usage = event["usage"]
            for choice in event["choices"]:
                content = choice["delta"].get("content")
                if content:
                    stamps.append(time.perf_counter())
                    output.append(content)
                finish = choice.get("finish_reason") or finish
    end = time.perf_counter()
    if not (done and usage and stamps and finish in ("stop", "length")):
        raise RuntimeError(f"incomplete stream ({finish}, {usage}, {len(stamps)} fragments)")
    return {"start": start, "end": end, "first": stamps[0], "ttft_ms": (stamps[0] - start) * 1000,
            "itl_ms": [(b - a) * 1000 for a, b in zip(stamps, stamps[1:])],
            "finish": finish, "usage": usage, "text": "".join(output)}


def percentiles(samples):
    if not samples:
        return None
    p95 = (statistics.quantiles(samples, n=100, method="inclusive")[94]
           if len(samples) > 1 else samples[0])
    return [statistics.median(samples), p95]


def batch(url, texts, limit, *, observe=False):
    before = metrics(url)
    barrier = threading.Barrier(len(texts))
    peaks = {}
    with concurrent.futures.ThreadPoolExecutor(len(texts)) as pool:
        tasks = [pool.submit(stream, url, t, limit, barrier) for t in texts]
        # Poll only during the pressure cases. Keep the timed rate runs free of
        # other HTTP traffic. Page occupancy includes unmaterialized leases.
        if observe:
            while concurrent.futures.wait(tasks, timeout=0.025).not_done:
                for key, value in metrics(url).items():
                    if key in ("llamacpp:requests_processing", "llamacpp:requests_deferred",
                               "llamacpp:kv_cache_tokens", "llamacpp:kv_cache_usage_ratio"):
                        peaks[key] = max(value, peaks.get(key, 0))
        rows = [t.result() for t in tasks]
    after = metrics(url)
    if "ninfer:active_kv_tokens" in after:
        if any(after[k] for k in ("llamacpp:requests_processing", "llamacpp:requests_deferred",
                                  "llamacpp:kv_cache_tokens", "ninfer:active_kv_tokens")):
            raise RuntimeError("active requests or KV remain after the batch")
        # The worker counts every pass, including those that finish between two HTTP polls.
        for key in ("ninfer:peak_active_kv_tokens", "ninfer:peak_active_requests",
                    "ninfer:peak_occupied_kv_pages"):
            peaks[key] = after[key]
    end = max(r["end"] for r in rows)
    wall = end - min(r["start"] for r in rows)
    decoding = end - min(r["first"] for r in rows)
    gen = sum(r["usage"]["completion_tokens"] for r in rows)
    inputs = sum(r["usage"]["prompt_tokens"] for r in rows)
    # This client measure includes time waiting for other prompts and the
    # terminal SSE events. Keep server execution counters separately.
    summary = {"width": len(rows), "wall_s": wall, "prompt": inputs, "output": gen,
               "output_tps": gen / wall, "total_tps": (inputs + gen) / wall,
               "decode_tps": (gen - len(rows)) / decoding,
               "ttft_ms": percentiles([r["ttft_ms"] for r in rows]),
               "itl_ms": percentiles([v for r in rows for v in r["itl_ms"]])}
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return {"summary": summary, "rows": rows, "before": before, "after": after, "peaks": peaks}


def short(width, iteration):
    return [f"翻译成中文，保留编号。\n[{iteration:04d}-{i}] " + TEXT[i % 8] * (5 + i % 3)
            for i in range(width)]


def last_word(n, word="apple"):
    return "Translate the last word to Chinese. Ignore the padding. " + " word" * n + " Last word: " + word


def cancel(url):
    # Disconnect after the first visible output of a long translation. The
    # response must still have work outstanding when the client leaves.
    text = "翻译成中文，保留编号。\n" + "".join(f"[{i}] {s}" for i, s in enumerate(TEXT * 8))
    body = chat(text, 1024, stream=True)
    with fetch(url + "/v1/chat/completions", body) as response:
        for line in response:
            if line.startswith(b"data:") and any(c["delta"].get("content")
                                                 for c in json.loads(line[5:])["choices"]):
                break
        else:
            raise RuntimeError("no content to cancel")
        active = metrics(url)
        if not active["llamacpp:requests_processing"]:
            raise RuntimeError("translation already finished before disconnect")
    start = time.perf_counter()
    while time.perf_counter() - start < 10:
        stopped = metrics(url)
        if not any(stopped[k] for k in ("llamacpp:requests_processing", "llamacpp:requests_deferred",
                                       "llamacpp:kv_cache_tokens")):
            return {"active": active, "after": stopped, "release_s": time.perf_counter() - start}
        time.sleep(0.025)
    raise RuntimeError("requests or KV remained after disconnect")


def workloads(args, url, report):
    if "quality" in args.cases:
        report["quality"] = quality(url)
    if "scores" in args.cases:
        report["scores"] = quality(url, [last_word(5120)])
    if "rate" in args.cases or "chunks" in args.cases:
        report["warmup"] = batch(url, short(max(args.widths), 0), min(args.limit, 12))
    if "rate" in args.cases:
        for n in args.widths:
            report[f"rate_{n}"] = [batch(url, short(n, 100 * n + j), args.limit)
                                   for j in range(1, args.repeat + 1)]
    if "chunks" in args.cases:
        report["chunks"] = [batch(url, [last_word(4032 + i)], 32) for i in range(args.repeat)]
    if "long" in args.cases:
        report["long"] = batch(url, [last_word(20380)], 32)
        if report["long"]["rows"][0]["text"].strip() != "苹果":
            raise RuntimeError("unexpected last-word translation after the 20K prompt")
        report["recovery"] = batch(url, QUALITY[:1], 32)
    if "mixed" in args.cases:
        report["mixed"] = []
        for n in (192, 6144):
            prompts = short(4, n) + [last_word(n + 7 * i, word) for i, word in
                                     enumerate(("apple", "train", "river", "blue"))]
            report["mixed"].append(batch(url, prompts, args.limit, observe=True))
    if "cancel" in args.cases:
        report["cancel"] = cancel(url)
        report["after_cancel"] = batch(url, QUALITY[:1], 32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--llama", action="store_true")
    parser.add_argument("--cases", nargs="+",
                        choices=("rate", "quality", "long", "mixed", "chunks", "scores", "cancel"),
                        default=["quality", "rate"])
    parser.add_argument("--kv", choices=("bf16", "int8"), default="int8")
    parser.add_argument("--context", type=int, default=20480)
    parser.add_argument("--pool", default="24576")
    parser.add_argument("--lanes", type=int, default=8)
    parser.add_argument("--widths", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("extra", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.model.is_file() or not args.server.is_file():
        parser.error("provide an existing server and weight file")
    if args.llama and "cancel" in args.cases:
        parser.error("the disconnect case checks NInfer's no-retention contract")
    if args.out.suffix.lower() != ".json":
        parser.error("--out must name a JSON report")
    if {args.out.resolve(), args.out.with_suffix('.log').resolve()} & {args.server.resolve(),
                                                                      args.model.resolve()}:
        parser.error("choose output paths separate from the server and weights")
    if args.repeat < 1 or min(args.widths) < 1 or args.limit < 1:
        parser.error("repeat, widths and limit must be positive")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd = load(args, port)
    report = {"command": cmd, "cases": args.cases, "limit": args.limit, "complete": False}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(subprocess.list2cmdline(cmd), flush=True)
    try:
        with Memory() as memory, args.out.with_suffix(".log").open("wb") as log:
            start = time.perf_counter()
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            try:
                while time.perf_counter() - start < 240:
                    if proc.poll() is not None:
                        raise RuntimeError(f"server exited with {proc.returncode}, see {log.name}")
                    try:
                        with fetch(url + "/health", timeout=3):
                            break
                    except (OSError, RuntimeError):
                        time.sleep(0.1)
                else:
                    raise TimeoutError("server did not become healthy")
                report["startup_s"] = time.perf_counter() - start
                report["initial"] = metrics(url)
                workloads(args, url, report)
                report["final"] = metrics(url)
                if not args.llama and any(report["final"][k] for k in (
                        "llamacpp:requests_processing", "llamacpp:requests_deferred",
                        "llamacpp:kv_cache_tokens")):
                    raise RuntimeError("NInfer retained active requests or KV after the last response")
                report["complete"] = True
            finally:
                proc.terminate()
                proc.wait(timeout=20)
    finally:
        report["memory"] = memory.summary()
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(report["memory"], flush=True)


if __name__ == "__main__":
    main()
