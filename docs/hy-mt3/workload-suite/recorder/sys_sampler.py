#!/usr/bin/env python3
"""Low-overhead system, NVML GPU, and NInfer Prometheus metrics sampler.

Adapted from ``hymt3/recorder/sys_sampler.py`` for Windows and NInfer:

* system memory uses Win32 ``GlobalMemoryStatusEx`` (falling back to
  ``/proc/meminfo`` on Linux) instead of Linux-only ``/proc`` reads;
* the metrics reader is standard-library HTTP, recognising ``ninfer:``,
  ``llamacpp:`` and legacy ``sglang:`` series;
* GPU rows add power, temperature and clocks alongside the original VRAM,
  utilization and PCIe fields.

Environment: ``METRICS_URL``, ``WORKLOAD_LOG_DIR``, ``SAMPLE_INTERVAL_SEC``,
``GPU_INDEX``.
"""

from __future__ import annotations

import ctypes
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import time
from typing import Any
import urllib.request

try:
    import orjson

    def _dumps(obj: Any) -> bytes:
        return orjson.dumps(obj)
except Exception:  # pragma: no cover - portable stdlib fallback
    orjson = None

    def _dumps(obj: Any) -> bytes:
        return json.dumps(obj, ensure_ascii=False).encode("utf-8")

try:
    import pynvml
except Exception:  # pragma: no cover - sampler still records system metrics
    pynvml = None


SUITE_ROOT = Path(__file__).resolve().parents[1]
METRICS_URL = os.environ.get("METRICS_URL", "http://127.0.0.1:30001/metrics")
LOG_DIR = Path(os.environ.get("WORKLOAD_LOG_DIR", str(SUITE_ROOT / "logs")))
INTERVAL_SEC = float(os.environ.get("SAMPLE_INTERVAL_SEC", "1.0"))
GPU_INDEX = int(os.environ.get("GPU_INDEX", "0"))

_STOP = False


def _on_sig(_signum: int, _frame: Any) -> None:
    global _STOP
    _STOP = True


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _read_windows_memory() -> dict[str, int | None]:
    status = _MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("GlobalMemoryStatusEx failed")
    mib = 1024 * 1024
    return {
        "ram_avail_mib": status.ullAvailPhys // mib,
        "ram_total_mib": status.ullTotalPhys // mib,
        "commit_used_mib": (status.ullTotalPageFile - status.ullAvailPageFile) // mib,
        "commit_limit_mib": status.ullTotalPageFile // mib,
        "swap_used_mib": None,
    }


def _read_proc_mem_swap() -> dict[str, int]:
    mem: dict[str, int] = {}
    with open("/proc/meminfo", "r", encoding="utf-8") as fh:
        for line in fh:
            k, rest = line.split(":", 1)
            if k in ("MemAvailable", "MemTotal", "Shmem", "SwapTotal", "SwapFree"):
                mem[k] = int(rest.strip().split()[0])  # KiB
    swap_used_mib = (mem.get("SwapTotal", 0) - mem.get("SwapFree", 0)) // 1024
    out: dict[str, Any] = {
        "ram_avail_mib": mem.get("MemAvailable", 0) // 1024,
        "ram_total_mib": mem.get("MemTotal", 0) // 1024,
        "swap_used_mib": swap_used_mib,
        "commit_used_mib": None,
        "commit_limit_mib": None,
    }
    with open("/proc/vmstat", "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) == 2 and parts[0] in ("pswpin", "pswpout"):
                out[parts[0]] = int(parts[1])
    return out


def _read_system_memory() -> dict[str, Any]:
    if os.name == "nt":
        try:
            return _read_windows_memory()
        except Exception:
            return {}
    try:
        return _read_proc_mem_swap()
    except Exception:
        return {}


_METRIC_PREFIXES = ("ninfer:", "llamacpp:", "sglang:")


def _parse_server_metrics(text: str) -> dict[str, float]:
    parsed: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if not line.startswith(_METRIC_PREFIXES):
            continue
        name_part, _, val_part = line.rpartition(" ")
        if not name_part or "_bucket" in name_part:
            continue
        metric_name = name_part.split("{", 1)[0]
        try:
            value = float(val_part)
        except ValueError:
            continue
        if value != value:  # NaN
            continue
        parsed[metric_name] = parsed.get(metric_name, 0.0) + value
    return parsed


class _GpuReader:
    def __init__(self) -> None:
        self.handle = None
        if pynvml is None:
            return
        try:
            pynvml.nvmlInit()
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(GPU_INDEX)
        except Exception:
            self.handle = None

    def close(self) -> None:
        if pynvml is not None and self.handle is not None:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
        self.handle = None

    def read(self) -> dict[str, Any]:
        if self.handle is None:
            return {}
        mib = 1024 * 1024
        try:
            mem = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
            util = pynvml.nvmlDeviceGetUtilizationRates(self.handle)
            row: dict[str, Any] = {
                "vram_used_mib": mem.used // mib,
                "vram_total_mib": mem.total // mib,
                "gpu_util_pct": util.gpu,
                "mem_util_pct": util.memory,
            }
            for key, getter, scale in (
                ("power_w", lambda h: pynvml.nvmlDeviceGetPowerUsage(h), 1000.0),
                ("power_limit_w", lambda h: pynvml.nvmlDeviceGetPowerManagementLimit(h), 1000.0),
                ("temperature_c", lambda h: pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU), 1.0),
                ("sm_clock_mhz", lambda h: pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM), 1.0),
                ("mem_clock_mhz", lambda h: pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_MEM), 1.0),
                ("pcie_rx_mbs", lambda h: pynvml.nvmlDeviceGetPcieThroughput(h, pynvml.NVML_PCIE_UTIL_RX_BYTES), 1024.0),
                ("pcie_tx_mbs", lambda h: pynvml.nvmlDeviceGetPcieThroughput(h, pynvml.NVML_PCIE_UTIL_TX_BYTES), 1024.0),
            ):
                try:
                    row[key] = round(getter(self.handle) / scale, 2)
                except Exception:
                    row[key] = None
            return row
        except Exception:
            return {}


_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _read_server_metrics() -> dict[str, float] | None:
    try:
        with _opener.open(METRICS_URL, timeout=1.5) as resp:
            if resp.status != 200:
                return None
            return _parse_server_metrics(resp.read().decode("utf-8", "replace"))
    except Exception:
        return None


def main() -> None:
    global _STOP
    for signame in ("SIGTERM", "SIGINT", "SIGBREAK"):
        sig = getattr(signal, signame, None)
        if sig is not None:
            try:
                signal.signal(sig, _on_sig)
            except (ValueError, OSError):
                pass

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    gpu = _GpuReader()
    cur_day = ""
    fh = None
    try:
        while not _STOP:
            t0 = time.monotonic()
            row: dict[str, Any] = {"ts_iso": datetime.now().isoformat(timespec="milliseconds")}
            row.update(gpu.read())
            row.update(_read_system_memory())
            metrics = _read_server_metrics()
            if metrics is not None:
                row["server_metrics"] = metrics

            now = datetime.now()
            day = now.strftime("%Y%m%d")
            target_path = LOG_DIR / f"sys_metrics_{day}.jsonl"
            if day != cur_day or fh is None or not target_path.exists():
                if fh is not None:
                    fh.close()
                cur_day = day
                fh = open(target_path, "ab", buffering=8192)

            row["ts_iso"] = now.isoformat(timespec="milliseconds")
            fh.write(_dumps(row))
            fh.write(b"\n")
            fh.flush()

            sleep_s = INTERVAL_SEC - (time.monotonic() - t0)
            if sleep_s > 0:
                time.sleep(sleep_s)
    finally:
        if fh is not None:
            fh.close()
        gpu.close()


if __name__ == "__main__":
    main()
