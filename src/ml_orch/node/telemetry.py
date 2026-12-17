"""Attempt-scoped, single-writer resource sampling."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import replace
from pathlib import Path

from ml_orch.contracts.runtime_api import GenerationFence, Telemetry

from .resources import GPU, PROC, cgroup_paths, probe_gpus

UINT64_MAX = (1 << 64) - 1
Probe = Callable[[tuple[str, ...] | None, float], tuple[GPU, ...] | None]


def counter(value: int | None) -> int | None:
    return min(value, UINT64_MAX) if type(value) is int and value >= 0 else None


def _read_counter(path: Path, key: str | None = None) -> int | None:
    with suppress(OSError, ValueError):
        for line in path.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if key is None and len(fields) == 1:
                return counter(int(fields[0]))
            if len(fields) >= 2 and fields[0] == key:
                return counter(int(fields[1]))
    return None


def current_group() -> Path | None:
    with suppress(OSError, ValueError):
        unified, paths = cgroup_paths()
        if unified:
            return paths[0]
    return None


def launch_oom_baseline(group: Path | None) -> int | None:
    # A shared host counter cannot be attributed to this workload.
    if group:
        with suppress(OSError, ValueError):
            if (group / "cgroup.procs").read_text().split() == [
                str(os.getpid())
            ] and not any(p.is_dir() for p in group.iterdir()):
                return _read_counter(group / "memory.events", "oom_kill")
    return None


class TelemetrySampler:
    def __init__(
        self,
        fence: GenerationFence,
        gpu_ids: tuple[str, ...] | None,
        *,
        gpu_count: int | None = None,
        workload_pid: int | None = None,
        group: Path | None = None,
        oom_baseline: int | None = None,
        proc_root: Path = PROC,
        interval_s: float = 5.0,
        probe_timeout_s: float = 2.0,
        probe_fn: Probe = probe_gpus,
        clock: Callable[[], float] = time.monotonic,
        warmup_grace_s: float = 120.0,
        gpu_util_threshold_pct: float = 20.0,
        gpu_vram_ratio_threshold: float = 0.30,
        max_gap_s: float = 10.0,
        initial_seq: int = 0,
        previous: Telemetry | None = None,
    ):
        self.fence = fence
        self.ids = gpu_ids
        self.count = gpu_count if gpu_count is not None else len(gpu_ids or ())
        self.pid = workload_pid
        self.group = group
        self.baseline = oom_baseline
        self.proc_root = proc_root
        self.interval = interval_s
        self.timeout = probe_timeout_s
        self.probe = probe_fn
        self.clock = clock
        self.started = clock()
        self.grace = warmup_grace_s
        self.util_threshold = gpu_util_threshold_pct
        self.ratio_threshold = gpu_vram_ratio_threshold
        self.max_gap = max_gap_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._lock = threading.Lock()
        self._low_since: float | None = None
        self._usage: int | None = None
        self._at: float | None = None
        self._latest = previous or Telemetry()
        self._seq = max(initial_seq, self._latest.sample_seq or 0)

    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout_s: float = 0.02) -> None:
        with self._lock:
            self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout_s)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.sample_once()
            if self._stop.wait(self.interval):
                return

    def sample_once(self) -> None:
        """Called serially by the sampler thread, or directly by deterministic tests."""
        devices = None
        if self.count:
            with suppress(Exception):  # A probe failure must break the streak.
                devices = self.probe(self.ids, self.timeout)
        now = self.clock()
        gap = now - self._at if self._at is not None else 0.0
        util = None
        used = total = None
        low = False
        if (
            devices
            and len(devices) == (len(self.ids) if self.ids is not None else self.count)
            and all(d.healthy for d in devices)
        ):
            pcts = [
                d.utilization_pct
                for d in devices
                if d.utilization_pct is not None and 0 <= d.utilization_pct <= 100
            ]
            sizes = [
                d.total_bytes
                for d in devices
                if type(d.total_bytes) is int and d.total_bytes > 0
            ]
            usages = [
                d.used_bytes
                for d in devices
                if type(d.used_bytes) is int and d.used_bytes >= 0
            ]
            if len(pcts) == len(devices):
                util = round(max(pcts), 1)
            if len(sizes) == len(devices):
                total = min(sizes)
            if len(usages) == len(devices):
                used = max(usages)
            if util is not None and total is not None and used is not None:
                low = (
                    all(d.free_bytes is not None and d.free_bytes >= 0 for d in devices)
                    and max(pcts) < self.util_threshold
                    and all(u / t < self.ratio_threshold for u, t in zip(usages, sizes))
                )
        if not low or now - self.started < self.grace:
            self._low_since = None
        elif self._low_since is None or gap > self.max_gap or gap < 0:
            self._low_since = now
        cpu = memory = None
        kills = self._latest.oom_kills
        if self.group:
            usage = _read_counter(self.group / "cpu.stat", "usage_usec")
            if (
                usage is not None
                and self._usage is not None
                and gap > 0
                and usage >= self._usage
            ):
                cpu = int((usage - self._usage) / (gap * 1000))
            self._usage = usage
            memory = _read_counter(self.group / "memory.current")
            if self.baseline is not None:
                events = _read_counter(self.group / "memory.events", "oom_kill")
                if events is not None and events >= self.baseline:
                    kills = max(kills or 0, events - self.baseline)
        if memory is None and self.pid:
            rss = _read_counter(self.proc_root / str(self.pid) / "status", "VmRSS:")
            if rss is not None:
                memory = counter(rss * 1024)
        peak = self._latest.memory_peak_bytes
        self._seq += 1
        sample = Telemetry(
            sample_seq=counter(self._seq),
            gpu_utilization_pct=util,
            gpu_used_bytes=counter(used),
            gpu_total_bytes=counter(total),
            cpu_millicores=counter(cpu),
            memory_current_bytes=memory,
            memory_peak_bytes=max(peak or 0, memory) if memory is not None else peak,
            oom_kills=kills,
            low_util_s=counter(int(now - self._low_since))
            if self._low_since is not None
            else None,
        )
        with self._lock:
            if not self._stop.is_set():
                self._at, self._latest = now, sample

    def snapshot(
        self,
        now_mono_s: float,
        *,
        global_step: int | None = None,
        terminal: bool = False,
    ) -> Telemetry:
        with self._lock:
            at, sample = self._at, self._latest
        age = counter(int(max(0.0, now_mono_s - at) * 1000)) if at is not None else None
        if terminal or age is not None and age > 15000:
            sample = replace(
                sample,
                gpu_utilization_pct=None,
                gpu_used_bytes=None,
                cpu_millicores=None,
                memory_current_bytes=None,
                low_util_s=None,
            )
        return replace(sample, global_step=counter(global_step), sample_age_ms=age)
