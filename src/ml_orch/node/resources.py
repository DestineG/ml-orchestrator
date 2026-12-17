"""Best-effort local capacity discovery. No scheduling or workload policy."""

from __future__ import annotations

import csv
import ctypes
import os
import re
import subprocess
import sys
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

PROC = Path("/proc")


@dataclass(frozen=True)
class Resources:
    cpu_millicores: int | None
    ram_limit_bytes: int | None
    ram_available_bytes: int | None
    shm_free_bytes: int | None
    shm_total_bytes: int | None


@dataclass(frozen=True)
class GPU:
    device_id: str
    uuid: str | None
    model: str
    total_bytes: int | None
    free_bytes: int | None
    used_bytes: int | None
    utilization_pct: float | None
    healthy: bool = True


def _number(raw: str) -> int:
    if not raw.isascii() or not raw.isdigit():
        raise ValueError("invalid counter")
    return int(raw)


def _mib(raw: str) -> int | None:
    with suppress(ValueError):
        return _number(raw) << 20
    return None


def probe_gpus(
    gpu_ids: tuple[str, ...] | None, timeout_s: float = 2.0
) -> tuple[GPU, ...] | None:
    if gpu_ids == ():
        return ()
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.total,memory.free,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            timeout=timeout_s,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        devices = []
        for row in csv.reader(output.splitlines(), skipinitialspace=True):
            values = [v.strip() for v in row]
            if len(values) == 3:  # Older health-only output.
                idx, model, free = values
                values = [idx, "", model, "", free, "", ""]
            idx, uuid, model, total, free, used, util = values
            if (
                not idx.isdigit()
                or not model
                or any(ord(c) < 32 or ord(c) == 127 for c in model)
            ):
                return None
            pct = None
            with suppress(ValueError):
                value = float(util)
                if 0 <= value <= 100:
                    pct = value
            devices.append(
                GPU(
                    idx,
                    uuid or None,
                    model,
                    _mib(total) or None,
                    _mib(free),
                    _mib(used),
                    pct,
                )
            )
        if gpu_ids is None:
            return tuple(devices)
        lookup = {key: d for d in devices for key in (d.device_id, d.uuid) if key}
        selected = tuple(lookup[key] for key in gpu_ids)
        return selected if len(set(selected)) == len(selected) else None
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, csv.Error):
        return None


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None


def _unescape(value: str) -> str:
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), value)


def cgroup_paths(
    proc_root: Path = PROC, cgroup_root: Path | None = None
) -> tuple[bool, list[Path]]:
    """Resolve the visible hierarchy, including subtree mounts and cgroup namespaces."""
    groups = (_read(proc_root / "self/cgroup") or "").splitlines()
    mounts = (_read(proc_root / "self/mountinfo") or "").splitlines()
    for unified in (True, False):
        for line in groups:
            ident, controllers, path = line.split(":", 2)
            if unified and (ident != "0" or controllers):
                continue
            if not unified and "cpu" not in controllers.split(","):
                continue
            member = PurePosixPath(path)
            if not member.is_absolute() or ".." in member.parts:
                raise ValueError("invalid cgroup membership")
            root = cgroup_root
            relative = member.relative_to("/")
            for mount in mounts:
                head, sep, tail = mount.partition(" - ")
                fields = tail.split()
                if (
                    not sep
                    or len(fields) < 3
                    or fields[0] != ("cgroup2" if unified else "cgroup")
                ):
                    continue
                if not unified and "cpu" not in fields[2].split(","):
                    continue
                source, target = head.split()[3:5]
                base = PurePosixPath(_unescape(source))
                if member.is_relative_to(base):
                    relative = member.relative_to(base)
                root = cgroup_root or Path(_unescape(target))
                break
            if root is None:
                continue
            paths = [
                root.joinpath(*relative.parts[:i])
                for i in range(len(relative.parts), -1, -1)
            ]
            if any(not p.is_dir() for p in paths):
                raise ValueError("inaccessible cgroup")
            return unified, paths
    return False, []


def _cpuset(raw: str) -> int:
    count = 0
    last = -1
    for part in raw.split(","):
        start, sep, end = part.partition("-")
        lo = _number(start)
        hi = _number(end) if sep else lo
        if lo <= last or hi < lo:
            raise ValueError("invalid CPU range")
        count += hi - lo + 1
        last = hi
    return count


def _cpu(unified: bool, paths: list[Path]) -> int | None:
    limits = []
    host = os.cpu_count()
    if host:
        limits.append(host * 1000)
    affinity = getattr(os, "sched_getaffinity", None)
    if affinity:
        with suppress(OSError):
            limits.append(len(affinity(0)) * 1000)
    for path in paths:
        if unified:
            cpus = _read(path / "cpuset.cpus.effective")
            if cpus:
                limits.append(_cpuset(cpus) * 1000)
            raw = _read(path / "cpu.max")
            if raw is None:
                continue
            quota, period = raw.split()
            unlimited = quota == "max"
        else:
            value = _read(path / "cpu.cfs_quota_us")
            if value is None:
                continue
            quota = value
            period = _read(path / "cpu.cfs_period_us") or ""
            unlimited = quota == "-1"
        divisor = _number(period)
        if not divisor:
            raise ValueError("zero CPU period")
        if not unlimited:
            amount = _number(quota)
            if not amount:
                raise ValueError("zero CPU quota")
            limits.append(1000 * amount // divisor)
    return min(limits, default=None)


def _windows_ram() -> tuple[int | None, int | None]:
    # MEMORYSTATUSEX begins with two DWORDs followed by seven DWORDLONGs.
    buf = (ctypes.c_ulonglong * 8)()
    buf[0] = ctypes.sizeof(buf)
    dll = getattr(ctypes, "windll", None)
    if dll and dll.kernel32.GlobalMemoryStatusEx(ctypes.byref(buf)):
        return int(buf[1]), int(buf[2])
    return None, None


def _host_ram(proc_root: Path) -> tuple[int | None, int | None]:
    if sys.platform == "win32" and proc_root == PROC:
        return _windows_ram()
    info = _read(proc_root / "meminfo") or ""
    values = {
        k: int(v) * 1024
        for k, v in re.findall(
            r"^(MemTotal|MemAvailable):\s+([0-9]+)\s+kB$", info, re.MULTILINE
        )
    }
    return values.get("MemTotal"), values.get("MemAvailable")


def _ram(proc_root: Path, paths: list[Path]) -> tuple[int | None, int | None]:
    total, available = _host_ram(proc_root)
    for path in paths:
        raw = _read(path / "memory.max")
        if raw is None or raw == "max":
            continue
        limit = _number(raw)
        if total is not None:
            total = min(total, limit)
        if available is not None:
            try:
                current = _number(_read(path / "memory.current") or "")
                available = min(available, max(0, limit - current))
            except (OSError, ValueError):
                available = None
    if total is None or available is None:
        return total, None
    return total, min(total, available)


def discover_resources(
    proc_root: Path = PROC,
    cgroup_root: Path | None = None,
    shm_path: Path = Path("/dev/shm"),
) -> Resources:
    cpu = total = available = free = size = None
    unified = False
    paths: list[Path] = []
    with suppress(OSError, ValueError):
        unified, paths = cgroup_paths(proc_root, cgroup_root)
    with suppress(OSError, ValueError):
        cpu = _cpu(unified, paths)
    with suppress(OSError, ValueError, AttributeError):
        total, available = _ram(proc_root, paths if unified else [])
    statvfs = getattr(os, "statvfs", None)
    if statvfs and os.name == "posix":
        with suppress(OSError, AttributeError):
            stat = statvfs(shm_path)
            size = max(0, int(stat.f_blocks * stat.f_frsize))
            if total is not None:
                size = min(size, total)
            free = min(size, max(0, int(stat.f_bavail * stat.f_frsize)))
    return Resources(cpu, total, available, free, size)
