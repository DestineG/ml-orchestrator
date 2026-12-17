from __future__ import annotations

import ctypes
import errno
import json
import os
import subprocess
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ml_orch.contracts import canonical_json
from ml_orch.contracts.compute import GPUInfo
from ml_orch.contracts.enums import AttemptState as State
from ml_orch.contracts.runtime_api import (
    RuntimeStateResponse,
    StopJobBody,
    StopJobRequest,
    Telemetry,
)
from ml_orch.contracts.storage import ObjectRef
from ml_orch.core.broker import HttpRuntimeClient
from ml_orch.node import resources, runtime_service
from ml_orch.node.resources import GPU, Resources, discover_resources, probe_gpus
from ml_orch.node.runtime_service import RuntimeService, _pack_state
from ml_orch.node.telemetry import UINT64_MAX, TelemetrySampler

from .test_runtime import F, Q, setup_job, wait


def test_hierarchy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proc = tmp_path / "proc"
    root = tmp_path / "cg"
    parent = root / "jobs"
    leaf = parent / "train"
    leaf.mkdir(parents=True)
    (proc / "self").mkdir(parents=True)
    (proc / "meminfo").write_text("MemTotal: 100 kB\nMemAvailable: 80 kB\n")
    (proc / "self/mountinfo").write_text(
        "20 1 0:4 /tenant /sys/fs/cgroup rw - cgroup2 cgroup rw\n"
    )
    (proc / "self/cgroup").write_text("0::/tenant/jobs/train\n")
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: range(8), raising=False)
    (root / "cpu.max").write_text("600000 100000")
    (parent / "cpu.max").write_text("175099 100000")
    (leaf / "cpu.max").write_text("max 100000")
    (leaf / "cpuset.cpus.effective").write_text("0-3,6")
    (root / "memory.max").write_text("70000")
    (root / "memory.current").write_text("69000")
    (parent / "memory.max").write_text("60000")
    (parent / "memory.current").write_text("1000")
    (leaf / "memory.max").write_text("max")

    def read() -> Resources:
        return discover_resources(proc, root, tmp_path / "missing")

    assert read() == Resources(1750, 60000, 1000, None, None)
    (parent / "cpu.max").write_text("max 100000")
    assert read().cpu_millicores == 5000
    (parent / "cpu.max").write_text("1 0")
    (root / "memory.current").unlink()
    assert read() == Resources(None, 60000, None, None, None)
    (root / "memory.max").write_text("not-a-limit")
    assert read().ram_limit_bytes is None
    (root / "memory.max").unlink()
    (root / "memory.max").mkdir()
    assert read().ram_limit_bytes is None
    (proc / "self/cgroup").write_text("4:cpu,cpuacct:/jobs/train")
    (proc / "self/mountinfo").write_text(
        "20 1 0:4 / /sys/fs/cgroup/cpu rw - cgroup cpu rw,cpu,cpuacct\n"
    )
    (parent / "cpu.cfs_quota_us").write_text("34567")
    (parent / "cpu.cfs_period_us").write_text("100000")
    assert read() == Resources(345, 102400, 81920, None, None)
    (proc / "self/cgroup").unlink()
    assert read() == Resources(8000, 102400, 81920, None, None)


def test_shared_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "meminfo").write_text("MemTotal: 16 kB\nMemAvailable: 12 kB\n")
    stat = SimpleNamespace(f_blocks=10, f_bavail=3, f_frsize=4096)
    system = SimpleNamespace(
        name="posix", cpu_count=lambda: 4, statvfs=lambda path: stat
    )
    monkeypatch.setattr(resources, "os", system)
    assert discover_resources(tmp_path) == Resources(4000, 16384, 12288, 12288, 16384)
    stat.f_bavail = 8
    assert discover_resources(tmp_path).shm_free_bytes == 16384
    system.name = "nt"
    assert discover_resources(tmp_path).shm_total_bytes is None


def test_cpu_only_rss_fallback(tmp_path: Path) -> None:
    (tmp_path / "123").mkdir()
    (tmp_path / "123/status").write_text("VmRSS: 777 kB\n")
    sampler = TelemetrySampler(
        F, (), workload_pid=123, proc_root=tmp_path, clock=lambda: 0.0
    )
    sampler.sample_once()
    assert sampler.snapshot(10) == Telemetry(
        sample_seq=1,
        sample_age_ms=10000,
        memory_current_bytes=777 * 1024,
        memory_peak_bytes=777 * 1024,
    )


def test_windows_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    def status(ptr: Any) -> int:
        assert ptr._obj[0] == 64
        ptr._obj[1] = 1234
        ptr._obj[2] = 567
        return 1

    monkeypatch.setattr(
        ctypes,
        "windll",
        SimpleNamespace(kernel32=SimpleNamespace(GlobalMemoryStatusEx=status)),
        raising=False,
    )
    assert resources._windows_ram() == (1234, 567)


def test_gpu_query(monkeypatch: pytest.MonkeyPatch) -> None:
    def query(argv: list[str], **kw: Any) -> str:
        assert kw["timeout"] == 2
        assert (
            argv[1]
            == "--query-gpu=index,uuid,name,memory.total,memory.free,memory.used,utilization.gpu"
        )
        return "0, GPU-a, A, 10, 8, 2, 19.9\n1, GPU-b, B, 20, N/A, 3, N/A"

    monkeypatch.setattr(subprocess, "check_output", query)
    assert probe_gpus(()) == ()
    assert probe_gpus(("GPU-a", "0")) is None
    assert probe_gpus(("0", "missing")) is None
    assert probe_gpus(("GPU-b", "0")) == (
        GPU("1", "GPU-b", "B", 20 << 20, None, 3 << 20, None),
        GPU("0", "GPU-a", "A", 10 << 20, 8 << 20, 2 << 20, 19.9),
    )


def test_sampler_boundaries(tmp_path: Path) -> None:
    now = 0.0
    a = GPU("0", "a", "A", 1000, 701, 299, 19.9)
    b = GPU("1", "b", "B", 2000, 1500, 500, 10)
    devices: tuple[GPU, ...] = (a, b)
    sampler = TelemetrySampler(
        F,
        ("0", "1"),
        clock=lambda: now,
        probe_fn=lambda ids, timeout: devices,
        group=tmp_path,
        oom_baseline=3,
    )

    def sample(at: float) -> Telemetry:
        nonlocal now
        now = at
        sampler.sample_once()
        return sampler.snapshot(now)

    (tmp_path / "memory.current").write_text("450")
    (tmp_path / "cpu.stat").write_text("usage_usec 10")
    (tmp_path / "memory.events").write_text("oom_kill 5")
    assert sample(119).low_util_s is None
    (tmp_path / "memory.current").write_text("300")
    (tmp_path / "cpu.stat").write_text("usage_usec 1234010")
    start = sample(120)
    assert start.low_util_s == 0 and start.cpu_millicores == 1234
    assert start.gpu_used_bytes == 500 and start.gpu_total_bytes == 1000
    for at in range(130, 420, 10):
        assert sample(at).low_util_s == at - 120
    assert sample(419).low_util_s == 299
    last = sample(420)
    assert last.low_util_s == 300 and last.gpu_utilization_pct == 19.9
    assert sampler.snapshot(435).low_util_s == 300
    stale = sampler.snapshot(435.002, global_step=UINT64_MAX + 1)
    assert stale.sample_age_ms is not None and stale.sample_age_ms > 15000
    assert stale == Telemetry(
        sample_seq=last.sample_seq,
        sample_age_ms=stale.sample_age_ms,
        memory_peak_bytes=450,
        global_step=UINT64_MAX,
        oom_kills=2,
        gpu_total_bytes=1000,
    )
    assert sample(431).low_util_s == 0
    for bad in (
        replace(b, utilization_pct=20),
        replace(b, used_bytes=600),
        replace(b, used_bytes=None),
        replace(b, utilization_pct=float("nan")),
        replace(b, total_bytes=0),
    ):
        devices = (a, bad)
        assert sample(now + 1).low_util_s is None
        devices = (a, b)
        assert sample(now + 1).low_util_s == 0
    devices = (a,)
    assert sample(now + 1).low_util_s is None
    terminal = sampler.snapshot(now, terminal=True)
    assert terminal.memory_peak_bytes == 450 and terminal.oom_kills == 2
    sampler.stop()
    assert sample(now + 1).sample_seq == terminal.sample_seq


def test_state_budget() -> None:
    sample = Telemetry(
        19.9,
        UINT64_MAX,
        UINT64_MAX,
        UINT64_MAX,
        UINT64_MAX,
        100,
        UINT64_MAX,
        UINT64_MAX,
        UINT64_MAX,
        UINT64_MAX,
        300,
    )
    ref = ObjectRef("local", "id", "x", None, 3, "1" * 64)
    base = RuntimeStateResponse(
        F,
        State.RUNNING,
        5,
        10,
        20,
        0,
        telemetry=sample,
        latest_object_ref=ref,
        error_signature="\u754c" * 256,
    )
    exact = replace(
        base, latest_object_ref=replace(ref, uri="x" * (2048 - len(base.to_json())))
    )
    assert len(exact.to_json()) == 2047
    data = exact.to_dict()
    data["telemetry"] = sample
    assert _pack_state(data.copy()) == exact
    assert exact.latest_object_ref
    data["latest_object_ref"] = replace(
        exact.latest_object_ref, uri=exact.latest_object_ref.uri + "x"
    ).to_dict()
    assert len(canonical_json({**data, "telemetry": sample.to_dict()})) == 2048
    assert _pack_state(data.copy()) == replace(exact, latest_object_ref=None)
    data["latest_manifest_id"] = "m" * 800
    result = _pack_state(data.copy())
    assert (
        result.telemetry.sample_seq == UINT64_MAX and result.telemetry.low_util_s == 300
    )
    assert result.telemetry.memory_current_bytes is None
    assert result.error_signature and len(result.error_signature) < 256
    assert RuntimeStateResponse.from_json(result.to_json()) == result
    data["latest_manifest_id"] = "m" * 3000
    assert _pack_state(data).latest_manifest_id is None


def test_runtime_hints_and_slow_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proxy, _, request = setup_job(tmp_path)
    original = request.body.spec.compute_spec_sha256()
    monkeypatch.setattr(
        runtime_service,
        "discover_resources",
        lambda: Resources(1500, 800, 400, 100, 200),
    )
    entered = threading.Event()

    def slow(ids: tuple[str, ...] | None, timeout: float) -> None:
        entered.set()
        time.sleep(timeout)

    svc = RuntimeService(
        tmp_path / "node",
        proxy,
        gpu_ids=("0", "1"),
        telemetry_probe=slow,
        gpu_probe=lambda: (
            GPUInfo("0", "A", 20, True, 40),
            GPUInfo("1", "B", 30, True, 35),
        ),
    )
    server = svc.http_server()
    thread = threading.Thread(target=server.serve_forever, args=(0.01,))
    thread.start()
    try:
        health = svc.healthz()
        assert (
            health.cpu_limit_millicores,
            health.memory_limit_bytes,
            health.ram_free_bytes,
            health.shm_total_bytes,
        ) == (1500, 800, 400, 200)
        svc.start_job(request)
        assert entered.wait(5)
        client = HttpRuntimeClient(f"http://127.0.0.1:{server.server_port}")
        before = time.monotonic()
        assert client.get_state(Q).state is State.RUNNING
        assert time.monotonic() - before < 0.15
        env = json.loads((svc.work / "config.json").read_bytes())["env"]
        assert (
            original
            == env["JOB_SPEC_SHA256"]
            == request.body.spec.compute_spec_sha256()
        )
        for key, value in {
            "CPU_MILLICORES": 1500,
            "RAM_LIMIT_BYTES": 800,
            "RAM_AVAILABLE_BYTES": 400,
            "GPU_COUNT": 2,
            "GPU_VRAM_TOTAL_BYTES": 35,
            "GPU_VRAM_FREE_BYTES": 20,
            "SHM_FREE_BYTES": 100,
        }.items():
            assert env["JOB_" + key] == str(value)
        wait(lambda: svc.get_state(Q).telemetry.sample_seq)
        seq = svc.get_state(Q).telemetry.sample_seq

        def full_disk(path: Path, data: bytes) -> None:
            raise OSError(errno.ENOSPC, "full")

        with monkeypatch.context() as patch:
            patch.setattr(runtime_service, "atomic_write", full_disk)
            svc.close()
        assert not (svc.work / "stop").exists()
        svc = RuntimeService(
            tmp_path / "node", proxy, telemetry_probe=lambda ids, timeout: None
        )
        wait(lambda: (svc.get_state(Q).telemetry.sample_seq or 0) > (seq or 0))
        svc.stop_job(StopJobRequest("stop", StopJobBody(F, 3)))
        wait(lambda: svc.state is State.STOPPED)
        assert svc.get_state(Q).telemetry.sample_seq
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
        svc.close()


def test_inaccessible_cgroups_and_empty_cpuset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "meminfo").write_text("MemTotal: 100 kB\nMemAvailable: 80 kB\n")
    monkeypatch.setattr(os, "cpu_count", lambda: 4)
    monkeypatch.setattr(os, "sched_getaffinity", None, raising=False)

    def denied(*args: object) -> None:
        raise PermissionError()

    monkeypatch.setattr(resources, "cgroup_paths", denied)
    assert discover_resources(tmp_path, shm_path=tmp_path / "missing") == Resources(
        4000, 102400, 81920, None, None
    )
    monkeypatch.setattr(resources, "cgroup_paths", lambda *_: (True, [tmp_path]))
    (tmp_path / "cpuset.cpus.effective").write_text("\n")
    (tmp_path / "cpu.max").write_text("50000 100000")
    assert discover_resources(tmp_path).cpu_millicores == 500


def test_close_persists_draining_usage(tmp_path: Path) -> None:
    proxy, _, _ = setup_job(tmp_path)
    service = RuntimeService(tmp_path / "node", proxy)
    service.wal["state"] = State.DRAINING.value
    sampler = TelemetrySampler(F, ())
    sampler.sample_once()
    service._sampler = sampler
    service.close()
    assert json.loads(service.wal_path.read_bytes())["usage"]["sample_seq"] == 1
