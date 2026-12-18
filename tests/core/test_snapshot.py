from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from test_control import Rig
from test_control import rig as rig  # noqa: PLC0414

from ml_orch.core import (
    WorkflowEngine,
    WorkflowNode,
    WorkflowSpec,
    read_cluster_snapshot,
)
from ml_orch.core._locks import exclusive_file_lock
from ml_orch.core.ledger import Handoff


def test_empty(tmp_path: Path):
    root = tmp_path / "absent"
    result = read_cluster_snapshot(root)
    assert result["schema_version"] == "snapshot.v1"
    assert not any(result["summary"].values()) and not root.exists()


def test_read_only(rig: Rig):
    s = rig.service
    g = s.create_grant(
        billing_scope=s.resolve("default").billing_scope,
        max_spend=7,
        expires_at_s=time.time() + 1000,
        acknowledged_best_effort_stop=True,
    )
    state = s.submit_experiment(rig.spec, rig.policy, grant_id=g.grant_id)
    _, a, l = s.store.current(state.track_id)
    s.store.save(lease=replace(l, handoff=Handoff(1, a.attempt_id, "private-value", 2)))
    WorkflowEngine(s).submit_workflow(
        WorkflowSpec((WorkflowNode("job", rig.spec, rig.policy),))
    )
    (rig.path / "live_snapshot.json").write_text(
        '{"ok":true,"nested":{"token":"private-value"}}'
    )
    (rig.path / "events.jsonl").write_text(
        "".join(
            json.dumps({"i": i, "secret": "private-value"}) + "\n" for i in range(1000)
        )
    )

    def files():
        return {
            f: (f.read_bytes(), f.stat().st_mtime_ns)
            for f in rig.path.rglob("*")
            if f.is_file()
        }

    before = files()
    result = read_cluster_snapshot(str(rig.path), recent_events=2)
    assert files() == before
    assert result["summary"] == dict.fromkeys(
        ["targets", "grants", "leases", "tracks", "workflows", "billing_scopes"], 1
    )
    assert result["leases"][0]["lease_id"] == state.lease_id
    assert result["grants"][0]["available"] == 1
    assert result["recent_events"] == [{"i": 998}, {"i": 999}]
    assert result["live"]["ok"] and result["live_snapshot_age_s"] >= 0
    assert "private-value" not in json.dumps(result, allow_nan=False)
    assert read_cluster_snapshot(rig.path, recent_events=0)["recent_events"] == []


def test_legacy_without_upgrade(tmp_path: Path):
    wal = tmp_path / "control.wal"
    raw = b'{"tracks":{},"attempts":{},"leases":{},"generations":{},"billing":{"billing_unit":"CU","balance":5}}'
    wal.write_bytes(raw)
    assert read_cluster_snapshot(tmp_path)["billing_scopes"][0]["account_balance"] == 5
    assert wal.read_bytes() == raw and list(tmp_path.iterdir()) == [wal]


def test_lock_serializes_threads_and_processes(tmp_path: Path):
    lock = tmp_path / "lock"
    counter = tmp_path / "counter"
    counter.write_text("0")

    def increment():
        with lock.open("a+b") as handle, exclusive_file_lock(handle):
            value = int(counter.read_text())
            time.sleep(0.01)
            counter.write_text(str(value + 1))

    child = """from ml_orch.core._locks import exclusive_file_lock
from pathlib import Path
import sys, time
with open(sys.argv[1], "a+b") as handle:
    print("ready",flush=True)
    with exclusive_file_lock(handle):
        counter=Path(sys.argv[2])
        value=int(counter.read_text())
        time.sleep(.02)
        counter.write_text(str(value+1))
"""
    with subprocess.Popen(
        [sys.executable, "-c", child, str(lock), str(counter)],
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        with lock.open("a+b") as handle, exclusive_file_lock(handle):
            assert proc.stdout and proc.stdout.readline().strip() == "ready"
            time.sleep(0.1)
            assert counter.read_text() == "0"
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda _: increment(), range(8)))
        assert proc.wait(timeout=10) == 0
    assert counter.read_text() == "9"


def test_corrupt_optional_live_image(tmp_path):
    for raw in (b"{", b"[]", b"\xff"):
        (tmp_path / "live_snapshot.json").write_bytes(raw)
        assert not read_cluster_snapshot(tmp_path)["live"]
