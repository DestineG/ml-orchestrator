import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from ml_orch.contracts.errors import GenerationConflictError
from ml_orch.contracts.runtime_api import UpdatePolicyBody, UpdatePolicyRequest
from ml_orch.node.idle_guard import IdleGuard, main
from ml_orch.node.job_supervisor import acquire_lock
from ml_orch.node.runtime_service import TERMINAL, RuntimeService

from .test_runtime import SUCCESS, F, setup_job, wait


def test_rotation_and_job_lock(tmp_path: Path) -> None:
    now = 100
    guard = IdleGuard(tmp_path, "lease", clock=lambda: now)
    assert guard.arm(0, 100, lease_expires_at_s=150) == 120
    guard.claim(0, F, 50)
    guard.claim(0, F, 60)
    guard.claim(0, F, 10)
    assert json.loads(guard.path.read_bytes())["backstop_deadline_s"] == 150
    with pytest.raises(GenerationConflictError):
        guard.claim(0, replace(F, generation=2), 60)
    with pytest.raises(GenerationConflictError):
        guard.claim(1, F, 60)
    now += 2
    assert not guard.terminal(0, retain=True, idle_timeout_s=80)
    guard.begin_rotation(0, 1)
    guard = IdleGuard(tmp_path, "lease", clock=lambda: now)
    assert guard.status() == (True, 18)
    with pytest.raises(GenerationConflictError):
        guard.arm(0, 200)
    assert guard.arm(1, 200) == 120
    guard.begin_rotation(1, 2)
    now = 120
    job = tmp_path / "job.lock"
    release = Mock()
    with acquire_lock(job):
        assert not guard.poll_once(release, job_lock_path=job)
    assert guard.poll_once(release, job_lock_path=job)
    release.assert_called_once()
    with pytest.raises(GenerationConflictError):
        guard.claim(2, F, 30)
    with pytest.raises(GenerationConflictError):
        guard.arm(3, 10)


def test_expiry_racing_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = 1
    proxy, _, req = setup_job(tmp_path)
    guard = IdleGuard(tmp_path / "guard", "lease", clock=lambda: now)
    guard.arm(0, 10)
    monkeypatch.setenv("ML_ORCH_HANDOFF_TOKEN", "hello")
    service = RuntimeService(
        tmp_path / "node", proxy, idle_guard=guard, gpu_probe=lambda: ()
    )
    try:
        for now in (1, 4, 10, 11):
            health = service.healthz()
            assert health.handoff_token == "hello"
            assert health.idle_remaining_s == 11 - now
            assert health.idle_guard_ready == (now < 11)
        with pytest.raises(GenerationConflictError):
            service.start_job(req)
        assert not service.wal_path.exists()
    finally:
        service.close()


@pytest.mark.parametrize("retain", [True, False])
def test_terminal_and_patch(tmp_path: Path, retain: bool) -> None:
    proxy, _, req = setup_job(tmp_path, SUCCESS)
    guard = IdleGuard(tmp_path / "guard", "lease", clock=lambda: 1)
    guard.arm(0, 10)
    release = Mock()
    service = RuntimeService(
        tmp_path / "node",
        proxy,
        idle_guard=guard,
        idle_watchdog_timeout_s=30,
        supports_self_release=True,
        on_terminal=release,
    )
    try:
        service.start_job(req)
        policy = replace(
            req.body.policy,
            policy_rev=req.body.policy.policy_rev + 1,
            hard_deadline_s=40,
            allow_warm_reuse=retain,
        )
        service.update_policy(
            UpdatePolicyRequest(
                "patch", UpdatePolicyBody(F, req.body.policy.policy_rev, policy)
            )
        )
        assert 338 < json.loads(guard.path.read_bytes())["backstop_deadline_s"] <= 341
        wait(lambda: service.state in TERMINAL)
        if retain:
            assert guard.status() == (True, 30)
            release.assert_not_called()
        else:
            wait(lambda: release.called)
            assert not guard.status()[0]
    finally:
        service.close()


def test_detached_guard(tmp_path: Path) -> None:
    marker = tmp_path / "released"
    guard = IdleGuard(tmp_path, "lease")
    guard.arm(0, 0)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "ml_orch.node.idle_guard",
            "--guard-dir",
            str(tmp_path),
            "--lease-id",
            "lease",
            "--release-cmd",
            sys.executable,
            "-c",
            "import os,pathlib,sys; pathlib.Path(sys.argv[1]).write_text(os.environ['ML_ORCH_IDLE_GUARD'])",
            str(marker),
        ],
        env={**os.environ, "ML_ORCH_IDLE_GUARD": "lease"},
        check=True,
        timeout=10,
    )
    assert marker.read_text() == "lease"


def test_guard_loop_retries(tmp_path: Path) -> None:
    argv = [
        "guard",
        "--guard-dir",
        str(tmp_path),
        "--lease-id",
        "lease",
        "--release-cmd",
        "release",
    ]
    with (
        patch.dict(os.environ),
        patch.object(sys, "argv", argv),
        patch.object(
            IdleGuard, "poll_once", side_effect=[OSError(), RuntimeError(), True]
        ) as poll,
        patch("ml_orch.node.idle_guard.time.sleep") as sleep,
    ):
        main()
        assert poll.call_count == 3
        assert [c.args[0] for c in sleep.call_args_list] == [1, 2]


def test_failed_job_never_retained(tmp_path: Path) -> None:
    proxy, _, req = setup_job(tmp_path, "raise SystemExit(1)")
    guard = IdleGuard(tmp_path / "guard", "lease")
    guard.arm(0, 30)
    release = Mock()
    service = RuntimeService(
        tmp_path / "node",
        proxy,
        idle_guard=guard,
        idle_watchdog_timeout_s=30,
        supports_self_release=True,
        on_terminal=release,
    )
    try:
        body = replace(req.body, policy=replace(req.body.policy, allow_warm_reuse=True))
        service.start_job(replace(req, body=body))
        wait(lambda: release.called)
        assert service.state.value == "FAILED" and not guard.status()[0]
    finally:
        service.close()


def test_claim_replay_preserves_deadline_and_rejects_expired(tmp_path: Path) -> None:
    now = 100.0
    guard = IdleGuard(tmp_path, "lease", clock=lambda: now)
    guard.arm(0, 100)
    guard.claim(0, F, 50)
    now = 140.0
    guard.claim(0, F, 50)
    assert json.loads(guard.path.read_bytes())["backstop_deadline_s"] == 150.0
    now = 150.0
    with pytest.raises(GenerationConflictError):
        guard.claim(0, F, 50)


def test_zero_ttl_successor_forces_immediate_release(tmp_path: Path) -> None:
    proxy, _, req = setup_job(tmp_path, SUCCESS)
    guard = IdleGuard(tmp_path / "guard", "lease")
    guard.arm(0, 3720)
    release = Mock()
    service = RuntimeService(
        tmp_path / "node",
        proxy,
        idle_guard=guard,
        idle_watchdog_timeout_s=3720,
        supports_self_release=True,
        on_terminal=release,
    )
    try:
        body = replace(
            req.body,
            policy=replace(req.body.policy, allow_warm_reuse=True, idle_ttl_s=0),
        )
        service.start_job(replace(req, body=body))
        wait(lambda: release.called)
        assert service.state.value == "SUCCEEDED" and not guard.status()[0]
    finally:
        service.close()
