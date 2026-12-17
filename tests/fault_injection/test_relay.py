"""P11-P15. Exercise controller WAL recovery against real loopback runtimes."""

from __future__ import annotations

import errno
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from ml_orch.contracts import RelayPlacement
from ml_orch.contracts.compute import NodeBootstrapConfig
from ml_orch.contracts.enums import AttemptState as A
from ml_orch.contracts.enums import LeaseState as L
from ml_orch.contracts.spec_policy import TrackState
from ml_orch.contracts.storage import StorageProxyPolicy
from ml_orch.node.idle_guard import IdleGuard
from ml_orch.node.input_cache import InputCache
from ml_orch.node.runtime_service import RuntimeService
from ml_orch.node.storage_proxy import StorageProxyCore

from .harness import Lab, wait


@pytest.fixture
def relay(tmp_path: Path) -> Iterator[Lab]:
    with ExitStack() as stack:
        lab = Lab(tmp_path, stack)
        lab.policy = replace(lab.policy, allow_warm_reuse=True)

        def recycle(lease: str, config: NodeBootstrapConfig) -> None:
            env = config.env
            assert "ML_ORCH_ATTEMPT_ID" not in env and "ML_ORCH_TRACK_ID" not in env
            assert (
                float(env["ML_ORCH_IDLE_WATCHDOG_TIMEOUT_S"])
                == float(env["ML_ORCH_IDLE_TTL_S"]) + 120
            )
            node = lab.nodes[lease]
            if node.service.handoff_token == env["ML_ORCH_HANDOFF_TOKEN"]:
                return
            node.detach()
            epoch = int(env["ML_ORCH_LEASE_EPOCH"])
            node.root = tmp_path / f"{lease}-{epoch}"
            policy = StorageProxyPolicy(
                "local_dir",
                "{attempt_id}",
                (str(node.root),),
                "tracks/{track_id}/attempts/{attempt_id}",
                ("inputs",),
            )
            node.service = RuntimeService(
                node.root,
                StorageProxyCore(
                    lab.store,
                    policy,
                    input_cache=InputCache(tmp_path / "cache", min_free_bytes=0),
                ),
                lease_id=lease,
                lease_epoch=epoch,
                handoff_token=env["ML_ORCH_HANDOFF_TOKEN"],
                gpu_probe=lambda: (),
            )
            node.server = node.service.http_server()
            node.url = f"http://127.0.0.1:{node.server.server_port}"
            node.thread = threading.Thread(
                target=node.server.serve_forever, args=(0.02,), daemon=True
            )
            node.thread.start()

        lab.provider.recycle_hook = recycle
        yield lab


def queue(lab: Lab, first: TrackState, fallback: bool = False) -> TrackState:
    assert first.attempt_id
    return lab.control.submit_experiment(
        lab.spec,
        lab.policy,
        relay=RelayPlacement(
            first.track_id, first.attempt_id, first.attempt_id, fallback
        ),
    )


def finish(lab: Lab, state: TrackState) -> None:
    assert state.lease_id
    node = lab.nodes[state.lease_id]
    node.signal("finish")
    wait(lambda: node.service.state is A.SUCCEEDED)
    lab.control.reconcile_track(state.track_id)


@pytest.mark.parametrize("after", [True, False])
def test_p11_handoff_restart(relay: Lab, after: bool) -> None:
    first = relay.submit()
    second = queue(relay, first)
    original = relay.provider.recycle_hook

    def crash(lease: str, config: NodeBootstrapConfig) -> None:
        if after and original:
            original(lease, config)
        raise SystemExit

    relay.provider.recycle_hook = crash
    with pytest.raises(SystemExit):
        finish(relay, first)
    lease = relay.control.list_leases()[0]
    assert lease.state is L.RECYCLING and lease.handoff
    relay.provider.recycle_hook = original
    relay.reload()
    relay.control.reconcile_all()
    bound = relay.control.get_experiment_state(second.track_id)
    assert bound.lease_id == first.lease_id and bound.lease_state is L.OCCUPIED
    assert len(relay.provider.acquire_calls) == 1
    finish(relay, bound)


@pytest.mark.parametrize("busy", [False, True])
def test_p12_silent_controller(tmp_path: Path, busy: bool) -> None:
    from ml_orch.contracts.runtime_api import GenerationFence

    now = 0
    guard = IdleGuard(tmp_path, "lease", clock=lambda: now)
    guard.arm(0, 60)
    guard.claim(0, GenerationFence("lease", "attempt", 1), 100)
    if not busy:
        guard.terminal(0, retain=True, idle_timeout_s=15)
        guard.begin_rotation(0, 1)
    now = 100 if busy else 15
    assert IdleGuard(tmp_path, "lease", clock=lambda: now).poll_once(
        (tmp_path / "fired").touch
    )
    assert (tmp_path / "fired").exists()


@pytest.mark.parametrize("mode", ["strict", "fallback", "drain", "guard"])
def test_p13_recycle_failure(relay: Lab, mode: str) -> None:
    first = relay.submit()
    queued = queue(relay, first, mode == "fallback")
    if mode == "drain":
        relay.control.drain_target("default")
    elif mode == "guard":
        relay.provider._caps = replace(
            relay.provider.capabilities(), supports_idle_watchdog=True
        )
    else:
        relay.provider.fail_next_recycle = True
    with patch.object(relay.provider, "release", return_value=False):
        finish(relay, first)
        assert relay.control.store.current(first.track_id)[2].state is L.RELEASE_PENDING
    state = relay.control.get_experiment_state(queued.track_id)
    if mode == "fallback":
        assert state.lease_id and state.lease_id != first.lease_id
        finish(relay, state)
    else:
        assert state.attempt_state is A.FAILED


def test_p14_lag_top_up_and_release(relay: Lab) -> None:
    current = relay.submit()
    for _ in range(2):
        successor = queue(relay, current)
        finish(relay, current)
        current = relay.control.get_experiment_state(successor.track_id)
        lease = relay.control.list_leases()[0]
        assert current.lease_id == lease.lease_id
        assert lease.realized_unsettled > 0 and lease.active_segment_cap == 5
    before = relay.control.ledger.available
    relay.provider.deduct_billing(lease.realized_unsettled)
    relay.control.ledger.update_account(relay.provider.get_billing())
    assert relay.control.ledger.available == pytest.approx(before)
    relay.provider.balance = 0
    finish(relay, current)
    assert relay.control.list_leases()[0].state is L.RELEASED


def test_p15_shared_inputs(relay: Lab) -> None:
    root = relay.root
    ref = relay.code

    def run(name: str) -> bytes:
        cache = InputCache(root / "shared", min_free_bytes=0)
        cache.materialize(ref, root / name, lambda p: relay.store.get_file(ref, str(p)))
        return (root / name).read_bytes()

    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(run, ("one", "two"))
    assert a == b and len(relay.store.downloads) == 1
    obj = root / "shared" / "objects" / ref.sha256[:2] / ref.sha256
    obj.chmod(0o600)
    obj.write_bytes(b"!" * ref.size)
    with patch.object(
        InputCache, "_install", side_effect=OSError(errno.ENOSPC, "full")
    ):
        assert run("three") == a
    assert len(relay.store.downloads) == 2
