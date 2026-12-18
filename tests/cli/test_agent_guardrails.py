import json
import time
from dataclasses import replace
from pathlib import Path

import pytest

from ml_orch.cli.main import main
from ml_orch.ops.runner import OrchestratorApp

from .test_cli import call, human, sample


@pytest.mark.parametrize("mode", ["pipe", "flag", "env"])
def test_no_self_approval(tmp_path, monkeypatch, capsys, mode):
    sample(tmp_path, monkeypatch, capsys, True)
    if mode != "pipe":
        human(monkeypatch)
    if mode == "env":
        monkeypatch.setenv("ML_ORCH_AGENT_MODE", "1")
    flags = ["--agent-mode"] if mode == "flag" else []
    assert main([*flags, "grant", "create", "job.json"]) == 3
    assert "[y/N]" not in capsys.readouterr().err
    call(capsys, *flags, "grant", "create", "job.json", code=3)
    call(capsys, "grant", "create", "job.json", "--yes", code=4)
    for parts in (["run", "job.json"], ["workflow", "run", "workflow.json"]):
        data = call(capsys, *parts, *flags, code=3)
        assert data["data"]["plan"] == call(capsys, "plan", parts[-1])["data"]
        assert "grant create" in data["next_actions"][0]
    assert not Path(".ml-orch").exists()


@pytest.mark.parametrize(
    "bad", ["expired", "wrong_target", "exhausted", "revoked", "scope"]
)
def test_invalid_grant(tmp_path, monkeypatch, capsys, bad):
    sample(tmp_path, monkeypatch, capsys, True)
    svc = OrchestratorApp().service
    grant = svc.create_grant(
        billing_scope="other" if bad == "scope" else "mock:CU",
        allowed_targets=("other",) if bad == "wrong_target" else ("offline",),
        max_spend=0.01 if bad == "exhausted" else 10,
        expires_at_s=time.time() + (-1 if bad == "expired" else 1000),
        acknowledged_best_effort_stop=True,
    )
    if bad == "revoked":
        svc.revoke_grant(grant.grant_id)
    call(capsys, "run", "job.json", "--grant", grant.grant_id, "--agent-mode", code=3)
    assert not svc.list_tracks()


def test_redaction(tmp_path, monkeypatch, capsys):
    sample(tmp_path, monkeypatch, capsys)
    secret = "UNIQUE_SENTINEL_83624"
    monkeypatch.setenv("ML_ORCH_STORAGE_TOKEN", secret)

    def fail(*args):
        print(secret)
        raise RuntimeError(secret)

    with monkeypatch.context() as patch:
        patch.setattr(OrchestratorApp, "doctor", fail)
        assert secret not in json.dumps(call(capsys, "doctor", code=1))
        assert main(["doctor"]) == 1
        assert secret not in str(capsys.readouterr())
    key = call(capsys, "run", "job.json")["data"]["track_id"]
    app = OrchestratorApp()
    state = app.service.get_experiment_state(key)
    from ml_orch.contracts.enums import EventKind

    app.service.broker.emit(key, EventKind.STORAGE_WARNING, secret)
    app.publish(replace(state, target_id=secret))
    for file in ("events.jsonl", "live_snapshot.json"):
        assert secret not in Path(".ml-orch", file).read_text()


def test_bad_json(tmp_path, monkeypatch, capsys):
    sample(tmp_path, monkeypatch, capsys)
    for text in ('{"a":NaN}', '{"a":1,"a":2}'):
        Path("job.json").write_text(text)
        call(capsys, "plan", "job.json", code=4)


def test_paid_replay_with_all_funds_reserved(tmp_path, monkeypatch, capsys):
    sample(tmp_path, monkeypatch, capsys, True)
    human(monkeypatch)
    assert main(["grant", "create", "job.json"]) == 0
    grant = json.loads(capsys.readouterr().out)["grant_id"]
    args = [
        "run",
        "job.json",
        "--grant",
        grant,
        "--idempotency-key",
        "request-1",
        "--agent-mode",
    ]
    track = call(capsys, *args)["data"]["track_id"]
    assert call(capsys, *args)["data"]["track_id"] == track
    assert len(call(capsys, "status")["data"]["leases"]) == 1
    call(capsys, "run", "job.json", "--grant", grant, code=3)


def test_human_single_prompt_and_plan_binding(tmp_path, monkeypatch, capsys):
    sample(tmp_path, monkeypatch, capsys, True)
    human(monkeypatch)
    assert main(["run", "job.json"]) == 3
    capsys.readouterr()
    path = Path("job.json")
    job = json.loads(path.read_bytes())
    job["policy"]["max_cu"] = 1
    path.write_text(json.dumps(job))
    assert main(["run", "job.json", "--watch", "--interval-s", "0"]) == 0
    result = capsys.readouterr()
    assert result.err.count("[y/N]") == 1
    grant = call(capsys, "grant", "list")["data"][0]
    assert not grant["allow_warm_reuse"]
    job["seed"] = 42
    path.write_text(json.dumps(job))
    call(capsys, "run", "job.json", "--grant", grant["grant_id"], code=3)


def test_interrupted_watch(tmp_path, monkeypatch, capsys):
    sample(tmp_path, monkeypatch, capsys)

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(OrchestratorApp, "watch_workflow", interrupt)
    result = call(capsys, "run", "job.json", "--watch", code=1)
    assert result["data"]["tracks"]
    assert "workflow tick" in result["next_actions"][0]
    assert "workflow stop" in result["next_actions"][1]


def test_auto_resume_uses_existing_grant(tmp_path, monkeypatch, capsys):
    from unittest.mock import Mock

    from ml_orch.contracts.enums import AttemptState

    sample(tmp_path, monkeypatch, capsys, True)
    human(monkeypatch)
    assert (
        main(["grant", "create", "job.json", "--allow-resume", "--max-spend", "2"]) == 0
    )
    grant = json.loads(capsys.readouterr().out)["grant_id"]
    track = call(capsys, "run", "job.json", "--grant", grant)["data"]["track_id"]
    app = OrchestratorApp()
    svc = app.service
    lost = replace(svc.get_experiment_state(track), attempt_state=AttemptState.LOST)
    resume = Mock()
    monkeypatch.setattr(svc, "resume_experiment", resume)
    app.try_resume(lost)
    resume.assert_not_called()
    anchored = replace(lost, resume_anchor=svc.store.snapshot(track)[0].code_ref)
    app.try_resume(anchored)
    resume.assert_called_once_with(track, grant_id=grant)
    svc.revoke_grant(grant)
    app.try_resume(anchored)
    assert resume.call_count == 1


def test_transient_error(tmp_path, monkeypatch, capsys):
    sample(tmp_path, monkeypatch, capsys)

    def refuse(*args):
        raise RuntimeError("429 busy")

    monkeypatch.setattr(OrchestratorApp, "doctor", refuse)
    call(capsys, "doctor", code=5)


@pytest.mark.parametrize(
    "args",
    [
        ("cleanup", "--stop-running"),
        ("cleanup", "--purge-cache"),
        ("cleanup", "--abandon-unknown", "track"),
        ("reconcile", "--abandon-unknown", "track"),
        ("grant", "revoke", "g", "--stop-active"),
    ],
)
def test_destructive_requires_human(args, tmp_path, monkeypatch, capsys):
    sample(tmp_path, monkeypatch, capsys)
    human(monkeypatch)
    for extra in ([], ["--agent-mode"]):
        assert (
            call(capsys, *args, *extra, code=3)["error"]["code"] == "APPROVAL_REQUIRED"
        )
    human(monkeypatch, "n")
    assert main(list(args)) == 3
    assert not Path(".ml-orch/control.wal").exists()


@pytest.mark.parametrize("changed", ["train.py", "data", "lock", "weights"])
def test_approved_bytes(changed, tmp_path, monkeypatch, capsys):
    sample(tmp_path, monkeypatch, capsys, True)
    monkeypatch.setenv("USE_TOKEN", "1")
    job = json.loads(Path("job.json").read_bytes())
    for f in ("data", "lock", "weights"):
        Path(f).write_text(f)
    job.update(datasets=["data"], lock_file="lock", initial_weights="weights")
    Path("job.json").write_text(json.dumps(job))
    plan = call(capsys, "plan", "job.json")["data"]
    assert not Path(".ml-orch").exists()
    human(monkeypatch)
    assert main(["grant", "create", "job.json", "--max-spend", "2"]) == 0
    grant = json.loads(capsys.readouterr().out)["grant_id"]
    Path(changed).write_text("modified")
    assert (
        call(capsys, "plan", "job.json")["data"]["plan_digest"] != plan["plan_digest"]
    )
    assert (
        call(capsys, "run", "job.json", "--grant", grant, code=3)["error"]["code"]
        == "GRANT_REQUIRED"
    )


def test_policy_and_resume_guard(tmp_path, monkeypatch, capsys):
    sample(tmp_path, monkeypatch, capsys, True)
    human(monkeypatch)
    assert main(["grant", "create", "job.json", "--max-spend", "2"]) == 0
    grant = json.loads(capsys.readouterr().out)["grant_id"]
    track = call(capsys, "run", "job.json", "--grant", grant)["data"]["track_id"]
    args = [
        "policy",
        track,
        "--agent-mode",
        "--authorized-duration-s",
        "130",
        "--hard-deadline-s",
        "190",
    ]
    assert call(capsys, *args, code=3)["error"]["code"] == "APPROVAL_REQUIRED"
    call(capsys, "grant", "revoke", grant)
    assert call(capsys, *args, code=3)["error"]["code"] == "GRANT_REQUIRED"
    data = json.loads(Path("targets.json").read_bytes())
    data["targets"]["offline"]["rates"]["CU"] = 0.01
    Path("targets.json").write_text(json.dumps(data))
    assert (
        "configuration changed"
        in call(capsys, "resume", track, "--grant", grant, code=3)["error"]["message"]
    )


def test_recipe_before_receipt_and_revalidation(tmp_path, monkeypatch, capsys):
    from ml_orch.config.loader import load_workflow_config
    from ml_orch.core import GrantExceededError

    sample(tmp_path, monkeypatch, capsys)
    Path("data").write_text("original")
    job = json.loads(Path("job.json").read_bytes())
    job["datasets"] = ["data"]
    Path("job.json").write_text(json.dumps(job))
    app = OrchestratorApp()
    submit = app.engine.submit_workflow

    def check(spec, **kwargs):
        assert (app.root / "recipes" / (spec.recipe_digest + ".json")).exists()
        return submit(spec, **kwargs)

    monkeypatch.setattr(app.engine, "submit_workflow", check)
    state = app.submit(load_workflow_config("workflow.json"), None, "key")
    receipt = app.engine._journal.receipts["key"]
    assert (
        receipt.input_digests == state.spec.input_digests
        and receipt.input_digests["first"]
    )
    assert receipt.target_config_digest == state.spec.target_config_digest
    Path("data").write_text("mutated")
    with pytest.raises(GrantExceededError, match="inputs changed"):
        app.tick(state.workflow_id)
    (app.root / "recipes" / (state.spec.recipe_digest + ".json")).unlink()
    with pytest.raises(ValueError, match="recipe missing"):
        app.tick(state.workflow_id)
    cfg = json.loads(Path("targets.json").read_bytes())
    cfg["targets"]["offline"]["timeout_s"] = 42
    Path("targets.json").write_text(json.dumps(cfg))
    with pytest.raises(GrantExceededError, match="configuration changed"):
        OrchestratorApp().tick(state.workflow_id)


def test_free_auto_resume_and_plan_transfer(tmp_path, monkeypatch, capsys):
    from unittest.mock import Mock

    from ml_orch.contracts.enums import AttemptState

    sample(tmp_path, monkeypatch, capsys)
    key = call(capsys, "run", "job.json")["data"]["track_id"]
    app = OrchestratorApp()
    svc = app.service
    track = svc.store.snapshot(key)[0]
    state = replace(
        svc.get_experiment_state(key),
        attempt_state=AttemptState.LOST,
        resume_anchor=track.code_ref,
    )
    resume = Mock()
    monkeypatch.setattr(svc, "resume_experiment", resume)
    app.try_resume(state)
    resume.assert_called_once_with(key)
    svc.create_grant(
        billing_scope="paid",
        grant_id="plan",
        max_spend=1,
        expires_at_s=time.time() + 1000,
        note="plan:hash",
    )
    assert (
        "cannot be transferred"
        in call(capsys, "resume", key, "--grant", "plan", code=3)["error"]["message"]
    )


@pytest.mark.parametrize("prefix", ["Bearer ", "Basic ", "socks5h://me:"])
def test_split_log_secret(prefix, tmp_path, monkeypatch, capsys):
    from ml_orch.contracts.runtime_api import LogsResponse

    sample(tmp_path, monkeypatch, capsys)
    key = call(capsys, "run", "job.json")["data"]["track_id"]
    app = OrchestratorApp()
    state = app.service.get_experiment_state(key)
    chunks = iter([prefix + "abcd", "efgh@host\nsafe\n"])

    def fetch(*args, **kwargs):
        return LogsResponse("stream", 0, 100, False, next(chunks))

    monkeypatch.setattr(app.service.broker, "call", fetch)
    app.capture(state)
    app.capture(state)
    raw = (app.root / "logs" / (state.attempt_id + ".log")).read_text()
    assert "safe" in raw and "efgh" not in raw and "abcd" not in raw


def test_pem_log_across_restart(tmp_path, monkeypatch, capsys):
    from ml_orch.contracts.runtime_api import LogsResponse

    sample(tmp_path, monkeypatch, capsys)
    key = call(capsys, "run", "job.json")["data"]["track_id"]
    app = OrchestratorApp()
    state = app.service.get_experiment_state(key)
    path = app.root / "logs" / (state.attempt_id + ".log")
    begin = "safe\n-----begin RSA PRIVATE KEY-----\n"
    body = "MIIEabcdef\n123456789==\n"
    raw = begin + body + "-----END RSA PRIVATE KEY-----\nafter\n"
    cuts = iter([len(begin) + 4, len(begin + body), len(raw)])

    def fetch(lease, operation, **kwargs):
        class Client:
            def get_logs(self, query):
                end = next(cuts)
                return LogsResponse("pem", 0, end, False, raw[query.offset : end])

        return operation(Client())

    for _ in range(3):
        app = OrchestratorApp()
        monkeypatch.setattr(app.service.broker, "call", fetch)
        app.capture(state)
        assert "MIIE" not in path.read_text() and "123456" not in path.read_text()
    assert path.read_text() == "safe\n" + "[REDACTED]\n" * 4 + "after\n"


def test_restart_submitting_failover(tmp_path, monkeypatch, capsys):
    from unittest.mock import patch

    from ml_orch.config.loader import load_job_config
    from ml_orch.contracts.errors import TargetUnavailableError

    sample(tmp_path, monkeypatch, capsys)
    cfg = json.loads(Path("targets.json").read_bytes())
    cfg["targets"]["second"] = cfg["targets"]["offline"]
    Path("targets.json").write_text(json.dumps(cfg))
    job = replace(
        load_job_config("job.json"),
        target_id=None,
        candidate_targets=("offline", "second"),
    )
    app = OrchestratorApp()
    with (
        patch.object(
            app.service, "_submit_workflow_track", side_effect=RuntimeError("crash")
        ),
        pytest.raises(RuntimeError, match="crash"),
    ):
        app.submit(job, None, "restart")
    key = app.engine._journal.receipts["restart"].workflow_id
    app = OrchestratorApp()
    intent = app.engine.get_workflow_state(key).nodes["job"].submitting
    assert intent and intent.target_id == "offline"
    with patch.object(
        app.service.resolve("offline").provider,
        "acquire",
        side_effect=TargetUnavailableError(),
    ):
        state = app.tick(key)
    assert state.nodes["job"].target_id == "second"
    for _ in range(5):
        if state.status.value == "SUCCEEDED":
            break
        state = app.tick(key)
    assert state.status.value == "SUCCEEDED"


def test_legacy_paid_tick_requires_grant(tmp_path, monkeypatch, capsys):
    from ml_orch.config.loader import load_job_config
    from ml_orch.core import WorkflowNode, WorkflowSpec

    sample(tmp_path, monkeypatch, capsys, True)
    app = OrchestratorApp()
    job = load_job_config("job.json")
    spec, _ = app.packager.prepare_spec_and_inputs(job, app.targets)
    state = app.engine.submit_workflow(
        WorkflowSpec((WorkflowNode("job", spec, job.policy, target_id="offline"),))
    )
    refused = call(capsys, "workflow", "tick", state.workflow_id, code=3)
    assert (
        refused["error"]["code"] == "GRANT_REQUIRED" and not app.service.list_leases()
    )


def test_cleanup_active_exit(tmp_path, monkeypatch, capsys):
    sample(tmp_path, monkeypatch, capsys)
    key = call(capsys, "run", "job.json")["data"]["track_id"]
    report = call(capsys, "cleanup", code=2)["data"]
    assert report["status"] == "ACTIVE_WORK_REMAINING" and report[
        "still_running_tracks"
    ] == [key]


def test_atomic_sync_failure_preserves_receipt(tmp_path, monkeypatch):
    from ml_orch.ops.runner import atomic

    dest = tmp_path / "recipe"
    dest.write_bytes(b"old")

    def fail(fd):
        raise OSError("sync failed")

    monkeypatch.setattr("os.fsync", fail)
    with pytest.raises(OSError, match="sync failed"):
        atomic(dest, b"new")
    assert dest.read_bytes() == b"old" and list(tmp_path.iterdir()) == [dest]
