import json
import os

import pytest

from ml_orch.config.loader import (
    build_execution_targets,
    load_job_config,
    load_targets_config,
    load_workflow_config,
    loads_strict_json,
    resolve_secret_ref,
)


@pytest.mark.parametrize(
    "raw",
    [
        "[]",
        '{"a":1,"a":2}',
        '{"obj":{"a":1,"a":2}}',
        '{"a":NaN}',
        '{"x":-Infinity}',
        '{"x":Infinity}',
        '{"x":1e999}',
    ],
)
def test_json(raw):
    with pytest.raises(ValueError):
        loads_strict_json(raw)


def test_secret_refs(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_SECRET", "sensitive")
    assert resolve_secret_ref("env:TEST_SECRET") == "sensitive"
    path = tmp_path / "secret"
    path.write_text("local\n")
    if os.name == "posix":
        path.chmod(0o644)
        with pytest.raises(ValueError):
            resolve_secret_ref(f"file:{path}")
        path.chmod(0o600)
    assert resolve_secret_ref(f"file:{path}") == "local"
    for value in ["sensitive", "env:INVALID NAME", f"file:{tmp_path}"]:
        with pytest.raises(ValueError) as exc:
            resolve_secret_ref(value)
        assert "sensitive" not in str(exc.value)


def test_targets(tmp_path, monkeypatch):
    path = tmp_path / "targets.json"
    data = {
        "schema_version": 1,
        "state_dir": str(tmp_path),
        "storages": {"s": {"type": "local_dir", "folder": str(tmp_path / "s")}},
        "targets": {
            "m": {"compute_type": "mock", "storage": "s", "profile": {"gpu_count": 1}},
            "c": {"compute_type": "colab", "storage": "s"},
        },
    }
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="local_dir"):
        load_targets_config(path)
    monkeypatch.setenv("STORAGE_KEY", "private-value")
    data["storages"]["remote"] = {
        "type": "lan_http",
        "base_url": "http://localhost:8000",
        "credential_ref": "env:STORAGE_KEY",
    }
    data["targets"]["c"]["storage"] = "remote"
    path.write_text(json.dumps(data))
    targets, profiles, secrets = build_execution_targets(load_targets_config(path))
    assert secrets and profiles["m"].gpu_count == 1
    assert targets[1].max_active_leases is None and targets[1].remote_port == 18080
    data["targets"]["c"]["rates"] = {"T4": 0}
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="positive"):
        load_targets_config(path)
    del data["targets"]["c"]["rates"]
    for key in (
        "refresh_token",
        "client_secret",
        "access_token",
        "token",
        "password",
        "api_key",
        "unrecognized",
    ):
        path.write_text(json.dumps({**data, key: "sensitive"}))
        with pytest.raises(ValueError) as exc:
            load_targets_config(path)
        assert "sensitive" not in str(exc.value)


def test_rclone(tmp_path):
    path = tmp_path / "rclone.conf"
    path.write_text(
        '[drive]\nclient_id = app\nclient_secret = hidden\ntoken = {"refresh_token":"renew"}\n'
    )
    credentials = resolve_secret_ref(f"rclone:{path}:drive")
    assert (
        credentials.client_secret == "hidden" and credentials.refresh_token == "renew"
    )


def test_live_credentials(tmp_path, monkeypatch):
    monkeypatch.setenv("STORAGE_KEY", "runtime-sensitive-value")
    path = tmp_path / "targets.json"
    data = {
        "schema_version": 1,
        "state_dir": str(tmp_path),
        "storages": {
            "s": {
                "type": "lan_http",
                "base_url": "http://localhost:8000",
                "credential_ref": "env:STORAGE_KEY",
            }
        },
        "targets": {"m": {"compute_type": "mock", "storage": "s"}},
    }
    path.write_text(json.dumps(data))
    targets, _, secrets = build_execution_targets(load_targets_config(path))
    token = secrets[0]
    assert token == "runtime-sensitive-value"
    assert token not in repr(targets)
    assert token.encode() not in targets[0].record().to_json()
    assert token.encode() not in targets[0].bootstrap_config.to_json()
    assert targets[0].bootstrap_config.env["ML_ORCH_STORAGE_TOKEN"] == token


def test_job_workflow(tmp_path):
    job = {
        "schema_version": 1,
        "entrypoint": ["python", "train.py"],
        "code_dir": ".",
        "policy": {
            "heartbeat_timeout_s": 5,
            "authorized_duration_s": 30,
            "hard_deadline_s": 60,
        },
    }
    path = tmp_path / "job.json"
    path.write_text(json.dumps(job))
    assert not load_job_config(path).policy.allow_warm_reuse
    workflow = tmp_path / "workflow.json"
    workflow.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "flow",
                "nodes": [{"node_id": "train", "job": job}],
            }
        )
    )
    assert load_workflow_config(workflow).nodes[0].job == load_job_config(path)
    for extra in (
        {"hyperparameters": {"password": "abc"}},
        {"entrypoint": ["run", "--token", "x"]},
        {"hardware": {"unknown": 1}},
        {"schema_version": True},
    ):
        path.write_text(json.dumps({**job, **extra}))
        with pytest.raises(ValueError):
            load_job_config(path)
