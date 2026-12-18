import tarfile
from unittest.mock import patch

import pytest

from ml_orch.config.schema import JobConfig
from ml_orch.contracts.enums import ObjectPackaging
from ml_orch.contracts.spec_policy import ExperimentPolicy
from ml_orch.core.targets import ExecutionTarget
from ml_orch.packaging.inputs import InputPackager, pack_code_tar
from ml_orch.providers.compute.mock import MockComputeProvider
from ml_orch.providers.storage.local_dir import LocalDirBackend


def test_tar(tmp_path):
    root = tmp_path / "code"
    root.mkdir()
    (root / ".git").mkdir()
    for name in [
        "train.py",
        "a.py",
        ".git/config",
        ".env",
        ".env.local",
        "credentials.json",
        "rclone.conf",
        "drop.txt",
        "x.pyc",
    ]:
        (root / name).write_text(name)
    (root / ".mlorchignore").write_text("*.txt\n")
    a, digest, size = pack_code_tar(root, tmp_path / "first.tar")
    (root / "a.py").touch()
    b, other, _ = pack_code_tar(root, tmp_path / "second.tar")
    assert (
        digest == other
        and a.read_bytes() == b.read_bytes()
        and size == a.stat().st_size
    )
    with tarfile.open(a) as archive:
        assert archive.getnames() == ["a.py", "train.py"]
        assert all(
            m.uid == m.gid == m.mtime == 0 and not m.uname and not m.gname
            for m in archive
        )
    with pytest.raises(ValueError):
        pack_code_tar(root / ".." / "code", b)
    try:
        (root / "link").symlink_to(root / "a.py")
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(ValueError):
        pack_code_tar(root, b)


def test_dedup(tmp_path):
    storage = LocalDirBackend(tmp_path / "storage")
    target = ExecutionTarget("m", MockComputeProvider(), storage)
    path = tmp_path / "data"
    path.write_bytes(b"abc")

    def upload():
        return InputPackager(tmp_path).ensure_uploaded(
            target, path, "inputs", packaging=ObjectPackaging.FILE
        )

    with patch.object(storage, "put_file", wraps=storage.put_file) as put:
        ref, hit = upload()
        assert not hit and put.call_count == 1
        assert upload() == (ref, True) and put.call_count == 1
        storage.delete(ref)
        assert upload() == (ref, False) and put.call_count == 2


def test_namespace_isolation(tmp_path):
    pack = InputPackager(tmp_path)
    path = tmp_path / "data"
    path.write_bytes(b"example")
    for name in ("one", "two"):
        target = ExecutionTarget(
            name, MockComputeProvider(), LocalDirBackend(tmp_path / name)
        )
        ref, hit = pack.ensure_uploaded(
            target, path, "inputs", packaging=ObjectPackaging.FILE
        )
        assert not hit and target.storage.head(ref.object_id) == ref


def test_lazy(tmp_path):
    storage = LocalDirBackend(tmp_path / "s")
    target = ExecutionTarget("m", MockComputeProvider(), storage)
    path = tmp_path / "train.py"
    path.write_text("print(1)")
    pack = InputPackager(tmp_path / "state")
    job = JobConfig(
        ("python", "train.py"),
        ExperimentPolicy(1, 2, 3),
        code_file=str(path),
        datasets=(str(path),),
    )
    spec, inputs = pack.prepare_spec_and_inputs(job, [target])
    assert len(inputs) == 1 and set(inputs) == {"m"} and "m" in inputs
    assert not storage.list("inputs").items
    assert inputs["m"][0].sha256 == spec.code_sha256
    assert pack.target_input_resolver(spec, target) == inputs["m"]


def test_private_keys_and_hardlink(tmp_path):
    root = tmp_path / "src"
    root.mkdir()
    for name in ("id_ecdsa", "x.key", "x.p12", "x.pfx", "train.py"):
        (root / name).write_text("x")
    path = tmp_path / "archive.tar"
    pack_code_tar(root, path)
    with tarfile.open(path) as archive:
        assert archive.getnames() == ["train.py"]
    (root / "alias").hardlink_to(root / "x.key")
    with pytest.raises(ValueError, match="unsafe"):
        pack_code_tar(root, path)


def test_member_swap_and_reparse(tmp_path, monkeypatch):
    import os
    import stat
    from types import SimpleNamespace

    from ml_orch.packaging.inputs import _unsafe

    fake = SimpleNamespace(
        lstat=lambda: SimpleNamespace(
            st_mode=stat.S_IFDIR, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT
        )
    )
    assert _unsafe(fake)
    source = tmp_path / "train.py"
    source.write_text("good")
    other = tmp_path / "bad"
    other.write_text("evil")
    original = os.open

    def swap(path, *args, **kwargs):
        return original(other if path == source else path, *args, **kwargs)

    monkeypatch.setattr(os, "open", swap)
    with pytest.raises(ValueError, match="changed"):
        pack_code_tar(source, tmp_path / "archive.tar")


def test_parallel_stage(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    path = tmp_path / "train.py"
    path.write_text("good")
    job = JobConfig(("train.py",), ExperimentPolicy(1, 2, 3), code_file=str(path))

    def stage(_):
        return InputPackager(tmp_path).prepare_spec_and_inputs(job, [])[0]

    with ThreadPoolExecutor(4) as pool:
        assert len({s.code_sha256 for s in pool.map(stage, range(8))}) == 1
    assert len(list((tmp_path / "input_staging").glob("*.tar"))) == 1
