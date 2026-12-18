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
