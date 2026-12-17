"""Run independent, JSON-serializable evaluations in one attempt."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, TypeVar

from ml_orch.contracts.workload import (
    EXIT_GRACEFUL_STOP,
    ProgressReport,
    WorkloadResult,
)
from ml_orch.misc import atomic_output

_Item = TypeVar("_Item")


def _atomic(path: Path, data: bytes) -> None:
    with atomic_output(path) as stream:
        stream.write(data)


def run_batched_sweep(
    items: Iterable[_Item],
    worker_fn: Callable[[_Item], Any],
    *,
    checkpoint_interval: int = 1,
) -> dict[str, Any]:
    """Process items in input order, keyed by string/int ID or a mapping's id.

    Each callback receives the original item and returns a JSON value. Reuse the
    same IDs and inputs on resume. A cooperative stop raises SystemExit(75).
    """
    if checkpoint_interval < 1:
        raise ValueError("checkpoint_interval must be positive")
    env = os.environ
    ckpt = Path(env["JOB_CKPT"])
    progress = Path(env["JOB_PROGRESS_FILE"])
    stop = Path(env["JOB_STOP_FILE"])
    resume = env.get("JOB_RESUME_FROM")
    results: dict[str, Any] = json.loads(Path(resume).read_bytes()) if resume else {}
    if not isinstance(results, dict):
        raise TypeError("invalid sweep checkpoint")
    saved = len(results)

    def encoded() -> bytes:
        return json.dumps(results, allow_nan=False, sort_keys=True).encode()

    def checkpoint() -> None:
        nonlocal saved
        if saved != len(results):
            _atomic(ckpt / f"sweep_step_{len(results)}.json", encoded())
            saved = len(results)

    def check_stop() -> None:
        if stop.exists():
            checkpoint()
            raise SystemExit(EXIT_GRACEFUL_STOP)

    check_stop()
    for item in items:
        key = item.get("id", item.get("item_id")) if isinstance(item, Mapping) else item
        if not isinstance(key, (str, int)) or key == "":
            raise ValueError("expected a string or integer item ID")
        if str(key) in results:
            continue
        check_stop()
        results[str(key)] = worker_fn(item)
        step = len(results)
        _atomic(progress, ProgressReport(step, 0, {"completed": float(step)}).to_json())
        if step % checkpoint_interval == 0:
            checkpoint()
        check_stop()
    checkpoint()
    name = "sweep_results.json"
    _atomic(Path(env["JOB_OUT"]) / name, encoded())
    _atomic(
        Path(env["JOB_RESULT_FILE"]),
        WorkloadResult({"completed": float(len(results))}, (name,)).to_json(),
    )
    return results
