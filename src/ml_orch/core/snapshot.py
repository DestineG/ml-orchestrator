"""Read each atomically published image without opening a writer or migrating it."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from .grants import BudgetGrant, grant_available
from .ledger import LeaseRecord


def _image(path: Path) -> tuple[dict[str, Any], float | None]:
    try:
        with path.open("rb") as handle:
            stamp = os.fstat(handle.fileno()).st_mtime
            raw = handle.read()
    except FileNotFoundError:
        return {}, None
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise TypeError(f"invalid image: {path.name}")
    return data, stamp


def _public(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _public(item)
            for key, item in value.items()
            if not any(
                word in key.lower()
                for word in (
                    "token",
                    "secret",
                    "password",
                    "credential",
                    "authorization",
                    "private_key",
                    "api_key",
                    "handoff",
                    "cookie",
                    "signed_url",
                )
            )
        }
    if isinstance(value, list):
        return [_public(item) for item in value]
    return value


def _tail(path: Path, count: int) -> list[Any]:
    if count <= 0:
        return []
    chunks = []
    try:
        with path.open("rb") as handle:
            end = handle.seek(0, os.SEEK_END)
            lines = 0
            while end and lines <= count:
                size = min(8192, end)
                end -= size
                handle.seek(end)
                chunk = handle.read(size)
                chunks.append(chunk)
                lines += chunk.count(b"\n")
    except FileNotFoundError:
        return []
    events = []
    for line in b"".join(reversed(chunks)).splitlines()[-count:]:
        try:
            events.append(_public(json.loads(line)))
        except (UnicodeDecodeError, json.JSONDecodeError):
            # An append may still be in progress.
            continue
    return events


def _select(row: dict[str, Any], fields: str) -> dict[str, Any]:
    return {key: row.get(key) for key in fields.split()}


def read_cluster_snapshot(
    state_dir: str | Path, *, recent_events: int = 20
) -> dict[str, Any]:
    """Return independent point-in-time reads of the control and workflow journals."""
    root = Path(state_dir)
    data, _ = _image(root / "control.wal")
    workflow, _ = _image(root / "workflow.wal")
    try:
        live, stamp = _image(root / "live_snapshot.json")
    except (OSError, ValueError, TypeError):
        live, stamp = {}, None
    leases = [LeaseRecord.from_dict(row) for row in data.get("leases", {}).values()]
    grants = [BudgetGrant.from_dict(row) for row in data.get("grants", {}).values()]
    scopes = data.get("billing_scopes", {})
    if not scopes and data.get("billing"):
        scopes = {"default": data}
    groups = {
        "targets": [
            _select(
                t,
                "target_id provider_name backend_name billing_scope billing_unit storage_namespace_id state",
            )
            for t in data.get("targets", {}).values()
        ],
        "billing_scopes": [
            {
                "billing_scope": key,
                "billing_unit": row.get("billing_unit")
                or (row.get("billing") or {}).get("billing_unit"),
                "account_balance": (row.get("billing") or {}).get("balance"),
                "safety_buffer": row.get("safety_buffer", 0),
                "reserved": sum(
                    l.reserved_remaining for l in leases if l.billing_scope == key
                ),
            }
            for key, row in scopes.items()
        ],
        "grants": [
            {**g.to_dict(), "available": grant_available(g, leases)} for g in grants
        ],
        "leases": [
            {
                "request_id": l.request_id,
                "lease_id": l.lease_id,
                "state": l.state.value,
                "target_id": l.target_id,
                "billing_scope": l.billing_scope,
                "grant_id": l.grant_id,
                "owner_track_id": l.owner_track_id,
                "owner_attempt_id": l.owner_attempt_id,
                "lease_epoch": l.lease_epoch,
                "idle_until_s": l.idle_until_s,
                "reserved_remaining": l.reserved_remaining,
            }
            for l in leases
        ],
        "tracks": [
            {
                **_select(
                    t,
                    "track_id target_id attempt_id grant_id workflow_id spent_cu spent_usd",
                ),
                "attempt_state": data.get("attempts", {})
                .get(t["attempt_id"], {})
                .get("state"),
            }
            for t in data.get("tracks", {}).values()
        ],
        "workflows": [
            {
                **_select(
                    w, "workflow_id status created_at_s updated_at_s stop_requested"
                ),
                **_select(w.get("spec", {}), "name grant_id"),
                "nodes": [
                    _select(n, "node_id status target_id track_id attempt_id")
                    for n in w.get("nodes", {}).values()
                ],
            }
            for w in workflow.get("workflows", {}).values()
        ],
    }
    return {
        "schema_version": "snapshot.v1",
        "summary": {name: len(rows) for name, rows in groups.items()},
        **groups,
        "live": _public(live) if stamp is not None else None,
        "live_snapshot_age_s": max(0.0, time.time() - stamp)
        if stamp is not None
        else None,
        "recent_events": _tail(root / "events.jsonl", recent_events),
    }
