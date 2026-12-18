# Configuration

Use UTF-8 JSON objects with `"schema_version": 1` at the top of each file. Unknown fields, duplicate keys, nonfinite numbers, comments and trailing commas fail validation. Run from the project directory. Job file references in a workflow resolve relative to the workflow file. Other local paths resolve against the working directory.

## targets.json

This example uses one 545 SSH host and one Colab target. Replace every site-specific value. The LAN endpoint must be accessible to the controller and the lab node.

```json
{
  "schema_version": 1,
  "state_dir": ".ml-orch",
  "storages": {
    "lan": {"type":"lan_http","base_url":"https://storage.example.org","credential_ref":"env:LAB_STORAGE_TOKEN"},
    "drive": {"type":"gdrive","root_folder_id":"REPLACE_FOLDER_ID","credential_ref":"env:ML_ORCH_DRIVE_JSON"}
  },
  "targets": {
    "545": {"compute_type":"lab_ssh","storage":"lan","host":"lab545.example.org","user":"researcher","identity_file":"/home/researcher/.ssh/id_ed25519"},
    "colab": {"compute_type":"colab","storage":"drive","account_id":"research","key_path":"/home/researcher/.ssh/id_ed25519"}
  }
}
```

- Each target references a named storage. The optional `max_active_leases` is a positive user override. Its default is `None` (unset). One Colab target can serve CPU and GPU jobs. Use hardware requests to choose between them.
- Optional target settings include port, slot_dir, allowed_gpu_ids, remote_port, idle_ttl_s, drain_timeout_s, safety_buffer, startup_margin_s, rates, timeout_s, colab_bin, profile and bootstrap_mode (`auto`, `always`, `system_only`). Rates are hourly estimates. Keep them current. Colab requires a matching public key.
- For offline simulation use compute_type `mock` with storage `{"type":"local_dir","root":".ml-orch-store"}`. The CLI mock accepts one rates entry such as `{"NONE":0}`, `{"CU":1}` or `{"USD":2}`. Without rates it uses the mock provider's CU simulation.
- LAN uses a bearer credential. Drive accepts a JSON credential object with client_id, client_secret and refresh_token, or a private rclone configuration. Supply references only, using `env:NAME`, `file:/absolute/path` (regular file, mode 0600 on POSIX), or `rclone:/path/rclone.conf:section` for Drive. Keep credentials outside code, datasets and journals. Local storage takes no credential. Never put secrets in hyperparameters, URLs or entrypoint arguments.

## job.json

```json
{
  "schema_version": 1,
  "target_id": "545",
  "code_file": "train.py",
  "entrypoint": ["python3", "train.py"],
  "hardware": {"gpu_count": 1},
  "datasets": [],
  "hyperparameters": {"batch": 16},
  "policy": {"heartbeat_timeout_s": 30, "authorized_duration_s": 600, "hard_deadline_s": 720}
}
```

Provide exactly one of code_file and code_dir. Set ignore_file for extra exclusion patterns. Use an argv array. Choose target_id or candidate_targets. Hardware can specify gpu_model, minimum GPU memory, RAM, disk and shared memory in bytes and requires_cgroup_v2_isolation. Dataset and initial_weights inputs accept paths or ObjectRef objects with backend, object_id, uri, version, size, sha256 and optional packaging. Update dataset_version and split_version when inputs change. Precision and seed are part of the experiment identity.

Durations are positive integer seconds with heartbeat_timeout_s < authorized_duration_s < hard_deadline_s. For paid jobs supply max_cu or max_usd sufficient for the deadline and startup margin, or a grant with enough remaining capacity. Policy also accepts max_upload_gb, latest, keep_best, policy_rev, idle_ttl_s and allow_warm_reuse. The CLI manages warm reuse for relay chains.

## workflow.json

```json
{
  "schema_version": 1,
  "name": "overnight",
  "nodes": [
    {"node_id":"train","job":"job.json"},
    {"node_id":"evaluate","job":"evaluate.json","depends_on":["train"],"relay_after":"train",
     "bindings":[{"from_node":"train","artifact_name":"model.bin","as_input":"dataset"}]}
  ]
}
```

Use unique node IDs and an acyclic dependency graph. Each job can be an inline object or a file path. Create evaluate.json and publish model.bin before using the binding. A binding can select artifact_index instead of artifact_name, or source_kind `resume_anchor`. For initial_weights with no predefined digest use dynamic_weights. Nodes can override candidate_targets or permit allow_cold_fallback. For the full field schemas inspect `TargetsConfig.schema()`, `JobConfig.schema()` and `WorkflowConfig.schema()` in ml_orch.config.schema.
