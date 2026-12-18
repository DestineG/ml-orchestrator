# Monitoring and recovery

Use `-c targets.json` to select a project. JSON mode returns one cli.v1 object containing ok, command, data, error, warnings and next_actions. Read both the exit code and the reported attempt or workflow state.

```sh
ml-orch status --json
ml-orch status --state-dir .ml-orch --json
ml-orch logs TRACK --tail-lines 80 --max-bytes 8192 --json
ml-orch logs TRACK --offset 0 --max-bytes 4096 --json
ml-orch advise TRACK
ml-orch workflow status WORKFLOW
```

Default status reads journal images, recent redacted events and live_snapshot.json without locks or network access. Snapshot age matters. Use status --live to poll and reconcile. Logs read the latest attempt's redacted 1 MiB cache. Use --live to request fresh logs. Pages are limited to 65536 bytes. Use next_offset to page forward from offset zero until truncated is false. Cache offsets can reset on stream rotation or eviction.

## Interruption and recovery

Ctrl+C ends the watcher. Remote attempts may continue. Check status, then use `ml-orch workflow tick WORKFLOW --watch --interval-s 5` to continue driving a job or DAG. Keep the original files available for pending nodes. To cancel use `ml-orch stop TRACK` or `ml-orch workflow stop WORKFLOW`.

- To adjust a running attempt, use `ml-orch policy TRACK --authorized-duration-s 600 --hard-deadline-s 720 --max-cu 2` after checking remaining authorization.
- For ambiguous allocations run `ml-orch reconcile --track TRACK` or reconcile all tracks by omitting --track. Inspect provider inventory and billing independently. Only after confirming absence use `--abandon-unknown TRACK` to give up tracking an unresolved allocation.
- For a released terminal attempt use `ml-orch resume TRACK --target TARGET --grant ID --watch`. The controller checks the anchor and storage namespace. Use --allow-restart-from-scratch only when an entirely new attempt is intended.

## Cleanup

Run `ml-orch cleanup --json`. Use a human terminal without --json or --agent-mode to confirm --stop-running, --purge-cache, --abandon-unknown or grant revoke --stop-active. Committed artifacts, checkpoints and journals are preserved. Review still_running_tracks and unattributed_remote_leases before leaving the project.

| Status | Exit | Response |
| --- | --- | --- |
| CLEAN | 0 | No active tracks, residual leases or tunnels remain and paid billing was verified. |
| ACTIVE_WORK_REMAINING | 2 | Wait for running tracks or stop them in a human terminal. |
| UNKNOWN_NEEDS_CHECK | 2 | Absence could not be confirmed or paid billing was skipped or unverified. Verify provider inventory, billing and connectivity before retrying. |
| FAILED | 1 | Inspect failed_items, reconcile and retry cleanup. |

Other commands use 3 for grant or budget refusal, 4 for bad input and 5 for retryable errors. Back off before retrying and retain your request key.
