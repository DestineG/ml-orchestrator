# Workflows and spending approval

A BudgetGrant authorizes prepaid spend in a single billing scope. The controller subtracts settled spend and outstanding reservations. Account balance is checked separately. A job reserves at least the estimated rate times its deadline plus startup margin in hours. A larger explicit job cap increases the reservation. The plan adds conservative idle and recycle allowances for relay parents.

## Approve an overnight sweep

```sh
ml-orch doctor
ml-orch plan workflow.json --json
ml-orch grant create workflow.json --max-spend 12 --ttl-s 43200 --allow-warm-reuse --allow-resume
ml-orch grant list
ml-orch grant show GRANT_ID
ml-orch workflow run workflow.json --grant GRANT_ID --idempotency-key sweep-42 --auto-resume --watch --agent-mode --json
```

Replace the example amount, time and ID after reviewing the plan. Only a human at an interactive terminal can create a grant. Use text mode for approval. A single interactive run can approve the entire plan in one prompt. For free targets no grant is needed. Noninteractive and agent runs require an explicit --grant for paid targets. CLI grants record the plan digest. A configuration change requires a new plan and approval. Keep the workspace and controller state trusted.

**Colab offers best-effort stop.** Network failure, loss of the controller or provider delays can leave an assignment running and billing past a requested deadline. A grant limits controller reservations and cannot enforce an external billing cutoff. Review the warning and verify provider inventory after a failure.

Use depends_on for ordering and bindings for data flow. Independent nodes can run concurrently. A relay_after node depends on its predecessor and asks for the same compatible lease. Grant warm reuse for that chain. Use allow_cold_fallback only when a replacement allocation is acceptable. The foreground runner releases completed chains and the ledger refuses idle holds beyond the grant. Single jobs disable warm reuse.

Keep the watcher alive. A LOST attempt can resume automatically from a verified anchor only with resume permission, time and budget remaining. Allow extra headroom for retries. Use the same idempotency key after a lost submission reply. Never reuse a key for different inputs. Revoke with `ml-orch grant revoke GRANT_ID`. Add `--stop-active` to request cancellation of existing work.
