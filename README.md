# ml-orchestrator

Run ML jobs and dependency graphs from one foreground Python controller. The controller packages inputs, journals attempts and reservations, and verifies published results. Providers manage compute leases and storage. Remote nodes can bootstrap from a standard-library zipapp. Python 3.10+ is required and the runtime has no third-party dependencies.

## Offline in 60 seconds

Install from the checkout in a virtual environment, then use a fresh directory.

```sh
python -m pip install .
ml-orch init --dir demo
cd demo
ml-orch doctor
ml-orch plan job.json
ml-orch run job.json --watch --interval-s 1
ml-orch workflow run workflow.json --watch --interval-s 1
ml-orch status --json
ml-orch cleanup --json
```

The sample mock simulates execution and writes real local manifests. It never runs train.py. Replace that sample with a workload that writes the JSON report specified by JOB_RESULT_FILE before switching to real compute.

## Lab 545 and Colab

Start with the [two-target example](docs/guide/configuration.md). Replace example host, user, key, storage URLs and Drive folder ID. Configure SSH access, the LAN storage service and private credential references. Authenticate the Colab CLI in the operator account. Keep the controller running for heartbeats.

```sh
ml-orch doctor
ml-orch plan job.json
ml-orch run job.json --watch
```

Select `545` in job.json for the lab. For Colab select `colab`, request the desired hardware, set a positive max_cu and replan. Review the cost and best-effort stop warning. For unattended runs, approve a grant in a human terminal before handing its ID to the runner. Check provider billing after interruptions.

- [Configuration and credentials](docs/guide/configuration.md)
- [Workflows, grants and retries](docs/guide/workflows_and_grants.md)
- [Monitoring, recovery and cleanup](docs/guide/operations_and_cleanup.md)
- [Adapter development](docs/guide/authoring_adapters.md)
- [Multi-agent team orchestration reference](docs/guide/team_orchestration.md)
- [Agent skill](docs/agent/SKILL.md), also available through `ml-orch agent-skill`
