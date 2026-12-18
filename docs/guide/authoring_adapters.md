# Authoring adapters

Implement the protocols in ml_orch.contracts.compute and ml_orch.contracts.storage. Report only capabilities the implementation enforces. A compute factory returns a ComputeProvider. Preserve allocation request IDs across retries, distinguish an ambiguous response from authoritative absence, and make release idempotent. Scope billing by account and unit. Declare deadline support accurately.

A storage factory returns a StorageBackend. Verify SHA-256, preserve object identity and versions, report incomplete listings and commit immutable manifests. Never include credentials in object references, exceptions or logs. Node-side storage must use only the Python standard library and ship in the runtime bundle. Keep controller-only dependencies in your plugin distribution.

Register callable factories in your own pyproject.toml.

```toml
[project.entry-points."ml_orch.compute_providers"]
cluster = "example.compute:make_provider"

[project.entry-points."ml_orch.storage_backends"]
objects = "example.storage:make_backend"
```

Install the trusted plugin in the controller environment. Call `compute_providers()` or `storage_backends()` from ml_orch.providers.registry to discover factories. Duplicate names are rejected. The version 1 JSON loader accepts built-ins only. Use discovered factories with ExecutionTarget in Python until the schema and loader include the adapter.

Run `ml-orch conformance --builtin-mock --json` as an offline baseline. Use run_compute_conformance and run_storage_conformance from ml_orch.conformance.runner with your configured zero-argument factories. For a supported configured target run `ml-orch conformance --target ID`. Live probes allocate and release compute, write test objects and can incur charges. Use an isolated test account and verify cleanup.
