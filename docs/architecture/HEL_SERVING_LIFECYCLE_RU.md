# HEL Serving generations: pinning, rollout, drain and rollback

## 1. Generation manifest

A serving generation pins one immutable runtime composition:

- Family Graph family ID, revision, URI and SHA-256;
- model ID, model version and ModelContract SHA-256;
- exact active agent version map (agent_id → version);
- route policy ID and exact router/config/score-weight SHA-256;
- accepted input and output modalities;
- provenance and entrypoint IDs (reasoning and optional critic).

The generation is a deployable snapshot, not a mutable pointer to "latest model" or "latest agent".

## 2. Validation and activation
A serving generation pins `route_policy_sha256`, derived from every router node using the selected policy (`top_k` and routing constraints) plus the normalized global MoE score weights. Reusing the same policy ID with changed settings is a different serving contract.


HELServingRegistry.register_candidate() creates an immutable candidate. record_validation() requires all gates:

- graph_schema;
- model_contract;
- agent_versions;
- held_out_quality;
- regression;
- safety;
- resource_budget.

Only a candidate whose complete gate set is true can be activated. The new generation becomes active atomically within the serving process. The previous active generation becomes draining.

## 3. Request pinning

HELService.handle() performs the following for each request:

1. Acquire a lease from the current active generation.
2. Resolve that exact lease again, so a concurrent generation switch cannot change the request's selected graph.
3. Check that the input/output modality is supported by the pinned model contract.
4. Verify all pinned agent versions are active or are retained, previously validated versions.
5. Resolve graph_uri under configured allowlisted graph roots.
6. Verify graph file SHA-256, load the Family Graph and check family_id/revision.
7. Verify the graph contains the exact model executor contract, including modality-adapter manifest, tokenizer ID/version plus exact artifact SHA/vocabulary size and KV-cache fingerprint, and a router matching the route policy.
8. Verify the reasoning entrypoint can reach that router through control dependencies.
9. Verify every pinned agent node has the expected catalog executor ID and artifact SHA-256 and is reachable from a router with the pinned route policy.
10. Execute HEL reasoning and critic entrypoints with the pinned agent_version_pins.
11. Release the serving lease in a finally block.

An already leased request may finish on the old generation while it is draining. New requests are routed only to the new active generation. The HELService renews the generation lease through runtime cancellation/checkpoint callbacks; long-running backend loops and native-kernel sequences must call `ExecutionContext.check_deadline()` periodically so the checkpoint can renew the lease and observe cancellation.

## 4. Retained agent versions

When a new version of an agent is published in AgentCatalog, the old one becomes deprecated. New unpinned routing selects only active published versions.

A request whose serving generation pins an older version may still execute that exact version if it is retained as deprecated and its original validation gates remain passing. The compute runtime checks the generation's explicit agent_version_pins before allowing that version. Candidate, rejected or never-validated versions remain non-runnable.

This avoids changing the meaning of an in-flight request because a new agent was published concurrently.

## 5. Drain and rollback

When a generation is superseded, it enters draining. After all request leases are released or expire, the registry can retire it. A previously validated draining/retired generation can be reactivated through rollback(). The generation's graph and model hashes are not rewritten during rollback.

## 6. Operational boundary

Serving generation metadata is committed through HELRuntime's atomic state checkpoint: generation records share one commit point with the FamilyGraph and Agent catalogs. On restore, manifest and per-file SHA-256 values are verified and the active generation is checked against its retained graph, route policy and pinned agents. Request leases remain process-local and are intentionally not restored after restart. Executor/provider/tokenizer/modality callbacks are Python application objects and are not serialized into the checkpoint; the deployment must re-register them after HELRuntime construction. `runtime_status()` exposes missing dependencies and `active_generation_dependencies.ready` for the active serving composition; the service rejects dispatch until the pinned graph's executors, providers/writers, tokenizer artifacts and modality adapters are available and match their immutable graph pins. The registry does not provide distributed CAS, fencing epochs, cross-process locks, crash recovery or multi-host lease renewal. Those require a deployment coordinator and persistent catalog backend. It is an in-process reference implementation of the generation lifecycle, not a claim that distributed serving is complete.

No tests were added or run during this implementation pass.
