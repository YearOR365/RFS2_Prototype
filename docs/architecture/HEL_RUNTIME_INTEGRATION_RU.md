# HEL Runtime: model binding, modalities, memory and KV-cache

## 1. Model executor binding

HEL exposes ModelContract, TensorBinding and ModelExecutorAdapter from the hel package.

A ModelContract pins:

- model id and immutable model version;
- architecture identifier;
- tokenizer id, tokenizer version and tokenizer artifact SHA-256;
- accepted input modalities and produced output modalities;
- context window limit and compute dtype;
- either a complete declared tensor-binding list or an external artifact-manifest SHA-256 pin for a verified local model package.

Each TensorBinding maps one model parameter name to one Family Graph data node and declares exact dtype/shape. ModelExecutorAdapter.attach() creates a model_executor compute node and a READS edge for each bound tensor reference. The registered backend receives lazy RFS2 data views instead of requiring the graph layer to materialize every weight.

The generic adapter is an integration boundary for trusted model backends. A concrete local-only Hugging Face causal-LM backend is now provided as an optional deployment integration, but the selected model weights/tokenizer files are supplied by the deployment and are not embedded in RFS2. Other architectures, optimized prefill/decode, custom attention/rotary kernels and accelerators remain application integrations.

## 1.2 Runtime checkpoint durability

HELRuntime stages seven catalog files in a new checkpoint directory, fsyncs each file, verifies SHA-256 digests and atomically publishes the new runtime_state.json manifest. Before switching the current pointer it atomically copies the previous valid manifest to runtime_state.previous.json. Restore checks the current manifest first and falls back to the previous manifest if the current one is corrupt; schema, hashes, directory confinement and symlinks are validated before loading any catalog. Both save and restore enforce a 64 MiB per-catalog-file limit; save hashes each file in 1 MiB blocks and rejects an oversized catalog before publishing the new manifest. The previous committed snapshot remains as a recovery fallback. Legacy flat-catalog loading is allowed only when no `checkpoints/` directory exists; if checkpoint storage remains but both manifests are missing, startup fails closed rather than treating the directory as empty legacy state. Garbage collection of older snapshots is allowed only after snapshot-directory, current-manifest and backup-manifest directory-entry durability is confirmed (including the supported Windows write-through rename path). When the filesystem cannot confirm directory-entry durability, cleanup is deferred and older checkpoints are retained. The runtime fails closed after a checkpoint error and does not overwrite the last committed pointer on close.

Example shape of a backend:

~~~python
class MyHELBackend:
    def execute(self, contract, inputs, tensors, dependencies, context):
        # Resolve selected lazy tensor views and run the actual model backend.
        # This callback is trusted application code registered by the host.
        ...
~~~

Backend code is registered by the application. An executor id in the graph is only a key into ExecutorRegistry; it is never imported or evaluated dynamically from a manifest.


## 1.1 Local Transformers backend

HELRuntime can bind a local Hugging Face causal-LM checkpoint through the optional hel.backends.transformers adapter. The caller creates an explicit file/hash manifest and loads it only from an allowlisted local model directory. The manifest pins model ID/version/architecture, context window, tokenizer ID/version/vocabulary/hash, every declared artifact file and the file SHA-256 values. SHA-256 pins byte identity but does not authenticate the publisher; deployment is responsible for trusted-source and provenance verification. The loader accepts safetensors weights, requires the architecture to match config.json, runs in local_files_only mode, disables trust_remote_code, and never downloads model files. The model executor is loaded lazily at first inference and checks the pinned artifact files before loading.

The local adapter currently implements text causal-LM inference only. It has a bounded prompt size and max-new-token limit, a request-deadline stopping criterion, CPU execution and optional CUDA/dtype selection. The immutable model_executor contract also pins a local execution profile (backend version, device, prompt/output limits, generation defaults and optional custom prompt-builder SHA-256); restart-time rebind rejects any profile mismatch. CPU streaming reference kernels reserve declared NumPy buffers; trusted accelerator callbacks own their internal device allocation and synchronization budgets. `HELRuntime.register_local_transformers_model()` revalidates the persisted model_executor contract and re-registers the runtime callback after restart without mutating the graph. Model modality input/output adapters are frozen per contract after binding; adapters for other modalities can still be registered for subsequent models. Image/audio/video/document encoders and decoders, trained weights and production deployment profiles remain application-owned. See HEL_RUNTIME_QUICKSTART_RU.md for the manifest authoring and binding example.

## 1.3 Compute resource estimates

Compute node resources distinguish two memory estimates:

- `estimated_memory_bytes` is the per-call working set. It is reserved before executor invocation and released after the call completes.
- `resident_memory_bytes` is the declared memory footprint of weights or other executor state that remains resident after first use. It is reserved once per executor ID in the shared request budget and remains charged across reasoning/critic phases.

MoE memory feasibility uses the sum of both estimates for an agent/expert candidate. The request-wide memory cap remains a declared estimate, not process RSS or CUDA VRAM telemetry. Concurrent requests each account for the executors they use; this is intentionally conservative and does not claim global deduplication of shared physical allocations. Applications must size ExecutionBudget for the sum of resident weights and working buffers that a request can touch.

## 2. Modalities

The hel.modalities module defines one registry contract for:

- text;
- image;
- audio;
- video;
- document;
- structured data.

The built-in text adapter establishes a UTF-8 boundary and preserves a hash of the source text. Tokenization remains tied to the selected model contract. That is important for Russian, English and Chinese: UTF-8 transport supports the scripts, but token segmentation, vocabulary, normalization and decoding belong to the exact tokenizer version.

Image/audio/video/document preprocessing and generated-media decoding are explicit callbacks registered by the host application. The registry does not synthesize fake encodings or claim multimodal inference when the actual encoder/decoder is not connected.

A task can declare its input modality and optional output modality. HELController can normalize the input through a configured ModalityPipeline before dispatching it to the compute graph and render the result through the requested output adapter.

## 3. Working and long-term memory

rfs2.hel_memory stores data references and provenance, not raw conversation payloads or model weights.

Memory kinds are intentionally separate:

- working — request-scoped state, requires a TTL and is excluded from persistence by default;
- episodic — a reference to a specific event/result, with its source references;
- semantic — an explicit durable knowledge reference;
- skill — a durable procedure/reference for a capability.

Promotion from working memory to episodic/semantic/skill is explicit. The catalog does not convert an arbitrary chat into an automatic weight update. HELController recalls only records in the same owner_scope, and only the reference metadata enters its working context.

## 4. KV-cache compatibility and leases

hel.kv_cache provides compatibility-aware snapshot metadata and request-scoped leases.

The compatibility key includes:

- model id/version and architecture;
- tokenizer id/version, exact tokenizer artifact SHA-256 and vocabulary size;
- layer count, KV head count and head dimension;
- KV dtype and attention layout;
- RoPE scheme/configuration hash;
- adapter-set hash and cache format.

A snapshot additionally binds owner scope, request provenance, prefix hash, sequence length and a kv_cache data reference. A caller must match the entire compatibility key, prefix hash, expected sequence position and owner scope before acquiring an exclusive lease. The KVCacheCatalog exposes `renew(cache_id, lease_token, lease_seconds=...)`; model backends should renew during long prefill/decode work and release/advance the snapshot when appropriate.

Advancing a cache creates a new immutable snapshot version with a new data reference; the prior snapshot is retained until expiry. Use HELRuntime facades create_kv_cache_snapshot(), advance_kv_cache_snapshot(), acquire_kv_cache_lease(), renew_kv_cache_lease(), release_kv_cache_lease() and purge_expired_kv_cache() for application-owned cache lifecycle operations. Snapshot mutations join the manifest-committed checkpoint together with the agent, FamilyGraph, memory, context, improvement and serving catalogs. Active leases remain process-local and are intentionally cleared on restart. A failed checkpoint leaves the prior manifest pointer unchanged and the runtime fails closed. Durable multi-process leases, fencing epochs, crash recovery and encrypted object storage remain serving-layer work.

## 5. End-to-end request shape

A HEL request follows the control flow:

1. Validate the task and owner scope.
2. Normalize its modality through the configured adapter registry, if supplied.
3. Recall eligible memory references and the optional TTL-scoped working-state reference.
4. Execute the reasoning entrypoint through ComputeGraphRuntime.
5. Route only to active published experts through the graph's router nodes.
6. Send a candidate output to the separate critic entrypoint.
7. Refine in a bounded outer controller cycle, or stop when accepted/budgeted.
8. Optionally store an explicit output data reference as episodic memory.
9. Render the selected output modality through the configured adapter, if requested.

The compute graph remains acyclic. Reflection cycles belong to HELController, not to cyclic graph edges.

## 6. Not implemented by these contracts

These files do not bundle trained weights/tokenizer vocabulary, learned MoE gating, image/audio/video/document encoder weights, speech/image generation, distributed serving or durable KV-cache leases. The optional local Transformers adapter can load real deployer-supplied safetensors artifacts, but this repository does not ship a selected model. Other modality encoders/decoders and production backends must be connected and validated. Executor/provider/tokenizer/modality/trainer/evaluator callbacks are application-owned and are re-registered after HELRuntime construction; runtime_status() reports missing graph dependencies, and activation/dispatch enforces their presence.

No tests were added or run as part of this implementation pass.
