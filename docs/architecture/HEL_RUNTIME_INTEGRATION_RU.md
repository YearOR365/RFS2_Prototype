# HEL Runtime: model binding, modalities, memory and KV-cache

## 1. Model executor binding

HEL exposes ModelContract, TensorBinding and ModelExecutorAdapter from the hel package.

A ModelContract pins:

- model id and immutable model version;
- architecture identifier;
- tokenizer id, tokenizer version and tokenizer artifact SHA-256;
- accepted input modalities and produced output modalities;
- context window limit and compute dtype;
- a complete declared tensor-binding list.

Each TensorBinding maps one model parameter name to one Family Graph data node and declares exact dtype/shape. ModelExecutorAdapter.attach() creates a model_executor compute node and a READS edge for each bound tensor reference. The registered backend receives lazy RFS2 data views instead of requiring the graph layer to materialize every weight.

The adapter is an integration boundary. The project still needs a concrete model backend for the selected HEL model: model structure, attention, rotary positions, normalization, prefill/decode, tokenizer and accelerator kernels. The adapter does not pretend that a Transformers/Ministral/CUDA model is already embedded in RFS2.

Example shape of a backend:

~~~python
class MyHELBackend:
    def execute(self, contract, inputs, tensors, dependencies, context):
        # Resolve selected lazy tensor views and run the actual model backend.
        # This callback is trusted application code registered by the host.
        ...
~~~

Backend code is registered by the application. An executor id in the graph is only a key into ExecutorRegistry; it is never imported or evaluated dynamically from a manifest.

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

Advancing a cache creates a new immutable snapshot version with a new data reference; the prior snapshot is retained until expiry. Within HELRuntime, KV-cache metadata is included in a manifest-committed checkpoint together with the agent, FamilyGraph, memory, context, improvement and serving catalogs. Active leases remain process-local and are intentionally cleared on restart. A failed checkpoint leaves the prior manifest pointer unchanged and the runtime fails closed. Durable multi-process leases, fencing epochs, crash recovery and encrypted object storage remain serving-layer work.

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

These files do not themselves provide trained weights, learned MoE gating, a concrete Ministral/Transformer backend, tokenizer vocabulary, image/audio encoder weights, audio speech generation, image generation, distributed serving, or durable KV-cache leases. Those are model/backend or operations components that must be connected and then validated.

No tests were added or run as part of this implementation pass.
