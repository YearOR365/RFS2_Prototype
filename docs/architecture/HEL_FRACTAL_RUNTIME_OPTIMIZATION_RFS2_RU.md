# HEL Fractal Runtime Optimization — RFS2

**Branch:** `feature/hel-fractal-tile-fusion-fp32-rfs2-2026-12-29`  
**Base:** FPM branch `403c81a3bb973c1e231f57df8d585d175b01bf6da4216ccd8d38f5d41efcf425`  
**Status:** implementation candidate; CPU/CUDA smoke and real-training validation on the target GTX 1650 are required before treating the optimization as accepted.

## 1. Continuity: what this work builds on

This branch is a continuation of the existing HEL/RFS2 lineage, not a new model.

Verified development sequence in the Git history:

- `2305fb5`: aggressive GTX 1650 batch calibration and resource-headroom policy.
- `ebe7fc3`: opt-in Fractal Prefix Memory (FPM) with RFS2 warm-start compatibility and unchanged learned parameter shapes.
- `10c9d59`: earlier FPM pyramid-construction optimization and runtime policy diagnostics.
- `b30a4fd`: CPU smoke workflow.
- `e5eda54`: incremental generation shape fix between consecutive FPM blocks.
- `403c81a`: FPM benchmark import fix and 1,000-step checkpoint cadence.

Observed target-PC evidence supplied during the experiment:

- FPM CPU smoke passed.
- FPM CUDA smoke passed on NVIDIA GeForce GTX 1650.
- Incremental CUDA generation completed from `model-v000012-step-000036000`, emitting 256 valid UTF-8 bytes and a four-layer KV/prefix-cache report. The generated text was not coherent; runtime correctness is not a quality claim.
- The 1,000-step RFS2 commit at step 37,000 succeeded.
- A read-only no-AMP A/B benchmark was completed on the GTX 1650.

The project memory document predates this FPM line; this file records the current continuation so that later work does not accidentally revert to dense-only assumptions or forget the RFS2 persistence contract.

## 2. RFS2 is the substrate, not a checkpoint filename

**RFS2 means Recursive Fractal Storage 2.** It is the project's architecture for representing, storing, linking, validating, restoring and selectively using AI data and state. It is not synonymous with the `.rfs2` extension.

The architectural responsibilities remain:

- Archive / Writer: typed tensor payloads, chunking, indexes and immutable archive creation.
- Reader: validated reading with chunk/tensor integrity checks.
- Family / FamilyGraph: lineage, logical tensor ownership, inherited tensors and immutable revisions.
- Runtime / Executor / Backend: select, restore and execute the chosen representation.
- Planner: eventually select representations and execution plans from measured costs.

For HEL, the dataset and model are separate RFS2 families. The model family stores weights, AdamW moments, RNG state, model configuration, validation/growth history and the exact training cursor. Model checkpoints remain immutable RFS2 revisions; the dataset is stored once and reused.

Important implementation boundary: the current HEL neural executor restores logical tensors into PyTorch memory and computes on the GPU. It does **not** yet execute neural matrix multiplication directly from compressed DOMAIN_REF, LOW_RANK or SPARSE archive components. The RFS2 compressed-weight native-operator path remains a separate roadmap milestone.

This optimization changes the HEL executor only. It adds no SQLite, sidecar model state, external optimizer checkpoint, duplicate dataset copy or new durable cache. Temporary execution geometry lives in bounded process memory and is rebuilt after restart.

## 3. HEL identity that must remain intact

The optimization preserves the current experimental system:

- 259-symbol byte vocabulary: byte values 0–255 plus BOS/EOS/PAD.
- Learned recursive `FractalMerge` law reused at every node and scale of each block.
- Aligned binary/dyadic context pyramid with timestamps and levels.
- FPM prefix frontier plus an uncompressed local byte tail.
- Separate memory view for each query tile; causal masking remains mandatory.
- Append-only, validation-gated block/width/rank growth.
- RFS2-only durable model, dataset and training state.

This is still an experimental fractal generative system with a transformer-like causal attention operator inside each block. It is not described as a pure non-transformer architecture. These changes do not replace the memory model with standard sliding-window attention, BPE, pooling or an off-the-shelf language model.

## 4. Runtime optimizations in this branch

### 4.1 Fused completion after FPM query tiles

Before this change, each FPM query tile computed its own attention result and immediately ran the remainder of the block through `_finish()`. That remainder includes attention output projection, residual update, FFN normalization, both FFN projections and GELU.

The attention queries must remain tile-specific because each tile has a different visible prefix cover and local causal range. The block completion, however, acts independently on each sequence position; it does not mix information between separate positions.

The new path therefore:

1. computes attention independently for every cached FPM tile layout;
2. concatenates the tile attention outputs along the query dimension;
3. performs the block completion once over the full raw-byte sequence.

No learned tensor, parameter name, shape, FractalMerge operation, attention key-selection rule or output position is removed. In evaluation mode, the old tile-by-tile completion and the fused completion should agree numerically. During training, dropout is applied to a differently shaped joined tensor; its mask realization/RNG consumption changes, but the dropout distribution and model architecture remain the same. The smoke test compares forward values and gradients with dropout disabled to isolate this algebraic transformation.

### 4.2 Bounded deterministic fractal-geometry cache

The same sequence length and FPM policy repeatedly produce identical event ordering, token/event index maps, prefix covers and causal masks. These objects depend on geometry, not on token values or learned weights.

This branch caches those immutable objects by device, sequence length, summary length and attention policy. It includes:

- event ordering and sorted time/level vectors;
- raw-token event positions and per-level event positions;
- selected event/KV mapping;
- per-tile key indices and causal masks.

The cache is an eight-entry LRU. It contains only small integer/bool tensors and does not cache activations, hidden states, K/V values or learned FractalMerge outputs. It is process-local, bounded, and not persisted to RFS2. All data-dependent fractal summaries and Q/K/V projections are still recalculated on each forward pass.

### 4.3 GTX 1650 FP32 profile

The previous GTX 1650 configuration enabled AMP by default. A read-only target-PC benchmark, using the same model revision, FPM policy, sequence length and device, showed substantially higher measured throughput with AMP disabled.

Selected measured results:

| Mode | Batch | Input throughput | Extra peak |
|---|---:|---:|---:|
| FPM, AMP | 16 | 8,597 B/s | 556 MiB |
| FPM, no AMP | 16 | 28,502 B/s | 916 MiB |
| FPM, no AMP | 20 | 27,941 B/s | 1,190 MiB |
| FPM, no AMP | 24 | 28,415 B/s | 1,418 MiB |
| FPM, no AMP | 32 | 27,824 B/s | 1,878 MiB |

The AMP and no-AMP measurements used different repeat counts (three and five respectively), so this is a strong preliminary indication, not a perfectly controlled benchmark. The no-AMP batch 16 result was the fastest of its tested candidates; batch 24 was within roughly 0.3% but used about 502 MiB more extra peak memory. The GTX 1650 profile therefore sets `training.amp=false` while retaining dynamic batch calibration and the existing VRAM reserve policy.

This is a hardware-profile decision, not a new model precision format. Model parameters remain stored in their existing RFS2 representation; AdamW state and parameters remain in their normal training dtypes. A complete training run must still verify optimizer-step throughput, stable loss, full held-out validation and generation quality before the profile is considered accepted.

The trainer also detects an AMP/FP32 precision change when resuming. Because the previous full-split score was recorded under a different numeric path, it clears the active best pointer/score for the new run lineage, retains all old immutable revisions, and performs a fresh complete held-out baseline before publishing a new best. The saved training cursor, model tensors and AdamW moments are retained.

## 5. RFS2 checkpoint and disk policy

The checkpoint cadence remains 1,000 global steps, as requested and already installed in the preceding branch. Epoch-boundary commits remain enabled.

The geometry cache creates no disk files and adds no checkpoint payloads. The branch does not increase dataset duplication or introduce additional model-state formats.

Base training still updates weights and AdamW moments, so each immutable base checkpoint stores the changed tensors in a new RFS2 revision. There is no claim of cross-archive deduplication or a lossless cross-revision tensor-delta codec in this branch. Retain the 1,000-step cadence with awareness that it produces more immutable archives than a 4,000-step cadence; do not silently add further checkpoint revisions or copy the dataset into model archives.

A future lossless tensor-delta/compaction path must be designed and validated inside RFS2 itself, including exact reconstruction and integrity verification. It must not be improvised as an external sidecar or database.

## 6. Validation gates

Required before accepting this optimization as the new training baseline:

1. CPU FPM smoke passes.
2. CUDA FPM smoke passes on the target GTX 1650.
3. Fused FPM completion matches the tile-by-tile reference in forward values and parameter gradients with dropout disabled.
4. Causal and prefill/advance parity tests continue to pass.
5. Read-only A/B measurement confirms end-to-end FPM throughput after geometry caching and fused completion.
6. A short real training continuation confirms optimizer steps, finite loss, RFS2 commit at the configured cadence and successful resume.
7. A complete held-out validation is compared against the pre-optimization FPM baseline under the same dataset and evaluation protocol.
8. Generation is evaluated from a newly quality-approved RFS2 revision; runtime success alone is not a language-quality pass.

The read-only FPM benchmark has a separate opt-in `--profile-unvalidated-revision` flag. It accepts only an explicit immutable revision ID and is intended solely to measure forward/backward throughput and memory, even when that revision has only sampled validation. The report marks the full-validation and quality-gate state. This flag does not change `resolve_model_revision`, the generator or any training quality gate; generation remains blocked until its normal full held-out gate passes.

The GitHub workflow in this branch runs the CPU smoke and Python compilation only. It does not prove CUDA correctness. The target-PC CUDA smoke, benchmark, training, validation and generation are not run by the installer and must be performed on the user's machine when no other HEL process is using the GPU.

## 7. Intentionally deferred research

The Fractal Router remains future work. The current FPM policy is deterministic geometric coverage, not content-adaptive semantic routing. A later Router may learn which recursive memory branches to expand and to what depth under a compute budget, but it requires its own causal correctness, anti-collapse, quality and compute-budget experiments.

Also deferred: custom fused FractalMerge kernels, native RFS2 compressed-weight computation, training activation recomputation, alternative data precision, tokenizer changes, context repartitioning and structural changes to the learned model. They should be investigated independently and accepted only with quality-preserving evidence.

**Guiding rule:** optimize how HEL executes its own recursive memory and learned merge operations; do not replace those operations with a standard model architecture merely to obtain a faster benchmark.
