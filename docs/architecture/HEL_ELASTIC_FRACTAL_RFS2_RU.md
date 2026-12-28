# HEL Elastic Fractal — RFS2-native generative executor

## Purpose

This branch introduces a new generative executor rather than trying to resize the fixed HEL Fractal 0.2 (200M) network. The new model is an additive collection of independently parameterized recursive experts. It starts with one small expert and may append another expert after training and an independent held-out validation gate.

The model is autoregressive: given a variable-length UTF-8 byte context, it predicts the next byte in the 256-value byte alphabet. Generation constrains byte sampling to valid UTF-8. It does not use a fixed BPE vocabulary. The alphabet is fixed because it represents raw bytes, while the length of an input sequence is not fixed by the architecture.

"Fractal" here means a finite recursive binary composition rule. Within each expert, one shared low-rank four-relation operator is applied at every node and recursive scale. The relations are ordered left, ordered right, pair interaction, and sum/carry. An unpaired rightmost node is carried to the next level. Experts can have different widths and ranks.

## Architecture and controlled growth

- Initial expert: width 256, rank 64, 165,377 trainable parameters.
- Per-expert parameter count:

  N(w,r) = 512w + 2wr + 5w + 257

- Initial raw storage: about 330,754 bytes of F16 weights (about 323 KiB), before RFS2 headers/compression. Runtime tensors are F32 (about 646 KiB for the initial expert).
- Each accepted growth branch is an independent expert with its own width/rank. The default width proposal gradually increases with the number of accepted branches; there is no global parameter ceiling.
- A candidate is trained while previously published branches are frozen. Candidate loss is measured on the held-out split. A growth branch is accepted only if the validation mean improves by at least the configured threshold and no language exceeds the allowed regression. Otherwise it is rejected and excluded from generation.
- The first base expert must beat uniform byte prediction (ln(256) loss) by at least 0.01 nats/byte on every held-out language before it is published. A growth proposal is never published solely because it finished training.
- Growth attempts per process invocation are a resource/time budget, not an architecture limit. Run resume again to continue proposing branches. Consecutive failed proposals stop the current invocation; a later resume can try again.
- The current self-improvement mechanism means *evidence-gated structural growth of neural experts*. It does not rewrite Python code, invent arbitrary new operators, or guarantee that every proposed branch improves quality.

## Recursive context and decoding

The encoder accepts any positive sequence length; its model schema has no context-window field. Training uses a configurable context curriculum (default 32 to 1,024 bytes). Generation uses a per-run context budget, default 4,096 bytes. Set the budget to 0 to use the full prefix.

Training and generation maintain incremental fractal trees for each expert. Training appends the known next byte after each teacher-forced prediction; generation appends each sampled byte. Appending a byte updates only the binary-carry path (O(log N) merges). When a finite rolling context budget is reached and the left edge must move, the tree is rebuilt from the selected suffix. This avoids a full context re-encode on every token during ordinary append-only generation.

## Training, CPU, RAM and GPU

The trainer uses PyTorch intra-op threads. By default it sets the CPU thread count to all logical cores visible to Python. Override with --cpu-threads 10, for example, to request ten threads.

The trainer memory-maps the prepared byte streams from disk and samples only small batches into the execution device. It does not copy the full data corpus into GPU memory. CUDA is selected automatically when available and at least 768 MiB of free device memory is reported. The automatic CUDA batch size is conservative (1–8) to leave headroom on 4 GiB cards; CPU batch size is also selected conservatively. Published experts are kept in host memory while a new candidate occupies the GPU; the model transfers the small branch outputs to the active execution device. This trades some CPU/GPU transfer overhead for more VRAM headroom as branches accumulate.

Weights are computed in F32 and stored in RFS2 as F16 tensors with Deflate compression. The active experts do not retain optimizer moments. Only an in-progress candidate stores its small SGD-momentum state, which is also persisted as F16 in RFS2. The trainer records Python and PyTorch RNG state in the RFS2 revision so a resumed candidate continues from its persisted training position.

CUDA minibatches are pinned before transfer when CUDA is active. The auto resource policy is a conservative default, not a benchmark-derived optimum for every CPU, memory configuration, or GTX 1650 variant. The loader checks estimated resident expert memory against a per-run fraction of currently available host RAM and refuses to overcommit; this is not a global parameter cap. Batch size, threads, context range and training steps can be overridden.

## Durable storage contract

All persistent model state is RFS2:

- Each expert's weights are an immutable RFS2 archive.
- An immutable model-revision RFS2 archive contains the architecture manifest, branch catalogue, a typed RFS2 FamilyGraph (model executor, expert nodes, artifact references and READS/CALLS edges), training cursor, data hashes, validation/growth history and RNG state.
- latest.rfs2 and best.rfs2 are small RFS2 pointer archives that refer to an immutable model revision and validate its SHA-256.
- A revision is committed only after the referenced expert archive and revision manifest have been written and verified.

The loader validates that the architecture catalogue, typed FamilyGraph, branch artifact hashes and active executor edges agree. This path does not open SQLite, does not call torch.save, and does not use Python pickle. The dataset files and the JSON training profile are inputs/configuration, not an alternate persistent model store. The old DG4 SQLite checkpoint is not migrated or accessed by this trainer.

The RFS2 archives are immutable. Candidate snapshots and prior revisions are retained for audit/resume; therefore disk usage grows with the number of checkpoints and training rounds. The model weights themselves grow with accepted experts rather than with the source corpus byte count. There is no automatic garbage collection or revision compactor in this first implementation.

## Dataset contract

Default data directory:

experiments/hel_fractal_01/data

It must contain metadata.json with format HEL-FRACTAL-BYTE-DATA-v1. Each language entry must have train and validation records containing a relative file path, byte count and SHA-256. The trainer verifies each referenced stream and refuses to resume if the dataset metadata or split hashes have changed. Training and validation streams with identical content hashes are rejected.

Sampling is stochastic with replacement. Each update predicts a contiguous teacher-forced sequence of up to 8 next bytes, using the incremental fractal context tree between predictions; the model is therefore trained on more than one target byte per optimizer update. The default held-out gate evaluates 12 batches at three representative context lengths per language (up to 1,152 target bytes/language per report). The defaults are base_steps=4,000 and growth_steps=1,500; these are optimizer update counts, not literal epochs or a promise to traverse every byte exactly once. For more corpus exposure, increase these values or continue with resume. The model-size estimate is independent of dataset byte count: a 24 MB source corpus does not force a 24 MB, 200 MB, or multi-gigabyte parameter file.

## HEL and DG05 memory integration

The new generator can optionally retrieve evidence from the existing DG05 RFS2 semantic graph using --graph-dir. Retrieved sentences are prepended to the prompt as evidence, with source IDs, hashes and byte spans reported in the output metadata. The graph remains a separate variable-size memory/provenance structure; it does not masquerade as neural weights and does not replace generative training.

The generator can also run without a graph and produce text from the trained byte model alone. The DG05 graph trainer and this generator remain separate training jobs in this first integration.

## Windows entry point

Run HEL_ELASTIC_FRACTAL_PIPELINE.bat from the repository root. It expects the existing Python environment at .venv-hel311\Scripts\python.exe and the prepared byte dataset above.

Menu:
1. Start a new model in experiments/hel_elastic_fractal/checkpoints_rfs2.
2. Resume from latest.rfs2 and continue growth.
3. Generate using best.rfs2. If the DG05 graph store exists in the configured path, the launcher enables optional evidence retrieval.
4. Print the compact architecture/resource profile.

A new run refuses to overwrite an existing latest.rfs2; use the resume option or a different output directory.

## Command-line examples

Train a new model:

python -u -m experiments.HEL_ELASTIC_FRACTAL_TRAIN_RFS2 --config experiments/HEL_ELASTIC_FRACTAL_GTX1650.json --data-dir experiments/hel_fractal_01/data --output-dir experiments/hel_elastic_fractal/checkpoints_rfs2

Request ten CPU threads while retaining automatic device choice:

python -u -m experiments.HEL_ELASTIC_FRACTAL_TRAIN_RFS2 --cpu-threads 10

Continue a saved candidate and perform more growth attempts:

python -u -m experiments.HEL_ELASTIC_FRACTAL_TRAIN_RFS2 --resume --growth-rounds 5 --growth-steps 2000

Generate without graph retrieval:

python -u -m experiments.HEL_ELASTIC_FRACTAL_GENERATE --checkpoint experiments/hel_elastic_fractal/checkpoints_rfs2/best.rfs2 --prompt "Привет. Расскажи о себе."

Generate with DG05 RFS2 evidence:

python -u -m experiments.HEL_ELASTIC_FRACTAL_GENERATE --checkpoint experiments/hel_elastic_fractal/checkpoints_rfs2/best.rfs2 --prompt "Что известно об этом понятии?" --language ru --graph-dir experiments/hel_dynamic_growth_05/rfs2_native

## Scope and known limitations

This implementation is a compact experimental generative neural architecture, not a pretrained general-purpose assistant and not a guarantee of GPT-level quality. Byte-level modeling has no tokenizer vocabulary but can require more compute per visible character than subword tokenization. A small or narrow corpus can produce correspondingly narrow language ability. Generation quality, actual speed, optimal batch size and memory use have not been established by a run on the target PC.

No training, inference, benchmark or test suite was run while preparing this branch. This document describes the committed source design, not measured results. Before relying on the model, perform the first local training and review its loss/validation logs. If a hardware-specific failure appears, adjust batch size, context budget, CPU thread count or training steps; do not delete the source corpus or dataset manifest.
