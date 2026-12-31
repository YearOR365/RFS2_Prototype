# HEL Fractal Instruct — RFS2-native prototype

**Branch:** feature/hel-fractal-tile-fusion-fp32-rfs2-2026-12-29

**Status:** FPM predecessor code has passed CPU/CUDA smoke and read-only GTX 1650 benchmarks on the target PC. The tile-fusion and geometry-cache changes in this branch are a new optimization candidate; their CPU workflow is queued and target-GPU validation is still required. Generation execution succeeded on the predecessor, but its emitted text was incoherent, so model quality is not yet accepted.

**Continuation:** FPM warm-start, causal-memory policy and earlier target-PC evidence are documented in [HEL_FRACTAL_PREFIX_MEMORY_EVOLUTION_RFS2_RU.md](HEL_FRACTAL_PREFIX_MEMORY_EVOLUTION_RFS2_RU.md). The latest runtime optimization and its acceptance gates are documented in [HEL_FRACTAL_RUNTIME_OPTIMIZATION_RFS2_RU.md](HEL_FRACTAL_RUNTIME_OPTIMIZATION_RFS2_RU.md). Dense remains the model-construction reference; FPM is enabled explicitly for this training lineage.

## 1. What this model is

HEL Fractal Instruct is a causal, byte-level generative language model. It is not the previous next-byte expert with a fixed-width state. It has:

- an explicit causal language-model path: context representations predict the following byte;
- a UTF-8 byte vocabulary with BOS/EOS markers, so no external BPE tokenizer or fixed-size learned vocabulary is required;
- a recursive binary context pyramid: adjacent states are merged into larger, time-stamped subtrees;
- one learned low-rank merge law per neural block, reused at every node and recursive scale;
- causal attention over earlier raw-byte states and completed fractal summaries;
- a streaming binary-counter state and a growing KV cache for token-by-token generation;
- append-only growth proposals that may increase both block depth and width/rank.

"Fractal" here means a finite recursive, multilevel self-similar computation over aligned context regions. It does not claim an infinite mathematical fractal or a proven fractal dimension.

The model has no learned positional table or architecture-level maximum sequence length. Every run still needs finite VRAM/RAM and compute. Training uses a configurable context window; generation is bounded by the cache budget supplied to that run. Attention work grows with context length, so "no global context cap" must not be interpreted as infinite free context or constant-time attention.

## 2. Training-aligned generation context

The instruction trainer does not present an arbitrarily long prompt as one uninterrupted sequence. It partitions assistant targets into non-overlapping windows and calls `_anchored_target_positions` for each target window. With `sequence_bytes=384`, the normal target stride is 192 bytes; the remaining positions carry an instruction-anchored context and recent answer history. Long prompts are represented by selected beginning/end byte ranges separated by `PAD_ID`; later windows may also contain a `PAD_ID` gap before the recent answer history.

The runtime generator therefore defaults to the `training-anchored` context policy. It builds its initial context with the same byte-position policy and starts a fresh `prefill()` state after each target stride, retaining the generated answer history selected by the trainer's policy. This resets the local Fractal/KV state at the same boundaries as training; it does not truncate the emitted answer.

`--context-policy full` remains available for controlled comparison. It passes the entire prompt to one uninterrupted generation state and should not be treated as the in-distribution baseline for checkpoints trained on short anchored windows.

Generation precision follows the checkpoint's saved `training_config.amp` policy by default (`--precision checkpoint`). An explicit `--precision fp32` or `--precision fp16` is an override for controlled experiments. For a checkpoint trained with AMP disabled, inference defaults to FP32 even on CUDA.

## 3. Why RFS2 is the persistence substrate

The model uses the project's existing RFS2HelStore as its only durable persistence substrate, not as a thin wrapper around another database.

This is intentional: RFS2 gives HEL one typed, verifiable and versioned representation for the prepared corpus, model tensors, optimizer moments, RNG state, training cursor, validation reports and architectural growth history. The FamilyGraph records which immutable archive owns each logical tensor and how every revision descends from its parent. A checkpoint is therefore an auditable state transition, not a mutable file overwritten in place.

| RFS2 part | HEL use |
|---|---|
| Archive / Writer | Typed weight, optimizer, RNG, dataset and training-state tensors in immutable .rfs2 archives |
| Reader | Read tensor payloads and verify chunk/tensor hashes and CRCs |
| FamilyGraph | Versioned logical tensor references, revision lineage and model-executor metadata |
| Immutable revisions | Resumable checkpoints without overwriting a parent revision |
| Sparse tensor heads / lineage | Accepted growth stores only the new block, new output head and their optimizer state; unchanged tensors resolve from ancestors |
| Streaming tensor interface | The underlying RFS2 Writer supports chunked tensor writes; the dataset is written in bounded blocks |

There are two independent RFS2 families:

- hel.fractal-instruct.dataset: prepared tokens, record offsets, assistant target ranges, split IDs and source provenance.
- hel.fractal-instruct.model: weights, AdamW state, RNG state, model configuration, validation/growth history and training cursor.

No SQLite, torch.save, pickle, mutable external checkpoint, JSON model-state sidecar, or separate optimizer checkpoint is used. The JSON config in experiments/ contains run hyperparameters only; it is not the source of truth for model weights or progress.

On resume the loader resolves each logical tensor through the FamilyGraph and reads its owning immutable archive. The dataset archive is prepared once and reused; it is not embedded in model checkpoints. Generation also loads the model from RFS2.

Base-training checkpoints contain current model tensors, AdamW first/second moments, RNG states and cursor so an interrupted run can resume without resetting optimizer history. This does mean immutable base checkpoints consume storage over time: parameters and optimizer moments change, so they cannot all be represented as references to one unchanged snapshot. The current GTX 1650 profile saves every 1,000 global steps; a larger calibrated batch reduces the number of optimizer steps and therefore the number of checkpoint revisions needed for a fixed number of full-data passes. Accepted growth checkpoints can be sparse because unchanged backbone tensors are resolved from their RFS2 ancestors.

**Important boundary:** the current neural executor loads the requested logical tensors into PyTorch CPU/GPU memory before computation. It does not yet execute GEMM directly against a compressed DOMAIN_REF/LOW_RANK/SPARSE RFS2 weight representation. That is a later RFS2 fractal-weight codec and native-operator milestone, not something this prototype should claim.

## 4. Prepared instruction corpus

The public training documentation keeps upstream corpus identities and local source paths out of the repository. The exact source manifest, immutable revision, file hashes, split declarations and rights metadata remain in the local RFS2 dataset provenance.

The generic preparer reads a user-selected local JSONL source once and recognizes common layouts:

- Alpaca-style instruction/input/output;
- prompt/completion, question/answer, query/response;
- chat messages and conversations with role/content fields;
- text/document/content continuation records.

It creates a reversible UTF-8 byte token stream with IDs 0–255 plus BOS/EOS/PAD. Exact duplicate prompt-answer records are removed before the deterministic train/validation split. A record's prompt and answer stay adjacent in the token stream; loss is applied only to answer bytes and EOS, not to the prompt.

The split is grouped by prompt identity: the same prompt cannot leak between training and validation even when it has multiple answers. The trainer partitions each assistant answer range (including EOS) into non-overlapping target windows. With the default 384-byte context, each window carries up to 192 preceding bytes as context and scores the next 192 target bytes. A deterministic shuffled permutation visits every target window exactly once per epoch, so every assistant target byte in the training split contributes to the loss once per epoch; the final window may be shorter. Prompt bytes are context, not loss targets, preserving the original instruction-tuning objective. The default profile makes two complete passes. Validation is partitioned in the same way but remains read-only and never enters gradient updates. Intermediate 1,000-step checkpoints score a deterministic 1,024-window monitor sample for speed; a checkpoint is marked as a quality-approved best revision only after the entire held-out target-window set has been evaluated. Each epoch boundary triggers this complete evaluation and an RFS2 commit.

The parser refuses to create a dataset if fewer than 80% of non-empty rows match supported schemas. This is a guard against silently training on a tiny accidental subset. If it refuses, inspect a few JSONL records and extend the explicit field mapping; do not lower the guard just to force a run.

The prepared dataset is committed to the immutable RFS2 dataset family and reused by later training runs. Source-specific identifiers and manifests remain in the local dataset provenance rather than in public documentation.

## 5. Initial GTX 1650 profile and size

Initial profile:

- width 384, 6 attention heads, feed-forward multiplier 3;
- 4 fractal blocks, each rank 96;
- training window 384 bytes;
- AdamW with foreach updates; the measured GTX 1650 profile currently disables AMP (FP32) pending full optimizer-step and quality validation;
- single-call causal SDPA for bounded short windows, with the original 128-query chunked path retained for larger contexts;
- hardware-aware batch selection, all visible logical CPU cores by default;
- two seeded shuffled passes over every disjoint assistant-target window by default, covering every answer byte and EOS in the training split once per epoch;
- a fixed 1,024-window validation monitor at intermediate 1,000-step checkpoints, with the entire held-out split evaluated and saved at each completed epoch;
- an initial RFS2 checkpoint before step 1, periodic checkpoints every 1,000 global steps, and an additional checkpoint at each full-epoch boundary;
- two growth proposals by default.

The initial model is approximately **6.42 million parameters**, about **25.7 MB decimal / 24.5 MiB** of raw FP32 weights. This is not a 29 GB model.

Training also needs gradients and AdamW's two FP32 moment tensors. A first full training checkpoint therefore contains more than just the weights (roughly three times the raw parameter bytes before compression and metadata). Subsequent accepted growth checkpoints are sparse RFS2 deltas. The RFS2 dataset archive is stored once and reused; it is not copied into every model revision.

The model's byte vocabulary has 259 entries. This trades more sequence positions for a much smaller tokenizer and straightforward lossless UTF-8 reconstruction. Consequently 384 bytes are only around a few hundred Russian characters; use --sequence-bytes to increase the training window when hardware permits.

## 6. Dynamic self-improvement lifecycle

At each growth boundary:

1. Evaluate the currently published model on the complete held-out validation split.
2. Score a deterministic sample of training records and select the highest-loss examples.
3. Propose a new recursive block with increased width and rank.
4. Estimate the next block, output head, gradients and AdamW state from dimensions before allocating them; check a per-run free-VRAM/free-RAM budget.
5. Only after admission, allocate the candidate, freeze the published backbone and train the isolated block and its new output projection.
6. Compare the candidate against the same held-out examples. Reject it if average loss does not improve by the configured threshold or if any measured length stratum regresses beyond its limit.
7. On acceptance publish a new immutable RFS2 revision containing the new block, output head and optimizer state. On rejection publish only the updated growth history/RNG metadata; prior weights remain inherited unchanged.

This is controlled model-structure growth, not unrestricted self-rewriting. The prototype grows neural blocks and their widths/ranks; it does not yet discover arbitrary new executable operators or rewrite Python code. A growth proposal is not considered published until it passes the validation gates.

The trainer supports --resume, --additional-base-steps, and a larger total --growth-rounds value to continue a lineage. The initial weights, optimizer state and step-0 cursor are committed before training starts, so the first interruption is resumable. Base training must run at least the configured minimum number of optimizer steps (4,000 by default) and beat the uniform-byte held-out loss baseline before a revision is enabled for generation or growth. The step-zero initialization checkpoint cannot pass this gate. The gate is enforced for both best and latest revision selectors. There is no global parameter cap in the model schema; practical growth is bounded by each run's resource budget and available training time.

## 7. Windows commands

Run from the repository root with the project's existing .venv-hel311. No dependency upgrade is performed by these commands.

Prepare the dataset:

    $ErrorActionPreference = 'Continue'
    $PSNativeCommandUseErrorActionPreference = $false
    if ([string]::IsNullOrWhiteSpace($env:RFS2_REPO)) { throw "Set RFS2_REPO to the repository working directory." }
    Set-Location $env:RFS2_REPO
    $Python = '.\.venv-hel311\Scripts\python.exe'
    $env:PYTHONUTF8 = '1'
    & $Python -u -m experiments.HEL_FRACTAL_INSTRUCT_PREPARE_RFS2 --source '.\datasets\raw\<local-instruction-corpus>.jsonl'
    if ($LASTEXITCODE -ne 0) { throw 'RFS2 dataset preparation failed; see the error above.' }

Start clean training (uses a new, dedicated RFS2 model store and refuses to overwrite an existing one):

    & $Python -u -m experiments.HEL_FRACTAL_INSTRUCT_TRAIN_RFS2 --config '.\experiments\HEL_FRACTAL_INSTRUCT_GTX1650.json'
    if ($LASTEXITCODE -ne 0) { throw 'HEL training stopped with an error; resume from the latest RFS2 revision after reviewing the message.' }

Resume an interrupted run:

    & $Python -u -m experiments.HEL_FRACTAL_INSTRUCT_TRAIN_RFS2 --config '.\experiments\HEL_FRACTAL_INSTRUCT_GTX1650.json' --resume
    if ($LASTEXITCODE -ne 0) { throw 'HEL resume failed; see the error above.' }

Add base-model fine-tuning or extend the growth target:

    & $Python -u -m experiments.HEL_FRACTAL_INSTRUCT_TRAIN_RFS2 --config '.\experiments\HEL_FRACTAL_INSTRUCT_GTX1650.json' --resume --additional-base-steps 2000 --growth-rounds 4
    if ($LASTEXITCODE -ne 0) { throw 'HEL continuation failed; see the error above.' }

Generate:

    & $Python -u -m experiments.HEL_FRACTAL_INSTRUCT_GENERATE_RFS2 --revision best --prompt 'Объясни, что такое рекурсивная фрактальная структура и как она помогает модели учиться.' --max-new-bytes 700 --device auto
    if ($LASTEXITCODE -ne 0) { throw 'HEL generation failed; see the error above.' }

Optionally augment the prompt from the existing DG05 RFS2 semantic-memory family. Set the path to the directory that already contains that family's .rfs2 revisions:

    $GraphStore = '.\experiments\<твой-каталог-DG05-RFS2>'
    & $Python -u -m experiments.HEL_FRACTAL_INSTRUCT_GENERATE_RFS2 --revision best --prompt 'Что известно о ...?' --graph-dir $GraphStore --graph-family-id 'hel.dynamic-growth' --language ru --evidence-limit 8 --expansion-depth 1
    if ($LASTEXITCODE -ne 0) { throw 'HEL generation with DG05 memory failed; see the error above.' }

DG05 is opened read-only by the generator. Retrieved sentence fragments are passed as context and their source IDs, hashes and byte ranges are included in the generation report. The neural checkpoint remains in the separate HEL model RFS2 family.

To use a longer training window, add --sequence-bytes 512 or another value to the training command. The per-run resource admission may reject growth if the candidate does not fit the free-memory budget.

## 8. Autoregressive stability: self-conditioned continuation

The next training stage addresses a failure mode observed in real HEL generation: teacher-forced byte loss can improve while free-running output remains unstable. The experiment teaches the existing model to continue a gold target window after a prefix generated by HEL itself.

This does **not** create a second model architecture and does not replace the recursive memory design:

- The 259-ID byte alphabet, learned `FractalMerge`, binary prefix frontier, raw FPM tail, causal attention and existing block weights are unchanged.
- The trainer keeps the same immutable dataset revision and exact saved primary-plus-replay curriculum.
- For a later target window, HEL starts from that record's original serialized instruction and autoregressively generates the preceding answer prefix using the production `training-anchored` context policy.
- At every normal 192-byte boundary (for `sequence_bytes=384`), rollout rebuilds the exact context and creates a fresh `prefill()` state. The same UTF-8 state machine remains live across the boundary; a target window may begin in the middle of a multi-byte UTF-8 scalar because the training objective is byte-native.
- If the generated prefix has the expected byte length and its bytes are visible in the selected context, only that context is substituted in the batch. The gold target bytes and EOS labels are never changed, moved or sampled from the model.

The rollout is bounded to one selected primary source training window per optimizer batch, with a gradually increasing selection probability (10% to 35% by default) and no more than 384 generated prefix bytes. The first target window has no prior answer history and is not eligible. Early predicted EOS, a short rollout or a context in which the generated history would not be visible causes a safe skip; it never creates fabricated target labels. Previous-source replay windows continue to train with their normal teacher-forced contexts.

### Quality gate and RFS2 transaction

Before and after fine-tuning, the runner scores the same deterministic, length-stratified primary source validation prompts using the same seeds and sampling settings. It reports word-level ROUGE-L F1, generated/reference length ratio and EOS rate. It also evaluates the **entire** held-out byte-validation split, including every saved source/length stratum.

A candidate is published only when all gates pass:

1. Full held-out teacher-forced validation completes.
2. Global validation loss does not regress by more than the configured 0.005 nats/byte.
3. No existing validation stratum regresses by more than the configured 0.04 nats/byte.
4. Mean free-running primary source ROUGE-L F1 improves by at least 0.005 on the same fixed validation sample.
5. At least eight self-conditioned rollouts were actually used in training; attempted but skipped rollouts do not count.

If any gate fails, candidate weights and changed AdamW moments are discarded. The script restores the parent's durable CPU/CUDA RNG and sampler state, then commits a metadata-only RFS2 revision that inherits the exact parent weights and optimizer tensors and records the rejected experiment. The parent's immutable archive remains unchanged. The stage writes only one final RFS2 revision after validation; interruption before that commit leaves the parent model usable. The separate JSON report is an experiment report, not a second model checkpoint.

The default runner starts from the **latest** quality-approved revision, because it contains the primary source adaptation. A rejected experiment leaves the latest model weights unchanged. An accepted experiment creates a new latest revision; the `best` pointer changes only if the new full validation loss also beats the existing best loss. Inspect the printed acceptance result and ROUGE/validation deltas before choosing `latest` for generation.

Run from the existing Windows project root after copying the new modules and script:

    & $Python -u -m experiments.HEL_FRACTAL_INSTRUCT_SELF_CONDITION_RFS2 --steps 600 --batch-size 24 --device cuda --seed 20261230

The script intentionally has no separate `--revision` selector: it appends to the latest RFS2 lineage and refuses to create a parallel model branch. The current model must be the same primary source `dataset-v000004` lineage with its optimizer moments available. It reads AMP policy from the checkpoint; the current GTX 1650 checkpoint remains FP32. The official primary source test split is not used for training or acceptance.

A CPU smoke is available:

    & $Python -u -m experiments.HEL_FRACTAL_SELF_CONDITION_SMOKE_RFS2

This is a controlled exposure-bias experiment, not a guarantee of coherent generation. The next decision must be based on the saved report and the target GTX 1650 run, not on the existence of the implementation alone.

## 9. Known limitations / what is not claimed

- This is a new small experimental language model, not a pretrained large language model. A small training corpus does not guarantee high-quality general assistant behaviour; quality depends on record count, diversity, correctness and training.
- Auto batch selection performs no-optimizer-update forward/backward probes after loading the exact model and AdamW state. In the GTX 1650 profile, `batch_size=0` enables runtime selection and `auto_batch_max_size=128` sets the upper bound. The ordered candidates are 1, 2, 4, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 56, 64, 80, 96, 112 and 128, additionally capped by the available training-window count. Five timed input/forward/backward repetitions are measured per safe candidate. The probe allows up to 75% of currently free VRAM for the measured extra peak while retaining at least 25% as headroom, stops on the first budget failure/OOM, and chooses the smallest measured batch within 1% of best throughput. Do not pass `--batch-size` unless deliberately overriding the adaptive selector.
- Target-window batches are assembled with vectorized CPU tensor indexing and pinned-memory transfers instead of a Python loop over each row. RFS2 persists token IDs as compact U16; the loader views those same two-byte values as signed int16 in RAM because all current IDs are 0–258 and PyTorch's eager CPU kernels support int16 indexing more consistently. This does not change the RFS2 archive or increase the token tensor's RAM footprint. PyTorch uses all visible CPU logical cores by default (cpu_threads=0); the GPU performs model forward/backward and AdamW updates.
- The base learning-rate schedule is keyed to consumed target windows, not the number of optimizer calls. Changing batch size therefore does not restart warmup or distort epoch/cosine progress. The GTX 1650 profile sets the batch-related LR scale cap to 1.0, so increasing the batch does not raise the learning rate; AdamW moments and the exact next-window cursor are retained. The code allows a user-configured cap up to 1.25 for later controlled experiments, but the default profile does not use it.
- A saved full-data cursor counts consumed target windows, not batches. Resume may therefore change batch_size without repeating or skipping data. sequence_bytes cannot change mid-lineage because it defines the window partition.
- If a resumed checkpoint has only a sampled validation report, the trainer first evaluates the restored weights on the complete held-out split and creates a metadata-only RFS2 revision that inherits the same model and AdamW tensors from its parent. This establishes a full-quality baseline before the batch change and keeps it selectable through the `best` revision pointer.
- The initial default run is a training schedule, not a promise of finishing in one hour. Actual wall time must be measured on the user's driver, GPU utilization, CPU, thermal and memory conditions.
- The current model uses byte-level autoregressive language modelling. A later tokenizer/subword or hierarchical token layer may be justified by measured speed/quality, but is not assumed here.
- Attention is causal over all previous fractal events. Query chunking bounds attention workspace, but arithmetic and KV-cache size still grow with context.
- Candidate checkpoints are committed at growth boundaries; interruption during candidate training restarts that candidate from the preceding published RFS2 revision. Base training has periodic resumable checkpoints.
- Fractal compression and native computation over low-rank/sparse referenced weights are not integrated yet. The code uses RFS2-native tensor storage/versioning today and leaves compressed-weight compute as a separately versioned RFS2 milestone.
- No local training, inference, benchmark or test suite was run as part of this source preparation. Runtime compatibility with the user's installed PyTorch/CUDA must be checked on the target PC before a long training run.
