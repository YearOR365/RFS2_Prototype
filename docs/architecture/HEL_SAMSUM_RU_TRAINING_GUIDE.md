# HEL — SAMSum-RU: reproducible data transition

**Scope:** add a distinct Russian dialogue-summarization corpus to the current HEL RFS2 dataset, run one controlled adaptation pass, and evaluate one explicitly budgeted architectural-growth candidate.

**Architecture policy:** the adaptation pass preserves the current HEL architecture. The optional growth trial may add only another native HEL `FractalCausalBlock` using the existing learned `FractalMerge`, causal event geometry and the checkpoint-selected attention policy (including FPM when `fractal-prefix` is active). It must not replace HEL with a conventional Transformer stack, tokenizer, or external pretrained model. The published backbone is frozen during this isolated candidate trial; a candidate is published only if all existing HEL quality, regression, provenance and resource gates pass.

## 1. Why SAMSum-RU

The selected source is d0rj/samsum-ru, pinned to Hugging Face dataset snapshot:

1793e9dd237ca8960f16ca3aefdcd65f08e3de9a

It is a separate underlying dialogue corpus from DialogSum-RU, not a relabelled or cleaned re-export of DialogSum. The source card declares that the Russian text was translated from English using Google Translator. It is therefore useful as a new dialogue/summarization distribution, but it is not evidence of native Russian conversational language quality.

Official rows:

| Split | Rows | Destination |
|---|---:|---|
| train | 14,731 | RFS2 append |
| validation | 818 | RFS2 append |
| test | 819 | External JSONL only; never in RFS2 |

The dataset card declares **CC BY-NC-ND 4.0**, including a NoDerivatives condition. This is not a routine permissive research license. The license metadata does not by itself establish that training model weights is permitted. **Do not run the append/training steps until the intended model-training use is confirmed with the rights holder or qualified legal counsel.** The downloader's acknowledgement flag is only an acknowledgement of the declared terms; it is not permission or a legal determination. Do not redistribute raw data, adapted datasets, model weights, or derivatives without separate rights-holder/legal clearance.

### More permissive alternative

WSHAPER/XDailyDialog-RU declares Apache-2.0 and provides 11,110 train dialogues, 1,037 dev dialogues, and 1,047 test dialogues. It has Russian utterances plus per-utterance dialogue-act/emotion labels, not human-written summaries. It is therefore a better-licensed alternative for a separate dialogue-continuation / intent-and-emotion task, but it is not a drop-in replacement for this summary-to-summary adapter. Do not mix it into this experiment as if it were summary supervision. Source card: https://huggingface.co/datasets/WSHAPER/xdailydialog-ru.

Pinned Parquet checksums:

| Split | File | SHA-256 |
|---|---|---|
| train | train-00000-of-00001-76cc3fe8132d8f4b.parquet | 6207a7360abbd31b525202a5af285983009c1134eaeb9ca0f133160f426db50f |
| validation | validation-00000-of-00001-111fbc2081be60b7.parquet | 722f175a3d16a1e1658d2a5c82d893f39980790be7221f90c0619a32df34afab |
| test | test-00000-of-00001-e5495f81e41a1924.parquet | ca670738f2ee199a6e7f5a725fe99c5bb0945938bd4cc0bfe1c8a7df453d6b53 |

## 2. HEL invariants preserved

This is still the existing byte-native HEL Fractal Instruct model:

- Vocabulary size 259: byte IDs 0–255, EOS=256, BOS=257, PAD=258.
- UTF-8 bytes remain the only text-token representation; no BPE/tokenizer replacement is introduced.
- FractalMerge remains the learned reusable recursive merge law over binary-aligned context subtrees.
- FPM remains the prefix-memory attention path; the model's architecture and active block count are unchanged by this dataset transition.
- Training continues to partition assistant targets into disjoint windows. The generator continues to use the shared training-aligned context builder and resets its local fractal/KV state at the target-window stride.
- RFS2 keeps immutable dataset/model revisions, source provenance and optimizer lineage. The old dataset revision is not overwritten.

Do not switch generation to unrestricted full-prompt mode for this campaign. The previous diagnostics established exact trainer/generator context-layout alignment and forward/streaming parity for the tested FP32 checkpoints. The remaining quality issue is free-running generation, not a reason to bypass HEL's training-window contract.

## 3. Install the three helper files

Download the files from the existing feature branch into the local repository. This procedure does not require Git:

~~~powershell
$Repo = "C:\Users\Admin\Desktop\localbridge\workspace\RFS2\RFS2_AI"
$Revision = "ed0c75060a0663069225d3b2d8874d442972582771fded3990a554398134b94e"
$Base = "https://raw.githubusercontent.com/YearOR365/RFS2_Prototype/$Revision"

$Files = @(
    "experiments/HEL_FRACTAL_INSTRUCT_DOWNLOAD_SAMSUM_RU.py",
    "experiments/HEL_FRACTAL_INSTRUCT_APPEND_SAMSUM_RFS2.py",
    "experiments/HEL_FRACTAL_INSTRUCT_EVALUATE_SAMSUM_RU.py"
)

foreach ($Relative in $Files) {
    $Destination = Join-Path $Repo ($Relative -replace "/", "\")
    $Parent = Split-Path $Destination -Parent
    New-Item -ItemType Directory -Force -Path $Parent | Out-Null
    $Temporary = "$Destination.download"

    Invoke-WebRequest -Uri "$Base/$Relative" -OutFile $Temporary
    if (-not (Test-Path $Temporary -PathType Leaf) -or
        (Get-Item $Temporary).Length -lt 100) {
        throw "Download appears incomplete: $Relative"
    }

    if (Test-Path $Destination -PathType Leaf) {
        Copy-Item -Force $Destination "$Destination.bak"
    }
    Move-Item -Force $Temporary $Destination
    Write-Host "Installed $Relative"
}
~~~

Run one syntax-only check before any data download or training:

~~~powershell
$Python = ".\.venv-hel311\Scripts\python.exe"
& $Python -m py_compile experiments\HEL_FRACTAL_INSTRUCT_DOWNLOAD_SAMSUM_RU.py experiments\HEL_FRACTAL_INSTRUCT_APPEND_SAMSUM_RFS2.py experiments\HEL_FRACTAL_INSTRUCT_EVALUATE_SAMSUM_RU.py
if ($LASTEXITCODE -ne 0) { throw "HEL SAMSum-RU script compilation failed" }
~~~

The downloader reads Parquet through PyArrow. Check the existing environment first:

~~~powershell
$Python = ".\.venv-hel311\Scripts\python.exe"
& $Python -c "import pyarrow; print(pyarrow.__version__)"
~~~

Only when PyArrow is missing:

~~~powershell
& $Python -m pip install pyarrow
~~~

## 4. Download and verify the source

Review the source card and license before acknowledging the terms:

https://huggingface.co/datasets/d0rj/samsum-ru

Then run (only after the licence review described above):

~~~powershell
$Python = ".\.venv-hel311\Scripts\python.exe"
& $Python -u -m experiments.HEL_FRACTAL_INSTRUCT_DOWNLOAD_SAMSUM_RU --accept-license-cc-by-nc-nd
~~~

The downloader verifies all three raw Parquet SHA-256 values and expected row counts. The acknowledgement flag only records that you have reviewed the declared CC BY-NC-ND terms; it does not resolve whether model-weight training is authorized. It writes:

- datasets/raw/hel_samsum_ru/samsum_ru_train_validation.jsonl
- datasets/raw/hel_samsum_ru/samsum_ru_test_external.jsonl
- datasets/raw/hel_samsum_ru/samsum_ru_manifest.json

The manifest pins the downloaded snapshot, the license declaration, source checksums, and checksums for both JSONL exports. The test export has _hel_split=test and is marked rfs2_training_allowed=false.

## 5. Append to the existing RFS2 dataset

Run the appender against the current latest dataset revision:

~~~powershell
$Python = ".\.venv-hel311\Scripts\python.exe"
& $Python -u -m experiments.HEL_FRACTAL_INSTRUCT_APPEND_SAMSUM_RFS2 --parent-revision latest
~~~

The appender:

1. Verifies the JSONL export against the downloader manifest.
2. Reads the parent RFS2 dataset through the native HEL loader.
3. Preserves every existing token, record offset, target range, split ID, source index and source-line value.
4. Appends SAMSum-RU as the newest source, retaining official train/validation membership except rows removed by exact prompt/duplicate guards.
5. Removes any serialized prompt already present in any parent source, regardless of split, and removes new train prompts that collide with the new official validation prompts.
6. Rejects any row marked _hel_split=test.
7. Keeps the official test export outside RFS2.
8. Writes a new immutable dataset-vNNNNNN revision whose parent is the previous dataset revision.

The task instruction is inferred from the existing DialogSum summary instruction. The appender prints the selected instruction and the actual retained/removed row counts. If it reports built-in-safe-default as the instruction source, review the printed prompt before starting training; the appender also supports an explicit --instruction override.

The appended global information profile is marked partial because the previous RFS2 profile does not store the underlying trigram sketch required to recompute a true cross-source union. This closes the **adaptive** capacity planner: it must not infer a growth budget from incomplete information. A separately budgeted `fixed` experiment is still available because its candidate count is explicitly supplied by the operator and every candidate must pass the same held-out quality, strata, provenance and resource gates. This campaign permits exactly one such candidate; it does not weaken the acceptance threshold.

## 6. Measure the pre-training baseline

Before changing model weights, evaluate the current latest checkpoint on a deterministic 64-example sample from the external official test split:

~~~powershell
$Python = ".\.venv-hel311\Scripts\python.exe"
& $Python -u -m experiments.HEL_FRACTAL_INSTRUCT_EVALUATE_SAMSUM_RU --revision latest --dataset-revision latest --max-examples 64 --max-new-bytes 768 --device cuda
~~~

The evaluator verifies the external test JSONL SHA-256, insists every row is marked test, checks that the test prompts do not occur in the selected RFS2 dataset, and uses the exact task instruction saved in the dataset metadata. Generation is training-anchored and follows the checkpoint's saved precision policy. The default temperature=0 means greedy decoding, with the same deterministic sample after the run.

It writes timestamped prediction JSONL and a report containing ROUGE-1/2/L F1, EOS rate, generated lengths, checkpoint revision and leakage audit. The local ROUGE implementation is a reproducible comparison proxy, not a human quality rating.

## 7. Run one bounded adaptation pass

Continue from the current latest model checkpoint, preserve its AdamW/RNG lineage, and transition to the newly appended dataset:

~~~powershell
$Python = ".\.venv-hel311\Scripts\python.exe"
& $Python -u -m experiments.HEL_FRACTAL_INSTRUCT_TRAIN_RFS2 --config ".\experiments\HEL_FRACTAL_INSTRUCT_GTX1650.json" --resume --allow-dataset-transition --dataset-revision latest --dataset-transition-epochs 1 --dataset-transition-replay-ratio 0.15 --growth-policy fixed --growth-rounds 1 --growth-data-policy full-corpus --growth-backbone-unfreeze-blocks 0 --device cuda --no-amp
~~~

The base adaptation curriculum consists of:

- 100% of all SAMSum-RU train target windows (one complete pass).
- A deterministic source/answer-length-stratified 15% replay sample from the combined prior-source windows, measured relative to the SAMSum-RU primary-window count.
- Full held-out validation on the composite dataset, including SAMSum-RU official validation and the preserved prior validation sets.

The 15% replay setting is a guard against catastrophic forgetting, not a claim that the model sees exactly 15% of all historical data. The training log prints the exact per-source/window counts.

After the base adaptation and complete validation, the trainer makes exactly one fixed growth proposal. The candidate uses `full-corpus`: every active curriculum window is covered once, with the configured deterministic stratified replay of hard records added as extra exposure. `--growth-backbone-unfreeze-blocks 0` keeps all previously published HEL fractal blocks frozen; the candidate comprises the new native fractal block plus the output normalization/head needed for the expanded width. It is still the same HEL architecture, not a generic Transformer layer. The candidate must beat the unchanged `min_growth_improvement` threshold and pass full validation, all existing strata, regression and resource gates. On rejection the model returns to the previous active architecture and records the negative result in RFS2; on acceptance the new fractal block becomes part of a new immutable model revision.

The partial profile remains a reason not to use `adaptive`; the explicit `fixed` budget of one candidate does not depend on adaptive profile inference. AMP remains disabled to match the current FP32 checkpoint policy and the established GTX1650 setup. The trainer prints `[HEL RUN PLAN]` before training; verify it reports `dataset_changed=true`, newest source `samsum_ru`, `growth_policy=fixed`, `growth_rounds=1`, `growth_data_policy=full-corpus`, and `growth_backbone_unfreeze_blocks=0` before accepting the run as this campaign.

## 8. Measure the adapted checkpoint on the same held-out sample

After training completes, run exactly the same evaluation command again. It will select the new checkpoint with --revision latest and create new timestamped outputs:

~~~powershell
$Python = ".\.venv-hel311\Scripts\python.exe"
& $Python -u -m experiments.HEL_FRACTAL_INSTRUCT_EVALUATE_SAMSUM_RU --revision latest --dataset-revision latest --max-examples 64 --max-new-bytes 768 --device cuda
~~~

Compare pre/post ROUGE-1/2/L, EOS rate, average generated bytes and the actual saved predictions. Consider the adaptation useful only if it improves held-out generation without materially damaging prior-source validation. A lower teacher-forced loss alone is not sufficient.

## 9. Recovery and immutability

- Do not delete the previous RFS2 dataset or model revisions.
- If the training run is interrupted, use the normal HEL RFS2 resume procedure from the latest published checkpoint. Do not start a second trainer against the same model store.
- The append operation creates a new immutable dataset revision; it does not overwrite the parent.
- The training transition creates new model revisions; it does not overwrite the pre-transition model.
- The aggregate best checkpoint can still point to an earlier revision. Use latest for direct pre/post campaign comparison; do not assume best means “most recently trained”.
