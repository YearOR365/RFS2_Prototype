# HEL fused INT4 runtime integration (SM75)

This branch adds an opt-in-safe integration path for the standalone CUDA
operator into core/mistral/int4_runtime.py.

## What it does

- Loads the already-built hel_rfs2_groupwise_int4_sm75.pyd from PyTorch's
  extension cache. It does not invoke MSVC or compile during chat startup.
- Routes supported CUDA FP16/FP32 forward calls on compute capability 7.5
  through the fused packed-INT4 operator.
- Flattens arbitrary leading input dimensions to [tokens, in_features],
  invokes the extension, then restores the original leading shape.
- Keeps the existing dequantize + F.linear path as the fallback for CPU,
  BF16, other GPU architectures, a missing extension, or a disabled flag.
- Leaves the existing custom-autograd backward implementation unchanged.
  The fused kernel is forward-only and is not used as a training backward.

## Apply to the local project

The user's local prototype folder is hel_int4_cuda_sm75 at project root.
Copy these three files from this folder in the branch into that local folder:

- hel_int4_cuda_backend.py
- apply_hel_int4_runtime.py
- verify_hel_int4_runtime_integration.py
- benchmark_hel_int4_all_projections.py

Then, from the project root, run:

    .venv\Scripts\python.exe .\hel_int4_cuda_sm75\apply_hel_int4_runtime.py

The installer creates a timestamped backup under backups/, writes
core/mistral/hel_int4_cuda_backend.py, and makes a narrow, idempotent patch
to the forward method in core/mistral/int4_runtime.py. It never changes
vendor/RFS2_Prototype.

## Verify against actual archive weights

Run:

    .venv\Scripts\python.exe .\hel_int4_cuda_sm75\verify_hel_int4_runtime_integration.py

The verifier loads real q_proj, gate_proj and down_proj matrices from
models/rfs2/ministral-3b-int4.rfs2, compares the integrated module output
against the existing dequantize + F.linear reference, and checks that the
unchanged input-gradient backward path still works.

The backend is deliberately disabled by default until the real-weight verifier
passes. The verifier forces it on for its own process. After it passes, enable
it in the chat launch environment with:

    $env:RFS2_USE_FUSED_INT4 = "1"

To disable it again, set:

    $env:RFS2_USE_FUSED_INT4 = "0"

## Important limits

- Real-weight projection parity and full-model generation throughput have
  been measured on the target GTX 1650. The validated Vec8 decode + Vec8 Tile8
  prefill result for a 53-token prompt and 32 generated tokens is recorded
  below and in END_TO_END_AB_RESULTS.md.
- The initial operator uses one CUDA block per output row/token and is not a
  tuned production GEMV/GEMM for every prompt length.
- Forward is fused; backward still uses the original dequantized weight path.
- Do not claim a model-level speedup until a real chat generation benchmark
  has been run with the operator enabled and disabled on the same prompt.


## Benchmark every INT4 projection

After the real-weight verifier passes, run the full projection benchmark:

    .venv\Scripts\python.exe .\hel_int4_cuda_sm75\benchmark_hel_int4_all_projections.py

It checks and times every 2-D quantized weight under model.layers for one-token
decode and 15-token prefill. The CSV is written under reports/. These are
projection-only measurements; retain a separate end-to-end chat benchmark
for model tokens/second.

## End-to-end generation A/B benchmark

The local application-level benchmark is provided as
\`benchmark_hel_int4_end_to_end.py\`. Copy it into the user's project-root
\`hel_int4_cuda_sm75\` directory (beside the other local experiment scripts),
then run from the project root:

\`\`\`powershell
.venv\Scripts\python.exe .\hel_int4_cuda_sm75\benchmark_hel_int4_end_to_end.py --tokens 32 --repeats 2
\`\`\`

It imports the application's own \`chat.py\` configuration, prompt formatter,
RFS2 model loader, LoRA adapter and text generator. The RFS2 archive and adapter
are loaded once; A/B trials share the same model instance, alternate order,
reset KV cache before each trial, and use identical prompt and fixed output
length. EOS is masked only inside the benchmark loop to ensure every trial
generates the requested token count; normal chat behavior is not modified.

The script toggles \`RFS2_USE_FUSED_INT4\` between 0 and 1 inside the same
process. It counts successful fused-operator calls and rejects a fused trial
that silently falls back, as well as a baseline trial that accidentally uses
the fused path. It reports prefill time, decode time, generation tok/s,
end-to-end tok/s, peak VRAM, and writes a CSV under \`reports/\`.

Defaults: 32 generated tokens, two measured repeats per mode, four warmup
tokens, greedy decoding (\`temperature=0\`). Warmups are excluded from the
reported medians. This is an application-level benchmark, not a projection-only
microbenchmark.

## Experimental vectorized single-token decode kernel

A new candidate kernel, \`hel_int4_linear_decode_vec8_kernel\`, has been added for
FP16 decode on SM75. Each thread handles eight consecutive signed INT4 values
from one aligned 32-bit packed-weight load, reuses one group scale across those
eight values, and loads eight FP16 activations as one aligned 16-byte vector.
The candidate is selected only when \`tokens == 1\`, \`group_size == 128\`,
\`in_features\` is divisible by 2048, and the input is FP16. All other decode
shapes/dtypes retain the previous kernel. The four-token tiled prefill path is
unchanged.

The Vec8 decode path has been compiled and validated on the target GTX 1650
with synthetic parity, all 98 real INT4 projection matrices, and the
application-level A/B benchmark. Keep the feature flag opt-in; repeat these
checks after any kernel or runtime change:

1. \`test_hel_int4_cuda.py\` — compile and synthetic parity/timing checks.
2. \`benchmark_hel_int4_all_projections.py\` — validate parity and timing for all
   98 real INT4 projection matrices.
3. \`benchmark_hel_int4_end_to_end.py --tokens 32 --repeats 2\` — compare the
   full model with a fixed token count and assert that the fused path actually
   ran.

If any stage fails, do not use the rebuilt extension for normal chat. The
previous source is backed up by the provided rebuild command; the runtime
feature flag default remains off.

### Rebuild and validate on Windows

Run from the **x64 Native Tools Command Prompt for VS 2022** so `cl.exe` is already configured:

```cmd
set "CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
set "CUDA_PATH=%CUDA_HOME%"
set "PATH=%CUDA_HOME%\bin;%PATH%"
set "TORCH_CUDA_ARCH_LIST=7.5"
set "MAX_JOBS=2"
cd /d C:\Users\Admin\Desktop\RFS2_AI

powershell -NoProfile -Command "Invoke-WebRequest -UseBasicParsing 'https://raw.githubusercontent.com/YearOR365/RFS2_Prototype/hel/int4-cuda-runtime-integration/experiments/hel_int4_cuda_sm75/hel_int4_kernel.cu' -OutFile 'hel_int4_cuda_sm75\hel_int4_kernel.cu'"
.venv\Scripts\python.exe .\hel_int4_cuda_sm75\test_hel_int4_cuda.py
.venv\Scripts\python.exe .\hel_int4_cuda_sm75\benchmark_hel_int4_all_projections.py
.venv\Scripts\python.exe .\hel_int4_cuda_sm75\benchmark_hel_int4_end_to_end.py --tokens 32 --repeats 2
```

The three commands must pass in order. The first rebuilds the cached extension; the next two verify all real weights and the full model. Do not launch normal chat with the candidate until those checks pass.

## Experimental Vec8 Tile8 prefill dispatch

The real-weight prefill A/B benchmark compared the legacy scalar Tile4 path
against vectorized INT4 Tile4 and Tile8. The submitted CSV showed Tile8 ahead
of Tile4 for nearly all tested projections at both 15 and 53 input tokens,
with cosine similarity approximately 1 and relative RMSE generally around
1e-5. These are per-projection measurements, not whole-model throughput.

The runtime dispatch now selects `hel_int4_linear_prefill_vec8_kernel<T, 8>`
for multi-token forward calls only when all of the following hold:

- CUDA device is SM75 (enforced by the Python backend);
- input dtype is FP16;
- RFS2 group size is 128;
- input width is divisible by 2048.

The one-token Vec8 decode path is unchanged. Unsupported prefill shapes and
dtypes continue to use the established scalar four-token prefill kernel.
The feature remains opt-in through `RFS2_USE_FUSED_INT4=1`; the default stays
disabled. Backward is unchanged.

This dispatch has now passed the target-GPU validation sequence: synthetic
kernel parity, all 98 real projection matrices, and the full-model
application-level A/B benchmark. The 53-token / 32-generated-token result was:

- Median prefill: 2.369 s baseline -> 0.634 s fused (**3.74x**).
- Median decode throughput: 0.775 -> 21.607 tokens/s (**27.87x**).
- Median full run: 43.642 s -> 2.115 s (**20.64x**).
- Fused-call counter: 3234 per run (33 model forwards x 98 projections).
- Peak allocated VRAM: 2198 MB baseline -> 2086 MB fused.

These are measured full-model values, not sums of projection microbenchmarks.
The RFS2_USE_FUSED_INT4 default remains disabled; the candidate is opt-in.


The validation sequence above has passed for the current kernel/runtime
revision. After changing CUDA source, dispatch conditions or runtime
integration, rebuild and rerun all three checks before accepting the change.
The feature remains opt-in and the runtime default remains disabled. Keep the
source backup; report full-model timings separately from projection-only
ratios.

## Prefill-only context scaling sweep

After the Vec8 Tile8 runtime dispatch has passed the target-GPU checks, use
\`benchmark_hel_int4_prefill_context_sweep.py\` to measure how the full-model
prefill scales at 128, 256, 512 and 1024 tokens. The model, RFS2 archive and
LoRA adapter are loaded once. Each input is an exact-length prefix of the same
tokenized chat prompt; baseline and fused trials share the same model instance,
reset the KV cache before each run, and alternate execution order.

The benchmark measures prefill only (there is no token generation or dialogue
quality test). It reports prefill latency, tokens/second, peak VRAM, and
full-model logits parity. It requires exactly 98 successful fused INT4 calls
per fused prefill and rejects silent fallback. Results are written to
\`reports/hel_int4_prefill_context_sweep_*.csv\`. If a longer context fails,
the completed measurements are still saved as a partial CSV.

Run from the project root:

\`\`\`powershell
.venv\\Scripts\\python.exe .\\hel_int4_cuda_sm75\\benchmark_hel_int4_prefill_context_sweep.py --lengths 128 256 512 1024 --repeats 2 --warmup 1
\`\`\`

For a safer first pass on a memory-constrained GPU, run
\`--lengths 128 256 512\` and then add 1024 separately.


### Target-GPU result — prefill context sweep

The user ran the context sweep on the GTX 1650 / SM75 with two measured
repeats per mode and one warmup. The same model/adapter instance was used for
all trials. Each fused prefill made exactly 98 successful INT4 calls; baseline
made zero. Full-model logits remained close:

- 128 tokens: cosine 0.99999690, relative RMSE 0.001140.
- 256 tokens: cosine 0.99999702, relative RMSE 0.000972.
- 512 tokens: cosine 0.99999756, relative RMSE 0.000908.
- 1024 tokens: cosine 0.99999690, relative RMSE 0.001724.

| Context | Baseline median | Fused median | Speedup | Fused prefill rate |
|---:|---:|---:|---:|---:|
| 128 | 3.481 s | 1.443 s | **2.41x** | 88.7 tok/s |
| 256 | 6.230 s | 2.926 s | **2.13x** | 87.5 tok/s |
| 512 | 10.489 s | 5.943 s | **1.76x** | 86.2 tok/s |
| 1024 | 20.243 s | 12.315 s | **1.64x** | 83.2 tok/s |

The relative speedup decreases as context grows, while the absolute time saved
increases from 2.04 s at 128 tokens to 7.93 s at 1024 tokens. This suggests
that non-projection work and/or longer-context behavior increasingly limits
the full-model prefill; it does not by itself identify the remaining bottleneck.
At 1024 tokens, peak allocated VRAM was 2656.95 MB in both modes, so the fused
path no longer reduced the measured peak allocation at that context length.

These are two-repeat, user-supplied local measurements, not CI results.
The candidate remains opt-in. See
\`PREFILL_CONTEXT_SWEEP_RESULTS.md\` for all raw rows and calculation details.

## Experimental Vec8 Tile16 prefill candidate (benchmark-only)

A Tile16 launch variant is now available through the standalone CUDA extension
for controlled projection-only A/B testing. It reuses the same Vec8 INT4
weight decode and increases the token tile from 8 to 16. The normal runtime
dispatch is intentionally unchanged and continues to use validated Tile8.
Do not edit the runtime dispatch or enable Tile16 in chat based only on this
microbenchmark.

The benchmark compares legacy scalar, Vec8 Tile4, Vec8 Tile8 and Vec8 Tile16
on all 98 real RFS2 projection matrices, validates each candidate against the
legacy output, and reports aggregate CUDA-event time by context length. The
default lengths are 128, 256, 512 and 1024 tokens, with two measured repeats.

Run from an x64 Native Tools Command Prompt for VS 2022, at the project root:

\`\`\`cmd
set "CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
set "CUDA_PATH=%CUDA_HOME%"
set "PATH=%CUDA_HOME%\bin;%PATH%"
set "TORCH_CUDA_ARCH_LIST=7.5"
set "MAX_JOBS=2"
set "PYTHONPATH=%CD%\vendor\RFS2_Prototype;%CD%"
.venv\Scripts\python.exe .\hel_int4_cuda_sm75\test_hel_int4_cuda.py
.venv\Scripts\python.exe .\hel_int4_cuda_sm75\benchmark_hel_int4_prefill_tile16.py --tokens 128 256 512 1024 --warmup 1 --repeats 2
\`\`\`

The first command rebuilds the extension from the current \`hel_int4_ext.cpp\`
and \`hel_int4_kernel.cu\`. First run a short preflight (for example,
\`--limit 8\`) to catch compile, parity or resource issues; then run the full
98-matrix sweep without \`--limit\`. The CSV is written to
\`reports/hel_int4_prefill_tile16_ab_*.csv\`. If the preflight fails, stop and
keep Tile8 unchanged. Tile16 is only a candidate; a full-model context sweep
is warranted only if Tile16 reliably beats Tile8 across the real matrices and
contexts without unacceptable resource use.

## Calibrated adaptive dispatch: fused INT4 vs dequantize + GEMM

The runtime now has an opt-in shape-aware decision layer. It uses the existing
safe fallback boundary: returning \`None\` from
\`try_fused_int4_linear\` leaves the original dequantize + \`F.linear\` path
untouched. No model code, CUDA kernel, KV cache or backward implementation is
changed by this selector.

The offline calibration tool,
\`benchmark_hel_int4_dispatch_calibration.py\`, compares the exact two
alternatives on all 98 real RFS2 matrices:

- baseline: RFS2 packed INT4 -> existing \`_dequantize_packed\` -> PyTorch
  \`F.linear\`, using a model-like \`[1, M, K]\` input;
- fused: the current integrated Vec8 INT4 operator on the same input.

It tests M=128, 256, 512, 1024, 2048, 4096 and 8192 by default, measures
wall-clock latency and temporary allocation peaks, checks numerical parity,
and writes a raw CSV plus
\`reports/hel_int4_dispatch_profile_sm75.json\`. OOM at a larger M is recorded;
that point and larger points for the affected matrix are omitted from a
complete profile bucket. A diagnostic \`--limit\` run never writes a usable
profile.

The runtime only enables profile-based selection when explicitly requested:

\`\`\`powershell
$env:RFS2_USE_FUSED_INT4 = "1"
$env:RFS2_INT4_DISPATCH = "auto"
$env:RFS2_INT4_DISPATCH_LOG = "1"
\`\`\`

Decision rules:

1. Calibration is grouped by exact \`(K, N, group_size)\` and aggregates all
   matrices with that shape, so the runtime does not need layer-name metadata.
2. Between measured M points, timings are linearly interpolated. Baseline GEMM
   is selected only when its aggregate latency is at least 3% lower than fused.
3. A baseline selection must also pass a live VRAM guard: available memory must
   exceed 1.25 x the measured baseline temporary allocation plus a 256 MB
   reserve. If not, the runtime uses fused INT4.
4. Decode (M=1), unsupported dtype/shape, missing profile, incompatible GPU /
   PyTorch / CUDA build, uncalibrated matrix shapes, and M outside the measured
   interval all retain the existing fused path when enabled. The generated
   profile also caps baseline decisions at \`runtime_validated_max_tokens=1024\`
   by default, even though projection-only measurements extend to 8192. Raise
   that cap only after a full-model A/B run validates the larger M values.
   There is no extrapolation to 16K or 128K from short-context data.

Other modes are available for controlled testing:
\`RFS2_INT4_DISPATCH=fused\` preserves the previous behavior;
\`RFS2_INT4_DISPATCH=baseline\` forces the old fallback (debug/testing only).
The global fused feature remains disabled by default through
\`RFS2_USE_FUSED_INT4=0\`.

### Calibrate on the target GTX 1650

The current extension already contains the validated fused operator, so this
calibration does not need to rebuild CUDA. Copy the new backend into
\`core/mistral/hel_int4_cuda_backend.py\` and the benchmark into the local
project-root \`hel_int4_cuda_sm75\` folder. Run from the project root with the
same Python environment used for chat:

\`\`\`cmd
.venv\Scripts\python.exe .\hel_int4_cuda_sm75\benchmark_hel_int4_dispatch_calibration.py --limit 8 --tokens 128 512 1024 2048 --warmup 1 --repeats 2
.venv\Scripts\python.exe .\hel_int4_cuda_sm75\benchmark_hel_int4_dispatch_calibration.py --tokens 128 256 512 1024 2048 4096 8192 --warmup 1 --repeats 2
\`\`\`

The first command is a smoke test and does not create a profile. The second
must test all 98 matrices and writes the profile. The convenience runner
\`RUN_HEL_ADAPTIVE_DISPATCH_CALIBRATION.bat\` downloads the backend and scripts,
runs the smoke/full calibration, then performs a full-model prefill A/B with
\`--dispatch auto\` and checks the mixed fused/GEMM call accounting.

For a manual full-model adaptive validation after calibration:

\`\`\`powershell
$env:RFS2_USE_FUSED_INT4 = "1"
$env:RFS2_INT4_DISPATCH = "auto"
$env:RFS2_INT4_DISPATCH_LOG = "1"
.venv\Scripts\python.exe .\hel_int4_cuda_sm75\benchmark_hel_int4_prefill_context_sweep.py --lengths 128 256 512 1024 --dispatch auto --repeats 2 --warmup 1
\`\`\`

Inspect the CSV and JSON before enabling auto mode in normal chat. Restart the
chat process after creating/updating the profile; the backend loads it once
per process. The validation sweep checks that all 98 projections were handled
by either fused INT4 or the original dequantize + GEMM path, and compares the
full-model prefill logits against baseline.

This is an initial static calibration, not an online autotuner. It uses
full-model-safe fallback semantics but does not claim that projection-only
timings equal end-to-end prefill speed. Validate a generated profile with a
full-model A/B context sweep before making auto mode the normal default.
