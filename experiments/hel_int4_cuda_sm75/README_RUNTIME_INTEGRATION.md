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

- The earlier standalone benchmark was synthetic. This branch adds real-weight
  parity validation, but the actual model generation throughput has not yet
  been measured.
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
