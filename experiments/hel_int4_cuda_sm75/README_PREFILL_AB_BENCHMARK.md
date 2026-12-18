# Real-weight INT4 prefill A/B benchmark

This experiment adds two forward-only prefill candidates without changing the
normal runtime dispatch:

- legacy scalar kernel with TOKEN_TILE=4 (control);
- vectorized INT4 kernel with eight weights per aligned uint32 load and
  TOKEN_TILE=4;
- the same vectorized kernel with TOKEN_TILE=8.

Each candidate reuses every loaded packed weight and scale across the token rows
in its tile. FP32 accumulation is retained. The experiment is specialized to
the model's FP16, group_size=128, in_features divisible by 2048 matrices.

## Build

From the project root, in an x64 MSVC developer environment:

    .venv\Scripts\python.exe .\hel_int4_cuda_sm75\test_hel_int4_cuda.py

This recompiles the extension from the updated hel_int4_ext.cpp and
hel_int4_kernel.cu sources. The test-only entry points
`linear_prefill_legacy` and `linear_prefill_vec8` are exposed by the extension.

## Compare on all real projection matrices

    .venv\Scripts\python.exe .\hel_int4_cuda_sm75\benchmark_hel_int4_prefill_ab.py

By default, the benchmark checks 15-token and 53-token input sequences for all
98 quantized projection matrices. It compares vec8 tile4 and vec8 tile8
directly against the legacy CUDA prefill kernel on identical FP16 inputs,
checks numerical parity, and records CUDA-event timings in reports/.

For a shorter diagnostic run:

    .venv\Scripts\python.exe .\hel_int4_cuda_sm75\benchmark_hel_int4_prefill_ab.py --limit 6 --tokens 15

The report is projection-only. Do not treat its aggregate ratio as whole-model
prefill speedup. The winning candidate must subsequently be integrated into the
normal dispatch and validated with the fixed-prompt end-to-end benchmark.

## Safety

The regular `linear` entry point continues to use the legacy tiled-prefill
kernel. Decode, including the validated vec8 decode implementation, is
unchanged. The vectorized prefill variants are exposed only for benchmarking
until the target GPU results are reviewed.
