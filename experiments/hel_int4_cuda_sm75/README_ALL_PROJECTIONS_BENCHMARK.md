# All-real INT4 projection benchmark

Place benchmark_hel_int4_all_projections.py in the project-root folder
hel_int4_cuda_sm75.

From the project root:

    .venv\Scripts\python.exe .\hel_int4_cuda_sm75\benchmark_hel_int4_all_projections.py

It checks every 2-D groupwise INT4 matrix under model.layers from the actual
RFS2 archive. For each matrix it compares the integrated fused path with the
original unpack/dequantize + F.linear reference on identical FP16 inputs:
- decode-like single token
- prefill-like 15 tokens

It reports parity and CUDA-event timings, then writes a CSV under reports/.

The sum of per-matrix timings is an aggregate projection-only measure, not
whole-model latency and not tokens/second. A model-level chat comparison is
still required separately with fixed generation settings.


## Prefill kernel revision

The current experimental CUDA kernel now uses a 4-token tile for inputs with
more than one token. One CTA processes one output row across four input tokens,
reusing each decoded INT4 weight and scale across those token rows. Single-token
decode keeps the original one-token kernel. Rebuild the extension after updating
hel_int4_kernel.cu, then rerun this benchmark to measure whether the tiled path
improves prompt processing on the target GTX 1650.
