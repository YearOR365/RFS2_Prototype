# HEL RFS2 INT4 CUDA prototype — SM 7.5

Standalone experimental CUDA extension for the GTX 1650 (Turing, Compute Capability 7.5).

## Safety boundary

This experiment adds files only under \`experiments/hel_int4_cuda_sm75/\`.
It does **not** modify:

- \`core/mistral/int4_runtime.py\`
- the vendor RFS2 package
- the RFS2 model archive
- the trained LoRA adapter
- chat/runtime selection logic

Do not wire this operator into the model until the numerical comparison and
runtime tests have passed on the user's machine.

## Verified storage contract from this repository

The operator follows the current RFS2 implementation in
\`core/mistral/int4_quantizer.py\` and \`core/mistral/int4_runtime.py\`:

- Logical matrix is flattened in row-major order.
- Packed buffer is a flat \`uint8\` tensor.
- The low nibble stores the even flat element; the high nibble stores the odd flat element.
- Nibbles are signed two's-complement INT4. The quantizer emits values in [-7, 7].
- Scales are a flat \`float32\` tensor, one scale per consecutive group of 128 flat elements.
- The final group is padded by the quantizer, and the manifest stores the original shape.
- Dequantization computes signed INT4 × FP32 scale, then casts to the requested compute dtype.

The CUDA kernel indexes the flat buffers with this same layout. It does not
materialize the full dequantized matrix.

## Build and run on Windows

Use **Visual Studio 2022 Developer Command Prompt** (the one where \`where cl\`
finds MSVC 19.36).

Run these commands one at a time:

\`\`\`cmd
set "CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
set "CUDA_PATH=%CUDA_HOME%"
set "PATH=%CUDA_HOME%\bin;%PATH%"
set "TORCH_CUDA_ARCH_LIST=7.5"
set "MAX_JOBS=2"
cd /d C:\Users\Admin\Desktop\RFS2_AI
\`\`\`

Then run:

\`\`\`cmd
.venv\Scripts\python.exe experiments\hel_int4_cuda_sm75\test_hel_int4_cuda.py
\`\`\`

The extension is built into PyTorch's external extension cache. It does not
write generated binaries into the source directory.

## What the test does

1. Checks that PyTorch, CUDA 13.5, MSVC and the GPU are visible.
2. Compiles a real C++/CUDA PyTorch extension for \`sm_75\`.
3. Generates synthetic packed matrices using the RFS2 nibble order and group layout.
4. Compares CUDA output with the repository's existing unpack/dequantize + \`F.linear\` reference.
5. Measures both paths for Ministral-sized q_proj, gate_proj and down_proj, plus an 11-token prefill case.

A successful run ends with:

\`BUILD + NUMERICAL PARITY TESTS PASSED\`

## Important limitations

- This first kernel is a correctness/performance probe, not a tuned production GEMV/GEMM.
- It currently supports one input batch dimension \`[tokens, in_features]\`, FP16 or FP32 input,
  flat packed buffers, and groupwise scales.
- No backward kernel is included. Keep the existing implementation for training.
- The synthetic test validates the storage layout and arithmetic, but does not yet
  load a real RFS2 weight tensor from the user's local model archive.
- CUDA Toolkit 13.5 with PyTorch \`2.15.0+cu132\` is an unverified minor-version combination
  until this build is run locally. Preserve the full compiler output if it fails.
