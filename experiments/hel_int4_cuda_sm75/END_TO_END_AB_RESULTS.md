# HEL RFS2 INT4 end-to-end A/B benchmark

**Result: fixed-length end-to-end generation is 8.41x faster with the fused SM75 INT4 path.**

## Test setup

- GPU: NVIDIA GTX 1650, compute capability SM75.
- Application: RFS2 Хель 3B, using the existing RFS2 groupwise INT4 archive and the existing SFT LoRA adapter.
- Prompt: same 53-token formatted prompt in every trial.
- Output: exactly 32 generated tokens per trial; EOS is masked only inside the benchmark loop to keep work identical.
- A/B method: one loaded model and adapter, one Python process, KV cache reset between trials, alternating measured order.
- Decode: greedy sampling (`temperature=0`).
- Warmup: four tokens in each mode, excluded from measured results.
- Repeats: two per mode.
- Fused-path guard: baseline had 0 successful fused calls; each fused trial had 3,234 successful fused linear calls. 3,234 = 33 model forwards (one prompt prefill + 32 decode forwards) × 98 quantized projection matrices.

## Raw measurements

| Mode | Repeat | Prompt tokens | Output tokens | Prefill (s) | Generation (s) | Total (s) | Generation tok/s | End-to-end tok/s | Fused calls | Peak GPU MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 1 | 53 | 32 | 2.36196 | 41.31153 | 43.67349 | 0.77460 | 0.73271 | 0 | 2197.79 |
| fused | 1 | 53 | 32 | 1.77433 | 3.41236 | 5.18669 | 9.37767 | 6.16964 | 3234 | 2086.06 |
| fused | 2 | 53 | 32 | 1.78866 | 3.43573 | 5.22439 | 9.31388 | 6.12511 | 3234 | 2086.06 |
| baseline | 2 | 53 | 32 | 2.40089 | 41.53265 | 43.93353 | 0.77048 | 0.72837 | 0 | 2197.79 |

## Median results

| Metric | Baseline | Fused | Improvement |
|---|---:|---:|---:|
| Prefill | 2.38142 s | 1.78149 s | 1.34x |
| Generation | 41.42209 s | 3.42405 s | 12.10x faster |
| Total | 43.80351 s | 5.20554 s | **8.41x faster** |
| Generation throughput | 0.77253 tok/s | 9.34567 tok/s | 12.10x |
| End-to-end throughput | 0.73054 tok/s | 6.14730 tok/s | **8.41x** |

Peak allocated GPU memory was 2,197.79 MB for baseline and 2,086.06 MB for fused in the reported runs (about 111.73 MB / 5.08% lower with fused).

## Interpretation

- The most important gain is autoregressive decode: 12.10x throughput improvement.
- Prefill is 1.34x faster in this end-to-end run. The tiled-kernel projection microbenchmark showed larger per-projection prefill gains, but these do not translate one-to-one into full model prefill because other runtime work remains.
- Total wall-clock time for the fixed 53-token prompt and 32-token continuation fell from 43.80 seconds to 5.21 seconds.
- The baseline/fused timing pairs are stable across the two repetitions, and the fused-call counter confirms the intended operator was actually used rather than silently falling back.

This report records user-provided local benchmark output. It does not claim independent execution by CI or by GitHub. The feature remains opt-in via `RFS2_USE_FUSED_INT4=1`; the default-off behavior is preserved.
