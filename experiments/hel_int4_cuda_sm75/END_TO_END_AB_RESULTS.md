# HEL RFS2 INT4 end-to-end A/B benchmark

**Latest result: fixed-length end-to-end generation is 20.64x faster with the Vec8 decode + Vec8 Tile8 prefill path.**

The earlier 8.41x result below is retained as a historical baseline for the first fused revision.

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


## Follow-up result — Vec8 decode + Vec8 Tile8 prefill

This run uses the subsequent CUDA revision that keeps the validated vectorized
single-token decode kernel and dispatches multi-token FP16 prefill to the Vec8
Tile8 kernel for the supported SM75 / group_size=128 / input-width-divisible-by-2048
shape contract. The fused feature remains opt-in; the benchmark toggles it only
inside its own process.

### Test setup

- GPU: NVIDIA GTX 1650, compute capability SM75.
- Prompt: same 53-token formatted prompt.
- Output: exactly 32 generated tokens per trial.
- One loaded model and adapter; KV cache reset between trials; alternating A/B order.
- Greedy decoding; four warmup tokens per mode excluded from measurements.
- Two measured repeats per mode.
- Fused-path guard: 0 calls in baseline and 3,234 successful fused linear calls
  in each fused run (33 model forwards × 98 quantized projections).

### Raw measurements

| Mode | Repeat | Prompt tokens | Output tokens | Prefill (s) | Generation (s) | Total (s) | Generation tok/s | End-to-end tok/s | Fused calls | Peak GPU MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 1 | 53 | 32 | 2.36870 | 41.33660 | 43.70530 | 0.77413 | 0.73218 | 0 | 2197.79 |
| fused | 1 | 53 | 32 | 0.63119 | 1.48678 | 2.11797 | 21.52299 | 15.10883 | 3234 | 2086.06 |
| fused | 2 | 53 | 32 | 0.63597 | 1.47528 | 2.11125 | 21.69073 | 15.15689 | 3234 | 2086.06 |
| baseline | 2 | 53 | 32 | 2.36949 | 41.20985 | 43.57934 | 0.77651 | 0.73429 | 0 | 2197.79 |

### Median results

| Metric | Baseline | Vec8 decode + Tile8 prefill | Improvement |
|---|---:|---:|---:|
| Prefill | 2.36910 s | 0.63358 s | **3.74x faster** |
| Generation | 41.27323 s | 1.48103 s | **27.87x faster** |
| Total | 43.64232 s | 2.11461 s | **20.64x faster** |
| Generation throughput | 0.77532 tok/s | 21.60686 tok/s | **27.87x** |
| End-to-end throughput | 0.73323 tok/s | 15.13286 tok/s | **20.64x** |

Peak allocated GPU memory was 2,197.79 MB for baseline and 2,086.06 MB
for fused (about 111.73 MB / 5.08% lower).

### Interpretation and limits

- Tile8 prefill is now validated in the full model benchmark: the 53-token
  prompt pass fell from 2.369 s to 0.634 s.
- Decode performance was preserved/improved relative to the first fused
  revision; measured generation throughput reached 21.61 tok/s in this run.
- The total fixed-work A/B time fell from 43.64 s to 2.115 s.
- The fused-call counter confirms the operator was active in all expected
  quantized projection calls.
- The result is a two-repeat measurement at a 53-token prompt and 32-token
  output. Longer-context behavior still needs separate measurement.
- These figures were supplied by the user from a local GTX 1650 run and are
  not independently reproduced by CI.

