# HEL RFS2 INT4 prefill context sweep

## Test setup

- GPU: NVIDIA GTX 1650, compute capability SM75, 4 GB.
- Model: RFS2 Хель 3B / Ministral 3B, existing groupwise INT4 archive and SFT LoRA adapter.
- Scope: one model prefill only. No decode loop and no dialogue-quality test.
- Context lengths: 128, 256, 512 and 1024 tokens.
- A/B method: one loaded model and adapter, one process, KV cache reset before every prefill, alternating baseline/fused order.
- Repeats: two measured runs per mode and context length; one warmup per mode/context was excluded.
- Fused-path guard: each fused prefill made exactly 98 successful fused linear calls; baseline made zero.
- The input at each length was an exact-length prefix of the same tokenized prompt.
- Metrics below are based on user-provided local output. They have not been independently reproduced by CI.

## Median results

| Prompt tokens | Baseline prefill | Fused prefill | Speedup | Baseline tok/s | Fused tok/s | Peak VRAM baseline | Peak VRAM fused |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 3.48072 s | 1.44346 s | **2.41x** | 36.77 | 88.68 | 2208.67 MB | 2102.79 MB |
| 256 | 6.22990 s | 2.92607 s | **2.13x** | 41.09 | 87.49 | 2222.67 MB | 2126.80 MB |
| 512 | 10.48891 s | 5.94301 s | **1.76x** | 48.81 | 86.15 | 2255.29 MB | 2217.29 MB |
| 1024 | 20.24339 s | 12.31501 s | **1.64x** | 50.58 | 83.15 | 2656.95 MB | 2656.95 MB |

## Numerical validation

The benchmark compared full-model prefill logits from baseline and fused paths.

| Prompt tokens | Max absolute difference | RMSE | Relative RMSE | Cosine similarity |
|---:|---:|---:|---:|---:|
| 128 | 0.0126953 | 0.00261003 | 0.00114043 | 0.99999690 |
| 256 | 0.0136719 | 0.00304760 | 0.00097200 | 0.99999702 |
| 512 | 0.0107422 | 0.00232085 | 0.00090814 | 0.99999756 |
| 1024 | 0.0156250 | 0.00462844 | 0.00172421 | 0.99999690 |

All reported fused trials had 98 calls. The numerical metrics are consistent
between the two repeats for each context because the same input and deterministic
forward path were used.

## Raw measurements

\`\`\`csv
prompt_tokens,repeat,mode,prefill_seconds,prefill_tokens_per_second,fused_linear_calls,peak_gpu_mb,max_abs,rmse,relative_rmse,cosine
128,1,baseline,3.4728581000017584,36.85725022854668,0,2208.6650390625,0.0126953125,0.002610026393085718,0.00114043106651887,0.9999969005584717
128,1,fused,1.4413892999982636,88.80321228980553,98,2102.7939453125,0.0126953125,0.002610026393085718,0.00114043106651887,0.9999969005584717
128,2,baseline,3.488586399998894,36.691079229122884,0,2208.6650390625,0.0126953125,0.002610026393085718,0.00114043106651887,0.9999969005584717
128,2,fused,1.445533300000534,88.54863461115197,98,2102.7939453125,0.0126953125,0.002610026393085718,0.00114043106651887,0.9999969005584717
256,1,baseline,6.2149415999992925,41.19105479607872,0,2222.666015625,0.013671875,0.0030475978273898363,0.0009720003262024069,0.9999970197677612
256,1,fused,2.9295114999986254,87.3865830532224,98,2126.798828125,0.013671875,0.0030475978273898363,0.0009720003262024069,0.9999970197677612
256,2,baseline,6.244865299999219,40.99367843851364,0,2222.666015625,0.013671875,0.0030475978273898363,0.0009720003262024069,0.9999970197677612
256,2,fused,2.9226372000011906,87.59212398990053,98,2126.798828125,0.013671875,0.0030475978273898363,0.0009720003262024069,0.9999970197677612
512,1,baseline,10.489382100000512,48.8112641067747,0,2255.29296875,0.0107421875,0.002320854924619198,0.0009081365516764948,0.9999975562095642
512,1,fused,5.9269282999994175,86.3853878576615,98,2217.29296875,0.0107421875,0.002320854924619198,0.0009081365516764948,0.9999975562095642
512,2,baseline,10.488447399999131,48.81561402501217,0,2255.29296875,0.0107421875,0.002320854924619198,0.0009081365516764948,0.9999975562095642
512,2,fused,5.959086700000626,85.91920637770654,98,2217.29296875,0.0107421875,0.002320854924619198,0.0009081365516764948,0.9999975562095642
1024,1,baseline,20.217195899997023,50.64995190555337,0,2656.953125,0.015625,0.004628435242921114,0.0017242128716930714,0.9999969005584717
1024,1,fused,12.33879330000127,82.99028722686315,98,2656.953125,0.015625,0.004628435242921114,0.0017242128716930714,0.9999969005584717
1024,2,baseline,20.269594000001234,50.51901878251422,0,2656.953125,0.015625,0.004628435242921114,0.0017242128716930714,0.9999969005584717
1024,2,fused,12.29123350000009,83.31141052685986,98,2656.953125,0.015625,0.004628435242921114,0.0017242128716930714,0.9999969005584717
\`\`\`

## Interpretation

1. Vec8 Tile8 prefill improves full-model prefill at every tested context length.
2. The speedup declines from 2.41x at 128 tokens to 1.64x at 1024 tokens.
3. Absolute time saved increases with context length: approximately 2.04 s,
   3.30 s, 4.55 s and 7.93 s respectively.
4. Fused throughput remains in a relatively narrow band (about 83-89 input
   tokens/s) over the tested range. This is a more useful scaling observation
   than the ratio alone.
5. Peak allocated memory savings shrink with context length and disappear at
   1024 tokens (both modes report 2656.95 MB). The 1024-token run therefore has
   less measured memory headroom than shorter contexts.
6. The growing non-fused share of total prefill time suggests that a larger
   projection tile may have diminishing full-model returns unless the next
   experiment demonstrates otherwise. The sweep alone does not isolate
   attention, KV-cache, LoRA, framework or kernel launch costs.

## Next experiment

Keep the validated Tile8 path as the reference. Evaluate a separate Tile16
candidate in the projection-only benchmark first (real 98 matrices, FP16,
group_size=128; use contexts 128/256/512/1024). Do not change runtime dispatch
or replace Tile8 by default based only on theoretical occupancy. Promote Tile16
to a full-model context sweep only if it beats Tile8 consistently, passes
numerical parity, and does not cause unacceptable VRAM growth or regressions.
The feature flag stays opt-in.
