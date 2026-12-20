# W16.10-B — результаты полного профилирования старта и Base load

**Дата измерений:** 2026-12-17  
**Ветка:** `rfs2/w16-10-runtime-hardening`  
**Прогон:** `phase_timing_20261217_190357` из `main`  
**Модель:** Pythia-1.4B, Base `step142000`, Target `step143000`  
**Политика декодирования Delta:** `auto`  
**Integrity backend:** GPU chunk SHA-256, chunk 16 KiB  
**Runtime source modifications:** отсутствуют; измерения выполнены opt-in Python overlay.

## 1. Результат запуска

Один warm-up и три измеряемых прогона выполнены успешно. Все отчёты содержат `w16_10_b_phase_timing`, `overlay_installed=true`, `ok=true`.

На каждом measured run:
- integrity: 292/292 параметра; 290 параметров GPU chunk SHA-256, 147 650 чанков, 2 CPU full-SHA fallback;
- Target tensor D2H: 0 bytes;
- Base dependency nodes во время Target switch: 0;
- prefill и decode maximum absolute error: 0.0;
- generated token IDs совпали: `[13, 285, 253, 751]`;
- sidecar cache hit: true.

Regression suite перед экспериментом: 180 tests passed. Это обычные программные regression tests; диалоговые тесты не запускались.

## 2. Медианы трёх warm-cache прогонов

| Метрика | Медиана | Диапазон |
|---|---:|---:|
| Parent subprocess wall | **115.347 s** | 111.002–117.403 s |
| W16.9 outer run wall | 112.666 s | 108.315–114.742 s |
| W16.5 run wall | 111.605 s | 107.322–113.728 s |
| `_build_hf_model` | **52.259 s** | 51.387–53.298 s |
| Runtime reader constructor | 4.171 s | 4.043–4.333 s |
| Runtime footer SHA-256 | **3.996 s** | 3.889–4.152 s |
| Runtime manifest validation | 0.141 s | 0.125–0.142 s |
| Manifest structural residual | 0.133 s | 0.118–0.134 s |
| Reader-open residual after footer + manifest validation | 0.034 s | 0.029–0.039 s |
| Base graph tensor loader | **25.438 s** | 23.845–28.000 s |
| Base GPU layer transfer | 0.550 s | 0.523–0.579 s |
| Base graph load + GPU transfer | **25.987 s** | 24.424–28.523 s |
| Direct Base Safetensors load (legacy report timer) | 5.773 s | 5.683–5.840 s |
| Target version switch | 10.222 s | 10.000–10.811 s |
| Target Delta decode wall | 5.510 s | 5.441–5.556 s |
| Target payload-read subphase | 1.787 s | 1.721–2.435 s |
| Warm sidecar preparation | 0.145 s | 0.139–0.152 s |

`W16.5`, `W16.7`, `W16.8` and `W16.9` wall timers are nested wrappers around the same call chain. They are not independent phases and must not be added. Parent subprocess wall additionally includes interpreter startup/imports and process teardown.

The legacy report field `elapsed_seconds` has median 53.556 s, but it starts after model construction, runtime reader open, schema validation and preflight. It is **not** full startup time. Use `parent_subprocess_wall_seconds` for end-to-end process wall and the overlay stage timers for internal profiling.

## 3. Reader open and archive validation

The graph file is 4,184,279,149 bytes. Runtime reader:
- constructor: 4.171 s median;
- footer SHA-256: 3.996 s median over 4,184,279,117 bytes (file minus 32-byte footer);
- manifest validation: 0.141 s;
- version graph validation: effectively 0 s at this scale;
- node DAG validation: 0.0079 s;
- remaining reader-open time after footer and manifest validation: 0.0335 s.

The W16.9 sidecar reader also parses and validates the manifest with `verify_footer=false`; its manifest validation median is 0.0395 s. This second manifest pass is measurable but is not the main startup bottleneck. The footer SHA pass remains a required trust check and was not disabled.

## 4. Base tensor loading and leaf decode

Median Base graph tensor loader wall: **25.438 s**.

Within this operation:
- 292 parameter tensors loaded;
- 3,196 leaf payload reads;
- 2,428,358,574 encoded leaf bytes requested;
- leaf read/decode inclusive wall: 14.948 s;
- encoded-leaf decode/integrity subphase: 14.032 s;
- inflate timer: 6.009 s;
- inverse-transform timer: 5.463 s;
- leaf SHA-256 timer: 1.341 s;
- leaf CRC32 timer: 1.049 s;
- logical tensor SHA-256 timer: 1.305 s;
- `read_tensor` inclusive wall: 24.949 s;
- `read_region` inclusive wall: 23.640 s.

These values are nested. For example, encoded-leaf decode/integrity is inside leaf read/decode; `read_tensor` and `read_region` include lower-level reads. Do not sum them.

The reported `base_leaf_payload_read_plus_wrapper_overhead_estimate_seconds` median is 0.916 s. This is a subtraction-based estimate of the residual around encoded decode/integrity; it includes seek/read and Python wrapper overhead and is **not** a pure disk-I/O measurement.

For context, graph Base load plus GPU layer transfer is about 4.5x the legacy direct Base Safetensors load timer (25.987 s versus 5.773 s). This is a diagnostic comparison, not an apples-to-apples codec benchmark: the graph route performs recursive leaf SHA-256/CRC32 and complete logical-tensor SHA-256 validation within its load path, and the timers do not represent identical work.

## 5. Target switch remained correct

Across all three runs:
- encoded Target payload: 1,752,466,697 bytes;
- decoded raw Delta: 2,829,295,616 bytes;
- GPU XOR tensors: 290;
- CPU fallback tensors: 2;
- GPU SHA-256 verified tensors: 290;
- verified GPU chunks: 147,650;
- Target data D2H: 0 bytes;
- Base dependency nodes read during Target switch: 0.

The target switch median was 10.222 s. Payload-read time is a subphase of Delta decode wall and must not be added to it.

## 6. Interpretation and next optimization order

### Priority 1 — model construction

`_build_hf_model` costs 52.259 s median, the largest single identified startup operation. The current builder constructs a normal GPT-NeoX model in FP16, which runs the Transformers weight-initialization path. The subsequent Base graph loader overwrites the model parameters before graph-backed inference.

A future isolated experiment should evaluate construction without redundant random initialization (for example, a supported Transformers no-init construction path), while retaining:
- exact parameter names, shapes and FP16 dtypes;
- explicit verification that every expected parameter is overwritten before inference;
- correct initialization and validation of structural buffers and non-parameter state;
- existing Base/Target logits and token parity;
- safe failure if any parameter is left uninitialized.

This is a hypothesis for a separate implementation/proof step, not a change made by W16.10-B.

### Priority 2 — Base leaf decode

The Base load spends a large portion of its wall time inside recursive leaf reads, transforms and integrity verification. A bounded parallel decode experiment may be useful, but it must not naïvely share the reader's mutable seekable file object or cache across threads. Any parallel path needs independent file handles or positional reads, bounded memory, deterministic tensor assembly, and unchanged leaf SHA-256/CRC32 plus whole-tensor SHA-256 guarantees.

### Priority 3 — footer verification

Footer SHA-256 costs about 4 seconds on the 4.18 GB archive. This is visible but smaller than model construction and Base tensor loading. Do not skip or weaken footer verification for a speed result. A future optimization must preserve the same trust boundary and detect stale/changed archives.

Manifest/DAG validation and sidecar manifest parsing are sub-second and should not be the first optimization target.

## 7. Instrumentation caveat and follow-up

The first W16.10-B result correctly captured the legacy `source_reference_load.load_seconds` fields (Base median 5.773 s; Target measured separately in each full report), but the new helper-level `source_reference_loader_wall_seconds` field was null. W16.7 dynamically replaces the W16.5 Safetensors loader with `_tracked_load_safetensors_into_mixed_model`, so the overlay initially wrapped the wrong function object.

After reviewing these results, the W16.10-B harness on this branch was updated to wrap the actual W16.7 tracked loader and report Base and Target reference-load helper samples separately. This follow-up instrumentation change does not change Runtime code and does not invalidate the current run. A future profile run is needed only to populate this additional helper-level timing.

## 8. Source artifacts

The measured output folder is stored on `main`:
`phase_timing_20261217_190357/`

The profiling overlay/runner and this result record remain on `rfs2/w16-10-runtime-hardening`. No branch was merged into `main`.
