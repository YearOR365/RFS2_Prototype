# HEL TPRQ RFS2 archive bundle — experimental

## Scope

This is an opt-in HEL parameter representation layered on top of the existing RFS2 2.0 container. It does not add a new RFS2 header version, tensor dtype, or generic reader codec.

The archive uses:
- param.<name> F32 tensors for every parameter kept exact;
- a single U8 tensor, normally codec.tprq.payload, for packed TPRQ planes and side tables;
- model.parameter_codec metadata that describes the bundle, payload tensor, exact parameter inventory, tree levels, shapes, and byte offsets;
- the existing state.rng.* U8 tensors for random-generator state.

The base RFS2 writer and reader are unchanged. Only the HEL model loader interprets the optional parameter codec descriptor.

## Conversion

~~~bash
python -m experiments.HEL_FRACTAL_02_TPRQ_RFS2 \
  --source input/model-f32.rfs2 \
  --output output/model-tprq.rfs2 \
  --max-relative-rmse 0.15 \
  --report output/tprq-report.json
~~~

The converter verifies the input archive, encodes the two HEL residual-tree groups where TPRQ is smaller than F32, stores other parameters exactly, writes a temporary RFS2 archive, verifies and reloads it, compares exact parameters/RNG/logits, and only then atomically publishes the destination.

If a residual group is not smaller with descriptors and side tables included, the converter retains that whole group exactly.

## Compatibility

- Archives without model.parameter_codec use the legacy F32 loading path.
- Unknown bundle tags or versions are rejected.
- The decoder checks tree groups/shapes against the live HEL model rather than trusting archive shapes for allocation.
- Segment dtype, shape, byte count, boundaries, overlap, gaps, and trailing data are checked.
- The exact param.* tensor inventory must match exact_parameter_names.
- TPRQ is not a generic quantized parameter codec for arbitrary RFS2 archives.

## Validation

The dedicated workflow HEL TPRQ RFS2 Archive CPU compiles the implementation and runs the full experiments/tests suite. On the first clean branch head it passed:

- 121 tests passed;
- 2 tests skipped;
- the full suite included TPRQ writer/reader round-trip, scalar F32 tensor shape, exact parameter and RNG preservation, wrong-model-shape rejection, and legacy F32 loading.

### Real main-architecture checkpoint

The gated workflow also converted the trained HEL Fractal 0.2 checkpoint from the earlier successful small-corpus run (23,425 parameters, step 1,000, context 128, width 128, center-shared signal enabled). This checkpoint uses the unextended main-branch architecture.

| Metric | F32 source | TPRQ archive |
|---|---:|---:|
| Full RFS2 archive | 111,280 bytes | 67,665 bytes |
| Parameter tensor payload | 93,700 bytes | 46,500 bytes |
| Exact parameter tensors | 93,700 bytes | 28,676 bytes |
| TPRQ U8 payload | — | 17,824 bytes |

The complete archive shrank by **1.645×**; parameter payload shrank by **2.015×**. Only context_node_residuals were quantized. The three bit_node_residuals tensors remained exact as a group. All six context child levels used direct 4-bit planes; the root used 2 bits. Predictive mode was not selected for this checkpoint, so this real result demonstrates adaptive quantization/fallback and archive integration, not a win from parent prediction.

The maximum per-parameter relative L2 error was 10.6734% under the 15% budget. On eight fixed random contexts, relative logit RMSE was 1.2798×10⁻⁵, maximum absolute logit error was 3.0851×10⁻⁴, and top-1 agreement was 100%. Exact parameter tensors and RNG state were preserved bit-for-bit. Both the TPRQ archive and the resumed F32 archive passed RFS2Reader.verify_all().

- F32 source SHA-256: 90b3bbca0eaa799604c9f86aa867d118c93088cc85bea186ca8646cd7e20feaa
- TPRQ RFS2 SHA-256: 8aad66ab31dcf3a9e95f954e56b6c250cf4402b6406d483bfd0c8dc1987448b1
- Resumed F32 latest SHA-256: 8a6957eef819c5562f64161ff677c29601b7fbe54a0ada01f8e97526a7d41f01

The standard main-branch trainer then loaded the TPRQ archive at step 1,000, trained for two steps, and wrote a regular F32 latest checkpoint at step 1,002 (110,510 bytes). The resumed file had no parameter_codec descriptor and loaded through the legacy F32 path. Its one-batch validation readings were 3.7586 and 3.7174 during this smoke test; these tiny-run readings are not a full validation evaluation and should not be used as evidence of improved model quality. Test split was not opened during resume.

The estimated EncodedHelState payload is not the final .rfs2 archive size. Use output_archive_bytes and whole_archive_compression_ratio from the converter report; these include RFS2 manifest, index, chunks, and DEFLATE framing.

TPRQ only attempts to preserve the decoded HEL parameters within the selected error budget. It does not improve the language model or repair degenerate byte generation.
