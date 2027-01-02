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

This is an implementation-level and deterministic HEL-shaped checkpoint test. A representative checkpoint trained by the unextended main-branch trainer still needs its own archive-size and logit comparison before the bundle should be treated as a normal production checkpoint option.

The estimated EncodedHelState payload is not the final .rfs2 archive size. For an actual conversion, use output_archive_bytes and whole_archive_compression_ratio from the converter report; these include RFS2 manifest, index, chunks, and DEFLATE framing.

TPRQ only attempts to preserve the decoded HEL parameters within the selected error budget. It does not improve the language model or repair degenerate byte generation.
