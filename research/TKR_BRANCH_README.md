# TKR isolated research branch

This branch holds an experimental TKR v1 prototype, its unit tests, real-checkpoint
validation and measurement aggregation. Nothing is merged into `main`.

Source files are packaged at `research/tkr-real-validation-sources.tar.gz`.
The Actions workflow extracts the package into the standard project paths, runs
unit tests, downloads four SHA-256-pinned Safetensors checkpoints, and executes
lossless archive/restore and timing/RSS measurements.

Local unpack:
```bash
tar -xzf research/tkr-real-validation-sources.tar.gz
python -m pytest -q experiments/tests/test_tkr.py
```

The real checkpoint reports are published as the Actions artifact
`tkr-real-checkpoint-validation`. Model weights and generated .tkr archives
are temporary CI files and are not committed.
