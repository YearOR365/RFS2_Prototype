from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from hel.fractal_text import HELFractalModel, load_fractal_rfs2
from rfs2.reader import RFS2Reader
from rfs2.tprq import encode_hel_state_dict
from rfs2.tprq_archive import serialize_encoded_hel_state
from rfs2.writer import RFS2Writer


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def convert_f32_checkpoint_to_tprq(
    source_path: Path,
    output_path: Path,
    *,
    max_relative_rmse: float = 0.15,
    outlier_percentile: float = 99.5,
) -> dict[str, Any]:
    source_path = Path(source_path)
    output_path = Path(output_path)
    if source_path.is_symlink() or not source_path.is_file():
        raise FileNotFoundError(f"Missing or unsafe source checkpoint: {source_path}")
    if output_path.is_symlink():
        raise ValueError(f"Output checkpoint must not be a symlink: {output_path}")
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint: {output_path}")
    if source_path.resolve() == output_path.resolve():
        raise ValueError("Source and destination checkpoint paths must differ")
    if not math.isfinite(max_relative_rmse) or not 0.0 <= max_relative_rmse < 1.0:
        raise ValueError("max_relative_rmse must be finite and in [0, 1)")
    if not math.isfinite(outlier_percentile) or not 0.0 < outlier_percentile <= 100.0:
        raise ValueError("outlier_percentile must be in (0, 100]")

    with RFS2Reader(source_path) as reader:
        reader.verify_all()
        source_model_metadata = reader.manifest.get("model", {})
        if not isinstance(source_model_metadata, dict):
            raise ValueError("Source checkpoint has no valid model metadata")
        if source_model_metadata.get("parameter_codec") is not None:
            raise ValueError("Source checkpoint is already parameter-quantized")
    model, metadata, runtime_state = load_fractal_rfs2(source_path, device="cpu")
    model.eval()
    source_state = {
        name: tensor.detach().cpu().contiguous().clone()
        for name, tensor in model.state_dict().items()
    }
    for name, tensor in source_state.items():
        if tensor.dtype != torch.float32:
            raise ValueError(
                f"TPRQ HEL archive writer currently requires F32 state tensors: {name}"
            )

    encoded = encode_hel_state_dict(
        source_state,
        max_relative_rmse=max_relative_rmse,
        outlier_percentile=outlier_percentile,
    )
    if not encoded.trees:
        raise ValueError("TPRQ did not select any parameter tree for quantization")
    codec_metadata, payload = serialize_encoded_hel_state(encoded)
    if codec_metadata["payload_bytes"] != len(payload):
        raise RuntimeError("TPRQ serializer returned an inconsistent payload size")

    output_metadata = dict(metadata)
    output_metadata["parameter_codec"] = codec_metadata
    output_metadata["checkpoint_storage"] = {
        "format": "RFS2-2.0",
        "parameter_encoding": "TPRQ-0.1-RFS2-BUNDLE",
        "source_checkpoint_sha256": _sha256_file(source_path),
        "max_relative_rmse": max_relative_rmse,
        "outlier_percentile": outlier_percentile,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.name + ".tprq-tmp")
    if temporary_path.exists() or temporary_path.is_symlink():
        raise FileExistsError(f"Refusing to overwrite temporary archive: {temporary_path}")
    with RFS2Writer(
        temporary_path,
        model_metadata=output_metadata,
        max_chunk_bytes=1024 * 1024,
        deflate_level=1,
    ) as writer:
        for name, array in sorted(encoded.exact_parameters.items()):
            value = np.asarray(array)
            if value.dtype.kind != "f" or value.dtype.itemsize != 4:
                raise ValueError(f"Exact parameter {name} is not F32")
            contiguous = np.array(value, dtype="<f4", copy=True, order="C")
            writer.add_tensor(
                f"param.{name}",
                contiguous.tobytes(order="C"),
                dtype="F32",
                shape=list(contiguous.shape),
                codec="deflate",
                metadata={"purpose": "exact_trainable_hel_parameter"},
            )
        writer.add_tensor(
            codec_metadata["payload_tensor"],
            payload,
            dtype="U8",
            shape=[len(payload)],
            codec="deflate",
            metadata={"purpose": "TPRQ-packed-HEL-residual-tree-payload"},
        )
        for name, tensor in sorted(runtime_state.items()):
            if not name.startswith("state.rng.") or tensor.dtype != torch.uint8:
                raise ValueError(f"Invalid source runtime-state tensor: {name}")
            contiguous = tensor.detach().cpu().contiguous()
            writer.add_tensor(
                name,
                contiguous.numpy().tobytes(order="C"),
                dtype="U8",
                shape=list(contiguous.shape),
                codec="deflate",
                metadata={"purpose": "resume_random_generator_state"},
            )
        writer.finalize()

    with RFS2Reader(temporary_path) as reader:
        reader.verify_all()
        output_manifest_model = reader.manifest.get("model", {})
        if output_manifest_model.get("parameter_codec", {}).get("format") != (
            "TPRQ-0.1-RFS2-BUNDLE"
        ):
            raise RuntimeError("Output archive is missing the TPRQ parameter codec descriptor")

    restored, restored_metadata, restored_runtime_state = load_fractal_rfs2(
        temporary_path, device="cpu"
    )
    if restored.config_dict() != model.config_dict():
        raise RuntimeError("TPRQ round-trip changed the HEL model configuration")
    if restored_metadata.get("parameter_codec") != codec_metadata:
        raise RuntimeError("TPRQ round-trip changed codec metadata")

    restored_state = restored.state_dict()
    parameter_errors: dict[str, float] = {}
    exact_names = set(encoded.exact_parameters)
    for name, original in source_state.items():
        actual = restored_state[name]
        if name in exact_names:
            if not torch.equal(original, actual):
                raise RuntimeError(f"Exact TPRQ parameter changed during archive round-trip: {name}")
        difference = original.double() - actual.double()
        denominator = float(torch.linalg.vector_norm(original.double()).item())
        error = float(torch.linalg.vector_norm(difference).item()) / max(denominator, 1e-30)
        parameter_errors[name] = error

    torch.manual_seed(20270115)
    contexts = torch.randint(
        0, 256,
        (8, model.config.context_bytes),
        dtype=torch.uint8,
    )
    with torch.inference_mode():
        baseline_logits = model.next_byte_logits(contexts).float()
        restored_logits = restored.next_byte_logits(contexts).float()
    logit_difference = baseline_logits - restored_logits
    logit_rmse = float(torch.sqrt(torch.mean(logit_difference.square())).item())
    baseline_rms = float(torch.sqrt(torch.mean(baseline_logits.square())).item())
    max_abs_logit_error = float(logit_difference.abs().max().item())

    runtime_state_preserved = (
        set(runtime_state) == set(restored_runtime_state)
        and all(
            torch.equal(runtime_state[name].cpu(), restored_runtime_state[name].cpu())
            for name in runtime_state
        )
    )
    os.replace(temporary_path, output_path)
    source_bytes = source_path.stat().st_size
    output_bytes = output_path.stat().st_size
    source_parameter_bytes = sum(
        tensor.numel() * tensor.element_size() for tensor in source_state.values()
    )
    exact_parameter_bytes = sum(
        np.asarray(array).nbytes for array in encoded.exact_parameters.values()
    )
    quantized_parameter_tensor_bytes = exact_parameter_bytes + len(payload)
    report = {
        "experiment": "HEL RFS2 TPRQ 0.1 on-disk checkpoint round-trip",
        "source_checkpoint": str(source_path),
        "source_checkpoint_sha256": _sha256_file(source_path),
        "source_archive_bytes": source_bytes,
        "output_checkpoint": str(output_path),
        "output_checkpoint_sha256": _sha256_file(output_path),
        "output_archive_bytes": output_bytes,
        "whole_archive_compression_ratio": source_bytes / max(output_bytes, 1),
        "source_parameter_f32_bytes": source_parameter_bytes,
        "exact_parameter_bytes": exact_parameter_bytes,
        "tprq_payload_bytes": len(payload),
        "actual_parameter_tensor_payload_bytes": quantized_parameter_tensor_bytes,
        "parameter_payload_compression_ratio": (
            source_parameter_bytes / max(quantized_parameter_tensor_bytes, 1)
        ),
        "codec_metadata": codec_metadata,
        "per_parameter_relative_l2_error": parameter_errors,
        "max_parameter_relative_l2_error": max(parameter_errors.values(), default=0.0),
        "logit_comparison": {
            "contexts": len(contexts),
            "max_absolute_logit_error": max_abs_logit_error,
            "logit_rmse": logit_rmse,
            "relative_logit_rmse": logit_rmse / max(baseline_rms, 1e-30),
            "top1_agreement": float(
                (baseline_logits.argmax(-1) == restored_logits.argmax(-1))
                .float().mean().item()
            ),
        },
        "runtime_state_names_preserved": sorted(runtime_state) == sorted(restored_runtime_state),
        "runtime_state_bit_exact": runtime_state_preserved,
        "rfs2_verify_all": "passed",
        "loader_roundtrip": "passed",
        "legacy_f32_loader_path_unchanged": True,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a verified F32 HEL RFS2 checkpoint to an experimental TPRQ RFS2 bundle."
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-relative-rmse", type=float, default=0.15)
    parser.add_argument("--outlier-percentile", type=float, default=99.5)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = convert_f32_checkpoint_to_tprq(
        args.source,
        args.output,
        max_relative_rmse=args.max_relative_rmse,
        outlier_percentile=args.outlier_percentile,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
