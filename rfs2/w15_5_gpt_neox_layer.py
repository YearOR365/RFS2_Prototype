"""W15.5: one complete GPT-NeoX/Pythia transformer layer from an RFS2 Family archive.

The runtime streams all four projection matrices from RFS2 in bounded chunks.
Small LayerNorm vectors are read fully. The full reference path loads only layer-0
weights from the matching Safetensors checkpoint; no full model is instantiated.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

from .runtime import stream_family_linear
from .family import iter_family_tensor_chunks
from .runtime import get_family_tensor_descriptor


def _torch_dtype_map(torch: Any) -> dict[str, Any]:
    return {
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "F32": torch.float32,
        "F64": torch.float64,
    }


def _read_family_small_tensor_fp32(archive: str, version: str, name: str):
    import torch

    desc = get_family_tensor_descriptor(archive, name)
    if desc["dtype"] not in _torch_dtype_map(torch):
        raise ValueError(f"Unsupported floating dtype for {name}: {desc['dtype']}")
    raw = bytearray()
    for block in iter_family_tensor_chunks(archive, name, version):
        raw.extend(block)
    dtype = _torch_dtype_map(torch)[desc["dtype"]]
    tensor = torch.frombuffer(raw, dtype=dtype).clone().reshape(desc["shape"])
    if tensor.numel() > 2_000_000:
        raise ValueError(f"Refusing to materialize large non-matrix tensor {name}: {tensor.numel()} elements")
    return tensor.to(dtype=torch.float32)


def _reference_tensor_fp32(safe_file: Any, name: str):
    import torch
    return safe_file.get_tensor(name).detach().to(device="cpu", dtype=torch.float32)


def _linear_reference(safe_file: Any, prefix: str, inputs):
    import torch.nn.functional as F
    weight = _reference_tensor_fp32(safe_file, prefix + ".weight")
    bias = _reference_tensor_fp32(safe_file, prefix + ".bias")
    return F.linear(inputs, weight, bias)


def _linear_stream(archive: str, version: str, prefix: str, inputs):
    import torch
    weight_name = prefix + ".weight"
    bias_name = prefix + ".bias"
    output, stats = stream_family_linear(
        archive, version, weight_name, inputs.reshape(-1, inputs.shape[-1]), bias_name=bias_name
    )
    return output.reshape(*inputs.shape[:-1], output.shape[-1]), stats


def _layer_norm_reference(safe_file: Any, hidden, prefix: str, eps: float):
    import torch.nn.functional as F
    weight = _reference_tensor_fp32(safe_file, prefix + ".weight")
    bias = _reference_tensor_fp32(safe_file, prefix + ".bias")
    return F.layer_norm(hidden, (hidden.shape[-1],), weight, bias, eps)


def _layer_norm_stream(archive: str, version: str, hidden, prefix: str, eps: float):
    import torch.nn.functional as F
    weight = _read_family_small_tensor_fp32(archive, version, prefix + ".weight")
    bias = _read_family_small_tensor_fp32(archive, version, prefix + ".bias")
    return F.layer_norm(hidden, (hidden.shape[-1],), weight, bias, eps)


def _rotate_half(x):
    import torch
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_neox_rotary(query, key, *, rotary_dim: int, rotary_base: float):
    """Apply GPT-NeoX split-half rotary embedding at positions 0..seq_len-1."""
    import torch
    batch, heads, seq_len, _ = query.shape
    inv_freq = 1.0 / (
        rotary_base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim)
    )
    positions = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos()[None, None, :, :]
    sin = emb.sin()[None, None, :, :]

    q_rot, q_pass = query[..., :rotary_dim], query[..., rotary_dim:]
    k_rot, k_pass = key[..., :rotary_dim], key[..., rotary_dim:]
    q_rot = q_rot * cos + _rotate_half(q_rot) * sin
    k_rot = k_rot * cos + _rotate_half(k_rot) * sin
    return torch.cat((q_rot, q_pass), dim=-1), torch.cat((k_rot, k_pass), dim=-1)


def _apply_neox_rotary_reference(query, key, *, rotary_dim: int, rotary_base: float):
    """Independent, direct-formula rotary implementation for the reference path."""
    import torch

    seq_len = query.shape[-2]
    inv = torch.pow(
        torch.tensor(float(rotary_base), dtype=torch.float32),
        -torch.arange(0, rotary_dim, 2, dtype=torch.float32) / float(rotary_dim),
    )
    phase = torch.arange(seq_len, dtype=torch.float32)[:, None] * inv[None, :]
    angles = torch.cat([phase, phase], dim=-1)
    cos = torch.cos(angles)[None, None, :, :]
    sin = torch.sin(angles)[None, None, :, :]

    def rotate(value):
        leading = value[..., :rotary_dim]
        trailing = value[..., rotary_dim:]
        first = leading[..., : rotary_dim // 2]
        second = leading[..., rotary_dim // 2 :]
        rotated = torch.cat((torch.neg(second), first), dim=-1)
        return torch.cat((leading * cos + rotated * sin, trailing), dim=-1)

    return rotate(query), rotate(key)


def _full_layer_reference(safe_file: Any, hidden, cfg: dict[str, Any]):
    """Reference GPT-NeoX block using full layer-0 tensors from Safetensors."""
    import torch
    import torch.nn.functional as F

    eps = float(cfg["layer_norm_eps"])
    hidden_size = int(cfg["hidden_size"])
    num_heads = int(cfg["num_attention_heads"])
    head_dim = hidden_size // num_heads
    rotary_dim = int(head_dim * float(cfg["rotary_pct"]))
    rotary_dim -= rotary_dim % 2

    input_norm = _layer_norm_reference(safe_file, hidden, "gpt_neox.layers.0.input_layernorm", eps)
    qkv_projection = _linear_reference(safe_file, "gpt_neox.layers.0.attention.query_key_value", input_norm)
    batch, seq_len, _ = qkv_projection.shape
    qkv = qkv_projection.view(batch, seq_len, num_heads, 3 * head_dim)
    query = qkv[..., :head_dim].permute(0, 2, 1, 3).contiguous()
    key = qkv[..., head_dim:2 * head_dim].permute(0, 2, 1, 3).contiguous()
    value = qkv[..., 2 * head_dim:].permute(0, 2, 1, 3).contiguous()
    query, key = _apply_neox_rotary_reference(
        query, key, rotary_dim=rotary_dim, rotary_base=float(cfg["rotary_emb_base"])
    )
    scores = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(head_dim)
    causal = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(causal[None, None, :, :], torch.finfo(scores.dtype).min)
    probabilities = torch.softmax(scores, dim=-1)
    context = torch.matmul(probabilities, value).transpose(1, 2).contiguous()
    context = context.view(batch, seq_len, hidden_size)
    attention_output = _linear_reference(safe_file, "gpt_neox.layers.0.attention.dense", context)

    post_norm = _layer_norm_reference(
        safe_file, hidden, "gpt_neox.layers.0.post_attention_layernorm", eps
    )
    mlp_up = _linear_reference(safe_file, "gpt_neox.layers.0.mlp.dense_h_to_4h", post_norm)
    if cfg.get("hidden_act", "gelu") != "gelu":
        raise ValueError(f"Unsupported Pythia activation: {cfg.get('hidden_act')}")
    mlp_activated = F.gelu(mlp_up)
    mlp_down = _linear_reference(safe_file, "gpt_neox.layers.0.mlp.dense_4h_to_h", mlp_activated)

    if not bool(cfg.get("use_parallel_residual", True)):
        raise ValueError("This W15.5 MVP currently supports GPT-NeoX parallel residual only")
    output = hidden + attention_output + mlp_down
    return output, {
        "input_layernorm": input_norm,
        "qkv_projection": qkv_projection,
        "attention_context": context,
        "attention_output": attention_output,
        "post_attention_layernorm": post_norm,
        "mlp_up": mlp_up,
        "mlp_activated": mlp_activated,
        "mlp_down": mlp_down,
        "output": output,
    }


def _full_layer_rfs2(archive: str, version: str, hidden, cfg: dict[str, Any]):
    """Execute a full GPT-NeoX block while streaming every projection matrix."""
    import torch
    import torch.nn.functional as F

    eps = float(cfg["layer_norm_eps"])
    hidden_size = int(cfg["hidden_size"])
    num_heads = int(cfg["num_attention_heads"])
    head_dim = hidden_size // num_heads
    rotary_dim = int(head_dim * float(cfg["rotary_pct"]))
    rotary_dim -= rotary_dim % 2
    stream_stats: list[dict[str, Any]] = []

    input_norm = _layer_norm_stream(
        archive, version, hidden, "gpt_neox.layers.0.input_layernorm", eps
    )
    qkv, stats = _linear_stream(
        archive, version, "gpt_neox.layers.0.attention.query_key_value", input_norm
    )
    stream_stats.append(stats)
    batch, seq_len, _ = qkv.shape
    qkv_heads = qkv.view(batch, seq_len, num_heads, 3 * head_dim)
    query = qkv_heads[..., :head_dim].permute(0, 2, 1, 3).contiguous()
    key = qkv_heads[..., head_dim:2 * head_dim].permute(0, 2, 1, 3).contiguous()
    value = qkv_heads[..., 2 * head_dim:].permute(0, 2, 1, 3).contiguous()
    query, key = _apply_neox_rotary(
        query, key, rotary_dim=rotary_dim, rotary_base=float(cfg["rotary_emb_base"])
    )
    scores = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(head_dim)
    causal = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(causal[None, None, :, :], torch.finfo(scores.dtype).min)
    probabilities = torch.softmax(scores, dim=-1)
    context = torch.matmul(probabilities, value).transpose(1, 2).contiguous()
    context = context.view(batch, seq_len, hidden_size)
    attention_output, stats = _linear_stream(
        archive, version, "gpt_neox.layers.0.attention.dense", context
    )
    stream_stats.append(stats)

    post_norm = _layer_norm_stream(
        archive, version, hidden, "gpt_neox.layers.0.post_attention_layernorm", eps
    )
    mlp_up, stats = _linear_stream(
        archive, version, "gpt_neox.layers.0.mlp.dense_h_to_4h", post_norm
    )
    stream_stats.append(stats)
    if cfg.get("hidden_act", "gelu") != "gelu":
        raise ValueError(f"Unsupported Pythia activation: {cfg.get('hidden_act')}")
    mlp_activated = F.gelu(mlp_up)
    mlp_down, stats = _linear_stream(
        archive, version, "gpt_neox.layers.0.mlp.dense_4h_to_h", mlp_activated
    )
    stream_stats.append(stats)

    if not bool(cfg.get("use_parallel_residual", True)):
        raise ValueError("This W15.5 MVP currently supports GPT-NeoX parallel residual only")
    output = hidden + attention_output + mlp_down
    return output, {
        "input_layernorm": input_norm,
        "qkv_projection": qkv,
        "attention_context": context,
        "attention_output": attention_output,
        "post_attention_layernorm": post_norm,
        "mlp_up": mlp_up,
        "mlp_activated": mlp_activated,
        "mlp_down": mlp_down,
        "output": output,
    }, stream_stats


def _compare(actual, expected, *, atol: float, rtol: float) -> dict[str, Any]:
    import torch
    if tuple(actual.shape) != tuple(expected.shape):
        raise ValueError(f"Shape mismatch: {tuple(actual.shape)} vs {tuple(expected.shape)}")
    diff = (actual - expected).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    mean_abs = float(diff.mean().item()) if diff.numel() else 0.0
    ref_rms = float(torch.sqrt(torch.mean(expected * expected)).item()) if expected.numel() else 0.0
    diff_rms = float(torch.sqrt(torch.mean(diff * diff)).item()) if diff.numel() else 0.0
    rel = diff_rms / max(ref_rms, 1e-12)
    passed = bool(torch.allclose(actual, expected, atol=atol, rtol=rtol))
    return {
        "shape": list(actual.shape),
        "max_absolute_error": max_abs,
        "mean_absolute_error": mean_abs,
        "relative_rms_error": rel,
        "allclose": passed,
        "atol": atol,
        "rtol": rtol,
    }


def _load_pythia_config(config_path: str | None) -> dict[str, Any]:
    if config_path:
        value = json.loads(Path(config_path).read_text(encoding="utf-8"))
    else:
        # EleutherAI/pythia-1.4b config.json values. See README for source URL.
        value = {
            "model_type": "gpt_neox",
            "hidden_size": 2048,
            "intermediate_size": 8192,
            "num_attention_heads": 16,
            "num_hidden_layers": 24,
            "layer_norm_eps": 1e-5,
            "rotary_emb_base": 10000,
            "rotary_pct": 0.25,
            "hidden_act": "gelu",
            "use_parallel_residual": True,
            "vocab_size": 50304,
        }
    required = (
        "hidden_size", "num_attention_heads", "layer_norm_eps", "rotary_emb_base",
        "rotary_pct", "hidden_act", "use_parallel_residual",
    )
    missing = [key for key in required if key not in value]
    if missing:
        raise ValueError(f"Model config missing required keys: {missing}")
    if value.get("model_type", "gpt_neox") != "gpt_neox":
        raise ValueError("W15.5 supports GPT-NeoX configuration only")
    hidden_size = int(value["hidden_size"])
    heads = int(value["num_attention_heads"])
    if hidden_size <= 0 or heads <= 0 or hidden_size % heads:
        raise ValueError("hidden_size must be positive and divisible by num_attention_heads")
    head_dim = hidden_size // heads
    rotary_dim = int(head_dim * float(value["rotary_pct"]))
    rotary_dim -= rotary_dim % 2
    if rotary_dim <= 0 or rotary_dim > head_dim:
        raise ValueError("rotary_pct yields an invalid rotary dimension")
    return value


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from safetensors import safe_open

    family_path = Path(args.family).resolve()
    source_paths = {
        "step142000": Path(args.base_source).resolve(),
        "step143000": Path(args.target_source).resolve(),
    }
    report_path = Path(args.report).resolve()
    for path in [family_path, *source_paths.values()]:
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")
    if report_path.exists() and not args.force_report:
        raise FileExistsError(f"Report exists; refusing to overwrite: {report_path}")

    cfg = _load_pythia_config(args.config)
    hidden_size = int(cfg["hidden_size"])
    batch = int(args.batch)
    seq_len = int(args.sequence_length)
    if batch <= 0 or seq_len <= 0:
        raise ValueError("batch and sequence length must be positive")
    if seq_len > 2048:
        raise ValueError("W15.5 test is capped at sequence length 2048")
    torch.set_num_threads(max(1, min(int(args.threads), 8)))
    generator = torch.Generator(device="cpu").manual_seed(int(args.seed))
    hidden = torch.randn((batch, seq_len, hidden_size), generator=generator, dtype=torch.float32)
    versions: list[dict[str, Any]] = []
    overall = time.perf_counter()
    atol = float(args.atol)
    rtol = float(args.rtol)

    for version, source_path in source_paths.items():
        with safe_open(str(source_path), framework="pt", device="cpu") as safe_file:
            start = time.perf_counter()
            reference, reference_stages = _full_layer_reference(safe_file, hidden, cfg)
            reference_seconds = time.perf_counter() - start

        start = time.perf_counter()
        actual, runtime_stages, stream_stats = _full_layer_rfs2(
            str(family_path), version, hidden, cfg
        )
        runtime_seconds = time.perf_counter() - start

        stage_comparisons = {
            name: _compare(runtime_stages[name], reference_stages[name], atol=atol, rtol=rtol)
            for name in reference_stages
        }
        failed = [name for name, result in stage_comparisons.items() if not result["allclose"]]
        if failed:
            raise RuntimeError(f"RFS2 full-layer parity failed for {version}: {failed}; {stage_comparisons}")
        versions.append({
            "version": version,
            "reference_seconds": reference_seconds,
            "rfs2_stream_runtime_seconds": runtime_seconds,
            "stage_comparisons": stage_comparisons,
            "streamed_linear_ops": len(stream_stats),
            "stream_stats": stream_stats,
            "full_weight_matrices_materialized": False,
        })
        print(
            f"[{version}] FULL LAYER PASS; final_max_abs="
            f"{stage_comparisons['output']['max_absolute_error']:.3e}; "
            f"streamed_linears={len(stream_stats)}; "
            f"max_weight_block={max(x['max_weight_block_bytes'] for x in stream_stats):,} bytes; "
            f"runtime={runtime_seconds:.2f}s",
            flush=True,
        )

    elapsed = time.perf_counter() - overall
    report = {
        "ok": True,
        "stage": "W15.5_GPT_NEOX_LAYER0_CPU_STREAM_RUNTIME",
        "scope": "one complete GPT-NeoX/Pythia transformer block (layer 0), no model generation",
        "device": "CPU",
        "compute_dtype": "FP32",
        "stored_weight_dtype": "source Safetensors dtype; Pythia checkpoint expected F16",
        "family_archive": str(family_path),
        "source_checkpoints": {k: str(v) for k, v in source_paths.items()},
        "config": cfg,
        "batch": batch,
        "sequence_length": seq_len,
        "seed": int(args.seed),
        "atol": atol,
        "rtol": rtol,
        "versions_passed": len(versions),
        "versions": versions,
        "elapsed_seconds": elapsed,
        "full_weight_matrices_materialized": False,
        "not_claimed": [
            "full 24-layer model execution",
            "autoregressive token generation",
            "GPU inference",
            "VRAM reduction",
            "speed advantage over standard inference",
            "Transformers library parity unless separately tested against that library",
        ],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True)
    parser.add_argument("--base-source", required=True)
    parser.add_argument("--target-source", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--config")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--sequence-length", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-5)
    parser.add_argument("--force-report", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = run(args)
        print(json.dumps({
            "ok": report["ok"],
            "stage": report["stage"],
            "versions_passed": report["versions_passed"],
            "elapsed_seconds": report["elapsed_seconds"],
            "report": str(Path(args.report).resolve()),
        }, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
