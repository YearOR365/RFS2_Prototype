"""Independent held-out evaluation for HEL-LM-Zero checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.HEL_LM_ZERO_01_MODEL import HELLanguageModel, ModelConfig


def sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def load_checkpoint(path: Path) -> dict[str, Any]:
    version_module = getattr(torch, "torch_version", None)
    version_type = getattr(version_module, "TorchVersion", None)
    safe_types = (
        [version_type]
        if isinstance(version_type, type)
        and version_type.__module__ == "torch.torch_version"
        and version_type.__name__ == "TorchVersion"
        else []
    )
    with torch.serialization.safe_globals(safe_types):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("format") != "HEL-LM-Zero-checkpoint-v1":
        raise ValueError("Unsupported HEL-LM-Zero checkpoint format")
    if not isinstance(checkpoint.get("model_config"), dict):
        raise ValueError("Checkpoint is missing model_config")
    if not isinstance(checkpoint.get("model_state"), dict):
        raise ValueError("Checkpoint is missing model_state")
    return checkpoint


@torch.no_grad()
def evaluate(
    model: HELLanguageModel,
    stream_path: Path,
    dtype_name: str,
    *,
    device: torch.device,
    seq_len: int,
    eval_iters: int,
    batch_size: int,
    seed: int,
) -> dict[str, float]:
    if dtype_name not in {"uint16", "uint32"}:
        raise ValueError(f"Unsupported token stream dtype: {dtype_name}")
    stream = np.memmap(stream_path, dtype=np.dtype(dtype_name), mode="r")
    if len(stream) <= seq_len + 1:
        raise ValueError(f"Held-out stream is too short: {stream_path}")
    max_token_id = int(np.max(stream))
    if max_token_id >= model.config.vocab_size:
        raise ValueError(f"Token ID exceeds model vocabulary in {stream_path}")

    rng = np.random.default_rng(seed)
    losses: list[float] = []
    for _ in range(eval_iters):
        starts = rng.integers(0, len(stream) - seq_len - 1, size=batch_size)
        values = np.stack([
            stream[int(start):int(start) + seq_len + 1].astype(np.int64)
            for start in starts
        ])
        x = torch.from_numpy(values[:, :-1]).to(device=device, dtype=torch.long)
        y = torch.from_numpy(values[:, 1:]).to(device=device, dtype=torch.long)
        if device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                _, loss = model(x, y)
        else:
            _, loss = model(x, y)
        value = float(loss.item())
        if not math.isfinite(value):
            raise ValueError("Held-out loss is non-finite")
        losses.append(value)
    mean_loss = sum(losses) / len(losses)
    return {
        "loss": mean_loss,
        "perplexity": math.exp(mean_loss) if mean_loss < 700 else float("inf"),
        "eval_iters": eval_iters,
        "batch_size": batch_size,
        "sequence_length": seq_len,
        "tokens_evaluated": eval_iters * batch_size * seq_len,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure HEL-LM-Zero baseline/candidate loss on a separate held-out corpus."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--heldout-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--eval-iters", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--tokenizer-sha256", type=str)
    args = parser.parse_args()

    checkpoint_path = args.checkpoint.expanduser()
    heldout_dir = args.heldout_dir.expanduser()
    if checkpoint_path.is_symlink() or not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint is missing or unsafe: {checkpoint_path}")
    if heldout_dir.is_symlink() or not heldout_dir.is_dir():
        raise FileNotFoundError(f"Held-out directory is missing or unsafe: {heldout_dir}")
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value <= 0
        for value in (args.seq_len, args.eval_iters, args.batch_size, args.seed)
    ):
        raise ValueError("seq-len, eval-iters, batch-size and seed must be positive integers")
    if (
        args.seq_len > 512
        or args.eval_iters > 2000
        or args.batch_size > 16
        or args.eval_iters * args.batch_size * args.seq_len > 2_000_000
    ):
        raise ValueError("Evaluation settings exceed hard safety bounds")
    checkpoint_sha, checkpoint_bytes = sha256_file(checkpoint_path)
    checkpoint = load_checkpoint(checkpoint_path)
    config = ModelConfig(**checkpoint["model_config"])
    checkpoint_step = int(checkpoint.get("step", 0))
    if args.seq_len > config.max_seq_len:
        raise ValueError("seq-len exceeds checkpoint max_seq_len")

    metadata_path = heldout_dir / "metadata.json"
    if metadata_path.is_symlink() or not metadata_path.is_file():
        raise FileNotFoundError(f"Held-out metadata.json is missing or unsafe: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("format") != "HEL-LM-Zero-token-stream-v1" or metadata.get("dataset_part") != "held_out":
        raise ValueError("metadata.json is not a HEL-LM-Zero held-out token dataset")
    tokenizer_sha = metadata.get("tokenizer_sha256")
    if (
        not isinstance(tokenizer_sha, str)
        or len(tokenizer_sha) != 64
        or any(ch not in "0123456789abcdef" for ch in tokenizer_sha.lower())
    ):
        raise ValueError("Held-out metadata lacks a valid tokenizer SHA-256")
    checkpoint_tokenizer_sha = checkpoint.get("tokenizer_sha256")
    if checkpoint_tokenizer_sha is not None and checkpoint_tokenizer_sha != tokenizer_sha:
        raise ValueError("Checkpoint tokenizer SHA-256 differs from held-out token dataset")
    if checkpoint_tokenizer_sha is None and not args.tokenizer_sha256:
        raise ValueError("Legacy checkpoint requires explicit --tokenizer-sha256 verification")
    if args.tokenizer_sha256 and args.tokenizer_sha256.lower() != tokenizer_sha:
        raise ValueError("--tokenizer-sha256 differs from held-out metadata")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    model = HELLanguageModel(config)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to(device).eval()
    del checkpoint

    report: dict[str, Any] = {
        "format": "HEL-LM-Zero-held-out-evaluation-v1",
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": checkpoint_sha,
        "checkpoint_bytes": checkpoint_bytes,
        "checkpoint_step": checkpoint_step,
        "tokenizer_sha256": tokenizer_sha,
        "heldout_metadata_sha256": sha256_file(metadata_path)[0],
        "device": str(device),
        "metrics": {},
    }
    for index, language in enumerate(("ru", "en", "zh")):
        info = metadata.get("languages", {}).get(language)
        if not isinstance(info, dict) or info.get("dataset_part") != "held_out":
            raise ValueError(f"Held-out metadata has no valid {language} stream")
        file_name = info.get("file")
        if (
            not isinstance(file_name, str)
            or not file_name
            or Path(file_name).is_absolute()
            or Path(file_name).name != file_name
            or file_name in {".", ".."}
        ):
            raise ValueError(f"Unsafe held-out token filename in metadata: {language}")
        stream_path = heldout_dir / file_name
        if stream_path.is_symlink() or not stream_path.is_file():
            raise FileNotFoundError(f"Held-out token stream is missing or unsafe: {stream_path}")
        stream_sha, stream_bytes = sha256_file(stream_path)
        if stream_sha != info.get("sha256") or stream_bytes != info.get("bytes"):
            raise ValueError(f"Held-out token stream SHA-256/size mismatch: {language}")
        result = evaluate(
            model,
            stream_path,
            info["dtype"],
            device=device,
            seq_len=args.seq_len,
            eval_iters=args.eval_iters,
            batch_size=args.batch_size,
            seed=args.seed + index,
        )
        result.update({
            "source_manifest": info["source_manifest"],
            "source_manifest_sha256": info["source_manifest_sha256"],
            "token_stream_sha256": stream_sha,
        })
        report["metrics"][language] = result
        print(
            f"{language}: loss={result['loss']:.6f}, "
            f"perplexity={result['perplexity']:.3f}, "
            f"tokens={result['tokens_evaluated']:,}",
            flush=True,
        )
    report["metrics"]["mean_loss"] = sum(
        report["metrics"][language]["loss"] for language in ("ru", "en", "zh")
    ) / 3

    output_path = args.output.expanduser()
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"Refusing to overwrite evaluation report: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    report_sha, report_bytes = sha256_file(output_path)
    print(
        f"Mean held-out loss: {report['metrics']['mean_loss']:.6f}\n"
        f"Report: {output_path.resolve()}\n"
        f"Report SHA-256: {report_sha} ({report_bytes} bytes)"
    )


if __name__ == "__main__":
    main()
