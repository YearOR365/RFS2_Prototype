from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .HEL_LM_ZERO_01_MODEL import HELLanguageModel, ModelConfig

LANGUAGES = ("ru", "en", "zh")


def _load_safe_checkpoint(path: Path) -> dict[str, Any]:
    """Load HEL-LM-Zero optimizer/model state without unrestricted pickle globals."""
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
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint root must be a mapping")
    return checkpoint


def _sha256_file(path: Path) -> str:
    digest = __import__("hashlib").sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("В конфигурации выбран CUDA, но torch.cuda.is_available() == False")
    return device


def load_token_streams(data_dir: Path, split: str) -> dict[str, np.memmap]:
    metadata_path = data_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError("Нет data/processed/metadata.json. Сначала подготовь токенизированные данные.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    streams: dict[str, np.memmap] = {}
    for language in LANGUAGES:
        info = metadata["languages"][language][split]
        dtype = np.dtype(info["dtype"])
        path = data_dir / info["file"]
        stream = np.memmap(path, dtype=dtype, mode="r")
        if stream.size < 2:
            raise ValueError(f"Слишком мало токенов в {path}")
        streams[language] = stream
    return streams


def get_batch(stream: np.memmap, batch_size: int, seq_len: int, device: torch.device):
    max_start = len(stream) - seq_len - 1
    if max_start <= 0:
        raise ValueError(f"Поток содержит меньше {seq_len + 2} токенов; уменьши seq_len или добавь данные")
    starts = np.random.randint(0, max_start + 1, size=batch_size)
    batch = np.stack([stream[start : start + seq_len + 1].astype(np.int64) for start in starts])
    x = torch.from_numpy(batch[:, :-1]).to(device=device, dtype=torch.long)
    y = torch.from_numpy(batch[:, 1:]).to(device=device, dtype=torch.long)
    return x, y


@torch.no_grad()
def estimate_losses(model, streams, device, seq_len, batch_size, eval_iters, use_amp):
    model.eval()
    results = {}
    for language, stream in streams.items():
        losses = []
        for _ in range(eval_iters):
            x, y = get_batch(stream, batch_size, seq_len, device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                _, loss = model(x, y)
            losses.append(float(loss.item()))
        results[language] = sum(losses) / len(losses)
    model.train()
    results["mean"] = sum(results.values()) / len(LANGUAGES)
    return results


def learning_rate(step: int, max_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if max_steps <= warmup_steps:
        return min_lr
    progress = min(1.0, max(0.0, (step - warmup_steps) / (max_steps - warmup_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine * (max_lr - min_lr)


def save_checkpoint(path: Path, model, optimizer, step, model_config, train_config, best_val, tokens_seen, scaler=None, tokenizer_sha256=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "HEL-LM-Zero-checkpoint-v1",
        "step": step,
        "model_config": asdict(model_config),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "train_config": train_config,
        "best_val_loss": best_val,
        "tokens_seen": tokens_seen,
        "tokenizer_sha256": tokenizer_sha256,
        "scaler_state": (
            scaler.state_dict() if scaler is not None and scaler.is_enabled() else {}
        ),
        "torch_version": str(torch.__version__),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HEL-LM from random initialization.")
    parser.add_argument("--config", type=Path, default=Path("experiments/HEL_LM_ZERO_01_GTX1650.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--eval-interval", type=int)
    parser.add_argument("--save-interval", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    raw_config = load_config(args.config)
    model_values = dict(raw_config["model"])
    train_cfg = dict(raw_config["training"])
    metadata = json.loads((args.data_dir / "metadata.json").read_text(encoding="utf-8"))
    tokenizer_relative = Path(str(metadata.get("tokenizer", "tokenizer.json")))
    if tokenizer_relative.is_absolute() or ".." in tokenizer_relative.parts:
        raise ValueError("metadata tokenizer path must stay inside --data-dir")
    tokenizer_path = (args.data_dir / tokenizer_relative).resolve(strict=True)
    if not tokenizer_path.is_file():
        raise FileNotFoundError("The tokenizer referenced by metadata.json is not a regular file")
    tokenizer_sha256 = _sha256_file(tokenizer_path)
    model_values["vocab_size"] = int(metadata["vocab_size"])
    model_config = ModelConfig(**model_values)
    model_config.validate()

    seed_everything(int(train_cfg.get("seed", 42)))
    device = resolve_device(train_cfg.get("device", "auto"))
    seq_len = int(train_cfg["seq_len"])
    if seq_len > model_config.max_seq_len:
        raise ValueError("training seq_len cannot exceed model.max_seq_len")
    batch_size = int(train_cfg["micro_batch_size"])
    grad_accum = int(train_cfg["gradient_accumulation_steps"])
    if batch_size < 1 or grad_accum < 1:
        raise ValueError("micro_batch_size and gradient_accumulation_steps must be positive")

    train_streams = load_token_streams(args.data_dir, "train")
    val_streams = load_token_streams(args.data_dir, "val")
    model = HELLanguageModel(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        betas=(0.9, 0.95),
        weight_decay=float(train_cfg["weight_decay"]),
    )

    start_step = 0
    best_val = float("inf")
    tokens_seen = 0
    saved_scaler_state: dict[str, Any] = {}
    if args.resume:
        if not args.resume.exists():
            raise FileNotFoundError(args.resume)
        checkpoint = _load_safe_checkpoint(args.resume)
        if checkpoint.get("format") != "HEL-LM-Zero-checkpoint-v1":
            raise ValueError("Unsupported or untrusted checkpoint format")
        parent_tokenizer_sha = checkpoint.get("tokenizer_sha256")
        if parent_tokenizer_sha and parent_tokenizer_sha != tokenizer_sha256:
            raise ValueError("Parent checkpoint was trained with a different tokenizer artifact")
        if checkpoint.get("model_config") != asdict(model_config):
            raise ValueError("Checkpoint architecture differs from current data/config; refusing unsafe resume")
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_step = int(checkpoint["step"])
        best_val = float(checkpoint.get("best_val_loss", best_val))
        tokens_seen = int(checkpoint.get("tokens_seen", 0))
        raw_scaler_state = checkpoint.get("scaler_state", {})
        if isinstance(raw_scaler_state, dict):
            saved_scaler_state = raw_scaler_state
        print(f"Resumed from step {start_step}: {args.resume}")

    use_amp = bool(train_cfg.get("fp16", True)) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    if use_amp and saved_scaler_state:
        scaler.load_state_dict(saved_scaler_state)
    eval_interval = args.eval_interval or int(train_cfg["eval_interval"])
    save_interval = args.save_interval or int(train_cfg["save_interval"])
    eval_iters = int(train_cfg["eval_iters"])
    max_lr = float(train_cfg["learning_rate"])
    min_lr = float(train_cfg["min_learning_rate"])
    warmup_steps = int(train_cfg["warmup_steps"])
    output_dir = args.output_dir or Path(train_cfg.get("output_dir", "outputs"))
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}; FP16: {use_amp}")
    print(f"Parameters: {model.parameter_count():,}")
    print(f"Architecture: {model_config.n_layers} layers, d={model_config.d_model}, heads={model_config.n_heads}, vocab={model_config.vocab_size}")
    print(f"Batch: {batch_size} x accumulation {grad_accum}; sequence: {seq_len}")

    model.train()
    started = time.time()
    for step in range(start_step, args.steps):
        lr = learning_rate(step, args.steps, warmup_steps, max_lr, min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0

        for micro_step in range(grad_accum):
            language = LANGUAGES[(step * grad_accum + micro_step) % len(LANGUAGES)]
            x, y = get_batch(train_streams[language], batch_size, seq_len, device)
            tokens_seen += batch_size * seq_len
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                _, loss = model(x, y)
                loss = loss / grad_accum
            if use_amp:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            running_loss += float(loss.detach().item())

        if use_amp:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg["grad_clip"]))
        if use_amp:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        if step == start_step or (step + 1) % 20 == 0:
            elapsed = time.time() - started
            print(f"step {step + 1}/{args.steps} | loss {running_loss:.4f} | lr {lr:.2e} | {elapsed:.1f}s")

        if (step + 1) % eval_interval == 0 or step + 1 == args.steps:
            losses = estimate_losses(
                model, val_streams, device, seq_len, batch_size, eval_iters, use_amp
            )
            print(
                "validation | "
                + " | ".join(f"{lang}: {losses[lang]:.4f}" for lang in (*LANGUAGES, "mean"))
            )
            if losses["mean"] < best_val:
                best_val = losses["mean"]
                save_checkpoint(output_dir / "best.pt", model, optimizer, step + 1, model_config, train_cfg, best_val, tokens_seen, scaler, tokenizer_sha256)

        if (step + 1) % save_interval == 0 or step + 1 == args.steps:
            save_checkpoint(output_dir / "latest.pt", model, optimizer, step + 1, model_config, train_cfg, best_val, tokens_seen, scaler, tokenizer_sha256)

    print(f"Training finished. Best mean validation loss: {best_val:.4f}")
    print(f"Checkpoints: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
