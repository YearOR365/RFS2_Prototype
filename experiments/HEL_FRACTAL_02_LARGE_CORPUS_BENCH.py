from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import time
import urllib.request
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from experiments.HEL_FRACTAL_01_GENERATE import (
    UTF8DecoderState,
    constrain_next_byte_logits,
)
from experiments.HEL_FRACTAL_01_MODEL import (
    HELFractalConfig,
    HELFractalModel,
    load_fractal_rfs2,
)
from experiments.HEL_FRACTAL_01_ON_POLICY import (
    build_on_policy_context,
    differentiable_next_byte_logits,
    fixed_validation_windows,
)
from experiments.HEL_FRACTAL_01_TRAIN import (
    FractalGraphFlow,
    normalize_validation_history,
    save_checkpoint,
)
from rfs2.reader import RFS2Reader

RSD_COMMIT = "506c235531eaf8dc74303e36bed0f9448a509088"
RSD_ROOT = f"https://raw.githubusercontent.com/nevmenandr/RSD/{RSD_COMMIT}/"
RSD_README = "https://github.com/nevmenandr/RSD#readme"

# Whole works/volumes are assigned to a single split. Validation and test never
# contain a contiguous tail of a training document.
CORPUS_FILES = [
    {"split": "train", "path": "author/fiction/period/19-1/corpus/bestuzhev_fregat.txt", "bytes": 412651, "git_blob_sha1": "77a3ca3803cb6a61ef27fd793facb147b44fb6f1"},
    {"split": "train", "path": "author/fiction/period/19-1/corpus/bulgarin_dimitriy_b1.txt", "bytes": 616322, "git_blob_sha1": "96054e4f1fc410b3de704284679c2bd640e41e65"},
    {"split": "train", "path": "author/fiction/period/19-1/corpus/gogol_mertvye_b1.txt", "bytes": 427506, "git_blob_sha1": "64f8f8956b72fc56c0e997f6fe6297161a17d546"},
    {"split": "train", "path": "author/fiction/period/19-1/corpus/lazhechnikov_ledyanoy_b1.txt", "bytes": 547615, "git_blob_sha1": "0597278f45141f9e094120caedc73c4d0b9b676f"},
    {"split": "train", "path": "author/fiction/period/19-1/corpus/narezhnyy_zhilblaz_b1.txt", "bytes": 567196, "git_blob_sha1": "d2ae16b801fa1e6ec098d0089307b9f2671c73c8"},
    {"split": "train", "path": "author/fiction/period/19-1/corpus/pogorelskiy_monastyrka.txt", "bytes": 692664, "git_blob_sha1": "7bd94fb6855c78be8f6fef9c009e3e6d1329999c"},
    {"split": "train", "path": "author/fiction/period/19-1/corpus/pushkin_kapitanskaya.txt", "bytes": 381698, "git_blob_sha1": "d22d904948c07ec046748d3f2c39feb4294acbff"},
    {"split": "train", "path": "author/fiction/period/19-1/corpus/zagoskin_roslavlev_b1.txt", "bytes": 584354, "git_blob_sha1": "8373ffcef36c7ce870eea1d6afecec619397cdc0"},
    {"split": "validation", "path": "author/fiction/period/19-1/corpus/gogol_taras.txt", "bytes": 422033, "git_blob_sha1": "3feb4632e3960472c0116f75c4b604d928b972a0"},
    {"split": "validation", "path": "author/fiction/period/19-1/corpus/lermontov_mary.txt", "bytes": 246813, "git_blob_sha1": "884bba4fd7ab755e065692ebb9162342fc16da00"},
    {"split": "validation", "path": "author/fiction/period/19-1/corpus/saltykov_protivorechiya.txt", "bytes": 394735, "git_blob_sha1": "ae9d19ef5d23de4cc9e08d1967308b7214935ceb"},
    {"split": "test", "path": "author/fiction/period/18/corpus/radischev_put1.txt", "bytes": 316749, "git_blob_sha1": "220fa1d00e15d36bf02406e9ceb6783eb08b0707"},
    {"split": "test", "path": "author/fiction/period/18/corpus/krylov_kaib.txt", "bytes": 113146, "git_blob_sha1": "8b877f1d9afe62b4cc171346e6b4e8d9a2fc92f8"},
]

FLOW_CONFIG = {
    "base_rule_lr_scale": 0.5,
    "residual_lr_scale": 0.5,
    "residual_l2": 0.0005,
    "scale_coupling": 0.002,
    "max_grad_norm": 1.5,
}


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_positioned_parent_state(
    checkpoint: Path,
    *,
    expected_dataset_sha256: str,
    expected_train_sha256: str,
    expected_validation_sha256: str,
    expected_context_bytes: int = 128,
    expected_width: int = 128,
) -> tuple[dict[str, torch.Tensor], str, dict[str, Any]]:
    """Load a verified positioned-bit parent and add a zero-initialized byte prior."""
    if checkpoint.is_symlink() or not checkpoint.is_file():
        raise FileNotFoundError(f"Positioned parent checkpoint is missing or unsafe: {checkpoint}")

    parent_model, metadata, _ = load_fractal_rfs2(checkpoint, device="cpu")
    config = parent_model.config
    if (
        config.context_bytes != expected_context_bytes
        or config.width != expected_width
        or not config.center_shared_signal
        or not config.positioned_bit_atoms
        or config.byte_logit_bias
    ):
        raise ValueError(
            "Parent checkpoint must be HEL Fractal 0.2 with the expected context/width, "
            "center_shared_signal=true, positioned_bit_atoms=true and byte_logit_bias=false"
        )

    training_state = metadata.get("training_state", {})
    if training_state.get("dataset_metadata_sha256") != expected_dataset_sha256:
        raise ValueError("Positioned parent belongs to a different dataset manifest")
    parent_hashes = training_state.get("dataset_split_hashes", {}).get("ru", {})
    if parent_hashes.get("train") != expected_train_sha256:
        raise ValueError("Positioned parent train split hash differs from the current corpus")
    if parent_hashes.get("validation") != expected_validation_sha256:
        raise ValueError("Positioned parent validation split hash differs from the current corpus")

    target_config = HELFractalConfig(
        context_bytes=config.context_bytes,
        width=config.width,
        center_shared_signal=True,
        positioned_bit_atoms=True,
        byte_logit_bias=True,
    )
    target_model = HELFractalModel(target_config).cpu()
    state = {
        name: tensor.detach().cpu().clone()
        for name, tensor in parent_model.state_dict().items()
    }
    state["byte_logit_bias"] = torch.zeros(256, dtype=torch.float32)
    target_model.load_state_dict(state, strict=True)
    for name, tensor in target_model.state_dict().items():
        if not torch.isfinite(tensor).all():
            raise FloatingPointError(f"Non-finite parent tensor after conversion: {name}")

    candidate = metadata.get("candidate", {})
    if not isinstance(candidate, dict):
        raise ValueError("Positioned parent checkpoint has no valid candidate metadata")
    if candidate.get("variant") != "positioned128_rootfocus64":
        raise ValueError("Parent checkpoint is not the expected positioned root-focused candidate")
    with RFS2Reader(checkpoint) as reader:
        reader.verify_all()
    parent_step = int(training_state.get("step", 0))
    parent_bytes_seen = int(training_state.get("bytes_seen", 0))
    if parent_step < 0 or parent_bytes_seen < 0:
        raise ValueError("Positioned parent has invalid training counters")
    return state, sha256_file(checkpoint), candidate, parent_step, parent_bytes_seen


def git_blob_sha1(payload: bytes) -> str:
    return hashlib.sha1(f"blob {len(payload)}\0".encode("ascii") + payload).hexdigest()


def download_corpus_file(spec: dict[str, Any], source_dir: Path) -> tuple[bytes, dict[str, Any]]:
    relative = str(spec["path"])
    target = source_dir / Path(relative).name
    if target.is_symlink():
        raise ValueError(f"Refusing symlink corpus target: {target}")
    if target.is_file():
        payload = target.read_bytes()
    else:
        request = urllib.request.Request(
            RSD_ROOT + relative,
            headers={"User-Agent": "HEL-Fractal-Large-Corpus-Experiment/1.0"},
        )
        with urllib.request.urlopen(request, timeout=90) as response:
            payload = response.read(int(spec["bytes"]) + 1)
        if len(payload) > int(spec["bytes"]):
            raise ValueError(f"Unexpectedly large RSD file: {relative}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)

    if len(payload) != int(spec["bytes"]):
        raise ValueError(f"RSD file size mismatch for {relative}: {len(payload)}")
    digest = git_blob_sha1(payload)
    if digest != spec["git_blob_sha1"]:
        raise ValueError(f"RSD Git blob SHA-1 mismatch for {relative}: {digest}")
    text = payload.decode("utf-8", errors="strict")
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    encoded = normalized.encode("utf-8")
    return encoded, {
        "path": relative,
        "raw_bytes": len(payload),
        "raw_git_blob_sha1": digest,
        "normalized_bytes": len(encoded),
        "normalized_sha256": sha256_bytes(encoded),
    }


def prepare_dataset(data_dir: Path) -> tuple[dict[str, Any], str]:
    data_dir.mkdir(parents=True, exist_ok=True)
    source_dir = data_dir / "source"
    source_dir.mkdir(parents=True, exist_ok=True)

    assembled: dict[str, list[bytes]] = {"train": [], "validation": [], "test": []}
    provenance: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    for spec in CORPUS_FILES:
        payload, info = download_corpus_file(spec, source_dir)
        assembled[spec["split"]].append(payload)
        provenance[spec["split"]].append(info)

    split_meta: dict[str, Any] = {}
    for split, documents in assembled.items():
        # Keep a visible separator between documents; no document crosses splits.
        joined = b"\n\n".join(documents)
        if len(joined) < 100_000:
            raise RuntimeError(f"Unexpectedly small {split} split")
        filename = f"{split}_ru.u8"
        target = data_dir / filename
        target.write_bytes(joined)
        split_meta[split] = {
            "file": filename,
            "bytes": len(joined),
            "sha256": sha256_bytes(joined),
            "documents": provenance[split],
        }

    metadata = {
        "format": "HEL-FRACTAL-BYTE-DATA-v3",
        "source": {
            "repository": "https://github.com/nevmenandr/RSD",
            "commit": RSD_COMMIT,
            "license_note": "The RSD README describes the corpus texts as public domain; see source README.",
            "readme": RSD_README,
            "split_policy": "whole_document_and_whole_work_holdout; no document appears in more than one split",
        },
        "languages": {
            "ru": {
                "train": {k: v for k, v in split_meta["train"].items() if k != "documents"},
                "validation": {k: v for k, v in split_meta["validation"].items() if k != "documents"},
                "test": {k: v for k, v in split_meta["test"].items() if k != "documents"},
            }
        },
        "documents_by_split": provenance,
    }
    meta_path = data_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metadata, sha256_file(meta_path)


def load_split(
    data_dir: Path,
    metadata: dict[str, Any],
    split: str,
    language: str = "ru",
) -> torch.Tensor:
    language_splits = metadata.get("languages", {}).get(language)
    if not isinstance(language_splits, dict):
        raise ValueError(f"Dataset has no language entry: {language}")
    info = language_splits.get(split)
    if not isinstance(info, dict):
        raise ValueError(f"Dataset has no {split} split")
    relative = Path(str(info["file"]))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Unsafe dataset relative path")
    root = data_dir.resolve(strict=True)
    path = root / relative
    if path.is_symlink() or not path.is_file() or root not in path.resolve(strict=True).parents:
        raise FileNotFoundError(f"Unsafe or missing dataset split: {path}")
    if path.stat().st_size != int(info["bytes"]) or sha256_file(path) != info["sha256"]:
        raise ValueError(f"Dataset {split} SHA-256 or byte count mismatch")
    return torch.from_file(str(path), shared=False, size=int(info["bytes"]), dtype=torch.uint8)


def sample_windows(
    stream: torch.Tensor,
    batch_size: int,
    context_bytes: int,
    generator: torch.Generator,
) -> torch.Tensor:
    max_start = stream.numel() - context_bytes - 1
    if max_start < 1:
        raise ValueError("Training stream is shorter than context plus target")
    starts = torch.randint(0, max_start + 1, (batch_size,), generator=generator)
    offsets = torch.arange(context_bytes + 1)
    return stream[starts[:, None] + offsets[None, :]]


def valid_utf8_window_starts(
    stream: torch.Tensor,
    context_bytes: int,
) -> torch.Tensor:
    """Return starts whose context begins and next-byte target begins at UTF-8 boundaries."""
    if stream.dtype != torch.uint8 or stream.ndim != 1:
        raise ValueError("UTF-8 window source must be a one-dimensional uint8 stream")
    max_start = stream.numel() - context_bytes - 1
    if max_start < 0:
        raise ValueError("Stream is shorter than one context plus target")
    candidates = torch.arange(max_start + 1, dtype=torch.long, device=stream.device)
    starts = stream[candidates]
    targets = stream[candidates + context_bytes]
    def is_valid_lead(values: torch.Tensor) -> torch.Tensor:
        return (values < 0x80) | ((values >= 0xC2) & (values <= 0xF4))
    valid = is_valid_lead(starts) & is_valid_lead(targets)
    result = candidates[valid]
    if result.numel() == 0:
        raise ValueError("No complete UTF-8 boundary-aligned windows were found")
    return result


def sample_utf8_windows(
    stream: torch.Tensor,
    batch_size: int,
    context_bytes: int,
    generator: torch.Generator,
    valid_starts: torch.Tensor | None = None,
) -> torch.Tensor:
    starts = (
        valid_utf8_window_starts(stream, context_bytes)
        if valid_starts is None
        else valid_starts
    )
    if starts.device != stream.device:
        starts = starts.to(stream.device)
    choices = torch.randint(
        0, starts.numel(), (batch_size,), generator=generator, device="cpu"
    )
    chosen_starts = starts[choices.to(starts.device)]
    offsets = torch.arange(context_bytes + 1, device=stream.device)
    return stream[chosen_starts[:, None] + offsets[None, :]]


def fixed_validation_utf8_windows(
    stream: torch.Tensor,
    *,
    context_bytes: int,
    sample_count: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    starts = valid_utf8_window_starts(stream, context_bytes).cpu().tolist()
    count = min(sample_count, len(starts))
    selected = random.Random(seed).sample(starts, count)
    start_indices = torch.tensor(selected, dtype=torch.long, device=stream.device)
    offsets = torch.arange(context_bytes + 1, dtype=torch.long, device=stream.device)
    return stream[start_indices[:, None] + offsets[None, :]].to(device=device)


def build_utf8_on_policy_context(
    model: HELFractalModel,
    windows: torch.Tensor,
    *,
    rollin_steps: int,
    temperature: float = 1.0,
    top_k: int = 32,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Generate a valid UTF-8 suffix and end it at a code-point boundary."""
    if windows.ndim != 2 or windows.shape[1] < 4:
        raise ValueError("windows must contain a context and target")
    context_bytes = windows.shape[1] - 1
    if rollin_steps < 3 or rollin_steps >= context_bytes:
        raise ValueError("UTF-8 roll-in steps must be in [3, context_bytes - 1]")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 0 <= top_k <= 256:
        raise ValueError("top_k must be an integer in [0, 256]")
    if windows.device != model.bit_atoms.device:
        raise ValueError("Windows and model must be on the same device")

    prefix_bytes = context_bytes - rollin_steps
    context = windows[:, :prefix_bytes].to(dtype=torch.uint8).clone()
    decoder_states: list[UTF8DecoderState] = []
    for row in context.detach().cpu().tolist():
        state = UTF8DecoderState()
        for value in row:
            state.consume(int(value))
        if state.continuation_bytes_remaining > rollin_steps:
            raise ValueError("UTF-8 prefix needs more continuation bytes than the roll-in budget")
        decoder_states.append(state)

    if generator is None:
        generator = torch.Generator(device=model.bit_atoms.device)
        generator.manual_seed(20270107)

    model_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for step in range(rollin_steps):
                logits_batch = model.next_byte_logits(context).float() / temperature
                next_values: list[int] = []
                for index, state in enumerate(decoder_states):
                    constrained = constrain_next_byte_logits(
                        logits_batch[index],
                        state,
                        remaining_budget=rollin_steps - step,
                    )
                    if top_k and top_k < constrained.numel():
                        top_values = torch.topk(constrained, top_k).values
                        constrained = constrained.masked_fill(
                            constrained < top_values[-1], float("-inf")
                        )
                    probabilities = torch.softmax(constrained, dim=-1)
                    if not bool(torch.isfinite(probabilities).all()):
                        raise FloatingPointError("Non-finite UTF-8 roll-in probabilities")
                    next_byte = int(torch.multinomial(
                        probabilities, 1, generator=generator
                    ).item())
                    state.consume(next_byte)
                    next_values.append(next_byte)

                if not all(state.is_complete for state in decoder_states) and step == rollin_steps - 1:
                    raise RuntimeError("UTF-8 roll-in ended inside a code point")
                suffix = torch.tensor(
                    next_values, dtype=torch.uint8, device=context.device
                ).unsqueeze(1)
                context = torch.cat((context, suffix), dim=1)
    finally:
        model.train(model_training)

    if context.shape[1] != context_bytes:
        raise RuntimeError("UTF-8 on-policy roll-in produced an incorrect context length")
    return context


def prompt_contexts(stream: torch.Tensor, context_bytes: int, count: int, seed: int) -> list[bytes]:
    data = bytes(stream.tolist())
    # End at a newline so generation begins at a UTF-8 character boundary.
    ends = [i for i in range(context_bytes, len(data)) if data[i - 1] == 0x0A]
    if len(ends) < count:
        raise RuntimeError("Not enough newline-terminated validation contexts")
    rng = random.Random(seed)
    selected = sorted(rng.sample(ends, count))
    return [data[end - context_bytes:end] for end in selected]


def append_rolling_context(context: bytes, next_byte: int, context_bytes: int) -> bytes:
    if len(context) != context_bytes:
        raise ValueError(f"Expected an exact {context_bytes}-byte context")
    if type(next_byte) is not int or not 0 <= next_byte <= 255:
        raise ValueError("next_byte must be an integer in the range 0..255")
    return (context + bytes([next_byte]))[-context_bytes:]


def generate_from_context(
    model: HELFractalModel,
    prompt_context: bytes,
    *,
    seed: int,
    greedy: bool,
    strict_utf8: bool,
    byte_budget: int,
    temperature: float = 0.8,
    top_k: int = 24,
) -> dict[str, Any]:
    context_bytes = model.config.context_bytes
    if len(prompt_context) != context_bytes:
        raise ValueError(f"prompt must contain exactly {context_bytes} context bytes")
    if byte_budget < 1 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Invalid generation budget or temperature")
    model.eval()
    context = prompt_context
    output = bytearray()
    decoder = UTF8DecoderState() if strict_utf8 else None
    generator = torch.Generator(device=model.bit_atoms.device).manual_seed(seed)
    with torch.inference_mode():
        for index in range(byte_budget):
            context_tensor = torch.tensor(list(context), dtype=torch.uint8, device=model.bit_atoms.device).unsqueeze(0)
            logits = model.next_byte_logits(context_tensor)[0].float()
            if decoder is not None:
                logits = constrain_next_byte_logits(logits, decoder, byte_budget - index)
            if greedy:
                value = int(torch.argmax(logits).item())
            else:
                logits = logits / temperature
                if top_k and top_k < logits.numel():
                    top_values = torch.topk(logits, top_k).values
                    logits = logits.masked_fill(logits < top_values[-1], float("-inf"))
                probabilities = torch.softmax(logits, dim=-1)
                if not bool(torch.isfinite(probabilities).all()):
                    raise FloatingPointError("Non-finite probability during generation")
                value = int(torch.multinomial(probabilities, 1, generator=generator).item())
            if decoder is not None:
                decoder.consume(value)
            output.append(value)
            context = append_rolling_context(context, value, context_bytes)

    if decoder is not None and not decoder.is_complete:
        raise RuntimeError("Generation ended inside a UTF-8 code point")
    if strict_utf8:
        decoded = bytes(output).decode("utf-8", errors="strict")
        replacements, valid = 0, True
    else:
        decoded = bytes(output).decode("utf-8", errors="replace")
        replacements = decoded.count("\ufffd")
        try:
            bytes(output).decode("utf-8", errors="strict")
            valid = True
        except UnicodeDecodeError:
            valid = False

    max_run = run = 0
    previous = None
    for char in decoded:
        run = run + 1 if char == previous else 1
        previous = char
        max_run = max(max_run, run)
    return {
        "mode": ("greedy" if greedy else "sampled") + ("_strict_utf8" if strict_utf8 else "_raw"),
        "text": decoded,
        "valid_utf8": valid,
        "replacement_characters": replacements,
        "generated_bytes": len(output),
        "unique_bytes": len(set(output)),
        "unique_codepoints": len(set(decoded)),
        "max_repeated_codepoint_run": max_run,
        "seed": seed,
        "temperature": temperature,
        "top_k": top_k,
    }


def generate_variable_context(
    model: HELFractalModel,
    short_context: bytes,
    *,
    seed: int,
    byte_budget: int,
    greedy: bool = False,
    strict_utf8: bool = True,
    temperature: float = 0.8,
    top_k: int = 24,
) -> dict[str, Any]:
    """Reproduce the legacy short-prompt/growing-context stream-state path."""
    context_bytes = model.config.context_bytes
    if not 1 <= len(short_context) < context_bytes:
        raise ValueError("legacy diagnostic requires a non-empty short context")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 0 <= top_k <= 256:
        raise ValueError("top_k must be an integer in [0, 256]")

    output = bytearray()
    decoder = UTF8DecoderState() if strict_utf8 else None
    generator = torch.Generator(device=model.bit_atoms.device).manual_seed(seed)
    model.eval()
    state = model.new_stream_state()
    state.extend(short_context)
    with torch.inference_mode():
        for index in range(byte_budget):
            logits = model.next_byte_logits_from_state(state)[0].float()
            if decoder is not None:
                logits = constrain_next_byte_logits(
                    logits, decoder, byte_budget - index
                )
            if greedy:
                value = int(torch.argmax(logits).item())
            else:
                logits = logits / temperature
                if top_k and top_k < logits.numel():
                    top_values = torch.topk(logits, top_k).values
                    logits = logits.masked_fill(
                        logits < top_values[-1], float("-inf")
                    )
                probabilities = torch.softmax(logits, dim=-1)
                if not bool(torch.isfinite(probabilities).all()):
                    raise FloatingPointError("Non-finite probability during legacy generation")
                value = int(
                    torch.multinomial(probabilities, 1, generator=generator).item()
                )
            if decoder is not None:
                decoder.consume(value)
            output.append(value)
            state.append(value)
            if state.length > context_bytes:
                raise RuntimeError(
                    "Legacy growing-context diagnostic exceeded trained context capacity"
                )

    raw = bytes(output)
    if decoder is not None:
        if not decoder.is_complete:
            raise RuntimeError("Legacy generation ended inside a UTF-8 code point")
        decoded = raw.decode("utf-8", errors="strict")
        valid_utf8, replacements = True, 0
    else:
        decoded = raw.decode("utf-8", errors="replace")
        replacements = decoded.count("\\ufffd")
        try:
            raw.decode("utf-8", errors="strict")
            valid_utf8 = True
        except UnicodeDecodeError:
            valid_utf8 = False
    return {
        "mode": "legacy_" + ("greedy" if greedy else "sampled")
            + ("_strict_utf8" if strict_utf8 else "_raw"),
        "text": decoded,
        "valid_utf8": valid_utf8,
        "replacement_characters": replacements,
        "generated_bytes": len(output),
        "unique_bytes": len(set(output)),
        "unique_codepoints": len(set(decoded)),
        "max_repeated_codepoint_run": max_repeated_run(decoded),
        "seed": seed,
        "temperature": temperature,
        "top_k": top_k,
    }


def max_repeated_run(text: str) -> int:
    best = run = 0
    previous = None
    for char in text:
        run = run + 1 if char == previous else 1
        previous = char
        best = max(best, run)
    return best


def generation_probes(
    model: HELFractalModel,
    validation_stream: torch.Tensor,
    *,
    seed: int,
    byte_budget: int,
    count: int = 4,
) -> list[dict[str, Any]]:
    prompts = prompt_contexts(
        validation_stream, model.config.context_bytes, count, seed
    )
    rows: list[dict[str, Any]] = []
    for index, prompt in enumerate(prompts):
        prompt_rows: list[dict[str, Any]] = []
        prompt_rows.append(generate_from_context(
            model, prompt, seed=seed + index, greedy=True,
            strict_utf8=True, byte_budget=byte_budget,
        ))
        for temperature, top_k in ((0.5, 8), (0.8, 24), (1.0, 64)):
            prompt_rows.append(generate_from_context(
                model, prompt, seed=seed + 100 + index,
                greedy=False, strict_utf8=True, byte_budget=byte_budget,
                temperature=temperature, top_k=top_k,
            ))
        for temperature, top_k in ((0.5, 8), (0.8, 24)):
            prompt_rows.append(generate_from_context(
                model, prompt, seed=seed + 200 + index,
                greedy=False, strict_utf8=False, byte_budget=byte_budget,
                temperature=temperature, top_k=top_k,
            ))
        for row in prompt_rows:
            row["prompt_index"] = index
        rows.extend(prompt_rows)
    return rows


@torch.no_grad()
def evaluate_paired(
    model: HELFractalModel,
    validation: torch.Tensor,
    *,
    sample_count: int,
    batch_size: int,
    seed: int,
    eval_rollin_steps: int = 16,
    teacher_weight: float = 1.0,
    root_focus_weight: float = 0.0,
    on_policy_weight: float = 0.20,
    utf8_constrained_rollin: bool = False,
) -> dict[str, Any]:
    if any(
        not math.isfinite(value) or value < 0
        for value in (teacher_weight, root_focus_weight, on_policy_weight)
    ):
        raise ValueError("Evaluation objective weights must be finite and non-negative")
    if teacher_weight + root_focus_weight + on_policy_weight <= 0:
        raise ValueError("At least one evaluation objective weight must be positive")

    context_bytes = model.config.context_bytes
    rollin = min(eval_rollin_steps, context_bytes - 1)
    if utf8_constrained_rollin and rollin < 3:
        raise ValueError("UTF-8 constrained evaluation requires a context of at least four bytes")

    # Common windows keep cross-variant ranking comparable. UTF-8 objective
    # windows are a separate boundary-aligned set used only by the constrained
    # roll-in candidate's own selection objective.
    common_windows = fixed_validation_windows(
        validation,
        context_bytes=context_bytes,
        sample_count=sample_count,
        seed=seed,
        device=model.bit_atoms.device,
    )
    if utf8_constrained_rollin:
        objective_windows = fixed_validation_utf8_windows(
            validation,
            context_bytes=context_bytes,
            sample_count=sample_count,
            seed=seed + 11,
            device=model.bit_atoms.device,
        )
        if len(objective_windows) < len(common_windows):
            raise ValueError("Not enough UTF-8 boundary-aligned validation windows")
    else:
        objective_windows = common_windows

    was_training = model.training
    model.eval()
    common_teacher_sum = common_root_sum = common_on_policy_sum = 0.0
    objective_teacher_sum = objective_root_sum = objective_on_policy_sum = 0.0
    seen_common = seen_objective = 0
    scales: dict[str, float] = {}
    common_rng = torch.Generator(device=model.bit_atoms.device).manual_seed(seed + 31)
    objective_rng = (
        torch.Generator(device=model.bit_atoms.device).manual_seed(seed + 32)
        if utf8_constrained_rollin else common_rng
    )
    try:
        for offset in range(0, len(common_windows), batch_size):
            common_batch = common_windows[offset:offset + batch_size]
            common_teacher, _ = model.training_loss(common_batch)
            common_root_logits = model.next_byte_logits(common_batch[:, :-1])
            common_root = F.cross_entropy(
                common_root_logits, common_batch[:, -1].long()
            )
            common_context = build_on_policy_context(
                model,
                common_batch,
                rollin_steps=rollin,
                temperature=1.0,
                top_k=32,
                generator=common_rng,
            )
            common_logits = differentiable_next_byte_logits(model, common_context)
            common_on_policy = F.cross_entropy(
                common_logits, common_batch[:, -1].long()
            )

            if utf8_constrained_rollin:
                objective_batch = objective_windows[offset:offset + batch_size]
                objective_teacher, scale_losses = model.training_loss(objective_batch)
                objective_root_logits = model.next_byte_logits(objective_batch[:, :-1])
                objective_root = F.cross_entropy(
                    objective_root_logits, objective_batch[:, -1].long()
                )
                objective_context = build_utf8_on_policy_context(
                    model,
                    objective_batch,
                    rollin_steps=rollin,
                    temperature=1.0,
                    top_k=32,
                    generator=objective_rng,
                )
                objective_logits = differentiable_next_byte_logits(
                    model, objective_context
                )
                objective_on_policy = F.cross_entropy(
                    objective_logits, objective_batch[:, -1].long()
                )
            else:
                objective_batch = common_batch
                objective_teacher = common_teacher
                objective_root = common_root
                objective_on_policy = common_on_policy
                _, scale_losses = model.training_loss(objective_batch)

            n_common = len(common_batch)
            n_objective = len(objective_batch)
            common_teacher_sum += float(common_teacher.cpu()) * n_common
            common_root_sum += float(common_root.cpu()) * n_common
            common_on_policy_sum += float(common_on_policy.cpu()) * n_common
            objective_teacher_sum += float(objective_teacher.cpu()) * n_objective
            objective_root_sum += float(objective_root.cpu()) * n_objective
            objective_on_policy_sum += float(objective_on_policy.cpu()) * n_objective
            seen_common += n_common
            seen_objective += n_objective
            for name, value in scale_losses.items():
                scales[name] = scales.get(name, 0.0) + float(value.cpu()) * n_objective
    finally:
        model.train(was_training)

    common_teacher_mean = common_teacher_sum / seen_common
    common_root_mean = common_root_sum / seen_common
    common_on_policy_mean = common_on_policy_sum / seen_common
    teacher_mean = objective_teacher_sum / seen_objective
    root_mean = objective_root_sum / seen_objective
    on_policy_mean = objective_on_policy_sum / seen_objective
    composite = (
        teacher_weight * teacher_mean
        + root_focus_weight * root_mean
        + on_policy_weight * on_policy_mean
    )
    comparable_composite = common_teacher_mean + 0.20 * common_on_policy_mean
    return {
        "teacher_forcing_ce": teacher_mean,
        "root_focus_ce": root_mean,
        "on_policy_ce": on_policy_mean,
        "unconstrained_on_policy_ce": common_on_policy_mean,
        "common_teacher_forcing_ce": common_teacher_mean,
        "common_root_focus_ce": common_root_mean,
        "composite": composite,
        "comparable_composite": comparable_composite,
        "comparable_metric": "common_teacher_forcing_ce_plus_0.20_common_unconstrained_on_policy_ce",
        "selection_weights": {
            "teacher_weight": teacher_weight,
            "root_focus_weight": root_focus_weight,
            "on_policy_weight": on_policy_weight,
        },
        "utf8_constrained_rollin": utf8_constrained_rollin,
        "per_scale_teacher_forcing_ce": {
            key: value / seen_objective for key, value in scales.items()
        },
        "windows": seen_objective,
        "common_windows": seen_common,
        "seed": seed,
        "eval_rollin_steps": rollin,
    }


@torch.no_grad()
def diagnose_checkpoint(
    checkpoint: Path,
    legacy_validation_path: Path,
    out_dir: Path,
    *,
    seed: int,
    byte_budget: int,
) -> dict[str, Any]:
    model, metadata, _ = load_fractal_rfs2(checkpoint, device="cpu")
    model.eval()
    val = torch.from_file(
        str(legacy_validation_path), shared=False,
        size=legacy_validation_path.stat().st_size, dtype=torch.uint8,
    )
    context_size = model.config.context_bytes
    prompts = prompt_contexts(val, context_size, 4, seed)

    # Prove the batch and incremental inference equations agree at trained length.
    contexts = torch.tensor([list(x) for x in prompts], dtype=torch.uint8)
    batch_logits = model.next_byte_logits(contexts)
    stream_logits = []
    for prompt in prompts:
        state = model.new_stream_state()
        state.extend(prompt)
        stream_logits.append(model.next_byte_logits_from_state(state)[0])
    stream_logits_tensor = torch.stack(stream_logits)
    parity_error = float((batch_logits - stream_logits_tensor).abs().max().item())

    ragged_parity: list[dict[str, Any]] = []
    parity_prompt = prompts[0]
    for ragged_length in (3, 5, 7, 15, 17, 31, 33, 63, 65, 95, 127):
        ragged_context = parity_prompt[-ragged_length:]
        ragged_tensor = torch.tensor(
            [list(ragged_context)], dtype=torch.uint8
        )
        ragged_state = model.new_stream_state()
        ragged_state.extend(ragged_context)
        ragged_batch_logits = model.next_byte_logits(ragged_tensor)
        ragged_stream_logits = model.next_byte_logits_from_state(ragged_state)
        ragged_error = float(
            (ragged_batch_logits - ragged_stream_logits).abs().max().item()
        )
        ragged_parity.append({
            "context_bytes": ragged_length,
            "max_abs_logit_error": ragged_error,
            "matches": bool(torch.allclose(
                ragged_batch_logits, ragged_stream_logits,
                atol=1e-6, rtol=1e-6,
            )),
        })

    windows = fixed_validation_windows(
        val, context_bytes=context_size, sample_count=256, seed=seed + 1, device=torch.device("cpu")
    )
    root_logits = model.next_byte_logits(windows[:, :-1])
    targets = windows[:, -1].long()
    probabilities = torch.softmax(root_logits.float(), dim=-1)
    entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=-1)
    top1 = root_logits.argmax(dim=-1)
    prototypes = model.symbol_prototypes(torch.device("cpu"))
    normalized = F.normalize(prototypes.float(), dim=-1)
    cosine = normalized @ normalized.T
    off_diagonal = cosine[~torch.eye(256, dtype=torch.bool)]
    diagnostics = {
        "checkpoint": str(checkpoint),
        "training_step": metadata.get("training_state", {}).get("step"),
        "model_config": model.config_dict(),
        "parameter_count": model.parameter_count(),
        "batch_vs_stream_max_abs_logit_error_at_trained_context": parity_error,
        "batch_vs_stream_ragged_context_parity": ragged_parity,
        "root_validation": {
            "windows": len(windows),
            "cross_entropy": float(F.cross_entropy(root_logits, targets).item()),
            "top1_accuracy": float((top1 == targets).float().mean().item()),
            "mean_predictive_entropy_nats": float(entropy.mean().item()),
            "mean_max_probability": float(probabilities.max(dim=-1).values.mean().item()),
            "most_common_argmax_bytes": torch.bincount(top1, minlength=256).topk(12).indices.tolist(),
        },
        "byte_prototype_geometry": {
            "mean_pairwise_cosine_off_diagonal": float(off_diagonal.mean().item()),
            "p99_pairwise_cosine_off_diagonal": float(torch.quantile(off_diagonal, 0.99).item()),
            "prototype_norm_mean": float(prototypes.norm(dim=-1).mean().item()),
            "prototype_norm_std": float(prototypes.norm(dim=-1).std().item()),
        },
        "generation": [],
    }

    short_size = min(32, context_size - 1)
    short_prompts = prompt_contexts(val, context_size, 4, seed + 2)
    for index, full_prompt in enumerate(short_prompts):
        short_prompt = full_prompt[-short_size:]
        sample_seed = seed + 500 + index
        old_path = generate_variable_context(
            model, short_prompt, seed=sample_seed, byte_budget=byte_budget,
            greedy=False, strict_utf8=True,
        )
        rolling_path = generate_from_context(
            model, full_prompt, seed=sample_seed, greedy=False,
            strict_utf8=True, byte_budget=byte_budget,
        )
        old_greedy = generate_variable_context(
            model, short_prompt, seed=sample_seed, byte_budget=byte_budget,
            greedy=True, strict_utf8=True,
        )
        rolling_greedy = generate_from_context(
            model, full_prompt, seed=sample_seed, greedy=True,
            strict_utf8=True, byte_budget=byte_budget,
        )
        old_raw = generate_variable_context(
            model, short_prompt, seed=sample_seed, byte_budget=byte_budget,
            greedy=False, strict_utf8=False,
        )
        rolling_raw = generate_from_context(
            model, full_prompt, seed=sample_seed, greedy=False,
            strict_utf8=False, byte_budget=byte_budget,
        )
        decode_sweep: list[dict[str, Any]] = []
        for temperature, top_k in ((0.4, 4), (0.5, 8), (0.65, 16), (0.8, 24), (1.0, 64)):
            decode_sweep.append(generate_from_context(
                model, full_prompt, seed=seed + 800 + index,
                greedy=False, strict_utf8=True, byte_budget=byte_budget,
                temperature=temperature, top_k=top_k,
            ))
        diagnostics["generation"].append({
            "prompt_context_bytes": short_size,
            "legacy_growing_context": old_path,
            "fixed_rolling_context": rolling_path,
            "legacy_greedy_strict_utf8": old_greedy,
            "fixed_greedy_strict_utf8": rolling_greedy,
            "legacy_sampled_raw": old_raw,
            "fixed_sampled_raw": rolling_raw,
            "fixed_rolling_decode_sweep": decode_sweep,
        })

    output = out_dir / "legacy_checkpoint_diagnostics.json"
    output.write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return diagnostics


def context_prediction_information(logits: torch.Tensor) -> dict[str, float]:
    """Quantify whether byte predictions vary with context, beyond a static marginal."""
    if logits.ndim != 2 or logits.shape[1] != 256 or logits.shape[0] < 1:
        raise ValueError("Expected [number_of_contexts, 256] byte logits")
    log_probabilities = torch.log_softmax(logits.float(), dim=-1)
    probabilities = log_probabilities.exp()
    conditional_entropy = -(
        probabilities * log_probabilities
    ).sum(dim=-1)
    marginal = probabilities.mean(dim=0)
    log_marginal = marginal.clamp_min(1e-12).log()
    marginal_entropy = -(marginal * log_marginal).sum()
    contextual_kl = (
        probabilities * (log_probabilities - log_marginal.unsqueeze(0))
    ).sum(dim=-1)
    mutual_information = contextual_kl.mean().clamp_min(0.0)
    return {
        "marginal_byte_entropy_nats": float(marginal_entropy.item()),
        "mean_conditional_byte_entropy_nats": float(
            conditional_entropy.mean().item()
        ),
        "context_byte_mutual_information_nats": float(
            mutual_information.item()
        ),
    }


@torch.no_grad()
def representation_diagnostics(
    model: HELFractalModel,
    validation: torch.Tensor,
    *,
    sample_count: int,
    seed: int,
) -> dict[str, Any]:
    windows = fixed_validation_windows(
        validation,
        context_bytes=model.config.context_bytes,
        sample_count=sample_count,
        seed=seed,
        device=model.bit_atoms.device,
    )
    logits = model.next_byte_logits(windows[:, :-1]).float()
    targets = windows[:, -1].long()
    probabilities = torch.softmax(logits, dim=-1)
    entropy = -(
        probabilities * probabilities.clamp_min(1e-12).log()
    ).sum(dim=-1)
    context_information = context_prediction_information(logits)

    prototypes = model.symbol_prototypes(model.bit_atoms.device).float()
    normalized = F.normalize(prototypes, dim=-1)
    cosine = normalized @ normalized.T
    off_diagonal = cosine[
        ~torch.eye(256, dtype=torch.bool, device=cosine.device)
    ]
    centered = prototypes - prototypes.mean(dim=0, keepdim=True)
    singular_values = torch.linalg.svdvals(centered)
    spectrum = singular_values.square()
    spectrum = spectrum / spectrum.sum().clamp_min(1e-12)
    effective_rank = torch.exp(
        -(spectrum * spectrum.clamp_min(1e-12).log()).sum()
    )
    top1 = logits.argmax(dim=-1)
    return {
        "validation_windows": len(windows),
        "root_cross_entropy": float(F.cross_entropy(logits, targets).item()),
        "root_top1_accuracy": float((top1 == targets).float().mean().item()),
        "mean_predictive_entropy_nats": float(entropy.mean().item()),
        "mean_max_probability": float(probabilities.max(dim=-1).values.mean().item()),
        "context_prediction_information": context_information,
        "most_common_argmax_bytes": torch.bincount(
            top1, minlength=256
        ).topk(12).indices.tolist(),
        "byte_prototype_geometry": {
            "mean_pairwise_cosine_off_diagonal": float(off_diagonal.mean().item()),
            "p99_pairwise_cosine_off_diagonal": float(
                torch.quantile(off_diagonal, 0.99).item()
            ),
            "prototype_norm_mean": float(prototypes.norm(dim=-1).mean().item()),
            "prototype_norm_std": float(prototypes.norm(dim=-1).std().item()),
            "spectral_effective_rank": float(effective_rank.item()),
            "largest_singular_value_fraction": float(
                (spectrum.max()).item()
            ),
        },
    }


@torch.no_grad()
def output_geometry_diagnostics(
    model: HELFractalModel,
    validation: torch.Tensor,
    *,
    sample_count: int,
    seed: int,
) -> dict[str, Any]:
    model.eval()
    prototypes = model.symbol_prototypes(model.bit_atoms.device).float()
    normalized = F.normalize(prototypes, dim=-1)
    similarities = normalized @ normalized.T
    mask = ~torch.eye(256, dtype=torch.bool, device=similarities.device)
    pairwise = similarities[mask]

    windows = fixed_validation_windows(
        validation,
        context_bytes=model.config.context_bytes,
        sample_count=sample_count,
        seed=seed,
        device=model.bit_atoms.device,
    )
    logits = model.next_byte_logits(windows[:, :-1]).float()
    targets = windows[:, -1].long()
    probabilities = torch.softmax(logits, dim=-1)
    entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=-1)
    context_information = context_prediction_information(logits)
    predicted = logits.argmax(dim=-1)
    top_bytes = torch.bincount(predicted, minlength=256).topk(16)
    return {
        "prototype_geometry": {
            "mean_pairwise_cosine_off_diagonal": float(pairwise.mean().item()),
            "p95_pairwise_cosine_off_diagonal": float(torch.quantile(pairwise, 0.95).item()),
            "p99_pairwise_cosine_off_diagonal": float(torch.quantile(pairwise, 0.99).item()),
            "prototype_norm_mean": float(prototypes.norm(dim=-1).mean().item()),
            "prototype_norm_std": float(prototypes.norm(dim=-1).std().item()),
            "prototype_channel_std_mean": float(prototypes.std(dim=-1).mean().item()),
        },
        "root_validation_logits": {
            "windows": len(windows),
            "cross_entropy": float(F.cross_entropy(logits, targets).item()),
            "top1_accuracy": float((predicted == targets).float().mean().item()),
            "mean_predictive_entropy_nats": float(entropy.mean().item()),
            "mean_max_probability": float(probabilities.max(dim=-1).values.mean().item()),
            "context_prediction_information": context_information,
            "mean_logit_std": float(logits.std(dim=-1).mean().item()),
            "most_common_argmax_bytes": [
                {"byte": int(byte), "count": int(count)}
                for count, byte in zip(top_bytes.values.tolist(), top_bytes.indices.tolist())
            ],
        },
    }


@torch.no_grad()
def initialize_train_unigram_byte_bias(
    model: HELFractalModel,
    train: torch.Tensor,
    *,
    seed: int,
    calibration_windows: int = 1024,
    smoothing: float = 1.0,
) -> dict[str, Any]:
    """Initialize the existing 256-way byte bias from train-only unigram priors.

    The mean pre-bias model logit is subtracted first, so the average calibrated
    logit over deterministic train contexts equals the centered log unigram prior.
    This changes only model.byte_logit_bias; it adds no new architecture.
    """
    if model.byte_logit_bias is None:
        raise ValueError("Train-unigram initialization requires byte_logit_bias=True")
    if train.dtype != torch.uint8 or train.ndim != 1:
        raise ValueError("Training byte stream must be a one-dimensional uint8 tensor")
    if isinstance(calibration_windows, bool) or not isinstance(calibration_windows, int) or calibration_windows < 1:
        raise ValueError("calibration_windows must be a positive integer")
    if not math.isfinite(smoothing) or smoothing <= 0:
        raise ValueError("smoothing must be finite and positive")

    counts = torch.bincount(train.to(dtype=torch.long), minlength=256).double()
    probabilities = (counts + smoothing) / (
        counts.sum() + smoothing * 256.0
    )
    log_prior = probabilities.log()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    windows = sample_windows(
        train,
        min(calibration_windows, max(1, train.numel() - model.config.context_bytes)),
        model.config.context_bytes,
        generator,
    )
    contexts = windows[:, :-1].to(device=model.bit_atoms.device, dtype=torch.uint8)
    targets = windows[:, -1].to(device=model.bit_atoms.device, dtype=torch.long)
    was_training = model.training
    model.eval()
    try:
        base_logits = model.next_byte_logits(contexts).double()
        mean_logits = base_logits.mean(dim=0).cpu()
        centered_target = log_prior - log_prior.mean()
        centered_mean_logits = mean_logits - mean_logits.mean()
        calibrated_bias = centered_target - centered_mean_logits
        calibrated_bias = calibrated_bias - calibrated_bias.mean()
        before_ce = float(F.cross_entropy(
            base_logits.float(), targets, reduction="mean"
        ).item())
        after_logits = base_logits + calibrated_bias.to(base_logits.device).unsqueeze(0)
        after_ce = float(F.cross_entropy(
            after_logits.float(), targets, reduction="mean"
        ).item())
        calibrated_mean_logits = mean_logits + calibrated_bias
        calibrated_mean_logits = (
            calibrated_mean_logits - calibrated_mean_logits.mean()
        )
        max_mean_logit_error = float(
            (calibrated_mean_logits - centered_target).abs().max().item()
        )
        with torch.no_grad():
            model.byte_logit_bias.copy_(
                calibrated_bias.to(
                    device=model.byte_logit_bias.device,
                    dtype=model.byte_logit_bias.dtype,
                )
            )
    finally:
        model.train(was_training)

    entropy = float(
        -(probabilities * probabilities.log()).sum().item()
    )
    return {
        "mode": "train_unigram_log_prior_calibrated_to_mean_model_logits",
        "seed": seed,
        "calibration_windows": int(len(windows)),
        "smoothing": float(smoothing),
        "train_bytes": int(train.numel()),
        "train_unigram_entropy_nats": entropy,
        "calibration_root_ce_before": before_ce,
        "calibration_root_ce_after": after_ce,
        "max_mean_logit_calibration_error": max_mean_logit_error,
        "train_byte_counts_sha256": hashlib.sha256(
            counts.cpu().numpy().astype("<f8", copy=False).tobytes()
        ).hexdigest(),
        "bias_sha256": hashlib.sha256(
            model.byte_logit_bias.detach().cpu().contiguous().numpy().astype("<f4", copy=False).tobytes()
        ).hexdigest(),
    }


def train_variant(
    *,
    name: str,
    context_bytes: int,
    width: int,
    center_shared_signal: bool,
    positioned_bit_atoms: bool,
    byte_logit_bias: bool,
    utf8_constrained_rollin: bool = False,
    byte_logit_bias_init: str = "zeros",
    steps: int,
    batch_size: int,
    learning_rate: float,
    teacher_weight: float,
    root_focus_weight: float,
    on_policy_weight: float,
    max_rollin_steps: int,
    rollin_warmup_steps: int,
    train: torch.Tensor,
    validation: torch.Tensor,
    data_dir: Path,
    dataset_sha: str,
    metadata: dict[str, Any],
    output_dir: Path,
    seed: int,
    initial_state: dict[str, torch.Tensor] | None = None,
    initial_checkpoint_sha256: str | None = None,
    initial_checkpoint_candidate: dict[str, Any] | None = None,
    initial_step: int = 0,
    initial_bytes_seen: int = 0,
    validation_samples: int = 384,
    eval_interval: int = 1000,
) -> dict[str, Any]:
    config = HELFractalConfig(
        context_bytes=context_bytes,
        width=width,
        center_shared_signal=center_shared_signal,
        positioned_bit_atoms=positioned_bit_atoms,
        byte_logit_bias=byte_logit_bias,
    )
    torch.manual_seed(seed)
    model = HELFractalModel(config).cpu()
    if initial_state is not None:
        model.load_state_dict(initial_state, strict=True)
    if byte_logit_bias_init not in ("zeros", "train_unigram_calibrated"):
        raise ValueError("Unknown byte_logit_bias_init mode")
    byte_logit_bias_init_report: dict[str, Any] | None = None
    if byte_logit_bias_init == "train_unigram_calibrated":
        byte_logit_bias_init_report = initialize_train_unigram_byte_bias(
            model,
            train,
            seed=seed + 600,
            calibration_windows=1024,
            smoothing=1.0,
        )
    elif model.byte_logit_bias is not None:
        with torch.no_grad():
            model.byte_logit_bias.zero_()
    if initial_step < 0 or initial_bytes_seen < 0:
        raise ValueError("Initial training counters must be non-negative")
    if utf8_constrained_rollin and max_rollin_steps < 3:
        raise ValueError("UTF-8 constrained roll-in requires at least three bytes")
    params = model.parameter_count()

    window_rng = torch.Generator(device="cpu").manual_seed(seed + 100)
    rollin_rng = torch.Generator(device="cpu").manual_seed(seed + 200)
    flow = FractalGraphFlow(**FLOW_CONFIG)
    variant_dir = output_dir / "candidates" / name
    checkpoints_dir = variant_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    train_info = metadata["languages"]["ru"]["train"]
    validation_info = metadata["languages"]["ru"]["validation"]
    split_hashes = {
        "ru": {
            "train": train_info["sha256"],
            "validation": validation_info["sha256"],
        }
    }

    training_config = {
        "device": "cpu",
        "seed": seed,
        "steps": steps,
        "additional_steps": steps,
        "initial_step": initial_step,
        "final_step": initial_step + steps,
        "initial_bytes_seen": initial_bytes_seen,
        "initial_checkpoint_sha256": initial_checkpoint_sha256,
        "initial_checkpoint_candidate": initial_checkpoint_candidate,
        "context_bytes": context_bytes,
        "width": width,
        "center_shared_signal": center_shared_signal,
        "positioned_bit_atoms": positioned_bit_atoms,
        "byte_logit_bias": byte_logit_bias,
        "byte_logit_bias_init": byte_logit_bias_init,
        "byte_logit_bias_init_report": byte_logit_bias_init_report,
        "utf8_constrained_rollin": utf8_constrained_rollin,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "method": "multi_scale_teacher_forcing_plus_root_and_generated_suffix_losses",
        "teacher_weight": teacher_weight,
        "root_focus_weight": root_focus_weight,
        "on_policy_weight": on_policy_weight,
        "max_rollin_steps": max_rollin_steps,
        "rollin_warmup_steps": rollin_warmup_steps,
        "precision": "FP32",
        "update_rule": "FractalGraphFlow",
    }
    validation_history: list[dict[str, int | float]] = []
    initial_eval = evaluate_paired(
        model, validation, sample_count=validation_samples, batch_size=batch_size,
        seed=seed + 5000,
        teacher_weight=teacher_weight,
        root_focus_weight=root_focus_weight,
        on_policy_weight=on_policy_weight,
        utf8_constrained_rollin=utf8_constrained_rollin,
    )
    best_composite = initial_eval["composite"]
    best_teacher = initial_eval["teacher_forcing_ce"]
    best_step = initial_step
    bytes_seen = initial_bytes_seen
    started = time.time()
    best_path = checkpoints_dir / "best.rfs2"
    save_checkpoint(
        best_path,
        model,
        step=initial_step,
        best_validation_loss=best_teacher,
        bytes_seen=initial_bytes_seen,
        config={"model": model.config_dict(), "training": training_config},
        dataset_metadata_sha256=dataset_sha,
        dataset_split_hashes=split_hashes,
        optimizer_config=FLOW_CONFIG,
        device=torch.device("cpu"),
        candidate_metadata={
            "kind": "HEL Fractal 0.2 multi-work corpus candidate",
            "variant": name,
            "selection_metric": "weighted_teacher_rootfocus_onpolicy_validation_objective",
            "selection_weights": {
                "teacher_weight": teacher_weight,
                "root_focus_weight": root_focus_weight,
                "on_policy_weight": on_policy_weight,
            },
            "initial_checkpoint_sha256": initial_checkpoint_sha256,
            "initial_checkpoint_candidate": initial_checkpoint_candidate,
            "initial_validation_composite": best_composite,
            "byte_logit_bias_init": byte_logit_bias_init,
            "byte_logit_bias_init_report": byte_logit_bias_init_report,
            "best_composite_validation_loss": best_composite,
            "best_composite_step": initial_step,
            "test_split_accessed": False,
        },
        validation_history=[],
        runtime_state={
            "state.rng.cpu": torch.get_rng_state(),
            "state.rng.cpu.window": window_rng.get_state(),
            "state.rng.cpu.rollin": rollin_rng.get_state(),
        },
    )
    train_valid_starts = (
        valid_utf8_window_starts(train, context_bytes)
        if utf8_constrained_rollin else None
    )
    model.train()

    for local_step in range(1, steps + 1):
        global_step = initial_step + local_step
        windows = (
            sample_utf8_windows(
                train, batch_size, context_bytes, window_rng,
                valid_starts=train_valid_starts,
            )
            if utf8_constrained_rollin
            else sample_windows(train, batch_size, context_bytes, window_rng)
        )
        model.zero_grad(set_to_none=True)
        teacher, _ = model.training_loss(windows)
        root_loss = torch.zeros((), dtype=teacher.dtype)
        if root_focus_weight > 0:
            root_logits = differentiable_next_byte_logits(model, windows[:, :-1])
            root_loss = F.cross_entropy(root_logits, windows[:, -1].long())

        if on_policy_weight > 0:
            cap = max(1, math.ceil(max_rollin_steps * min(1.0, local_step / rollin_warmup_steps)))
            if utf8_constrained_rollin:
                cap = max(3, cap)
                rollin = int(torch.randint(3, cap + 1, (), generator=rollin_rng).item())
                rolled = build_utf8_on_policy_context(
                    model,
                    windows,
                    rollin_steps=rollin,
                    temperature=1.0,
                    top_k=32,
                    generator=rollin_rng,
                )
            else:
                rollin = int(torch.randint(1, cap + 1, (), generator=rollin_rng).item())
                rolled = build_on_policy_context(
                    model, windows, rollin_steps=rollin, temperature=1.0,
                    top_k=32, generator=rollin_rng,
                )
            on_policy = F.cross_entropy(
                differentiable_next_byte_logits(model, rolled),
                windows[:, -1].long(),
            )
        else:
            rollin = 0
            on_policy = torch.zeros((), dtype=teacher.dtype)

        objective = (
            teacher_weight * teacher
            + root_focus_weight * root_loss
            + on_policy_weight * on_policy
        )

        if not bool(torch.isfinite(objective)):
            raise FloatingPointError(f"Non-finite training objective at {name}/{global_step}")
        objective.backward()
        progress = local_step / steps
        lr = learning_rate * min(1.0, local_step / 100.0) * (
            0.25 + 0.75 * math.sqrt(max(0.0, 1.0 - progress))
        )
        grad_norm = flow.step(model, lr)
        if not math.isfinite(grad_norm):
            raise FloatingPointError(f"Non-finite gradient norm at {name}/{global_step}")
        bytes_seen += batch_size * context_bytes

        if local_step == 1 or local_step % 250 == 0:
            print(
                f"{name} step={global_step}/{initial_step + steps} "
                f"(additional {local_step}/{steps}) teacher={float(teacher.detach()):.4f} "
                f"root={float(root_loss.detach()):.4f} "
                f"on_policy={float(on_policy.detach()):.4f} rollin={rollin} "
                f"grad={grad_norm:.4f} lr={lr:.6f} elapsed={time.time()-started:.1f}s",
                flush=True,
            )

        if local_step % eval_interval == 0 or local_step == steps:
            current = evaluate_paired(
                model, validation, sample_count=validation_samples, batch_size=batch_size,
                seed=seed + 5000,
                teacher_weight=teacher_weight,
                root_focus_weight=root_focus_weight,
                on_policy_weight=on_policy_weight,
                utf8_constrained_rollin=utf8_constrained_rollin,
            )
            validation_history.append({
                "step": global_step,
                "ru": current["teacher_forcing_ce"],
                "mean": current["teacher_forcing_ce"],
            })
            print(
                f"{name} validation step={global_step} tf={current['teacher_forcing_ce']:.5f} "
                f"op={current['on_policy_ce']:.5f} composite={current['composite']:.5f}",
                flush=True,
            )
            if current["composite"] < best_composite:
                best_composite = current["composite"]
                best_teacher = current["teacher_forcing_ce"]
                best_step = global_step
                candidate_meta = {
                    "kind": "HEL Fractal 0.2 multi-work corpus candidate",
                    "variant": name,
                    "selection_metric": "weighted_teacher_rootfocus_onpolicy_validation_objective",
                    "selection_weights": {
                        "teacher_weight": teacher_weight,
                        "root_focus_weight": root_focus_weight,
                        "on_policy_weight": on_policy_weight,
                    },
                    "best_composite_validation_loss": best_composite,
                    "best_composite_step": best_step,
                    "initial_checkpoint_sha256": initial_checkpoint_sha256,
                    "initial_checkpoint_candidate": initial_checkpoint_candidate,
                    "source_repository": "nevmenandr/RSD",
                    "source_commit": RSD_COMMIT,
                    "test_split_accessed": False,
                }
                save_checkpoint(
                    checkpoints_dir / "best.rfs2",
                    model,
                    step=global_step,
                    best_validation_loss=best_teacher,
                    bytes_seen=bytes_seen,
                    config={"model": model.config_dict(), "training": training_config},
                    dataset_metadata_sha256=dataset_sha,
                    dataset_split_hashes=split_hashes,
                    optimizer_config=FLOW_CONFIG,
                    device=torch.device("cpu"),
                    candidate_metadata=candidate_meta,
                    validation_history=normalize_validation_history(
                        validation_history, languages=("ru",)
                    ),
                    runtime_state={
                        "state.rng.cpu": torch.get_rng_state(),
                        "state.rng.cpu.window": window_rng.get_state(),
                        "state.rng.cpu.rollin": rollin_rng.get_state(),
                    },
                )

    latest_meta = {
        "kind": "HEL Fractal 0.2 multi-work corpus candidate",
        "variant": name,
        "selection_metric": "weighted_teacher_rootfocus_onpolicy_validation_objective",
        "selection_weights": {
            "teacher_weight": teacher_weight,
            "root_focus_weight": root_focus_weight,
            "on_policy_weight": on_policy_weight,
        },
        "best_composite_validation_loss": best_composite,
        "best_composite_step": best_step,
        "initial_checkpoint_sha256": initial_checkpoint_sha256,
        "initial_checkpoint_candidate": initial_checkpoint_candidate,
        "source_repository": "nevmenandr/RSD",
        "source_commit": RSD_COMMIT,
        "test_split_accessed": False,
    }
    save_checkpoint(
        checkpoints_dir / "latest.rfs2",
        model,
        step=initial_step + steps,
        best_validation_loss=best_teacher,
        bytes_seen=bytes_seen,
        config={"model": model.config_dict(), "training": training_config},
        dataset_metadata_sha256=dataset_sha,
        dataset_split_hashes=split_hashes,
        optimizer_config=FLOW_CONFIG,
        device=torch.device("cpu"),
        candidate_metadata=latest_meta,
        validation_history=normalize_validation_history(
            validation_history, languages=("ru",)
        ),
        runtime_state={
            "state.rng.cpu": torch.get_rng_state(),
            "state.rng.cpu.window": window_rng.get_state(),
            "state.rng.cpu.rollin": rollin_rng.get_state(),
        },
    )

    best_path = checkpoints_dir / "best.rfs2"
    if not best_path.is_file():
        raise RuntimeError(f"No best checkpoint was written for {name}")
    best_model, best_metadata, _ = load_fractal_rfs2(best_path, device="cpu")
    with RFS2Reader(best_path) as reader:
        reader.verify_all()
    for key, value in best_model.state_dict().items():
        if not torch.isfinite(value).all():
            raise FloatingPointError(f"Non-finite tensor in {name}: {key}")

    generation = generation_probes(
        best_model, validation, seed=seed + 7000,
        byte_budget=192, count=4,
    )
    raw_rows = [row for row in generation if row["mode"].endswith("_raw")]
    greedy_rows = [row for row in generation if row["mode"].startswith("greedy")]
    summary = {
        "variant": name,
        "model_config": best_model.config_dict(),
        "parameter_count": best_model.parameter_count(),
        "start_step": initial_step,
        "final_step": initial_step + steps,
        "best_step": best_step,
        "steps_run": steps,
        "additional_steps": steps,
        "initial_bytes_seen": initial_bytes_seen,
        "initial_checkpoint_sha256": initial_checkpoint_sha256,
        "initial_checkpoint_candidate": initial_checkpoint_candidate,
        "utf8_constrained_rollin": utf8_constrained_rollin,
        "byte_logit_bias_init": byte_logit_bias_init,
        "byte_logit_bias_init_report": byte_logit_bias_init_report,
        "objective_weights": {
            "teacher_weight": teacher_weight,
            "root_focus_weight": root_focus_weight,
            "on_policy_weight": on_policy_weight,
        },
        "initial_validation": initial_eval,
        "output_diagnostics": output_geometry_diagnostics(
            best_model,
            validation,
            sample_count=validation_samples,
            seed=seed + 8100,
        ),
        "final_validation": evaluate_paired(
            best_model, validation, sample_count=validation_samples,
            batch_size=batch_size, seed=seed + 5000,
            teacher_weight=teacher_weight,
            root_focus_weight=root_focus_weight,
            on_policy_weight=on_policy_weight,
            utf8_constrained_rollin=utf8_constrained_rollin,
        ),
        "best_checkpoint": {
            "path": str(best_path),
            "bytes": best_path.stat().st_size,
            "sha256": sha256_file(best_path),
            "step": best_metadata.get("training_state", {}).get("step"),
            "rfs2_verify_all": "passed",
        },
        "representation_diagnostics": representation_diagnostics(
            best_model,
            validation,
            sample_count=256,
            seed=seed + 8100,
        ),
        "generation": generation,
        "generation_summary": {
            "greedy_mean_unique_codepoints": sum(x["unique_codepoints"] for x in greedy_rows) / max(1, len(greedy_rows)),
            "greedy_max_repeated_run": max((x["max_repeated_codepoint_run"] for x in greedy_rows), default=0),
            "raw_valid_utf8_fraction": sum(bool(x["valid_utf8"]) for x in raw_rows) / max(1, len(raw_rows)),
            "raw_replacement_characters_mean": sum(x["replacement_characters"] for x in raw_rows) / max(1, len(raw_rows)),
        },
        "elapsed_seconds": time.time() - started,
    }
    (variant_dir / "report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def empirical_unigram_byte_metrics(
    train: torch.Tensor,
    target: torch.Tensor,
    *,
    smoothing: float = 1.0,
) -> dict[str, Any]:
    """Evaluate the train-only 256-way unigram baseline on a held-out byte stream."""
    if train.dtype != torch.uint8 or target.dtype != torch.uint8:
        raise ValueError("Unigram byte baseline expects uint8 streams")
    if train.ndim != 1 or target.ndim != 1 or train.numel() == 0 or target.numel() == 0:
        raise ValueError("Unigram byte streams must be non-empty one-dimensional tensors")
    if not math.isfinite(smoothing) or smoothing <= 0:
        raise ValueError("smoothing must be finite and positive")
    counts = torch.bincount(train.long(), minlength=256).double()
    probabilities = (counts + smoothing) / (
        counts.sum() + smoothing * 256.0
    )
    target_counts = torch.bincount(target.long(), minlength=256).double()
    ce = float(
        -(target_counts / target_counts.sum() * probabilities.log()).sum().item()
    )
    predicted_byte = int(torch.argmax(counts).item())
    accuracy = float((target == predicted_byte).double().mean().item())
    entropy = float(-(probabilities * probabilities.log()).sum().item())
    return {
        "source": "train split empirical byte frequencies only",
        "smoothing": float(smoothing),
        "train_bytes": int(train.numel()),
        "target_bytes": int(target.numel()),
        "train_unigram_entropy_nats": entropy,
        "heldout_cross_entropy": ce,
        "heldout_top1_accuracy": accuracy,
        "most_common_train_byte": predicted_byte,
        "most_common_train_byte_frequency": float(
            (counts[predicted_byte] / counts.sum()).item()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose incremental stream parity and train HEL Fractal 0.2 candidates on a multi-work public-domain Russian corpus.")
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/hel_large_corpus_run"))
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.004)
    parser.add_argument("--eval-interval", type=int, default=1000)
    parser.add_argument("--validation-samples", type=int, default=384)
    parser.add_argument("--seed", type=int, default=20270102)
    parser.add_argument("--max-rollin-steps", type=int, default=16)
    parser.add_argument("--rollin-warmup-steps", type=int, default=1200)
    parser.add_argument("--on-policy-weight", type=float, default=0.20)
    parser.add_argument(
        "--variants",
        type=str,
        default="tf128,mixed128,tf256",
    )
    parser.add_argument("--legacy-checkpoint", type=Path)
    parser.add_argument("--legacy-validation", type=Path)
    parser.add_argument("--positioned-init-checkpoint", type=Path)
    parser.add_argument("--diagnostic-only", action="store_true")
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()

    if args.steps <= 0 or args.batch_size <= 0 or args.eval_interval <= 0:
        raise ValueError("steps, batch-size and eval-interval must be positive")
    if args.max_rollin_steps < 1 or args.rollin_warmup_steps < 1:
        raise ValueError("roll-in steps and warm-up must be positive")
    if args.learning_rate <= 0 or args.on_policy_weight < 0:
        raise ValueError("Invalid learning rate or on-policy weight")

    torch.set_num_threads(min(2, torch.get_num_threads()))
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = (args.data_dir or output_dir / "dataset").resolve()
    metadata, dataset_sha = prepare_dataset(data_dir)
    print(
        "dataset bytes: "
        + json.dumps({
            split: metadata["languages"]["ru"][split]["bytes"]
            for split in ("train", "validation", "test")
        }),
        flush=True,
    )
    if args.download_only:
        print(f"Dataset ready at {data_dir}; metadata SHA-256={dataset_sha}")
        return

    if args.diagnostic_only:
        if not args.legacy_checkpoint or not args.legacy_validation:
            raise ValueError(
                "--diagnostic-only requires --legacy-checkpoint and --legacy-validation"
            )
        diagnostics = diagnose_checkpoint(
            args.legacy_checkpoint,
            args.legacy_validation,
            output_dir,
            seed=args.seed + 3000,
            byte_budget=96,
        )
        print(json.dumps(diagnostics, ensure_ascii=False, indent=2), flush=True)
        return

    train = load_split(data_dir, metadata, "train")
    validation = load_split(data_dir, metadata, "validation")
    unigram_validation = empirical_unigram_byte_metrics(train, validation)
    train_info = metadata["languages"]["ru"]["train"]
    validation_info = metadata["languages"]["ru"]["validation"]

    legacy_diagnostics = None
    if args.legacy_checkpoint and args.legacy_validation:
        legacy_diagnostics = diagnose_checkpoint(
            args.legacy_checkpoint, args.legacy_validation, output_dir,
            seed=args.seed + 3000, byte_budget=96,
        )

    variants = [item.strip() for item in args.variants.split(",") if item.strip()]
    allowed = {
        "tf128", "mixed128", "tf256",
        "rollin64", "rootfocus64", "wide256_rollin64", "uncentered128",
        "positioned128_rootfocus64", "bytebias128_rootfocus64",
        "positioned_bytebias128_rootfocus64", "utf8rootfocus64",
        "bytebias_zero128_rootfocus64", "bytebias_prior128_rootfocus64",
        "positioned_bytebias_prior128_rootfocus64",
    }
    if not variants or any(item not in allowed for item in variants):
        raise ValueError(f"variants must be a non-empty subset of {sorted(allowed)}")

    torch.manual_seed(args.seed)
    initial128 = HELFractalModel(
        HELFractalConfig(context_bytes=128, width=128, center_shared_signal=True)
    )
    initial_state128 = {key: value.detach().clone() for key, value in initial128.state_dict().items()}
    initial_bias_model = HELFractalModel(
        HELFractalConfig(
            context_bytes=128,
            width=128,
            center_shared_signal=True,
            byte_logit_bias=True,
        )
    )
    initial_state_bytebias = {
        key: value.detach().clone()
        for key, value in initial_bias_model.state_dict().items()
    }
    for key, value in initial_state128.items():
        initial_state_bytebias[key] = value.detach().clone()
    initial_state_bytebias["byte_logit_bias"].zero_()
    initial_positioned_bias_model = HELFractalModel(
        HELFractalConfig(
            context_bytes=128,
            width=128,
            center_shared_signal=True,
            positioned_bit_atoms=True,
            byte_logit_bias=True,
        )
    )
    initial_state_positioned_bytebias = {
        key: value.detach().clone()
        for key, value in initial_positioned_bias_model.state_dict().items()
    }
    for key, value in initial_state_bytebias.items():
        initial_state_positioned_bytebias[key] = value.detach().clone()
    initial_state_positioned_bytebias["bit_position_offsets"].zero_()
    summaries: list[dict[str, Any]] = []
    variant_config: dict[str, dict[str, Any]] = {
        "tf128": {
            "context_bytes": 128, "width": 128, "center_shared_signal": True,
            "positioned_bit_atoms": False,
            "byte_logit_bias": False,
            "teacher_weight": 1.0, "root_focus_weight": 0.0,
            "on_policy_weight": 0.0, "rollin_steps": 1,
            "initial_state": initial_state128, "seed_offset": 0,
        },
        "mixed128": {
            "context_bytes": 128, "width": 128, "center_shared_signal": True,
            "positioned_bit_atoms": False,
            "byte_logit_bias": False,
            "teacher_weight": 1.0, "root_focus_weight": 0.0,
            "on_policy_weight": args.on_policy_weight,
            "rollin_steps": args.max_rollin_steps,
            "initial_state": initial_state128, "seed_offset": 0,
        },
        "tf256": {
            "context_bytes": 256, "width": 128, "center_shared_signal": True,
            "positioned_bit_atoms": False,
            "byte_logit_bias": False,
            "teacher_weight": 1.0, "root_focus_weight": 0.0,
            "on_policy_weight": 0.0, "rollin_steps": 1,
            "initial_state": None, "seed_offset": 1,
        },
        "rollin64": {
            "context_bytes": 128, "width": 128, "center_shared_signal": True,
            "positioned_bit_atoms": False,
            "byte_logit_bias": False,
            "teacher_weight": 1.0, "root_focus_weight": 0.0,
            "on_policy_weight": 1.0, "rollin_steps": 64,
            "initial_state": initial_state128, "seed_offset": 2,
        },
        "rootfocus64": {
            "context_bytes": 128, "width": 128, "center_shared_signal": True,
            "positioned_bit_atoms": False,
            "byte_logit_bias": False,
            "teacher_weight": 0.25, "root_focus_weight": 1.0,
            "on_policy_weight": 1.0, "rollin_steps": 64,
            "initial_state": initial_state128, "seed_offset": 3,
        },
        "utf8rootfocus64": {
            "context_bytes": 128, "width": 128, "center_shared_signal": True,
            "positioned_bit_atoms": False,
            "byte_logit_bias": False,
            "utf8_constrained_rollin": True,
            "teacher_weight": 0.25, "root_focus_weight": 1.0,
            "on_policy_weight": 1.0, "rollin_steps": 64,
            "initial_state": initial_state128, "seed_offset": 3,
        },
        "wide256_rollin64": {
            "context_bytes": 128, "width": 256, "center_shared_signal": True,
            "positioned_bit_atoms": False,
            "byte_logit_bias": False,
            "teacher_weight": 1.0, "root_focus_weight": 0.0,
            "on_policy_weight": 1.0, "rollin_steps": 64,
            "initial_state": None, "seed_offset": 4,
        },
        "uncentered128": {
            "context_bytes": 128, "width": 128, "center_shared_signal": False,
            "positioned_bit_atoms": False,
            "byte_logit_bias": False,
            "teacher_weight": 1.0, "root_focus_weight": 0.0,
            "on_policy_weight": 0.0, "rollin_steps": 1,
            "initial_state": None, "seed_offset": 5,
        },
        "positioned128_rootfocus64": {
            "context_bytes": 128, "width": 128, "center_shared_signal": True,
            "positioned_bit_atoms": True,
            "byte_logit_bias": False,
            "teacher_weight": 0.25, "root_focus_weight": 1.0,
            "on_policy_weight": 1.0, "rollin_steps": 64,
            "initial_state": None, "seed_offset": 6,
        },
        "bytebias128_rootfocus64": {
            "context_bytes": 128, "width": 128, "center_shared_signal": True,
            "positioned_bit_atoms": False,
            "byte_logit_bias": True,
            "teacher_weight": 0.25, "root_focus_weight": 1.0,
            "on_policy_weight": 1.0, "rollin_steps": 64,
            "initial_state": None, "seed_offset": 7,
        },
        "bytebias_zero128_rootfocus64": {
            "context_bytes": 128, "width": 128, "center_shared_signal": True,
            "positioned_bit_atoms": False,
            "byte_logit_bias": True,
            "teacher_weight": 0.25, "root_focus_weight": 1.0,
            "on_policy_weight": 1.0, "rollin_steps": 64,
            "initial_state": initial_state_bytebias, "seed_offset": 9,
            "byte_logit_bias_init": "zeros",
        },
        "bytebias_prior128_rootfocus64": {
            "context_bytes": 128, "width": 128, "center_shared_signal": True,
            "positioned_bit_atoms": False,
            "byte_logit_bias": True,
            "teacher_weight": 0.25, "root_focus_weight": 1.0,
            "on_policy_weight": 1.0, "rollin_steps": 64,
            "initial_state": initial_state_bytebias, "seed_offset": 9,
            "byte_logit_bias_init": "train_unigram_calibrated",
        },
        "positioned_bytebias_prior128_rootfocus64": {
            "context_bytes": 128, "width": 128, "center_shared_signal": True,
            "positioned_bit_atoms": True,
            "byte_logit_bias": True,
            "teacher_weight": 0.25, "root_focus_weight": 1.0,
            "on_policy_weight": 1.0, "rollin_steps": 64,
            "initial_state": initial_state_positioned_bytebias, "seed_offset": 9,
            "byte_logit_bias_init": "train_unigram_calibrated",
        },
        "positioned_bytebias128_rootfocus64": {
            "context_bytes": 128, "width": 128, "center_shared_signal": True,
            "positioned_bit_atoms": True,
            "byte_logit_bias": True,
            "teacher_weight": 0.25, "root_focus_weight": 1.0,
            "on_policy_weight": 1.0, "rollin_steps": 64,
            "initial_state": None,
            "initial_checkpoint_sha256": None,
            "initial_checkpoint_candidate": None,
            "initial_step": 0,
            "initial_bytes_seen": 0,
            "seed_offset": 8,
        },
    }
    if "positioned_bytebias128_rootfocus64" in variants:
        if args.positioned_init_checkpoint is None:
            raise ValueError(
                "positioned_bytebias128_rootfocus64 requires --positioned-init-checkpoint"
            )
        (
            parent_state,
            parent_sha256,
            parent_candidate,
            parent_step,
            parent_bytes_seen,
        ) = load_positioned_parent_state(
            args.positioned_init_checkpoint,
            expected_dataset_sha256=dataset_sha,
            expected_train_sha256=train_info["sha256"],
            expected_validation_sha256=validation_info["sha256"],
            expected_context_bytes=128,
            expected_width=128,
        )
        combined_spec = variant_config["positioned_bytebias128_rootfocus64"]
        combined_spec.update({
            "initial_state": parent_state,
            "initial_checkpoint_sha256": parent_sha256,
            "initial_checkpoint_candidate": parent_candidate,
            "initial_step": parent_step,
            "initial_bytes_seen": parent_bytes_seen,
        })

    for variant in variants:
        spec = variant_config[variant]
        summary = train_variant(
            name=variant,
            context_bytes=spec["context_bytes"],
            width=spec["width"],
            center_shared_signal=spec["center_shared_signal"],
            positioned_bit_atoms=spec["positioned_bit_atoms"],
            byte_logit_bias=spec["byte_logit_bias"],
            utf8_constrained_rollin=spec.get("utf8_constrained_rollin", False),
            byte_logit_bias_init=spec.get("byte_logit_bias_init", "zeros"),
            steps=args.steps,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            teacher_weight=spec["teacher_weight"],
            root_focus_weight=spec["root_focus_weight"],
            on_policy_weight=spec["on_policy_weight"],
            max_rollin_steps=spec["rollin_steps"],
            rollin_warmup_steps=args.rollin_warmup_steps,
            train=train,
            validation=validation,
            data_dir=data_dir,
            dataset_sha=dataset_sha,
            metadata=metadata,
            output_dir=output_dir,
            seed=args.seed + spec["seed_offset"],
            initial_state=spec["initial_state"],
            initial_checkpoint_sha256=spec.get("initial_checkpoint_sha256"),
            initial_checkpoint_candidate=spec.get("initial_checkpoint_candidate"),
            initial_step=spec.get("initial_step", 0),
            initial_bytes_seen=spec.get("initial_bytes_seen", 0),
            validation_samples=args.validation_samples,
            eval_interval=args.eval_interval,
        )
        summaries.append(summary)

    # Candidate selection uses validation only. The independent test split is not
    # read until after a winner has been selected and its checkpoint copied.
    healthy = [
        item for item in summaries
        if item["generation_summary"]["greedy_mean_unique_codepoints"] >= 6
        and item["generation_summary"]["greedy_max_repeated_run"] <= 16
        and item["generation_summary"]["raw_valid_utf8_fraction"] >= 0.50
    ]
    pool = healthy if healthy else summaries
    selected = min(
        pool,
        key=lambda item: item["final_validation"]["comparable_composite"],
    )
    selected_model_path = Path(selected["best_checkpoint"]["path"])
    selected_dir = output_dir / "selected"
    selected_dir.mkdir(parents=True, exist_ok=True)
    selected_path = selected_dir / "model.rfs2"
    shutil.copy2(selected_model_path, selected_path)

    test = load_split(data_dir, metadata, "test")
    unigram_test = empirical_unigram_byte_metrics(train, test)
    selected_model, selected_metadata, _ = load_fractal_rfs2(selected_path, device="cpu")
    selected_weights = selected["objective_weights"]
    test_metrics = evaluate_paired(
        selected_model, test, sample_count=384, batch_size=args.batch_size,
        seed=args.seed + 9000,
        teacher_weight=selected_weights["teacher_weight"],
        root_focus_weight=selected_weights["root_focus_weight"],
        on_policy_weight=selected_weights["on_policy_weight"],
    )

    report = {
        "experiment": "HEL Fractal 0.2 multi-work public-domain corpus and autoregressive-context audit",
        "dataset": {
            "source": metadata["source"],
            "manifest_sha256": dataset_sha,
            "train_bytes": train_info["bytes"],
            "validation_bytes": validation_info["bytes"],
            "test_bytes": metadata["languages"]["ru"]["test"]["bytes"],
            "train_documents": len(metadata["documents_by_split"]["train"]),
            "validation_documents": len(metadata["documents_by_split"]["validation"]),
            "test_documents": len(metadata["documents_by_split"]["test"]),
            "split_policy": "whole works held out; no document shared across splits",
            "test_split_used_for_selection": False,
        },
        "legacy_diagnostics": legacy_diagnostics,
        "empirical_unigram_baseline": {
            "validation": unigram_validation,
            "test_after_selection": unigram_test,
            "test_used_for_training_or_selection": False,
        },
        "variants": summaries,
        "selection": {
            "selected_variant": selected["variant"],
            "selected_by_validation_only": True,
            "ranking_metric": "teacher_forcing_ce_plus_0.20_on_policy_ce",
            "selected_comparable_validation_score": selected["final_validation"]["comparable_composite"],
            "generation_health_filter_passed": bool(healthy),
            "filter": {
                "greedy_mean_unique_codepoints_min": 6,
                "greedy_max_repeated_run_max": 16,
                "raw_valid_utf8_fraction_min": 0.50,
            },
            "selected_checkpoint": {
                "path": str(selected_path),
                "bytes": selected_path.stat().st_size,
                "sha256": sha256_file(selected_path),
                "step": selected_metadata.get("training_state", {}).get("step"),
                "rfs2_verify_all": "passed",
            },
        },
        "independent_test_after_selection": {
            "metrics": test_metrics,
            "used_for_training": False,
            "used_for_variant_selection": False,
        },
        "limitations": [
            "The model remains a small 23k-40k parameter research architecture, not a general-purpose language model.",
            "Validation and test are whole-document holdouts from the same public-domain repository; this is broader than a same-document tail but is not a representative modern Russian corpus.",
            "UTF-8-constrained generation guarantees byte validity, not grammaticality or semantic coherence.",
            "CPU benchmark throughput does not predict the user's GPU throughput.",
        ],
    }
    (output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
