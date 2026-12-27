from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .HEL_LM_ZERO_01_MODEL import HELLanguageModel, ModelConfig

def _load_safe_checkpoint(path: Path) -> dict:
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



def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text with a trained HEL-LM checkpoint.")
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/latest.pt"))
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--language", choices=("ru", "en", "zh"), default="ru")
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if not args.tokenizer.exists():
        raise FileNotFoundError(f"Tokenizer not found: {args.tokenizer}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = _load_safe_checkpoint(args.checkpoint)
    config = ModelConfig(**checkpoint["model_config"])
    model = HELLanguageModel(config)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()

    tokenizer_sha = hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
    checkpoint_tokenizer_sha = checkpoint.get("tokenizer_sha256")
    if checkpoint_tokenizer_sha is not None and checkpoint_tokenizer_sha != tokenizer_sha:
        raise ValueError("Checkpoint tokenizer SHA-256 differs from the supplied tokenizer")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise ValueError("Tokenizer vocabulary size differs from the checkpoint model config")
    language_tag = {"ru": "<|ru|>", "en": "<|en|>", "zh": "<|zh|>"}[args.language]
    prompt_ids = tokenizer.encode(language_tag + args.prompt, add_special_tokens=False).ids
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    eos_id = tokenizer.token_to_id("[EOS]")

    output = model.generate(
        input_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k if args.top_k > 0 else None,
        eos_token_id=eos_id,
    )
    print(tokenizer.decode(output[0].tolist(), skip_special_tokens=True))


if __name__ == "__main__":
    main()
