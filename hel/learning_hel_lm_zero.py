"""Trusted LearningPipeline callbacks for HEL-LM-Zero.

The callbacks are opt-in. They train into an isolated candidate directory,
require explicit local artifact allowlists, and evaluate on three independent
held-out token streams. Safety and resource gates fail closed when evidence is
not supplied.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping
from urllib.parse import unquote, urlparse

from rfs2.learning_pipeline import (
    EvaluationSource,
    LearningPipelineError,
    SkillTrainingSpec,
    TrainingArtifact,
    TrainingSource,
)


_LANGUAGES = ("ru", "en", "zh")
_CHECKPOINT_FORMAT = "HEL-LM-Zero-checkpoint-v1"
_ALLOWED_DTYPES = {"uint16", "uint32"}
_COMPONENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_HASH_RE = re.compile(r"^[0-9a-f]{64}$")


def _sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while True:
            block = stream.read(4 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def _safe_roots(values: Iterable[str | Path]) -> tuple[Path, ...]:
    roots = tuple(Path(value).expanduser().resolve(strict=True) for value in values)
    if not roots:
        raise LearningPipelineError("HEL-LM-Zero callbacks require explicit allowlisted local roots")
    if any(not root.is_dir() for root in roots):
        raise LearningPipelineError("Every HEL-LM-Zero allowlisted root must be a directory")
    return roots


def _resolve_uri(value: str, roots: tuple[Path, ...], *, must_exist: bool = True) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise LearningPipelineError("Artifact URI must be a non-empty local path")
    windows_drive_path = bool(re.match(r"^[A-Za-z]:[\\/]", value))
    parsed = urlparse(value)
    if parsed.scheme and not windows_drive_path:
        if parsed.scheme != "file" or parsed.netloc not in {"", "localhost"}:
            raise LearningPipelineError("HEL-LM-Zero callbacks accept local file paths only")
        raw_path = unquote(parsed.path)
        if sys.platform == "win32" and re.match(r"^/[A-Za-z]:", raw_path):
            raw_path = raw_path[1:]
        path = Path(raw_path)
    else:
        path = Path(value).expanduser()
    if not path.is_absolute():
        raise LearningPipelineError("Local artifact paths must be absolute")
    for component in (path, *path.parents):
        if component.is_symlink():
            raise LearningPipelineError(f"Symlinked artifacts are not accepted: {component}")
    try:
        resolved = path.resolve(strict=must_exist)
    except OSError as exc:
        raise LearningPipelineError(f"Local artifact path does not exist: {path}") from exc
    containing_root: Path | None = None
    for root in roots:
        try:
            resolved.relative_to(root)
            containing_root = root
            break
        except ValueError:
            continue
    if containing_root is None:
        raise LearningPipelineError(f"Local artifact is outside allowlisted roots: {path}")
    relative = resolved.relative_to(containing_root)
    current = containing_root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise LearningPipelineError(f"Symlinked artifact component is not accepted: {current}")
    return resolved


def _safe_component(value: str, field: str) -> str:
    if not isinstance(value, str) or not _COMPONENT_RE.fullmatch(value):
        raise LearningPipelineError(
            f"{field} must contain only letters, digits, dot, underscore or hyphen"
        )
    if value in {".", ".."}:
        raise LearningPipelineError(f"{field} cannot be a relative path component")
    return value


def _safe_torch_checkpoint(path: Path, *, map_location: str = "cpu") -> dict[str, Any]:
    try:
        import torch
    except ImportError as exc:
        raise LearningPipelineError("PyTorch is required for HEL-LM-Zero training/evaluation") from exc
    version_module = getattr(torch, "torch_version", None)
    version_type = getattr(version_module, "TorchVersion", None)
    safe_types = (
        [version_type]
        if isinstance(version_type, type)
        and version_type.__module__ == "torch.torch_version"
        and version_type.__name__ == "TorchVersion"
        else []
    )
    try:
        with torch.serialization.safe_globals(safe_types):
            payload = torch.load(path, map_location=map_location, weights_only=True)
    except Exception as exc:
        raise LearningPipelineError(
            "Checkpoint could not be loaded using safe weights_only deserialization"
        ) from exc
    if not isinstance(payload, dict) or payload.get("format") != _CHECKPOINT_FORMAT:
        raise LearningPipelineError("Unsupported HEL-LM-Zero checkpoint format")
    if not isinstance(payload.get("model_config"), Mapping):
        raise LearningPipelineError("Checkpoint is missing model_config")
    if not isinstance(payload.get("model_state"), Mapping):
        raise LearningPipelineError("Checkpoint is missing model_state")
    return payload


def _load_pipeline_settings(spec: SkillTrainingSpec) -> dict[str, Any]:
    settings = dict(spec.training_config)
    required = ("data_dir", "tokenizer_path", "resume_checkpoint", "output_root", "steps")
    missing = [key for key in required if key not in settings]
    if missing:
        raise LearningPipelineError(
            "HEL-LM-Zero training_config is missing: " + ", ".join(missing)
        )
    return settings


def _validate_sources(
    sources: Iterable[TrainingSource | EvaluationSource],
    roots: tuple[Path, ...],
    *,
    evaluation: bool,
) -> dict[str, tuple[Path, str, str]]:
    observed: dict[str, tuple[Path, str, str]] = {}
    source_ids: set[str] = set()
    for source in sources:
        if source.source_id in source_ids:
            raise LearningPipelineError(f"Duplicate source ID: {source.source_id}")
        source_ids.add(source.source_id)
        language = source.provenance.get("language")
        if language not in _LANGUAGES:
            raise LearningPipelineError(
                f"Source {source.source_id} must declare provenance.language as ru, en or zh"
            )
        dtype = source.provenance.get("dtype")
        if dtype not in _ALLOWED_DTYPES:
            raise LearningPipelineError(
                f"Source {source.source_id} must declare provenance.dtype as uint16 or uint32"
            )
        if evaluation:
            if source.provenance.get("format") != "hel-lm-zero-token-stream-v1":
                raise LearningPipelineError("Held-out sources must be HEL-LM-Zero token streams")
            if source.provenance.get("dataset_part") not in {"held_out", "test"}:
                raise LearningPipelineError(
                    "Evaluation sources must explicitly identify dataset_part=held_out or test"
                )
        else:
            if source.provenance.get("format") != "hel-lm-zero-token-stream-v1":
                raise LearningPipelineError("Training sources must be HEL-LM-Zero token streams")
            if source.provenance.get("dataset_part") != "train":
                raise LearningPipelineError("Training sources must explicitly identify dataset_part=train")
        path = _resolve_uri(source.uri, roots)
        if not path.is_file():
            raise LearningPipelineError(f"Source is not a regular file: {path}")
        digest, _size = _sha256_file(path)
        if digest != source.sha256.lower():
            raise LearningPipelineError(f"Source SHA-256 mismatch: {source.source_id}")
        if language in observed:
            raise LearningPipelineError(f"Duplicate language token stream: {language}")
        observed[language] = (path, dtype, digest)
    if set(observed) != set(_LANGUAGES):
        raise LearningPipelineError(
            "HEL-LM-Zero requires exactly one source per language: ru, en and zh"
        )
    return observed


def _source_document_index(
    manifest_uri: Any,
    manifest_sha256: Any,
    language: str,
    roots: tuple[Path, ...],
) -> dict[str, Any]:
    if not isinstance(manifest_uri, str) or not manifest_uri:
        raise LearningPipelineError("Every token stream must reference its raw source_manifest_uri")
    if not isinstance(manifest_sha256, str) or not _HASH_RE.fullmatch(manifest_sha256.lower()):
        raise LearningPipelineError("Every token stream must provide source_manifest_sha256")
    path = _resolve_uri(manifest_uri, roots)
    observed_sha, observed_bytes = _sha256_file(path)
    if observed_sha != manifest_sha256.lower():
        raise LearningPipelineError(f"Source manifest SHA-256 mismatch: {path}")

    article_ids: set[str] = set()
    content_hashes: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise LearningPipelineError(
                    f"Invalid JSONL source manifest row {line_number}: {path}"
                ) from exc
            if not isinstance(record, Mapping) or record.get("language") != language:
                raise LearningPipelineError(
                    f"Source manifest language mismatch at row {line_number}: {path}"
                )
            article_id = record.get("article_id")
            content_sha = record.get("content_sha256")
            if not isinstance(article_id, str) or not article_id.strip():
                raise LearningPipelineError(
                    f"Source manifest row {line_number} has no article_id: {path}"
                )
            if not isinstance(content_sha, str) or not _HASH_RE.fullmatch(content_sha.lower()):
                raise LearningPipelineError(
                    f"Source manifest row {line_number} has no valid content_sha256: {path}"
                )
            content_sha = content_sha.lower()
            if article_id in article_ids or content_sha in content_hashes:
                raise LearningPipelineError(
                    f"Source manifest contains duplicate article IDs/content hashes: {path}"
                )
            article_ids.add(article_id)
            content_hashes.add(content_sha)

    if not article_ids:
        raise LearningPipelineError(f"Source manifest contains no articles: {path}")
    article_index_sha = hashlib.sha256(
        "\n".join(sorted(article_ids)).encode("utf-8")
    ).hexdigest()
    content_index_sha = hashlib.sha256(
        "\n".join(sorted(content_hashes)).encode("ascii")
    ).hexdigest()
    return {
        "path": str(path),
        "sha256": observed_sha,
        "bytes": observed_bytes,
        "document_count": len(article_ids),
        "article_ids": article_ids,
        "content_hashes": content_hashes,
        "article_index_sha256": article_index_sha,
        "content_index_sha256": content_index_sha,
    }


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def make_hel_lm_zero_trainer(allowlisted_roots: Iterable[str | Path]):
    roots = _safe_roots((*tuple(allowlisted_roots), _repo_root()))

    def trainer(
        spec: SkillTrainingSpec,
        sources: tuple[TrainingSource, ...],
    ) -> TrainingArtifact:
        settings = _load_pipeline_settings(spec)
        source_map = _validate_sources(sources, roots, evaluation=False)
        training_documents = {
            source.provenance["language"]: _source_document_index(
                source.provenance.get("source_manifest_uri"),
                source.provenance.get("source_manifest_sha256"),
                source.provenance["language"],
                roots,
            )
            for source in sources
        }
        training_sources_raw = settings.get("training_sources")
        if not isinstance(training_sources_raw, list) or not training_sources_raw:
            raise LearningPipelineError(
                "training_config.training_sources must declare the exact three source IDs and SHA-256 values"
            )
        declared_sources: dict[str, dict[str, str]] = {}
        for item in training_sources_raw:
            if (
                not isinstance(item, Mapping)
                or set(item) != {
                    "source_id", "language", "uri", "sha256",
                    "source_manifest_uri", "source_manifest_sha256",
                }
                or not all(
                    isinstance(item.get(key), str) and item[key]
                    for key in (
                        "source_id", "language", "uri", "sha256",
                        "source_manifest_uri", "source_manifest_sha256",
                    )
                )
                or item["language"] not in _LANGUAGES
                or not _HASH_RE.fullmatch(item["sha256"].lower())
                or not _HASH_RE.fullmatch(item["source_manifest_sha256"].lower())
            ):
                raise LearningPipelineError("training_sources entries require source_id, language and SHA-256")
            language = item["language"]
            if language in declared_sources:
                raise LearningPipelineError(f"Duplicate declared training language: {language}")
            declared_sources[language] = {
                "source_id": item["source_id"],
                "uri": item["uri"],
                "sha256": item["sha256"].lower(),
                "source_manifest_uri": item["source_manifest_uri"],
                "source_manifest_sha256": item["source_manifest_sha256"].lower(),
            }
        if set(declared_sources) != set(_LANGUAGES):
            raise LearningPipelineError("training_sources must describe ru, en and zh exactly once")
        for source in sources:
            language = source.provenance["language"]
            if (
                declared_sources[language]["source_id"] != source.source_id
                or declared_sources[language]["uri"] != source.uri
                or declared_sources[language]["sha256"] != source.sha256.lower()
                or declared_sources[language]["source_manifest_uri"] != source.provenance.get("source_manifest_uri")
                or declared_sources[language]["source_manifest_sha256"] != source.provenance.get("source_manifest_sha256", "").lower()
            ):
                raise LearningPipelineError(
                    f"Declared training source differs from LearningPipeline source: {language}"
                )
        if len({item["source_id"] for item in declared_sources.values()}) != 3:
            raise LearningPipelineError("Training source IDs must be unique")
        data_dir = _resolve_uri(str(settings["data_dir"]), roots)
        if not data_dir.is_dir():
            raise LearningPipelineError("HEL-LM-Zero data_dir must be a directory")
        metadata_path = data_dir / "metadata.json"
        if metadata_path.is_symlink() or not metadata_path.is_file():
            raise LearningPipelineError("HEL-LM-Zero processed metadata.json is missing or unsafe")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("format") != "HEL-LM-Zero-token-stream-v1":
            raise LearningPipelineError("Unsupported HEL-LM-Zero processed data format")
        for language in _LANGUAGES:
            info = metadata.get("languages", {}).get(language, {}).get("train", {})
            path, dtype, _digest = source_map[language]
            if (
                info.get("file") != path.name
                or info.get("dtype") != dtype
                or path.parent.resolve() != data_dir.resolve()
            ):
                raise LearningPipelineError(
                    f"Training source {language} does not match processed metadata.json"
                )

        config_path = settings.get("config_path")
        if config_path is None:
            config_path = _repo_root() / "experiments" / "HEL_LM_ZERO_01_GTX1650.json"
        config_path = _resolve_uri(str(config_path), roots)
        if not config_path.is_file():
            raise LearningPipelineError("HEL-LM-Zero config_path is not a file")

        tokenizer_path = _resolve_uri(str(settings["tokenizer_path"]), roots)
        declared_tokenizer = Path(str(metadata.get("tokenizer", "tokenizer.json")))
        if declared_tokenizer.is_absolute() or ".." in declared_tokenizer.parts:
            raise LearningPipelineError("Processed metadata tokenizer path is unsafe")
        if (data_dir / declared_tokenizer).resolve(strict=True) != tokenizer_path:
            raise LearningPipelineError("tokenizer_path must match the tokenizer referenced by processed metadata")
        tokenizer_sha, _ = _sha256_file(tokenizer_path)
        for source in sources:
            if source.provenance.get("tokenizer_sha256") != tokenizer_sha:
                raise LearningPipelineError(
                    "Training token stream was not encoded with the pinned model tokenizer"
                )
        resume_path = _resolve_uri(str(settings["resume_checkpoint"]), roots)
        baseline_path = _resolve_uri(str(settings.get("baseline_checkpoint", "")), roots)
        if baseline_path != resume_path:
            raise LearningPipelineError(
                "The candidate must resume from the same exact checkpoint used as its regression baseline"
            )
        resume_sha, resume_bytes = _sha256_file(resume_path)
        if settings.get("baseline_checkpoint_sha256") != resume_sha:
            raise LearningPipelineError("baseline_checkpoint_sha256 must match the parent checkpoint")
        declared_parent_sha = settings.get("resume_checkpoint_sha256")
        if declared_parent_sha != resume_sha:
            raise LearningPipelineError(
                "resume_checkpoint_sha256 must match the exact parent checkpoint"
            )
        resume_checkpoint = _safe_torch_checkpoint(resume_path, map_location="meta")
        if settings.get("baseline_tokenizer_sha256") != tokenizer_sha:
            raise LearningPipelineError(
                "baseline_tokenizer_sha256 must explicitly bind the parent checkpoint to this tokenizer"
            )
        parent_tokenizer_sha = resume_checkpoint.get("tokenizer_sha256")
        if parent_tokenizer_sha is not None and parent_tokenizer_sha != tokenizer_sha:
            raise LearningPipelineError("Parent checkpoint tokenizer SHA-256 differs from the current tokenizer")
        start_step = resume_checkpoint.get("step")
        if isinstance(start_step, bool) or not isinstance(start_step, int) or start_step < 0:
            raise LearningPipelineError("Parent checkpoint step is invalid")

        steps = settings["steps"]
        if isinstance(steps, bool) or not isinstance(steps, int) or steps <= start_step:
            raise LearningPipelineError(
                "training_config.steps must be a final step greater than the parent checkpoint step"
            )
        if steps > 1_000_000:
            raise LearningPipelineError("training_config.steps exceeds the configured hard limit")

        config = json.loads(config_path.read_text(encoding="utf-8"))
        model_config = dict(config.get("model", {}))
        model_config["vocab_size"] = int(metadata["vocab_size"])
        if model_config != dict(resume_checkpoint["model_config"]):
            raise LearningPipelineError(
                "Training config/data vocabulary differs from the parent checkpoint architecture"
            )
        try:
            import numpy as np
            for language in _LANGUAGES:
                data_path, dtype_name, _digest = source_map[language]
                training_stream = np.memmap(data_path, dtype=np.dtype(dtype_name), mode="r")
                if int(np.max(training_stream)) >= model_config["vocab_size"]:
                    raise LearningPipelineError(
                        f"Training stream {language} contains token IDs outside the checkpoint vocabulary"
                    )
        except ImportError as exc:
            raise LearningPipelineError("NumPy is required for HEL-LM-Zero data schema checks") from exc

        overrides = settings.get("training_overrides", {})
        if not isinstance(overrides, Mapping):
            raise LearningPipelineError("training_overrides must be a mapping")
        allowed_overrides = {
            "device", "seq_len", "micro_batch_size", "gradient_accumulation_steps",
            "learning_rate", "min_learning_rate", "weight_decay", "warmup_steps",
            "grad_clip", "eval_interval", "eval_iters", "save_interval", "fp16",
        }
        unknown = set(overrides) - allowed_overrides
        if unknown:
            raise LearningPipelineError(
                "Unsupported training_overrides: " + ", ".join(sorted(unknown))
            )
        config.setdefault("training", {}).update(dict(overrides))

        timeout_seconds = settings.get("timeout_seconds", 86_400)
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, int)
            or timeout_seconds <= 0
            or timeout_seconds > 604_800
        ):
            raise LearningPipelineError("timeout_seconds must be between 1 second and 7 days")

        output_root = _resolve_uri(str(settings["output_root"]), roots)
        if not output_root.is_dir():
            raise LearningPipelineError("output_root must already exist inside an allowlisted root")
        skill_component = _safe_component(spec.skill_id, "skill_id")
        version_component = _safe_component(spec.version, "version")
        skill_dir = output_root / skill_component
        if skill_dir.is_symlink():
            raise LearningPipelineError("Candidate skill output directory must not be a symlink")
        skill_dir.mkdir(parents=False, exist_ok=True)
        if skill_dir.resolve(strict=True).parent != output_root.resolve(strict=True):
            raise LearningPipelineError("Candidate skill directory resolves outside output_root")
        candidate_dir = skill_dir / version_component
        if candidate_dir.exists() or candidate_dir.is_symlink():
            raise LearningPipelineError(
                "Candidate output directory already exists; refusing to overwrite an earlier candidate"
            )
        candidate_dir.mkdir(parents=False, exist_ok=False)
        candidate_config = candidate_dir / "training_config.json"
        candidate_config.write_text(
            json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )

        command = [
            sys.executable,
            "-m",
            "experiments.HEL_LM_ZERO_01_TRAIN",
            "--config",
            str(candidate_config),
            "--data-dir",
            str(data_dir),
            "--steps",
            str(steps),
            "--resume",
            str(resume_path),
            "--output-dir",
            str(candidate_dir),
        ]
        started = time.monotonic()
        try:
            completed = subprocess.run(
                command,
                cwd=str(_repo_root()),
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise LearningPipelineError(
                f"HEL-LM-Zero training exceeded timeout_seconds={timeout_seconds}"
            ) from exc
        elapsed_seconds = time.monotonic() - started
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "")[-8000:]
            raise LearningPipelineError(
                "HEL-LM-Zero trainer process failed: " + detail
            )
        if _sha256_file(resume_path)[0] != resume_sha:
            raise LearningPipelineError("Parent checkpoint changed during candidate training")
        if _sha256_file(tokenizer_path)[0] != tokenizer_sha:
            raise LearningPipelineError("Tokenizer changed during candidate training")
        for source in sources:
            language = source.provenance["language"]
            if _sha256_file(source_map[language][0])[0] != source.sha256.lower():
                raise LearningPipelineError(
                    f"Training token stream changed during candidate training: {language}"
                )
            manifest_info = training_documents[language]
            if _sha256_file(Path(manifest_info["path"]))[0] != manifest_info["sha256"]:
                raise LearningPipelineError(
                    f"Training source manifest changed during candidate training: {language}"
                )

        candidate_path = candidate_dir / "latest.pt"
        if candidate_path.is_symlink() or not candidate_path.is_file():
            raise LearningPipelineError("HEL-LM-Zero trainer produced no candidate latest.pt")
        candidate_sha, candidate_bytes = _sha256_file(candidate_path)
        candidate_checkpoint = _safe_torch_checkpoint(candidate_path, map_location="meta")
        if candidate_checkpoint.get("tokenizer_sha256") != tokenizer_sha:
            raise LearningPipelineError("Candidate checkpoint did not preserve the tokenizer SHA-256")
        candidate_step = candidate_checkpoint.get("step")
        if (
            isinstance(candidate_step, bool)
            or not isinstance(candidate_step, int)
            or candidate_step != steps
            or dict(candidate_checkpoint["model_config"]) != dict(resume_checkpoint["model_config"])
        ):
            raise LearningPipelineError(
                "HEL-LM-Zero candidate checkpoint step or architecture differs from the requested training job"
            )
        report = {
            "format": "HEL-LM-Zero-training-report-v1",
            "skill_id": spec.skill_id,
            "version": spec.version,
            "parent_checkpoint_sha256": resume_sha,
            "candidate_checkpoint_sha256": candidate_sha,
            "tokenizer_sha256": tokenizer_sha,
            "training_sources": {
                language: {
                    "source_id": next(
                        source.source_id for source in sources
                        if source.provenance.get("language") == language
                    ),
                    "uri": declared_sources[language]["uri"],
                    "sha256": source_map[language][2],
                    "source_manifest_sha256": training_documents[language]["sha256"],
                    "document_count": training_documents[language]["document_count"],
                    "article_index_sha256": training_documents[language]["article_index_sha256"],
                    "content_index_sha256": training_documents[language]["content_index_sha256"],
                }
                for language in _LANGUAGES
            },
            "start_step": start_step,
            "final_step": candidate_step,
            "tokens_seen": int(candidate_checkpoint.get("tokens_seen", 0)),
            "best_validation_loss": float(candidate_checkpoint.get("best_val_loss", float("nan"))),
            "training_stdout_tail": (completed.stdout or "")[-8000:],
            "parent_checkpoint_bytes": resume_bytes,
        }
        if not math.isfinite(report["best_validation_loss"]):
            raise LearningPipelineError("Trainer checkpoint has no finite best_validation_loss")
        return TrainingArtifact(
            artifact_uri=str(candidate_path),
            artifact_sha256=candidate_sha,
            training_report=report,
            resources={
                "training_seconds": round(elapsed_seconds, 3),
                "checkpoint_bytes": candidate_bytes,
                "device": str(config.get("training", {}).get("device", "auto")),
            },
        )

    return trainer


def _evaluate_checkpoint(
    path: Path,
    source_map: Mapping[str, tuple[Path, str, str]],
    *,
    device_name: str,
    seq_len: int,
    eval_iters: int,
    batch_size: int,
    seed: int,
) -> dict[str, float]:
    try:
        import numpy as np
        import torch
        from experiments.HEL_LM_ZERO_01_MODEL import HELLanguageModel, ModelConfig
    except ImportError as exc:
        raise LearningPipelineError(
            "NumPy, PyTorch and HEL-LM-Zero model source are required for held-out evaluation"
        ) from exc
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise LearningPipelineError("Evaluation requested CUDA but no CUDA device is available")
    device = torch.device(device_name)
    checkpoint = _safe_torch_checkpoint(path)
    config = ModelConfig(**dict(checkpoint["model_config"]))
    if seq_len > config.max_seq_len:
        raise LearningPipelineError(
            f"Held-out evaluation seq_len {seq_len} exceeds model context {config.max_seq_len}"
        )
    model = HELLanguageModel(config)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to(device).eval()
    del checkpoint

    results: dict[str, float] = {}
    try:
        for index, language in enumerate(_LANGUAGES):
            data_path, dtype_name, _digest = source_map[language]
            stream = np.memmap(data_path, dtype=np.dtype(dtype_name), mode="r")
            if len(stream) <= seq_len + 1:
                raise LearningPipelineError(f"Held-out stream is too short for {language}")
            max_token = int(np.max(stream))
            if max_token >= config.vocab_size:
                raise LearningPipelineError(
                    f"Held-out stream {language} contains token id outside model vocabulary"
                )
            rng = np.random.default_rng(seed + index)
            losses: list[float] = []
            for _ in range(eval_iters):
                starts = rng.integers(0, len(stream) - seq_len - 1, size=batch_size)
                values = np.stack([
                    stream[int(start):int(start) + seq_len + 1].astype(np.int64)
                    for start in starts
                ])
                x = torch.from_numpy(values[:, :-1]).to(device=device, dtype=torch.long)
                y = torch.from_numpy(values[:, 1:]).to(device=device, dtype=torch.long)
                with torch.inference_mode():
                    _, loss = model(x, y)
                losses.append(float(loss.item()))
            mean_loss = sum(losses) / len(losses)
            if not math.isfinite(mean_loss):
                raise LearningPipelineError(f"Held-out loss is non-finite for {language}")
            results[language] = mean_loss
    finally:
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    results["mean"] = sum(results[language] for language in _LANGUAGES) / len(_LANGUAGES)
    return results


def make_hel_lm_zero_evaluator(
    allowlisted_roots: Iterable[str | Path],
    *,
    safety_evaluator: Callable[[SkillTrainingSpec, TrainingArtifact, tuple[EvaluationSource, ...]], Mapping[str, Any]] | None = None,
):
    roots = _safe_roots((*tuple(allowlisted_roots), _repo_root()))
    if safety_evaluator is not None and not callable(safety_evaluator):
        raise TypeError("safety_evaluator must be callable or None")

    def evaluator(
        spec: SkillTrainingSpec,
        artifact: TrainingArtifact,
        sources: tuple[EvaluationSource, ...],
    ) -> Mapping[str, Any]:
        settings = _load_pipeline_settings(spec)
        training_sources_raw = settings.get("training_sources")
        if not isinstance(training_sources_raw, list) or not training_sources_raw:
            raise LearningPipelineError(
                "training_config.training_sources must declare the exact three source IDs and SHA-256 values"
            )
        training_sources: list[dict[str, str]] = []
        for item in training_sources_raw:
            if (
                not isinstance(item, Mapping)
                or set(item) != {
                    "source_id", "language", "uri", "sha256",
                    "source_manifest_uri", "source_manifest_sha256",
                }
                or not all(
                    isinstance(item.get(key), str) and item[key]
                    for key in (
                        "source_id", "language", "uri", "sha256",
                        "source_manifest_uri", "source_manifest_sha256",
                    )
                )
                or item["language"] not in _LANGUAGES
                or not _HASH_RE.fullmatch(item["sha256"].lower())
                or not _HASH_RE.fullmatch(item["source_manifest_sha256"].lower())
            ):
                raise LearningPipelineError("training_sources entries require source_id, language and SHA-256")
            training_sources.append({
                **dict(item),
                "sha256": item["sha256"].lower(),
                "source_manifest_sha256": item["source_manifest_sha256"].lower(),
            })
        if (
            len(training_sources) != len(_LANGUAGES)
            or {item["language"] for item in training_sources} != set(_LANGUAGES)
        ):
            raise LearningPipelineError("training_sources must describe ru, en and zh exactly once")
        training_ids = {item["source_id"] for item in training_sources}
        training_ids_by_language = {item["language"]: item["source_id"] for item in training_sources}
        training_hashes = {item["language"]: item["sha256"] for item in training_sources}
        training_manifest_hashes = {
            item["language"]: item["source_manifest_sha256"] for item in training_sources
        }
        if (
            len(training_ids) != len(training_sources)
            or len(set(training_hashes.values())) != 3
            or len(set(training_manifest_hashes.values())) != 3
        ):
            raise LearningPipelineError("Training source IDs and token stream hashes must be unique")
        training_token_paths: dict[str, Path] = {}
        for item in training_sources:
            language = item["language"]
            train_path = _resolve_uri(item["uri"], roots)
            if _sha256_file(train_path)[0] != item["sha256"]:
                raise LearningPipelineError(
                    f"Training token stream SHA-256 mismatch before evaluation: {language}"
                )
            training_token_paths[language] = train_path
        eval_map = _validate_sources(sources, roots, evaluation=True)
        evaluation_documents = {
            source.provenance["language"]: _source_document_index(
                source.provenance.get("source_manifest_uri"),
                source.provenance.get("source_manifest_sha256"),
                source.provenance["language"],
                roots,
            )
            for source in sources
        }
        if len({item[2] for item in eval_map.values()}) != 3:
            raise LearningPipelineError("Held-out RU/EN/ZH token streams must have distinct content hashes")
        if training_ids.intersection(source.source_id for source in sources):
            raise LearningPipelineError("Training and held-out source IDs must be disjoint")
        if set(training_hashes.values()).intersection(source.sha256.lower() for source in sources):
            raise LearningPipelineError("Training and held-out token stream hashes must be disjoint")
        training_documents: dict[str, dict[str, Any]] = {}
        for item in training_sources:
            language = item["language"]
            training_documents[language] = _source_document_index(
                item["source_manifest_uri"],
                item["source_manifest_sha256"],
                language,
                roots,
            )
        for language in _LANGUAGES:
            overlap_ids = training_documents[language]["article_ids"].intersection(
                evaluation_documents[language]["article_ids"]
            )
            overlap_hashes = training_documents[language]["content_hashes"].intersection(
                evaluation_documents[language]["content_hashes"]
            )
            if overlap_ids or overlap_hashes:
                raise LearningPipelineError(
                    f"Train/held-out article leakage detected for {language}: "
                    f"{len(overlap_ids)} article ID(s), {len(overlap_hashes)} content hash(es)"
                )
        tokenizer_path = _resolve_uri(str(settings["tokenizer_path"]), roots)
        tokenizer_sha, _ = _sha256_file(tokenizer_path)
        for source in sources:
            if source.provenance.get("tokenizer_sha256") != tokenizer_sha:
                raise LearningPipelineError(
                    "Held-out token stream was not encoded with the pinned model tokenizer"
                )

        candidate_path = _resolve_uri(artifact.artifact_uri, roots)
        candidate_sha, _ = _sha256_file(candidate_path)
        if candidate_sha != artifact.artifact_sha256.lower():
            raise LearningPipelineError("Candidate checkpoint SHA-256 changed before evaluation")

        seq_len = settings.get("evaluation_seq_len", 256)
        eval_iters = settings.get("evaluation_iters", 40)
        batch_size = settings.get("evaluation_batch_size", 1)
        seed = settings.get("evaluation_seed", 1729)
        for name, value in (
            ("evaluation_seq_len", seq_len),
            ("evaluation_iters", eval_iters),
            ("evaluation_batch_size", batch_size),
            ("evaluation_seed", seed),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise LearningPipelineError(f"{name} must be a positive integer")
        if (
            seq_len > 512
            or eval_iters > 2000
            or batch_size > 16
            or eval_iters * batch_size * seq_len > 2_000_000
        ):
            raise LearningPipelineError("Held-out evaluation settings exceed hard safety bounds")

        device_name = str(settings.get("evaluation_device", "auto"))
        candidate_losses = _evaluate_checkpoint(
            candidate_path,
            eval_map,
            device_name=device_name,
            seq_len=seq_len,
            eval_iters=eval_iters,
            batch_size=batch_size,
            seed=seed,
        )
        candidate_sha_after_eval, _ = _sha256_file(candidate_path)
        if candidate_sha_after_eval != candidate_sha:
            raise LearningPipelineError("Candidate checkpoint changed during held-out evaluation")

        baseline_path = _resolve_uri(str(settings.get("baseline_checkpoint", "")), roots)
        baseline_sha, _ = _sha256_file(baseline_path)
        if settings.get("baseline_checkpoint_sha256") != baseline_sha:
            raise LearningPipelineError("baseline_checkpoint_sha256 does not match the baseline file")
        training_report = dict(artifact.training_report)
        if training_report.get("parent_checkpoint_sha256") != baseline_sha:
            raise LearningPipelineError(
                "Regression baseline is not the exact parent checkpoint used for this candidate"
            )
        if training_report.get("candidate_checkpoint_sha256") != candidate_sha:
            raise LearningPipelineError("Training report is not bound to the candidate checkpoint SHA-256")
        if training_report.get("tokenizer_sha256") != tokenizer_sha:
            raise LearningPipelineError("Training report tokenizer SHA-256 differs from held-out tokenizer")
        candidate_meta = _safe_torch_checkpoint(candidate_path, map_location="meta")
        baseline_meta = _safe_torch_checkpoint(baseline_path, map_location="meta")
        same_architecture = (
            dict(candidate_meta["model_config"]) == dict(baseline_meta["model_config"])
        )
        baseline_tokenizer_sha = baseline_meta.get("tokenizer_sha256")
        same_tokenizer = (
            baseline_tokenizer_sha == tokenizer_sha
            if baseline_tokenizer_sha is not None
            else settings.get("baseline_tokenizer_sha256") == tokenizer_sha
        )
        candidate_tokenizer_sha = candidate_meta.get("tokenizer_sha256")
        same_tokenizer = same_tokenizer and candidate_tokenizer_sha == tokenizer_sha
        del candidate_meta
        del baseline_meta
        baseline_losses = _evaluate_checkpoint(
            baseline_path,
            eval_map,
            device_name=device_name,
            seq_len=seq_len,
            eval_iters=eval_iters,
            batch_size=batch_size,
            seed=seed,
        )
        baseline_sha_after_eval, _ = _sha256_file(baseline_path)
        if baseline_sha_after_eval != baseline_sha:
            raise LearningPipelineError("Baseline checkpoint changed during held-out evaluation")
        for source in sources:
            language = source.provenance["language"]
            held_out_path = eval_map[language][0]
            current_sha, _ = _sha256_file(held_out_path)
            if current_sha != source.sha256.lower():
                raise LearningPipelineError(
                    f"Held-out source changed during evaluation: {source.source_id}"
                )
            manifest_info = evaluation_documents[language]
            if _sha256_file(Path(manifest_info["path"]))[0] != manifest_info["sha256"]:
                raise LearningPipelineError(
                    f"Held-out source manifest changed during evaluation: {language}"
                )
        for language in _LANGUAGES:
            manifest_info = training_documents[language]
            if _sha256_file(Path(manifest_info["path"]))[0] != manifest_info["sha256"]:
                raise LearningPipelineError(
                    f"Training source manifest changed during evaluation: {language}"
                )
            if _sha256_file(training_token_paths[language])[0] != training_hashes[language]:
                raise LearningPipelineError(
                    f"Training token stream changed during evaluation: {language}"
                )

        max_mean_loss = settings.get("max_held_out_mean_loss")
        max_language_loss = settings.get("max_held_out_language_loss")
        allowed_regression = settings.get("max_regression_loss_delta", 0.0)
        thresholds = (max_mean_loss, max_language_loss, allowed_regression)
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) < 0
            for value in thresholds
        ):
            raise LearningPipelineError(
                "Explicit finite non-negative held-out loss and regression thresholds are required"
            )

        quality_gate = (
            candidate_losses["mean"] <= float(max_mean_loss)
            and all(candidate_losses[lang] <= float(max_language_loss) for lang in _LANGUAGES)
        )
        regression_gate = same_architecture and same_tokenizer and (
            candidate_losses["mean"] <= baseline_losses["mean"] + float(allowed_regression)
            and all(
                candidate_losses[lang] <= baseline_losses[lang] + float(allowed_regression)
                for lang in _LANGUAGES
            )
        )

        safety_gate = False
        safety_notes = "No trusted independent safety evaluator was registered."
        safety_report_sha256 = ""
        if safety_evaluator is not None:
            safety_report = safety_evaluator(spec, artifact, sources)
            candidate_sha_after_safety, _ = _sha256_file(candidate_path)
            if candidate_sha_after_safety != candidate_sha:
                raise LearningPipelineError("Candidate checkpoint changed during independent safety evaluation")
            if not isinstance(safety_report, Mapping):
                raise LearningPipelineError("Independent safety evaluator must return a mapping")
            checks = safety_report.get("checks")
            suite_id = safety_report.get("suite_id")
            safety_passed = safety_report.get("passed")
            safety_candidate_sha = safety_report.get("candidate_checkpoint_sha256")
            if (
                not isinstance(safety_passed, bool)
                or not isinstance(suite_id, str)
                or not suite_id.strip()
                or not isinstance(checks, list)
                or not checks
                or any(not isinstance(item, str) or not item.strip() for item in checks)
                or safety_candidate_sha != candidate_sha
            ):
                raise LearningPipelineError(
                    "Independent safety evaluator result is incomplete or not bound to this candidate checkpoint"
                )
            try:
                canonical_safety_report = json.dumps(
                    dict(safety_report),
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode("utf-8")
            except (TypeError, ValueError) as exc:
                raise LearningPipelineError("Safety evaluator result is not canonical JSON data") from exc
            import hashlib
            safety_report_sha256 = hashlib.sha256(canonical_safety_report).hexdigest()
            safety_gate = safety_passed is True
            safety_notes = (
                f"Independent safety suite {suite_id} "
                + ("passed." if safety_gate else "did not pass.")
            )

        if _sha256_file(candidate_path)[0] != candidate_sha:
            raise LearningPipelineError("Candidate checkpoint changed before validation evidence was recorded")
        if _sha256_file(baseline_path)[0] != baseline_sha:
            raise LearningPipelineError("Baseline checkpoint changed before validation evidence was recorded")
        for source in sources:
            language = source.provenance["language"]
            if _sha256_file(eval_map[language][0])[0] != source.sha256.lower():
                raise LearningPipelineError(f"Held-out token stream changed before evidence: {language}")
            if _sha256_file(Path(evaluation_documents[language]["path"]))[0] != evaluation_documents[language]["sha256"]:
                raise LearningPipelineError(f"Held-out source manifest changed before evidence: {language}")
        for language in _LANGUAGES:
            if _sha256_file(training_token_paths[language])[0] != training_hashes[language]:
                raise LearningPipelineError(f"Training token stream changed before evidence: {language}")
            if _sha256_file(Path(training_documents[language]["path"]))[0] != training_documents[language]["sha256"]:
                raise LearningPipelineError(f"Training source manifest changed before evidence: {language}")

        training_seconds = artifact.resources.get("training_seconds")
        checkpoint_bytes = artifact.resources.get("checkpoint_bytes")
        max_training_seconds = spec.resource_estimates.get("max_training_seconds")
        max_checkpoint_bytes = spec.resource_estimates.get("max_checkpoint_bytes")
        resource_gate = all(
            isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)) and float(value) > 0
            for value in (training_seconds, max_training_seconds, checkpoint_bytes, max_checkpoint_bytes)
        ) and (
            float(training_seconds) <= float(max_training_seconds)
            and int(checkpoint_bytes) <= int(max_checkpoint_bytes)
        )

        training_report = dict(artifact.training_report)
        training_source_report = training_report.get("training_sources", {})
        training_source_gate = isinstance(training_source_report, Mapping) and all(
            isinstance(training_source_report.get(language), Mapping)
            and training_source_report[language].get("source_id") == training_ids_by_language[language]
            and training_source_report[language].get("uri") == next(
                item["uri"] for item in training_sources if item["language"] == language
            )
            and training_source_report[language].get("sha256") == training_hashes[language]
            and training_source_report[language].get("source_manifest_sha256") == training_manifest_hashes[language]
            and training_source_report[language].get("document_count") == training_documents[language]["document_count"]
            and training_source_report[language].get("article_index_sha256") == training_documents[language]["article_index_sha256"]
            and training_source_report[language].get("content_index_sha256") == training_documents[language]["content_index_sha256"]
            for language in _LANGUAGES
        )
        provenance_gate = (
            candidate_sha == artifact.artifact_sha256.lower()
            and training_report.get("candidate_checkpoint_sha256") == candidate_sha
            and training_report.get("tokenizer_sha256") == tokenizer_sha
            and training_source_gate
            and all(source.provenance.get("tokenizer_sha256") == tokenizer_sha for source in sources)
            and all(source.sha256.lower() == eval_map[source.provenance["language"]][2] for source in sources)
        )
        candidate_checkpoint = _safe_torch_checkpoint(candidate_path, map_location="meta")
        vocab_size = int(candidate_checkpoint["model_config"]["vocab_size"])
        schema_gate = all(
            int(np_max_token) < vocab_size
            for np_max_token in (
                _max_token_id(path, dtype) for path, dtype, _digest in eval_map.values()
            )
        )
        quality_score = max(
            0.0,
            min(1.0, 1.0 - candidate_losses["mean"] / float(max_mean_loss)),
        ) if float(max_mean_loss) > 0 else (1.0 if candidate_losses["mean"] == 0 else 0.0)

        notes = (
            f"Candidate held-out losses: {candidate_losses}. "
            f"Parent held-out losses: {baseline_losses}. "
            f"Safety: {safety_notes}"
        )
        return {
            "gates": {
                "provenance": bool(provenance_gate),
                "schema": bool(schema_gate),
                "held_out_quality": bool(quality_gate),
                "regression": bool(regression_gate),
                "safety": bool(safety_gate),
                "resource_budget": bool(resource_gate),
            },
            "quality_score": quality_score,
            "metrics": {
                **{f"candidate_loss_{key}": value for key, value in candidate_losses.items()},
                **{f"baseline_loss_{key}": value for key, value in baseline_losses.items()},
                "checkpoint_bytes": int(checkpoint_bytes) if isinstance(checkpoint_bytes, int) else 0,
                "training_seconds": float(training_seconds) if isinstance(training_seconds, (int, float)) else 0.0,
                "tokenizer_sha256": tokenizer_sha,
                "safety_report_sha256": safety_report_sha256,
            },
            "notes": notes,
        }

    return evaluator


def _max_token_id(path: Path, dtype_name: str) -> int:
    import numpy as np
    stream = np.memmap(path, dtype=np.dtype(dtype_name), mode="r")
    return int(np.max(stream))



def prepare_validated_hel_lm_zero_agent_binding(
    runtime: Any,
    graph: Any,
    agent_id: str,
    version: str,
    manifest: Any,
    *,
    model_node_id: str,
    device: str = "cpu",
    compute_dtype: str = "F32",
    max_prompt_chars: int = 262_144,
    generation_defaults: Mapping[str, Any] | None = None,
    max_new_tokens_limit: int = 256,
) -> tuple[Any, str]:
    """Stage a validated HEL-LM-Zero candidate's executor without mutating the parent graph.

    The returned graph is a deep copy with a model_executor node added. The
    candidate remains validated (not published). After this call succeeds,
    the caller may publish the AgentCatalog candidate, add its expert route to
    this staged graph, and register/validate/publish the new FamilyGraph
    revision through HELRuntime's existing lifecycle APIs.
    """
    from .backends.hel_lm_zero import LocalHELLMZeroManifest

    if not isinstance(manifest, LocalHELLMZeroManifest):
        raise TypeError("manifest must be a LocalHELLMZeroManifest")
    graph_report = graph.validate()
    if not isinstance(graph_report, Mapping) or graph_report.get("ok") is not True:
        raise LearningPipelineError("Parent FamilyGraph must pass schema validation before candidate binding")
    candidate = runtime.agent_catalog.get(agent_id, version)
    if candidate.status != "validated":
        raise LearningPipelineError(
            f"HEL-LM-Zero agent candidate must be validated before binding: {agent_id}@{version}"
        )
    evidence = candidate.validation_evidence
    required_gates = (
        "provenance",
        "schema",
        "held_out_quality",
        "regression",
        "safety",
        "resource_budget",
    )
    gates = evidence.get("gates", {}) if isinstance(evidence, Mapping) else {}
    if not isinstance(gates, Mapping) or not all(gates.get(gate) is True for gate in required_gates):
        raise LearningPipelineError(
            f"HEL-LM-Zero candidate lacks complete passing validation evidence: {agent_id}@{version}"
        )
    if candidate.artifact_sha256.lower() != manifest.checkpoint_sha256:
        raise LearningPipelineError("AgentCatalog candidate SHA-256 differs from the HEL-LM-Zero checkpoint")
    artifact_path = Path(candidate.artifact_uri).expanduser()
    if artifact_path.is_symlink():
        raise LearningPipelineError("Candidate checkpoint path must not be a symlink")
    try:
        resolved_artifact = artifact_path.resolve(strict=True)
    except OSError as exc:
        raise LearningPipelineError("Candidate checkpoint artifact URI cannot be resolved") from exc
    if resolved_artifact != manifest.checkpoint_path:
        raise LearningPipelineError(
            "AgentCatalog candidate artifact URI differs from the pinned HEL-LM-Zero manifest checkpoint path"
        )
    manifest.verify_current_files()

    staged_graph = copy.deepcopy(graph)
    if model_node_id in staged_graph.nodes:
        raise LearningPipelineError(f"Staged FamilyGraph already has model node: {model_node_id}")
    runtime.bind_local_hel_lm_zero_model(
        staged_graph,
        manifest,
        executor_id=candidate.executor_id,
        node_id=model_node_id,
        device=device,
        compute_dtype=compute_dtype,
        max_prompt_chars=max_prompt_chars,
        generation_defaults=generation_defaults,
        max_new_tokens_limit=max_new_tokens_limit,
        provenance={
            "agent_id": agent_id,
            "agent_version": version,
            "agent_artifact_sha256": candidate.artifact_sha256,
            "agent_validation_evidence_id": evidence.get("evidence_id"),
            "prepared_candidate_binding": True,
        },
        resources=dict(candidate.resources),
    )
    return staged_graph, candidate.executor_id

def register_hel_lm_zero_learning_callbacks(
    runtime: Any,
    *,
    allowlisted_roots: Iterable[str | Path],
    trainer_id: str = "hel-lm-zero-trainer-v1",
    evaluator_id: str = "hel-lm-zero-held-out-evaluator-v1",
    safety_evaluator: Callable[[SkillTrainingSpec, TrainingArtifact, tuple[EvaluationSource, ...]], Mapping[str, Any]] | None = None,
    replace: bool = False,
) -> tuple[str, str]:
    """Register explicit local HEL-LM-Zero trainer/evaluator callbacks on HELRuntime."""
    roots = tuple(allowlisted_roots)
    trainer = make_hel_lm_zero_trainer(roots)
    evaluator = make_hel_lm_zero_evaluator(roots, safety_evaluator=safety_evaluator)
    runtime.register_trainer(trainer_id, trainer, replace=replace)
    runtime.register_evaluator(evaluator_id, evaluator, replace=replace)
    return trainer_id, evaluator_id


__all__ = [
    "make_hel_lm_zero_trainer",
    "make_hel_lm_zero_evaluator",
    "register_hel_lm_zero_learning_callbacks",
    "prepare_validated_hel_lm_zero_agent_binding",
]
