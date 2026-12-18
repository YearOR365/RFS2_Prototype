from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
from pathlib import Path
from typing import Callable


EXPECTED = {
    "rfs2/w16_9_gpu_integrity_runtime.py": "4e5d065c1f4f6df22fdcda591cad326b67ac9aabd375a917373fe00d90738e39",
    "tests/test_rfs2_w16_9_gpu_integrity.py": "3d1f69fe7a50afbfddf2481068c6d53f1b6e2bab8ff5954a30c46e5232f9790e",
}
SUPPORTING_EXPECTED = {
    "rfs2/w16_7_gpu_delta_runtime.py": "c9a2ff06045490a58ae1b01769f9cc05920153d0c2c275e21df6c0f97da086ea",
    "rfs2/w16_8_gpu_resident_runtime.py": "1864d1b7878d398493bd187a15ffe4679392e828ad1d36ed4ac5a5cc6dbde4ea",
}
PATCH_MARKER = "_W16_10_D13_OUTER_ROLLBACK_V1"
TEST_MARKER = "class W169D13RollbackTests(unittest.TestCase):"


PATCHED_FUNCTION = r'''def _patch_hashing_apply() -> tuple[Any, Any]:
    old_apply = w168._apply_gpu_delta_provenance
    old_tiled = w168._apply_tiled_xor_ring
    # The wrapper is synchronous today. Keep the rollback context local to this
    # patch instance and keyed by tensor name; do not introduce another global.
    rollback_contexts: dict[str, tuple[tuple[Any, ...], dict[str, Any]]] = {}

    def apply_with_tensor_context(*args: Any, **kwargs: Any) -> dict[str, Any]:
        global _ACTIVE_TENSOR_NAME
        name = str(args[3] if len(args) > 3 else kwargs["tensor_name"])
        parameter = args[1] if len(args) > 1 else kwargs["parameter"]
        reader = args[2] if len(args) > 2 else kwargs["reader"]
        base_version = str(args[4] if len(args) > 4 else kwargs["base_version"])

        token_before = w167._TRUSTED_RESIDENT.get(name)
        base_token = dict(token_before) if isinstance(token_before, dict) else None
        try:
            expected_base = str(reader.tensors[name]["sha256"][base_version])
        except Exception:
            expected_base = str(base_token.get("sha256")) if base_token else None

        rollback_contexts.pop(name, None)
        _ACTIVE_TENSOR_NAME = name
        try:
            result = old_apply(*args, **kwargs)
            metrics = _HASH_METRICS.get(name)
            if not metrics or not metrics.get("matched"):
                raise RuntimeError(f"GPU chunk SHA-256 verification did not complete for {name}")
            result["target_chunk_sha256_verified_after_gpu_xor"] = True
            result["target_chunk_sha256_count"] = int(metrics["chunk_count"])
            result["target_chunk_sha256_algorithm"] = "SHA-256"
            result["target_sha256_directly_recomputed_after_gpu_xor"] = False
            result["gpu_chunk_hash_seconds"] = float(metrics["gpu_hash_seconds"])
            result["gpu_chunk_hash_expected_h2d_bytes"] = int(metrics["expected_digest_h2d_bytes"])
            result["gpu_chunk_hash_status_d2h_bytes_estimate"] = int(metrics["match_status_d2h_bytes_estimate"])
            return result
        except Exception as primary_exc:
            context = rollback_contexts.pop(name, None)
            if context is None:
                # The lower layer did not complete its XOR+hash boundary. Its
                # existing failure path owns rollback/token invalidation.
                raise

            rollback_args, rollback_kwargs = context
            try:
                # XOR is an involution. Reuse the exact arguments and known-good
                # W16.8 tiled path captured only after Target chunk SHA matched.
                old_tiled(*rollback_args, **rollback_kwargs)

                torch_mod = rollback_args[0]
                resident_bytes = rollback_args[1]
                host_stages = rollback_kwargs.get("host_stages")
                if not host_stages:
                    raise RuntimeError("D13 rollback context has no host staging buffer")
                restored_base = w167._hash_resident_in_tiles(
                    torch_mod,
                    resident_bytes,
                    tile_bytes=int(rollback_kwargs["tile_bytes"]),
                    host_stage=host_stages[0],
                    stream=rollback_kwargs.get("stream"),
                    use_cuda=bool(rollback_kwargs.get("use_cuda", False)),
                )
                if not expected_base or restored_base != expected_base:
                    raise RuntimeError(
                        f"Base rollback SHA-256 mismatch for {name}: "
                        f"{restored_base} != {expected_base}"
                    )
                if base_token is None or base_token.get("sha256") != expected_base:
                    raise RuntimeError(f"Original trusted Base token is unavailable for {name}")

                # In-place XOR+rollback advances PyTorch's version counter.
                # Refresh it only after byte-exact Base SHA verification.
                restored_token = dict(base_token)
                restored_token.update({
                    "sha256": expected_base,
                    "data_ptr": int(parameter.data_ptr()),
                    "version": int(parameter._version),
                    "device": str(parameter.device),
                })
                w167._TRUSTED_RESIDENT[name] = restored_token
            except Exception as rollback_exc:
                # Never leave Target trusted when rollback did not verify.
                w167._TRUSTED_RESIDENT.pop(name, None)
                raise RuntimeError(
                    f"D13 post-apply failure for {name}: "
                    f"{type(primary_exc).__name__}: {primary_exc}; "
                    f"rollback failed: {type(rollback_exc).__name__}: {rollback_exc}"
                ) from rollback_exc
            raise
        finally:
            rollback_contexts.pop(name, None)
            _HASH_METRICS.pop(name, None)
            _ACTIVE_TENSOR_NAME = None

    def tiled_with_hash(*args: Any, **kwargs: Any) -> dict[str, Any]:
        result = old_tiled(*args, **kwargs)
        if not bool(kwargs.get("use_cuda", False)):
            return result
        name = _ACTIVE_TENSOR_NAME
        if not name:
            # This should never happen in the W16.8 runner; fail closed.
            raise RuntimeError("GPU chunk hash was called without an active tensor context")
        resident_bytes = args[1]
        try:
            metrics = _verify_gpu_chunk_hashes(
                args[0], resident_bytes, name,
                chunk_bytes=int(_SIDECAR["manifest"]["chunk_bytes"]),
            )
            if not metrics["matched"]:
                raise ValueError(f"GPU target chunk SHA-256 mismatch for {name}")
            _HASH_METRICS[name] = metrics
            result["gpu_chunk_hash_verified"] = True
            result["gpu_chunk_hash_count"] = int(metrics["chunk_count"])
            result["gpu_chunk_hash_seconds"] = float(metrics["gpu_hash_seconds"])
            result["gpu_chunk_hash_expected_h2d_bytes"] = int(metrics["expected_digest_h2d_bytes"])
            result["gpu_chunk_hash_status_d2h_bytes_estimate"] = int(metrics["match_status_d2h_bytes_estimate"])
            # This context is retained until apply_with_tensor_context returns.
            # If any post-apply bookkeeping fails, the outer wrapper can restore
            # Base and re-establish trust only after a full Base SHA readback.
            rollback_contexts[name] = (tuple(args), dict(kwargs))
            return result
        except Exception:
            # Hash failure occurs before the lower layer publishes its Target
            # trust token. Restore the touched tensor here, as before.
            try:
                old_tiled(*args, **kwargs)
            except Exception as rollback_exc:
                raise RuntimeError(
                    f"GPU target verification failed for {name}; XOR rollback also failed: {rollback_exc}"
                )
            raise

    w168._apply_gpu_delta_provenance = apply_with_tensor_context
    w168._apply_tiled_xor_ring = tiled_with_hash
    return old_apply, old_tiled
'''


TEST_ADDITIONS = r'''

class W169D13RollbackTests(unittest.TestCase):
    def _run_case(self, *, fail_metrics_read: bool = False, fail_rollback: bool = False):
        base = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.uint8)
        delta = np.asarray([0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80], dtype=np.uint8)
        target = torch.bitwise_xor(base, torch.from_numpy(delta.copy()))
        parameter = torch.nn.Parameter(base.clone(), requires_grad=False)
        name = "d13.synthetic.weight"
        base_sha = hashlib.sha256(base.numpy().tobytes()).hexdigest()
        target_sha = hashlib.sha256(target.numpy().tobytes()).hexdigest()
        calls = {"tiled": 0}

        class FailMetricsGet(dict):
            def get(self, key, default=None):
                raise RuntimeError("injected post-apply metrics lookup fault")

        original_apply = w168._apply_gpu_delta_provenance
        original_tiled = w168._apply_tiled_xor_ring
        original_trusted = w167._TRUSTED_RESIDENT
        original_metrics = w169._HASH_METRICS
        original_sidecar = w169._SIDECAR
        original_active = w169._ACTIVE_TENSOR_NAME

        w167._TRUSTED_RESIDENT = {
            name: {
                "sha256": base_sha,
                "data_ptr": int(parameter.data_ptr()),
                "version": int(parameter._version),
                "device": str(parameter.device),
            }
        }
        w169._HASH_METRICS = FailMetricsGet() if fail_metrics_read else {}
        w169._SIDECAR = {"manifest": {"chunk_bytes": 64}}
        w169._ACTIVE_TENSOR_NAME = None

        class Reader:
            tensors = {name: {"sha256": {"base": base_sha, "target": target_sha}}}

        reader = Reader()

        def fake_tiled(torch_mod, resident_bytes, delta_host, **kwargs):
            calls["tiled"] += 1
            if fail_rollback and calls["tiled"] == 2:
                raise RuntimeError("injected D13 rollback failure")
            delta_tensor = torch_mod.from_numpy(np.asarray(delta_host, dtype=np.uint8).copy())
            delta_tensor = delta_tensor.to(device=resident_bytes.device)
            torch_mod.bitwise_xor(resident_bytes, delta_tensor, out=resident_bytes)
            return {"tile_count": 1}

        def fake_apply(
            torch_mod, parameter_arg, reader_arg, tensor_name,
            base_version, target_version, **kwargs
        ):
            resident = parameter_arg.detach().view(torch_mod.uint8).reshape(-1)
            w168._apply_tiled_xor_ring(
                torch_mod,
                resident,
                delta,
                tile_bytes=8,
                device_tile=torch_mod.empty(8, dtype=torch_mod.uint8),
                host_stages=[torch_mod.empty(8, dtype=torch_mod.uint8)],
                stream=None,
                use_cuda=True,
            )
            w167._TRUSTED_RESIDENT[tensor_name] = {
                "sha256": target_sha,
                "data_ptr": int(parameter_arg.data_ptr()),
                "version": int(parameter_arg._version),
                "device": str(parameter_arg.device),
            }
            return {"tensor": tensor_name, "committed": True}

        def fake_resident_hash(torch_mod, resident_bytes, **kwargs):
            return hashlib.sha256(resident_bytes.detach().cpu().numpy().tobytes()).hexdigest()

        outcome = {"result": None, "exception": None, "target_bytes": target.cpu().tolist()}
        try:
            w168._apply_gpu_delta_provenance = fake_apply
            w168._apply_tiled_xor_ring = fake_tiled
            w169._patch_hashing_apply()
            hash_metrics = {
                "matched": True,
                "chunk_count": 1,
                "gpu_hash_seconds": 0.001,
                "expected_digest_h2d_bytes": 32,
                "match_status_d2h_bytes_estimate": 4,
            }
            with mock.patch.object(w169, "_verify_gpu_chunk_hashes", return_value=hash_metrics), \
                 mock.patch.object(w167, "_hash_resident_in_tiles", side_effect=fake_resident_hash):
                try:
                    outcome["result"] = w168._apply_gpu_delta_provenance(
                        torch,
                        parameter,
                        reader,
                        name,
                        "base",
                        "target",
                        groups={},
                        counts={},
                        executor=None,
                        workers=1,
                        device_tile=torch.empty(8, dtype=torch.uint8),
                        host_stage=torch.empty(8, dtype=torch.uint8),
                        tile_bytes=8,
                        transfer_stream=None,
                    )
                except Exception as exc:
                    outcome["exception"] = exc

            token = w167._TRUSTED_RESIDENT.get(name)
            outcome.update({
                "bytes": parameter.detach().cpu().tolist(),
                "token": dict(token) if token else None,
                "calls": calls["tiled"],
                "base_sha": base_sha,
                "target_sha": target_sha,
                "trust_matches_base": w167._trusted_base_matches(parameter, name, base_sha)[0],
                "trust_matches_target": w167._trusted_base_matches(parameter, name, target_sha)[0],
                "metrics_left": name in w169._HASH_METRICS,
                "active_name": w169._ACTIVE_TENSOR_NAME,
            })
        finally:
            w168._apply_gpu_delta_provenance = original_apply
            w168._apply_tiled_xor_ring = original_tiled
            w167._TRUSTED_RESIDENT = original_trusted
            w169._HASH_METRICS = original_metrics
            w169._SIDECAR = original_sidecar
            w169._ACTIVE_TENSOR_NAME = original_active
        return outcome

    def test_post_apply_exception_rolls_back_and_restores_base_trust(self):
        got = self._run_case(fail_metrics_read=True)
        self.assertIsInstance(got["exception"], RuntimeError)
        self.assertIn("injected post-apply metrics lookup fault", str(got["exception"]))
        self.assertEqual(got["calls"], 2)
        self.assertEqual(got["bytes"], [1, 2, 3, 4, 5, 6, 7, 8])
        self.assertEqual(got["token"]["sha256"], got["base_sha"])
        self.assertTrue(got["trust_matches_base"])
        self.assertFalse(got["trust_matches_target"])
        self.assertFalse(got["metrics_left"])
        self.assertIsNone(got["active_name"])

    def test_successful_apply_keeps_target_and_clears_transient_metrics(self):
        got = self._run_case()
        self.assertIsNone(got["exception"])
        self.assertEqual(got["calls"], 1)
        self.assertEqual(got["bytes"], got["target_bytes"])
        self.assertEqual(got["token"]["sha256"], got["target_sha"])
        self.assertTrue(got["trust_matches_target"])
        self.assertFalse(got["metrics_left"])
        self.assertIsNone(got["active_name"])

    def test_rollback_failure_invalidates_resident_trust(self):
        got = self._run_case(fail_metrics_read=True, fail_rollback=True)
        self.assertIsInstance(got["exception"], RuntimeError)
        self.assertIn("rollback failed", str(got["exception"]))
        self.assertEqual(got["calls"], 2)
        self.assertIsNone(got["token"])
        self.assertFalse(got["trust_matches_base"])
        self.assertFalse(got["trust_matches_target"])
        self.assertFalse(got["metrics_left"])
        self.assertIsNone(got["active_name"])
'''


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _patch_runtime(source: str) -> str:
    if PATCH_MARKER in source:
        return source
    pattern = re.compile(
        r"(?ms)^def _patch_hashing_apply\(\) -> tuple\[Any, Any\]:\n.*?(?=^def run\(args: argparse\.Namespace\) -> dict\[str, Any\]:)"
    )
    updated, count = pattern.subn(PATCHED_FUNCTION.rstrip() + "\n\n", source)
    if count != 1:
        raise RuntimeError(f"Expected exactly one _patch_hashing_apply block; found {count}")
    return updated.replace(
        "def _patch_hashing_apply() -> tuple[Any, Any]:",
        f"# {PATCH_MARKER}\ndef _patch_hashing_apply() -> tuple[Any, Any]:",
        1,
    )


def _patch_tests(source: str) -> str:
    if TEST_MARKER in source:
        return source
    import_line = "from rfs2 import w16_9_gpu_integrity_runtime as w169"
    imports = (
        "from rfs2 import w16_7_gpu_delta_runtime as w167\n"
        "from rfs2 import w16_8_gpu_resident_runtime as w168\n"
        + import_line
    )
    if source.count(import_line) != 1:
        raise RuntimeError("Expected one W16.9 test import line")
    updated = source.replace(import_line, imports, 1)
    main_block = '\n\nif __name__ == "__main__":\n    unittest.main(verbosity=2)\n'
    if updated.count(main_block) != 1:
        raise RuntimeError("Expected one unittest main block")
    return updated.replace(main_block, TEST_ADDITIONS + main_block, 1)


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply the guarded W16.10-D13 per-tensor rollback patch")
    parser.add_argument("--source-root", required=True, help="Local RFS2 source root")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--apply", action="store_true", help="Apply patch with source SHA checks and backups")
    action.add_argument("--check", action="store_true", help="Check that the patch and regression tests are installed")
    args = parser.parse_args()

    root = Path(args.source_root).expanduser().resolve()
    for rel, expected_sha in SUPPORTING_EXPECTED.items():
        support_path = root / Path(rel)
        if not support_path.is_file():
            raise FileNotFoundError(f"Required supporting runtime source not found: {support_path}")
        actual_sha = _sha(support_path)
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"Supporting source identity mismatch for {rel}: {actual_sha}; expected {expected_sha}. "
                "No files have been modified."
            )
    targets = {rel: root / Path(rel) for rel in EXPECTED}

    if args.apply:
        runtime_path = targets["rfs2/w16_9_gpu_integrity_runtime.py"]
        tests_path = targets["tests/test_rfs2_w16_9_gpu_integrity.py"]
        if runtime_path.is_file() and tests_path.is_file():
            runtime_text = runtime_path.read_text(encoding="utf-8")
            tests_text = tests_path.read_text(encoding="utf-8")
            runtime_done = PATCH_MARKER in runtime_text
            tests_done = TEST_MARKER in tests_text
            if runtime_done and tests_done:
                print("W16.10-D13 patch is already installed; no files changed.")
                return 0
            if runtime_done != tests_done:
                raise RuntimeError("Partial D13 patch state detected; inspect backups before retrying.")

    if args.check:
        runtime = targets["rfs2/w16_9_gpu_integrity_runtime.py"].read_text(encoding="utf-8")
        tests = targets["tests/test_rfs2_w16_9_gpu_integrity.py"].read_text(encoding="utf-8")
        ok = PATCH_MARKER in runtime and TEST_MARKER in tests
        print("W16.10-D13 patch:", "PRESENT" if ok else "MISSING")
        return 0 if ok else 1

    originals: dict[str, bytes] = {}
    for rel, path in targets.items():
        if not path.is_file():
            raise FileNotFoundError(f"Required source file not found: {path}")
        raw = path.read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if actual != EXPECTED[rel]:
            raise RuntimeError(
                f"Source identity mismatch for {rel}: {actual}; expected {EXPECTED[rel]}. "
                "No files have been modified."
            )
        originals[rel] = raw

    newline_by_path = {
        rel: ("\r\n" if b"\r\n" in raw else "\n")
        for rel, raw in originals.items()
    }
    patched: dict[str, bytes] = {}
    for rel, raw in originals.items():
        text = raw.decode("utf-8")
        normalized = text.replace("\r\n", "\n")
        if rel.endswith("w16_9_gpu_integrity_runtime.py"):
            updated = _patch_runtime(normalized)
        else:
            updated = _patch_tests(normalized)
        patched[rel] = updated.replace("\n", newline_by_path[rel]).encode("utf-8")

    backups: dict[str, Path] = {}
    for rel, path in targets.items():
        backup = path.with_name(path.name + ".w16_10_d13.bak")
        if backup.exists():
            if _sha(backup) != EXPECTED[rel]:
                raise RuntimeError(f"Existing backup is not the expected pristine source: {backup}")
        else:
            backup.write_bytes(originals[rel])
        backups[rel] = backup

    replaced: list[str] = []
    temporary: list[Path] = []
    try:
        for rel, path in targets.items():
            temp = path.with_name(path.name + ".w16_10_d13.tmp")
            temp.write_bytes(patched[rel])
            temporary.append(temp)
        for rel, path in targets.items():
            os.replace(path.with_name(path.name + ".w16_10_d13.tmp"), path)
            replaced.append(rel)
    except Exception:
        for rel in replaced:
            targets[rel].write_bytes(originals[rel])
        raise
    finally:
        for temp in temporary:
            if temp.exists():
                temp.unlink()

    print("W16.10-D13 patch applied.")
    for rel, path in targets.items():
        print(f"{rel}")
        print(f"  SHA256: {_sha(path)}")
        print(f"  Backup: {backups[rel]}")
    print("Next: run tests/test_rfs2_w16_9_gpu_integrity.py with the W16 Python environment.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"W16.10-D13 PATCH ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(2)
