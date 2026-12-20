#!/usr/bin/env python3
"""Privacy/credential scanner for tracked RFS2 files and nested ZIP/RAR archives.

The scanner never prints matched values. It reports only repository path,
rule identifier and byte offset. Intended for the read-only GitHub Actions job.
"""
from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Iterable

ROOT = Path(os.environ.get("RFS2_SCAN_ROOT", Path(__file__).resolve().parents[1])).resolve()
SCAN_LABEL = os.environ.get("RFS2_SCAN_LABEL", "main")
MAX_ARCHIVE_DEPTH = 5
MAX_ARCHIVE_FILES = 12000
MAX_EXPANDED_BYTES = 800 * 1024 * 1024

RULES: list[tuple[str, re.Pattern[bytes]]] = [
    ("private-key", re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----", re.I)),
    ("github-token", re.compile(rb"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")),
    ("aws-access-key", re.compile(rb"\bAKIA[0-9A-Z]{16}\b")),
    ("google-api-key", re.compile(rb"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("slack-token", re.compile(rb"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("discord-webhook", re.compile(rb"discord(?:app)?\.com/api/webhooks/[0-9]{8,}/[A-Za-z0-9_-]{20,}", re.I)),
    ("credential-url", re.compile(rb"https?://[^/\s:@]{1,80}:[^/\s@]{6,}@[^/\s]+", re.I)),
    ("bearer-token", re.compile(rb"\bBearer\s+[A-Za-z0-9._~+/-]{24,}", re.I)),
    ("windows-user-path", re.compile(rb"\b[A-Z]:(?:\\|\\\\|/)(?:Users|Documents)(?:\\|\\\\|/)[^\\\s<>]{1,80}(?:\\|\\\\|/)", re.I)),
    ("unix-home-path", re.compile(
        re.escape(b"/" + b"home" + b"/") + rb"[^/\\s]{1,80}|"
        + re.escape(b"/" + b"Users" + b"/") + rb"[^/\\s]{1,80}",
        re.I,
    )),
    ("device-hostname", re.compile(rb"\b(?:DESKTOP|LAPTOP|WIN|PC)-[A-Z0-9-]{4,}\b", re.I)),
    ("email-address", re.compile(rb"\b[A-Z0-9._%+-]{1,64}@[A-Z0-9.-]{1,190}\.[A-Z]{2,24}\b", re.I)),
    ("mac-address", re.compile(rb"\b(?:[0-9A-F]{2}[:-]){5}[0-9A-F]{2}\b", re.I)),
    ("environment-dump", re.compile(rb"\b(?:COMPUTERNAME|USERPROFILE|USERNAME|HOMEDRIVE|HOMEPATH)\s*[:=]\s*[^\s,;]{2,}", re.I)),
]

ARCHIVE_SUFFIXES = {".zip", ".rar", ".7z"}

findings: set[tuple[str, str, int]] = set()
scanned_files = 0
expanded_total = 0


def printable_runs(data: bytes) -> Iterable[bytes]:
    """Return ASCII and UTF-16LE printable runs from arbitrary binary data."""
    yield data
    for match in re.finditer(rb"[\x20-\x7e\r\n\t]{8,}", data):
        yield match.group(0)
    for match in re.finditer(rb"(?:[\x20-\x7e]\x00){8,}", data):
        yield match.group(0).replace(b"\x00", b"")


def scan_bytes(label: str, data: bytes) -> None:
    global scanned_files
    scanned_files += 1
    for view in printable_runs(data):
        for rule, pattern in RULES:
            for match in pattern.finditer(view):
                findings.add((label, rule, match.start()))


def is_zip(data: bytes) -> bool:
    return data.startswith((b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"))


def scan_nested(label: str, data: bytes, depth: int = 0) -> None:
    global expanded_total
    if depth > MAX_ARCHIVE_DEPTH:
        findings.add((label, "archive-depth-limit", 0))
        return

    if is_zip(data):
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                for index, info in enumerate(archive.infolist()):
                    if index >= MAX_ARCHIVE_FILES:
                        findings.add((label, "archive-file-limit", 0))
                        return
                    if info.is_dir():
                        continue
                    expanded_total += info.file_size
                    if expanded_total > MAX_EXPANDED_BYTES:
                        findings.add((label, "archive-expansion-limit", 0))
                        return
                    child_label = f"{label}!/{info.filename}"
                    try:
                        payload = archive.read(info)
                    except Exception:
                        findings.add((child_label, "archive-read-error", 0))
                        continue
                    scan_bytes(child_label, payload)
                    scan_nested(child_label, payload, depth + 1)
        except Exception:
            findings.add((label, "zip-read-error", 0))
        return

    if data.startswith((b"Rar!\x1a\x07", b"7z\xbc\xaf\x27\x1c")):
        if not shutil.which("7z"):
            findings.add((label, "7z-tool-unavailable", 0))
            return
        with tempfile.TemporaryDirectory(prefix="rfs2-security-") as tmp:
            archive_path = Path(tmp) / ("archive" + (".rar" if data.startswith(b"Rar!") else ".7z"))
            out_dir = Path(tmp) / "out"
            out_dir.mkdir()
            archive_path.write_bytes(data)
            result = subprocess.run(
                ["7z", "x", "-y", f"-o{out_dir}", str(archive_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=90,
            )
            if result.returncode not in (0, 1):
                findings.add((label, "archive-extract-error", 0))
                return
            for index, file_path in enumerate(out_dir.rglob("*")):
                if index >= MAX_ARCHIVE_FILES:
                    findings.add((label, "archive-file-limit", 0))
                    break
                if not file_path.is_file():
                    continue
                size = file_path.stat().st_size
                expanded_total += size
                if expanded_total > MAX_EXPANDED_BYTES:
                    findings.add((label, "archive-expansion-limit", 0))
                    break
                try:
                    payload = file_path.read_bytes()
                except OSError:
                    findings.add((label, "archive-read-error", 0))
                    continue
                relative = file_path.relative_to(out_dir).as_posix()
                child_label = f"{label}!/{relative}"
                scan_bytes(child_label, payload)
                scan_nested(child_label, payload, depth + 1)


def tracked_paths() -> list[Path]:
    # GitHub's repository is SHA-256 object-format. GitHub Actions checkout
    # currently expects SHA-1, so the workflow scans a REST API source snapshot.
    # Keep git ls-files for local runs, but fall back to the extracted snapshot.
    git_dir = ROOT / ".git"
    if git_dir.exists():
        result = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if result.returncode == 0:
            paths = []
            for raw in result.stdout.split(b"\x00"):
                if not raw:
                    continue
                candidate = ROOT / os.fsdecode(raw)
                if candidate.is_file():
                    paths.append(candidate)
            return paths

    return sorted(
        path for path in ROOT.rglob("*")
        if path.is_file() and ".git" not in path.relative_to(ROOT).parts
    )

def main() -> int:
    global expanded_total
    paths = tracked_paths()
    for path in paths:
        relative = path.relative_to(ROOT).as_posix()
        if SCAN_LABEL:
            relative = f"{SCAN_LABEL}::{relative}"
        suffix = path.suffix.lower()
        try:
            data = path.read_bytes()
        except OSError:
            findings.add((relative, "file-read-error", 0))
            continue
        scan_bytes(relative, data)
        if suffix in ARCHIVE_SUFFIXES:
            scan_nested(relative, data)

    print(f"Security scan [{SCAN_LABEL}]: {len(paths)} files scanned; archive expansion {expanded_total} bytes.")
    if findings:
        for path, rule, offset in sorted(findings):
            print(f"FINDING {rule} :: {path} :: offset={offset}")
        print(f"Security scan FAILED: {len(findings)} finding(s).")
        return 1
    print("Security scan PASS: no configured secret/PII patterns found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
