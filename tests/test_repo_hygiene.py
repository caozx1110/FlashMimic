"""Generic repository hygiene, security, privacy, and artifact-size checks."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[1]
MAX_TRACKED_FILE_BYTES = 1_000_000

FORBIDDEN_BINARY_EXTENSIONS = frozenset(
    {".pt", ".pth", ".onnx", ".mp4", ".mov", ".avi", ".pdf", ".bin", ".npz", ".npy", ".ckpt"}
)

# Repository hygiene & anti-leak patterns (avoid literal tokens that self-match).
_PRIV_REPO = "sonic_" + "unilab"
_OLD_NAME = "Flash" + "BFM"
_BAD_TERM = "\u8de8\u672c\u4f53" + "\u63a7\u5236"
_INTERNAL_HOSTS = ("cz-" + "S1", "cz-" + "S2", "cz-" + "WS", "cpu-daily" + "-use", "tencent-" + "vps")

FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("user_home_path", re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/")),
    ("cluster_storage_path", re.compile(r"/(?:data/hdd|inspire)/", re.IGNORECASE)),
    ("local_proxy_url", re.compile(r"127\.0\.0\.1:789\d")),
    ("private_ipv4", re.compile(r"\b(?:192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+)\b")),
    ("internal_host", re.compile(r"\b(?:" + "|".join(re.escape(h) for h in _INTERNAL_HOSTS) + r")\b")),
    ("private_repo_name", re.compile(re.escape(_PRIV_REPO))),
    ("legacy_project_name", re.compile(re.escape(_OLD_NAME))),
    ("forbidden_term", re.compile(re.escape(_BAD_TERM))),
    ("github_token", re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)


def _repo_files() -> list[Path]:
    res = subprocess.run(
        ["git", "ls-files"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode == 0 and res.stdout.strip():
        return [REPO_ROOT / line for line in res.stdout.splitlines() if (REPO_ROOT / line).is_file()]
    return [p for p in sorted(REPO_ROOT.rglob("*")) if p.is_file() and ".git" not in p.parts]


def test_no_forbidden_binaries_or_oversized_files() -> None:
    violations: list[str] = []
    for path in _repo_files():
        rel = path.relative_to(REPO_ROOT)
        if path.name == ".env":
            violations.append(f"committed .env file: {rel}")
        if path.suffix.lower() in FORBIDDEN_BINARY_EXTENSIONS:
            violations.append(f"forbidden binary extension: {rel}")
        size = path.stat().st_size
        if size > MAX_TRACKED_FILE_BYTES:
            violations.append(f"file exceeds 1MB ({size} bytes): {rel}")
    assert not violations, "\n".join(violations)


def test_no_leaked_machine_paths_proxies_or_secrets() -> None:
    violations: list[str] = []
    for path in _repo_files():
        rel = path.relative_to(REPO_ROOT)
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for label, pat in FORBIDDEN_PATTERNS:
                if pat.search(line):
                    violations.append(f"{rel}:{lineno} matched {label}: {line.strip()[:120]}")
    assert not violations, "Repository hygiene violation(s) detected:\n" + "\n".join(violations)
