"""Repository hygiene, security, privacy, single-package, codename, and artifact-size checks."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[1]
MAX_TRACKED_FILE_BYTES = 1_000_000

FORBIDDEN_BINARY_EXTENSIONS = frozenset(
    {".pt", ".pth", ".onnx", ".mp4", ".mov", ".avi", ".pdf", ".bin", ".npz", ".npy", ".ckpt"}
)

_IGNORED_PARTS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "__pycache__",
        "dist",
        "build",
    }
)
_IGNORED_NAMES = frozenset({"uv.lock"})

# Repository hygiene & anti-leak patterns (constructed without literal tokens that self-match).
_PRIV_REPO = "sonic_" + "unilab"
_OLD_NAME = "Flash" + "BFM"
_OLD_PKG = "flashmimic_" + "v2"
_BAD_TERM = "\u8de8\u672c\u4f53" + "\u63a7\u5236"
_INTERNAL_HOSTS = (
    "cz-" + "S1",
    "cz-" + "S2",
    "cz-" + "WS",
    "cpu-daily" + "-use",
    "tencent-" + "vps",
    "lyg" + "2245",
)

FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("user_home_path", re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/")),
    ("cluster_storage_path", re.compile(r"/(?:data/hdd|inspire)/", re.IGNORECASE)),
    ("local_proxy_url", re.compile(r"127\.0\.0\.1:789\d")),
    ("private_ipv4", re.compile(r"\b(?:192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+)\b")),
    ("internal_host", re.compile(r"\b(?:" + "|".join(re.escape(h) for h in _INTERNAL_HOSTS) + r")\b", re.IGNORECASE)),
    ("private_repo_name", re.compile(re.escape(_PRIV_REPO), re.IGNORECASE)),
    ("legacy_project_name", re.compile(re.escape(_OLD_NAME), re.IGNORECASE)),
    ("removed_v2_package_name", re.compile(re.escape(_OLD_PKG), re.IGNORECASE)),
    ("forbidden_term", re.compile(re.escape(_BAD_TERM))),
    ("github_token", re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)

# Repo-wide internal codename & PR/issue number gate (built via concatenation to avoid self-match).
_CODENAME_RE = re.compile(
    r"#" + r"[0-9]{2,}"
    + r"|" + "Stage" + r"[ _-]?3[ABCD]"
    + r"|" + "Phase" + r"[ _-]?1[a-z]"
    + r"|" + "Wave" + r"-?22"
    + r"|" + "model" + r"-?12"
    + r"|\b" + "W" + r"(?:15|30|60|90|120|180)\b"
    + r"|(?<![A-Za-z0-9])" + "F" + r"[56](?![A-Za-z0-9])"
    + r"|(?<![A-Za-z0-9])" + "M" + r"5(?:-AnnealFlat)?(?![A-Za-z0-9])"
    + r"|(?<![A-Za-z0-9])" + "K" + r"7(?![A-Za-z0-9])"
    + r"|(?<![A-Za-z0-9])" + "v16" + r"1(?![A-Za-z0-9])"
    + r"|(?<![A-Za-z0-9])" + "v1" + r"[23](?![A-Za-z0-9])"
    + r"|(?<![A-Za-z0-9])" + "emr" + r"-v[0-9]+(?![A-Za-z0-9])"
    + r"|(?<![A-Za-z0-9])" + "dly" + r"0(?![A-Za-z0-9])"
    + r"|(?<![A-Za-z0-9])" + "blind" + r"0(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# Removed legacy module paths that must never be imported or referenced anywhere.
_REMOVED_LEGACY_MODULES: tuple[str, ...] = (
    "flashmimic.tasks." + "lazy_motion_loader",
    "flashmimic.tasks." + "tensor_command",
    "flashmimic.tasks." + "motion_base",
    "flashmimic.tasks." + "observations",
    "flashmimic.algorithms." + "runner",
    "flashmimic.algorithms." + "async_checkpoint",
    "flashmimic.algorithms." + "lifecycle",
    "flashmimic.algorithms." + "loop_trim",
    "flashmimic.algorithms." + "reward_ramp",
    "flashmimic.algorithms." + "single_process_1g",
    "flashmimic.algorithms." + "resrms_critic",
    "flashmimic.engine." + "eval_deploy",
)
_REMOVED_MODULE_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(m) for m in _REMOVED_LEGACY_MODULES) + r")\b"
)

# Chronological review-round notes and reviewer names must not appear in tracked files.
_REVIEW_NOTE_RE = re.compile(
    r"\b" + "Round" + r"[- ]?[0-9]+\b"
    + r"|\b" + "Ast" + "ra\b"
    + r"|\b" + "r3" + r"_p[0-9]\b"
    + r"|\b" + "P" + r"[012]-[0-9A-Z]\b",
    re.IGNORECASE,
)

# Narrow technical-identifier allowlist for backward-compatible external C++/YAML/telemetry wire fields
# (must stay frozen to avoid breaking existing unitree_rl_lab / telemetry parsers; all prose, docstrings,
# comments, CLI --help, and user-facing docs remain strictly 0 hits).
_ALLOWED_CODENAME_IDENTIFIERS: tuple[str, ...] = (
    "torque_limit_sonic_" + "model" + "12_sdk",
    "torque_limit_sonic_" + "model" + "12_nm",
    "torque_limit_" + "model" + "12_sdk",
    "kTorqueLimit" + "Model" + "12Sdk",
    "peak_torque_pct_" + "model" + "12",
    "p99_torque_pct_" + "model" + "12",
    "p95_torque_pct_" + "model" + "12",
    "torque_sat_frames_" + "model" + "12",
    "peak_torque_joint_" + "model" + "12",
    "peak_torque_nm_" + "model" + "12",
    "group_torque_pct_" + "model" + "12",
    "g1_29dof_flashmimic_" + "model" + "12",
    "r\"#" + r"[0-9]{2,4}\b\"",
    "r\"\\b" + "model" + r"-?12\b\"",
    "r\"\\b" + "W" + r"(?:15|30|60|90|120|180)\b\"",
)

_CODENAME_SCAN_ROOTS = ("src", "tests", "deploy", "weights", "docs", ".agents", "configs", "README.md")
_ENGLISH_ONLY_SCAN_ROOTS = ("src", "deploy", "weights", "docs", ".agents", "configs", "README.md")
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
_README_88NM_RE = re.compile(r"\b88\s*N\s*[·.\-]?\s*m\b", re.IGNORECASE)


def _is_ignored_path(rel: Path) -> bool:
    if rel.name in _IGNORED_NAMES:
        return True
    return any(part in _IGNORED_PARTS or part.endswith(".egg-info") for part in rel.parts)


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
    return [
        p
        for p in sorted(REPO_ROOT.rglob("*"))
        if p.is_file() and not _is_ignored_path(p.relative_to(REPO_ROOT))
    ]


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


def test_no_internal_codenames_or_issue_numbers_repo_wide() -> None:
    violations: list[str] = []
    for path in _repo_files():
        rel = path.relative_to(REPO_ROOT)
        if not (rel.parts[0] in _CODENAME_SCAN_ROOTS or rel.as_posix() in _CODENAME_SCAN_ROOTS):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            scrubbed = line
            for token in _ALLOWED_CODENAME_IDENTIFIERS:
                scrubbed = scrubbed.replace(token, "")
            # Also allow CSS hex colors like #123456 in markdown/HTML if any appear.
            scrubbed = re.sub(r"#[0-9a-fA-F]{6}\b", "", scrubbed)
            m = _CODENAME_RE.search(scrubbed)
            if m:
                violations.append(f"{rel}:{lineno} matched {m.group(0)!r}: {line.strip()[:120]}")
    assert not violations, "Internal codename / issue number leak(s) detected:\n" + "\n".join(violations)


def test_no_removed_legacy_module_references() -> None:
    violations: list[str] = []
    for path in _repo_files():
        rel = path.relative_to(REPO_ROOT)
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            m = _REMOVED_MODULE_RE.search(line)
            if m:
                violations.append(f"{rel}:{lineno} referenced removed module {m.group(0)!r}")
    assert not violations, "Removed legacy module reference(s) detected:\n" + "\n".join(violations)


def test_english_only_public_files_and_readme_no_88nm() -> None:
    cjk_hits: list[str] = []
    for path in _repo_files():
        rel = path.relative_to(REPO_ROOT)
        if not (rel.parts[0] in _ENGLISH_ONLY_SCAN_ROOTS or rel.as_posix() in _ENGLISH_ONLY_SCAN_ROOTS):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if _CJK_RE.search(line):
                cjk_hits.append(f"{rel}:{lineno}: {line.strip()[:120]}")
    assert not cjk_hits, "Non-English CJK character(s) detected in public files:\n" + "\n".join(cjk_hits)

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert _README_88NM_RE.search(readme_text) is None, "README.md must not promote 88 Nm torque figures"
    assert "https://flashmimic.caozx.site" in readme_text


def test_no_chronological_review_notes_in_repo() -> None:
    violations: list[str] = []
    for path in _repo_files():
        rel = path.relative_to(REPO_ROOT)
        if not (rel.parts[0] in _CODENAME_SCAN_ROOTS or rel.as_posix() in _CODENAME_SCAN_ROOTS):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            m = _REVIEW_NOTE_RE.search(line)
            if m:
                violations.append(f"{rel}:{lineno} matched {m.group(0)!r}: {line.strip()[:120]}")
    assert not violations, "Chronological review note(s) detected:\n" + "\n".join(violations)
