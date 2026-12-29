#!/usr/bin/env python3
"""Zero-disk-IO RAM telemetry uploader for real Unitree G1 deployments.

Watches a RAM tmpfs directory (default: /dev/shm/flashmimic) for completed 50 Hz
telemetry CSV files written by State_FlashMimic::exit() and POSTs them to a
workstation HTTP receiver, moving each file to `<src-dir>/sent/` only after HTTP 200.

Waits for file mtime stability and a trailing newline before reading so an in-flight
background CSV flush is never uploaded truncated.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
import urllib.request


def upload_once(src_dir: Path, sent_dir: Path, url_base: str, min_age_s: float) -> int:
    uploaded = 0
    for path in sorted(src_dir.glob("*.csv")):
        try:
            st1 = path.stat()
            if st1.st_size < 1024 or (time.time() - st1.st_mtime) < min_age_s:
                continue
            time.sleep(0.5)
            st2 = path.stat()
            if st2.st_size != st1.st_size or st2.st_mtime != st1.st_mtime:
                continue
            data = path.read_bytes()
            if not data.endswith(b"\n"):
                continue
            req = urllib.request.Request(
                f"{url_base.rstrip('/')}/{path.name}",
                data=data,
                method="POST",
                headers={"Content-Type": "text/csv", "Content-Length": str(len(data))},
            )
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                body = resp.read().decode("utf-8", errors="replace").strip()
            path.replace(sent_dir / path.name)
            print(
                f"[ram_telemetry_uploader] SENT {path.name} ({len(data) // 1024} KB) -> {body}",
                flush=True,
            )
            uploaded += 1
        except Exception as exc:
            print(f"[ram_telemetry_uploader] retry {path.name}: {exc}", flush=True)
    return uploaded


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src-dir",
        type=Path,
        default=Path("/dev/shm/flashmimic"),
        help="RAM directory written by State_FlashMimic log_output_dir",
    )
    parser.add_argument(
        "--url",
        required=True,
        help="Workstation HTTP receiver base URL (e.g. http://<WORKSTATION_IP>:18765)",
    )
    parser.add_argument("--poll-s", type=float, default=1.0, help="Polling interval in seconds")
    parser.add_argument("--min-age-s", type=float, default=0.8, help="Minimum mtime age before upload")
    args = parser.parse_args(argv)

    sent_dir = args.src_dir / "sent"
    sent_dir.mkdir(parents=True, exist_ok=True)
    print(f"[ram_telemetry_uploader] watching {args.src_dir} -> {args.url}", flush=True)
    while True:
        try:
            upload_once(args.src_dir, sent_dir, args.url, args.min_age_s)
        except Exception as exc:
            print(f"[ram_telemetry_uploader] loop err: {exc}", flush=True)
        time.sleep(max(0.2, float(args.poll_s)))


if __name__ == "__main__":
    raise SystemExit(main())
