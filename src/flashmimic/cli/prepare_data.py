"""Motion dataset preparation & global mmap sidecar CLI: ``flashmimic-prepare-data``."""

from __future__ import annotations

from flashmimic.data.motion_store import main as _motion_store_main


def main(argv: list[str] | None = None) -> int:
    _motion_store_main(argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
