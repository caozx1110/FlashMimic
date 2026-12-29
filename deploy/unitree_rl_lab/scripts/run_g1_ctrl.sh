#!/usr/bin/env bash
# Safe launcher for g1_ctrl on Unitree G1 29-DoF (Orin NX).
# - Refuses to launch if another `g1_ctrl` binary is already running (exact process name match).
# - Supports optional bundled shared libraries in `<root>/libs` (relocatable deployment).
# - Prepares `/dev/shm/flashmimic` and tees stdout/stderr to a timestamped RAM log file.
#
# Usage:
#   ./run_g1_ctrl.sh [network_interface] [g1_ctrl_root]
# Example:
#   ./run_g1_ctrl.sh eth0

set -euo pipefail

IFACE="${1:-eth0}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${2:-$(cd "$SCRIPT_DIR/.." && pwd)}"
BIN="$ROOT/build/g1_ctrl"

if [[ ! -x "$BIN" ]]; then
  echo "ERROR: g1_ctrl binary not found or not executable at: $BIN" >&2
  exit 1
fi

if pgrep -x g1_ctrl >/dev/null 2>&1; then
  echo "ERROR: Existing g1_ctrl process is already running! Stop it first:" >&2
  pgrep -ax g1_ctrl >&2
  exit 1
fi

mkdir -p /dev/shm/flashmimic/sent

if [[ -d "$ROOT/libs" ]]; then
  export LD_LIBRARY_PATH="$ROOT/libs:${LD_LIBRARY_PATH:-}"
fi

LOG_FILE="/dev/shm/g1_ctrl_$(date +%Y%m%d_%H%M%S).log"
echo "[run_g1_ctrl] Binary:      $BIN --network $IFACE"
echo "[run_g1_ctrl] Console log: $LOG_FILE (RAM tmpfs)"

cd "$ROOT/build"
stdbuf -oL -eL ./g1_ctrl --network "$IFACE" 2>&1 | tee "$LOG_FILE"
