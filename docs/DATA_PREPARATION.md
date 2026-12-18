# Data Preparation Guide

FlashMimic trains and evaluates on 50 Hz Unitree G1 29-DoF reference motion corpora stored in a compact manifest + per-clip `.npz` format (with an optional contiguous global `mmap` sidecar for large multi-hundred-thousand-clip corpora such as BONES-SEED).

> **Note**: No raw motion capture datasets are committed to this repository. Obtain LAFAN1 or BONES-SEED separately under their respective licenses.

---

## 1. Canonical Motion Clip & Manifest Schema

Each clip `.npz` contains 50 Hz arrays aligned to the 29-DoF canonical G1 SDK joint order (`G1_JOINT_ORDER` in `src/flashmimic/tasks/constants.py`) and 14 tracked bodies (`TRACKED_BODY_ORDER`):

| Array Key | Shape | Dtype | Description |
| :--- | :---: | :---: | :--- |
| `joint_pos` | `(T, 29)` | `float32` | Reference joint angles (rad, canonical SDK order) |
| `joint_vel` | `(T, 29)` | `float32` | Reference joint velocities (rad/s) |
| `body_pos_w` | `(T, 14, 3)` | `float32` | Tracked body world positions (m) |
| `body_quat_w` | `(T, 14, 4)` | `float32` | Tracked body world quaternions (`wxyz`) |
| `body_lin_vel_w` | `(T, 14, 3)` | `float32` | Tracked body world linear velocities (m/s) |
| `body_ang_vel_w` | `(T, 14, 3)` | `float32` | Tracked body world angular velocities (rad/s) |

The companion `manifest.json` declares `schema: "unilab.sonic.motion"`, `version: 1`, `fps: 50`, `joint_order`, `body_order`, and a `clips` list with `{id, path, num_frames, sha256}`.

---

## 2. Validating & Preparing Motion Stores

Use the built-in `flashmimic-prepare-data` CLI:

```bash
# Validate an existing manifest.json and clip archives
flashmimic-prepare-data verify --manifest /path/to/motion_store/manifest.json

# Build a contiguous global mmap sidecar for large corpora (e.g., BONES-SEED 129k)
flashmimic-prepare-data mmap \
  --manifest /path/to/motion_store/manifest.json \
  --output /path/to/motion_mmap_sidecar
```

Pass the prepared paths to training via CLI flags or environment variables:

```bash
export FLASHMIMIC_MOTION_MANIFEST=/path/to/motion_store/manifest.json
export FLASHMIMIC_GLOBAL_MMAP_SIDECAR=/path/to/motion_mmap_sidecar
```

For GPUs with 24 GB VRAM (e.g., RTX 4090) training on very large corpora, pass `--motion-storage cpu_pinned` to `flashmimic-train` to keep the motion table in host-pinned UVA memory with zero-copy Triton GPU gathers.

---

## 3. Generating 50 Hz Deployment Motion Packs (`.bin` + `.npz`)

For CPU MuJoCo Sim2Sim verification and real Unitree G1 deployment, convert clips from a manifest into self-contained binary motion packs (precomputing the 730-D lookahead goals and an optional 45 s continuous medley):

```bash
python deploy/export_motion_pack.py \
  --manifest /path/to/lafan_manifest.json \
  --output-dir bundles/motions
```
