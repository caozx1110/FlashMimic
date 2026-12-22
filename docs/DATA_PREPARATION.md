# Data Preparation Guide

FlashMimic trains and evaluates on 50 Hz reference motion corpora stored in a compact `manifest.json` + per-clip `.npz` format (with an optional contiguous global `mmap` sidecar for large corpora such as BONES-SEED).

> **Note**: No raw motion capture datasets are committed to this repository. Obtain LAFAN1 or BONES-SEED separately under their respective licenses (see [`THIRD_PARTY_LICENSES.md`](../THIRD_PARTY_LICENSES.md)).

---

## 1. Canonical Motion Clip & Manifest Schema

Each Unitree G1 clip `.npz` contains 50 Hz arrays aligned to the 29-DoF canonical G1 SDK joint order (`G1.joints`) and 14 tracked bodies (`G1.bodies`):

| Array Key | Shape | Dtype | Description |
| :--- | :---: | :---: | :--- |
| `joint_pos` | `(T, 29)` | `float32` | Reference joint angles (rad, canonical SDK order) |
| `joint_vel` | `(T, 29)` | `float32` | Reference joint velocities (rad/s) |
| `body_pos_w` | `(T, 14, 3)` | `float32` | Tracked body world positions (m) |
| `body_quat_w` | `(T, 14, 4)` | `float32` | Tracked body world quaternions (`wxyz`) |
| `body_lin_vel_w` | `(T, 14, 3)` | `float32` | Tracked body world linear velocities (m/s) |
| `body_ang_vel_w` | `(T, 14, 3)` | `float32` | Tracked body world angular velocities (rad/s) |

The companion `manifest.json` declares `schema: "unilab.sonic.motion"`, `version: 1`, `fps: 50`, `joint_order`, `body_order`, and a `clips` list with `{id, path, num_frames, fps, has_smpl, sha256}` (plus optional unique integer `source_clip_id` emitted by `flashmimic-prepare-data build` for deterministic prototype-index order binding).

---

## 2. Building & Verifying Contiguous `mmap` Sidecars

Use the built-in `flashmimic-prepare-data` CLI:

```bash
# Build a contiguous global mmap sidecar bound cryptographically to manifest.json
flashmimic-prepare-data mmap \
  --manifest /path/to/motion_store/manifest.json \
  --output /path/to/motion_mmap_sidecar

# Read back and verify every clip SHA-256, finiteness, and optional mmap bitwise parity
flashmimic-prepare-data verify \
  --manifest /path/to/motion_store/manifest.json \
  --mmap /path/to/motion_mmap_sidecar \
  --receipt /path/to/motion_mmap_sidecar/verify_receipt.json
```

Pass the prepared paths directly to `flashmimic-train` via CLI flags or environment variables:

```bash
export FLASHMIMIC_MOTION_MANIFEST=/path/to/motion_store/manifest.json
export FLASHMIMIC_GLOBAL_MMAP_SIDECAR=/path/to/motion_mmap_sidecar
```

Before loading any frames, FlashMimic enforces strict binding between `metadata.json` (`source_manifest.sha256`, `frame_count`, per-array shapes, and `RobotSpec` body/joint order) and `manifest.json`.

### Binding a Custom Prototype `core_index.json`

When training on a custom corpus with prototype warmup (`PrototypeCriticalSampling`):

- Include integer `source_clip_id` per clip in `manifest.json` (or include matching string `"clip_ids": [...]` in `core_index.json`), **or** pass `--expected-eligible-sha256 <sha256_of_eligible_json>` to `flashmimic-train`.
- Pass `--core-index /path/to/core_index.json` together with `--source-core-sha256 <sha256_of_core_index_file>` so SHA-256 verification remains fail-closed for custom corpora.
- Alternatively, pass `--allow-uniform-fallback` to explicitly downgrade to failure-bin + inverse-sqrt coverage sampling without a prototype core index.

---

## 3. Generating 50 Hz Deployment Motion Packs (`.bin` + `.npz`)

For CPU MuJoCo Sim2Sim verification and real Unitree G1 deployment, convert clips from a manifest into self-contained binary motion packs (precomputing the 730-D lookahead goals and an optional 45 s continuous medley):

```bash
python deploy/export_motion_pack.py \
  --source-manifest /path/to/lafan_manifest.json \
  --output-dir bundles/motions
```
