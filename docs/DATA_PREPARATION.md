# Data Preparation Guide

File-backed training via `flashmimic-train` requires a verified 50 Hz `manifest.json` paired with a contiguous global `mmap` sidecar built by `flashmimic-prepare-data mmap` (whereas `flashmimic-eval` can read either per-clip `.npz` archives or the `mmap` sidecar).

> **Note**: No raw motion capture datasets are committed to this repository. Obtain LAFAN1 or BONES-SEED separately under their respective licenses (see [`THIRD_PARTY_LICENSES.md`](../THIRD_PARTY_LICENSES.md)).

---

## 1. Canonical Motion Clip & Manifest Schema

Every clip `.npz` validated by `flashmimic-prepare-data mmap` / `verify` must contain the scalar `int32` field `fps = 50` plus all **14** `float32` arrays (`robot_field_shapes_for_spec(spec)` + `SMPL_SHAPES` in `src/flashmimic/data/motion_store.py`), with `T >= 3` frames aligned to any registered `RobotSpec`:
- **Unitree G1 (29-DoF)**: `spec = G1` (`joint_order = list(G1.joints)`, `body_order = list(G1.bodies)`, `joint_pos/joint_vel` shape `(T, 29)`, 14 tracked bodies).
- **EngineAI T800 (25-DoF)**: `spec = T800` (`joint_order = list(T800.joints)`, `body_order = list(T800.bodies)`, `joint_pos/joint_vel` shape `(T, 25)`, 14 tracked bodies).

| Array Key | Shape | Dtype | Description |
| :--- | :---: | :---: | :--- |
| `fps` | `()` (scalar) | `int32` | Control frame rate (must equal `50`) |
| `root_pos` | `(T, 3)` | `float32` | Root world position (m) |
| `root_quat` | `(T, 4)` | `float32` | Root world quaternion (`wxyz`, unit norm) |
| `root_lin_vel_w` | `(T, 3)` | `float32` | Root world linear velocity (m/s) |
| `root_ang_vel_w` | `(T, 3)` | `float32` | Root world angular velocity (rad/s) |
| `joint_pos` | `(T, D)` | `float32` | Reference joint angles (rad, canonical SDK order; `D=29` G1 / `D=25` T800) |
| `joint_vel` | `(T, D)` | `float32` | Reference joint velocities (rad/s; `D=29` G1 / `D=25` T800) |
| `body_pos_w` | `(T, 14, 3)` | `float32` | Tracked body world positions (m) |
| `body_quat_w` | `(T, 14, 4)` | `float32` | Tracked body world quaternions (`wxyz`, unit norm) |
| `body_lin_vel_w` | `(T, 14, 3)` | `float32` | Tracked body world linear velocities (m/s) |
| `body_ang_vel_w` | `(T, 14, 3)` | `float32` | Tracked body world angular velocities (rad/s) |
| `smpl_joints` | `(T, 24, 3)` | `float32` | Paired SMPL 24-joint positions (zeros if `has_smpl: false`) |
| `smpl_pose` | `(T, 72)` | `float32` | Paired SMPL pose vector (zeros if `has_smpl: false`) |
| `smpl_transl` | `(T, 3)` | `float32` | Paired SMPL translation (zeros if `has_smpl: false`) |
| `smpl_root_quat_w` | `(T, 4)` | `float32` | Paired SMPL root quaternion (`wxyz`, unit/zeros if `has_smpl: false`) |

The companion `manifest.json` must declare:
- `schema: "unilab.sonic.motion"`, `version: 1`, `fps: 50`
- `joint_order`: `list(spec.joints)` and `body_order`: `list(spec.bodies)` (`spec = G1` or `T800`)
- `fields`: list of all 14 `{"name": <key>, "dtype": "float32", "shape": ["num_frames", *tail]}` entries
- `clips`: list of `{"id", "path", "num_frames", "fps", "has_smpl", "sha256"}` entries (plus recommended unique non-negative integer `source_clip_id` for deterministic prototype-index order binding).

### Minimal Runnable Store Generator Example (G1 or T800)

```python
import hashlib, json
from pathlib import Path
import numpy as np
from flashmimic.data.motion_store import SMPL_SHAPES
from flashmimic.data.robot_motions import robot_field_shapes_for_spec
from flashmimic.robots import G1  # or T800

spec = G1  # swap to T800 for EngineAI T800 (25-DoF)
store = Path("motion_store")
(store / "clips").mkdir(parents=True, exist_ok=True)
shapes = robot_field_shapes_for_spec(spec) | SMPL_SHAPES
T = 120
arrays = {"fps": np.asarray(50, dtype=np.int32)}
for name, tail in shapes.items():
    arr = np.zeros((T, *tail), dtype=np.float32)
    if name in ("root_quat", "body_quat_w"):
        arr[..., 0] = 1.0
    elif name in ("root_pos", "body_pos_w"):
        arr[..., 2] = 0.793 if spec is G1 else 1.02
    arrays[name] = arr
clip_path = store / "clips/000000.npz"
np.savez(clip_path, **arrays)
manifest = {
    "schema": "unilab.sonic.motion",
    "version": 1,
    "fps": 50,
    "joint_order": list(spec.joints),
    "body_order": list(spec.bodies),
    "fields": [{"name": k, "dtype": "float32", "shape": ["num_frames", *v]} for k, v in shapes.items()],
    "clips": [{
        "id": "stand_0",
        "path": "clips/000000.npz",
        "num_frames": T,
        "fps": 50,
        "has_smpl": False,
        "source_clip_id": 0,
        "sha256": hashlib.sha256(clip_path.read_bytes()).hexdigest(),
    }],
}
(store / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
```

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

Before opening any `memmap` or allocating any tensors, FlashMimic enforces strict binding across `metadata.json` (`schema`, `version`, `source_manifest.sha256`, `clip_count`, `frame_count`, `clip_source_ids`, `RobotSpec` body/joint order), canonical array paths (`arrays/<field>.npy`), any sidecar receipt (`trusted-receipt.json` / `verify_receipt.json`), and all 6 consumed `.npy` files (pure-I/O header shape/dtype/C-contiguity and streaming SHA-256 content digest).

### Binding a Custom Prototype `core_index.json`

When training on a custom corpus with prototype warmup (`PrototypeCriticalSampling`):

- Supply at least one corpus-bound order proof tying `core_index.json` to the training `manifest.json`:
  1. Explicit unique non-negative integer `source_clip_id` per clip in `manifest.json` matching `core_index["eligible"]` (ordinary row numbers such as `index` or generic `id` are **never** accepted as source IDs, and conflicting multi-key source IDs on any row fail closed in both `flashmimic-prepare-data` and `flashmimic-train`), **or**
  2. Exact string `"clip_ids": [...]` in `core_index.json` matching the ordered `clips[i]["id"]` list in `manifest.json`, **or**
  3. Exact `"manifest_sha256"` in `core_index.json` matching `sha256(manifest.json)`.
  When multiple proofs are present, **all** of them are verified independently and any conflict fails closed. Note that `--expected-eligible-sha256` is an optional extra integrity check on `core_index["eligible"]` only and does **not** substitute for corpus order binding.
- Pass `--core-index /path/to/core_index.json` together with `--source-core-sha256 <sha256_of_core_index_file>` (or export `FLASHMIMIC_SOURCE_CORE_SHA256`) so SHA-256 verification remains fail-closed for custom corpora (the preset's built-in `source_core_sha256` applies only to the standard full-corpus core index).
- Alternatively, unset `FLASHMIMIC_CORE_INDEX` / `FLASHMIMIC_SOURCE_CORE_SHA256` and pass `--allow-uniform-fallback` to explicitly downgrade to failure-bin + inverse-sqrt coverage sampling without a prototype core index.

---

## 3. Generating 50 Hz Deployment Motion Packs (`.bin` + `.npz`)

For CPU MuJoCo Sim2Sim verification and real Unitree G1 deployment, convert clips from the 862-clip LAFAN1 segmented manifest (`DEFAULT_G1_SUITE` indexes 8 curated LAFAN1 clips up to index `807`, selectable via `--only <name ...>`) into self-contained binary motion packs. **Always pass `--run-config runs/<run>/config.json`** (or explicit `--future-frame-offsets`) so the 730-D lookahead goal vectors use the policy's exact `1.0 s` multi-scale offsets `[1, 2, 3, 5, 8, 12, 18, 26, 37, 50]` — omitting `--run-config` falls back to legacy `0.2 s` `[1..10]` offsets, which `flashmimic-sim2sim` rejects fail-closed:

```bash
python deploy/export_motion_pack.py \
  --source-manifest /path/to/lafan_manifest.json \
  --run-config runs/g1_default/config.json \
  --output-dir bundles/motions

# Optional: export only a subset of the 8 curated LAFAN1 verification clips
python deploy/export_motion_pack.py \
  --source-manifest /path/to/lafan_manifest.json \
  --run-config runs/g1_default/config.json \
  --only 01_walk_turn_steady 05_dance_wholebody_coord \
  --output-dir bundles/motions
```
