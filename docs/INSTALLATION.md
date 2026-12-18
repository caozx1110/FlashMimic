# Installation Guide

## Requirements

- **OS**: Linux (x86_64) for CUDA GPU training/evaluation (`MJWarp` + Triton); macOS/Linux supported for CPU unit tests, ONNX export, and native CPU MuJoCo Sim2Sim verification.
- **Python**: `>= 3.10, < 3.14`
- **GPU**: NVIDIA GPU with CUDA 12.x (`>= 24 GB` VRAM for training smoke / `cpu_pinned` motion table; `80–141 GB` such as H100/H200 for full 129k BONES-SEED GPU-resident training).
- **Package Manager**: [`uv`](https://docs.astral.sh/uv/) (`>= 0.5`) recommended.

---

## 1. Standard Installation (Pinned Public Dependencies)

FlashMimic pins two public staging repositories and an ABI-matched MuJoCo version in [`pyproject.toml`](../pyproject.toml) that provide the MJWarp physics-step tensor binding (`bind_physics_step_tensor_data`) and ground-contact support interfaces (`get_geom_contact_masks`) required by the 4-frame Contact-Shock History (CSH) critic and aligned rewards:

- `unilab==1.5.10` (`https://github.com/Cudrix-dev/UniLab.git`, commit `ba848d034a7f9c5d9334a6a5929b72348c430661`)
- `unisim-core==2.7.1` (`https://github.com/Cudrix-dev/unisim.git`, branch `sonic/unisim-2.7.1-issue278-ground-support`)
- `mujoco==3.11.0` (matches `mujoco-warp==3.11.0` ABI)

Install with GPU MJWarp support:

```bash
git clone https://github.com/caozx1110/FlashMimic.git
cd FlashMimic
uv sync --extra mjwarp
```

For CPU-only development, ONNX export, and native CPU MuJoCo Sim2Sim verification:

```bash
uv sync
```

Verify installation:

```bash
uv run pytest -q -m "not cuda"
```

---

## 2. Unitree G1 29-DoF STL Meshes

Binary STL meshes for the Unitree G1 29-DoF robot are not redistributed in this repository. Provide a local directory containing `pelvis.STL` (and the remaining G1 visual/collision meshes from `unitree_ros` / `unitree_mujoco` / UniLab asset hub) via either:

- Environment variable: `export FLASHMIMIC_G1_MESH_DIR=/path/to/unitree_g1_meshes`
- CLI flag: `--mesh-dir /path/to/unitree_g1_meshes`

If `FLASHMIMIC_G1_MESH_DIR` is unset, FlashMimic automatically queries UniLab's built-in robot asset hub (`robots/g1/assets`).

---

## 3. Optional Faster Physics Engine Path (`MJWarp 4.0.1` / `UniLab 1.6.1`)

On `1×H200`, the default pinned `UniLab 1.5.10` + `mujoco-warp==3.11.0` stack runs at **`~34.5 ms/it`** (190k iterations in 109.7 min for W120).

For maximum single-GPU throughput (**`~31.5 ms/it`**, advancing 215k iterations in 113.5 min for W120 and 350k iterations in 183.8 min for W180), FlashMimic is also compatible with the newer `UniLab 1.6.1` + `mujoco-warp==4.0.1` runtime (with `mjwarp_nconmax=64, mjwarp_njmax=384` already configured in `configs/base.yaml`). Note that:
- Checkpoints trained on `v161` (`MJWarp 4.0.1`) are 100% architecture- and ABI-compatible with `v1510` evaluation and ONNX export.
- All standardized benchmark metrics reported in [`README.md`](../README.md) are evaluated on the frozen `v1510` physics engine for fair apples-to-apples comparison.
