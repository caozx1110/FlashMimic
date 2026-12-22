# Installation Guide

## Requirements

- **OS**: Linux (x86_64) for CUDA GPU training/evaluation (`MJWarp` + Triton); macOS/Linux supported for CPU unit tests, 0-GPU contract verification, ONNX export, and native CPU MuJoCo Sim2Sim verification.
- **Python**: `>= 3.11, < 3.14`
- **GPU**: NVIDIA GPU with a CUDA 13.x-compatible driver (`80–141 GB` such as H100/H200 for full 129k BONES-SEED GPU-resident training; a turnkey 24 GB consumer GPU preset is staged for an upcoming incremental release).
- **Package Manager**: [`uv`](https://docs.astral.sh/uv/) (`>= 0.5`) recommended.

---

## 1. Standard Installation (100% Official PyPI — Zero Git Forks)

FlashMimic depends exclusively on official PyPI releases pinned in [`pyproject.toml`](../pyproject.toml) — no external git forks or custom patches are required:

- `unilab==1.7.0` (official PyPI)
- `unisim-core==2.11.1` (official PyPI)
- `mujoco>=4.1.0,<4.3` and `mujoco-warp>=4.1.0,<4.3` (via `uv sync --extra mjwarp`)

Install with GPU MJWarp support:

```bash
git clone https://github.com/caozx1110/FlashMimic.git
cd FlashMimic
uv sync --extra mjwarp
```

For CPU-only development, 0-GPU preflight checks, ONNX export, and native CPU MuJoCo Sim2Sim verification:

```bash
uv sync
```

Verify installation:

```bash
uv run pytest -q -m "not cuda"
```

> **CUDA 13 toolkit note**: When running `torch` with CUDA 13 wheels on hosts without a system-wide CUDA 13 toolkit, FlashMimic automatically points `CUDA_HOME` at the environment's pip-installed `nvidia/cu13` package so Triton/NVRTC compilation succeeds out of the box. Set `FLASHMIMIC_PRESERVE_CUDA_HOME=1` to keep a custom host `CUDA_HOME`.

---

## 2. Robot STL Meshes

Binary STL meshes for Unitree G1 (29-DoF) and EngineAI T800 (25-DoF) are not redistributed in this repository. Provide local mesh directories via environment variables or `--mesh-dir`:

- Unitree G1: `export FLASHMIMIC_G1_MESH_DIR=/path/to/unitree_g1_meshes` (contains `pelvis.STL`)
- EngineAI T800: `export FLASHMIMIC_T800_MESH_DIR=/path/to/engineai_t800_meshes`

If `FLASHMIMIC_G1_MESH_DIR` is unset, FlashMimic automatically queries UniLab's built-in robot asset hub (`robots/g1/assets`).
