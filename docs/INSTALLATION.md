# Installation Guide

## Requirements

- **OS**: Linux (x86_64) for CUDA GPU training/evaluation (`MJWarp` + Triton); macOS/Linux supported for CPU unit tests, 0-GPU contract verification, native CPU MuJoCo evaluation, ONNX export, and native CPU MuJoCo Sim2Sim verification.
- **Python**: `>= 3.11, < 3.14`
- **GPU**: NVIDIA GPU with a CUDA 13.x-compatible driver (`24–141 GB` VRAM):
  - `>= 96 GB` (e.g., H200 141 GB / RTX PRO 6000 96 GB): full GPU-resident BONES-SEED training (`configs/g1_default.yaml`: `44.63 GiB` FP16 replay + `42.49 GiB` motion table = `87.12 GiB` before simulation/learner buffers; `1.50 h` on 1×H200).
  - `45–95 GB` (e.g., NVIDIA L40S 45 GB / RTX 4090 48 GB / A100-80GB / H100-80GB; measured at `41.18–41.29 GiB` VRAM on 45–48 GB GPUs, and recommended up through 95 GB where full GPU-resident replay + motion table exceeds VRAM headroom): host-pinned UVA presets (`configs/g1_l40s_45gb.yaml`, `configs/g1_rtx4090_48gb.yaml`, `4.32–4.62 h` for `267,840` updates).
  - `24–44 GB` (e.g., RTX 4090 24 GB / RTX 3090 24 GB / RTX 5090 32 GB / A10 24 GB): host-pinned UVA preset (`configs/g1_rtx4090_24gb.yaml`, `17.54 GiB` VRAM, `5.27 h` for `267,840` updates; single-copy host-pinned UVA table requires `>= 64 GB` host RAM for the 42.49 GiB full BONES-SEED library).
- **Package Manager**: [`uv`](https://docs.astral.sh/uv/) (`>= 0.5`) recommended.

---

## 1. Standard Installation (100% Official PyPI — Zero Git Forks)

FlashMimic depends exclusively on official PyPI releases pinned in [`pyproject.toml`](../pyproject.toml) — no external git forks or custom patches are required:

- `unilab==1.7.0` (official PyPI)
- `unisim-core==2.11.1` (official PyPI)
- `mujoco>=4.1.0,<4.3` and `mujoco-warp>=4.1.0,<4.3` (via `uv sync --extra mjwarp`)

Install with full MJWarp + UniLab Direct support:

```bash
git clone https://github.com/caozx1110/FlashMimic.git
cd FlashMimic
uv sync --extra mjwarp
```

For CPU-only development, 0-GPU preflight checks, ONNX export, and native CPU MuJoCo Sim2Sim verification (without `mujoco-warp` / `warp`):

```bash
uv sync
```

Verify installation (with `mjwarp` extra to cover the full CPU test suite):

```bash
uv run --extra mjwarp pytest -q -m "not cuda"
```

(On a minimal CPU-only `uv sync` install without `--extra mjwarp`, `uv run pytest -q -m "not cuda"` skips Warp/MJWarp-specific unit tests automatically via `pytest.importorskip`.)

> **CUDA 13 toolkit note**: When `flashmimic-train` or `flashmimic-eval` runs with CUDA 13 PyTorch wheels on hosts without a system-wide CUDA 13 toolkit, `flashmimic.runtime.ensure_cuda_home_for_torch()` automatically points `CUDA_HOME` at the environment's pip-installed `nvidia/cu13` package so Triton/NVRTC compilation succeeds out of the box. Set `FLASHMIMIC_PRESERVE_CUDA_HOME=1` to keep a custom host `CUDA_HOME`.

---

## 2. External Robot Meshes & Textures

Binary mesh and texture assets for Unitree G1 (29-DoF) and EngineAI T800 (25-DoF) are **not** redistributed in this repository. Provide local asset directories via environment variables or `--mesh-dir`:

- **Unitree G1 (29-DoF)**: `export FLASHMIMIC_G1_MESH_DIR=/path/to/unitree_g1_meshes` (directory directly containing `pelvis.STL` and G1 `*.STL` visual meshes). If unset, FlashMimic automatically queries UniLab's built-in robot asset hub (`robots/g1/assets`).
- **EngineAI T800 (25-DoF)**: `export FLASHMIMIC_T800_MESH_DIR=/path/to/t800/meshes` (directory directly containing `*.obj` meshes, with textures in the sibling directory `/path/to/t800/texture/*.png` matching `src/flashmimic/assets/t800/assets.xml` and `t800_sonic.xml`).
