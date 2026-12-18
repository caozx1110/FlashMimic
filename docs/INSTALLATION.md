# Installation Guide

## Requirements

- **OS**: Linux (x86_64) for CUDA GPU training/evaluation (`MJWarp` + Triton); macOS/Linux supported for CPU unit tests, ONNX export, and native CPU MuJoCo Sim2Sim verification.
- **Python**: `>= 3.11, < 3.14` (required by `mujoco==4.1.0`)
- **GPU**: NVIDIA GPU with a CUDA 13.x-compatible driver (`>= 24 GB` VRAM for training smoke / `cpu_pinned` motion table; `80–141 GB` such as H100/H200 for full 129k BONES-SEED GPU-resident training).
- **Package Manager**: [`uv`](https://docs.astral.sh/uv/) (`>= 0.5`) recommended.

---

## 1. Standard Installation (100% Official PyPI — Zero Git Forks)

FlashMimic depends exclusively on official PyPI releases pinned in [`pyproject.toml`](../pyproject.toml) — no external git forks or custom patches are required:

- `unilab==1.7.0` (official PyPI)
- `unisim-core==2.11.1` (official PyPI)
- `mujoco==4.1.0` (official PyPI, ABI-matched to `mujoco-warp==4.1.0` via `unilab[mjwarp]==1.7.0`)

All FlashMimic-specific extensions — including the CUDA-Graph-safe downstream ground-contact force filter (`src/flashmimic/tasks/critic_support.py`) for the 18-body critic Contact-Shock History (CSH) and storage-stable `ReadBoundaryGraph` / `AutoresetGraph` integration (`src/flashmimic/tasks/step_graph.py`) — live purely inside `src/flashmimic/` on top of public `unisim` and `mujoco-warp` interfaces.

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

> **CUDA 13 toolkit note**: When running `torch` with CUDA 13 wheels on hosts without a system-wide CUDA 13 toolkit, FlashMimic automatically points `CUDA_HOME` at the environment's pip-installed `nvidia/cu13` package so Triton/NVRTC compilation succeeds out of the box. Set `FLASHMIMIC_PRESERVE_CUDA_HOME=1` to keep a custom host `CUDA_HOME`.

---

## 2. Unitree G1 29-DoF STL Meshes

Binary STL meshes for the Unitree G1 29-DoF robot are not redistributed in this repository. Provide a local directory containing `pelvis.STL` (and the remaining G1 visual/collision meshes from `unitree_ros` / `unitree_mujoco` / UniLab asset hub) via either:

- Environment variable: `export FLASHMIMIC_G1_MESH_DIR=/path/to/unitree_g1_meshes`
- CLI flag: `--mesh-dir /path/to/unitree_g1_meshes`

If `FLASHMIMIC_G1_MESH_DIR` is unset, FlashMimic automatically queries UniLab's built-in robot asset hub (`robots/g1/assets`).

---

## 3. Runtime Performance & Checkpoint Compatibility

On `1×H200` (3072 envs / 12288 batch), the default official PyPI `unilab==1.7.0` + `unisim-core==2.11.1` + `mujoco-warp==4.1.0` runtime achieves **`~31.0 ms/it` (`~98.9k FPS`)**, completing full 50k-step `W30` training in **`25.9 min`** with `0` CUDA-Graph recaptures, `0` MJWarp contact/constraint overflows, and clean `rc=0` natural process exits.

All pretrained `flashmimic.actor-pack.v1` checkpoints from earlier `v1510` (`MJWarp 3.11.0`) and `v161` (`MJWarp 4.0.1`) runs remain 100% architecture- and ABI-compatible with `unilab==1.7.0` evaluation (`flashmimic-eval`), ONNX export (`flashmimic-export`, `< 1e-5` Gate 1 parity), and native CPU MuJoCo `4.1.0` Sim2Sim verification (`flashmimic-sim2sim`). Legacy training/checkpoint configs using the pre-1.7 `defer_validation` key are automatically migrated at load time by `normalize_config_targets()`.
