# Third-Party Licenses & Attributions

FlashMimic is released under the Apache License 2.0 (see [LICENSE](LICENSE)).
This repository integrates or interfaces with the following third-party components and open-source specifications:

## 1. UniLab & unisim Simulation Runtime
- **Projects**: `unilab` (`==1.7.0`, official PyPI), `unisim-core` (`==2.11.1`, official PyPI), `mujoco-warp` (`==4.1.0`, official PyPI)
- **License**: Apache-2.0
- **Usage**: Installed directly as official PyPI Python dependencies via `pyproject.toml` (zero custom forks required). Certain training launcher and off-policy runner scaffolds in `src/flashmimic/algorithms/` extend the UniLab off-policy training interfaces (`unilab.scripts.train_offpolicy` and `unilab.rl`).

## 2. Unitree G1 29-DoF Robot Model & MJCF Definitions
- **Assets**: `src/flashmimic/assets/g1/g1_flashmimic.xml`, `scene_flashmimic.xml`, `locomotion_task.xml`
- **Attribution**: Kinematic structure, joint limits, and nominal 29-DoF model geometry derive from the Unitree G1 29-DoF robot model (`unitree_ros` / `unitree_mujoco`, BSD-3-Clause) with model-12 actuator impedance parameters (`kp`, `kd`, effort limits) aligned to whole-body humanoid motion tracking. Binary STL meshes are NOT redistributed in this repository; users supply them via `FLASHMIMIC_G1_MESH_DIR` or UniLab's asset hub.

## 3. Unitree `unitree_rl_lab` Deployment Interface
- **Files**: `deploy/unitree_rl_lab/`
- **Attribution**: The C++17 `State_FlashMimic` FSM adapter and `deploy.yaml` schema are designed to drop into the public `unitreerobotics/unitree_rl_lab` deployment framework (BSD-3-Clause) for Unitree G1 29-DoF. The standalone `FlashMimicControllerCore.h` and `FlashMimicMotionPack.h` headers are original Apache-2.0 zero-dependency implementations.

## 4. Algorithmic References
- **FlashSAC & SimBaV2**: Hyperspherical weight normalization (`UnitLinear`, `UnitRMSNorm`) and residual block designs build upon the FlashSAC and SimBaV2 (ICML 2025) formulations.
- **Motion Datasets**: Evaluation metrics (`src/flashmimic/evaluation/gmt_metrics.py`) follow the standardized whole-body tracking benchmark definitions over LAFAN1 (Ubisoft, CC-BY-NC-4.0) and BONES-SEED (Apache-2.0 / respective dataset license). No raw motion capture datasets are distributed in this repository.
