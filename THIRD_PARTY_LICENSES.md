# Third-Party Licenses & Attributions

FlashMimic is released under the [Apache License 2.0](LICENSE). It builds upon or interfaces with the following third-party open-source projects, robot descriptions, and datasets.

---

## Core Frameworks & Simulation Dependencies

1. **UniLab** (`unilab==1.7.0`) & **UniSim Core** (`unisim-core==2.11.1`)
   - License: Official PyPI distributions (see upstream package metadata and license notices).
   - Used for: UniLab `TorchEnv` Direct simulation interface, `unisim` `MjwarpBackend`, task registration, and mathematical utilities.

2. **MuJoCo** (`mujoco>=4.1.0,<4.3`) & **MuJoCo Warp** (`mujoco-warp>=4.1.0,<4.3`)
   - License: Apache-2.0
   - Copyright: DeepMind Technologies Limited / Google LLC
   - Used for: GPU batched physics simulation and standalone native CPU MuJoCo Sim2Sim verification.

3. **PyTorch**, **NumPy**, **Numba**, **ONNX**, **ONNXRuntime**, **OmegaConf**, **Hydra**
   - Installed via official PyPI wheels; subject to their respective open-source licenses.

---

## Robot Descriptions & Deployment Adapters

4. **Unitree G1 29-DoF Description & `unitree_rl_lab`**
   - Source: `unitreerobotics/unitree_rl_lab` / Unitree Robotics
   - License: **Apache-2.0** (upstream repository root `LICENSE`)
   - Notes: `src/flashmimic/assets/g1/g1_flashmimic.xml` adapts the Unitree G1 29-DoF kinematics and collision geometry for FlashMimic training and deployment. Binary visual STL meshes (`meshes/*.STL`) are **not** redistributed in this repository; obtain them from Unitree Robotics or UniLab's built-in G1 asset hub (`FLASHMIMIC_G1_MESH_DIR`). The C++17 drop-in FSM adapter (`deploy/unitree_rl_lab/`) targets the `unitree_rl_lab` `g1_29dof` controller interface.

5. **EngineAI T800 25-DoF Description**
   - Source: EngineAI Robotics (bundled MJCF template in `src/flashmimic/assets/t800/t800_sonic.xml` & `assets.xml`)
   - License: **BSD 3-Clause License** — see [`src/flashmimic/assets/t800/LICENSE.txt`](src/flashmimic/assets/t800/LICENSE.txt) for the full copyright and redistribution notice.
   - Notes: Binary mesh (`meshes/*.obj`) and texture (`texture/*.png`) assets are **not** redistributed in this repository; supply your local directory via `FLASHMIMIC_T800_MESH_DIR`.

---

## Algorithmic & Research Inspirations

6. **SimBaV2** (Lee et al.) — Hyperspherical residual normalization (`UnitLinear`, `UnitRMSNorm`, `SimBaV2ResBlock`).
7. **FlashSAC / FastTD3 / SuperMimic / SONIC** — Distributional off-policy RL, multi-scale future lookahead tracking observations, and deterministic evaluation protocols.

---

## External Reference Motion Datasets (Not Redistributed)

No raw motion capture datasets are committed to this repository. Users must obtain datasets directly from their original authors and comply with each dataset's license:

8. **LAFAN1** (Ubisoft La Forge)
   - License: **CC BY-NC-ND 4.0** (non-commercial, no-derivatives attribution license; verify upstream terms before any use or redistribution).

9. **BONES-SEED**
   - License: **Dedicated / Restricted Dataset License** (NOT Apache-2.0). Consult the upstream BONES-SEED `LICENSE.md` for user eligibility, non-redistribution terms, and mandatory attribution before downloading or using the corpus.
