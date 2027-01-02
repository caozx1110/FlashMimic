<div align="center">

# FlashMimic

**Fast and Precise General Humanoid Motion Tracking with Model-Free RL**

[![Project Page](https://img.shields.io/badge/Project_Page-flashmimic.github.io-0ea5e9.svg)](https://flashmimic.github.io)
[![arXiv](https://img.shields.io/badge/arXiv-2612.45543-b31b1b.svg)](https://arxiv.org/abs/2612.45543)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-G1_H200_1.5h_EMA-ffd21e.svg)](https://huggingface.co/caozx1110/FlashMimic)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![UniLab](https://img.shields.io/badge/UniLab-TorchEnv-blueviolet.svg)](https://github.com/Motphys/UniLab)

[English](README.md) | [简体中文](README_ZH.md)

[最新进展](#最新进展) · [内置 Agent Skill](#内置-agent-skill) · [快速开始](#快速开始) · [预设选型](#预设选型) · [基准评测](#基准评测) · [Sim2Sim 与真机部署](#sim2sim-与真机部署) · [仓库结构与文档](#仓库结构) · [引用](#引用)

</div>

**FlashMimic** 基于纯 **Model-Free RL**（**FlashSAC** + GPU 原生 **MuJoCo Warp**，构建于 [UniLab](https://github.com/Motphys/UniLab)）训练通用人形机器人全身动作跟踪策略。**No World Model. No BPTT. Just RL.** — 直接在刚体物理引擎中端到端优化，单卡即可覆盖从 10 分钟快速训练到 1.5 小时旗舰通用策略（**129,430** 条全身动作）。

- **单卡极速训练**：支持单张 **RTX 4090 (24 GB)** / **H200** 的 `10–15 min` 快训预设；**1× H200 `1.50 h`** 在 `129,430` 条动作上达到 **99.97%** 存活率、**95.12%** 严格通过率与 **8.34 mm** 局部误差。
- **全局漂移降低 1.9×–3.3×**：直接在真实刚体物理中优化，消除代理动力学累积误差——全局漂移较等预算 PartyMimic 降低 **58.9%**（`56.0 mm` vs. `136.3 mm`）*（同时，世界模型在仰卧起身等强接触恢复任务上仍具更高存活率）*。
- **复杂地形、强扰动与多机型**：自然扩展至 `11×11` 高程扫描地形（GRAIL-20 **97.5%** / 未见地形 **95.8%**）、强扰动（`+Strong-DR`）与 **EngineAI T800 (25-DoF)**（**99.68%** 存活率）。
- **Unitree G1 零样本真机部署**：开箱提供静态 ONNX 导出、CPU MuJoCo Sim2Sim（`< 2×10⁻⁶` 一致性）、交互式 Viser 查看器及经 **40/40** 次零摔倒实测的 C++17 `unitree_rl_lab` 状态机（板载 CPU `2.65 ms`）。

---

## 最新进展

- **`[2027-01-01]`** 新增经 3 种子验证的 **`configs/g1_h200_45m.yaml`** 旗舰预设（`1× H200` `45 min`：`99.98%` 存活率 / `95.36%` 严格通过率 / `8.29 mm` 局部误差 / `56.0 mm` 全局漂移 / `65.24%` LAFAN1 严格通过率 / `28/28` 后空翻——在减半墙钟下持平并超越 `1.50 h` 论文基线），并上线零占位符 1 分钟开箱体验（`flashmimic-prepare-data demo` + CPU Sim2Sim 与 Viser 自动无网格几何回退）。
- **`[2026-12-31]`** 全面升级四套可选 `10–15 min` 单卡极速预设（`H200` 与 `RTX 4090 24 GB`），引入 Z2 镜像等变 Critic、批处理 Actor-only Muon 优化器与非对称 Critic `time_left`（`H200 15m`：`94.45%` 严格通过率 / `62.10%` LAFAN1 严格通过率；`RTX 4090 15m`：`91.42%` 严格通过率与 `28/28` 后空翻且显存低于 `20 GiB`），并合入真机 G1 C++17 `unitree_rl_lab` 部署修复（第 0 帧偏航角重对齐、阻尼同步、共享 ORT 会话）。
- **`[2026-12-30]`** 发布论文（[arXiv:2612.45543](https://arxiv.org/abs/2612.45543)）、[项目主页](https://flashmimic.github.io)、开源代码库（`main` Direct 与 `mba` UniLab 双分支），以及托管于 [Hugging Face](https://huggingface.co/caozx1110/FlashMimic) 的 `Unitree G1 H200 1.5h EMA` 预训练权重，支持开箱运行 `flashmimic-sim2sim` 与交互式 Viser 查看器。

---

## 内置 Agent Skill

> [!TIP]
> **正在使用 AI 编程助手（Claude Code、Codex、Antigravity 等）？建议先加载内置 Agent Skill** —— [`.agents/skills/flashmimic/SKILL.md`](.agents/skills/flashmimic/SKILL.md)。它不仅提供命令行流程，还沉淀了我们经过实证检验的一手研究经验，避免把算力浪费在已知死胡同上：
>
> - **离策略 RL 调参与吞吐经验**（[`tuning.md`](.agents/skills/flashmimic/references/tuning.md)）：FlashSAC / Vector-C51 / PER 稳定性、四时钟对齐、`γ` 视野与全局漂移诊断，以及单卡 24–48 GB 显存与吞吐权衡。
> - **受控负结果档案**（[`negative-results.md`](.agents/skills/flashmimic/references/negative-results.md)）：系统记录架构、算法、奖励/课程与工程层的失败实验与止损结论，防止重复踩坑。
> - **按症状定位的排障决策树**（[`SKILL.md`](.agents/skills/flashmimic/SKILL.md)）：针对静默掉点、熵/值函数爆炸（`±π` 跳变、速度尖峰、奖励归一化发散）、低摩擦/延迟脆弱与 ONNX / Sim2Sim 偏差的快速排查路径。
> - **新机型 / 地形迁移与 0-GPU 契约校验**（[`new-robot.md`](.agents/skills/flashmimic/references/new-robot.md)、[`new-task.md`](.agents/skills/flashmimic/references/new-task.md)、[`preflight.md`](.agents/skills/flashmimic/references/preflight.md)、[`evaluation.md`](.agents/skills/flashmimic/references/evaluation.md)）：镜像等变、MJCF 足底碰撞位掩码、PD 参数对齐规则，以及开箱即用的 0-GPU `check_contract.py` 与 `check_eval.py`。
>
> **可直接复制的提示词：** “请先阅读 `.agents/skills/flashmimic/SKILL.md`，用 0-GPU 脚本检查我的配置和 MJCF，提出任何改动前先核对 `negative-results.md`，再带我完成安装、数据准备、训练与 Sim2Sim 验证。”

<details>
<summary>0-GPU 契约、MJCF 与评测审计命令</summary>

```bash
# 运行 Skill 自带的 0-GPU 契约、MJCF 与评测审计脚本
python3 .agents/skills/flashmimic/scripts/check_contract.py config configs/g1_default.yaml --require-runnable
python3 .agents/skills/flashmimic/scripts/check_contract.py mjcf src/flashmimic/assets/g1/scene_flashmimic.xml \
  --foot-bodies left_ankle_roll_link,right_ankle_roll_link \
  --support-bodies pelvis,left_ankle_roll_link,torso_link
python3 .agents/skills/flashmimic/scripts/check_eval.py evals/my_g1/eval_summary.json --require-pd-aligned
```

</details>

---

## 快速开始

### 方式 A — 1 分钟零训练体验（Hugging Face 预训练权重）

无需 GPU，直接下载经过 SHA-256 校验的 **Unitree G1 H200 `1.50 h` EMA** 权重包（`actor_ema.pt`、`exported/policy.onnx`、`params/deploy.yaml`，托管于 [`caozx1110/FlashMimic`](https://huggingface.co/caozx1110/FlashMimic)），即可运行 CPU MuJoCo Sim2Sim 或交互式 Viser 浏览器可视化：

```bash
# 1. 克隆并安装（纯 CPU 即可运行 Sim2Sim 与 Viser；GPU 主机建议使用 `uv sync --extra mjwarp --extra viewer`）
git clone https://github.com/caozx1110/FlashMimic.git && cd FlashMimic
uv sync --extra viewer

# 2. 下载并校验已发布的 G1 H200 1.5h EMA 权重包
uv run flashmimic-download-weights --model flashmimic-g1-default-ema --output-dir weights/downloaded/g1_default_ema

# 3. 拉取 3 条示例 LAFAN1 G1 动作并构建开箱即用的 50 Hz 动作包
uv run flashmimic-prepare-data demo --output data/demo_g1

# 4. 运行 CPU MuJoCo Sim2Sim 或启动交互式 Viser 浏览器查看器（默认支持无网格运行；传入 --mesh-dir 可加载 STL 外观）
uv run flashmimic-sim2sim \
  --policy-dir weights/downloaded/g1_default_ema \
  --motion-dir data/demo_g1 \
  --output-dir runs/sim2sim_demo
uv run python deploy/sim2sim_viser.py \
  --policy-dir weights/downloaded/g1_default_ema \
  --motion data/demo_g1/manifest.json \
  --host 127.0.0.1 --port 8080
```

> **安全提示**：`flashmimic-g1-default-ema` **仅用于仿真验证**。实体 Unitree G1 真机部署请使用 [`g1_real.yaml`](configs/g1_real.yaml) 重新训练，并在安全吊装条件下按 [`DEPLOYMENT_G1.md`](docs/DEPLOYMENT_G1.md) 完成上机检查。

### 方式 B — 从零开始训练（4 条命令）

```bash
# 1. 从官方 PyPI 安装 MJWarp GPU 训练环境（环境要求见 docs/INSTALLATION.md）
uv sync --extra mjwarp

# 2. 将自定义轨迹（放入 data/raw_g1_trajectories 的 .npz / .csv）转换为 50 Hz 训练动作库
#    （完整 129k BONES-SEED 或 LAFAN1 评测库请使用 docs/DATA_PREPARATION.md 中的 `build` / `lafan1`）
uv run flashmimic-prepare-data from-joints --robot g1 --input data/raw_g1_trajectories --output data/my_g1_store

# 3. 单卡训练（<=5,000 条直接读 .npz；不传 --core-index 时自动使用默认采样）
uv run flashmimic-train --config configs/g1_default.yaml --motion-manifest data/my_g1_store/manifest.json --output-dir runs/my_g1

# 4. 评测或导出静态 ONNX + CPU MuJoCo Sim2Sim
uv run flashmimic-eval --checkpoint runs/my_g1/actor_ema.pt --manifest data/my_g1_store/manifest.json --output-dir evals/my_g1
uv run flashmimic-export --checkpoint runs/my_g1/actor_ema.pt --output-dir bundles/my_g1
```

> **大规模动作库**：对于完整 `129k` 动作库（BONES-SEED / T800），请先构建 `mmap` 缓存文件并用 `flashmimic-prepare-data core-index` 生成 4,096 原型索引 `core_index.json`，再向 `flashmimic-train` 传入 `--mmap-sidecar`、`--core-index` 与 `--clip-blacklist configs/data/g1_flat_blacklist.json`。

| 数据管线 | `flashmimic-prepare-data` 子命令 | 输出 |
| :--- | :--- | :--- |
| **1 分钟 G1 示例包** | `demo` | 3 条 50 Hz LAFAN1 Sim2Sim/Viser 回放动作包（`.bin`/`.npz` + `manifest.json`） |
| **G1 BONES-SEED** | `build` | 50 Hz `.npz` + `mmap`（配合 `g1_flat_blacklist.json`） |
| **自定义 G1 / T800** | `from-joints` | 无需 3D 网格的 MuJoCo FK 转换（50 Hz `.npz`） |
| **4,096 原型索引** | `core-index` | 确定性 `core_index.json` |
| **LAFAN1 评测包** | `lafan1 --mode both` | `full-40` 与 `windows-862` 评测集 |
| **EngineAI T800 EMR** | `retarget-t800` | 基于上游 `EMR` 的 25-DoF 动作库 |
| **合成地形包** | `terrain-demo` | 内置 `<=12` 盒演示地形包（`TerrainPack` `.npz`） |

完整数据准备命令（BONES-SEED、LAFAN1、T800 EMR 重定向与地形包）见 [`DATA_PREPARATION.md`](docs/DATA_PREPARATION.md)。

---

## 预设选型

所有 Unitree G1 预设均继承自 [`g1_default.yaml`](configs/g1_default.yaml)。完整超参数、主机内存要求与时钟调度见 [`TRAINING_AND_EVAL.md`](docs/TRAINING_AND_EVAL.md)。

| 类别 | 预设配置 | 适用硬件与场景 | 已验证结果（EMA）/ 说明 |
| :--- | :--- | :--- | :--- |
| **旗舰与研究** | [`g1_default.yaml`](configs/g1_default.yaml) | G1 29-DoF 平地跟踪（`1× H200 · 1.5 h`） | `99.97%` Uni / `95.12%` Str / `8.34` / `56.0 mm` |
| | [`g1_robust.yaml`](configs/g1_robust.yaml) | `+Strong-DR` 强扰动与延迟鲁棒（`1× H200 · 1.5 h`） | `99.98%` Uni / `94.65%` Str / `519.0`（`C6`）/ `305.5`（`C7`） |
| | [`g1_terrain.yaml`](configs/g1_terrain.yaml) | `FlashMimic-Terrain` 12 盒地形（`11×11` 扫描；`--terrain-pack`） | `97.5%` GRAIL-20 / `95.8%` 未见 / `94.79%` 平地 |
| | [`g1_real.yaml`](configs/g1_real.yaml) | `FlashMimic-Real` 五支柱硬件 DR（`1× H200 · 3.0 h`） | 踝关节 SEA + 单层躯干质量/CoM-X DR，统一 `1.0×` PD 部署（[指南](docs/DEPLOYMENT_G1.md)） |
| | [`t800_default.yaml`](configs/t800_default.yaml) | EngineAI T800 25-DoF 声明式 `RobotSpec`（`1× H200 · 1.5 h`） | `99.68%` Uni / `91.38%` Str / `11.34 mm` / `3.43°` |
| **10–45 分钟快训** *（可选）* | [`g1_h200_45m.yaml`](configs/g1_h200_45m.yaml) | `1× H200 · 45 min`（全宽 Dense Critic、Actor-Muon `0.011`、`time_left`） | `99.98%` Uni / `95.36%` Str / `65.24%` LAFAN / `28/28` 后空翻 |
| | [`g1_h200_15m.yaml`](configs/g1_h200_15m.yaml) | `1× H200 · 15 min`（Z2 Critic、Actor-Muon、`time_left`） | `99.95%` Uni / `94.45%` Str / `62.10%` LAFAN / `28/28` 后空翻 |
| | [`g1_h200_10m.yaml`](configs/g1_h200_10m.yaml) | `1× H200 · 10 min`（Z2 Critic、Actor-Muon、`time_left`） | `99.94%` Uni / `93.79%` Str / `60.09%` LAFAN |
| | [`g1_rtx4090_15m.yaml`](configs/g1_rtx4090_15m.yaml) | `1× RTX 4090 24 GB · 15 min`（`< 20 GiB` 显存、Actor-Muon） | `99.90%` Uni / `91.42%` Str / `28/28` 后空翻 |
| | [`g1_rtx4090_10m.yaml`](configs/g1_rtx4090_10m.yaml) | `1× RTX 4090 24 GB · 10 min`（`< 20 GiB` 显存、Z2 Critic） | `99.82%` Uni / `89.53%` Str / `26.7/28` 后空翻 |
| **消费级与工作站 UVA** | [`g1_rtx5090_32gb.yaml`](configs/g1_rtx5090_32gb.yaml) | `1× RTX 5090 32 GB · 3.0 h`（`cpu_pinned`，`>= 64 GiB` 内存） | `99.95%` Uni / `94.71%` Str / `27.1 GiB` 显存 |
| | [`g1_rtx4090_24gb.yaml`](configs/g1_rtx4090_24gb.yaml) | `1× RTX 4090 24 GB · 1.5 h`（`cpu_pinned`，`>= 64 GiB` 内存） | `99.89%` Uni / `92.99%` Str / `19.24 GiB` 显存 |
| | [`g1_l40s_45gb.yaml`](configs/g1_l40s_45gb.yaml) | `1× L40S 45 GB · 4.87 h`（`cpu_pinned`，`>= 96 GiB` 内存） | `99.988%` Uni / `95.064%` Str / `40.19 GiB` 显存 |
| | [`g1_rtx4090_48gb.yaml`](configs/g1_rtx4090_48gb.yaml) | `1× RTX 4090 48 GB` 工作站（`cpu_pinned`，`>= 96 GiB` 内存） | `230,850` 步 UVA 工作站模板 |

<details>
<summary>0-GPU 配置校验与极速预设启动命令</summary>

```bash
# 0-GPU 配置校验（请先用 `flashmimic-prepare-data terrain-demo --output data/demo_terrain_pack.npz` 生成示例地形包）
uv run flashmimic-train --config configs/g1_default.yaml --output-dir runs/g1_default --validate-only
uv run flashmimic-train --config configs/g1_terrain.yaml --terrain-pack data/demo_terrain_pack.npz --output-dir runs/g1_terrain --validate-only
uv run flashmimic-train --config configs/t800_default.yaml --output-dir runs/t800_default --validate-only

# 10–45 分钟快训预设启动（按 `docs/DATA_PREPARATION.md` 构建 data/g1_bones_store、data/g1_bones_mmap 与 data/g1_core_index.json 后运行；替换 --config 可选 g1_rtx4090_15m.yaml、g1_h200_10m.yaml、g1_h200_15m.yaml 或 g1_h200_45m.yaml）
uv run flashmimic-train --config configs/g1_rtx4090_10m.yaml \
  --motion-manifest data/g1_bones_store/manifest.json \
  --mmap-sidecar data/g1_bones_mmap \
  --core-index data/g1_core_index.json \
  --clip-blacklist configs/data/g1_flat_blacklist.json \
  --output-dir runs/g1_rtx4090_10m
```

</details>

---

## 基准评测

### 1. 10–45 分钟快训预设（`1× H200` / `1× RTX 4090 24 GB`，3 种子 EMA）

五套可选快训预设启用了去重 FP16 紧凑回放、`paired_1x` Z2 镜像等变 Actor、批处理 Actor-only Muon 优化器、非对称 Critic `time_left` 特征（`1749D` 纯本体 Actor 与 ONNX 接口保持不变）及按墙钟推进的调度器（`10–15 min` 冲刺采用 Z2 `paired_1x` Critic；`45 min` 旗舰 `g1_h200_45m.yaml` 保留全宽 Dense Critic，在减半墙钟下持平并超越 `1.50 h` 基线；标准预设默认不启用）：

| 预设 | 硬件 · 时长 | `n` | 显存 | Uni (%) | Strict (%) | L | Drift | LAFAN Str. | 空翻 | Sim2Sim |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`g1_h200_45m.yaml`](configs/g1_h200_45m.yaml) | `H200 · 45 m` | 3 | `133.4G` | `99.98` | `95.36` | `8.29` | `56.0` | `65.24%` | `52.3/58` | `8/8` (`<2.8e-6`) |
| [`g1_h200_15m.yaml`](configs/g1_h200_15m.yaml) | `H200 · 15 m` | 3 | `133.4G` | `99.95` | `94.45` | `9.03` | `65.7` | `62.10%` | `50.7/58` | `8/8` (`<1.8e-6`) |
| [`g1_h200_10m.yaml`](configs/g1_h200_10m.yaml) | `H200 · 10 m` | 3 | `132.5G` | `99.94` | `93.79` | `9.40` | `71.0` | `60.09%` | `50.3/58` | `8/8` (`<2.2e-6`) |
| [`g1_rtx4090_15m.yaml`](configs/g1_rtx4090_15m.yaml) | `4090 · 15 m` | 3 | `19.5G` | `99.90` | `91.42` | `10.53` | `83.7` | `50.93%` | `49.7/58` | `8/8` (`<1.8e-6`) |
| [`g1_rtx4090_10m.yaml`](configs/g1_rtx4090_10m.yaml) | `4090 · 10 m` | 3 | `19.3G` | `99.82` | `89.53` | `11.47` | `97.0` | `45.51%` | `49.0/58` | `8/8` (`<1.0e-6`) |

*五套快训预设均已完成 3 种子 EMA 实测、`3/3` ONNX Gate 1（`[1, 1749] -> [1, 29]` 误差 `< 1e-5`）及 `8/8` 原生 CPU MuJoCo Sim2Sim 验证；`g1_h200_45m.yaml`（`95.39%` SWA、`203.1 mm` LAFAN 漂移）与两套 15 分钟预设在全部 3 种子上均达成 `28/28` 后空翻，`g1_rtx4090_10m.yaml` 达成 `26.7/28` 后空翻且显存低于 `20 GiB`。*

### 2. 单卡消费级 / 工作站扩展（`129,430` 条动作，CPU 锁页内存 UVA）

| 运行项 | 时长 | `n` | 显存峰值 | Uni (%) | Strict (%) | L (mm) | Drift | LAFAN Str. | LAFAN L / Drift | CPU ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`H200 · EMA`** | `1.50 h` | 3 | 显存常驻 | `99.97` | `95.12` | `8.34` | `56.0` | `62.45%` | `14.80 / 213.4` | `1.32` |
| **`L40S · 45 GB EMA`** | `4.87 h` | 1 | `40.19 GiB` | `99.988` | `95.064` | `8.36` | `56.2` | `64.97%` | `14.66 / 203.5` | `1.32` |
| **`RTX 5090 · EMA`** | `3.00 h` | 2 | `27.1 GiB` | `99.95` | `94.71` | `8.53` | `59.1` | `62.10%` | `15.41 / 231.6` | `1.58/1.92` |
| `RTX 5090 · SWA` | `3.00 h` | 2 | `27.1 GiB` | `99.95` | `94.75` | `8.58` | `59.0` | `61.72%` | `15.46 / 232.5` | `1.38/1.28` |
| **`RTX 4090 · 24 GB EMA`** | `1.50 h` | 1 | `19.24 GiB` | `99.89` | `92.99` | `9.70` | `76.6` | `54.29%` | `17.55 / 278.7` | `1.35` |

*长时训练（`RTX 4090 24 GB`，`6.11 h`，`19.21 GiB`）达 `99.98%` Uni / `94.72%` Strict / `8.43 mm` L / `56.4 mm` Drift / `61.91%` LAFAN Strict / `1.14 ms` CPU。内存要求与预设时钟详见 [`TRAINING_AND_EVAL.md`](docs/TRAINING_AND_EVAL.md)。*

### 3. 核心旗舰对比（`129,430` 条动作与 `LAFAN1-862`）

*同预算基准：`1× H200`、`1.50 h`，确定性评测（`seed=7`）。`L` 为 `body_local_m × 1000`（指标定义见 [`TRAINING_AND_EVAL.md`](docs/TRAINING_AND_EVAL.md)）。*

| 方法 | 算力 · 时长 | `n` | LAFAN Pass / Str. | LAFAN L / Drift / Jerk | Uni (%) | Strict (%) | L (mm) | Drift (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *SONIC* | `128×L40 · 168 h` | 1 | `790.0 / 576.0` | `31.51 / 410.7 / 156.7` | `99.83` | `96.23` | `27.33` | `106.9` |
| *MimicNow (Official)* | `5090 · 0.25 h` | 1 | `827.0 / 411.0` | `28.00 / 271.6 / 164.9` | `99.98` | `93.49` | `20.82` | `76.7` |
| *PartyMimic* | `H200 · 1.50 h` | 3 | `815.3 / 487.3` | `17.14 / 435.4 / 182.6` | `99.98` | `95.00` | `9.91` | `136.3` |
| `FlashMimic +Strong-DR` | `H200 · 1.50 h` | 2 | `800.5 / 524.0` | `15.39 / 225.5 / 176.5` | `99.98` | `94.65` | `8.65` | `59.9` |
| **`FlashMimic` (EMA)** | **`H200 · 1.50 h`** | **3** | **`795.7 / 538.3`** | **`14.80 / 213.4 / 180.8`** | **`99.97`** | **`95.12`** | **`8.34`** | **`56.0`** |

<details>
<summary>完整 15 方法论文对比表及泛化 / 抗扰 / 世界模型对照详情</summary>

| 方法 | 算力 · 时长 | `n` | LAFAN Pass / Str. | LAFAN L / Drift / Jerk | Uni (%) | Strict (%) | L (mm) | Drift (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *SONIC* | `128×L40 · 168 h` | 1 | `790.0 / 576.0` | `31.51 / 410.7 / 156.7` | `99.83` | `96.23` | `27.33` | `106.9` |
| *MimicNow (Official)* | `5090 · 0.25 h` | 1 | `827.0 / 411.0` | `28.00 / 271.6 / 164.9` | `99.98` | `93.49` | `20.82` | `76.7` |
| *MimicNow (Clean)* | `5090 · 0.25 h` | 3 | `810.0 / 390.7` | `29.61 / 295.0 / 166.1` | `99.98` | `91.99` | `21.52` | `81.0` |
| *SuperMimic-Speedrun* | `H200 · 1.00 h` | 2 | `711.5 / 327.0` | `32.72 / 245.1 / 189.8` | `99.62` | `89.06` | `21.38` | `81.1` |
| *Uni-SuperMimic (native)* | `H200 · 1.00 h` | 2 | `734.0 / 316.5` | `29.70 / 413.5 / 171.1` | `99.76` | `87.28` | `16.82` | `102.0` |
| *Same-MDP PPO (10 h)* | `H200 · 10.0 h` | 1 | `710.0 / 164.0` | `39.70 / 403.5 / 421.1` | `99.12` | `58.59` | `24.40` | `141.0` |
| *Same-MDP PPO (1.5 h)* | `H200 · 1.50 h` | 1 | `624.0 / 24.0` | `51.44 / 689.7 / 399.2` | `95.78` | `35.11` | `33.32` | `343.6` |
| *SuperMimic (Proprio)\** | `H200 · 1.50 h` | 2 | `786.0 / 303.5` | `42.31 / 430.3 / 159.2` | `99.92` | `88.12` | `23.54` | `102.3` |
| *SuperMimic (Priv.)\** | `H200 · 1.50 h` | 2 | `784.5 / 347.0` | `38.61 / 415.1 / 152.9` | `99.93` | `90.95` | `19.94` | `96.6` |
| *Uni-SuperMimic Full-DR* | `H200 · 1.50 h` | 3 | `750.3 / 311.7` | `30.28 / 441.8 / 171.6` | `99.77` | `86.58` | `17.99` | `110.9` |
| *PartyMimic* | `H200 · 1.50 h` | 3 | `815.3 / 487.3` | `17.14 / 435.4 / 182.6` | `99.98` | `95.00` | `9.91` | `136.3` |
| `FlashMimic +Strong-DR` | `H200 · 1.50 h` | 2 | `800.5 / 524.0` | `15.39 / 225.5 / 176.5` | `99.98` | `94.65` | `8.65` | `59.9` |
| **`FlashMimic` (EMA)** | **`H200 · 1.50 h`** | **3** | **`795.7 / 538.3`** | **`14.80 / 213.4 / 180.8`** | **`99.97`** | **`95.12`** | **`8.34`** | **`56.0`** |
| `FlashMimic · 15 min` | `H200 · 0.25 h` | 2 | `774.0 / 433.0` | `19.42 / 329.5 / 195.9` | `99.88` | `91.99` | `10.13` | `85.6` |
| `FlashMimic · 3 h` | `H200 · 3.00 h` | 2 | `811.0 / 536.0` | `14.56 / 211.3 / 181.1` | `99.99` | `95.08` | `8.22` | `55.6` |

- **泛化表现**：在 `52` 位未见演员（3 种子 EMA）上达到 `99.94%` 存活率 / `94.13%` 严格通过率 / `8.66 mm` 局部误差 / `61.5 mm` 全局漂移；训练排除的 `LAFAN1-862` 达 `62.45%` 严格通过率（`538.3/862`）；外部未见 `MotionDecode-228` 取得对比方法中最低的平均全局漂移（`250.3 mm`）。
- **高难度空翻（`42` 段）**：`30 min` 内达成 `41.5/42`，`1.50 h`（3 种子均值）`41.0/42`，`+Strong-DR`、`3.00 h` 与未见演员策略均达 `42.0/42`；移除原型难尾采样则跌至 `0.0/42`。
- **抗扰测试（`LAFAN1-862` Strict）**：`0.5 m/s` 侧向推扰（`C1a`）下 `FlashMimic` EMA 维持 `545.0/862`（标称 `557.3`）；`60 ms` 延迟（`C6`）与复合扰动（`C7`）下 `+Strong-DR` 分别达到 `519.0` 与 `305.5`（EMA）/ `309.5`（SWA），高于 SONIC（`381.0` 与 `240.0`）。
- **同引擎世界模型对照（`1× H200`，`n=2`）**：相对平地 `0-DR`（8 步预测 MSE `1.00×`），世界模型 BPTT 基线在 121 维地形上达 `2.73×` MSE，未见地面接触达 `3.77×`（通过率 `12.5%` vs `70.8%`），强 DR + 延迟下达 `5.59×`（严格通过率 `7.8%` vs `53.1%`）；仰卧起身场景世界模型仍具存活优势。

</details>

### 4. 复杂地形、多机型与 Unitree G1 真机部署

- **复杂地形（`FlashMimic-Terrain`，`11×11` 高程扫描 + 退火，`n=2`）**：GRAIL-20 达 `19.50±0.50/20`（`97.5%`）、未见地形 `11.50±0.50/12`（`95.8%`）、平台 `10/10`、平地 `8/8`（总计 `37.50±0.50/38`；置零扫描跌至 `21.00±2.00/38`），同时保持 `99.94%` 平地存活率 / `94.79%` 平地严格通过率（较 `95.12%` 仅 `−0.33 pp`）。传入 `--terrain-pack <path.npz>` 自动开启。
- **多机型（`EngineAI T800`，25-DoF，`1× H200 · 1.50 h`，`n=2`，`129,778` 条）**：`99.68%` 存活率 / `91.38%` 严格通过率 / `11.34 mm` 局部误差 / `87.9 mm` 全局漂移 / `3.43°` 姿态误差（`LAFAN1` `779.0` pass / `444.5` strict）。
- **零样本真机部署（`FlashMimic-Real`，Unitree G1 29-DoF，纯板载本体感知）**：跨 `10` 个动作完成 `40/40` 次零摔倒实测（总计 `490 s`，`50 Hz` 下板载 CPU 推理均值 `2.65 ms`，`4.10°` 关节 RMSE / `1.18°` IMU 倾角 RMSE）。[`g1_real.yaml`](configs/g1_real.yaml) 集成单阶段五支柱硬件 DR 配方（并联踝关节 SEA 柔顺 DR、单层躯干质量与 `CoM-X` DR、诚实滚转阻尼 DR、统一平滑与站立收敛 DR），面向全关节统一 `1.0×` PD 与无额外钳位补丁部署（详见 [`DEPLOYMENT_G1.md`](docs/DEPLOYMENT_G1.md)）。

---

## Sim2Sim 与真机部署

```bash
# 导出静态 ONNX + deploy.yaml 并打包评测动作集
uv run flashmimic-export --checkpoint runs/g1_default/actor_ema.pt --output-dir bundles/g1_default
uv run python deploy/export_motion_pack.py \
  --source-manifest data/lafan1_g1/windows862/manifest.json \
  --run-config runs/g1_default/config.json \
  --output-dir bundles/g1_default/motions

# 零信任 CPU MuJoCo Sim2Sim 验证（默认支持无网格运行；传入 --mesh-dir <stl_dir> 可加载 STL 外观）
uv run flashmimic-sim2sim \
  --policy-dir bundles/g1_default \
  --motion-dir bundles/g1_default/motions \
  --output-dir bundles/g1_default/sim2sim_report

# 可选纯 CPU 交互式 Viser 浏览器可视化（保留 MJWarp 安装；默认支持无网格运行）
uv sync --extra mjwarp --extra viewer
uv run python deploy/sim2sim_viser.py \
  --onnx bundles/g1_default/exported/policy.onnx \
  --deploy-yaml bundles/g1_default/params/deploy.yaml \
  --motion bundles/g1_default/motions/manifest.json \
  --host 127.0.0.1 --port 8080

# 离线 deploy.yaml 安全检查与 C++17 单元测试
uv run python deploy/flashmimic_contract.py --verify-deploy-yaml bundles/g1_default/params/deploy.yaml
make cpp-test
```

C++17 `unitree_rl_lab` 上机部署与安全预检详见 [`DEPLOYMENT_G1.md`](docs/DEPLOYMENT_G1.md) 与 [`INTEGRATION.md`](deploy/unitree_rl_lab/INTEGRATION.md)。

---

## 核心设计

- **纯 Model-Free RL + 刚体物理**：镜像等变 `SimBaV2 ResRMS` 残差策略（Unitree G1 精确左右对称）搭配多视野 4 通道 `Vector-C51` 分布式 Critic，结合 `UTD=2`、优先经验回放、`1.0 s` 10 帧多尺度前瞻、原型难尾采样与物理可行域随机化（[`g1_default.yaml`](configs/g1_default.yaml)）。
- **单卡消费级 GPU 显存优化（`24–48 GB`）**：CPU 锁页内存 UVA 动作表（[`pinned_motion_table.py`](src/flashmimic/tasks/pinned_motion_table.py)）将动作库显存占用从 `42.49` 压至 `0.082 GiB`，单张 **RTX 4090 (24 GB)**、**RTX 5090 (32 GB)** 或 **L40S (45 GB)** 即可完整训练 `129,430` 条动作库。
- **UniLab `TorchEnv` Direct（开销仅 `0.365%`）**：[`unilab_direct.py`](src/flashmimic/engine/unilab_direct.py) 对接 `unisim` `MjwarpBackend` 并将完整策略步捕获为静态 CUDA Graph，自动注册 `FlashMimicDirectG1Tracking` 与 `FlashMimicDirectT800Tracking`。
- **部署一致性与可视化工具**：内置静态 ONNX 导出、CPU MuJoCo Sim2Sim 验证器（[`sim2sim_mujoco.py`](deploy/sim2sim_mujoco.py)，`1.32 ms` CPU、误差 `< 2×10⁻⁶`）、交互式 Viser 浏览器查看器（[`sim2sim_viser.py`](deploy/sim2sim_viser.py)）、离线 `deploy.yaml` 校验以及经真机验证的 C++17 `unitree_rl_lab` 状态机（[`DEPLOYMENT_G1.md`](docs/DEPLOYMENT_G1.md)）。

---

## 仓库结构

```text
FlashMimic/
├── .agents/skills/flashmimic/  # 内置 Agent Skill 与 0-GPU 契约/评测校验脚本
├── configs/                    # base.yaml + G1 (default/robust/real/terrain/10m/15m/45m/24G/32G/45G/48G) + T800
├── deploy/                     # ONNX 导出、CPU MuJoCo Sim2Sim + Viser、C++17 unitree_rl_lab 状态机
├── docs/                       # 安装、数据准备、训练评测与 G1 部署指南
├── src/flashmimic/
│   ├── algorithms/             # FlashSAC、SimBaV2 ResRMS、Vector-C51、SIR-PER、镜像与紧凑回放
│   ├── assets/                 # Unitree G1 29-DoF 与 EngineAI T800 25-DoF MJCF 模板（网格外置）
│   ├── cli/                    # 命令行入口（train、eval、export、sim2sim、prepare-data、download-weights）
│   ├── data/                   # 动作清单与 mmap 缓存工具
│   ├── engine/                 # MJWarp 引擎、UniLab TorchEnv Direct 封装、调度与运行器
│   ├── evaluation/             # 评测框架、Strict/SuperMimic 协议与 GMT 指标
│   ├── robots/                 # 统一 RobotSpec 定义（Unitree G1 与 EngineAI T800）
│   └── tasks/                  # 共享常量、解析 12 盒地形与 CPU 锁页 UVA 动作表
├── tests/                      # 契约、调度、Skill、RobotSpec、地形、C++17 一致性与极速预设测试
└── weights/                    # 预训练权重注册表（SHA-256 清单）
```

### UniLab 生态兼容

- **`main`（默认）**：基于 **UniLab `TorchEnv`（Direct 模式）**，自动注册 `FlashMimicDirectG1Tracking` 与 `FlashMimicDirectT800Tracking`。具体依赖版本见 [`pyproject.toml`](pyproject.toml) 与 [`INSTALLATION.md`](docs/INSTALLATION.md)。
- **`mba`（独立分支）**：标准 **UniLab Manager-Based Architecture（`ManagerBasedRLEnv`）** 参考实现独立维护于 `mba` 分支，保持 `main` 精简。

---

## 文档索引

- [项目主页](https://flashmimic.github.io)
- [论文（arXiv:2612.45543）](https://arxiv.org/abs/2612.45543)
- [预训练权重（Hugging Face — G1 H200 1.5h EMA Sim2Sim）](https://huggingface.co/caozx1110/FlashMimic)
- [安装指南](docs/INSTALLATION.md)
- [数据准备指南](docs/DATA_PREPARATION.md)
- [训练与评测指南](docs/TRAINING_AND_EVAL.md)
- [Unitree G1 部署指南](docs/DEPLOYMENT_G1.md)
- [Agent Skill 参考](.agents/skills/flashmimic/SKILL.md)
- [预训练权重注册表](weights/README.md)

## 致谢

FlashMimic 基于并与以下开源项目、研究代码库、机器人模型及公开数据集协同工作（许可条款详见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)）：

- **框架与仿真**：[UniLab](https://github.com/Motphys/UniLab) 与 [unisim](https://github.com/unilabsim/unisim)（`TorchEnv` Direct 接口与 `MjwarpBackend`）、[MuJoCo](https://github.com/google-deepmind/mujoco)（原生 CPU Sim2Sim 校验）以及 [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp)（GPU 并行物理仿真）。
- **算法基础与跟踪参考**：[FlashSAC](https://github.com/Holiday-Robot/FlashSAC) 与 [SimBaV2](https://github.com/DAVIAN-Robotics/SimbaV2)（离策略强化学习与超球面残差网络），以及 [SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl)、[BeyondMimic (`whole_body_tracking`)](https://github.com/HybridRobotics/whole_body_tracking) 与 [SuperMimic](https://github.com/HybridRobotics/supermimic)（全身跟踪约定、未来前瞻表示与评测协议）。
  - **[Muon](https://kellerjordan.github.io/posts/muon/)**（Keller Jordan 等）：快训预设中隐藏层矩阵正交化优化器（`HybridMuonAdamW`）的算法来源。
  - **[QMimic](https://github.com/thomasbi1/qmimic)**（ETH Zurich / Amazon FAR）：启发了快训预设中的 Z2 等变 Critic、Action-Only 反向剪枝、Muon 引入以及 Critic 侧 `time_left` 观测设计。
- **机器人描述、重定向与部署**：[Unitree RL Lab](https://github.com/unitreerobotics/unitree_rl_lab)（Unitree G1 29-DoF C++17 FSM 部署脚手架）、[unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2)（底层通信接口）、[unitree_ros](https://github.com/unitreerobotics/unitree_ros)（Unitree G1 描述与网格来源）以及 [EMR](https://github.com/Beat-in-our-hearts/EMR)（可选 EngineAI T800 25-DoF SMPL-X 重定向；T800 MJCF 模板采用 BSD 3-Clause 许可，见 [`LICENSE.txt`](src/flashmimic/assets/t800/LICENSE.txt)）。
- **推理与可视化**：[ONNX Runtime](https://github.com/microsoft/onnxruntime)（静态 CPU 与板载 G1 推理）和 [Viser](https://github.com/viser-project/viser)（可选交互式 3D 浏览器 Sim2Sim 查看器）。
- **公开动作与地形数据集**（本仓库不重新分发）：[BONES-SEED](https://huggingface.co/datasets/bones-studio/seed)、[LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset)（Unitree G1 CSV 见 [LAFAN1 Retargeting Dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)）以及 [GRAIL](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Locomanipulation-GRAIL)。

## 引用

如果 FlashMimic 对您的研究有所帮助，请引用我们的论文：

```bibtex
@article{cao2026flashmimic,
  title         = {FlashMimic: Fast and Precise General Humanoid Motion Tracking with Model-Free RL},
  author        = {Cao, Zhanxiang and Wang, Simiao and Yu, Mingrui and Huang, Jiaxi and Qin, Liangyu and Li, Xiaofan and Zhan, Tianyue and Li, Haoyang and Yan, Liyun and Zhang, Yang and Zhu, Keqi and Chen, Yizhi and Fu, Shengcheng and Huang, Chuxuan and Zhong, Jiangwei and Sun, Qiao and Zhang, Chen and Cui, Hanqing and Jia, Yufei and Gao, Yue},
  journal       = {arXiv preprint arXiv:2612.45543},
  year          = {2026},
  eprint        = {2612.45543},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.45543}
}
```

FlashMimic 构建于 [UniLab](https://github.com/Motphys/UniLab) 生态之上，也欢迎引用 UniLab：

```bibtex
@article{jia2026unilab,
  title         = {UniLab: A Heterogeneous Architecture for Robot RL Beyond GPU-Dominant Paradigms},
  author        = {Jia, Yufei and Cao, Zhanxiang and Yu, Mingrui and Zhang, Heng and Chen, Shenyu and Jiang, Dixuan and Li, Meng and Li, Xiaofan and Liu, Yiyang and Wu, Junzhe and Li, Zheng and Fang, XiLin and Tsui, Ting-Yu and Fu, Shengcheng and Li, Haoyang and Wang, Anqi and Wang, Zifan and Zhu, Dongjie and Cao, Chenyu and Huang, Zhenbiao and Zheng, Ziang and Lu, Jie and Ma, Xin and Wei, Zhengyang and Zhao, Xiang and Zhan, Tianyue and He, Ye and Chen, Yuxiang and Jiang, Yizhou and Li, Yue and Ge, Haizhou and Dong, Yuhang and Jia, Fan and Zhang, Ziheng and Zhang, Meng and Deng, Xiwa and Chen, Zhixing and Shao, Hanyang and Dong, Chenxin and Li, Yixuan and Chen, Yizhi and Chen, Bokui and Zhang, Kaifeng and Cui, Hanqing and Qin, Yusen and Huang, Ruqi and Han, Lei and Wang, Tiancai and Li, Xiang and Gao, Yue and Zhou, Guyue},
  journal       = {arXiv preprint arXiv:2605.30313},
  year          = {2026},
  url           = {https://arxiv.org/abs/2605.30313}
}
```

## 许可证

FlashMimic 基于 [Apache License 2.0](LICENSE) 开源。第三方归属声明见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)。
