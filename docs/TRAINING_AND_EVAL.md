# Training & Evaluation Guide

## 1. Single-Command Training (`flashmimic-train`)

All proven lossless single-GPU FlashMimic optimizations are **enabled by default** inside `flashmimic-train`:
- Zero-MPS single-process dual-stream execution (`SingleProcessFlashSACRunner`, `event_lag1`, `overlap_streams=true`, `infer_amp=true`) — any stale `CUDA_MPS_*` variables are automatically cleared with a warning.
- `StepGraph` + `ObsGraph` + `AutoresetGraph` (`env.autoreset_cuda_graph: true`) CUDA graph capture, deferred finite validation (`env.finite_validation_mode: deferred`, `env.finite_validation_interval: 32`), and `mjwarp_nconmax=64, mjwarp_njmax=384`.
- Pure-downstream ground-contact force filtering (`MjwarpGroundContactStepView`) for the 18-body critic Contact-Shock History (CSH) on official PyPI `unilab==1.7.0` + `unisim-core==2.11.1` (`mujoco-warp==4.1.0`).
- 1-pass Triton 3-step replay gather + fused kinematic left-right mirror augmentation (`FusedReplayMirror`).
- `FastLearner` lossless learner ops (`L1` frozen critic in actor pass, `L2` half-batch critic predictor, `L3` zero-atomic Triton fused 4-channel Vector-C51 loss & analytical backward, `L4a/c` obs-norm cycle cache + device-table Triton row renorm & Polyak/EMA lerp).
- `FastParamOps` + `LoopTrim` + `SkipFixedRewardStats` + `SkipUnusedTokenizer`.

### Flagship Configs

| Config | Budget (`1×H200`, `v170` / `v1510`) | Iterations | EMA Half-Life | SWA Checkpoints |
| :--- | :---: | :---: | :---: | :---: |
| `configs/flashmimic_w30.yaml` | `25.9 min` / `29.0 min` | 50,000 | 3,000 | `42k..50k` |
| `configs/flashmimic_w90.yaml` | `~75 min` / `83.2 min` | 145,000 | 6,000 | `137k..145k` |
| `configs/flashmimic_w120.yaml` *(default)* | `~98 min` / `109.7 min` | 190,000 | 8,000 | `182k..190k` |
| `configs/flashmimic_w180.yaml` | `~181 min` / `~201 min` | 350,000 | 15,000 | `342k..350k` |

Run training:

```bash
flashmimic-train \
  --config configs/flashmimic_w120.yaml \
  --motion-manifest /path/to/manifest.json \
  --output-dir runs/flashmimic_w120_s42 \
  --seed 42
```

### Ablations & Debug Opt-Outs

Single-variable Table II ablation configs live under `configs/ablations/`:
- `configs/ablations/wo_d2a.yaml`
- `configs/ablations/wo_simbav2.yaml`
- `configs/ablations/wo_vecc51.yaml`
- `configs/ablations/wo_sirper.yaml`
- `configs/ablations/wo_fastlearner.yaml`

You can also disable individual runtime optimizations on the command line for profiling or debugging:

```bash
flashmimic-train \
  --config configs/flashmimic_w120.yaml \
  --motion-manifest /path/to/manifest.json \
  --output-dir runs/debug_run \
  --max-iterations 100 \
  --num-envs 256 \
  --no-fast-learner \
  --no-step-graph
```

---

## 2. Unified Evaluation (`flashmimic-eval`)

`flashmimic-eval` evaluates both full FlashSAC learner checkpoints (`model_*.pt`, with optional `--ema-half-life`) and compact portable actor packs (`*.pt`) under either:
- **`supermimic`** *(default)*: deterministic noiseless rollout, sliding friction `1.0`, unified pelvis height (`|Δz| > 0.25 m`) and tilt (`|ΔR22| > 0.8`) termination criteria.
- **`strict`**: deterministic noiseless rollout at sliding friction `1.0` with the 4-term SONIC Strict failure union (`anchor_pos`, `anchor_ori`, `ee_body_pos`, `foot_pos_xyz`) intersected with unified success (`Nat ⊆ Uni`).

```bash
flashmimic-eval \
  --checkpoint runs/flashmimic_w120_s42/model_190000.pt \
  --ema-half-life 8000 \
  --manifest /path/to/eval_manifest.json \
  --protocol supermimic \
  --output-dir evals/w120_s42
```

Outputs written to `--output-dir`:
- `summary.json`: aggregate success rates (`native_success_pct`, `unified_success_pct`) and standardized GMT metrics (`mpjpe_l_mm`, `fm_mpjpe_mm`, `pck50_pct`, `bodyori_deg`, `root_drift_mean_mm`, `wrist_pos_mm`, `ankle_pos_mm`, `evel_mm_per_frame`, `eacc_mm_per_frame2`).
- `per_clip.csv`: per-clip GMT breakdown across all 14 tracked bodies.
- `clips.npz`: raw per-clip step counts, returns, and geometry sums.
