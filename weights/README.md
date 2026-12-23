# Pretrained FlashMimic Weights Registry

Pretrained binary checkpoints (`.pt` portable actor packs and `.onnx` deployment bundles) are **not** committed to git. Instead, [`weights/manifest.json`](manifest.json) tracks the canonical model identifiers and SHA-256 verification metadata for upcoming public GitHub Release artifacts.

## Current Deliverables (Semantic Presets)

| Model ID | Preset Config | Weight Type | Intended Use |
| :--- | :--- | :---: | :--- |
| `flashmimic-g1-default-ema` | [`configs/g1_default.yaml`](../configs/g1_default.yaml) | **EMA** *(default)* | Default Unitree G1 29-DoF tracking policy (`96.52%` BONES-SEED Nat, `9.61 mm` MPJPE-L, `60.2 mm` root drift) |
| `flashmimic-g1-robust-swa` | [`configs/g1_robust.yaml`](../configs/g1_robust.yaml) | **SWA** *(all-weather)* | High-perturbation / delayed-control Unitree G1 policy (5-node FP64 SWA with `UnitLinear` reprojection) |
| `flashmimic-g1-robust-ema` | [`configs/g1_robust.yaml`](../configs/g1_robust.yaml) | **EMA** | Companion EMA weights for the all-weather G1 preset |

For interactive policy showcases and full benchmark tables, see the official project page at [https://flashmimic.caozx.site](https://flashmimic.caozx.site).

## Listing & Downloading Verified Weights

```bash
# List staged / released models
flashmimic-download-weights --list

# Download and SHA-256 verify a specific model once public release artifacts are published
flashmimic-download-weights --model flashmimic-g1-default-ema --output-dir weights/downloaded
```

Every downloaded file is verified against its recorded SHA-256 digest before use; mismatches are deleted immediately.

## Exporting Locally Trained Checkpoints

Training with `flashmimic-train` writes sanitized portable actor packs (`actor_ema.pt` and, when SWA is enabled, `actor_swa.pt`) plus `config.json` directly into `--output-dir`. Export to static ONNX + `deploy.yaml` with:

```bash
flashmimic-export --checkpoint runs/g1_default/actor_ema.pt --output-dir bundles/g1_default
```
