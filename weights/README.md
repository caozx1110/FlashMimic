# Pretrained Weights Registry

Pretrained FlashMimic checkpoints (`*.pt`) and exported Unitree G1 deployment ONNX models (`*.onnx`) are **not committed to git**. Instead, [`manifest.json`](manifest.json) records exact SHA-256 checksums, byte sizes, and verified benchmark metrics for every official release artifact.

## Available Flagship Models

| Model ID | Training Config | Engine | Pure Train (`1×H200`) | BONES-129k `Uni` / `Nat` (%) | `MPJPE-L` (mm) | `Drift` (mm) | Gate 1 ONNX `max_abs` | `.pt` SHA-256 (prefix) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `flashmimic-w120-v1510-ema` | `configs/flashmimic_w120.yaml` | `v1510` (190k) | 109.7 min | 99.81 / 94.43 | 19.95 | 59.0 | `2.34e-6` | `79dd72fd484af8a8` |
| `flashmimic-w120-v1510-swa` *(default G1)* | `configs/flashmimic_w120.yaml` | `v1510` (190k) | 109.7 min | 99.82 / 94.50 | 19.62 | 54.8 | `2.64e-6` | `31bf21f94e2ff1ba` |
| `flashmimic-w180-v161-ema` | `configs/flashmimic_w180.yaml` | `v161` (350k) | 183.8 min | 99.84 / 95.19 | 19.14 | 54.2 | `1.01e-6` | `a17a8ac48864b21e` |
| `flashmimic-w180-v161-swa` | `configs/flashmimic_w180.yaml` | `v161` (350k) | 183.8 min | 99.84 / 95.20 | 19.47 | 53.1 | `9.54e-7` | `2c41aaf2afc6f859` |

Each model ships three ~31 MiB artifacts (`*.pt` sanitized `flashmimic.actor-pack.v1`, `*.onnx` static `[1,1749]->[1,29]` policy, and `*_with_decoder.onnx` static policy + reference-residual soft-knee VFF decoder).

## Downloading & Verifying Weights

Once public release artifacts are uploaded to GitHub Releases / HuggingFace Hub, download and verify SHA-256 hashes automatically via:

```bash
flashmimic-download-weights --list
flashmimic-download-weights --model flashmimic-w120-v1510-swa --output-dir weights/downloaded
```

Every `.pt` actor pack uses the sanitized `flashmimic.actor-pack.v1` tensor schema and loads directly into `flashmimic-eval` and `flashmimic-export` with `0.0` numerical drift.
