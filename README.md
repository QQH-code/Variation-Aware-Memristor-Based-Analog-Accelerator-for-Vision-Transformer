# Variation-Aware-Memristor-Based-Analog-Accelerator-for-Vision-Transformer
This repository contains code and scripts for the paper:
**"Variation-Aware Memristor-Based Analog Accelerator for Vision Transformer"**.

## What's included
- MATLAB-based analytical model for area/energy/latency estimation of a memristor-based analog ViT accelerator.
- (Optional) Scripts for running sweeps across patch size / heads / image size and generating plots.

## Quick start
### Requirements
- MATLAB

### Run
Example:
```matlab
% Example usage (edit parameters as needed)
[A_total, E_total, T_total, A_detail, E_detail, T_detail] = patch_analog_version(16, 12, 224);
