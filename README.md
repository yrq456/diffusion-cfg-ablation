# Diffusion Models from Scratch: DDPM, DDIM & CFG Ablation

This repository contains a PyTorch implementation of fundamental diffusion models built entirely from scratch. It features standard Denoising Diffusion Probabilistic Models (DDPM), Denoising Diffusion Implicit Models (DDIM), and an in-depth empirical analysis of Classifier-Free Guidance (CFG).

## Core Implementations
* **U-Net Backbone:** Custom implementation with ResNet blocks, Multi-Head Attention, Sinusoidal Time Embeddings, and Label Embeddings.
* **Accelerated Sampling:** DDIM sampling logic for skipping timesteps during inference.
* **Classifier-Free Guidance (CFG):** Conditional generation by mixing conditional and unconditional score estimates.
* **Stable Training:** Utilizes absolute path mapping (`os.path.abspath`) for robust weight saving and loading across different execution environments.

## Empirical Analysis: The Impact of Guidance Scale (w)
To deeply understand the fidelity vs. diversity trade-off, I conducted an extensive ablation study on the guidance scale `w` (evaluated on MNIST, primarily targeting `y=4`, with `y=8` as an auxiliary control). All generated samples across the full spectrum of `w` are stored in the `/results` folder.

<p align="center">
  <img src="results/output_cfg_w=-1000.png" width="150" />
  <img src="results/output_cfg_w=-10.png" width="150" />
  <img src="results/output_cfg_w=-1.png" width="150" />
  <img src="results/output_cfg_w=1.png" width="150" />
  <img src="results/output_cfg_w=3.png" width="150" />
  <img src="results/output_cfg_w=20.png" width="150" />
  <img src="results/output_cfg_w=100.png" width="150" />
  <img src="results/output_cfg_w=10000.png" width="150" />
</p>
<p align="center">
  <em>From left to right: w = -1000 (Extreme Repulsion), w = -10 (Negative Guidance), w = -1 (Unconditional Generation), w = 1 (CFG Baseline), w = 3 (Sweet Spot), w = 20 (High-frequency Artifacts), w = 100 (Severe Saturation), w = 10000 (Extreme Extrapolation). Target label y = 4.</em>
</p>

**Key Observations:**
1. **Sweet Spot (w in [1, 7]):** The model achieves the best trade-off. Setting `w=3` yields highly recognizable digits while maintaining natural variance in stroke thickness and writing angle.
2. **Unconditional Baseline & Negative Guidance:** At `w = -1`, the conditional term cancels out entirely, resulting in pure unconditional generation (high diversity, ignoring the target label). As `w` decreases further (e.g., `w <= -3`), the model undergoes true negative guidance (manifold repulsion), actively moving away from the target class and collapsing into specific "distant" digits.
3. **High-frequency Artifacts (w >= 20):** High guidance scales amplify truncation errors during sampling, leading to discrete noise artifacts and slight mode collapse.
4. **Extreme Extrapolation (|w| -> 10^5):** At extreme magnitudes (both highly positive and highly negative values), the conditional score variance explodes, forcing the pixel values to be heavily clipped at the [-1, 1] boundaries. This results in pure black or white artifact blocks, the exact polarity of which depends on the area footprint of the target class.

## Requirements
* PyTorch
* torchvision