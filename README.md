# PrivateSeal

Code for the NeurIPS 2026 Paper "PrivateSeal: Low-Sensitivity Latent Directions for Diffusion-Resilient User-Specific Watermarking" by Yiheng Chen, Zhong Ji, Zhihao Li, Boyu Wang.

## Abstract

Diffusion-driven image editing and regeneration are becoming increasingly widespread. This creates an urgent need for watermarking methods that can embed imperceptible yet verifiable signals into existing images for ownership attribution and provenance tracking. Existing methods fail to simultaneously satisfy three practical requirements: robustness against diffusion-based transformations, non-iterative verification, and scalable support for per-user key assignment at low overhead. To address these challenges, we propose PrivateSeal, a watermarking framework for pre-existing images under diffusion-based transformations. The perturbation is encouraged to lie along low-sensitivity latent directions, so that the embedded signal is less likely to be suppressed during diffusion-based editing or regeneration. During verification, the embedded message is reliably recovered via a simple latent-space projection using the corresponding key. This design allows a platform to assign independent projection keys to different users, accounts, or images without retraining or modifying the verifier, while maintaining non-iterative verification. Extensive experiments on the W-Bench benchmark show that PrivateSeal achieves competitive robustness against diffusion-based regeneration and editing, with additional cross-model and cross-dataset evaluations further validating its strong transferability.

## Updates

**December 2026 — PrivateSeal v1.1**

We have released a corrected implementation following feedback from a researcher attempting to reproduce PrivateSeal. This update addresses discrepancies in the previously released code, clarifies several implementation details described in the paper, and provides corrected visual quality evaluation results.

Please refer to [PrivateSeal v1.1](./PrivateSeal_v1.1/README.md) for details.


## Which Version Should I Use?

|Version|Description|
|:--|--|
| [PrivateSeal v1.0](./PrivateSeal_v1.0) | The original publicly released implementation, retained for historical reference. Not recommended for reproducing the paper's results.                                 |
| [PrivateSeal v1.1](./PrivateSeal_v1.1) | The corrected implementation, accompanied by technical clarifications and updated visual quality evaluation results. Recommended for reproducing the main experiments. |

For usage instructions and version-specific configurations, please refer to the README in the corresponding directory.

## Requirements

The following dependency versions were used in our December 2026 reproduction experiments.

Create a conda environment and install the required dependencies.

```bash
conda create -n privateseal python=3.12 -y
conda activate privateseal

pip install torch==2.10.0 torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cu128

pip install -r requirements.txt
```

## Shared Utilities

The following utility scripts are available in the repository root:

|Script|Description|
|---|---|
|[generate_private_key.py](./generate_private_key.py)|Generates user-specific projection keys.|
|[evaluate_fidelity.py](./evaluate_fidelity.py)|Computes per-image PSNR, SSIM, and LPIPS between two sets of images.|

Usage instructions for the visual quality evaluation script are provided in the [Visual Quality Evaluation](./PrivateSeal_v1.1/README.md#visual-quality-evaluation) section of the v1.1 README.

## W-Bench Evaluation

Our diffusion-attack evaluation follows the pipelines from [VINE/W-Bench](https://github.com/Shilin-LU/VINE). W-Bench is a separate project with its own license and dependencies and is not bundled into this repository.

## Responsible Use

PrivateSeal is intended for research on provenance, ownership verification, and responsible media tracking. Users are responsible for complying with applicable laws, platform policies, dataset licenses, and model licenses. Do not use watermarking to misrepresent authorship or ownership.

## Citation

If you use this code, please cite the PrivateSeal paper:

```bibtex
@inproceedings{chen2026privateseal,
    title={PrivateSeal: Low-Sensitivity Latent Directions for Diffusion-Resilient User-Specific Watermarking},
    author={Yiheng Chen and Zhong Ji and Zhihao Li and Boyu Wang},
    booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
    year={2026}
}
```