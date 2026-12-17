# PrivateSeal v1.1

## Background

In December 2026, we received feedback from a researcher attempting to reproduce PrivateSeal. In response to this feedback, we reviewed our experimental implementation, evaluation procedures, and the publicly released code.

During this review, we identified discrepancies between the publicly released code and the implementation used in our main experiments, as well as inconsistencies between certain implementation details described in the paper and the actual experimental settings. We also found that the reported visual quality metrics were computed using VAE-reconstructed images, rather than the original input images, as the reference.

Following these findings, we conducted reproduction experiments and prepared this update to provide the corrected implementation, clarify the experimental settings, and report the updated evaluation results.

The following sections document these findings, the corresponding corrections, and the reproduction results.

## Clarifications of the Paper

The following table provides corrections and additional implementation details for the original camera-ready version of the paper, based on our review of the experimental code and the subsequent reproduction experiments.


|Item|Description in the Original Paper|Actual Implementation|
|---|---|---|
|Optimization objective (Eqs. 11, 13 and Appendix D.3)|$\mathcal{L}=\lambda_{message}\mathcal{L}_{message}+\lambda_{robust}(\mathcal{L}_{sta}+\mathcal{L}_{rec})+\lambda_{fidelity}\mathcal{L}_{fidelity}$, with $\lambda_{robust}=20$ and $\lambda_{message}=\lambda_{fidelity}=1$.|$\mathcal{L}=20\mathcal{L}_{sta}+\mathcal{L}_{rec}+1000\mathcal{L}_{fidelity}+0.5\mathcal{L}_{message}$, where the stability and reconstruction consistency losses are independently weighted.|
|Reconstruction consistency loss (Eq. 10)|$\mathcal{L}_{rec}=1-\cos(\hat{\delta},\delta)+\max(0,\tau-\|\hat{\delta}\|_2)$.|$\mathcal{L}_{rec}=1-\cos(\hat{\delta},\delta)+0.5\max(0,\tau-\|\hat{\delta}\|_2)$. The retained-energy penalty is weighted by a factor of 0.5.|
|Denoising perturbation (Eq. 8)|The perturbation is scaled by the timestep-dependent coefficient $\alpha_t$, resulting in the denoiser input $z_t+\alpha_t\delta$.|A constant scaling factor of 2 is used instead, resulting in the denoiser input $z_t+2\delta$.|
|Checkpoint selection (Appendix D.3)|The checkpoint with the lowest proxy SD1.5 robustness loss is selected.|For each image, checkpoints with a message loss no greater than the minimum message loss plus 0.5 are retained. Among these checkpoints, the one with the lowest SD1.5 stability loss is selected.|

## Visual Quality Evaluation

In the original experiments, visual quality metrics were computed between the VAE-reconstructed images and the watermarked images, rather than between the original input images and the watermarked images.

We re-evaluated visual quality using the original input images as the reference on a subset of 100 images from W-Bench. The corrected results are as follows:

|PSNR (dB) ↑|SSIM ↑|LPIPS ↓|
|---|---|---|
|29.31|0.8118|0.0905|

We also provide a standalone evaluation script, [evaluate_fidelity.py](../evaluate_fidelity.py), for computing PSNR, SSIM, and LPIPS (AlexNet) between two sets of images. This script does not depend on the PrivateSeal implementation or require a watermarking key.

Run the following command from the repository root:

```bash
python evaluate_fidelity.py --path_a PATH_A --path_b PATH_B --name_a NAME_A --name_b NAME_B --output quality.csv
```

|Argument|Description|
|---|---|
|`--path_a`|Root directory of the first image set.|
|`--path_b`|Root directory of the second image set.|
|`--name_a`|Fixed ending of the relative image paths in the first set.|
|`--name_b`|Fixed ending of the relative image paths in the second set.|
|`--output`|Output CSV file path.|

The script recursively searches for matching images and pairs them by their relative paths after removing the specified endings. It outputs per-image PSNR, SSIM, and LPIPS values without rounding.

The following directory structures are supported:

|Directory structure|`--path_a`|`--path_b`|`--name_a`|`--name_b`|
|---|---|---|---|---|
|`assets/001/original.png` and `assets/001/watermarked.png`|`assets`|`assets`|`/original.png`|`/watermarked.png`|
|`original/cat.png` and `watermarked/cat.png`|`original`|`watermarked`|`.png`|`.png`|
|`assets/cat_original.png` and `assets/cat_watermarked.png`|`assets`|`assets`|`_original.png`|`_watermarked.png`|

An error is raised if a corresponding image is missing or if the paired images have different dimensions.

## Usage

### Key Generation

Use [generate_private_key.py](../generate_private_key.py) to generate a user-specific projection key.

### Watermark Embedding and Verification

The corrected implementation of PrivateSeal is provided in [PrivateSeal_core_corrected.py](./PrivateSeal_core_corrected.py).

The main components are:

|Function|Description|
|---|---|
|`set_key()`|Loads the projection key.|
|`find_zero_space_watermark()`|Optimizes the latent watermark perturbation.|
|`latent_to_image()`|Decodes the latent representation into an image.|
|`image_to_latent()`|Encodes an image into the latent space.|
|`verify_watermark()`|Performs robustness evaluation under image manipulation.|

Before running the experiments, modify the model settings, dataset path, and key path according to your local environment.

For visual quality evaluation, please use the standalone `evaluate_fidelity.py` script described in the previous section.