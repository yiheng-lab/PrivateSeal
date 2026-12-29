import argparse
from PIL import Image
import numpy as np
import torch
from torchmetrics.image import PeakSignalNoiseRatio,StructuralSimilarityIndexMeasure
import lpips
from pathlib import Path
import csv

parser = argparse.ArgumentParser()
psnr_metric = PeakSignalNoiseRatio(data_range=1.0)
ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0)

parser.add_argument("--path_a", type=str, required=True)
parser.add_argument("--path_b", type=str, required=True)
parser.add_argument("--name_a", type=str, required=True)
parser.add_argument("--name_b", type=str, required=True)
parser.add_argument("--output", type=str, required=True)

args = parser.parse_args()

lpips_metric = lpips.LPIPS(net='alex').eval()

root_a = Path(args.path_a)
root_b = Path(args.path_b)

name_a = args.name_a
name_b = args.name_b

results = []

for file_a in sorted(root_a.rglob("*")):
    if not file_a.is_file():
        continue

    relative_a = file_a.relative_to(root_a).as_posix()

    if not relative_a.endswith(name_a):
        continue

    image_id = relative_a.removesuffix(name_a)

    relative_b = image_id + name_b
    file_b = root_b / relative_b

    if not file_b.is_file():
        raise FileNotFoundError(f"Missing image: {file_b}")

    img_original_path = file_a
    img_watermarked_path = file_b

    img_original = torch.from_numpy(np.array(Image.open(img_original_path).convert("RGB"))).float()/255.0
    img_watermarked = torch.from_numpy(np.array(Image.open(img_watermarked_path).convert("RGB"))).float()/255.0

    img_original = img_original.permute(2,0,1).unsqueeze(0)
    img_watermarked = img_watermarked.permute(2,0,1).unsqueeze(0)

    if img_original.shape != img_watermarked.shape:
        raise ValueError(f"Image shape mismatch: {image_id}")

    psnr = psnr_metric(img_watermarked, img_original)
    ssim_value = ssim_metric(img_watermarked, img_original)
    with torch.no_grad():
        lpips_value = lpips_metric(img_original*2-1,img_watermarked*2-1)

    psnr_metric.reset()
    ssim_metric.reset()

    results.append([image_id,psnr.item(),ssim_value.item(),lpips_value.item()])

if not results:
    raise ValueError("No matching images found.")

with open(args.output, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["image_name", "psnr", "ssim", "lpips"])
    writer.writerows(results)