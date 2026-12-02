# A Physics-Guided Framework for Underwater Video Enhancement in Aquaculture Environments

This repository contains the five-frame UVE training and inference code, enhanced images, per-image scores, and evaluation scripts. The generator estimates underwater degradation components and refines the restored frames with spatiotemporal Mamba blocks.

## Materials for reproducing the tables

| Folder | Contents | How to use it |
| --- | --- | --- |
| [A — Enhanced outputs](A/) | Images grouped by method, the [original evaluation record](A/1.xlsx), and the [recomputed baseline scores](A/2.csv). | Match each enhanced image to its reference by filename. The original workbook documents the duplicated entries in the earlier comparison. Use the CSV for the corrected baseline comparison. |
| [B — Random-seed results](B/) | Outputs for seeds 4, 42, 123, 2024, and 3407, with a [per-image and per-seed workbook](B/3.xlsx). | For the paired UIEB results, average the 50 image scores within each seed, then compute the mean and sample standard deviation across the five seed averages. The 250 records cover the same 50 image pairs. |
| [C — Evaluation code](C/) | [PSNR, SSIM and LPIPS](C/PSNR_SSIM_LPIPS.py), [underwater image-quality metrics](C/right-Underwater-image-evaluation-metrics/), and video-quality tools for [DOVER](C/DOVER-master/), [FAST-VQA](C/FAST-VQA-and-FasterVQA-dev/) and [VSFA](C/VSFA-master/). | Set input, reference and output paths for the metric being evaluated. Video-quality tools have their own dependencies and pretrained evaluation weights. |

## IWUV dataset

- [IWUV dataset package — Google Drive](https://drive.google.com/drive/folders/1KNclntJYwPm4SKDm6jheOOVMnkB8PWWZ?usp=sharing)
- [Complete video resources — Baidu Netdisk](https://pan.baidu.com/s/1aDUMFCk1-qVB29uUQ8QeGg). Extraction code: `1234`.

## Installation

Run the following commands from the repository root. The public implementation has been checked with Python 3.10 and PyTorch 2.1.1. Install compatible builds of PyTorch and torchvision for your CUDA environment, then install the project requirements.

```bash
python -m pip install -r requirements.txt
mkdir -p pretrained
curl -fL https://download.pytorch.org/models/vgg16-397923af.pth -o pretrained/vgg16-397923af.pth
```

The frozen VGG16 weights are used by the style loss during training.

## Train UVE on IWUV sequences

Put the five-frame sequence data under `LRM/sequences/`, including the frame directories and `manifests/`. Place the paired image collections used to prepare the reference pool in `LRM/inputs/` and `LRM/references/`. If preparing the pool for the first time, replace the auxiliary directory below with your local LOL high-exposure training directory.

```bash
python -m data.prepare --data-root LRM --input-dir inputs --reference-dir references --aux-dir /path/to/LOL/train/high --aux-list splits/LOL_train.txt
python train.py --source sequence --data-root LRM --style-weights pretrained/vgg16-397923af.pth --epochs 200 --seed 42 --device cuda --output runs/iwuv
```

## Train UVE on the UIEB split

Place the original UIEB images under `LRM/inputs/` and the corresponding reference collection under `LRM/references/`. The `stills-split` recipe uses the distributed filename lists to exclude the 50 evaluation pairs. It uses 796 training images and 42 validation images. Each sampled input image occupies all five frame positions. To run all five seeds on Linux:

```bash
for seed in 4 42 123 2024 3407; do
  python train.py --source stills-split --data-root LRM --style-weights pretrained/vgg16-397923af.pth --output runs/uieb_split --epochs 200 --seed "$seed" --device cuda || exit 1
done
```

## Inference with a trained checkpoint

Training saves the validation-selected generator to `seed_<seed>/best.pt` under the chosen output directory. For independent images and genuine video frames, respectively:

```bash
python infer.py --checkpoint runs/uieb_split/seed_42/best.pt --mode single --input /path/to/images --output results/images --device cuda
python infer.py --checkpoint runs/iwuv/seed_42/best.pt --mode sequence --input /path/to/video_frames --output results/videos --device cuda
```

Use a new or empty output directory. For sequence inference, store each video's ordered frames in a separate directory. Model checkpoints for the reported experiments are planned for release upon acceptance, with the corresponding code version and commands. See the [training and evaluation guide](docs/training.md) for the data layout, split protocol, and additional options.
