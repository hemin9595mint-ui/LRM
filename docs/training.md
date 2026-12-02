# Physics-guided underwater video enhancement

This release trains a five-frame generator with unpaired clean images and a framewise PatchGAN discriminator. The generator estimates RGB illumination, transmission and signed noise, inverts the underwater formation equation, and refines the coarse result together with the observed clip using four bidirectional selective state-space blocks. Each block scans time, height and width. At inference the generator produces the final RGB output directly.

## Setup

Use Python 3.10 or later and install a matched PyTorch and torchvision build for your GPU. The training and inference checks used Python 3.10, PyTorch 2.1.1, torchvision 0.16.1, CUDA 12.1 and an RTX 3090. The manuscript reports Python 3.12, PyTorch 2.8.0, CUDA 12.8 and a 32 GB Tesla V100. The default selective scan runs in PyTorch.

Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
```

## Data

Place the IWUV frames in `LRM/sequences/{train,val,test}/` and the three JSONL files in `LRM/sequences/manifests/`, or use `--sequence-dir` to point to the existing tree. Copies of those manifests are in `splits/IWUV/`. Each row identifies five ordered frames, a source video and a group. The trainer checks all 6,575 frame files, their hashes, and the separation of source and group IDs across the 1,060 training, 150 validation and 105 sequence-test clips. The available split records lack source IDs for the separate 114-video evaluation. That set requires a separate source-video inventory. [IWUV dataset resources](https://github.com/hemin9595mint-ui/LRM/tree/70a7631d1ba4490d45d060cb27aa2b9851cd33ec)

For IWUV training, build the clean image pool from the UIEB raw/reference directories and the LOL training high-exposure directory using the command below. If your installation already has the prepared `LRM/enhancement_manifests/` directory, reuse it. The two UIEB still-image recipes read the image directories directly.

```bash
python -m data.prepare --data-root LRM \
  --input-dir inputs --reference-dir references \
  --aux-dir /data/extra/train/high --aux-list splits/LOL_train.txt
```

| Split | Contents and use |
|---|---|
| UIEB clean training pool | 838 high-quality references. Holding out 50 pairs by name leaves 840 candidates. The raw images for candidates `648_img_.png` and `831_img_.png` are pixel-identical to held-out inputs `582_img_.png` and `720_img_.png`, respectively. Both candidate pairs are excluded. |
| LOL clean training pool | 475 high-exposure images. The original 475-name experiment list was unavailable. The supplied list takes the first 475 of the 485 training names in Unicode filename order. |
| UIEB paired evaluation | 50 pairs given in `splits/UIEB_test.txt`. The evaluator checks the raw and aligned reference file hashes. |

The trainer independently samples one of the 1,313 clean images for each IWUV clip. All five frames share one crop and augmentation. Validation uses a fixed reference choice and center crop per clip. Single-image test folders may contain mixed resolutions.

Existing installations can reuse their prepared reference directory and public-v1 generator checkpoints. Pass the existing checkpoint path to inference or evaluation, or the original full checkpoint to `train.py --resume`.

## UIEB still-image training

Use `--input-dir` and `--reference-dir` to select the original images and their references. The loader decodes and augments one raw image per sample, then repeats that tensor across all five positions. The clean-domain loss draws a reference independently from the training pool. Repeated stills contain no observed inter-frame motion.

In `stills` mode, both directories are scanned independently, including subdirectories. Reference filenames may differ from the raw filenames. The run configuration records the actual number of clean images. For the complete UIEB reference pool this count is 890. The split and paired evaluation modes use the exact filenames in the distributed split lists.

| Option | Training inputs | Validation inputs |
|---|---|---|
| `--source stills` | Every image in the input directory, including the 50 paired benchmark inputs when using the full UIEB collection | Five-frame clips in `manifests/val.jsonl` under the sequence directory |
| `--source stills-split` | 796 UIEB images | 42 UIEB images, from a fixed split of the bundled 838 eligible names |

```bash
python train.py --source stills --data-root LRM --style-weights pretrained/vgg16-397923af.pth --output runs/new_uve --epochs 200 --seed 42 --device cuda
python train.py --source stills-split --data-root LRM --style-weights pretrained/vgg16-397923af.pth --output runs/heldout --epochs 200 --seed 42 --device cuda
```

Use `stills-split` for the 50-pair held-out UIEB benchmark. Its train/validation split is independent of the model initialization seed. Both still-image modes read the reference images directly. The default `sequence` mode uses five consecutive frames.

## Training from random initialization

The generator and discriminator start with random parameters. The style loss uses frozen ImageNet VGG16 features. The LPIPS evaluator uses AlexNet. For a standalone checkout, place the two official weight files in `pretrained/`. Both tools check their SHA-256 digests. [VGG16 weights](https://download.pytorch.org/models/vgg16-397923af.pth) · [AlexNet weights](https://download.pytorch.org/models/alexnet-owt-7be5be79.pth)

```bash
python train.py --data-root LRM --style-weights pretrained/vgg16-397923af.pth --output runs/uve --epochs 200 --seed 42 --device cuda
```

The defaults are five frames, 256 × 256 crops, batch size 8 and Adam with a constant learning rate of 0.0002. Each epoch prints the generator and discriminator losses for training and validation. Each seed directory contains the run configuration, per-epoch history, validation-selected generator in `best.pt`, and complete resumption state in `last.pt`. The selection criterion implemented here minimizes the weighted validation generator objective with the discriminator-dependent term omitted. Each epoch has a seed derived from the run seed and epoch index. Identical results across different GPU/software versions are not guaranteed.

To resume seed 42 after interruption, use its own checkpoint and supply the desired total epoch count.

```bash
python train.py --data-root LRM --style-weights pretrained/vgg16-397923af.pth --resume runs/uve/seed_42/last.pt --epochs 200 --device cuda
```

For five independent runs, use a fresh output parent. Train each seed once.

```bash
for s in 4 42 123 3407 2024; do
  python train.py --data-root LRM --style-weights pretrained/vgg16-397923af.pth --epochs 200 --seed "$s" --device cuda --output runs/five_seeds || exit 1
done
```

## Objectives and ablations

The Retinex target is the exponential of a Gaussian-filtered log image (sigma 3, epsilon 0.001). A learned network estimates the illumination used in both the inverse initialization and forward reconstruction. Forward consistency compares the observed frame with a reconstruction from the final Mamba output. The noise estimate has an L1 sparsity penalty. Clean-domain guidance compares normalized D65 Lab statistics and frozen VGG16 Gram matrices at relu1_2, relu2_2 and relu3_3. Luminance gradients are compared with the corresponding input frame. The temporal term compares adjacent enhancement residuals using motion weights (Gaussian sigma 1.5 and gamma 10).

The degradation and clean-domain terms have weight 1. Illumination, noise, temporal and adversarial terms each have weight 0.01. The clean-domain color, style and structure weights are 1, 0.01 and 0.1. Framewise distances are averaged within a frame, then summed over the five frames (four differences for the temporal term). Color statistics sum over channels. Adversarial terms average over frames and patches. These reductions follow the explicit time/channel sums in the manuscript and differ from the all-element means in the earlier public loss file. Each optimizer clips gradient norm at 1.

For an ablation add `--drop-loss` with one of `illumination`, `noise`, `clean_domain`, `temporal`, `degradation`, or `adversarial`. Use a separate output parent for each experiment. To check the pipeline quickly in a fresh directory, add `--epochs 1 --max-train-batches 1 --max-val-batches 1` to a training command.

## Inference and paired evaluation

```bash
python infer.py --checkpoint runs/uve/seed_42/best.pt --mode single --input test --output results/test_uve42 --device cuda
python infer.py --checkpoint runs/uve/seed_42/best.pt --mode sequence --input LRM/sequences/test --output results/clips_uve42 --device cuda
python -m evaluation.paired --data-root LRM --checkpoint runs/uve/seed_42/best.pt --alexnet-weights pretrained/alexnet-owt-7be5be79.pth --output results/uieb50_seed42 --device cuda
python -m evaluation.paired --data-root LRM --runs runs/five_seeds --alexnet-weights pretrained/alexnet-owt-7be5be79.pth --output results/uieb50_five --device cuda
```

Single-image inference repeats one image across the five positions and writes the center prediction. For video, place the ordered frames of each clip in their own directory. Sequence inference uses the most centered available window for each frame and repeats boundary frames for short clips. Both modes save original-size RGB PNGs. The default output tile edge is 256 with 64 pixels of context. Set `--tile 0` for full-frame inference if memory permits. Stateful spatial scans can yield different results with different tile settings, so keep the settings fixed for comparisons.

Paired evaluation generates fresh predictions and writes `per_image.csv` and `summary.json`. It evaluates quantized RGB at native resolution with RGB PSNR, channelwise SSIM (7 × 7), and LPIPS-AlexNet v0.1. The five-seed summary reports the mean and sample standard deviation of the five per-run means. The summary records the best epochs, checkpoint hashes, data protocol and inference settings.

## Architecture and experiment provenance

The generator uses the public width-32, four-block, state-size-16 configuration. Its generator has **347,180 parameters**, and its training discriminator has **314,337**. The manuscript reports **10.136M** parameters. The architecture/checkpoint and counting procedure for that table were unavailable. The historical FLOPs, runtime and quality tables have not been reproduced with this release. Report new measurements alongside the exact split and run configuration. The implementations of other video, detection and underwater quality benchmarks remain in their respective evaluation projects. [Public model](https://github.com/hemin9595mint-ui/LRM/blob/70a7631d1ba4490d45d060cb27aa2b9851cd33ec/model.py) · [Benchmark resources](https://github.com/hemin9595mint-ui/LRM/tree/70a7631d1ba4490d45d060cb27aa2b9851cd33ec)

```bash
python -m evaluation.profile
python -m evaluation.profile --time --device cuda
```

The optional timing runs 20 warm-up clips and 100 measured five-frame clips of size 256 × 256 with batch size 1, then reports elapsed time per clip and per frame. The timing excludes file I/O.

The UVE generator, selective scan and physics modules in `models/` derive from revision `70a7631d1ba4490d45d060cb27aa2b9851cd33ec`. The training implementation splits independent scan lines and recomputes activations during backpropagation to reduce memory use. The model weights and scan axes retain the public layout. The original core utility notice is in `licenses/core-LICENSE.txt`. [Selective scan](https://github.com/hemin9595mint-ui/LRM/blob/70a7631d1ba4490d45d060cb27aa2b9851cd33ec/mamba.py) · [Physics](https://github.com/hemin9595mint-ui/LRM/blob/70a7631d1ba4490d45d060cb27aa2b9851cd33ec/physics.py) · [Style features](https://github.com/hemin9595mint-ui/LRM/blob/70a7631d1ba4490d45d060cb27aa2b9851cd33ec/losses.py)
