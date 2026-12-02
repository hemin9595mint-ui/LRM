import os
import csv
import time
from pathlib import Path

import numpy as np
import numpy as np
np.int = int
import torch
from PIL import Image
from torchvision import transforms

from VSFA import VSFA
from CNNfeatures import get_features


# =========================
# 1. 配置区
# =========================
ROOT_DIR = r"E:\A我的孩子们\1.水下图像增强\返修添加"
MODEL_PATH = r"./models/VSFA.pt"
OUTPUT_SUMMARY_CSV = r"./vsfa_results.csv"
OUTPUT_DETAIL_CSV = r"./vsfa_details.csv"

NUM_FRAMES = 8          # 每张图片复制成多少帧
FRAME_BATCH_SIZE = 32

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
SKIP_DIR_NAMES = {".ipynb_checkpoints", "__pycache__"}


# =========================
# 2. 工具函数
# =========================
def is_hidden_or_skip_dir(path: Path):
    return any(part in SKIP_DIR_NAMES for part in path.parts)


def safe_open_image_pil(image_path):
    """
    用 PIL 读取图片，兼容 Windows 中文路径
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"文件不存在: {image_path}")

    img = Image.open(image_path).convert("RGB")
    return img


def image_to_repeated_tensor(image_path, num_frames=8):
    """
    单张图片 -> 重复帧视频张量 [T, C, H, W]
    """
    img = safe_open_image_pil(image_path)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    frame = transform(img)  # [C, H, W]
    repeated_video = frame.unsqueeze(0).repeat(num_frames, 1, 1, 1)  # [T, C, H, W]
    return repeated_video


def load_vsfa_model(model_path, device):
    model = VSFA()
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def predict_vsfa_for_image_direct(image_path, model, device,
                                  num_frames=8, frame_batch_size=32):
    """
    图片直接复制成伪视频帧，然后送入 VSFA
    """
    transformed_video = image_to_repeated_tensor(image_path, num_frames=num_frames)

    features = get_features(
        transformed_video,
        frame_batch_size=frame_batch_size,
        device=device
    )
    features = torch.unsqueeze(features, 0)  # [1, T, feat_dim]

    with torch.no_grad():
        features = features.to(device)
        input_length = torch.ones(1, 1, device=device) * features.shape[1]
        outputs = model(features, input_length)
        y_pred = outputs[0][0].detach().cpu().numpy().item()

    return float(y_pred)


def collect_algorithm_dataset_images(root_dir):
    """
    返回结构:
    {
        algorithm_name: {
            dataset_name: [img1, img2, ...]
        }
    }
    """
    result = {}

    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"根目录不存在: {root_dir}")

    for alg_dir in sorted(root.iterdir()):
        if not alg_dir.is_dir():
            continue
        if is_hidden_or_skip_dir(alg_dir):
            continue

        alg_name = alg_dir.name
        result[alg_name] = {}

        for dataset_dir in sorted(alg_dir.iterdir()):
            if not dataset_dir.is_dir():
                continue
            if is_hidden_or_skip_dir(dataset_dir):
                continue

            dataset_name = dataset_dir.name
            imgs = []

            for p in sorted(dataset_dir.rglob("*")):
                if not p.is_file():
                    continue
                if is_hidden_or_skip_dir(p):
                    continue
                if p.suffix.lower() in IMG_EXTS:
                    imgs.append(str(p))

            result[alg_name][dataset_name] = imgs

    return result


def save_summary_to_csv(rows, csv_path):
    fieldnames = [
        "algorithm",
        "dataset",
        "num_images",
        "mean_vsfa",
        "std_vsfa",
        "min_vsfa",
        "max_vsfa"
    ]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_detail_to_csv(rows, csv_path):
    fieldnames = [
        "algorithm",
        "dataset",
        "image_path",
        "vsfa"
    ]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


# =========================
# 3. 主程序
# =========================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading VSFA model...")
    model = load_vsfa_model(MODEL_PATH, device)

    data_dict = collect_algorithm_dataset_images(ROOT_DIR)

    summary_rows = []
    detail_rows = []

    total_start = time.time()

    for alg_name, dataset_dict in data_dict.items():
        print(f"\n========== 算法: {alg_name} ==========")

        for dataset_name, img_list in dataset_dict.items():
            print(f"\n--- 数据集: {dataset_name} | 图片数量: {len(img_list)} ---")

            if len(img_list) == 0:
                summary_rows.append({
                    "algorithm": alg_name,
                    "dataset": dataset_name,
                    "num_images": 0,
                    "mean_vsfa": "",
                    "std_vsfa": "",
                    "min_vsfa": "",
                    "max_vsfa": ""
                })
                print("该数据集没有图片，跳过。")
                continue

            scores = []
            dataset_start = time.time()

            for idx, img_path in enumerate(img_list, 1):
                try:
                    score = predict_vsfa_for_image_direct(
                        img_path,
                        model=model,
                        device=device,
                        num_frames=NUM_FRAMES,
                        frame_batch_size=FRAME_BATCH_SIZE
                    )
                    scores.append(score)

                    detail_rows.append({
                        "algorithm": alg_name,
                        "dataset": dataset_name,
                        "image_path": img_path,
                        "vsfa": score
                    })

                    print(f"[{idx}/{len(img_list)}] 成功: {img_path} | VSFA = {score:.6f}")

                except Exception as e:
                    print(f"[{idx}/{len(img_list)}] 失败: {img_path}")
                    print(f"错误信息: {e}")

            if len(scores) > 0:
                mean_score = float(np.mean(scores))
                std_score = float(np.std(scores))
                min_score = float(np.min(scores))
                max_score = float(np.max(scores))
            else:
                mean_score = ""
                std_score = ""
                min_score = ""
                max_score = ""

            dataset_time = time.time() - dataset_start
            print(f"数据集 {dataset_name} 处理完成，耗时 {dataset_time:.2f} 秒")
            print(f"平均 VSFA = {mean_score}")

            summary_rows.append({
                "algorithm": alg_name,
                "dataset": dataset_name,
                "num_images": len(scores),
                "mean_vsfa": mean_score,
                "std_vsfa": std_score,
                "min_vsfa": min_score,
                "max_vsfa": max_score
            })

    total_time = time.time() - total_start
    print(f"\n全部处理完成，总耗时: {total_time:.2f} 秒")

    save_summary_to_csv(summary_rows, OUTPUT_SUMMARY_CSV)
    save_detail_to_csv(detail_rows, OUTPUT_DETAIL_CSV)

    print(f"结果已保存到: {OUTPUT_SUMMARY_CSV}")
    print(f"明细已保存到: {OUTPUT_DETAIL_CSV}")


if __name__ == "__main__":
    main()