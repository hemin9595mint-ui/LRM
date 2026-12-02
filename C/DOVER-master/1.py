import os
import csv
import cv2
import time
import yaml
import torch
import tempfile
from pathlib import Path

import numpy as np

from dover.datasets import UnifiedFrameSampler, spatial_temporal_view_decomposition
from dover.models import DOVER


# =========================
# 1. 配置区
# =========================
ROOT_DIR = r"E:\A我的孩子们\1.水下图像增强\返修添加"
DOVER_OPT_PATH = r"./dover.yml"

OUTPUT_SUMMARY_CSV = r"./dover_results.csv"
OUTPUT_DETAIL_CSV = r"./dover_details.csv"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

FPS = 24
NUM_FRAMES = 8

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
SKIP_DIR_NAMES = {".ipynb_checkpoints", "__pycache__"}


# =========================
# 2. 归一化参数
# =========================
mean, std = (
    torch.FloatTensor([123.675, 116.28, 103.53]),
    torch.FloatTensor([58.395, 57.12, 57.375]),
)


# =========================
# 3. 工具函数
# =========================
def is_hidden_or_skip_path(path: Path):
    return any(part in SKIP_DIR_NAMES for part in path.parts)


def safe_imread_unicode(image_path):
    """
    兼容 Windows 中文路径
    """
    data = np.fromfile(image_path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return img


def image_to_video(image_path, video_path, fps=24, num_frames=8):
    """
    将单张图片复制为伪视频
    """
    img = safe_imread_unicode(image_path)
    if img is None:
        raise ValueError(f"无法读取图片: {image_path}")

    h, w = img.shape[:2]

    # 保证宽高为偶数，避免 mp4 编码异常
    if w % 2 == 1:
        img = img[:, :-1]
        w -= 1
    if h % 2 == 1:
        img = img[:-1, :]
        h -= 1

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(video_path, fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"无法创建视频: {video_path}")

    for _ in range(num_frames):
        writer.write(img)

    writer.release()


def fuse_results(results: list):
    """
    DOVER 默认融合方式，输出 [0,1] 范围整体分数
    """
    x = (results[0] - 0.1107) / 0.07355 * 0.6104 + (
        results[1] + 0.08285
    ) / 0.03774 * 0.3896
    return 1 / (1 + np.exp(-x))


def load_dover_model(opt_path, device):
    with open(opt_path, "r", encoding="utf-8") as f:
        opt = yaml.safe_load(f)

    evaluator = DOVER(**opt["model"]["args"]).to(device)
    evaluator.load_state_dict(
        torch.load(opt["test_load_path"], map_location=device)
    )
    evaluator.eval()

    return evaluator, opt


def build_temporal_samplers(dopt):
    temporal_samplers = {}
    for stype, sopt in dopt["sample_types"].items():
        if "t_frag" not in sopt:
            temporal_samplers[stype] = UnifiedFrameSampler(
                sopt["clip_len"],
                sopt["num_clips"],
                sopt["frame_interval"]
            )
        else:
            temporal_samplers[stype] = UnifiedFrameSampler(
                sopt["clip_len"] // sopt["t_frag"],
                sopt["t_frag"],
                sopt["frame_interval"],
                sopt["num_clips"],
            )
    return temporal_samplers


def prepare_views(video_path, dopt, device):
    temporal_samplers = build_temporal_samplers(dopt)

    views, _ = spatial_temporal_view_decomposition(
        video_path,
        dopt["sample_types"],
        temporal_samplers
    )

    for k, v in views.items():
        num_clips = dopt["sample_types"][k].get("num_clips", 1)
        views[k] = (
            ((v.permute(1, 2, 3, 0) - mean) / std)
            .permute(3, 0, 1, 2)
            .reshape(v.shape[0], num_clips, -1, *v.shape[2:])
            .transpose(0, 1)
            .to(device)
        )

    return views


def predict_dover_for_image(image_path, evaluator, opt, device, fps=24, num_frames=8):
    """
    单张图片 -> 伪视频 -> DOVER 分数
    返回:
        fused_score: 融合总分
        raw_results: [technical_score, aesthetic_score]
    """
    dopt = opt["data"]["val-l1080p"]["args"]

    with tempfile.TemporaryDirectory(prefix="dover_tmp_") as tmpdir:
        temp_video = os.path.join(tmpdir, "temp.mp4")
        image_to_video(image_path, temp_video, fps=fps, num_frames=num_frames)

        views = prepare_views(temp_video, dopt, device)

        with torch.no_grad():
            raw_results = [r.mean().item() for r in evaluator(views)]
            fused_score = float(fuse_results(raw_results))

    return fused_score, raw_results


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
        if is_hidden_or_skip_path(alg_dir):
            continue

        alg_name = alg_dir.name
        result[alg_name] = {}

        for dataset_dir in sorted(alg_dir.iterdir()):
            if not dataset_dir.is_dir():
                continue
            if is_hidden_or_skip_path(dataset_dir):
                continue

            dataset_name = dataset_dir.name
            imgs = []

            for p in sorted(dataset_dir.rglob("*")):
                if not p.is_file():
                    continue
                if is_hidden_or_skip_path(p):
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
        "mean_dover",
        "std_dover",
        "min_dover",
        "max_dover"
    ]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_detail_to_csv(rows, csv_path):
    fieldnames = [
        "algorithm",
        "dataset",
        "image_path",
        "dover",
        "technical_score",
        "aesthetic_score"
    ]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# =========================
# 4. 主程序
# =========================
def main():
    print(f"Using device: {DEVICE}")
    print("Loading DOVER model...")

    evaluator, opt = load_dover_model(DOVER_OPT_PATH, DEVICE)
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
                    "mean_dover": "",
                    "std_dover": "",
                    "min_dover": "",
                    "max_dover": ""
                })
                print("该数据集没有图片，跳过。")
                continue

            scores = []
            dataset_start = time.time()

            for idx, img_path in enumerate(img_list, 1):
                try:
                    fused_score, raw_results = predict_dover_for_image(
                        image_path=img_path,
                        evaluator=evaluator,
                        opt=opt,
                        device=DEVICE,
                        fps=FPS,
                        num_frames=NUM_FRAMES
                    )

                    scores.append(fused_score)

                    detail_rows.append({
                        "algorithm": alg_name,
                        "dataset": dataset_name,
                        "image_path": img_path,
                        "dover": fused_score,
                        "technical_score": raw_results[0],
                        "aesthetic_score": raw_results[1]
                    })

                    print(
                        f"[{idx}/{len(img_list)}] 成功: {img_path} | "
                        f"DOVER = {fused_score:.6f}"
                    )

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
            print(f"平均 DOVER = {mean_score}")

            summary_rows.append({
                "algorithm": alg_name,
                "dataset": dataset_name,
                "num_images": len(scores),
                "mean_dover": mean_score,
                "std_dover": std_score,
                "min_dover": min_score,
                "max_dover": max_score
            })

    total_time = time.time() - total_start
    print(f"\n全部处理完成，总耗时: {total_time:.2f} 秒")

    save_summary_to_csv(summary_rows, OUTPUT_SUMMARY_CSV)
    save_detail_to_csv(detail_rows, OUTPUT_DETAIL_CSV)

    print(f"结果已保存到: {OUTPUT_SUMMARY_CSV}")
    print(f"明细已保存到: {OUTPUT_DETAIL_CSV}")


if __name__ == "__main__":
    main()