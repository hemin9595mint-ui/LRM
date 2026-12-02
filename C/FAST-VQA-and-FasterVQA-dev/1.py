import os
import re
import csv
import cv2
import time
import shutil
import tempfile
import subprocess
from pathlib import Path

import numpy as np

# =========================
# 1. 配置区
# =========================
ROOT_DIR = r"E:\A我的孩子们\1.水下图像增强\返修添加"
FASTVQA_REPO_DIR = r"E:\A我的孩子们\1.水下图像增强\5.视频评价指标\FAST-VQA-and-FasterVQA-dev"   # 改成你的 FastVQA 仓库路径
PYTHON_EXE = r"D:\ProgramData\anaconda3\envs\win\python.exe"  # 你的 python 路径
MODEL_TYPE = "FAST-VQA"  # 可改成 FasterVQA / FAST-VQA / FasterVQA-MT 等

OUTPUT_SUMMARY_CSV = r"./fastvqa_results.csv"
OUTPUT_DETAIL_CSV = r"./fastvqa_details.csv"

FPS = 24
NUM_FRAMES = 8

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
SKIP_DIR_NAMES = {".ipynb_checkpoints", "__pycache__"}


# =========================
# 2. 工具函数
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
    img = safe_imread_unicode(image_path)
    if img is None:
        raise ValueError(f"无法读取图片: {image_path}")

    h, w = img.shape[:2]

    # 保证偶数尺寸，避免部分编码器报错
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


def parse_fastvqa_score(output_text):
    """
    解析 FastVQA 输出里的分数
    常见格式:
    The quality score of the video (range [0,1]) is 0.44953.
    """
    patterns = [
        r"The quality score of the video .*? is ([+-]?\d+(?:\.\d+)?)",
        r"quality score.*?([+-]?\d+(?:\.\d+)?)",
        r"\bis ([+-]?\d+(?:\.\d+)?)\.?\s*$",
    ]
    for p in patterns:
        m = re.search(p, output_text, re.IGNORECASE | re.DOTALL | re.MULTILINE)
        if m:
            return float(m.group(1))

    nums = re.findall(r"[+-]?\d+\.\d+|[+-]?\d+", output_text)
    if nums:
        return float(nums[-1])

    return None


def run_fastvqa(video_path, repo_dir, python_exe, model_type="FAST-VQA"):
    cmd = [
        python_exe,
        "vqa.py",
        "-m", model_type,
        "-v", video_path
    ]

    result = subprocess.run(
        cmd,
        cwd=repo_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="ignore"
    )

    output = result.stdout
    if result.returncode != 0:
        raise RuntimeError(f"FastVQA 运行失败:\n{output}")

    score = parse_fastvqa_score(output)
    if score is None:
        raise RuntimeError(f"无法从输出中解析 FastVQA 分数:\n{output}")

    return score, output


def collect_algorithm_dataset_images(root_dir):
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
        "mean_fastvqa",
        "std_fastvqa",
        "min_fastvqa",
        "max_fastvqa"
    ]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_detail_to_csv(rows, csv_path):
    fieldnames = ["algorithm", "dataset", "image_path", "fastvqa"]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# =========================
# 3. 主程序
# =========================
def main():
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
                    "mean_fastvqa": "",
                    "std_fastvqa": "",
                    "min_fastvqa": "",
                    "max_fastvqa": ""
                })
                print("该数据集没有图片，跳过。")
                continue

            scores = []
            dataset_start = time.time()

            with tempfile.TemporaryDirectory(prefix="fastvqa_tmp_") as tmpdir:
                for idx, img_path in enumerate(img_list, 1):
                    try:
                        video_path = os.path.join(tmpdir, f"{idx:06d}.mp4")
                        image_to_video(
                            img_path,
                            video_path,
                            fps=FPS,
                            num_frames=NUM_FRAMES
                        )

                        score, raw_output = run_fastvqa(
                            video_path=video_path,
                            repo_dir=FASTVQA_REPO_DIR,
                            python_exe=PYTHON_EXE,
                            model_type=MODEL_TYPE
                        )

                        scores.append(score)
                        detail_rows.append({
                            "algorithm": alg_name,
                            "dataset": dataset_name,
                            "image_path": img_path,
                            "fastvqa": score
                        })

                        print(f"[{idx}/{len(img_list)}] 成功: {img_path} | FastVQA = {score:.6f}")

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
            print(f"平均 FastVQA = {mean_score}")

            summary_rows.append({
                "algorithm": alg_name,
                "dataset": dataset_name,
                "num_images": len(scores),
                "mean_fastvqa": mean_score,
                "std_fastvqa": std_score,
                "min_fastvqa": min_score,
                "max_fastvqa": max_score
            })

    total_time = time.time() - total_start
    print(f"\n全部处理完成，总耗时: {total_time:.2f} 秒")

    save_summary_to_csv(summary_rows, OUTPUT_SUMMARY_CSV)
    save_detail_to_csv(detail_rows, OUTPUT_DETAIL_CSV)

    print(f"结果已保存到: {OUTPUT_SUMMARY_CSV}")
    print(f"明细已保存到: {OUTPUT_DETAIL_CSV}")


if __name__ == "__main__":
    main()