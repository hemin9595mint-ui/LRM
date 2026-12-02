

from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
import sys
import warnings
import zipfile
from collections import defaultdict
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

RESULT_ROOT = Path(r"E:\A我的孩子们\1.水下图像增强\3.结果图")
GT_ROOT = Path(r"E:\A我的孩子们\1.水下图像增强\测试集\reference-50")

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
MAIN_HEADER = [
    "method", "raw_folder", "prediction_name", "prediction_path",
    "gt_name", "gt_path", "PSNR", "SSIM", "LPIPS",
]
SUMMARY_HEADER = ["method", "image_count", "PSNR_mean", "SSIM_mean", "LPIPS_mean"]
ERROR_HEADER = ["method", "prediction_name", "prediction_path", "reason"]
RESIZE_HEADER = ["method", "prediction_name", "prediction_size", "gt_size", "resize_action"]


def natural_key(value: object):
    return [int(v) if v.isdigit() else v.casefold()
            for v in re.split(r"(\d+)", str(value))]


def strip_output_suffixes(name: str) -> str:
    """去除尾部算法输出后缀，但保留原图片名中可能存在的 .png/.jpg。"""
    result = name
    for _ in range(8):
        updated = re.sub(
            r"(?:[\s_\-]+)(?:out|output|pred|prediction|enhanced|enhance|result|final)$",
            "", result, flags=re.IGNORECASE,
        )
        if updated == result:
            break
        result = updated
    return result


def normalize_stem(stem: str) -> str:
    """统一各种预测图命名；支持 4_img_.png_out.png -> 4_img_.png。"""
    value = stem.casefold().strip()
    # 例如 pred.stem = '4_img_.png_out'，先去 _out，再去残留的 .png。
    # 每轮去输出后缀/图片扩展名，兼容重复生成的后缀。
    for _ in range(8):
        updated = strip_output_suffixes(value)
        for ext in IMAGE_EXTS:
            if updated.endswith(ext):
                updated = updated[:-len(ext)]
                break
        if updated == value:
            break
        value = updated
    return value.rstrip("_- .")


def embedded_original_name(pred: Path) -> str | None:
    """把 `4_img_.png_out.png` 还原成 `4_img_.png`，供优先精确匹配。"""
    unwrapped = strip_output_suffixes(pred.stem.casefold().strip())
    return unwrapped if Path(unwrapped).suffix.casefold() in IMAGE_EXTS else None


def list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.casefold() in IMAGE_EXTS),
        key=lambda p: natural_key(p.name),
    )


def index_references(paths: list[Path]):
    by_name, by_stem, by_normalized = defaultdict(list), defaultdict(list), defaultdict(list)
    for path in paths:
        by_name[path.name.casefold()].append(path)
        by_stem[path.stem.casefold()].append(path)
        by_normalized[normalize_stem(path.stem)].append(path)
    return by_name, by_stem, by_normalized


def match_reference(pred: Path, indexes):
    """优先原名精确匹配；兼容 .png_out.png；有歧义时不强行配对。"""
    by_name, by_stem, by_normalized = indexes
    # 例：预测 4_img_.png_out.png，参考 4_img_.png。
    # 先用原始文件名精确匹配，避免规范化时末尾下划线被删除而产生歧义。
    candidates = [("完全同名", by_name, pred.name.casefold())]
    recovered = embedded_original_name(pred)
    if recovered is not None:
        candidates.append(("还原内嵌扩展名后精确匹配", by_name, recovered))
    candidates.extend([
        ("相同主文件名", by_stem, pred.stem.casefold()),
        ("规范化名称", by_normalized, normalize_stem(pred.stem)),
    ])
    for label, group, key in candidates:
        matches = group.get(key, [])
        if len(matches) == 1:
            return matches[0], None
        if len(matches) > 1:
            return None, f"{label}匹配到多个参考图：" + "、".join(p.name for p in matches)
    return None, "在reference-50中未找到对应参考图像"


# 只用Python标准库创建.xlsx，额外无需安装Excel/Pandas/OpenPyXL。
# 表1的表头和列顺序与用户提供的示例完全一致。
def make_xlsx(path: Path, sheets: list[tuple[str, list[list]]]):
    ss = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    pkg = "http://schemas.openxmlformats.org/package/2006/relationships"
    ctyp = "http://schemas.openxmlformats.org/package/2006/content-types"

    def excel_col(idx: int) -> str:
        result = ""
        while idx > 0:
            idx, remainder = divmod(idx - 1, 26)
            result = chr(65 + remainder) + result
        return result

    def cell_xml(row_idx: int, col_idx: int, value, header=False) -> str:
        addr = f"{excel_col(col_idx)}{row_idx}"
        if value is None:
            return ""
        if isinstance(value, (float, int)) and not isinstance(value, bool):
            if math.isfinite(value):
                style = ' s="2"' if isinstance(value, float) else ""
                return f'<c r="{addr}"{style}><v>{value}</v></c>'
            value = "Inf" if value > 0 else "-Inf" if value < 0 else "NaN"
        style = ' s="1"' if header else ""
        return (f'<c r="{addr}" t="inlineStr"{style}>'
                f'<is><t xml:space="preserve">{escape(str(value))}</t></is></c>')

    def widths_for(sheet_name: str) -> list[float]:
        if sheet_name == "逐图像明细":
            return [16, 57, 29, 66, 29, 66, 15, 15, 15]
        if sheet_name == "算法汇总":
            return [18, 18, 20, 20, 20]
        if sheet_name == "异常记录":
            return [17, 30, 66, 75]
        return [17, 30, 25, 25, 35]

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        override = [
            ('/xl/workbook.xml', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml'),
            ('/xl/styles.xml', 'application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml'),
        ]
        override += [(f'/xl/worksheets/sheet{i}.xml', 'application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml')
                     for i in range(1, len(sheets) + 1)]
        z.writestr('[Content_Types].xml',
                   f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   f'<Types xmlns="{ctyp}">'
                   '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                   '<Default Extension="xml" ContentType="application/xml"/>' +
                   ''.join(f'<Override PartName={quoteattr(n)} ContentType={quoteattr(t)}/>' for n, t in override) +
                   '</Types>')
        z.writestr('_rels/.rels',
                   f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   f'<Relationships xmlns="{pkg}">'
                   f'<Relationship Id="rId1" Type="{rel}/officeDocument" Target="xl/workbook.xml"/>'
                   '</Relationships>')
        sheet_xml = ''.join(f'<sheet name={quoteattr(name)} sheetId="{i}" r:id="rId{i}"/>'
                            for i, (name, _) in enumerate(sheets, 1))
        z.writestr('xl/workbook.xml',
                   f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   f'<workbook xmlns="{ss}" xmlns:r="{rel}"><sheets>{sheet_xml}</sheets></workbook>')
        links = ''.join(f'<Relationship Id="rId{i}" Type="{rel}/worksheet" Target="worksheets/sheet{i}.xml"/>'
                        for i in range(1, len(sheets) + 1))
        links += f'<Relationship Id="rId{len(sheets)+1}" Type="{rel}/styles" Target="styles.xml"/>'
        z.writestr('xl/_rels/workbook.xml.rels',
                   f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   f'<Relationships xmlns="{pkg}">{links}</Relationships>')

        z.writestr('xl/styles.xml',
                   f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   f'<styleSheet xmlns="{ss}">'
                   '<numFmts count="1"><numFmt numFmtId="164" formatCode="0.000000"/></numFmts>'
                   '<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font>'
                   '<font><b/><sz val="11"/><color rgb="FFFFFFFF"/><name val="Calibri"/></font></fonts>'
                   '<fills count="3"><fill><patternFill patternType="none"/></fill>'
                   '<fill><patternFill patternType="gray125"/></fill>'
                   '<fill><patternFill patternType="solid"><fgColor rgb="FF205781"/><bgColor indexed="64"/></patternFill></fill></fills>'
                   '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
                   '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
                   '<cellXfs count="3">'
                   '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
                   '<xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1"/>'
                   '<xf numFmtId="164" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/>'
                   '</cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>'
                   '</styleSheet>')

        for idx, (sheet_name, rows) in enumerate(sheets, 1):
            count = len(rows[0]) if rows else 1
            last = f"{excel_col(count)}{max(1, len(rows))}"
            cols = widths_for(sheet_name)
            coldefs = ''.join(f'<col min="{j}" max="{j}" width="{width}" customWidth="1"/>'
                              for j, width in enumerate(cols, 1))
            body = []
            for row_no, row in enumerate(rows, 1):
                height = ' ht="25" customHeight="1"' if row_no == 1 else ''
                cells = ''.join(cell_xml(row_no, col_no, value, header=(row_no == 1))
                                for col_no, value in enumerate(row, 1))
                body.append(f'<row r="{row_no}"{height}>{cells}</row>')
            content = (
                f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                f'<worksheet xmlns="{ss}"><dimension ref="A1:{last}"/>'
                '<sheetViews><sheetView workbookViewId="0">'
                '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'
                '<selection pane="bottomLeft" activeCell="A2" sqref="A2"/>'
                '</sheetView></sheetViews><sheetFormatPr defaultRowHeight="18"/>'
                f'<cols>{coldefs}</cols><sheetData>{"".join(body)}</sheetData>'
                f'<autoFilter ref="A1:{last}"/></worksheet>'
            )
            z.writestr(f'xl/worksheets/sheet{idx}.xml', content)


def choose_raw_folder(method_dir: Path) -> Path | None:
    for child in method_dir.iterdir():
        if child.is_dir() and child.name.casefold() == 'raw-50':
            return child
    return None


def evaluate(args):
    try:
        import numpy as np
        import torch
        import lpips
        from PIL import Image
        from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    except ImportError as exc:
        print(f'缺少依赖：{exc}', file=sys.stderr)
        print('请先运行：python -m pip install numpy Pillow scikit-image torch torchvision lpips', file=sys.stderr)
        raise SystemExit(1) from exc

    result_root = args.result_root
    gt_root = args.gt_root
    if not result_root.is_dir():
        raise SystemExit(f'结果图目录不存在：{result_root}')
    if not gt_root.is_dir():
        raise SystemExit(f'参考图像目录不存在：{gt_root}')

    references = list_images(gt_root)
    if not references:
        raise SystemExit(f'参考目录没有找到可读的图片文件：{gt_root}')
    indexes = index_references(references)
    dirs = sorted((p for p in result_root.iterdir() if p.is_dir()), key=lambda p: natural_key(p.name))
    methods = [(d.name, raw) for d in dirs if (raw := choose_raw_folder(d)) is not None]
    if args.method:
        methods = [(m, raw) for m, raw in methods if m.casefold() == args.method.casefold()]
    if not methods:
        raise SystemExit('结果图目录下没有找到有效的 {算法名}\\raw-50 文件夹')

    device = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    print(f'参考图：{len(references)} 张；算法：{len(methods)} 个；LPIPS设备：{device}')
    print('初始化LPIPS(AlexNet)中，首次使用可能下载预训练权重……')
    try:
        lpips_model = lpips.LPIPS(net='alex').to(device).eval()
    except Exception as exc:
        raise SystemExit('LPIPS初始化失败；请确认已安装依赖、首次下载权重有网络连接。\n' + str(exc)) from exc

    rows, errors, resize_logs = [], [], []
    stats = defaultdict(list)
    for method, raw_folder in methods:
        images = list_images(raw_folder)
        print(f'\n[{method}] 共 {len(images)} 张：{raw_folder}', flush=True)
        if not images:
            errors.append([method, '', str(raw_folder), 'raw-50 文件夹没有图像'])
        for i, pred_path in enumerate(images, 1):
            gt_path, reason = match_reference(pred_path, indexes)
            if gt_path is None:
                errors.append([method, pred_path.name, str(pred_path), reason])
                print(f'  [{i}/{len(images)}] 跳过：{pred_path.name} ({reason})')
                continue
            try:
                with Image.open(gt_path) as im:
                    gt_image = im.convert('RGB')
                with Image.open(pred_path) as im:
                    pred_image = im.convert('RGB')
                gt_size, pred_size = gt_image.size, pred_image.size
                if pred_size != gt_size:
                    pred_image = pred_image.resize(gt_size, Image.Resampling.BICUBIC)
                    resize_logs.append([
                        method, pred_path.name,
                        f'{pred_size[0]}x{pred_size[1]}',
                        f'{gt_size[0]}x{gt_size[1]}',
                        '增强图resize到参考图，BICUBIC',
                    ])
                gt = np.asarray(gt_image, dtype=np.uint8)
                pred = np.asarray(pred_image, dtype=np.uint8)
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore', category=RuntimeWarning)
                    psnr = float(peak_signal_noise_ratio(gt, pred, data_range=255))
                ssim = float(structural_similarity(gt, pred, channel_axis=2, data_range=255))

                # LPIPS 必须输入 RGB, float32, [-1, 1], NCHW。
                pred_tensor = torch.from_numpy(np.ascontiguousarray(
                    np.transpose(pred.astype(np.float32) / 127.5 - 1.0, (2, 0, 1))
                )).unsqueeze(0).to(device)
                gt_tensor = torch.from_numpy(np.ascontiguousarray(
                    np.transpose(gt.astype(np.float32) / 127.5 - 1.0, (2, 0, 1))
                )).unsqueeze(0).to(device)
                with torch.inference_mode():
                    lpips_value = float(lpips_model(pred_tensor, gt_tensor).item())
                if not all(math.isfinite(v) for v in (ssim, lpips_value)):
                    raise ValueError('SSIM或LPIPS产生了NaN/Inf')

                rows.append([
                    method, str(raw_folder), pred_path.name, str(pred_path),
                    gt_path.name, str(gt_path), round(psnr, 6), round(ssim, 6), round(lpips_value, 6),
                ])
                stats[method].append((psnr, ssim, lpips_value))
                print(f'  [{i}/{len(images)}] {pred_path.name} -> {gt_path.name} '
                      f'PSNR={psnr:.6f}  SSIM={ssim:.6f}  LPIPS={lpips_value:.6f}', flush=True)
            except Exception as exc:
                errors.append([method, pred_path.name, str(pred_path),
                               f'计算失败：{type(exc).__name__}：{exc}'])
                print(f'  [{i}/{len(images)}] 失败：{pred_path.name}；{exc}', file=sys.stderr)

    summary = []
    for method, _ in methods:
        scores = stats.get(method, [])
        def avg(index):
            return round(statistics.fmean(r[index] for r in scores), 6) if scores else None
        summary.append([method, len(scores), avg(0), avg(1), avg(2)])

    csv_path = result_root / 'PSNR_SSIM_LPIPS_逐图像结果.csv'
    xlsx_path = result_root / 'PSNR_SSIM_LPIPS_逐图像结果.xlsx'
    with csv_path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(MAIN_HEADER)
        writer.writerows(rows)

    make_xlsx(xlsx_path, [
        ('逐图像明细', [MAIN_HEADER, *rows]),
        ('算法汇总', [SUMMARY_HEADER, *summary]),
        ('异常记录', [ERROR_HEADER, *errors]),
        ('尺寸调整记录', [RESIZE_HEADER, *resize_logs]),
    ])

    print('\n============ 计算完成 ============')
    print('有效图像：', len(rows))
    print('跳过/失败：', len(errors))
    print('尺寸不一致：', len(resize_logs))
    print('Excel：', xlsx_path)
    print('CSV  ：', csv_path)
    print('\n算法汇总（PSNR↑ / SSIM↑ / LPIPS↓）：')
    for method, count, psnr, ssim, lpips_value in summary:
        print(f'  {method:16} n={count:4}  PSNR={psnr}  SSIM={ssim}  LPIPS={lpips_value}')


def main():
    parser = argparse.ArgumentParser(description='批量计算PSNR、SSIM、LPIPS，输出指定的9列表格。')
    parser.add_argument('--result-root', type=Path, default=RESULT_ROOT,
                        help='增强结果根目录：里面包含各算法的raw-50文件夹')
    parser.add_argument('--gt-root', type=Path, default=GT_ROOT, help='reference-50参考图目录')
    parser.add_argument('--method', default='', help='只计算某个算法，如 CLIP；默认全部')
    parser.add_argument('--cpu', action='store_true', help='强制用CPU计算LPIPS')
    args = parser.parse_args()
    evaluate(args)


if __name__ == '__main__':
    main()
