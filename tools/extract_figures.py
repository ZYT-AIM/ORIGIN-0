"""从论文 PDF 中裁剪图片，输出到 assets/paper/figN.png（临时图，后续替换为高清图）。

用法：python tools/extract_figures.py ../UniPretrainer1223.pdf
图的区域 = 图注上方、上一段正文下方之间的所有矢量/位图/文字元素的并集。
"""

import re
import sys
from pathlib import Path

import pymupdf

ZOOM = 3  # ~216 dpi
OUT = Path(__file__).resolve().parent.parent / "assets" / "paper"
CAPTION = re.compile(r"^Figure\s?(\d+)\s")
# 个别图上方紧贴着短正文行，自动规则切不掉，手动下移上边界（单位：pt）
TOP_TRIM = {20: 18, 23: 30}


def is_body_text(block, page_width):
    x0, y0, x1, y1, text = block[:5]
    return len(text) > 350 and (x1 - x0) > page_width * 0.6


def figure_rect(page, cap_rect):
    w = page.rect.width
    blocks = page.get_text("blocks")
    # 图的上边界：图注上方最近的一段正文或另一个图注的底部
    top = 36.0
    for b in blocks:
        if b[3] <= cap_rect.y0 - 1 and (is_body_text(b, w) or CAPTION.match(" ".join(b[4].split()))):
            top = max(top, b[3])
    rects = []
    for d in page.get_drawings():
        r = d["rect"]
        if r.y0 >= top - 1 and r.y1 <= cap_rect.y0 + 1 and r.width < w * 0.98:
            rects.append(r)
    for info in page.get_image_info():
        r = pymupdf.Rect(info["bbox"])
        if r.y0 >= top - 1 and r.y1 <= cap_rect.y0 + 1:
            rects.append(r)
    for b in blocks:
        r = pymupdf.Rect(b[:4])
        if r.y0 >= top - 1 and r.y1 <= cap_rect.y0 + 1 and not is_body_text(b, w):
            rects.append(r)
    if not rects:
        return None
    u = rects[0]
    for r in rects[1:]:
        u |= r
    return (u + (-4, -4, 4, 4)) & page.rect


def main(pdf_path):
    OUT.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(pdf_path)
    seen = set()
    for pno, page in enumerate(doc):
        for b in page.get_text("blocks"):
            text = " ".join(b[4].split())
            m = CAPTION.match(text)
            # 只要真正的图注（以 "Figure N" 开头且较长），跳过正文里的引用
            if not m or len(text) < 60 or m.group(1) in seen:
                continue
            if "summarizes how" in text[:60]:
                continue
            rect = figure_rect(page, pymupdf.Rect(b[:4]))
            if rect is None or rect.height < 40:
                continue
            rect.y0 += TOP_TRIM.get(int(m.group(1)), 0)
            seen.add(m.group(1))
            pix = page.get_pixmap(matrix=pymupdf.Matrix(ZOOM, ZOOM), clip=rect)
            fn = OUT / f"fig{m.group(1)}.png"
            pix.save(fn)
            print(f"fig{m.group(1)}: page {pno + 1}, {rect}, {pix.width}x{pix.height}")


if __name__ == "__main__":
    main(sys.argv[1])
