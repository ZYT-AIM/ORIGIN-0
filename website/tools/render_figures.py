"""把论文原图（PDF）渲染成网页用的高清图，输出到 assets/figures/。

用法：python tools/render_figures.py "C:/Users/murphy.zhong/Downloads/UniPretrainer_asset/assets"

- 矢量图和示意图输出 PNG；照片较多的图输出 JPEG（体积小很多，肉眼看不出差别）。
- 宽度约 2400 px，在 2x 高分屏上也清晰。
- fig13 在论文里由 8 张小图拼成（4 列 × 2 行），这里同样拼接。
"""

import sys
from pathlib import Path

import pymupdf
from PIL import Image

OUT = Path(__file__).resolve().parent.parent / "assets" / "figures"
TARGET_W = 2400

# 网页图号（与论文 Figure 编号一致） -> (源文件, 输出格式, 目标宽度)
FIGS = {
    1: ("objective.pdf", "jpg", TARGET_W),
    2: ("architecture.pdf", "png", TARGET_W),
    3: ("system.pdf", "jpg", TARGET_W),
    4: ("data_alignment.pdf", "png", TARGET_W),
    5: ("Curation.pdf", "jpg", TARGET_W),
    9: ("waymo_rollout.pdf", "png", TARGET_W),
    10: ("pretraining/open_loop.pdf", "png", TARGET_W),
    12: ("pretraining/closed_loop.pdf", "png", TARGET_W),
    14: ("sensor-generalization/cam_ablation_ade5s.pdf", "png", TARGET_W),
    15: ("sensor-generalization/fig_resolution_ade.pdf", "png", TARGET_W),
    16: ("sensor-generalization/robotwin_camera_ablation_overlay_c2rfixed.pdf", "png", TARGET_W),
    17: ("training_objectives.pdf", "png", TARGET_W),
    18: ("pixel-probing/pixel_probing_compact.pdf", "jpg", TARGET_W),
    19: ("depth-probe/depth_probing_episodes.pdf", "jpg", TARGET_W),
    20: ("pca-analysis/pca_ab.pdf", "jpg", TARGET_W),
    21: ("pca-analysis/pca_abc.pdf", "jpg", TARGET_W),
    22: ("real-world-deployment/fig_real_nav.pdf", "jpg", 2800),
    23: ("real-world-deployment/fig_real_piper.pdf", "jpg", TARGET_W),
}

FIG13_PARTS = [
    "libero_eef", "libero_plus_eef", "robotwin_eef", "robodojo_eef",
    "libero_joint", "libero_plus_joint", "robotwin_joint", "robodojo_joint",
]


def render(pdf, width):
    page = pymupdf.open(pdf)[0]
    zoom = width / page.rect.width
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def save(img, path, fmt):
    if fmt == "jpg":
        img.save(path, "JPEG", quality=90, optimize=True, progressive=True)
    else:
        img.save(path, "PNG", optimize=True)


def main(src):
    src = Path(src)
    OUT.mkdir(parents=True, exist_ok=True)
    for n, (rel, fmt, width) in FIGS.items():
        img = render(src / rel, width)
        out = OUT / f"fig{n}.{fmt}"
        save(img, out, fmt)
        print(f"fig{n:<3} {rel:<70} {img.width}x{img.height}  {out.stat().st_size / 1024:,.0f} KB")

    # fig13: 4 x 2 拼图
    cell_w, gap = TARGET_W // 4, 16
    cells = [render(src / "pretraining" / f"{p}.pdf", cell_w) for p in FIG13_PARTS]
    cell_h = max(c.height for c in cells)
    sheet = Image.new("RGB", (cell_w * 4 + gap * 3, cell_h * 2 + gap), "white")
    for i, c in enumerate(cells):
        sheet.paste(c, ((i % 4) * (cell_w + gap), (i // 4) * (cell_h + gap)))
    out = OUT / "fig13.png"
    save(sheet, out, "png")
    print(f"fig13  pretraining/*_{{eef,joint}}.pdf (4x2)  {sheet.width}x{sheet.height}  {out.stat().st_size / 1024:,.0f} KB")


if __name__ == "__main__":
    main(sys.argv[1])

