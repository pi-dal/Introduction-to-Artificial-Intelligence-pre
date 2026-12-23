"""将已视觉校验的高清 Slidev 16:9 渲染图 (preview/slide-*.png) 与 slides.md 逐页讲稿备注
打包为高清晰度、跨平台（PowerPoint / Keynote / WPS）零排版偏移的 16:9 PPTX 文件。
"""

from __future__ import annotations

import re
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches

ROOT = Path(__file__).resolve().parent.parent / "slidev-deck"
SLIDES_MD = ROOT / "slides.md"
PREV_DIR = ROOT / "preview"
OUT_PPTX = ROOT / "BBBC048_Slidev演示.pptx"


def extract_speaker_notes(md_text: str) -> list[str]:
    """按 Slidev 分页符提取每页末尾的 HTML 注释讲稿备注。"""
    # 剥离顶部 frontmatter（第一对 --- ... ---）
    parts = re.split(r"(?m)^---\s*$", md_text)
    # Slidev frontmatter 占用 parts[0]（空）与 parts[1]，之后可能含 per-slide frontmatter（如 layout: two-cols-header）
    blocks: list[str] = []
    i = 2
    while i < len(parts):
        chunk = parts[i].strip()
        # 若该段仅为本页 YAML frontmatter（如 layout: two-cols-header），合并到下一页正文
        if re.fullmatch(r"(?:[a-zA-Z0-9_-]+:\s*.+\n?)+", chunk) and i + 1 < len(parts):
            blocks.append(parts[i + 1])
            i += 2
        else:
            blocks.append(parts[i])
            i += 1

    notes: list[str] = []
    for blk in blocks:
        m = re.findall(r"<!--([\s\S]*?)-->", blk)
        notes.append(m[-1].strip() if m else "")
    return notes


def main() -> None:
    pngs = sorted(PREV_DIR.glob("slide-*.png"))
    assert pngs, f"未找到渲染图，请先运行 scripts/export_slidev_pdf.py：{PREV_DIR}"

    notes = extract_speaker_notes(SLIDES_MD.read_text(encoding="utf-8"))
    print(f"Found {len(pngs)} rendered slides and {len(notes)} speaker-note blocks.")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    for idx, png_path in enumerate(pngs):
        slide = prs.slides.add_slide(blank_layout)
        slide.shapes.add_picture(
            str(png_path),
            Inches(0),
            Inches(0),
            width=prs.slide_width,
            height=prs.slide_height,
        )
        if idx < len(notes) and notes[idx]:
            notes_slide = slide.notes_slide
            notes_slide.notes_text_frame.text = notes[idx]

    prs.save(str(OUT_PPTX))
    size_mb = OUT_PPTX.stat().st_size / (1024 * 1024)
    print(f"Exported Slidev PPTX ({len(pngs)} slides, {size_mb:.2f} MB): {OUT_PPTX}")


if __name__ == "__main__":
    main()
