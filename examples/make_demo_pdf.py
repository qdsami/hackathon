"""Builds examples/demo_requirements.pdf from demo_requirements.md (synthetic test document).

Usage:  python examples/make_demo_pdf.py
"""

import html
import re
from pathlib import Path

import pymupdf

HERE = Path(__file__).parent
SRC, DST = HERE / "demo_requirements.md", HERE / "demo_requirements.pdf"


def md_to_html(md: str) -> str:
    out = []
    for line in md.splitlines():
        s = line.strip()
        if not s:
            continue
        text = html.escape(re.sub(r"\*\*(.+?)\*\*", r"\1", s.lstrip("> ").lstrip("- ")))
        if s.startswith("# "):
            out.append(f"<h2>{text[2:]}</h2>")
        elif s.startswith("## "):
            out.append(f"<h3>{text[3:]}</h3>")
        else:
            out.append(f"<p>{text}</p>")
    return "\n".join(out)


def main() -> None:
    story_html = md_to_html(SRC.read_text(encoding="utf-8"))
    doc = pymupdf.open()
    rect = pymupdf.paper_rect("a4")
    where = rect + (50, 50, -50, -50)
    story = pymupdf.Story(html=story_html, user_css="body{font-family:sans-serif;font-size:11pt} p{margin:0 0 6pt 0}")
    writer = pymupdf.DocumentWriter(str(DST))
    more = 1
    while more:
        dev = writer.begin_page(rect)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()
    doc.close()
    print(f"written {DST}")


if __name__ == "__main__":
    main()
