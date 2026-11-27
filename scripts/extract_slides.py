"""Extract text from lecture PDFs into D:\\DH607_project\\Lecture_slides\\text\\ (one .txt per PDF)."""
from pathlib import Path
from pypdf import PdfReader

SRC = Path(r"D:\DH607_project\Lecture_slides")
OUT = SRC / "text"
OUT.mkdir(exist_ok=True)
for pdf in sorted(SRC.glob("*.pdf")):
    reader = PdfReader(pdf)
    parts = [f"\n=== page {i+1} ===\n{(p.extract_text() or '').strip()}" for i, p in enumerate(reader.pages)]
    txt = "".join(parts)
    (OUT / (pdf.stem + ".txt")).write_text(txt, encoding="utf-8")
    print(f"{pdf.name:40s} pages {len(reader.pages):3d}  chars {len(txt):7d}")
