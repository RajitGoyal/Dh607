"""Step 2a: download GSE132903 series matrix, GPL10558 probe annotation, NCBI human gene_info; check ID matching."""
import gzip
import io
from pathlib import Path

import pandas as pd
import requests

H = {"User-Agent": "Mozilla/5.0"}
D = Path(r"D:\DH607_project\data\GSE132903")
D.mkdir(parents=True, exist_ok=True)
REF = Path(r"D:\DH607_project\data\reference")
REF.mkdir(parents=True, exist_ok=True)

FILES = {
    D / "GSE132903_series_matrix.txt.gz":
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE132nnn/GSE132903/matrix/GSE132903_series_matrix.txt.gz",
    D / "GPL10558_table.txt":
        "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL10558&targ=self&form=text&view=data",
    REF / "Homo_sapiens.gene_info.gz":
        "https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz",
}
for dest, url in FILES.items():
    if not dest.exists():
        r = requests.get(url, headers=H, timeout=600)
        r.raise_for_status()
        dest.write_bytes(r.content)
    print(f"{dest.name:40s} {dest.stat().st_size/1e6:7.1f} MB")

# Expression matrix
expr = pd.read_csv(D / "GSE132903_series_matrix.txt.gz", sep="\t", comment="!", index_col=0)
print("\nExpression matrix:", expr.shape, "| first probe IDs:", expr.index[:3].tolist())

# GPL10558 platform table (text view: header lines start with '!' or '#', then a table)
lines = (D / "GPL10558_table.txt").read_text(encoding="utf-8", errors="replace").splitlines()
start = next(i for i, l in enumerate(lines) if l.startswith("!platform_table_begin")) + 1
end = next(i for i, l in enumerate(lines) if l.startswith("!platform_table_end"))
gpl = pd.read_csv(io.StringIO("\n".join(lines[start:end])), sep="\t", dtype=str)
print("GPL10558 table:", gpl.shape, "| columns:", gpl.columns.tolist())
print(gpl.head(3).to_string()[:1200])
print("\nExpression probes found in GPL 'ID' column:", expr.index.isin(gpl["ID"]).sum(), "of", len(expr))
