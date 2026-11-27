"""Step 3a: download GSE125583_RAW.tar (per-sample count files) + SRA run info (for a batch proxy)."""
import io
import tarfile
from pathlib import Path

import pandas as pd
import requests

D = Path(r"D:\DH607_project\data\GSE125583")
RAW = D / "raw"            # its own directory for extracted untrusted files
RAW.mkdir(parents=True, exist_ok=True)
H = {"User-Agent": "python-requests"}

tar_path = D / "GSE125583_RAW.tar"
if not tar_path.exists():
    url = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE125nnn/GSE125583/suppl/GSE125583_RAW.tar"
    with requests.get(url, headers=H, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(tar_path, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
print(f"tar: {tar_path.stat().st_size/1e6:.1f} MB")
with tarfile.open(tar_path) as t:
    members = [m for m in t.getmembers() if m.isfile() and m.name.endswith(".tsv.gz") and "/" not in m.name]
    t.extractall(RAW, members=members, filter="data")
print("extracted files:", len(list(RAW.glob("*.tsv.gz"))))

# SRA run info (RunInfo CSV) via E-utilities
eu = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
r = requests.get(f"{eu}/esearch.fcgi", params={"db": "sra", "term": "SRP181886[Accession] OR PRJNA516886[BioProject]", "retmax": 1000,
                                                "usehistory": "y", "retmode": "json"}, headers=H, timeout=120)
js = r.json()["esearchresult"]
print("SRA records found:", js["count"])
r = requests.get(f"{eu}/efetch.fcgi", params={"db": "sra", "query_key": js["querykey"], "WebEnv": js["webenv"],
                                               "rettype": "runinfo", "retmode": "text"}, headers=H, timeout=300)
ri = pd.read_csv(io.StringIO(r.text))
ri = ri[ri["Run"].astype(str).str.startswith("SRR")]
ri.to_csv(D / "GSE125583_SRA_runinfo.csv", index=False)
print("runinfo rows:", len(ri), "| columns:", ri.columns.tolist())
for c in ["LibraryLayout", "avgLength", "Platform", "Model", "LoadDate", "ReleaseDate"]:
    if c in ri:
        print(f"\n{c}:\n", ri[c].astype(str).str[:7 if 'Date' in c else 50].value_counts().head(12).to_string())
