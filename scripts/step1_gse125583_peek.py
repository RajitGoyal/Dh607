"""Step 1c: peek at ONE per-sample file of GSE125583 (a few hundred KB) and the GEO page."""
import re
from pathlib import Path

import pandas as pd
import requests

H = {"User-Agent": "Mozilla/5.0"}
OUT = Path(r"D:\DH607_project\data\GSE125583\peek")
OUT.mkdir(parents=True, exist_ok=True)

# Full data-processing text
r = requests.get("https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM3577568&targ=self&form=text&view=full",
                 headers=H, timeout=60).text
for line in r.splitlines():
    if "data_processing" in line:
        print(line, "\n")

f = OUT / "GSM3577568_sample1.tsv.gz"
if not f.exists():
    url = "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM3577nnn/GSM3577568/suppl/GSM3577568_sample1.tsv.gz"
    f.write_bytes(requests.get(url, headers=H, timeout=120).content)
print(f"Downloaded {f.name}: {f.stat().st_size/1e3:.0f} KB")

df = pd.read_csv(f, sep="\t")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.head(8).to_string())
for c in df.columns:
    if pd.api.types.is_numeric_dtype(df[c]):
        s = df[c].dropna()
        print(f"  {c}: all integers? {bool((s == s.round()).all())}, min {s.min()}, max {s.max()}, sum {s.sum():.0f}")

# Look for an NCBI-generated counts link on the series web page
page = requests.get("https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE125583", headers=H, timeout=60).text
print("\nGEO page length:", len(page))
links = sorted(set(re.findall(r'href="([^"]*(?:rnaseq_counts|download)[^"]*)"', page)))
print("Download links on page:", links[:20])
