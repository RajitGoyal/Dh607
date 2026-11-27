"""Step 1a: check what GSE125583 provides on GEO (files + sample labels).
Only small files are downloaded (file listing + series matrix, a few MB)."""
import gzip
import re
import sys
from pathlib import Path

import pandas as pd
import requests

ACC = "GSE125583"
BASE = f"https://ftp.ncbi.nlm.nih.gov/geo/series/GSE125nnn/{ACC}"
OUT = Path(r"D:\DH607_project\data\GSE125583")
OUT.mkdir(parents=True, exist_ok=True)


def list_dir(url):
    html = requests.get(url + "/", timeout=60).text
    rows = re.findall(r'<a href="([^"?/][^"]*)">[^<]*</a>\s+(\S+ \S+)\s+(\S+)', html)
    return rows


print("=== Supplementary files on GEO ===")
for name, date, size in list_dir(f"{BASE}/suppl"):
    print(f"  {name:60s} {size:>8s}  {date}")

print("\n=== Series matrix files ===")
for name, date, size in list_dir(f"{BASE}/matrix"):
    print(f"  {name:60s} {size:>8s}")

# Download the series matrix (sample metadata). Small.
mfile = OUT / f"{ACC}_series_matrix.txt.gz"
if not mfile.exists():
    r = requests.get(f"{BASE}/matrix/{ACC}_series_matrix.txt.gz", timeout=120)
    r.raise_for_status()
    mfile.write_bytes(r.content)
print(f"\nSeries matrix size: {mfile.stat().st_size/1e6:.2f} MB")

# Parse the !Sample_ lines into a table (one row per sample).
fields = {}
with gzip.open(mfile, "rt", encoding="utf-8", errors="replace") as f:
    for line in f:
        if line.startswith("!Series_"):
            key, _, val = line.rstrip("\n").partition("\t")
            if key in ("!Series_title", "!Series_overall_design", "!Series_summary"):
                print(f"\n{key}: {val.strip(chr(34))[:1500]}")
        if line.startswith("!Sample_"):
            parts = line.rstrip("\n").split("\t")
            key = parts[0]
            vals = [p.strip('"') for p in parts[1:]]
            # characteristics appear on several lines with the same key
            n = sum(1 for k in fields if k.startswith(key))
            fields[f"{key}_{n}" if n else key] = vals
        if line.startswith("!series_matrix_table_begin"):
            # count data rows in the expression table, if any
            nrows = sum(1 for l in f if not l.startswith("!series_matrix_table_end")) - 1
            print(f"\nRows in series-matrix expression table (excl. header): {nrows}")
            break

meta = pd.DataFrame(fields)
meta.to_csv(OUT / "GSE125583_sample_metadata_raw.csv", index=False)
print(f"\nNumber of samples: {len(meta)}")

print("\n=== Example values of each characteristics field ===")
char_cols = [c for c in meta.columns if "characteristics" in c]
for c in char_cols:
    print(f"  {c}: {meta[c].iloc[:3].tolist()}")
for c in ["!Sample_title", "!Sample_source_name_ch1", "!Sample_molecule_ch1",
          "!Sample_library_strategy", "!Sample_instrument_model", "!Sample_description"]:
    if c in meta:
        print(f"  {c}: {meta[c].iloc[:3].tolist()}")

# Turn "key: value" characteristics into proper columns
tidy = pd.DataFrame({"gsm": meta["!Sample_geo_accession"], "title": meta["!Sample_title"]})
for c in char_cols:
    kv = meta[c].str.split(":", n=1, expand=True)
    key = kv[0].str.strip().mode()[0]
    tidy[key] = kv[1].str.strip()
tidy.to_csv(OUT / "GSE125583_sample_metadata_tidy.csv", index=False)

print("\n=== Value counts for each characteristic ===")
for col in tidy.columns[2:]:
    vc = tidy[col].value_counts(dropna=False)
    if len(vc) <= 15:
        print(f"\n{col}:\n{vc.to_string()}")
    else:
        print(f"\n{col}: {len(vc)} distinct values; first few: {vc.index[:8].tolist()}")
