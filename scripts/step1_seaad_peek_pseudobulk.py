"""Step 1i: inspect the structure of ONE small SEA-AD pre-made pseudobulk file (38 MB)."""
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import requests

BUCKET = "https://sea-ad-single-cell-profiling.s3.us-west-2.amazonaws.com"
KEY = "Multiregion_2026/pseudobulk_objects/SEAAD_Endothelial_HIP_MEC_LEC_ITG_MTG_FI_STG_DFC_AnG_V1C_RNAseq_final-nuclei_pseudobulked.2026-06-22.h5ad"
OUT = Path(r"D:\DH607_project\data\SEA-AD\peek")
OUT.mkdir(parents=True, exist_ok=True)
f = OUT / KEY.split("/")[-1]
if not f.exists():
    with requests.get(f"{BUCKET}/{KEY}", stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(f, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
print(f"File: {f.name} ({f.stat().st_size/1e6:.0f} MB)")

a = ad.read_h5ad(f)
print("\n", a)
print("\nobs columns:", a.obs.columns.tolist())
print("\nFirst rows of obs:\n", a.obs.head(3).T.to_string()[:3000])
print("\nvar columns:", a.var.columns.tolist())
print(a.var.head(3).to_string())


def describe(name, m):
    v = m[:50].toarray() if hasattr(m, "toarray") else np.asarray(m[:50])
    print(f"  {name}: dtype {m.dtype}, all integers? {bool(np.all(v == np.round(v)))}, "
          f"min {v.min():.3g}, max {v.max():.3g}, row sums (first 3) {v.sum(1)[:3]}")


print("\nMatrices:")
describe("X", a.X)
for k in a.layers:
    describe(f"layers['{k}']", a.layers[k])

# What does one row represent? Look for region / donor columns
for col in a.obs.columns:
    if a.obs[col].nunique() < 40:
        print(f"\n{col}: {a.obs[col].value_counts().to_dict()}")
for c in ["Donor ID", "donor_id"]:
    if c in a.obs:
        print(f"\nUnique donors: {a.obs[c].nunique()}; rows: {a.n_obs}")
