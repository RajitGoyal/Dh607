"""Step 4b: inspect SEA-AD pseudobulk obs columns (MTG rows) to find batch-like variables and nuclei counts."""
from pathlib import Path

import anndata as ad
import pandas as pd

P = Path(r"D:\DH607_project\data\SEA-AD\pseudobulk")
f = next(P.glob("SEAAD_Astrocyte_*.h5ad"))
a = ad.read_h5ad(f, backed="r")
obs = a.obs[a.obs["Brain Region"] == "MTG"]
print(f.name, "| MTG rows:", len(obs), "| donors:", obs["Donor ID"].nunique())
pd.set_option("display.width", 200)
for col in obs.columns:
    s = obs[col]
    nun = s.nunique()
    within = obs.groupby("Donor ID", observed=True)[col].nunique().max()
    ex = list(s.astype(str).value_counts().index[:5])
    print(f"{col[:45]:45s} unique={nun:4d} max-per-donor={within:3d}  e.g. {ex}")
print("\nNumber of nuclei per row:\n", obs["Number of nuclei"].describe().to_string())
im = ad.read_h5ad(next(P.glob("SEAAD_Immune_*.h5ad")), backed="r").obs
print("\nImmune supertypes (MTG):\n", im.loc[im["Brain Region"] == "MTG", "Supertype"].value_counts().to_string())
