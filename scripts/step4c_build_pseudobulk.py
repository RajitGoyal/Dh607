"""Step 4c: build SEA-AD MTG pseudobulk = raw UMI counts summed per donor x major cell type.
Input: pre-made SEA-AD pseudobulk files (rows = region x supertype x library). Keep MTG rows only.
Microglia = Immune file restricted to Micro-PVM supertypes (drops lymphocytes, monocytes).
Also records per donor x type: number of nuclei and the fraction of nuclei from 10x Multiome libraries (batch term).
"""
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

P = Path(r"D:\DH607_project\data\SEA-AD\pseudobulk")
OUT = Path(r"D:\DH607_project\results\SEA-AD\pseudobulk")
OUT.mkdir(parents=True, exist_ok=True)
TAIL = "_HIP_MEC_LEC_ITG_MTG_FI_STG_DFC_AnG_V1C_RNAseq_final-nuclei_pseudobulked.2026-06-22.h5ad"
SUBCLASSES = {
    "Excitatory": ["L23-IT", "L4-IT", "L5-IT", "L5-ET", "L56-NP", "L6-CT", "L6-IT", "L6-IT-Car3", "L6b"],
    "Inhibitory": ["Chandelier", "Lamp5", "Lamp5-Lhx6", "Pax6", "Pvalb", "Sncg", "Sst", "Sst-Chodl", "Vip"],
    "Astrocyte": ["Astrocyte"], "Microglia": ["Immune"], "Oligodendrocyte": ["Oligodendrocyte"], "OPC": ["OPC"],
}
DONOR_COLS = ["Sex", "Age at Death", "Overall AD neuropathological Change", "Braak", "APOE Genotype", "PMI", "RIN"]

genes, donor_meta = None, []
for major, subs in SUBCLASSES.items():
    mats, nuc, multi = [], [], []
    for sub in subs:
        a = ad.read_h5ad(P / f"SEAAD_{sub}{TAIL}", backed="r")
        keep = (a.obs["Brain Region"] == "MTG").to_numpy().copy()
        if major == "Microglia":
            keep &= a.obs["Supertype"].astype(str).str.startswith("Micro-PVM").values
        idx = np.where(keep)[0]
        obs = a.obs.iloc[idx]
        X = a.X[idx, :] if not isinstance(a.X, (sp.spmatrix,)) else a.X[idx]
        X = sp.csr_matrix(X) if not sp.issparse(X) else X.tocsr()
        assert np.allclose(X.data, np.round(X.data)), f"non-integer counts in {sub}"
        g = pd.DataFrame({"symbol": a.var_names.astype(str), "ensembl": a.var["gene_ids"].astype(str).values})
        if genes is None:
            genes = g
        assert genes.equals(g), f"gene order differs in {sub}"
        donors = obs["Donor ID"].astype(str).values
        ud = np.unique(donors)
        M = sp.csr_matrix((np.ones(len(donors)), (pd.Index(ud).get_indexer(donors), np.arange(len(donors)))),
                          shape=(len(ud), len(donors)))
        mats.append(pd.DataFrame.sparse.from_spmatrix(M @ X, index=ud).sparse.to_dense())
        n = obs["Number of nuclei"].astype(float).values
        nuc.append(pd.Series(n, index=donors).groupby(level=0).sum())
        multi.append(pd.Series(n * (obs["method"].astype(str) == "10xMulti").values, index=donors).groupby(level=0).sum())
        donor_meta.append(obs[["Donor ID"] + DONOR_COLS].astype(str).drop_duplicates())
        print(f"  {major:15s} {sub:12s} MTG rows {len(idx):5d}, donors {len(ud)}, nuclei {int(n.sum())}", flush=True)
        a.file.close()
    counts = pd.concat(mats).groupby(level=0).sum().round().astype(np.int64)
    counts.columns = genes["ensembl"].values
    n_tot = pd.concat(nuc).groupby(level=0).sum()
    m_frac = pd.concat(multi).groupby(level=0).sum() / n_tot
    info = pd.DataFrame({"n_nuclei": n_tot, "multiome_frac": m_frac}).loc[counts.index]
    counts.to_csv(OUT / f"{major}_counts.csv.gz")
    info.to_csv(OUT / f"{major}_info.csv")
    print(f"[{major}] donors {len(counts)}, genes {counts.shape[1]}, nuclei per donor median {n_tot.median():.0f} "
          f"(min {n_tot.min():.0f}), total UMIs {counts.values.sum()/1e6:.0f} M", flush=True)

genes.to_csv(OUT / "genes.csv", index=False)
dm = pd.concat(donor_meta).drop_duplicates().set_index("Donor ID")
assert dm.index.is_unique
dm.to_csv(OUT / "donor_meta.csv")
print("Donor metadata:", dm.shape)
