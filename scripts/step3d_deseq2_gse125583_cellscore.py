"""Step 3d: GSE125583 PyDESeq2 with neuron + astrocyte marker scores as extra covariates (sensitivity run).
Same marker genes as GSE132903 step2c (AQP4 left out there because it is missing from that array -> also left out here
so both datasets use identical scores). Marker genes are removed from the tested genes.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from pydeseq2.dds import DeseqDataSet
from pydeseq2.default_inference import DefaultInference
from pydeseq2.ds import DeseqStats

D = Path(r"D:\DH607_project\data\GSE125583")
REF = Path(r"D:\DH607_project\data\reference")
RES = Path(r"D:\DH607_project\results\GSE125583")
INF = DefaultInference(n_cpus=4)

meta = pd.read_csv(D / "GSE125583_sample_metadata_tidy.csv", keep_default_na=False).set_index("gsm")
meta = meta[(meta["age"] != "NA") & meta["Sex"].isin(["F", "M"])].copy()
meta["age"] = meta["age"].astype(float)
counts = pd.read_csv(RES / "GSE125583_raw_counts_288.csv.gz", index_col=0)
counts.index = counts.index.astype(str)
counts = counts[meta.index]
gi = pd.read_csv(REF / "Homo_sapiens.gene_info.gz", sep="\t", dtype=str).set_index("GeneID")
gi["ensembl"] = gi["dbXrefs"].str.extract(r"Ensembl:(ENSG\d+)", expand=False)
sym = gi["Symbol"].reindex(counts.index)

neuron = ["SYT1", "STXBP1", "NEFM", "SNAP25"]
astro = ["GFAP", "CD44", "ALDH1L1", "SLC1A3"]
logcpm = np.log2(counts / counts.sum() * 1e6 + 1)
z = logcpm.sub(logcpm.mean(axis=1), axis=0).div(logcpm.std(axis=1), axis=0)
ids = {g: sym.index[sym == g][0] for g in neuron + astro}
meta["neuron_score"] = z.loc[[ids[g] for g in neuron]].mean()
meta["astro_score"] = z.loc[[ids[g] for g in astro]].mean()
for sc in ["neuron_score", "astro_score"]:
    a, c = meta.loc[meta.group == "AD", sc], meta.loc[meta.group == "Control", sc]
    print(f"{sc}: AD-control difference = {(a.mean()-c.mean())/np.sqrt((a.var()+c.var())/2):+.2f} SD")

c = counts.drop(index=list(ids.values()))
c = c[(c >= 10).sum(axis=1) >= meta["group"].value_counts().min()]
std = lambda x: (x - x.mean()) / x.std()
md = pd.DataFrame({"group": meta["group"].astype(str), "sex": meta["Sex"].astype(str), "age_s": std(meta["age"]),
                   "neuron_s": std(meta["neuron_score"]), "astro_s": std(meta["astro_score"])}, index=meta.index)
design = "~ age_s + sex + neuron_s + astro_s + group"
print(f"Genes tested: {len(c)} (marker genes removed) | design: {design}")
dds = DeseqDataSet(counts=c.T, metadata=md, design=design, refit_cooks=True, inference=INF, quiet=True)
dds.deseq2()
ds = DeseqStats(dds, contrast=["group", "AD", "Control"], inference=INF, quiet=True)
ds.summary()
r = ds.results_df.copy()
r.index.name = "entrez"
r.insert(0, "symbol", gi["Symbol"].reindex(r.index).values)
r.insert(1, "ensembl", gi["ensembl"].reindex(r.index).values)
r = r.sort_values("pvalue")
r.to_csv(RES / "GSE125583_DESeq2_AD_vs_Control_all288_cellscore_adjusted.csv")

o = pd.read_csv(RES / "GSE125583_DESeq2_AD_vs_Control_all288.csv", index_col=0)
o.index = o.index.astype(str)
o = o.drop(index=[i for i in ids.values() if i in o.index])
sh = o.index.intersection(r.index)
s0 = sh[o.loc[sh, "padj"] < 0.05]
sig = r["padj"] < 0.05
print(f"\nFDR<0.05: original {int((o.padj < 0.05).sum())} -> adjusted {int(sig.sum())} "
      f"(up {(sig & (r.log2FoldChange > 0)).sum()}, down {(sig & (r.log2FoldChange < 0)).sum()})")
print(f"FDR<0.05 & |log2FC|>0.5: original {int(((o.padj < 0.05) & (o.log2FoldChange.abs() > 0.5)).sum())} -> "
      f"adjusted {int((sig & (r.log2FoldChange.abs() > 0.5)).sum())}")
kept = (r.loc[s0, "padj"] < 0.05) & (np.sign(r.loc[s0, "log2FoldChange"]) == np.sign(o.loc[s0, "log2FoldChange"]))
print(f"Originally significant genes still FDR<0.05 same direction: {kept.sum()} of {len(s0)}")
print(f"log2FC correlation original vs adjusted: r = {np.corrcoef(o.loc[sh,'log2FoldChange'], r.loc[sh,'log2FoldChange'])[0,1]:.2f}")
print(f"Median |log2FC| of originally significant genes: {o.loc[s0,'log2FoldChange'].abs().median():.3f} -> "
      f"{r.loc[s0,'log2FoldChange'].abs().median():.3f}")
print("p-value histogram:", np.histogram(r["pvalue"].dropna(), bins=10, range=(0, 1))[0].tolist())
print("\nTop 12 after adjustment:\n", r[["symbol", "log2FoldChange", "pvalue", "padj"]].head(12)
      .to_string(float_format=lambda x: f"{x:.3g}"))
