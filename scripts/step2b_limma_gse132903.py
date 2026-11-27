"""Step 2b: limma on GSE132903 (Illumina HT-12 v4 microarray, MTG). AD vs control, adjusted for sex + age group.

Values are already log2, VST + quantile normalised by the submitters -> NOT renormalised here.
"""
import gzip
import io
from pathlib import Path

import numpy as np
import pandas as pd
from inmoose.limma import eBayes, lmFit, topTable

D = Path(r"D:\DH607_project\data\GSE132903")
REF = Path(r"D:\DH607_project\data\reference")
RES = Path(r"D:\DH607_project\results\GSE132903")
RES.mkdir(parents=True, exist_ok=True)

# ---------------- 1. Sample metadata from the series matrix ----------------
rows = {}
with gzip.open(D / "GSE132903_series_matrix.txt.gz", "rt") as f:
    for line in f:
        if line.startswith("!Sample_geo_accession"):
            rows["gsm"] = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
        elif line.startswith("!Sample_characteristics_ch1"):
            vals = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            key = vals[0].split(":", 1)[0].strip()
            rows[key] = [v.split(":", 1)[1].strip() for v in vals]
meta = pd.DataFrame(rows).set_index("gsm")
print("Metadata fields:", meta.columns.tolist())
meta["group"] = meta["diagnosis"].str.upper().map({"AD": "AD", "ND": "Control"})
meta["sex"] = meta["Sex"].str.lower()
age_raw = meta["expired_age (years)"]
age_num = pd.to_numeric(age_raw, errors="coerce")
meta["age_group"] = np.select(
    [age_raw.eq("90+") | (age_num >= 90), age_num >= 80, age_num < 80],
    ["90+", "80-89", "<80"], default="MISSING")
assert meta["group"].notna().all() and (meta["age_group"] != "MISSING").all()
print("\nSamples per group:\n", meta["group"].value_counts().to_string())
print("\nAge group x diagnosis:\n", pd.crosstab(meta["age_group"], meta["group"]).to_string())
print("\nTop-coded '90+' entries:", int(age_raw.eq("90+").sum()))

# ---------------- 2. Expression + probe -> gene mapping ----------------
expr = pd.read_csv(D / "GSE132903_series_matrix.txt.gz", sep="\t", comment="!", index_col=0)
expr = expr.loc[:, meta.index]                       # align columns to metadata order
assert expr.notna().all().all()

lines = (D / "GPL10558_table.txt").read_text(encoding="utf-8", errors="replace").splitlines()
s = next(i for i, l in enumerate(lines) if l.startswith("!platform_table_begin")) + 1
e = next(i for i, l in enumerate(lines) if l.startswith("!platform_table_end"))
gpl = pd.read_csv(io.StringIO("\n".join(lines[s:e])), sep="\t", dtype=str).set_index("ID")

gi = pd.read_csv(REF / "Homo_sapiens.gene_info.gz", sep="\t", dtype=str)
gi["ensembl"] = gi["dbXrefs"].str.extract(r"Ensembl:(ENSG\d+)", expand=False)
gi = gi.set_index("GeneID")

ann = gpl.loc[expr.index, ["Entrez_Gene_ID", "Symbol"]].rename(columns={"Entrez_Gene_ID": "entrez"})
n_total = len(ann)
ann = ann[ann["entrez"].notna()]
print(f"\nProbes: {n_total}; with an Entrez gene ID: {len(ann)}")
ann["in_ncbi"] = ann["entrez"].isin(gi.index)
print(f"  ...whose Entrez ID is still current at NCBI: {ann['in_ncbi'].sum()}")
ann = ann[ann["in_ncbi"]].copy()
ann["symbol_current"] = gi.loc[ann["entrez"], "Symbol"].values
ann["ensembl"] = gi.loc[ann["entrez"], "ensembl"].values

# Pick ONE probe per gene: the one with the highest mean expression (diagnosis-blind choice)
ann["mean_expr"] = expr.loc[ann.index].mean(axis=1)
best = ann.sort_values("mean_expr", ascending=False).groupby("entrez").head(1)
print(f"Unique genes (one probe kept per gene): {len(best)}; with an Ensembl ID: {best['ensembl'].notna().sum()}")
gexpr = expr.loc[best.index]
gexpr.index = best["entrez"].values

# ---------------- 3. Design matrix and limma ----------------
design = pd.DataFrame({
    "Intercept": 1.0,
    "AD": (meta["group"] == "AD").astype(float),
    "male": (meta["sex"] == "male").astype(float),
    "age80_89": (meta["age_group"] == "80-89").astype(float),
    "age90plus": (meta["age_group"] == "90+").astype(float),
}, index=meta.index)
print("\nDesign matrix columns:", design.columns.tolist(), "| rank:", np.linalg.matrix_rank(design.values))

fit = eBayes(lmFit(gexpr, design))
# inmoose renames design columns to column0, column1, ... -> "AD" is the 2nd column
ad_col = f"column{list(design.columns).index('AD')}"
tt = topTable(fit, coef=ad_col, number=np.inf, sort_by="P")
print("\ntopTable columns:", tt.columns.tolist())
tt = pd.DataFrame(tt.to_numpy(), index=tt.index, columns=list(tt.columns)).astype(float)
tt = tt.rename(columns={"log2FoldChange": "logFC", "stat": "t", "adj_pvalue": "padj"})

# Sanity check: limma's log fold changes must equal ordinary least-squares coefficients
beta, *_ = np.linalg.lstsq(design.values, gexpr.T.values, rcond=None)
ols = pd.Series(beta[1], index=gexpr.index)
print("Max |limma logFC - OLS coefficient|:", float(np.abs(tt["logFC"] - ols.loc[tt.index]).max()))

# ---------------- 4. Assemble and save ----------------
out = tt.copy()
out.index.name = "entrez"
b = best.set_index("entrez")
out.insert(0, "symbol", b.loc[out.index, "symbol_current"].values)
out.insert(1, "ensembl", b.loc[out.index, "ensembl"].values)
probe_of = pd.Series(best.index, index=best["entrez"].values)
out.insert(2, "probe", probe_of.loc[out.index].values)
out.to_csv(RES / "GSE132903_limma_AD_vs_Control.csv")

# ---------------- 5. Summary ----------------
sig = out[out["padj"] < 0.05]
print(f"\nGenes tested: {len(out)}")
print(f"FDR < 0.05: {len(sig)}  (higher in AD: {(sig['logFC'] > 0).sum()}, lower in AD: {(sig['logFC'] < 0).sum()})")
for thr in [0.01, 0.001]:
    print(f"FDR < {thr}: {(out['padj'] < thr).sum()}")
print(f"FDR < 0.05 and |log2FC| > 0.5 (>1.41-fold): {((out['padj'] < 0.05) & (out['logFC'].abs() > 0.5)).sum()}")
print(f"Raw p < 0.05: {(out['pvalue'] < 0.05).sum()} (expected by chance alone: ~{0.05*len(out):.0f})")
print("\np-value histogram (10 bins of width 0.1):", np.histogram(out["pvalue"], bins=10, range=(0, 1))[0].tolist())
print(f"\nlog2FC range among FDR<0.05 genes: {sig['logFC'].min():.2f} to {sig['logFC'].max():.2f}")
cols = ["symbol", "logFC", "AveExpr", "pvalue", "padj"]
print("\nTop 15 by p-value:\n", out[cols].head(15).to_string(float_format=lambda x: f"{x:.3g}"))
print("\nLargest decreases (FDR<0.05):\n", sig.nsmallest(8, "logFC")[cols].to_string(float_format=lambda x: f"{x:.3g}"))
print("\nLargest increases (FDR<0.05):\n", sig.nlargest(8, "logFC")[cols].to_string(float_format=lambda x: f"{x:.3g}"))
known = ["SST", "VGF", "NPTX2", "BDNF", "CRH", "GFAP", "CD44", "SERPINA3", "C4B", "AQP4"]
print("\nWell-known AD-cortex genes (sanity check):\n",
      out[out["symbol"].isin(known)][cols].to_string(float_format=lambda x: f"{x:.3g}"))
