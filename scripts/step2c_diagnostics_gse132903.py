"""Step 2c: diagnostics on GSE132903.
(1) PCA: how strongly do PC1/PC2 track diagnosis, sex, age group?
(2) Neuron / astrocyte marker scores: how different are they between AD and control?
(3) limma again with the two scores as extra covariates.
Reuses the gene-level matrix logic of step2b (one probe per gene, highest mean).
"""
import gzip
import io
from pathlib import Path

import numpy as np
import pandas as pd
from inmoose.limma import eBayes, lmFit, topTable
from scipy import stats

D = Path(r"D:\DH607_project\data\GSE132903")
REF = Path(r"D:\DH607_project\data\reference")
RES = Path(r"D:\DH607_project\results\GSE132903")

# ---------- load metadata + gene-level matrix (same as step2b) ----------
rows = {}
with gzip.open(D / "GSE132903_series_matrix.txt.gz", "rt") as f:
    for line in f:
        if line.startswith("!Sample_geo_accession"):
            rows["gsm"] = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
        elif line.startswith("!Sample_characteristics_ch1"):
            vals = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            rows[vals[0].split(":", 1)[0].strip()] = [v.split(":", 1)[1].strip() for v in vals]
meta = pd.DataFrame(rows).set_index("gsm")
meta["AD"] = (meta["diagnosis"].str.upper() == "AD").astype(float)
meta["male"] = (meta["Sex"].str.lower() == "male").astype(float)
age_raw = meta["expired_age (years)"]
age_num = pd.to_numeric(age_raw, errors="coerce")
meta["age_group"] = np.select([age_raw.eq("90+") | (age_num >= 90), age_num >= 80], ["90+", "80-89"], "<80")

expr = pd.read_csv(D / "GSE132903_series_matrix.txt.gz", sep="\t", comment="!", index_col=0)[meta.index]
lines = (D / "GPL10558_table.txt").read_text(encoding="utf-8", errors="replace").splitlines()
s = next(i for i, l in enumerate(lines) if l.startswith("!platform_table_begin")) + 1
e = next(i for i, l in enumerate(lines) if l.startswith("!platform_table_end"))
gpl = pd.read_csv(io.StringIO("\n".join(lines[s:e])), sep="\t", dtype=str).set_index("ID")
gi = pd.read_csv(REF / "Homo_sapiens.gene_info.gz", sep="\t", dtype=str).set_index("GeneID")
ann = gpl.loc[expr.index, ["Entrez_Gene_ID"]].dropna()
ann = ann[ann["Entrez_Gene_ID"].isin(gi.index)].copy()
ann["mean_expr"] = expr.loc[ann.index].mean(axis=1)
best = ann.sort_values("mean_expr", ascending=False).groupby("Entrez_Gene_ID").head(1)
g = expr.loc[best.index]
g.index = gi.loc[best["Entrez_Gene_ID"], "Symbol"].values  # symbols (unique per Entrez)
print("Gene matrix:", g.shape)

# ---------- (1) PCA ----------
X = (g.T - g.T.mean()).values                  # samples x genes, centred, not scaled
U, S, Vt = np.linalg.svd(X, full_matrices=False)
pcs = pd.DataFrame(U[:, :5] * S[:5], index=g.columns, columns=[f"PC{i+1}" for i in range(5)])
var_exp = S**2 / (S**2).sum()


def r2(y, covs):
    """R^2 of a linear model y ~ covs (covs = DataFrame of numeric columns)."""
    Z = np.column_stack([np.ones(len(y))] + [covs[c].values for c in covs])
    b, *_ = np.linalg.lstsq(Z, y, rcond=None)
    return 1 - ((y - Z @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()


agecat = pd.get_dummies(meta["age_group"], drop_first=True).astype(float)
print("\n(1) PCA: share of each PC's variance explained by each variable (R^2)")
print(f"{'PC':4s} {'%var':>6s} {'diagnosis':>10s} {'sex':>6s} {'age grp':>8s}  p(diagnosis)")
for pc in ["PC1", "PC2", "PC3"]:
    y = pcs[pc].values
    p_dx = stats.ttest_ind(y[meta["AD"] == 1], y[meta["AD"] == 0]).pvalue
    print(f"{pc:4s} {100*var_exp[int(pc[2])-1]:6.1f} {r2(y, meta[['AD']]):10.2f} "
          f"{r2(y, meta[['male']]):6.2f} {r2(y, agecat):8.2f}  {p_dx:.1e}")

# ---------- (2) marker scores ----------
neuron = ["SYT1", "STXBP1", "NEFM", "SNAP25"]
astro_wanted = ["GFAP", "AQP4", "CD44", "ALDH1L1", "SLC1A3"]
astro = [x for x in astro_wanted if x in g.index]
print("Astrocyte markers missing from array:", sorted(set(astro_wanted) - set(astro)), "| used:", astro)
z = g.sub(g.mean(axis=1), axis=0).div(g.std(axis=1), axis=0)
meta["neuron_score"] = z.loc[neuron].mean()
meta["astro_score"] = z.loc[astro].mean()
print("\n(2) Marker scores (mean z-score of marker genes)")
for sc in ["neuron_score", "astro_score"]:
    a, c = meta.loc[meta.AD == 1, sc], meta.loc[meta.AD == 0, sc]
    d = (a.mean() - c.mean()) / np.sqrt((a.var() + c.var()) / 2)
    print(f"  {sc:13s} AD mean {a.mean():+.2f}, control mean {c.mean():+.2f}, "
          f"Cohen's d {d:+.2f}, t-test p {stats.ttest_ind(a, c).pvalue:.1e}, "
          f"R^2 with diagnosis {r2(meta[sc].values, meta[['AD']]):.2f}")
print(f"  correlation neuron vs astro score: r = {meta['neuron_score'].corr(meta['astro_score']):+.2f}")
for pc in ["PC1", "PC2"]:
    print(f"  {pc} correlation: neuron r = {pcs[pc].corr(meta['neuron_score']):+.2f}, "
          f"astro r = {pcs[pc].corr(meta['astro_score']):+.2f}; "
          f"R^2 of {pc} from both scores = {r2(pcs[pc].values, meta[['neuron_score', 'astro_score']]):.2f}")

# ---------- (3) limma with scores as covariates ----------
base = meta[["AD", "male"]].join(agecat)


def run(design_cols, label, genes):
    design = pd.concat([pd.Series(1.0, index=meta.index, name="Intercept"), design_cols], axis=1)
    fit = eBayes(lmFit(genes, design))
    tt = topTable(fit, coef=f"column{list(design.columns).index('AD')}", number=np.inf, sort_by="P")
    tt = pd.DataFrame(tt.to_numpy(), index=tt.index, columns=list(tt.columns)).astype(float)
    tt = tt.rename(columns={"log2FoldChange": "logFC", "adj_pvalue": "padj"})
    sig = tt["padj"] < 0.05
    print(f"  {label:38s} FDR<0.05: {sig.sum():6d} (up {(sig & (tt.logFC > 0)).sum()}, "
          f"down {(sig & (tt.logFC < 0)).sum()}); FDR<0.05 & |log2FC|>0.5: {(sig & (tt.logFC.abs() > 0.5)).sum()}")
    return tt


markers = set(neuron + astro)
gg = g.loc[~g.index.isin(markers)]  # drop the marker genes themselves (they'd be trivially explained)
print(f"\n(3) limma, {len(gg)} genes (marker genes removed so they don't explain themselves)")
t0 = run(base, "original: AD + sex + age", gg)
t1 = run(base.join(meta[["neuron_score", "astro_score"]]), "+ neuron score + astro score", gg)
both = t0.index.intersection(t1.index)
print(f"  correlation of AD log2FC before vs after adjustment: r = {np.corrcoef(t0.loc[both,'logFC'], t1.loc[both,'logFC'])[0,1]:.2f}")
s0 = t0.index[t0.padj < 0.05]
print(f"  median |log2FC| of originally-significant genes: before {t0.loc[s0,'logFC'].abs().median():.3f}, "
      f"after {t1.loc[s0,'logFC'].abs().median():.3f}")
kept = (t1.loc[s0, "padj"] < 0.05) & (np.sign(t1.loc[s0, "logFC"]) == np.sign(t0.loc[s0, "logFC"]))
print(f"  of the {len(s0)} originally significant genes, still FDR<0.05 same direction: {kept.sum()}")
print("\n  Top 12 genes after adjustment:\n",
      t1[["logFC", "pvalue", "padj"]].head(12).to_string(float_format=lambda x: f"{x:.3g}"))
t1.to_csv(RES / "GSE132903_limma_AD_vs_Control_cellscore_adjusted.csv")
pcs.join(meta[["AD", "male", "age_group", "neuron_score", "astro_score"]]).to_csv(RES / "GSE132903_PCA_scores.csv")
