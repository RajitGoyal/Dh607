"""Step 3c: GSE125583 (bulk RNA-seq, fusiform gyrus). Build raw count matrix, PCA check, PyDESeq2.
Runs: (A) all 288 donors with age+sex; (B) only donors NEW to this series (not in GSE95587).
Design ~ age + sex + [batch proxy] + group. No true sequencing-batch label exists publicly (checked GEO, SRA, FASTQ headers).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pydeseq2.dds import DeseqDataSet
from pydeseq2.default_inference import DefaultInference
from pydeseq2.ds import DeseqStats
from scipy import stats

D = Path(r"D:\DH607_project\data\GSE125583")
REF = Path(r"D:\DH607_project\data\reference")
RES = Path(r"D:\DH607_project\results\GSE125583")
RES.mkdir(parents=True, exist_ok=True)
INF = DefaultInference(n_cpus=4)

# ---------------- 1. metadata ----------------
meta = pd.read_csv(D / "GSE125583_sample_metadata_tidy.csv", keep_default_na=False).set_index("gsm")
print("Non-numeric ages:", sorted(set(meta.loc[pd.to_numeric(meta["age"], errors="coerce").isna(), "age"])))
meta = meta[(meta["age"] != "NA") & (meta["Sex"].isin(["F", "M"]))].copy()
meta["age"] = meta["age"].astype(float)
meta["new_donor"] = meta["repeated_in_GSE95587"].astype(str).eq("False")
meta["in_GSE95587"] = np.where(meta["new_donor"], "no", "yes")
print("Donors used:", len(meta), "|", meta["group"].value_counts().to_dict(),
      "| new-to-series:", meta.groupby("group")["new_donor"].sum().to_dict())

# ---------------- 2. raw count matrix ----------------
cols = {}
for gsm, url in meta["suppl_file"].items():
    f = D / "raw" / url.rsplit("/", 1)[1]
    t = pd.read_csv(f, sep="\t", comment="#", index_col=0)
    cols[gsm] = t["count"]
counts = pd.DataFrame(cols)
assert counts.notna().all().all() and (counts % 1 == 0).all().all() and (counts >= 0).all().all()
counts = counts.astype(int)
counts.index = counts.index.astype(str)
print(f"Count matrix: {counts.shape[0]} genes x {counts.shape[1]} samples; all non-negative integers: yes")
lib = counts.sum()
print(f"Library size (reads counted): median {lib.median()/1e6:.1f} M, range {lib.min()/1e6:.1f}-{lib.max()/1e6:.1f} M")
meta["libsize_M"] = lib / 1e6
counts.to_csv(RES / "GSE125583_raw_counts_288.csv.gz")

gi = pd.read_csv(REF / "Homo_sapiens.gene_info.gz", sep="\t", dtype=str).set_index("GeneID")
gi["ensembl"] = gi["dbXrefs"].str.extract(r"Ensembl:(ENSG\d+)", expand=False)

# ---------------- 3. PCA check (log2 CPM of top 2000 most variable genes) ----------------
expressed = (counts >= 10).sum(axis=1) >= 70
logcpm = np.log2(counts[expressed] / lib * 1e6 + 1)
top = logcpm.loc[logcpm.var(axis=1).nlargest(2000).index]
X = (top.T - top.T.mean()).values
U, S, _ = np.linalg.svd(X, full_matrices=False)
pcs = pd.DataFrame(U[:, :5] * S[:5], index=top.columns, columns=[f"PC{i+1}" for i in range(5)])
ve = S**2 / (S**2).sum()


def r2(y, x):
    x = x.to_frame().astype(float) if pd.api.types.is_numeric_dtype(x) and x.dtype != bool \
        else pd.get_dummies(x.astype(str), drop_first=True).astype(float)
    Z = np.column_stack([np.ones(len(y)), x.values])
    b, *_ = np.linalg.lstsq(Z, y, rcond=None)
    return 1 - ((y - Z @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()


checks = {"diagnosis": meta["group"], "sex": meta["Sex"], "age": meta["age"], "braak": meta["braak.score"].astype(str),
          "in_GSE95587": meta["in_GSE95587"], "library size": meta["libsize_M"]}
print("\nPCA (log2 CPM, top 2000 variable genes): R^2 of each PC explained by each variable")
print(f"{'PC':4s} {'%var':>5s} " + " ".join(f"{k:>12s}" for k in checks))
for i, pc in enumerate(pcs.columns[:4]):
    print(f"{pc:4s} {100*ve[i]:5.1f} " + " ".join(f"{r2(pcs[pc].values, v.loc[pcs.index]):12.2f}" for v in checks.values()))
# Look for hidden discrete groups (a batch often shows up as a gap / two clusters on a PC)
for pc in ["PC1", "PC2"]:
    v = np.sort(pcs[pc].values)
    gaps = np.diff(v)
    print(f"{pc}: largest gap between neighbouring samples = {gaps.max()/v.std():.2f} SD "
          f"(a clean batch split usually gives a gap > ~1 SD)")
out_pc = pcs.join(meta[["group", "Sex", "age", "braak.score", "in_GSE95587", "libsize_M"]])
out_pc.to_csv(RES / "GSE125583_PCA.csv")


# ---------------- 4. DESeq2 ----------------
def run_deseq(m, label, extra_terms):
    c = counts[m.index]
    keep = (c >= 10).sum(axis=1) >= m["group"].value_counts().min()   # expressed in at least the smaller group size
    c = c[keep]
    md = pd.DataFrame({"group": m["group"].astype(str), "sex": m["Sex"].astype(str),
                       "age_s": (m["age"] - m["age"].mean()) / m["age"].std(),   # standardised age (helps fitting)
                       "in_GSE95587": m["in_GSE95587"].astype(str)}, index=m.index)
    design = "~ age_s + sex + " + "".join(t + " + " for t in extra_terms) + "group"
    print(f"\n[{label}] {len(m)} donors {m['group'].value_counts().to_dict()}, genes after filter: {keep.sum()}, design: {design}")
    dds = DeseqDataSet(counts=c.T, metadata=md, design=design, refit_cooks=True, inference=INF, quiet=True)
    dds.deseq2()
    ds = DeseqStats(dds, contrast=["group", "AD", "Control"], inference=INF, quiet=True)
    ds.summary()
    r = ds.results_df.copy()
    r.index.name = "entrez"
    r.insert(0, "symbol", gi["Symbol"].reindex(r.index).values)
    r.insert(1, "ensembl", gi["ensembl"].reindex(r.index).values)
    r = r.sort_values("pvalue")
    r.to_csv(RES / f"GSE125583_DESeq2_AD_vs_Control_{label}.csv")
    sig = r["padj"] < 0.05
    print(f"  tested {r['pvalue'].notna().sum()} | FDR<0.05: {sig.sum()} (up {(sig & (r.log2FoldChange > 0)).sum()}, "
          f"down {(sig & (r.log2FoldChange < 0)).sum()}) | FDR<0.05 & |log2FC|>0.5: {(sig & (r.log2FoldChange.abs() > 0.5)).sum()}"
          f" | raw p<0.05: {(r.pvalue < 0.05).sum()} (chance ~{0.05*r.pvalue.notna().sum():.0f})")
    print("  genes with no current Entrez->symbol: ", int(r["symbol"].isna().sum()),
          "| with Ensembl ID:", int(r["ensembl"].notna().sum()))
    print("  p-value histogram:", np.histogram(r["pvalue"].dropna(), bins=10, range=(0, 1))[0].tolist())
    return r


what = sys.argv[1:] or ["all", "all_batchproxy", "new"]
res = {}
if "all" in what:
    res["all"] = run_deseq(meta, "all288", [])
if "all_batchproxy" in what:
    res["all_bp"] = run_deseq(meta, "all288_batchproxy", ["in_GSE95587"])
if "new" in what:
    res["new"] = run_deseq(meta[meta["new_donor"]], "new_donors_only", [])

# ---------------- 5. compare runs + sanity genes ----------------
cols_show = ["symbol", "log2FoldChange", "pvalue", "padj"]
if "all" in res:
    a = res["all"]
    print("\nTop 15 (all 288):\n", a[cols_show].head(15).to_string(float_format=lambda x: f"{x:.3g}"))
    known = ["SST", "VGF", "NPTX2", "BDNF", "CRH", "GFAP", "CD44", "SERPINA3", "SYT1", "AQP4"]
    print("\nKnown AD-cortex genes:\n", a[a.symbol.isin(known)][cols_show].to_string(float_format=lambda x: f"{x:.3g}"))
    for k in ["all_bp", "new"]:
        if k in res:
            b = res[k]
            sh = a.index.intersection(b.index)
            sa = a.loc[sh]
            sig_a = sa.index[sa.padj < 0.05]
            same = (np.sign(b.loc[sig_a, "log2FoldChange"]) == np.sign(a.loc[sig_a, "log2FoldChange"]))
            print(f"\nall288 vs {k}: log2FC correlation r = {np.corrcoef(sa.log2FoldChange, b.loc[sh,'log2FoldChange'])[0,1]:.2f}; "
                  f"of {len(sig_a)} FDR<0.05 genes in all288: same direction {same.mean()*100:.1f}%, "
                  f"also p<0.05 & same direction in {k}: {(same & (b.loc[sig_a,'pvalue'] < 0.05)).sum()}, "
                  f"also FDR<0.05 in {k}: {(b.loc[sig_a,'padj'] < 0.05).sum()}")
