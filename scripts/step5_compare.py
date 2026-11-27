"""Step 5: cross-technology comparison.
Inputs (read only): limma GSE132903 (+ cell-mix adjusted), DESeq2 GSE125583 all288 (+ cell-mix adjusted), SEA-AD per cell type.
Gene matching: Ensembl ID. Removed before comparing: MT- and MTRNR2L genes (all datasets), genes without Ensembl ID,
Ensembl IDs that occur more than once within a dataset (ambiguous). Original FDR values are kept (slightly conservative).

Tier 1 MAIN       : FDR<0.05 in microarray AND bulk AND (excitatory OR inhibitory neurons), same direction in all.
Tier 1 SUPPORTING : FDR<0.05 in microarray AND bulk, same direction, AND p<0.05 same direction in exc OR inh neurons.
Tier 2            : Tier-1 genes that ALSO have FDR<0.05, same direction, in BOTH cell-mix-adjusted bulk runs.
Tier 3            : log2FC correlation (Spearman, Pearson) across all shared genes, every pair of datasets;
                    plus direction agreement among genes FDR<0.05 in both datasets of a pair.
Glial cell types are evaluated separately with the same two rules (neurons replaced by that glial type).
Outputs: results\\Step5\\*.csv
"""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

R = Path(r"D:\DH607_project\results")
OUT = R / "Step5"
OUT.mkdir(exist_ok=True)
MT_RE = r"^(MT-|MTRNR2L)"

SRC = {
    "Microarray": (R / "GSE132903" / "GSE132903_limma_AD_vs_Control.csv", "logFC"),
    "Microarray_adj": (R / "GSE132903" / "GSE132903_limma_AD_vs_Control_cellscore_adjusted.csv", "logFC"),
    "Bulk": (R / "GSE125583" / "GSE125583_DESeq2_AD_vs_Control_all288.csv", "log2FoldChange"),
    "Bulk_adj": (R / "GSE125583" / "GSE125583_DESeq2_AD_vs_Control_all288_cellscore_adjusted.csv", "log2FoldChange"),
}
CT = ["Excitatory", "Inhibitory", "Astrocyte", "Microglia", "Oligodendrocyte", "OPC"]
for ct in CT:
    SRC[ct] = (R / "SEA-AD" / f"SEAAD_{ct}_DESeq2_AD_vs_Control.csv", "log2FoldChange")

lim = pd.read_csv(SRC["Microarray"][0])
sym2ens = lim.dropna(subset=["ensembl"]).set_index("symbol")["ensembl"]

tabs, log = {}, []
for name, (path, lfc) in SRC.items():
    d = pd.read_csv(path)
    if name == "Microarray_adj":                      # index column = gene symbol; add Ensembl from main limma table
        d = d.rename(columns={d.columns[0]: "symbol"})
        d["ensembl"] = d["symbol"].map(sym2ens)
    n0 = len(d)
    mt = d["symbol"].astype(str).str.match(MT_RE)
    d = d[~mt]
    noens = d["ensembl"].isna()
    d = d[~noens]
    dup = d["ensembl"].duplicated(keep=False)
    d = d[~dup]
    d = d[d["pvalue"].notna()]
    log.append({"dataset": name, "rows in result file": n0, "MT-/MTRNR2L removed": int(mt.sum()),
                "no Ensembl ID": int(noens.sum()), "ambiguous (duplicated Ensembl) rows": int(dup.sum()),
                "genes used (tested, unique Ensembl)": len(d)})
    tabs[name] = d.set_index("ensembl")[["symbol", lfc, "pvalue", "padj"]].rename(columns={lfc: "lfc"})
pd.DataFrame(log).to_csv(OUT / "step5_gene_matching.csv", index=False)

# ---------------- merged table ----------------
allg = sorted(set().union(*[t.index for t in tabs.values()]))
M = pd.DataFrame(index=pd.Index(allg, name="ensembl"))
M["symbol"] = None
for name, t in tabs.items():
    M["symbol"] = M["symbol"].fillna(t["symbol"].reindex(M.index))
    for c in ["lfc", "pvalue", "padj"]:
        M[f"{name}_{c}"] = t[c].reindex(M.index)
M.to_csv(OUT / "step5_merged.csv")

# ---------------- QC flags: where is each gene mainly expressed? (pooled CPM per SEA-AD cell type) ----------------
PB = R / "SEA-AD" / "pseudobulk"
cpm = {}
for ct in CT:
    c = pd.read_csv(PB / f"{ct}_counts.csv.gz", index_col=0)
    tot = c.sum(axis=0)
    cpm[ct] = tot / tot.sum() * 1e6
cpm = pd.DataFrame(cpm).reindex(M.index)
cpm.to_csv(OUT / "step5_celltype_cpm.csv")
neuron_max = cpm[["Excitatory", "Inhibitory"]].max(axis=1)
other_max = cpm[["Astrocyte", "Microglia", "Oligodendrocyte", "OPC"]].max(axis=1)
M["main_cell_type"] = cpm.fillna(-1).idxmax(axis=1).where(cpm.notna().any(axis=1), "not in SEA-AD")
# flag: gene is >=10x more abundant in some glial type than in either neuron type -> a neuron 'change' may be stray RNA
M["ambient_flag"] = (other_max >= 10 * neuron_max) & other_max.notna()
gi = pd.read_csv(Path(r"D:\DH607_project\data\reference\Homo_sapiens.gene_info.gz"), sep="\t", dtype=str,
                 usecols=["chromosome", "dbXrefs"])
gi["ensembl"] = gi["dbXrefs"].str.extract(r"Ensembl:(ENSG\d+)", expand=False)
chrom = gi.dropna(subset=["ensembl"]).drop_duplicates("ensembl").set_index("ensembl")["chromosome"]
M["chrY"] = chrom.reindex(M.index).fillna("").str.contains("Y")

sgn = lambda s: np.sign(M[f"{s}_lfc"])
fdr = lambda s: M[f"{s}_padj"] < 0.05
pv = lambda s: M[f"{s}_pvalue"] < 0.05

base_fdr = fdr("Microarray") & fdr("Bulk") & (sgn("Microarray") == sgn("Bulk"))
direction = np.where(sgn("Bulk") > 0, "higher in AD", "lower in AD")


def third(cts, strict):
    """Per gene: which of the cell types pass (FDR<0.05 if strict else p<0.05) with the same sign as bulk."""
    ok = {ct: (fdr(ct) if strict else pv(ct)) & (sgn(ct) == sgn("Bulk")) for ct in cts}
    lab = pd.Series("", index=M.index)
    for ct in cts:
        lab = lab.where(~ok[ct], lab.where(lab == "", lab + " + ") + ct)
    return lab


neur = ["Excitatory", "Inhibitory"]


def build(rule, cts):
    lab = third(cts, strict=(rule == "main"))
    keep = base_fdr & (lab != "")
    t = pd.DataFrame({"symbol": M["symbol"], "direction": direction, "SEA-AD cell type(s) passing": lab}).loc[keep]
    for s in ["Microarray", "Bulk"] + cts:
        t[f"{s} log2FC"] = M.loc[keep, f"{s}_lfc"]
        t[f"{s} FDR"] = M.loc[keep, f"{s}_padj"]
    t2 = (fdr("Microarray_adj") & (sgn("Microarray_adj") == sgn("Bulk")) &
          fdr("Bulk_adj") & (sgn("Bulk_adj") == sgn("Bulk")))
    t["Microarray_adj FDR"] = M.loc[keep, "Microarray_adj_padj"]
    t["Bulk_adj FDR"] = M.loc[keep, "Bulk_adj_padj"]
    t["Tier 2 (survives cell-mix adjustment in both bulk datasets)"] = t2.loc[keep]
    t["in both adjusted runs"] = M.loc[keep, ["Microarray_adj_padj", "Bulk_adj_padj"]].notna().all(axis=1)
    t["mainly expressed in (SEA-AD)"] = M.loc[keep, "main_cell_type"]
    t["possible stray RNA (>=10x higher in a glial type)"] = M.loc[keep, "ambient_flag"] if cts == neur else False
    t["Y chromosome"] = M.loc[keep, "chrY"]
    # order: Tier 2 first, then by the weaker (larger) of the two bulk p-values
    t["_rank"] = M.loc[keep, ["Microarray_pvalue", "Bulk_pvalue"]].max(axis=1)
    return t.sort_values(["Tier 2 (survives cell-mix adjustment in both bulk datasets)", "_rank"],
                         ascending=[False, True]).drop(columns="_rank")


summary = []
for rule in ["main", "supporting"]:
    t = build(rule, neur)
    t.to_csv(OUT / f"step5_tier1_{rule}_neurons.csv")
    summary.append({"set": f"Tier 1 {rule} (neurons)", "genes": len(t),
                    "higher in AD": int((t.direction == "higher in AD").sum()),
                    "lower in AD": int((t.direction == "lower in AD").sum()),
                    "Excitatory only": int((t["SEA-AD cell type(s) passing"] == "Excitatory").sum()),
                    "Inhibitory only": int((t["SEA-AD cell type(s) passing"] == "Inhibitory").sum()),
                    "both neuron types": int((t["SEA-AD cell type(s) passing"] == "Excitatory + Inhibitory").sum()),
                    "Tier 2": int(t["Tier 2 (survives cell-mix adjustment in both bulk datasets)"].sum()),
                    "flag: possible stray RNA": int(t["possible stray RNA (>=10x higher in a glial type)"].sum()),
                    "flag: Y chromosome": int(t["Y chromosome"].sum())})
glial = []
for ct in ["Astrocyte", "Microglia", "Oligodendrocyte", "OPC"]:
    for rule in ["main", "supporting"]:
        t = build(rule, [ct])
        t.to_csv(OUT / f"step5_glial_{ct}_{rule}.csv")
        glial.append({"cell type": ct, "rule": rule, "genes": len(t),
                      "higher in AD": int((t.direction == "higher in AD").sum()),
                      "lower in AD": int((t.direction == "lower in AD").sum()),
                      "Tier 2": int(t["Tier 2 (survives cell-mix adjustment in both bulk datasets)"].sum())})
pd.DataFrame(summary).to_csv(OUT / "step5_tier_summary.csv", index=False)
pd.DataFrame(glial).to_csv(OUT / "step5_glial_summary.csv", index=False)
funnel = pd.DataFrame([
    {"step": "FDR<0.05 in microarray", "genes": int(fdr("Microarray").sum())},
    {"step": "+ FDR<0.05 in bulk RNA-seq, same direction", "genes": int(base_fdr.sum())},
    {"step": "+ p<0.05 same direction in SEA-AD neurons (Tier 1 supporting)", "genes": summary[1]["genes"]},
    {"step": "+ FDR<0.05 same direction in SEA-AD neurons (Tier 1 main)", "genes": summary[0]["genes"]},
    {"step": "+ survives cell-mix adjustment in both bulk datasets (Tier 2, main)", "genes": summary[0]["Tier 2"]},
])
funnel.to_csv(OUT / "step5_funnel.csv", index=False)

# ---------------- Tier 3: correlations + direction agreement ----------------
DS = ["Microarray", "Bulk"] + CT
cor, agree = [], []
for a, b in combinations(DS, 2):
    sh = M[[f"{a}_lfc", f"{b}_lfc"]].dropna()
    rs = stats.spearmanr(sh.iloc[:, 0], sh.iloc[:, 1])
    rp = stats.pearsonr(sh.iloc[:, 0], sh.iloc[:, 1])
    cor.append({"A": a, "B": b, "shared genes": len(sh), "Spearman r": rs.statistic, "Spearman p": rs.pvalue,
                "Pearson r": rp.statistic})
    both = fdr(a) & fdr(b)
    same = (sgn(a) == sgn(b)) & both
    agree.append({"A": a, "B": b, "genes FDR<0.05 in both": int(both.sum()), "same direction": int(same.sum()),
                  "% same direction": 100 * same.sum() / both.sum() if both.sum() else np.nan})
pd.DataFrame(cor).to_csv(OUT / "step5_correlations.csv", index=False)
pd.DataFrame(agree).to_csv(OUT / "step5_direction_agreement.csv", index=False)

# ---------------- power: counts per cell type ----------------
PB = R / "SEA-AD" / "pseudobulk"
dm = pd.read_csv(PB / "donor_meta.csv", index_col=0)
grp = dm["Overall AD neuropathological Change"].map({"High": "AD", "Not AD": "Control", "Low": "Control"})
pw = []
for ct in CT:
    info = pd.read_csv(PB / f"{ct}_info.csv", index_col=0)
    donors = [d for d in grp.dropna().index if d in info.index and info.loc[d, "n_nuclei"] >= 50]
    umi = pd.read_csv(PB / f"{ct}_counts.csv.gz", index_col=0).loc[donors].sum(axis=1)
    pw.append({"cell type": ct, "donors used": len(donors), "median nuclei per donor": float(info.loc[donors, "n_nuclei"].median()),
               "median UMIs per donor (millions)": float(umi.median() / 1e6),
               "genes tested (after removing MT genes)": int(tabs[ct].shape[0]),
               "FDR<0.05 (MT genes removed)": int((tabs[ct]["padj"] < 0.05).sum())})
pd.DataFrame(pw).to_csv(OUT / "step5_power.csv", index=False)

print(pd.DataFrame(log).to_string(index=False))
print("\n", funnel.to_string(index=False))
print("\n", pd.DataFrame(summary).to_string(index=False))
print("\n", pd.DataFrame(glial).to_string(index=False))
print("\n", pd.DataFrame(pw).round(2).to_string(index=False))
c = pd.DataFrame(cor)
print("\nKey correlations:\n", c[c.A.isin(["Microarray", "Bulk"])].round(3).to_string(index=False))
print("\n", pd.DataFrame(agree).query("A in ['Microarray','Bulk']").round(1).to_string(index=False))
for rule in ["main", "supporting"]:
    t = pd.read_csv(OUT / f"step5_tier1_{rule}_neurons.csv", index_col=0)
    print(f"\nTier 1 {rule}, first 20:\n", t[["symbol", "direction", "SEA-AD cell type(s) passing",
                                             "Tier 2 (survives cell-mix adjustment in both bulk datasets)"]].head(20).to_string())
