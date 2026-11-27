"""Step 4d: SEA-AD MTG per-cell-type pseudobulk: PCA check, then PyDESeq2.
AD = ADNC High; Control = ADNC Not AD + Low; Intermediate excluded.
Drop donor x cell-type pseudobulk samples with < 50 nuclei.
Design ~ age + sex + multiome_frac (batch: share of the donor's nuclei from 10x Multiome libraries) + group.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pydeseq2.dds import DeseqDataSet
from pydeseq2.default_inference import DefaultInference
from pydeseq2.ds import DeseqStats

PB = Path(r"D:\DH607_project\results\SEA-AD\pseudobulk")
RES = Path(r"D:\DH607_project\results\SEA-AD")
INF = DefaultInference(n_cpus=4)
TYPES = ["Excitatory", "Inhibitory", "Astrocyte", "Microglia", "Oligodendrocyte", "OPC"]
MIN_NUCLEI = 50

dm = pd.read_csv(PB / "donor_meta.csv", index_col=0)
adnc = dm["Overall AD neuropathological Change"]
dm["group"] = adnc.map({"High": "AD", "Not AD": "Control", "Low": "Control"})
print("ADNC counts:", adnc.value_counts().to_dict(), "| groups:", dm["group"].value_counts().to_dict(),
      "| excluded (Intermediate):", int(dm["group"].isna().sum()))
dm = dm[dm["group"].notna()].copy()
dm["age"] = dm["Age at Death"].astype(float)
genes = pd.read_csv(PB / "genes.csv")
assert genes["ensembl"].is_unique
sym = genes.set_index("ensembl")["symbol"]


def r2(y, x):
    x = x.to_frame().astype(float) if pd.api.types.is_numeric_dtype(x) and x.dtype != bool \
        else pd.get_dummies(x.astype(str), drop_first=True).astype(float)
    Z = np.column_stack([np.ones(len(y)), x.values])
    b, *_ = np.linalg.lstsq(Z, y, rcond=None)
    return 1 - ((y - Z @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()


std = lambda x: (x - x.mean()) / x.std()
known = ["GFAP", "CD44", "SERPINA3", "VGF", "SST", "BDNF", "NPTX2", "SYT1", "APOE", "CLU", "C3", "TREM2", "SPP1", "EGR1", "FOSB"]
summary = []
for ct in (sys.argv[1:] or TYPES):
    counts = pd.read_csv(PB / f"{ct}_counts.csv.gz", index_col=0)
    info = pd.read_csv(PB / f"{ct}_info.csv", index_col=0)
    donors = [d for d in dm.index if d in counts.index]
    low = [d for d in donors if info.loc[d, "n_nuclei"] < MIN_NUCLEI]
    donors = [d for d in donors if d not in low]
    m = dm.loc[donors].join(info)
    c = counts.loc[donors]
    nmin = m["group"].value_counts().min()
    c = c.loc[:, (c >= 10).sum() >= nmin]
    print(f"\n===== {ct}: {len(donors)} donors {m['group'].value_counts().to_dict()} "
          f"(dropped <{MIN_NUCLEI} nuclei: {len(low)}), genes after filter {c.shape[1]}, "
          f"nuclei/donor median {m['n_nuclei'].median():.0f}, Multiome share: mean {m['multiome_frac'].mean():.2f}, "
          f"donors with any Multiome {int((m['multiome_frac'] > 0).sum())}")

    # ---- PCA check (log2 CPM, top 2000 variable genes) ----
    lib = c.sum(axis=1)
    logcpm = np.log2(c.div(lib, axis=0) * 1e6 + 1)
    top = logcpm[logcpm.var().nlargest(2000).index]
    X = (top - top.mean()).values
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    ve = S**2 / (S**2).sum()
    chk = {"diagnosis": m["group"], "sex": m["Sex"], "age": m["age"], "multiome": m["multiome_frac"],
           "log nuclei": np.log10(m["n_nuclei"]), "PMI": m["PMI"].astype(float).fillna(m["PMI"].astype(float).median()),
           "RIN": m["RIN"].astype(float).fillna(m["RIN"].astype(float).median())}
    print(f"  PCA R^2   {'%var':>5s} " + " ".join(f"{k:>10s}" for k in chk))
    for i in range(3):
        y = U[:, i] * S[i]
        print(f"  PC{i+1}      {100*ve[i]:5.1f} " + " ".join(f"{r2(y, v):10.2f}" for v in chk.values()))
    pd.DataFrame(U[:, :5] * S[:5], index=c.index, columns=[f"PC{i+1}" for i in range(5)]).join(
        m[["group", "Sex", "age", "multiome_frac", "n_nuclei"]]).to_csv(RES / f"SEAAD_{ct}_PCA.csv")

    # ---- DESeq2 ----
    md = pd.DataFrame({"group": m["group"], "sex": m["Sex"].astype(str), "age_s": std(m["age"]),
                       "multiome_s": std(m["multiome_frac"])}, index=m.index)
    terms = ["age_s", "sex"] + (["multiome_s"] if m["multiome_frac"].std() > 0 else [])
    design = "~ " + " + ".join(terms) + " + group"
    dds = DeseqDataSet(counts=c, metadata=md, design=design, refit_cooks=True, inference=INF, quiet=True)
    dds.deseq2()
    ds = DeseqStats(dds, contrast=["group", "AD", "Control"], inference=INF, quiet=True)
    ds.summary()
    r = ds.results_df.copy()
    r.index.name = "ensembl"
    r.insert(0, "symbol", sym.reindex(r.index).values)
    r = r.sort_values("pvalue")
    r.to_csv(RES / f"SEAAD_{ct}_DESeq2_AD_vs_Control.csv")
    sig = r["padj"] < 0.05
    n_t = int(r["pvalue"].notna().sum())
    print(f"  design: {design}")
    print(f"  tested {n_t} | FDR<0.05: {sig.sum()} (up {(sig & (r.log2FoldChange > 0)).sum()}, down "
          f"{(sig & (r.log2FoldChange < 0)).sum()}) | raw p<0.05: {(r.pvalue < 0.05).sum()} (chance ~{0.05*n_t:.0f})")
    print("  p-value histogram:", np.histogram(r["pvalue"].dropna(), bins=10, range=(0, 1))[0].tolist())
    print("  top 8:", ", ".join(f"{s}({l:+.2f})" for s, l in r[["symbol", "log2FoldChange"]].head(8).values))
    kk = r[r["symbol"].isin(known) & (r["pvalue"] < 0.05)]
    print("  known genes with p<0.05:", ", ".join(f"{s}({l:+.2f}, FDR {q:.2g})"
                                              for s, l, q in kk[["symbol", "log2FoldChange", "padj"]].values) or "none")
    summary.append({"cell type": ct, "donors": len(donors), "AD": int((m.group == "AD").sum()),
                    "Control": int((m.group == "Control").sum()), "genes tested": n_t, "FDR<0.05": int(sig.sum()),
                    "up": int((sig & (r.log2FoldChange > 0)).sum()), "down": int((sig & (r.log2FoldChange < 0)).sum()),
                    "raw p<0.05": int((r.pvalue < 0.05).sum())})
s = pd.DataFrame(summary)
print("\n", s.to_string(index=False))
s.to_csv(RES / "SEAAD_DESeq2_summary.csv", index=False)
