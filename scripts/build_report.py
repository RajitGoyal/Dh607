"""Build D:\\DH607_project\\results\\PROJECT_REPORT.html from the saved result/data files.

Rules: every number is computed here from saved files (nothing typed by hand); figures are embedded (base64 PNG)
and also saved to results\\figures\\. This script only READS existing result files; it writes only the report and
the figure PNGs. Re-run after every analysis step:  venv\\Scripts\\python.exe scripts\\build_report.py
"""
import base64
import datetime as dt
import gzip
import html
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(r"D:\DH607_project")
DATA, RES = ROOT / "data", ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)
OUT = RES / "PROJECT_REPORT.html"

# ---------------- colours (validated reference palette) ----------------
BLUE, ORANGE, RED, GRAY, INK, INK2 = "#2a78d6", "#eb6834", "#e34948", "#c3c2bc", "#0b0b0b", "#52514e"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
GROUP_COL = {"Control": BLUE, "AD": ORANGE}
plt.rcParams.update({"font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13, "axes.edgecolor": "#8a8984",
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.8,
                     "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 110})
KNOWN = ["SST", "VGF", "NPTX2", "BDNF", "CRH", "GFAP", "CD44", "SERPINA3", "C4B", "AQP4"]
NEURON = ["SYT1", "STXBP1", "NEFM", "SNAP25"]


def rel(p):
    return str(Path(p).relative_to(ROOT))


def n(x):
    """Format an integer with thousands separators."""
    return f"{int(x):,}"


def col_letter(df_cols_with_index, name):
    i = list(df_cols_with_index).index(name)
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def csv_header(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as f:
        return f.readline().rstrip("\n").split(",")


# ---------------- HTML building helpers ----------------
parts, toc, figs_made = [], [], []


def h2(title, anchor):
    toc.append((title, anchor))
    parts.append(f'<h2 id="{anchor}">{html.escape(title)}</h2>')


def h3(title):
    parts.append(f"<h3>{html.escape(title)}</h3>")


def p(text):
    parts.append(f"<p>{text}</p>")


def ul(items):
    parts.append("<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>")


def table(df, meaning, sources, index=False):
    parts.append('<div class="tbl">' + df.to_html(index=index, escape=True, border=0, na_rep="—") + "</div>")
    parts.append(f'<p class="means"><b>What this means:</b> {meaning}</p>')
    parts.append(f'<p class="src">Source: {", ".join(html.escape(rel(s)) for s in sources)}</p>')


def figure(fig, name, caption, sources):
    fig.savefig(FIG / f"{name}.png", dpi=130, bbox_inches="tight", facecolor="white")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode()
    figs_made.append(name)
    parts.append(f'<figure><img alt="{html.escape(name)}" src="data:image/png;base64,{b64}">'
                 f'<figcaption><b>What this shows and how to read it:</b> {caption}</figcaption></figure>')
    parts.append(f'<p class="src">Source: {", ".join(html.escape(rel(s)) for s in sources)} '
                 f'&nbsp;|&nbsp; PNG: {html.escape(rel(FIG / (name + ".png")))}</p>')


def r2(y, x):
    x = x.to_frame().astype(float) if pd.api.types.is_numeric_dtype(x) and x.dtype != bool \
        else pd.get_dummies(x.astype(str), drop_first=True).astype(float)
    Z = np.column_stack([np.ones(len(y)), x.values])
    b, *_ = np.linalg.lstsq(Z, np.asarray(y, float), rcond=None)
    y = np.asarray(y, float)
    return 1 - ((y - Z @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def pca(mat):
    """mat = samples x features. Returns PC scores (first 5) and fraction of variance per PC."""
    X = mat - mat.mean(axis=0)
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    return U[:, :5] * S[:5], S**2 / (S**2).sum()


def sig_counts(df, lfc, p="pvalue", q="padj"):
    t = df[p].notna().sum()
    s = df[q] < 0.05
    return {"genes tested": t, "FDR < 0.05": s.sum(), "  of which higher in AD": (s & (df[lfc] > 0)).sum(),
            "  of which lower in AD": (s & (df[lfc] < 0)).sum(), "FDR < 0.01": (df[q] < 0.01).sum(),
            "FDR < 0.001": (df[q] < 0.001).sum(), "FDR < 0.05 and |log2FC| > 0.5": (s & (df[lfc].abs() > 0.5)).sum(),
            "raw p < 0.05": (df[p] < 0.05).sum(), "raw p < 0.05 expected by chance alone": round(0.05 * t)}


def volcano(ax, df, lfc, title, short=False):
    d = df.dropna(subset=["pvalue"])
    y = -np.log10(d["pvalue"].clip(lower=1e-300))
    s = d["padj"] < 0.05
    up, dn = s & (d[lfc] > 0), s & (d[lfc] < 0)
    ax.scatter(d.loc[~s, lfc], y[~s], s=6, c=GRAY, lw=0, label=f"not significant ({n((~s).sum())})", rasterized=True)
    ax.scatter(d.loc[dn, lfc], y[dn], s=6, c=BLUE, lw=0, label=f"lower in AD, FDR<0.05 ({n(dn.sum())})", rasterized=True)
    ax.scatter(d.loc[up, lfc], y[up], s=6, c=RED, lw=0, label=f"higher in AD, FDR<0.05 ({n(up.sum())})", rasterized=True)
    # label the 4 largest decreases and 4 largest increases among significant genes (spread out, less overlap)
    lab = pd.concat([d[s].nsmallest(4, lfc), d[s].nlargest(4, lfc)])
    for j, (_, r) in enumerate(lab.iterrows()):
        ax.annotate(str(r["symbol"]), (r[lfc], -np.log10(max(r["pvalue"], 1e-300))), fontsize=10, color=INK,
                    xytext=(-8 if r[lfc] < 0 else 8, 6 + 6 * (j % 2)), textcoords="offset points",
                    ha="right" if r[lfc] < 0 else "left", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.axvline(0, color="#8a8984", lw=0.8)
    ax.set_xlabel("log2FC  (← lower in AD | higher in AD →)" if short else "log2 fold change (AD vs control)   ← lower in AD | higher in AD →")
    ax.set_ylabel("−log10(p-value)   (higher = stronger evidence)")
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=10.5, markerscale=2.5, ncol=1)


def phist(ax, pv, title):
    pv = pv.dropna()
    ax.hist(pv, bins=20, range=(0, 1), color=BLUE, edgecolor="white", linewidth=2)
    ax.axhline(len(pv) / 20, color=INK, ls="--", lw=1.5, label="height expected if NO gene were changed")
    ax.set_xlabel("p-value")
    ax.set_ylabel("number of genes")
    ax.set_title(title)
    ax.legend(fontsize=10)


def describe_known(df, lfc):
    d = df.dropna(subset=["symbol"]).drop_duplicates("symbol").set_index("symbol").reindex(KNOWN)
    dn = [g for g in KNOWN if d.loc[g, "padj"] < 0.05 and d.loc[g, lfc] < 0]
    up = [g for g in KNOWN if d.loc[g, "padj"] < 0.05 and d.loc[g, lfc] > 0]
    ns = [g for g in KNOWN if pd.notna(d.loc[g, "padj"]) and d.loc[g, "padj"] >= 0.05]
    na = [g for g in KNOWN if pd.isna(d.loc[g, "padj"])]
    out = f"Lower in AD (FDR&lt;0.05): {', '.join(dn) or 'none'}. Higher in AD: {', '.join(up) or 'none'}. Not significant: {', '.join(ns) or 'none'}."
    return out + (f" Not measured / not tested: {', '.join(na)}." if na else "")


def describe_top(df, lfc, k=15):
    t = df.head(k)
    ieg = [g for g in t["symbol"].dropna() if str(g).startswith(("EGR", "FOS", "ARC", "NR4A", "JUN"))]
    s = f"Lower in AD: {int((t[lfc] < 0).sum())} of {k}; higher in AD: {int((t[lfc] > 0).sum())} of {k}."
    if ieg:
        s += (f" Activity (‘immediate early’) genes in the list: {', '.join(ieg)}; they respond to neuron activity "
              "and also to conditions around death.")
    return s


def fmt_res(df, cols, rename):
    out = df[cols].rename(columns=rename).copy()
    for c in out.columns:
        if c in ("p-value", "FDR"):
            out[c] = out[c].map(lambda v: "—" if pd.isna(v) else f"{v:.2e}")
        elif pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda v: "—" if pd.isna(v) else f"{v:+.2f}" if "log2" in c else f"{v:.2f}")
    return out


# =====================================================================================
# Load everything
# =====================================================================================
# ---- GSE132903 ----
SM1 = DATA / "GSE132903" / "GSE132903_series_matrix.txt.gz"
rows = {}
with gzip.open(SM1, "rt") as f:
    for line in f:
        if line.startswith("!Sample_geo_accession"):
            rows["gsm"] = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
        elif line.startswith("!Sample_characteristics_ch1"):
            vals = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            rows[vals[0].split(":", 1)[0].strip()] = [v.split(":", 1)[1].strip() for v in vals]
m1 = pd.DataFrame(rows).set_index("gsm")
m1["group"] = m1["diagnosis"].str.upper().map({"AD": "AD", "ND": "Control"})
age_raw = m1["expired_age (years)"]
age_num = pd.to_numeric(age_raw, errors="coerce")
m1["age group"] = np.select([age_raw.eq("90+") | (age_num >= 90), age_num >= 80], ["90+", "80-89"], "<80")
n_topcoded = int(age_raw.eq("90+").sum())

L1 = RES / "GSE132903" / "GSE132903_limma_AD_vs_Control.csv"
lim = pd.read_csv(L1)
A1 = RES / "GSE132903" / "GSE132903_limma_AD_vs_Control_cellscore_adjusted.csv"
adj = pd.read_csv(A1, index_col=0)
P1 = RES / "GSE132903" / "GSE132903_PCA_scores.csv"
pc1_saved = pd.read_csv(P1, index_col=0)

expr = pd.read_csv(SM1, sep="\t", comment="!", index_col=0)[m1.index]
n_probes = len(expr)
g1 = expr.loc[lim["probe"]]
sc1, ve1 = pca(g1.T.values)
pc1 = pd.DataFrame(sc1[:, :2], index=g1.columns, columns=["PC1", "PC2"])
pc1_match = [abs(np.corrcoef(pc1[c], pc1_saved.loc[pc1.index, c])[0, 1]) for c in ["PC1", "PC2"]]

GPL = DATA / "GSE132903" / "GPL10558_table.txt"
GI = DATA / "reference" / "Homo_sapiens.gene_info.gz"
lines = GPL.read_text(encoding="utf-8", errors="replace").splitlines()
s_ = next(i for i, l in enumerate(lines) if l.startswith("!platform_table_begin")) + 1
e_ = next(i for i, l in enumerate(lines) if l.startswith("!platform_table_end"))
gpl = pd.read_csv(io.StringIO("\n".join(lines[s_:e_])), sep="\t", dtype=str, usecols=["ID", "Entrez_Gene_ID", "Symbol"]).set_index("ID")
gi = pd.read_csv(GI, sep="\t", dtype=str, usecols=["GeneID", "Symbol", "dbXrefs"]).set_index("GeneID")
ann = gpl.reindex(expr.index)
n_probe_entrez = int(ann["Entrez_Gene_ID"].notna().sum())
n_probe_current = int(ann["Entrez_Gene_ID"].isin(gi.index).sum())
aqp4_in_gpl = int((gpl["Symbol"] == "AQP4").sum())
aqp4_in_matrix = int((ann["Symbol"] == "AQP4").sum())

# ---- GSE125583 ----
MT = DATA / "GSE125583" / "GSE125583_sample_metadata_tidy.csv"
m2all = pd.read_csv(MT, keep_default_na=False).set_index("gsm")
missing = m2all[(m2all["age"] == "NA") | ~m2all["Sex"].isin(["F", "M"])]
m2 = m2all.drop(index=missing.index).copy()
m2["age"] = m2["age"].astype(float)
m2["new"] = m2["repeated_in_GSE95587"].astype(str).eq("False")
missing_new = bool(missing["repeated_in_GSE95587"].astype(str).eq("False").all())
C2 = RES / "GSE125583" / "GSE125583_raw_counts_288.csv.gz"
cnt = pd.read_csv(C2, index_col=0)
cnt.index = cnt.index.astype(str)
lib = cnt.sum()
is_int = bool((cnt.values >= 0).all() and np.array_equal(cnt.values, np.round(cnt.values)))
P2 = RES / "GSE125583" / "GSE125583_PCA.csv"
pc2_saved = pd.read_csv(P2, index_col=0)
expressed = (cnt >= 10).sum(axis=1) >= m2["group"].value_counts().min()
logcpm = np.log2(cnt / lib * 1e6 + 1)
top = logcpm[expressed].loc[logcpm[expressed].var(axis=1).nlargest(2000).index]
sc2, ve2 = pca(top.T.values)
pc2 = pd.DataFrame(sc2[:, :2], index=top.columns, columns=["PC1", "PC2"])
pc2_match = [abs(np.corrcoef(pc2[c], pc2_saved.loc[pc2.index, c])[0, 1]) for c in ["PC1", "PC2"]]
sym2 = gi["Symbol"].reindex(cnt.index)
z2 = logcpm.sub(logcpm.mean(axis=1), axis=0).div(logcpm.std(axis=1), axis=0)
ns2 = z2.loc[[sym2.index[sym2 == g][0] for g in NEURON]].mean()
z1 = g1.sub(g1.mean(axis=1), axis=0).div(g1.std(axis=1), axis=0)
z1.index = lim["symbol"].values
ns1 = z1.loc[NEURON].mean()

R2 = {"all": RES / "GSE125583" / "GSE125583_DESeq2_AD_vs_Control_all288.csv",
      "bp": RES / "GSE125583" / "GSE125583_DESeq2_AD_vs_Control_all288_batchproxy.csv",
      "new": RES / "GSE125583" / "GSE125583_DESeq2_AD_vs_Control_new_donors_only.csv"}
LAB2 = {"all": "All 288 donors", "bp": "All 288 + batch proxy", "new": "199 new donors only"}
d2 = {k: pd.read_csv(v, dtype={"entrez": str}).set_index("entrez") for k, v in R2.items()}

# ---- SEA-AD ----
SX = DATA / "SEA-AD" / "seaad_donor_metadata_with_group.csv"
sx = pd.read_csv(SX)
adnc_col = "Overall AD neuropathological Change"
PBD = DATA / "SEA-AD" / "pseudobulk"
LOG = DATA / "SEA-AD" / "pseudobulk_download.log"
SUP = DATA / "SEA-AD" / "Supplementary Table 1.xlsx"
MAJOR = {**{s: "Excitatory neurons" for s in ["L23-IT", "L4-IT", "L5-IT", "L5-ET", "L56-NP", "L6-CT", "L6-IT", "L6-IT-Car3", "L6b"]},
         **{s: "Inhibitory neurons" for s in ["Chandelier", "Lamp5", "Lamp5-Lhx6", "Pax6", "Pvalb", "Sncg", "Sst", "Sst-Chodl", "Vip"]},
         "Astrocyte": "Astrocytes", "Immune": "Microglia (filter Micro-PVM later)", "Oligodendrocyte": "Oligodendrocytes", "OPC": "OPCs"}
files = sorted(PBD.glob("SEAAD_*.h5ad"))
log_text = LOG.read_text(encoding="utf-8", errors="replace")

# =====================================================================================
# Report sections
# =====================================================================================
n_ad1, n_ct1 = (m1["group"] == "AD").sum(), (m1["group"] == "Control").sum()
n_ad2, n_ct2 = (m2["group"] == "AD").sum(), (m2["group"] == "Control").sum()
adnc = sx[adnc_col].value_counts()
n_high = int(adnc.get("High", 0)); n_low = int(adnc.get("Low", 0)); n_notad = int(adnc.get("Not AD", 0))
n_int = int(adnc.get("Intermediate", 0))

h2("1. Overview", "overview")
p("Alzheimer's disease (AD) changes which genes are switched on in the brain, but different studies measure this "
  "with different technologies. This project asks: <b>which AD gene changes show up again and again, whatever "
  "technology measured them?</b> We analyse three public datasets (microarray, bulk RNA-sequencing and single-nucleus "
  "RNA-sequencing), each with a statistical method suited to it, and later compare them.")
p(f"<i>This report covers Steps 1–5 (data checks, microarray, bulk RNA-seq, SEA-AD single-nucleus analysis, the cross-technology comparison with a chance baseline) and an exploratory machine-learning check. "
  f"Built {dt.datetime.now():%Y-%m-%d %H:%M} by scripts\\build_report.py; every number is computed from the saved files.</i>")

h2("2. Datasets", "datasets")
dsets = pd.DataFrame([
    ["GSE132903", "Microarray (Illumina HT-12 v4)", "Middle temporal gyrus", n(n_ad1), n(n_ct1), n(len(m1)),
     "log2 expression values, already normalised by the authors (one value per probe)"],
    ["GSE125583", "Bulk RNA-seq (Illumina HiSeq 2500)", "Fusiform gyrus", n(n_ad2), n(n_ct2),
     f"{n(len(m2))} used (of {n(len(m2all))})", "raw integer read counts per gene (Entrez IDs), one file per sample"],
    ["SEA-AD MTG", "Single-nucleus RNA-seq (10x)", "Middle temporal gyrus", f"{n_high} (ADNC High)",
     f"{n_notad + n_low} (Not AD + Low)", f"{n(len(sx))} ({n_int} Intermediate excluded)",
     "pre-made pseudobulk files: raw UMI counts summed per region × cell subtype × library"],
], columns=["Dataset", "Technology", "Brain region", "AD", "Control", "Donors", "Data format"])
table(dsets, "We have three independent groups of donors, measured with three technologies. GSE125583 has many "
      "more AD donors than controls; the other two are roughly balanced or 2:1.", [SM1, MT, SX])

# ---------------- Microarray ----------------
h2("3. Microarray: GSE132903", "microarray")
h3("3.1 Samples")
t = pd.crosstab(m1["age group"], m1["group"]).reindex(["<80", "80-89", "90+"])
t.loc["Female"] = pd.crosstab(m1["Sex"].str.lower(), m1["group"]).loc["female"]
t.loc["Male"] = pd.crosstab(m1["Sex"].str.lower(), m1["group"]).loc["male"]
t.loc["Total"] = m1["group"].value_counts()
t = t[["AD", "Control"]]
t.index.name = "Samples by"
fem = m1["Sex"].str.lower().eq("female").groupby(m1["group"]).mean() * 100
o90 = m1["age group"].eq("90+").groupby(m1["group"]).mean() * 100
table(t, f"Females: {fem['AD']:.0f}% of AD vs {fem['Control']:.0f}% of controls; aged 90+: {o90['AD']:.0f}% vs "
      f"{o90['Control']:.0f}%. Age is recorded as exactly “90+” for {n_topcoded} donors (the "
      "real age is hidden for privacy), so we used three age groups instead of a number.", [SM1], index=True)

h3("3.2 PCA check")
fig, ax = plt.subplots(1, 2, figsize=(15, 6.2))
for g_, c_ in GROUP_COL.items():
    ii = m1["group"] == g_
    ax[0].scatter(pc1.loc[ii, "PC1"], pc1.loc[ii, "PC2"], s=40, c=c_, edgecolor="white", lw=0.8, label=f"{g_} ({ii.sum()})")
ax[0].legend(title="Diagnosis")
sc = ax[1].scatter(pc1["PC1"], pc1["PC2"], s=40, c=ns1.loc[pc1.index], cmap=SEQ, edgecolor="white", lw=0.8)
fig.colorbar(sc, ax=ax[1], label="neuron marker score (SD units)")
for a, tt in zip(ax, ["Coloured by diagnosis", "Coloured by neuron marker score"]):
    a.set_xlabel(f"PC1 ({100*ve1[0]:.1f}% of variation)"); a.set_ylabel(f"PC2 ({100*ve1[1]:.1f}% of variation)"); a.set_title(tt)
r_pc1_dx, r_pc1_ns = r2(pc1["PC1"].values, m1["group"]), np.corrcoef(pc1["PC1"], ns1.loc[pc1.index])[0, 1]
figure(fig, "gse132903_pca", f"Each dot is one sample. PCA squeezes all {n(len(g1))} genes into two summary axes; "
       f"samples close together have similar overall expression. Diagnosis explains {100*r_pc1_dx:.0f}% of PC1, and PC1 "
       f"follows the neuron marker score almost perfectly (correlation r = {r_pc1_ns:+.2f}): darker dots (more neuron "
       "signal) sit on one side. So the biggest difference between samples is <b>how much neuronal tissue</b> each "
       "contains, and AD samples tend to have less.", [SM1, L1])

h3("3.3 limma results (AD vs control, adjusted for sex and age group)")
c1 = sig_counts(lim, "logFC")
t = pd.DataFrame({"Number of genes": [n(v) for v in c1.values()]}, index=list(c1.keys()))
t.index.name = "Threshold"
table(t, "A very large number of genes differ significantly, but most changes are small (see the volcano plot). "
      f"With {n(len(m1))} samples, even tiny differences become statistically clear.", [L1], index=True)
fig, ax = plt.subplots(figsize=(11, 7))
volcano(ax, lim, "logFC", "GSE132903 microarray: AD vs control")
figure(fig, "gse132903_volcano", "Each dot is one gene. Left/right = lower/higher in AD (log2 fold change: 1 = "
       "double, −1 = half). Up = stronger statistical evidence. Coloured dots pass FDR < 0.05. The cloud is wide at the "
       "top but narrow left-to-right: changes are very consistent but mostly smaller than 1.4-fold (|log2FC| 0.5).", [L1])
fig, ax = plt.subplots(figsize=(10, 5.5))
phist(ax, lim["pvalue"], "GSE132903: distribution of p-values")
figure(fig, "gse132903_phist", "If AD changed nothing, the bars would be flat at the dashed line. The tall bar at "
       "the left means many genes have real AD differences; the flat right side means the test behaves well.", [L1])
cols = ["symbol", "logFC", "AveExpr", "pvalue", "padj"]
rn = {"symbol": "Gene", "logFC": "log2FC", "AveExpr": "Avg expression (log2)", "pvalue": "p-value", "padj": "FDR"}
table(fmt_res(lim.head(15), cols, rn), "The 15 genes with the strongest evidence (smallest p-value). log2FC below 0 = "
      "lower in AD. " + describe_top(lim, "logFC") + " Note that the strongest evidence is not the same as the biggest change.", [L1])
kn = lim[lim["symbol"].isin(KNOWN)]
kn_t = fmt_res(kn, cols, rn)
miss = [g for g in KNOWN if g not in set(kn["symbol"])]
if miss:
    kn_t = pd.concat([kn_t, pd.DataFrame({"Gene": miss, "log2FC": "not measured", "Avg expression (log2)": "—",
                                          "p-value": "—", "FDR": "—"})])
table(kn_t, "Genes reported in earlier AD studies (neuron genes are expected lower, glial/inflammation genes higher). "
      + describe_known(lim, "logFC")
      + (f" {', '.join(miss)} is not in the authors' uploaded data (its probes were filtered out before upload)." if miss else ""),
      [L1])

h3("3.4 Cell-mix check: limma again with neuron + astrocyte scores as covariates")
orig = lim.set_index("symbol").loc[adj.index]
b_sig, a_sig = (orig["padj"] < 0.05), (adj["padj"] < 0.05)
kept = (b_sig & a_sig & (np.sign(orig["logFC"]) == np.sign(adj["logFC"]))).sum()
r_ba = np.corrcoef(orig["logFC"], adj["logFC"])[0, 1]
t = pd.DataFrame({"Before (AD + sex + age)": [n(len(orig)), n(b_sig.sum()), n((b_sig & (orig.logFC.abs() > 0.5)).sum()),
                                               f"{orig.loc[b_sig, 'logFC'].abs().median():.3f}"],
                  "After (+ neuron & astrocyte scores)": [n(len(adj)), n(a_sig.sum()), n((a_sig & (adj.logFC.abs() > 0.5)).sum()),
                                                          f"{adj.loc[b_sig, 'logFC'].abs().median():.3f}"]},
                 index=["genes tested (marker genes removed)", "FDR < 0.05", "FDR < 0.05 and |log2FC| > 0.5",
                        "median |log2FC| of the genes significant BEFORE"])
table(t, f"Adjusting for how much neuron and astrocyte signal each sample has cuts the significant genes from "
      f"{n(b_sig.sum())} to {n(a_sig.sum())}; {n(kept)} genes stay significant in the same direction. So a large part "
      "of the AD signal reflects the <b>cell mix</b> (fewer neurons, more astrocyte activity). The adjusted result "
      "over-corrects somewhat, because neuron loss is itself part of AD. <i>Note: the ‘before’ count here comes from the "
      "saved main result (fitted on all genes), restricted to the same genes as the adjusted run. The Step 2c printout "
      "re-fitted the ‘before’ model without the 8 marker genes and gave a count one or two genes different; that re-fit "
      "was not saved, so this report uses the saved file.</i>", [L1, A1], index=True)
fig, ax = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1, 1.4]})
vals = [b_sig.sum(), a_sig.sum()]
ax[0].bar(["Before", "After"], vals, color=[GRAY, BLUE], width=0.55)
for i, v in enumerate(vals):
    ax[0].text(i, v, n(v), ha="center", va="bottom", fontsize=13, color=INK)
ax[0].set_ylabel("genes with FDR < 0.05"); ax[0].set_title("Significant genes before vs after")
ax[1].scatter(orig["logFC"], adj["logFC"], s=5, c=BLUE, alpha=0.4, lw=0, rasterized=True)
lim_ = max(orig["logFC"].abs().max(), adj["logFC"].abs().max())
ax[1].plot([-lim_, lim_], [-lim_, lim_], color=INK2, ls="--", lw=1, label="no change (y = x)")
ax[1].axhline(0, color="#8a8984", lw=0.8); ax[1].axvline(0, color="#8a8984", lw=0.8)
ax[1].set_xlabel("log2FC before adjustment"); ax[1].set_ylabel("log2FC after adjustment")
ax[1].set_title(f"Each gene's AD effect, before vs after (r = {r_ba:.2f})"); ax[1].legend()
figure(fig, "gse132903_cellmix", "Left: how many genes pass FDR < 0.05 before and after the cell-mix adjustment. "
       "Right: each dot is a gene; if the adjustment changed nothing, dots would lie on the dashed line. The cloud is "
       "flatter than the line, meaning most AD effects shrink once the cell mix is accounted for.", [L1, A1])

# ---------------- Bulk RNA-seq ----------------
h2("4. Bulk RNA-seq: GSE125583", "bulk")
h3("4.1 Donors and count matrix")
t = pd.DataFrame({
    "AD": [n((m2all["group"] == "AD").sum()), n((missing["group"] == "AD").sum()), n(n_ad2), n((m2["new"] & (m2.group == "AD")).sum()),
           n(((m2.group == "AD") & (m2.Sex == "F")).sum()), f"{m2.loc[m2.group == 'AD', 'age'].median():.0f}"],
    "Control": [n((m2all["group"] == "Control").sum()), n((missing["group"] == "Control").sum()), n(n_ct2),
                n((m2["new"] & (m2.group == "Control")).sum()), n(((m2.group == "Control") & (m2.Sex == "F")).sum()),
                f"{m2.loc[m2.group == 'Control', 'age'].median():.0f}"]},
    index=["donors on GEO", "dropped (missing age or sex)", "donors used", "of which new to this series (not in GSE95587)",
           "females (used donors)", "median age (used donors)"])
table(t, f"We dropped only {', '.join(missing.index)} (missing age and sex). That donor was "
      f"{'new to this series' if missing_new else 'also in GSE95587'}, which is why the new-donors-only check has "
      f"{n(m2['new'].sum())} donors rather than {n(m2all['repeated_in_GSE95587'].astype(str).eq('False').sum())}. "
      f"Median age is {m2.loc[m2.group == 'Control', 'age'].median():.0f} for controls vs {m2.loc[m2.group == 'AD', 'age'].median():.0f} "
      "for AD, so age (and sex) are in the model.", [MT], index=True)
t = pd.DataFrame({"Value": [n(cnt.shape[0]), n(cnt.shape[1]), "yes" if is_int else "NO", f"{lib.median()/1e6:.1f} million",
                            f"{lib.min()/1e6:.1f} – {lib.max()/1e6:.1f} million", n(expressed.sum())]},
                 index=["genes (Entrez IDs)", "samples", "all values are whole numbers ≥ 0 (true raw counts)",
                        "median reads counted per sample", "range of reads per sample",
                        f"genes with ≥10 reads in ≥{m2['group'].value_counts().min()} samples"])
table(t, "The matrix holds true raw read counts (whole numbers), which is what DESeq2 needs. Samples differ in "
      "sequencing depth; DESeq2 corrects for that automatically (size factors).", [C2], index=True)

cpm2 = cnt / lib * 1e6
ygen = ["DDX3Y", "USP9Y", "KDM5D", "UTY", "EIF1AY"]
ycpm = cpm2.loc[sym2.index[sym2.isin(ygen)]].sum()
xcpm = cpm2.loc[sym2.index[sym2 == "XIST"]].sum()
sexdf = pd.DataFrame({"Recorded sex": m2.loc[cnt.columns, "Sex"], "Diagnosis": m2.loc[cnt.columns, "group"],
                      "Y-gene CPM": ycpm, "XIST CPM": xcpm})
odd = sexdf[((sexdf["Recorded sex"] == "F") & (sexdf["Y-gene CPM"] > 5)) | ((sexdf["Recorded sex"] == "M") & (sexdf["Y-gene CPM"] < 5))]
st = sexdf.groupby("Recorded sex")[["Y-gene CPM", "XIST CPM"]].median().round(1)
st.insert(0, "Donors", sexdf["Recorded sex"].value_counts().reindex(st.index).map(n))
table(st, f"Sex check from the genes themselves: Y-chromosome genes ({', '.join(ygen)}) should be ~0 in females, and XIST "
      "(a female-specific gene) ~0 in males. The medians agree with the recorded sex, so no donor looks mislabelled.",
      [C2, MT], index=True)
odd_t = odd.copy()
odd_t[["Y-gene CPM", "XIST CPM"]] = odd_t[["Y-gene CPM", "XIST CPM"]].round(1)
table(odd_t, f"{len(odd)} female-labelled samples show some Y-gene signal but also normal female XIST, so they are not "
      "sex swaps; more likely a little material from another sample (or a rare sex-chromosome variant). The control "
      f"sample with the most Y signal ({odd['Y-gene CPM'].idxmax()}) is probably why Y genes such as DDX3Y and USP9Y appear "
      "strongly ‘lower in AD’ in the volcano plots below: it is an artefact, not biology. Results were not changed.",
      [C2, MT], index=True)

h3("4.2 PCA check")
fig, ax = plt.subplots(1, 2, figsize=(15, 6.2))
for g_, c_ in GROUP_COL.items():
    ii = m2.loc[pc2.index, "group"] == g_
    ax[0].scatter(pc2.loc[ii, "PC1"], pc2.loc[ii, "PC2"], s=30, c=c_, edgecolor="white", lw=0.6, label=f"{g_} ({ii.sum()})")
ax[0].legend(title="Diagnosis")
sc = ax[1].scatter(pc2["PC1"], pc2["PC2"], s=30, c=ns2.loc[pc2.index], cmap=SEQ, edgecolor="white", lw=0.6)
fig.colorbar(sc, ax=ax[1], label="neuron marker score (SD units)")
for a, tt in zip(ax, ["Coloured by diagnosis", "Coloured by neuron marker score"]):
    a.set_xlabel(f"PC1 ({100*ve2[0]:.1f}% of variation)"); a.set_ylabel(f"PC2 ({100*ve2[1]:.1f}% of variation)"); a.set_title(tt)
r_dx2 = r2(pc2["PC1"].values, m2.loc[pc2.index, "group"])
r_ns2 = np.corrcoef(pc2["PC1"], ns2.loc[pc2.index])[0, 1]
r_bp2 = r2(pc2["PC1"].values, pc2_saved.loc[pc2.index, "in_GSE95587"])
figure(fig, "gse125583_pca", f"Each dot is one donor (top 2,000 most variable genes, log2 CPM). Diagnosis explains "
       f"{100*r_dx2:.0f}% of PC1; the neuron marker score follows PC1 closely (r = {r_ns2:+.2f}). The batch proxy "
       f"(“also in GSE95587”) explains only {100*r_bp2:.0f}% of PC1. There are no separate clusters, so no sign of a "
       "hidden batch split. As in the microarray, the main pattern is the amount of neuronal tissue.", [C2, MT, P2])

h3("4.3 DESeq2 results: three runs")
p("<b>Run 1</b> = all 288 donors, design ~ age + sex + diagnosis (main result). <b>Run 2</b> = same plus the batch "
  "proxy “also in GSE95587” (no real sequencing-batch label exists). <b>Run 3</b> = only the 199 donors new to this series.")
cc = {LAB2[k]: sig_counts(v, "log2FoldChange") for k, v in d2.items()}
t = pd.DataFrame({k: [n(x) for x in v.values()] for k, v in cc.items()}, index=list(next(iter(cc.values())).keys()))
t.index.name = "Threshold"
table(t, "All three runs find thousands of changed genes. Adding the batch proxy barely changes anything; using "
      "only the new donors gives fewer significant genes, as expected with fewer samples.", list(R2.values()), index=True)
fig, ax = plt.subplots(1, 3, figsize=(20, 6.8), sharey=True)
for a, (k, v) in zip(ax, d2.items()):
    volcano(a, v, "log2FoldChange", LAB2[k], short=True)
for a in ax[1:]:
    a.set_ylabel("")
figure(fig, "gse125583_volcano", "One volcano per run; each dot is a gene (left = lower in AD, right = higher, up = "
       "stronger evidence; coloured = FDR < 0.05). Effects are larger than in the microarray (wider cloud). The "
       f"three panels look almost the same, so the result is stable. Median |log2FC| of significant genes: RNA-seq "
       f"{d2['all'].loc[d2['all'].padj < 0.05, 'log2FoldChange'].abs().median():.2f} vs microarray "
       f"{lim.loc[lim.padj < 0.05, 'logFC'].abs().median():.2f}.", list(R2.values()))
fig, ax = plt.subplots(1, 3, figsize=(20, 5.5), sharey=True)
for a, (k, v) in zip(ax, d2.items()):
    phist(a, v["pvalue"], LAB2[k])
for a in ax[1:]:
    a.set_ylabel("")
figure(fig, "gse125583_phist", "Same reading as before: a tall bar on the left = many real differences; a roughly flat "
       "right side = the test is well behaved.", list(R2.values()))
cols = ["symbol", "log2FoldChange", "baseMean", "pvalue", "padj"]
rn = {"symbol": "Gene", "log2FoldChange": "log2FC", "baseMean": "Avg normalised count", "pvalue": "p-value", "padj": "FDR"}
for k in d2:
    table(fmt_res(d2[k].head(15), cols, rn), f"Top 15 genes by p-value, {LAB2[k]}. " + describe_top(d2[k], "log2FoldChange"),
          [R2[k]])
kt = pd.DataFrame(index=KNOWN)
for k, v in d2.items():
    vv = v.dropna(subset=["symbol"]).drop_duplicates("symbol").set_index("symbol").reindex(KNOWN)
    kt[f"{LAB2[k]}: log2FC"] = vv["log2FoldChange"].map(lambda x: "not tested" if pd.isna(x) else f"{x:+.2f}")
    kt[f"{LAB2[k]}: FDR"] = vv["padj"].map(lambda x: "—" if pd.isna(x) else f"{x:.1e}")
kt.index.name = "Gene"
table(kt, "Main run (all 288): " + describe_known(d2["all"], "log2FoldChange") + " Compare with the microarray table above.",
      list(R2.values()), index=True)

h3("4.4 All 288 donors vs the 199 new donors")
a_, b_ = d2["all"], d2["new"]
sh = a_.index.intersection(b_.index)
ra = np.corrcoef(a_.loc[sh, "log2FoldChange"], b_.loc[sh, "log2FoldChange"])[0, 1]
sa = sh[a_.loc[sh, "padj"] < 0.05]
same = (np.sign(a_.loc[sa, "log2FoldChange"]) == np.sign(b_.loc[sa, "log2FoldChange"]))
both = (a_.loc[sh, "padj"] < 0.05) & (b_.loc[sh, "padj"] < 0.05)
fig, ax = plt.subplots(figsize=(10, 8))
cat_ = np.where(both, "FDR<0.05 in both", np.where(a_.loc[sh, "padj"] < 0.05, "FDR<0.05 in all-288 only", "other genes"))
for lab, col in [("other genes", GRAY), ("FDR<0.05 in all-288 only", ORANGE), ("FDR<0.05 in both", BLUE)]:
    ii = cat_ == lab
    ax.scatter(a_.loc[sh[ii], "log2FoldChange"], b_.loc[sh[ii], "log2FoldChange"], s=6, c=col, lw=0, alpha=0.6,
               label=f"{lab} ({n(ii.sum())})", rasterized=True)
lm = 4
ax.plot([-lm, lm], [-lm, lm], color=INK2, ls="--", lw=1, label="perfect agreement (y = x)")
ax.set_xlim(-lm, lm); ax.set_ylim(-lm, lm)
ax.set_xlabel("log2FC, all 288 donors"); ax.set_ylabel("log2FC, 199 new donors only")
ax.set_title(f"Same genes, two donor sets (r = {ra:.2f}; axes cut at ±{lm})"); ax.legend(loc="upper left", markerscale=2.5)
figure(fig, "gse125583_all_vs_new", f"Each dot is a gene ({n(len(sh))} genes tested in both runs). Dots on the dashed "
       f"line mean the same effect in both runs. The cloud hugs the line (r = {ra:.2f}), and {100*same.mean():.1f}% of the "
       f"{n(len(sa))} genes significant with all donors point the same way with only the new donors. So the donors "
       f"shared with an older study ({n((~m2['new']).sum())} donors) are not driving the result.", [R2["all"], R2["new"]])

h3("4.5 Cell-mix check: DESeq2 again with neuron + astrocyte scores as covariates")
B_ADJ = RES / "GSE125583" / "GSE125583_DESeq2_AD_vs_Control_all288_cellscore_adjusted.csv"
badj = pd.read_csv(B_ADJ, dtype={"entrez": str}).set_index("entrez")
borig = d2["all"].loc[d2["all"].index.intersection(badj.index)]
bb, ba = borig["padj"] < 0.05, badj.loc[borig.index, "padj"] < 0.05
bkept = (bb & ba & (np.sign(borig["log2FoldChange"]) == np.sign(badj.loc[borig.index, "log2FoldChange"]))).sum()
br = np.corrcoef(borig["log2FoldChange"], badj.loc[borig.index, "log2FoldChange"])[0, 1]
t = pd.DataFrame({"Before (age + sex)": [n(borig["pvalue"].notna().sum()), n(bb.sum()),
                                         n((bb & (borig.log2FoldChange.abs() > 0.5)).sum())],
                  "After (+ neuron & astrocyte scores)": [n(badj["pvalue"].notna().sum()), n((badj.padj < 0.05).sum()),
                                                          n(((badj.padj < 0.05) & (badj.log2FoldChange.abs() > 0.5)).sum())]},
                 index=["genes tested (marker genes removed after)", "FDR < 0.05", "FDR < 0.05 and |log2FC| > 0.5"])
table(t, f"Same check as for the microarray, with the same marker genes. Significant genes drop from {n(bb.sum())} to "
      f"{n(ba.sum())}; {n(bkept)} stay significant in the same direction (log2FC correlation before vs after r = {br:.2f}). "
      "So in both bulk datasets, a large share of the AD signal follows the cell mix.", [R2["all"], B_ADJ], index=True)


# ---------------- SEA-AD ----------------
h2("5. Single-nucleus RNA-seq: SEA-AD (Step 4)", "seaad")
h3("5.1 Donor groups")
g_ = sx[adnc_col].map({"High": "AD", "Low": "Control", "Not AD": "Control", "Intermediate": "Excluded"})
t = pd.DataFrame({"Donors": sx[adnc_col].value_counts()}).reindex(["High", "Intermediate", "Low", "Not AD"])
t["Our group"] = ["AD", "Excluded", "Control", "Control"]
t.loc["Total"] = [len(sx), ""]
t.index.name = "ADNC (AD neuropathological change)"
t["Donors"] = t["Donors"].map(n)
table(t, f"AD = ADNC High ({n_high} donors); control = Not AD + Low ({n_notad + n_low}); the {n_int} Intermediate "
      "donors are left out so the two groups are clearly different.", [SX], index=True)
h3("5.2 Downloaded files")
frows = []
for f in files:
    sub = f.name.split("_HIP_")[0].replace("SEAAD_", "")
    frows.append([MAJOR.get(sub, "?"), sub, f"{f.stat().st_size/2**20:,.0f}", "yes" if f"[ok]" in log_text and sub in log_text else "check"])
ft = pd.DataFrame(frows, columns=["Major cell type", "SEA-AD subclass file", "Size (MiB)", "Logged as complete"])
ft = ft.sort_values(["Major cell type", "SEA-AD subclass file"])
tot = sum(f.stat().st_size for f in files)
table(ft, f"{len(files)} pseudobulk files ({tot/2**30:.2f} GiB = {tot/1e9:.2f} GB) were downloaded, covering all six "
      f"major cell types. These contain raw counts already summed per donor and cell subtype, so we avoided the "
      f"much larger cell-level file. Donor metadata: {SUP.name} ({SUP.stat().st_size/1e3:.0f} kB).", [PBD, LOG, SUP])

# =====================================================================================
# SEA-AD Step 4
# =====================================================================================
CTS = ["Excitatory", "Inhibitory", "Astrocyte", "Microglia", "Oligodendrocyte", "OPC"]
PBR = RES / "SEA-AD" / "pseudobulk"
SUMF = RES / "SEA-AD" / "SEAAD_DESeq2_summary.csv"
dmeta = pd.read_csv(PBR / "donor_meta.csv", index_col=0)
dmeta["group"] = dmeta[adnc_col].map({"High": "AD", "Not AD": "Control", "Low": "Control"})
dmeta = dmeta[dmeta["group"].notna()]
SRES = {ct: RES / "SEA-AD" / f"SEAAD_{ct}_DESeq2_AD_vs_Control.csv" for ct in CTS}
sres = {ct: pd.read_csv(SRES[ct]).set_index("ensembl") for ct in CTS}
spca = {ct: pd.read_csv(RES / "SEA-AD" / f"SEAAD_{ct}_PCA.csv", index_col=0) for ct in CTS}
pinfo = {ct: pd.read_csv(PBR / f"{ct}_info.csv", index_col=0) for ct in CTS}
pcnt = {ct: pd.read_csv(PBR / f"{ct}_counts.csv.gz", index_col=0) for ct in CTS}
pgenes = pd.read_csv(PBR / "genes.csv")
mt_ens = set(pgenes.loc[pgenes["symbol"].str.match(r"^MT-"), "ensembl"])
used = {ct: [d for d in dmeta.index if d in pinfo[ct].index and pinfo[ct].loc[d, "n_nuclei"] >= 50] for ct in CTS}

h3("5.3 Building the pseudobulk (Step 4)")
p("For each donor and each of the six major cell types, the raw UMI counts of all middle-temporal-gyrus nuclei were "
  "added up (microglia = only the Micro-PVM subtypes of the Immune file). A donor × cell type sample was dropped if it "
  "had fewer than 50 nuclei. Model: ~ age + sex + Multiome share + diagnosis, where ‘Multiome share’ is the fraction "
  "of the donor's nuclei that came from 10x Multiome libraries (the batch term).")
rows_ = []
for ct in CTS:
    cand = [d for d in dmeta.index if d in pinfo[ct].index]
    u = used[ct]
    umi = pcnt[ct].loc[u].sum(axis=1)
    rows_.append([ct, n(len(cand)), n(len(cand) - len(u)), f"{(dmeta.loc[u, 'group'] == 'AD').sum()} / {(dmeta.loc[u, 'group'] == 'Control').sum()}",
                  n(pinfo[ct].loc[u, "n_nuclei"].median()), f"{umi.median()/1e6:.1f}",
                  n((pinfo[ct].loc[u, "multiome_frac"] > 0).sum())])
pt = pd.DataFrame(rows_, columns=["Cell type", "donors in AD/control groups", "dropped (<50 nuclei)", "used: AD / control",
                                  "median nuclei per donor", "median UMIs per donor (millions)", "donors with any Multiome nuclei"])
table(pt, "Neurons contribute far more nuclei and counts per donor than glial cells (compare the UMI column). More counts "
      "means more statistical power, so <b>fewer significant genes in glial cell types partly reflects lower power, not "
      "necessarily less biological change</b>.", [PBR / "donor_meta.csv"] + [PBR / f"{ct}_info.csv" for ct in CTS])

h3("5.4 PCA check per cell type")
prow, fig, axs = [], *plt.subplots(2, 3, figsize=(18, 11))
for ax, ct in zip(axs.flat, CTS):
    u = used[ct]
    c = pcnt[ct].loc[u]
    nmin = dmeta.loc[u, "group"].value_counts().min()
    c = c.loc[:, (c >= 10).sum() >= nmin]
    lc = np.log2(c.div(c.sum(axis=1), axis=0) * 1e6 + 1)
    tp = lc[lc.var().nlargest(2000).index]
    sc_, ve_ = pca(tp.values)
    sp = spca[ct].loc[u]
    match = abs(np.corrcoef(sc_[:, 0], sp["PC1"])[0, 1])
    md_ = dmeta.loc[u]
    for i in range(2):
        y = sp[f"PC{i+1}"].values
        prow.append([ct, f"PC{i+1}", f"{100*ve_[i]:.1f}", f"{r2(y, md_['group']):.2f}", f"{r2(y, md_['Sex']):.2f}",
                     f"{r2(y, md_['Age at Death'].astype(float)):.2f}", f"{r2(y, sp['multiome_frac']):.2f}",
                     f"{r2(y, np.log10(sp['n_nuclei'])):.2f}",
                     f"{r2(y, md_['RIN'].astype(float).fillna(md_['RIN'].astype(float).median())):.2f}", f"{match:.3f}"])
    for g_, c_ in GROUP_COL.items():
        ii = (md_["group"] == g_).values
        ax.scatter(sp.loc[ii, "PC1"], sp.loc[ii, "PC2"], s=40, c=c_, edgecolor="white", lw=0.8, label=f"{g_} ({ii.sum()})")
    ax.set_title(ct); ax.set_xlabel(f"PC1 ({100*ve_[0]:.0f}%)"); ax.set_ylabel(f"PC2 ({100*ve_[1]:.0f}%)")
    ax.legend(fontsize=10)
fig.tight_layout()
figure(fig, "seaad_pca", "One panel per cell type; each dot is a donor (orange = AD, blue = control). AD and control "
       "donors are mixed rather than forming separate clusters. The two horizontal bands visible in some panels are "
       "women vs men (PC2 tracks sex, see the table below), which the model already adjusts for.",
       [RES / "SEA-AD" / f"SEAAD_{ct}_PCA.csv" for ct in CTS[:1]] + [PBR])
table(pd.DataFrame(prow, columns=["Cell type", "PC", "% variation", "diagnosis", "sex", "age", "Multiome share",
                                  "log nuclei", "RIN", "check: |r| with saved PC1"]),
      "Numbers are R² (0 = PC unrelated to the variable, 1 = fully explained). PC2 is mostly sex in most cell types "
      "(already in the model); the Multiome batch and RNA quality (RIN) and nuclei number also show up, which is why "
      "the batch term is included. The last column confirms the recomputed PCA matches the saved one (1.000 = identical).",
      [RES / "SEA-AD" / f"SEAAD_{ct}_PCA.csv" for ct in CTS] + [PBR / "donor_meta.csv"])

h3("5.5 DESeq2 results per cell type")
srows = []
for ct in CTS:
    r = sres[ct]
    s = r["padj"] < 0.05
    mt = r["symbol"].astype(str).str.match(r"^(MT-|MTRNR2L)")
    srows.append([ct, n(r["pvalue"].notna().sum()), n(s.sum()), n((s & (r.log2FoldChange > 0)).sum()),
                  n((s & (r.log2FoldChange < 0)).sum()), n((s & mt).sum()), n((s & ~mt).sum()),
                  n((r.pvalue < 0.05).sum()), n(round(0.05 * r["pvalue"].notna().sum()))])
table(pd.DataFrame(srows, columns=["Cell type", "genes tested", "FDR < 0.05", "higher in AD", "lower in AD",
                                   "of which MT-/MTRNR2L genes", "FDR < 0.05 after removing MT genes", "raw p < 0.05",
                                   "raw p < 0.05 expected by chance"]),
      "Neurons show thousands of changed genes; glial cell types only tens to a few hundred (fewer counts = less power, "
      "see 5.3). The MT-/MTRNR2L genes were removed before the comparison (Step 5).", list(SRES.values()))
fig, axs = plt.subplots(2, 3, figsize=(20, 13))
for ax, ct in zip(axs.flat, CTS):
    volcano(ax, sres[ct], "log2FoldChange", ct, short=True)
fig.tight_layout()
figure(fig, "seaad_volcano", "One volcano per cell type (left = lower in AD, right = higher, up = stronger evidence; "
       "coloured = FDR < 0.05). Effects inside single cell types are often larger (wider x-range) but with fewer "
       "donors the evidence is weaker (lower y-range) than in the bulk datasets.", list(SRES.values()))
fig, axs = plt.subplots(2, 3, figsize=(20, 10), sharex=True)
for ax, ct in zip(axs.flat, CTS):
    phist(ax, sres[ct]["pvalue"], ct)
fig.tight_layout()
figure(fig, "seaad_phist", "p-value histograms per cell type. A left peak means real differences; it is tall for "
       "neurons and small for glial cell types.", list(SRES.values()))
kt = pd.DataFrame(index=KNOWN + ["APOE", "EGR1", "FOSB"])
for ct in CTS:
    v = sres[ct].dropna(subset=["symbol"]).drop_duplicates("symbol").set_index("symbol").reindex(kt.index)
    kt[ct] = [("not tested" if pd.isna(a) else f"{a:+.2f}{' *' if q < 0.05 else ''}") for a, q in zip(v["log2FoldChange"], v["padj"])]
kt.index.name = "Gene"
table(kt, "log2FC per cell type; * = FDR < 0.05. Inside neurons, NPTX2, BDNF and VGF are lower in AD, i.e. a change "
      "inside the remaining neurons, not only neuron loss. GFAP ‘higher’ inside neurons is most likely stray "
      "astrocyte RNA (see 5.6).", list(SRES.values()))

h3("5.6 Quality checks: mitochondrial reads and stray RNA")
from scipy import stats as _st
qrows = []
gf_ens = pgenes.loc[pgenes["symbol"] == "GFAP", "ensembl"].iloc[0]
for ct in CTS:
    c = pcnt[ct].loc[used[ct]]
    mtp = 100 * c[[e for e in c.columns if e in mt_ens]].sum(axis=1) / c.sum(axis=1)
    gfc = 1e6 * c[gf_ens] / c.sum(axis=1)
    g_ = dmeta.loc[c.index, "group"]
    qrows.append([ct, f"{mtp[g_ == 'AD'].median():.2f}", f"{mtp[g_ == 'Control'].median():.2f}",
                  f"{_st.mannwhitneyu(mtp[g_ == 'AD'], mtp[g_ == 'Control']).pvalue:.1e}",
                  f"{gfc[g_ == 'AD'].median():.0f}", f"{gfc[g_ == 'Control'].median():.0f}"])
table(pd.DataFrame(qrows, columns=["Cell type", "% MT reads, AD (median)", "% MT reads, control (median)",
                                   "p (Mann–Whitney)", "GFAP per million, AD", "GFAP per million, control"]),
      "Mitochondrial reads are tiny (well under 1%) but consistently higher in AD donors in every cell type. RNA "
      "quality and post-mortem interval do not differ much between the groups, so this looks like a sample-preparation "
      "difference, not biology; MT-/MTRNR2L genes were therefore removed before the comparison (your decision). GFAP "
      "inside neurons is only a few reads per million (vs hundreds in astrocytes), so a GFAP ‘increase’ in neurons is "
      "stray astrocyte RNA.", [PBR] + [PBR / f"{ct}_counts.csv.gz" for ct in CTS])

# =====================================================================================
# Step 5
# =====================================================================================
S5 = RES / "Step5"
F = {k: S5 / f"step5_{k}.csv" for k in ["gene_matching", "funnel", "tier_summary", "tier1_main_neurons",
                                        "tier1_supporting_neurons", "correlations", "direction_agreement",
                                        "glial_summary", "power", "merged"]}
T2 = "Tier 2 (survives cell-mix adjustment in both bulk datasets)"
AF = "possible stray RNA (>=10x higher in a glial type)"
t1m = pd.read_csv(F["tier1_main_neurons"], index_col=0)
t1s = pd.read_csv(F["tier1_supporting_neurons"], index_col=0)
tsum = pd.read_csv(F["tier_summary"])
fun = pd.read_csv(F["funnel"])
corr = pd.read_csv(F["correlations"])
agr = pd.read_csv(F["direction_agreement"])
gsum = pd.read_csv(F["glial_summary"])
pw = pd.read_csv(F["power"])
gm = pd.read_csv(F["gene_matching"])
mg = pd.read_csv(F["merged"], index_col=0)

h2("6. Cross-technology comparison (Step 5)", "compare")
h3("6.1 Rules (declared before looking at the results)")
ul(["<b>Gene matching:</b> by Ensembl ID. Removed first: MT- and MTRNR2L genes (all datasets), genes without an "
    "Ensembl ID, and Ensembl IDs that appear twice in one dataset (ambiguous). Original FDR values were kept.",
    "<b>Tier 1 – main rule:</b> FDR &lt; 0.05 and the same direction in all three datasets: microarray, bulk RNA-seq, "
    "and SEA-AD neurons (excitatory OR inhibitory; the passing type is shown).",
    "<b>Tier 1 – supporting rule:</b> FDR &lt; 0.05 in both bulk datasets (same direction) plus p &lt; 0.05 and the "
    "same direction in excitatory OR inhibitory neurons.",
    "<b>Tier 2:</b> Tier-1 genes that also stay FDR &lt; 0.05 with the same direction in BOTH cell-mix-adjusted bulk runs.",
    "<b>Tier 3:</b> correlation of log2FC across all shared genes, for every pair of datasets.",
    "<b>Glial cell types</b> are checked separately with the same two rules (neurons replaced by that glial type)."])
gmt = gm.copy()
for c in gmt.columns[1:]:
    gmt[c] = gmt[c].map(n)
table(gmt, "How many genes from each result file entered the comparison. The ‘_adj’ rows are the cell-mix-adjusted runs.",
      [F["gene_matching"]])

h3("6.2 How many genes pass each tier")
fig, ax = plt.subplots(figsize=(13, 5.5))
yl = fun["step"][::-1].tolist(); xv = fun["genes"][::-1].tolist()
ax.barh(yl, xv, color=[BLUE if "Tier" in s else GRAY for s in yl], height=0.6)
for i, v in enumerate(xv):
    ax.text(v, i, f"  {n(v)}", va="center", fontsize=12, color=INK)
ax.set_xlabel("number of genes"); ax.set_title("From significant in one dataset to reproducible in all three")
ax.grid(axis="y", visible=False); ax.set_xlim(0, max(xv) * 1.15)
figure(fig, "step5_funnel", "Read from top to bottom: each bar adds one more requirement. Blue bars are the "
       "pre-declared tiers. Most microarray hits are not confirmed everywhere; the main rule keeps the genes that "
       "pass FDR < 0.05 in all three technologies, and Tier 2 keeps those that also survive the cell-mix adjustment.",
       [F["funnel"]])
tst = tsum.copy()
tst.columns = ["Set", "genes", "higher in AD", "lower in AD", "SEA-AD: excitatory only", "SEA-AD: inhibitory only",
               "SEA-AD: both neuron types", "Tier 2", "flag: possible stray RNA", "flag: X/Y chromosome region"]
for c in tst.columns[1:]:
    tst[c] = tst[c].map(n)
table(tst, f"Main rule: {n(tsum.loc[0, 'genes'])} genes; supporting rule: {n(tsum.loc[1, 'genes'])} (the main-rule genes "
      f"are all inside the supporting set). {n(tsum.loc[0, 'Tier 2'])} main-rule genes also survive the cell-mix "
      "adjustment (Tier 2). The flag columns are warnings, not filters (explained in 6.7).", [F["tier_summary"]])

h3("6.3 Tier 2 genes (strongest result)")
t2g = t1m[t1m[T2]]
cols = {"symbol": "Gene", "direction": "Direction", "SEA-AD cell type(s) passing": "SEA-AD neurons",
        "Microarray log2FC": "Microarray log2FC", "Bulk log2FC": "Bulk log2FC", "Excitatory log2FC": "Excit. log2FC",
        "Inhibitory log2FC": "Inhib. log2FC", "mainly expressed in (SEA-AD)": "Mainly expressed in", AF: "Stray-RNA flag"}
tv = t2g[list(cols)].rename(columns=cols).copy()
for c in ["Microarray log2FC", "Bulk log2FC", "Excit. log2FC", "Inhib. log2FC"]:
    tv[c] = tv[c].map(lambda v: "—" if pd.isna(v) else f"{v:+.2f}")
tv["Stray-RNA flag"] = tv["Stray-RNA flag"].map({True: "yes", False: ""})
table(tv, f"All {n(len(t2g))} Tier-2 genes ({n((t2g.direction == 'lower in AD').sum())} lower, "
      f"{n((t2g.direction == 'higher in AD').sum())} higher in AD): significant in all three technologies AND not "
      "explained by the cell mix. Ordered by the weaker of the two bulk p-values. Genes with a stray-RNA flag "
      f"({n(t2g[AF].sum())}) are mainly made by a glial cell type, so their ‘neuron’ change needs caution.",
      [F["tier1_main_neurons"]])

h3("6.4 Tier 1 genes that do not survive the cell-mix adjustment")
t1o = t1m[~t1m[T2]].head(30)
tv = t1o[list(cols)].rename(columns=cols).copy()
for c in ["Microarray log2FC", "Bulk log2FC", "Excit. log2FC", "Inhib. log2FC"]:
    tv[c] = tv[c].map(lambda v: "—" if pd.isna(v) else f"{v:+.2f}")
tv["Stray-RNA flag"] = tv["Stray-RNA flag"].map({True: "yes", False: ""})
table(tv, f"First 30 of the {n((~t1m[T2]).sum())} main-rule genes that are NOT in Tier 2 (full list: the CSV). These "
      "are reproducible, but in bulk tissue their change could be explained by the cell mix. Marker genes used for "
      "the scores could not enter Tier 2 at all, because they were removed from the adjusted runs.",
      [F["tier1_main_neurons"]])
p(f"The supporting-rule list ({n(len(t1s))} genes) is in {html.escape(rel(F['tier1_supporting_neurons']))}.")

h3("6.5 Tier 3: do effect sizes agree across technologies?")
DSN = ["Microarray", "Bulk"] + CTS
Cm = pd.DataFrame(np.eye(len(DSN)), index=DSN, columns=DSN)
for _, r in corr.iterrows():
    Cm.loc[r["A"], r["B"]] = Cm.loc[r["B"], r["A"]] = r["Spearman r"]
fig, ax = plt.subplots(figsize=(10, 8.5))
im = ax.imshow(Cm.values, cmap=SEQ, vmin=0, vmax=1)
ax.set_xticks(range(len(DSN)), DSN, rotation=40, ha="right"); ax.set_yticks(range(len(DSN)), DSN)
for i in range(len(DSN)):
    for j in range(len(DSN)):
        v = Cm.values[i, j]
        ax.text(j, i, "—" if i == j else f"{v:.2f}", ha="center", va="center", fontsize=11, color="white" if v > 0.5 else INK)
ax.grid(False)
fig.colorbar(im, ax=ax, label="Spearman correlation of log2FC (shared genes)")
ax.set_title("Agreement of AD effects between datasets")
figure(fig, "step5_correlation_heatmap", "Each square compares two datasets over all genes they share: 1 = genes change "
       "in exactly the same order, 0 = no relationship. The two bulk datasets agree well with each other; each agrees "
       "only weakly with single cell types, as expected since bulk tissue mixes all cell types and also reflects cell loss. "
       "The SEA-AD cell types agree with each other more, partly because they come from the same donors and share "
       "donor-level and technical effects (not only shared biology).",
       [F["correlations"]])
cv = corr[corr["A"].isin(["Microarray", "Bulk"])].copy()
av = agr.set_index(["A", "B"])
cv["genes FDR<0.05 in both"] = [n(av.loc[(a, b), "genes FDR<0.05 in both"]) for a, b in zip(cv.A, cv.B)]
cv["% same direction (among those)"] = [f"{av.loc[(a, b), '% same direction']:.1f}" for a, b in zip(cv.A, cv.B)]
cv["shared genes"] = cv["shared genes"].map(n)
cv["Spearman r"] = cv["Spearman r"].map(lambda v: f"{v:.3f}")
cv["Pearson r"] = cv["Pearson r"].map(lambda v: f"{v:.3f}")
cv = cv.drop(columns=["Spearman p"])
table(cv, f"Microarray vs bulk RNA-seq: r = {corr.iloc[0]['Spearman r']:.2f}, and {agr.iloc[0]['% same direction']:.0f}% of "
      "genes significant in both change the same way. Between bulk and single cell types the agreement is lower "
      f"({agr[agr.A.isin(['Microarray', 'Bulk']) & agr.B.isin(CTS)]['% same direction'].min():.0f}–"
      f"{agr[agr.A.isin(['Microarray', 'Bulk']) & agr.B.isin(CTS)]['% same direction'].max():.0f}% same direction; "
      "a coin toss would give 50%).", [F["correlations"], F["direction_agreement"]])
fig, axs = plt.subplots(1, 3, figsize=(20, 6.5))
inT1 = mg.index.isin(t1m.index)
for ax, (a, b) in zip(axs, [("Microarray", "Bulk"), ("Bulk", "Excitatory"), ("Microarray", "Excitatory")]):
    sh_ = mg[[f"{a}_lfc", f"{b}_lfc"]].dropna()
    hit = sh_.index.isin(t1m.index)
    ax.scatter(sh_.loc[~hit].iloc[:, 0], sh_.loc[~hit].iloc[:, 1], s=4, c=GRAY, lw=0, alpha=0.5, rasterized=True,
               label=f"other shared genes ({n((~hit).sum())})")
    ax.scatter(sh_.loc[hit].iloc[:, 0], sh_.loc[hit].iloc[:, 1], s=8, c=ORANGE, lw=0, rasterized=True,
               label=f"Tier 1 main genes ({n(hit.sum())})")
    ax.axhline(0, color="#8a8984", lw=0.8); ax.axvline(0, color="#8a8984", lw=0.8)
    rr = corr[((corr.A == a) & (corr.B == b))]["Spearman r"].iloc[0]
    ax.set_xlabel(f"log2FC, {a}"); ax.set_ylabel(f"log2FC, {b}"); ax.set_title(f"{a} vs {b} (Spearman r = {rr:.2f})")
    ax.legend(loc="upper left", fontsize=10, markerscale=2.5)
fig.tight_layout()
figure(fig, "step5_scatter", "Each dot is a gene. Bottom-left and top-right quarters = same direction in both datasets. "
       "Orange dots are the Tier-1 genes; by construction they lie in those two quarters.", [F["merged"], F["tier1_main_neurons"]])

h3("6.6 Glial cell types (reported separately)")
gs = gsum.copy()
for c in gs.columns[2:]:
    gs[c] = gs[c].map(n)
table(gs, "Same rules, with that glial type in place of neurons. Glial counts are much lower (table below), so a gene "
      "can easily miss FDR < 0.05 in glia even if it truly changes; the ‘supporting’ rule (p < 0.05) is therefore more "
      "informative for glia.", [F["glial_summary"]])
pwt = pw.copy()
pwt["median nuclei per donor"] = pwt["median nuclei per donor"].map(n)
pwt["median UMIs per donor (millions)"] = pwt["median UMIs per donor (millions)"].map(lambda v: f"{v:.1f}")
for c in ["donors used", "genes tested (after removing MT genes)", "FDR<0.05 (MT genes removed)"]:
    pwt[c] = pwt[c].map(n)
ratio = pw.set_index("cell type")["median UMIs per donor (millions)"]
table(pwt, f"<b>Power note:</b> a typical donor contributes {ratio['Excitatory']:.0f} million counts of excitatory-neuron "
      f"RNA but only {ratio[['Astrocyte', 'Microglia', 'Oligodendrocyte', 'OPC']].min():.1f}–"
      f"{ratio[['Astrocyte', 'Microglia', 'Oligodendrocyte', 'OPC']].max():.1f} million for each glial type. Fewer "
      "counts mean noisier estimates, so the much lower glial hit counts mainly reflect lower statistical power.", [F["power"]])
gl_rows = []
for ct in ["Astrocyte", "Microglia", "Oligodendrocyte", "OPC"]:
    gfile = S5 / f"step5_glial_{ct}_main.csv"
    g = pd.read_csv(gfile, index_col=0)
    for _, r in g.iterrows():
        gl_rows.append([ct, r["symbol"], r["direction"], f"{r['Microarray log2FC']:+.2f}", f"{r['Bulk log2FC']:+.2f}",
                        f"{r[f'{ct} log2FC']:+.2f}", "yes" if r[T2] else ""])
table(pd.DataFrame(gl_rows, columns=["Glial type", "Gene", "Direction", "Microarray log2FC", "Bulk log2FC",
                                     "Glial log2FC", "Tier 2"]),
      "Genes passing the main rule with a glial cell type instead of neurons.", [S5 / "step5_glial_<type>_main.csv"])

h3("6.7 Warning flags on Tier-1 genes")
cpmf = S5 / "step5_celltype_cpm.csv"
yg = t1m[t1m["Y chromosome"]]
gi_chr = pd.read_csv(GI, sep="\t", dtype=str, usecols=["Symbol", "chromosome"]).drop_duplicates("Symbol").set_index("Symbol")["chromosome"]
ul([f"<b>Possible stray RNA:</b> {n(t1m[AF].sum())} of {n(len(t1m))} main-rule genes are at least 10× more abundant in "
    f"a glial cell type than in either neuron type ({n((t1m[AF] & (t1m.direction == 'higher in AD')).sum())} of them "
    "‘higher in AD’). Their neuron ‘change’ may be stray glial RNA picked up during sample preparation (more glial "
    "activation in AD = more stray glial RNA). They are kept but flagged.",
    f"<b>Y-chromosome check (because of the GSE125583 contamination finding):</b> flagged genes: "
    + (", ".join(f"{s} (chromosome {gi_chr.get(s, '?')})" for s in yg["symbol"]) if len(yg) else "none")
    + ". These sit on the region shared by X and Y (both sexes carry them), so they are not affected by the Y-signal artefact."])
p(f"<span class='src'>Source: {html.escape(rel(F['tier1_main_neurons']))}, {html.escape(rel(cpmf))}, {html.escape(rel(GI))}</span>")

h3("6.8 Chance baseline: how many genes would pass if the datasets were unrelated?")
PERM, PNULL = S5 / "step5_permutation.csv", S5 / "step5_permutation_null.csv"
perm = pd.read_csv(PERM)
pnull = pd.read_csv(PNULL, index_col=0)
NP = len(pnull)
p(f"In each of {n(NP)} shuffles, the gene names were mixed up at random within each technology, and the same Tier "
  "rules were applied again. Results from the same dataset were shuffled together (microarray with its cell-mix-"
  "adjusted run, bulk with its adjusted run, excitatory with inhibitory neurons), so each dataset keeps its own "
  "structure and only the link between technologies is broken.")
pt_ = perm.copy()
pt_["expected by chance"] = [f"{m_:.1f} ± {s_:.1f}" for m_, s_ in zip(perm["expected by chance (mean)"], perm["SD"])]
pt_["p-value"] = [f"{pv_:.3f}" + (f" (none of the {n(NP)} shuffles reached it)" if k_ == 0 else f" ({k_} shuffles reached it)")
                  for pv_, k_ in zip(perm["p-value"], perm["permutations >= observed"])]
pt_ = pt_[["set", "observed", "expected by chance", "95th percentile", "max in 1,000 shuffles", "fold enrichment", "p-value"]]
pt_["95th percentile"] = pt_["95th percentile"].map(lambda v: f"{v:.0f}")
pt_["fold enrichment"] = pt_["fold enrichment"].map(lambda v: f"{v:.1f}×")
pt_["observed"] = pt_["observed"].map(n)
pt_ = pt_.rename(columns={"max in 1,000 shuffles": f"max in {n(NP)} shuffles", "expected by chance": "expected by chance (mean ± SD)"})
table(pt_, f"Tier 1 (main) has {perm.loc[0, 'fold enrichment']:.1f}× and Tier 2 {perm.loc[1, 'fold enrichment']:.1f}× more "
      "genes than expected if the technologies were unrelated. Some genes pass by chance alone (the ‘expected’ column), "
      f"so not every listed gene is a true finding: roughly {perm.loc[0, 'expected by chance (mean)'] / perm.loc[0, 'observed'] * 100:.0f}% "
      f"of Tier 1 and {perm.loc[1, 'expected by chance (mean)'] / perm.loc[1, 'observed'] * 100:.0f}% of Tier 2 could be chance "
      f"overlaps. {1 / (NP + 1):.3f} is the smallest p-value {n(NP)} shuffles can give.", [PERM, PNULL])
fig, axs = plt.subplots(1, 2, figsize=(16, 5.5))
for ax, (k_, o_) in zip(axs, zip(perm["set"], perm["observed"])):
    bw = max(1, int(np.ceil((pnull[k_].max() - pnull[k_].min()) / 20)))
    ax.hist(pnull[k_], bins=np.arange(pnull[k_].min(), pnull[k_].max() + bw + 1, bw), color="#8a8984",
            edgecolor="white", linewidth=0.6, label=f"{n(NP)} shuffles (chance)")
    ax.axvline(o_, color=ORANGE, lw=3, label=f"observed: {n(o_)}")
    ax.set_xlabel(f"number of genes passing {k_}"); ax.set_ylabel("number of shuffles"); ax.set_title(k_)
    ax.set_xlim(0, o_ * 1.1); ax.legend()
fig.tight_layout()
figure(fig, "step5_chance_baseline", "Grey bars: how many genes passed in each shuffled (unrelated) version of the "
       "data. Orange line: the real number. The real number is far to the right of every shuffle, so the overlap "
       "between technologies is much larger than chance.", [PNULL])

# =====================================================================================
# Exploratory machine learning
# =====================================================================================
h2("7. Exploratory machine learning (added on request; beyond the original plan)", "ml")
MLD = RES / "ML"
mlm = pd.read_csv(MLD / "ml_metrics.csv")
mls = pd.read_csv(MLD / "ml_settings.csv").set_index("item")["value"]
mlr = pd.read_csv(MLD / "ml_roc_curves.csv")
cgrid = [float(c) for c in str(mls["C grid"]).split(";")]
ul([f"<b>Question:</b> can a classifier trained on one bulk dataset tell AD from control in the other? Both directions "
    "were run (microarray → bulk RNA-seq, and bulk RNA-seq → microarray).",
    f"<b>Features:</b> the {n(int(mls['shared genes']))} genes measured in both datasets (matched by Ensembl ID). Each gene "
    "was z-scored within each dataset separately, so the two technologies are on the same scale.",
    f"<b>Model:</b> the top {mls['top-k genes']} genes were chosen from the training data only, inside each of the "
    f"{mls['CV folds']} cross-validation folds, then an L2 logistic regression was fitted (classes weighted equally). "
    f"The regularisation strength C was chosen by {mls['CV folds']}-fold cross-validation on the training dataset "
    f"(C from {min(cgrid):g} to {max(cgrid):g}). The test dataset was used only once, at the end.",
    "<b>No leakage:</b> the Tier 1/2 gene lists were NOT used, because they were built using both datasets.",
    "<b>Comparisons:</b> (1) baseline = the neuron marker score alone; (2) the same 50-gene model on cell-mix-adjusted "
    "features (each gene's neuron and astrocyte score effect removed within its dataset, marker genes dropped)."])
mt_ = pd.DataFrame({
    "Train → test": mlm["train"] + " → " + mlm["test"],
    "Model": mlm["model"],
    "chosen C": mlm["chosen C"].map(lambda v: f"{v:g}"),
    "CV AUROC (training)": mlm["CV AUROC on training data"].map(lambda v: f"{v:.2f}"),
    "Test AUROC (95% CI)": [f"{a:.2f} ({lo:.2f}–{hi:.2f})" for a, lo, hi in
                            zip(mlm["test AUROC"], mlm["test AUROC 95% CI low"], mlm["test AUROC 95% CI high"])],
    "Balanced accuracy": mlm["balanced accuracy"].map(lambda v: f"{v:.2f}"),
    "Sensitivity": mlm["sensitivity (AD correctly called)"].map(lambda v: f"{v:.2f}"),
    "Specificity": mlm["specificity (controls correctly called)"].map(lambda v: f"{v:.2f}"),
    "Confusion matrix: TN / FP / FN / TP": [f"{a} / {b} / {c} / {d}" for a, b, c, d in zip(mlm.TN, mlm.FP, mlm.FN, mlm.TP)]})


def ml_row(tr, mdl):
    return mlm[(mlm["train"] == tr) & (mlm["model"].str.startswith(mdl))].iloc[0]


sent = []
for tr, te in [("GSE132903", "GSE125583"), ("GSE125583", "GSE132903")]:
    a_, b_, c_ = ml_row(tr, "50-gene model"), ml_row(tr, "neuron"), ml_row(tr, "50-gene model, cell")
    overlap = not (a_["test AUROC 95% CI low"] > b_["test AUROC 95% CI high"] or b_["test AUROC 95% CI low"] > a_["test AUROC 95% CI high"])
    sent.append(f"{tr} → {te}: 50-gene model AUROC {a_['test AUROC']:.2f} vs neuron score alone {b_['test AUROC']:.2f}"
                f" ({'confidence intervals overlap, so no clear difference' if overlap else 'confidence intervals do not overlap'}); "
                f"cell-mix-adjusted model {c_['test AUROC']:.2f}.")
full_ = mlm[mlm["model"] == "50-gene model"]
drop_ = "; ".join(f"{r['train']}: {r['CV AUROC on training data']:.2f} → {r['test AUROC']:.2f}" for _, r in full_.iterrows())
table(mt_, "AUROC: 0.5 = coin toss, 1 = perfect. " + " ".join(sent) + " For the 50-gene model, AUROC inside the "
      f"training dataset (cross-validation) vs on the other dataset: {drop_}"
      + (", i.e. performance drops when moving to another technology. " if (full_["CV AUROC on training data"] > full_["test AUROC"]).all() else ". ")
      + "TN = controls called "
      "control, FP = controls called AD, FN = AD called control, TP = AD called AD (cut-off: predicted probability 0.5).",
      [MLD / "ml_metrics.csv", MLD / "ml_settings.csv"])
fig, axs = plt.subplots(1, 2, figsize=(16, 7))
MCOL = {"full": BLUE, "neuron": ORANGE, "adjusted": "#1baf7a"}
for ax, (tr, te) in zip(axs, [("GSE132903", "GSE125583"), ("GSE125583", "GSE132903")]):
    for kind, col in MCOL.items():
        d_ = mlr[(mlr["train"] == tr) & (mlr["model"] == kind)]
        lab = {"full": "50-gene model", "neuron": "neuron score only", "adjusted": "50-gene, cell-mix-adjusted"}[kind]
        auc_ = ml_row(tr, {"full": "50-gene model", "neuron": "neuron", "adjusted": "50-gene model, cell"}[kind])["test AUROC"]
        ax.plot(d_["fpr"], d_["tpr"], color=col, lw=2.5, label=f"{lab} (AUROC {auc_:.2f})")
    ax.plot([0, 1], [0, 1], color=INK2, ls="--", lw=1, label="coin toss (AUROC 0.50)")
    ax.set_xlabel("false-positive rate (controls wrongly called AD)"); ax.set_ylabel("true-positive rate (AD correctly called)")
    ax.set_title(f"Train {tr} → test {te}"); ax.legend(loc="lower right", fontsize=11); ax.set_aspect("equal")
fig.tight_layout()
ovl = []
for tr in ["GSE132903", "GSE125583"]:
    a_, b_ = ml_row(tr, "50-gene model"), ml_row(tr, "neuron")
    ovl.append(not (a_["test AUROC 95% CI low"] > b_["test AUROC 95% CI high"] or b_["test AUROC 95% CI low"] > a_["test AUROC 95% CI high"]))
figure(fig, "ml_roc", "ROC curves on the test dataset. A curve hugging the top-left corner is a good classifier; the "
       "dashed diagonal is guessing. "
       + ("In both directions the neuron score alone (orange) is about as good as the 50-gene model (blue; confidence "
          "intervals overlap), which suggests the classifiers mostly detect the loss of neuronal tissue. " if all(ovl) else
          "Compare the 50-gene model (blue) with the neuron score alone (orange); see the table for confidence intervals. ")
       + "Note the probability cut-off "
       "does not transfer well between technologies (see the sensitivity/specificity imbalance), which is why AUROC, "
       "which does not depend on a cut-off, is the fairer measure here.", [MLD / "ml_roc_curves.csv"])

# ---------------- Decisions ----------------
h2("8. Decisions log", "decisions")
dec = pd.DataFrame([
    ["Software", "Python only (venv on D:). limma via the ‘inmoose’ package, DESeq2 via ‘PyDESeq2’.", "R is not installed; both packages implement the same methods."],
    ["GSE132903 values", "Used as given (log2, already normalised); no re-normalisation.", "The authors already normalised; doing it twice would distort the data."],
    ["GSE132903 age", f"Three age groups (<80, 80–89, 90+) as a covariate.", f"{n_topcoded} ages are recorded only as “90+”; setting them to 90 would be wrong."],
    ["Probes → genes", f"Kept probes whose Entrez gene ID is still current at NCBI ({n(n_probe_current)} of {n(n_probes)}); one probe per gene (highest average expression) → {n(len(lim))} genes.",
     "Retired IDs can’t be matched across datasets; choosing by average expression doesn’t look at diagnosis, so it can’t bias the result."],
    ["Gene IDs", "Entrez → Ensembl using NCBI’s gene_info file.", "Ensembl IDs are needed to match genes across datasets later."],
    ["Cell-mix check", "Neuron score (SYT1, STXBP1, NEFM, SNAP25) and astrocyte score (GFAP, CD44, ALDH1L1, SLC1A3) as extra covariates; marker genes removed from the test.",
     "To see how much of the AD signal is just a change in cell mix. AQP4 was replaced because it isn’t in the microarray data."],
    ["GSE125583 donors", f"All donors except {', '.join(missing.index)} → {n(len(m2))}.", "That donor has no age or sex, which the model needs."],
    ["GSE125583 batch", f"No sequencing-batch label exists; used “also in GSE95587” ({n((~m2['new']).sum())} donors) as a proxy in a second run.",
     "Checked GEO, SRA run records and FASTQ read names: none record a batch."],
    ["GSE125583 subset check", f"Re-ran with only the {n(m2['new'].sum())} donors new to the series.", "Checks that donors shared with an older study don’t drive the result."],
    ["GSE125583 gene filter", f"Kept genes with ≥10 reads in at least as many samples as the smaller group.", "Genes with almost no reads can’t be tested reliably."],
    ["GSE125583 age", f"Age used as a number (oldest donor {m2['age'].max():.0f}; no “90+” top-coding).", "Here ages are exact, so a number is fine."],
    ["SEA-AD route", f"Downloaded {len(files)} pre-made pseudobulk files (~{tot/1e9:.1f} GB) instead of the much larger cell-level file.", "Same raw counts, already summed; saves disk space and time."],
    ["SEA-AD groups", f"AD = ADNC High; control = Not AD + Low; Intermediate excluded.", "Clear contrast between the groups (agreed choice)."],
    ["SEA-AD pseudobulk", "Summed raw UMI counts per donor × major cell type (MTG only); microglia = Micro-PVM subtypes; dropped donor × cell type samples with < 50 nuclei.", "The donor is the replicate; very small samples are too noisy."],
    ["SEA-AD batch term", "Share of each donor's nuclei from 10x Multiome libraries, as a covariate.", "Library kit (10x v3.1 vs Multiome) is the main technical factor and varies between donors."],
    ["Mitochondrial genes", "MT- and MTRNR2L genes removed from all datasets before Step 5.", "Higher in AD in every SEA-AD cell type at tiny levels; looks technical (your decision)."],
    ["Gene matching", "By Ensembl ID; genes without one or with a duplicated ID dropped; original FDRs kept.", "Ambiguous matches could pair the wrong genes; keeping original FDRs is slightly conservative."],
    ["Tier 1 rules", "Main: FDR < 0.05, same direction in microarray, bulk and SEA-AD neurons (excitatory OR inhibitory). Supporting: FDR < 0.05 in both bulk datasets + p < 0.05 same direction in neurons.", "Pre-declared; main is strict, supporting tolerates the lower power of snRNA-seq."],
    ["Tier 2 rule", "Tier-1 genes also FDR < 0.05, same direction, in both cell-mix-adjusted bulk runs.", "Separates changes inside cells from changes in the cell mix."],
    ["Glial cell types", "Evaluated separately with the same rules; not part of Tier 1.", "Much lower counts (power) and a different biological question."],
    ["Warning flags", "Stray-RNA and X/Y flags added to Tier-1 tables, not used as filters.", "Lets you see possible artefacts without changing the pre-declared rules."],
    ["Chance baseline", f"{n(NP)} shuffles of gene labels, one shuffle per technology (runs from the same dataset shuffled together).", "Shows how many Tier-1/2 genes would appear if the technologies were unrelated, while keeping each dataset's own structure."],
    ["Machine learning (exploratory)", "Top 50 genes chosen inside CV folds on training data only; per-dataset z-scores; L2 logistic regression, C by 5-fold CV; equal class weights; cut-off 0.5; Tier lists not used.", "Avoids leaking test information; added at your request, beyond the original plan."],
    ["Main vs sensitivity results", "Main results are the unadjusted models; cell-mix, batch-proxy and subset runs are sensitivity checks.", "Adjusting for neuron content removes real AD biology too, so it can’t be the main answer."],
], columns=["Topic", "Decision", "Reason"])
table(dec, "These are all the choices that affect the results so far, with the reason for each.", [SM1, MT, L1, PBD])

# ---------------- Limitations ----------------
h2("9. Limitations", "limitations")
no_ens = int(d2["all"].loc[d2["all"]["pvalue"].notna(), "ensembl"].isna().sum())
lim_dn = lim.sort_values("logFC").set_index("symbol")
ret = ann[ann["Entrez_Gene_ID"].notna() & ~ann["Entrez_Gene_ID"].isin(gi.index)]
ret_loc = ret["Symbol"].fillna("").str.match(r"^(LOC|FLJ|KIAA|HS\.|DKFZ|MGC)").mean() * 100
ul([f"<b>Cell mix:</b> both bulk datasets are dominated by how much neuronal tissue each sample has (PC1 vs neuron "
    f"score: r = {r_pc1_ns:+.2f} microarray, {r_ns2:+.2f} RNA-seq). In the microarray, {n(b_sig.sum())} → {n(a_sig.sum())} "
    "significant genes after adjusting for it. Bulk results partly reflect neuron loss, not changes inside cells.",
    f"<b>Very many ‘significant’ genes, small effects:</b> {n(c1['FDR < 0.05'])} microarray genes pass FDR < 0.05, but only "
    f"{n(c1['FDR < 0.05 and |log2FC| > 0.5'])} also change more than 1.4-fold.",
"<b>Partly circular markers:</b> some neuron-score genes are themselves among the largest microarray decreases "
    "(rank among all genes by how much lower in AD: "
    + ", ".join(f"{g} #{int((lim_dn.index == g).argmax()) + 1}" for g in NEURON) + f" of {n(len(lim))}).",
    "<b>No batch label for GSE125583</b>; only a weak proxy was available.",
    f"<b>Lost genes:</b> of {n(n_probes)} microarray probes, {n(n_probes - n_probe_entrez)} have no Entrez gene ID and "
    f"{n(n_probe_entrez - n_probe_current)} have a retired one; both were dropped ({ret_loc:.0f}% of the retired ones are "
    f"unnamed LOC/FLJ/KIAA-type entries). AQP4 is not in the microarray data ({aqp4_in_gpl} probes on the chip, {aqp4_in_matrix} in the uploaded data). "
    f"In GSE125583, {n(no_ens)} tested genes have no Ensembl ID and can’t be matched across datasets.",
    "<b>Different brain regions:</b> GSE125583 is fusiform gyrus; the other two are middle temporal gyrus.",
    f"<b>Unbalanced groups:</b> GSE125583 has {n(n_ad2)} AD vs {n(n_ct2)} controls.",
    "<b>Post-mortem effects:</b> the top RNA-seq genes (FOSB, EGR family) also react to the conditions around death.",
    "<b>Microarray age</b> is only in three groups, which loses some detail.",
    f"<b>Possible sample cross-contamination in GSE125583:</b> {len(odd)} female-labelled samples carry some Y-gene "
    f"signal ({', '.join(odd.index)}), which makes Y-chromosome genes look falsely changed. These genes should be "
    "ignored (or the samples reviewed). No Y-only gene reached Tier 1.",
    "<b>Mitochondrial genes removed:</b> MT- and MTRNR2L genes were excluded from all datasets because their AD "
    "difference in SEA-AD looks technical; any real mitochondrial change in AD is therefore not assessed here.",
    f"<b>Stray RNA in snRNA-seq:</b> {n(t1m[AF].sum())} Tier-1 genes are mainly made by glial cells; their ‘neuron’ "
    "change may come from stray glial RNA. Flagged, not removed.",
    f"<b>Low power in glial cell types:</b> median {ratio[['Astrocyte', 'Microglia', 'Oligodendrocyte', 'OPC']].min():.1f}–"
    f"{ratio[['Astrocyte', 'Microglia', 'Oligodendrocyte', 'OPC']].max():.1f} million counts per donor vs "
    f"{ratio['Excitatory']:.0f} million for excitatory neurons, so few glial genes reach significance.",
    "<b>Bulk vs single-cell agreement is weak</b> (Spearman r ≈ "
    f"{corr[(corr.A == 'Bulk') & corr.B.isin(CTS)]['Spearman r'].min():.2f}–{corr[(corr.A == 'Bulk') & corr.B.isin(CTS)]['Spearman r'].max():.2f}): "
    "bulk tissue mixes all cell types and reflects cell loss, so it is not expected to match one cell type closely.",
    "<b>Tier 2 cannot include the marker genes</b> (SYT1, STXBP1, NEFM, SNAP25, GFAP, CD44, ALDH1L1, SLC1A3), because "
    "they were removed from the adjusted runs.",
    f"<b>SEA-AD sample size:</b> {n_high} AD vs {n_notad + n_low} controls after excluding {n_int} Intermediate donors.",
    "<b>Different definitions of ‘AD’:</b> in the two bulk datasets (microarray and bulk RNA-seq) AD is the donor's "
    "diagnosis; in SEA-AD it is defined by brain pathology (ADNC High vs Not AD/Low). The groups overlap but are not identical.",
    "<b>Lenient neuron rule:</b> a gene passes the SEA-AD part of Tier 1 if it passes in excitatory OR inhibitory "
    "neurons, which gives it two chances. The chance baseline (6.8) uses the same rule, so its comparison is fair.",
    f"<b>Chance overlaps:</b> about {perm.loc[0, 'expected by chance (mean)']:.0f} Tier-1 and "
    f"{perm.loc[1, 'expected by chance (mean)']:.0f} Tier-2 genes are expected by chance alone, so individual genes in "
    "the lists are not all true findings.",
    "<b>Machine learning:</b> only two training/test datasets, from different brain regions and technologies; the "
    "per-dataset z-scores use the test dataset's own (unlabelled) mean and spread; the 0.5 cut-off does not transfer "
    "well between technologies; and the 50-gene model is not clearly better than the neuron score alone."])

# ---------------- Verify ----------------
h2("10. How to verify the key numbers (in Excel)", "verify")
hl = ["entrez"] + csv_header(L1)[1:]
H2 = csv_header(R2["all"])
HN = csv_header(R2["new"])
HM = csv_header(MT)
HA = csv_header(A1)
cl = lambda h, c: col_letter(h, c)
ver = pd.DataFrame([
    ["Microarray genes tested", n(c1["genes tested"]), rel(L1), f"=COUNT({cl(hl,'pvalue')}:{cl(hl,'pvalue')})"],
    ["Microarray FDR < 0.05", n(c1["FDR < 0.05"]), rel(L1), f'=COUNTIF({cl(hl,"padj")}:{cl(hl,"padj")},"<0.05")'],
    ["…of which higher in AD", n(c1["  of which higher in AD"]), rel(L1),
     f'=COUNTIFS({cl(hl,"padj")}:{cl(hl,"padj")},"<0.05",{cl(hl,"logFC")}:{cl(hl,"logFC")},">0")'],
    ["Microarray FDR < 0.05 after cell-mix adjustment", n(a_sig.sum()), rel(A1), f'=COUNTIF({cl(HA,"padj")}:{cl(HA,"padj")},"<0.05")'],
    ["GSE125583 AD donors used", n(n_ad2), rel(MT),
     f'=COUNTIFS({cl(HM,"group")}:{cl(HM,"group")},"AD",{cl(HM,"age")}:{cl(HM,"age")},"<>NA")'],
    ["GSE125583 control donors used", n(n_ct2), rel(MT),
     f'=COUNTIFS({cl(HM,"group")}:{cl(HM,"group")},"Control",{cl(HM,"age")}:{cl(HM,"age")},"<>NA")'],
    ["RNA-seq (all 288) genes tested", n(cc[LAB2["all"]]["genes tested"]), rel(R2["all"]), f"=COUNT({cl(H2,'pvalue')}:{cl(H2,'pvalue')})"],
    ["RNA-seq (all 288) FDR < 0.05", n(cc[LAB2["all"]]["FDR < 0.05"]), rel(R2["all"]), f'=COUNTIF({cl(H2,"padj")}:{cl(H2,"padj")},"<0.05")'],
    ["RNA-seq (199 new) FDR < 0.05", n(cc[LAB2["new"]]["FDR < 0.05"]), rel(R2["new"]), f'=COUNTIF({cl(HN,"padj")}:{cl(HN,"padj")},"<0.05")'],
    ["SEA-AD AD donors (ADNC High)", n(n_high), rel(SX), f'=COUNTIF(<column “{adnc_col}”>,"High")'],
    ["SEA-AD excitatory neurons FDR < 0.05", srows[0][2], rel(SRES["Excitatory"]),
     f'=COUNTIF({cl(csv_header(SRES["Excitatory"]), "padj")}:{cl(csv_header(SRES["Excitatory"]), "padj")},"<0.05")'],
    ["Tier 1 main genes", n(len(t1m)), rel(F["tier1_main_neurons"]), "=COUNTA(A:A)-1"],
    ["Tier 2 genes", n(len(t2g)), rel(F["tier1_main_neurons"]),
     f'=COUNTIF({cl(csv_header(F["tier1_main_neurons"]), T2)}:{cl(csv_header(F["tier1_main_neurons"]), T2)},TRUE)'],
    ["Tier 1 supporting genes", n(len(t1s)), rel(F["tier1_supporting_neurons"]), "=COUNTA(A:A)-1"],
    ["Microarray vs bulk Spearman r", f"{corr.iloc[0]['Spearman r']:.3f}", rel(F["correlations"]), "read row 2, column ‘Spearman r’"],
    ["Tier 1 expected by chance", f"{perm.loc[0, 'expected by chance (mean)']:.1f}", rel(PNULL),
     f"=AVERAGE({cl(csv_header(PNULL), 'Tier 1 main')}:{cl(csv_header(PNULL), 'Tier 1 main')})"],
    ["Tier 2 expected by chance", f"{perm.loc[1, 'expected by chance (mean)']:.1f}", rel(PNULL),
     f"=AVERAGE({cl(csv_header(PNULL), 'Tier 2')}:{cl(csv_header(PNULL), 'Tier 2')})"],
    ["ML test AUROC, microarray → bulk (50 genes)", f"{ml_row('GSE132903', '50-gene model')['test AUROC']:.2f}",
     rel(MLD / "ml_metrics.csv"), "row 2, column ‘test AUROC’"],
], columns=["Number", "Value in this report", "File", "Excel check (open the CSV, type in an empty cell)"])
table(ver, "Open the file in Excel and type the formula in any empty cell; it should give the same number. "
      "(Column letters were read from each file’s header row.)", [L1, A1, MT, R2["all"], R2["new"], SX, SRES["Excitatory"], F["tier1_main_neurons"]])

# ---------------- Pending ----------------
h2("11. What's still pending", "pending")
ul(["<b>Discussion section:</b> waiting for your text; each number in it will be checked against the result files.",
    "<b>Open decisions:</b> whether to drop the stray-RNA-flagged genes from the final list; whether to review or "
    "exclude the 3 GSE125583 samples with Y-gene signal.",
    "<b>Future work:</b> more training/test datasets for the classifier; methods that correct snRNA-seq for stray RNA."])

# ---------------- Glossary ----------------
h2("12. Glossary", "glossary")
gl = [("AD / control", "Alzheimer's disease donors / donors without AD."),
      ("ADNC", "‘AD neuropathologic change’: a score from examining the brain after death (Not AD, Low, Intermediate, High)."),
      ("Gene expression", "How strongly a gene is switched on (how much RNA it makes)."),
      ("Microarray", "Older technology: RNA sticks to fixed DNA probes on a chip; brightness = expression."),
      ("Bulk RNA-seq", "Sequencing all RNA from a piece of tissue; counts reads per gene. Mixes all cell types together."),
      ("snRNA-seq", "Single-nucleus RNA-seq: measures RNA in individual cell nuclei, so cell types can be separated."),
      ("Raw counts", "The number of sequencing reads (or UMIs) assigned to each gene, before any scaling."),
      ("Pseudobulk", "Adding up the counts of all nuclei of one cell type from one donor, so the donor (not the cell) is the unit."),
      ("log2 fold change (log2FC)", "Size and direction of the change: +1 = twice as high in AD, −1 = half, 0.5 ≈ 1.4×."),
      ("p-value", "How surprising the observed difference would be if AD truly had no effect. Small = strong evidence."),
      ("FDR (BH-adjusted p)", "Benjamini–Hochberg correction for testing ~20,000 genes at once. FDR < 0.05 = we expect at most 5% of the genes we call significant to be false alarms."),
      ("limma", "Statistical method for microarrays: a t-test per gene that borrows information across genes to be more stable."),
      ("DESeq2", "Statistical method for count data (RNA-seq). Corrects for sequencing depth and models count noise (negative binomial)."),
      ("Covariate", "An extra variable in the model (e.g. age, sex) whose effect is removed before judging the AD effect."),
      ("Batch effect", "Unwanted technical differences between groups of samples processed at different times or ways."),
      ("PCA / PC1, PC2", "Principal component analysis: summarises thousands of genes into a few axes capturing the biggest differences between samples."),
      ("Neuron / astrocyte marker score", "Average (standardised) expression of genes typical of neurons / astrocytes; a rough measure of how much of each cell type a sample contains."),
      ("Cell mix (composition)", "The proportions of cell types in a tissue sample. AD brains lose neurons, which changes bulk results."),
      ("Volcano plot", "Plot of effect size (x) against evidence strength (y) for every gene."),
      ("p-value histogram", "Bar chart of all genes' p-values; flat = nothing going on, left peak = real differences."),
      ("Entrez / Ensembl ID", "Two standard gene ID systems; we match datasets on Ensembl IDs."),
      ("Top-coded age", "Ages above a limit recorded only as ‘90+’ to protect privacy."),
      ("UMI", "Unique molecular identifier: in snRNA-seq each counted RNA molecule; UMI counts are the raw counts."),
      ("Nucleus / nuclei", "snRNA-seq measures RNA inside cell nuclei isolated from frozen brain."),
      ("Multiome", "A 10x kit that measures RNA and chromatin from the same nucleus; a different library kit = possible batch effect."),
      ("Stray (ambient) RNA", "RNA floating in the sample that gets captured with the wrong nuclei, e.g. astrocyte RNA showing up in neuron samples."),
      ("Statistical power", "The chance of detecting a real change. More donors and more counts = more power."),
      ("Spearman correlation", "Agreement in the ORDER of values (rank), from −1 to 1; robust to extreme values."),
      ("Tier 1 / 2 / 3", "Our pre-declared levels of reproducibility (section 6.1)."),
      ("Permutation (shuffle) test", "Repeat the analysis many times on data with the labels mixed up at random, to see what chance alone produces."),
      ("Cross-validation (CV)", "Split the training data into 5 parts; train on 4, test on the 5th, rotate. Used to choose settings without touching the test dataset."),
      ("Logistic regression (L2)", "A simple classifier that gives each gene a weight; L2 regularisation shrinks the weights to avoid over-fitting (strength set by C)."),
      ("Data leakage", "Accidentally letting information from the test data into training, which makes results look better than they are."),
      ("AUROC", "Area under the ROC curve: the chance that a random AD sample gets a higher AD score than a random control. 0.5 = guessing, 1 = perfect."),
      ("Sensitivity / specificity", "Share of AD samples correctly called AD / share of controls correctly called control."),
      ("Balanced accuracy", "Average of sensitivity and specificity; fair when the groups have different sizes."),
      ("Confusion matrix", "The four counts TN, FP, FN, TP: controls called control, controls called AD, AD called control, AD called AD."),
      ("Pseudoautosomal region", "Small stretches shared by the X and Y chromosomes, present in both sexes."),
      ("Size factors / library size", "Library size = total reads per sample; DESeq2's size factors correct for it.")]
table(pd.DataFrame(gl, columns=["Term", "Meaning"]), "Plain-language definitions of terms used in this report.", [Path(__file__)])

# =====================================================================================
# Assemble HTML
# =====================================================================================
css = """
:root{--bg:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--line:#e3e2dd;--accent:#2a78d6;--soft:#f3f2ee}
body{background:var(--bg);color:var(--ink);font:16px/1.6 -apple-system,Segoe UI,Roboto,Arial,sans-serif;margin:0}
main{max-width:1100px;margin:0 auto;padding:24px 16px 80px}
h1{font-size:30px;margin:8px 0 4px} h2{font-size:24px;margin-top:48px;border-bottom:2px solid var(--line);padding-bottom:6px}
h3{font-size:19px;margin-top:30px}
nav{background:var(--soft);border-radius:8px;padding:12px 18px;margin:16px 0} nav a{color:var(--accent);text-decoration:none}
nav ol{margin:4px 0;padding-left:22px}
.tbl{overflow-x:auto} table{border-collapse:collapse;font-size:14.5px;margin:10px 0;min-width:50%}
th,td{border-bottom:1px solid var(--line);padding:6px 10px;text-align:left;vertical-align:top}
th{background:var(--soft);font-weight:600}
figure{margin:18px 0} img{max-width:100%;height:auto;border:1px solid var(--line);border-radius:6px;background:#fff}
figcaption{font-size:15px;color:var(--ink);margin-top:6px}
.means{background:#eef5fd;border-left:4px solid var(--accent);padding:8px 12px;border-radius:4px}
.src{font-size:12.5px;color:var(--ink2);margin-top:2px;font-family:Consolas,monospace}
"""
nav = "<nav><b>Contents</b><ol>" + "".join(f'<li><a href="#{a}">{html.escape(t[3:] if t[1] == "." else t)}</a></li>' for t, a in toc) + "</ol></nav>"
doc = (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
       f"<title>DH607 Project Report</title><style>{css}</style></head><body><main>"
       f"<h1>DH607: Cross-technology reproducibility of Alzheimer's disease gene expression</h1>"
       f"<p class='src'>Self-contained report generated from saved results. Figures: {len(figs_made)}.</p>"
       f"{nav}{''.join(parts)}</main></body></html>")
OUT.write_text(doc, encoding="utf-8")
print(f"Wrote {OUT} ({OUT.stat().st_size/1e6:.1f} MB) with {len(figs_made)} figures: {figs_made}")
print(f"PCA reproduction check (|r| with saved PCs): GSE132903 {pc1_match}, GSE125583 {pc2_match}")
