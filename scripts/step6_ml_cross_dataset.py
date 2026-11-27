"""Step 6 (exploratory, added by user request; beyond the original plan): cross-dataset AD classifier.

Directions: train GSE132903 (microarray) -> test GSE125583 (bulk RNA-seq), and the reverse.
Features: genes present in both datasets (matched by unique Ensembl ID; bulk genes = those passing the DESeq2
expression filter). Each gene is z-scored WITHIN each dataset separately (label-free).
Model: top-50 genes chosen by F-test (= t-test for two groups) on training data only, INSIDE each CV fold
(SelectKBest inside the pipeline), then L2 logistic regression (class_weight='balanced'); regularisation strength C
chosen by 5-fold stratified CV (AUROC) on the training dataset only. The test dataset is used once, at the end.
Tier 1/2 lists are NOT used (they were built with the test data).
Compared models: (1) 50-gene model; (2) baseline = neuron marker score only (SYT1, STXBP1, NEFM, SNAP25);
(3) 50-gene model on cell-mix-adjusted features (each gene's z-score regressed on neuron + astrocyte scores within
its dataset, residuals re-z-scored; the 8 marker genes removed).
Outputs: results\\ML\\*.csv
"""
import gzip
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

ROOT = Path(r"D:\DH607_project")
OUT = ROOT / "results" / "ML"
OUT.mkdir(parents=True, exist_ok=True)
SEED, K, N_BOOT = 0, 50, 2000
CS = np.logspace(-4, 2, 13)
NEURON = ["SYT1", "STXBP1", "NEFM", "SNAP25"]
ASTRO = ["GFAP", "CD44", "ALDH1L1", "SLC1A3"]

# ---------------- microarray: gene-level matrix (same probe choice as limma) + labels ----------------
SM = ROOT / "data" / "GSE132903" / "GSE132903_series_matrix.txt.gz"
rows = {}
with gzip.open(SM, "rt") as f:
    for line in f:
        if line.startswith("!Sample_geo_accession"):
            rows["gsm"] = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
        elif line.startswith("!Sample_characteristics_ch1"):
            vals = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            rows[vals[0].split(":", 1)[0].strip()] = [v.split(":", 1)[1].strip() for v in vals]
m1 = pd.DataFrame(rows).set_index("gsm")
y1 = (m1["diagnosis"].str.upper() == "AD").astype(int)
lim = pd.read_csv(ROOT / "results" / "GSE132903" / "GSE132903_limma_AD_vs_Control.csv")
expr = pd.read_csv(SM, sep="\t", comment="!", index_col=0)[m1.index]
X1 = expr.loc[lim["probe"]].T
X1.columns = lim["entrez"].astype(str).values
sym1 = dict(zip(lim["entrez"].astype(str), lim["symbol"]))
ens1 = lim.set_index(lim["entrez"].astype(str))["ensembl"]

# ---------------- bulk: log2 CPM of genes passing the DESeq2 filter + labels ----------------
meta2 = pd.read_csv(ROOT / "data" / "GSE125583" / "GSE125583_sample_metadata_tidy.csv", keep_default_na=False).set_index("gsm")
cnt = pd.read_csv(ROOT / "results" / "GSE125583" / "GSE125583_raw_counts_288.csv.gz", index_col=0)
cnt.index = cnt.index.astype(str)
y2 = (meta2.loc[cnt.columns, "group"] == "AD").astype(int)
res2 = pd.read_csv(ROOT / "results" / "GSE125583" / "GSE125583_DESeq2_AD_vs_Control_all288.csv", dtype={"entrez": str})
X2 = np.log2(cnt / cnt.sum() * 1e6 + 1).loc[res2["entrez"]].T
sym2 = dict(zip(res2["entrez"], res2["symbol"]))
ens2 = res2.set_index("entrez")["ensembl"]


def by_ensembl(X, ens):
    e = ens.reindex(X.columns)
    keep = e.notna() & ~e.duplicated(keep=False)
    Z = X.loc[:, keep.values]
    Z.columns = e[keep].values
    return Z


E1, E2 = by_ensembl(X1, ens1), by_ensembl(X2, ens2)
shared = sorted(set(E1.columns) & set(E2.columns))
ens_sym = {**{ens1[k]: v for k, v in sym1.items() if pd.notna(ens1.get(k))},
           **{ens2[k]: v for k, v in sym2.items() if pd.notna(ens2.get(k))}}
sym_ens = {v: k for k, v in ens_sym.items()}
print(f"Microarray {E1.shape}, bulk {E2.shape}, shared genes: {len(shared)}")
z = lambda X: (X - X.mean()) / X.std(ddof=0)
Z1, Z2 = z(E1[shared]), z(E2[shared])


def score(Zfull, genes):
    return Zfull[[sym_ens[g] for g in genes]].mean(axis=1)


# marker scores computed from each dataset's own z-scored data (all four neuron markers are shared genes)
assert all(sym_ens.get(g) in shared for g in NEURON + ASTRO)
ns1, ns2 = score(Z1, NEURON), score(Z2, NEURON)
as1, as2 = score(Z1, ASTRO), score(Z2, ASTRO)


def residualise(Z, ns, as_):
    A = np.column_stack([np.ones(len(Z)), ns.values, as_.values])
    beta, *_ = np.linalg.lstsq(A, Z.values, rcond=None)
    R = pd.DataFrame(Z.values - A @ beta, index=Z.index, columns=Z.columns)
    R = R.drop(columns=[sym_ens[g] for g in NEURON + ASTRO])
    return z(R)


R1, R2 = residualise(Z1, ns1, as1), residualise(Z2, ns2, as2)
DATA = {"GSE132903": {"y": y1, "full": Z1, "neuron": ns1.to_frame("neuron_score"), "adjusted": R1},
        "GSE125583": {"y": y2, "full": Z2, "neuron": ns2.to_frame("neuron_score"), "adjusted": R2}}


def fit_eval(train, test, kind):
    Xtr, ytr = DATA[train][kind], DATA[train]["y"].loc[DATA[train][kind].index]
    Xte, yte = DATA[test][kind], DATA[test]["y"].loc[DATA[test][kind].index]
    steps = ([("select", SelectKBest(f_classif, k=K))] if kind != "neuron" else []) + \
            [("lr", LogisticRegression(l1_ratio=0.0, class_weight="balanced", max_iter=10000))]
    gs = GridSearchCV(Pipeline(steps), {"lr__C": CS}, scoring="roc_auc", refit=True,
                      cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    gs.fit(Xtr.values, ytr.values)
    p = gs.predict_proba(Xte.values)[:, 1]
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(yte, pred, labels=[0, 1]).ravel()
    rng = np.random.default_rng(SEED)
    boots = []
    yv = yte.values
    for _ in range(N_BOOT):
        i = rng.integers(0, len(yv), len(yv))
        if yv[i].min() != yv[i].max():
            boots.append(roc_auc_score(yv[i], p[i]))
    est = gs.best_estimator_
    if kind != "neuron":
        cols = Xtr.columns[est.named_steps["select"].get_support()]
        coef = est.named_steps["lr"].coef_[0]
        genes = pd.DataFrame({"ensembl": cols, "symbol": [ens_sym.get(c) for c in cols], "coefficient": coef})
        genes.sort_values("coefficient", key=abs, ascending=False).to_csv(
            OUT / f"ml_selected_genes_{train}_to_{test}_{kind}.csv", index=False)
    fpr, tpr, _ = roc_curve(yte, p)
    roc = pd.DataFrame({"train": train, "test": test, "model": kind, "fpr": fpr, "tpr": tpr})
    preds = pd.DataFrame({"sample": Xte.index, "train": train, "test": test, "model": kind, "true_AD": yte.values,
                          "prob_AD": p, "pred_AD": pred})
    return {"train": train, "test": test, "model": kind, "n features available": Xtr.shape[1],
            "n train (AD/ctrl)": f"{int(ytr.sum())}/{int((1 - ytr).sum())}", "n test (AD/ctrl)": f"{int(yte.sum())}/{int((1 - yte).sum())}",
            "chosen C": gs.best_params_["lr__C"], "CV AUROC on training data": gs.best_score_,
            "test AUROC": roc_auc_score(yte, p), "test AUROC 95% CI low": np.percentile(boots, 2.5),
            "test AUROC 95% CI high": np.percentile(boots, 97.5), "balanced accuracy": balanced_accuracy_score(yte, pred),
            "sensitivity (AD correctly called)": tp / (tp + fn), "specificity (controls correctly called)": tn / (tn + fp),
            "TN": tn, "FP": fp, "FN": fn, "TP": tp}, roc, preds


metrics, rocs, preds = [], [], []
for train, test in [("GSE132903", "GSE125583"), ("GSE125583", "GSE132903")]:
    for kind in ["full", "neuron", "adjusted"]:
        m, r, pr = fit_eval(train, test, kind)
        metrics.append(m); rocs.append(r); preds.append(pr)
met = pd.DataFrame(metrics)
met["model"] = met["model"].map({"full": "50-gene model", "neuron": "neuron score only (baseline)",
                                 "adjusted": "50-gene model, cell-mix-adjusted features"})
met.to_csv(OUT / "ml_metrics.csv", index=False)
pd.concat(rocs).to_csv(OUT / "ml_roc_curves.csv", index=False)
pd.concat(preds).to_csv(OUT / "ml_test_predictions.csv", index=False)
pd.DataFrame({"item": ["shared genes", "top-k genes", "C grid", "CV folds", "seed", "bootstrap resamples"],
              "value": [len(shared), K, ";".join(f"{c:g}" for c in CS), 5, SEED, N_BOOT]}).to_csv(OUT / "ml_settings.csv", index=False)
pd.set_option("display.width", 250)
print(met.drop(columns=["n features available"]).round(3).to_string(index=False))
