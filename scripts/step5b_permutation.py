"""Step 5b: chance baseline for Tier 1 (main rule) and Tier 2.
Null hypothesis: the three technologies are unrelated. In each of 1,000 permutations, the gene labels are shuffled
independently within each technology. Results from the same dataset are shuffled TOGETHER (one permutation per
technology), so their internal relationship is kept:
  microarray = Microarray + Microarray_adj ; bulk = Bulk + Bulk_adj ; SEA-AD neurons = Excitatory + Inhibitory.
Input: results\\Step5\\step5_merged.csv (MT genes already removed). Outputs: results\\Step5\\step5_permutation*.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

S5 = Path(r"D:\DH607_project\results\Step5")
N_PERM, SEED = 1000, 20261124
M = pd.read_csv(S5 / "step5_merged.csv", index_col=0)
GROUPS = {"microarray": ["Microarray", "Microarray_adj"], "bulk": ["Bulk", "Bulk_adj"],
          "SEA-AD neurons": ["Excitatory", "Inhibitory"]}


def count(V):
    with np.errstate(invalid="ignore"):
        f = lambda d: V[f"{d}_padj"] < 0.05
        sb = np.sign(V["Bulk_lfc"])
        same = lambda d: np.sign(V[f"{d}_lfc"]) == sb
        base = f("Microarray") & same("Microarray") & f("Bulk")
        t1 = base & ((f("Excitatory") & same("Excitatory")) | (f("Inhibitory") & same("Inhibitory")))
        t2 = t1 & f("Microarray_adj") & same("Microarray_adj") & f("Bulk_adj") & same("Bulk_adj")
    return int(t1.sum()), int(t2.sum())


blocks = {}
for g, dss in GROUPS.items():
    cc = [f"{d}_{x}" for d in dss for x in ("lfc", "padj")]
    B = M[cc].to_numpy(float)
    idx = np.where(~np.isnan(B).all(axis=1))[0]          # genes measured in this technology
    blocks[g] = (cc, B, idx)

V0 = {c: M[c].to_numpy(float) for c in M.columns if c.endswith(("_lfc", "_padj"))}
obs = count(V0)
ts = pd.read_csv(S5 / "step5_tier_summary.csv")
assert obs == (int(ts.loc[0, "genes"]), int(ts.loc[0, "Tier 2"])), f"observed {obs} differs from step5_tier_summary"

rng = np.random.default_rng(SEED)
null = []
for i in range(N_PERM):
    V = dict(V0)
    for g, (cc, B, idx) in blocks.items():
        P = B.copy()
        P[idx] = B[rng.permutation(idx)]                   # shuffle which gene is which, within this technology
        for j, c in enumerate(cc):
            V[c] = P[:, j]
    null.append(count(V))
null = pd.DataFrame(null, columns=["Tier 1 main", "Tier 2"])
null.index.name = "permutation"
null.to_csv(S5 / "step5_permutation_null.csv")

rows = []
for k, o in zip(null.columns, obs):
    x = null[k]
    rows.append({"set": k, "observed": o, "expected by chance (mean)": x.mean(), "SD": x.std(),
                 "95th percentile": x.quantile(0.95), "max in 1,000 shuffles": int(x.max()),
                 "fold enrichment": o / x.mean() if x.mean() > 0 else np.inf,
                 "permutations >= observed": int((x >= o).sum()),
                 "p-value": (1 + (x >= o).sum()) / (1 + N_PERM)})
res = pd.DataFrame(rows)
res.to_csv(S5 / "step5_permutation.csv", index=False)
print(f"{N_PERM} permutations, seed {SEED}; genes per technology:",
      {g: len(b[2]) for g, b in blocks.items()})
print(res.round(3).to_string(index=False))
