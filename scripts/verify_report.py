"""Independent check of PROJECT_REPORT.html: recount key numbers with the plain csv module (no pandas, no shared code)
and confirm each appears in the report; confirm every embedded figure decodes to a valid PNG of sensible size."""
import base64
import csv
import gzip
import io
import re
from pathlib import Path

from PIL import Image

ROOT = Path(r"D:\DH607_project")
R = ROOT / "results"
doc = (R / "PROJECT_REPORT.html").read_text(encoding="utf-8")
text = re.sub(r"<[^>]+>", " ", re.sub(r'src="data:image/png;base64,[^"]+"', "", doc))


def rows(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", newline="") as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


checks = []
lim = rows(R / "GSE132903" / "GSE132903_limma_AD_vs_Control.csv")
q = [fnum(r["padj"]) for r in lim]
checks += [("GSE132903 genes tested", len(lim)),
           ("GSE132903 FDR<0.05", sum(v < 0.05 for v in q)),
           ("GSE132903 FDR<0.05 up", sum(fnum(r["padj"]) < 0.05 and fnum(r["logFC"]) > 0 for r in lim)),
           ("GSE132903 FDR<0.01", sum(v < 0.01 for v in q)),
           ("GSE132903 FDR<0.05 & |lfc|>0.5", sum(fnum(r["padj"]) < 0.05 and abs(fnum(r["logFC"])) > 0.5 for r in lim))]
adj = rows(R / "GSE132903" / "GSE132903_limma_AD_vs_Control_cellscore_adjusted.csv")
checks.append(("GSE132903 adjusted FDR<0.05", sum(fnum(r["padj"]) < 0.05 for r in adj)))
for tag, fn in [("all288", "GSE125583_DESeq2_AD_vs_Control_all288.csv"),
                ("batchproxy", "GSE125583_DESeq2_AD_vs_Control_all288_batchproxy.csv"),
                ("new", "GSE125583_DESeq2_AD_vs_Control_new_donors_only.csv")]:
    d = rows(R / "GSE125583" / fn)
    qq = [fnum(r["padj"]) for r in d]
    checks += [(f"GSE125583 {tag} tested", sum(fnum(r["pvalue"]) is not None for r in d)),
               (f"GSE125583 {tag} FDR<0.05", sum(v is not None and v < 0.05 for v in qq)),
               (f"GSE125583 {tag} FDR<0.05 down", sum(fnum(r["padj"]) is not None and fnum(r["padj"]) < 0.05
                                                     and fnum(r["log2FoldChange"]) < 0 for r in d))]
meta = rows(ROOT / "data" / "GSE125583" / "GSE125583_sample_metadata_tidy.csv")
used = [r for r in meta if r["age"] not in ("", "NA") and r["Sex"] in ("F", "M")]
checks += [("GSE125583 AD used", sum(r["group"] == "AD" for r in used)),
           ("GSE125583 Control used", sum(r["group"] == "Control" for r in used))]
sx = rows(ROOT / "data" / "SEA-AD" / "seaad_donor_metadata_with_group.csv")
col = "Overall AD neuropathological Change"
checks += [("SEA-AD donors", len(sx)), ("SEA-AD High", sum(r[col] == "High" for r in sx)),
           ("SEA-AD Intermediate", sum(r[col] == "Intermediate" for r in sx))]
nfiles = len(list((ROOT / "data" / "SEA-AD" / "pseudobulk").glob("SEAAD_*.h5ad")))
checks.append(("SEA-AD pseudobulk files", nfiles))

# Step 4 / Step 5
exc = rows(R / "SEA-AD" / "SEAAD_Excitatory_DESeq2_AD_vs_Control.csv")
checks.append(("SEA-AD excitatory FDR<0.05", sum(fnum(r["padj"]) is not None and fnum(r["padj"]) < 0.05 for r in exc)))
mic = rows(R / "SEA-AD" / "SEAAD_Microglia_DESeq2_AD_vs_Control.csv")
checks.append(("SEA-AD microglia FDR<0.05", sum(fnum(r["padj"]) is not None and fnum(r["padj"]) < 0.05 for r in mic)))
t1 = rows(R / "Step5" / "step5_tier1_main_neurons.csv")
t2col = "Tier 2 (survives cell-mix adjustment in both bulk datasets)"
checks += [("Tier 1 main genes", len(t1)), ("Tier 2 genes", sum(r[t2col] == "True" for r in t1)),
           ("Tier 1 supporting genes", len(rows(R / "Step5" / "step5_tier1_supporting_neurons.csv"))),
           ("Stray-RNA flagged Tier 1", sum(r["possible stray RNA (>=10x higher in a glial type)"] == "True" for r in t1))]
for ct in ["Astrocyte", "Microglia", "Oligodendrocyte", "OPC"]:
    checks.append((f"Glial main-rule genes {ct}", len(rows(R / "Step5" / f"step5_glial_{ct}_main.csv"))))

# chance baseline + ML (recomputed from the saved files without pandas)
pnull = rows(R / "Step5" / "step5_permutation_null.csv")
checks_txt = [("Tier 1 expected by chance", f"{sum(int(r['Tier 1 main']) for r in pnull) / len(pnull):.1f}"),
              ("Tier 2 expected by chance", f"{sum(int(r['Tier 2']) for r in pnull) / len(pnull):.1f}")]
for r in rows(R / "ML" / "ml_metrics.csv"):
    checks_txt.append((f"ML AUROC {r['train']}->{r['test']} {r['model'][:22]}", f"{float(r['test AUROC']):.2f}"))
    checks_txt.append((f"ML confusion {r['train']}->{r['test']} {r['model'][:18]}", f"{r['TN']} / {r['FP']} / {r['FN']} / {r['TP']}"))

bad = 0
for name, s in checks_txt:
    ok = s in text
    bad += not ok
    print(f"[{'ok' if ok else 'MISSING'}] {name:52s} {s}")
for name, v in checks:
    s = f"{v:,}"
    ok = re.search(rf"(?<![\d,]){re.escape(s)}(?![\d,])", text) is not None
    bad += not ok
    print(f"[{'ok' if ok else 'MISSING'}] {name:38s} {s}")

imgs = re.findall(r'src="data:image/png;base64,([^"]+)"', doc)
for i, b in enumerate(imgs):
    im = Image.open(io.BytesIO(base64.b64decode(b)))
    im.verify()
    im = Image.open(io.BytesIO(base64.b64decode(b)))
    print(f"[img {i+1}] {im.format} {im.size[0]}x{im.size[1]}")
    bad += not (im.format == "PNG" and min(im.size) > 300)
pngs = sorted((R / "figures").glob("*.png"))
print(f"\nEmbedded images: {len(imgs)} | PNG files in results\\figures: {len(pngs)} | problems: {bad}")
