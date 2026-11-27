# DH607: Cross-technology reproducibility of Alzheimer's disease gene expression

Course project (DH607, IIT Bombay) comparing Alzheimer's-vs-control gene expression
signals across three technologies — microarray, bulk RNA-seq, and single-nucleus
RNA-seq — and checking which genes show up consistently across all three.

Full write-up with all numbers, figures, and interpretation: **[`results/PROJECT_REPORT.html`](results/PROJECT_REPORT.html)**
(download/clone the repo and open it in a browser).

## Datasets
- **Microarray** — GSE132903 (Illumina HT-12 v4, GPL10558), middle temporal gyrus
- **Bulk RNA-seq** — GSE125583, fusiform gyrus
- **snRNA-seq** — SEA-AD (Allen Institute), middle temporal gyrus, as donor-level pseudobulk

Exact accessions, sample counts, and the reasoning for each choice are in [`CLAUDE.md`](CLAUDE.md).

**Raw data is not included in this repo** — it totals several GB (some single files
exceed GitHub's 100 MB limit) and is already public on GEO/SEA-AD. `CLAUDE.md` and
`scripts/step1_*` / `step2a_*` / `step3a_*` / `step4a_*` show how to re-download it.

## What's in this repo
| Folder | Contents |
|---|---|
| `scripts/` | All analysis code, in the order it was run (`step1_...` through `step6_...`) |
| `results/` | DGE result tables (CSV), figures (PNG), and the full report (`PROJECT_REPORT.html`) |
| `CLAUDE.md` | Project brief: datasets, methods, and working rules used throughout |
| `DH607_AD_CrossTechnology_Project_Handover.md` | Original background document |

## Method, in brief
1. **Microarray (GSE132903):** limma, AD vs control, adjusted for age and sex.
2. **Bulk RNA-seq (GSE125583):** PyDESeq2 on raw counts, design `~ age + sex + diagnosis`.
3. **snRNA-seq (SEA-AD):** raw UMI counts summed per donor × major cell type
   (pseudobulk), then PyDESeq2 per cell type.
4. **Cross-technology comparison:** genes matched by Ensembl ID; a gene counts as
   reproducible if it is significant (FDR < 0.05) in one dataset and shows the same
   direction of change (p < 0.05) in at least one dataset from a *different*
   technology, checked against a permutation-based chance baseline.

See `results/PROJECT_REPORT.html` for full numbers, caveats, and limitations.
