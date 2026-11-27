"""Step 1b: what files does GSE125583 really provide? (HEAD requests only, no big downloads)"""
import gzip
import requests

H = {"User-Agent": "Mozilla/5.0"}
MATRIX = r"D:\DH607_project\data\GSE125583\GSE125583_series_matrix.txt.gz"

gsms = []
with gzip.open(MATRIX, "rt") as f:
    for line in f:
        if line.startswith("!Sample_geo_accession"):
            gsms = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            break
print("First sample:", gsms[0])

r = requests.get(
    f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gsms[0]}&targ=self&form=text&view=brief",
    headers=H, timeout=60).text
for line in r.splitlines():
    if any(k in line for k in ["supplementary", "data_processing", "extract_protocol", "relation"]):
        print("  ", line[:400])

# Size of the RAW tar bundle
h = requests.head("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE125nnn/GSE125583/suppl/GSE125583_RAW.tar",
                  headers=H, timeout=60)
print("\nGSE125583_RAW.tar:", h.status_code, f"{int(h.headers.get('Content-Length', 0))/1e6:.1f} MB")

# NCBI re-processes many human RNA-seq series and publishes a raw integer count matrix
for name in ["GSE125583_raw_counts_GRCh38.p13_NCBI.tsv.gz", "Human.GRCh38.p13.annot.tsv.gz"]:
    u = f"https://www.ncbi.nlm.nih.gov/geo/download/?type=rnaseq_counts&acc=GSE125583&format=file&file={name}"
    h = requests.get(u, headers=H, timeout=60, stream=True)
    first = next(h.iter_content(200), b"")
    print(f"\n{name}: status {h.status_code}, type {h.headers.get('Content-Type')}, "
          f"size {h.headers.get('Content-Length')}, gzip={first[:2] == b'\x1f\x8b'}")
    h.close()
