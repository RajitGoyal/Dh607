"""Test: can we read flowcell/lane from FASTQ read names by fetching only the first bytes from ENA?"""
import gzip, zlib, requests
r = requests.get("https://www.ebi.ac.uk/ena/portal/api/filereport",
                 params={"accession": "SRP181886", "result": "read_run", "fields": "run_accession,fastq_ftp"}, timeout=120)
rows = [l.split("\t") for l in r.text.strip().splitlines()[1:]]
print("ENA runs:", len(rows), "| example:", rows[0])
for run, ftp in rows[:3]:
    url = "https://" + ftp.split(";")[0]
    raw = requests.get(url, headers={"Range": "bytes=0-65535"}, timeout=60).content
    txt = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(raw).decode(errors="replace")
    print(run, "|", txt.splitlines()[0])
