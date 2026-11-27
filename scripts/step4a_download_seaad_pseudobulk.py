"""Download SEA-AD pre-made pseudobulk files for the subclasses that make up our 6 major cell types."""
import time
from pathlib import Path

import requests

BUCKET = "https://sea-ad-single-cell-profiling.s3.us-west-2.amazonaws.com"
PREFIX = "Multiregion_2026/pseudobulk_objects/"
TAIL = "_HIP_MEC_LEC_ITG_MTG_FI_STG_DFC_AnG_V1C_RNAseq_final-nuclei_pseudobulked.2026-06-22.h5ad"
OUT = Path(r"D:\DH607_project\data\SEA-AD\pseudobulk")
OUT.mkdir(parents=True, exist_ok=True)

SUBCLASSES = {
    "Excitatory": ["L23-IT", "L4-IT", "L5-IT", "L5-ET", "L56-NP", "L6-CT", "L6-IT", "L6-IT-Car3", "L6b"],
    "Inhibitory": ["Chandelier", "Lamp5", "Lamp5-Lhx6", "Pax6", "Pvalb", "Sncg", "Sst", "Sst-Chodl", "Vip"],
    "Astrocyte": ["Astrocyte"],
    "Microglia": ["Immune"],  # filter to Micro-PVM supertypes later
    "Oligodendrocyte": ["Oligodendrocyte"],
    "OPC": ["OPC"],
}

# Reuse the already-downloaded endothelial peek file location is separate; not needed.
for major, subs in SUBCLASSES.items():
    for sub in subs:
        name = f"SEAAD_{sub}{TAIL}"
        dest = OUT / name
        url = f"{BUCKET}/{PREFIX}{name}"
        size = int(requests.head(url, timeout=60).headers["Content-Length"])
        if dest.exists() and dest.stat().st_size == size:
            print(f"[skip] {sub} already complete", flush=True)
            continue
        for attempt in range(5):
            try:
                have = dest.stat().st_size if dest.exists() else 0
                headers = {"Range": f"bytes={have}-"} if have else {}
                with requests.get(url, headers=headers, stream=True, timeout=120) as r:
                    r.raise_for_status()
                    with open(dest, "ab" if have else "wb") as fh:
                        for chunk in r.iter_content(1 << 20):
                            fh.write(chunk)
                if dest.stat().st_size == size:
                    break
            except requests.RequestException as e:
                print(f"   retry {attempt+1} for {sub}: {type(e).__name__}", flush=True)
                time.sleep(5)
        ok = dest.stat().st_size == size
        print(f"[{'ok' if ok else 'INCOMPLETE'}] {major:15s} {sub:12s} {size/1e6:7.0f} MB", flush=True)
print("DONE", flush=True)
