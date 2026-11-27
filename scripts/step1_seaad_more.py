"""Step 1f: sizes of SEA-AD options + download tiny metadata files (<30 MB total)."""
import importlib.util
from pathlib import Path

import requests

spec = importlib.util.spec_from_file_location("ls", r"D:\DH607_project\scripts\step1_list_seaad.py")
# reuse browse() without running the CLI part
src = Path(spec.origin).read_text(encoding="utf-8-sig").split("for prefix in sys.argv")[0]
ns = {}
exec(src, ns)
browse = ns["browse"]
BUCKET = ns["BUCKET"]

_, files = browse("MTG/RNAseq/donors_objects/")
print(f"donors_objects: {len(files)} files, total {sum(s for _, s in files)/1e9:.1f} GB, "
      f"min {min(s for _, s in files)/1e9:.3f} GB, max {max(s for _, s in files)/1e9:.3f} GB")

for p in ["Multiregion_2026/", "DREAM/"]:
    folders, files = browse(p)
    print(f"\n=== {p}: {len(folders)} folders, {len(files)} files ===")
    for f in folders:
        print("  [folder]", f)
    for k, s in files:
        print(f"  {k:95s} {s/1e9:8.3f} GB")

OUT = Path(r"D:\DH607_project\data\SEA-AD")
OUT.mkdir(parents=True, exist_ok=True)
for key in ["MTG/RNAseq/Supplementary Information/Supplementary Table 1.xlsx",
            "MTG/RNAseq/Changelog.html"]:
    dest = OUT / key.split("/")[-1]
    if not dest.exists():
        r = requests.get(f"{BUCKET}/{requests.utils.quote(key)}", timeout=120)
        r.raise_for_status()
        dest.write_bytes(r.content)
    print(f"\nDownloaded {dest.name}: {dest.stat().st_size/1e3:.0f} KB")
