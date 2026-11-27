"""Step 1g: look at SEA-AD pre-made pseudobulk folder, multiregion README, and Supplementary Table 1."""
from pathlib import Path

import pandas as pd
import requests

src = Path(r"D:\DH607_project\scripts\step1_list_seaad.py").read_text(encoding="utf-8-sig").split("for prefix in sys.argv")[0]
ns = {}
exec(src, ns)
browse, BUCKET = ns["browse"], ns["BUCKET"]

for p in ["Multiregion_2026/pseudobulk_objects/", "Multiregion_2026/subclass_objects/"]:
    folders, files = browse(p)
    print(f"\n=== {p}: {len(folders)} folders, {len(files)} files, total {sum(s for _, s in files)/1e9:.2f} GB ===")
    for f in folders:
        print("  [folder]", f)
    for k, s in files[:40]:
        print(f"  {k.replace(p, ''):90s} {s/1e9:8.3f} GB")

print("\n================ Multiregion_2026/README.md ================")
print(requests.get(f"{BUCKET}/Multiregion_2026/README.md", timeout=60).text)

print("\n================ Supplementary Table 1.xlsx ================")
xl = pd.ExcelFile(r"D:\DH607_project\data\SEA-AD\Supplementary Table 1.xlsx")
for sh in xl.sheet_names:
    df = xl.parse(sh)
    print(f"\n--- sheet '{sh}': shape {df.shape}")
    print("columns:", df.columns.tolist()[:60])
    print(df.head(3).to_string()[:2500])
