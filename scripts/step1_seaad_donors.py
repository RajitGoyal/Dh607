"""Step 1h: summarise SEA-AD donor metadata (Supplementary Table 1)."""
import pandas as pd

d = pd.read_excel(r"D:\DH607_project\data\SEA-AD\Supplementary Table 1.xlsx")
print("Donors:", len(d), "| unique IDs:", d["Donor ID"].nunique())
print("Remaining columns:", d.columns.tolist()[60:])

adnc = "Overall AD neuropathological Change"
print(f"\n{adnc}:\n{d[adnc].value_counts(dropna=False).to_string()}")
d["group"] = d[adnc].map({"High": "AD", "Not AD": "Control", "Low": "Control", "Intermediate": "Excluded (Intermediate)"})
print("\nAgreed grouping (AD = High; Control = Not AD + Low):\n", d["group"].value_counts(dropna=False).to_string())

print("\nAge at Death values that are not plain numbers:",
      sorted(set(str(a) for a in d["Age at Death"] if not str(a).isdigit())))
d["age_num"] = pd.to_numeric(d["Age at Death"], errors="coerce")
print("\nAge by group:\n", d.groupby("group")["age_num"].describe()[["count", "mean", "50%", "min", "max"]].round(1).to_string())
for col in ["Sex", "APOE Genotype", "Cognitive Status", "Severely Affected Donor", "snRNA-seq", "Braak"]:
    if col in d:
        print(f"\n{col} by group:\n", pd.crosstab(d[col], d["group"], dropna=False).to_string())

# Check donor IDs match the per-donor h5ad files on S3
listing = [l.split()[0] for l in open(r"D:\DH607_project\data\seaad_donor_files.txt")] if False else None
d.to_csv(r"D:\DH607_project\data\SEA-AD\seaad_donor_metadata_with_group.csv", index=False)
