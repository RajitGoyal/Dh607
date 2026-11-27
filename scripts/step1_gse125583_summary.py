"""Step 1d: summarise GSE125583 sample labels by diagnosis."""
import gzip
import pandas as pd

D = r"D:\DH607_project\data\GSE125583"
t = pd.read_csv(fr"{D}\GSE125583_sample_metadata_tidy.csv", dtype=str, keep_default_na=False)

# Description field = overlap with GSE95587; supplementary file per sample
extra = {}
with gzip.open(fr"{D}\GSE125583_series_matrix.txt.gz", "rt") as f:
    for line in f:
        for key in ["!Sample_description", "!Sample_supplementary_file_1"]:
            if line.startswith(key):
                extra[key] = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
t["repeated_in_GSE95587"] = [d.split(":", 1)[1].strip() != "NA" for d in extra["!Sample_description"]]
t["suppl_file"] = extra["!Sample_supplementary_file_1"]
t["group"] = t["diagnosis"].map({"Alzheimer's disease": "AD", "control": "Control"})

print("Diagnosis counts:\n", t["group"].value_counts().to_string())
print("\nUnique case IDs:", t["case id"].nunique(), "of", len(t))
print("Every sample has its own count file:", t["suppl_file"].str.endswith(".tsv.gz").all())

print("\nAge values that are not plain numbers:", sorted(set(a for a in t["age"] if not a.isdigit())))
t["age_num"] = pd.to_numeric(t["age"], errors="coerce")
print("\nAge by group (numeric only):")
print(t.groupby("group")["age_num"].describe()[["count", "mean", "50%", "min", "max"]].round(1).to_string())
print("\nSex by group:\n", pd.crosstab(t["group"], t["Sex"]).to_string())
print("\nBraak stage by group:\n", pd.crosstab(t["braak.score"], t["group"]).to_string())
print("\nAlso in older study GSE95587, by group:\n", pd.crosstab(t["group"], t["repeated_in_GSE95587"]).to_string())
print("\nSample with missing sex:\n", t.loc[t["Sex"] == "NA", ["gsm", "title", "group", "age"]].to_string(index=False))
t.to_csv(fr"{D}\GSE125583_sample_metadata_tidy.csv", index=False)
