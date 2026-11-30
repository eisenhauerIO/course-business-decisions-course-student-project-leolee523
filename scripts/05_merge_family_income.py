from pathlib import Path

import pandas as pd

child_path = Path("data/raw/ecfps2010child_201906.dta")
family_path = Path("data/raw/ecfps2010famecon_202008.dta")

child = pd.read_stata(child_path, convert_categoricals=False)
family = pd.read_stata(family_path, convert_categoricals=False)

family_income = family[["fid", "faminc_net"]].copy()

merged = child.merge(
    family_income,
    on="fid",
    how="left",
    validate="many_to_one",
)

print("Child dataset rows:", len(child))
print("Merged dataset rows:", len(merged))
print("Matched family income:", merged["faminc_net"].notna().sum())
print("Missing family income:", merged["faminc_net"].isna().sum())

merged.to_pickle("data/processed/child_family_merged.pkl")
