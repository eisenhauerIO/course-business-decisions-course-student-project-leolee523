from pathlib import Path

import pandas as pd

data_path = Path("data/raw/ecfps2010famecon_202008.dta")
data = pd.read_stata(data_path, convert_categoricals=False)

print("Dataset shape:", data.shape)
print(
    "ID columns:",
    [column for column in data.columns if column.lower().startswith(("fid", "pid"))],
)
print(
    "Income-related columns:",
    [
        column
        for column in data.columns
        if "inc" in column.lower() or "income" in column.lower()
    ],
)
print("First five rows:")
print(data.head())

reader = pd.read_stata(
    data_path,
    iterator=True,
    convert_categoricals=False,
)
labels = reader.variable_labels()

for variable in [
    "faminc_net",
    "faminc",
    "faminc_old",
    "faminc_net_old",
    "finc",
    "indinc",
    "indinc_net",
]:
    print(f"{variable}: {labels.get(variable, 'label not found')}")

print("Unique family IDs:", data["fid"].nunique())
print("Duplicate family IDs:", data["fid"].duplicated().sum())
