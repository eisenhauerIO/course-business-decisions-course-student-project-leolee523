from pathlib import Path

import pandas as pd

data_path = Path("data/raw/ecfps2010famconf_202008 copy.dta")
family = pd.read_stata(data_path, convert_categoricals=False)

columns_to_check = [
    "pid",
    "fid",
    "pid_f",
    "pid_m",
    "familysize",
]

columns_to_check += [f"pid_c{i}" for i in range(1, 11)]
columns_to_check += [f"bio_c{i}" for i in range(1, 11)]

available_columns = [column for column in columns_to_check if column in family.columns]

print("Family relationship dataset shape:", family.shape)
print("Available ID columns:", available_columns)
print(family[available_columns].head(8).to_string(index=False))

child_id_columns = [f"pid_c{i}" for i in range(1, 11)]

rows_with_children = family.loc[
    family[child_id_columns].ge(0).any(axis=1),
    ["pid", "fid", "pid_f", "pid_m", "familysize"] + child_id_columns,
]

print("\nRows that list child IDs:")
print(rows_with_children.head(10).to_string(index=False))
