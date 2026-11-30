from pathlib import Path

import numpy as np
import pandas as pd

merged_path = Path("data/processed/child_family_merged.pkl")
family_path = Path("data/raw/ecfps2010famconf_202008 copy.dta")

children = pd.read_pickle(merged_path)
family = pd.read_stata(family_path, convert_categoricals=False)

# Add parents' IDs from the family relationship data
parent_ids = family[["pid", "pid_f", "pid_m"]].drop_duplicates("pid")
children = children.merge(parent_ids, on="pid", how="left")

child_id_columns = [f"pid_c{i}" for i in range(1, 11)]

# For each person's record, collect the IDs of their listed children.
children_by_parent = {}

for _, row in family.iterrows():
    parent_id = row["pid"]

    if pd.isna(parent_id) or parent_id <= 0:
        continue

    listed_children = {
        row[column]
        for column in child_id_columns
        if pd.notna(row[column]) and row[column] > 0
    }

    if listed_children:
        children_by_parent[parent_id] = listed_children

# Add each child's parent IDs from the family relationship file.
parent_links = family[["pid", "pid_f", "pid_m"]].drop_duplicates("pid")

children = children.merge(
    parent_links,
    on="pid",
    how="left",
    validate="many_to_one",
)

sibling_counts = []

for _, row in children.iterrows():
    child_id = row["pid"]
    parent_ids = [row["pid_f"], row["pid_m"]]

    siblings = set()
    has_parent_roster = False

    for parent_id in parent_ids:
        if pd.notna(parent_id) and parent_id > 0:
            if parent_id in children_by_parent:
                has_parent_roster = True
                siblings.update(children_by_parent[parent_id])

    if has_parent_roster and pd.notna(child_id):
        siblings.discard(child_id)
        sibling_counts.append(min(len(siblings), 3))
    else:
        sibling_counts.append(np.nan)

children["sibship_size"] = sibling_counts

print("Child rows:", len(children))
print("Rows with a constructed sibling count:", children["sibship_size"].notna().sum())
print("Rows missing a sibling count:", children["sibship_size"].isna().sum())
print("\nSibling-count distribution:")
print(children["sibship_size"].value_counts(dropna=False).sort_index())

output_path = Path("data/processed/child_family_with_siblings.pkl")
children.to_pickle(output_path)
print(f"\nSaved to: {output_path}")
