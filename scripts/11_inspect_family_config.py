from pathlib import Path

import pandas as pd

data_path = Path("data/raw/ecfps2010famconf_202008 copy.dta")

reader = pd.read_stata(
    data_path,
    iterator=True,
    convert_categoricals=False,
)

labels = reader.variable_labels()

print("Possible family and sibling variables:")

keywords = [
    "sibling",
    "brother",
    "sister",
    "child",
    "children",
    "father",
    "mother",
    "family member",
    "relationship",
    "fid",
    "pid",
]

for variable, label in labels.items():
    text = f"{variable} {label}".lower()

    if any(keyword in text for keyword in keywords):
        print(f"{variable}: {label}")

# Inspect identifiers and parent-child link coverage.
config = reader.read()

print("\nFamily configuration data shape:", config.shape)

print("\nNumber of missing and duplicate personal IDs:")
print("Missing pid:", config["pid"].isna().sum())
print("Duplicate pid:", config["pid"].duplicated().sum())

child_id_columns = [f"pid_c{i}" for i in range(1, 11) if f"pid_c{i}" in config.columns]

print("\nChild ID columns:", child_id_columns)

# Check whether children's parent IDs match a person in the family file.
child_path = Path("data/raw/ecfps2010child_201906.dta")

children = pd.read_stata(
    child_path,
    columns=["pid", "pid_f", "pid_m", "subsample"],
    convert_categoricals=False,
)

# Focus on the national resampling sample and valid person IDs.
children = children.loc[children["subsample"] == 1].copy()
config_ids = set(config.loc[config["pid"] > 0, "pid"])

print("\nParent ID matching for children in the resampling sample:")
print("Children:", len(children))

for variable in ["pid_f", "pid_m"]:
    valid = children[variable].notna() & (children[variable] > 0)
    matched = valid & children[variable].isin(config_ids)

    print(f"\n{variable}:")
    print("Valid parent ID:", int(valid.sum()))
    print("Matched in family configuration:", int(matched.sum()))
    print("Valid but not matched:", int((valid & ~matched).sum()))
    print("Missing or nonpositive ID:", int((~valid).sum()))

# Check whether matched parents' child lists contain the focal child.
parent_lists = config.set_index("pid")[child_id_columns]

print("\nChecking whether the child appears in each parent's child list:")

for parent_column in ["pid_f", "pid_m"]:
    checked = 0
    found_child = 0

    for _, child in children.iterrows():
        parent_id = child[parent_column]
        child_id = child["pid"]

        if pd.isna(parent_id) or parent_id <= 0:
            continue

        if parent_id not in parent_lists.index:
            continue

        checked += 1
        listed_ids = parent_lists.loc[parent_id]

        if child_id in listed_ids.values:
            found_child += 1

    print(f"\n{parent_column}:")
    print("Children with a matched parent:", checked)
    print("Child found in parent's child list:", found_child)
    print("Child not found in parent's child list:", checked - found_child)

# Construct a preliminary count of siblings identified in parent lists.
sibling_counts = []
coverage_status = []

for _, child in children.iterrows():
    child_id = child["pid"]
    sibling_ids = set()
    usable_lists = 0

    for parent_column in ["pid_f", "pid_m"]:
        parent_id = child[parent_column]

        if pd.isna(parent_id) or parent_id <= 0:
            continue

        if parent_id not in parent_lists.index:
            continue

        listed_ids = {
            value
            for value in parent_lists.loc[parent_id]
            if pd.notna(value) and value > 0
        }

        # Only use a parent's list when it contains the focal child.
        if child_id not in listed_ids:
            continue

        usable_lists += 1
        sibling_ids.update(listed_ids)

    if usable_lists == 0:
        sibling_counts.append(float("nan"))
        coverage_status.append("No verified parent list")
    else:
        sibling_ids.discard(child_id)
        sibling_counts.append(len(sibling_ids))
        coverage_status.append(
            "Two verified parent lists"
            if usable_lists == 2
            else "One verified parent list"
        )

children["identified_siblings"] = sibling_counts
children["parent_list_coverage"] = coverage_status

print("\nParent-list coverage:")
print(children["parent_list_coverage"].value_counts())

print("\nIdentified sibling count, capped at 3:")
print(
    children["identified_siblings"]
    .clip(upper=3)
    .value_counts(dropna=False)
    .sort_index()
)

print("\nMean identified siblings, capped at 3:")
print(children["identified_siblings"].clip(upper=3).mean())

# Check coverage for the current replication sample.
analysis = pd.read_pickle("data/processed/child_family_merged.pkl").copy()

analysis = analysis.loc[analysis["subsample"] == 1].copy()

# Reproduce the current model's main sample restrictions.
for col in [
    "wa1age",
    "wf302",
    "mathtest",
    "wd503",
    "wf502",
    "faminc_net",
    "gender",
    "urban",
    "provcd",
    "feduc",
    "meduc",
]:
    analysis.loc[analysis[col] < 0, col] = float("nan")

analysis["parent_education_code"] = analysis[["feduc", "meduc"]].max(
    axis=1,
    skipna=True,
)

analysis = analysis.loc[
    analysis["wa1age"].between(10, 15)
    & analysis["wf302"].isin([1, 2, 3, 4, 5, 6])
    & analysis["mathtest"].notna()
    & analysis["wd503"].notna()
    & analysis["wf502"].isin([1, 2, 3, 4])
    & analysis["faminc_net"].notna()
    & analysis["parent_education_code"].between(1, 8)
    & analysis[["gender", "urban", "provcd"]].notna().all(axis=1)
].copy()

coverage = analysis[["pid"]].merge(
    children[["pid", "identified_siblings", "parent_list_coverage"]],
    on="pid",
    how="left",
    validate="one_to_one",
)

print("\nCoverage in the current regression sample:")
print("Observations:", len(coverage))
print(coverage["parent_list_coverage"].value_counts(dropna=False))

print("\nIdentified siblings in the current regression sample:")
print(
    coverage["identified_siblings"]
    .clip(upper=3)
    .value_counts(dropna=False)
    .sort_index()
)

# Save the identified sibling count for use in the analysis.
sibling_data = children[["pid", "identified_siblings", "parent_list_coverage"]].copy()

sibling_data["identified_siblings"] = sibling_data["identified_siblings"].clip(upper=3)

output_path = Path("data/processed/identified_siblings.pkl")
sibling_data.to_pickle(output_path)

print(f"\nSaved sibling data to: {output_path}")
print("Saved rows:", len(sibling_data))
