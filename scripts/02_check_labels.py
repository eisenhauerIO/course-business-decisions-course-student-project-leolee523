from pathlib import Path

import pandas as pd

data_path = Path("data/raw/ecfps2010child_201906.dta")

reader = pd.read_stata(
    data_path,
    iterator=True,
    convert_categoricals=False,
)

data = reader.read()
variable_labels = reader.variable_labels()

print("Dataset shape:", data.shape)

print("\nID-like columns:")
print(
    [
        column
        for column in data.columns
        if column.lower().startswith(("fid", "pid", "cid"))
    ]
)

# Inspect the national resampling indicator and its distribution by province.
if "subsample" in data.columns:
    print("\nSubsample values:")
    print(data["subsample"].value_counts(dropna=False).sort_index())

    if "provcd" in data.columns:
        print("\nSubsample by province:")
        print(pd.crosstab(data["provcd"], data["subsample"], dropna=False))
else:
    print("\nThe subsample variable is not present in the data.")

# Estimate the number of observed child records per family.
if {"fid", "pid"}.issubset(data.columns):
    children_per_family = (
        data.dropna(subset=["fid", "pid"]).groupby("fid")["pid"].nunique()
    )

    print("\nNumber of child records per family:")
    print(children_per_family.value_counts().sort_index())

    sibling_count = (children_per_family - 1).clip(upper=3)
    print("\nSibling count distribution, capped at 3:")
    print(sibling_count.value_counts().sort_index())

for variable in ["gender", "urban", "provcd"]:
    if variable in data.columns:
        print(f"\n{variable}:")
        print(data[variable].value_counts(dropna=False).sort_index().head(30))

search_groups = {
    "Prior math/academic performance": [
        "last semester",
        "math performance",
        "academic performance",
        "performance in math",
        "成绩",
        "上学期",
        "数学",
    ],
    "Sibling count/family size": [
        "sibling",
        "siblings",
        "sibship",
        "brothers and sisters",
        "number of children",
        "family size",
        "兄弟姐妹",
        "子女数量",
        "家庭人口",
    ],
}

for group_name, keywords in search_groups.items():
    print(f"\n{group_name}:")
    for variable, label in variable_labels.items():
        text = f"{variable} {label}".lower()
        if any(keyword.lower() in text for keyword in keywords):
            print(f"{variable}: {label}")

keywords = [
    "income",
    "兄弟姐妹",
    "sib",
    "family size",
    "region",
    "地区",
]

print("\nVariables to check for the replication:")
for variable, label in variable_labels.items():
    text = f"{variable} {label}".lower()
    if any(keyword.lower() in text for keyword in keywords):
        print(f"{variable}: {label}")

keywords = [
    "income",
    "asset",
    "expenditure",
    "wealth",
    "gender",
    "sex",
    "urban",
    "rural",
    "hukou",
    "school type",
    "province",
]

print("\nCandidate control variables:")
for variable, label in variable_labels.items():
    if any(keyword in label.lower() for keyword in keywords):
        print(f"{variable}: {label}")

for variable in ["feduc", "meduc", "mathtest", "wf302"]:
    print(f"\n{variable}: {variable_labels.get(variable, 'No label found')}")

labeled_data = pd.read_stata(
    data_path,
    columns=["feduc", "meduc", "wf302"],
    convert_categoricals=True,
)

for variable in ["feduc", "meduc", "wf302"]:
    print(f"\nValues and labels for {variable}:")
    print(labeled_data[variable].value_counts(dropna=False))

grade_data = pd.read_stata(
    data_path,
    columns=["wg2", "mathtest", "wf302"],
    convert_categoricals=False,
)

math_sample = grade_data.loc[
    grade_data["wg2"].isin([0, 1]) & (grade_data["mathtest"] >= 0)
]

print("\nGrade values in the math test sample:")
print(math_sample["wf302"].value_counts(dropna=False).sort_index())

print("\nGrade by tutoring status:")
print(pd.crosstab(math_sample["wg2"], math_sample["wf302"], dropna=False))

past_performance = pd.read_stata(
    data_path,
    columns=["wf501", "wf502", "ks501"],
    convert_categoricals=True,
)

for variable in ["wf501", "wf502", "ks501"]:
    print(f"\nValues and labels for {variable}:")
    print(past_performance[variable].value_counts(dropna=False))

wf502_raw = pd.read_stata(
    data_path,
    columns=["wf502"],
    convert_categoricals=False,
)

print("\nRaw values for wf502:")
print(wf502_raw["wf502"].value_counts(dropna=False).sort_index())

education_variables = ["feduc", "meduc"]

education_raw = pd.read_stata(
    data_path,
    columns=education_variables,
    convert_categoricals=False,
)

education_labeled = pd.read_stata(
    data_path,
    columns=education_variables,
    convert_categoricals=True,
)

for variable in education_variables:
    print(f"\nRaw code to label mapping for {variable}:")
    print(
        pd.crosstab(
            education_raw[variable],
            education_labeled[variable],
            dropna=False,
        )
    )

print("\nPossible region variables:")

keywords = [
    "region",
    "east",
    "central",
    "middle",
    "west",
    "地区",
    "东部",
    "中部",
    "西部",
]

for variable, label in variable_labels.items():
    text = f"{variable} {label}".lower()

    if any(keyword.lower() in text for keyword in keywords):
        print(f"{variable}: {label}")

print("\nPossible word-test variables:")

for variable, label in variable_labels.items():
    text = f"{variable} {label}".lower()

    if any(
        keyword in text
        for keyword in [
            "word test",
            "wordtest",
            "literacy test",
            "vocabulary",
            "字词测试",
        ]
    ):
        print(f"{variable}: {label}")
