from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

# Read the original child data, which includes the grade variable wf302.
child_path = Path("data/raw/ecfps2010child_201906.dta")

child_columns = [
    "fid",
    "cid",
    "mathtest",
    "wd503",
    "wa1age",
    "gender",
    "urban",
    "provcd",
    "feduc",
    "meduc",
    "wf302",
    "wf502",
    "subsample",
]

child = pd.read_stata(
    child_path,
    columns=child_columns,
    convert_categoricals=False,
)

# Read the processed data containing family income and sibling count.
processed_path = Path("data/processed/child_family_with_siblings.pkl")
processed = pd.read_pickle(processed_path)

required_processed_columns = [
    "fid",
    "cid",
    "faminc_net",
    "sibship_size",
]

missing_columns = [
    column for column in required_processed_columns if column not in processed.columns
]

if missing_columns:
    raise KeyError(
        f"These columns are missing from {processed_path}: {missing_columns}"
    )

# Number repeated records with the same family and child IDs
# so they can be matched without dropping or multiplying rows.
child["_duplicate_number"] = child.groupby(["fid", "cid"], dropna=False).cumcount()

processed["_duplicate_number"] = processed.groupby(
    ["fid", "cid"], dropna=False
).cumcount()

family_controls = processed[
    ["fid", "cid", "_duplicate_number", "faminc_net", "sibship_size"]
].copy()

data = child.merge(
    family_controls,
    on=["fid", "cid", "_duplicate_number"],
    how="left",
    validate="one_to_one",
)

print("Child rows before merge:", len(child))
print("Rows after merge:", len(data))
print("Rows before resampling-sample filter:", len(data))
print("Subsample flag counts:")
print(data["subsample"].value_counts(dropna=False))

# Keep respondents in the national resampling sample.
data = data.loc[data["subsample"] == 1].copy()
print("Rows in national resampling sample:", len(data))
# Convert negative CFPS special codes to missing values.
variables_to_clean = [
    "mathtest",
    "wd503",
    "wa1age",
    "gender",
    "urban",
    "provcd",
    "feduc",
    "meduc",
    "wf302",
    "wf502",
    "faminc_net",
    "sibship_size",
]

for column in variables_to_clean:
    data.loc[data[column] < 0, column] = np.nan

# Keep children aged 10–15 with valid grades and math test scores.
sample = data.loc[
    data["wa1age"].between(10, 15)
    & data["wf302"].isin([1, 2, 3, 4, 5, 6])
    & data["mathtest"].notna()
].copy()

# Tutoring attendance: positive tutoring expenditure in the past year.
sample["tutoring"] = np.where(
    sample["wd503"].notna(),
    (sample["wd503"] > 0).astype(int),
    np.nan,
)

# Standardize math scores within grade.
sample["math_z"] = sample.groupby("wf302")["mathtest"].transform(
    lambda scores: (scores - scores.mean()) / scores.std()
)

# Use the higher education level of the two parents.
sample["parent_education_raw"] = sample[["feduc", "meduc"]].max(axis=1)

sample["parent_education"] = np.select(
    [
        sample["parent_education_raw"].between(1, 2),
        sample["parent_education_raw"].eq(3),
        sample["parent_education_raw"].between(4, 8),
    ],
    [
        "Primary and below",
        "Junior high",
        "Senior high and above",
    ],
    default=None,
)

# Log annual net family income.
# Zero or negative income cannot be logged.
sample.loc[sample["faminc_net"] <= 0, "faminc_net"] = np.nan
sample["log_family_income"] = np.log(sample["faminc_net"])

# Group province codes into East, Middle, and West.
east_provinces = [11, 12, 13, 21, 22, 23, 31, 32, 33, 35, 37, 44, 46]
middle_provinces = [14, 34, 36, 41, 42, 43]
west_provinces = [15, 45, 50, 51, 52, 53, 54, 61, 62, 63, 64, 65]

sample["region"] = np.select(
    [
        sample["provcd"].isin(east_provinces),
        sample["provcd"].isin(middle_provinces),
        sample["provcd"].isin(west_provinces),
    ],
    ["East", "Middle", "West"],
    default=None,
)

# Use one complete-case sample for all three models.
required_for_models = [
    "math_z",
    "tutoring",
    "gender",
    "wa1age",
    "urban",
    "region",
    "parent_education",
    "log_family_income",
    "sibship_size",
    "wf502",
]

common_sample = sample.dropna(subset=required_for_models).copy()

# Table 4 math-score models: personal/residence controls,
# then family background, then prior math performance.
models = {
    "M4: Personal and residence controls": (
        "math_z ~ tutoring + C(gender) + wa1age + C(urban) + C(region)"
    ),
    "M5: Add family background": (
        "math_z ~ tutoring + C(gender) + wa1age + C(urban) + C(region) "
        "+ C(parent_education) + log_family_income + sibship_size"
    ),
    "M6: Add prior math performance": (
        "math_z ~ tutoring + C(gender) + wa1age + C(urban) + C(region) "
        "+ C(parent_education) + log_family_income + sibship_size + wf502"
    ),
}

print("Children aged 10–15 with valid math score and grade:", len(sample))
print("Common complete-case observations:", len(common_sample))

print("\nTutoring attendance:")
print(common_sample["tutoring"].value_counts().sort_index())

for model_name, formula in models.items():
    result = smf.ols(formula, data=common_sample).fit(cov_type="HC1")
    confidence_interval = result.conf_int().loc["tutoring"]

    print(f"\n{model_name}")
    print("Observations:", int(result.nobs))
    print("Tutoring coefficient:", round(result.params["tutoring"], 3))
    print("Robust standard error:", round(result.bse["tutoring"], 3))
    print("P-value:", round(result.pvalues["tutoring"], 4))
    print("95% confidence interval:")
    print(confidence_interval.round(3))
