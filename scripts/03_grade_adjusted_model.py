from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

# --------------------------------------------------
# 1. Load data
# --------------------------------------------------

data_path = Path("data/processed/child_family_merged.pkl")
sibling_path = Path("data/processed/identified_siblings.pkl")

data = pd.read_pickle(data_path)
sibling_data = pd.read_pickle(sibling_path)


# --------------------------------------------------
# 2. Construct the original sibling measure
# --------------------------------------------------

# Count children observed in the same family in the child data.
# This may omit siblings outside the child-data age range.
family_child_counts = data.dropna(subset=["fid", "pid"]).groupby("fid")["pid"].nunique()

family_sibship = (family_child_counts - 1).clip(upper=3)

data["sibship_size"] = data["fid"].map(family_sibship)


# --------------------------------------------------
# 3. Add the parent-list sibling measure
# --------------------------------------------------

data = data.merge(
    sibling_data[["pid", "identified_siblings"]],
    on="pid",
    how="left",
    validate="one_to_one",
)


# --------------------------------------------------
# 4. Keep the national resampling sample
# --------------------------------------------------

if "subsample" not in data.columns:
    raise KeyError(
        "'subsample' is missing from the processed data. "
        "Please check child_family_merged.pkl."
    )

data = data.loc[data["subsample"] == 1].copy()


# --------------------------------------------------
# 5. Prepare analysis variables
# --------------------------------------------------

variables = [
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
    "sibship_size",
    "identified_siblings",
]

sample = data[variables].copy()


# --------------------------------------------------
# 6. Construct a provisional region variable
# --------------------------------------------------

# This province-to-region mapping is provisional.
# We have not confirmed that it exactly matches the paper's classification.

east = [11, 12, 13, 21, 31, 32, 33, 35, 37, 44]
central = [14, 22, 23, 34, 36, 41, 42, 43]
west = [45, 50, 51, 52, 53, 61, 62]

region_map = {
    **{code: "East" for code in east},
    **{code: "Central" for code in central},
    **{code: "West" for code in west},
}

sample["region"] = sample["provcd"].map(region_map)

print("\nUnmapped province codes:")
print(sample.loc[sample["region"].isna(), "provcd"].value_counts(dropna=False))


# --------------------------------------------------
# 7. Clean special codes
# --------------------------------------------------

# Treat negative CFPS special codes as missing values.
for variable in variables:
    sample.loc[sample[variable] < 0, variable] = np.nan


# --------------------------------------------------
# 8. Construct parental education
# --------------------------------------------------

# Use the higher education level of either parent.
# If one parent's education is missing, use the other parent's value.
sample["parent_education_code"] = sample[["feduc", "meduc"]].max(
    axis=1,
    skipna=True,
)

# 1–2 = primary and below
# 3   = junior high
# 4–8 = senior high and above
sample["parent_education"] = pd.cut(
    sample["parent_education_code"],
    bins=[0, 2, 3, 8],
    labels=[
        "Primary and below",
        "Junior high",
        "Senior high and above",
    ],
)


# --------------------------------------------------
# 9. Apply sample restrictions
# --------------------------------------------------

print("\nStarting rows:", len(sample))

filters = [
    (
        "Age 10–15",
        sample["wa1age"].between(10, 15),
    ),
    (
        "Valid grade 1–6",
        sample["wf302"].isin([1, 2, 3, 4, 5, 6]),
    ),
    (
        "Valid math score",
        sample["mathtest"].notna(),
    ),
    (
        "Valid tutoring expenditure",
        sample["wd503"].notna(),
    ),
    (
        "Valid prior math performance",
        sample["wf502"].isin([1, 2, 3, 4]),
    ),
]

keep = pd.Series(True, index=sample.index)

for label, condition in filters:
    keep &= condition
    print(f"After {label}: {int(keep.sum())}")

candidate_sample = sample.loc[keep].copy()

control_variables = [
    "wa1age",
    "gender",
    "urban",
    "provcd",
    "region",
    "parent_education",
    "faminc_net",
    "sibship_size",
    "identified_siblings",
]

print("\nMissing values among candidate observations:")

for variable in control_variables:
    missing_count = candidate_sample[variable].isna().sum()
    print(f"{variable}: {missing_count}")

sample = candidate_sample.copy()


# --------------------------------------------------
# 10. Construct tutoring and prior performance variables
# --------------------------------------------------

# Positive WD503 spending indicates tutoring in the past year.
sample["tutoring"] = (sample["wd503"] > 0).astype(int)

# Raw WF502 coding:
# 1 = Excellent, 2 = Good, 3 = Average, 4 = Poor.
# Reverse it so higher values indicate better prior math performance.
sample["prior_math_performance"] = 5 - sample["wf502"]

# Log-transform nonnegative adjusted net family income.
sample["log_family_income"] = np.log1p(sample["faminc_net"])


# --------------------------------------------------
# 11. Build the common analysis sample
# --------------------------------------------------

model_variables = [
    "mathtest",
    "wf302",
    "tutoring",
    "wa1age",
    "gender",
    "urban",
    "provcd",
    "region",
    "parent_education",
    "log_family_income",
    "prior_math_performance",
    "sibship_size",
    "identified_siblings",
]

model_sample = sample[model_variables].dropna().copy()


# --------------------------------------------------
# 12. Check Chinese outcome coverage before requiring
#     the parent-list sibling measure
# --------------------------------------------------

base_variables = [
    variable for variable in model_variables if variable != "identified_siblings"
]

base_sample = sample[base_variables].dropna().copy()

# Compare observations with and without an identified sibling count.
comparison = sample.loc[base_sample.index].copy()

comparison["sibling_data_available"] = comparison["identified_siblings"].notna()

print("\nComparison by parent-list sibling-data availability:")

print("\nNumber of observations:")
print(comparison["sibling_data_available"].value_counts().sort_index())

print("\nTutoring participation rate:")
print(comparison.groupby("sibling_data_available")["tutoring"].mean().round(3))

print("\nAverage age:")
print(comparison.groupby("sibling_data_available")["wa1age"].mean().round(2))

print("\nUrban share:")
print(comparison.groupby("sibling_data_available")["urban"].mean().round(3))

language_check = data.loc[
    base_sample.index,
    ["wordtest", "wf501"],
].copy()

valid_word = language_check["wordtest"].notna() & (language_check["wordtest"] >= 0)

valid_prior_chinese = language_check["wf501"].isin([1, 2, 3, 4])

print("\nChinese outcome coverage before requiring parent-list siblings:")
print("Base sample:", len(language_check))
print("Valid word test:", int(valid_word.sum()))
print(
    "Valid prior Chinese performance:",
    int(valid_prior_chinese.sum()),
)
print(
    "Both valid:",
    int((valid_word & valid_prior_chinese).sum()),
)


# --------------------------------------------------
# 13. Standardize math scores within grade
# --------------------------------------------------

model_sample["math_z"] = model_sample.groupby("wf302")["mathtest"].transform(
    lambda scores: (scores - scores.mean()) / scores.std()
)


# --------------------------------------------------
# 14. Describe the common analysis sample
# --------------------------------------------------

print("\nObservations in common analysis sample:", len(model_sample))

print("\nTutoring participation (WD503 > 0):")
print(model_sample["tutoring"].value_counts().sort_index())

print("\nParent education category:")
print(model_sample["parent_education"].value_counts().sort_index())

print("\nRegion distribution in the common analysis sample:")
print(model_sample["region"].value_counts(dropna=False))

print("\nOriginal sibling measure:")
print(model_sample["sibship_size"].value_counts().sort_index())

print("\nParent-list sibling measure:")
print(model_sample["identified_siblings"].value_counts().sort_index())


# --------------------------------------------------
# 15. Define regression models
# --------------------------------------------------

formulas = {
    "Model 1: Basic controls": (
        "math_z ~ tutoring + wa1age + C(gender) + C(urban) + C(region)"
    ),
    "Model 2: Add family background": (
        "math_z ~ tutoring + wa1age + C(gender) + C(urban) + C(region) "
        "+ C(parent_education) + log_family_income + C(sibship_size)"
    ),
    "Model 3: Add prior math performance": (
        "math_z ~ tutoring + wa1age + C(gender) + C(urban) + C(region) "
        "+ C(parent_education) + log_family_income "
        "+ prior_math_performance + C(sibship_size)"
    ),
    "Model 3A: Original sibling measure": (
        "math_z ~ tutoring + wa1age + C(gender) + C(urban) + C(region) "
        "+ C(parent_education) + log_family_income "
        "+ prior_math_performance + sibship_size"
    ),
    "Model 3B: Parent-list sibling measure": (
        "math_z ~ tutoring + wa1age + C(gender) + C(urban) + C(region) "
        "+ C(parent_education) + log_family_income "
        "+ prior_math_performance + identified_siblings"
    ),
    "Model 2B: Family background with parent-list siblings": (
        "math_z ~ tutoring + wa1age + C(gender) + C(urban) + C(region) "
        "+ C(parent_education) + log_family_income + identified_siblings"
    ),
}


# --------------------------------------------------
# 16. Estimate models
# --------------------------------------------------

for model_name, formula in formulas.items():
    model = smf.ols(formula, data=model_sample).fit(cov_type="HC1")
    confidence_interval = model.conf_int().loc["tutoring"]

    print(f"\n{model_name}")
    print("Observations:", int(model.nobs))
    print("Tutoring coefficient:", round(model.params["tutoring"], 3))
    print("Robust standard error:", round(model.bse["tutoring"], 3))
    print("P-value:", round(model.pvalues["tutoring"], 6))
    print("95% confidence interval:")
    print(confidence_interval.round(3))

# Compare sample selection using the same model and score scale.
base_comparison = base_sample.copy()

# Standardize once using the larger base sample.
base_comparison["math_z"] = base_comparison.groupby("wf302")["mathtest"].transform(
    lambda scores: (scores - scores.mean()) / scores.std()
)

# The smaller sample consists of observations used in Model 3A and 3B.
matched_comparison = base_comparison.loc[model_sample.index].copy()

comparison_formula = (
    "math_z ~ tutoring + wa1age + C(gender) + C(urban) + C(region) "
    "+ C(parent_education) + log_family_income "
    "+ prior_math_performance + sibship_size"
)

print("\nComparison of sample selection:")

for name, group in [
    ("Larger base sample", base_comparison),
    ("Parent-list available sample", matched_comparison),
]:
    fitted = smf.ols(comparison_formula, data=group).fit(cov_type="HC1")

    print(f"\n{name}")
    print("Observations:", int(fitted.nobs))
    print("Tutoring coefficient:", round(fitted.params["tutoring"], 3))
    print("Robust standard error:", round(fitted.bse["tutoring"], 3))
    print("P-value:", round(fitted.pvalues["tutoring"], 6))
