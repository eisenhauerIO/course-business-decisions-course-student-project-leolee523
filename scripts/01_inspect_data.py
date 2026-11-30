from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf

data_path = Path("data/raw/ecfps2010child_201906.dta")

if not data_path.exists():
    raise FileNotFoundError(f"Data file not found: {data_path}")

data = pd.read_stata(data_path, convert_categoricals=False)

print("Dataset shape:", data.shape)

variables = [
    "wg2",
    "wg201",
    "wg202",
    "wf501",
    "wf502",
    "kr421",
    "kr423",
    "mathtest",
]

for column in variables:
    print(f"\n{column}")
    print("Most common values:")
    print(data[column].value_counts(dropna=False).head(12))

    negative_values = data.loc[data[column] < 0, column].value_counts().sort_index()
    print("Negative-coded values:")
    print(negative_values)

print("\nCost reports by tutoring participation:")
print(pd.crosstab(data["wg2"], data["wg201"] >= 0, dropna=False))

for outcome in ["mathtest", "kr423", "wf502"]:
    valid = data["wg2"].isin([0, 1]) & (data[outcome] >= 0)
    sample = data.loc[valid, ["wg2", outcome]]

    print(f"\nOutcome: {outcome}")
    print("Valid observations:", len(sample))
    print("Observations by tutoring status:")
    print(sample.groupby("wg2")[outcome].count())
    print("Mean by tutoring status:")
    print(sample.groupby("wg2")[outcome].mean())

sample = data.loc[data["wg2"].isin([0, 1]) & (data["mathtest"] >= 0)].copy()

for column in ["wa1age", "feduc", "meduc"]:
    sample.loc[sample[column] < 0, column] = pd.NA

print("\nMean age by tutoring status:")
print(sample.groupby("wg2")["wa1age"].mean().round(2))

for column in ["feduc", "meduc"]:
    print(f"\n{column} distribution by tutoring status:")
    print(pd.crosstab(sample["wg2"], sample[column], normalize="index").round(3))


model_data = sample[["mathtest", "wg2", "wa1age", "feduc", "meduc"]].copy()

for column in ["wa1age", "feduc", "meduc"]:
    model_data[column] = model_data[column].where(model_data[column] >= 0)

model_data = model_data.dropna()

model = smf.ols(
    "mathtest ~ wg2 + wa1age + C(feduc) + C(meduc)",
    data=model_data,
).fit(cov_type="HC1")

print("\nRegression results:")
print(model.summary())
