from pathlib import Path

import pandas as pd

data_path = Path("data/raw/ecfps2010child_201906.dta")
reader = pd.read_stata(data_path, iterator=True)
labels = reader.variable_labels()

for variable, label in labels.items():
    text = f"{variable} {label}".lower()
    if any(word in text for word in ["subsample", "subpopulation", "resample"]):
        print(f"{variable}: {label}")
