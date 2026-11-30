from pathlib import Path

import pandas as pd

data_path = Path("data/raw/ecfps2010famconf_202008 copy.dta")
reader = pd.read_stata(data_path, iterator=True)
labels = reader.variable_labels()

keywords = [
    "relationship",
    "member",
    "household",
    "family",
    "child",
    "person",
    "birth order",
]

for variable, label in labels.items():
    label_lower = label.lower()
    if any(word in label_lower for word in keywords):
        print(f"{variable}: {label}")
