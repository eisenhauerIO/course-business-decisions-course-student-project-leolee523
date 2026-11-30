# Private Tutoring and Children's Math Performance in China

**ECON 481 replication project**

## Project overview

This project examines the relationship between private tutoring and children's math performance in China. It is based on Zhang and Xie's paper, *Family Background, Private Tutoring, and Children's Educational Performance in Contemporary China*.

The main replication target is the math-score analysis in Table 4 of the original paper. The tutoring-spending analysis in Table 5 is a possible extension.

The current estimates describe associations and should not be interpreted as causal effects.

## Data

The analysis uses data from the China Family Panel Studies (CFPS) 2010. The analysis focuses on children ages 10–15 and standardizes test scores by grade.

CFPS microdata are not included in this repository. Obtain and use the data according to the access rules on the [CFPS website](https://www.isss.pku.edu.cn/cfps/).

Place the following files in a local `data/raw/` folder:

- `ecfps2010child_201906.dta` — child questionnaire data
- `ecfps2010famecon_202008.dta` — family economic data
- `ecfps2010famconf_202008 copy.dta` — family relationship data

The third filename includes ` copy` because that is the filename currently used by the script. Raw and processed CFPS microdata should remain local and should not be committed to GitHub.

## Repository structure

- `scripts/` — scripts for inspecting, preparing, and analyzing data
- `data/raw/` — local source data; not tracked by Git
- `data/processed/` — local intermediate data; not tracked by Git
- `project.ipynb` — project narrative and analysis
- `environment.yml` — recorded Python environment
- `REPORT.md` — project report
- `docs/index.html` — project showcase website

## Setup and reproduction

The core analysis dependencies can be installed with `uv`:

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
```

These commands are intended for a fresh checkout without an existing `.venv`. The core analysis script was tested in a separate Python 3.12 environment on macOS. Jupyter dependencies for running the notebook are not included in `requirements.txt`.

The working analysis uses Python 3.12. The `environment.yml` file records the package versions used locally. Creating a new environment from this file has not yet been verified.

After placing the three CFPS files in `data/raw/`, open a terminal in the repository's root directory and run these commands in order:

```bash
mkdir -p data/processed
python scripts/05_merge_family_income.py
python scripts/11_inspect_family_config.py
python scripts/03_grade_adjusted_model.py
```

The first script combines child records with family income data. The second creates the preliminary sibling measure. The third runs the current analysis.

After preparing the data, open `project.ipynb` and run its cells using the project's Python environment.

## Limitations

The parent-list sibling measure is preliminary and may be incomplete. The province-to-region classification is also provisional and has not been confirmed to match the original paper.

Differences in sample selection and variable definitions limit direct comparison with the published results. The analysis estimates associations and does not establish a causal effect.

## Original paper

Zhang, W., & Xie, Y. (2016). Family background, private tutoring, and children's educational performance in contemporary China. *Chinese Sociological Review, 48*(1), 64–82. https://doi.org/10.1080/21620555.2015.1096193

## Automated checks

GitHub Actions checks code formatting and executes the notebook without CFPS microdata. When the local processed files are unavailable, the notebook reports that the data-dependent analysis was skipped. To reproduce the analysis, obtain the CFPS data and follow the setup instructions above.
