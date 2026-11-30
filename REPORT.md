# Replication Report: Private Tutoring and Children’s Math Performance

**Course:** ECON 481  
**Author:** Peilin Li  
**Status:** Work in progress

## 1. Research question

This project examines the relationship between private tutoring and children’s
math performance in China. It attempts to reproduce selected results from
Zhang and Xie’s study using the 2010 China Family Panel Studies (CFPS).

## 2. Data and sample

This analysis uses the CFPS 2010 child survey and family data. The working
sample includes children aged 10–15 and uses the national resampling indicator.

The raw and processed CFPS microdata are not included in this repository.
See the README for information on obtaining and preparing the data.

## 3. Variables and methods

Math test scores are standardized within grade. Tutoring participation is
defined as positive reported spending on extracurricular tutoring or home
tutoring in the previous year.

The analysis uses ordinary least squares regression with robust standard
errors. Controls include age, gender, urban residence, region, parental
education, family income, sibling measures, and prior math performance.

## 4. Preliminary replication results

Results are being checked against the original paper. The sample definition,
regional classification, and sibling measures still require verification.

## 5. Sensitivity analysis

The analysis compares two sibling measures and examines how restricting
the sample to children with usable parent-list information changes estimates.

## 6. Limitations

The results describe associations and should not be interpreted as causal
effects. The replication may differ from the original paper because of sample
selection, variable definitions, and incomplete family relationship records.

## 7. Conclusion

To be completed after the model specifications and results have been finalized.

## References

Zhang, Yueyun, and Yu Xie. “Family Background, Private Tutoring, and
Children’s Educational Performance in Contemporary China.”
*Chinese Sociological Review* 48, no. 1 (2016): 64–82.
https://doi.org/10.1080/21620555.2015.1096193
