# Bias mitigation in hospital readmission models

How much demographic bias do common machine-learning models show when
predicting 30-day hospital readmission, and how much do standard mitigation
steps reduce it?

This repository holds the course project (CPSC 544 Machine Learning,
University of Calgary, 2025) that grew into the paper:

> A. Gavrilov, H. Kim, P. Paiva, and M. Bento, "Investigating Demographic
> Bias in Healthcare Within Predictive ML Models," IEEE International
> Humanitarian Technology Conference (IHTC), Edmonton, Canada, 2025.
> Best Poster Award.

## What it does

- Predicts 30-day readmission for diabetic inpatients with three models:
  logistic regression, XGBoost, and a PyTorch multilayer perceptron.
- Trains each model under three resampling strategies (`base`,
  `oversample`, `overunder`) and three feature-selection variants (`base`,
  `all_demographics`, `cherry_picked`).
- Measures fairness across intersectional race-by-gender subgroups with
  [AIF360](https://github.com/Trusted-AI/AIF360): statistical parity
  difference, disparate impact, equal opportunity difference, average odds
  difference, and the Theil index.
- Compares fairness against predictive performance for every combination.

## Running it

The notebooks are numbered and run in order. Paths inside them are relative
to the repository root.

| Step | Folder | What it does |
|---|---|---|
| 1 | `1. Data Preparation/` | Cleans and encodes the dataset, splits train/validation/test, applies the resampling strategy |
| 2 | `2. Feature Extraction/` | Correlation analysis and feature importance; writes the selected feature sets |
| 3 | `3. Model Training/` | Trains the three models for each resampling and feature variant |
| 4 | `4. Bias Detection/` | Computes the fairness metrics for each trained model |
| 5 | `5. Final Analysis/` | Combines fairness and performance results into the comparison plots |

The prepared splits (`dataset/`) and trained models (`models/`) are
included, so steps 1 to 3 can be skipped. The original hyperparameter grid
searches are not in the notebooks; they use the parameters those searches
selected.

Start with the two notebooks in `5. Final Analysis/` for the results, and
the `base` notebooks in steps 1 and 2 for how the data was handled.

### Requirements

Python 3 with `pandas`, `numpy`, `scipy`, `scikit-learn`, `xgboost`,
`torch`, `aif360`, `shap`, `matplotlib`, `seaborn`, `joblib`, and `tqdm`.

## Data

`dataset/diabetic_data.csv` is the *Diabetes 130-US Hospitals for Years
1999-2008* dataset from the UCI Machine Learning Repository, distributed
under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
licence. The other files in `dataset/` are derived from it.

> Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). Diabetes 130-US
> Hospitals for Years 1999-2008 [Dataset]. UCI Machine Learning Repository.
> https://doi.org/10.24432/C5230J

> Strack, B., DeShazo, J., Gennings, C., Olmo, J., Ventura, S., Cios, K., &
> Clore, J. (2014). Impact of HbA1c Measurement on Hospital Readmission
> Rates: Analysis of 70,000 Clinical Database Patient Records. *BioMed
> Research International*, 2014.
