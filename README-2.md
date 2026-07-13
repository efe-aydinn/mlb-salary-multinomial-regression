# MLB Salary Prediction — Multinomial Logistic Regression

A group project predicting MLB player salary tiers from performance stats,
using multinomial logistic regression, stepwise model selection, and
cross-validation. Built in R.

## What it does

Using the classic `Hitters` dataset (career and single-season batting
stats for MLB players), the project:

1. Cleans the data — 58 rows with missing salary values get dropped
   (missingness only shows up in the target variable, and looks completely
   random, so dropping is safer than imputing), then standardizes the
   numeric predictors
2. Turns the continuous `Salary` variable into four tiers — Low,
   Medium-Low, Medium-High, High — split on quartiles
3. Explores the data: ANOVA tests to see which predictors actually
   separate the salary groups, a correlation matrix to catch
   multicollinearity between career and single-season stats, boxplots
   for the strongest predictors (Years, CRBI, PutOuts), plus chi-squared
   and t-tests on a few categorical splits
4. Fits a full multinomial logistic regression model, then runs both
   **forward** and **backward** stepwise selection (via `stepAIC`) to
   find a smaller, more efficient model
5. Evaluates everything two ways — 5-fold cross-validation and an 80/20
   train-test split — to see how well the model generalizes

## What we found

The backward-selected model beat the full model on both evaluation
methods: 61.8% accuracy on 5-fold CV (vs. 58.8% for the full model) and
74% on the 80/20 split (vs. 70%). Trimming out redundant, highly
correlated predictors (a lot of the career stats move together) actually
made the model better at generalizing, not worse.

## Files

- `mlb salary prediction.Rmd` — the full analysis, R Markdown
- `Hitters.csv` — the dataset

## Tools

R · multinomial logistic regression (`nnet`) · stepwise selection (`MASS`) ·
cross-validation (`caret`) · `ggplot2`, `corrplot`, `naniar`

## Running it

Open the `.Rmd` file in RStudio and knit it — all packages used are
loaded at the top (`psych`, `naniar`, `ggplot2`, `corrplot`, `dplyr`,
`nnet`, `MASS`, `caret`). Needs `Hitters.csv` in the same folder.

## Team

Mazhar Can Muradoğlu, Berke Akseki, Efe Aydın
