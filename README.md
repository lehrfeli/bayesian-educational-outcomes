# Bayesian Approaches to Understanding Educational Outcomes

Bayesian regression and MCMC-based mean estimation applied to a public school student performance dataset (~30,000 students), examining which demographic and behavioral factors predict Math, Reading, and Writing exam scores — and whether differences by gender and test preparation are statistically meaningful.

## Why Bayesian

Frequentist regression gives you point estimates with p-values. Bayesian regression gives you full posterior distributions over each coefficient, which means you can directly ask "what's the probability this predictor has a positive effect?" rather than constructing a null hypothesis and hoping to reject it. The 95% credible intervals here have a straightforward interpretation: there's a 95% posterior probability that the true coefficient falls in that range, given the data and prior.

The MCMC section (JAGS) takes this further by estimating the full posterior distribution for each subgroup's mean score, then using Bayes Factors to quantify how much the data favor a difference between groups — not just whether a p-value crosses an arbitrary threshold.

## Data

`data/exam_dataset.csv` — public school student records with the following variables:

| Variable | Type | Description |
|---|---|---|
| Gender | Categorical | female / male |
| EthnicGroup | Categorical | group A–E |
| ParentEduc | Categorical | highest parental education level |
| LunchType | Categorical | standard / free/reduced (proxy for SES) |
| TestPrep | Categorical | completed test prep course / none |
| ParentMaritalStatus | Categorical | married / single / divorced / widowed |
| PracticeSport | Categorical | never / sometimes / regularly |
| IsFirstChild | Binary | yes / no |
| NrSiblings | Numeric | number of siblings |
| TransportMeans | Categorical | school bus / private |
| WklyStudyHours | Categorical | \<5 / 5–10 / \>10 |
| MathScore | Numeric | exam score 0–100 |
| ReadingScore | Numeric | exam score 0–100 |
| WritingScore | Numeric | exam score 0–100 |

Missing data ranged from 2–10% across variables, handled via predictive imputation (see below).

## Methodology

### 1. Predictive imputation for missing data

Rather than dropping rows with missing values or using simple mean imputation, missing values were filled using predictive models trained on the complete cases. For each variable with NAs, two models were trained and evaluated on a held-out test set: a parametric model (linear regression for numeric variables, logistic or multinomial regression for categorical) and a Random Forest. Whichever performed better was used to impute the missing values.

Approximately 2,200 rows couldn't be fully imputed and were excluded from the main model training — but were repurposed as a held-out evaluation set for the simplified models, which is a nice side effect of this approach.

### 2. Full Bayesian regression

Three Bayesian linear regression models were fit (one per subject) using `stan_glm` from `rstanarm`, with a `normal(0, 2)` prior on all coefficients. Credible intervals at 95% were used to identify significant predictors — any variable whose credible interval included zero was considered non-significant and excluded from the simplified model.

### 3. Simplified models and evaluation

Simplified models using only significant predictors were re-trained on a 70/30 split of the held-out imputation rows, then evaluated on the test set. Results:

| Model | RMSE | MAE | Correlation |
|---|---|---|---|
| Math | 6.25 | 5.00 | 0.91 |
| Reading | 4.15 | 3.42 | 0.96 |
| Writing | 3.46 | 2.80 | 0.98 |

All three models predicted scores within about 3–5 points on average. The Writing model was both the most accurate and the most parsimonious (fewest predictors).

### 4. JAGS MCMC — mean score estimation

A simple normal model was fit in JAGS for each subject's mean score, with a vague uniform prior on mu (0–100) and a weakly informative gamma prior on precision. Models were run with 3 chains, 1,000 burn-in iterations, and 5,000 sampling iterations. 95% HPD intervals were computed from the combined posterior.

This was repeated for subgroups defined by Gender and TestPrep. Key findings from the posterior credible intervals:

**Gender:** Males score higher in Math (~69 vs ~66); females score higher in Reading (~73 vs ~66) and Writing (~73 vs ~64). All differences confirmed as statistically meaningful via Bayes Factors.

**Test Preparation:** Students who completed test prep scored higher across all three subjects. The effect was most pronounced in Reading and Writing, less so in Math.

## Significant Predictors

Variables identified as significant (95% credible interval excluding zero) per subject:

| Predictor | Math | Reading | Writing |
|---|---|---|---|
| Gender | ✓ | ✓ | ✓ |
| Parent Education | ✓ | ✓ | ✓ |
| Lunch Type (SES proxy) | ✓ | ✓ | — |
| Test Prep | ✓ | ✓ | ✓ |
| Practice Sport | ✓ | ✓ | ✓ |
| Weekly Study Hours | ✓ | ✓ | — |
| Cross-subject scores | ✓ | ✓ | ✓ |

## Repo structure

```
analysis.R          full cleaned analysis script (data loading through hypothesis testing)
Project.Rmd         R Markdown source for the rendered report
data/
  exam_dataset.csv  student performance dataset
figures/            plots generated during analysis (actual vs. predicted, MCMC traces)
```

## Running the analysis

**Dependencies:** R 4.x, plus JAGS installed separately ([mcmc-jags.sourceforge.io](https://mcmc-jags.sourceforge.io))

Install R packages:
```r
install.packages(c(
  "dplyr", "ggplot2", "naniar", "caret", "nnet",
  "randomForest", "rstanarm", "rjags", "coda", "BayesFactor"
))
```

Then run:
```r
source("analysis.R")
```

Or knit `Project.Rmd` in RStudio to reproduce the full rendered report.

**Note:** `stan_glm` models (rstanarm) run Stan under the hood and take several minutes each. The JAGS models are faster. Total runtime is roughly 20–40 minutes depending on hardware.

## Limitations

- The imputation approach trains a separate predictive model per variable, which is computationally expensive and may introduce its own model error into the imputations. Multiple imputation (e.g. `mice`) would be a more principled approach.
- The "cross-subject scores" being significant predictors (e.g. ReadingScore predicting MathScore) reflects genuine correlation between subjects but also means the simplified models aren't fully independent — worth flagging if using these coefficients to inform policy rather than just predict scores.
- Simplifying the models by removing predictors with credible intervals containing zero is a reasonable heuristic but not the same as formal Bayesian model selection (e.g. LOO-CV or WAIC comparison).

---

*Originally completed as a final project for Bayesian Statistics (Georgia Tech, ISYE 6420).*
