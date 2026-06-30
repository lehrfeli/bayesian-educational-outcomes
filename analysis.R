# Bayesian Approaches to Understanding Educational Outcomes
# Georgia Tech ISYE 6420 — Bayesian Statistics
#
# Applies Bayesian regression and MCMC-based mean estimation to a public school
# student performance dataset (~30,000 students), examining how demographic and
# behavioral factors predict exam scores in Math, Reading, and Writing.
#
# Analysis pipeline:
#   1. EDA and missing data visualization
#   2. Predictive imputation (linear/logistic/multinomial vs. Random Forest,
#      best performer selected per variable)
#   3. Full Bayesian linear regression via rstanarm (stan_glm) for each subject
#   4. Model simplification using 95% credible intervals
#   5. Simplified model evaluation on held-out data
#   6. JAGS-based MCMC analysis of mean scores, stratified by Gender and TestPrep
#   7. Bayesian hypothesis testing via BayesFactor
#
# Run from the project root. Requires JAGS to be installed separately:
#   https://mcmc-jags.sourceforge.io
#
# R packages: see README.md for installation instructions.

library(dplyr)
library(ggplot2)
library(naniar)
library(caret)
library(nnet)
library(randomForest)
library(rstanarm)
library(rjags)
library(coda)
library(BayesFactor)


# =============================================================================
# 1. Load and Clean Data
# =============================================================================

exam.data <- read.csv("data/exam_dataset.csv")

# Drop index column added by CSV export
exam.data <- exam.data[, -1]

# Convert empty strings to NA
exam.data <- exam.data %>%
  mutate(across(c(-NrSiblings, -MathScore, -ReadingScore, -WritingScore),
                ~na_if(., "")))


# =============================================================================
# 2. Visualize Missing Data
# =============================================================================

missing.plot <- vis_miss(exam.data)
missing.plot


# =============================================================================
# 3. Encode Categorical Variables as Factors
# =============================================================================

exam.data$Gender              <- factor(exam.data$Gender,              levels = unique(exam.data$Gender))
exam.data$EthnicGroup         <- factor(exam.data$EthnicGroup)
exam.data$ParentEduc          <- factor(exam.data$ParentEduc,          levels = unique(exam.data$ParentEduc))
exam.data$LunchType           <- factor(exam.data$LunchType,           levels = unique(exam.data$LunchType))
exam.data$TestPrep            <- factor(exam.data$TestPrep,            levels = unique(exam.data$TestPrep))
exam.data$ParentMaritalStatus <- factor(exam.data$ParentMaritalStatus, levels = unique(exam.data$ParentMaritalStatus))
exam.data$PracticeSport       <- factor(exam.data$PracticeSport,       levels = unique(exam.data$PracticeSport))
exam.data$IsFirstChild        <- factor(exam.data$IsFirstChild,        levels = unique(exam.data$IsFirstChild))
exam.data$TransportMeans      <- factor(exam.data$TransportMeans,      levels = unique(exam.data$TransportMeans))
exam.data$WklyStudyHours      <- factor(exam.data$WklyStudyHours,      levels = unique(exam.data$WklyStudyHours))


# =============================================================================
# 4. Predictive Imputation Function
# =============================================================================
# For each variable with missing values, trains both a parametric model
# (linear regression for numeric, logistic/multinomial for categorical) and a
# Random Forest, evaluates each on a held-out test set, and uses whichever
# model performed better to fill in the NAs.

impute_data <- function(data, columns_vector) {

  start_time <- Sys.time()
  complete_cases <- na.omit(data)

  for (variable in columns_vector) {

    set.seed(123)
    train.ind <- createDataPartition(
      complete_cases[, which(colnames(complete_cases) == variable)],
      p = 0.7, list = FALSE
    )

    train.set <- complete_cases[train.ind, ]
    test.set  <- complete_cases[-train.ind, ]

    model_formula <- as.formula(paste(variable, "~ ."))

    # Select parametric model based on variable type
    if (is.numeric(data[, variable])) {
      linear_model <- lm(model_formula, data = train.set)
      print(paste0("Using Linear Model for ", variable))

    } else if (length(unique(data[, variable])) == 2) {
      linear_model <- glm(model_formula, data = train.set, family = binomial(link = "logit"))
      print(paste0("Using Binomial Logistic Model for ", variable))

    } else {
      linear_model <- multinom(model_formula, data = train.set)
      print(paste0("Using Multinomial Logistic for ", variable))
    }

    forest_model <- randomForest(model_formula, data = train.set, ntree = 500,
                                  mtry = 3, importance = TRUE, na.action = na.exclude)

    new_test_data   <- test.set %>% select(-all_of(variable))
    lm_predictions  <- predict(linear_model, newdata = new_test_data)
    rf_predictions  <- predict(forest_model, newdata = new_test_data)

    lm_accuracy <- with(test.set, mean(get(variable) == lm_predictions))
    rf_accuracy <- with(test.set, mean(get(variable) == rf_predictions))

    print(paste0(variable, " lm accuracy: ", lm_accuracy))
    print(paste0(variable, " RF accuracy: ", rf_accuracy))

    NA_data <- data %>% filter(is.na(.data[[variable]]))

    if (lm_accuracy > rf_accuracy) {
      lm_predictions <- predict(linear_model, newdata = NA_data)
      data[[variable]][which(is.na(data[[variable]]))] <- lm_predictions
      print(paste0("Used Linear/Logistic for ", variable, " (accuracy: ", lm_accuracy, ")"))
    } else {
      rf_predictions <- predict(forest_model, newdata = NA_data)
      data[[variable]][is.na(data[[variable]])] <- rf_predictions
      print(paste0("Used Random Forest for ", variable, " (accuracy: ", rf_accuracy, ")"))
    }
  }

  print(paste("Imputation time:", round(difftime(Sys.time(), start_time, units = "secs"), 1), "seconds"))
  return(data)
}


# =============================================================================
# 5. Impute Missing Values
# =============================================================================

# Exclude variables that have no NAs or are the response variables
remaining_columns  <- !colnames(exam.data) %in%
  c("LunchType", "Gender", "MathScore", "ReadingScore", "WritingScore")
remaining_colnames <- colnames(exam.data[, remaining_columns])

imputed_data <- impute_data(exam.data, remaining_colnames)

# Visualize missing data post-imputation
vis_miss(imputed_data)

# ~2,200 rows still missing after imputation — set aside for simplified model evaluation
new_data    <- na.omit(imputed_data)
rows_with_na <- !complete.cases(imputed_data)
na_data      <- imputed_data[rows_with_na, ]

# Encode remaining binary/ordinal factors as numeric for stan_glm
new_data$LunchType <- as.numeric(factor(new_data$LunchType,
                                         levels = c("free/reduced", "standard"))) - 1
new_data$TestPrep  <- as.numeric(factor(new_data$TestPrep,
                                         levels = c("none", "completed"))) - 1
new_data$PracticeSport <- as.numeric(factor(new_data$PracticeSport,
                                              levels = c("never", "sometimes", "regularly"))) - 1
new_data$IsFirstChild  <- as.numeric(factor(new_data$IsFirstChild,
                                              levels = c("no", "yes"))) - 1
new_data$ParentMaritalStatus <- as.numeric(factor(new_data$ParentMaritalStatus,
                                                    levels = c("divorced", "widowed", "single", "married"))) - 1


# =============================================================================
# 6. Full Bayesian Linear Regression (via rstanarm)
# =============================================================================
# Fit a full model for each subject using all predictors.
# Credible intervals determine which predictors are kept in the simplified model.

model.math    <- stan_glm(MathScore    ~ ., data = new_data, family = gaussian(), prior = normal(0, 2))
model.reading <- stan_glm(ReadingScore ~ ., data = new_data, family = gaussian(), prior = normal(0, 2))
model.writing <- stan_glm(WritingScore ~ ., data = new_data, family = gaussian(), prior = normal(0, 2))

print(posterior_interval(model.math,    prob = 0.95))
print(posterior_interval(model.reading, prob = 0.95))
print(posterior_interval(model.writing, prob = 0.95))

# Significant predictors (credible interval excludes 0):
# Math:    Gender, ParentEduc, LunchType, TestPrep, PracticeSport, WklyStudyHours, ReadingScore, WritingScore
# Reading: Gender, ParentEduc, LunchType, TestPrep, PracticeSport, WklyStudyHours, MathScore, WritingScore
# Writing: Gender, ParentEduc, TestPrep, PracticeSport, MathScore, ReadingScore


# =============================================================================
# 7. Simplified Bayesian Models (evaluated on held-out NA rows)
# =============================================================================
# Re-train simplified models using only significant predictors, evaluated
# on the ~2,200 rows excluded earlier due to NA values.

## --- Math Model ---

mathScore.data <- na.omit(na_data %>%
  select(Gender, ParentEduc, LunchType, TestPrep, PracticeSport,
         WklyStudyHours, ReadingScore, WritingScore, MathScore))

set.seed(123)
math.train.ind <- createDataPartition(mathScore.data$MathScore, p = 0.7, list = FALSE)
math.train.set <- mathScore.data[math.train.ind, ]
math.test.set  <- mathScore.data[-math.train.ind, ]

model.math.simplified <- stan_glm(
  MathScore ~ Gender + ParentEduc + LunchType + TestPrep + PracticeSport +
    WklyStudyHours + ReadingScore + WritingScore,
  data = math.train.set, family = gaussian(), prior = normal(0, 2)
)

print(posterior_interval(model.math.simplified, prob = 0.95))

posterior_pred_math <- posterior_predict(
  model.math.simplified,
  newdata = math.test.set[, -which(names(math.test.set) == "MathScore")]
)
predicted_means_math  <- apply(posterior_pred_math, 2, mean)
actual_math_scores    <- math.test.set$MathScore

cat("Math MSE: ",  mean((predicted_means_math - actual_math_scores)^2), "\n")
cat("Math RMSE:", sqrt(mean((predicted_means_math - actual_math_scores)^2)), "\n")
cat("Math MAE: ",  mean(abs(predicted_means_math - actual_math_scores)), "\n")
cat("Math Correlation:", cor(predicted_means_math, actual_math_scores), "\n")

ggplot(data.frame(Actual = actual_math_scores, Predicted = predicted_means_math),
       aes(x = Actual, y = Predicted)) +
  geom_point(alpha = 0.5) +
  geom_smooth(method = "lm", color = "red") +
  ggtitle("Actual vs. Predicted Math Scores") +
  theme_minimal()


## --- Reading Model ---

readingScore.data <- na.omit(na_data %>%
  select(Gender, ParentEduc, LunchType, TestPrep, PracticeSport,
         WklyStudyHours, MathScore, WritingScore, ReadingScore))

set.seed(123)
reading.train.ind <- createDataPartition(readingScore.data$ReadingScore, p = 0.7, list = FALSE)
reading.train.set <- readingScore.data[reading.train.ind, ]
reading.test.set  <- readingScore.data[-reading.train.ind, ]

model.reading.simplified <- stan_glm(
  ReadingScore ~ Gender + ParentEduc + LunchType + TestPrep + PracticeSport +
    WklyStudyHours + MathScore + WritingScore,
  data = reading.train.set, family = gaussian(), prior = normal(0, 2)
)

print(posterior_interval(model.reading.simplified, prob = 0.95))

posterior_pred_reading <- posterior_predict(
  model.reading.simplified,
  newdata = reading.test.set[, -which(names(reading.test.set) == "ReadingScore")]
)
predicted_means_reading <- apply(posterior_pred_reading, 2, mean)
actual_reading_scores   <- reading.test.set$ReadingScore

cat("Reading MSE: ",  mean((predicted_means_reading - actual_reading_scores)^2), "\n")
cat("Reading RMSE:", sqrt(mean((predicted_means_reading - actual_reading_scores)^2)), "\n")
cat("Reading MAE: ",  mean(abs(predicted_means_reading - actual_reading_scores)), "\n")
cat("Reading Correlation:", cor(predicted_means_reading, actual_reading_scores), "\n")

ggplot(data.frame(Actual = actual_reading_scores, Predicted = predicted_means_reading),
       aes(x = Actual, y = Predicted)) +
  geom_point(alpha = 0.5) +
  geom_smooth(method = "lm", color = "red") +
  ggtitle("Actual vs. Predicted Reading Scores") +
  theme_minimal()


## --- Writing Model ---

writingScore.data <- na.omit(na_data %>%
  select(Gender, ParentEduc, TestPrep, PracticeSport,
         MathScore, ReadingScore, WritingScore))

set.seed(123)
writing.train.ind <- createDataPartition(writingScore.data$WritingScore, p = 0.7, list = FALSE)
writing.train.set <- writingScore.data[writing.train.ind, ]
writing.test.set  <- writingScore.data[-writing.train.ind, ]

model.writing.simplified <- stan_glm(
  WritingScore ~ Gender + ParentEduc + TestPrep + PracticeSport +
    MathScore + ReadingScore,
  data = writing.train.set, family = gaussian(), prior = normal(0, 2)
)

print(posterior_interval(model.writing.simplified, prob = 0.95))

posterior_pred_writing <- posterior_predict(
  model.writing.simplified,
  newdata = writing.test.set[, -which(names(writing.test.set) == "WritingScore")]
)
predicted_means_writing <- apply(posterior_pred_writing, 2, mean)
actual_writing_scores   <- writing.test.set$WritingScore

cat("Writing MSE: ",  mean((predicted_means_writing - actual_writing_scores)^2), "\n")
cat("Writing RMSE:", sqrt(mean((predicted_means_writing - actual_writing_scores)^2)), "\n")
cat("Writing MAE: ",  mean(abs(predicted_means_writing - actual_writing_scores)), "\n")
cat("Writing Correlation:", cor(predicted_means_writing, actual_writing_scores), "\n")

ggplot(data.frame(Actual = actual_writing_scores, Predicted = predicted_means_writing),
       aes(x = Actual, y = Predicted)) +
  geom_point(alpha = 0.5) +
  geom_smooth(method = "lm", color = "red") +
  ggtitle("Actual vs. Predicted Writing Scores") +
  theme_minimal()


# =============================================================================
# 8. JAGS MCMC — Bayesian Analysis of Mean Test Scores
# =============================================================================
# Estimate posterior distributions for mean scores (mu) and precision (tau)
# using JAGS with a vague uniform prior on mu (0–100) and a weakly informative
# gamma prior on tau. Repeated for full dataset and stratified by Gender and
# TestPrep. Hypothesis testing uses Bayes Factors via BayesFactor package.

run_jags_mean_model <- function(score_vector, score_name) {
  model_string <- sprintf("
  model {
    mu  ~ dunif(0, 100)
    tau ~ dgamma(0.01, 0.01)
    for (i in 1:N) {
      %s[i] ~ dnorm(mu, tau)
    }
  }", score_name)

  data_list  <- setNames(list(score_vector, length(score_vector)), c(score_name, "N"))
  init_fn    <- function() list(mu = mean(score_vector), tau = 1 / var(score_vector))

  jags_model <- jags.model(textConnection(model_string), data = data_list,
                             inits = init_fn, n.chains = 3)
  update(jags_model, n.iter = 1000)
  samples <- coda.samples(jags_model, variable.names = c("mu", "tau"), n.iter = 5000)

  combined <- as.mcmc(do.call(rbind, samples))
  print(HPDinterval(combined))
  return(samples)
}

## Math scores
run_jags_mean_model(exam.data$MathScore,    "MathScore")
run_jags_mean_model(filter(exam.data, Gender == "female")$MathScore, "MathScore")
run_jags_mean_model(filter(exam.data, Gender == "male")$MathScore,   "MathScore")
run_jags_mean_model(filter(exam.data, TestPrep == "none")$MathScore,      "MathScore")
run_jags_mean_model(filter(exam.data, TestPrep == "completed")$MathScore,  "MathScore")

print(ttestBF(formula = MathScore ~ Gender,  data = exam.data))
print(ttestBF(formula = MathScore ~ TestPrep, data = na.omit(exam.data)))

## Reading scores
run_jags_mean_model(exam.data$ReadingScore,    "ReadingScore")
run_jags_mean_model(filter(exam.data, Gender == "female")$ReadingScore, "ReadingScore")
run_jags_mean_model(filter(exam.data, Gender == "male")$ReadingScore,   "ReadingScore")
run_jags_mean_model(filter(exam.data, TestPrep == "none")$ReadingScore,     "ReadingScore")
run_jags_mean_model(filter(exam.data, TestPrep == "completed")$ReadingScore, "ReadingScore")

print(ttestBF(formula = ReadingScore ~ Gender,  data = exam.data))
print(ttestBF(formula = ReadingScore ~ TestPrep, data = na.omit(exam.data)))

## Writing scores
run_jags_mean_model(exam.data$WritingScore,    "WritingScore")
run_jags_mean_model(filter(exam.data, Gender == "female")$WritingScore, "WritingScore")
run_jags_mean_model(filter(exam.data, Gender == "male")$WritingScore,   "WritingScore")
run_jags_mean_model(filter(exam.data, TestPrep == "none")$WritingScore,     "WritingScore")
run_jags_mean_model(filter(exam.data, TestPrep == "completed")$WritingScore, "WritingScore")

print(ttestBF(formula = WritingScore ~ Gender,  data = exam.data))
print(ttestBF(formula = WritingScore ~ TestPrep, data = na.omit(exam.data)))
