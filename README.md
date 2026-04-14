# Predicting Release Risk and Experiment Outcomes Using Early Signals

**Author:** Nith  
**Program:** UC Berkeley Professional Certificate in Machine Learning and Artificial Intelligence  
**Capstone Project — Assignments 20.1 & 24.1**

**Notebooks:**
- [Assignment 20.1 — EDA & Baseline Model](notebooks/1_EDA_and_Baseline.ipynb)
- [Assignment 24.1 — Full Modeling & Final Report](notebooks/2_Modeling_Final.ipynb) *(in progress)*

---

## Research Question

> *Can supervised machine learning models use early signals from software quality metrics and A/B experiment data to predict post-release defect risk and the likelihood of a statistically significant positive outcome — enabling earlier and more informed release decisions?*

---

## Executive Summary

In large technology organizations, software releases and product experiments are some of the most consequential — and costly — decisions engineering and product teams make. A failed release can mean production outages, customer-facing bugs, and expensive rollbacks. A poorly timed experiment can mean weeks of engineering effort committed to a change that was unlikely to succeed from the very beginning.

This project asks a direct, high-value question: **can we see trouble coming earlier?**

Using two publicly available datasets, we trained supervised machine learning models to answer this question from two angles:

1. **Software Defect Prediction (NASA CM1):** Can pre-release code complexity metrics predict which software modules will contain defects?
2. **A/B Experiment Conversion Prediction (Marketing A/B):** Can early experiment signals — ad exposure volume, timing, and group assignment — predict whether a user will convert?

**The answer to both questions is yes.**

A Logistic Regression baseline model achieved a **ROC-AUC of 0.82 (cross-validated)** on the software defect dataset and **0.86 (cross-validated)** on the A/B experiment dataset — both significantly above the 0.50 baseline of random chance. This confirms that early signals carry meaningful predictive value before outcomes are known.

In the final modeling phase (Module 24), these baselines will be challenged by Random Forest models with hyperparameter tuning and SHAP explainability analysis, which will identify the specific features that most strongly drive risk — giving engineering and product teams a concise, actionable list of early warning signals.

---

## Rationale

Today, most engineering and product teams absorb the cost of uncertainty by waiting: waiting for statistical thresholds to be crossed, waiting for enough data to accumulate, or waiting for defects to surface in production before acting. This reactive approach has real costs:

- **Failed releases** require rollbacks, incident response, and downstream customer trust erosion
- **Underpowered experiments** consume engineering resources for weeks before confirming what early data may have already indicated
- **Code review** is often applied uniformly rather than concentrated on high-risk modules

If predictive models can identify at-risk modules and low-probability experiments *before* full commitment of resources, the implications are concrete:

- Product managers can make go/no-go decisions days or weeks sooner
- Engineering teams can focus code review on the modules most likely to introduce defects
- Testing teams can flag experiments with low probability of success before resources are fully committed

The motivation is directly informed by real-world experimentation environments at companies like Amazon, Meta, and Google, where the scale of releases and experiments makes even marginal improvements in prediction accuracy valuable across hundreds of concurrent decisions.

---

## Data Sources

| Dataset | Source | Rows | Features | Target |
|---------|--------|------|----------|--------|
| NASA CM1 Software Defects | [NASA PROMISE Repository](https://github.com/ApoorvaKrisna/NASA-promise-dataset-repository/blob/main/cm1.csv) | 498 | 21 complexity metrics | `defects` (True/False) |
| Marketing A/B Testing | [Kaggle — Favio Vázquez](https://www.kaggle.com/datasets/faviovaz/marketing-ab-testing) | 588,101 | 5 experiment signals | `converted` (True/False) |

> **Note on data files:** `cm1.csv` is included in this repository. `marketing_ab_testing.csv` is not tracked due to file size (21MB) — download it from the Kaggle link above and place it in the `data/` folder before running the notebooks.

### Dataset 1: NASA CM1
The CM1 dataset contains static code metrics — Halstead complexity measures and McCabe cyclomatic complexity — computed from a real NASA spacecraft instrument software project. Each row is a software module (function). All metrics are computed *before* testing or deployment, making this a genuine early-signal prediction task.

**Class distribution:** 449 non-defective modules (90.2%) vs. 49 defective modules (9.8%)

### Dataset 2: Marketing A/B Testing
This dataset records 588,101 users from an advertising experiment. Users were assigned to see either an advertisement (`ad` group) or a public service announcement (`psa` control group). The dataset includes ad exposure counts and peak timing signals.

**Class distribution:** 573,258 non-converters (97.5%) vs. 14,843 converters (2.5%)  
**Conversion by group:** Ad group converted at 2.55% vs. PSA control at 1.79%

---

## Methodology

### Framework
Both datasets were analyzed using the CRISP-DM process (Cross-Industry Standard Process for Data Mining):
1. Business Understanding → 2. Data Understanding → 3. Data Preparation → 4. Modeling → 5. Evaluation → 6. Deployment

### Evaluation Metric Rationale
Both datasets have significant class imbalance, making **accuracy a misleading metric**. A model predicting "no defect" for every CM1 module would score 90% accuracy while being completely useless. We use:

- **ROC-AUC**: Measures the model's ability to rank positive cases above negative cases across all decision thresholds — robust to class imbalance and the primary metric
- **Recall**: Prioritizes catching true positives (defective modules, converting users) even at the cost of some false positives — missing a defect or a conversion opportunity is the costlier error
- **F1-score**: Harmonic mean of precision and recall, balances both concerns

### Train/Test Strategy
- 80/20 stratified train/test split (preserves class ratios in both sets)
- 5-fold stratified cross-validation for robust performance estimation
- `class_weight='balanced'` applied in Logistic Regression to compensate for imbalance
- Fixed `random_state=42` throughout for full reproducibility

---

## Exploratory Data Analysis

### CM1: Software Metrics EDA

Defective modules consistently showed **higher values across all complexity metrics**:

![CM1 Feature Distributions](images/cm1_feature_distributions.png)

Box plot analysis confirms the pattern across three key metrics:

![CM1 Box Plots](images/cm1_boxplots.png)

The correlation heatmap revealed strong multicollinearity among Halstead metrics (r > 0.95 between volume, length, effort, and time). This was addressed through feature engineering:

![CM1 Correlation Heatmap](images/cm1_correlation_heatmap.png)

**Engineered features added:**
- `comment_ratio` — proportion of lines that are comments (proxy for documentation quality)
- `code_ratio` — proportion of non-blank lines that are code
- `complexity_per_loc` — cyclomatic complexity normalized by module size
- `essential_ratio` — essential vs. total complexity (measures how "structured" the code is)
- `branch_per_loc` — branch density per line of code

### A/B Testing: Experiment Signal EDA

The ad group converted at a meaningfully higher rate than the control group:

![A/B Conversion Overview](images/ab_conversion_overview.png)

Users who converted saw more ads on average, and conversion rates varied by day of week and hour of day — confirming that timing signals carry predictive value:

![A/B Temporal Patterns](images/ab_temporal_patterns.png)

An interactive Plotly chart reveals a dose-response relationship between ad exposure volume and conversion — conversion rises steeply in lower deciles and flattens at high exposure, indicating diminishing returns:

![Conversion Rate by Ad Exposure Decile](images/ab_plotly_conversion_decile.png)

**Engineered features added:**
- `is_ad_group` — binary flag for ad vs. PSA exposure
- `log_total_ads` — log-transformed ad count (right-skewed distribution)
- `high_ad_exposure` — binary flag for users above 75th percentile in ad exposure
- `day_of_week_num` — ordinal encoding of peak ad day
- `is_weekend` — binary flag for Saturday/Sunday peak exposure
- `hour_bucket` — morning / afternoon / evening / night categorization

---

## Results — Baseline Model (Assignment 20.1)

Both baseline Logistic Regression models were evaluated on held-out test sets and via 5-fold stratified cross-validation.

### CM1 Defect Prediction — Logistic Regression Baseline

| Metric | Value |
|--------|-------|
| ROC-AUC (test set) | **0.682** |
| ROC-AUC (5-fold CV) | **0.816 ± 0.075** |
| Recall — Defective class | 0.50 |
| F1 — Defective class | 0.26 |

![CM1 Baseline Results](images/cm1_baseline_results.png)

**Interpretation:** The cross-validated ROC-AUC of 0.82 is well above random chance (0.50), confirming that software complexity metrics carry real predictive signal for defect risk. The model catches 50% of defective modules — meaningful for a pre-release screening tool, but with room for improvement. The gap between test-set AUC (0.68) and CV AUC (0.82) is expected on a small dataset (498 rows) and will be addressed with more robust tuning in Module 24.

### A/B Testing Conversion Prediction — Logistic Regression Baseline

| Metric | Value |
|--------|-------|
| ROC-AUC (test set) | **0.860** |
| ROC-AUC (5-fold CV) | **0.857 ± 0.003** |
| Recall — Converted class | 0.81 |
| F1 — Converted class | 0.15 |

![A/B Baseline Results](images/ab_baseline_results.png)

**Interpretation:** The ROC-AUC of 0.86 is strong and highly consistent across folds (std dev of only 0.003), indicating the model is learning genuine patterns rather than overfitting. The model recalls 81% of users who converted — meaning it could theoretically flag 4 out of 5 future converters for targeting. The low F1 (0.15) reflects the extreme class imbalance (2.5% positive rate) rather than poor model quality; at this imbalance ratio, precision will always be low unless thresholds are carefully tuned.

### Overall Conclusion

Both baselines validate the core hypothesis: **early signals do carry predictive value for downstream outcomes.** Early-phase complexity metrics can identify defect-prone modules before code ships. Early experiment signals can identify likely converters before the experiment concludes.

---

## Project Organization

```
capstone_project/
├── README.md                          ← This file
├── data/
│   ├── cm1.csv                        ← NASA CM1 software defect dataset
│   └── marketing_ab_testing.csv       ← Kaggle A/B testing dataset
├── images/                            ← All charts and visualizations
└── notebooks/
    ├── 1_EDA_and_Baseline.ipynb       ← Assignment 20.1: EDA + baseline model
    └── 2_Modeling_Final.ipynb         ← Assignment 24.1: Full models + SHAP (coming)
```

### Notebooks
- **[1_EDA_and_Baseline.ipynb](notebooks/1_EDA_and_Baseline.ipynb)** — Full EDA, data cleaning, feature engineering, and Logistic Regression baseline for both datasets (Assignment 20.1)
- **[2_Modeling_Final.ipynb](notebooks/2_Modeling_Final.ipynb)** — Tuned Logistic Regression, Random Forest, GridSearchCV, SHAP analysis, and final business recommendations (Assignment 24.1 — in progress)

---

## Next Steps (Module 24)

1. **Random Forest Classifier** — capture non-linear relationships between features and outcomes that Logistic Regression misses
2. **GridSearchCV hyperparameter tuning** — systematically optimize both models across key parameters
3. **SHAP (SHapley Additive Explanations)** — identify the specific features driving each prediction, translating model outputs into plain-language risk factors
4. **Model comparison** — side-by-side evaluation of all models on ROC-AUC, F1, Precision, and Recall
5. **Business translation** — convert probability scores into actionable risk tiers (e.g., High / Medium / Low defect risk per module)
