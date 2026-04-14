# Predicting Release Risk and Experiment Outcomes Using Early Signals

**Author:** Nithya Priya Ramasubramaniyan  
**Program:** UC Berkeley Professional Certificate in Machine Learning and Artificial Intelligence  
**Capstone Project — Assignments 20.1 & 24.1**

**Notebooks:**
- [Assignment 20.1 — EDA & Baseline Model](notebooks/1_EDA_and_Baseline.ipynb)
- [Assignment 24.1 — Full Modeling & Final Report](notebooks/2_Modeling_Final.ipynb)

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

> **Data files:** Both datasets are included in the `data/` folder. Clone the repo and run the notebooks directly — no separate downloads needed.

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

---

## Final Modeling Results (Assignment 24.1)

### Approach

Three models were compared for each dataset using 5-fold stratified cross-validation and GridSearchCV hyperparameter tuning:

1. **Logistic Regression (Baseline)** — untuned, `class_weight='balanced'`
2. **Logistic Regression (Tuned)** — GridSearchCV over regularization strength `C` and penalty type (`l1`/`l2`)
3. **Random Forest (Tuned)** — GridSearchCV over tree depth, number of estimators, and leaf size

---

### CM1: Software Defect Prediction — Full Results

| Model | ROC-AUC (Test) | ROC-AUC (CV) | CV Std | Recall | F1 |
|-------|---------------|-------------|--------|--------|----|
| LR Baseline | 0.682 | 0.816 | ±0.075 | 0.50 | 0.256 |
| LR Tuned (`C=0.1, l2`) | 0.681 | **0.827** | ±0.082 | 0.50 | 0.270 |
| Random Forest (`depth=5, n=300`) | 0.656 | 0.780 | ±0.085 | 0.50 | **0.323** |

![CM1 Model Comparison](images/cm1_model_comparison.png)

**Key finding:** On the small CM1 dataset (498 rows), all three models achieve the same recall (0.50) for the defective class. The tuned Logistic Regression achieves the best cross-validated AUC (0.827), while the Random Forest produces the best F1 (0.323) — meaning it is better at balancing precision and recall when flagging risky modules. The small dataset limits generalizability, but the signal is consistent.

---

### A/B Testing: Conversion Prediction — Full Results

| Model | ROC-AUC (Test) | ROC-AUC (CV) | CV Std | Recall | F1 |
|-------|---------------|-------------|--------|--------|----|
| LR Baseline | 0.860 | 0.857 | ±0.003 | 0.815 | 0.152 |
| LR Tuned (`C=100, l1`) | 0.860 | 0.857 | ±0.003 | 0.815 | 0.152 |
| Random Forest (`depth=5, n=200`) | **0.861** | **0.858** | ±0.004 | 0.805 | **0.161** |

![A/B Model Comparison](images/ab_model_comparison.png)

**Key finding:** All three models converge to near-identical performance on the A/B dataset — a result of the limited feature set (8 features). The Random Forest edges ahead on both test AUC (0.861) and F1 (0.161). The extremely tight CV standard deviation (±0.003–0.004) confirms stable, reliable learning across folds.

---

### Final Performance Heatmap

![Final Results Heatmap](images/final_results_heatmap.png)

---

### SHAP Analysis — What Actually Drives the Predictions

#### CM1: Software Defect Risk Drivers

![CM1 SHAP Global](images/cm1_shap_global.png)

The SHAP beeswarm reveals which complexity metrics most consistently push predictions toward "defective":

![CM1 SHAP Beeswarm](images/cm1_shap_beeswarm.png)

For an individual high-risk module, the waterfall chart shows the exact decision trail:

![CM1 SHAP Waterfall](images/cm1_shap_waterfall.png)

**Plain-language finding:** Modules with high cyclomatic complexity, high branch counts, and poor comment density are consistently the highest-risk. These three signals alone account for the majority of the model's risk assignments — meaning a pre-release checklist targeting just these metrics would capture most of the predictive value without any ML infrastructure.

#### A/B Testing: Conversion Drivers

![A/B SHAP Global](images/ab_shap_global.png)

![A/B SHAP Beeswarm](images/ab_shap_beeswarm.png)

![A/B SHAP Waterfall](images/ab_shap_waterfall.png)

**Plain-language finding:** Ad group assignment and total ad exposure are the two strongest drivers of conversion probability — as expected. But the SHAP analysis surfaces a subtler insight: *timing matters as much as volume*. The hour of peak exposure and day of week each contribute meaningful SHAP values independent of the ad count. Users exposed during evening hours on weekdays convert at a higher rate than those exposed at the same volume during other times.

---

## What This Means — For a Non-Technical Reader

You don't need to understand machine learning to use these results. Here is what the analysis found, in plain terms:

### For Engineering Teams
> Before any code ships, every module in your codebase can be assigned a defect-risk score based purely on its complexity — how many decision branches it has, how long it is, and how well-commented it is. You do not need to read every line of code. You focus review time on the top 10% highest-risk modules. The model tells you where to look.

### For Product and Marketing Teams
> After the first few days of an A/B experiment, the model can estimate how likely each user in the experiment is to convert. If the share of high-probability converters is heavily skewed toward one group early on, that is a leading signal about where the experiment is heading — days before your statistical threshold is reached. You can act on this signal to make earlier go/no-go decisions.

### Next Steps and Recommendations

1. **Expand the defect dataset** — 498 modules is a small sample. Combining CM1 with other NASA PROMISE datasets (JM1, KC1, PC1) would improve model generalizability and reliability
2. **Enrich the A/B feature set** — adding session history, device type, geography, and prior behavioral signals would meaningfully sharpen conversion predictions beyond the 8 features currently available
3. **Build a live scoring pipeline** — automate model inference so risk scores are computed and surfaced nightly, without manual steps, integrated directly into code review and experiment dashboards
4. **Calibrate decision thresholds** — work with engineering and product stakeholders to set precision/recall trade-offs appropriate for each use case (e.g., how many false alarms are acceptable to avoid missing one real defect)
5. **Validate with a controlled experiment** — run a prospective study: direct code review to model-flagged modules and measure whether post-release defect rates actually decrease compared to a control group

---

## Project Organization

```
capstone_project/
├── README.md                          ← This file
├── data/
│   ├── cm1.csv                        ← NASA CM1 software defect dataset
│   └── marketing_ab_testing.csv       ← Kaggle A/B testing dataset
├── images/                            ← All charts and visualizations (19 total)
└── notebooks/
    ├── 1_EDA_and_Baseline.ipynb       ← Assignment 20.1: EDA + baseline model
    └── 2_Modeling_Final.ipynb         ← Assignment 24.1: Full models + SHAP
```

### Notebooks
- **[1_EDA_and_Baseline.ipynb](notebooks/1_EDA_and_Baseline.ipynb)** — Full EDA, data cleaning, feature engineering, and Logistic Regression baseline for both datasets (Assignment 20.1)
- **[2_Modeling_Final.ipynb](notebooks/2_Modeling_Final.ipynb)** — Tuned Logistic Regression, Random Forest with GridSearchCV, SHAP global and local analysis, and final business recommendations (Assignment 24.1)
