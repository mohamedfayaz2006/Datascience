# E-Commerce Customer Purchase Behaviour Analysis & Prediction (`PURCHASE LAB`)

> **Note:** All customer records in this project are **synthetically generated** in Python (`seed = 42`) to model realistic e-commerce purchase behaviour and demonstrate an end-to-end Data Science workflow—they are not real customer transactions.

An end-to-end Data Science, Statistics, Mathematical Foundations, Machine Learning, and Interactive Analytics project covering **Tasks 1–8** on a 20,000-record e-commerce customer dataset. The repository includes the complete Python analysis pipeline, an interactive Jupyter Notebook, generated CSV datasets, diagnostic charts, a 27-page PDF report, a 15-slide PowerPoint presentation, and a zero-dependency self-contained web dashboard (**PURCHASE LAB**) featuring an **in-browser CART Decision Tree & Random Forest ML Lab**.

---

## Table of Contents

- [Repository Structure](#repository-structure)
- [Datasets & Schema](#datasets--schema)
  - [Synthetic Dataset Generation Formula](#synthetic-dataset-generation-formula)
  - [Raw Dataset (`ecommerce_raw.csv`)](#raw-dataset-ecommerce_rawcsv)
  - [Clean Dataset (`ecommerce_clean.csv`)](#clean-dataset-ecommerce_cleancsv)
  - [Predictions Dataset (`predictions.csv`)](#predictions-dataset-predictionscsv)
  - [Model Metrics Dataset (`model_metrics.csv`)](#model-metrics-dataset-model_metricscsv)
  - [Dashboard JS Bundle (`data/dashboard_data.js`)](#dashboard-js-bundle-datadashboard_datajs)
- [Scripts & Functions Reference](#scripts--functions-reference)
  - [1. `ecommerce_project.py` (Tasks 1–8 Pipeline)](#1-ecommerce_projectpy-tasks-18-pipeline)
  - [2. `build_dashboard_data.py` (Telemetry Bundle Builder)](#2-build_dashboard_datapy-telemetry-bundle-builder)
  - [3. `ecommerce_project.ipynb` (Jupyter Notebook)](#3-ecommerce_projectipynb-jupyter-notebook)
  - [4. `index.html` — Interactive Console & In-Browser ML Lab](#4-indexhtml--interactive-console--in-browser-ml-lab)
- [Tasks 1–8 Methodology & Exact Results](#tasks-18-methodology--exact-results)
  - [Task 1: Data Preprocessing](#task-1-data-preprocessing)
  - [Task 2: Descriptive & Inferential Statistics](#task-2-descriptive--inferential-statistics)
  - [Task 3: Probability Analysis](#task-3-probability-analysis)
  - [Task 4: Correlation Analysis](#task-4-correlation-analysis)
  - [Task 5: Regression Analysis](#task-5-regression-analysis)
  - [Task 6: Linear Algebra with NumPy](#task-6-linear-algebra-with-numpy)
  - [Task 7: Calculus & Gradient Descent](#task-7-calculus--gradient-descent)
  - [Task 8: Model Evaluation & Residual Analysis](#task-8-model-evaluation--residual-analysis)
- [Generated Plots (`plots/`)](#generated-plots-plots)
- [Report & Presentation](#report--presentation)
- [How to Run & Reproduce](#how-to-run--reproduce)
- [Model Limitations](#model-limitations)

---

## Repository Structure

| File / Directory | Purpose | Details |
| --- | --- | --- |
| [`ecommerce_project.py`](ecommerce_project.py) | Core Python analysis pipeline | Generates synthetic data and runs Tasks 1–8 (`206` lines) |
| [`ecommerce_project.ipynb`](ecommerce_project.ipynb) | Interactive Jupyter Notebook | `19` cells (`10` markdown + `9` code) mirroring Tasks 1–8 |
| [`build_dashboard_data.py`](build_dashboard_data.py) | Dashboard bundle generator | Compiles CSVs, OLS/GD/Q-Q/t-test/LLN stats into JS (`182` lines) |
| [`index.html`](index.html) | Self-contained web console & ML Lab | Single-file HTML/CSS/SVG/JS app (`2,503` lines) with inline data |
| [`data/dashboard_data.js`](data/dashboard_data.js) | Serialized JS data payload | Exports `window.DASHBOARD_DATA` (`1.23 MB`, `20,000` compact rows) |
| [`ecommerce_raw.csv`](ecommerce_raw.csv) | Uncleaned synthetic dataset | `20,600` rows × `13` columns (with duplicates, NaNs, casing noise) |
| [`ecommerce_clean.csv`](ecommerce_clean.csv) | Cleaned analytical dataset | `20,000` rows × `13` columns (`0` missing, `0` duplicates) |
| [`predictions.csv`](predictions.csv) | Held-out test predictions | `4,000` test rows × `5` columns (`Actual`, `Predicted`, `Residual`, `Status`) |
| [`model_metrics.csv`](model_metrics.csv) | Regression benchmark summary | `3` models (`Simple`, `Multiple`, `Gradient descent`) × `4` metrics |
| [`output.txt`](output.txt) | Captured console output | Full stdout log from `python ecommerce_project.py` (`164` lines) |
| [`plots/`](plots) | Matplotlib & Seaborn charts | `7` PNG visualizations (`150` DPI) |
| [`ecommerce_project_report.pdf`](ecommerce_project_report.pdf) | Formal project report | `27`-page PDF documentation of Tasks 1–8 |
| [`ecommerce_project_presentation.pptx`](ecommerce_project_presentation.pptx) | Project slide deck | `15`-slide PowerPoint presentation |
| [`.gitignore`](.gitignore) | Git ignore rules | Excludes `__pycache__/`, `*.py[cod]`, `.ipynb_checkpoints/`, OS temp files |

---

## Datasets & Schema

### Synthetic Dataset Generation Formula

The dataset is created deterministically by `make_dataset(n=20000, seed=42)` in [`ecommerce_project.py`](ecommerce_project.py) using `np.random.default_rng(42)`:

- **Demographics & Segments:**
  - `Gender`: uniform random choice of `"Male"` / `"Female"`
  - `Age`: random integers in `[18, 65]`
  - `Membership`: `"Regular"` (`p = 0.70`) or `"Premium"` (`p = 0.30`); `prem = (Membership == "Premium")`
  - `Device`: `"Mobile"` (`p = 0.60`), `"Desktop"` (`p = 0.30`), `"Tablet"` (`p = 0.10`)
- **Behavioural & Historical Features:**
  - `Visits_Per_Month` $= \max(1, \text{round}(\mathcal{N}(10 + 3 \cdot \text{prem},\; 4)))$
  - `Time_On_Site` $= \text{round}(\max(2.0, \mathcal{N}(18 + 0.6 \cdot (\text{Visits\_Per\_Month} - 10),\; 6)),\; 1)$
  - `Pages_Viewed` $= \max(1, \text{round}(0.7 \cdot \text{Time\_On\_Site} + \mathcal{N}(0, 3)))$
  - `Cart_Items` $= \max(0, \text{round}(0.15 \cdot \text{Pages\_Viewed} + \mathcal{N}(1, 1.2)))$
  - `Previous_Purchase_Amount` $= \text{round}(\max(200.0, \mathcal{N}(2500 + 700 \cdot \text{prem},\; 800)),\; 2)$
  - `Discount_Percent`: uniform random integers in `[0, 40]`
  - `Review_Rating`: uniform random integers in `[1, 5]`
- **Target Variable (`Purchase_Amount`):**

$$\text{Purchase\_Amount} = \max\Big(100,\; 200 + 35\cdot\text{Time\_On\_Site} + 40\cdot\text{Visits\_Per\_Month} + 12\cdot\text{Pages\_Viewed} + 320\cdot\text{Cart\_Items} + 0.35\cdot\text{Previous\_Purchase\_Amount} + 150\cdot\text{prem} + \varepsilon\Big)$$

where $\varepsilon \sim \mathcal{N}(0, 350)$ and values are rounded to `2` decimal places.

- **Deliberately Injected Data-Quality Noise (for Task 1 preprocessing):**
  - `2.5%` (`500` rows per column before duplication) set to `NaN` in `Time_On_Site`, `Pages_Viewed`, `Previous_Purchase_Amount`, and `Gender`
  - `4.0%` (`800` rows before duplication) have `Device` converted to uppercase (`MOBILE`, `DESKTOP`, `TABLET`)
  - `3.0%` (`600` rows) sampled with `random_state=42` and appended as exact duplicate rows, then all rows are randomly shuffled

---

### Raw Dataset (`ecommerce_raw.csv`)

- **Dimensions:** `20,600` rows × `13` columns
- **Duplicate rows:** `600` exact duplicates
- **Missing values (`2,063` total cells):**
  - `Gender`: `515`
  - `Time_On_Site`: `516`
  - `Pages_Viewed`: `520`
  - `Previous_Purchase_Amount`: `512`
- **Inconsistent `Device` casing counts:** `Mobile` (`11,862`), `Desktop` (`5,910`), `Tablet` (`2,001`), `MOBILE` (`491`), `DESKTOP` (`259`), `TABLET` (`77`)

---

### Clean Dataset (`ecommerce_clean.csv`)

- **Dimensions:** `20,000` rows × `13` columns (`0` missing values, `0` duplicate rows)
- **Split:** `16,000` training rows (`80%`) / `4,000` held-out test rows (`20%`) via `train_test_split(..., test_size=0.2, random_state=42)`

| # | Column | Type | Description | Observed Range / Categories | Mean | Median |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `Customer_ID` | ID (`str`) | Unique customer ID (`C00001`–`C20000`) | `20,000` unique IDs | — | — |
| 2 | `Gender` | Categorical | Customer gender | `Male`: `10,324`, `Female`: `9,676` | — | — |
| 3 | `Age` | Numerical (`int`) | Customer age in years | `18` – `65` | `41.58` | `42.00` |
| 4 | `Membership` | Categorical | Loyalty membership tier | `Regular`: `13,895` (`69.5%`), `Premium`: `6,105` (`30.5%`) | — | — |
| 5 | `Device` | Categorical | Primary shopping device (title-cased) | `Mobile`: `11,995`, `Desktop`: `5,992`, `Tablet`: `2,013` | — | — |
| 6 | `Visits_Per_Month` | Numerical (`float`) | Monthly site visits | `1` – `29` | `10.92` | `11.00` |
| 7 | `Time_On_Site` | Numerical (`float`) | Average session duration (minutes) | `2.0` – `45.6` | `18.49` | `18.40` |
| 8 | `Pages_Viewed` | Numerical (`float`) | Pages viewed per session | `1` – `37` | `12.96` | `13.00` |
| 9 | `Cart_Items` | Numerical (`float`) | Items added to shopping cart | `0` – `9` | `2.95` | `3.00` |
| 10 | `Previous_Purchase_Amount` | Numerical (`float`) | Spend in previous period | `200.00` – `6,006.75` | `2,712.20` | `2,713.26` |
| 11 | `Discount_Percent` | Numerical (`int`) | Discount offered (`%`) | `0` – `40` | `20.00` | `20.00` |
| 12 | `Review_Rating` | Numerical (`int`) | Customer review rating | `1` – `5` | `2.99` | `3.00` |
| 13 | `Purchase_Amount` | Numerical (**Target**) | Total spend in current period | `421.37` – `6,796.81` | `3,378.90` | `3,367.47` |

---

### Predictions Dataset (`predictions.csv`)

- **Dimensions:** `4,000` held-out test rows × `5` columns (from the `Multiple` OLS model)
- **Columns:**
  - `Customer_ID`: Held-out customer identifier
  - `Actual`: Observed `Purchase_Amount`
  - `Predicted`: Predicted `Purchase_Amount` rounded to `2` decimals
  - `Residual`: `Actual - Predicted` (range: `-1,114.82` to `+1,193.95`, mean: `+18.23`)
  - `Status`: `"Underestimated"` (`Residual >= 0`, `2,117` rows) or `"Overestimated"` (`Residual < 0`, `1,883` rows)

---

### Model Metrics Dataset (`model_metrics.csv`)

- **Dimensions:** `3` models × `4` evaluation metrics on the `4,000` held-out test rows:

| Model | MAE | MSE | RMSE | R² |
| --- | ---: | ---: | ---: | ---: |
| `Simple` (`Time_On_Site` only) | `549.2525` | `473,666.6324` | `688.2344` | `0.4007` |
| `Multiple` (5 features, OLS) | `293.6465` | `133,472.7464` | `365.3392` | `0.8311` |
| `Gradient descent` (`α=0.05`, `1,000` iters) | `293.6465` | `133,472.6887` | `365.3391` | `0.8311` |

---

### Dashboard JS Bundle (`data/dashboard_data.js`)

Defines `window.DASHBOARD_DATA` (`1,230,223` bytes, also embedded inline inside `index.html`) with the following top-level keys:

- `meta`: `{ rawRows, cleanRows, cols, duplicatesRemoved, missingFilled, trainRows, testRows, seed, missingByCol }`
- `models`:
  - `simple`: intercept, coefficient, `testR2`, `cvMean`, `cvStd`, `mae`, `mse`, `rmse`
  - `multiple`: intercept, 5 feature coefficients, `testR2`, `cvMean`, `cvStd`, `mae`, `mse`, `rmse`
  - `gd`: `mae`, `mse`, `rmse`, `testR2`, `maxDiffNormalEq`, `initCost`, `finalCost`, and `curves` (201-point cost trajectories for `α = 0.01, 0.05, 0.2`)
  - `residuals`: `mean`, `overestimated`, `underestimated`, `bands` (`Low`, `Medium`, `High`), `shapiroP`, `qqPts` (80 evenly sampled Q-Q coordinates), `qqSlope`, `qqIntercept`
  - `ttest`: `premMean`, `regMean`, `t`, `p`, `d`
- `numCols`: list of the 9 numerical column names
- `llnDrawIdx`: `10,000` seeded (`seed = 7`) random row indices so the browser recomputes the Law of Large Numbers curve dynamically for any High Spender cutoff
- `rows`: `20,000` compact 14-element arrays:
  ```text
  [Customer_ID, gender(0=F,1=M), age, membership(0=Reg,1=Prem), device(0=Mob,1=Desk,2=Tab),
   visits, time, pages, cart, prev_spend, discount, rating, purchase_amount, test_pred_or_null]
  ```

---

## Scripts & Functions Reference

### 1. `ecommerce_project.py` (Tasks 1–8 Pipeline)

Runs sequentially through data generation and Tasks 1–8, writing `ecommerce_raw.csv`, `ecommerce_clean.csv`, `model_metrics.csv`, `predictions.csv`, and `plots/01_distribution.png`–`07_residuals.png`.

| Symbol / Function | Signature | Role & Behaviour |
| --- | --- | --- |
| `head` | `head(t)` | Prints a formatted 70-character banner header for each task section |
| `save` | `save(name)` | Calls `plt.tight_layout()`, saves current Matplotlib figure to `plots/<name>` at `150` DPI, and closes the figure |
| `make_dataset` | `make_dataset(n=20000, seed=42)` | Synthesizes `n` customer rows with deterministic relationships, injects `2.5%` missing values across 4 columns, `4%` uppercase `Device` strings, and `3%` duplicate rows (`600`), then shuffles and returns the DataFrame |
| `cost` | `cost = lambda w: np.sum((Z@w - y_tr)**2)/(2*len(y_tr))` | Mean squared error half-cost objective $J(\theta) = \frac{1}{2m}\sum (Z\theta - y)^2$ used in Task 7 |
| `descend` | `descend(alpha, iters)` | Batch gradient descent optimizer on standardized training features `Z`; tracks weight history `hist` and cost history `J`, returning `(w, np.array(hist), J)` |

---

### 2. `build_dashboard_data.py` (Telemetry Bundle Builder)

Reads `ecommerce_raw.csv`, `ecommerce_clean.csv`, `model_metrics.csv`, and `predictions.csv`, fits models and computes diagnostic arrays, and outputs `data/dashboard_data.js`.

| Symbol / Function | Signature | Role & Behaviour |
| --- | --- | --- |
| `descend` | `descend(alpha, iters)` | Computes 200-iteration cost curves (`α ∈ {0.01, 0.05, 0.2}`) and 1,000-iteration solution (`α = 0.05`) on standardized 5-feature matrix `Z`; checks max parameter delta against Normal Equation `theta_ne` |
| Q-Q sampler | Inline (`stats.probplot`) | Computes normal probability plot on the 4,000 test residuals and samples 80 evenly spaced `(osm, osr)` points + fitted slope/intercept |
| LLN indexer | Inline (`default_rng(7)`) | Generates 10,000 draw indices (`0..19,999`) for live cutoff-aware LLN simulation in the browser |
| Row encoder | Inline (`rows` loop) | Compresses each of the 20,000 records into a 14-slot array with integer-encoded categoricals and held-out prediction (`None`/`null` for training rows) |

---

### 3. `ecommerce_project.ipynb` (Jupyter Notebook)

Contains `19` cells (`10` markdown headers/notes + `9` executable code cells) covering Setup + Tasks 1–8. Unlike `ecommerce_project.py` (which uses the non-interactive `Agg` backend and `plt.close()`), the notebook's `save(name)` helper calls `plt.show()` so all 7 charts display inline beneath their cells.

---

### 4. `index.html` — Interactive Console & In-Browser ML Lab

A completely self-contained (`2,503` lines) interactive analytics application with **Dark / Light** theme support (`localStorage` key `pl_theme`), keyboard navigation (`←` / `→` step cutoff, `Space` play/pause), and three primary views:

#### Views

1. **`OVERVIEW` (`#console`)**
   - **Global Controls:** Filter live across `Membership` (`All`, `Premium`, `Regular`), `Device` (`All`, `Mobile`, `Desktop`, `Tablet`), and `Gender` (`All`, `Female`, `Male`), plus an interactive **High Spender Cutoff** slider (`2,500`–`5,500`, step `50`/`100`, with `PREV`/`PLAY`/`NEXT`/`RESET` transport controls) that updates $P(\text{High})$ and Bayes $P(\text{Premium}\mid\text{High})$ in real time.
   - **Summary & Brief:** Cohort KPI strip (`Cohort rows`, `Mean spend`, `High spenders`, `OLS test R²`) and Project Brief & Coverage checklist.
   - **Interactive Task 01–08 Panels:**
     - *Task 01:* Pipeline funnel SVG (`20,600 → 20,000 → 16,000 / 4,000`), device composition bar, and 13-column variable inventory.
     - *Task 02:* Dynamic Purchase Distribution Histogram + KDE polyline, Cohort Boxplots (`Premium`, `Regular`, `Mobile`, `Desktop`, `Tablet`), live Cohort Descriptive Stats, and Welch t-test metrics.
     - *Task 03:* Live Law of Large Numbers (LLN) convergence SVG across 10,000 draws + conditional & Bayes formulas updating with the cutoff scrubber.
     - *Task 04:* Interactive **Feature Tower** (`r`, `ρ`, `Mean`, `Beta`), Correlation Ranking bars (click any predictor to refocus the scatter/fit plot), and `9 × 9` Pearson Correlation Matrix heatmap.
     - *Task 05:* Held-out Regression Scatter + OLS trendline for the focused predictor, **5-Slider Spend Predictor** (`Time_On_Site`, `Visits_Per_Month`, `Pages_Viewed`, `Cart_Items`, `Previous_Purchase_Amount`) with Normal-CDF $P(\text{Spend} > \text{cutoff})$ and a `0–10` Cart sensitivity curve.
     - *Task 06:* Vector/matrix formulas and live browser-computed `3 × 3` $X^\top X$ block (`Intercept`, `Time`, `Pages`) on the `16,000` training rows.
     - *Task 07:* Multi-alpha GD log-cost convergence SVG (`α = 0.01, 0.05, 0.2`) and a live browser-run 2,000-row standardized GD parameter trajectory table (`Iter 0, 1, 10, 50, 200`).
     - *Task 08:* Test residual histogram (`N = 4,000`), Model Benchmark table (`Multiple (5F)`, `Grad descent`, `Simple (Time)`), 80-point Q-Q SVG plot, first 8 held-out actual vs. predicted rows, and a **Print / Save PDF** Final Project Report section.

2. **`ML LAB` (`#ml`)**
   - Trains **CART Decision Trees** and **Random Forests** *entirely in JavaScript* on the `16,000` training rows (`ML_TRAIN`) using all `11` predictive features (`Time`, `Pages`, `Cart`, `Visits`, `Prev spend`, `Age`, `Discount`, `Rating`, `Member`, `Device`, `Gender`), scored on the `4,000` held-out test rows (`ML_TEST`).
   - Supports two tasks: **Regression (`Purchase_Amount`)** and **Classification (`Purchase_Amount > cutoff`)**.
   - **Hyperparameter Controls:** `Max depth` (`2–10`, default `5`), `Min leaf size` (`1–100`, default `20`), `RF trees` (`2–16`, default `8`), `Bootstrap rows` (`1,000–8,000`, default `4,000`).
   - **Outputs:** KPI cards (`R²`, `MAE`, `RMSE`, `Δ R² vs OLS` for regression; `Accuracy`, `Precision`, `Recall`, `ROC AUC` for classification), Predicted-vs-Actual scatter / dual-model **ROC curve**, **Permutation Feature Importance** (`3` repeats), interactive SVG **Decision Structure** viewer (`Depth ≤ 3` or `Depth ≤ 5`), Model Comparison / Confusion Matrix (`TP`, `FP`, `TN`, `FN`), **Live What-If Prediction** comparing `OLS`, `Decision Tree`, and `Random Forest` simultaneously, plus a copyable **Python `scikit-learn` Reference Implementation** (`load_split`, `train_decision_tree`, `train_random_forest`, `evaluate`, `permutation_importance`, `predict_high_spender`, `run_ml_lab`).

3. **`RECORDS` (`#records`)**
   - Paginated explorer (`100` rows/page) across all `20,000` clean customers with instant search (`Customer_ID`, `Gender`, `Membership`, `Device`, `Overestimated`/`Underestimated`), `TEST SET ONLY (4,000)` toggle, and a `LOAD` button per row to send that customer's values straight into the Spend Predictor sliders.

#### Key JavaScript Functions in `index.html`

| Category | Functions | Responsibility |
| --- | --- | --- |
| **Statistics & Math** | `pearson(xs, ys)`, `spearman(xs, ys)`, `rank(arr)`, `statsSummary(arr)`, `normCdf(z)`, `mulberry32(seed)` | Client-side Pearson/Spearman correlation, quartiles/SD, Normal tail probability, and deterministic PRNG (`20240517`) |
| **State & Cohort** | `applyTheme(t)`, `setView(v)`, `getFilteredRows()`, `computeCohort()`, `stepCutoff(delta)`, `togglePlay()` | Manages view routing (`#console`, `#ml`, `#records`), cohort filtering, cutoff animation, and theme persistence |
| **Overview Renderers** | `renderProfile`, `renderTower`, `updateFocusBadge`, `renderFeed`, `renderRequirements`, `renderOptimizationDemo`, `renderDistChart`, `renderBoxChart`, `renderRegChart`, `renderGdChart`, `renderLlnChart`, `renderCorrBars`, `updatePredictor`, `renderEvidence`, `renderAll` | Computes cohort metrics and renders all Task 01–08 SVG charts, heatmaps, matrices, live GD demo, and predictor readouts |
| **Records Explorer** | `renderRecords()` | Filters, searches, paginates (`100`/page), and binds `LOAD` callbacks for customer rows |
| **In-Browser ML Engine** | `mlMakeDS`, `mlBuildTree`, `mlPredictPart`, `mlPredictTree`, `mlRegressionMetrics`, `mlClassMetrics`, `mlImportance`, `trainMl` | Builds CART trees (variance reduction for regression, Gini impurity for classification, $\sqrt{p}$ feature subsampling for RF), scores ROC/AUC/R²/RMSE, and runs 3-repeat permutation importance with a 4-entry LRU config cache |
| **ML Lab Renderers** | `mlConfig`, `mlKey`, `mlIsStale`, `activeBundle`, `updateMlStatus`, `renderMlKpis`, `renderMlMain`, `renderMlImportance`, `renderMlTree`, `renderMlSide`, `renderMlLive`, `renderMl` | Updates ML Lab UI, SVG tree diagrams, ROC curves, confusion matrices, and live `OLS` / `DT` / `RF` comparisons |

---

## Tasks 1–8 Methodology & Exact Results

All results below are taken directly from [`output.txt`](output.txt) and [`model_metrics.csv`](model_metrics.csv).

### Task 1: Data Preprocessing

- **Raw shape:** `(20600, 13)` → dropped `600` exact duplicate rows → **Clean shape:** `(20000, 13)`
- Standardized `Device` strings with `.str.title()` (`Mobile`, `Desktop`, `Tablet`)
- Performed an `80/20` train/test split (`random_state=42`: `16,000` train, `4,000` test) **before** imputation to prevent test-data leakage:
  - Numeric missing values (`Time_On_Site`, `Pages_Viewed`, `Previous_Purchase_Amount`) filled with **training-set medians**
  - Categorical missing values (`Gender`) filled with **training-set mode**
- **Missing values remaining:** `0`

### Task 2: Descriptive & Inferential Statistics

#### Descriptive Summary (`N = 20,000`)

| Feature | Mean | Median | Mode | Variance | Std Dev |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Age` | `41.58` | `42.00` | `20.00` | `193.17` | `13.90` |
| `Visits_Per_Month` | `10.92` | `11.00` | `12.00` | `17.98` | `4.24` |
| `Time_On_Site` | `18.49` | `18.40` | `18.40` | `41.77` | `6.46` |
| `Pages_Viewed` | `12.96` | `13.00` | `13.00` | `29.27` | `5.41` |
| `Cart_Items` | `2.95` | `3.00` | `3.00` | `2.14` | `1.46` |
| `Previous_Purchase_Amount` | `2,712.20` | `2,713.26` | `2,713.26` | `729,104.65` | `853.88` |
| `Discount_Percent` | `20.00` | `20.00` | `4.00` | `141.96` | `11.91` |
| `Review_Rating` | `2.99` | `3.00` | `1.00` | `2.02` | `1.42` |
| `Purchase_Amount` | `3,378.90` | `3,367.47` | `2,782.65` | `809,848.63` | `899.92` |

- `Purchase_Amount` distribution shape: **skewness = `0.094`**, **kurtosis = `-0.106`** (nearly symmetric, slightly light-tailed)

#### Sampling Comparison (`20%` samples, `n = 4,000`)

| Method | `n` | Mean `Purchase_Amount` |
| --- | ---: | ---: |
| Population | `20,000` | `3,378.90` |
| Simple Random (`random_state=1`) | `4,000` | `3,362.37` |
| Systematic (`step = 5`) | `4,000` | `3,402.90` |
| Stratified (`by Membership`) | `4,000` | `3,392.23` |

#### Hypothesis Test (Welch's Two-Sample t-test)

- $H_0$: Mean `Purchase_Amount` of `Premium` and `Regular` members are equal; $H_1$: They differ
- `Premium` mean = **`3,855.31`** vs `Regular` mean = **`3,169.59`**
- **`t = 53.105`**, **`p ≈ 0`**, **Cohen's `d = 0.814`** (large effect size) → **Reject $H_0$**

### Task 3: Probability Analysis

- **Definitions:** `High spender` = `Purchase_Amount > 4000` (rounded 75th percentile); `Engaged` = `Time_On_Site > 20` min
- **Unconditional & Conditional Probability:**
  - $P(\text{High}) = 0.2420$ (`24.20%`)
  - $P(\text{High} \mid \text{Engaged}) = 0.4598$ (`45.98%`) vs $P(\text{High} \mid \text{Not engaged}) = 0.1014$ (`10.14%`)
- **Bayes' Theorem** (probability that a high spender is a `Premium` member):
  - $P(\text{Premium}) = 0.3053$, $P(\text{High} \mid \text{Premium}) = 0.4239$, $P(\text{High} \mid \text{Regular}) = 0.1621$
  - $P(\text{Premium} \mid \text{High}) = \dfrac{0.4239 \times 0.3053}{0.2420} = 0.5347$ (matches direct count check `0.5347`)
- **Law of Large Numbers (`10,000` draws with replacement, `seed = 7`):**
  - `n = 10`: `0.3000` | `n = 100`: `0.2000` | `n = 1,000`: `0.2470` | `n = 10,000`: `0.2379` (converging to true `0.2420`)

### Task 4: Correlation Analysis

Correlation of numerical predictors against `Purchase_Amount` (sorted by $|\text{Pearson } r|$):

| Predictor | Pearson $r$ | Spearman $\rho$ |
| --- | ---: | ---: |
| `Cart_Items` | `0.727` | `0.713` |
| `Pages_Viewed` | `0.647` | `0.631` |
| `Time_On_Site` | `0.645` | `0.631` |
| `Visits_Per_Month` | `0.473` | `0.457` |
| `Previous_Purchase_Amount` | `0.414` | `0.401` |
| `Discount_Percent` | `-0.005` | `-0.005` |
| `Review_Rating` | `-0.004` | `-0.004` |
| `Age` | `0.002` | `0.001` |

- **Strongest drivers:** `Cart_Items`, `Pages_Viewed`, `Time_On_Site`. (`Discount_Percent`, `Review_Rating`, and `Age` were generated independently and show near-zero correlation.)

### Task 5: Regression Analysis

- **Simple Linear Regression** (`Purchase_Amount ~ Time_On_Site`):
  - Intercept = `1707.089`, Slope (`Time_On_Site`) = `90.1117`
  - **Test $R^2$ = `0.4007`** | **5-fold CV $R^2$ = `0.4190 ± 0.0114`**
- **Multiple Linear Regression** (`5` predictors):
  - Intercept = `107.542`
  - Coefficients: `Time_On_Site` (`32.6842`), `Visits_Per_Month` (`45.2665`), `Pages_Viewed` (`14.0873`), `Cart_Items` (`322.3887`), `Previous_Purchase_Amount` (`0.3816`)
  - **Test $R^2$ = `0.8311`** | **5-fold CV $R^2$ = `0.8405 ± 0.0022`**

### Task 6: Linear Algebra with NumPy

- Training feature matrix `M` shape: `(16000, 5)`; augmented design matrix `X` with intercept column: `(16000, 6)`
- Demonstrates customer vector extraction (`v1`, `v2`), slice matrix addition (`M[:2] + M[2:4]`), vector dot product (`v1 · v2 = 3,307,290.52`), and matrix multiplication `M[:3] @ M[:3].T`
- Solves the Normal Equation $\theta = (X^\top X)^{-1} X^\top y$ via `np.linalg.solve(X.T @ X, X.T @ y_tr)`:
  - `NumPy`: `[107.5417, 32.6842, 45.2665, 14.0873, 322.3887, 0.3816]`
  - `sklearn`: `[107.5417, 32.6842, 45.2665, 14.0873, 322.3887, 0.3816]`
  - First training row dot product `X[0] @ theta` = `3,429.15`

### Task 7: Calculus & Gradient Descent

- Standardizes training matrix `M` column-wise into `Z = [1, (M - μ)/σ]`
- Minimizes $J(\theta) = \frac{1}{2m} \sum (Z\theta - y)^2$ with gradient $\nabla_\theta J = \frac{1}{m} Z^\top (Z\theta - y)$ and learning rate `α = 0.05` over `1,000` iterations:
  - Cost drops from **`6,103,574.26`** (iter `0`) → `100,869.91` (iter `50`) → `65,397.12` (iter `100`) → **`64,851.95`** (iter `1,000`)
  - Unscaled parameters back to original units: `[107.5483, 32.6817, 45.2668, 14.0906, 322.3868, 0.3816]`
  - **Max absolute difference from Normal Equation:** **`6.58e-03`**
- Compares convergence trajectories across `α ∈ {0.01, 0.05, 0.2}` over `200` iterations

### Task 8: Model Evaluation & Residual Analysis

- **Held-out Test Benchmark (`N = 4,000`):** `Multiple` OLS and `Gradient descent` both achieve **`R² = 0.8311`**, **`RMSE = 365.34`**, and **`MAE = 293.65`**, reducing RMSE by `46.9%` compared to `Simple` (`RMSE = 688.23`, `R² = 0.4007`).
- **Residual Diagnostics (`Residual = Actual - Predicted`):**
  - Mean residual = **`+18.23`**
  - `Underestimated`: **`2,117`** rows | `Overestimated`: **`1,883`** rows
  - Mean residual by actual spending tercile: `Low` = **`-147.57`**, `Medium` = **`+13.68`**, `High` = **`+188.70`** (slight regression-to-the-mean tilt due to omitted `Membership` indicator & random noise variance)
  - **Shapiro-Wilk normality test p-value:** **`0.0188`** (slight tail departure at $n = 4,000$)

---

## Generated Plots (`plots/`)

| Plot File | Task | Description |
| --- | --- | --- |
| [`plots/01_distribution.png`](plots/01_distribution.png) | Task 2 | Histogram + KDE of `Purchase_Amount` alongside `Membership` boxplot (`Premium` vs `Regular`) |
| [`plots/02_lln.png`](plots/02_lln.png) | Task 3 | Log-scale Law of Large Numbers convergence curve across `10,000` seeded draws vs true $P(\text{High})$ |
| [`plots/03_pearson.png`](plots/03_pearson.png) | Task 4 | Annotated `9 × 9` Pearson linear correlation heatmap across all numerical variables |
| [`plots/04_spearman.png`](plots/04_spearman.png) | Task 4 | Annotated `9 × 9` Spearman rank correlation heatmap |
| [`plots/05_simple_regression.png`](plots/05_simple_regression.png) | Task 5 | Held-out test scatter plot of `Time_On_Site` vs `Purchase_Amount` with fitted simple OLS line |
| [`plots/06_gradient_descent.png`](plots/06_gradient_descent.png) | Task 7 | 3-panel plot: log cost across `α ∈ {0.01, 0.05, 0.2}`, linear cost (`α = 0.05`), and standardized parameter trajectories |
| [`plots/07_residuals.png`](plots/07_residuals.png) | Task 8 | 2×2 diagnostic grid: Actual vs Predicted, Residuals vs Predicted, Residual Histogram + KDE, and Normal Q-Q plot |

<details>
<summary>Preview all 7 charts</summary>

![Purchase Amount Distribution](plots/01_distribution.png)
![Law of Large Numbers](plots/02_lln.png)
![Pearson Correlation Matrix](plots/03_pearson.png)
![Spearman Correlation Matrix](plots/04_spearman.png)
![Simple Linear Regression](plots/05_simple_regression.png)
![Gradient Descent Convergence](plots/06_gradient_descent.png)
![Residual Diagnostics](plots/07_residuals.png)

</details>

---

## Report & Presentation

- **Report:** [`ecommerce_project_report.pdf`](ecommerce_project_report.pdf) (`27` pages) — full written report covering problem statement, methodology, formulas, code outputs, and findings.
- **Presentation:** [`ecommerce_project_presentation.pptx`](ecommerce_project_presentation.pptx) (`15` slides):
  1. Problem Statement 8: E-Commerce Customer Purchase Behaviour Analysis
  2. The Dataset (`20,000` customer records, `13` columns, synthetic seed `42`)
  3. First 8 rows of cleaned data
  4. Project structure, execution & setup
  5. Dataset creation & Task 1 preprocessing
  6. Task 2: Descriptive & inferential statistics (program & output)
  7. Task 2: Purchase amount distribution & spending by membership chart
  8. Task 3: Conditional probability, Bayes' theorem & Law of Large Numbers
  9. Task 4: Pearson & Spearman correlation analysis
  10. Task 5: Simple vs multiple linear regression
  11. Task 6: Vectors, matrices & normal equation with NumPy
  12. Task 7: Calculus & gradient descent convergence
  13. Task 8: Model evaluation, predictions & residual analysis
  14. Task 8: Residual diagnostic plots
  15. Results & conclusion

---

## How to Run & Reproduce

### 1. Open the Interactive Dashboard (No Setup Required)

Simply double-click [`index.html`](index.html) (or open it in any modern browser). Because `window.DASHBOARD_DATA` is embedded inline, it works offline even over `file://`, or you can serve the folder locally:

```bash
python -m http.server 8000
# then open http://localhost:8000
```

### 2. Run the Python Pipeline

Install required libraries:

```bash
pip install numpy pandas scipy matplotlib seaborn scikit-learn
```

Run the full Tasks 1–8 analysis script (regenerates `ecommerce_raw.csv`, `ecommerce_clean.csv`, `model_metrics.csv`, `predictions.csv`, and `plots/*.png`):

```bash
python ecommerce_project.py
```

Or run interactively in Jupyter:

```bash
jupyter notebook ecommerce_project.ipynb
```

### 3. Rebuild the Dashboard Data Bundle

After modifying or regenerating CSVs, rebuild `data/dashboard_data.js`:

```bash
python build_dashboard_data.py
```

*(To refresh the standalone `index.html` inline bundle, replace the `<script>window.DASHBOARD_DATA = ...;</script>` line near line 865 of `index.html` with the updated contents of `data/dashboard_data.js`.)*

---

## Model Limitations

1. **Synthetic Data Assumptions:** All relationships are generated linearly with Gaussian noise; `Discount_Percent`, `Review_Rating`, and `Age` are simulated independently (`r ≈ 0`).
2. **Omitted Feature in 5-Predictor OLS:** The data-generating formula includes a `+150` `Premium` membership term, while the 5-feature OLS model excludes `Membership` (`Time_On_Site`, `Visits_Per_Month`, `Pages_Viewed`, `Cart_Items`, `Previous_Purchase_Amount`), contributing to slight residual structure across low/high spending bands.
3. **Residual Normality:** Shapiro-Wilk `p = 0.0188` across `4,000` held-out residuals indicates minor tail departure from strict normality (amplified by large sample sensitivity).
4. **In-Browser ML Lab:** The browser Decision Tree & Random Forest models use pure JavaScript CART splits (`mulberry32(20240517)`) rather than executing Python in the browser; the Python `scikit-learn` snippet shown in the ML Lab tab is a reference implementation.
