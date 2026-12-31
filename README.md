# Decoding Weather Patterns & Forecasting Extremes
### An End-to-End Supervised & Unsupervised Machine Learning Capstone

📖 **[Read the Full Blog Post on LinkedIn](PASTE_YOUR_LINKEDIN_ARTICLE_URL_HERE)**

---

## 📌 Project Overview
Meteorological agencies and energy grid operators rely on daily surface sensor readings to anticipate temperature shifts, classify severe weather events, and quarantine faulty sensor readings before they corrupt downstream systems.

Using **1,000 daily observations across 205 weather stations (January–August 2025)** from the **NOAA Global Surface Summary of the Day (GSOD)** dataset, this project delivers a strictly leakage-free machine learning workflow combining **unsupervised pattern discovery** with **supervised temperature forecasting and rain event classification**.

---

## 📂 Repository Structure
```text
3rd-semester-ml-capstone/
├── data/                  # NOAA GSOD dataset (1,000 daily records across 205 stations)
├── notebooks/             # Reproducible Jupyter/Colab notebook (Audit, EDA, Pipelines, Modeling)
├── reports/
│   └── figures/           # Exported high-resolution charts used in the blog post & README
├── blog/
│   └── weather_capstone_blog.md  # Markdown version of the published blog post
├── .gitignore             # Excludes cache, checkpoints, and OS files
├── requirements.txt       # Pinned Python dependencies
└── README.md              # Executive summary, setup instructions, and verified results
```

---

## 🛠️ Methodology & Zero-Leakage Architecture

### 1. Data Audit & NOAA Sentinel Remediation
* **Stateless Sentinel Cleaning:** Converted NOAA missing-value placeholders (`99.99`, `999.9`, `9999.9`) to `NaN` prior to splitting using domain rules (zero data leakage).
* **High-Missingness Filtering:** Dropped columns exceeding 70% missingness (`visib`, `sndp`) rather than fabricating synthetic readings via imputation.
* **Target Leakage Prevention:** Excluded daily extreme temperatures (`max` and `min`) from the regression predictor matrix since NOAA derives daily mean temperature (`temp`) directly from those bounds.

### 2. Leakage-Free Preprocessing (`ColumnTransformer` + `Pipeline`)
* **Chronological Split:** Sorted observations by `date` (**80% past training split: Jan–Jun 2025**; **20% unseen future test split: Jul–Aug 2025**) to prevent temporal leakage across seasons.
* **Fit-on-Train Transformations:** Encapsulated all stateful steps inside a Scikit-Learn `Pipeline` fit **exclusively on `X_train`**:
  1. `SimpleImputer(strategy='median')` — Imputes missing barometer and anemometer readings using training-set medians.
  2. `PowerTransformer(method='yeo-johnson')` — Normalizes right-skewed wind distributions (`wdsp`, `mxpsd`, `gust`) while safely handling sub-zero temperatures.
  3. `StandardScaler()` — Standardizes all features ($\mu = 0, \sigma = 1$) so barometric pressure (`~1015 mb`) and wind speed (`~7 knots`) carry equal weight.

---

## 📊 Verified Results & Key Insights

### 1. Unsupervised Learning (Clustering, PCA & Anomaly Detection)
* **Synoptic Weather Regimes (K-Means):** Selected **$k = 2$** via Silhouette Score (**Train Silhouette = `0.316`**), capturing the primary seasonal thermal divide while respecting gradual spring/autumn transitions (100% of unseen Jul–Aug test days consistently mapped to Cluster 1):
  * **Cluster 0 (`246 days`, Top Months: Jan & Mar) — Sub-Zero, High-Pressure Winter Regime:** Mean `temp = 0.96°F` (`min = -6.79°F`, `max = 7.55°F`), `dewp = -6.11°F`, elevated sea-level pressure (`slp = 1016.81 mb`), and clear visibility (`19.66 mi`).
  * **Cluster 1 (`754 days`, Top Months: Jul & Jun) — Mild-to-Warm Spring/Summer Regime:** Mean `temp = 49.07°F` (`min = 41.60°F`, `max = 56.11°F`), `dewp = 40.29°F`, and lower sea-level pressure (`slp = 1009.04 mb`).
* **Dimensionality Reduction (2D PCA):** Compressed 10 correlated atmospheric variables into two orthogonal components preserving **`62.64%`** of total variance (**PC1 = `42.30%`** Thermal/Seasonal Axis; **PC2 = `20.34%`** Pressure & Wind Dynamics Axis).
* **Anomaly Detection (`IsolationForest`):** Flagged **51 unusual days (`5.1%`)**, successfully separating:
  * **Genuine Extreme Weather:** Arctic cold waves at Station `233830` (`2025-03-01` at `-43.3°F` and `2025-01-11` at `-40.1°F`, lows down to `-54.2°F`) where all independent sensors aligned physically.
  * **Sensor / Encoding Glitches:** Barometer 1000-mb truncation artifacts at Stations `239210` (`2025-08-05`) and `249280` (`2025-01-26`, `2025-02-02`), where station pressure (`stp`) dropped to `0.1–3.8 mb` while sea-level pressure (`slp`) exceeded `1011 mb`.

![2D PCA Weather Regimes](reports/figures/1_pca_weather_regimes.png)

---

### 2. Supervised Temperature Forecasting (`temp`)
Tuned via `TimeSeriesSplit` cross-validation and `GridSearchCV` on the held-out future test set:

| Model | Test RMSE (°F) | Test MAE (°F) | Test $R^2$ | Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **Naive Persistence Baseline** | `23.116` | `20.646` | `-3.736` | Fails during spring-to-summer warming (`R² < 0`). |
| **Ridge Regression (`alpha=10.0`)** | `8.665` | `6.222` | `0.335` | Reduces RMSE by **62.5%** over the naive baseline. |
| **Random Forest (`max_depth=8`)** | **`7.084`** | **`5.348`** | **`0.555`** | **Best overall model** — cuts RMSE by **69.4%** vs. baseline and beats Ridge by **18.2%**. |

---

### 3. Imbalanced Rain Event Classification (`rain_drizzle`)
Because `rain_drizzle` occurs on only **8.5%** of test days, a majority-class baseline achieves **91.5% raw accuracy** while catching **0% of rainy days (`Recall = 0.000`)**. Applying `class_weight='balanced'` and `StratifiedKFold` tuning enabled effective minority-class detection:

| Model | Raw Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dummy Majority (All 0s)** | `0.915` | `0.000` | `0.000` | `0.000` | `0.500` |
| **Logistic Regression (Balanced)** | `0.490` | `0.130` | **`0.882`** | `0.227` | **`0.805`** |
| **Random Forest (Balanced)** | `0.685` | **`0.162`** | `0.647` | **`0.259`** | `0.745` |

* **Operational Selection:** **Logistic Regression** is optimal for safety-critical early warnings (**88.2% Recall**, `0.805` ROC-AUC), whereas **Random Forest** achieves the best overall precision-recall balance (**`0.259` F1-Score**).

---

### 4. Bonus Integration: Unsupervised Features in Supervised Pipelines
Appending **K-Means centroid distances** and **2D PCA projections** inside a custom leak-free transformer produced task-specific gains:
* **Temperature Regression (`temp`):** Improved Ridge Regression Test RMSE from **`8.665°F` $\rightarrow$ `8.385°F` (-3.2% error)** by giving the linear model non-linear seasonal regime context.
* **Rain Classification (`rain_drizzle`):** Test F1 shifted slightly from **`0.227` $\rightarrow$ `0.217`**, as hot-vs.-cold seasonal clusters do not separate wet-vs.-dry precipitation dynamics.

---

## 🚀 How to Clone & Reproduce
```bash
git clone https://github.com
cd 3rd-semester-ml-capstone
pip install -r requirements.txt
jupyter notebook notebooks/weather_capstone.ipynb
```
