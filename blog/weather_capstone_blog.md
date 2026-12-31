# Decoding Weather Patterns & Forecasting Extremes: How Machine Learning Spots Broken Sensors and Predicts Daily Weather

### Why Predicting Weather Regimes and Sensor Glitches Matters
Imagine running an electrical power grid or managing airport flight schedules. Every morning, your automated software reads data from hundreds of weather stations to decide how much electricity to generate or whether crews need de-icing equipment.

Now imagine one of those weather stations malfunctions and reports that it is **999.9°F** outside—hotter than an oven—or drops a digit on its air pressure gauge. If your forecasting system blindly trusts that number, your entire dispatch plan breaks down.

To solve this, I built an end-to-end machine learning workflow using **1,000 daily weather observations across 205 NOAA weather stations (January–August 2025)**. My goal was threefold:
1. **Clean up messy sensor traps** without peeking at future test data.
2. **Discover natural weather patterns and flag weird anomalies** without any manual labels.
3. **Forecast daily temperatures and catch rare rainy days** using supervised machine learning.

---

### Challenge 1: The "Fake Number" Trap & Avoiding Data Leakage
When weather sensors go offline, NOAA archives don't always leave the spreadsheet blank—instead, they insert fake placeholder codes like **`999.9`** (for temperature and wind) or **`9999.9`** (for air pressure). In fact, visibility and snow depth were 100% missing (`999.9`) across our sample. Left uncleaned, those placeholders completely distort averages and confuse machine learning models.

Just as importantly, I needed to prevent **data leakage**—the machine learning equivalent of sneaking a peek at tomorrow's exam answers while studying tonight:
* **Chronological Splitting:** I sorted the data by date, using January–June 2025 to train the models and holding out July–August 2025 as an unseen future exam.
* **Fit-on-Train Pipelines:** All missing-value fillers (`SimpleImputer`), skewness adjustments (`PowerTransformer`), and unit scalers (`StandardScaler`) were calculated *strictly* on the training months before touching the test months.
* **No Cheating with Daily Highs/Lows:** Because NOAA computes a day's average temperature (`temp`) directly from that day's high (`max`) and low (`min`), I removed `max` and `min` from the predictors so the model had to genuinely learn weather physics from humidity, wind, and air pressure.

---

### Step 1: Uncovering Hidden Weather Regimes Without Labels (Clustering & PCA)
Before predicting anything, I used **K-Means Clustering**—an algorithm that acts like sorting a giant box of mixed LEGO bricks into piles by color and shape without an instruction manual—to see if the computer could discover natural weather patterns on its own.

The algorithm cleanly divided our 1,000 days into **two primary weather regimes** (Silhouette Score = `0.316`):
* **Cluster 0 — Deep Sub-Zero Winter (`246 days`, peaking in Jan & Mar):** Averaged **`0.96°F`** (with overnight lows averaging `-6.79°F`), bone-dry air (`-6.11°F` dew point), and high barometric pressure (`1016.81 mb`).
* **Cluster 1 — Mild-to-Warm Spring & Summer (`754 days`, peaking in Jun & Jul):** Averaged **`49.07°F`** (highs of `56.11°F`), higher moisture (`40.29°F` dew point), and lower pressure (`1009.04 mb`).

To visualize all 10 weather measurements on a single flat map, I used **Principal Component Analysis (PCA)**, which compressed the data into two main axes while preserving **`62.64%`** of the total weather information:
* **Axis 1 (`42.3%`):** Simply tracks **Cold vs. Warm** seasons.
* **Axis 2 (`20.3%`):** Tracks **Air Pressure & Wind** shifts.

![2D PCA Weather Regimes](reports/figures/1_pca_weather_regimes.png)
*Takeaway: Nearly two-thirds of all atmospheric variation collapses onto two clean visual axes, separating sub-zero winter days (left) from warm summer days (right).*

---

### Step 2: Catching Real Extreme Weather vs. Broken Sensors
Next, I trained an **Isolation Forest** anomaly detector to flag the top 5% most unusual days (**51 days total**). Inspecting those flagged outliers revealed two completely different stories:

1. **Genuine Arctic Cold Waves:** On **March 1, 2025**, Station `233830` recorded a bone-chilling **`-43.3°F`** (plunging to **`-54.2°F`** at night) with completely calm winds (`0.5 knots`). Because temperature, dew point, and air pressure all agreed physically, this was a real, life-threatening cold snap.
2. **Hardware Truncation Glitches:** On **August 5, 2025** (Station `239210`), the station pressure gauge suddenly read **`0.2 mb`** while sea-level pressure was **`1011.2 mb`**. Some older barometers accidentally drop the `"1000"` at the front of the number (turning `1000.2` into `0.2`). Our anomaly detector caught these computer glitches automatically!

![Isolation Forest Anomalies](reports/figures/2_anomaly_detection.png)
*Takeaway: Unsupervised outlier detection isolates both genuine extreme cold waves and subtle barometer truncation bugs on a single map.*

---

### Step 3: Forecasting Daily Temperature (`temp`)
When predicting daily mean temperature on unseen future dates (July–August 2025), a naive baseline that simply guesses "tomorrow will be the same temperature as the last spring day" was off by more than **20 degrees on average** (`RMSE = 23.12°F`).

By learning from dew point moisture, barometric pressure, wind speed, and seasonal cycles, both machine learning models cut errors dramatically:
* **Ridge Regression (Straight-Line Model):** Cut average error down to **`6.22°F`** (`Test RMSE = 8.67°F`).
* **Random Forest (Decision-Tree Model):** Performed best, predicting unseen summer temperatures within **`5.35°F` on average** (`Test RMSE = 7.08°F`, `R² = 0.555`)—a **69.4% error reduction** over the naive baseline.

![Temperature Forecast vs Actual](reports/figures/3_temp_forecast_vs_actual.png)
*Takeaway: Random Forest captures non-linear interactions between humidity, pressure, and seasonality, hugging the ideal prediction line across unseen summer days.*

---

### Step 4: Predicting Rare Rain Events & The Accuracy Trap
Predicting rain (`rain_drizzle`) is tricky because it only rained on **8.5%** of test days. If a lazy model simply guesses **"No Rain" every single day**, it gets **91.5% accuracy**—yet it misses **100% of actual rainy days (`Recall = 0.00`)**!

By weighting rare rainy days more heavily during training (`class_weight='balanced'`), our models uncovered a classic real-world trade-off between **Precision** (avoiding false alarms) and **Recall** (catching every storm):
* **Logistic Regression (The Safety-First Watchdog):** Caught **88.2% of all rainy days** (`ROC-AUC = 0.805`). Like a sensitive smoke alarm, it rarely misses real rain, though it triggers more false alarms (`Precision = 0.130`).
* **Random Forest (The Balanced Forecaster):** Achieved the best overall balance (**`F1-Score = 0.259`**), catching **64.7% of rainy days** with fewer false alarms.

![Rain Confusion Matrices](reports/figures/4_rain_confusion_matrices.png)
*Takeaway: Depending on operational risk, grid operators can choose Logistic Regression to minimize missed storms or Random Forest to minimize false alarms.*

*Bonus Experiment:* Adding K-Means cluster distances into Ridge Regression improved temperature forecast RMSE from **`8.665°F` down to `8.385°F`** by giving a linear model seasonal context, whereas it slightly lowered rain F1 (`0.227` → `0.217`) because seasonal temperature clusters don't separate wet vs. dry days.

---

### Honest Limitations & What Comes Next
Every responsible data science project must be upfront about its boundaries:
1. **Short 8-Month Window & Sparse Stations:** With 1,000 rows spread across 205 stations (~5 days per station) from January to August 2025, the models have not yet seen autumn cooling (September–December) or long multi-year climate cycles.
2. **Station Sensor Gaps:** Several stations lacked barometers or wind gauges (`9999.9` / `999.9`), requiring median imputation that smooths over localized wind gusts.
3. **Class Imbalance in Rain Events:** Because `rain_drizzle` occurred in only ~8% of records, probability thresholds should be calibrated using Precision-Recall curves before automated alerting.

**Actionable Conclusion:** Energy grid operators and meteorological teams should deploy **automated sentinel & Isolation Forest quarantine filters** at data ingestion to catch barometer truncation bugs, use **Random Forest (`max_depth=8`)** for daily temperature load forecasting, and select **Balanced Logistic Regression** whenever missing a rain event carries high operational risk.
