#  Tomato Price Prediction Using Machine Learning

A machine learning project for predicting **tomato market prices** using historical price, market arrival, and time-based information. The project combines time-series feature engineering with multiple regression algorithms and a weighted ensemble to generate robust price predictions.

---

## 📌Project Overview

Tomato prices can fluctuate significantly due to changes in market supply, seasonality, and historical price trends. This project develops a machine learning pipeline to predict future tomato prices using historical market data.

The approach combines:

* Temporal and seasonal feature engineering
* Historical price and arrival lag features
* Rolling statistics
* Estimated future market arrivals
* Multiple machine learning regression models
* Time-based validation
* Weighted ensemble learning
* Prediction post-processing

The final model generates predictions that can be exported as a `submission.csv` file.

---

## 🎯 Problem Statement

**Given historical tomato market data, predict the future price of tomatoes using historical prices, market arrivals, and seasonal patterns.**

The problem is formulated as a **supervised regression problem** where:

* **Input:** Date, market arrival, historical price information, and engineered temporal features
* **Output:** Predicted tomato price

---

## 🧠 Approach

The overall pipeline is:

```text
Historical Market Data
        │
        ▼
Data Preprocessing
        │
        ▼
Date & Temporal Feature Engineering
        │
        ▼
Arrival Estimation for Test Data
        │
        ▼
Lag & Rolling Features
        │
        ▼
Time-Based Train/Validation Split
        │
        ▼
┌─────────────────────────────────────┐
│        Multiple ML Models           │
│                                     │
│  Ridge │ Lasso │ Random Forest      │
│  XGBoost │ LightGBM                 │
└─────────────────────────────────────┘
        │
        ▼
Model Evaluation using RMSE
        │
        ▼
Weighted Ensemble
        │
        ▼
Prediction Post-Processing
        │
        ▼
Final Tomato Price Predictions
```


## 🔧 Feature Engineering

Feature engineering is an important part of the project.

### 1. Date Features

The date is decomposed into multiple temporal features:

```text
Year
Month
Day
Day of Week
Day of Year
Quarter
Week of Year
```

These features allow the models to learn seasonal and calendar-related patterns.

---

### 2. Weekend and Month Features

Additional binary features are created:

```text
is_weekend
is_month_start
is_month_end
```

These can capture changes in market behavior around weekends and month boundaries.

---

### 3. Cyclical Date Encoding

Month and day-of-year information are represented using sine and cosine transformations:

```text
month_sin
month_cos

dayofyear_sin
dayofyear_cos
```

This helps represent the cyclical nature of calendar features.

For example, December and January are close in the yearly cycle even though their numerical month values are far apart.

---

### 4. Season Feature

The year is divided into seasonal groups to help the model capture agricultural seasonality.

```text
Season
```

This provides the models with an additional representation of seasonal price behavior.

---

### 5. Arrival Transformations

The project creates additional representations of market arrival:

```text
Arrival_log
Arrival_squared
```

The logarithmic transformation helps reduce the influence of highly skewed arrival values, while the squared feature allows models to capture nonlinear relationships.

---

### 6. Lag Features

Historical information is incorporated through lag features.

Examples include:

```text
Price_lag_1
Price_lag_7
Price_lag_14
Price_lag_30

Arrival_lag_1
Arrival_lag_7
Arrival_lag_14
Arrival_lag_30
```

These represent previous prices and arrivals from different time periods.

For example:

```text
Price_lag_7
```

represents the price approximately seven days earlier.

---

### 7. Rolling Features

Rolling statistics are used to capture recent trends:

```text
Price_roll_mean_7
Price_roll_mean_14
Price_roll_mean_30
```

These represent average historical prices over different windows.

The rolling calculations use shifted historical values so that the current target price is not included in its own feature calculation.

---

## 📈 Estimating Future Market Arrival

The test dataset does not provide the future target price and may also lack future arrival information.

To obtain an arrival estimate, the project uses historical seasonal patterns.

Historical arrivals are grouped by calendar periods and their median values are calculated.

A trend adjustment is also applied to account for changes in market arrival patterns over time.

Conceptually:

```text
Historical Arrival
       ↓
Seasonal Pattern
       ↓
Recent Trend
       ↓
Estimated Future Arrival
```

This estimated arrival value is then used as an input feature for price prediction.

---

## 🤖 Machine Learning Models

Five regression models are trained and evaluated.

### 1. Ridge Regression

Ridge Regression provides a regularized linear baseline.

It is useful for capturing relatively linear relationships while reducing overfitting.

---

### 2. Lasso Regression

Lasso Regression uses L1 regularization and can reduce the influence of less useful features by shrinking their coefficients.

---

### 3. Random Forest

Random Forest uses an ensemble of decision trees to capture nonlinear relationships between market features and tomato prices.

---

### 4. XGBoost

XGBoost is a gradient boosting algorithm capable of learning complex nonlinear relationships and feature interactions.

---

### 5. LightGBM

LightGBM is another gradient boosting algorithm designed for efficient and powerful learning on structured/tabular datasets.

---

## 🧪 Model Validation

Since this is a forecasting problem, a random train-test split is inappropriate because it can mix future information with past information.

Instead, the project uses a **time-based validation strategy**.

Conceptually:

```text
Past Data                         Future Data
─────────────────────────────────────────────────
        Training                  Validation
─────────────────────────────────────────────────►
                                  Time
```

The later portion of the historical dataset is held out as validation data.

This provides a more realistic estimate of how the models perform when predicting future observations.

---

## 📏 Evaluation Metric

The primary evaluation metric is:

### Root Mean Squared Error (RMSE)

```text
RMSE = √(Mean Squared Error)
```

RMSE penalizes larger prediction errors more heavily.

**Lower RMSE indicates better predictive performance.**

The validation RMSE of each model is compared before creating the final ensemble.

---

## 🧩 Ensemble Learning

Instead of relying on a single model, predictions from the five models are combined.

The default ensemble weights are approximately:

| Model         | Weight |
| ------------- | -----: |
| Ridge         |    40% |
| Lasso         |    20% |
| Random Forest |    15% |
| XGBoost       |    15% |
| LightGBM      |    10% |

The final prediction is calculated as a weighted combination:

```text
Final Prediction =
    0.40 × Ridge Prediction
  + 0.20 × Lasso Prediction
  + 0.15 × Random Forest Prediction
  + 0.15 × XGBoost Prediction
  + 0.10 × LightGBM Prediction
```

The project can also derive weights based on inverse validation RMSE when the predefined weighting strategy is not used.

---

## 🛡️ Prediction Post-Processing

To reduce the possibility of extreme unrealistic predictions, the final predictions are clipped using historical price percentiles.

The project uses approximately:

```text
1st percentile → Lower bound
99th percentile → Upper bound
```

This prevents the ensemble from producing predictions far outside the historical price distribution.

---



> Dataset files may need to be obtained separately depending on the original dataset source.

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/<your-username>/tomato-price-prediction.git
cd tomato-price-prediction
```



## ▶️ Running the Project

Start Jupyter Notebook:

```bash
jupyter notebook
```

Open:

```text
notebooks/Price_Predictor_Github.ipynb
```
