# Flight Price Prediction ✈️

An end-to-end Machine Learning project that predicts **flight ticket prices** in India using **Decision Tree** and **Random Forest** regressors — demonstrating how ensemble methods reduce overfitting and improve generalization over a single decision tree.

---

## 📌 Problem Statement

We have data about **300,153 flight bookings** in India across various airlines, routes, and booking windows. Each row represents one flight booking.

**Goal:** Predict the **price of a flight ticket** (in Indian Rupees) based on features like airline, route, stops, class, duration, and days left before departure.

---

## 📊 Dataset

| Feature | Description | Type |
|---|---|---|
| `airline` | Name of the airline | Categorical |
| `flight` | Flight code | Categorical — **Dropped** (high cardinality) |
| `source_city` | City of departure | Categorical |
| `departure_time` | Time of departure (Morning, Evening, etc.) | Categorical |
| `stops` | Number of stops (zero, one, two or more) | Categorical |
| `arrival_time` | Time of arrival | Categorical |
| `destination_city` | City of arrival | Categorical |
| `class` | Cabin class (Economy / Business) | Categorical |
| `duration` | Flight duration in hours | Numeric |
| `days_left` | Days between booking and departure | Numeric |
| `price` | **Target** — ticket price in INR | Numeric |

- **Initial size:** 300,153 rows, 12 columns
- **Final size after cleaning:** 300,153 rows, 9 features + 1 target
- No missing values, no duplicates

---

## 🗂️ Project Structure

```
flight-price-prediction/
│
├── 01_eda_cleaning.ipynb       # EDA, cleaning, saving cleaned dataset
├── 02_modeling.ipynb           # Preprocessing, training, evaluation, interpretation
├── flight.csv                  # Raw dataset
├── flight_cleaned.csv          # Cleaned dataset (output of 01)
└── README.md
```

---

## 🛠️ Project Pipeline

1. **Load Data**
2. **EDA** — distributions, outliers, feature vs target analysis, cardinality check
3. **Data Cleaning** — drop useless columns, verify no missing values/duplicates
4. **Save** cleaned dataset
5. **Train-Test Split** — 80/20
6. **Encoding** — `OneHotEncoder(drop='first')` for categorical columns
7. **Scaling** — `StandardScaler` for numeric columns
8. **Combine** — `np.hstack()` to merge encoded + scaled arrays
9. **Train Decision Tree** — `DecisionTreeRegressor`
10. **Evaluate Decision Tree** — RMSE, R², overfitting check
11. **Train Random Forest** — `RandomForestRegressor`
12. **Evaluate Random Forest** — RMSE, R², overfitting check
13. **Compare** both models
14. **Interpret** — `feature_importances_`

> **Key rule followed throughout:** Split always comes before any `.fit()`-based transformation to prevent data leakage.

---

## 🔍 EDA Highlights

- `class` (Economy vs Business) showed the largest price gap — confirmed as strongest predictor
- `duration` and `days_left` showed moderate positive correlation with price
- `flight` column had **1,561 unique values** (high cardinality) → dropped
- No missing values or duplicates found
- Price outliers kept — high prices are real, not errors

---

## 📈 Results

### Decision Tree vs Random Forest

| Metric | Decision Tree | Random Forest |
|---|---|---|
| **Train R²** | 0.9993 | 0.9975 |
| **Test R²** | 0.9440 | 0.9637 |
| **RMSE** | ₹5,373 | ₹4,323 |
| **Overfit Gap** | 0.0553 | 0.0338 |

### Key Takeaways
- Decision Tree **memorized** training data (Train R² = 0.9993 ≈ perfect) → classic overfitting
- Random Forest **reduced overfitting** by averaging 100 trees — gap dropped from 0.0553 → 0.0338
- Test R² improved by **+0.0197** and RMSE dropped by **Rs.1,050**

---

## 🔎 Model Interpretation — Feature Importances

| Feature | Importance | Real-world meaning |
|---|---|---|
| `class_Economy` | 87.99% | Cabin class is by far the strongest price driver |
| `duration` | 5.88% | Longer flights cost more |
| `days_left` | 1.85% | Earlier booking = cheaper |
| `airline_Vistara` | 0.53% | Vistara tends to price higher |
| `airline_Air_India` | 0.50% | Air India pricing pattern |

**Key takeaway:** `class` alone explains ~88% of price variance — everything else is secondary.

> The real test would be predicting prices **within Economy class only** — that's where `duration`, `days_left`, and `airline` would become meaningful predictors.

---

## ⚠️ Known Limitations

- **`class` dominance** — with one feature explaining 88% of variance, the model doesn't need to learn much else; performance within a single class would be weaker
- **Random Forest still overfits slightly** (Train R² = 0.9975) — hyperparameter tuning (`max_depth`, `min_samples_split`) could reduce this further
- **No hyperparameter tuning** — default `n_estimators=100` used; GridSearchCV could improve results

---

## 🚀 Future Improvements

- Tune hyperparameters with `GridSearchCV` (max_depth, n_estimators, min_samples_split)
- Try `GradientBoostingRegressor` or `XGBRegressor` for further improvement
- Analyze Economy and Business class separately
- Engineer new features (e.g. route = source + destination combined)

---

## 🧰 Tech Stack

- Python
- Pandas, NumPy
- Plotly, Matplotlib, Seaborn
- Scikit-learn

---

## 📂 How to Run

```bash
pip install pandas numpy matplotlib seaborn plotly scikit-learn
```

1. Run `01_eda_cleaning.ipynb` top to bottom → generates `flight_cleaned.csv`
2. Run `02_modeling.ipynb` top to bottom → trains and evaluates both models

---