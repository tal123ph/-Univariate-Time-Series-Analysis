# 📈 Univariate Time Series Analysis and Forecasting of the S&P 500 Index

> **Final Year Project** — Forecasting the daily closing price of the S&P 500 stock market index using **Double Exponential Smoothing (Holt's Linear Trend Method)**, with a full evaluation of how forecast accuracy changes with the forecast horizon.

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)
![statsmodels](https://img.shields.io/badge/statsmodels-Time%20Series-4B8BBE)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📑 Table of Contents

1. [Project Overview](#-project-overview)
2. [Objectives](#-objectives)
3. [Dataset](#-dataset)
4. [Project Workflow](#-project-workflow)
5. [Methodology](#-methodology)
6. [Results](#-results)
7. [Key Findings](#-key-findings)
8. [Corrections Made During the Project](#-corrections-made-during-the-project)
9. [Project Structure](#-project-structure)
10. [How to Run](#-how-to-run)
11. [Limitations and Future Work](#-limitations-and-future-work)
12. [Author](#-author)

---

## 🔍 Project Overview

The **S&P 500 (Standard & Poor's 500)** is a stock market index that tracks about 500 of the largest publicly traded companies in the United States. It is widely used as a measure of the health of the US equity market.

This project performs a **univariate time series analysis** on the S&P 500, which means only one variable is used: the **daily closing price**. The future value is predicted using only the past values of the same series.

The project covers the complete data science pipeline:

- Downloading real market data from Yahoo Finance
- Cleaning and preparing the data
- Descriptive statistics and exploratory data analysis (EDA)
- Checking for trend and seasonality
- Building a **Double Exponential Smoothing** forecasting model
- Evaluating the model with MAE, MSE, RMSE and MAPE
- Comparing the model against simple benchmark methods
- Measuring accuracy at different forecast horizons (1 day to 5 years)
- Improving long-term forecasts with a **log transformation**
- Forecasting the **next 30 business days**

---

## 🎯 Objectives

1. Collect more than 75 years of daily S&P 500 data.
2. Identify the main components of the series (trend, seasonality, cycles, irregular movements).
3. Choose a suitable forecasting method based on these components.
4. Build and evaluate a Double Exponential Smoothing model.
5. Understand **why** the error is large or small, rather than reporting one number.
6. Produce a short-term forecast of the index.

---

## 📊 Dataset

| Property | Details |
|---|---|
| **Source** | [Yahoo Finance](https://finance.yahoo.com/quote/%5EGSPC/) via the `yfinance` Python library |
| **Ticker** | `^GSPC` (S&P 500 Index) |
| **Period** | 3 January 1950 – 10 December 2026 |
| **Frequency** | Daily (trading days) |
| **Observations** | 19,358 trading days |
| **Missing values** | 0 |

### Variables

| Variable | Description |
|---|---|
| `Date` | Date of the stock market observation (used as the index) |
| `SP500` | Daily closing value of the S&P 500 index |

### Descriptive Statistics

| Statistic | Value |
|---|---|
| Count | 19,358 |
| Mean | 994.52 |
| Standard deviation | 1,481.85 |
| Minimum | 16.66 (1950) |
| 25% | 89.94 |
| Median (50%) | 287.93 |
| 75% | 1,291.78 |
| Maximum | 7,818.93 |

The mean is much larger than the median, which shows the data is **strongly right-skewed**: the index grew slowly for decades and then much faster in recent years.

> The notebook saves the downloaded data as `SP500_50000.csv` and `SP500_50000.xlsx`.

### Data Source Screenshot

Historical daily prices of the S&P 500 (`^GSPC`) on Yahoo Finance. The latest close of **7,046.57** on 10 Dec 2026 is the same value as the last row of the dataset in this project.

![Yahoo Finance S&P 500 Historical Data](preview.webp)

---

## 🔄 Project Workflow

```
 ┌──────────────────┐   ┌──────────────┐   ┌──────────────────┐   ┌───────────────┐
 │ Data Extraction  │──▶│ Data Cleaning│──▶│ Descriptive Stats│──▶│      EDA      │
 │   (yfinance)     │   │ (null check) │   │   & Data Info    │   │ (trend plot)  │
 └──────────────────┘   └──────────────┘   └──────────────────┘   └───────┬───────┘
                                                                          │
 ┌──────────────────┐   ┌──────────────┐   ┌──────────────────┐   ┌───────▼───────┐
 │ 30-Day Forecast  │◀──│  Evaluation  │◀──│ Double Exp.      │◀──│ Train / Test  │
 │                  │   │ (MAPE, etc.) │   │ Smoothing Model  │   │  Split 80/20  │
 └──────────────────┘   └──────┬───────┘   └──────────────────┘   └───────────────┘
                               │
              ┌────────────────┼──────────────────┐
              ▼                ▼                  ▼
     Benchmark models   Error by horizon   Log transformation
```

---

## 🧠 Methodology

### 1. Data Extraction

Data is downloaded directly from Yahoo Finance with `yfinance`, keeping only the `Close` column:

```python
import yfinance as yf

df = yf.download("^GSPC", start="1950-01-01", auto_adjust=False, progress=False)
df = df[["Close"]].dropna()
df.columns = ["SP500"]
```

### 2. Data Cleaning

- Checked for missing values: **none** were found.
- The index was converted to a regular **Business Day (`B`)** frequency and gaps (market holidays) were forward-filled. This gives the model an evenly spaced series.

### 3. Exploratory Data Analysis

![S&P 500 Time Series](01_sp500_time_series.png)

| Component | What the Graph Shows | Interpretation |
|---|---|---|
| **Trend** | Clearly upward | The S&P 500 generally increases over the long term. |
| **Seasonality** | No repeating pattern | No regular pattern at fixed intervals. |
| **Cyclic variation** | Large rises and falls | Multi-year expansions and declines (e.g. 2000, 2008, 2020). |
| **Irregular variation** | Sudden sharp moves | Unexpected events cause short-term volatility. |

Because the series has a **trend but no seasonality**, **Double Exponential Smoothing** is the appropriate model.

### 4. Confirming Trend and Seasonality

To confirm the visual analysis, the monthly log price was decomposed and an **Augmented Dickey-Fuller (ADF)** test was applied.

![Seasonal Decomposition](03_seasonal_decomposition.png)

| Test | Result | Meaning |
|---|---|---|
| Trend size (log scale) | **5.969** | Very strong trend |
| Seasonal size (log scale) | **0.024** | Almost no seasonality |
| ADF p-value | **1.0** | Series is non-stationary (has a trend) |

The trend component is about **250 times larger** than the seasonal component, which confirms the model choice.

### 5. Train/Test Split

A **chronological** split is used (no shuffling), because in time series the model must be trained on the past and tested on the future.

| Set | Share | Observations | Period |
|---|---|---|---|
| Training | 80% | 16,059 | 1950 – July 2011 |
| Testing | 20% | 4,014 | July 2011 – Dec 2026 |

### 6. Double Exponential Smoothing (Holt's Method)

Holt's method extends simple exponential smoothing by tracking **two components**:

**Level equation**

$$\ell_t = \alpha\, y_t + (1-\alpha)(\ell_{t-1} + b_{t-1})$$

**Trend equation**

$$b_t = \beta\,(\ell_t - \ell_{t-1}) + (1-\beta)\, b_{t-1}$$

**Forecast equation** (*h* steps ahead)

$$\hat{y}_{t+h} = \ell_t + h\, b_t$$

| Symbol | Meaning |
|---|---|
| $y_t$ | Actual value at time *t* |
| $\ell_t$ | Smoothed level |
| $b_t$ | Smoothed trend (slope) |
| $\alpha$ | Level smoothing parameter (0 – 1) |
| $\beta$ | Trend smoothing parameter (0 – 1) |
| $h$ | Number of steps ahead |

```python
from statsmodels.tsa.holtwinters import ExponentialSmoothing

model = ExponentialSmoothing(y_train, trend="add", seasonal=None,
                             initialization_method="estimated")
fit = model.fit(optimized=True)
forecast = fit.forecast(len(y_test))
```

**Estimated parameters**

| Parameter | Value |
|---|---|
| α (level) | 0.93018 |
| β (trend) | 0.0 |
| Initial trend | 0.08269 points/day |

### 7. Evaluation Metrics

| Metric | Formula | Meaning |
|---|---|---|
| **MAE** | mean of \|actual − predicted\| | Average error in index points |
| **MSE** | mean of (actual − predicted)² | Penalises large errors |
| **RMSE** | √MSE | Error in the same units as the data |
| **MAPE** | mean of \|actual − predicted\| / actual × 100 | Average percentage error |

---

## 📈 Results

### Original Model (16-year forecast in one step)

| Metric | Value |
|---|---|
| MAE | 1,888.25 |
| MSE | 6,203,255.56 |
| RMSE | 2,490.63 |
| **MAPE** | **45.44%** |

![Actual vs Forecast](preview%20(2).webp)

![Train, Test and Forecast](preview%20(3).webp)

The forecast is almost a flat line because β = 0. The trend learned from 1950 (0.08 points per day) is never updated, so the forecast only reaches **≈ 1,677** in December 2026, while the actual value is **≈ 7,047**.

### Comparison with Benchmark Models

A MAPE value only means something when compared to a simple baseline.

| Model | MAPE % |
|---|---|
| Naive (tomorrow = today) | 49.94 |
| Simple Exponential Smoothing | 49.94 |
| Damped Holt | 49.42 |
| **Double Exponential Smoothing (this project)** | **45.44** |

The model **beats every benchmark**. All methods give 45–50% error, which shows the high MAPE is not a coding mistake: it comes from forecasting **16 years in one step**.

### Error by Forecast Horizon (Correct Evaluation)

Here the model is updated day by day with the same α and β, and the error is measured at different distances into the future:

| Forecast ahead | Days | MAPE % |
|---|---|---|
| **1 day** | 1 | **0.69** |
| 1 week | 5 | 1.56 |
| 1 month | 21 | 3.16 |
| 3 months | 63 | 5.38 |
| 6 months | 126 | 7.62 |
| 1 year | 252 | 12.28 |
| 3 years | 756 | 25.77 |
| 5 years | 1260 | 37.55 |

![MAPE by Horizon](05_mape_by_horizon.png)

The model is **very accurate for short-term forecasts** (under 1% for the next day), and the error grows steadily the further ahead it predicts.

### Log Transformation

The S&P 500 grows in **percentages** (an exponential curve), but Holt's additive model draws a **straight line**. Modelling the logarithm of the price turns percentage growth into a straight line:

| Model | MAPE (16-year forecast) |
|---|---|
| Raw price | 45.44% |
| **Log price** | **22.01%** |

![Raw vs Log Forecast](preview%20(4).webp)

The log transformation **cuts the long-term error by more than half**.

### Next 30 Business Days Forecast

The final model is trained on the full dataset (1950 – 10 Dec 2026) and forecasts the next 30 business days:

| Date | Forecast |
|---|---|
| 2026-12-11 | 7,064.07 |
| 2026-12-14 | 7,065.66 |
| 2026-12-15 | 7,067.25 |
| … | … |
| 2027-01-20 | 7,108.63 |
| 2027-01-21 | 7,110.22 |

![Next 30 Days](preview%20(1).webp)

> ⚠️ This forecast is for academic purposes only and is **not financial advice**.

---

## 💡 Key Findings

| Evaluation | MAPE |
|---|---|
| 16-year forecast (original result) | 45.44% |
| Naive / Simple ES / Damped Holt | 49.9% / 49.9% / 49.4% |
| Log price, 16-year forecast | ≈ 22% |
| **Next day (1 day ahead)** | **≈ 0.69%** |
| 1 month ahead | ≈ 3.16% |
| 1 year ahead | ≈ 12.28% |

1. **The S&P 500 has a strong upward trend and no seasonality**, so Double Exponential Smoothing is the correct model.
2. **The 45.44% MAPE is high only because the forecast covers 16 years in one step.** No simple method does better over that horizon.
3. **For short-term forecasting the model is very accurate**, with about 0.69% error for the next day.
4. **Smoothing methods are short-term forecasting methods.** Accuracy falls as the horizon grows.
5. **A log transformation is better for long-term forecasting** because the index grows in percentages.

---

## 🛠 Corrections Made During the Project

The notebook keeps the original work and adds a **"Solution: Corrections and Missing Steps"** section. Issues found and fixed:

| Issue | Explanation |
|---|---|
| β = 0 | The trend was never updated, so the model kept the 1950 slope for 16 years. |
| `asfreq('B').ffill()` | Added 715 artificial rows for market holidays (19,358 → 20,073). |
| "Previous MAPE 46.05%" | This value had no supporting cell in the notebook, so the comparison was removed. |
| `plt.tight_layout()` | Must be called **before** `plt.show()`, not after. |
| Single MAPE value | Replaced with a benchmark comparison and an error-by-horizon table. |

---

## 📁 Project Structure

```
📦 -Univariate-Time-Series-Analysis
 ┣ 📓 Final_Year_Project_Data_Analysis_with_solution.ipynb   # Main notebook
 ┣ 📄 SP500_50000.csv                                        # Dataset
 ┣ 🖼 preview.webp                                           # Yahoo Finance data screenshot
 ┣ 🖼 preview (1).webp                                       # Next 30 business days forecast
 ┣ 🖼 preview (2).webp                                       # Actual vs forecast
 ┣ 🖼 preview (3).webp                                       # Train, test and forecast
 ┣ 🖼 preview (4).webp                                       # Raw vs log price forecast
 ┣ 🖼 01_sp500_time_series.png                               # S&P 500 time series
 ┣ 🖼 03_seasonal_decomposition.png                          # Trend and seasonality check
 ┣ 🖼 05_mape_by_horizon.png                                 # Error by forecast horizon
 ┣ 📄 requirements.txt
 ┗ 📄 README.md
```

---

## ▶️ How to Run

### 1. Clone the repository

```bash
git clone https://github.com/tal123ph/-Univariate-Time-Series-Analysis.git
cd -- -Univariate-Time-Series-Analysis
```

### 2. Install the requirements

```bash
pip install yfinance pandas numpy matplotlib seaborn statsmodels scikit-learn openpyxl jupyter
```

Or create a `requirements.txt` with:

```
yfinance
pandas
numpy
matplotlib
seaborn
statsmodels
scikit-learn
openpyxl
jupyter
```

and run `pip install -r requirements.txt`.

### 3. Open the notebook

```bash
jupyter notebook Final_Year_Project_Data_Analysis_with_solution.ipynb
```

Run all cells from top to bottom. The data is downloaded live, so the newest values (and the exact numbers) will change depending on the day you run it.

> 💡 You can also open the notebook in **Google Colab** — all libraries except `yfinance` are pre-installed there (`!pip install yfinance`).

---

## 🧰 Tools and Libraries

| Library | Purpose |
|---|---|
| `yfinance` | Download S&P 500 data from Yahoo Finance |
| `pandas` | Data handling and time series indexing |
| `numpy` | Numerical calculations and log transformation |
| `matplotlib` / `seaborn` | Visualisation |
| `statsmodels` | Exponential smoothing, seasonal decomposition, ADF test |
| `scikit-learn` | Error metrics (MAE, MSE, MAPE) |

---

## 🚧 Limitations and Future Work

**Limitations**

- Only one variable (closing price) is used; volume, interest rates, inflation and news are ignored.
- Exponential smoothing cannot predict sudden shocks such as crashes.
- A single fixed 80/20 split was used.

**Future work**

- Compare with **ARIMA / SARIMA**, **Prophet** and **LSTM** neural networks.
- Use **rolling-origin (walk-forward) cross-validation**.
- Model **daily returns** instead of prices.
- Add **prediction intervals** to show forecast uncertainty.
- Use the actual trading calendar instead of forward-filled business days.

---

## 👤 Author

**Muhammad Talha**
Final Year Project — *Your Degree, Your University*

[![GitHub](https://img.shields.io/badge/GitHub-tal123ph-181717?logo=github&logoColor=white)](https://github.com/tal123ph)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Muhammad%20Talha-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/muhammad-talhae12b/)
[![Email](https://img.shields.io/badge/Email-mtalham99786%40gmail.com-D14836?logo=gmail&logoColor=white)](mailto:mtalham99786@gmail.com)

- 🐙 GitHub: [github.com/tal123ph](https://github.com/tal123ph)
- 💼 LinkedIn: [linkedin.com/in/muhammad-talhae12b](https://www.linkedin.com/in/muhammad-talhae12b/)
- 📧 Email: [mtalham99786@gmail.com](mailto:mtalham99786@gmail.com)

---

## 📜 License

This project is released under the [MIT License](LICENSE) and is intended for educational purposes.

> **Disclaimer:** This project is for academic study only. Nothing in it is financial or investment advice.
