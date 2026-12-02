# PM-ACCELERATOR — Weather Trend Forecasting

Data Science tech assessment for **PM Accelerator** (Basic + Advanced). This project analyzes the Kaggle **Global Weather Repository** to forecast daily temperatures and to study climate, air quality and geographical patterns.

> **PM Accelerator mission:** *"By making industry-leading tools and education available to individuals from all backgrounds, we level the playing field for future PM leaders. This is the PM Accelerator motto, as we grant aspiring and experienced PMs what they need most – Access. We introduce you to industry leaders, surround you with the right PM ecosystem, and discover the new world of AI product management skills."* — [pmaccelerator.io](https://www.pmaccelerator.io/about-us)

📄 **Full report with all figures and results: [REPORT.md](REPORT.md)**
📓 **Executed notebook: [weather_trend_forecasting.ipynb](weather_trend_forecasting.ipynb)**

---

## Results at a glance

| | |
|---|---|
| Data | 141,313 snapshot readings, 41 features, 16 May 2024 → 14 May 2026; 185 countries × 729 days after cleaning |
| Best forecast model | **Simple-average ensemble** of Ridge, Random Forest and Gradient Boosting |
| 1-day-ahead temperature | **MAE 1.44 °C**, R² 0.95 (persistence: 1.62 °C) |
| 7-day-ahead temperature | **MAE 1.94 °C**, R² 0.91 (persistence: 2.42 °C, a **20 % improvement**) |
| Global-mean 61-day forecast | Harmonic + AR(7): **MAE 0.57 °C** |
| Key data insight | Collection time drifted ~3 h earlier, which fakes a 3.5 °C "cooling" in Europe and Africa; the hour-adjusted change is within ±0.75 °C on every continent |

| Model (test set, 15 Mar – 14 May 2026) | MAE t+1 (°C) | MAE t+7 (°C) |
|---|---|---|
| Seasonal naive (last year) | 3.656 | 3.656 |
| Persistence | 1.616 | 2.415 |
| Ridge | 1.477 | 1.993 |
| Random Forest | 1.461 | 1.959 |
| Gradient Boosting | 1.441 | 1.979 |
| Ensemble — weighted (NNLS) | 1.450 | 1.948 |
| **Ensemble — simple average** | **1.436** | **1.937** |

![Model comparison](figures/05_model_comparison.png)

---

## What's covered

| Assessment requirement | Where |
|---|---|
| **Data cleaning:** missing values, outliers, normalization | Notebook §2 · Report §1. Covers hidden sentinels (−9999), physically impossible values, mislabelled countries, per-country time interpolation, IQR analysis + winsorising, log1p + z-score scaling |
| **EDA:** trends, correlations, patterns; temperature & precipitation visuals | §3 · Report §2. Includes hemispheric seasonality, zero-inflated precipitation, Spearman correlations, and the **observation-time drift** |
| **Forecasting with `last_updated`**, multiple metrics | §5 · Report §4. Daily panel indexed by `last_updated`; MAE, RMSE, MedAE, R², skill vs persistence |
| **Anomaly detection** | §4 · Report §3. Seasonal-residual robust z-score + Isolation Forest |
| **Multiple models + ensemble** | §5. Persistence, seasonal naive, Ridge, Random Forest, Gradient Boosting, harmonic regression, harmonic + AR(7); simple, NNLS-weighted and inverse-MSE-weighted ensembles |
| **Climate analysis** | §6.1. Hour-adjusted year-over-year change, seasonal amplitude and variability vs latitude |
| **Environmental impact** (air quality) | §6.2. Pollutant–weather correlations, ozone photochemistry, wind dispersion, PM2.5 geography |
| **Feature importance** (several techniques) | §6.3. RF impurity, permutation, mutual information, Ridge coefficients, Spearman; plus forecast-model drivers |
| **Spatial analysis** | §6.4. Lat/lon maps of temperature, rain, PM2.5 and seasonality; K-Means climate zones |
| **Geographical patterns** | §6.5. Continent comparison table and boxplots, country rankings |
| **PM Accelerator mission** | Top of README, report and notebook |

---

## Methodology

1. **Cleaning.** Dropped 27 rows with rare or mislabelled country names. Converted 4 sentinel pollutant values and 11 physically impossible readings to NaN, then imputed them by per-country time interpolation. Dropped imperial duplicate columns, winsorised heavy tails at the 99.9th percentile, and aggregated to a complete **country × day** panel (gaps ≤ 3 days interpolated).
2. **Continents** were derived from IANA timezones, which cover every country. The Americas are split into North and South, and island timezones are mapped explicitly.
3. **Forecasting.** Direct 1-day and 7-day-ahead models with a strict chronological split: train → validation (used only to learn ensemble weights) → test (models refit on train + validation). Features include temperature lags and rolling stats, weather at the forecast origin, hemisphere-aware seasonal terms, last-year values, location, and observation hour.
4. **Advanced analyses** are described in the [report](REPORT.md).

The run produces all figures in `figures/` and key numbers in `results/metrics.json`.

---

## How to run

```bash
git clone https://github.com/saisanthos/PM-ACCELERATOR.git
cd PM-ACCELERATOR
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Get the data.** Either:
- download `GlobalWeatherRepository.csv` from [Kaggle](https://www.kaggle.com/datasets/nelgiriyewithana/global-weather-repository) and put it in `data/`, **or**
- do nothing: the notebook falls back to `kagglehub` and downloads the latest version automatically (needs Kaggle access).

**Run the notebook:**
```bash
jupyter notebook weather_trend_forecasting.ipynb
# or headless:
jupyter nbconvert --to notebook --execute --inplace weather_trend_forecasting.ipynb
```
A full run takes about 4 minutes on a laptop. It is also Colab-friendly: upload the CSV next to the notebook, or set `WEATHER_CSV=/path/to/file.csv`.

> The committed results use the dataset version covering 16 May 2024 – 14 May 2026. The Kaggle dataset is updated daily, so a fresh download will produce slightly different numbers.

## Repository structure

```
├── weather_trend_forecasting.ipynb   # full analysis, executed with outputs
├── REPORT.md                         # written report: methods, results, insights, figures
├── figures/                          # all charts used in the report
├── results/metrics.json              # key metrics and numbers
├── data/                             # place GlobalWeatherRepository.csv here (not committed)
└── requirements.txt
```

## Tech stack
Python · pandas · NumPy · SciPy · scikit-learn (Ridge, Random Forest, HistGradientBoosting, Isolation Forest, K-Means, PCA, permutation importance, mutual information) · Matplotlib · Seaborn · Jupyter

## Dataset
[World Weather Repository](https://www.kaggle.com/datasets/nelgiriyewithana/global-weather-repository) by Nidula Elgiriyewithana (Kaggle).
