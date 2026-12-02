# Weather Trend Forecasting — Report

**PM Accelerator · Data Science Tech Assessment (Basic + Advanced)**

> ### PM Accelerator mission
> *"By making industry-leading tools and education available to individuals from all backgrounds, we level the playing field for future PM leaders. This is the PM Accelerator motto, as we grant aspiring and experienced PMs what they need most – Access. We introduce you to industry leaders, surround you with the right PM ecosystem, and discover the new world of AI product management skills."*
> — [pmaccelerator.io/about-us](https://www.pmaccelerator.io/about-us)

All code, outputs and figures come from [`weather_trend_forecasting.ipynb`](weather_trend_forecasting.ipynb). Key numbers are also saved in [`results/metrics.json`](results/metrics.json).

---

## Executive summary

| | |
|---|---|
| **Data** | Kaggle *Global Weather Repository*: 141,313 snapshot readings, 41 features, **16 May 2024 → 14 May 2026**, one capital-city station per country |
| **Panel used for forecasting** | 185 countries × 729 days, indexed by `last_updated` |
| **Best model** | **Simple-average ensemble** (Ridge + Random Forest + Gradient Boosting). MAE **1.44 °C** one day ahead and **1.94 °C** seven days ahead, which is 11 % and 20 % better than persistence |
| **Most important finding** | The data-collection time **drifted about 3 hours earlier** (≈12:40 → 09:50 local time). Uncorrected, this looks like a 3.5 °C one-year cooling in Europe and Africa; after adjusting for the reading hour, every continent's change is within ±0.75 °C |
| **Other highlights** | Air quality is driven by weather (ozone ↔ temperature/UV, PM2.5/CO ↔ wind); seasonal amplitude rises steeply with latitude (ρ = 0.87); unsupervised clustering recovers five textbook climate zones |

---

## 1. Data cleaning & preprocessing

The file has **zero explicit NaNs**, but closer inspection turned up the following issues:

| Issue | Found | Treatment |
|---|---|---|
| Rare country labels: foreign-language duplicates (`Польша` → *Beirut*, `火鸡`, `Bélgica` → *Bern*) and one-off records | 27 rows / 25 labels | dropped (too few days to form a series) |
| Sentinel pollutant values (CO = −9999, PM10 = −1848) | 4 | → NaN |
| Physically impossible values (79.3 °C, 2 963 km/h wind, 3 006 mb) | 11 | → NaN |
| NaNs created above | 15 | **per-country time interpolation** (weather is autocorrelated), then median |
| Heavy right tails (precipitation, wind, pollutants) | IQR outliers 2–20 % | real events kept; **winsorised at the 99.9th percentile** for modelling |
| Imperial duplicates (°F, mph, in) | 7 columns | dropped (perfectly collinear) |
| Several readings per country-day | ≈ 5 % of days | aggregated to a **country × day panel**; gaps ≤ 3 days interpolated |
| **Observation-time drift** | see §2.3 | reading hour kept as a variable and used in adjustment and models |

**Normalization:** `log1p` for skewed variables (PM2.5 skew 4.7 → 0.1), then z-score standardisation for distance and variance-based methods (Isolation Forest, PCA, K-Means, Ridge). Tree models use the cleaned raw values.

**Continents** are derived from each station's IANA timezone (e.g. `Europe/…`), which covers all 185 countries: Africa 50, Asia 46, Europe 43, North America 23, Oceania 13, South America 11.

![Boxplots after cleaning](figures/02_outlier_boxplots.png)

---

## 2. Exploratory data analysis

### 2.1 Temperature and precipitation over time
![Temperature and precipitation](figures/03_temp_precip_timeseries.png)

* The global mean temperature follows the **Northern-Hemisphere** cycle, because most stations are in the north. Splitting by hemisphere shows two opposite cycles: the north swings about 18 °C, the south about 8.5 °C.
* Precipitation is **zero-inflated**: 67 % of readings are 0 mm and only 16.5 % show rain above 0.1 mm. Rain frequency peaks in the northern summer (monsoon season).

![Distributions](figures/03_distributions.png)
![Monthly heatmaps](figures/03_monthly_heatmaps.png)

### 2.2 Correlations
![Correlation heatmap](figures/03_correlation_heatmap.png)

The strongest relationships (Spearman) are: temperature ~ |latitude| (−0.53), temperature ~ pressure (−0.48), humidity ~ UV (−0.59), and precipitation ~ cloud (+0.53).

### 2.3 A hidden confounder: observation time
![Observation time drift](figures/03_observation_time_drift.png)

Each row is a **snapshot** taken at `last_updated`, not a daily mean. The collection run moved from 08–14 UTC in year 1 to 06–09 UTC in year 2. As a result, European and African stations are read in the early morning (cooler), and Australian stations in the early evening instead of late evening (warmer). This affects any year-over-year comparison and the *seasonal-naive* forecast baseline.

---

## 3. Advanced EDA — anomaly detection

| Method | What it flags | Result |
|---|---|---|
| **Seasonal-residual robust z-score** (temperature minus 31-day rolling median, scaled by country MAD, \|z\| > 4) | temperature unusual *for that place and season* | 1,353 country-days (1.0 %): 355 warm, 998 cold. Example: Brazil, 25 Jun 2024, 12 °C below normal |
| **Isolation Forest** (8 standardised weather variables, 1 % contamination) | unusual *combinations* | 1,349 country-days; only 52 overlap with the z-score method, so the two are complementary |

Isolation-Forest anomalies are mostly **storm days**: about **16× normal precipitation, 2× wind, 2× cloud**, with lower pressure and temperature. Many cold z-score anomalies are early-morning readings, another trace of the observation-time effect.

![Anomalies](figures/04_anomalies_timeseries.png)
![Isolation Forest](figures/04_isolation_forest.png)

---

## 4. Forecasting (using `last_updated`)

**Task:** forecast each country's daily temperature **1 day** and **7 days** ahead (direct multi-horizon), across 185 countries.
**Split (chronological, no leakage):** train to 13 Jan 2026 → validation 14 Jan – 14 Mar 2026 (used to learn ensemble weights) → **test 15 Mar – 14 May 2026** (11,284 country-days; models refit on train + validation).
**Features:** temperature lags and rolling statistics, other weather variables at the forecast origin, pressure tendency, same-week-last-year, hemisphere-aware seasonal terms (day-of-year × latitude), location, and reading hour.
**Metrics:** MAE, RMSE, median AE, R², and skill relative to persistence. MAPE is not used because temperatures cross 0 °C.

| Model | MAE t+1 | RMSE t+1 | R² t+1 | MAE t+7 | RMSE t+7 | R² t+7 | Skill t+7 |
|---|---|---|---|---|---|---|---|
| Seasonal naive (same week last year) | 3.656 | 4.770 | 0.713 | 3.656 | 4.770 | 0.713 | −51 % |
| Persistence (latest value) | 1.616 | 2.364 | 0.930 | 2.415 | 3.464 | 0.849 | 0 % |
| Ridge regression | 1.477 | 2.104 | 0.944 | 1.993 | 2.775 | 0.903 | 17.5 % |
| Random Forest | 1.461 | 2.092 | 0.945 | 1.959 | 2.747 | 0.905 | 18.9 % |
| Gradient Boosting (HistGBM) | 1.441 | 2.055 | 0.947 | 1.979 | 2.794 | 0.902 | 18.1 % |
| Ensemble — weighted (NNLS on validation) | 1.450 | 2.079 | 0.946 | 1.948 | 2.726 | 0.906 | 19.3 % |
| **Ensemble — simple average** | **1.436** | 2.056 | **0.947** | **1.937** | **2.717** | **0.907** | **19.8 %** |

![Model comparison](figures/05_model_comparison.png)

* **The ensemble improves accuracy.** The simple average beats every individual model at both horizons. The advantage over persistence grows with horizon (11 % at t+1, 20 % at t+7).
* The **validation-weighted ensemble** is a close second. Its weights (Ridge 0.55–0.67) were learned on a winter window and do not transfer perfectly to spring, so equal weights are the more robust choice under seasonal shift.
* An ablation found that the **reading-hour feature adds no accuracy** (MAE change 0.0 % at t+1, −0.2 % at t+7). The drift is gradual, so recent lags already absorb it.
* Error by continent (t+1): North America 0.94 °C (mostly Central America and the Caribbean), Africa 1.12, Oceania 1.13, South America 1.17, Asia 1.83, Europe 1.84. Errors are larger where mid-latitude weather systems drive day-to-day changes.

![Forecast examples](figures/05_forecast_examples.png)

### Global mean temperature — 61-day forecast and 30-day outlook

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Seasonal naive | 2.427 | 2.492 | −3.00 |
| Ensemble — simple average | 1.185 | 1.240 | 0.01 |
| Ensemble — inverse-MSE weighted | 0.638 | 0.714 | 0.67 |
| Harmonic regression (trend + annual Fourier) | 0.572 | 0.651 | 0.73 |
| **Harmonic + AR(7)** | **0.565** | **0.646** | **0.73** |

The weighted ensemble learns to almost ignore the seasonal-naive model (weight 0.04), which the observation-time drift makes unreliable. The simple average, by contrast, is dragged down by that weak member. This shows why ensemble weights should be validated rather than assumed equal. **Outlook:** the global mean is forecast to rise from about 21.5 °C to about 22.8 °C over 15 May – 13 June 2026 (±0.6 °C).

![Global forecast](figures/05_global_forecast.png)

---

## 5. Unique analyses

### 5.1 Climate analysis
| Continent | Raw Δ (Year 2 − Year 1) | **Hour-adjusted Δ** |
|---|---|---|
| Europe | −3.49 °C | **−0.11 °C** |
| Africa | −3.48 °C | **−0.50 °C** |
| South America | −0.67 °C | **−0.12 °C** |
| North America | −0.49 °C | **+0.25 °C** |
| Asia | −0.19 °C | **+0.73 °C** |
| Oceania | +1.25 °C | **−0.27 °C** |

The adjusted estimate compares the same country and month across years, controlling for a continent-specific daily temperature cycle. The raw numbers imply a 1.8 °C global "cooling" in one year; almost all of it is the earlier reading time. Seasonal amplitude rises steeply with latitude (ρ = 0.87): 3–5 °C at the equator versus up to 40 °C in continental Asia. Day-to-day variability also rises with latitude (ρ = 0.71). *Two years of data cannot establish a climate trend.*

![Climate analysis](figures/06_climate_analysis.png)

### 5.2 Environmental impact — air quality
* **Ozone** rises with temperature and UV (ρ = +0.31 with UV) and falls with humidity (−0.40), the signature of photochemical formation.
* **CO and PM2.5 fall as wind increases** (ρ = −0.27 and −0.13): wind disperses pollution.
* Median PM2.5 is highest in Asia (24.6 µg/m³) and lowest in Oceania (5.4). The worst countries are China (111), India (100) and Saudi Arabia (98), at 3–7× the WHO 24-hour guideline of 15 µg/m³.

![Air quality vs weather](figures/06_air_quality_weather.png)
![Air quality geography](figures/06_air_quality_geography.png)

### 5.3 Feature importance — five techniques
Target: same-day temperature from the other measurements (Random Forest R² = 0.95 on held-out rows). The techniques compared are RF impurity, permutation importance, mutual information, standardised Ridge coefficients, and Spearman correlation.
* **|Latitude| ranks first under four of five methods.** Pressure, UV index and the seasonal cosine follow.
* Humidity ranks first by mutual information but only 8th by tree importance: its relationship is strong but non-linear and overlaps with other variables. This is why several methods are compared.
* For the **forecast** model, recent temperature dominates (lag-1, 7- and 30-day means), followed by last-year values and reading hour.

![Feature importance](figures/06_feature_importance.png)
![Forecast drivers](figures/06_forecast_feature_importance.png)

### 5.4 Spatial analysis
![Spatial maps](figures/06_spatial_maps.png)

K-Means on each country's climate profile (mean temperature, seasonal amplitude, rain frequency, humidity, wind, cloud; k = 5 chosen by silhouette) recovers recognisable climate zones **without any labels**:

| Zone | Profile | Examples |
|---|---|---|
| Temperate / continental | 13 °C, amplitude 24 °C | Europe, Canada, USA, Japan, Mongolia, Argentina |
| Arid & semi-arid | 25 °C, amplitude 17 °C, rain 6 %, humidity 43 % | Gulf states, Egypt, Iran, India, China, Sahel |
| Wet equatorial | 27 °C, amplitude 4 °C, rain 44 % | Malaysia, Indonesia, Singapore, Philippines, Pacific islands |
| Tropical, calm winds | 24 °C, amplitude 5 °C, wind 9 km/h | Mexico, Brazil, Nigeria, Kenya, Thailand |
| Windy maritime & coastal | 24 °C, amplitude 6 °C, wind 22 km/h | Caribbean islands, Cape Verde, Senegal, Malta, New Zealand |

![Climate zones](figures/06_climate_zones.png)

### 5.5 Geographical patterns
| Continent | Mean temp | Temp std | Humidity | Wind km/h | Rain freq. | Median PM2.5 |
|---|---|---|---|---|---|---|
| Africa | 25.2 °C | 5.1 | 62 % | 12.9 | 14 % | 16.3 |
| Oceania | 25.0 °C | 5.5 | 82 % | 17.7 | 33 % | 5.4 |
| Asia | 23.9 °C | 10.7 | 53 % | 12.6 | 18 % | 24.6 |
| North America | 22.2 °C | 6.8 | 84 % | 13.2 | 15 % | 9.6 |
| South America | 18.4 °C | 6.4 | 82 % | 7.7 | 17 % | 10.0 |
| Europe | 13.0 °C | 10.0 | 70 % | 12.7 | 13 % | 11.7 |

Hottest: UAE and Qatar (32.1 °C). Coldest: Mongolia (3.8 °C). Rainiest by frequency: Malaysia (62 % of readings). Windiest: Somalia (26.9 km/h). Note that UV and rain frequency are snapshot values, so continents read at night (the Americas) or in the evening (Oceania) show low UV.

![Continent comparison](figures/06_continent_comparison.png)

---

## 6. Limitations and next steps
* **Snapshot data:** one reading per day, at a drifting time. Daily max/min or hourly data would remove the biggest confounder.
* **One station per country** (mostly capitals), so countries such as Russia, Brazil or the USA are represented by a single point.
* **Two years** of data: enough for seasonality, not for climate trends.
* Next steps: hour-normalised temperature as the forecast target, probabilistic forecasts (quantile GBM), and deep sequence models (LSTM/TFT) once more history is available.
