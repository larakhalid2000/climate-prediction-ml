# Climate Prediction with Machine Learning

How well can CO₂ emissions, methane, population and geography explain a country's climate? This project merges three global datasets (178 countries, 1940–2024), trains regression models to predict **average annual temperature** and **annual precipitation**, and serves them in an interactive **Streamlit web app**.

**Course:** CS361 Introduction to Artificial Intelligence — Prince Sultan University
**Author:** Lara AlKahtani

---

## Results

| Target | Model | MAE | RMSE | R² |
|---|---|---|---|---|
| Average temperature (°C) | **Linear Regression** | **0.39** | **0.53** | **0.996** |
| Average temperature (°C) | Random Forest (100 trees) | 0.54 | 1.01 | 0.985 |
| Precipitation (mm/year) | Linear Regression | 129.0 | 196.0 | 0.941 |
| Precipitation (mm/year) | Random Forest (100 trees) | 128.9 | 196.8 | 0.941 |

Temperature is predicted within about 0.4 °C on unseen data. Geography (country) explains most of the variation, while year and emissions capture the warming trend over time.

## Streamlit app

Pick a model, a country, a year and emission values in the sidebar, then press **Predict** to get the expected temperature and precipitation. The app also shows model performance, a dataset preview and global trend charts.

![Climate Prediction App](screenshots/app_prediction.png)

## Pipeline

1. **Data collection** — average monthly surface temperature, annual precipitation, and CO₂ / methane / population data (Our World in Data).
2. **Cleaning** — monthly temperatures aggregated to yearly averages, unneeded columns removed, columns renamed to a common `country` / `year` key.
3. **Merging** — inner join on country and year → 15,810 rows; missing values dropped → 14,064 rows; world aggregate removed → 13,979 rows.
4. **Exploratory analysis** — global temperature and CO₂ trends, hottest / coldest countries, top emitters.
5. **Feature engineering** — one-hot encoded countries (181 features).
6. **Modeling and evaluation** — Linear Regression vs Random Forest for each target, scored with MAE, RMSE and R², plus actual-vs-predicted plots and feature importance.
7. **Deployment** — Streamlit app (`app.py`) that trains both models and returns live predictions from user inputs.

## Tech stack

Python · pandas · scikit-learn · Streamlit · Matplotlib · seaborn · Jupyter

## Files

| File | Description |
|---|---|
| `app.py` | Streamlit prediction app |
| `climate project.ipynb` | Full analysis and models |
| `average-monthly-surface-temperature.csv` | Temperature source data |
| `average-precipitation-per-year.csv` | Precipitation source data |
| `owid-co2-data.csv` | CO₂, methane and population data |
| `merged_climate_data.csv` | Cleaned, merged dataset used by the app and models |
| `requirements.txt` | Python packages |

## How to run

```bash
pip install -r requirements.txt
streamlit run app.py              # web app
jupyter notebook "climate project.ipynb"   # full analysis
```
