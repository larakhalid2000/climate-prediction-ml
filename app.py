import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

st.set_page_config(page_title="Climate Prediction App", page_icon="🌍", layout="wide")

st.title("🌍 Climate Prediction App")
st.write("Predict average temperature and annual precipitation using greenhouse gas emissions and country data.")

@st.cache_data
def load_data():
    df = pd.read_csv("merged_climate_data.csv")
    df = df.dropna()
    return df

@st.cache_resource
def train_models(df):
    country_dummies = pd.get_dummies(df["country"], prefix="country", drop_first=True)
    X = pd.concat([df[["year", "co2", "co2_per_capita", "methane"]], country_dummies], axis=1)

    y_temp = df["avg_temperature"]
    y_precip = df["precipitation_mm"]

    X_train, X_test, y_temp_train, y_temp_test = train_test_split(
        X, y_temp, test_size=0.2, random_state=42
    )
    _, _, y_precip_train, y_precip_test = train_test_split(
        X, y_precip, test_size=0.2, random_state=42
    )

    lr_temp = LinearRegression()
    lr_precip = LinearRegression()
    rf_temp = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_precip = RandomForestRegressor(n_estimators=100, random_state=42)

    lr_temp.fit(X_train, y_temp_train)
    lr_precip.fit(X_train, y_precip_train)
    rf_temp.fit(X_train, y_temp_train)
    rf_precip.fit(X_train, y_precip_train)

    models = {
        "Linear Regression": {"temp": lr_temp, "precip": lr_precip},
        "Random Forest": {"temp": rf_temp, "precip": rf_precip},
    }

    metrics = {}
    for model_name, pair in models.items():
        temp_pred = pair["temp"].predict(X_test)
        precip_pred = pair["precip"].predict(X_test)
        metrics[model_name] = {
            "Temperature R²": r2_score(y_temp_test, temp_pred),
            "Temperature MAE": mean_absolute_error(y_temp_test, temp_pred),
            "Precipitation R²": r2_score(y_precip_test, precip_pred),
            "Precipitation MAE": mean_absolute_error(y_precip_test, precip_pred),
        }

    return models, X.columns, metrics

try:
    df = load_data()
except FileNotFoundError:
    st.error("merged_climate_data.csv was not found. Put app.py in the same folder as merged_climate_data.csv.")
    st.stop()

models, feature_columns, metrics = train_models(df)

st.sidebar.header("Input Values")
model_choice = st.sidebar.selectbox("Choose Model", ["Linear Regression", "Random Forest"])
country = st.sidebar.selectbox("Country", sorted(df["country"].unique()))
year = st.sidebar.slider("Year", int(df["year"].min()), int(df["year"].max()), 2024)
co2 = st.sidebar.number_input("CO₂ emissions", value=float(df["co2"].median()), min_value=0.0)
co2_per_capita = st.sidebar.number_input("CO₂ per capita", value=float(df["co2_per_capita"].median()), min_value=0.0)
methane = st.sidebar.number_input("Methane emissions", value=float(df["methane"].median()), min_value=0.0)

input_row = pd.DataFrame(np.zeros((1, len(feature_columns))), columns=feature_columns)
input_row.loc[0, "year"] = year
input_row.loc[0, "co2"] = co2
input_row.loc[0, "co2_per_capita"] = co2_per_capita
input_row.loc[0, "methane"] = methane

country_col = f"country_{country}"
if country_col in input_row.columns:
    input_row.loc[0, country_col] = 1

if st.button("Predict"):
    temp_prediction = models[model_choice]["temp"].predict(input_row)[0]
    precip_prediction = models[model_choice]["precip"].predict(input_row)[0]

    col1, col2 = st.columns(2)
    col1.metric("Predicted Average Temperature", f"{temp_prediction:.2f} °C")
    col2.metric("Predicted Annual Precipitation", f"{precip_prediction:.2f} mm")

st.subheader("Model Performance")
st.dataframe(pd.DataFrame(metrics).T)

st.subheader("Dataset Preview")
st.dataframe(df.head(20))

st.subheader("Global Trends")
trend = df.groupby("year")[["avg_temperature", "co2"]].mean()
st.line_chart(trend["avg_temperature"])
st.caption("Global average temperature over time")
st.line_chart(trend["co2"])
st.caption("Average CO₂ emissions over time")
