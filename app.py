import streamlit as st
import requests
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

st.title("Прогноз опадів")

st.write("Застосунок використовує дані Open-Meteo та модель машинного навчання для прогнозу опадів.")

latitude = st.number_input("Latitude", value=50.45)
longitude = st.number_input("Longitude", value=30.52)

start_date = st.text_input("Дата початку (YYYY-MM-DD)", "2023-01-01")
end_date = st.text_input("Дата кінця (YYYY-MM-DD)", "2023-06-30")

if st.button("Завантажити дані та навчити модель"):

    url = f"https://api.open-meteo.com/v1/forecast?latitude={latitude}&longitude={longitude}&start_date={start_date}&end_date={end_date}&daily=temperature_2m_max,temperature_2m_min,precipitation_sum,rain_sum,windspeed_10m_max&timezone=auto"

    response = requests.get(url)
    data = response.json()

    daily = data["daily"]

    df = pd.DataFrame({
        "date": daily["time"],
        "temp_max": daily["temperature_2m_max"],
        "temp_min": daily["temperature_2m_min"],
        "precipitation_sum": daily["precipitation_sum"],
        "rain_sum": daily["rain_sum"],
        "wind_speed": daily["windspeed_10m_max"]
    })

    st.write("Отримані дані")
    st.dataframe(df)

    df["rain_label"] = df["precipitation_sum"].apply(lambda x: 1 if x > 0 else 0)

    X = df[["temp_max", "temp_min", "wind_speed"]]
    y = df["rain_label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LogisticRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    st.write("Точність моделі:", accuracy)

    last_day = X.iloc[-1:].values

    prediction = model.predict(last_day)[0]
    probability = model.predict_proba(last_day)[0][1]

    st.subheader("Прогноз")

    if prediction == 1:
        st.write("Опади очікуються")
    else:
        st.write("Опадів не очікується")

    st.write("Ймовірність опадів:", round(probability, 2))
