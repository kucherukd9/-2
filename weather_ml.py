import requests
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# координати Києва за замовчуванням
latitude = 50.45
longitude = 30.52

start_date = "2023-01-01"
end_date = "2023-06-30"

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

# збереження CSV
df.to_csv("weather_daily.csv", index=False)

print("Дані збережено у weather_daily.csv")

# створення цільової змінної
df["rain_label"] = df["precipitation_sum"].apply(lambda x: 1 if x > 0 else 0)

# ознаки
X = df[["temp_max", "temp_min", "wind_speed"]]

# ціль
y = df["rain_label"]

# розбиття train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# модель
model = LogisticRegression()

model.fit(X_train, y_train)

# прогноз на тесті
y_pred = model.predict(X_test)

print("\nТочність моделі:")
print(accuracy_score(y_test, y_pred))

print("\nДетальні метрики:")
print(classification_report(y_test, y_pred))

# прогноз для останнього дня
last_day = X.iloc[-1:].values

prediction = model.predict(last_day)[0]
prob = model.predict_proba(last_day)[0][1]

print("\nПрогноз на наступний день:")

if prediction == 1:
    print("Опади очікуються")
else:
    print("Опадів не очікується")

print("Ймовірність опадів:", round(prob, 2))
