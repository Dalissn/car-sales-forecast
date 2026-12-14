# Import libraries
import pandas as pd
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

# Load dataset
df = pd.read_csv("../monthly-car-sales.csv")

# Create lag features ordered from the oldest month (lag_6) to the most recent (lag_1)
lag_cols = [f"lag_{i}" for i in range(6, 0, -1)]
for i in range(6, 0, -1):
    df[f"lag_{i}"] = df["Sales"].shift(i)

# Remove the first six months because they do not have a full sales history
df = df.dropna()
X, y = df[lag_cols].to_numpy(), df["Sales"].to_numpy()

# Hold out the last 12 months, preserving time order
X_train, X_test = X[:-12], X[-12:]
y_train, y_test = y[:-12], y[-12:]

# Fit the model on the training months and evaluate it on the held-out year
model = XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42)
model.fit(X_train, y_train)
print(f"Training rows: {len(X_train)}, test rows: {len(X_test)}")
print(f"Test MAE: {mean_absolute_error(y_test, model.predict(X_test)):.0f} cars")
print(f"Mean monthly sales in the test year: {y_test.mean():.0f} cars")

# Refit on all months so the deployed model uses the most recent data
model.fit(X, y)

# Save the model in JSON format
model.get_booster().save_model("model/model.json")

# Print the forecast for the month after the dataset ends
last_six = df["Sales"].to_numpy()[-6:]
print(f"Last six months: {last_six.tolist()}")
print(f"Forecast for 1969-01: {model.predict(last_six.reshape(1, -1))[0]:.2f}")
