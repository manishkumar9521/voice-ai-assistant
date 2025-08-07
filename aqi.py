# Install dependencies if not already installed:
# pip install "kagglehub[pandas-datasets]"

import kagglehub
import pandas as pd
import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

# Download the dataset
dataset_path = kagglehub.dataset_download("khushikyad001/air-quality-weather-and-respiratory-health")

# List files to find the CSV
print("Files in dataset:", os.listdir(dataset_path))

# Load the actual CSV file (adjust filename if different)
csv_file = os.path.join(dataset_path, "air_quality_health_dataset.csv")
df = pd.read_csv(csv_file)

# Target variable
y = df['hospital_visits'].values.reshape(-1, 1)  # Fix 1: reshape for scaler

# Drop unused columns
df = df.drop(['hospital_visits', 'date', 'region'], axis=1)
# df = df.drop(['wind_speed', 'temperature', 'hospital_visits', 'public_transport_usage', 'PM10', 'industrial_activity', 'AQI', 'lockdown_status', 'humidity'], axis=1)

# Feature matrix
X = df.values

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

# Scale features
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# Scale target
sc_y = StandardScaler()
y_train = sc_y.fit_transform(y_train)
y_test = sc_y.transform(y_test)  # Fix 2: use transform, not fit_transform on test data

# Train SVR model
# from sklearn.svm import SVR
# regressor = SVR(kernel='rbf')

# from sklearn.ensemble import RandomForestRegressor
# regressor = RandomForestRegressor(random_state=1)

from xgboost import XGBRegressor
regressor = XGBRegressor()

regressor.fit(X_train, y_train.ravel())  # Fix 3: y_train must be 1D

# Predict and inverse transform
y_pred_scaled = regressor.predict(X_test)
y_pred = sc_y.inverse_transform(y_pred_scaled.reshape(-1, 1))

# Inverse transform y_test for comparison
y_test_inv = sc_y.inverse_transform(y_test)

# Print predictions vs true values
np.set_printoptions(precision=2)
print(np.concatenate((y_pred, y_test_inv), axis=1))

# Evaluate performance
r2 = r2_score(y_test_inv, y_pred)
print("R² score:", r2)
