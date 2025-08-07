import seaborn as sns
import matplotlib.pyplot as plt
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

# Load the actual CSV file
csv_file = os.path.join(dataset_path, "air_quality_health_dataset.csv")
df = pd.read_csv(csv_file)

# --- Make a copy BEFORE dropping columns, so correlation can be done on all numeric columns ---
df_corr = df.copy()

# Optional: convert date to datetime if needed
# df_corr['date'] = pd.to_datetime(df_corr['date'])

# Compute correlation matrix on numeric columns only
corr = df_corr.corr(numeric_only=True)

# Plot heatmap showing correlation with the target variable
sns.heatmap(corr[['respiratory_admissions']].sort_values(by='respiratory_admissions', ascending=False), annot=True, cmap="coolwarm")
plt.title("Correlation with 'respiratory_admissions'")
plt.tight_layout()
plt.show()
