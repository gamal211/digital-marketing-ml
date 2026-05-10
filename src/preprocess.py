import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os

# ==============================
# 1. Load Data
# ==============================
df = pd.read_csv('../data/digital_marketing_campaign_dataset.csv')
print(f"Data Shape: {df.shape[0]} rows x {df.shape[1]} columns")

# ==============================
# 2. Explore Data
# ==============================
print("\nFirst 5 rows:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nTarget Distribution:")
print(df['Conversion'].value_counts())

# ==============================
# 3. Visualize Data
# ==============================
os.makedirs('../outputs', exist_ok=True)

# Conversion distribution
plt.figure(figsize=(5,4))
df['Conversion'].value_counts().plot(kind='bar', color=['#2ecc71','#e74c3c'])
plt.title("Conversion Distribution")
plt.xticks([0,1], ['Not Converted','Converted'], rotation=0)
plt.tight_layout()
plt.savefig('../outputs/conversion_distribution.png')
plt.show()

# Conversion rate by campaign channel
plt.figure(figsize=(8,4))
df.groupby('CampaignChannel')['Conversion'].mean().sort_values().plot(
    kind='bar', color='steelblue')
plt.title("Conversion Rate by Channel")
plt.tight_layout()
plt.savefig('../outputs/conversion_by_channel.png')
plt.show()

# ==============================
# 4. Clean & Preprocess Data
# ==============================

# Drop unnecessary columns
df.drop(columns=['CustomerID','AdvertisingPlatform','AdvertisingTool'],
        inplace=True, errors='ignore')

# Encode categorical columns
le = LabelEncoder()
for col in df.select_dtypes(include='object').columns:
    df[col] = le.fit_transform(df[col])

# Split features and target
X = df.drop('Conversion', axis=1)
y = df['Conversion']

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ==============================
# 5. Save Scaler & Features
# ==============================
os.makedirs('../models', exist_ok=True)
joblib.dump(scaler, '../models/scaler.pkl')
joblib.dump(X.columns.tolist(), '../models/features.pkl')

print("\nData Ready!")
print(f"Training: {X_train_scaled.shape[0]} samples")
print(f"Testing:  {X_test_scaled.shape[0]} samples")