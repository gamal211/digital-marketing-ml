import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================
# 1. Load & Prepare Data
# ==============================
df = pd.read_csv('../data/digital_marketing_campaign_dataset.csv')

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

# Save scaler
os.makedirs('../models', exist_ok=True)
joblib.dump(scaler, '../models/scaler.pkl')
joblib.dump(X.columns.tolist(), '../models/features.pkl')
print("Data Ready!")

# ==============================
# 2. Train Models
# ==============================

# Logistic Regression
lr = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
lr.fit(X_train_scaled, y_train)
y_pred_lr = lr.predict(X_test_scaled)

# Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
rf.fit(X_train_scaled, y_train)
y_pred_rf = rf.predict(X_test_scaled)

# Gradient Boosting
gb = GradientBoostingClassifier(n_estimators=100, random_state=42)
gb.fit(X_train_scaled, y_train)
y_pred_gb = gb.predict(X_test_scaled)

# ==============================
# 3. Compare Results
# ==============================
results = {
    'Logistic Regression': accuracy_score(y_test, y_pred_lr),
    'Random Forest':       accuracy_score(y_test, y_pred_rf),
    'Gradient Boosting':   accuracy_score(y_test, y_pred_gb),
}

print("\n===== Model Comparison =====")
for model, acc in results.items():
    print(f"{model:25s} → Accuracy: {acc:.4f}")

best_model_name = max(results, key=results.get)
print(f"\nBest Model: {best_model_name} ({results[best_model_name]:.4f})")

# ==============================
# 4. Detailed Report
# ==============================
best_preds = {
    'Logistic Regression': y_pred_lr,
    'Random Forest':       y_pred_rf,
    'Gradient Boosting':   y_pred_gb,
}

print(f"\n===== Classification Report =====")
print(classification_report(y_test, best_preds[best_model_name]))

# ==============================
# 5. Confusion Matrix
# ==============================
os.makedirs('../outputs', exist_ok=True)

plt.figure(figsize=(6,4))
cm = confusion_matrix(y_test, best_preds[best_model_name])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Not Converted','Converted'],
            yticklabels=['Not Converted','Converted'])
plt.title(f"Confusion Matrix - {best_model_name}")
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('../outputs/confusion_matrix.png')
plt.show()

# ==============================
# 6. Save Best Model
# ==============================
if best_model_name == 'Logistic Regression':
    joblib.dump(lr, '../models/best_model.pkl')
elif best_model_name == 'Random Forest':
    joblib.dump(rf, '../models/best_model.pkl')
else:
    joblib.dump(gb, '../models/best_model.pkl')

print(f"\nBest model saved → models/best_model.pkl")
print("Training Complete! ")