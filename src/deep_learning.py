import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ==============================
#  Load & Prepare Data
# ==============================
df = pd.read_csv('../data/digital_marketing_campaign_dataset.csv')

df.drop(columns=['CustomerID','AdvertisingPlatform','AdvertisingTool'],
        inplace=True, errors='ignore')

le = LabelEncoder()
for col in df.select_dtypes(include='object').columns:
    df[col] = le.fit_transform(df[col])

X = df.drop('Conversion', axis=1)
y = df['Conversion']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print(f"Training samples: {X_train_scaled.shape[0]}")
print(f"Testing samples:  {X_test_scaled.shape[0]}")

# Convert to PyTorch tensors
X_train_tensor = torch.FloatTensor(X_train_scaled)
y_train_tensor = torch.FloatTensor(y_train.values)
X_test_tensor  = torch.FloatTensor(X_test_scaled)
y_test_tensor  = torch.FloatTensor(y_test.values)

# DataLoader
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader  = DataLoader(train_dataset, batch_size=32, shuffle=True)

# ==============================
#  Build Neural Network
# ==============================
class HeartNet(nn.Module):
    def __init__(self, input_dim):
        super(HeartNet, self).__init__()
        self.network = nn.Sequential(
            # Input layer
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.3),

            # Hidden layer 1
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Dropout(0.2),

            # Hidden layer 2
            nn.Linear(32, 16),
            nn.ReLU(),

            # Output layer
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)

input_dim = X_train_scaled.shape[1]
model     = HeartNet(input_dim)
print(model)

# ==============================
# 3. Train Model
# ==============================
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

train_losses = []
val_losses   = []
train_accs   = []
val_accs     = []

best_val_loss = float('inf')
patience      = 10
counter       = 0

print("\nTraining...")
for epoch in range(100):
    # Training
    model.train()
    epoch_loss = 0
    correct    = 0
    total      = 0

    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()
        outputs = model(X_batch).squeeze()
        loss    = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
        predicted   = (outputs > 0.5).float()
        correct    += (predicted == y_batch).sum().item()
        total      += y_batch.size(0)

    train_loss = epoch_loss / len(train_loader)
    train_acc  = correct / total

    # Validation
    model.eval()
    with torch.no_grad():
        val_outputs = model(X_test_tensor).squeeze()
        val_loss    = criterion(val_outputs, y_test_tensor).item()
        val_pred    = (val_outputs > 0.5).float()
        val_acc     = (val_pred == y_test_tensor).float().mean().item()

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_accs.append(train_acc)
    val_accs.append(val_acc)

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1:3d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

    # Early stopping
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), '../models/deep_learning_model.pth')
        counter = 0
    else:
        counter += 1
        if counter >= patience:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break

# ==============================
# 4. Evaluate Model
# ==============================
model.load_state_dict(torch.load('../models/deep_learning_model.pth'))
model.eval()

with torch.no_grad():
    y_pred_proba = model(X_test_tensor).squeeze().numpy()
    y_pred       = (y_pred_proba > 0.5).astype(int)

accuracy = accuracy_score(y_test, y_pred)
print(f"\n===== Deep Learning Results =====")
print(f"Test Accuracy: {accuracy:.4f}")
print("\n===== Classification Report =====")
print(classification_report(y_test, y_pred))

# ==============================
# 5. Plot Training History
# ==============================
os.makedirs('../outputs', exist_ok=True)

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(train_accs, label='Train Accuracy')
plt.plot(val_accs,   label='Val Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses,   label='Val Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.savefig('../outputs/training_history.png')
plt.show()

# ==============================
# 6. Confusion Matrix
# ==============================
plt.figure(figsize=(6, 4))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Purples',
            xticklabels=['Not Converted','Converted'],
            yticklabels=['Not Converted','Converted'])
plt.title("Confusion Matrix - Deep Learning")
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('../outputs/confusion_matrix_dl.png')
plt.show()

print("\nDeep Learning model saved → models/deep_learning_model.pth")
print("Training Complete! ")