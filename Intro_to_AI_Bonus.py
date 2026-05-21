## Yotam Feigin 209428267
## Intro to AI - Part 5: Bonus Task (Regression with PyTorch)

import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------------
# 1. DATA PREPARATION (Auto MPG)
# ----------------------------------------------------------------------
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data"
cols = ['mpg', 'cylinders', 'displacement', 'horsepower', 'weight', 'acceleration', 'model_year', 'origin', 'car_name']
df = pd.read_csv(url, names=cols, sep=r'\s+', na_values='?')

# Handle missing values and drop non-predictive columns
df['horsepower'] = df['horsepower'].fillna(df['horsepower'].median())
df.drop('car_name', axis=1, inplace=True)

X = df.drop('mpg', axis=1).values
y = df['mpg'].values.reshape(-1, 1)

# Split (70/15/15) and Scale
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

scaler = StandardScaler()
X_train_t = torch.tensor(scaler.fit_transform(X_train), dtype=torch.float32)
X_val_t = torch.tensor(scaler.transform(X_val), dtype=torch.float32)
X_test_t = torch.tensor(scaler.transform(X_test), dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32)
y_val_t = torch.tensor(y_val, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.float32)

# ----------------------------------------------------------------------
# 2. MODEL ARCHITECTURE
# ----------------------------------------------------------------------
# Standard Multi-Layer Perceptron for regression:
# No activation on the final layer to allow continuous value range.
model = nn.Sequential(
    nn.Linear(X_train_t.shape[1], 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 1) 
)

# Criterion: Mean Squared Error (Standard for Regression)
criterion = nn.MSELoss() 
optimizer = optim.Adam(model.parameters(), lr=0.01)

# ----------------------------------------------------------------------
# 3. TRAINING LOOP
# ----------------------------------------------------------------------
epochs = 150
train_losses, val_losses = [], []

for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    loss = criterion(model(X_train_t), y_train_t)
    loss.backward()
    optimizer.step()
    train_losses.append(loss.item())
    
    model.eval()
    with torch.no_grad():
        val_losses.append(criterion(model(X_val_t), y_val_t).item())

# ----------------------------------------------------------------------
# 4. EVALUATION & REQUIRED PLOTS (Section 5.2)
# ----------------------------------------------------------------------
plt.figure(figsize=(12, 5))

# Plot 1: Loss curves
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('MSE Loss')
plt.title('Training & Validation Loss (Bonus)')
plt.legend()

# Plot 2: Prediction vs Ground Truth
model.eval()
with torch.no_grad():
    test_preds = model(X_test_t)
    final_mse = criterion(test_preds, y_test_t).item()

plt.subplot(1, 2, 2)
plt.scatter(y_test_t.numpy(), test_preds.numpy(), alpha=0.6)
plt.plot([y_test_t.min(), y_test_t.max()], [y_test_t.min(), y_test_t.max()], 'r--')
plt.xlabel('Ground Truth MPG')
plt.ylabel('Predicted MPG')
plt.title(f'Test Set: Pred vs True (MSE: {final_mse:.2f})')

plt.tight_layout()
plt.show()

print(f"Final PyTorch Regression Test MSE: {final_mse:.2f}")

"""
BONUS PART ANALYSIS (Section 5.2):
The neural network architecture for the bonus task was adapted for regression by utilizing 
a single output node with no activation function, allowing for the prediction of 
continuous numerical values. The loss function was shifted from Cross-Entropy 
to Mean Squared Error (MSE), which directly penalizes the distance between predicted 
and actual fuel efficiency values. 

The PyTorch regression model generally shows improved stability and lower MSE 
compared to the baseline linear models from Part I. This is due to the non-linear 
mapping capabilities of the hidden ReLU layers, which capture the complex interactions 
between car weight, horsepower, and displacement more effectively than standard 
linear or simple polynomial features.
"""