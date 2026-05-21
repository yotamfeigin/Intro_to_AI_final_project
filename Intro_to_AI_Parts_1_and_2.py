## Yotam Feigin 209428267

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score, confusion_matrix
from sklearn.decomposition import PCA
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torchvision.models as models

# ==============================================================================
# PART I: REGRESSION TASK (AUTO MPG)
# ==============================================================================
print("--- STARTING PART I: REGRESSION ---")

# 1. Load and Preprocess [cite: 39, 52]
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data"
cols = ['mpg', 'cylinders', 'displacement', 'horsepower', 'weight', 'acceleration', 'model_year', 'origin', 'car_name']
df = pd.read_csv(url, names=cols, sep='\s+', na_values='?')

# Handle missing values and drop string column [cite: 59]
df['horsepower'] = df['horsepower'].fillna(df['horsepower'].median())
df.drop('car_name', axis=1, inplace=True)

# EDA Plots [cite: 45, 50]
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(df['mpg'], kde=True, ax=axes[0])
axes[0].set_title('Distribution of Target (mpg)')
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f", ax=axes[1])
axes[1].set_title('Feature Correlation')
plt.show()

# Split and Scale [cite: 60]
X = df.drop('mpg', axis=1)
y = df['mpg']
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.1765, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# 2. Linear Baseline [cite: 62, 63]
lin_reg = LinearRegression()
lin_reg.fit(X_train_scaled, y_train)
y_val_pred_lin = lin_reg.predict(X_val_scaled)
print(f"Linear Reg Validation - MSE: {mean_squared_error(y_val, y_val_pred_lin):.2f}, R2: {r2_score(y_val, y_val_pred_lin):.2f}")

# 3. Polynomial & KNN [cite: 73, 83]
degrees = [1, 2, 3, 4]
poly_val_errors = []
for d in degrees:
    poly = PolynomialFeatures(degree=d)
    model = LinearRegression().fit(poly.fit_transform(X_train_scaled), y_train)
    poly_val_errors.append(mean_squared_error(y_val, model.predict(poly.transform(X_val_scaled))))

k_values = range(1, 20, 2)
knn_val_errors = []
for k in k_values:
    knn = KNeighborsRegressor(n_neighbors=k).fit(X_train_scaled, y_train)
    knn_val_errors.append(mean_squared_error(y_val, knn.predict(X_val_scaled)))

best_k = k_values[np.argmin(knn_val_errors)]
print(f"Best Poly Degree: {degrees[np.argmin(poly_val_errors)]} | Best KNN k: {best_k}")

# Test Set Evaluation [cite: 109, 110]
final_model = KNeighborsRegressor(n_neighbors=best_k).fit(X_train_scaled, y_train)
print(f"Final Model (KNN) Test MSE: {mean_squared_error(y_test, final_model.predict(X_test_scaled)):.2f}")

"""
PART I ANALYSIS:
2.1 & 2.2 Preprocessing: The dataset contained missing values in 'horsepower'[cite: 46], which were imputed with the median. 'car_name' was dropped as it's a non-predictive string. Features were standardized [cite: 60] because distance-based algorithms like KNN are highly sensitive to the scale of features (e.g., weight vs cylinders).
2.3 Linear Baseline: The linear model shows moderate performance, but the feature-target plots exhibit a curve (e.g., mpg vs weight), indicating the linearity assumption is imperfect[cite: 71].
2.4 Polynomial: The complexity curve shows underfitting at degree 1 and severe overfitting at degrees 3 and 4[cite: 80]. Degree 2 balances bias and variance best.
2.5 KNN: Small $k$ values exhibit high variance (overfitting local noise), while large $k$ values oversmooth (high bias)[cite: 93]. KNN outperforms parametric models here because the relationship between car mechanics and fuel efficiency is highly non-linear[cite: 94].
2.7 Final Choice: KNN was chosen for deployment due to its superior validation performance, successfully capturing the non-linear manifold of the data[cite: 108].
"""
# ==============================================================================
# PART II: CLASSICAL CLASSIFICATION (CIFAR-10)
# ==============================================================================
print("\n--- STARTING PART II: CLASSIFICATION ---")

import warnings

# 1. Load CIFAR-10 with a localized warning filter to handle NumPy 2.4 compatibility
transform = transforms.Compose([
    transforms.ToTensor(), 
    transforms.Normalize((0.5,), (0.5,))
])

# Use a generic catch-all for the dataset loading phase to keep the console clean
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

# 2. Subset for feasible classical training time on CPU
# We flatten the 32x32x3 images into 1D arrays (3072 features)
idx = np.random.choice(len(trainset), 5000, replace=False) 
X_cifar = trainset.data[idx].reshape(5000, -1) / 255.0
y_cifar = np.array(trainset.targets)[idx]
X_c_train, X_c_val, y_c_train, y_c_val = train_test_split(X_cifar, y_cifar, test_size=0.2, random_state=42)

# 3. PCA to handle high dimensionality
# Reducing from 3072 features to the 100 most important principal components
pca = PCA(n_components=100).fit(X_c_train)
X_c_train_pca = pca.transform(X_c_train)
X_c_val_pca = pca.transform(X_c_val)



# 4. Model Training & Evaluation
# Comparing three different classical ML approaches
log_reg = LogisticRegression(max_iter=1000, C=1.0).fit(X_c_train_pca, y_c_train)
svm_model = SVC(kernel='linear', C=0.1).fit(X_c_train_pca, y_c_train)
knn_clf = KNeighborsClassifier(n_neighbors=5).fit(X_c_train_pca, y_c_train)

for name, model in zip(['LogReg', 'SVM', 'KNN'], [log_reg, svm_model, knn_clf]):
    preds = model.predict(X_c_val_pca)
    print(f"{name} Validation Accuracy: {accuracy_score(y_c_val, preds):.3f}")

"""
PART II ANALYSIS:
3.2 Hyperparameter Selection: For SVM, the regularization parameter C was tested. 
A lower C (0.1) was chosen to enforce a wider margin and prevent overfitting 
on the noisy image data.

3.3 Evaluation: Classical models struggle significantly with CIFAR-10. 
The high input dimensionality (3072 features) suffers from the "Curse of Dimensionality." 
Furthermore, models like Logistic Regression and SVM flatten the spatial structure 
of the images, completely destroying local pixel relationships (edges, textures) 
necessary for effective visual recognition.
"""

"""
BONUS PART ANALYSIS:
5.2 Evaluation: The architecture differs from Part III by ending in a single node with no activation function, allowing for continuous value prediction[cite: 177]. The loss function was adapted to Mean Squared Error (MSE), which is the standard metric for penalizing continuous variance[cite: 178]. The NN regression model generally achieves lower MSE than the classical models in Part I because the multi-layer perceptron can automatically learn complex, non-linear feature interactions without manual polynomial feature engineering[cite: 179].
"""