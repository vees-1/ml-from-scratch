import numpy as np
import pandas as pd
from math_from_scratch import sigmoid, bce, accuracy, precision, recall, f1, zscore, confusion_matrix

# Load Titanic
df = pd.read_csv("data/titanic.csv")
df = df[["Survived", "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare"]].dropna()
df["Sex"] = (df["Sex"] == "male").astype(float)
X = df.drop("Survived", axis=1).values.astype(float)
y = df["Survived"].values.astype(float)

# Normalize and add bias
X = zscore(X)
X = np.column_stack([np.ones(len(X)), X])

# Train/test split
np.random.seed(42)
idx = np.random.permutation(len(X))
split = int(0.8 * len(idx))
X_tr, X_te = X[idx[:split]], X[idx[split:]]
y_tr, y_te = y[idx[:split]], y[idx[split:]]

# Gradient descent
w = np.zeros(X_tr.shape[1])
lr, epochs = 0.1, 500

for i in range(epochs):
    p = sigmoid(X_tr @ w)
    grad = X_tr.T @ (p - y_tr) / len(y_tr)
    w -= lr * grad
    if (i + 1) % 100 == 0:
        print(f"\nEpoch {i+1:3d} | BCE: {bce(y_tr, p):.4f} | Acc: {accuracy(y_tr, (p > 0.5).astype(float)):.4f}")

# Evaluate
p_te = sigmoid(X_te @ w)
yh = (p_te > 0.5).astype(float)
print(f"\nTest Accuracy:  {accuracy(y_te, yh):.4f}")
print(f"\nTest Precision: {precision(y_te, yh):.4f}")
print(f"\nTest Recall:    {recall(y_te, yh):.4f}")
print(f"\nTest F1:        {f1(y_te, yh):.4f}")
print(f"\nConfusion Matrix:\n\n{confusion_matrix(y_te, yh, 2)}\n")