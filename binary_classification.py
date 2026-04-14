import numpy as np
import pandas as pd
from math_from_scratch import sigmoid, bce, accuracy, precision, recall, f1, zscore, confusion_matrix

# Load Heart Disease
df = pd.read_csv("data/heart.csv")
X = df.drop("target", axis=1).values.astype(float)
y = df["target"].values.astype(float)

# Normalize and add bias
X = zscore(X)
X = np.column_stack([np.ones(len(X)), X])

# Train/test split
np.random.seed(42)
idx = np.random.permutation(len(X))
split = int(0.8 * len(idx))
X_tr, X_te = X[idx[:split]], X[idx[split:]]
y_tr, y_te = y[idx[:split]], y[idx[split:]]

# Logistic regression with gradient descent
w = np.zeros(X_tr.shape[1])
lr, epochs = 0.1, 300

for i in range(epochs):
    p = sigmoid(X_tr @ w)
    w -= lr * (X_tr.T @ (p - y_tr)) / len(y_tr)
    if (i + 1) % 30 == 0:
        print(f"\nEpoch {i+1:3d} | BCE: {bce(y_tr, p):.4f} | Acc: {accuracy(y_tr, (p > 0.5)):.4f}")

# Evaluate
yh = (sigmoid(X_te @ w) > 0.5).astype(float)
print(f"\nTest Accuracy:  {accuracy(y_te, yh):.4f}")
print(f"\nTest Precision: {precision(y_te, yh):.4f}")
print(f"\nTest Recall:    {recall(y_te, yh):.4f}")
print(f"\nTest F1:        {f1(y_te, yh):.4f}")
print(f"\nConfusion Matrix:\n\n{confusion_matrix(y_te, yh, 2)}\n")
