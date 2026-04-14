import numpy as np
import pandas as pd
from math_from_scratch import mse, zscore

# Load Boston Housing
df = pd.read_csv("data/boston.csv")
X = df.drop("medv", axis=1).values.astype(float)
y = df["medv"].values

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
    yh = X_tr @ w
    grad = (2 / len(y_tr)) * X_tr.T @ (yh - y_tr)
    w -= lr * grad
    if (i + 1) % 100 == 0:
        print(f"\nEpoch {i+1:3d} | Train MSE: {mse(y_tr, yh):.2f}")

# Evaluate
print(f"\nTest MSE:  {mse(y_te, X_te @ w):.2f}")
print(f"\nTest RMSE: {np.sqrt(mse(y_te, X_te @ w)):.2f}")

# R-squared
ss_res = np.sum((y_te - X_te @ w) ** 2)
ss_tot = np.sum((y_te - y_te.mean()) ** 2)
print(f"\nR-squared: {1 - ss_res / ss_tot:.4f}\n")

# Plots
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(5, 4))

yh_te = X_te @ w
ax.scatter(y_te, yh_te, alpha=0.6, s=20)
ax.plot([y_te.min(), y_te.max()], [y_te.min(), y_te.max()], "r--")
ax.set_title("Actual vs Predicted")
ax.set_xlabel("Actual"); ax.set_ylabel("Predicted")

plt.tight_layout()
plt.savefig("images/linear_regression.png", dpi=150)
plt.show()
