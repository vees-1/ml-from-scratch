import numpy as np
import pandas as pd
from math_from_scratch import softmax, cross_entropy, accuracy, one_hot, zscore, confusion_matrix

# Load Iris - classify species (3 classes)
df = pd.read_csv("data/iris.csv")
X = df.drop("species", axis=1).values.astype(float)
y = pd.factorize(df["species"])[0]

# Normalize and add bias
X = zscore(X)
X = np.column_stack([np.ones(len(X)), X])
n_classes = 3

# Train/test split
np.random.seed(42)
idx = np.random.permutation(len(X))
split = int(0.8 * len(idx))
X_tr, X_te = X[idx[:split]], X[idx[split:]]
y_tr, y_te = y[idx[:split]], y[idx[split:]]

# Softmax regression
W = np.zeros((X_tr.shape[1], n_classes))
lr, epochs = 0.1, 500

for i in range(epochs):
    probs = softmax(X_tr @ W)
    grad = X_tr.T @ (probs - one_hot(y_tr, n_classes)) / len(y_tr)
    W -= lr * grad
    if (i + 1) % 100 == 0:
        loss = cross_entropy(y_tr, probs)
        acc = accuracy(y_tr, probs.argmax(1))
        print(f"\nEpoch {i+1:3d} | Loss: {loss:.4f} | Acc: {acc:.4f}")

# Evaluate
probs_te = softmax(X_te @ W)
yh = probs_te.argmax(1)
print(f"\nTest Accuracy: {accuracy(y_te, yh):.4f}")
cm = confusion_matrix(y_te, yh, n_classes)
print(f"\nConfusion Matrix:\n\n{cm}\n")
