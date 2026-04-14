import numpy as np
import pandas as pd
from math_from_scratch import accuracy, confusion_matrix

# Load Spam SMS
df = pd.read_csv("data/spam.csv", sep="\t", header=None, names=["label", "text"])
y = (df["label"] == "spam").astype(int).values

# Character frequency features
def char_features(texts):
    chars = "abcdefghijklmnopqrstuvwxyz0123456789 !?.$"
    X = np.zeros((len(texts), len(chars)))
    for i, text in enumerate(texts):
        t = text.lower(); total = len(t) + 1e-8
        for j, c in enumerate(chars): X[i, j] = t.count(c) / total
    return X

X = char_features(df["text"].values)

# Train/test split
np.random.seed(42)
idx = np.random.permutation(len(X))
split = int(0.8 * len(idx))
X_tr, X_te = X[idx[:split]], X[idx[split:]]
y_tr, y_te = y[idx[:split]], y[idx[split:]]

# KNN from scratch (vectorized)
def knn_predict(X_tr, y_tr, X_te, k=5):
    # Compute all pairwise distances at once
    dists = np.sqrt(((X_te[:, None] - X_tr[None]) ** 2).sum(axis=2))
    # Get k nearest neighbor indices
    k_nearest = dists.argsort(axis=1)[:, :k]
    # Majority vote
    k_labels = y_tr[k_nearest]
    preds = np.array([np.bincount(row).argmax() for row in k_labels])
    return preds

# Try different k values
print("\nKNN with different k:")
for k in [1, 3, 5, 7, 9, 11]:
    yh = knn_predict(X_tr, y_tr, X_te, k)
    print(f"\n  k={k:2d} | Accuracy: {accuracy(y_te, yh):.4f}")

# Best result
yh = knn_predict(X_tr, y_tr, X_te, k=11)
print(f"\nConfusion Matrix (k=11):\n\n{confusion_matrix(y_te, yh, 2)}")
from math_from_scratch import precision, recall, f1
print(f"\nPrecision: {precision(y_te, yh):.4f}\n\nRecall:    {recall(y_te, yh):.4f}\n\nF1:        {f1(y_te, yh):.4f}\n")
