import numpy as np
import pandas as pd
from math_from_scratch import sigmoid, bce, accuracy, precision, recall, f1, confusion_matrix

# Load Spam SMS
df = pd.read_csv("data/spam.csv", sep="\t", header=None, names=["label", "text"])
df["label"] = (df["label"] == "spam").astype(float)

# Simple bag-of-words: character frequency as features
def char_features(texts):
    chars = "abcdefghijklmnopqrstuvwxyz0123456789 !?.$"
    X = np.zeros((len(texts), len(chars)))
    for i, text in enumerate(texts):
        t = text.lower()
        total = len(t) + 1e-8
        for j, c in enumerate(chars):
            X[i, j] = t.count(c) / total
    return X

X = char_features(df["text"].values)
y = df["label"].values

# Train/test split
np.random.seed(42)
idx = np.random.permutation(len(X))
split = int(0.8 * len(idx))
X_tr, X_te = X[idx[:split]], X[idx[split:]]
y_tr, y_te = y[idx[:split]], y[idx[split:]]

# 2-layer neural network: input -> 16 -> 1
n_hidden = 16
W1 = np.random.randn(X_tr.shape[1], n_hidden) * np.sqrt(2 / X_tr.shape[1])
b1 = np.zeros(n_hidden)
W2 = np.random.randn(n_hidden, 1) * np.sqrt(2 / n_hidden)
b2 = np.zeros(1)

lr, epochs, batch = 0.1, 1000, 128

for epoch in range(epochs):
    # Shuffle
    perm = np.random.permutation(len(X_tr))
    for i in range(0, len(X_tr), batch):
        idx_b = perm[i:i+batch]
        xb, yb = X_tr[idx_b], y_tr[idx_b].reshape(-1, 1)

        # Forward
        z1 = xb @ W1 + b1
        a1 = np.maximum(0, z1)  # ReLU
        z2 = a1 @ W2 + b2
        a2 = sigmoid(z2)

        # Backward
        n = len(xb)
        dz2 = (a2 - yb) / n
        dW2 = a1.T @ dz2
        db2 = dz2.sum(0)
        da1 = dz2 @ W2.T
        dz1 = da1 * (z1 > 0)
        dW1 = xb.T @ dz1
        db1 = dz1.sum(0)

        W2 -= lr * dW2; b2 -= lr * db2
        W1 -= lr * dW1; b1 -= lr * db1

    if (epoch + 1) % 10 == 0:
        a1 = np.maximum(0, X_tr @ W1 + b1)
        p = sigmoid(a1 @ W2 + b2).flatten()
        print(f"\nEpoch {epoch+1:2d} | BCE: {bce(y_tr, p):.4f} | Acc: {accuracy(y_tr, (p > 0.5)):.4f}")

# Evaluate
a1 = np.maximum(0, X_te @ W1 + b1)
p_te = sigmoid(a1 @ W2 + b2).flatten()
yh = (p_te > 0.5).astype(float)
print(f"\nTest Accuracy:  {accuracy(y_te, yh):.4f}")
print(f"\nTest Precision: {precision(y_te, yh):.4f}")
print(f"\nTest Recall:    {recall(y_te, yh):.4f}")
print(f"\nTest F1:        {f1(y_te, yh):.4f}")
print(f"\nConfusion Matrix:\n\n{confusion_matrix(y_te, yh, 2)}")
print("")

# Retrain with loss tracking
np.random.seed(42)
W1b = np.random.randn(X_tr.shape[1], n_hidden) * np.sqrt(2 / X_tr.shape[1])
b1b = np.zeros(n_hidden); W2b = np.random.randn(n_hidden, 1) * np.sqrt(2 / n_hidden); b2b = np.zeros(1)
train_losses, train_accs = [], []
for epoch in range(epochs):
    perm = np.random.permutation(len(X_tr))
    for i in range(0, len(X_tr), batch):
        ib = perm[i:i+batch]; xb, yb = X_tr[ib], y_tr[ib].reshape(-1, 1)
        z1 = xb @ W1b + b1b; a1 = np.maximum(0, z1); a2 = sigmoid(a1 @ W2b + b2b)
        dz2 = (a2 - yb) / len(xb)
        W2b -= lr * a1.T @ dz2; b2b -= lr * dz2.sum(0)
        da1 = dz2 @ W2b.T; dz1 = da1 * (z1 > 0)
        W1b -= lr * xb.T @ dz1; b1b -= lr * dz1.sum(0)
    a1f = np.maximum(0, X_tr @ W1b + b1b); pf = sigmoid(a1f @ W2b + b2b).flatten()
    train_losses.append(bce(y_tr, pf)); train_accs.append(accuracy(y_tr, (pf > 0.5)))
