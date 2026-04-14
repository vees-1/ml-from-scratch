import numpy as np
import pandas as pd
from math_from_scratch import sigmoid, accuracy, precision, recall, f1, zscore, confusion_matrix

# Load Boston Housing (above/below median price)
df = pd.read_csv("data/boston.csv")
X = df.drop("medv", axis=1).values.astype(float)
y = (df["medv"].values > df["medv"].median()).astype(float)
X = zscore(X)

# Train/test split
np.random.seed(42)
idx = np.random.permutation(len(X))
split = int(0.8 * len(idx))
X_tr, X_te = X[idx[:split]], X[idx[split:]]
y_tr, y_te = y[idx[:split]], y[idx[split:]]

# Gradient boosted tree (XGBoost-style with Newton steps)
def best_split_xgb(X, g, h, lam=1.0):
    best_gain, best_f, best_t = 0, 0, 0
    G, H = g.sum(), h.sum()
    for f in range(X.shape[1]):
        thresholds = np.percentile(X[:, f], np.linspace(10, 90, 15))
        for t in thresholds:
            mask = X[:, f] <= t
            GL, HL = g[mask].sum(), h[mask].sum()
            GR, HR = G - GL, H - HL
            if HL < 1 or HR < 1: continue
            gain = 0.5 * (GL**2/(HL+lam) + GR**2/(HR+lam) - G**2/(H+lam))
            if gain > best_gain: best_gain, best_f, best_t = gain, f, t
    return best_f, best_t, best_gain

def build_xgb_tree(X, g, h, depth=0, max_depth=3, lam=1.0):
    if depth >= max_depth or len(g) < 5:
        return -g.sum() / (h.sum() + lam)
    f, t, gain = best_split_xgb(X, g, h, lam)
    if gain == 0: return -g.sum() / (h.sum() + lam)
    mask = X[:, f] <= t
    return {"f": f, "t": t,
            "left": build_xgb_tree(X[mask], g[mask], h[mask], depth+1, max_depth, lam),
            "right": build_xgb_tree(X[~mask], g[~mask], h[~mask], depth+1, max_depth, lam)}

def tree_predict(X, tree):
    def pred1(x, t):
        if not isinstance(t, dict): return t
        return pred1(x, t["left"] if x[t["f"]] <= t["t"] else t["right"])
    return np.array([pred1(x, tree) for x in X])

# Train XGBoost
n_trees, lr, lam = 100, 0.3, 1.0
trees = []
raw_tr = np.zeros(len(X_tr))
raw_te = np.zeros(len(X_te))
train_losses, train_accs, test_accs = [], [], []

for i in range(n_trees):
    p = sigmoid(raw_tr)
    g = p - y_tr          # gradient of logloss
    h = p * (1 - p)       # hessian of logloss
    tree = build_xgb_tree(X_tr, g, h, max_depth=3, lam=lam)
    trees.append(tree)
    raw_tr += lr * tree_predict(X_tr, tree)
    raw_te += lr * tree_predict(X_te, tree)
    p_tr = sigmoid(raw_tr)
    loss = -np.mean(y_tr * np.log(p_tr + 1e-15) + (1 - y_tr) * np.log(1 - p_tr + 1e-15))
    train_losses.append(loss)
    train_accs.append(accuracy(y_tr, (p_tr > 0.5).astype(float)))
    test_accs.append(accuracy(y_te, (sigmoid(raw_te) > 0.5).astype(float)))
    if (i + 1) % 10 == 0:
        print(f"\nTree {i+1:2d} | Loss: {loss:.4f} | Train Acc: {train_accs[-1]:.4f} | Test Acc: {test_accs[-1]:.4f}")

# Evaluate
yh = (sigmoid(raw_te) > 0.5).astype(float)
print(f"\nTest Accuracy:  {accuracy(y_te, yh):.4f}\n")
print(f"Test Precision: {precision(y_te, yh):.4f}\n")
print(f"Test Recall:    {recall(y_te, yh):.4f}\n")
print(f"Test F1:        {f1(y_te, yh):.4f}\n")
print(f"Confusion Matrix:\n\n{confusion_matrix(y_te, yh, 2)}\n")
