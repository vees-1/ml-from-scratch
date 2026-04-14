import numpy as np
import pandas as pd
from math_from_scratch import accuracy, zscore, confusion_matrix

# Load Boston Housing (regression turned classification: above/below median)
df = pd.read_csv("data/boston.csv")
X = df.drop("medv", axis=1).values.astype(float)
y = (df["medv"].values > df["medv"].median()).astype(int)
X = zscore(X)

# Train/test split
np.random.seed(42)
idx = np.random.permutation(len(X))
split = int(0.8 * len(idx))
X_tr, X_te = X[idx[:split]], X[idx[split:]]
y_tr, y_te = y[idx[:split]], y[idx[split:]]

# Reuse tree logic
def gini(y):
    if len(y) == 0: return 0
    p = np.bincount(y) / len(y)
    return 1 - np.sum(p ** 2)

def best_split(X, y, max_features):
    best_gain, best_f, best_t = 0, 0, 0
    feats = np.random.choice(X.shape[1], max_features, replace=False)
    pg = gini(y)
    for f in feats:
        thresholds = np.percentile(X[:, f], np.linspace(10, 90, 10))
        for t in thresholds:
            l, r = y[X[:, f] <= t], y[X[:, f] > t]
            if len(l) == 0 or len(r) == 0: continue
            g = pg - (len(l) * gini(l) + len(r) * gini(r)) / len(y)
            if g > best_gain: best_gain, best_f, best_t = g, f, t
    return best_f, best_t, best_gain

def build_tree(X, y, depth=0, max_depth=5, max_features=None):
    max_features = max_features or int(np.sqrt(X.shape[1]))
    if depth >= max_depth or len(np.unique(y)) == 1 or len(y) < 5:
        return int(np.bincount(y).argmax())
    f, t, gain = best_split(X, y, max_features)
    if gain == 0: return int(np.bincount(y).argmax())
    mask = X[:, f] <= t
    return {"f": f, "t": t,
            "left": build_tree(X[mask], y[mask], depth+1, max_depth, max_features),
            "right": build_tree(X[~mask], y[~mask], depth+1, max_depth, max_features)}

def tree_predict(X, tree):
    def pred1(x, t):
        if not isinstance(t, dict): return t
        return pred1(x, t["left"] if x[t["f"]] <= t["t"] else t["right"])
    return np.array([pred1(x, tree) for x in X])

# Random Forest
def random_forest(X, y, n_trees=20, max_depth=5):
    trees = []
    for _ in range(n_trees):
        idxs = np.random.randint(0, len(X), len(X))
        trees.append(build_tree(X[idxs], y[idxs], max_depth=max_depth))
    return trees

def rf_predict(X, trees):
    preds = np.array([tree_predict(X, t) for t in trees])
    return np.array([np.bincount(preds[:, i]).argmax() for i in range(len(X))])

# Compare single tree vs forest
tree = build_tree(X_tr, y_tr, max_depth=5)
st_tr = accuracy(y_tr, tree_predict(X_tr, tree))
st_te = accuracy(y_te, tree_predict(X_te, tree))
print(f"\nSingle Tree | Train: {st_tr:.4f} | Test: {st_te:.4f}")

n_list = [1, 3, 5, 10, 20, 30, 50]
rf_tr_accs, rf_te_accs = [], []
for n in n_list:
    trees = random_forest(X_tr, y_tr, n_trees=n, max_depth=5)
    tr_a = accuracy(y_tr, rf_predict(X_tr, trees))
    te_a = accuracy(y_te, rf_predict(X_te, trees))
    rf_tr_accs.append(tr_a); rf_te_accs.append(te_a)
    if n in [5, 10, 20, 50]:
        print(f"\nForest ({n:2d})  | Train: {tr_a:.4f} | Test: {te_a:.4f}")

best_trees = random_forest(X_tr, y_tr, n_trees=20, max_depth=5)
yh = rf_predict(X_te, best_trees)
print(f"\nConfusion Matrix (20 trees):\n\n{confusion_matrix(y_te, yh, 2)}\n")
