import numpy as np
import pandas as pd
from math_from_scratch import accuracy, confusion_matrix

# Load Titanic
df = pd.read_csv("data/titanic.csv")
df = df[["Survived", "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare"]].dropna()
df["Sex"] = (df["Sex"] == "male").astype(float)
X = df.drop("Survived", axis=1).values.astype(float)
y = df["Survived"].values

# Train/test split
np.random.seed(42)
idx = np.random.permutation(len(X))
split = int(0.8 * len(idx))
X_tr, X_te = X[idx[:split]], X[idx[split:]]
y_tr, y_te = y[idx[:split]], y[idx[split:]]

def gini(y):
    if len(y) == 0: return 0
    p = np.bincount(y) / len(y)
    return 1 - np.sum(p ** 2)

def best_split(X, y):
    best_gain, best_f, best_t = 0, 0, 0
    parent_gini = gini(y)
    for f in range(X.shape[1]):
        for t in np.unique(X[:, f]):
            left, right = y[X[:, f] <= t], y[X[:, f] > t]
            if len(left) == 0 or len(right) == 0: continue
            gain = parent_gini - (len(left) * gini(left) + len(right) * gini(right)) / len(y)
            if gain > best_gain:
                best_gain, best_f, best_t = gain, f, t
    return best_f, best_t, best_gain

def build_tree(X, y, depth=0, max_depth=5):
    if depth >= max_depth or len(np.unique(y)) == 1 or len(y) < 5:
        return int(np.bincount(y).argmax())
    f, t, gain = best_split(X, y)
    if gain == 0: return int(np.bincount(y).argmax())
    mask = X[:, f] <= t
    return {"f": f, "t": t,
            "left": build_tree(X[mask], y[mask], depth + 1, max_depth),
            "right": build_tree(X[~mask], y[~mask], depth + 1, max_depth)}

def predict_one(x, tree):
    if not isinstance(tree, dict): return tree
    if x[tree["f"]] <= tree["t"]: return predict_one(x, tree["left"])
    return predict_one(x, tree["right"])

def predict(X, tree):
    return np.array([predict_one(x, tree) for x in X])

# Train and evaluate
depths = [1, 2, 3, 4, 5, 6, 7, 8]
tr_accs, te_accs = [], []
for d in depths:
    tree = build_tree(X_tr, y_tr, max_depth=d)
    tr_accs.append(accuracy(y_tr, predict(X_tr, tree)))
    te_accs.append(accuracy(y_te, predict(X_te, tree)))
    if d in [1, 3, 5, 7]:
        print(f"\nDepth {d} | Train: {tr_accs[-1]:.4f} | Test: {te_accs[-1]:.4f}")

tree5 = build_tree(X_tr, y_tr, max_depth=7)
yh = predict(X_te, tree5)
print(f"\nConfusion Matrix (depth=7):\n\n{confusion_matrix(y_te, yh, 2)}\n")
