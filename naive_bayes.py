import numpy as np
import pandas as pd
from math_from_scratch import accuracy, precision, recall, f1, confusion_matrix

# Load Titanic for Naive Bayes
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

# Gaussian Naive Bayes (vectorized)
classes = np.unique(y_tr)
priors = np.array([np.mean(y_tr == c) for c in classes])
means = np.array([X_tr[y_tr == c].mean(axis=0) for c in classes])
variances = np.array([X_tr[y_tr == c].var(axis=0) + 1e-9 for c in classes])

def gaussian_log_prob(X, mu, var):
    return -0.5 * (np.log(2 * np.pi * var) + (X - mu) ** 2 / var)

def predict(X):
    # log P(class) + sum of log P(feature | class)
    log_posts = np.zeros((len(X), len(classes)))
    for i, c in enumerate(classes):
        log_posts[:, i] = np.log(priors[i]) + gaussian_log_prob(X, means[i], variances[i]).sum(axis=1)
    return classes[log_posts.argmax(axis=1)]

# Evaluate
yh = predict(X_te)
print(f"\nAccuracy:  {accuracy(y_te, yh):.4f}")
print(f"\nPrecision: {precision(y_te, yh):.4f}")
print(f"\nRecall:    {recall(y_te, yh):.4f}")
print(f"\nF1:        {f1(y_te, yh):.4f}")
print(f"\nConfusion Matrix:\n\n{confusion_matrix(y_te, yh, 2)}\n")
