import numpy as np
import pandas as pd
from math_from_scratch import zscore

# Load Heart Disease (13 features -> 2D)
df = pd.read_csv("data/heart.csv")
X = df.drop("target", axis=1).values.astype(float)
y = df["target"].values

X = zscore(X)

# PCA from scratch
def pca(X, n_components):
    cov = (X.T @ X) / (len(X) - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    # Sort descending
    idx = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    # Project
    components = eigenvectors[:, :n_components]
    X_reduced = X @ components
    explained_var = eigenvalues[:n_components] / eigenvalues.sum()
    return X_reduced, explained_var, components

# Reduce to 2D
X_2d, var_ratio, components = pca(X, 2)
print(f"\nOriginal shape:  {X.shape}")
print(f"\nReduced shape:   {X_2d.shape}")
print(f"\nExplained var:   PC1={var_ratio[0]:.4f}, PC2={var_ratio[1]:.4f}")
print(f"\nTotal explained: {var_ratio.sum():.4f}")

# Cumulative variance
print("\nCumulative explained variance:")
_, all_var, _ = pca(X, X.shape[1])
cumvar = np.cumsum(all_var)
for n in [1, 2, 3, 5, 7, 10, 13]:
    print(f"\n  {n:2d} components: {cumvar[n-1]:.4f}")

# Class separation in 2D
for c in [0, 1]:
    pts = X_2d[y == c]
    print(f"\nClass {c} center: ({pts[:, 0].mean():.3f}, {pts[:, 1].mean():.3f})")

# Reconstruction error
recon_ns = [1, 2, 3, 5, 7, 10, 13]
recon_errs = []
for n in recon_ns:
    X_r, _, comp = pca(X, n)
    X_recon = X_r @ comp.T
    err = np.mean((X - X_recon) ** 2)
    recon_errs.append(err)
    if n in [2, 5, 10]:
        print(f"\n  n={n:2d} reconstruction MSE: {err:.4f}")

print("")

# Plots
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# 2D scatter
for c, label, color in [(0, "No Disease", "#377eb8"), (1, "Disease", "#e41a1c")]:
    pts = X_2d[y == c]
    axes[0].scatter(pts[:, 0], pts[:, 1], c=color, s=20, alpha=0.6, label=label)
axes[0].set_title("PCA 2D Projection"); axes[0].set_xlabel("PC1"); axes[0].set_ylabel("PC2")
axes[0].legend()

# Cumulative explained variance
_, all_var, _ = pca(X, X.shape[1])
axes[1].bar(range(1, 14), all_var, alpha=0.6, label="Individual")
axes[1].plot(range(1, 14), np.cumsum(all_var), "r-o", label="Cumulative")
axes[1].axhline(0.95, color="gray", linestyle="--", alpha=0.5)
axes[1].set_title("Explained Variance"); axes[1].set_xlabel("# Components"); axes[1].legend()

# Reconstruction error
axes[2].plot(recon_ns, recon_errs, "bo-")
axes[2].set_title("Reconstruction Error"); axes[2].set_xlabel("# Components"); axes[2].set_ylabel("MSE")

plt.tight_layout()
plt.savefig("images/pca.png", dpi=150)
plt.show()
