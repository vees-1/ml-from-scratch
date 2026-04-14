import numpy as np
import pandas as pd
from math_from_scratch import zscore

# Load Mall Customers
df = pd.read_csv("data/mall.csv")
X = df[["Annual Income (k$)", "Spending Score (1-100)"]].values.astype(float)
X = zscore(X)

# K-Means from scratch
def kmeans(X, k, max_iter=100):
    np.random.seed(42)
    centroids = X[np.random.choice(len(X), k, replace=False)]
    for _ in range(max_iter):
        # Assign clusters: distance from each point to each centroid
        dists = np.sqrt(((X[:, None] - centroids[None]) ** 2).sum(axis=2))
        labels = dists.argmin(axis=1)
        # Update centroids
        new_centroids = np.array([X[labels == i].mean(axis=0) for i in range(k)])
        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids
    inertia = sum(((X[labels == i] - centroids[i]) ** 2).sum() for i in range(k))
    return labels, centroids, inertia

# Elbow method
print("\nElbow Method:")
for k in range(2, 8):
    labels, centroids, inertia = kmeans(X, k)
    print(f"\n  k={k} | Inertia: {inertia:.2f}")

# Best k=5 for mall customers
labels, centroids, inertia = kmeans(X, 5)
print(f"\nk=5 cluster sizes: {[np.sum(labels == i) for i in range(5)]}")
print(f"\nCentroids:\n\n{centroids}\n")

# Plots
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6, 5))

colors = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00"]
for i in range(5):
    pts = X[labels == i]
    ax.scatter(pts[:, 0], pts[:, 1], c=colors[i], s=20, alpha=0.7, label=f"Cluster {i}")
ax.scatter(centroids[:, 0], centroids[:, 1], c="black", marker="X", s=150, zorder=5)
ax.set_title("K-Means Clusters (k=5)")
ax.set_xlabel("Income (norm)"); ax.set_ylabel("Spending (norm)"); ax.legend(fontsize=7)

plt.tight_layout()
plt.savefig("images/kmeans_clustering.png", dpi=150)
plt.show()
