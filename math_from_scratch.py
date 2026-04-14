import numpy as np

# 1. Mean and Variance
def mean(x): return np.sum(x) / len(x)
def variance(x): return np.mean((x - np.mean(x)) ** 2)
def std(x): return np.sqrt(variance(x))

# 2. Sigmoid
def sigmoid(z): return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

# 3. Sigmoid Derivative
def sigmoid_grad(z): s = sigmoid(z); return s * (1 - s)

# 4. ReLU and Leaky ReLU
def relu(z): return np.maximum(0, z)
def leaky_relu(z, a=0.01): return np.where(z > 0, z, a * z)
def relu_grad(z): return (z > 0).astype(float)
def leaky_relu_grad(z, a=0.01): return np.where(z > 0, 1.0, a)

# 5. Mean Squared Error
def mse(y, yh): return np.mean((y - yh) ** 2)
def mse_grad(y, yh): return 2 * (yh - y) / len(y)

# 6. Dot Product and Euclidean Distance
def dot(a, b): return np.sum(a * b, axis=-1)
def euclidean(a, b): return np.sqrt(np.sum((a - b) ** 2, axis=-1))

# 7. Matrix Transpose
def transpose(A): return A.T

# 8. Min-Max Normalization
def minmax(x): return (x - x.min(0)) / (x.max(0) - x.min(0) + 1e-8)

# 9. One-Hot Encoding
def one_hot(y, k=None):
    k = k or int(y.max() + 1)
    return np.eye(k)[y.astype(int)]

# 10. Accuracy
def accuracy(y, yh): return np.mean(y == yh)

# 11. Hamming Distance
def hamming(a, b): return np.mean(a != b)

# 12. Softmax (numerically stable)
def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

# 13. Binary Cross-Entropy
def bce(y, p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

# 14. Cosine Similarity
def cosine_sim(a, b): return dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)

# 15. Matrix Multiplication
def matmul(A, B): return A @ B

# 16. Precision, Recall, F1
def precision(y, yh): tp = np.sum((yh == 1) & (y == 1)); return tp / (np.sum(yh == 1) + 1e-8)
def recall(y, yh): tp = np.sum((yh == 1) & (y == 1)); return tp / (np.sum(y == 1) + 1e-8)
def f1(y, yh): p, r = precision(y, yh), recall(y, yh); return 2 * p * r / (p + r + 1e-8)

# 17. Z-Score Normalization
def zscore(x): return (x - x.mean(0)) / (x.std(0) + 1e-8)

# 18. Batch Normalization
def batchnorm(x, gamma=1, beta=0, eps=1e-5):
    mu, var = x.mean(0), x.var(0)
    return gamma * (x - mu) / np.sqrt(var + eps) + beta

# 19. Confusion Matrix
def confusion_matrix(y, yh, k=None):
    k = k or int(max(y.max(), yh.max()) + 1)
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(y.astype(int), yh.astype(int)): cm[t, p] += 1
    return cm

# 20. Multiclass Cross-Entropy
def cross_entropy(y, p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return -np.mean(np.log(p[np.arange(len(y)), y.astype(int)]))

