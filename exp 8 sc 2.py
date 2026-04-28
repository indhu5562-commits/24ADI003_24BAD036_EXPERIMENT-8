print("24BAD036 indhumathi")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
cols = ['sepal_length','sepal_width','petal_length','petal_width','class']
df = pd.read_csv(url, names=cols)

df.dropna(inplace=True)

X = df.iloc[:, 0:4].values
y = df['class'].values

X_mean = np.mean(X, axis=0)
X_std = np.std(X, axis=0, ddof=1)
X_scaled = (X - X_mean) / X_std

cov_matrix = np.cov(X_scaled.T)

eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

idx = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]

explained_variance = eigenvalues / np.sum(eigenvalues)
cumulative_variance = np.cumsum(explained_variance)

X_pca_2D = X_scaled.dot(eigenvectors[:, :2])
X_pca_3D = X_scaled.dot(eigenvectors[:, :3])

print("\nExplained Variance Ratio:")
for i, var in enumerate(explained_variance, start=1):
    print(f"PC{i}: {var:.4f}")

print("\nCumulative Variance:")
for i, var in enumerate(cumulative_variance, start=1):
    print(f"PC{i}: {var:.4f}")

metrics_df = pd.DataFrame({
    "Principal Component": [f"PC{i}" for i in range(1, len(explained_variance)+1)],
    "Explained Variance Ratio": explained_variance,
    "Cumulative Variance": cumulative_variance
})

print("\nEvaluation Metrics:\n")
print(metrics_df)

plt.figure()
plt.plot(range(1, len(eigenvalues)+1), explained_variance, marker='o')
plt.xlabel("Principal Component")
plt.ylabel("Variance Explained")
plt.title("Scree Plot")
plt.show()

plt.figure()
for label in np.unique(y):
    plt.scatter(X_pca_2D[y == label, 0],
                X_pca_2D[y == label, 1],
                label=label)

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("2D PCA Scatter Plot")
plt.legend()
plt.show()

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

for label in np.unique(y):
    ax.scatter(X_pca_3D[y == label, 0],
               X_pca_3D[y == label, 1],
               X_pca_3D[y == label, 2],
               label=label)

ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_zlabel("PC3")
ax.set_title("3D PCA Scatter Plot")
ax.legend()
plt.show()

plt.figure()
plt.plot(range(1, len(cumulative_variance)+1), cumulative_variance, marker='o')
plt.xlabel("Number of Components")
plt.ylabel("Cumulative Variance")
plt.title("Cumulative Variance Explained")
plt.show()
