# Step 3.2 - Cluster contextual embeddings of wealth and identify semantic groupings

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Define directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
FIGURE_DIR = BASE_DIR / "figures"

FIGURE_DIR.mkdir(exist_ok=True)

# Load contextual embeddings
embeddings = np.load(DATA_DIR / "wealth_embeddings.npy")

with open(DATA_DIR / "wealth_embedding_metadata.json",
          "r", encoding="utf-8") as f:
    metadata = json.load(f)

print(f"Embedding shape: {embeddings.shape}")

# Evaluate different numbers of clusters
k_range = range(2, 8)
results = []

for k in k_range:
    km = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = km.fit_predict(embeddings)

    score = silhouette_score(embeddings, labels)

    results.append({
        "k": k,
        "inertia": km.inertia_,
        "silhouette": score
    })

    print(
        f"k={k}, inertia={km.inertia_:.2f}, "
        f"silhouette={score:.4f}"
    )

# Save cluster evaluation
df_results = pd.DataFrame(results)

df_results.to_csv(
    DATA_DIR / "wealth_cluster_evaluation.csv",
    index=False
)

# Plot elbow method
plt.figure(figsize=(8, 5))
plt.plot(df_results["k"], df_results["inertia"], marker="o")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia")
plt.title("Elbow Method - Wealth")
plt.xticks(list(k_range))
plt.tight_layout()
plt.savefig(FIGURE_DIR / "wealth_elbow.png", dpi=150)
plt.close()

# Plot silhouette scores
plt.figure(figsize=(8, 5))
plt.plot(df_results["k"], df_results["silhouette"], marker="o")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Silhouette score")
plt.title("Silhouette Analysis - Wealth")
plt.xticks(list(k_range))
plt.tight_layout()
plt.savefig(FIGURE_DIR / "wealth_silhouette.png", dpi=150)
plt.close()

# Select k with the highest silhouette score
best_k = int(
    df_results.loc[df_results["silhouette"].idxmax(), "k"]
)

print(f"\nSelected k: {best_k}")

# Fit final K-Means model
km = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

labels = km.fit_predict(embeddings)

# Report cluster sizes
print("\n=== Cluster Sizes ===")

for cluster in range(best_k):
    count = int(np.sum(labels == cluster))
    print(f"Cluster {cluster}: {count:,}")

# Save labels and centroids
np.save(DATA_DIR / "wealth_cluster_centroids.npy",
        km.cluster_centers_)

output = {
    "k": best_k,
    "silhouette": float(silhouette_score(embeddings, labels)),
    "cluster_labels": labels.tolist()
}

with open(DATA_DIR / "wealth_cluster_labels.json",
          "w", encoding="utf-8") as f:
    json.dump(output, f, indent=2)

print("\nSaved cluster labels, evaluation and figures.")