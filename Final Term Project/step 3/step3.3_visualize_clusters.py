# Step 3.3 - Visualize semantic clusters and identify representative and borderline wealth contexts

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import umap
from pathlib import Path
from sklearn.decomposition import PCA

# Define directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
FIGURE_DIR = BASE_DIR / "figures"

FIGURE_DIR.mkdir(exist_ok=True)

# Load contextual embeddings
embeddings = np.load(DATA_DIR / "wealth_embeddings.npy")

# Load metadata
with open(DATA_DIR / "wealth_embedding_metadata.json",
          "r", encoding="utf-8") as f:
    metadata = json.load(f)

# Load cluster assignments
with open(DATA_DIR / "wealth_cluster_labels.json",
          "r", encoding="utf-8") as f:
    cluster_data = json.load(f)

labels = np.array(cluster_data["cluster_labels"])
k = cluster_data["k"]

centroids = np.load(
    DATA_DIR / "wealth_cluster_centroids.npy"
)

# PCA visualization
pca = PCA(n_components=2)
pca_embeddings = pca.fit_transform(embeddings)

plt.figure(figsize=(10, 8))

for cluster in range(k):
    mask = labels == cluster

    plt.scatter(
        pca_embeddings[mask, 0],
        pca_embeddings[mask, 1],
        s=10,
        alpha=0.5,
        label=f"Cluster {cluster}"
    )

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA - Contextual Embeddings of Wealth")
plt.legend()
plt.tight_layout()
plt.savefig(FIGURE_DIR / "wealth_pca.png", dpi=150)
plt.close()

# UMAP visualization
reducer = umap.UMAP(
    n_components=2,
    random_state=42
)

umap_embeddings = reducer.fit_transform(embeddings)

plt.figure(figsize=(10, 8))

for cluster in range(k):
    mask = labels == cluster

    plt.scatter(
        umap_embeddings[mask, 0],
        umap_embeddings[mask, 1],
        s=10,
        alpha=0.5,
        label=f"Cluster {cluster}"
    )

plt.xlabel("UMAP 1")
plt.ylabel("UMAP 2")
plt.title("UMAP - Contextual Embeddings of Wealth")
plt.legend()
plt.tight_layout()
plt.savefig(FIGURE_DIR / "wealth_umap.png", dpi=150)
plt.close()

# Identify representative contexts
examples = []

for cluster in range(k):

    indices = np.where(labels == cluster)[0]

    distances = np.linalg.norm(
        embeddings[indices] - centroids[cluster],
        axis=1
    )

    # Find five occurrences closest to the centroid
    nearest = indices[np.argsort(distances)[:5]]

    print(f"\n=== Representative Contexts: Cluster {cluster} ===")

    for i in nearest:
        occ = metadata[i]

        print(f"\nDocument: {occ['filename']}")
        print(occ["sentence"])

        examples.append({
            "cluster": cluster,
            "occurrence_id": occ["occurrence_id"],
            "filename": occ["filename"],
            "sentence": occ["sentence"]
        })

# Save representative examples
pd.DataFrame(examples).to_csv(
    DATA_DIR / "wealth_cluster_examples.csv",
    index=False
)

# Calculate distances to every centroid
distances = np.linalg.norm(
    embeddings[:, None, :] - centroids[None, :, :],
    axis=2
)

sorted_distances = np.sort(distances, axis=1)

# Small difference indicates a borderline case
margins = sorted_distances[:, 1] - sorted_distances[:, 0]

borderline_indices = np.argsort(margins)[:20]

borderline_examples = []

print("\n=== Borderline Contexts ===")

for i in borderline_indices:

    occ = metadata[i]

    print(f"\nCluster: {labels[i]}")
    print(f"Document: {occ['filename']}")
    print(occ["sentence"])

    borderline_examples.append({
        "cluster": int(labels[i]),
        "occurrence_id": occ["occurrence_id"],
        "filename": occ["filename"],
        "margin": float(margins[i]),
        "sentence": occ["sentence"]
    })

pd.DataFrame(borderline_examples).to_csv(
    DATA_DIR / "wealth_borderline_examples.csv",
    index=False
)

# Save cluster assignments with original contexts
for i, occ in enumerate(metadata):
    occ["cluster"] = int(labels[i])

pd.DataFrame(metadata).to_csv(
    DATA_DIR / "wealth_clustered_contexts.csv",
    index=False
)

print("\nSaved visualizations and contextual examples.")