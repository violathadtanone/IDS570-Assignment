# Step 4.3 - Apply the trained logistic regression classifier to the remaining wealth occurrences

import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path

# Define directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
FIGURE_DIR = BASE_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# Load trained classifier
pipeline = joblib.load(
    DATA_DIR / "wealth_classifier.joblib"
)

# Load weakly labeled and unlabeled occurrences
labeled = pd.read_csv(
    DATA_DIR / "wealth_labeled_training.csv"
)

unlabeled = pd.read_csv(
    DATA_DIR / "wealth_unlabeled.csv"
)

LABELS = ["material", "non_material", "political"]

# Validate input data
if unlabeled["context"].isna().any():
    raise ValueError("Missing contexts detected.")

if labeled["occurrence_id"].duplicated().any():
    raise ValueError("Duplicate labeled occurrence IDs.")

if unlabeled["occurrence_id"].duplicated().any():
    raise ValueError("Duplicate unlabeled occurrence IDs.")

if set(labeled["occurrence_id"]) & set(unlabeled["occurrence_id"]):
    raise ValueError("Labeled and unlabeled datasets overlap.")

# Predict the remaining occurrences
unlabeled["predicted_label"] = pipeline.predict(
    unlabeled["context"]
)

# Calculate prediction probabilities
probabilities = pipeline.predict_proba(
    unlabeled["context"]
)

unlabeled["confidence"] = probabilities.max(axis=1)

# Preserve the original weak labels
unlabeled["final_label"] = unlabeled["predicted_label"]
unlabeled["label_source"] = "model_prediction"

labeled["final_label"] = labeled["label"]
labeled["label_source"] = "weak_label"

# Combine weak labels and model predictions
all_results = pd.concat(
    [labeled, unlabeled],
    ignore_index=True
)

all_results = all_results.sort_values(
    "occurrence_id"
)

# Validate final results
if len(all_results) != 8618:
    raise ValueError(
        f"Expected 8618 occurrences, found {len(all_results)}"
    )

if all_results["occurrence_id"].duplicated().any():
    raise ValueError("Duplicate occurrence IDs detected.")

if set(all_results["occurrence_id"]) != set(range(8618)):
    raise ValueError("Missing or unexpected occurrence IDs.")

if not all_results["final_label"].isin(LABELS).all():
    raise ValueError("Invalid final labels detected.")

# Report predicted meanings
print("=== Predictions for Remaining Occurrences ===")

print(f"Occurrences predicted: {len(unlabeled):,}")

print("\nPredicted label distribution:")
print(unlabeled["predicted_label"].value_counts())

# Summarize all classified occurrences
summary = pd.crosstab(
    all_results["final_label"],
    all_results["label_source"]
)

summary = summary.reindex(
    index=LABELS,
    columns=["weak_label", "model_prediction"],
    fill_value=0
)

summary["total"] = summary.sum(axis=1)

summary["percentage"] = (
    summary["total"] / len(all_results) * 100
).round(2)

print("\n=== Final Distribution of Wealth Meanings ===")
print(summary.to_string())

# Save predictions
unlabeled.to_csv(
    DATA_DIR / "wealth_predicted_meanings.csv",
    index=False,
    encoding="utf-8-sig"
)

# Save all classified occurrences
all_results.to_csv(
    DATA_DIR / "wealth_final_classification.csv",
    index=False,
    encoding="utf-8-sig"
)

# Save final summary
summary.to_csv(
    DATA_DIR / "wealth_meaning_distribution.csv"
)

# Visualize final distribution
fig, ax = plt.subplots(figsize=(8, 5))

summary[
    ["weak_label", "model_prediction"]
].plot(
    kind="bar",
    stacked=True,
    ax=ax,
    color=["steelblue", "darkorange"]
)

ax.set_title("Distribution of Wealth Meanings")
ax.set_xlabel("Meaning")
ax.set_ylabel("Number of occurrences")

ax.legend([
    "Weak labels",
    "Model predictions"
])

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "wealth_meaning_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Save examples with low prediction confidence
unlabeled.sort_values("confidence").head(20).to_csv(
    DATA_DIR / "wealth_low_confidence_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n=== Validation ===")
print(f"Weakly labeled occurrences: {len(labeled):,}")
print(f"Model-predicted occurrences: {len(unlabeled):,}")
print(f"Total classified occurrences: {len(all_results):,}")

print("\n=== Saved Results ===")
print("data/wealth_predicted_meanings.csv")
print("data/wealth_final_classification.csv")
print("data/wealth_meaning_distribution.csv")
print("data/wealth_low_confidence_predictions.csv")
print("figures/wealth_meaning_distribution.png")