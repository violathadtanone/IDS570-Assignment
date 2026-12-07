# Step 4.2 - Train and evaluate a logistic regression classifier to distinguish different meanings of wealth

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Define directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
FIGURE_DIR = BASE_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# Load weakly labeled examples
df = pd.read_csv(
    DATA_DIR / "wealth_labeled_training.csv"
)

LABELS = ["material", "non_material", "political"]

df = df[df["label"].isin(LABELS)].copy()
df = df.dropna(subset=["context", "label", "filename"])
df = df.reset_index(drop=True)

# Validate label distribution
print("=== Label Distribution ===")
print(df["label"].value_counts())

for label in LABELS:
    count = (df["label"] == label).sum()

    if count < 25:
        raise ValueError(
            f"Insufficient examples for {label}: {count}"
        )

# Define features and target
X = df["context"]
y = df["label"]

# Split by document to prevent contexts from the
# same document appearing in both training and testing
splitter = GroupShuffleSplit(
    n_splits=20,
    test_size=0.20,
    random_state=42
)

# Ensure all categories appear in both sets
for train_idx, test_idx in splitter.split(
    X, y, groups=df["filename"]
):

    if (
        set(y.iloc[train_idx]) == set(LABELS)
        and set(y.iloc[test_idx]) == set(LABELS)
    ):
        break

else:
    raise ValueError(
        "Unable to create a split containing all categories."
    )

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

# Report dataset sizes
print("\n=== Train/Test Split ===")
print(f"Training examples: {len(X_train):,}")
print(f"Testing examples: {len(X_test):,}")

print("\nTraining label distribution:")
print(y_train.value_counts())

print("\nTesting label distribution:")
print(y_test.value_counts())

# Validate document separation
train_docs = set(df.iloc[train_idx]["filename"])
test_docs = set(df.iloc[test_idx]["filename"])

assert train_docs.isdisjoint(test_docs)

print("\nDocument overlap: 0")

# Build TF-IDF and logistic regression pipeline
pipeline = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        )
    )
])

# Train the model
pipeline.fit(X_train, y_train)

# Predict test examples
y_pred = pipeline.predict(X_test)

# Evaluate model performance
accuracy = accuracy_score(y_test, y_pred)

print("\n=== Model Performance ===")
print(f"Accuracy: {accuracy:.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=LABELS,
        zero_division=0
    )
)

# Save classification report
report = classification_report(
    y_test,
    y_pred,
    labels=LABELS,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    DATA_DIR / "wealth_classification_report.csv"
)

# Create confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=LABELS
)

print("\n=== Confusion Matrix ===")
print(cm)

# Save confusion matrix as CSV
pd.DataFrame(
    cm,
    index=LABELS,
    columns=LABELS
).to_csv(
    DATA_DIR / "wealth_confusion_matrix.csv"
)

# Save confusion matrix visualization
fig, ax = plt.subplots(figsize=(7, 6))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=LABELS
)

disp.plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    colorbar=False
)

ax.set_title("Logistic Regression - Confusion Matrix")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "wealth_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Extract TF-IDF features and model coefficients
vectorizer = pipeline.named_steps["tfidf"]
classifier = pipeline.named_steps["classifier"]

feature_names = vectorizer.get_feature_names_out()

feature_records = []

# Identify the top 15 features for each category
for i, label in enumerate(classifier.classes_):

    coefficients = classifier.coef_[i]

    top_indices = np.argsort(coefficients)[-15:][::-1]

    print(f"\n=== Top Features: {label} ===")

    for idx in top_indices:

        feature = feature_names[idx]
        coefficient = coefficients[idx]

        print(f"{feature:25} {coefficient:.4f}")

        feature_records.append({
            "label": label,
            "feature": feature,
            "coefficient": coefficient
        })

# Save top features
features_df = pd.DataFrame(feature_records)

features_df.to_csv(
    DATA_DIR / "wealth_classifier_features.csv",
    index=False
)

# Save feature visualization
fig, axes = plt.subplots(
    1, len(LABELS),
    figsize=(15, 6)
)

for ax, label in zip(axes, LABELS):

    subset = features_df[
        features_df["label"] == label
    ].sort_values("coefficient")

    ax.barh(
        subset["feature"],
        subset["coefficient"]
    )

    ax.set_title(label)
    ax.set_xlabel("Coefficient")

fig.suptitle(
    "Top Features Driving Wealth Classification"
)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "wealth_classifier_features.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Prepare test predictions for error analysis
test_results = df.iloc[test_idx].copy()

test_results = test_results.rename(
    columns={"label": "true_label"}
)

test_results["predicted_label"] = y_pred

test_results["correct"] = (
    test_results["true_label"]
    == test_results["predicted_label"]
)

# Save all test predictions
test_results.to_csv(
    DATA_DIR / "wealth_test_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

# Extract misclassified examples
errors = test_results[
    ~test_results["correct"]
].copy()

errors.to_csv(
    DATA_DIR / "wealth_classification_errors.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n=== Error Analysis ===")
print(f"Total test examples: {len(test_results):,}")
print(f"Misclassified examples: {len(errors):,}")

# Display a few shortened error examples
for _, row in errors.head(5).iterrows():

    print(f"\nDocument: {row['filename']}")
    print(f"Weak label: {row['true_label']}")
    print(f"Predicted label: {row['predicted_label']}")
    print(f"Context: {row['highlighted_context']}")

# Save trained pipeline
joblib.dump(
    pipeline,
    DATA_DIR / "wealth_classifier.joblib"
)

print("\n=== Saved Results ===")
print("data/wealth_classification_report.csv")
print("data/wealth_confusion_matrix.csv")
print("data/wealth_classifier_features.csv")
print("data/wealth_test_predictions.csv")
print("data/wealth_classification_errors.csv")
print("data/wealth_classifier.joblib")
print("figures/wealth_confusion_matrix.png")
print("figures/wealth_classifier_features.png")