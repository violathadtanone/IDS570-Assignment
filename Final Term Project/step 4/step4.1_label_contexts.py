# Step 4.1 - Generate weak labels for different meanings of wealth using keyword-based rules

import json
import re
import pandas as pd
from pathlib import Path

# Define directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Load wealth occurrences
with open(DATA_DIR / "wealth_occurrences.json",
          "r", encoding="utf-8") as f:
    occurrences = json.load(f)

# Define keyword lists for weak supervision
MATERIAL_WORDS = {
    "money", "gold", "silver", "riches", "treasure",
    "possessions", "possession", "property",
    "penny", "pence", "pounds", "coin", "coins",
    "merchant", "merchants", "marchants",
    "trade", "commodity", "commodities"
}

NON_MATERIAL_WORDS = {
    "wisdom", "knowledge", "spiritual", "heavenly",
    "grace", "virtue", "eternal", "everlasting",
    "salvation", "godliness", "contentment",
    "heauenly", "vertue", "wisedom"
}

CONTEXT_SIZE = 500
RULE_WINDOW = 20

records = []

# Generate weak labels
for occurrence_id, occ in enumerate(occurrences):

    sentence = occ["sentence"]
    start = occ["start"]
    end = occ["end"]

    # Validate target word
    if sentence[start:end].lower() != "wealth":
        raise ValueError(
            f"Invalid target at occurrence {occurrence_id}"
        )

    # Extract surrounding context
    left = max(0, start - CONTEXT_SIZE)
    right = min(len(sentence), end + CONTEXT_SIZE)

    context = sentence[left:right]

    # Use nearby words for labeling rules
    left_words = re.findall(
        r"\b\w+\b", sentence[:start].lower()
    )[-RULE_WINDOW:]

    right_words = re.findall(
        r"\b\w+\b", sentence[end:].lower()
    )[:RULE_WINDOW]

    nearby_words = set(left_words + right_words)

    # Identify matching keywords
    material_hits = nearby_words & MATERIAL_WORDS
    non_material_hits = nearby_words & NON_MATERIAL_WORDS

    # Check whether the target forms "common wealth"
    political_match = re.search(
        r"\bcommon[\s\-]+$",
        sentence[:start],
        re.IGNORECASE
    )

    # Assign weak labels
    if political_match:
        label = "political"

    elif material_hits and non_material_hits:
        label = "ambiguous"

    elif material_hits:
        label = "material"

    elif non_material_hits:
        label = "non_material"

    else:
        label = "unlabeled"

    # Highlight target for inspection
    highlighted_context = (
        sentence[left:start]
        + "[WEALTH]"
        + sentence[end:right]
    )

    records.append({
        "occurrence_id": occurrence_id,
        "filename": occ["filename"],
        "sentence_id": occ["sentence_id"],
        "context": context,
        "highlighted_context": highlighted_context,
        "label": label,
        "material_hits": ", ".join(sorted(material_hits)),
        "non_material_hits": ", ".join(sorted(non_material_hits))
    })

df = pd.DataFrame(records)

# Separate labeled and unlabeled examples
training_labels = ["material", "non_material", "political"]

labeled = df[df["label"].isin(training_labels)].copy()

remaining = df[~df["label"].isin(training_labels)].copy()

# Display label distribution
print("=== Weak Labeling Results ===")
print(f"Total occurrences: {len(df):,}")

print("\nLabel distribution:")
print(df["label"].value_counts().to_string())

# Validate minimum number of examples
print("\n=== Minimum Label Requirement ===")

for label in training_labels:

    count = (labeled["label"] == label).sum()
    status = "PASS" if count >= 25 else "FAIL"

    print(f"{label}: {count:,} ({status})")

# Select examples for manual inspection
samples = []

for label, group in df.groupby("label"):

    sample = group.sample(
        n=min(10, len(group)),
        random_state=42
    )

    samples.append(sample)

inspection_sample = pd.concat(samples)

# Save all outputs
df.to_csv(
    DATA_DIR / "wealth_weak_labels.csv",
    index=False,
    encoding="utf-8-sig"
)

labeled.to_csv(
    DATA_DIR / "wealth_labeled_training.csv",
    index=False,
    encoding="utf-8-sig"
)

remaining.to_csv(
    DATA_DIR / "wealth_unlabeled.csv",
    index=False,
    encoding="utf-8-sig"
)

inspection_sample.to_csv(
    DATA_DIR / "wealth_weak_label_examples.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n=== Dataset Summary ===")
print(f"Weakly labeled occurrences: {len(labeled):,}")
print(f"Remaining occurrences: {len(remaining):,}")

print("\nSaved results to:")
print("data/wealth_weak_labels.csv")
print("data/wealth_labeled_training.csv")
print("data/wealth_unlabeled.csv")
print("data/wealth_weak_label_examples.csv")