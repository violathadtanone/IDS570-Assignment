# Step 2.2 - Calculate the frequency of named entities across the corpus, focusing on PERSON, ORG, MONEY and NORP

import json
import re
import csv
from pathlib import Path
from collections import Counter

# Define directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Load extracted named entities
with open(DATA_DIR / "entities_raw.json", "r", encoding="utf-8") as f:
    all_entities = json.load(f)

print(f"Total entity mentions: {len(all_entities):,}")

# Minimal normalization following Week 10
def normalize_ent(text):
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text.lower()

# Count all entity types
label_counts = Counter(
    e["entity_label"] for e in all_entities
)

print("\n=== Frequency by Entity Type ===")

for label, count in label_counts.most_common():
    percentage = count / len(all_entities) * 100
    print(f"{label:15} {count:>10,} ({percentage:.2f}%)")

# Count individual entities by label
counts_by_label = {
    label: Counter() for label in label_counts
}

for e in all_entities:
    label = e["entity_label"]
    text = normalize_ent(e["entity_text"])
    counts_by_label[label][text] += 1

# Display top entities for selected labels
KEEP_LABELS = ["PERSON", "ORG", "MONEY", "NORP"]

for label in KEEP_LABELS:
    print(f"\n=== Top 15 {label} ===")

    for entity, count in counts_by_label.get(label, Counter()).most_common(15):
        print(f"{count:>8,}  {entity}")

# Save frequency by entity type
with open(DATA_DIR / "entity_type_frequency.csv",
          "w", encoding="utf-8", newline="") as f:

    writer = csv.writer(f)
    writer.writerow(["entity_label", "count", "percentage"])

    for label, count in label_counts.most_common():
        writer.writerow([
            label,
            count,
            round(count / len(all_entities) * 100, 2)
        ])

# Save individual entity frequencies
with open(DATA_DIR / "entity_frequency.csv",
          "w", encoding="utf-8", newline="") as f:

    writer = csv.writer(f)
    writer.writerow(["entity_label", "entity_text", "count"])

    for label, counts in counts_by_label.items():
        for entity, count in counts.most_common():
            writer.writerow([label, entity, count])

print("\nSaved results to:")
print("data/entity_type_frequency.csv")
print("data/entity_frequency.csv")