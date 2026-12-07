# Step 2.3 - Identify PERSON, ORG, MONEY and NORP entities that co-occur with wealth and extract examples for interpretation

import json
import re
import csv
from pathlib import Path
from collections import Counter, defaultdict

# Define directories
BASE_DIR = Path(__file__).resolve().parent.parent
TEXT_DIR = BASE_DIR / "texts"
DATA_DIR = BASE_DIR / "data"

# Load extracted entities
with open(DATA_DIR / "entities_raw.json", "r", encoding="utf-8") as f:
    all_entities = json.load(f)

# Define conceptual keyword and focus entities
pattern = re.compile(r"\bwealth\b", re.IGNORECASE)
FOCUS_LABELS = ["PERSON", "ORG", "MONEY", "NORP"]

# Minimal entity normalization
def normalize_ent(text):
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text.lower()

# Group focus entities by document
entities_by_doc = defaultdict(list)

for e in all_entities:
    if e["entity_label"] in FOCUS_LABELS:
        entities_by_doc[e["filename"]].append(e)

# Initialize results
cooccurrences = []
total_wealth = 0
wealth_with_entities = 0

# Loop through documents
for path in sorted(TEXT_DIR.glob("*.txt")):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    entities = entities_by_doc[path.name]

    # Split using the same punctuation as Step 1.3
    for segment in re.finditer(r"[^.;!?]+", text):

        sentence = segment.group()
        sentence_start = segment.start()
        sentence_end = segment.end()

        # Identify all wealth occurrences in the segment
        wealth_matches = list(pattern.finditer(sentence))

        if not wealth_matches:
            continue

        # Identify entities within the same segment
        nearby_entities = [
            e for e in entities
            if e["start"] >= sentence_start
            and e["end"] <= sentence_end
        ]

        # Record each wealth occurrence separately
        for match in wealth_matches:

            total_wealth += 1

            if nearby_entities:
                wealth_with_entities += 1

            for e in nearby_entities:
                cooccurrences.append({
                    "filename": path.name,
                    "wealth_start": sentence_start + match.start(),
                    "entity_text": normalize_ent(e["entity_text"]),
                    "entity_label": e["entity_label"],
                    "entity_start": e["start"],
                    "sentence": sentence.strip()
                })

# Report overall results
print(f"Total wealth occurrences: {total_wealth:,}")
print(f"Wealth occurrences with focus entities: {wealth_with_entities:,}")

if total_wealth > 0:
    percentage = wealth_with_entities / total_wealth * 100
    print(f"Percentage with focus entities: {percentage:.2f}%")

print(f"Total wealth-entity pairs: {len(cooccurrences):,}")

# Count co-occurrences by entity type
label_counts = Counter(
    e["entity_label"] for e in cooccurrences
)

print("\n=== Co-occurrences by Entity Type ===")

for label in FOCUS_LABELS:
    print(f"{label}: {label_counts[label]:,}")

# Count individual entities
counts_by_label = {
    label: Counter() for label in FOCUS_LABELS
}

for e in cooccurrences:
    counts_by_label[e["entity_label"]][e["entity_text"]] += 1

# Display top entities associated with wealth
for label in FOCUS_LABELS:

    print(f"\n=== Top 15 {label} Associated with Wealth ===")

    for entity, count in counts_by_label[label].most_common(15):
        print(f"{count:>8,}  {entity}")

# Display examples for the top five entities per label
for label in FOCUS_LABELS:

    print(f"\n=== Example Contexts: {label} ===")

    for entity, count in counts_by_label[label].most_common(5):

        example = next(
            e for e in cooccurrences
            if e["entity_label"] == label
            and e["entity_text"] == entity
        )

        print(f"\nEntity: {entity}")
        print(f"Document: {example['filename']}")
        print(f"Context: {example['sentence'][:500]}...")

# Save all co-occurrence examples
with open(DATA_DIR / "wealth_entity_cooccurrences.json",
          "w", encoding="utf-8") as f:

    json.dump(cooccurrences, f, ensure_ascii=False, indent=2)

# Save co-occurrence frequency table
with open(DATA_DIR / "wealth_entity_frequency.csv",
          "w", encoding="utf-8", newline="") as f:

    writer = csv.writer(f)
    writer.writerow(["entity_label", "entity_text", "cooccurrence_count"])

    for label, counts in counts_by_label.items():
        for entity, count in counts.most_common():
            writer.writerow([label, entity, count])

print("\nSaved results to:")
print("data/wealth_entity_cooccurrences.json")
print("data/wealth_entity_frequency.csv")