# Step 1.3 - Find all occurrences of wealth and extract their surrounding sentences

import re
import json
from pathlib import Path

# Define directories
BASE_DIR = Path(__file__).resolve().parent.parent
TEXT_DIR = BASE_DIR / "texts"
OUTPUT_DIR = BASE_DIR / "data"

# Define keyword search pattern
pattern = re.compile(r"\bwealth\b", re.IGNORECASE)

# Initialize list of occurrences
occurrences = []

# Loop through each document
for path in sorted(TEXT_DIR.glob("*.txt")):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read().strip()

    # Split text into sentence-like segments
    sentences = re.split(r"[.;!?]+", text)

    for sentence_id, sent in enumerate(sentences):
        sent = sent.strip()

        # Extract every occurrence of wealth
        for match in pattern.finditer(sent):
            occurrences.append({
                "filename": path.name,
                "sentence_id": sentence_id,
                "match": match.group().lower(),
                "sentence": sent,
                "start": match.start(),
                "end": match.end()
            })

# Report total occurrences
print(f"Total extracted occurrences of wealth: {len(occurrences):,}")

# Display first 10 examples
print("\n=== Sample Wealth Occurrences ===")

for occ in occurrences[:10]:
    sent = occ["sentence"]
    start = occ["start"]
    end = occ["end"]

    print(f"\n[{occ['filename']}]")
    print(f"...{sent[max(0, start-100):end+100]}...")

# Save results
OUTPUT_DIR.mkdir(exist_ok=True)

with open(OUTPUT_DIR / "wealth_occurrences.json",
          "w", encoding="utf-8") as f:
    json.dump(occurrences, f, ensure_ascii=False, indent=2)

print("\nSaved results to data/wealth_occurrences.json")