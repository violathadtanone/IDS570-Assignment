# Step 1.2 - Count occurrences of wealth and its distribution across documents

import re
import csv
from pathlib import Path

# Define directories
BASE_DIR = Path(__file__).resolve().parent.parent
TEXT_DIR = BASE_DIR / "texts"
OUTPUT_DIR = BASE_DIR / "data"

# Define conceptual keyword
keyword = "wealth"

# Compile keyword search pattern
pattern = re.compile(r"\b" + keyword + r"\b", re.IGNORECASE)

# Initialize counters
total_count = 0
document_count = 0
results = []

# Collect all text files
files = sorted(TEXT_DIR.glob("*.txt"))

# Loop through each document
for path in files:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    # Count keyword occurrences
    matches = pattern.findall(text)
    count = len(matches)

    total_count += count

    if count > 0:
        document_count += 1

    results.append({
        "filename": path.name,
        "word_count": len(text.split()),
        "wealth": count
    })

# Report results
print(f"Total documents: {len(files)}")
print(f"\nTotal occurrences of wealth: {total_count:,}")

percentage = document_count / len(files) * 100

print("\n=== Distribution Across Documents ===")
print(f"Wealth: {document_count} documents ({percentage:.2f}%)")

# Save document-level counts
OUTPUT_DIR.mkdir(exist_ok=True)

with open(OUTPUT_DIR / "keyword_counts.csv",
          "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["filename", "word_count", "wealth"]
    )
    writer.writeheader()
    writer.writerows(results)

print("\nSaved results to data/keyword_counts.csv")