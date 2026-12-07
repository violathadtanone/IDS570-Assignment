# Step 2.1 - Extract all named entities from the corpus using spaCy with automatic checkpointing

import spacy
import json
from pathlib import Path

# Define directories
BASE_DIR = Path(__file__).resolve().parent.parent
TEXT_DIR = BASE_DIR / "texts"
OUTPUT_DIR = BASE_DIR / "data"
CHECKPOINT_DIR = OUTPUT_DIR / "ner_checkpoints"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# Load the English spaCy model
nlp = spacy.load("en_core_web_sm")

print("spaCy model loaded.")

# Collect all text files
files = sorted(TEXT_DIR.glob("*.txt"))

print(f"Total documents: {len(files)}")

# Define chunk size
CHUNK_SIZE = 50000

# Initialize list of named entities
all_entities = []

# Process each document
for index, path in enumerate(files, start=1):

    checkpoint = CHECKPOINT_DIR / f"{path.stem}.json"

    # Reuse previously processed documents
    if checkpoint.exists():
        with open(checkpoint, "r", encoding="utf-8") as f:
            document_entities = json.load(f)

        all_entities.extend(document_entities)

        print(f"Resumed {index}/{len(files)}: {path.name}")
        continue

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    document_entities = []

    # Split long documents into smaller chunks
    for i in range(0, len(text), CHUNK_SIZE):
        chunk = text[i:i + CHUNK_SIZE]
        doc = nlp(chunk)

        # Extract all named entities
        for ent in doc.ents:
            document_entities.append({
                "doc_id": path.stem,
                "filename": path.name,
                "entity_text": ent.text,
                "entity_label": ent.label_,
                "start": i + ent.start_char,
                "end": i + ent.end_char
            })

    # Save completed document safely
    temp_file = checkpoint.with_suffix(".tmp")

    with open(temp_file, "w", encoding="utf-8") as f:
        json.dump(document_entities, f, ensure_ascii=False)

    temp_file.replace(checkpoint)

    all_entities.extend(document_entities)

    print(f"Processed {index}/{len(files)}: {path.name}", flush=True)

# Report total entities
print(f"\nTotal entities extracted: {len(all_entities):,}")

# Display first 20 entities
print("\n=== Sample Named Entities ===")

for ent in all_entities[:20]:
    print(ent["entity_text"], "|", ent["entity_label"])

# Save all extracted entities
output_file = OUTPUT_DIR / "entities_raw.json"
temp_file = output_file.with_suffix(".tmp")

with open(temp_file, "w", encoding="utf-8") as f:
    json.dump(all_entities, f, ensure_ascii=False, indent=2)

temp_file.replace(output_file)

print("\nSaved results to data/entities_raw.json")