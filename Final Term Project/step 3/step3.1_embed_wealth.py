# Step 3.1 - Generate contextual BERT embeddings for every occurrence of wealth with automatic checkpointing and resuming

import json
import hashlib
import torch
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer, BertModel
from tqdm import tqdm

# Define directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CHECKPOINT_DIR = DATA_DIR / "bert_checkpoints"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# Configuration
MODEL_NAME = "bert-base-uncased"
BATCH_SIZE = 8
CONTEXT_SIZE = 500
MAX_LENGTH = 512

# Save JSON files safely
def save_json(data, path):
    temp_file = path.with_suffix(".tmp")

    with open(temp_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    temp_file.replace(path)

# Save NumPy arrays safely
def save_array(data, path):
    temp_file = path.with_suffix(".tmp")

    with open(temp_file, "wb") as f:
        np.save(f, data)

    temp_file.replace(path)

# Load wealth occurrences from Step 1
input_file = DATA_DIR / "wealth_occurrences.json"

if not input_file.exists():
    raise FileNotFoundError(input_file)

with open(input_file, "r", encoding="utf-8") as f:
    occurrences = json.load(f)

if not occurrences:
    raise ValueError("No wealth occurrences found.")

print(f"Total wealth occurrences: {len(occurrences):,}")

# Validate all target positions before starting
for i, occ in enumerate(occurrences):
    target = occ["sentence"][occ["start"]:occ["end"]]

    if target.lower() != "wealth":
        raise ValueError(f"Invalid target at occurrence {i}")

print("All wealth target positions validated.")

# Validate checkpoint configuration
config = {
    "model": MODEL_NAME,
    "batch_size": BATCH_SIZE,
    "context_size": CONTEXT_SIZE,
    "max_length": MAX_LENGTH,
    "input_hash": hashlib.sha256(
        input_file.read_bytes()
    ).hexdigest(),
    "torch_version": torch.__version__,
    "numpy_version": np.__version__
}

config_file = CHECKPOINT_DIR / "config.json"

if config_file.exists():
    with open(config_file, "r", encoding="utf-8") as f:
        previous_config = json.load(f)

    if previous_config != config:
        raise ValueError(
            "Checkpoint configuration has changed. "
            "Existing checkpoints cannot safely be reused."
        )
else:
    if list(CHECKPOINT_DIR.glob("batch_*.npy")):
        raise ValueError("Existing checkpoints have no configuration.")

    save_json(config, config_file)

# Load the previously downloaded BERT model
print("\nLoading BERT model...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    use_fast=True,
    local_files_only=True
)

model = BertModel.from_pretrained(
    MODEL_NAME,
    local_files_only=True
)

tokenizer.padding_side = "right"

# Select available device
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

model.to(device)
model.eval()

HIDDEN_SIZE = model.config.hidden_size

print(f"Model: {MODEL_NAME}")
print(f"Device: {device}")
print(f"Embedding dimensions: {HIDDEN_SIZE}")
print(f"Batch size: {BATCH_SIZE}")

# Prepare target-centered contexts
def prepare_context(occ):

    sentence = occ["sentence"]
    start = occ["start"]
    end = occ["end"]

    # Retain nearby context
    left = max(0, start - CONTEXT_SIZE)
    right = min(len(sentence), end + CONTEXT_SIZE)

    context = sentence[left:right]

    target_start = start - left
    target_end = end - left

    # Tokenize without truncation
    encoded = tokenizer(
        context,
        add_special_tokens=False,
        return_offsets_mapping=True
    )

    input_ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]

    # Locate the exact wealth token
    target_tokens = [
        i for i, (a, b) in enumerate(offsets)
        if a < target_end and b > target_start
    ]

    if not target_tokens:
        raise ValueError("Target wealth token not found.")

    # Allow space for BERT special tokens
    token_limit = MAX_LENGTH - 2

    # Truncate long contexts around the target
    if len(input_ids) > token_limit:

        center = (
            target_tokens[0] + target_tokens[-1]
        ) // 2

        window_start = max(
            0,
            min(
                center - token_limit // 2,
                len(input_ids) - token_limit
            )
        )

        window_end = window_start + token_limit

        input_ids = input_ids[window_start:window_end]

        target_tokens = [
            i - window_start for i in target_tokens
        ]

    # Confirm that the target survives truncation
    if not all(0 <= i < len(input_ids) for i in target_tokens):
        raise ValueError("Target token lost during truncation.")

    # Add BERT special tokens
    input_ids = tokenizer.build_inputs_with_special_tokens(
        input_ids
    )

    # Adjust target positions for the CLS token
    target_tokens = [i + 1 for i in target_tokens]

    return input_ids, target_tokens

# Generate embeddings for a batch
def embed_batch(batch):

    batch_inputs = []
    batch_targets = []

    for occ in batch:

        input_ids, target_tokens = prepare_context(occ)

        batch_inputs.append({
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids)
        })

        batch_targets.append(target_tokens)

    # Pad all contexts to equal lengths
    inputs = tokenizer.pad(
        batch_inputs,
        padding=True,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    # Generate contextual embeddings
    with torch.no_grad():
        outputs = model(**inputs)

    batch_embeddings = []

    # Extract only the contextual vector of wealth
    for i, target_tokens in enumerate(batch_targets):

        vector = (
            outputs.last_hidden_state[i, target_tokens]
            .mean(dim=0)
            .cpu()
            .numpy()
        )

        batch_embeddings.append(vector)

    return np.array(batch_embeddings, dtype=np.float32)

# Validate embedding arrays
def validate_embeddings(array, expected_count):

    expected_shape = (expected_count, HIDDEN_SIZE)

    if array.shape != expected_shape:
        raise ValueError(
            f"Expected {expected_shape}, found {array.shape}"
        )

    if not np.isfinite(array).all():
        raise ValueError("Invalid embedding values detected.")

# Calculate total batches
batch_starts = list(
    range(0, len(occurrences), BATCH_SIZE)
)

total_batches = len(batch_starts)

# Check existing checkpoints
completed_batches = []
remaining_batches = []

for batch_start in batch_starts:

    checkpoint = CHECKPOINT_DIR / f"batch_{batch_start:06d}.npy"

    expected_count = min(
        BATCH_SIZE,
        len(occurrences) - batch_start
    )

    if checkpoint.exists():
        try:
            array = np.load(checkpoint, allow_pickle=False)
            validate_embeddings(array, expected_count)

            completed_batches.append(batch_start)

        except Exception as error:
            print(f"Invalid checkpoint: {checkpoint.name}")
            print(f"Reason: {error}")
            print("This batch will be reprocessed.")

            remaining_batches.append(batch_start)

    else:
        remaining_batches.append(batch_start)

print(f"\nTotal batches: {total_batches:,}")
print(f"Completed batches: {len(completed_batches):,}")
print(f"Remaining batches: {len(remaining_batches):,}")

# Process and save remaining batches
try:

    for batch_start in tqdm(
        remaining_batches,
        desc="Embedding wealth",
        unit="batch"
    ):

        batch_end = min(
            batch_start + BATCH_SIZE,
            len(occurrences)
        )

        batch = occurrences[batch_start:batch_end]

        checkpoint = CHECKPOINT_DIR / f"batch_{batch_start:06d}.npy"

        # Generate and validate embeddings
        batch_embeddings = embed_batch(batch)

        validate_embeddings(
            batch_embeddings,
            len(batch)
        )

        # Save each completed batch immediately
        save_array(batch_embeddings, checkpoint)

except KeyboardInterrupt:

    print("\nProcessing interrupted.")
    print("All completed checkpoints have been saved.")
    print("Rerun the same command to resume.")

    raise SystemExit(130)

except Exception as error:

    print(f"\nProcessing stopped: {error}")
    print("Previously completed checkpoints remain saved.")
    print("Resolve the error and rerun the same command.")

    raise

# Combine all completed checkpoints
print("\nCombining completed checkpoints...")

embeddings = []

for batch_start in batch_starts:

    checkpoint = CHECKPOINT_DIR / f"batch_{batch_start:06d}.npy"

    array = np.load(checkpoint, allow_pickle=False)

    expected_count = min(
        BATCH_SIZE,
        len(occurrences) - batch_start
    )

    validate_embeddings(array, expected_count)

    embeddings.append(array)

embeddings = np.concatenate(embeddings, axis=0)

# Prepare corresponding metadata
metadata = []

for occurrence_id, occ in enumerate(occurrences):

    metadata.append({
        **occ,
        "occurrence_id": occurrence_id
    })

# Validate final results
validate_embeddings(embeddings, len(occurrences))

if len(metadata) != len(embeddings):
    raise ValueError("Embedding and metadata counts do not match.")

# Save final outputs
save_array(
    embeddings,
    DATA_DIR / "wealth_embeddings.npy"
)

save_json(
    metadata,
    DATA_DIR / "wealth_embedding_metadata.json"
)

# Report final results
print("\n=== BERT Embedding Results ===")
print(f"Model: {MODEL_NAME}")
print(f"Device: {device}")
print(f"Embedding shape: {embeddings.shape}")
print(f"Occurrences embedded: {len(metadata):,}")
print(f"Occurrences skipped: {len(occurrences) - len(metadata):,}")

print("\nSaved results to:")
print("data/wealth_embeddings.npy")
print("data/wealth_embedding_metadata.json")