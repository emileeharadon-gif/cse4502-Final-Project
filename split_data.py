
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Load original datasets
train_df = pd.read_csv(DATA_DIR / "train_data.csv")
test_df = pd.read_csv(DATA_DIR / "test_data.csv")

# Inspect duplicate labels before splitting
duplicate_labels = (
    train_df.groupby("sentence")["sentiment"]
    .nunique()
)

conflicting = duplicate_labels[duplicate_labels > 1]

print("Sentences with conflicting labels:", len(conflicting))

# Remove exact duplicate rows only
train_df = train_df.drop_duplicates(
    subset=["sentence", "sentiment"]
).reset_index(drop=True)

# Stratified 90/10 training-validation split
train_split, val_split = train_test_split(
    train_df,
    test_size=0.10,
    random_state=42,
    stratify=train_df["sentiment"]
)

# Reset indices
train_split = train_split.reset_index(drop=True)
val_split = val_split.reset_index(drop=True)

# Save all three datasets
train_split.to_csv(
    PROCESSED_DIR / "train.csv", index=False
)

val_split.to_csv(
    PROCESSED_DIR / "validation.csv", index=False
)

# Preserve original test data
test_df.to_csv(
    PROCESSED_DIR / "test.csv", index=False
)

# Report
print("\nDataset split complete!")

print("Training:", train_split.shape)
print("Validation:", val_split.shape)
print("Testing:", test_df.shape)

print("\nTraining distribution:")
print(train_split["sentiment"].value_counts(normalize=True))

print("\nValidation distribution:")
print(val_split["sentiment"].value_counts(normalize=True))

print("\nTest distribution:")
print(test_df["sentiment"].value_counts(normalize=True))
