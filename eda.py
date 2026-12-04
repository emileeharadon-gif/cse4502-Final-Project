
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

train_df = pd.read_csv(DATA_DIR / "train_data.csv")
test_df = pd.read_csv(DATA_DIR / "test_data.csv")

# ==========================================
# CHECK CONFLICTING SENTIMENT LABELS
# ==========================================

conflicting_sentences = (
    train_df.groupby("sentence")["sentiment"]
    .nunique()
)

conflicting_sentences = conflicting_sentences[
    conflicting_sentences > 1
]

print("\nConflicting sentences:", len(conflicting_sentences))

# Display examples
examples = train_df[
    train_df["sentence"].isin(conflicting_sentences.index)
]

print("\nExamples of conflicting labels:")
print(
    examples.sort_values("sentence")
    .head(20)
    .to_string(index=False)
)
# Investigate conflicting sentences

print("\nBlank sentence count:")
print((train_df["sentence"].str.strip() == "").sum())

print("\nConflicting sentence details:")

conflict_examples = train_df[
    train_df["sentence"].isin(conflicting_sentences.index)
]

print("Total conflicting records:", len(conflict_examples))

print("Unique conflicting sentences:",
      conflict_examples["sentence"].nunique())

print("Blank conflicting records:",
      (conflict_examples["sentence"].str.strip() == "").sum())

print("\nFirst 10 conflicting records:")
print(conflict_examples.head(10).to_dict("records"))


print("=" * 50)
print("DATASET OVERVIEW")
print("=" * 50)

print(f"Training shape: {train_df.shape}")
print(f"Testing shape: {test_df.shape}")

print("\nColumns:")
print(train_df.columns.tolist())

print("\nFirst 5 training samples:")
print(train_df.head().to_string())

print("\nSentiment distribution:")
print(train_df["sentiment"].value_counts())

print("\nSentiment proportions:")
print(train_df["sentiment"].value_counts(normalize=True))

print("\nMissing values:")
print(train_df.isnull().sum())

print("\nDuplicate sentences:")
print(train_df["sentence"].duplicated().sum())

print("\nTweet length statistics:")
print(train_df["sentence"].astype(str).str.split().str.len().describe())

print("\nTest sentiment distribution:")
print(test_df["sentiment"].value_counts())
