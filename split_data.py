
import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit

# ==========================================
# PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# LOAD DATA
# ==========================================

train_df = pd.read_csv(DATA_DIR / "train_data.csv")
test_df = pd.read_csv(DATA_DIR / "test_data.csv")

print("=" * 50)
print("INITIAL DATASET")
print("=" * 50)

print("Training shape:", train_df.shape)
print("Test shape:", test_df.shape)

# ==========================================
# REMOVE BLANK SENTENCES
# ==========================================

train_df["sentence"] = train_df["sentence"].fillna("").astype(str)

before = len(train_df)

train_df = train_df[
    train_df["sentence"].str.strip() != ""
].copy()

print("\nBlank sentences removed:", before - len(train_df))

# ==========================================
# REMOVE CONFLICTING SENTIMENT LABELS
# ==========================================

label_counts = (
    train_df.groupby("sentence")["sentiment"]
    .nunique()
)

conflicting_sentences = label_counts[
    label_counts > 1
].index

print("Conflicting unique sentences:", len(conflicting_sentences))

before = len(train_df)

train_df = train_df[
    ~train_df["sentence"].isin(conflicting_sentences)
].copy()

print("Conflicting records removed:", before - len(train_df))

# ==========================================
# REMOVE EXACT DUPLICATES
# ==========================================

before = len(train_df)

train_df = train_df.drop_duplicates(
    subset=["sentence", "sentiment"]
).reset_index(drop=True)

print("Duplicate records removed:", before - len(train_df))

# ==========================================
# STRATIFIED TRAIN / VALIDATION SPLIT
# GROUPED BY SENTENCE
# ==========================================

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.10,
    random_state=42
)

train_indices, val_indices = next(
    splitter.split(
        train_df,
        train_df["sentiment"],
        groups=train_df["sentence"]
    )
)

train_split = train_df.iloc[train_indices].reset_index(drop=True)
val_split = train_df.iloc[val_indices].reset_index(drop=True)

# ==========================================
# SAVE DATASETS
# ==========================================

train_split.to_csv(
    PROCESSED_DIR / "train.csv",
    index=False
)

val_split.to_csv(
    PROCESSED_DIR / "validation.csv",
    index=False
)

# Preserve original Kaggle test data
test_df.to_csv(
    PROCESSED_DIR / "test.csv",
    index=False
)

# ==========================================
# REPORT
# ==========================================

print("\n" + "=" * 50)
print("FINAL DATASET SUMMARY")
print("=" * 50)

print("Training:", train_split.shape)
print("Validation:", val_split.shape)
print("Testing:", test_df.shape)

print("\nTraining distribution:")
print(train_split["sentiment"].value_counts(normalize=True))

print("\nValidation distribution:")
print(val_split["sentiment"].value_counts(normalize=True))

print("\nTest distribution:")
print(test_df["sentiment"].value_counts(normalize=True))

# ==========================================
# VERIFY NO SENTENCE OVERLAP
# ==========================================

overlap = set(train_split["sentence"]) & set(val_split["sentence"])

print("\nTrain-validation sentence overlap:", len(overlap))

print("\nProcessed datasets saved successfully!")
