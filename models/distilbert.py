
# ==========================================
# DISTILBERT SENTIMENT CLASSIFICATION
#
# Designed to run on Google Colab (GPU runtime).
# In a Colab notebook cell, mount Drive first:
#
#     from google.colab import drive
#     drive.mount("/content/drive")
#
# then run:
#
#     !python /content/drive/MyDrive/cse4502-Final-Project/models/distilbert.py
#
# Also runs locally (falls back to the repo folder).
# ==========================================

import sys
import json
import time
import random
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch

try:
    import transformers  # noqa: F401
except ImportError:
    print("Installing transformers...")
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q", "transformers"
    ])

from torch.utils.data import Dataset, DataLoader

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# PATHS (edit these if your Drive layout differs)
# ==========================================

# Project folder on Google Drive (used when running on Colab)
COLAB_PROJECT_DIR = Path("/content/drive/MyDrive/cse4502-Final-Project")

# Project folder when running locally
LOCAL_PROJECT_DIR = Path(__file__).resolve().parent.parent

IN_COLAB = Path("/content").exists()

BASE_DIR = COLAB_PROJECT_DIR if IN_COLAB else LOCAL_PROJECT_DIR

DATA_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results" / "distilbert"
BEST_MODEL_DIR = RESULTS_DIR / "best_model"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# CONFIGURATION
# ==========================================

MODEL_NAME = "distilbert-base-uncased"

# Number of training rows to use. None = full training set (~1.36M rows).
SAMPLE_SIZE = 200_000

SEED = 42

MAX_LENGTH = 64
BATCH_SIZE = 32
EPOCHS = 2
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

USE_FP16 = DEVICE.type == "cuda"

print("=" * 60)
print("DISTILBERT SENTIMENT CLASSIFICATION")
print("=" * 60)

print("Running on Colab:", IN_COLAB)
print("Project folder:", BASE_DIR)
print("Device:", DEVICE)
print("FP16:", USE_FP16)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "GPU memory:",
        round(
            torch.cuda.get_device_properties(0).total_memory
            / 1024**3, 2
        ),
        "GB"
    )


# ==========================================
# LOAD DATA
# ==========================================

print("\nLoading datasets...")

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")

train_df["sentence"] = train_df["sentence"].fillna("").astype(str)
train_df["sentiment"] = train_df["sentiment"].astype(int)

full_training_rows = len(train_df)

if SAMPLE_SIZE is not None and SAMPLE_SIZE < full_training_rows:

    train_df, _ = train_test_split(
        train_df,
        train_size=SAMPLE_SIZE,
        stratify=train_df["sentiment"],
        random_state=SEED
    )

    train_df = train_df.reset_index(drop=True)

    print(
        f"Using stratified subsample: {len(train_df):,} "
        f"of {full_training_rows:,} training rows"
    )

else:

    print(f"Using full training set: {full_training_rows:,} rows")

X_train = train_df["sentence"].tolist()
y_train = train_df["sentiment"].tolist()

X_val = val_df["sentence"].fillna("").astype(str).tolist()
y_val = val_df["sentiment"].astype(int).tolist()

print(f"Training samples: {len(X_train):,}")
print(f"Validation samples: {len(X_val):,}")


# ==========================================
# TOKENIZER
# ==========================================

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


# ==========================================
# DATASET
# ==========================================

class SentimentDataset(Dataset):

    def __init__(self, sentences, labels):
        self.sentences = sentences
        self.labels = labels

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, index):
        return self.sentences[index], self.labels[index]


# ==========================================
# COLLATE FUNCTION
# Tokenizes per batch with dynamic padding (up to MAX_LENGTH),
# so prediction time includes tokenization like the other models.
# ==========================================

def collate_fn(batch):

    sentences, labels = zip(*batch)

    encoded = tokenizer(
        list(sentences),
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    encoded["labels"] = torch.tensor(labels, dtype=torch.long)

    return encoded


# ==========================================
# DATA LOADERS
# ==========================================

generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
    SentimentDataset(X_train, y_train),
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn,
    num_workers=0,
    generator=generator,
    pin_memory=(DEVICE.type == "cuda")
)

val_loader = DataLoader(
    SentimentDataset(X_val, y_val),
    batch_size=BATCH_SIZE * 2,
    shuffle=False,
    collate_fn=collate_fn,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

print(f"\nTraining batches: {len(train_loader):,}")
print(f"Validation batches: {len(val_loader):,}")


# ==========================================
# INITIALIZE MODEL
# ==========================================

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
).to(DEVICE)

print(
    "\nTotal parameters:",
    sum(p.numel() for p in model.parameters())
)

no_decay = ["bias", "LayerNorm.weight"]

optimizer = torch.optim.AdamW(
    [
        {
            "params": [
                p for n, p in model.named_parameters()
                if not any(nd in n for nd in no_decay)
            ],
            "weight_decay": WEIGHT_DECAY
        },
        {
            "params": [
                p for n, p in model.named_parameters()
                if any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0
        }
    ],
    lr=LEARNING_RATE
)

total_steps = len(train_loader) * EPOCHS

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=int(WARMUP_RATIO * total_steps),
    num_training_steps=total_steps
)

scaler = torch.amp.GradScaler("cuda", enabled=USE_FP16)


# ==========================================
# TRAINING FUNCTION
# ==========================================

def train_one_epoch():

    model.train()

    total_loss = 0
    all_predictions = []
    all_labels = []

    start = time.perf_counter()

    for batch_idx, batch in enumerate(train_loader):

        batch = {
            key: value.to(DEVICE, non_blocking=True)
            for key, value in batch.items()
        }

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=USE_FP16
        ):
            outputs = model(**batch)
            loss = outputs.loss

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item()

        predictions = outputs.logits.argmax(dim=1)

        all_predictions.extend(
            predictions.detach().cpu().tolist()
        )

        all_labels.extend(
            batch["labels"].detach().cpu().tolist()
        )

        if (batch_idx + 1) % 500 == 0:

            elapsed = time.perf_counter() - start

            print(
                f"Batch {batch_idx + 1:,}/{len(train_loader):,} "
                f"| Loss: {loss.item():.4f} "
                f"| Elapsed: {elapsed / 60:.1f} min"
            )

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    epoch_time = time.perf_counter() - start

    return (
        total_loss / len(train_loader),
        accuracy_score(all_labels, all_predictions),
        epoch_time
    )


# ==========================================
# VALIDATION FUNCTION
# ==========================================

def evaluate():

    model.eval()

    total_loss = 0

    all_predictions = []
    all_probabilities = []
    all_labels = []

    start = time.perf_counter()

    with torch.inference_mode():

        for batch in val_loader:

            batch = {
                key: value.to(DEVICE, non_blocking=True)
                for key, value in batch.items()
            }

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=USE_FP16
            ):
                outputs = model(**batch)

            total_loss += outputs.loss.item()

            probabilities = torch.softmax(
                outputs.logits.float(), dim=1
            )[:, 1]

            predictions = (
                probabilities >= 0.5
            ).long()

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_probabilities.extend(
                probabilities.cpu().tolist()
            )

            all_labels.extend(
                batch["labels"].cpu().tolist()
            )

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    evaluation_time = time.perf_counter() - start

    metrics = {
        "loss": total_loss / len(val_loader),
        "accuracy": accuracy_score(all_labels, all_predictions),
        "precision": precision_score(
            all_labels, all_predictions, zero_division=0
        ),
        "recall": recall_score(
            all_labels, all_predictions, zero_division=0
        ),
        "f1": f1_score(
            all_labels, all_predictions, zero_division=0
        ),
        "macro_f1": f1_score(
            all_labels,
            all_predictions,
            average="macro",
            zero_division=0
        )
    }

    return (
        metrics,
        all_predictions,
        all_probabilities,
        all_labels,
        evaluation_time
    )


# ==========================================
# TRAINING LOOP
# ==========================================

print("\n" + "=" * 60)
print("STARTING TRAINING")
print("=" * 60)

best_f1 = -1
best_epoch = 0

history = []

total_start = time.perf_counter()

if DEVICE.type == "cuda":
    torch.cuda.reset_peak_memory_stats()

for epoch in range(EPOCHS):

    print("\n" + "=" * 60)
    print(f"EPOCH {epoch + 1}/{EPOCHS}")
    print("=" * 60)

    train_loss, train_accuracy, epoch_time = train_one_epoch()

    (
        val_metrics,
        _,
        _,
        _,
        val_time
    ) = evaluate()

    print("\nTRAINING RESULTS")
    print(f"Loss:     {train_loss:.4f}")
    print(f"Accuracy: {train_accuracy:.4f}")
    print(f"Time:     {epoch_time / 60:.2f} minutes")

    print("\nVALIDATION RESULTS")

    for name, value in val_metrics.items():
        print(f"{name}: {value:.4f}")

    print(f"Validation time: {val_time:.2f} seconds")

    history.append({
        "epoch": epoch + 1,
        "training_loss": train_loss,
        "training_accuracy": train_accuracy,
        "validation_loss": val_metrics["loss"],
        "validation_accuracy": val_metrics["accuracy"],
        "validation_precision": val_metrics["precision"],
        "validation_recall": val_metrics["recall"],
        "validation_f1": val_metrics["f1"],
        "validation_macro_f1": val_metrics["macro_f1"],
        "training_time_seconds": epoch_time,
        "validation_time_seconds": val_time
    })

    if val_metrics["macro_f1"] > best_f1:

        best_f1 = val_metrics["macro_f1"]
        best_epoch = epoch + 1

        model.save_pretrained(BEST_MODEL_DIR)
        tokenizer.save_pretrained(BEST_MODEL_DIR)

        print("\nBest checkpoint saved!")

    avg_epoch_time = sum(
        item["training_time_seconds"] for item in history
    ) / len(history)

    remaining = EPOCHS - epoch - 1

    print(
        f"Estimated remaining time: "
        f"{avg_epoch_time * remaining / 60:.2f} minutes"
    )


total_training_time = time.perf_counter() - total_start

print("\nTraining complete!")
print(f"Best epoch: {best_epoch}")
print(f"Best validation Macro F1: {best_f1:.4f}")
print(f"Total training time: {total_training_time / 60:.2f} minutes")


# ==========================================
# SAVE TRAINING HISTORY
# ==========================================

pd.DataFrame(history).to_csv(
    RESULTS_DIR / "training_history.csv",
    index=False
)


# ==========================================
# GPU MEMORY
# Read before reloading the best model so the peak reflects training.
# ==========================================

peak_memory = None

if DEVICE.type == "cuda":

    peak_memory = (
        torch.cuda.max_memory_allocated() / 1024**3
    )

    print(f"\nPeak GPU memory: {peak_memory:.3f} GB")


# ==========================================
# LOAD BEST MODEL
# ==========================================

del model

if DEVICE.type == "cuda":
    torch.cuda.empty_cache()

model = AutoModelForSequenceClassification.from_pretrained(
    BEST_MODEL_DIR
).to(DEVICE)


# ==========================================
# FINAL VALIDATION
# ==========================================

print("\n" + "=" * 60)
print("BEST MODEL VALIDATION RESULTS")
print("=" * 60)

(
    metrics,
    y_pred,
    y_prob,
    y_true,
    prediction_time
) = evaluate()

for name, value in metrics.items():
    print(f"{name.capitalize()}: {value:.4f}")

print(f"\nPrediction time: {prediction_time:.2f} seconds")

print("\nClassification Report:")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=["Negative", "Positive"],
        zero_division=0
    )
)

cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

print("\nConfusion Matrix:")
print(cm)


# ==========================================
# SAVE PREDICTIONS
# ==========================================

predictions_df = pd.DataFrame({
    "sentence": X_val,
    "actual_sentiment": y_true,
    "predicted_sentiment": y_pred,
    "prediction_probability": y_prob,
    "correct": [
        actual == predicted
        for actual, predicted in zip(y_true, y_pred)
    ]
})

predictions_df.to_csv(
    RESULTS_DIR / "validation_predictions.csv",
    index=False
)

errors = predictions_df[
    ~predictions_df["correct"]
].copy()

errors.to_csv(
    RESULTS_DIR / "misclassified_examples.csv",
    index=False
)

print(f"\nIncorrect predictions: {len(errors):,}")
print(
    f"Correct predictions: "
    f"{len(predictions_df) - len(errors):,}"
)


# ==========================================
# SAVE METRICS
# ==========================================

final_metrics = {
    "model": "DistilBERT",
    "pretrained_model": MODEL_NAME,
    "accuracy": float(metrics["accuracy"]),
    "precision": float(metrics["precision"]),
    "recall": float(metrics["recall"]),
    "f1_score": float(metrics["f1"]),
    "macro_f1": float(metrics["macro_f1"]),
    "training_time_seconds": float(total_training_time),
    "prediction_time_seconds": float(prediction_time),
    "prediction_time_per_sample_ms": float(
        prediction_time / len(X_val) * 1000
    ),
    "sample_size_setting": SAMPLE_SIZE,
    "used_full_training_set": len(X_train) == full_training_rows,
    "training_samples": len(X_train),
    "full_training_rows": full_training_rows,
    "validation_samples": len(X_val),
    "max_length": MAX_LENGTH,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "fp16": USE_FP16,
    "seed": SEED,
    "device": (
        torch.cuda.get_device_name(0)
        if DEVICE.type == "cuda" else "cpu"
    ),
    "epochs_completed": len(history),
    "best_epoch": best_epoch,
    "peak_gpu_memory_gb": peak_memory,
    "confusion_matrix": cm.tolist()
}

with open(RESULTS_DIR / "metrics.json", "w") as f:
    json.dump(final_metrics, f, indent=4)


print("\n" + "=" * 60)
print("DISTILBERT EXPERIMENT COMPLETE")
print("=" * 60)

print("\nSaved files:")
print("- best_model/")
print("- metrics.json")
print("- training_history.csv")
print("- validation_predictions.csv")
print("- misclassified_examples.csv")
