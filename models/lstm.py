
import json
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results" / "lstm"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42

VOCAB_SIZE = 50000
EMBEDDING_DIM = 100
HIDDEN_DIM = 64
DROPOUT = 0.3
MAX_LENGTH = 64

BATCH_SIZE = 32
EPOCHS = 3
LEARNING_RATE = 0.001

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"

torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("LSTM SENTIMENT CLASSIFICATION")
print("=" * 60)

print("Device:", DEVICE)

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

X_train = train_df["sentence"].fillna("").astype(str).tolist()
y_train = train_df["sentiment"].astype(int).tolist()

X_val = val_df["sentence"].fillna("").astype(str).tolist()
y_val = val_df["sentiment"].astype(int).tolist()

print(f"Training samples: {len(X_train):,}")
print(f"Validation samples: {len(X_val):,}")


# ==========================================
# BUILD VOCABULARY
# ==========================================

print("\nBuilding vocabulary...")

start_time = time.perf_counter()

counter = Counter()

for sentence in X_train:
    counter.update(sentence.lower().split())

vocab = {
    PAD_TOKEN: 0,
    UNK_TOKEN: 1
}

for index, (word, _) in enumerate(
    counter.most_common(VOCAB_SIZE - 2),
    start=2
):
    vocab[word] = index

vocab_time = time.perf_counter() - start_time

print(f"Vocabulary size: {len(vocab):,}")
print(f"Vocabulary time: {vocab_time:.2f} seconds")

with open(RESULTS_DIR / "vocabulary.json", "w") as f:
    json.dump(vocab, f)


# ==========================================
# TOKENIZATION
# ==========================================

def encode_sentence(sentence):

    tokens = sentence.lower().split()

    token_ids = [
        vocab.get(token, vocab[UNK_TOKEN])
        for token in tokens[:MAX_LENGTH]
    ]

    if not token_ids:
        token_ids = [vocab[UNK_TOKEN]]

    return token_ids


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

        tokens = encode_sentence(self.sentences[index])

        return (
            torch.tensor(tokens, dtype=torch.long),
            torch.tensor(
                self.labels[index],
                dtype=torch.float32
            )
        )


# ==========================================
# COLLATE FUNCTION
# ==========================================

def collate_fn(batch):

    sequences, labels = zip(*batch)

    lengths = torch.tensor(
        [len(sequence) for sequence in sequences],
        dtype=torch.long
    )

    sequences = pad_sequence(
        sequences,
        batch_first=True,
        padding_value=vocab[PAD_TOKEN]
    )

    labels = torch.stack(labels)

    return sequences, lengths, labels


# ==========================================
# DATA LOADERS
# ==========================================

train_dataset = SentimentDataset(X_train, y_train)
val_dataset = SentimentDataset(X_val, y_val)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE * 2,
    shuffle=False,
    collate_fn=collate_fn,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

print(f"\nTraining batches: {len(train_loader):,}")
print(f"Validation batches: {len(val_loader):,}")


# ==========================================
# LSTM MODEL
# ==========================================

class SentimentLSTM(nn.Module):

    def __init__(self):

        super().__init__()

        self.embedding = nn.Embedding(
            len(vocab),
            EMBEDDING_DIM,
            padding_idx=0
        )

        self.lstm = nn.LSTM(
            input_size=EMBEDDING_DIM,
            hidden_size=HIDDEN_DIM,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(DROPOUT)

        self.fc = nn.Linear(
            HIDDEN_DIM * 2,
            1
        )

    def forward(self, input_ids, lengths):

        embedded = self.embedding(input_ids)

        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, (hidden, _) = self.lstm(packed)

        forward_hidden = hidden[-2]
        backward_hidden = hidden[-1]

        combined = torch.cat(
            (forward_hidden, backward_hidden),
            dim=1
        )

        combined = self.dropout(combined)

        return self.fc(combined).squeeze(1)


# ==========================================
# INITIALIZE MODEL
# ==========================================

model = SentimentLSTM().to(DEVICE)

print("\nModel:")
print(model)

print(
    "\nTotal parameters:",
    sum(p.numel() for p in model.parameters())
)

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ==========================================
# TRAINING FUNCTION
# ==========================================

def train_one_epoch():

    model.train()

    total_loss = 0
    all_predictions = []
    all_labels = []

    start = time.perf_counter()

    for batch_idx, (inputs, lengths, labels) in enumerate(train_loader):

        inputs = inputs.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        logits = model(inputs, lengths)

        loss = criterion(logits, labels)

        loss.backward()

        nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        total_loss += loss.item()

        predictions = (
            torch.sigmoid(logits) >= 0.5
        ).long()

        all_predictions.extend(
            predictions.detach().cpu().tolist()
        )

        all_labels.extend(
            labels.detach().cpu().tolist()
        )

        if (batch_idx + 1) % 1000 == 0:

            elapsed = time.perf_counter() - start

            print(
                f"Batch {batch_idx + 1:,}/{len(train_loader):,} "
                f"| Loss: {loss.item():.4f} "
                f"| Elapsed: {elapsed / 60:.1f} min"
            )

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

        for inputs, lengths, labels in val_loader:

            inputs = inputs.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            logits = model(inputs, lengths)

            loss = criterion(logits, labels)

            probabilities = torch.sigmoid(logits)

            predictions = (
                probabilities >= 0.5
            ).long()

            total_loss += loss.item()

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_probabilities.extend(
                probabilities.cpu().tolist()
            )

            all_labels.extend(
                labels.cpu().tolist()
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
patience = 2
epochs_without_improvement = 0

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
        epochs_without_improvement = 0

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_macro_f1": best_f1
            },
            RESULTS_DIR / "best_lstm.pt"
        )

        print("\nBest checkpoint saved!")

    else:

        epochs_without_improvement += 1

    avg_epoch_time = sum(
        item["training_time_seconds"] for item in history
    ) / len(history)

    remaining = EPOCHS - epoch - 1

    print(
        f"Estimated remaining time: "
        f"{avg_epoch_time * remaining / 60:.2f} minutes"
    )

    if epochs_without_improvement >= patience:
        print("\nEarly stopping triggered.")
        break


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
# LOAD BEST MODEL
# ==========================================

checkpoint = torch.load(
    RESULTS_DIR / "best_lstm.pt",
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])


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
# GPU MEMORY
# ==========================================

peak_memory = None

if DEVICE.type == "cuda":

    peak_memory = (
        torch.cuda.max_memory_allocated() / 1024**3
    )

    print(f"\nPeak GPU memory: {peak_memory:.3f} GB")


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
    "model": "Bidirectional LSTM",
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
    "vocabulary_size": len(vocab),
    "training_samples": len(X_train),
    "validation_samples": len(X_val),
    "embedding_dim": EMBEDDING_DIM,
    "hidden_dim": HIDDEN_DIM,
    "batch_size": BATCH_SIZE,
    "epochs_completed": len(history),
    "best_epoch": best_epoch,
    "peak_gpu_memory_gb": peak_memory,
    "confusion_matrix": cm.tolist()
}

with open(RESULTS_DIR / "metrics.json", "w") as f:
    json.dump(final_metrics, f, indent=4)


print("\n" + "=" * 60)
print("LSTM EXPERIMENT COMPLETE")
print("=" * 60)

print("\nSaved files:")
print("- best_lstm.pt")
print("- vocabulary.json")
print("- metrics.json")
print("- training_history.csv")
print("- validation_predictions.csv")
print("- misclassified_examples.csv")
