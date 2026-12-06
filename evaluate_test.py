
# ==========================================
# HELD-OUT TEST EVALUATION
#
# Loads the three saved models and scores them on
# data/processed/test.csv (the original Kaggle test set).
# Nothing is retrained.
#
# Saves:
#   results/test_results.json
#   results/comparison.csv
#
# Run on Colab (GPU) after mounting Drive, or locally.
# Training time and memory come from each model's metrics.json;
# test accuracy, F1 and prediction time are measured here.
# ==========================================

import sys
import json
import time
import warnings
import subprocess
from pathlib import Path

import joblib
import sklearn
import pandas as pd
import torch
import torch.nn as nn

from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ==========================================
# PATHS (edit these if your Drive layout differs)
# ==========================================

COLAB_PROJECT_DIR = Path("/content/drive/MyDrive/cse4502-Final-Project")
LOCAL_PROJECT_DIR = Path(__file__).resolve().parent

IN_COLAB = Path("/content").exists()

BASE_DIR = COLAB_PROJECT_DIR if IN_COLAB else LOCAL_PROJECT_DIR

DATA_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"

LR_DIR = RESULTS_DIR / "logistic_regression"
LSTM_DIR = RESULTS_DIR / "lstm"
DISTILBERT_DIR = RESULTS_DIR / "distilbert"


# ==========================================
# CONFIGURATION
# ==========================================

BATCH_SIZE = 64

# Must match models/lstm.py
LSTM_MAX_LENGTH = 64
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DEVICE_NAME = (
    torch.cuda.get_device_name(0)
    if DEVICE.type == "cuda" else "cpu"
)

print("=" * 60)
print("HELD-OUT TEST EVALUATION")
print("=" * 60)

print("Project folder:", BASE_DIR)
print("Device:", DEVICE_NAME)


# ==========================================
# SCIKIT-LEARN VERSION CHECK
# A joblib model saved with one scikit-learn version may load
# incorrectly (or not at all) under another.
# ==========================================

print("\nscikit-learn version:", sklearn.__version__)

lr_metrics_path = LR_DIR / "metrics.json"

trained_sklearn_version = None

if lr_metrics_path.exists():
    with open(lr_metrics_path) as f:
        trained_sklearn_version = json.load(f).get("sklearn_version")

if trained_sklearn_version is None:

    print(
        "Baseline scikit-learn version not recorded in metrics.json; "
        "it will be checked when the model is loaded."
    )

elif trained_sklearn_version != sklearn.__version__:

    print(
        f"WARNING: the logistic regression was trained with "
        f"scikit-learn {trained_sklearn_version}, but this environment "
        f"has {sklearn.__version__}. If its results look wrong, rerun "
        f"models/baseline.py in this environment."
    )

else:

    print("Matches the version used to train the logistic regression.")


# ==========================================
# LOAD TEST DATA
# Only 0/1 labels are kept. The original Sentiment140 test set
# also has neutral rows labelled 2, which our binary models
# cannot predict.
# ==========================================

test_df = pd.read_csv(DATA_DIR / "test.csv")

original_test_rows = len(test_df)

labels = pd.to_numeric(test_df["sentiment"], errors="coerce")

keep = labels.isin([0, 1])

dropped_label_counts = {
    str(label): int(count)
    for label, count in (
        test_df.loc[~keep, "sentiment"]
        .astype(str)
        .value_counts()
        .items()
    )
}

dropped_test_rows = int((~keep).sum())

test_df = test_df[keep].reset_index(drop=True)

X_test = test_df["sentence"].fillna("").astype(str).tolist()
y_test = labels[keep].astype(int).tolist()

print(f"\nOriginal test rows: {original_test_rows:,}")
print(f"Rows dropped (label not 0/1): {dropped_test_rows:,}")

if dropped_label_counts:
    print("Dropped label values (value: count):", dropped_label_counts)

print(f"Test samples used: {len(X_test):,}")
print("Test distribution:")
print(pd.Series(y_test).value_counts(normalize=True))

if set(y_test) != {0, 1}:
    sys.exit(
        "\nERROR: after dropping non-0/1 labels the test set does not "
        "contain both classes, so the metrics would be meaningless. "
        "Check the label encoding in data/test_data.csv (for example, "
        "the raw Sentiment140 file uses 4 for positive, not 1)."
    )

test_set_info = {
    "original_rows": original_test_rows,
    "dropped_rows": dropped_test_rows,
    "dropped_label_counts": dropped_label_counts,
    "rows_used": len(X_test)
}


# ==========================================
# HELPERS
# ==========================================

def load_metrics(model_dir):

    with open(model_dir / "metrics.json") as f:
        return json.load(f)


def score(y_true, y_pred):

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_true, y_pred, zero_division=0)
        ),
        "macro_f1": float(
            f1_score(
                y_true, y_pred,
                average="macro",
                zero_division=0
            )
        ),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).tolist()
    }


def synchronize():

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


class ModelUnavailable(Exception):
    """A saved model could not be loaded; the model is skipped."""


# ==========================================
# LOGISTIC REGRESSION
# ==========================================

def predict_logistic_regression():

    model_path = LR_DIR / "logistic_regression.joblib"

    try:

        with warnings.catch_warnings(record=True) as caught:

            warnings.simplefilter("always")

            model = joblib.load(model_path)

    except Exception as error:

        raise ModelUnavailable(
            f"Could not load {model_path}\n"
            f"  ({type(error).__name__}: {error})\n"
            f"  This usually means the model was saved with a different "
            f"scikit-learn version (this environment has "
            f"{sklearn.__version__}).\n"
            f"  Fix: rerun models/baseline.py in this environment "
            f"(on Colab), then rerun evaluate_test.py."
        ) from None

    pickled_versions = {
        warning.message.original_sklearn_version
        for warning in caught
        if type(warning.message).__name__ == "InconsistentVersionWarning"
    }

    if pickled_versions:
        print(
            f"WARNING: the saved model was pickled with scikit-learn "
            f"{', '.join(sorted(pickled_versions))}, but this environment "
            f"has {sklearn.__version__}. If its results look wrong, rerun "
            f"models/baseline.py in this environment."
        )

    start = time.perf_counter()

    predictions = model.predict(X_test)

    elapsed = time.perf_counter() - start

    return predictions.tolist(), elapsed, "cpu"


# ==========================================
# LSTM (architecture copied from models/lstm.py;
# importing that file would start training)
# ==========================================

class SentimentLSTM(nn.Module):

    def __init__(self, vocab_size, embedding_dim, hidden_dim):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(0.0)

        self.fc = nn.Linear(
            hidden_dim * 2,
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

        combined = torch.cat(
            (hidden[-2], hidden[-1]),
            dim=1
        )

        combined = self.dropout(combined)

        return self.fc(combined).squeeze(1)


def predict_lstm():

    metrics = load_metrics(LSTM_DIR)

    with open(LSTM_DIR / "vocabulary.json") as f:
        vocab = json.load(f)

    model = SentimentLSTM(
        len(vocab),
        metrics["embedding_dim"],
        metrics["hidden_dim"]
    ).to(DEVICE)

    checkpoint = torch.load(
        LSTM_DIR / "best_lstm.pt",
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    def encode_sentence(sentence):

        token_ids = [
            vocab.get(token, vocab[UNK_TOKEN])
            for token in sentence.lower().split()[:LSTM_MAX_LENGTH]
        ]

        if not token_ids:
            token_ids = [vocab[UNK_TOKEN]]

        return torch.tensor(token_ids, dtype=torch.long)

    predictions = []

    start = time.perf_counter()

    with torch.inference_mode():

        for i in range(0, len(X_test), BATCH_SIZE):

            sequences = [
                encode_sentence(sentence)
                for sentence in X_test[i:i + BATCH_SIZE]
            ]

            lengths = torch.tensor(
                [len(sequence) for sequence in sequences],
                dtype=torch.long
            )

            inputs = pad_sequence(
                sequences,
                batch_first=True,
                padding_value=vocab[PAD_TOKEN]
            ).to(DEVICE)

            logits = model(inputs, lengths)

            predictions.extend(
                (torch.sigmoid(logits) >= 0.5).long().cpu().tolist()
            )

    synchronize()

    elapsed = time.perf_counter() - start

    return predictions, elapsed, DEVICE_NAME


# ==========================================
# DISTILBERT
# ==========================================

def predict_distilbert():

    try:
        import transformers  # noqa: F401
    except ImportError:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-q", "transformers"
        ])

    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification
    )

    metrics = load_metrics(DISTILBERT_DIR)

    model_dir = DISTILBERT_DIR / "best_model"

    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir
    ).to(DEVICE)

    model.eval()

    use_fp16 = DEVICE.type == "cuda"

    predictions = []

    start = time.perf_counter()

    with torch.inference_mode():

        for i in range(0, len(X_test), BATCH_SIZE):

            encoded = tokenizer(
                X_test[i:i + BATCH_SIZE],
                padding=True,
                truncation=True,
                max_length=metrics["max_length"],
                return_tensors="pt"
            ).to(DEVICE)

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=use_fp16
            ):
                logits = model(**encoded).logits

            predictions.extend(
                logits.argmax(dim=1).cpu().tolist()
            )

    synchronize()

    elapsed = time.perf_counter() - start

    return predictions, elapsed, DEVICE_NAME


# ==========================================
# RUN ALL MODELS
# ==========================================

MODELS = [
    ("Logistic Regression", LR_DIR, predict_logistic_regression),
    ("Bidirectional LSTM", LSTM_DIR, predict_lstm),
    ("DistilBERT", DISTILBERT_DIR, predict_distilbert)
]

test_results = {}
skipped = []

for name, model_dir, predict in MODELS:

    print("\n" + "=" * 60)
    print(name.upper())
    print("=" * 60)

    if not (model_dir / "metrics.json").exists():
        print(f"SKIPPED: {model_dir / 'metrics.json'} not found")
        skipped.append(name)
        continue

    training_metrics = load_metrics(model_dir)

    try:
        y_pred, prediction_time, device = predict()
    except ModelUnavailable as error:
        print(f"SKIPPED: {error}")
        skipped.append(name)
        continue

    results = score(y_test, y_pred)

    results.update({
        "prediction_time_seconds": float(prediction_time),
        "prediction_time_per_sample_ms": float(
            prediction_time / len(X_test) * 1000
        ),
        "prediction_device": device,
        "test_samples": len(X_test),
        "training_samples": training_metrics.get("training_samples"),
        "training_time_seconds": training_metrics.get(
            "training_time_seconds"
        ),
        "peak_ram_cpu_gb": training_metrics.get(
            "peak_ram_cpu_gb"
        ),
        "peak_gpu_memory_gb": training_metrics.get(
            "peak_gpu_memory_gb"
        )
    })

    test_results[name] = results

    print(f"Accuracy:        {results['accuracy']:.4f}")
    print(f"F1-score:        {results['f1_score']:.4f}")
    print(f"Macro F1:        {results['macro_f1']:.4f}")
    print(
        f"Time per sample: "
        f"{results['prediction_time_per_sample_ms']:.4f} ms"
    )
    print("Confusion Matrix:")
    print(results["confusion_matrix"])


# ==========================================
# SAVE RESULTS
# ==========================================

with open(RESULTS_DIR / "test_results.json", "w") as f:
    json.dump(
        {
            "test_set": test_set_info,
            "sklearn_version": sklearn.__version__,
            "skipped_models": skipped,
            "models": test_results
        },
        f,
        indent=4
    )

comparison = pd.DataFrame([
    {
        "model": name,
        "accuracy": results["accuracy"],
        "f1_score": results["f1_score"],
        "macro_f1": results["macro_f1"],
        "training_time_seconds": results["training_time_seconds"],
        "prediction_time_per_sample_ms": results[
            "prediction_time_per_sample_ms"
        ],
        "peak_ram_cpu_gb": results["peak_ram_cpu_gb"],
        "peak_gpu_memory_gb": results["peak_gpu_memory_gb"],
        "training_samples": results["training_samples"],
        "prediction_device": results["prediction_device"]
    }
    for name, results in test_results.items()
])

comparison.to_csv(
    RESULTS_DIR / "comparison.csv",
    index=False,
    na_rep="n/a"
)

print("\n" + "=" * 60)
print("COMPARISON (HELD-OUT TEST SET)")
print("=" * 60)

print(comparison.fillna("n/a").to_string(index=False))

if skipped:
    print(
        f"\nWARNING: skipped (see messages above): {', '.join(skipped)}"
    )

print("\nSaved files:")
print("- results/test_results.json")
print("- results/comparison.csv")
