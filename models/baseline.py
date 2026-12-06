
import sys
import json
import time
import joblib
import sklearn
import pandas as pd

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results" / "logistic_regression"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# MEMORY TRACKING
# Peak resident memory of the whole process (OS-reported).
# Used instead of tracemalloc because tracemalloc slows down
# Python-heavy code like TF-IDF tokenization (which would inflate
# training time) and does not see liblinear's C allocations.
# ==========================================

def peak_process_memory_gb():

    if sys.platform == "win32":
        import psutil
        return psutil.Process().memory_info().peak_wset / 1024**3

    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    # Linux reports kilobytes, macOS reports bytes
    if sys.platform == "darwin":
        return peak / 1024**3

    return peak / 1024**2


# ==========================================
# LOAD DATA
# ==========================================

print("=" * 60)
print("LOGISTIC REGRESSION - SENTIMENT CLASSIFICATION")
print("=" * 60)

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")

X_train = train_df["sentence"].fillna("").astype(str)
y_train = train_df["sentiment"].astype(int)

X_val = val_df["sentence"].fillna("").astype(str)
y_val = val_df["sentiment"].astype(int)

print(f"\nTraining samples: {len(X_train):,}")
print(f"Validation samples: {len(X_val):,}")

print("\nTraining distribution:")
print(y_train.value_counts(normalize=True))

print("\nValidation distribution:")
print(y_val.value_counts(normalize=True))


# ==========================================
# BUILD MODEL
# ==========================================

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=50000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
            strip_accents="unicode"
        )
    ),
    (
        "classifier",
        LogisticRegression(
            C=1.0,
            max_iter=1000,
            solver="liblinear",
            random_state=42
        )
    )
])


# ==========================================
# TRAIN MODEL
# ==========================================

print("\n" + "=" * 60)
print("TRAINING MODEL")
print("=" * 60)

start_time = time.perf_counter()

model.fit(X_train, y_train)

training_time = time.perf_counter() - start_time

peak_memory = peak_process_memory_gb()

print("\nTraining complete!")
print(f"Training time: {training_time:.2f} seconds")
print(f"Training time: {training_time / 60:.2f} minutes")
print(f"Peak RAM (CPU): {peak_memory:.3f} GB")

vocab_size = len(
    model.named_steps["tfidf"].vocabulary_
)

print(f"Vocabulary size: {vocab_size:,}")


# ==========================================
# VALIDATION PREDICTIONS
# ==========================================

print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

start_time = time.perf_counter()

y_pred = model.predict(X_val)
y_prob = model.predict_proba(X_val)[:, 1]

prediction_time = time.perf_counter() - start_time


# ==========================================
# CALCULATE METRICS
# ==========================================

accuracy = accuracy_score(y_val, y_pred)

precision = precision_score(
    y_val,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_val,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_val,
    y_pred,
    zero_division=0
)

macro_f1 = f1_score(
    y_val,
    y_pred,
    average="macro",
    zero_division=0
)

cm = confusion_matrix(
    y_val,
    y_pred,
    labels=[0, 1]
)


# ==========================================
# PRINT RESULTS
# ==========================================

print("\nVALIDATION METRICS")
print("-" * 40)

print(f"Accuracy:       {accuracy:.4f}")
print(f"Precision:      {precision:.4f}")
print(f"Recall:         {recall:.4f}")
print(f"F1-score:       {f1:.4f}")
print(f"Macro F1:       {macro_f1:.4f}")

print(f"\nTraining time:   {training_time:.2f} seconds")
print(f"Prediction time: {prediction_time:.2f} seconds")

print(
    f"Time per sample: "
    f"{prediction_time / len(X_val) * 1000:.4f} ms"
)

print("\nClassification Report:")

print(
    classification_report(
        y_val,
        y_pred,
        target_names=["Negative", "Positive"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(cm)


# ==========================================
# SAVE TRAINED MODEL
# ==========================================

model_path = RESULTS_DIR / "logistic_regression.joblib"

joblib.dump(model, model_path)

print(f"\nModel saved: {model_path}")


# ==========================================
# SAVE VALIDATION PREDICTIONS
# ==========================================

predictions_df = pd.DataFrame({
    "sentence": X_val.reset_index(drop=True),
    "actual_sentiment": y_val.reset_index(drop=True),
    "predicted_sentiment": y_pred,
    "prediction_probability": y_prob,
    "correct": (
        y_val.reset_index(drop=True).values == y_pred
    )
})

predictions_df.to_csv(
    RESULTS_DIR / "validation_predictions.csv",
    index=False
)

print("Validation predictions saved.")


# ==========================================
# SAVE METRICS
# ==========================================

metrics = {
    "model": "Logistic Regression",
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),
    "macro_f1": float(macro_f1),
    "training_time_seconds": float(training_time),
    "prediction_time_seconds": float(prediction_time),
    "prediction_time_per_sample_ms": float(
        prediction_time / len(X_val) * 1000
    ),
    "training_samples": int(len(X_train)),
    "validation_samples": int(len(X_val)),
    "vocabulary_size": int(vocab_size),
    "peak_ram_cpu_gb": float(peak_memory),
    "sklearn_version": sklearn.__version__,
    "confusion_matrix": cm.tolist()
}

with open(RESULTS_DIR / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("Metrics saved.")


# ==========================================
# ERROR ANALYSIS SUMMARY
# ==========================================

errors = predictions_df[
    predictions_df["correct"] == False
]

print("\n" + "=" * 60)
print("ERROR ANALYSIS")
print("=" * 60)

print(f"Incorrect predictions: {len(errors):,}")
print(f"Correct predictions: {len(predictions_df) - len(errors):,}")

print("\nSample incorrect predictions:")

print(
    errors.head(15).to_string(index=False)
)

errors.to_csv(
    RESULTS_DIR / "misclassified_examples.csv",
    index=False
)

print("\nMisclassified examples saved.")


# ==========================================
# COMPLETE
# ==========================================

print("\n" + "=" * 60)
print("LOGISTIC REGRESSION FINISHED")
print("=" * 60)
