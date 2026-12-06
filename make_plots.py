
# ==========================================
# PLOTS
#
# Reads results/comparison.csv and results/test_results.json
# (written by evaluate_test.py) and saves to results/plots/:
#   accuracy_f1.png
#   training_time.png
#   confusion_matrix_<model>.png  (one per model)
# ==========================================

import json
from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, FixedLocator, NullLocator


# ==========================================
# PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# STYLE
# ==========================================

SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"

SERIES_1 = "#2a78d6"   # blue
SERIES_2 = "#eb6834"   # orange

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT_SECONDARY,
    "axes.titlecolor": TEXT_PRIMARY,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "font.size": 11,
    "legend.frameon": False
})

DPI = 200


# ==========================================
# LOAD RESULTS
# ==========================================

comparison = pd.read_csv(
    RESULTS_DIR / "comparison.csv",
    na_values=["n/a"]
)

with open(RESULTS_DIR / "test_results.json") as f:
    test_results = json.load(f)

models = comparison["model"].tolist()

print("Models:", ", ".join(models))


# ==========================================
# ACCURACY AND F1 (GROUPED BARS)
# ==========================================

fig, ax = plt.subplots(figsize=(8, 5))

positions = range(len(models))
width = 0.36
gap = 0.02

for offset, column, label, color in [
    (-(width + gap) / 2, "accuracy", "Accuracy", SERIES_1),
    ((width + gap) / 2, "f1_score", "F1-score", SERIES_2)
]:

    bars = ax.bar(
        [p + offset for p in positions],
        comparison[column],
        width=width,
        color=color,
        label=label
    )

    ax.bar_label(
        bars,
        labels=[f"{value:.3f}" for value in comparison[column]],
        padding=3,
        fontsize=9,
        color=TEXT_PRIMARY
    )

ax.set_xticks(list(positions))
ax.set_xticklabels(models)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Score (held-out test set)")
ax.set_title("Accuracy and F1-score by model", loc="left", pad=30)
ax.yaxis.grid(True, color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.legend(loc="lower left", ncol=2, bbox_to_anchor=(0, 1.0))

fig.tight_layout()
fig.savefig(PLOTS_DIR / "accuracy_f1.png", dpi=DPI)
plt.close(fig)

print("Saved accuracy_f1.png")


# ==========================================
# TRAINING TIME (LOG SCALE)
# ==========================================

def format_duration(seconds):

    if seconds < 60:
        return f"{seconds:.0f} s"

    if seconds < 3600:
        return f"{seconds / 60:.3g} min"

    return f"{seconds / 3600:.3g} h"


fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    models,
    comparison["training_time_seconds"],
    width=0.5,
    color=SERIES_1
)

ax.bar_label(
    bars,
    labels=[
        format_duration(value)
        for value in comparison["training_time_seconds"]
    ],
    padding=3,
    fontsize=10,
    color=TEXT_PRIMARY
)

ax.set_yscale("log")

y_min = comparison["training_time_seconds"].min() / 3
y_max = comparison["training_time_seconds"].max() * 3

ax.set_ylim(y_min, y_max)

# Readable ticks: 1 s, 10 s, 1 min, 10 min, 1 h, 10 h, ...
nice_ticks = [1, 10, 60, 600, 3600, 36000, 360000]

ax.yaxis.set_major_locator(FixedLocator(
    [tick for tick in nice_ticks if y_min <= tick <= y_max]
))
ax.yaxis.set_minor_locator(NullLocator())
ax.yaxis.set_major_formatter(
    FuncFormatter(lambda value, _: format_duration(value))
)
ax.set_ylabel("Training time (log scale)")
ax.set_title("Training time by model", loc="left")
ax.yaxis.grid(True, color=GRID, linewidth=0.8)
ax.set_axisbelow(True)

# Training sets differ in size (DistilBERT uses a subsample)
ax.set_xticks(range(len(models)))
ax.set_xticklabels([
    f"{model}\n({int(n):,} rows)"
    for model, n in zip(models, comparison["training_samples"])
])

fig.tight_layout()
fig.savefig(PLOTS_DIR / "training_time.png", dpi=DPI)
plt.close(fig)

print("Saved training_time.png")


# ==========================================
# CONFUSION MATRICES
# ==========================================

class_names = ["Negative", "Positive"]

for model in models:

    cm = test_results["models"][model]["confusion_matrix"]

    row_totals = [sum(row) for row in cm]

    fig, ax = plt.subplots(figsize=(5, 4.5))

    image = ax.imshow(cm, cmap="Blues", vmin=0)

    max_value = max(max(row) for row in cm)

    for i in range(2):
        for j in range(2):

            value = cm[i][j]
            share = value / row_totals[i] if row_totals[i] else 0

            ax.text(
                j, i,
                f"{value:,}\n({share:.1%})",
                ha="center",
                va="center",
                fontsize=11,
                color="white" if value > max_value * 0.55 else TEXT_PRIMARY
            )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(model, loc="left")

    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()

    filename = (
        "confusion_matrix_"
        + model.lower().replace(" ", "_")
        + ".png"
    )

    fig.savefig(PLOTS_DIR / filename, dpi=DPI)
    plt.close(fig)

    print(f"Saved {filename}")

print(f"\nAll plots saved to {PLOTS_DIR}")
