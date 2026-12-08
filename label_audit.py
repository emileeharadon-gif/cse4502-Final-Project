
# ==========================================
# LABEL AUDIT
#
# Reads results/<model>/validation_predictions.csv for the three models
# and flags validation rows where every model is at least 90% confident
# in the class opposite to actual_sentiment:
#   label 1 with all three probabilities <= 0.10
#   label 0 with all three probabilities >= 0.90
#
# prediction_probability is the probability of the positive class.
#
# Step 1 - flag:
#   Prints the flagged count and the split by label, and saves the
#   flagged rows to results/label_audit_flagged.csv.
#
# Step 2 - manual review:
#   Draws two fixed random samples of 100 rows: one from the flagged
#   rows and one from the whole validation set (the "raw" baseline).
#   Writes them, shuffled together and without labels or model output,
#   to results/label_audit_review_sheet.csv with an empty judgment
#   column, so each tweet can be judged blind.
#
#   The judging itself is not done by this script. Each tweet is read
#   and the judgment column filled in with positive, negative or
#   unclear, and the filled-in copy of the sheet is saved as
#   results/label_audit_judgments.csv. When that file exists, the
#   script joins it back to the samples and saves:
#     results/label_audit_review.csv          one line per reviewed row
#     results/label_audit_review_summary.csv  totals per sample
# ==========================================

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
FLAGGED_PATH = RESULTS_DIR / "label_audit_flagged.csv"
REVIEW_SHEET_PATH = RESULTS_DIR / "label_audit_review_sheet.csv"
JUDGMENTS_PATH = RESULTS_DIR / "label_audit_judgments.csv"
REVIEW_PATH = RESULTS_DIR / "label_audit_review.csv"
SUMMARY_PATH = RESULTS_DIR / "label_audit_review_summary.csv"


MODELS = ["logistic_regression", "lstm", "distilbert"]

# A model is "confidently against" a label when its positive probability
# is on the far side of these cutoffs.
LOW_CUTOFF = 0.10   # label 1, but P(positive) <= 0.10
HIGH_CUTOFF = 0.90  # label 0, but P(positive) >= 0.90

LABEL_NAMES = {1: "positive", 0: "negative"}

SAMPLE_SIZE = 100
SAMPLE_SEED = 4502

JUDGMENTS = ["positive", "negative", "unclear"]
VERDICTS = ["label_supported", "label_contradicted", "unclear"]


def load_predictions(model):
    path = RESULTS_DIR / model / "validation_predictions.csv"
    df = pd.read_csv(path)

    # The LSTM file stores the label as 1.0 / 0.0, the others as 1 / 0.
    df["actual_sentiment"] = df["actual_sentiment"].astype(int)

    return df


def build_table():
    frames = {model: load_predictions(model) for model in MODELS}

    base = frames[MODELS[0]]
    table = base[["sentence", "actual_sentiment"]].copy()

    # Keep the original validation row number so rows can be traced back,
    # and spell out what the row was labeled as.
    table.insert(0, "row", table.index)
    table["labeled_as"] = table["actual_sentiment"].map(LABEL_NAMES)

    for model, df in frames.items():
        # The three files must describe the same rows in the same order,
        # otherwise comparing probabilities row by row is meaningless.
        if len(df) != len(base):
            raise ValueError(
                f"{model} has {len(df):,} rows, expected {len(base):,}"
            )
        if not df["sentence"].equals(base["sentence"]):
            raise ValueError(f"{model} sentences do not line up with {MODELS[0]}")
        if not df["actual_sentiment"].equals(base["actual_sentiment"]):
            raise ValueError(f"{model} labels do not line up with {MODELS[0]}")

        table[f"prob_{model}"] = df["prediction_probability"]

    return table


def flag_rows(table):
    prob_cols = [f"prob_{model}" for model in MODELS]
    label = table["actual_sentiment"]

    # If the largest of the three is <= LOW_CUTOFF, all three are (and
    # likewise for the smallest being >= HIGH_CUTOFF).
    labeled_pos_all_say_neg = (label == 1) & (table[prob_cols].max(axis=1) <= LOW_CUTOFF)
    labeled_neg_all_say_pos = (label == 0) & (table[prob_cols].min(axis=1) >= HIGH_CUTOFF)

    return table[labeled_pos_all_say_neg | labeled_neg_all_say_pos].copy()


def draw_samples(table, flagged):
    # Fixed seeds so the same rows come out on every run. The raw sample
    # is drawn from every validation row, flagged or not.
    flagged_sample = flagged.sample(n=SAMPLE_SIZE, random_state=SAMPLE_SEED)
    raw_sample = table.sample(n=SAMPLE_SIZE, random_state=SAMPLE_SEED + 1)

    flagged_sample.insert(0, "sample", "flagged")
    raw_sample.insert(0, "sample", "raw")

    return pd.concat([flagged_sample, raw_sample], ignore_index=True)


def write_review_sheet(samples):
    # Only the row number and the tweet, with both samples shuffled
    # together, so the label, the model output, and which sample a tweet
    # came from are all hidden while judging. The judgment column is
    # left empty to be filled in.
    sheet = (
        samples[["row", "sentence"]]
        .drop_duplicates(subset="row")
        .sample(frac=1, random_state=SAMPLE_SEED + 2)
    )
    sheet["judgment"] = ""
    sheet.to_csv(REVIEW_SHEET_PATH, index=False)

    return sheet


def load_judgments(sheet):
    # The filled-in copy of the review sheet.
    judgments = pd.read_csv(JUDGMENTS_PATH)[["row", "judgment"]]

    if judgments["row"].duplicated().any():
        raise ValueError(f"{JUDGMENTS_PATH.name} lists a row more than once")

    filled = judgments.dropna(subset="judgment")
    missing = set(sheet["row"]) - set(filled["row"])
    if missing:
        raise ValueError(
            f"{len(missing)} sampled rows have no judgment yet: {sorted(missing)[:10]}"
        )

    bad = filled[~filled["judgment"].isin(JUDGMENTS)]
    if len(bad):
        raise ValueError(
            f"Judgments must be one of {JUDGMENTS}; bad rows: {bad['row'].tolist()}"
        )

    return filled


def build_review(samples, judgments):
    review = samples.merge(judgments, on="row", how="left", validate="many_to_one")

    # The label is supported when the tweet was judged to carry the same
    # sentiment, contradicted when it was judged to carry the opposite.
    review["verdict"] = "label_contradicted"
    review.loc[review["judgment"] == review["labeled_as"], "verdict"] = "label_supported"
    review.loc[review["judgment"] == "unclear", "verdict"] = "unclear"

    return review


def wilson_interval(successes, n, z=1.96):
    # 95% confidence interval for a proportion; behaves better than the
    # plain +/- formula when the proportion is near 0 or 1.
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z**2 / (4 * n**2)) ** 0.5) / denom

    return centre - half, centre + half


def summarize(review):
    rows = []

    for sample in ["flagged", "raw"]:
        verdicts = review.loc[review["sample"] == sample, "verdict"]
        counts = {verdict: int((verdicts == verdict).sum()) for verdict in VERDICTS}
        n = len(verdicts)
        contradicted = counts["label_contradicted"]
        decided = n - counts["unclear"]
        low, high = wilson_interval(contradicted, n)

        rows.append({
            "sample": sample,
            "reviewed": n,
            **counts,
            "contradicted_rate": contradicted / n,
            "contradicted_ci95_low": low,
            "contradicted_ci95_high": high,
            # Same rate, leaving out the tweets judged unclear.
            "contradicted_rate_of_decided": contradicted / decided if decided else float("nan"),
        })

    return pd.DataFrame(rows)


def main():
    table = build_table()
    flagged = flag_rows(table)

    total = len(table)
    n_flagged = len(flagged)
    n_label_1 = int((flagged["actual_sentiment"] == 1).sum())
    n_label_0 = int((flagged["actual_sentiment"] == 0).sum())

    print(f"Validation rows:  {total:,}")
    print(f"Flagged rows:     {n_flagged:,} ({n_flagged / total:.2%})")
    print(f"  label 1 (all models <= {LOW_CUTOFF:.2f}): {n_label_1:,}")
    print(f"  label 0 (all models >= {HIGH_CUTOFF:.2f}): {n_label_0:,}")

    flagged.to_csv(FLAGGED_PATH, index=False)
    print(f"Saved flagged rows to {FLAGGED_PATH.relative_to(BASE_DIR)}")

    samples = draw_samples(table, flagged)
    sheet = write_review_sheet(samples)
    print()
    print(f"Review sheet:     {len(sheet):,} tweets in {REVIEW_SHEET_PATH.relative_to(BASE_DIR)}")

    if not JUDGMENTS_PATH.exists():
        print(f"No {JUDGMENTS_PATH.name} yet, so there is no review to summarize.")
        return

    review = build_review(samples, load_judgments(sheet))
    summary = summarize(review)

    review.to_csv(REVIEW_PATH, index=False)
    summary.to_csv(SUMMARY_PATH, index=False)

    print()
    print("Manual review (does the tweet's sentiment match its label?)")
    for row in summary.itertuples():
        print(
            f"  {row.sample:<8} reviewed {row.reviewed}: "
            f"supported {row.label_supported}, "
            f"contradicted {row.label_contradicted}, "
            f"unclear {row.unclear}  "
            f"-> contradicted {row.contradicted_rate:.0%} "
            f"(95% CI {row.contradicted_ci95_low:.0%}-{row.contradicted_ci95_high:.0%})"
        )
    print(f"Saved review to {REVIEW_PATH.relative_to(BASE_DIR)}")
    print(f"Saved summary to {SUMMARY_PATH.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
