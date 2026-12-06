# Tweet Sentiment Classification â€” CSE 4502 Final Project

Binary sentiment classification (0 = negative, 1 = positive) of tweets, comparing three models:

| Model | Script | Features |
|---|---|---|
| Logistic Regression | `models/baseline.py` | TF-IDF, word 1â€“2 grams, 50k features |
| Bidirectional LSTM | `models/lstm.py` | Learned 100-d embeddings, 50k vocabulary, 1 BiLSTM layer (64 hidden) |
| DistilBERT | `models/distilbert.py` | Fine-tuned `distilbert-base-uncased`, max length 64 |

## Data

The data is not in git (`data/` is gitignored). Place the Kaggle files here:

```
data/train_data.csv
data/test_data.csv
```

Both files need the columns `sentence` and `sentiment`.

`split_data.py` drops blank sentences, sentences that appear with both labels, and exact duplicates. It then makes a 90/10 train/validation split, grouped by sentence (seed 42) so the same sentence never lands in both. The Kaggle test set is copied as-is to `data/processed/test.csv` and is only used by `evaluate_test.py`.

**Text preprocessing:** we do no text cleaning of our own. The Kaggle source data was already lowercased, with @mentions and punctuation removed. URLs survive only as fragments such as `http www the port co uk`, and former usernames remain as plain words.

## How to run (in order)

```bash
# 1. Build train / validation / test splits
python split_data.py

# 2. Logistic regression (local, CPU, ~2 min)
python models/baseline.py

# 3. BiLSTM (GPU recommended, ~19 min on a T4, 1.27M rows)
python models/lstm.py
```

**4. DistilBERT on Google Colab (GPU runtime):**

1. Copy the whole project folder, including `data/processed/` and `results/`, to Google Drive at `MyDrive/cse4502-Final-Project`. If you use a different location, edit `COLAB_PROJECT_DIR` at the top of `models/distilbert.py` and `evaluate_test.py`.
2. In a Colab notebook (Runtime â†’ Change runtime type â†’ GPU), run:

```python
from google.colab import drive
drive.mount("/content/drive")

!python /content/drive/MyDrive/cse4502-Final-Project/models/distilbert.py
```

The script installs `transformers` if it is missing. It trains on a stratified 200,000-row subsample by default. Set `SAMPLE_SIZE = None` at the top to use the full training set. The setting used is recorded in `results/distilbert/metrics.json`. The best epoch is saved to `results/distilbert/best_model/`, which is gitignored because of its size (~255 MB).

**5â€“6. Test-set evaluation and plots** (run on Colab, where all three trained models are on Drive):

```python
!python /content/drive/MyDrive/cse4502-Final-Project/evaluate_test.py
!python /content/drive/MyDrive/cse4502-Final-Project/make_plots.py
```

Outputs:

- `results/test_results.json`: per-model test metrics and confusion matrices
- `results/comparison.csv`: the summary table below
- `results/plots/`: `accuracy_f1.png`, `training_time.png`, `confusion_matrix_<model>.png`

Install the dependencies with `pip install -r requirements.txt`. Colab already has everything except possibly `transformers`, which the scripts install themselves if it's missing.

`evaluate_test.py` prints the scikit-learn version at startup. It warns if that version differs from the one used to train the saved logistic regression, which `baseline.py` records in `metrics.json`. If the joblib model cannot be loaded at all, the script skips the logistic regression, scores the other models and tells you to rerun `models/baseline.py` in that environment.

**Test set:** The Kaggle Sentiment140 download contains only the 1.6M-tweet training file (no separate test file), so `make_data.py` cleans and de-duplicates it, removes tweets that appear with conflicting labels, and holds out a stratified 10% (156,495 tweets, seed 42) as the test set before any training or validation split. `evaluate_test.py` keeps only rows labelled 0 or 1. Dropped rows: 0 (see `test_set` in `results/test_results.json`).

## Results (held-out Kaggle test set)


| Model | Accuracy | F1 | Training time (s) | Prediction time / sample (ms) | Peak RAM (GB) | Peak GPU memory (GB) | Training rows |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.8199 | 0.8227 | 80.8 | 0.029 | 1.85 | n/a | 1,267,609 |
| Bidirectional LSTM | 0.8335 | 0.8307 | 1132.9 | 0.044 | n/a | 0.18 | 1,267,609 |
| DistilBERT | 0.8424 | 0.8411 | 823.2 | 0.329 | n/a | 1.28 | 200,000 |

Validation-set results for each model are in `results/<model>/metrics.json`.

### Reading the table

- **Peak RAM (CPU) and peak GPU memory are not directly comparable.** The logistic regression trains on the CPU, so it reports peak RAM: the whole process's peak resident memory as reported by the OS, including the loaded dataset. This comes from `psutil` on Windows and `resource` on Linux/Mac. The LSTM and DistilBERT train on the GPU, so they report peak GPU memory allocated by PyTorch during training. That figure excludes CPU RAM and the CUDA context overhead. Cells that don't apply show "n/a". Treat the two columns as separate measures, not one ranking. In `comparison.csv` the columns are `peak_ram_cpu_gb` and `peak_gpu_memory_gb`.
- **Training time depends on hardware and data size.** The logistic regression ran on a local CPU and the neural models on a GPU. DistilBERT was trained on a 200k-row subsample, while the other two used the full 1.27M training rows.
- **Prediction time** is measured on the test set by `evaluate_test.py` and includes tokenization and feature extraction. The `prediction_device` column in `comparison.csv` shows where each model ran.

## A note on label noise

The labels were not assigned by people. They were generated automatically from emoticons in the original tweets (e.g. `:)` â†’ positive, `:(` â†’ negative), and the emoticons were then removed from the text. This creates label noise:

- Sarcasm, mixed sentiment and emoticons that contradict the text all produce wrong labels.
- Many tweets are neutral or factual (e.g. "about to file taxes"), yet they still carry a positive or negative label.
- `split_data.py` removed sentences that appeared with both labels, but noise in sentences that appear only once cannot be detected.

So no model should be expected to approach 100% accuracy. Part of the remaining error, and of the gaps between models, reflects noisy labels rather than model mistakes. The `misclassified_examples.csv` file in each results folder is useful for seeing this.
