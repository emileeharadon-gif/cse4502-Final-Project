import re
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

raw, out = Path("data/raw"), Path("data")
cols = ["target", "id", "date", "flag", "user", "text"]

def clean(t):
    return re.sub(r"[\W\d]+", " ", str(t).lower()).strip()

def convert(path):
    df = pd.read_csv(path, encoding="latin-1", names=cols)
    df = df[df.target.isin([0, 4])].copy()
    return pd.DataFrame({"sentence": df.text.map(clean),
                         "sentiment": (df.target == 4).astype(int)})

train = convert(raw / "training.1600000.processed.noemoticon.csv")
train = train[train.sentence != ""]
bad = train.groupby("sentence")["sentiment"].nunique()
train = train[~train.sentence.isin(bad[bad > 1].index)]
train = train.drop_duplicates(subset=["sentence", "sentiment"]).reset_index(drop=True)
test_path = raw / "testdata.manual.2009.06.14.csv"

if test_path.exists():
    test = convert(test_path)
else:
    train, test = train_test_split(train, test_size=0.10, random_state=42,
                                   stratify=train["sentiment"])
    print("No Kaggle test file found: held out 10% of training data as test.")

train.to_csv(out / "train_data.csv", index=False)
test.to_csv(out / "test_data.csv", index=False)
print("train:", len(train), "test:", len(test))

