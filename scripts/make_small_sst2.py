"""
Builds the two small CSV files in data/ from the public SST-2 dataset
(Stanford Sentiment Treebank, binary version used in GLUE).

You do not need to run this, the CSVs are already in the repo. It is here
so you can see exactly how the subset was picked, or make a bigger one.

Needs pandas + pyarrow (not in requirements.txt):
    pip install pandas pyarrow
"""
import os
import pandas as pd

BASE = "https://huggingface.co/api/datasets/stanfordnlp/sst2/parquet/default"
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
os.makedirs(DATA, exist_ok=True)

train = pd.read_parquet(f"{BASE}/train/0.parquet")
valid = pd.read_parquet(f"{BASE}/validation/0.parquet")

# the SST-2 train split is full of short phrases ("hide new secretions"),
# so I keep rows that look like real sentences: 8 to 30 words
n_words = train["sentence"].str.split().str.len()
train = train[(n_words >= 8) & (n_words <= 30)]

# 400 positive + 400 negative for training, balanced and shuffled
parts = [train[train.label == k].sample(400, random_state=42) for k in (0, 1)]
small_train = pd.concat(parts).sample(frac=1, random_state=0)

# 150 + 150 from the official validation split as our test set
parts = [valid[valid.label == k].sample(150, random_state=42) for k in (0, 1)]
small_test = pd.concat(parts).sample(frac=1, random_state=0)

for name, df in [("sst2_small_train.csv", small_train), ("sst2_small_test.csv", small_test)]:
    df["sentence"] = df["sentence"].str.strip()
    df[["sentence", "label"]].to_csv(os.path.join(DATA, name), index=False)
    print(name, len(df), "rows,", int(df.label.sum()), "positive")
