"""Classical reference: TF-IDF + logistic regression on the same split.

--n_train uses the same training subset as the LoRA run of that size, for a comparison at equal budget.
"""
import argparse

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from common import load_splits, metrics, save

ap = argparse.ArgumentParser()
ap.add_argument("--n_train", type=int, default=None)
args = ap.parse_args()
name = f"tfidf_n{args.n_train}" if args.n_train else "tfidf_logreg"

train, test = load_splits(n_train=args.n_train)
clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                    LogisticRegression(max_iter=2000, C=5))
clf.fit(train["text"], train["label"])
res = metrics(test["label"], clf.predict(test["text"]))
res.update(name=name, n_train=len(train))
save(name, res)
print(res["accuracy"], res["macro_f1"])
