"""Classical reference: TF-IDF + logistic regression on the same split."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from common import load_splits, metrics, save

train, test = load_splits()
clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                    LogisticRegression(max_iter=2000, C=5))
clf.fit(train["text"], train["label"])
res = metrics(test["label"], clf.predict(test["text"]))
res.update(name="tfidf_logreg", n_train=len(train))
save("tfidf_logreg", res)
print(res["accuracy"], res["macro_f1"])
