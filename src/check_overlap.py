"""Count evaluation tweets that also appear in the training data, ignoring case, links and spacing."""
import re

from common import load_splits


def normalise(text):
    return " ".join(re.sub(r"https?://\S+", "", text.lower()).split())


def overlap(train_texts, test_texts):
    seen = {normalise(t) for t in train_texts}
    return sum(normalise(t) in seen for t in test_texts)


if __name__ == "__main__":
    for n in (500, 1000, 2000, None):
        train, test = load_splits(n_train=n)
        print(f"{len(train)} training tweets: {overlap(train['text'], test['text'])} of {len(test)} evaluation tweets also in training")
