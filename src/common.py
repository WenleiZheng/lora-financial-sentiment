"""Shared data loading, prompt format and label-scoring evaluation."""
import json
import random
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

DATASET = "zeroshot/twitter-financial-news-sentiment"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
LABELS = ["bearish", "bullish", "neutral"]  # dataset ids 0, 1, 2
INSTRUCTION = ("Classify the sentiment of this financial news tweet "
               "as bearish, bullish or neutral.")
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
# result file -> row label, in table order
ROWS = [("tfidf_logreg", "TF-IDF + logistic regression (9.5K train)"),
        ("tfidf_n500", "TF-IDF + logistic regression (500 train)"),
        ("tfidf_n1000", "TF-IDF + logistic regression (1,000 train)"),
        ("tfidf_n2000", "TF-IDF + logistic regression (2,000 train)"),
        ("zeroshot_base", "Qwen2.5-0.5B-Instruct, zero-shot"),
        ("fewshot6_base", "Qwen2.5-0.5B-Instruct, 6-shot"),
        ("zeroshot_chat", "Qwen2.5-0.5B-Instruct, zero-shot, chat template"),
        ("fewshot6_chat", "Qwen2.5-0.5B-Instruct, 6-shot, chat template"),
        ("lora_r16_n500", "LoRA r=16, 500 train examples"),
        ("lora_r16_n1000", "LoRA r=16, 1,000 train examples"),
        ("lora_r16_n2000", "LoRA r=16, 2,000 train examples"),
        ("lora_r4_n2000", "LoRA r=4, 2,000 train examples")]
SEED = 42
EVAL_N = 1000  # fixed random sample of the validation split used for every evaluation (laptop budget)


def device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_splits(n_train=None, n_eval=EVAL_N, seed=SEED):
    """Train split and the official validation split used as the held-out test set."""
    ds = load_dataset(DATASET)
    train, test = ds["train"].shuffle(seed=seed), ds["validation"]
    if n_train:
        train = train.select(range(min(n_train, len(train))))
    if n_eval:
        test = test.shuffle(seed=seed).select(range(min(n_eval, len(test))))
    return train, test


def prompt(text):
    return f"{INSTRUCTION}\n\nTweet: {text}\nSentiment:"


def few_shot_prompt(text, shots):
    parts = [INSTRUCTION, ""]
    for s in shots:
        parts.append(f"Tweet: {s['text']}\nSentiment: {LABELS[s['label']]}\n")
    parts.append(f"Tweet: {text}\nSentiment:")
    return "\n".join(parts)


def balanced_shots(train, k_per_class=2, seed=SEED):
    rng = random.Random(seed)
    shots = []
    for lab in range(3):
        idx = [i for i, y in enumerate(train["label"]) if y == lab]
        shots += [train[i] for i in rng.sample(idx, k_per_class)]
    rng.shuffle(shots)
    return shots


def label_token_ids(tok):
    ids = [tok.encode(" " + name, add_special_tokens=False)[0] for name in LABELS]
    assert len(set(ids)) == 3, f"label first tokens collide: {ids}"
    return ids


@torch.no_grad()
def score_labels(model, tok, prompts, batch_size=16, max_len=512):
    """Predict by comparing next-token logits of the three label words."""
    ids = label_token_ids(tok)
    tok.padding_side = "left"
    model.eval()
    preds = []
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True,
                  truncation=True, max_length=max_len).to(model.device)
        logits = model(**enc, logits_to_keep=1).logits[:, -1, :][:, ids]  # only last position: avoids a full-vocab projection per token
        preds += logits.argmax(-1).tolist()
    return preds


def metrics(y_true, y_pred):
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
        "per_class_f1": dict(zip(LABELS, np.round(f1_score(y_true, y_pred, average=None), 4).tolist())),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "n": len(y_true),
    }


def save(name, payload):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(payload, indent=2))
