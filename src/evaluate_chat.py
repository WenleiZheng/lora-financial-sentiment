"""Base model through its chat template, to check that the prompting baseline is not held back by the raw prompt.

Added after the first results. Same evaluation sample and, for 6-shot, the same examples as evaluate.py.
"""
import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import INSTRUCTION, LABELS, MODEL, balanced_shots, device, load_splits, metrics, save


def chat_messages(text, shots=()):
    def ask(t):
        return {"role": "user", "content": f"{INSTRUCTION} Answer with one word.\n\nTweet: {t}"}

    messages = []
    for s in shots:
        messages += [ask(s["text"]), {"role": "assistant", "content": LABELS[s["label"]]}]
    return messages + [ask(text)]


def first_token_ids(tok):
    """For each label, the first tokens of its lower-case and capitalised spellings."""
    ids = [sorted({tok.encode(w, add_special_tokens=False)[0] for w in (name, name.capitalize())}) for name in LABELS]
    flat = [i for group in ids for i in group]
    assert len(flat) == len(set(flat)), f"label first tokens collide: {ids}"
    return ids


@torch.no_grad()
def score_chat(model, tok, prompts, batch_size=16):
    """Pick the label with the highest total next-token probability over its spellings."""
    groups = first_token_ids(tok)
    tok.padding_side = "left"
    model.eval()
    preds = []
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        logits = model(**enc, logits_to_keep=1).logits[:, -1, :].float()
        probs = logits.softmax(-1)
        preds += torch.stack([probs[:, g].sum(-1) for g in groups], dim=1).argmax(-1).tolist()
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--shots", type=int, default=0, help="examples per class (0 = zero-shot)")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(device())
    train, test = load_splits()
    shots = balanced_shots(train, args.shots) if args.shots else []
    prompts = [tok.apply_chat_template(chat_messages(t, shots), tokenize=False, add_generation_prompt=True) for t in test["text"]]
    res = metrics(test["label"], score_chat(model, tok, prompts, batch_size=4 if shots else 32))
    res.update(name=args.name, model=MODEL, shots_per_class=args.shots, chat_template=True)
    save(args.name, res)
    print(args.name, res["accuracy"], res["macro_f1"])


if __name__ == "__main__":
    main()
