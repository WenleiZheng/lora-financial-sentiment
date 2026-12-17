"""Evaluate a base model (zero-shot / few-shot) or a base model + LoRA adapter."""
import argparse
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import EVAL_N, MODEL, balanced_shots, device, few_shot_prompt, load_splits, metrics, prompt, save, score_labels

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--model", default=MODEL)
ap.add_argument("--adapter", default=None)
ap.add_argument("--shots", type=int, default=0, help="examples per class (0 = zero-shot)")
ap.add_argument("--n_eval", type=int, default=EVAL_N)
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(device())
if args.adapter:
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()

train, test = load_splits(n_eval=args.n_eval)
if args.shots:
    shots = balanced_shots(train, args.shots)
    prompts = [few_shot_prompt(t, shots) for t in test["text"]]
else:
    prompts = [prompt(t) for t in test["text"]]

t0 = time.time()
preds = score_labels(model, tok, prompts, batch_size=4 if args.shots else 32)
res = metrics(test["label"], preds)
res.update(name=args.name, model=args.model, adapter=args.adapter, shots_per_class=args.shots,
           seconds=round(time.time() - t0, 1))
save(args.name, res)
print(args.name, res["accuracy"], res["macro_f1"], f"{res['seconds']}s")
