"""LoRA fine-tuning of a small causal LM on financial tweet sentiment (loss on label tokens only)."""
import argparse
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

from common import EVAL_N, LABELS, MODEL, ROOT, SEED, device, load_splits, metrics, prompt, save, score_labels

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--model", default=MODEL)
ap.add_argument("--n_train", type=int, default=None)
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--alpha", type=int, default=32)
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--n_eval", type=int, default=EVAL_N)
args = ap.parse_args()

torch.manual_seed(SEED); random.seed(SEED)
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(device())
cfg = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05, task_type="CAUSAL_LM",
                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, cfg)
trainable, total = model.get_nb_trainable_parameters()
print(f"trainable params: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

train, test = load_splits(n_train=args.n_train, n_eval=args.n_eval)


def encode(ex):
    p = tok(prompt(ex["text"]), add_special_tokens=False)["input_ids"]
    a = tok(" " + LABELS[ex["label"]], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    return {"input_ids": p + a, "labels": [-100] * len(p) + a}


KEEP = 6  # answer (label word + EOS) is at most a few tokens; only these positions get logits


def collate(batch):
    """Left-pad so the answer tokens are always the last positions of every row."""
    L = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), L), tok.pad_token_id); lab = torch.full((len(batch), L), -100)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        ids[i, L - n:] = torch.tensor(b["input_ids"]); lab[i, L - n:] = torch.tensor(b["labels"]); att[i, L - n:] = 1
    return {"input_ids": ids, "labels": lab, "attention_mask": att}


data = [encode(ex) for ex in train]
loader = DataLoader(data, batch_size=args.batch, shuffle=True, collate_fn=collate)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
steps = len(loader) * args.epochs
sched = get_linear_schedule_with_warmup(opt, int(0.05 * steps), steps)

t0, step, log = time.time(), 0, []
model.train()
for ep in range(args.epochs):
    for batch in loader:
        batch = {k: v.to(model.device) for k, v in batch.items()}
        labels = batch.pop("labels")
        logits = model(**batch, logits_to_keep=KEEP).logits.float()  # (B, KEEP, V)
        shift_logits, shift_labels = logits[:, :-1], labels[:, -KEEP + 1:]
        # position t predicts token t+1: logits at positions L-KEEP..L-2 predict labels at L-KEEP+1..L-1
        loss = torch.nn.functional.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)),
                                                 shift_labels.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad()
        step += 1
        if step % 20 == 0:
            log.append({"step": step, "loss": round(loss.item(), 4)})
            print(f"epoch {ep+1} step {step}/{steps} loss {loss.item():.4f} ({time.time()-t0:.0f}s)", flush=True)
train_seconds = round(time.time() - t0, 1)

out = ROOT / "adapters" / args.name
model.save_pretrained(out)

tok.padding_side = "left"
model = model.merge_and_unload()
preds = score_labels(model, tok, [prompt(t) for t in test["text"]], batch_size=32)
res = metrics(test["label"], preds)
res.update(name=args.name, model=args.model, adapter=str(out.relative_to(ROOT)), rank=args.rank,
           alpha=args.alpha, epochs=args.epochs, lr=args.lr, n_train=len(train), trainable_params=trainable,
           train_seconds=train_seconds, loss_log=log)
save(args.name, res)
print(args.name, "acc", res["accuracy"], "macro_f1", res["macro_f1"])
