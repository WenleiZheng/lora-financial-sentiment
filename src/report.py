"""Build the results table (markdown) and figures from results/*.json."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import LABELS, RESULTS, ROOT

R = {p.stem: json.loads(p.read_text()) for p in RESULTS.glob("*.json")}
order = [("tfidf_logreg", "TF-IDF + logistic regression (9.5K train)"),
         ("zeroshot_base", "Qwen2.5-0.5B-Instruct, zero-shot"),
         ("fewshot6_base", "Qwen2.5-0.5B-Instruct, 6-shot"),
         ("lora_r16_n500", "LoRA r=16, 500 train examples"),
         ("lora_r16_n1000", "LoRA r=16, 1,000 train examples"),
         ("lora_r16_n2000", "LoRA r=16, 2,000 train examples"),
         ("lora_r4_n2000", "LoRA r=4, 2,000 train examples")]
rows = ["| Model | Accuracy | Macro-F1 | Bearish F1 | Bullish F1 | Neutral F1 |", "|---|---|---|---|---|---|"]
for k, label in order:
    if k in R:
        r = R[k]; f = r["per_class_f1"]
        rows.append(f"| {label} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} | {f['bearish']:.3f} | {f['bullish']:.3f} | {f['neutral']:.3f} |")
(ROOT / "results" / "results_table.md").write_text("\n".join(rows) + "\n")
print("\n".join(rows))

# Figure 1: learning curve
ns = [(500, "lora_r16_n500"), (1000, "lora_r16_n1000"), (2000, "lora_r16_n2000")]
ns = [(n, k) for n, k in ns if k in R]
if ns:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([n for n, _ in ns], [R[k]["macro_f1"] for _, k in ns], "o-", label="LoRA r=16")
    for key, style, lab in [("zeroshot_base", "r--", "zero-shot"), ("fewshot6_base", "m--", "6-shot"),
                            ("tfidf_logreg", "g--", "TF-IDF + LR")]:
        if key in R: ax.axhline(R[key]["macro_f1"], ls=style[1:], color=style[0], label=lab)
    ax.set_xscale("log"); ax.set_xlabel("training examples"); ax.set_ylabel("macro-F1 (1,000 held-out tweets)")
    ax.set_title("LoRA fine-tuning learning curve"); ax.legend(); fig.tight_layout()
    fig.savefig(ROOT / "figures" / "learning_curve.png", dpi=150)

# Figure 2: confusion matrices
keys = [k for k in ("zeroshot_base", "lora_r16_n2000") if k in R]
if keys:
    fig, axes = plt.subplots(1, len(keys), figsize=(4.5 * len(keys), 4))
    axes = [axes] if len(keys) == 1 else axes
    for ax, k in zip(axes, keys):
        cm = R[k]["confusion_matrix"]; ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(3), LABELS); ax.set_yticks(range(3), LABELS)
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(k)
        for i in range(3):
            for j in range(3): ax.text(j, i, cm[i][j], ha="center", va="center")
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "confusion_matrices.png", dpi=150)
