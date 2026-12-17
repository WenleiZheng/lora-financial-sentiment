# LoRA fine-tuning of a small LLM for financial tweet sentiment

![ci](https://github.com/WenleiZheng/lora-financial-sentiment/actions/workflows/ci.yml/badge.svg)

End-to-end fine-tuning project: data, prompt format, parameter-efficient training (LoRA with Hugging Face PEFT and PyTorch), evaluation against prompting and classical baselines, and a learning curve. Everything runs on a single Apple M3 laptop (16 GB).

## Question

How far does LoRA fine-tuning take a 0.5B-parameter instruction model on a domain task compared with prompting it, and compared with a classical bag-of-words classifier trained on the full training set?

## Setup

- **Task:** classify a financial news tweet as `bearish`, `bullish` or `neutral` ([`zeroshot/twitter-financial-news-sentiment`](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment): 9,543 train, 2,388 validation).
- **Model:** `Qwen/Qwen2.5-0.5B-Instruct`, loaded in bfloat16.
- **LoRA:** adapters on all attention and MLP projections (`q,k,v,o,gate,up,down`), alpha = 2 x rank, dropout 0.05, 2 epochs, learning rate 2e-4, batch 16, AdamW with linear warm-up and decay. Rank 16 trains 8.8M parameters (1.75% of the model).
- **Loss:** cross-entropy on the answer tokens only (the label word and end-of-sequence); the prompt is masked. Logits are computed only for the last positions to save memory.
- **Prediction:** compare the next-token logits of the three label words. This makes every method (zero-shot, few-shot, fine-tuned) comparable without parsing free text.
- **Evaluation:** one fixed random sample of 1,000 tweets from the validation split, the same for every row below. Seed 42.

## Results

| Model | Accuracy | Macro-F1 | Bearish F1 | Bullish F1 | Neutral F1 |
|---|---|---|---|---|---|
| TF-IDF + logistic regression (all 9.5K train examples) | 0.826 | 0.758 | 0.664 | 0.723 | 0.886 |
| Qwen2.5-0.5B-Instruct, zero-shot | 0.646 | 0.332 | 0.000 | 0.211 | 0.784 |
| Qwen2.5-0.5B-Instruct, 6-shot (2 per class) | 0.693 | 0.454 | 0.335 | 0.217 | 0.809 |
| LoRA r=16, 500 train examples | 0.848 | 0.815 | 0.776 | 0.785 | 0.886 |
| LoRA r=16, 1,000 train examples | 0.863 | 0.825 | 0.774 | 0.800 | 0.902 |
| **LoRA r=16, 2,000 train examples** | **0.885** | **0.852** | 0.815 | 0.824 | 0.917 |
| LoRA r=4, 2,000 train examples | 0.871 | 0.837 | 0.783 | 0.820 | 0.906 |

![Learning curve](figures/learning_curve.png)
![Confusion matrices](figures/confusion_matrices.png)

## What the results show

- **Prompting alone fails on this task.** The zero-shot model predicts `neutral` for almost every tweet (it never outputs `bearish`: bearish F1 = 0.000, see the confusion matrix). Six in-context examples help (macro-F1 0.33 to 0.45) but stay far from usable.
- **A few hundred labelled examples are enough to change that.** With 500 training examples LoRA already beats the TF-IDF model that saw 19 times more data (macro-F1 0.815 vs 0.758), and it keeps improving with more data (0.852 at 2,000).
- **The gain is concentrated in the minority classes.** Bearish F1 goes from 0.000 (zero-shot) to 0.815; neutral, the majority class, was already well handled.
- **Rank 4 vs rank 16:** rank 16 is 1.4 points better in accuracy, which is within the noise of a 1,000-tweet evaluation (see below), so I do not claim rank matters here. Rank 4 trains 4 times fewer parameters (2.2M) and its adapter is 8 MB instead of 34 MB.

## Limitations (read before quoting the numbers)

- **Single run per setting, one seed.** No confidence intervals were computed across seeds. With 1,000 evaluation tweets, the binomial standard error on accuracy is about 1 point, so differences under roughly 2 points should not be read as real.
- **Small evaluation sample.** I used 1,000 of the 2,388 validation tweets so the full set of experiments fits a laptop budget. The validation split of this dataset serves as the held-out test set; no model selection was done on it except the rank 4 vs 16 comparison reported above.
- **Different training budgets.** TF-IDF uses all 9,543 training examples; LoRA uses at most 2,000.
- **No hyperparameter search.** Learning rate, epochs and batch size were set once; results could improve or change with tuning.
- **Small model, one domain.** Conclusions apply to a 0.5B model on tweet-length financial sentiment, not to larger models or to other tasks.
- **Training times are not reported.** The laptop was heavily loaded by other applications during the runs, so wall-clock times were not comparable between runs.

## Reproduce

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pytest -q             # 14 checks on the code and on the committed results, no model download
./run_all.sh          # baselines + all LoRA runs, roughly 1-2 hours on an M3
cd src && python report.py   # rebuilds results/results_table.md and figures/
```

Single run example:

```bash
cd src
python train_lora.py --name my_run --n_train 2000 --rank 16 --alpha 32 --epochs 2
python evaluate.py --name my_zero_shot            # base model, zero-shot
python evaluate.py --name my_fewshot --shots 2    # base model, 6-shot
```

## Layout

```
src/common.py          data loading, prompt format, label-logit scoring, metrics
src/train_lora.py      LoRA training + evaluation of the merged model
src/evaluate.py        zero-shot / few-shot / adapter evaluation
src/baseline_tfidf.py  classical baseline
src/report.py          results table and figures
results/               one JSON per run (metrics, confusion matrix, loss log)
tests/                 prompt format, label scoring (fake model), metrics, and consistency of results with the README
```

Trained adapters are written to `adapters/` and not versioned (34 MB each at rank 16).
