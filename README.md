# LoRA fine-tuning of a small LLM for financial tweet sentiment

[![ci](https://github.com/WenleiZheng/lora-financial-sentiment/actions/workflows/ci.yml/badge.svg)](https://github.com/WenleiZheng/lora-financial-sentiment/actions/workflows/ci.yml)

How far does LoRA take a 0.5B instruction model on a narrow task, compared with prompting it and with a bag-of-words
classifier? Task: label a financial news tweet `bearish`, `bullish` or `neutral`.

![Macro-F1 against number of training examples: LoRA stays above TF-IDF trained on the same examples, on all the data, and above every prompting baseline](figures/learning_curve.png)

## In 30 seconds

| | |
|---|---|
| **Problem** | How far does LoRA take a 0.5B model on labelling financial tweets, compared with prompting and a bag-of-words classifier? |
| **Approach** | Qwen2.5-0.5B with LoRA, few-shot prompting and TF-IDF, all scored on the same 1,000 tweets. |
| **Finding** | With 500 labelled examples LoRA reaches macro-F1 0.815, above TF-IDF trained on all 9,543 (0.758). |
| **Limit** | One seed, no hyperparameter search, and the validation split serves as the test set. |

## Results

**Result.** With 500 labelled examples, LoRA reaches macro-F1 0.815; TF-IDF + logistic regression reaches 0.503 on
the same 500 examples and 0.758 on all 9,543. With 2,000 examples LoRA reaches 0.852. Everything ran on one Apple M3
laptop (16 GB). Evaluation is on 1,000 tweets, one seed.

| Model | Accuracy | Macro-F1 | Bearish F1 | Bullish F1 | Neutral F1 |
|---|---|---|---|---|---|
| TF-IDF + logistic regression (9.5K train) | 0.826 | 0.758 | 0.664 | 0.723 | 0.886 |
| TF-IDF + logistic regression (500 train) | 0.691 | 0.503 | 0.287 | 0.403 | 0.820 |
| TF-IDF + logistic regression (1,000 train) | 0.734 | 0.581 | 0.407 | 0.497 | 0.839 |
| TF-IDF + logistic regression (2,000 train) | 0.765 | 0.637 | 0.477 | 0.576 | 0.859 |
| Qwen2.5-0.5B-Instruct, zero-shot | 0.646 | 0.332 | 0.000 | 0.211 | 0.784 |
| Qwen2.5-0.5B-Instruct, 6-shot | 0.693 | 0.454 | 0.335 | 0.217 | 0.809 |
| Qwen2.5-0.5B-Instruct, zero-shot, chat template | 0.542 | 0.320 | 0.000 | 0.235 | 0.726 |
| Qwen2.5-0.5B-Instruct, 6-shot, chat template | 0.751 | 0.693 | 0.625 | 0.635 | 0.820 |
| LoRA r=16, 500 train examples | 0.848 | 0.815 | 0.776 | 0.785 | 0.886 |
| LoRA r=16, 1,000 train examples | 0.863 | 0.825 | 0.774 | 0.800 | 0.902 |
| **LoRA r=16, 2,000 train examples** | **0.885** | **0.852** | 0.815 | 0.824 | 0.917 |
| LoRA r=4, 2,000 train examples | 0.871 | 0.837 | 0.783 | 0.820 | 0.906 |

![Confusion matrices](figures/confusion_matrices.png)

## What the results show

- **How the model is prompted changes the baseline a lot.** 6-shot goes from macro-F1 0.454 with a plain completion
  prompt to 0.693 with the model's chat template. The chat rows were added after the first results, because the plain
  prompt alone understated what prompting can do. LoRA is still ahead.
- **Zero-shot does not work in either format.** The model never predicts `bearish`.
- **The gain over TF-IDF is largest when labels are few**, and it is concentrated in the two minority classes.
- **Rank 4 vs rank 16:** 1.4 points of accuracy, within the noise of this evaluation. Rank 4 trains a quarter of the
  parameters (2.2M against 8.8M).

## How it works

- Data: [`zeroshot/twitter-financial-news-sentiment`](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment)
  (9,543 train, 2,388 validation). The evaluation set is a fixed random sample of 1,000 validation tweets (seed 42).
- Model: `Qwen/Qwen2.5-0.5B-Instruct` in bfloat16.
- LoRA (PEFT): adapters on all attention and MLP projections, alpha = 2 x rank, dropout 0.05, 2 epochs, learning rate
  2e-4, batch 16, AdamW with linear warm-up and decay. Rank 16 trains 1.75% of the parameters.
- Loss: cross-entropy on the answer tokens only; the prompt is masked.
- Prediction: only the first token of each label word is scored, not the whole word, so no free text is parsed. On the
  plain prompt these tokens are ` bear`, ` bullish` and ` neutral`. The chat-template rows add up the first tokens of
  the lower-case and capitalised spellings (`bear`/`Bear`, `bull`/`B`, `neutral`/`Neutral`). The LoRA models are
  trained and evaluated on the plain completion prompt.

## Run it

Python 3.10 or later (run with 3.12). The first run downloads the model and data from Hugging Face.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt pytest ruff
pytest -q                        # code and result-consistency tests, no model download
cd src
python baseline_tfidf.py         # all training data; add --n_train 500 for the same subset as LoRA
python check_overlap.py          # train/evaluation duplicate count
python evaluate.py --name zeroshot_base
python train_lora.py --name my_run --n_train 500
python report.py                 # results table and figures
```

`./run_all.sh` (from the root) runs every experiment whose result file is missing, roughly 1-2 hours on an M3 in total.
The LoRA results here are from the original runs; the TF-IDF and chat-template rows were run later, and TF-IDF (all
data) and plain zero-shot were re-run and matched. Last run with torch 2.16, transformers 5.27, peft 0.22.

## Design decisions

- **TF-IDF also gets the same training subsets as LoRA**, so the comparison holds at equal label budget.
- **Prompting is given a second chance** with the chat template, because the plain prompt understated it.
- **Labels are scored by their first token, not generated**, so there is no free text to parse.
- **A test ties the README table to the JSON result files**, so a stale number fails CI.

## Limitations

- One run per setting, one seed. On 1,000 tweets the standard error of accuracy is about 1 point.
- The dataset has near-duplicates across its splits. Ignoring case and links, 10 of the 1,000 evaluation tweets also
  appear in the 2,000 training examples, and 19 in the full training set. They were not removed.
- The validation split serves as the test set. Rank 4 and rank 16 were both compared on it.
- No hyperparameter search, for LoRA or for TF-IDF.
- One small model and one domain. LoRA was run with at most 2,000 examples.
- Training times are not reported: the laptop was loaded by other work during the runs.
