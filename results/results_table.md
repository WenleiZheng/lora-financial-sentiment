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
| LoRA r=16, 2,000 train examples | 0.885 | 0.852 | 0.815 | 0.824 | 0.917 |
| LoRA r=4, 2,000 train examples | 0.871 | 0.837 | 0.783 | 0.820 | 0.906 |
