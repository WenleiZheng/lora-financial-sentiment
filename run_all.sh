#!/bin/sh
# Full experiment pipeline (roughly 1-2 hours on an M3 laptop). Run from the repo root.
# Steps whose result file already exists are skipped, so an interrupted run can be resumed.
set -e
. .venv/bin/activate
cd src
run() { name=$1; shift; [ -f "../results/$name.json" ] || "$@"; }
run tfidf_logreg python baseline_tfidf.py
for n in 500 1000 2000; do run tfidf_n$n python baseline_tfidf.py --n_train $n; done
run zeroshot_base python evaluate.py --name zeroshot_base
run fewshot6_base python evaluate.py --name fewshot6_base --shots 2
run zeroshot_chat python evaluate_chat.py --name zeroshot_chat
run fewshot6_chat python evaluate_chat.py --name fewshot6_chat --shots 2
for n in 500 1000 2000; do run lora_r16_n$n python train_lora.py --name lora_r16_n$n --n_train $n --epochs 2; done
run lora_r4_n2000 python train_lora.py --name lora_r4_n2000 --n_train 2000 --epochs 2 --rank 4 --alpha 8
