#!/bin/sh
# Full experiment pipeline (about 1-1.5 hours on an M3 laptop). Run from the repo root.
# Steps whose result file already exists are skipped, so an interrupted run can be resumed.
set -e
. .venv/bin/activate
cd src
run() { name=$1; shift; [ -f "../results/$name.json" ] || "$@"; }
run tfidf_logreg python baseline_tfidf.py
run zeroshot_base python evaluate.py --name zeroshot_base
run fewshot6_base python evaluate.py --name fewshot6_base --shots 2
for n in 500 1000 2000; do run lora_r16_n$n python train_lora.py --name lora_r16_n$n --n_train $n --epochs 2; done
run lora_r4_n2000 python train_lora.py --name lora_r4_n2000 --n_train 2000 --epochs 2 --rank 4 --alpha 8
