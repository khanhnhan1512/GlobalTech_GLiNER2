"""Join per-label TRAIN sample count with per-label eval F1 from a run's
phase_qwen_results.json, sorted by sample count — reveals the "how many samples
does a label need to score well" knee empirically, on THIS dataset.

Usage:
  python scripts/label_samples_vs_f1.py \
      --train data/train/train_final_85.jsonl \
      --results output/runs/open_cross_cn_vn_v1/phase_qwen_results.json
"""
import json, argparse
from collections import Counter

ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True)
ap.add_argument("--results", required=True)
args = ap.parse_args()

# per-label train counts
cnt = Counter(); total = 0
with open(args.train, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        total += 1
        for k in json.loads(line).get("output", {}).get("entities", {}).keys():
            cnt[k.upper()] += 1

# per-label F1 from the best threshold result
res = json.load(open(args.results, encoding="utf-8"))
best = res.get("best_result") or res.get("all_threshold_results", [{}])[0]
per = {p["entity_type"].upper(): p for p in best.get("per_type", [])}

rows = []
for lab, p in per.items():
    rows.append((cnt.get(lab, 0), lab, p.get("f1", 0.0),
                 p.get("tp", 0), p.get("fp", 0), p.get("fn", 0)))
rows.sort(reverse=True)

print(f"{'train_n':>8}  {'F1':>5}  {'tp':>5} {'fp':>5} {'fn':>5}  label")
print("-" * 60)
for n, lab, f1, tp, fp, fn in rows:
    print(f"{n:>8,}  {f1:>5.2f}  {tp:>5} {fp:>5} {fn:>5}  {lab}")

# knee: F1 grouped by train-count bucket
print("\n=== avg F1 by train-sample bucket ===")
buckets = [(0,200),(200,500),(500,1000),(1000,2000),(2000,5000),(5000,10000),(10000,10**9)]
for lo, hi in buckets:
    g = [f1 for n,_,f1,*_ in rows if lo <= n < hi]
    if g:
        print(f"  {lo:>6,}–{hi if hi<10**9 else 'inf':<7}: avg F1 = {sum(g)/len(g):.2f}  (n_labels={len(g)})")
print(f"\nmicro_f1={best.get('micro_f1')}  macro_f1={best.get('macro_f1')}  total_train={total:,}")
