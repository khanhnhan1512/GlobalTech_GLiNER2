"""Merge rich-description file into labels_dictionary CSV.

For each label appearing in the rich_desc JSONL, collect all per-example
descriptions, pick the most common one (mode), and OVERWRITE the entry in the
CSV.  Labels NOT in the JSONL are kept unchanged.  Labels in the JSONL but NOT
in the CSV are APPENDED.

Output: data/train/labels_dictionary_rich_desc.csv  (new file, original untouched)

Usage:
    python scripts/merge_rich_desc_csv.py \
        --rich-desc data/train/train_final_85_rich_desc.jsonl \
        --csv       data/train/labels_dictionary_1k.csv \
        --out       data/train/labels_dictionary_rich_desc.csv
"""
import json, csv, argparse, sys
from collections import Counter
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ap = argparse.ArgumentParser()
ap.add_argument("--rich-desc", default="data/train/train_final_85_rich_desc.jsonl")
ap.add_argument("--csv",       default="data/train/labels_dictionary_1k.csv")
ap.add_argument("--out",       default="data/train/labels_dictionary_rich_desc.csv")
args = ap.parse_args()

# Step 1: collect descriptions per label from rich_desc file
label_desc_counts = {}   # label -> Counter(desc -> count)
with open(args.rich_desc, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        for lab, desc in obj.get("output", {}).get("entity_descriptions", {}).items():
            lab = lab.upper()
            desc = desc.strip()
            if not desc or "Vietnamese Type" in desc:   # skip placeholders
                continue
            if lab not in label_desc_counts:
                label_desc_counts[lab] = Counter()
            label_desc_counts[lab][desc] += 1

# Pick the most common description per label
rich_desc = {lab: ctr.most_common(1)[0][0] for lab, ctr in label_desc_counts.items()}
print(f"Rich-desc file: {len(rich_desc)} labels with meaningful descriptions")

# Step 2: load existing CSV
csv_rows = []
csv_labels_seen = set()
with open(args.csv, encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    for row in reader:
        lab = row["label"].strip().upper()
        csv_labels_seen.add(lab)
        if lab in rich_desc:
            old = row["description"]
            row["description"] = rich_desc[lab]
            if old != rich_desc[lab]:
                print(f"  UPDATED {lab}")
                print(f"    old: {old[:80]}")
                print(f"    new: {rich_desc[lab][:80]}")
        csv_rows.append(row)

# Step 3: append labels in rich_desc but NOT in CSV
appended = 0
for lab, desc in sorted(rich_desc.items()):
    if lab not in csv_labels_seen:
        csv_rows.append({"label": lab, "description": desc})
        print(f"  APPENDED {lab}: {desc[:80]}")
        appended += 1

# Step 4: write output
with open(args.out, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["label", "description"])
    writer.writeheader()
    writer.writerows(csv_rows)

print(f"\nDone: {len(csv_rows)} labels written to {args.out}")
print(f"  Updated: {sum(1 for l in rich_desc if l in csv_labels_seen)} existing labels")
print(f"  Appended: {appended} new labels")
