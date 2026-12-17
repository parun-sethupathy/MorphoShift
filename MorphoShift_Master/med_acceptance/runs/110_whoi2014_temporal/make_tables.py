"""Per-class counts for the amendment (names only). python -I -B make_tables.py"""
import sys, json, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run as R
st = R.jread(R.WORK/"cohort_stats.json"); pool = R.train_pool(2000); pool1 = R.train_pool(1000)
pc = pool.folder.value_counts(); te = st["test_counts_after_dedup"]; tr = st["train_counts_after_dedup"]
L = ["| class | train after dedup | train pool (cap 2,000) | 2014 test |", "|---|---:|---:|---:|"]
for c in st["eligible_classes"]: L.append(f"| {c} | {tr[c]:,} | {pc[c]:,} | {te[c]:,} |")
L.append(f"| **total** | {sum(tr[c] for c in st['eligible_classes']):,} | {len(pool):,} | {sum(te[c] for c in st['eligible_classes']):,} |")
open("amendment_class_table.md","w").write("\n".join(L))
un = "\n".join(f"| {c} | {n:,} |" for c,n in st["unseen_test_folders"].items())
open("amendment_unseen_table.md","w").write("| folder | 2014 images |\n|---|---:|\n"+un)
print(len(pool), len(pool1), sum(st["unseen_test_folders"].values()), len(st["unseen_test_folders"]))
