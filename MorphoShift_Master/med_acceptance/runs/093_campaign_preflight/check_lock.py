import csv, hashlib, json, sys
from pathlib import Path

root = Path(sys.argv[1])
master = root / "MorphoShift_Master"
runs = master / "med_acceptance" / "runs"
lock = json.loads((root / "research/MORPHOSHIFT_RESEARCH_LOCK.json").read_text())


def h(p, algo):
    d = hashlib.new(algo)
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            d.update(b)
    return d.hexdigest()


results = {"lock_sha256": {}, "source_md5": {}, "bundle_sha256": {}}
ok = True
for rel, exp in lock["frozen_sha256"].items():
    m = h(root / rel, "sha256") == exp; ok &= m; results["lock_sha256"][rel] = m
for rel, exp in lock["verified_med_source_md5"].items():
    m = h(root / rel, "md5") == exp; ok &= m; results["source_md5"][rel] = m
bundle = json.loads((runs / "090_prelock/bundle.json").read_text())
for rel, exp in bundle["files"].items():
    m = h(master / rel, "sha256") == exp; ok &= m; results["bundle_sha256"][rel] = m

# Split roles and group disjointness
rows = list(csv.DictReader(open(runs / "007_day_group_baseline/split_manifest.csv", newline="")))
roles = {}
for r in rows:
    roles.setdefault(r["role"], {"rois": set(), "days": set(), "classes": set()})
    roles[r["role"]]["rois"].add(r["ROI"]); roles[r["role"]]["days"].add(r["day_group"]); roles[r["role"]]["classes"].add(r["class"])
split = {k: {"crops": len(v["rois"]), "days": len(v["days"]), "classes": len(v["classes"])} for k, v in roles.items()}
names = list(roles)
overlap = {f"{a}&{b}": len(roles[a]["days"] & roles[b]["days"]) for i, a in enumerate(names) for b in names[i + 1:]}
results["split"] = split; results["day_overlap"] = overlap
results["unique_roi"] = len(rows) == len({r["ROI"] for r in rows})
ok &= results["unique_roi"] and not any(overlap.values())

# Reserve leak scan: any reserved ROI present in any stored prediction CSV?
reserved = roles["reserved_test"]["rois"]
hits = {}
for p in runs.rglob("*.csv"):
    if p.name == "split_manifest.csv" and p.parent.name == "007_day_group_baseline":
        continue
    if "predict" not in p.name.lower() and "score" not in p.name.lower():
        continue
    try:
        with open(p, newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or "ROI" not in reader.fieldnames:
                continue
            n = sum(1 for r in reader if r["ROI"] in reserved)
    except Exception as e:
        hits[str(p.relative_to(runs))] = f"unreadable: {e}"; continue
    if n:
        hits[str(p.relative_to(runs))] = n
results["reserved_rois_in_prediction_files"] = hits
results["lock_flags"] = {"med": lock["med_reserved_test_scored"], "da_flowcam": lock["da_flowcam_reserved_test_scored"]}
results["all_ok"] = bool(ok and not hits)
print(json.dumps(results, indent=1))
