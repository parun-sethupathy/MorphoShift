"""Member-list survey of the two local WHOI zips. Reads zip directory only; no image is decoded or extracted.
Usage: python -I survey_members.py <project_dir> <out_dir>"""
import sys, zipfile, re, csv, collections, pathlib
proj = pathlib.Path(sys.argv[1]); out = pathlib.Path(sys.argv[2])
zips = {"zip2014": proj/"external_data/WHOI_Kaggle_2014/whoi_plankton_2014_kaggle.zip",
        "zipall": proj/"external_data/WHOI_Kaggle_all/whoi_plankton_kaggle_v2.zip"}
pat = re.compile(r"(IFCB\d+)_(\d{4})_(\d{3})_(\d{6})_(\d+)\.png$", re.I)
rows = []; skipped = collections.Counter(); topdirs = collections.Counter()
for tag, p in zips.items():
    with zipfile.ZipFile(p) as z:
        for i in z.infolist():
            if i.is_dir(): continue
            parts = i.filename.replace("\\","/").split("/")
            m = pat.search(parts[-1])
            if not m: skipped[(tag, parts[-1][-20:])] += 1; continue
            rows.append((tag, parts[-2], m.group(1), int(m.group(2)), f"{m.group(1)}_{m.group(2)}_{m.group(3)}_{m.group(4)}", parts[-1], i.file_size))
            topdirs[(tag, parts[0])] += 1
with open(out/"members_summary.csv", "w", newline="") as f:
    c = collections.Counter((r[0], r[1], r[2], r[3]) for r in rows)
    w = csv.writer(f); w.writerow(["zip","class","instrument","year","n"])
    for k in sorted(c): w.writerow([*k, c[k]])
# bins per (zip, class, year)
bins = collections.defaultdict(set)
for r in rows: bins[(r[0], r[1], r[3])].add(r[4])
with open(out/"members_bins.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["zip","class","year","n_bins"])
    for k in sorted(bins): w.writerow([*k, len(bins[k])])
# duplicate file names across classes / across zips
names = collections.defaultdict(set)
for r in rows: names[r[5]].add((r[0], r[1]))
multi = {n: s for n, s in names.items() if len({c for _, c in s}) > 1}
print("members", len(rows), "skipped", dict(skipped), "topdirs", dict(topdirs))
print("names appearing in >1 class folder:", len(multi))
for n in list(multi)[:10]: print(" ", n, sorted(multi[n]))
both = [n for n, s in names.items() if {t for t,_ in s} == {"zip2014","zipall"}]
print("file names in both zips:", len(both))
