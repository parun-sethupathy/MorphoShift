import pandas as pd
l=pd.read_pickle("work/list_annot.pkl")
m=pd.read_csv("../007_day_group_baseline/split_manifest.csv",usecols=["day_group","role","class"])
role=m.groupby("day_group").role.first()
top=set(m["class"])
f=l[~l.dg_used]
out=["# FRESH_DAYS: Med station-days never used (metadata only)","",
"Run 114, written 6 December 2026. Source: run 007 `split_manifest.csv` and the Zenodo `list_of_images.csv` (ROI, class, station). **No image was decoded and no reserved-test image was opened.** Script: `work/audit.py`, `work/audit2.py`.","",
"## Result","",
f"- The Zenodo list holds {len(l):,} crops on {l.day_group.nunique()} station-days and {l['class'].nunique()} classes. The run 007 manifest uses {len(m):,} crops of the 15 modelled classes on {m.day_group.nunique()} station-days (42 train, 13 development, 17 reserved test). Every manifest day appears in the list, and no day has mixed roles.",
f"- **Fresh days (never in the manifest): {f.day_group.nunique()} days, {len(f)} crops, of which {int(f['class'].isin(top).sum())} belong to the 15 modelled classes.** They cannot serve as a labelled held-out set.",
f"- A further {int((l.dg_used & ~l.ROI.isin(set(pd.read_csv('../007_day_group_baseline/split_manifest.csv',usecols=['ROI']).ROI))).sum()):,} crops sit on already-used days but belong to the other {l['class'].nunique()-15} classes (outside the 15-class label space); they are not fresh days and were never scored.",
"- Conclusion: **no fresh Med days exist for confirmation.** Plan section 4 item 3(i) is empty; the only clean held-out set left is SYKE 2022 (one shot), as already assumed in ordering (b).","",
"## The four unused days","","| Station-day | Crops | Of 15 modelled classes | Classes present (count) |","|---|---|---|---|"]
for dg,g in f.groupby("day_group"):
    c=g["class"].value_counts()
    out.append(f"| {dg} | {len(g)} | {int(g['class'].isin(top).sum())} | "+"; ".join(f"{k} ({v})" for k,v in c.items())+" |")
out+=["","## Used days, for reference","","| Role | Days | Crops of the 15 classes |","|---|---|---|"]
for r,g in m.groupby("role"):
    out.append(f"| {r} | {g.day_group.nunique()} | {len(g):,} |")
out+=["","Per-day, per-class counts of the used days are in the run 007 manifest and are not repeated here.",""]
open("FRESH_DAYS.md","w",encoding="utf-8").write("\n".join(out))
print("\n".join(out))
