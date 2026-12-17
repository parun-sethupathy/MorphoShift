"""Run 112 manifest: file lists, MD5 of all bytes, duplicate counts. No image is decoded (bytes only)."""
import hashlib, json, zipfile, sys
from pathlib import Path
import pandas as pd
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
Z = {"s2": ROOT / "external_data/WHOI22/lom320075204-sup-0002.zip", "s3": ROOT / "external_data/WHOI22/lom320075204-sup-0003.zip"}
rows = []
for k, p in Z.items():
    with zipfile.ZipFile(p) as z:
        for i in z.infolist():
            if i.is_dir():
                continue
            parts = i.filename.split("/")
            try:
                md5, bad = hashlib.md5(z.read(i)).hexdigest(), ""
            except zipfile.BadZipFile as e:  # CRC failure: recorded, dropped later
                md5, bad = "", str(e)
            rows.append({"zip": k, "member": i.filename, "cls": parts[-2], "file": parts[-1], "md5": md5, "bad": bad})
df = pd.DataFrame(rows).fillna("")
badrows = df[df.bad != ""]
df["year"] = df.file.str[:4]
df.to_csv(OUT / "work/members.csv", index=False)
print("zip sha256", {k: __import__("hashlib").sha256(open(p, "rb").read()).hexdigest() for k, p in Z.items()})
st = {"bad_crc_members": badrows[["zip", "member", "bad"]].values.tolist(), "n": df.groupby("zip").size().to_dict(), "classes": sorted(df.cls.unique()), "n_classes": int(df.cls.nunique()),
      "per_class_per_zip_min_max": [int(df.groupby(["zip", "cls"]).size().min()), int(df.groupby(["zip", "cls"]).size().max())],
      "odd_file_names": df[~df.file.str.match(r"^\d{4}_\d{3}_\d{6}_\d+\.tif$")].file.tolist()}
for k in Z:
    d = df[(df.zip == k) & (df.bad == "")]
    g = d[d.duplicated("md5", keep=False)]
    st[f"{k}_dup_groups"] = int(g.md5.nunique()); st[f"{k}_dup_rows"] = int(len(g))
    st[f"{k}_dup_conflicting_label_groups"] = int((g.groupby("md5").cls.nunique() > 1).sum())
df = df[df.bad == ""]
a, b = df[df.zip == "s2"], df[df.zip == "s3"]
st["md5_shared_across_zips"] = int(len(set(a.md5) & set(b.md5)))
sh = df[df.md5.isin(set(a.md5) & set(b.md5))]
st["shared_conflicting_label_md5"] = int((sh.groupby("md5").cls.nunique() > 1).sum())
st["same_file_name_in_both_zips"] = int(len(set(a.cls + "/" + a.file) & set(b.cls + "/" + b.file)))
da, db = set(a.file.str[:8]), set(b.file.str[:8])  # year_day
st["sample_days"] = {"s2": len(da), "s3": len(db), "shared": len(da & db)}
st["year_counts"] = df.groupby(["zip", "year"]).size().astype(int).to_dict().__repr__()
(OUT / "work/manifest_stats.json").write_text(json.dumps(st, indent=1))
print(json.dumps(st, indent=1))
