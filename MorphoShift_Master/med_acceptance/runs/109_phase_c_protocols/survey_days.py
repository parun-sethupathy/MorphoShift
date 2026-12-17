"""Per-day statistics of the 2014 zip and train/test class table of the all-years zip. Names only; no decoding.
python -I survey_days.py <project_dir> <out_dir>"""
import sys, zipfile, re, collections, pathlib, datetime
proj=pathlib.Path(sys.argv[1]); out=pathlib.Path(sys.argv[2])
pat=re.compile(r"(IFCB\d+)_(\d{4})_(\d{3})_(\d{6})_(\d+)\.png$")
def scan(p):
    rows=[]
    with zipfile.ZipFile(p) as z:
        for i in z.infolist():
            if i.is_dir(): continue
            parts=i.filename.replace("\\","/").split("/"); m=pat.search(parts[-1])
            if m: rows.append((parts[-2],m.group(1),int(m.group(2)),int(m.group(3)),m.group(1)+m.group(2)+m.group(3)+m.group(4)))
    return rows
z14=scan(proj/"external_data/WHOI_Kaggle_2014/whoi_plankton_2014_kaggle.zip")
za=scan(proj/"external_data/WHOI_Kaggle_all/whoi_plankton_kaggle_v2.zip")
days=collections.defaultdict(collections.Counter)
for c,i,y,d,b in z14: days[d][c]+=1
print("2014 zip: distinct days",len(days),"first/last doy",min(days),max(days),"bins",len({r[4] for r in z14}))
tot=[sum(v.values()) for v in days.values()]
print("crops per day min/median/max",min(tot),sorted(tot)[len(tot)//2],max(tot))
nm=[sum(n for c,n in v.items() if c not in("mix","detritus")) for v in days.values()]
print("non-mix/detritus per day min/median/max",min(nm),sorted(nm)[len(nm)//2],max(nm))
ncls=[len([c for c in v if c not in("mix","detritus")]) for v in days.values()]
print("classes (excl mix/detritus) present per day min/median/max",min(ncls),sorted(ncls)[len(ncls)//2],max(ncls))
print("days per IFCB1/IFCB5 in 2014 zip:",{i:len({r[3] for r in z14 if r[1]==i}) for i in("IFCB1","IFCB5")})
# class table: train 2006-2013 (all zip) vs 2014 test (z14), IFCB1/5, days present in 2014
tr=collections.Counter(c for c,i,y,d,b in za if y<=2013); te=collections.Counter(c for c,i,y,d,b in z14)
dp=collections.defaultdict(set)
for c,i,y,d,b in z14: dp[c].add(d)
cls=sorted(set(tr)|set(te),key=lambda c:-te[c])
L=["| class | train 2006-2013 (all-years zip) | 2014 test (2014 zip) | days present 2014 |","|---|---|---|---|"]
for c in cls: L.append(f"| {c} | {tr[c]:,} | {te[c]:,} | {len(dp[c])} |")
open(out/"table_train_test_class.md","w").write("\n".join(L))
elig=[c for c in cls if tr[c]>=30 and te[c]>0]
print("classes with train>0:",len([c for c in cls if tr[c]>0]),"; train>=30 and test>0:",len(elig),"; test-only classes:",[c for c in cls if tr[c]==0])
print("train total",sum(tr.values()),"test total",sum(te.values()),"test excl mix/detritus",sum(v for c,v in te.items() if c not in("mix","detritus")))
print("2014 instrument split of non-mix/detritus test:",collections.Counter(i for c,i,y,d,b in z14 if c not in("mix","detritus")))
print("doy->date check, doy 1 =",datetime.date(2014,1,1))
# gaps in 2014 days
ds=sorted(days); print("days list (doy):",ds)
