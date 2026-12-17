import pandas as pd, re
R="C:/Users/prune/OneDrive/Desktop/Project II CBM/"
m=pd.read_csv(R+"MorphoShift_Master/med_acceptance/runs/007_day_group_baseline/split_manifest.csv",usecols=["ROI","class","station","day_group","role"])
l=pd.read_csv(R+"MedPlanktonSet/list_of_images.csv")
l["day"]=l.ROI.str.extract(r"^D(\d{8})")[0]
l["day_group"]=l.sampling_station+"|"+l.day
print(len(l),l.day_group.nunique(),l["class"].nunique())
used=set(m.day_group); inm=set(l.ROI)&set(m.ROI)
print("manifest rows in list",len(inm),"of",len(m))
print("days list",l.day_group.nunique(),"manifest",len(used),"manifest days in list",len(used&set(l.day_group)))
rolebyday=m.groupby("day_group").role.agg(lambda s:",".join(sorted(set(s))))
print(rolebyday.str.contains(",").sum(),"days with mixed roles")
l["in_manifest"]=l.ROI.isin(set(m.ROI))
l["dg_used"]=l.day_group.isin(used)
print(pd.crosstab(l.dg_used,l.in_manifest))
top=set(m["class"]); print(len(top),sorted(top))
fresh=l[~l.dg_used]
print("fresh days",fresh.day_group.nunique(),"crops",len(fresh))
print(fresh.groupby("day_group").size().describe())
print(fresh["class"].isin(top).sum())
l.to_pickle("work/list_annot.pkl")
