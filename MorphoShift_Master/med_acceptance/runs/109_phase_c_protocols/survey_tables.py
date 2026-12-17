"""Build markdown tables from members_summary.csv / members_bins.csv. python -I survey_tables.py <run_dir>"""
import sys, pandas as pd, pathlib
def md(df):
    cols=[df.index.name or "class"]+[str(c) for c in df.columns]
    L=["| "+" | ".join(cols)+" |","|"+"---|"*len(cols)]
    for i,r in df.iterrows(): L.append("| "+" | ".join([str(i)]+[f"{v:,}" for v in r.values])+" |")
    return chr(10).join(L)
d = pathlib.Path(sys.argv[1]); s = pd.read_csv(d/"members_summary.csv"); b = pd.read_csv(d/"members_bins.csv")
a = s[s.zip=="zipall"]
pv = a.pivot_table(index="class", columns="year", values="n", aggfunc="sum", fill_value=0)
pv["total"] = pv.sum(axis=1)
ins = a.pivot_table(index="class", columns="instrument", values="n", aggfunc="sum", fill_value=0)
pv = pv.join(ins)
pv = pv.sort_values("total", ascending=False)
tot = pv.sum(); tot.name="ALL"
pv = pd.concat([pv, tot.to_frame().T])
open(d/"table_allyears_class_year.md","w").write(md(pv.astype(int)))
z = s[s.zip=="zip2014"]
p14 = z.pivot_table(index="class", columns="instrument", values="n", aggfunc="sum", fill_value=0)
p14["total"] = p14.sum(axis=1)
p14 = p14.sort_values("total", ascending=False)
bb = b[(b.zip=="zip2014")].set_index("class")["n_bins"]; p14["bins"]=bb
open(d/"table_2014zip_class.md","w").write(md(p14.astype(int)))
# per-year bins in all zip
by = b[b.zip=="zipall"].groupby("year").n_bins.sum()
print(by.to_string())
ya = a.groupby(["year","instrument"]).n.sum().unstack(fill_value=0); print(ya.to_string())
print(len(pv)-1, "classes all zip;", len(p14), "classes 2014 zip")
# classes in 2014 zip not in all zip and vice versa
print("2014-only:", sorted(set(p14.index)-set(pv.index)))
print("all-only:", sorted(set(pv.index)-set(p14.index)-{"ALL"}))
# agreement of 2014 counts in both zips on shared classes
a14 = a[a.year==2014].groupby("class").n.sum(); both = pd.concat([a14, z.groupby("class").n.sum()],axis=1,keys=["all","z14"]).dropna()
print("2014 count ratio all/z14 (shared classes): min %.3f max %.3f"%((both["all"]/both.z14).min(), (both["all"]/both.z14).max()))
print(both.assign(r=both["all"]/both.z14).sort_values("r").head(8).to_string())
