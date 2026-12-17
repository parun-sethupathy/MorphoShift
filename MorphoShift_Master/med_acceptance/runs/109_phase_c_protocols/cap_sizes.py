"""Training-set sizes under per-class caps (2006-2013, all-years zip) from members_summary.csv. python -I cap_sizes.py <run_dir>"""
import sys, pandas as pd, pathlib
s=pd.read_csv(pathlib.Path(sys.argv[1])/"members_summary.csv"); a=s[(s.zip=="zipall")&(s.year<=2013)].groupby("class").n.sum()
for cap in (500,1000,2000,3000,5000,10000): print(cap, int(a.clip(upper=cap).sum()), "classes>=cap", int((a>=cap).sum()))
t=s[(s.zip=="zip2014")&(~s["class"].isin(["mix","detritus"]))].groupby("class").n.sum()
print("2014 non-mix test classes", len(t), "test total", int(t.sum()), "test capped 2000", int(t.clip(upper=2000).sum()))
print("classes train>=100:", int((a>=100).sum()), " >=30:", int((a>=30).sum()))
