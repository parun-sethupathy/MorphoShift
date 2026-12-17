import sys, importlib.util, numpy as np
H=r"C:/Users/prune/OneDrive/Desktop/Project II CBM/MorphoShift_Master/med_acceptance/runs/116_phase_f1_finetune"
sys.path.insert(0,H)
s=importlib.util.spec_from_file_location("run116",H+"/run.py"); run=importlib.util.module_from_spec(s); s.loader.exec_module(run)
if __name__=="__main__":
    S=run.setup(); D=S["D"]; roi,paths=run.rows_paths(D); idx=np.arange(0,27385,200)[:128]
    net,head=run.build("glass"); net.eval()
    x,_=run.encode(net,None,"glass",roi[idx],paths[idx],"clean")
    print("max abs diff vs run 008", float(np.abs(x-D.d["x"][idx]).max()))
