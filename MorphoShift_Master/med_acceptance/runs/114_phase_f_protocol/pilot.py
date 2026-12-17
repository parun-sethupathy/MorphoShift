"""Run 114 pilot timings. Training crops only. Wall-clock only: no score, no accuracy, no weight saved. See AMENDMENT.md."""
import importlib.util, json, sys, time, zipfile
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
ROOT = RUNS.parents[2]
sys.path.insert(0, str(RUNS / "023_grid_swin"))   # extract.py (encoder)
sys.path.insert(0, str(RUNS / "031_capture_stress"))
from extract import encoder  # noqa
from stress import prepare   # noqa
from torchvision.models import Swin_T_Weights

def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
v3 = load("library_v3_114", RUNS / "103_measurement_repair/library_v3.py")
lib = v3.lib
OUT = {}
split = pd.read_csv(RUNS / "007_day_group_baseline/split_manifest.csv")
tr = split[split.role == "train"].reset_index(drop=True)
assert len(tr) == 27385
rng = np.random.default_rng(114)
pick = tr.iloc[np.sort(rng.choice(len(tr), 200, replace=False))].reset_index(drop=True)
man = pd.read_csv(RUNS / "004_image_manifest.csv")[["ROI", "archive_path"]]
pick = pick.merge(man, on="ROI", how="left"); assert pick.archive_path.notna().all()
OUT["n_crops"] = 200; OUT["train_only"] = True

# (a) one augmented view (noise03 recipe of run 044) through decode, library (v1 + v3), and the Swin mid-layer encoder
t = time.perf_counter(); grays = [lib._open(p) for p in pick.archive_path]; t_dec = time.perf_counter() - t
t = time.perf_counter(); aug = [v3.noise03(g, r) for g, r in zip(grays, pick.ROI)]; t_aug = time.perf_counter() - t
t = time.perf_counter(); nan = 0
for g in aug:
    d1 = lib.measure(g); d3 = v3.measure_v3(g); nan += int(not np.isfinite(list(d1.values())[0]) if False else 0)
t_lib = time.perf_counter() - t
net = encoder().features[:6].eval(); tf = Swin_T_Weights.IMAGENET1K_V1.transforms()
imgs = [Image.fromarray(a) for a in aug]
torch.cuda.synchronize(); t = time.perf_counter(); batches = []
with torch.inference_mode():
    for i in range(0, 200, 32):
        b = torch.stack([prepare(im, tf) for im in imgs[i:i+32]]).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            batches.append(net(b).float().mean((1, 2)).cpu())
torch.cuda.synchronize(); t_enc = time.perf_counter() - t
OUT["a"] = {"decode_s_per_crop": t_dec/200, "perturb_s_per_crop": t_aug/200, "library_v1_plus_v3_s_per_crop_single_process": t_lib/200,
            "swin_stage123_encode_incl_prepare_s_per_crop": t_enc/200}
print(json.dumps(OUT["a"], indent=1), flush=True)

# (b) 50 forward+backward steps, last stages unfrozen, linear head, AMP fp16, batch 8 -> 4 -> 2 on OOM
def tensors(n):
    return torch.stack([prepare(Image.fromarray(g), tf) for g in grays[:n]])
X = tensors(200)
labs = {c: i for i, c in enumerate(sorted(tr["class"].unique()))}
Y = torch.tensor(pick["class"].map(labs).to_numpy())
def step_timing(variant, unfreeze, batch):
    torch.manual_seed(0)
    base = encoder().features[:6]
    for p in base.parameters(): p.requires_grad_(False)
    for i in unfreeze:
        for p in base[i].parameters(): p.requires_grad_(True)
    base = base.cuda().train(); head = torch.nn.Linear(384, 15).cuda()
    params = [p for p in list(base.parameters()) + list(head.parameters()) if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-5); scaler = torch.amp.GradScaler()
    torch.cuda.reset_peak_memory_stats(); torch.cuda.empty_cache()
    times = []
    for s in range(50):
        idx = torch.arange(s*batch, (s+1)*batch) % 200
        x, y = X[idx].cuda(), Y[idx].cuda()
        torch.cuda.synchronize(); t = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16):
            z = head(base(x).float().mean((1, 2)) if False else base(x).mean((1, 2)))
            loss = torch.nn.functional.cross_entropy(z.float(), y)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        torch.cuda.synchronize(); times.append(time.perf_counter() - t)
    tt = np.array(times[5:])
    r = {"batch": batch, "trainable_params": int(sum(p.numel() for p in params)), "mean_s_per_step_after_warmup": float(tt.mean()),
         "images_per_s": float(batch/tt.mean()), "total_50_steps_s": float(sum(times)), "peak_mem_MiB": torch.cuda.max_memory_allocated()/2**20}
    del base, head, opt; torch.cuda.empty_cache()
    return r
OUT["b"] = {}
for variant, unf in (("stage3_blocks_only (features[5])", [5]), ("stage3_blocks_plus_merge (features[4:6])", [4, 5])):
    for batch in (8, 4, 2):
        try:
            r = step_timing(variant, unf, batch); OUT["b"][variant] = r; print(variant, r, flush=True); break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); OUT["b"].setdefault(variant+"_oom", []).append(batch); print("OOM", variant, batch, flush=True)
(HERE / "work/pilot.json").write_text(json.dumps(OUT, indent=1), encoding="utf-8")
