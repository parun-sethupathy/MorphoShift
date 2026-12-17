"""Run 133: image-level overlap audit of spent external sets (see AMENDMENT.md, committed 9447f46).

Read-only. No model is scored. No home (MedPlanktonSet) image, nothing under runs/097_reserved_test and
no path containing 'reserved' is opened; lock() asserts this on every input path.

    python run133.py features   # canonical images -> pHash + Swin-T embedding per set (cached in work/)
    python run133.py match      # nearest neighbours, nulls, metrics.json
"""
import csv
import io
import json
import os
import re
import sys
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]  # project root (holds external_data/, DAPlankton/, MorphoShift_Master/)
WORK = HERE / "work"
WORK.mkdir(exist_ok=True)
SYKE_ZIP = ROOT / "external_data/SYKE_2022/phytoplankton_labeled.zip"
SEA_DIR = ROOT / "DAPlankton/DAPlankton/DAPlankton_sea/IFCB"
ZIPS = {"zl": ROOT / "external_data/ZooLake/data.zip", "zl2": ROOT / "external_data/ZooLake2/ZooLake2.zip",
        "ood": ROOT / "external_data/ZooLake2/OOD_data.zip"}
MEMBERS_111 = HERE.parent / "111_zoolake/work/members.csv"
CKPT = ROOT / "MorphoShift_Master/prelock/cache/torch/hub/checkpoints/swin_t-704ceda3.pth"
HAM_MAX, COS_MIN = 10, 0.95          # primary rule, fixed in AMENDMENT 3.4
NULL_LIMIT = 0.05                    # AMENDMENT 3.5
FAIL_LIMIT = 0.005                   # AMENDMENT 4
SCORED_SYKE = ["Chaetoceros_sp", "Chaetoceros_sp_single", "Pyramimonas_sp", "Cryptophyceae-Teleaulax", "Cryptomonadales",
               "Centrales_sp", "Skeletonema_marinoi", "Cyclotella_choctawhatcheeana"]


def lock(p):
    s = str(p).replace("\\", "/").lower()
    if "reserved" in s or "097_" in s or "medplanktonset" in s:
        raise SystemExit(f"LOCK: refused path {p}")
    return p


# ------------------------------------------------------------------ canonical image, pHash
def canonical(img):
    a = np.asarray(img.convert("L"), dtype=np.uint8)
    h, w = a.shape
    ring = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    fill = int(np.median(ring))
    n = max(h, w)
    sq = np.full((n, n), fill, np.uint8)
    y0, x0 = (n - h) // 2, (n - w) // 2
    sq[y0:y0 + h, x0:x0 + w] = a
    return Image.fromarray(sq)


def phash(sq):
    small = np.asarray(sq.resize((32, 32), Image.LANCZOS), dtype=np.float64)
    c = dctn(small, type=2, norm="ortho")[:8, :8].ravel()
    med = np.median(c[1:])
    bits = (c > med).astype(np.uint64)
    return np.uint64((bits << np.arange(64, dtype=np.uint64)).sum())


# ------------------------------------------------------------------ set readers -> list of (id, cls, loader)
def syke_items():
    z = zipfile.ZipFile(lock(SYKE_ZIP))
    out = []
    for n in z.namelist():
        m = re.match(r"^[^/]+/([^/]+)/[^/]+\.png$", n)
        if m:
            k = re.search(r"_(\d+)\.png$", n)
            out.append({"id": n, "cls": m.group(1), "idx": int(k.group(1)) if k else -1, "src": ("zip", str(SYKE_ZIP), n)})
    return out


def sea_items():
    out = []
    for cls in sorted(os.listdir(lock(SEA_DIR))):
        d = SEA_DIR / cls
        if not d.is_dir():
            continue
        for f in sorted(os.listdir(d)):
            if f.lower().endswith(".png"):
                k = re.search(r"(\d+)\.png$", f)
                out.append({"id": f"{cls}/{f}", "cls": cls, "idx": int(k.group(1)) if k else -1, "src": ("file", str(d / f), None)})
    return out


def zoo_items():
    out = []
    with open(lock(MEMBERS_111), encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out.append({"id": f"{r['zip']}:{r['member']}", "cls": r["cls"], "split": r["split"], "md5": r["md5"],
                        "src": ("zip", str(ZIPS[r["zip"]]), r["member"]), "zip": r["zip"]})
    return out


_ZLOCAL = threading.local()  # erratum 1: one ZipFile handle per thread (shared handles corrupt deflate reads)


def load(src):
    kind, path, member = src
    lock(path)
    if kind == "file":
        return Image.open(path)
    cache = getattr(_ZLOCAL, "zips", None)
    if cache is None:
        cache = _ZLOCAL.zips = {}
    z = cache.get(path)
    if z is None:
        z = cache[path] = zipfile.ZipFile(path)
    return Image.open(io.BytesIO(z.read(member)))


# ------------------------------------------------------------------ features
def features(name, items):
    import torch
    import torchvision
    fp = WORK / f"feat_{name}.npz"
    if fp.exists():
        print(name, "cached"); return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = torchvision.models.swin_t(weights=None)
    m.load_state_dict(torch.load(lock(CKPT), map_location="cpu", weights_only=True))
    m.head = torch.nn.Identity()
    m.eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    def prep(it):
        try:
            sq = canonical(load(it["src"]))
            return phash(sq), np.asarray(sq.resize((224, 224), Image.LANCZOS), dtype=np.uint8), True
        except Exception:  # counted, see stop rule
            return np.uint64(0), np.zeros((224, 224), np.uint8), False

    n = len(items)
    H = np.zeros(n, np.uint64); E = np.zeros((n, 768), np.float16); ok = np.zeros(n, bool)
    B = 256
    with ThreadPoolExecutor(6) as ex:
        for s in range(0, n, B):
            res = list(ex.map(prep, items[s:s + B]))
            H[s:s + len(res)] = [r[0] for r in res]
            ok[s:s + len(res)] = [r[2] for r in res]
            x = torch.from_numpy(np.stack([r[1] for r in res])).to(dev).float().div(255).unsqueeze(1).repeat(1, 3, 1, 1)
            with torch.no_grad():
                f = m((x - mean) / std)
            f = torch.nn.functional.normalize(f.float(), dim=1)
            E[s:s + len(res)] = f.cpu().numpy().astype(np.float16)
            if s // B % 40 == 0:
                print(f"{name}: {s + len(res)}/{n}", flush=True)
    fail = 1 - ok.mean()
    np.savez(fp, H=H, E=E, ok=ok, id=np.array([i["id"] for i in items]), cls=np.array([i["cls"] for i in items]))
    print(f"{name}: done, failed {fail:.4%}")
    if fail > FAIL_LIMIT:
        raise SystemExit(f"STOP: {name} failed decode share {fail:.4%} > 0.5%")


# ------------------------------------------------------------------ matching
def nn_pair(Hq, Eq, Hr, Er, exclude_self=False):
    """Per query: pHash NN distance, cosine to that NN (ties at min Hamming broken by highest cosine),
    the NN index, and the separate cosine NN value."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Er_t = torch.from_numpy(Er.astype(np.float32)).to(dev)
    n = len(Hq)
    dmin = np.zeros(n, np.int64); cos_at = np.zeros(n, np.float32); idx = np.zeros(n, np.int64); cos_nn = np.zeros(n, np.float32)
    C = 1024
    for s in range(0, n, C):
        q = Hq[s:s + C]
        d = np.bitwise_count(q[:, None] ^ Hr[None, :]).astype(np.int64)
        cs = (torch.from_numpy(Eq[s:s + C].astype(np.float32)).to(dev) @ Er_t.T).cpu().numpy()
        if exclude_self:
            r = np.arange(s, s + len(q))
            d[np.arange(len(q)), r] = 999
            cs[np.arange(len(q)), r] = -9
        mn = d.min(1)
        cand = np.where(d == mn[:, None], cs, -9)
        j = cand.argmax(1)
        dmin[s:s + len(q)] = mn; idx[s:s + len(q)] = j
        cos_at[s:s + len(q)] = cs[np.arange(len(q)), j]; cos_nn[s:s + len(q)] = cs.max(1)
    return dmin, cos_at, idx, cos_nn


def hist(dmin, cos_nn):
    return {"hamming_nn": np.bincount(np.clip(dmin, 0, 64), minlength=65).tolist(),
            "cosine_nn_bins_from_0.50_step_0.01": np.histogram(np.clip(cos_nn, 0.5, 1.0), bins=50, range=(0.5, 1.0))[0].tolist()}


def F(name):
    z = np.load(WORK / f"feat_{name}.npz")
    return {k: z[k] for k in z.files}


def sub(f, mask):
    return {k: v[mask] for k, v in f.items()}


def summarize(dmin, cos_at, cos_nn):
    nd = (dmin <= HAM_MAX) & (cos_at >= COS_MIN)
    return nd, {"P1_phash_only_near_dup": int((dmin <= HAM_MAX).sum()),
                "P1_phash_only_share": round(float((dmin <= HAM_MAX).mean()), 4) if len(dmin) else None,
                "n_query": int(len(dmin)), "near_dup": int(nd.sum()), "near_dup_share": round(float(nd.mean()), 4) if len(nd) else None,
                "hamming_le10": int((dmin <= HAM_MAX).sum()), "cosine_ge095_at_phash_nn": int((cos_at >= COS_MIN).sum()),
                **hist(dmin, cos_nn)}


def norm(a):
    return np.char.replace(np.asarray(a).astype(str), "-", "_")  # erratum 1.2: SEA uses _ where SYKE uses -


def match():
    for n in ("sea", "syke", "zoo"):
        okk = np.load(WORK / f"feat_{n}.npz")["ok"]
        if 1 - okk.mean() > FAIL_LIMIT:
            raise SystemExit(f"STOP: {n} failed decode share {1 - okk.mean():.4%} > 0.5%; matching not run")
    out = {"labels": {"primary": "pre-specified (AMENDMENT 3.4)", "P1_*, P2_*": "post hoc, erratum 1, chosen after seeing the invalid first-run output"},
           "rule": {"hamming_max": HAM_MAX, "cosine_min": COS_MIN, "null_limit": NULL_LIMIT,
                    "tie_break": "among references at the minimum Hamming distance, the one with highest cosine"}}
    # ---------------- A. SEA -> SYKE 2022 within class
    sea, syk = F("sea"), F("syke")
    sea["cls"], syk["cls"] = norm(sea["cls"]), norm(syk["cls"])
    sea_items_, syk_items_ = sea_items(), syke_items()
    sea_idx = np.array([i["idx"] for i in sea_items_]); syk_idx = np.array([i["idx"] for i in syk_items_])
    classes = sorted(set(sea["cls"]))
    nd_all = np.zeros(len(sea["H"]), bool); name_eq = np.zeros(len(sea["H"]), bool)
    null_nd = []; null_p1 = []; per_cls = {}; p2 = []
    dA, cA, nA = [], [], []
    rows = []
    for c in classes:
        qm = np.where(sea["cls"] == c)[0]; rm = np.where(syk["cls"] == c)[0]
        if len(rm) == 0:
            per_cls[c] = {"n_sea": int(len(qm)), "syke_class_missing": True}; continue
        d, ca, j, cn = nn_pair(sea["H"][qm], sea["E"][qm], syk["H"][rm], syk["E"][rm])
        nd = (d <= HAM_MAX) & (ca >= COS_MIN)
        nd_all[qm] = nd
        name_eq[qm] = nd & (syk_idx[rm][j] == sea_idx[qm])
        dA.append(d); cA.append(ca); nA.append(cn)
        dn, cna, _, cnn = nn_pair(syk["H"][rm], syk["E"][rm], syk["H"][rm], syk["E"][rm], exclude_self=True)
        null_nd.append((dn <= HAM_MAX) & (cna >= COS_MIN)); null_p1.append(dn <= HAM_MAX)
        per_cls[c] = {"n_sea": int(len(qm)), "n_syke": int(len(rm)), "near_dup": int(nd.sum()),
                      "name_index_equal_among_near_dup": int(name_eq[qm].sum()), "null_share": round(float(null_nd[-1].mean()), 4)}
        ri = {int(v): n for n, v in enumerate(syk_idx[rm])}
        for k in range(len(qm)):  # P2 (post hoc): SEA file k against SYKE file _k
            n2 = ri.get(int(sea_idx[qm[k]]))
            if n2 is not None:
                h = int(np.bitwise_count(sea["H"][qm[k]] ^ syk["H"][rm[n2]]))
                cz = float(sea["E"][qm[k]].astype(np.float32) @ syk["E"][rm[n2]].astype(np.float32))
                p2.append((h, cz, int(d[k]) == h))
        for k in range(len(qm)):
            rows.append((sea["id"][qm[k]], syk["id"][rm[j[k]]], int(d[k]), round(float(ca[k]), 4), bool(nd[k])))
    _, sA = summarize(np.concatenate(dA), np.concatenate(cA), np.concatenate(nA))
    nul = np.concatenate(null_nd); nul1 = np.concatenate(null_p1)
    p2h = np.array([x[0] for x in p2]); p2c = np.array([x[1] for x in p2]); p2n = np.array([x[2] for x in p2])
    sc = np.isin(sea["cls"], norm(SCORED_SYKE))
    out["A_sea_vs_syke2022"] = {**sA, "near_dup_share_scored_classes": round(float(nd_all[sc].mean()), 4) if sc.any() else None,
                                "n_scored_class_sea": int(sc.sum()), "name_index_equal_share_of_near_dup": round(float(name_eq.sum() / max(nd_all.sum(), 1)), 4),
                                "null_syke_within_class_share": round(float(nul.mean()), 4), "null_reading": "same image" if nul.mean() < NULL_LIMIT else "near-identical appearance (upper bound)",
                                "sea_wording": "re-encoded copy" if nd_all.mean() >= 0.95 else f"{nd_all.mean():.1%} of SEA images matched",
                                "P1_null_syke_within_class_share": round(float(nul1.mean()), 4),
                                "P2_index_pairs": {"n_pairs": int(len(p2h)), "n_sea_without_index_partner": int(len(sea["H"]) - len(p2h)),
                                                   "hamming_median": float(np.median(p2h)), "hamming_p90": float(np.percentile(p2h, 90)),
                                                   "share_hamming_le10": round(float((p2h <= HAM_MAX).mean()), 4),
                                                   "share_partner_at_nn_distance": round(float(p2n.mean()), 4),
                                                   "cosine_median": round(float(np.median(p2c)), 4), "cosine_p10": round(float(np.percentile(p2c, 10)), 4),
                                                   "share_cosine_ge095": round(float((p2c >= COS_MIN).mean()), 4)},
                                "per_class": per_cls, "failed_decode": {"sea": int((~sea["ok"]).sum()), "syke": int((~syk["ok"]).sum())}}
    with open(WORK / "pairs_A.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["sea_id", "syke_nn_id", "hamming", "cosine_at_nn", "near_dup"]); w.writerows(rows)
    # ---------------- B-D. ZooLake
    zoo = F("zoo"); zi = zoo_items()
    zip_ = np.array([i["zip"] for i in zi]); split = np.array([i["split"] for i in zi]); md5 = np.array([i["md5"] for i in zi])
    S = {"zl_test": (zip_ == "zl") & (split == "test"), "zl_train": (zip_ == "zl") & (split == "train"),
         "zl2_test": (zip_ == "zl2") & (split == "test"), "zl2_train": (zip_ == "zl2") & (split == "train"), "ood": zip_ == "ood"}
    pairs = {"B1_zl_test_vs_zl_train": ("zl_test", "zl_train"), "B2_zl_test_vs_zl2_test": ("zl_test", "zl2_test"),
             "B3_zl_test_vs_zl2_train": ("zl_test", "zl2_train"), "C_zl2_test_vs_zl2_train": ("zl2_test", "zl2_train"),
             "D_ood_vs_zl2_train": ("ood", "zl2_train")}
    for key, (qa, ra) in pairs.items():
        qm, rm = np.where(S[qa])[0], np.where(S[ra])[0]
        d, ca, j, cn = nn_pair(zoo["H"][qm], zoo["E"][qm], zoo["H"][rm], zoo["E"][rm])
        nd, s = summarize(d, ca, cn)
        byte = np.isin(md5[qm], md5[rm])
        out[key] = {**s, "byte_identical_md5": int(byte.sum()), "near_dup_and_byte_identical": int((nd & byte).sum()),
                    "near_dup_not_byte_identical": int((nd & ~byte).sum()), "byte_identical_missed_by_rule": int((byte & ~nd).sum())}
    rm = np.where(S["zl2_train"])[0]
    dn, cna, _, cnn = nn_pair(zoo["H"][rm], zoo["E"][rm], zoo["H"][rm], zoo["E"][rm], exclude_self=True)
    nn_, sN = summarize(dn, cna, cnn)
    out["null_zl2_train_within"] = {**sN, "P1_reading": "same image" if (dn <= HAM_MAX).mean() < NULL_LIMIT else "near-identical appearance (upper bound)", "reading": "same image" if nn_.mean() < NULL_LIMIT else "near-identical appearance (upper bound)"}
    out["failed_decode_zoo"] = int((~zoo["ok"]).sum())
    (HERE / "metrics.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    brief = {k: {kk: v[kk] for kk in ("n_query", "near_dup", "near_dup_share") if kk in v} for k, v in out.items() if isinstance(v, dict) and "n_query" in v}
    print(json.dumps(brief, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "features":
        for name, fn in (("sea", sea_items), ("syke", syke_items), ("zoo", zoo_items)):
            items = fn(); print(name, len(items), flush=True)
            features(name, items)
    elif sys.argv[1] == "match":
        match()
