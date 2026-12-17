"""Run 117: member-list checks for SYKE 2022 and the DAPlankton FlowCam reserve.

Reads zip central directories and raw file bytes only. No image is decoded: PIL, cv2, torch and
imageio are never imported, and the script asserts at the end that none of them is loaded.
Outputs (in this folder): syke2022_members.csv, dap_lab_hashes.csv, members_check.json.
"""
import collections
import csv
import hashlib
import json
import os
import re
import sys
import zipfile

ROOT = r"C:\Users\prune\OneDrive\Desktop\Project II CBM"
HERE = os.path.dirname(os.path.abspath(__file__))
SYKE22 = os.path.join(ROOT, "external_data", "SYKE_2022", "phytoplankton_labeled.zip")
UTO21 = os.path.join(ROOT, "external_data", "SYKE_Uto2021", "phytoplankton_Uto_2021_labeled.zip")
UTO_MEMBERS = os.path.join(ROOT, "MorphoShift_Master", "med_acceptance", "runs", "099_syke_confirmation", "members.csv")
DA = os.path.join(ROOT, "DAPlankton", "DAPlankton")
MANIFEST = os.path.join(ROOT, "MorphoShift_Master", "prelock", "data", "manifest.csv")
REC_MD5_SYKE22 = "7fadc894fa922a4e770937c9fb2ac08e"  # datasets_survey.md item 4 (B2SHARE record)
REC_MD5_UTO21 = "aaafe8b377ff8a8516ca65858c32440b"
REC_SHA_MANIFEST = "94ab64778877071bb4649804b4493c845f791df24abafce3f42de6dc9d64e795"
BIN_RE = re.compile(r"^(D\d{8}T\d{6}_IFCB\d+)_(\d+)\.png$")


def file_hash(path, algo):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    out = {}
    # ---------------- SYKE 2022 ----------------
    out["syke2022_zip_bytes"] = os.path.getsize(SYKE22)
    out["syke2022_zip_md5"] = file_hash(SYKE22, "md5")
    out["syke2022_zip_md5_matches_record"] = out["syke2022_zip_md5"] == REC_MD5_SYKE22
    out["uto2021_zip_md5"] = file_hash(UTO21, "md5")
    out["uto2021_zip_md5_matches_record"] = out["uto2021_zip_md5"] == REC_MD5_UTO21
    rows = []
    dirs, other = [], []
    with zipfile.ZipFile(SYKE22) as z:
        infos = z.infolist()
        out["syke2022_archive_entries"] = len(infos)
        for zi in infos:
            if zi.is_dir():
                dirs.append(zi.filename)
                continue
            parts = zi.filename.split("/")
            data = z.read(zi)  # raw stored bytes of the PNG file, not decoded
            fn = parts[-1]
            m = BIN_RE.match(fn)
            rows.append({
                "member": zi.filename,
                "top": parts[0] if len(parts) > 2 else "",
                "folder": parts[-2] if len(parts) >= 2 else "",
                "file": fn,
                "bin": m.group(1) if m else "",
                "depth": len(parts),
                "bytes": len(data),
                "md5": hashlib.md5(data).hexdigest(),
                "sha256": hashlib.sha256(data).hexdigest(),
            })
            if not m:
                other.append(zi.filename)
    out["syke2022_dir_entries"] = len(dirs)
    out["syke2022_files"] = len(rows)
    out["syke2022_top_dirs"] = sorted(collections.Counter(r["top"] for r in rows).items())
    out["syke2022_depths"] = sorted(collections.Counter(r["depth"] for r in rows).items())
    out["syke2022_nonmatching_names"] = other[:50]
    out["syke2022_nonmatching_count"] = len(other)
    out["syke2022_extensions"] = sorted(collections.Counter(os.path.splitext(r["file"])[1].lower() for r in rows).items())
    folders = collections.Counter(r["folder"] for r in rows)
    out["syke2022_folders"] = sorted(folders.items())
    out["syke2022_n_folders"] = len(folders)
    bins = collections.Counter(r["bin"] for r in rows if r["bin"])
    out["syke2022_n_bins"] = len(bins)
    out["syke2022_instruments"] = sorted(collections.Counter(b.split("_")[1] for b in bins).items())
    dates = sorted({b[1:9] for b in bins})
    out["syke2022_date_range"] = [dates[0], dates[-1]] if dates else []
    out["syke2022_n_days"] = len(dates)
    out["syke2022_years"] = sorted(collections.Counter(d[:4] for d in dates).items())
    # bins per folder (for mapped folders later)
    bpf = collections.defaultdict(set)
    for r in rows:
        bpf[r["folder"]].add(r["bin"])
    out["syke2022_bins_per_folder"] = {k: len(v) for k, v in sorted(bpf.items())}
    # within-archive duplicates
    by_md5 = collections.defaultdict(list)
    for r in rows:
        by_md5[r["md5"]].append(r["folder"])
    dup_groups = {k: v for k, v in by_md5.items() if len(v) > 1}
    out["syke2022_dup_groups"] = len(dup_groups)
    out["syke2022_dup_files"] = sum(len(v) for v in dup_groups.values())
    out["syke2022_dup_groups_conflicting_folder"] = sum(1 for v in dup_groups.values() if len(set(v)) > 1)
    out["syke2022_dup_folder_pairs"] = sorted(collections.Counter(
        "|".join(sorted(set(v))) for v in dup_groups.values()).items(), key=lambda t: -t[1])[:40]
    with open(os.path.join(HERE, "syke2022_members.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["member", "folder", "file", "bin", "bytes", "md5", "sha256"],
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["member"]))

    # ---------------- Utö 2021 (run 099 member list, MD5 of file bytes) ----------------
    uto = list(csv.DictReader(open(UTO_MEMBERS, encoding="utf-8")))
    uto_md5 = collections.defaultdict(list)
    for r in uto:
        uto_md5[r["md5"]].append(r["folder"])
    uto_names = {r["file"] for r in uto}
    uto_bins = {r["bin"] for r in uto}
    out["uto2021_member_rows"] = len(uto)
    ov_uto = [r for r in rows if r["md5"] in uto_md5]
    out["overlap_syke22_uto21_md5_files"] = len(ov_uto)
    out["overlap_syke22_uto21_md5_by_folder"] = sorted(collections.Counter(r["folder"] for r in ov_uto).items())
    out["overlap_syke22_uto21_same_filename"] = sum(1 for r in rows if r["file"] in uto_names)
    out["overlap_syke22_uto21_same_bin"] = len(set(bins) & uto_bins)

    # ---------------- DAPlankton: manifest and byte hashes ----------------
    out["dap_manifest_sha256"] = file_hash(MANIFEST, "sha256")
    out["dap_manifest_sha256_matches"] = out["dap_manifest_sha256"] == REC_SHA_MANIFEST
    man = list(csv.DictReader(open(MANIFEST, encoding="utf-8")))
    out["dap_manifest_rows"] = len(man)
    out["dap_manifest_columns"] = list(man[0].keys())
    out["dap_counts_branch_role"] = sorted(collections.Counter(
        f"{r['subset']}/{r['instrument']}/{r['role']}" for r in man).items())
    out["dap_mode_format"] = sorted(collections.Counter(
        f"{r['subset']}/{r['instrument']}/{r['mode']}/{r['format']}/{r['width']}x{r['height']}" for r in man).items())
    lab_counts = collections.defaultdict(dict)
    for r in man:
        if r["subset"] == "lab":
            lab_counts[r["label"]][r["instrument"] + ":" + r["role"]] = lab_counts[r["label"]].get(
                r["instrument"] + ":" + r["role"], 0) + 1
    out["dap_lab_counts"] = {k: dict(sorted(v.items())) for k, v in sorted(lab_counts.items())}
    # recompute byte sha256 + md5 for every DAPlankton file (lab and sea); compare with manifest
    mism, missing, dap_rows = [], [], []
    for r in man:
        p = os.path.join(DA, *r["relpath"].split("/"))
        if not os.path.exists(p):
            missing.append(r["relpath"])
            continue
        with open(p, "rb") as f:
            data = f.read()
        sha, md5 = hashlib.sha256(data).hexdigest(), hashlib.md5(data).hexdigest()
        if sha != r["sha256"] or len(data) != int(r["bytes"]):
            mism.append(r["relpath"])
        dap_rows.append((r, sha, md5))
    out["dap_files_missing"] = len(missing)
    out["dap_files_hash_mismatch"] = len(mism)
    out["dap_files_hash_mismatch_list"] = mism[:20]
    # files on disk not in manifest
    on_disk = set()
    for sub in ("DAPlankton_lab", "DAPlankton_sea"):
        for dp, _, fns in os.walk(os.path.join(DA, sub)):
            for fn in fns:
                on_disk.add(os.path.relpath(os.path.join(dp, fn), DA).replace("\\", "/"))
    man_paths = {r["relpath"] for r in man}
    out["dap_disk_files"] = len(on_disk)
    out["dap_disk_not_in_manifest"] = sorted(on_disk - man_paths)[:20]
    out["dap_disk_not_in_manifest_count"] = len(on_disk - man_paths)
    with open(os.path.join(HERE, "dap_lab_hashes.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["relpath", "instrument", "label", "role", "bytes", "sha256", "md5"])
        for r, sha, md5 in dap_rows:
            if r["subset"] == "lab":
                w.writerow([r["relpath"], r["instrument"], r["label"], r["role"], r["bytes"], sha, md5])
    fc_sha = collections.defaultdict(list)
    other_sha = collections.defaultdict(list)
    for r, sha, md5 in dap_rows:
        key = f"{r['subset']}/{r['instrument']}/{r['role']}"
        (fc_sha if (r["subset"], r["instrument"]) == ("lab", "FC") else other_sha)[sha].append(key)
    out["dap_fc_unique_sha"] = len(fc_sha)
    out["dap_fc_within_dup_groups"] = sum(1 for v in fc_sha.values() if len(v) > 1)
    out["dap_fc_overlap_other_sha_files"] = sum(len(v) for k, v in fc_sha.items() if k in other_sha)
    out["dap_fc_overlap_other_by_role"] = sorted(collections.Counter(
        x for k in fc_sha if k in other_sha for x in other_sha[k]).items())
    # SEA IFCB against SYKE 2022 and Utö 2021 (MD5 of bytes)
    sea_ifcb = [(r, md5) for r, sha, md5 in dap_rows if (r["subset"], r["instrument"]) == ("sea", "IFCB")]
    sea_md5 = collections.defaultdict(list)
    for r, md5 in sea_ifcb:
        sea_md5[md5].append(r["label"])
    ov_sea = [r for r in rows if r["md5"] in sea_md5]
    out["sea_ifcb_files"] = len(sea_ifcb)
    out["overlap_syke22_seaifcb_md5_files"] = len(ov_sea)
    out["overlap_syke22_seaifcb_by_folder"] = sorted(collections.Counter(r["folder"] for r in ov_sea).items())
    out["overlap_uto21_seaifcb_md5_files"] = sum(1 for r in uto if r["md5"] in sea_md5)
    all_dap_md5 = {m for _, _, m in dap_rows}
    out["overlap_syke22_any_dap_md5_files"] = sum(1 for r in rows if r["md5"] in all_dap_md5)
    # list of SYKE 2022 files to drop for overlap (Utö or SEA IFCB)
    with open(os.path.join(HERE, "syke2022_overlap_drop.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["member", "folder", "md5", "in_uto2021", "in_dap_sea_ifcb"])
        for r in sorted(rows, key=lambda r: r["member"]):
            a, b = r["md5"] in uto_md5, r["md5"] in sea_md5
            if a or b:
                w.writerow([r["member"], r["folder"], r["md5"], int(a), int(b)])
    banned = [m for m in ("PIL", "cv2", "torch", "imageio", "skimage", "matplotlib") if m in sys.modules]
    out["decoder_modules_loaded"] = banned
    assert not banned, banned
    with open(os.path.join(HERE, "members_check.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if not isinstance(v, (list, dict)) or len(str(v)) < 400},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
