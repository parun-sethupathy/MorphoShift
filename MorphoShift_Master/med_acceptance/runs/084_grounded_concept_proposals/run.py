"""Compare class-blind proposals with independent per-cell boxes."""

import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from scipy.optimize import linear_sum_assignment
from skimage.segmentation import slic
import torch
from torchvision.ops import box_convert

OUT = Path(__file__).resolve().parent
BACKBONES = OUT.parent / "083_backbone_challengers"
SOURCE = OUT.parent / "075_sams_cell_count"
WEIGHTS = OUT / "weights"
METHODS = ("dino", "slic", "contrast")
MODES = ("clean", "defocus", "motion")
PROMPT = "plankton cell."
BOX_THRESHOLD = .25
TEXT_THRESHOLD = .25
NMS_THRESHOLD = .50


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def iou(first, second):
    lower = np.maximum(first[:, None, :2], second[None, :, :2])
    upper = np.minimum(first[:, None, 2:], second[None, :, 2:])
    intersect = np.clip(upper - lower, a_min=0, a_max=None).prod(axis=2)
    first_area = (first[:, 2:] - first[:, :2]).prod(axis=1)
    second_area = (second[:, 2:] - second[:, :2]).prod(axis=1)
    return intersect / (first_area[:, None] + second_area[None, :] - intersect)


def match_boxes(ref, pred, threshold):
    overlap = iou(ref, pred)
    valid = overlap >= threshold
    first, second = linear_sum_assignment(valid * (1 + min(valid.shape) + overlap), maximize=True)
    return int(valid[first, second].sum())


def ranked_nms(boxes, scores, width, height):
    boxes = np.array(boxes, dtype=float).reshape(-1, 4)
    scores = np.asarray(scores, dtype=float)
    if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
        raise ValueError("Nonfinite box proposals")
    boxes = np.clip(boxes, 0, [width, height, width, height])
    keep = np.flatnonzero((boxes[:, 2:] > boxes[:, :2]).all(axis=1))
    pending = keep[np.argsort(-scores[keep], kind="stable")]
    chosen = []
    while pending.size and len(chosen) < 8:
        chosen.append(pending[0])
        pending = pending[1:][iou(boxes[pending[:1]], boxes[pending[1:]])[0] <= NMS_THRESHOLD]
    return boxes[chosen]


def reference_boxes(text, image_size, count):
    values = np.array([line.split() for line in text.splitlines() if line.strip()], dtype=float)
    if values.shape != (count, 5) or not np.isfinite(values).all() or np.any(values[:, 0] != 0):
        raise ValueError("Unexpected box reference records")
    center = values[:, 1:3]
    half = values[:, 3:] / 2
    scale = np.asarray(image_size * 2)
    boxes = np.clip(np.column_stack((center - half, center + half)), 0, 1) * scale
    if not (boxes[:, 2:] > boxes[:, :2]).all():
        raise ValueError("Degenerate box reference after clipping")
    return boxes


def fixed_grid(pixels, background):
    ys, xs = [np.linspace(0, span, 5, dtype=int) for span in pixels.shape]
    boxes, scores = [], []
    for y0, y1 in zip(ys, ys[1:]):
        for x0, x1 in zip(xs, xs[1:]):
            if x0 < x1 and y0 < y1:
                boxes.append([x0, y0, x1, y1])
                scores.append(abs(pixels[y0:y1, x0:x1].mean() - background))
    return ranked_nms(boxes, scores, pixels.shape[1], pixels.shape[0])


def slic_boxes(image, background):
    width, height = image.size
    side = math.ceil(max(width, height) * 1.12)
    pad = (side - width) // 2, (side - height) // 2
    canvas = Image.new("L", (side, side), int(background))
    canvas.paste(image, pad)
    pixels = np.asarray(canvas.resize((224, 224), Image.Resampling.BICUBIC), dtype=np.float32)
    segments = slic(pixels / 255, n_segments=16, compactness=.08, sigma=1, channel_axis=None,
                    start_label=0, enforce_connectivity=True)
    energy = abs(pixels - int(background))
    boxes, scores = [], []
    for label in np.unique(segments):
        mask = segments == label
        area = int(mask.sum())
        if .005 * pixels.size <= area <= .8 * pixels.size:
            yy, xx = np.where(mask)
            boxes.append([xx.min(), yy.min(), xx.max() + 1, yy.max() + 1])
            scores.append(float(energy[mask].mean() * math.sqrt(area)))
    if len(boxes) < 4:
        boxes = [[0, 0, 112, 112], [112, 0, 224, 112], [0, 112, 112, 224], [112, 112, 224, 224]]
        scores = [4, 3, 2, 1]
    original = np.asarray(boxes) * (side / 224) - np.asarray(pad * 2)
    return ranked_nms(original, scores, width, height)


def view(image, roi, mode):
    if mode == "defocus":
        return image.filter(ImageFilter.GaussianBlur(1))
    if mode == "motion":
        axis = hashlib.sha256(roi.encode()).digest()[0] % 2
        pixels = np.asarray(image, dtype=np.float32)
        padding = [(2, 2) if i == axis else (0, 0) for i in range(2)]
        shifted = np.lib.stride_tricks.sliding_window_view(np.pad(pixels, padding, mode="edge"), 5, axis=axis)
        return Image.fromarray(np.rint(shifted.mean(-1)).astype(np.uint8))
    return image


def sample_rows(manifest):
    def seeded(value):
        return hashlib.sha256(f"42:{value}".encode()).hexdigest()
    ordered = manifest.assign(day_order=manifest.day.map(seeded), roi_order=manifest.ROI.map(seeded))
    ordered = ordered.sort_values(["genus", "day_order", "roi_order"])
    ordered["within_day"] = ordered.groupby(["genus", "day"]).cumcount()
    return (ordered.sort_values(["genus", "within_day", "day_order", "roi_order"])
            .groupby("genus", sort=True).head(100)[list(manifest.columns)].reset_index(drop=True))


def freeze_inputs():
    leaderboard_path = BACKBONES / "leaderboard.json"
    leaderboard = json.loads(leaderboard_path.read_text())
    verified = json.loads((BACKBONES / "verification.json").read_text())["replayed"]
    if len(leaderboard) != 7 or set(verified) != set(leaderboard) or any(item["promote"] for item in leaderboard.values()):
        raise ValueError("Backbone screen must verify a completed no-promotion decision")
    audit = json.loads((SOURCE / "audit.json").read_text())
    archive = SOURCE / f"sams_{audit['revision'][:7]}.zip"
    manifest = SOURCE / "manifest.csv"
    if digest(archive) != audit["archive_sha256"] or digest(manifest) != audit["manifest_sha256"]:
        raise ValueError("Scottish source hash mismatch")
    rows = sample_rows(pd.read_csv(manifest))
    if len(rows) != 400 or rows.ROI.duplicated().any() or rows.published_split.eq("test").any():
        raise ValueError("Expected 400 unique, independently annotated images")
    metadata = json.loads((WEIGHTS / "model.json").read_text(encoding="utf-8-sig"))
    if digest(WEIGHTS / "model.safetensors") != metadata["sha256"]:
        raise ValueError("Detector checksum mismatch")
    data = rows.to_csv(index=False).encode("utf-8")
    config = {
        "backbone_decision": "retain Swin-Tiny",
        "backbone_leaderboard_sha256": digest(leaderboard_path),
        "source": audit,
        "scoring_sha256": hashlib.sha256(data).hexdigest(),
        "checkpoint": metadata,
        "processor_hashes": {p.name: digest(p) for p in sorted(WEIGHTS.iterdir()) if
                             p.is_file() and p.suffix in (".json", ".txt")},
        "prompt": PROMPT, "box_threshold": BOX_THRESHOLD, "text_threshold": TEXT_THRESHOLD,
        "nms_threshold": NMS_THRESHOLD, "budget": 8, "primary_iou": .30,
        "seed": 42, "transformers": "4.57.3", "torch": torch.__version__,
        "runner_sha256": digest(Path(__file__)), "runtime_sha256": digest(OUT / "runtime_wheels.json"),
        "modes": list(MODES), "defocus_radius": 1, "motion_kernel": 5,
        "calibration_rows": 0, "reserved_test_evaluated": False, "da_flowcam_evaluated": False,
    }
    frozen = OUT / "config.json"
    if frozen.exists() and json.loads(frozen.read_text()) != config:
        raise ValueError("Frozen extractor experiment inputs changed")
    write_json(frozen, config)
    (OUT / "manifest.csv").write_bytes(data)
    return archive, rows


@torch.inference_mode()
def detect(model, processor, image):
    features = processor(images=image.convert("RGB"), text=PROMPT, return_tensors="pt").to("cuda")
    output = model(**features)
    ids = features["input_ids"][0].tolist()
    terms = processor.tokenizer.convert_ids_to_tokens(ids)
    lexical = [i for i, term in enumerate(terms)
               if ids[i] not in processor.tokenizer.all_special_ids and any(c.isalpha() for c in term)]
    if not lexical:
        raise ValueError("Prompt produced no lexical tokens")
    probabilities = output.logits[0].sigmoid()
    score = probabilities[:, lexical].max(dim=1).values
    keep = (probabilities.max(dim=1).values >= BOX_THRESHOLD) & (score >= TEXT_THRESHOLD)
    boxes = box_convert(output.pred_boxes[0, keep], "cxcywh", "xyxy")
    boxes = boxes.cpu().numpy() * np.array([image.width, image.height] * 2)
    return ranked_nms(boxes, score[keep].cpu().numpy(), image.width, image.height)


def score_crops(archive_path, rows, processor, model):
    totals = []
    started = perf_counter()
    input_hash = digest(OUT / "config.json")
    with ZipFile(archive_path) as archive:
        for mode in MODES:
            path = OUT / f"{mode}_proposals.json"
            if path.exists():
                saved = json.loads(path.read_text())
                batch = saved["rows"]
                if saved["config_sha256"] != input_hash or [row["ROI"] for row in batch] != rows.ROI.tolist():
                    raise ValueError(f"Saved proposal inputs changed in {mode}")
            else:
                batch = []
                for row in rows.itertuples(index=False):
                    with archive.open(row.path) as stream, Image.open(stream) as raw:
                        image = view(raw.convert("L"), row.ROI, mode)
                    pixels = np.asarray(image)
                    background = np.median(pixels[np.ix_([0, -1], [0, -1])])
                    proposals = {
                        "dino": detect(model, processor, image),
                        "slic": slic_boxes(image, background),
                        "contrast": fixed_grid(pixels, background),
                    }
                    ref = reference_boxes(archive.read(row.annotations).decode("utf-8-sig"), image.size, row.count)
                    batch.append({"ROI": row.ROI, "reference": ref.tolist(),
                                  **{key: value.tolist() for key, value in proposals.items()}})
                    if len(batch) % 50 == 0:
                        print(mode, len(batch), "/", len(rows), "crops", flush=True)
                write_json(path, {"config_sha256": input_hash, "rows": batch})
            for row, item in zip(rows.itertuples(index=False), batch, strict=True):
                ref = np.asarray(item["reference"], dtype=float).reshape(-1, 4)
                if len(ref) != row.count:
                    raise ValueError("Reference box count changed")
                for method in METHODS:
                    boxes = np.asarray(item[method], dtype=float).reshape(-1, 4)
                    for k in (2, 8):
                        for threshold in (.30, .50):
                            pred = boxes[:k]
                            matched = match_boxes(ref, pred, threshold)
                            totals.append((row.ROI, row.day, row.genus, row.count, mode,
                                           method, k, threshold, len(pred), matched))
    return pd.DataFrame(totals, columns=[
        "ROI", "day", "genus", "count", "mode", "method", "budget", "iou", "proposed", "matched"
    ]), perf_counter() - started


def bootstrap(rows, competitor):
    collection = rows.pivot(index=["ROI", "day", "genus", "count"], columns="method", values="matched").reset_index()
    delta = collection.dino - collection[competitor]
    days, day_index = np.unique(collection.day, return_inverse=True)
    genera, genus_index = np.unique(collection.genus, return_inverse=True)
    group_delta = np.zeros((len(days), len(genera)))
    group_ref = np.zeros_like(group_delta)
    np.add.at(group_delta, (day_index, genus_index), delta)
    np.add.at(group_ref, (day_index, genus_index), collection["count"])
    weights = np.random.default_rng(42).multinomial(len(days), np.full(len(days), 1 / len(days)), size=2000)
    denominator = weights @ group_ref
    valid = np.all(denominator > 0, axis=1)
    draws = ((weights[valid] @ group_delta) / denominator[valid]).mean(axis=1)
    return np.quantile(draws, [.025, .975]).tolist()


def report(totals, rows, seconds):
    records = []
    for (mode, method, budget, threshold), group in totals.groupby(["mode", "method", "budget", "iou"]):
        counts = group.groupby("genus")[["matched", "count"]].sum()
        ranges = pd.cut(group["count"], [0, 2, 5, 8, np.inf], labels=["1-2", "3-5", "6-8", "9+"])
        by_count = group.groupby(ranges, observed=True)[["matched", "count"]].sum()
        records.append({
            "mode": mode, "method": method, "budget": int(budget), "iou": float(threshold),
            "macro_genus_recall": float((counts.matched / counts["count"]).mean()),
            "recall_by_genus": (counts.matched / counts["count"]).to_dict(),
            "recall_by_count": (by_count.matched / by_count["count"]).to_dict(),
            "unmatched_per_crop": float((group.proposed - group.matched).mean()),
            "proposals_per_crop": float(group.proposed.mean()),
            "empty_crops": int(group.proposed.eq(0).sum()),
        })
    main = {(d["mode"], d["method"]): d for d in records if d["budget"] == 8 and d["iou"] == .30}
    clean = totals.query("mode == 'clean' and budget == 8 and iou == .30")
    comparison = {}
    for control in ("slic", "contrast"):
        gain = {mode: main[mode, "dino"]["macro_genus_recall"] - main[mode, control]["macro_genus_recall"]
                for mode in MODES}
        intervals = bootstrap(clean, control)
        fp = main["clean", "dino"]["unmatched_per_crop"] - main["clean", control]["unmatched_per_crop"]
        comparison[control] = {"gain": gain, "paired_clean_95": intervals, "unmatched_delta": fp,
                               "pass": gain["clean"] >= .05 and intervals[0] > 0 and fp <= .25
                               and all(gain[mode] >= -.02 for mode in ("defocus", "motion"))}
    support = {}
    for name, group in rows.groupby("genus"):
        counts = group.day.value_counts()
        support[name] = {
            "days": len(counts), "effective_days": float(counts.sum() ** 2 / (counts ** 2).sum()),
            "top8_recall_ceiling": float(group["count"].clip(upper=8).sum() / group["count"].sum())
        }
    write_json(OUT / "metrics.json", {
        "comparison": comparison, "pass": all(d["pass"] for d in comparison.values()),
        "records": records, "support": support, "crops": len(rows),
        "shared_days": int(rows.day.nunique()), "runtime_seconds": seconds,
    })
    print(json.dumps(comparison, indent=2), flush=True)


def check_geometry():
    boxes = np.array([[0., 0., 8., 8.], [7., 7., 15., 15.]])
    assert match_boxes(boxes, boxes, .50) == 2
    assert match_boxes(boxes, boxes[[0, 0]], .50) == 1
    assert match_boxes(boxes, np.empty((0, 4)), .50) == 0
    assert len(ranked_nms(boxes[[0, 0, 1]], [.9, .8, .7], 16, 16)) == 2
    np.testing.assert_allclose(reference_boxes("0 0.5 0.5 0.5 0.5", (32, 16), 1), [[8, 4, 24, 12]])


if __name__ == "__main__":
    check_geometry()
    if "--check" not in sys.argv:
        if not torch.cuda.is_available() or shutil.disk_usage(OUT).free < 10 * 2**30:
            raise RuntimeError("CUDA and a 10 GiB disk floor are required")
        archive, rows = freeze_inputs()
        sys.path.insert(0, str(OUT / "runtime"))
        from transformers import AutoProcessor, GroundingDinoForObjectDetection
        processor = AutoProcessor.from_pretrained(WEIGHTS, local_files_only=True)
        model = GroundingDinoForObjectDetection.from_pretrained(
            WEIGHTS, local_files_only=True, use_safetensors=True, disable_custom_kernels=True
        ).eval().cuda()
        totals, seconds = score_crops(archive, rows, processor, model)
        totals.to_csv(OUT / "per_crop.csv", index=False)
        report(totals, rows, seconds)
