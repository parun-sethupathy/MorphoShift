"""Stream the frozen Med pilot and cache shared Swin features in resumable batches."""

import argparse
import hashlib
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torchvision.models import swin_t

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
PRELOCK = RUNS.parent.parent / 'prelock'
SOURCE = Path(r'C:\Users\prune\OneDrive\Desktop\Project II CBM\MedPlanktonSet') / 'IFCB_images.zip'
WEIGHTS = PRELOCK / 'cache/torch/hub/checkpoints/swin_t-704ceda3.pth'
SAMPLE = RUNS / '015_spatial_arch1_seed42/sample_manifest.csv'
FLOOR = 10 * 2**30
CACHE_CAP = 2 * 2**30
CHUNK = 32
sys.path.insert(0, str(RUNS / '021_layered_grid'))
from grid_measurements import measure


def digest(path, kind='sha256'):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, kind).hexdigest()


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def manifest():
    cfg = json.loads((RUNS / '021_layered_grid/config.json').read_text(encoding='utf-8'))
    sha = digest(SAMPLE)
    if sha != cfg['source_sha256']['sample_manifest.csv']:
        raise ValueError('Pilot manifest hash changed')
    frame = pd.read_csv(SAMPLE)
    if frame.role.value_counts().to_dict() != {'source_train': 4000, 'source_valid': 1000, 'development': 1000}:
        raise ValueError('Unexpected pilot role counts')
    if frame.ROI.duplicated().any() or frame.groupby('day_group').role.nunique().max() != 1:
        raise ValueError('Duplicate ROI or station-day overlap')
    return frame.sort_values('role', key=lambda x:x.map({'source_train':0, 'source_valid':1, 'development':2}),
                             kind='stable').reset_index(drop=True)


def encoder():
    if not torch.cuda.is_available() or '4050' not in torch.cuda.get_device_name():
        raise RuntimeError('Expected local CUDA RTX 4050')
    net = swin_t(weights=None)
    net.load_state_dict(torch.load(WEIGHTS, map_location='cpu', weights_only=True))
    net.head = torch.nn.Identity()
    return net.requires_grad_(False).eval().cuda()


@torch.inference_mode()
def encode(net, images, batch):
    if not images:
        return np.empty((0,768), dtype=np.float16), batch
    outputs = []
    offset = 0
    while offset < len(images):
        try:
            x = torch.as_tensor(np.stack(images[offset:offset+batch]), device='cuda', dtype=torch.float32)[:,None] / 255
            mean = x.new_tensor([.485, .456, .406])[None,:,None,None]
            std = x.new_tensor([.229, .224, .225])[None,:,None,None]
            with torch.autocast('cuda', dtype=torch.float16):
                y = net((x - mean) / std)
            outputs.append(y.to(device='cpu', dtype=torch.float16).numpy())
            offset += len(y)
        except torch.cuda.OutOfMemoryError:
            if batch <= 2:
                raise
            batch //= 2
            x = None
            torch.cuda.empty_cache()
    return np.concatenate(outputs), batch


def make_chunk(net, rows, archive, batch, stress):
    canvases, patches, positions = [], [], []
    areas, targets = [], []
    for k, row in enumerate(rows.itertuples(index=False)):
        with archive.open(row.archive_path) as handle, Image.open(handle) as image:
            gray = image.convert('L')
        if stress:
            x = np.asarray(gray).astype(np.float32) / 255
            if stress == 'brightness':
                x += .08
            else:
                rng = np.random.default_rng(int.from_bytes(hashlib.sha256(row.ROI.encode()).digest()[:8], 'little'))
                x += rng.normal(0, .02, x.shape)
            gray = Image.fromarray(np.rint(np.clip(x, 0, 1) * 255).astype(np.uint8))
        grid = measure(gray)
        canvases.append(grid.canvas)
        areas.append(np.column_stack((grid.areas.sum(axis=1), grid.areas)))
        targets.append(np.concatenate((grid.parent_values[:,None], grid.fine_values), axis=1))
        for p in range(4):
            for j in range(5):
                if areas[-1][p,j]:
                    crop = grid.crop(p, j-1 if j else None)
                    patches.append(np.asarray(crop.resize((224,224), Image.Resampling.BICUBIC)))
                    positions.append((k,p,j))
    whole, batch = encode(net, canvases, batch)
    local_flat, batch = encode(net, patches, batch)
    local = np.zeros((len(rows),4,5,768), dtype=np.float16)
    if positions:
        local[tuple(np.asarray(positions).T)] = local_flat
    return dict(ROI=rows.ROI.astype(str).to_numpy(dtype='U'), whole=whole, local=local,
                areas=np.asarray(areas), targets=np.asarray(targets, dtype=np.float32)), batch


def main(stress, probe_only):
    frame = manifest()
    config = {'sample_sha256': digest(SAMPLE), 'image_zip_md5': digest(SOURCE, 'md5'),
              'weights_sha256': digest(WEIGHTS), 'extract_sha256': digest(Path(__file__)),
              'measurement_sha256': digest(RUNS / '021_layered_grid/grid_measurements.py'),
              'chunk_size': CHUNK, 'device': 'RTX 4050', 'stress': stress}
    if config['image_zip_md5'] != '545596d0ec137e70b44cdddf5d28bec5':
        raise ValueError('Image ZIP MD5 changed')
    if stress:
        frame = frame[frame.role.eq('source_valid')].sample(n=256, random_state=42).reset_index(drop=True)
    path = HERE / (stress or 'clean')
    path.mkdir(exist_ok=True)
    cfg_path = path / 'config.json'
    if cfg_path.exists() and json.loads(cfg_path.read_text(encoding='utf-8')) != config:
        raise ValueError('Extraction config changed')
    write_json(cfg_path, config)
    net = encoder()
    if probe_only:
        frame = frame.iloc[:256]
    batch, count = 8, 0
    start = time.perf_counter()
    start_count = 0
    with zipfile.ZipFile(SOURCE) as archive:
        for offset in range(0, len(frame), CHUNK):
            rows = frame.iloc[offset:offset+CHUNK]
            dest = path / f'{offset:05d}.npz'
            if dest.exists():
                with np.load(dest) as saved:
                    if saved['ROI'].tolist() != rows.ROI.tolist():
                        raise ValueError(f'Cache ROI order changed at {offset}')
                count += len(rows)
                start_count += len(rows)
                continue
            if shutil.disk_usage(HERE).free < FLOOR + 2**20 or sum(p.stat().st_size for p in HERE.rglob('*.npz')) > CACHE_CAP - 2**20:
                raise RuntimeError('Disk floor or cache cap reached')
            item, batch = make_chunk(net, rows, archive, batch, stress)
            if not all(np.isfinite(item[k]).all() for k in ('whole','local','targets')):
                raise ValueError(f'Nonfinite feature at {offset}')
            with dest.with_suffix('.tmp').open('wb') as handle:
                np.savez(handle, **item)
            dest.with_suffix('.tmp').replace(dest)
            count += len(rows)
            if count % 256 == 0 or count == len(frame):
                elapsed = time.perf_counter() - start
                projected = elapsed / (count - start_count) * (6000 if not stress else 256)
                peak = torch.cuda.max_memory_allocated() / 2**30
                write_json(path / 'progress.json', {'rows': count, 'seconds_this_session': elapsed,
                                                    'projected_seconds': projected, 'peak_gpu_gib': peak, 'batch': batch})
                print(f'{count}/{len(frame)} images, {elapsed:.1f}s, GPU peak {peak:.2f} GiB', flush=True)
                if projected > 12 * 3600:
                    raise RuntimeError('Projected extraction exceeds 12 hours')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stress', choices=['brightness', 'noise'])
    parser.add_argument('--probe', action='store_true')
    args = parser.parse_args()
    main(args.stress, args.probe)
