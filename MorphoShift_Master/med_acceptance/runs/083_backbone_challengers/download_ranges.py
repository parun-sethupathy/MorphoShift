"""Fetch pinned public checkpoints in independently retryable byte ranges."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from urllib.request import urlopen

WEIGHTS = Path(__file__).resolve().parent / "weights"
STRIDE = 8 * 2**20


def fetch(name):
    destination = WEIGHTS / f"{name}.safetensors"
    meta_path = destination.with_suffix(".json")
    if meta_path.exists():
        metadata = json.loads(meta_path.read_text(encoding="utf-8-sig"))
    else:
        repository = f"https://huggingface.co"
        with urlopen(f"{repository}/api/models/timm/{name}?blobs=true", timeout=25) as response:
            catalog = json.load(response)
        asset = next(entry for entry in catalog["siblings"] if entry["rfilename"] == "model.safetensors")
        revision = catalog["sha"]
        metadata = {
            "url": f"{repository}/timm/{name}/resolve/{revision}/model.safetensors",
            "sha256": asset["lfs"]["sha256"], "size": asset["size"], "revision": revision,
        }
        meta_path.write_text(json.dumps(metadata), encoding="utf-8")

    if destination.exists():
        with destination.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == metadata["sha256"]:
                print(name, "already verified", flush=True)
                return

    chunks = WEIGHTS / f"{name}.ranges"
    chunks.mkdir(exist_ok=True)
    size = metadata["size"]

    def transfer(start):
        end = min(size, start + STRIDE) - 1
        length = end - start + 1
        path = chunks / f"{start:010d}.part"
        tail = path.with_suffix(".tail")
        if path.exists() and path.stat().st_size > length:
            path.unlink(missing_ok=True)
        for attempt in range(3):
            saved = path.stat().st_size if path.exists() else 0
            if saved == length:
                return path
            begin = start + saved
            address = f"{metadata['url']}?download=true&segment={begin}-{end}&try={attempt}"
            tail.unlink(missing_ok=True)
            response = subprocess.run([
                "curl.exe", "-fsSL", "--range", f"{begin}-{end}", "--max-time", "45",
                "--write-out", "%{http_code}", "--output", str(tail), address,
            ], capture_output=True, text=True)
            if response.stdout.strip() == "206" and tail.exists() and tail.stat().st_size <= length - saved:
                with path.open("ab") as output, tail.open("rb") as source:
                    shutil.copyfileobj(source, output)
                tail.unlink(missing_ok=True)
                if path.stat().st_size == length:
                    return path
        raise ValueError(f"Incomplete {name} bytes {start}-{end}: {response.stderr.strip()}")

    print(name, f"downloading {size / 2**20:.1f} MiB", flush=True)
    with ThreadPoolExecutor(max_workers=8) as workers:
        files = list(workers.map(transfer, range(0, size, STRIDE)))
    staged = destination.with_suffix(".assembling")
    with staged.open("wb") as output:
        for part in files:
            with part.open("rb") as source:
                shutil.copyfileobj(source, output)
    with staged.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != metadata["sha256"]:
            raise ValueError(f"Publisher SHA256 mismatch: {name}")
    staged.replace(destination)
    for part in files:
        part.unlink()
    chunks.rmdir()
    print(name, "downloaded and verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    parser.add_argument("--weights-dir", type=Path, default=WEIGHTS)
    args = parser.parse_args()
    WEIGHTS = args.weights_dir
    WEIGHTS.mkdir(exist_ok=True)
    failures = []
    for name in args.names:
        if shutil.disk_usage(WEIGHTS).free < 11 * 2**30:
            raise RuntimeError("Insufficient free space above 10 GiB floor")
        try:
            fetch(name)
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            print(name, str(error), getattr(error, "stderr", ""), flush=True)
            failures.append(name)
    if failures:
        raise SystemExit(f"Incomplete checkpoints: {', '.join(failures)}")
