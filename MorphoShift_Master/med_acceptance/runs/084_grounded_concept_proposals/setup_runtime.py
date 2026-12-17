"""Unpack verified PyPI wheels locally without moving Windows temp directories."""

from io import BytesIO
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

OUT = Path(__file__).resolve().parent
PACKAGES = {
    "transformers": ("4.57.3", "py3-none-any.whl"),
    "huggingface-hub": ("0.36.0", "py3-none-any.whl"),
    "tokenizers": ("0.22.2", "cp39-abi3-win_amd64.whl"),
}


if __name__ == "__main__":
    manifest = {}
    for name, (version, wheel_tag) in PACKAGES.items():
        with urlopen(f"https://pypi.org/pypi/{name}/{version}/json", timeout=25) as stream:
            info = json.load(stream)
        asset = next(item for item in info["urls"] if item["filename"].endswith(wheel_tag))
        with urlopen(asset["url"], timeout=120) as stream:
            content = stream.read()
        if hashlib.sha256(content).hexdigest() != asset["digests"]["sha256"]:
            raise ValueError(f"PyPI checksum mismatch: {name}")
        with ZipFile(BytesIO(content)) as wheel:
            wheel.extractall(OUT / "runtime")
        manifest[name] = {key: asset[key] for key in ("filename", "url", "digests")}
        print("Prepared", asset["filename"], flush=True)
    (OUT / "runtime_wheels.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
