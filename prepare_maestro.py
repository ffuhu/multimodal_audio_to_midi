"""Download MAESTRO v3 (if needed) and write data/maestro_manifest.csv.

Usage: python prepare_maestro.py --root /path/to/datasets
The dataset ends up in {root}/maestro-v3.0.0/. If it is already there, nothing is downloaded.
The zip is 108 GB (keep about twice that free while unpacking); the download can be resumed by running the script again.
"""
import argparse
import subprocess
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0.zip"

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True, type=Path, help="folder that contains (or will contain) maestro-v3.0.0/")
args = ap.parse_args()
dataset = args.root.resolve() / "maestro-v3.0.0"

# 1) Download and unpack.
if not (dataset / "maestro-v3.0.0.csv").exists():
    zip_path = args.root.resolve() / "maestro-v3.0.0.zip"
    args.root.mkdir(parents=True, exist_ok=True)
    if not zipfile.is_zipfile(zip_path):  # missing or incomplete (a complete zip ends with its file index)
        subprocess.run(["curl", "-L", "-C", "-", "-o", str(zip_path), URL], check=True)  # -C -: resume a partial download
    print("Unpacking...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(args.root.resolve())
    print(f"Done. You can delete {zip_path}")

# 2) Manifest: one row per piece, with absolute paths. Every piece is its own "session" (bootstrap cluster).
meta = pd.read_csv(dataset / "maestro-v3.0.0.csv")
manifest = pd.DataFrame({
    "fragment": [Path(p).stem for p in meta.midi_filename],
    "session": [Path(p).stem for p in meta.midi_filename],
    "subset": "MAESTRO",
    "split": meta.split,
    "audio": [str(dataset / p) for p in meta.audio_filename],
    "midi": [str(dataset / p) for p in meta.midi_filename],
})

# 3) Checks: the published counts (1276 pieces: 962 train / 137 validation / 177 test) and that every file exists.
assert len(manifest) == 1276 and manifest.fragment.is_unique
assert manifest.split.value_counts().to_dict() == {"train": 962, "validation": 137, "test": 177}
missing = [p for p in [*manifest.audio, *manifest.midi] if not Path(p).exists()]
assert not missing, f"{len(missing)} files missing, e.g. {missing[:3]}"

Path("data").mkdir(exist_ok=True)
manifest.to_csv("data/maestro_manifest.csv", index=False)
print(f"Wrote data/maestro_manifest.csv ({len(manifest)} pieces, {(manifest.split == 'test').sum()} in test)")
