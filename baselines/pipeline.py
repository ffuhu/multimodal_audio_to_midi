"""Shared by run_maestro.py and run_r3.py: transcribe with each model, score, and summarise."""
import subprocess
import sys
from pathlib import Path

import pandas as pd

from baselines.metrics import bootstrap_ci, score_folder

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["transkun", "hft", "kong", "edwards", "yourmt3"]
METRICS = ["note_f1", "note_off_f1", "note_off_vel_f1", "frame_f1"]


def run_baseline(manifest, split, out_dir, models, limit=None):
    files = pd.read_csv(manifest)
    files = files[files.split == split].head(limit)
    out_dir = Path(out_dir)

    per_file = []
    for model in models:
        # 1) Transcribe. Each model runs in its own Python process: this frees GPU memory between models,
        #    and hFT and YourMT3 both put a top-level package called `model` on the import path.
        cmd = [sys.executable, "-m", "baselines.transcribe", "--model", model, "--manifest", str(manifest),
               "--split", split, "--out", str(out_dir / model)]
        subprocess.run(cmd + (["--limit", str(limit)] if limit else []), check=True, cwd=ROOT)

        # 2) Score every transcription against the ground truth.
        print(f"Scoring {model} ({len(files)} files)...", flush=True)
        scores = score_folder(files, out_dir / model)
        per_file.append(scores.assign(model=model))
    per_file = pd.concat(per_file)
    per_file.to_csv(out_dir / "per_file.csv", index=False)

    # 3) Summarise: mean over files with a 95% bootstrap CI, for the whole set and for each subset (R3s, R3x).
    summary = []
    for (model, gt), g in per_file.groupby(["model", "gt"], sort=False):
        groups = [("all", g)] + (list(g.groupby("subset")) if g.subset.nunique() > 1 else [])
        for subset, gs in groups:
            for metric in METRICS:
                summary.append({"model": model, "gt": gt, "subset": subset, "metric": metric,
                                **bootstrap_ci(gs, metric, cluster="session")})
    summary = pd.DataFrame(summary)
    summary.to_csv(out_dir / "summary.csv", index=False)

    # Print one table of means per ground-truth convention.
    for gt, g in summary[summary.subset == "all"].groupby("gt", sort=False):
        table = g.pivot(index="model", columns="metric", values="mean").loc[models, METRICS]
        print(f"\nMean F1, ground truth with offsets at {'key release' if gt == 'key' else 'pedal release'} "
              f"({len(files)} files):\n{table.round(4).to_string()}")
    print(f"\nWritten: {out_dir / 'per_file.csv'}, {out_dir / 'summary.csv'} (with 95% CIs and subsets)")
