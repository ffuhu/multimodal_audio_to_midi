"""Reproduce the five baselines zero-shot on the R3 official test split (181 fragments, 32 sessions).

Run prepare_r3.py first. Usage:
    python run_r3.py                      # all five models
    python run_r3.py --models kong hft    # only some models
    python run_r3.py --limit 3            # quick test on the first 3 fragments
"""
import argparse

from baselines.pipeline import MODELS, run_baseline

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
ap.add_argument("--limit", type=int, help="only the first N fragments (quick test)")
args = ap.parse_args()

out_dir = "outputs/r3" if args.limit is None else f"outputs/r3_limit{args.limit}"
run_baseline("data/r3_manifest.csv", split="test", out_dir=out_dir, models=args.models, limit=args.limit)
