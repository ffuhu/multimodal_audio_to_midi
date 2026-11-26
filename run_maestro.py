"""Reproduce the five baselines on the MAESTRO v3 test split (177 pieces).

Run prepare_maestro.py first. Usage:
    python run_maestro.py                      # all five models
    python run_maestro.py --models kong hft    # only some models
    python run_maestro.py --limit 3            # quick test on the first 3 pieces
"""
import argparse

from baselines.pipeline import MODELS, run_baseline

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
ap.add_argument("--limit", type=int, help="only the first N pieces (quick test)")
args = ap.parse_args()

out_dir = "outputs/maestro" if args.limit is None else f"outputs/maestro_limit{args.limit}"
run_baseline("data/maestro_manifest.csv", split="test", out_dir=out_dir, models=args.models, limit=args.limit)
