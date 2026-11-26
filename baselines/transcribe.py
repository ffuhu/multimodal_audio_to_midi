"""Transcribe every audio file of one split with one model, writing {out}/{fragment}.mid.

Usage: python -m baselines.transcribe --model kong --manifest data/maestro_manifest.csv --split test --out outputs/x
Files that already exist are skipped, so an interrupted run can simply be restarted.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]  # repository root
DEVICE = "cuda"

# Inference settings: each model's own published defaults. Nothing here was tuned.
SETTINGS = {
    # Transkun V2: default checkpoint shipped with the pip package `transkun`.
    "transkun": {"conf": "2.0.conf", "weights": "2.0.pt"},
    # Kong et al. (ByteDance): defaults of the pip package `piano_transcription_inference`.
    "kong": {"model_type": "Note_pedal", "checkpoint": ROOT / "checkpoints/kong_note_pedal.pth",
             "segment_samples": 160000, "onset_threshold": 0.3, "offset_threshold": 0.3,
             "frame_threshold": 0.1, "pedal_offset_threshold": 0.2},
    # Edwards et al.: same code and thresholds as Kong; this checkpoint has no pedal head.
    "edwards": {"model_type": "Regress_onset_offset_frame_velocity_CRNN", "checkpoint": ROOT / "checkpoints/edwards_aug.pth",
                "segment_samples": 160000, "onset_threshold": 0.3, "offset_threshold": 0.3,
                "frame_threshold": 0.1, "pedal_offset_threshold": 0.2},
    # hFT-Transformer (Sony): settings of the authors' evaluation/EXE-EVALUATION-MAESTRO.sh.
    "hft": {"repo": ROOT / "third_party/hFT-Transformer",
            "checkpoint": ROOT / "checkpoints/hft/checkpoint/MAESTRO-V3/model_016_003.pkl",
            "thred_onset": 0.5, "thred_offset": 0.5, "thred_mpe": 0.5},
    # YourMT3+: default model of the authors' Hugging Face demo, "YPTF.MoE+Multi (noPS)". It does not predict velocity.
    "yourmt3": {"repo": ROOT / "third_party/YourMT3_space",
                "args": ["mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops@last.ckpt",
                         "-p", "2024", "-tk", "mc13_full_plus_256", "-dec", "multi-t5", "-nl", "26", "-enc", "perceiver-tf",
                         "-sqr", "1", "-ff", "moe", "-wf", "4", "-nmoe", "8", "-kmoe", "2", "-act", "silu", "-epe", "rope",
                         "-rp", "1", "-ac", "spec", "-hop", "300", "-atc", "1", "-pr", "16"]},
}


# Each load_* function builds the model once and returns transcribe(audio_path, midi_path).

def load_transkun(cfg):
    import moduleconf
    import soundfile as sf
    import soxr
    import transkun
    from transkun.Data import writeMidi

    pretrained = Path(transkun.__file__).parent / "pretrained"
    conf = moduleconf.parseFromFile(str(pretrained / cfg["conf"]))["Model"]
    model = conf.module.TransKun(conf=conf.config).to(DEVICE)
    model.load_state_dict(torch.load(pretrained / cfg["weights"], map_location=DEVICE)["state_dict"], strict=True)
    model.eval()

    def transcribe(audio_path, midi_path):
        audio, sr = sf.read(audio_path, dtype="float32", always_2d=True)  # keeps stereo, as Transkun expects
        if sr != model.fs:
            audio = soxr.resample(audio, sr, model.fs)
        notes = model.transcribe(torch.from_numpy(audio).to(DEVICE), discardSecondHalf=False)
        writeMidi(notes).write(str(midi_path))

    return transcribe


def load_kong(cfg):
    """Used for both Kong et al. and Edwards et al.: only the network class and the checkpoint differ."""
    import librosa
    from piano_transcription_inference import PianoTranscription, config, models

    # We skip PianoTranscription.__init__ on purpose: it re-downloads Kong's weights over any checkpoint
    # smaller than 160 MB (Edwards is 104 MB) and loads weights with strict=False, which hides mismatches.
    t = PianoTranscription.__new__(PianoTranscription)
    t.segment_samples = cfg["segment_samples"]
    t.frames_per_second = config.frames_per_second
    t.classes_num = config.classes_num
    t.onset_threshold = cfg["onset_threshold"]
    t.offset_threshod = cfg["offset_threshold"]  # (sic) the package spells the attribute this way
    t.frame_threshold = cfg["frame_threshold"]
    t.pedal_offset_threshold = cfg["pedal_offset_threshold"]
    t.model = getattr(models, cfg["model_type"])(frames_per_second=t.frames_per_second, classes_num=t.classes_num)
    t.model.load_state_dict(torch.load(cfg["checkpoint"], map_location=DEVICE)["model"], strict=True)
    t.model.to(DEVICE).eval()

    def transcribe(audio_path, midi_path):
        audio, _ = librosa.load(audio_path, sr=config.sample_rate, mono=True, res_type="kaiser_best")
        t.transcribe(audio, str(midi_path))

    return transcribe


def load_hft(cfg):
    sys.path.insert(0, str(cfg["repo"]))  # hFT is not a pip package: import it from its cloned repo
    from model import amt

    config = json.load(open(cfg["repo"] / "corpus/config.json"))
    config["input"]["min_value"] = float(np.log(config["feature"]["log_offset"]))  # as in the repo's corpus/make_dataset.py
    model = amt.AMT(config, str(cfg["checkpoint"]))
    thresholds = {k: cfg[k] for k in ["thred_onset", "thred_offset", "thred_mpe"]}

    def transcribe(audio_path, midi_path):
        # Second-stage output in "combination" mode, as in the authors' MAESTRO evaluation script.
        onset, offset, mpe, velocity = model.transcript(model.wav2feature(audio_path), mode="combination")[4:]
        notes = model.mpe2note(a_onset=onset, a_offset=offset, a_mpe=mpe, a_velocity=velocity, **thresholds,
                               mode_velocity="ignore_zero", mode_offset="shorter")
        model.note2midi([n for n in notes if n["offset"] > n["onset"]], str(midi_path))  # drop zero-length notes

    return transcribe


def load_yourmt3(cfg):
    os.chdir(cfg["repo"])  # the demo code finds its checkpoints and output folder relative to its own root
    sys.path[:0] = [str(cfg["repo"] / "amt/src"), str(cfg["repo"])]
    import pretty_midi
    from model_helper import load_model_checkpoint
    from model_helper import transcribe as yourmt3_transcribe

    model = load_model_checkpoint(args=cfg["args"], device=DEVICE)

    def transcribe(audio_path, midi_path):
        out = yourmt3_transcribe(model, {"filepath": audio_path, "track_name": f"{os.getpid()}_{Path(midi_path).stem}"})
        # YourMT3 is multi-instrument: count every pitched note as piano and drop drum notes.
        pm = pretty_midi.PrettyMIDI(out)
        piano = pretty_midi.Instrument(program=0)
        piano.notes = [n for inst in pm.instruments if not inst.is_drum for n in inst.notes]
        merged = pretty_midi.PrettyMIDI()
        merged.instruments.append(piano)
        merged.write(str(midi_path))
        os.remove(out)

    return transcribe


LOADERS = {"transkun": load_transkun, "kong": load_kong, "edwards": load_kong, "hft": load_hft, "yourmt3": load_yourmt3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=LOADERS)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--limit", type=int, help="only the first N files (quick test)")
    args = ap.parse_args()
    assert torch.cuda.is_available(), "a GPU is required (hFT would otherwise silently run on the CPU)"

    files = pd.read_csv(args.manifest)
    files = files[files.split == args.split].head(args.limit)
    assert len(files) > 0, f"no files with split '{args.split}' in {args.manifest}"
    out = args.out.resolve()  # absolute, because YourMT3 changes the working directory
    out.mkdir(parents=True, exist_ok=True)

    torch.set_grad_enabled(False)
    transcribe = LOADERS[args.model](SETTINGS[args.model])
    for i, row in enumerate(files.itertuples(), start=1):
        midi_path = out / f"{row.fragment}.mid"
        if midi_path.exists():
            continue
        t0 = time.time()
        tmp_path = out / f"{row.fragment}.tmp.mid"
        transcribe(row.audio, tmp_path)
        os.replace(tmp_path, midi_path)  # rename at the end: a killed run never leaves a half-written .mid
        print(f"[{args.model} {i}/{len(files)}] {row.fragment} ({time.time() - t0:.1f} s)", flush=True)


if __name__ == "__main__":
    main()
