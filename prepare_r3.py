"""Download R3 (audio + MIDI) if needed, correct the ground truth, and write data/r3_manifest.csv.

Usage: python prepare_r3.py --root /path/to/R3_raw
Files come from the Internet Archive item "r3dataset_raw" (FLAC + MIDI, 12.8 GB); files already present are skipped.
The raw files are never modified: corrected MIDI copies go to {root}/midi_corrected/.

Two ground-truth corrections (see README):
  1. Two fragments have one stuck note (missing note-off) that ends after the audio: we cut it at the audio end.
  2. Ten "ls" sessions have MIDI that is 58-900 ms late relative to the audio: we shift each one by a constant
     (data/r3_session_shifts.csv; 2 of these sessions are in the test split).
"""
import argparse
import hashlib
import json
import subprocess
import urllib.request
from pathlib import Path

import mido
import numpy as np
import pandas as pd
import pretty_midi
import soundfile as sf

ITEM = "https://archive.org/download/r3dataset_raw"
METADATA = "https://archive.org/metadata/r3dataset_raw"
FOLDERS = ["r3s_train", "r3s_test", "train", "test"]  # R3s train/test, R3x train/test
STUCK_NOTES = {"rach3_2022-05-30_a01_split2": 89, "rach3_2022-05-30_a01_split4": 89}  # fragment: pitch of the stuck note


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(root):
    """Download every FLAC and MIDI of the four folders, checking each new file's MD5 against the archive."""
    files = json.load(urllib.request.urlopen(METADATA))["files"]
    files = [f for f in files if f["name"].split("/")[0] in FOLDERS and f["name"].endswith((".flac", ".mid"))]
    assert len(files) == 2 * 895, len(files)  # 895 fragments, one FLAC + one MIDI each
    for i, f in enumerate(files, start=1):
        path = root / f["name"]
        if path.exists() and path.stat().st_size == int(f["size"]):
            continue
        print(f"[{i}/{len(files)}] {f['name']}", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-sSL", "--fail", "-o", str(path), f"{ITEM}/{f['name']}"], check=True)
        assert md5(path) == f["md5"], f"MD5 mismatch for {path}: delete it and run again"


def cut_stuck_note(src, dst, end_s, pitch):
    """Copy src to dst with the note-off of the stuck `pitch` moved to end_s. All other events keep their tick."""
    mid = mido.MidiFile(src)
    assert mid.type == 0 and len(mid.tracks) == 1
    tempos = [m.tempo for m in mid.tracks[0] if m.type == "set_tempo"]
    assert len(tempos) == 1, tempos
    end_tick = int(np.floor(end_s * mid.ticks_per_beat * 1e6 / tempos[0]))

    ticks, msgs = np.cumsum([m.time for m in mid.tracks[0]]), list(mid.tracks[0])  # absolute tick of each event
    is_off = lambda m: m.type == "note_off" or (m.type == "note_on" and m.velocity == 0)
    late = [i for i, (t, m) in enumerate(zip(ticks, msgs)) if t > end_tick and is_off(m) and m.note == pitch]
    assert len(late) == 1, [msgs[i] for i in late]
    ticks[late[0]] = end_tick
    ticks[[i for i, m in enumerate(msgs) if m.type == "end_of_track"]] = ticks.max()

    order = np.argsort(ticks, kind="stable")
    track = mido.MidiTrack()
    for prev, i in zip(np.r_[0, ticks[order][:-1]], order):
        track.append(msgs[i].copy(time=int(ticks[i] - prev)))  # back to delta times
    mid.tracks[0] = track
    mid.save(dst)


def shift_midi(src, dst, shift_s):
    """Copy src to dst with every note and controller moved by shift_s (rounded to whole ticks).

    Notes that would start before 0 s are dropped: they have no audio. For each controller (e.g. the pedal)
    the last value before 0 s is kept at 0 s, so the pedal state at the start of the audio is right.
    """
    pm = pretty_midi.PrettyMIDI(str(src))
    assert len(pm.instruments) == 1, len(pm.instruments)
    _, tempi = pm.get_tempo_changes()
    assert len(tempi) == 1, tempi
    tick_s = 60 / (tempi[0] * pm.resolution)
    shift = round(shift_s / tick_s) * tick_s

    src_inst = pm.instruments[0]
    inst = pretty_midi.Instrument(program=src_inst.program, is_drum=src_inst.is_drum, name=src_inst.name)
    kept = [n for n in src_inst.notes if n.start + shift >= 0]
    inst.notes = [pretty_midi.Note(n.velocity, n.pitch, n.start + shift, n.end + shift) for n in kept]
    for number in sorted({c.number for c in src_inst.control_changes}):
        ccs = sorted((c for c in src_inst.control_changes if c.number == number), key=lambda c: c.time)
        before = [c for c in ccs if c.time + shift < 0]
        inst.control_changes += [pretty_midi.ControlChange(number, before[-1].value, 0.0)] if before else []
        inst.control_changes += [pretty_midi.ControlChange(number, c.value, c.time + shift) for c in ccs if c.time + shift >= 0]

    out = pretty_midi.PrettyMIDI(resolution=pm.resolution, initial_tempo=tempi[0])
    out.instruments.append(inst)
    out.write(str(dst))
    return len(src_inst.notes) - len(kept)


ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True, type=Path, help="folder that contains (or will contain) r3s_train/, r3s_test/, train/, test/")
args = ap.parse_args()
root = args.root.resolve()

# 1) Download.
download(root)

# 2) Manifest from our split file. R3s FLACs have a doubled prefix ("rach3_rach3_..."); the MIDI name is the fragment ID.
manifest = pd.read_csv("data/r3_split.csv")
flac_names = ["rach3_" + f if s == "R3s" else f for f, s in zip(manifest.fragment, manifest.subset)]
manifest["audio"] = [str(root / d / f"{n}.flac") for d, n in zip(manifest.folder, flac_names)]
manifest["midi"] = [str(root / d / f"{f}.mid") for d, f in zip(manifest.folder, manifest.fragment)]
assert len(manifest) == 895 and manifest.fragment.is_unique
missing = [p for p in [*manifest.audio, *manifest.midi] if not Path(p).exists()]
assert not missing, f"{len(missing)} files missing, e.g. {missing[:3]}"
manifest = manifest.set_index("fragment")

# 3) Ground-truth corrections, written as copies.
fixed_dir = root / "midi_corrected"
fixed_dir.mkdir(exist_ok=True)

for frag, pitch in STUCK_NOTES.items():
    dst = fixed_dir / f"{frag}.mid"
    cut_stuck_note(manifest.loc[frag, "midi"], dst, sf.info(manifest.loc[frag, "audio"]).duration, pitch)
    manifest.loc[frag, "midi"] = str(dst)
    print(f"{frag}: stuck note {pitch} cut at the audio end")

shifts = pd.read_csv("data/r3_session_shifts.csv")
assert not set(shifts.session) & set(manifest.loc[list(STUCK_NOTES), "session"])  # each file gets at most one fix
for s in shifts.itertuples():
    for frag in manifest.index[manifest.session == s.session]:
        dst = fixed_dir / f"{frag}.mid"
        n_dropped = shift_midi(manifest.loc[frag, "midi"], dst, s.shift_ms / 1000)
        manifest.loc[frag, "midi"] = str(dst)
        print(f"{frag}: shifted by {s.shift_ms:.1f} ms, {n_dropped} notes before 0 s dropped")

manifest = manifest.reset_index()[["fragment", "session", "subset", "split", "audio", "midi"]]
manifest.to_csv("data/r3_manifest.csv", index=False)
print(f"Wrote data/r3_manifest.csv: {manifest.split.value_counts().to_dict()} fragments")
