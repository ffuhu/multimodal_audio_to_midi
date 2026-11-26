"""Evaluation: MIDI files in, metrics out. The same code scores every model on both datasets."""
import mir_eval
import numpy as np
import pandas as pd
import pretty_midi

FRAME_FPS = 100  # frame metric uses 10 ms frames
SUSTAIN_THRESHOLD = 64  # sustain pedal (MIDI CC64) is "down" when its value is >= 64


def sustain_intervals(pm):
    """[down, up] times of the sustain pedal. A pedal still down at the end is closed at the end of the file."""
    events = sorted((c.time, c.value >= SUSTAIN_THRESHOLD)
                    for inst in pm.instruments for c in inst.control_changes if c.number == 64)
    intervals, down_at = [], None
    for t, down in events:
        if down and down_at is None:
            down_at = t
        elif not down and down_at is not None:
            intervals.append((down_at, t))
            down_at = None
    if down_at is not None:
        intervals.append((down_at, pm.get_end_time()))
    return np.array(intervals, dtype=float).reshape(-1, 2)


def load_notes(path, pedal_extend):
    """Read a MIDI file as (intervals [N, 2] in s, pitches [N], velocities [N]), sorted by onset.

    pedal_extend=False: a note ends when the key is released.
    pedal_extend=True: a note released while the sustain pedal is down lasts until the pedal is released,
    but never past the next onset of the same pitch (the MAESTRO convention).
    """
    pm = pretty_midi.PrettyMIDI(str(path))
    notes = sorted((n.start, n.end, n.pitch, n.velocity) for inst in pm.instruments for n in inst.notes)
    arr = np.array(notes, dtype=float).reshape(-1, 4)
    intervals, pitches, velocities = arr[:, :2].copy(), arr[:, 2].astype(int), arr[:, 3]
    if pedal_extend:
        for down, up in sustain_intervals(pm):
            held = (intervals[:, 1] >= down) & (intervals[:, 1] < up)
            intervals[held, 1] = up
        for p in np.unique(pitches):
            idx = np.flatnonzero(pitches == p)  # notes of this pitch, in onset order
            next_onsets = intervals[idx[1:], 0]
            intervals[idx[:-1], 1] = np.maximum(arr[idx[:-1], 1], np.minimum(intervals[idx[:-1], 1], next_onsets))
    return intervals, pitches, velocities


def piano_roll(intervals, pitches, n_frames):
    roll = np.zeros((128, n_frames), dtype=bool)
    for (on, off), p in zip(intervals, pitches):
        on_f = int(round(on * FRAME_FPS))
        roll[p, on_f:max(int(round(off * FRAME_FPS)), on_f + 1)] = True  # every note covers at least one frame
    return roll


def note_metrics(ref, est):
    """Precision, recall and F1 of an estimate against a reference (both from load_notes).

    note:          onset within 50 ms and same pitch (mir_eval defaults)
    note_off:      ... and offset within 20% of the note duration (or 50 ms, whichever is larger)
    note_off_vel:  ... and velocity close after rescaling (mir_eval.transcription_velocity)
    frame:         10 ms piano-roll frames
    """
    (ri, rp, rv), (ei, ep, ev) = ref, est
    rhz, ehz = mir_eval.util.midi_to_hz(rp), mir_eval.util.midi_to_hz(ep)  # mir_eval expects pitches in Hz
    out = {}
    for name, kwargs in [("note", {"offset_ratio": None}), ("note_off", {})]:
        p, r, f, _ = mir_eval.transcription.precision_recall_f1_overlap(ri, rhz, ei, ehz, **kwargs)
        out.update({f"{name}_p": p, f"{name}_r": r, f"{name}_f1": f})
    p, r, f, _ = mir_eval.transcription_velocity.precision_recall_f1_overlap(ri, rhz, rv, ei, ehz, ev)
    out.update({"note_off_vel_p": p, "note_off_vel_r": r, "note_off_vel_f1": f})

    n_frames = int(np.ceil(max(ri[:, 1].max(), ei[:, 1].max() if len(ei) else 0) * FRAME_FPS)) + 1
    rr, er = piano_roll(ri, rp, n_frames), piano_roll(ei, ep, n_frames)
    tp = (rr & er).sum()
    p, r = tp / max(er.sum(), 1), tp / rr.sum()
    out.update({"frame_p": p, "frame_r": r, "frame_f1": 2 * p * r / max(p + r, 1e-12)})
    return out


def bootstrap_ci(df, metric, cluster, n_boot=10000, seed=0):
    """Mean of the per-file `metric`, with a 95% CI that resamples whole clusters.

    R3 fragments from the same session are correlated, so R3 uses cluster="session".
    On MAESTRO every piece is its own cluster, which is the ordinary bootstrap.
    """
    rng = np.random.default_rng(seed)
    groups = df.groupby(cluster)[metric].agg(["sum", "count"])
    sums, counts = groups["sum"].to_numpy(), groups["count"].to_numpy()
    idx = rng.integers(0, len(groups), size=(n_boot, len(groups)))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)  # mean over files, as in the point estimate
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean": df[metric].mean(), "ci_lo": lo, "ci_hi": hi, "n_files": len(df), "n_clusters": len(groups)}


def score_folder(files, est_dir):
    """Score {est_dir}/{fragment}.mid for every row of `files` against both ground-truth conventions."""
    rows = []
    for f in files.itertuples():
        est = load_notes(est_dir / f"{f.fragment}.mid", pedal_extend=False)  # estimates are scored as they are
        for gt in ["key", "pedal"]:
            ref = load_notes(f.midi, pedal_extend=gt == "pedal")
            rows.append({"fragment": f.fragment, "session": f.session, "subset": f.subset, "gt": gt,
                         **note_metrics(ref, est)})
    return pd.DataFrame(rows)
