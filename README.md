# Piano transcription baselines on MAESTRO and R3

This branch reproduces five published piano transcription models (audio → MIDI) on two datasets:

- **MAESTRO v3** test split (177 pieces, Disklavier concert recordings): the data these models were trained on. Here we check that our pipeline reproduces the published numbers.
- **R3** official test split (181 fragments, 32 sessions): rehearsals recorded on an upright and a baby grand piano with "silent" MIDI systems. None of the models saw this kind of audio in training (*zero-shot*).

Nothing is trained or tuned here. Each model runs with its authors' default checkpoint and settings.

| Model | Paper | Code / weights |
| --- | --- | --- |
| Transkun V2 | Yan & Duan, [Transkun](https://github.com/yujia-yan/transkun) | pip package `transkun` (default checkpoint, "V2 No Ext") |
| hFT-Transformer | Toyama et al., [ISMIR 2023](https://archives.ismir.net/ismir2023/paper/000024.pdf) | [sony/hFT-Transformer](https://github.com/sony/hFT-Transformer) |
| Kong et al. | Kong et al., [IEEE/ACM TASLP 2021](https://arxiv.org/abs/2010.01815) | pip package `piano_transcription_inference`, [Zenodo 4034264](https://zenodo.org/records/4034264) |
| Edwards et al. | Edwards et al., [IEEE SPL 2024](https://arxiv.org/abs/2402.01424) | Kong's code with augmentation-trained weights, [Zenodo 10610212](https://zenodo.org/records/10610212) |
| YourMT3+ | Chang et al., [2024](https://arxiv.org/abs/2407.04822) | [Hugging Face demo](https://huggingface.co/spaces/mimbres/YourMT3) (model "YPTF.MoE+Multi (noPS)") |

## What you need

- Linux with an NVIDIA GPU (we used an RTX 4090) and CUDA drivers.
- [uv](https://docs.astral.sh/uv/) (Python package manager), `git`, `curl`, `unzip`.
- Disk: ~1 GB for the models, 12.8 GB for R3, and for MAESTRO 108 GB for the zip plus as much again once unpacked (you can delete the zip afterwards).

## Steps

```bash
# 1. Code, Python environment (exact versions from uv.lock) and model weights
git clone -b baselines_replication https://github.com/ffuhu/multimodal_audio_to_midi.git
cd multimodal_audio_to_midi
uv sync
./download_models.sh

# 2. Data: download (skipped if already there) and write data/maestro_manifest.csv, data/r3_manifest.csv
uv run python prepare_maestro.py --root /path/to/datasets       # -> /path/to/datasets/maestro-v3.0.0/
uv run python prepare_r3.py --root /path/to/datasets/R3

# 3. Quick test: 3 files per model, about 2 minutes on an RTX 4090
uv run python run_r3.py --limit 3

# 4. Full baselines
uv run python run_maestro.py
uv run python run_r3.py
```

Both `run_*.py` scripts accept `--models` to run only some models, e.g. `--models kong edwards`. A transcription that already exists is not redone, so an interrupted run can just be restarted.

## Output

`outputs/maestro/` and `outputs/r3/` contain:

- `<model>/<fragment>.mid`: the transcriptions.
- `per_file.csv`: every metric for every file, model and ground-truth convention.
- `summary.csv`: the mean over files with a 95% bootstrap confidence interval (`ci_lo`, `ci_hi`), for the whole test set (`subset = all`) and, on R3, for R3s and R3x separately.

The script also prints a table of means.

## How results are measured

All metrics are computed with [`mir_eval`](https://github.com/craffel/mir_eval) with its default tolerances, the same code for every model ([baselines/metrics.py](baselines/metrics.py)):

| Metric | A predicted note is correct when it has... |
| --- | --- |
| `note_f1` | the right pitch and an onset within ±50 ms. **Main metric.** |
| `note_off_f1` | ...and an offset within 20% of the note's duration (at least ±50 ms) |
| `note_off_vel_f1` | ...and a velocity close to the reference |
| `frame_f1` | (frame-level) the right pitches active in each 10 ms frame |

The score of a dataset is the **mean of the per-file F1** (the usual convention on MAESTRO). The 95% CI resamples whole files on MAESTRO and whole recording sessions on R3, because fragments from the same session are not independent.

**Two ground-truth conventions for offsets.** When the sustain pedal is down, a note keeps sounding after its key is released. So where does a note end?

- `gt = key`: at the key release.
- `gt = pedal`: at the pedal release, if the pedal was down (the convention of the MAESTRO paper).

Models are trained with one convention or the other, and their predictions are scored as they come out. So only one of the two rows is meaningful for each model's offsets: Transkun's default checkpoint predicts key releases, while hFT, Kong, Edwards and YourMT3 predict pedal-extended offsets. Onset F1 does not depend on this choice.

YourMT3 does not predict velocity (all its notes have the same one), so ignore its `note_off_vel_f1`.

## R3: split and ground-truth corrections

The raw R3 data is downloaded from the Internet Archive item [`r3dataset_raw`](https://archive.org/details/r3dataset_raw) (each downloaded file is checked against the archive's MD5). [data/r3_split.csv](data/r3_split.csv) assigns each of the 895 fragments to a split:

- `split_official`: the dataset's split, 714 train / 181 test. **Baselines use the official test split.**
- `split`: the same, but 15% of the training dates (73 fragments) moved to a validation split, so that you can tune or select models later without touching test. No recording date appears in two splits.

`prepare_r3.py` writes corrected MIDI copies to `<root>/midi_corrected/` (raw files are never modified):

1. **Stuck notes.** In `rach3_2022-05-30_a01_split2` and `_split4` (validation) one note has no note-off and lasts until 104 s / 62 s after the audio ends. We cut it at the end of the audio.
2. **Late MIDI in 10 sessions.** In 10 `ls` sessions the MIDI is 58–900 ms later than the audio, by the same amount in every fragment of a session (2 of these sessions are in the test split). With a ±50 ms onset tolerance this makes every model score ~0.07 onset F1 on those fragments. We measured each session's offset by cross-correlating the audio's onset strength with the MIDI onsets, and shift those 10 sessions' MIDI to the typical offset of the other sessions, by the amounts in [data/r3_session_shifts.csv](data/r3_session_shifts.csv). Notes that would start before 0 s are dropped (84 in test), since there is no audio for them.

## Expected results

We obtained these on an RTX 4090 and checked them twice: once with this code, and once with the research code it was taken from (identical per-file scores). A different GPU can change a note here and there: between an A100 and an RTX 4090 the means moved by less than 0.0002. 95% CIs in brackets.

**MAESTRO v3 test** (177 pieces). `note_f1` is within 0.25 points of every published value:

| Model | `note_f1` | Published | `note_off_f1` key / pedal | `note_off_vel_f1` key / pedal | `frame_f1` key / pedal |
| --- | --- | --- | --- | --- | --- |
| Transkun | 0.9833 [0.9809, 0.9856] | 98.33 | **0.8149** / 0.4381 | **0.8109** / 0.4370 | **0.8440** / 0.5984 |
| hFT-Transformer | 0.9743 [0.9709, 0.9776] | 97.44 | 0.4197 / **0.9032** | 0.4170 / **0.8933** | 0.6196 / **0.9298** |
| Kong et al. | 0.9681 [0.9643, 0.9717] | 96.72 | 0.3753 / **0.8457** | 0.3715 / **0.8308** | 0.5895 / **0.9026** |
| Edwards et al. | 0.9684 [0.9648, 0.9719] | 96.6 | 0.3492 / **0.8182** | 0.3439 / **0.7978** | 0.5790 / **0.8934** |
| YourMT3+ | 0.9595 [0.9556, 0.9635] | — | 0.3913 / **0.8366** | (no velocity) | 0.5932 / **0.8854** |

**R3 test, zero-shot** (181 fragments, 32 sessions; CIs over sessions). R3s: 74 fragments / 6 sessions; R3x: 107 / 26.

| Model | `note_f1` R3 | R3s | R3x | `note_off_f1` key / pedal | `note_off_vel_f1` key / pedal | `frame_f1` key / pedal |
| --- | --- | --- | --- | --- | --- | --- |
| Transkun | 0.9704 [0.9631, 0.9779] | 0.9651 | 0.9741 | **0.7232** / 0.4530 | **0.5489** / 0.3441 | **0.7891** / 0.5852 |
| hFT-Transformer | 0.9295 [0.9164, 0.9422] | 0.9307 | 0.9286 | 0.4459 / **0.7563** | 0.3049 / **0.5237** | 0.6119 / **0.8273** |
| Kong et al. | 0.9226 [0.9075, 0.9397] | 0.9097 | 0.9315 | 0.4252 / **0.7987** | 0.2998 / **0.5745** | 0.5950 / **0.8653** |
| Edwards et al. | 0.9550 [0.9436, 0.9674] | 0.9447 | 0.9622 | 0.4253 / **0.8500** | 0.3160 / **0.6369** | 0.6104 / **0.8929** |
| YourMT3+ | 0.9093 [0.8812, 0.9373] | 0.8837 | 0.9270 | 0.3494 / **0.5505** | (no velocity) | 0.5959 / **0.7547** |

**Bold** marks the convention the model predicts (see "How results are measured"); compare models on those values. Published values are note-onset F1 (%) from each paper or, for Transkun, its README ("V2 No Ext" checkpoint). We found no published MAESTRO figure for this YourMT3+ model.

What to notice: every model loses onset F1 on R3, and loses much more on offsets and velocity. Edwards et al. (Kong's network trained with audio augmentation) beats Kong by about 3 points on R3, though the two are equal on MAESTRO.

Scoring (after transcription) takes about 35 min for MAESTRO and 3 min for R3, on one CPU core.

## Files

| File | What it does |
| --- | --- |
| `download_models.sh` | Downloads model weights and third-party code at fixed versions, with checksums |
| `prepare_maestro.py` | Downloads MAESTRO v3, writes `data/maestro_manifest.csv` |
| `prepare_r3.py` | Downloads R3, corrects its ground truth, writes `data/r3_manifest.csv` |
| `run_maestro.py` | Runs and scores the five models on MAESTRO test |
| `run_r3.py` | Runs and scores the five models on R3 test |
| `baselines/transcribe.py` | One function per model: audio file in, MIDI file out |
| `baselines/metrics.py` | Scoring: MIDI in, metrics out |
| `baselines/pipeline.py` | The loop shared by both `run_*.py` scripts |
| `data/` | R3 split and session shifts (the manifests are generated here) |

A manifest is a CSV with one row per file: `fragment, session, subset, split, audio, midi` (absolute paths). To evaluate on another dataset, write a manifest in this format and call `run_baseline` from [baselines/pipeline.py](baselines/pipeline.py).

## Data licences

Both datasets are for non-commercial use only. MAESTRO: CC BY-NC-SA 4.0. R3: CC BY-NC-SA 4.0 according to its `license.txt` (the archive item's metadata says CC BY-NC-ND 4.0). Check each model's repository for its licence.
