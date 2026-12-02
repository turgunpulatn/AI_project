# VoxCheck — anti-fraud AI voice detector (Uzbek, English, Russian)

VoxCheck tells whether a voice recording is a **real person** or **fake**: text-to-speech, a cloned voice,
or a voice changed with a voice-changer app. Phone scammers use all three ("mom, I lost my phone, send money",
"this is your bank's security service..."). VoxCheck works in **Uzbek, English and Russian**.

Pipeline: **own multilingual dataset → cleaning + attack simulation → 20 compared experiments → own CNN + frozen speech encoders → web app**

## Quick start (run the demo)

```powershell
pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000, then record from the mic, upload a file, or try a sample.
On start the app runs a self-test (one sample through decoding and the model) and prints `Self-test: OK`.
If port 5000 is already taken, for example by an older VoxCheck window, the app refuses to start and prints the process ID to stop.
Use `python app.py --port 5050` to choose another port. `http://127.0.0.1:5000/health` shows whether the server can analyse audio.
The page records the microphone as plain WAV, so recordings never depend on a browser codec. If ffmpeg fails, the server decodes with libsndfile instead.
The app loads the saved model from `models/` and never retrains during the demo.
It uses the GPU when there is one (~0.1 s for a 4 s clip) and also runs on CPU only (~1 s for a 4 s clip).
**First start downloads** the three pretrained encoders (WavLM-Base+, XLS-R 300M, WavLM-Large, about 2.5 GB) from Hugging Face once; later starts take ~10 s.
**ffmpeg** is not in the repo (too large). Install it once with `winget install Gyan.FFmpeg`, or put `ffmpeg.exe` (and `ffplay.exe`) into `tools/ffmpeg/`.
Without ffmpeg the app still works for microphone recordings and wav / mp3 / ogg / flac uploads, but not for webm / m4a.

**Not in the repo:** `dataset/` (about 19.1k audio files plus processed features; it also holds team voice recordings, which are personal data).
The trained models in `models/` are included, so the demo runs right after cloning. To retrain, get `dataset/` from the team's shared drive.

Tests: `python tests/test_voxcheck.py` checks decoding, silence and short-clip rejection, augmentation, file-name metadata and all web endpoints.

## Working as a team

**Code:** clone the repo, work on your own branch, open a pull request:
```powershell
git clone https://github.com/turgunpulatn/AI_project.git
cd AI_project
pip install -r requirements.txt
git checkout -b <your-name>/<what-you-change>
```

**Recording voices from your own laptop or phone (no install needed).** The project owner runs:
```powershell
# once: put cloudflared.exe from https://github.com/cloudflare/cloudflared/releases into tools\ (no admin)
#       or: winget install --id Cloudflare.cloudflared
powershell -ExecutionPolicy Bypass -File scripts\share.ps1
```
This prints a temporary `https://….trycloudflare.com` link and a team **access code**. No domain or account is needed.
Open the link, go to **Collect data**, enter the code, tick the consent box, record and save.
Recordings are saved in `dataset/` on the owner's laptop, and each one adds a line to `dataset/consent_log.csv`.
The link works only while the owner's window is open. HTTPS is required because browsers only allow the microphone on `https://` (or `localhost`).

**What to record (most useful for the model):** your own voice with label *human*, and AI voices played **from your phone** into the
microphone with label *ai*, in Uzbek, English and Russian. Use one speaker name per person.

**Training** runs on the owner's GPU (`python run_pipeline.py --skip-data`, about 1 hour). Collected recordings are used in the next run.

## Results

**Languages: Uzbek, English, Russian only.** Other languages are skipped in `prepare_data.py`.

Dataset used for training: **19,128 recordings** (9,647 human, 9,481 AI) in uz / en / ru, plus team microphone recordings.
Evaluation uses 5-fold cross-validation **grouped by speaker / TTS voice / sentence**, with metrics per recording.
Test folds include the phone-speaker and laptop-mic copies, so the test is **harder** than in the earlier 14-language run
(its table is kept in `results/experiments_14lang.md`). Full table with params and speed: `results/experiments.md`.

| # | Approach | Accuracy | ROC-AUC | EER ↓ |
|---|---|---|---|---|
| E1 | Majority baseline | 0.505 | 0.500 | 0.500 |
| E2 | Logistic regression (99 acoustic features) | 0.644 | 0.684 | 0.386 |
| E3 | Random forest (first prototype) | 0.645 | 0.741 | 0.351 |
| E4 | SVM (RBF) | 0.642 | 0.711 | 0.363 |
| E5 | Random forest + augmentation | 0.759 | 0.854 | 0.240 |
| E6 | VoxCNN (own), no augmentation | 0.687 | 0.777 | 0.310 |
| E7 | VoxCNN small + augmentation | 0.854 | 0.932 | 0.147 |
| E8 | VoxCNN + augmentation | 0.884 | 0.952 | 0.118 |
| E10 | VoxCNN-wide + augmentation (own, from scratch, log-mel) | 0.904 | 0.964 | 0.097 |
| E11 | WavLM-Base+ features (pretrained, frozen) + own MLP | 0.913 | 0.969 | 0.091 |
| E13 | VoxCNN-wide on a **linear-frequency** spectrogram (LFCC-style front-end) | 0.897 | 0.961 | 0.104 |
| E9 | Ensemble RF + VoxCNN-wide | 0.901 | 0.963 | 0.096 |
| E12 | Ensemble VoxCNN-wide + WavLM-Base+ classifier (previous model) | 0.930 | 0.981 | 0.068 |
| E14 | Ensemble VoxCNN-wide + linear-spectrogram CNN + WavLM classifier | 0.931 | 0.982 | 0.067 |
| E15 | **XLS-R 300M** features (pretrained on 128 languages incl. Uzbek + Russian, frozen) + own MLP | 0.942 | 0.984 | 0.060 |
| E16 | **WavLM-Large** features (pretrained, frozen) + own MLP | 0.944 | 0.985 | 0.059 |
| E17 | Ensemble VoxCNN-wide + XLS-R classifier | 0.944 | 0.986 | 0.056 |
| E18 | Ensemble VoxCNN-wide + WavLM-Large classifier | 0.945 | 0.986 | 0.056 |
| **E19** | **Ensemble VoxCNN-wide + WavLM-Base+ + XLS-R + WavLM-Large classifiers (selected)** | **0.949** | **0.989** | **0.048** |
| E20 | Weighted ensemble of E10, E11, E13, E15, E16 (weights chosen on the other folds) | 0.951 | 0.990 | 0.046 |

**Why E19:** the two bigger frozen encoders are the largest single gain in the project. Alone, XLS-R (E15) and WavLM-Large (E16)
are already better than our previous best ensemble (0.060 / 0.059 vs 0.068). Our own CNN and the three encoder classifiers make
different mistakes, so averaging all four (E19) gives EER **0.048** (0.041 on uz/en/ru), about 35% fewer errors than E12.
E20 learns weights for the members instead of a plain average. To keep it honest the weights for each test fold are chosen on the
other folds only (nested), and it is only 0.002 better on uz/en/ru (0.039 vs 0.041). That is inside our "equal" margin of 0.005,
so the simpler E19 wins. The linear front-end (E13) on its own is still worse than log-mel (E10).
The trade-off of E19 is size: 3 reused frozen encoders (94M + 300M + 316M parameters, ~2.5 GB download). With a GPU the app needs
~0.1 s per clip, on CPU about 1 s for 4 s of audio. Our own trained parts (CNN + 3 small MLPs) are 9 MB.

**Bigger encoders vs the previous model** (same data, same CV folds; previous model = E12, v3 data):

| | E12 (previous) | **E19 (current)** |
|---|---|---|
| CV EER (uz/en/ru) | 0.068 (0.063) | **0.048 (0.041)** |
| Unseen voices, clean EER | 0.0% | **0.0%** |
| Unseen Russian Piper voices caught | 80.0% | **96.7%** |
| Unseen voices, phone→mic EER | 15.3% | **10.3%** |
| Holdout (336 new clips), accuracy | 99.4% | **100%** |
| Team's real mic recordings, EER (out-of-fold, `results/team_mic.md`) | 0.398 | **0.342** |

**Data version matters more than the model.** Russian and Uzbek AI speech first came from only 2 native Edge voices each.
We added voice identities in two rounds, each time with the same model (E12) and the same CV protocol:
* **v2:** multilingual Edge voices reading ru / uz text, Turkish / Azerbaijani / Kazakh voices reading Uzbek, 8 more English Piper voices (+773 AI files).
* **v3:** offline Piper voices of *neighbouring* languages reading our text: 3 Ukrainian, 6 Kazakh speakers and 1 Bulgarian voice reading
  Russian; 1 Turkish voice and the 6 Kazakh speakers (in Cyrillic, `voxcheck/translit.py`) reading Uzbek (+420 files, 17 identities, `--engine piper-cross`).

| | v1 (17,917 files) | v2 (18,711) | **v3 (19,128)** |
|---|---|---|---|
| CV EER, E12 | 0.077 | 0.071 | **0.069** |
| Unseen voices, clean EER | 2.6% | 1.5% | **0.0%** |
| Unseen Russian Piper voices caught | – | 60.0% | **80.0%** |
| Unseen voices, phone→mic EER | 17.9% | **13.8%** | 15.3% |
| Holdout, simulated speaker replay EER | 0.4% | 0.4% | **0.0%** |

**Ablation: two augmentations that did not help.** With the v3 data we also tried two new augmentations aimed at real laptop mics:
a spectral **noise gate** (like the noise suppression in Windows / browsers, which leaves digital silence between words) and a
**distant talker** (room echo + a high-pass, because a person far from the mic loses the bass). We trained once with and once without them
(`VOX_NEW_AUG=1` / default off in `voxcheck/audio.py`), all else equal:

| | with the 2 new augmentations | **without (kept)** |
|---|---|---|
| CV EER, E12 | 0.072 | **0.069** |
| Unseen voices, phone→mic EER | 16.8% | **15.3%** |
| Unseen Russian Piper voices caught | 73.3% | **80.0%** |
| Holdout, simulated speaker replay EER | 2.1% | **0.0%** |

So they were switched off. Our guess: making live speech look "bass-less and gated" also makes it look like AI played from a phone,
which blurs exactly the cue the model uses for replays.

**Holdout** (`scripts/evaluate/holdout_eval.py`): 336 clips never seen in training by either model, scored on the same clips.
The clips are new, but the 8 Microsoft TTS voices also appear in training, and the "speaker replay" copies use the same
simulator as the training augmentation. So this shows the model is not just memorizing files. It does **not** show the model
works on new voices or real devices. The real-microphone test below is the harder test.

**Unseen voices and speakers** (`scripts/evaluate/unseen_eval.py`, full table in `results/unseen_voices.md`). Nothing here is in training:
new people from the FLEURS **test** split (training used train + dev), **Meta MMS-TTS**, a TTS engine we never trained on, and
**6 Piper voices** we never trained on. Each clip was also scored as a simulated "phone speaker → laptop mic" copy.

| | clean | phone→mic copy |
|---|---|---|
| New human speakers called human (uz / ru / en, 40 each) | **100%** | 98.3% |
| MMS-TTS caught (uz / ru / en 100%) | **100%** | 77.8% |
| New Piper voices caught (ru 96.7%, en 100%) | **98.3%** | 72.4% |
| EER | **0.0%** | 10.3% |

So the model generalises to a new engine and new voices on clean audio, but about a quarter of new voices played through a
phone are still missed.
More real phone→mic recordings of **many different** TTS voices are the most useful data to add.
They are unseen FLEURS speakers in uz / ru / en, TTS, voice changers, and simulated speaker replay of everything.

| | before the mic fix | after the mic fix | v2 (more voices) | v3 (E12) | **v4 (E19, current)** |
|---|---|---|---|---|---|
| Accuracy | 98.2% | 99.4% | 99.4% | 99.4% | **100%** |
| EER, all | 1.4% | 0.4% | 1.0% | 0.0% | **0.0%** |
| EER, simulated speaker replay | 2.4% | 0.4% | 0.4% | 0.0% | **0.0%** |
| uz / ru / en accuracy | 100 / 100 / 98.9% | 100 / 100 / 98.9% | 100 / 100 / 98.9% | 100 / 100 / 98.9% | **100 / 100 / 100%** |

On this easy holdout the earlier models get 2 of 336 clips wrong and E19 none; differences this small are within noise. The unseen-voice test above is the more informative one.

**Real microphone (AI played from a phone into the laptop):** see `results/mic_channel.md`. Clean files are still caught 18/18.
AI recordings captured through the mic went from 4/14 to 13/14 caught, but these recordings were used in training.
On 11 new mic recordings the model had **never seen**, 7/7 humans were called human, but only 1 of 4 AI voices was caught (2/4 with the playback warning, before the playback fix below).
**AI played into the mic remains the main open problem**, and more real phone→mic recordings are the next step.

**What mattered most** (same CV folds, EER, lower is better):
* Augmentation: our CNN went from 0.305 without augmentation to 0.122 with it (E6 → E8).
* Spectrogram CNN instead of hand-crafted features: 0.246 → 0.100 (E5 → E10).
* Self-supervised WavLM features plus the ensemble with our CNN: 0.091 → 0.068 (E11 → E12).
* Bigger frozen encoders (XLS-R 300M, WavLM-Large) in the ensemble: 0.068 → 0.048 (E12 → E19); unseen phone→mic EER 15.3% → 10.3%.
* More TTS voice identities for ru / uz: unseen-voice EER 2.6% → 0.0% clean, unseen Russian Piper voices 60% → 80% caught.
* Phone-speaker and laptop-mic augmentation: hard-holdout EER 1.4% → 0.4%. Fixing the data of the playback detector
  raised AI played from a phone into the mic from 44% to 86% flagged (see `results/mic_channel.md`).

### Playback detector ("is the voice coming from a speaker?")
A second model (`train_playback.py`, results in `results/playback.md`). It was trained on 148 real replays recorded into this laptop's microphone,
including **18 AI voices played from a phone into the app**, 62 live recordings of a team member, and 2,500 simulated phone and laptop-speaker replays.
Our own VoxCNN (P1) beat the WavLM version (P2): **EER 12.5% on real recordings**, and **85.7% of the phone→mic AI clips are flagged** (out-of-fold).
Before a data bug was fixed, it flagged only 44.4% of them. It accepts 86% of live voices.
In the app, a **microphone** recording that sounds played-back is shown as "Suspicious — voice played from a device".
Only a clear playback score (≥ 70%) overrides a human verdict. Between 50% and 70% the verdict stays *human* with a softer
"maybe played from a device" note, because live voices in a new room often score near 50% (the detector learned "live" from
few speakers). Pressing **It was a human** after a microphone recording saves the clip as a live voice for the next
`train_playback.py` run.
**Limitation:** the phone→mic clips come from a few phones in one room, so more phones, distances and rooms are the next step.
Also, 55 of the live clips are one team member. Each take is its own CV group, so that voice and room appear in both
train and test folds, and the 12.5% EER is likely optimistic. Live recordings from more people will fix this.
Only feedback clips recorded with the **microphone** count as real speaker replays. Uploaded files were never played
through a speaker, so the app now tags feedback as `feedback-mic-*` or `feedback-file-*`.

**Before retraining the playback detector, record more replays.** The model in `models/` was trained on 148 real replays.
Only 37 replay recordings plus 22 phone clips are left in `dataset/`; the others were removed in the uz/en/ru cleanup.
Retrains on that data on 2026-11-28 reached only 23.9–24.5% EER on real recordings, above the 20% limit.
`train_playback.py` never replaces a working `models/playback.pt` with a worse model: it saves it as
`models/playback_candidate.pt` (report in `results/playback_candidate.md`, not in git) and the app keeps the old one.
Run `scripts/collect/record_replay.py`, record phone→mic clips and live voices first.

### Known limitations of the evaluation
* FLEURS has no speaker IDs, so human FLEURS clips are grouped by **sentence**. The same FLEURS speaker can be in both
  train and test folds, which makes CV numbers a little optimistic for the human class.
* Voice-changer and vocoder fakes are labelled *AI*. For anti-fraud that is the right label (the voice is not
  what the caller really sounds like), but they are signal-processing fakes, not neural TTS.

## Data (what we collected / generated)

Counts are the recordings used to train the current model (from `dataset/processed/manifest.csv`, Uzbek / English / Russian).

| Class | Source | How | Files |
|---|---|---|---|
| Human | **Google FLEURS** (CC-BY-4.0), uz / ru / en | `scripts/collect/import_fleurs.py`: balanced by sentence, 2–25 s | 8,560 |
| Human | **LibriSpeech dev-clean** (CC-BY-4.0), 40 speakers | `scripts/collect/import_librispeech.py` | 1,002 |
| Human | **Team microphone recordings** and real speaker replays of human voices | app → *Collect data*; `scripts/collect/record_replay.py` | 74 |
| AI | Microsoft Edge neural TTS, 62 voices (incl. multilingual and tr / az / kk voices reading ru / uz) | `generate_ai.py --engine edge`, `--engine edge-extra` | 3,225 |
| AI | Piper (VITS) offline neural TTS, 12 voices (6 more are kept out for the unseen test) | `--engine piper` | 840 |
| AI | Piper voices of neighbouring languages (uk / kk / bg / tr) reading ru / uz text, 17 identities | `--engine piper-cross` | 420 |
| AI | Google TTS | `--engine gtts` | 500 |
| AI | Windows SAPI | `--engine sapi` | 60 |
| AI | **XTTS-v2 voice cloning** of real FLEURS / LibriSpeech speakers | `--engine xtts` | 873 |
| AI | **Voice changers**: pitch shift 1,034, formant/gender 853, speed+pitch 553, robot 359 | `scripts/collect/make_fakes.py` (ffmpeg rubberband) | 2,799 |
| AI | Vocoder resynthesis (Griffin-Lim) | `scripts/collect/make_fakes.py` | 719 |
| AI | **AI played from a phone or speaker into the laptop mic** (team recordings, scripted replays, "wrong answer" corrections) | app, `scripts/collect/record_replay.py` | 34 |
| | **Total** | | **9,647 human (24.6 h after cleaning) / 9,481 AI (21.1 h)** |

TTS text comes from FLEURS / LibriSpeech transcripts in the same language, so both classes say the same kind of sentences.
A fake made from a real recording keeps the source's group, so the original and its fake are always in the same fold.

## Reproduce

```powershell
# downloads (outside the repo, ../downloads_raw/):
#   LibriSpeech dev-clean.tar.gz  https://www.openslr.org/12
#   FLEURS data/<lang>/audio/dev.tar.gz + data/<lang>/dev.tsv  https://huggingface.co/datasets/google/fleurs
python run_pipeline.py              # import + generate + prepare + train (re-runnable, skips existing files)
python scripts/collect/record_live.py --name <you> --minutes 5   # live mic speech (for the playback detector)
python scripts/collect/record_replay.py --n 300                  # real speaker replays (laptop plays audio!)
python train_playback.py                                 # playback detector
python scripts/evaluate/holdout_eval.py --build --models models   # holdout check
python scripts/evaluate/unseen_eval.py --build                     # unseen voices / speakers check
python run_pipeline.py --skip-data  # only prepare_data + train
```
Training on an RTX 4060 takes ~70 min for all 10 experiments. Install the CUDA build of PyTorch:
`pip install torch --index-url https://download.pytorch.org/whl/cu126`.

## Project structure

The folders follow the order of the project: **collect data → make features → train → evaluate → demo**.

```
VoxCheck/
├── run_pipeline.py        ONE command that runs every step below in order
│
├── scripts/collect/       1. DATA: import real speech, generate AI speech, record with the mic
├── scripts/features/      2. FEATURES: clean audio, augment, cut 2 s windows, spectrograms + encoder features
├── train.py               3. TRAINING: all experiments (E1-E20), 5-fold grouped CV, model selection, final model
├── train_playback.py         second model: is the voice played from a device?
├── scripts/evaluate/      4. EVALUATION: holdout, unseen voices, real microphone, weighted ensembles
├── app.py                 5. DEMO: web app (Check a voice · Collect data · How it works)
│
├── voxcheck/              shared code used by training AND the app (same preprocessing in both)
├── models/                trained models the app loads (never retrained by the app)
├── results/               every table and figure in this README (index: results/README.md)
├── templates/ static/     web page and demo samples
├── texts/                 sentences to read aloud and the TTS texts
├── test_audio/            extra clips never used in training
├── tests/                 automated tests (python tests/test_voxcheck.py)
├── prototype/             first prototype (random forest on MFCC), kept for comparison
├── dataset/               all audio + processed features   (local only, not in git: personal voices)
└── tools/                 ffmpeg + cloudflared              (local only, not in git)
```

| Step | File | What it does |
|---|---|---|
| 1 | `scripts/collect/import_fleurs.py`, `import_librispeech.py` | real human speech (FLEURS uz / ru / en, LibriSpeech) |
| 1 | `scripts/collect/generate_ai.py` | AI speech: Edge, Google, Windows SAPI, Piper (incl. neighbouring-language voices), XTTS-v2 cloning |
| 1 | `scripts/collect/make_fakes.py` | voice changers and vocoder resynthesis made from real recordings |
| 1 | `scripts/collect/record_live.py`, `record_replay.py` | real microphone data: live speech and audio played from a speaker |
| 2 | `scripts/features/prepare_data.py` | decode → silence removal → loudness norm → augmentation → 2 s windows → log-mel, linear spectrogram, WavLM-Base+ and 99 hand-crafted features (streamed to disk) |
| 2 | `scripts/features/extract_ssl.py` | XLS-R 300M and WavLM-Large features for exactly the same windows (checked against `mel.npy`) |
| 3 | `train.py` | experiments E1-E20, selection rule, final model → `models/` and `results/experiments.md` |
| 4 | `scripts/evaluate/holdout_eval.py` | 336 new clips scored by several model versions |
| 4 | `scripts/evaluate/unseen_eval.py` | voices, speakers and a TTS engine that are not in training |
| 4 | `scripts/evaluate/team_mic_eval.py` | every experiment on the team's real microphone recordings (out-of-fold) |
| 4 | `scripts/evaluate/ensemble_search.py` | weighted ensembles with nested weight choice |
| 5 | `app.py`, `templates/index.html` | the demo; loads `models/`, never trains |
| – | `voxcheck/audio.py` | shared preprocessing; augmentation incl. phone / laptop speaker replay, laptop mic, room reverb, phone line, codecs |
| – | `voxcheck/model.py` | **VoxCNN** (written from scratch) and the small MLP used on top of the frozen encoders |
| – | `voxcheck/ssl.py` | the frozen pretrained encoders (WavLM-Base+, XLS-R 300M, WavLM-Large) |
| – | `voxcheck/detector.py` | loads the saved models once, scores 2 s windows, returns probability + timeline |
| – | `voxcheck/meta.py`, `translit.py` | file-name conventions → group / language / attack type; Uzbek Latin → Cyrillic |
| – | `scripts/share.ps1` | temporary public HTTPS link so classmates can record (see *Working as a team*) |

## Reused (disclosed)

* **Data:** FLEURS (Conneau et al., 2022, CC-BY-4.0); LibriSpeech (Panayotov et al., 2015, CC-BY-4.0).
* **Tools used only to *generate* fakes:** Microsoft Edge TTS (edge-tts), Google TTS (gTTS), Piper voices (rhasspy/piper-voices),
  Coqui XTTS-v2 (CPML licence, non-commercial), Windows SAPI, ffmpeg rubberband.
* **Libraries:** PyTorch, scikit-learn, librosa, scipy, Flask, ffmpeg.
* **WavLM-Base+** and **WavLM-Large** (Microsoft, MIT licence) and **XLS-R 300M** (Meta, Apache-2.0) are used as frozen, pretrained feature extractors (E11, E15, E16 and their ensembles). Only the classifiers on top are trained by us.
  VoxCNN (E10) is trained from random initialisation on our data. No pretrained deepfake detector is used.

## Known limitations / future work

* **AI played into the microphone from an unfamiliar phone or room is often missed by the main model.** On 4 new phone→mic AI clips
  it caught only 1 (the playback detector flags most of them as "played from a device"). More real phone→mic recordings from many
  phones and rooms, plus a decision threshold calibrated on microphone recordings, are the next steps (`results/mic_channel.md`).
* The playback detector learned "live voice" mostly from one team member (62 recordings), so other people sometimes get a false
  "played from a device" warning. Live recordings from classmates (`scripts/share.ps1`) fix this.
* Unseen fake generators, such as ElevenLabs or new cloning models, may be harder. More engines in `dataset/ai` improve generalisation.
* Speed+pitch voice changers and Piper/VITS voices are the weakest categories. A linear-frequency (LFCC-style) front-end
  was tried (E13) and did not beat log-mel.
* **Real live speech from a distance is the weakest case.** Out-of-fold on the team's 126 real mic recordings (`results/team_mic.md`)
  every model is weak (EER 0.34 for E19, 0.40 for E12). Most mistakes are 52 live clips of one person speaking far from the laptop
  (`record_live.py`): without bass they look like a phone speaker. Our own CNN alone (E10) handles them best (69% called human vs 27%
  for E19), because the pretrained encoders never heard this laptop's mic. A bigger model does not fix this; data does: live
  recordings from many people at different distances (the *Collect data* tab).
* **Why we did not fine-tune the encoders end-to-end:** the errors above come from missing data, not model capacity; a fine-tuned copy
  (380 MB-1.2 GB) is over GitHub's 100 MB file limit; and on our 8 GB laptop GPU only one fold would fit in the time, so it could not be
  compared fairly with the 5-fold CV of the other experiments. Using bigger *frozen* encoders (E15, E16) gave a large gain at no such cost.
* FLEURS has no speaker IDs (only sentence IDs), so a FLEURS speaker can appear in both train and test folds. LibriSpeech is split by speaker.
* Real phone calls (8 kHz) are simulated, not recorded.
