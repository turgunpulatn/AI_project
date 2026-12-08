# VoxCheck — is this voice real? (Uzbek, English, Russian)

VoxCheck tells whether a voice recording is a **real person** or **fake**: text-to-speech, a cloned voice, or a voice
changed with a voice-changer app. Phone scammers use all three ("mom, I lost my phone, send money", "this is your bank's
security service..."). It works in **Uzbek, English and Russian**.

**Own dataset (19,363 recordings) → cleaning + attack simulation → 23 compared experiments → our CNNs + frozen speech encoders → web app**

## Run the demo

```powershell
pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000: record from the microphone, upload a file or try a sample.
* The app only **loads** the trained models in `models/`; it never trains. On start it runs one sample through the whole
  pipeline and prints `Self-test: OK`.
* GPU: ~0.15 s per 5 s clip; CPU only: a few seconds. The **first start downloads** the three pretrained encoders it uses (~2.9 GB) from Hugging Face once.
* **ffmpeg** is not in the repo: `winget install Gyan.FFmpeg`, or put `ffmpeg.exe` and `ffplay.exe` into `tools/ffmpeg/`.
  Without it, microphone recordings and wav / mp3 / ogg / flac still work.
* If port 5000 is taken (e.g. an older VoxCheck window), the app says which process to stop; `python app.py --port 5050` uses another port.
* Tests: `python tests/test_voxcheck.py` (decoding, preprocessing, augmentation, file names, saved models, every web endpoint).
* `dataset/` (~19k audio files, including the team's own voices = personal data) is **not** in the repo. The models are, so the demo runs right after cloning.

## How it works

```
app.py               the web demo
run_pipeline.py      all steps below, in order
scripts/             the steps: data, features, training, evaluation (+ share.ps1, the public link)
voxcheck/            the shared library: audio, augmentation, models, training, the app's detector
templates/, static/  the web page
models/              the trained models the app loads
results/             tables, plots and logs written by the scripts
tests/               automatic tests; audio/ has clips for hand tests
texts/               sentences for the TTS voices and for recording
```

The project is five steps. Each step is one file, and `run_pipeline.py` runs them in order.

| Step | File | What it does |
|---|---|---|
| 1. Data | `scripts/import_human.py` | real human speech: FLEURS (uz / ru / en) and LibriSpeech |
| | `scripts/generate_ai.py` | AI speech: Microsoft Edge, Google, Windows SAPI, Piper and XTTS-v2 voice cloning |
| | `scripts/make_fakes.py` | voice-changer and vocoder fakes made from real recordings |
| | `scripts/record_mic.py` | real laptop-microphone data: live speech, and audio played from a speaker |
| 2. Features | `scripts/prepare_data.py` | clean → augment → 2 s windows → spectrograms, hand-crafted features, encoder features |
| 3. Training | `scripts/train.py` | 23 experiments with grouped cross-validation, the selection rule, the final model |
| | `scripts/train_playback.py` | second model: is the voice played from a device? |
| 4. Evaluation | `scripts/evaluate.py` | tests on voices, speakers and a TTS engine that are not in the dataset |
| 5. Demo | `app.py`, `templates/index.html` | the web app |

All of them use one small library, `voxcheck/`, so training and the app process audio in exactly the same way:

| Module | Responsibility |
|---|---|
| `audio.py` | decode any file → 16 kHz mono → remove silence → loudness −20 dBFS → 2 s windows (1 s step) → log-mel / linear spectrogram / 99 hand-crafted features; for the app first: is there a voice at all? |
| `augment.py` | channel simulation (training only): played from a phone or laptop speaker, room echo, laptop microphone (hiss + automatic gain), phone line, codecs, noise |
| `data.py` | what a file name says: group (speaker / voice / sentence), language, attack type |
| `models.py` | **VoxCNN** (ours, from scratch), the small MLP we train on top of a frozen encoder, the three frozen encoders, **VoxXLSR** (XLS-R fine-tuned with LoRA), saving / loading |
| `training.py` | metrics (EER), one training loop for all networks, classical models |
| `detector.py` | the app's inference: every model scores every 2 s window, the scores are combined (weighted average) into one verdict + a timeline |

**The decisions that matter most** (each one fixed a real problem we found):
1. **Grouped cross-validation.** A speaker, TTS voice or sentence is never in training and test at the same time, and a fake
   made from a real recording stays in its source's group. Otherwise the model can recognise the *voice*, not the *fake*.
2. **Augment both classes the same way.** Clean TTS vs. noisy human recordings would teach "clean = AI". Every recording gets copies
   played from a phone, recorded by a laptop mic, sent over a phone line and through codecs, human and AI alike.
3. **Same sentences in both classes.** The TTS text comes from the transcripts of the human recordings, so the content never gives the label away.
4. **Real microphone data counts more.** The team's own recordings are rare but are exactly what the demo hears, so they get 3× more augmented copies.
5. **A fixed selection rule.** The lowest EER on uz / en / ru wins; a model within 0.005 of it that is at least 20% faster is preferred.
   The rule was fixed before the results, and it is applied the same way to every experiment.

## Results

**Metric:** EER (equal error rate) = the error rate at the threshold where "human called AI" and "AI called human" are equally
frequent. It is the standard metric in voice anti-spoofing; lower is better. All numbers are per recording, out-of-fold,
from 5-fold cross-validation over 19,363 recordings (9,805 human, 9,558 AI) and their augmented copies.
The full table with speed and size: `results/experiments.md`.

| # | Approach | Accuracy | ROC-AUC | EER ↓ | EER real mic |
|---|---|---|---|---|---|
| E1 | Majority baseline | 0.511 | 0.500 | 0.500 | – |
| E2 | Logistic regression (99 acoustic features) | 0.640 | 0.702 | 0.372 | 0.573 |
| E3 | Random forest (our first prototype) | 0.640 | 0.745 | 0.348 | 0.593 |
| E4 | SVM (RBF) | 0.641 | 0.724 | 0.353 | 0.585 |
| E5 | Random forest + augmentation | 0.756 | 0.849 | 0.245 | 0.522 |
| E6 | VoxCNN (own), no augmentation | 0.690 | 0.788 | 0.299 | 0.387 |
| E7 | VoxCNN small + augmentation | 0.853 | 0.931 | 0.148 | 0.411 |
| E8 | VoxCNN + augmentation | 0.885 | 0.950 | 0.120 | 0.393 |
| E10 | VoxCNN-wide + augmentation (own, from scratch, log-mel) | 0.903 | 0.963 | 0.100 | 0.389 |
| E11 | WavLM-Base+ features (pretrained, frozen) + own MLP | 0.910 | 0.966 | 0.096 | 0.409 |
| E15 | **XLS-R 300M** features (pretrained on 128 languages incl. Uzbek + Russian, frozen) + own MLP | 0.941 | 0.983 | 0.063 | 0.361 |
| E16 | **WavLM-Large** features (pretrained, frozen) + own MLP | 0.940 | 0.982 | 0.064 | 0.322 |
| E13 | VoxCNN-wide on a **linear-frequency** spectrogram (LFCC-style front-end) | 0.893 | 0.957 | 0.112 | 0.331 |
| E21 | XLS-R 300M **fine-tuned** by us (LoRA updates in its first 16 layers, on raw audio) + own head | 0.907 | 0.971 | 0.091 | 0.363 |
| E9 | Ensemble E5 + E10 | 0.898 | 0.959 | 0.101 | 0.373 |
| E12 | Ensemble E10 + E11 | 0.929 | 0.978 | 0.073 | 0.397 |
| E14 | Ensemble E10 + E13 + E11 | 0.927 | 0.979 | 0.071 | 0.311 |
| E17 | Ensemble E10 + E15 | 0.942 | 0.984 | 0.060 | 0.331 |
| E18 | Ensemble E10 + E16 | 0.942 | 0.983 | 0.061 | 0.353 |
| E19 | Ensemble E10 + E11 + E15 + E16 (previous model) | 0.946 | 0.987 | 0.053 | 0.349 |
| E22 | Ensemble E10 + E21 | 0.926 | 0.977 | 0.075 | 0.363 |
| E23 | Ensemble E10 + E11 + E15 + E16 + E21 | 0.947 | 0.987 | 0.053 | 0.355 |
| **E20** | **Weighted ensemble 0.2 E10 + 0.1 E11 + 0.3 E15 + 0.3 E16 + 0.1 E13 (weights learned per fold; selected)** | **0.948** | **0.988** | **0.051** | **0.329** |

*EER real mic* = the 320 real microphone recordings of the team and classmates (live speech, voices played from a phone), out-of-fold.

**Why E20.** The bigger frozen encoders gave the largest single gain of the project: alone, XLS-R (E15) and WavLM-Large (E16) beat
our earlier best ensemble E12 (0.063 / 0.064 vs 0.073). Our CNNs and the encoder classifiers make different mistakes, so combining
them helps again: the plain average of four (E19) reaches 0.053 (0.041 on uz / en / ru). E20 learns weights (the weights for each
test fold are chosen on the other four folds only) and reaches **0.051** (**0.040** on uz / en / ru, better than E19 in 4 of 5 folds).
It combines our two CNNs with all three frozen encoders; the fine-tuned XLS-R (E21) gets weight 0 (next paragraph). Since the
classmates' real microphone recordings were added, all numbers are a bit higher than before: these recordings are the hardest
part of the data. Our own trained parts (two CNNs, three small MLPs) are 32 MB; the reused encoders have 94M + 300M + 316M parameters.

**Fine-tuning XLS-R (E21).** The other encoder experiments compute XLS-R features once and train only a classifier on top.
E21 adapts the encoder itself: every linear layer in its first 16 transformer layers gets a small trainable low-rank update
(LoRA, Hu et al. 2021; the 300M original weights stay frozen), trained on the raw 2 s windows together with our head
(2.9M trained numbers, an 11.6 MB file). 2 epochs, ~28 min per fold on an RTX 4060 (2.4 h for the 5 folds).
Honest result: alone it is **worse** than the frozen XLS-R with our MLP (uz / en / ru EER 0.081 vs 0.051, worse in all 5 folds).
Probably with ~2,800 AI voice groups, adapting 16 layers fits the training voices more than the fake artefacts, while frozen
features from 4 layers generalise better. Before the silence fix (*Code check* below) E20 still gave it weight 0.1 for a small
gain (0.0403 vs 0.0413 on uz / en / ru). Retrained with the fix, the weight search gives it 0, so the app does not use it. As a
candidate it even costs a little: 2 of the 5 nested searches gave it 0.1 (0.0404 with it, 0.0396 without it).

**What mattered most** (same folds, EER):
* Augmentation: our CNN 0.299 → 0.120 (E6 → E8).
* A CNN on spectrograms instead of hand-crafted features: 0.245 → 0.100 (E5 → E10).
* Frozen self-supervised encoders next to our CNN: 0.096 → 0.073 (E11 → E12), bigger ones 0.073 → 0.053 (E12 → E19).
* Training our CNNs for 20 epochs instead of 12: E10 alone 0.096 → 0.090 on uz / en / ru (one-off study, same folds).
* More TTS voice identities for ru / uz (see the data versions below).

**Tests outside the dataset** (`scripts/evaluate.py`, `results/external_tests.md`). Cross-validation only reuses our own data, so we
also test on recordings that are not in it. *Unseen* is the hard test: new people (FLEURS **test** speakers; training used train + dev),
a TTS engine we never trained on (**Meta MMS-TTS**) and **6 Piper voices** kept out of training. *Holdout* has 168 new clips of known
kinds (new FLEURS clips, fresh Microsoft TTS phrases, voice-changer copies). Every clip is also scored as a copy played through a
simulated speaker into a laptop mic.

| E20 | clean | through speaker → mic |
|---|---|---|
| Unseen: new human speakers called human (40 per language) | **100%** | 97.5% |
| Unseen: MMS-TTS caught (new engine, uz / ru / en) | **100%** | 85.6% |
| Unseen: new Piper voices caught (ru / en) | **100%** | 69.0% |
| Unseen: EER | **0.000** | 0.052 |
| Holdout: accuracy (168 clips) | **100%** | 100% |

On clean audio the model generalises to new people, voices and engines. Through a phone it is harder: the first E19 (before the
bigger data) had EER 0.103 there, later models 0.071, 0.064 and 0.060, the current E20 (retrained with the silence fix) 0.052.
At the fixed 50% threshold it is right on 87.3% of these copies (88.8% before the fix): more MMS voices caught (86% vs 80%),
fewer Piper voices (69% vs 79%), and 3 of 120 human copies called AI. About a fifth of new AI voices played through a phone are
still missed.

**Real microphone.** On real laptop-mic recordings every voice model is much weaker (EER 0.31–0.59 in the table above). Most mistakes are
live clips of one team member speaking far from the laptop: without bass they sound like a phone speaker. Earlier hand tests with
AI played from a phone: `results/mic_channel.md`. So the app judges **microphone input differently** (next section).

**Which rule for microphone input?** A one-off study (done with an earlier E20, 4 members) on the 89 real mic recordings that have out-of-fold scores from both models
(65 live voices, 24 AI voices played from a phone; same 5-fold CV as above). Every threshold was fitted on 4/5 of the recordings and
tested on the other 1/5, repeated 50 times:

| Rule for a microphone recording | Human correct | AI caught | Balanced |
|---|---|---|---|
| Voice model E20 ≥ 50% (what an uploaded file gets) | 40% | 38% | 39% |
| E20 ≥ 50% or playback ≥ 70% (the app's earlier hand-made rule) | 37% | 79% | 58% |
| E20 with its own fitted threshold | 13% | 91% | 52% |
| **Playback detector, fitted threshold (used now)** | **85%** | **94%** | **90%** |
| Fitted weighted mix of E20 and playback | 85% | 94% | 90% (the fit puts all weight on playback) |
| Playback, or E20 ≥ 0.9 | 72% | 94% | 83% |

On live microphone audio the voice model is no better than chance (EER 0.61 on these 89): it learned clean digital fakes.
Whether the sound comes from a loudspeaker is what really separates them, and adding the voice model only adds false alarms.
So in the app, **a microphone recording is judged by the playback detector** with a calibrated threshold, and an uploaded file by
the voice model; the page shows both scores.

**Update after the class test (videos of real people).** Classmates played YouTube Shorts of real people from a phone into the
mic, and the playback rule alone called them AI: correct that the sound came from a device, wrong as an answer. On these
recordings, which no model had seen, the voice model said "human" on every one. So the microphone rule is now
**AI = played from a device AND the voice model says AI** (score = the smaller of the two). Three answers: live voice /
a real person played from a device ("recording") / AI played from a device. Counted on all real mic recordings (the
team's live voices and scripted replays were in the voice model's training, the classmates' recordings were not):

| Real mic recordings | Called AI, playback only | Called AI, new rule |
|---|---|---|
| Real people played from a phone (videos, scripted replays; 110) | 81 | **0** |
| Live voices of the team (62) | 1 | **0** |
| AI played from a phone, scripted (18) | 18 | **18** |
| AI played by classmates, newest TTS voices (26) | **21** | 6 |

Honest limit: the voice model misses most of the classmates' newest AI voices once they go through a phone speaker. We
retrained with their corrections: out-of-fold (the clip's group never in training) the voice model still catches only 19% of
the AI recordings that classmates reported (mostly played into the mic), and 37% of our scripted speaker replays (all versions,
`results/experiments.md`). So through a phone speaker it
can tell "real person" reliably, but not yet "AI": that needs many more AI-through-phone recordings. `train_playback.py` no longer counts "It was a human" corrections
as live voices, because a real person's video played from a phone is human but not live.

**Data versions** (same model E12, same folds). Russian and Uzbek AI speech first came from only 2 native voices each, so we added
voice identities twice: v2 = multilingual Edge voices and Turkish / Azerbaijani / Kazakh voices reading ru / uz text, 8 more English
Piper voices (+773 files); v3 = Piper voices of *neighbouring* languages (Ukrainian, Kazakh, Bulgarian reading Russian; Turkish and
Kazakh in Cyrillic reading Uzbek; +420 files, 17 identities).
Last (v4, 19,170 files): 42 clips made on an online TTS site (several en / ru voices; its Chinese and Japanese
clips were skipped after language ID with Whisper). Before retraining the model already caught 37 of the 42; out-of-fold, with
that site's voices never in training, 82.5% of their windows are caught. CV and outside tests stayed the same (uz / en / ru EER
0.039 before and after; unseen phone → mic EER 0.070 → 0.071), and the model now knows this site.

| | v1 (17,917 files) | v2 (18,711) | **v3 (19,128)** |
|---|---|---|---|
| CV EER, E12 | 0.077 | 0.071 | **0.069** |
| Unseen voices, clean EER | 2.6% | 1.5% | **0.0%** |
| Unseen Russian Piper voices caught | – | 60.0% | **80.0%** |
| Unseen voices, phone → mic EER | 17.9% | **13.8%** | 15.3% |

**Rejected experiment.** With the v3 data we also tried two more augmentations for laptop mics: a spectral **noise gate** (like
Windows / browser noise suppression) and a **distant talker** (room echo + high-pass). Trained once with and once without them:
CV EER 0.072 vs **0.069**, phone → mic EER 16.8% vs **15.3%**, speaker-replay EER 2.1% vs **0.0%**. They made things worse, so they
were removed (the code is in the git history, commit `2a7582e`). Our explanation: a "bass-less, gated" live voice looks like AI
played from a phone, which blurs the cue the model uses for replays.

**Checks and tried variants (final audit).** No recording is in two groups or has two labels. A codec test: human clips stay
100% correct after MP3 / Opus / AAC compression, so the model does not use "compressed = AI". Out-of-fold errors of an earlier E20 were
0.6–0.8% on clean originals; most remaining errors are degraded copies of a few engines (voice-changer, gTTS, XTTS). Tried and
not adopted because the gain was within seed noise (~0.002 EER): longer MLP training, one MLP on both encoders' features,
averaging two CNN seeds, and for the playback detector a second seed or adding a linear-spectrogram CNN.

**Code check (December 2026).** We re-read all the code and fixed what was wrong:
* **Silence removal repeated audio.** Around a pause shorter than 100 ms the 50 ms margins of the two speech parts
  overlapped and both were kept, so 2.7% of all audio (in 84% of the files) was a repeated piece of 10–100 ms. Fixed in
  `audio.clean` (a mask instead of cut-and-join); 461 instead of 391 minutes now count as removed. Everything was retrained
  with the fix (December 8). Out-of-fold: uz / en / ru EER the same (0.040), all languages 0.053 → 0.051, real mic
  0.355 → 0.329, humans called AI 1,063 → 976 of 30,375 recordings. Unseen voices through a simulated phone: EER 0.060 →
  0.052, but 88.8% → 87.3% right at the 50% threshold (tests outside the dataset, above).
* **The speed column was wrong.** The GPU time was read before the GPU had finished (its work runs asynchronously: the
  same CNN once measured 7.0 and 2.4 ms), and the frozen encoders' times were guesses (25 / 70 / 70 ms; measured: 10 / 10 /
  17 ms). Now every model is timed the same way (one 2 s window on the GPU, encoder included). Timed inside the 5-hour
  training run, the frozen encoders came out about twice as slow (probably a hot GPU after hours of training), so the table
  was timed again on the idle GPU with the same function. The selection does not depend on it: E19 takes 39 ms vs 40 ms
  for E20 (79 vs 82 in the run), far from the 20% the rule asks for.
* **Fine-tuning ran a useless backward pass** through XLS-R's frozen CNN front-end (transformers makes the input require
  a gradient unless the front-end is frozen explicitly). Same gradients, now 25% faster and 1 GB less GPU memory.
* Smaller: `transformers` was missing from `requirements.txt`; an empty upload left a temporary file behind; a speaker
  name with `___` broke the `<group>__<id>` file names.

### Playback detector ("is the voice coming from a speaker?")
A second model (`scripts/train_playback.py`, `results/playback.md`), trained on 87 real replays recorded with a microphone
(50 of them AI voices played from a phone into the app), 79 live recordings and 2,500 simulated replays. It is one half of the
**microphone rule** in the app (see above): "played from a device" when its score is at least the threshold calibrated on the real recordings
(now 0.24; the page shows it rescaled so the threshold is 50%). Per real recording, nested (threshold fitted on 4/5, tested on 1/5):

| Model | Accuracy | Live voice accepted | Played from a device caught |
|---|---|---|---|
| **P1 our VoxCNN on log-mel (selected)** | **86.9%** | 86.8% | 87.0% |
| P2 WavLM-Base+ features + our MLP | 81.1% | 84.6% | 77.6% |

These numbers count every replay as "caught", also replays of human voices (which the app should flag too: not spoken live).
The study above counts only AI vs live human, so its numbers differ. `train_playback.py` recalibrates the threshold on every run,
chooses and judges the model by this per-recording accuracy, needs at least 75% to enable it, and never replaces a working
detector with a worse one (it saves `models/playback_candidate.pt` instead). That happened after the silence fix: retrained
with it, P1 reached 84.5% (live 85.5%, played 83.6%; threshold 0.32), within the noise of 166 recordings but not better,
so the detector above stays. Its input differs from the fixed one only by the removed repeats.

## Data

Counts are the recordings behind the current model (uz / en / ru; `results/data_report.md`).

| Class | Source | How | Files |
|---|---|---|---|
| Human | **Google FLEURS** (CC-BY-4.0), uz / ru / en | `import_human.py`, balanced over sentences, 2–25 s | 8,560 |
| Human | **LibriSpeech dev-clean** (CC-BY-4.0), 40 speakers | `import_human.py` | 997 |
| Human | **Team and classmates' microphone recordings**, real speaker replays of human voices, "wrong answer" corrections | app → *Collect data*, `record_mic.py` | 248 |
| AI | Microsoft Edge neural TTS, 62 voices (incl. multilingual and tr / az / kk voices reading ru / uz) | `generate_ai.py --engine edge / edge-extra` | 3,225 |
| AI | Piper (VITS) offline TTS, 12 voices + 17 neighbouring-language identities (6 voices kept out for testing) | `--engine piper / piper-cross` | 1,259 |
| AI | Google TTS | `--engine gtts` | 500 |
| AI | Windows SAPI | `--engine sapi` | 60 |
| AI | **XTTS-v2 voice cloning** of real FLEURS / LibriSpeech speakers | `--engine xtts` | 873 |
| AI | **Voice changers**: pitch shift, formant / gender, speed + pitch, robot | `make_fakes.py` (ffmpeg rubberband) | 2,799 |
| AI | Vocoder resynthesis (Griffin-Lim) | `make_fakes.py` | 719 |
| AI | Voices made on an online TTS site (en / ru) | made by the team on the site | 42 |
| AI | **AI played from a phone or speaker into the laptop mic**, and "wrong answer" corrections | app, `record_mic.py replay` | 81 |
| | **Total** | | **9,805 human (24.7 h after cleaning) / 9,558 AI (20.8 h)** |

File names carry the metadata: `<group>__<rest>.wav`, e.g. `fl-uz-s1591__…wav` = human, Uzbek, FLEURS sentence 1591
(details in `voxcheck/data.py`).

## Reproduce / retrain

```powershell
# downloads, outside the repo in ../downloads_raw/:
#   LibriSpeech dev-clean.tar.gz                         https://www.openslr.org/12
#   FLEURS data/<lang>/audio/dev.tar.gz + dev.tsv        https://huggingface.co/datasets/google/fleurs
python run_pipeline.py               # everything: data, features, training (data steps skip existing files)
python run_pipeline.py --skip-data   # after new recordings: features (~40 min) + training (~5 h) on an RTX 4060
python scripts/train.py --quick      # 5% of the data, 1 epoch, saves nothing: checks the code in a few minutes
python scripts/evaluate.py --build   # tests outside the dataset (build the test sets once, needs internet)
python scripts/record_mic.py live --name <you> --minutes 5     # live microphone speech
python scripts/record_mic.py replay --n 300                     # the laptop plays dataset clips into its own mic
```
GPU training needs the CUDA build of PyTorch: `pip install torch --index-url https://download.pytorch.org/whl/cu126`.

## Working as a team

**Code:** clone, work on your own branch, open a pull request.
```powershell
git clone https://github.com/turgunpulatn/AI_project.git
cd AI_project
pip install -r requirements.txt
git checkout -b <your-name>/<what-you-change>
```

**Recording voices from your own laptop or phone (nothing to install).** The project owner runs
`powershell -ExecutionPolicy Bypass -File scripts\share.ps1` (needs `tools\cloudflared.exe` or `winget install --id Cloudflare.cloudflared`).
It prints a temporary `https://….trycloudflare.com` link and a team **access code**. Open the link, go to **Collect data**, enter
the code, tick the consent box, record and save. Recordings land in `dataset/` on the owner's laptop, each with a line in
`dataset/consent_log.csv`. HTTPS matters: browsers only allow the microphone on `https://` (or localhost).

**Most useful recordings:** your own voice (label *human*) at different distances from the microphone, and AI voices played
**from your phone** into the microphone (label *ai*), in Uzbek, English and Russian. One speaker name per person, so the
cross-validation can keep each person's clips together. Then retrain with `python run_pipeline.py --skip-data`.

## Reused (disclosed)

* **Data:** FLEURS (Conneau et al., 2022, CC-BY-4.0), LibriSpeech (Panayotov et al., 2015, CC-BY-4.0).
* **Pretrained encoders** (their own weights are never changed by us): WavLM-Base+ and WavLM-Large (Microsoft, MIT licence),
  XLS-R 300M (Meta, Apache-2.0). Frozen, with our small classifiers on top (E11, E15, E16); in E21 our LoRA updates and head are
  trained on top of the frozen XLS-R weights. VoxCNN is trained from random initialisation on our data.
  No pretrained deepfake detector is used.
* **Tools used only to *make* fakes:** Microsoft Edge TTS (edge-tts), Google TTS (gTTS), Piper voices (rhasspy/piper-voices),
  Coqui XTTS-v2 (CPML licence, non-commercial), Windows SAPI, ffmpeg rubberband; Meta MMS-TTS only in the test set.
* **Libraries:** PyTorch, Hugging Face transformers, scikit-learn, librosa, scipy, Flask, ffmpeg.

## Limitations and next steps

* **Real microphones are the weak spot.** On live mic audio the voice model alone is weak, so mic input also needs the
  playback detector (AI = played from a device AND the voice model says AI; the detector alone is right on about 87% of real
  recordings). It learned "live voice" from few people, laptops and rooms
  (79 recordings), so other people, rooms and phones will do worse. The fix is data: live and phone → mic recordings from many
  people, phones, distances and rooms; `train_playback.py` then recalibrates the threshold by itself.
* A recording **without a voice** (only room hiss, hum or rumble) gets "No voice found" instead of a verdict. Before, it was
  turned up to speech loudness and judged like a voice (a silent mic recording got "40% AI, uncertain"). The check
  (`audio.voice_spread_db`): in the speech band 300–4000 Hz the loudest moments must be at least 6 dB above the pauses.
  Every speech recording of the dataset and the outside tests gives 10.6 dB or more, steady noise less than 3.5 dB.
  Noise that is not steady (typing, music) still gets a meaningless verdict. The check also found one FLEURS clip in the
  dataset with no speech at all (`fl-en-s1249__6709647245562626320.wav`, labelled human).
* A voice sent straight into a **virtual microphone** (software, no loudspeaker) is not "played from a device", so the mic rule
  cannot catch it; upload such audio as a file instead, where the voice model decides.
* Unseen fake generators (e.g. ElevenLabs, new cloning models) may be harder; every new engine in `dataset/ai` helps.
  Speed + pitch voice changers are the weakest attack type (80% caught).
* Fine-tuning the encoder (E21, LoRA) did not beat the frozen encoder on our data. More epochs or other learning rates might,
  but each try costs ~2.5 h of GPU time; more real data (many voices, phones, rooms) is the surer lever.
* FLEURS has no speaker ids, so human FLEURS clips are grouped by sentence and one speaker can appear in two folds (slightly
  optimistic for the human class). LibriSpeech is split by speaker.
* Voice-changer and vocoder fakes are labelled AI: right for anti-fraud (the voice is not the caller's real voice), but they are
  signal-processing fakes, not neural TTS. Real 8 kHz phone calls are simulated, not recorded.
