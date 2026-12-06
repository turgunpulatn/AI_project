# Experiments

5-fold cross-validation grouped by speaker / TTS voice / sentence; metrics per recording (clean + augmented versions). EER = equal error rate (lower is better), the standard anti-spoofing metric. *Real mic* = the team's own laptop-microphone recordings (live speech and AI played from a phone), original versions only.

| # | Approach | What changed | Accuracy | F1 (AI) | ROC-AUC | EER | **EER uz/en/ru** | EER real mic | Params | ms / 2 s window | Selected |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 | Baseline (majority class) | - | 0.510 | 0.000 | 0.500 | 0.500 ± 0.000 | 0.500 | 0.500 | - | 0.02 |  |
| E2 | Logistic regression | 99 hand-crafted acoustic features | 0.639 | 0.699 | 0.706 | 0.368 ± 0.023 | 0.361 | 0.609 | - | 0.17 |  |
| E3 | Random forest (old demo) | same features, 300 trees | 0.640 | 0.725 | 0.746 | 0.346 ± 0.012 | 0.340 | 0.606 | - | 29.18 |  |
| E4 | SVM (RBF) | same features | 0.640 | 0.703 | 0.721 | 0.353 ± 0.010 | 0.347 | 0.598 | - | 0.41 |  |
| E5 | Random forest + augmentation | + replay/codec/noise augmented copies | 0.757 | 0.750 | 0.851 | 0.243 ± 0.011 | 0.236 | 0.478 | - | 61.73 |  |
| E6 | VoxCNN (own) - no augmentation | log-mel, 4 conv blocks | 0.688 | 0.728 | 0.781 | 0.308 ± 0.003 | 0.303 | 0.396 | 313k | 5.74 |  |
| E7 | VoxCNN (own) - small + augmentation | 4x fewer channels, + aug + SpecAugment | 0.856 | 0.848 | 0.932 | 0.147 ± 0.007 | 0.139 | 0.402 | 83k | 1.03 |  |
| E8 | VoxCNN (own) + augmentation | + replay/codec/noise aug + SpecAugment | 0.885 | 0.879 | 0.951 | 0.119 ± 0.004 | 0.110 | 0.370 | 313k | 5.67 |  |
| E10 | VoxCNN-wide (own) + augmentation | 2x channels (more capacity) | 0.905 | 0.900 | 0.963 | 0.100 ± 0.006 | 0.091 | 0.407 | 1215k | 5.05 |  |
| E11 | WavLM-Base+ (pretrained, frozen) + own MLP | self-supervised speech features (reused) + our classifier | 0.911 | 0.907 | 0.966 | 0.095 ± 0.011 | 0.086 | 0.370 | 94M frozen + 1196k | 25.0 |  |
| E15 | XLS-R 300M (pretrained, frozen, 128 languages) + own MLP | multilingual encoder: its pretraining includes Uzbek and Russian | 0.943 | 0.940 | 0.983 | 0.061 ± 0.010 | 0.050 | 0.371 | 300M frozen + 2114k | 70.0 |  |
| E16 | WavLM-Large (pretrained, frozen) + own MLP | 3x bigger WavLM | 0.942 | 0.939 | 0.982 | 0.062 ± 0.010 | 0.052 | 0.357 | 316M frozen + 2114k | 70.0 |  |
| E13 | VoxCNN-wide (own) on linear-frequency spectrogram + aug | linear bands keep high-frequency TTS/vocoder artefacts (LFCC front-end) | 0.890 | 0.884 | 0.956 | 0.114 ± 0.010 | 0.105 | 0.388 | 1215k | 0.93 |  |
| E9 | Ensemble E5 + E10 | average of best classical + best CNN | 0.899 | 0.894 | 0.961 | 0.100 ± 0.007 | 0.090 | 0.404 | - + 1215k | 66.78 |  |
| E12 | Ensemble E10 + E11 | average of our CNN + WavLM classifier | 0.929 | 0.925 | 0.979 | 0.071 ± 0.008 | 0.061 | 0.407 | 1215k + 94M frozen + 1196k | 30.05 |  |
| E14 | Ensemble E10 + E13 + E11 | average of mel CNN + linear-spectrogram CNN + WavLM classifier | 0.926 | 0.922 | 0.980 | 0.071 ± 0.007 | 0.061 | 0.355 | 1215k + 1215k + 94M frozen + 1196k | 30.98 |  |
| E17 | Ensemble E10 + E15 | average of our CNN + XLS-R 300M classifier | 0.943 | 0.940 | 0.984 | 0.058 ± 0.006 | 0.048 | 0.384 | 1215k + 300M frozen + 2114k | 75.05 |  |
| E18 | Ensemble E10 + E16 | average of our CNN + WavLM-Large classifier | 0.942 | 0.940 | 0.984 | 0.060 ± 0.008 | 0.050 | 0.370 | 1215k + 316M frozen + 2114k | 75.05 |  |
| E19 | Ensemble E10 + E11 + E15 + E16 | average of our CNN + every frozen-encoder classifier | 0.948 | 0.946 | 0.987 | 0.051 ± 0.009 | 0.039 | 0.359 | 1215k + 94M frozen + 1196k + 300M frozen + 2114k + 316M frozen + 2114k | 170.05 | ✔ |
| E20 | Weighted ensemble 0.2 E10 + 0.1 E11 + 0.3 E15 + 0.3 E16 + 0.1 E13 | weights chosen on the other folds (nested grid search) | 0.949 | 0.947 | 0.988 | 0.051 ± 0.009 | 0.039 | 0.370 | 1215k + 94M frozen + 1196k + 300M frozen + 2114k + 316M frozen + 2114k + 1215k | 170.98 |  |

**Selected: E19 – Ensemble E10 + E11 + E15 + E16** — lowest EER on uz/en/ru = 0.039 (AUC 0.987).
Rule: lowest EER on uz/en/ru; a model within 0.005 of the best that is at least 20% faster is preferred.

Confusion matrix of the selected model (out-of-fold, rows = true, cols = predicted):

| | pred Human | pred AI |
|---|---|---|
| true Human | 29229 | 1013 |
| true AI | 2066 | 26979 |

![ROC](roc_best.png)

## Selected model: detection per attack type

| Type | Recordings | Correct |
|---|---|---|
| Real human | 30242 | 96.7% |
| Neural TTS (Microsoft) | 9675 | 98.5% |
| User-reported mistakes | 371 | 17.5% |
| Neural TTS (Google) | 1500 | 90.9% |
| Other AI | 34 | 11.8% |
| Neural TTS (Piper / VITS) | 3780 | 91.9% |
| AI played through a real speaker | 126 | 31.0% |
| Classic TTS (Windows SAPI) | 180 | 94.4% |
| Voice changer: speed+pitch | 1675 | 80.9% |
| Voice changer: formant / gender | 2579 | 91.9% |
| Voice changer: pitch shift | 3118 | 97.7% |
| Voice changer: robot | 1089 | 98.8% |
| Vocoder resynthesis | 2173 | 93.6% |
| Neural TTS (online voice site, en / ru) | 126 | 85.7% |
| Voice cloning (XTTS-v2) | 2619 | 89.4% |

## Selected model: accuracy per language

| Language | Recordings | Human correct | AI caught |
|---|---|---|---|
| en | 23112 | 95.2% | 94.7% |
| ru | 18295 | 98.6% | 91.6% |
| team | 2027 | 81.4% | 37.5% |
| uz | 15853 | 99.2% | 96.0% |
