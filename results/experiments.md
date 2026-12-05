# Experiments

5-fold cross-validation grouped by speaker / TTS voice / sentence; metrics per recording (clean + augmented versions). EER = equal error rate (lower is better), the standard anti-spoofing metric. *Real mic* = the team's own laptop-microphone recordings (live speech and AI played from a phone), original versions only.

| # | Approach | What changed | Accuracy | F1 (AI) | ROC-AUC | EER | **EER uz/en/ru** | EER real mic | Params | ms / 2 s window | Selected |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 | Baseline (majority class) | - | 0.505 | 0.000 | 0.500 | 0.500 ± 0.000 | 0.500 | 0.343 | - | 0.01 |  |
| E2 | Logistic regression | 99 hand-crafted acoustic features | 0.644 | 0.724 | 0.684 | 0.386 ± 0.025 | 0.384 | 0.526 | - | 0.17 |  |
| E3 | Random forest (old demo) | same features, 300 trees | 0.645 | 0.736 | 0.741 | 0.351 ± 0.009 | 0.350 | 0.514 | - | 29.19 |  |
| E4 | SVM (RBF) | same features | 0.642 | 0.724 | 0.711 | 0.363 ± 0.018 | 0.361 | 0.454 | - | 0.39 |  |
| E5 | Random forest + augmentation | + replay/codec/noise augmented copies | 0.759 | 0.756 | 0.854 | 0.240 ± 0.017 | 0.238 | 0.444 | - | 27.77 |  |
| E6 | VoxCNN (own) - no augmentation | log-mel, 4 conv blocks | 0.690 | 0.735 | 0.781 | 0.308 ± 0.011 | 0.306 | 0.411 | 313k | 1.2 |  |
| E7 | VoxCNN (own) - small + augmentation | 4x fewer channels, + aug + SpecAugment | 0.864 | 0.860 | 0.937 | 0.137 ± 0.013 | 0.133 | 0.381 | 83k | 0.78 |  |
| E8 | VoxCNN (own) + augmentation | + replay/codec/noise aug + SpecAugment | 0.893 | 0.890 | 0.956 | 0.109 ± 0.013 | 0.105 | 0.381 | 313k | 1.54 |  |
| E10 | VoxCNN-wide (own) + augmentation | 2x channels (more capacity) | 0.907 | 0.904 | 0.965 | 0.096 ± 0.008 | 0.092 | 0.365 | 1215k | 1.7 |  |
| E11 | WavLM-Base+ (pretrained, frozen) + own MLP | self-supervised speech features (reused) + our classifier | 0.914 | 0.911 | 0.968 | 0.090 ± 0.014 | 0.085 | 0.540 | 94M frozen + 1196k | 25.0 |  |
| E15 | XLS-R 300M (pretrained, frozen, 128 languages) + own MLP | multilingual encoder: its pretraining includes Uzbek and Russian | 0.945 | 0.944 | 0.985 | 0.056 ± 0.011 | 0.051 | 0.388 | 300M frozen + 2114k | 70.0 |  |
| E16 | WavLM-Large (pretrained, frozen) + own MLP | 3x bigger WavLM | 0.945 | 0.943 | 0.984 | 0.059 ± 0.012 | 0.053 | 0.414 | 316M frozen + 2114k | 70.0 |  |
| E13 | VoxCNN-wide (own) on linear-frequency spectrogram + aug | linear bands keep high-frequency TTS/vocoder artefacts (LFCC front-end) | 0.898 | 0.895 | 0.962 | 0.104 ± 0.014 | 0.100 | 0.381 | 1215k | 0.84 |  |
| E9 | Ensemble E5 + E10 | average of best classical + best CNN | 0.902 | 0.898 | 0.962 | 0.096 ± 0.010 | 0.091 | 0.388 | - + 1215k | 29.47 |  |
| E12 | Ensemble E10 + E11 | average of our CNN + WavLM classifier | 0.933 | 0.931 | 0.980 | 0.068 ± 0.010 | 0.063 | 0.477 | 1215k + 94M frozen + 1196k | 26.7 |  |
| E14 | Ensemble E10 + E13 + E11 | average of mel CNN + linear-spectrogram CNN + WavLM classifier | 0.931 | 0.929 | 0.982 | 0.066 ± 0.010 | 0.061 | 0.372 | 1215k + 1215k + 94M frozen + 1196k | 27.54 |  |
| E17 | Ensemble E10 + E15 | average of our CNN + XLS-R 300M classifier | 0.946 | 0.944 | 0.986 | 0.055 ± 0.009 | 0.049 | 0.414 | 1215k + 300M frozen + 2114k | 71.7 |  |
| E18 | Ensemble E10 + E16 | average of our CNN + WavLM-Large classifier | 0.945 | 0.943 | 0.985 | 0.057 ± 0.010 | 0.051 | 0.405 | 1215k + 316M frozen + 2114k | 71.7 |  |
| E19 | Ensemble E10 + E11 + E15 + E16 | average of our CNN + every frozen-encoder classifier | 0.950 | 0.949 | 0.989 | 0.048 ± 0.011 | 0.041 | 0.414 | 1215k + 94M frozen + 1196k + 300M frozen + 2114k + 316M frozen + 2114k | 166.7 |  |
| E20 | Weighted ensemble 0.1 E10 + 0.1 E11 + 0.3 E15 + 0.3 E16 + 0.2 E13 | weights chosen on the other folds (nested grid search) | 0.951 | 0.950 | 0.990 | 0.045 ± 0.011 | 0.039 | 0.372 | 1215k + 94M frozen + 1196k + 300M frozen + 2114k + 316M frozen + 2114k + 1215k | 167.54 | ✔ |

**Selected: E20 – Weighted ensemble 0.1 E10 + 0.1 E11 + 0.3 E15 + 0.3 E16 + 0.2 E13** — lowest EER on uz/en/ru = 0.039 (AUC 0.990).
Rule: lowest EER on uz/en/ru; a model within 0.005 of the best that is at least 20% faster is preferred.

Confusion matrix of the selected model (out-of-fold, rows = true, cols = predicted):

| | pred Human | pred AI |
|---|---|---|
| true Human | 28276 | 993 |
| true AI | 1819 | 26876 |

![ROC](roc_best.png)

## Selected model: detection per attack type

| Type | Recordings | Correct |
|---|---|---|
| Real human | 29269 | 96.6% |
| Neural TTS (Microsoft) | 9675 | 98.1% |
| User-reported mistakes | 147 | 40.1% |
| Neural TTS (Google) | 1500 | 88.2% |
| Other AI | 34 | 67.6% |
| Neural TTS (Piper / VITS) | 3780 | 93.5% |
| AI played through a real speaker | 126 | 41.3% |
| Classic TTS (Windows SAPI) | 180 | 91.1% |
| Voice changer: speed+pitch | 1675 | 81.9% |
| Voice changer: formant / gender | 2579 | 92.9% |
| Voice changer: pitch shift | 3118 | 97.9% |
| Voice changer: robot | 1089 | 97.8% |
| Vocoder resynthesis | 2173 | 93.7% |
| Voice cloning (XTTS-v2) | 2619 | 88.2% |

## Selected model: accuracy per language

| Language | Recordings | Human correct | AI caught |
|---|---|---|---|
| en | 23025 | 95.4% | 95.0% |
| ru | 18256 | 98.6% | 91.4% |
| team | 830 | 45.9% | 67.4% |
| uz | 15853 | 99.2% | 95.9% |
