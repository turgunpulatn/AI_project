# Experiments

5-fold cross-validation grouped by speaker / TTS voice / sentence; metrics per recording (clean + augmented versions). EER = equal error rate (lower is better), the standard anti-spoofing metric. *Real mic* = the team's own laptop-microphone recordings (live speech and AI played from a phone), original versions only.

| # | Approach | What changed | Accuracy | F1 (AI) | ROC-AUC | EER | **EER uz/en/ru** | EER real mic | Params | ms / 2 s window | Selected |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 | Baseline (majority class) | - | 0.505 | 0.000 | 0.500 | 0.500 ± 0.000 | 0.500 | 0.343 | - | 0.01 |  |
| E2 | Logistic regression | 99 hand-crafted acoustic features | 0.644 | 0.724 | 0.684 | 0.386 ± 0.025 | 0.384 | 0.526 | - | 0.17 |  |
| E3 | Random forest (old demo) | same features, 300 trees | 0.645 | 0.736 | 0.741 | 0.351 ± 0.009 | 0.350 | 0.514 | - | 61.31 |  |
| E4 | SVM (RBF) | same features | 0.642 | 0.724 | 0.711 | 0.363 ± 0.018 | 0.361 | 0.454 | - | 0.42 |  |
| E5 | Random forest + augmentation | + replay/codec/noise augmented copies | 0.759 | 0.756 | 0.854 | 0.240 ± 0.017 | 0.238 | 0.444 | - | 28.26 |  |
| E6 | VoxCNN (own) - no augmentation | log-mel, 4 conv blocks | 0.693 | 0.735 | 0.786 | 0.304 ± 0.017 | 0.302 | 0.388 | 313k | 0.83 |  |
| E7 | VoxCNN (own) - small + augmentation | 4x fewer channels, + aug + SpecAugment | 0.853 | 0.848 | 0.931 | 0.148 ± 0.016 | 0.144 | 0.381 | 83k | 0.83 |  |
| E8 | VoxCNN (own) + augmentation | + replay/codec/noise aug + SpecAugment | 0.883 | 0.878 | 0.952 | 0.117 ± 0.013 | 0.113 | 0.388 | 313k | 1.88 |  |
| E10 | VoxCNN-wide (own) + augmentation | 2x channels (more capacity) | 0.904 | 0.900 | 0.964 | 0.099 ± 0.007 | 0.095 | 0.381 | 1215k | 3.04 |  |
| E11 | WavLM-Base+ (pretrained, frozen) + own MLP | self-supervised speech features (reused) + our classifier | 0.913 | 0.909 | 0.969 | 0.091 ± 0.011 | 0.086 | 0.507 | 94M frozen + 1196k | 25.0 |  |
| E15 | XLS-R 300M (pretrained, frozen, 128 languages) + own MLP | multilingual encoder: its pretraining includes Uzbek and Russian | 0.942 | 0.941 | 0.984 | 0.060 ± 0.012 | 0.054 | 0.388 | 300M frozen + 2114k | 70.0 |  |
| E16 | WavLM-Large (pretrained, frozen) + own MLP | 3x bigger WavLM | 0.943 | 0.942 | 0.985 | 0.059 ± 0.012 | 0.053 | 0.398 | 316M frozen + 2114k | 70.0 |  |
| E13 | VoxCNN-wide (own) on linear-frequency spectrogram + aug | linear bands keep high-frequency TTS/vocoder artefacts (LFCC front-end) | 0.895 | 0.892 | 0.960 | 0.106 ± 0.011 | 0.102 | 0.349 | 1215k | 1.86 |  |
| E9 | Ensemble E5 + E10 | average of best classical + best CNN | 0.901 | 0.898 | 0.963 | 0.097 ± 0.008 | 0.093 | 0.365 | - + 1215k | 31.3 |  |
| E12 | Ensemble E10 + E11 | average of our CNN + WavLM classifier | 0.931 | 0.929 | 0.980 | 0.068 ± 0.009 | 0.063 | 0.405 | 1215k + 94M frozen + 1196k | 28.04 |  |
| E14 | Ensemble E10 + E13 + E11 | average of mel CNN + linear-spectrogram CNN + WavLM classifier | 0.931 | 0.928 | 0.982 | 0.067 ± 0.009 | 0.062 | 0.365 | 1215k + 1215k + 94M frozen + 1196k | 29.9 |  |
| E17 | Ensemble E10 + E15 | average of our CNN + XLS-R 300M classifier | 0.943 | 0.941 | 0.985 | 0.057 ± 0.010 | 0.050 | 0.381 | 1215k + 300M frozen + 2114k | 73.04 |  |
| E18 | Ensemble E10 + E16 | average of our CNN + WavLM-Large classifier | 0.944 | 0.942 | 0.985 | 0.056 ± 0.010 | 0.050 | 0.395 | 1215k + 316M frozen + 2114k | 73.04 |  |
| E19 | Ensemble E10 + E11 + E15 + E16 | average of our CNN + every frozen-encoder classifier | 0.949 | 0.948 | 0.989 | 0.049 ± 0.011 | 0.042 | 0.352 | 1215k + 94M frozen + 1196k + 300M frozen + 2114k + 316M frozen + 2114k | 168.04 |  |
| E20 | Weighted ensemble E10×0.2 + E15×0.3 + E16×0.3 + E13×0.2 | weights chosen on the other folds (nested grid search) | 0.951 | 0.950 | 0.989 | 0.047 ± 0.011 | 0.041 | 0.345 | 1215k + 300M frozen + 2114k + 316M frozen + 2114k + 1215k | 144.9 | ✔ |

**Selected: E20 – Weighted ensemble E10×0.2 + E15×0.3 + E16×0.3 + E13×0.2** — lowest EER on uz/en/ru = 0.041 (AUC 0.989).
Rule: lowest EER on uz/en/ru; models within 0.005 of the best count as equal and the fastest one wins.

Confusion matrix of the selected model (out-of-fold, rows = true, cols = predicted):

| | pred Human | pred AI |
|---|---|---|
| true Human | 28284 | 985 |
| true AI | 1854 | 26841 |

![ROC](roc_best.png)

## Selected model: detection per attack type

| Type | Recordings | Correct |
|---|---|---|
| Real human | 29269 | 96.6% |
| Neural TTS (Microsoft) | 9675 | 98.1% |
| User-reported mistakes | 147 | 36.1% |
| Neural TTS (Google) | 1500 | 88.6% |
| Other AI | 34 | 64.7% |
| Neural TTS (Piper / VITS) | 3780 | 92.6% |
| AI played through a real speaker | 126 | 38.9% |
| Classic TTS (Windows SAPI) | 180 | 91.7% |
| Voice changer: speed+pitch | 1675 | 82.0% |
| Voice changer: formant / gender | 2579 | 92.6% |
| Voice changer: pitch shift | 3118 | 97.9% |
| Voice changer: robot | 1089 | 98.0% |
| Vocoder resynthesis | 2173 | 93.5% |
| Voice cloning (XTTS-v2) | 2619 | 88.6% |

## Selected model: accuracy per language

| Language | Recordings | Human correct | AI caught |
|---|---|---|---|
| en | 23025 | 95.2% | 94.8% |
| ru | 18256 | 98.7% | 91.2% |
| team | 830 | 49.2% | 66.0% |
| uz | 15853 | 99.2% | 95.9% |
