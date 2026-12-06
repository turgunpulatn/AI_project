# Experiments

5-fold cross-validation grouped by speaker / TTS voice / sentence; metrics per recording (clean + augmented versions). EER = equal error rate (lower is better), the standard anti-spoofing metric. *Real mic* = the team's own laptop-microphone recordings (live speech and AI played from a phone), original versions only.

| # | Approach | What changed | Accuracy | F1 (AI) | ROC-AUC | EER | **EER uz/en/ru** | EER real mic | Params | ms / 2 s window | Selected |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 | Baseline (majority class) | - | 0.504 | 0.000 | 0.500 | 0.500 ± 0.000 | 0.500 | 0.340 | - | 0.02 |  |
| E2 | Logistic regression | 99 hand-crafted acoustic features | 0.643 | 0.723 | 0.687 | 0.383 ± 0.016 | 0.380 | 0.490 | - | 0.36 |  |
| E3 | Random forest (old demo) | same features, 300 trees | 0.646 | 0.737 | 0.742 | 0.351 ± 0.009 | 0.349 | 0.549 | - | 107.01 |  |
| E4 | SVM (RBF) | same features | 0.642 | 0.726 | 0.711 | 0.360 ± 0.019 | 0.359 | 0.392 | - | 2.35 |  |
| E5 | Random forest + augmentation | + replay/codec/noise augmented copies | 0.756 | 0.754 | 0.853 | 0.244 ± 0.018 | 0.240 | 0.460 | - | 59.33 |  |
| E6 | VoxCNN (own) - no augmentation | log-mel, 4 conv blocks | 0.691 | 0.735 | 0.783 | 0.308 ± 0.011 | 0.305 | 0.414 | 313k | 2.86 |  |
| E7 | VoxCNN (own) - small + augmentation | 4x fewer channels, + aug + SpecAugment | 0.863 | 0.859 | 0.938 | 0.138 ± 0.012 | 0.133 | 0.349 | 83k | 8.12 |  |
| E8 | VoxCNN (own) + augmentation | + replay/codec/noise aug + SpecAugment | 0.893 | 0.889 | 0.956 | 0.111 ± 0.009 | 0.107 | 0.326 | 313k | 10.1 |  |
| E10 | VoxCNN-wide (own) + augmentation | 2x channels (more capacity) | 0.908 | 0.904 | 0.966 | 0.096 ± 0.004 | 0.092 | 0.365 | 1215k | 0.95 |  |
| E11 | WavLM-Base+ (pretrained, frozen) + own MLP | self-supervised speech features (reused) + our classifier | 0.913 | 0.910 | 0.969 | 0.091 ± 0.010 | 0.086 | 0.477 | 94M frozen + 1196k | 25.0 |  |
| E15 | XLS-R 300M (pretrained, frozen, 128 languages) + own MLP | multilingual encoder: its pretraining includes Uzbek and Russian | 0.943 | 0.941 | 0.985 | 0.059 ± 0.009 | 0.054 | 0.391 | 300M frozen + 2114k | 70.0 |  |
| E16 | WavLM-Large (pretrained, frozen) + own MLP | 3x bigger WavLM | 0.943 | 0.941 | 0.984 | 0.058 ± 0.009 | 0.053 | 0.435 | 316M frozen + 2114k | 70.0 |  |
| E13 | VoxCNN-wide (own) on linear-frequency spectrogram + aug | linear bands keep high-frequency TTS/vocoder artefacts (LFCC front-end) | 0.897 | 0.894 | 0.961 | 0.106 ± 0.008 | 0.103 | 0.361 | 1215k | 0.74 |  |
| E9 | Ensemble E5 + E10 | average of best classical + best CNN | 0.902 | 0.898 | 0.963 | 0.095 ± 0.006 | 0.091 | 0.335 | - + 1215k | 60.28 |  |
| E12 | Ensemble E10 + E11 | average of our CNN + WavLM classifier | 0.932 | 0.930 | 0.981 | 0.069 ± 0.006 | 0.063 | 0.405 | 1215k + 94M frozen + 1196k | 25.95 |  |
| E14 | Ensemble E10 + E13 + E11 | average of mel CNN + linear-spectrogram CNN + WavLM classifier | 0.931 | 0.929 | 0.982 | 0.066 ± 0.005 | 0.061 | 0.326 | 1215k + 1215k + 94M frozen + 1196k | 26.69 |  |
| E17 | Ensemble E10 + E15 | average of our CNN + XLS-R 300M classifier | 0.944 | 0.943 | 0.986 | 0.056 ± 0.007 | 0.049 | 0.388 | 1215k + 300M frozen + 2114k | 70.95 |  |
| E18 | Ensemble E10 + E16 | average of our CNN + WavLM-Large classifier | 0.944 | 0.943 | 0.985 | 0.055 ± 0.007 | 0.049 | 0.388 | 1215k + 316M frozen + 2114k | 70.95 |  |
| E19 | Ensemble E10 + E11 + E15 + E16 | average of our CNN + every frozen-encoder classifier | 0.950 | 0.949 | 0.989 | 0.048 ± 0.007 | 0.041 | 0.411 | 1215k + 94M frozen + 1196k + 300M frozen + 2114k + 316M frozen + 2114k | 165.95 |  |
| E20 | Weighted ensemble 0.2 E10 + 0.1 E11 + 0.3 E15 + 0.3 E16 + 0.1 E13 | weights chosen on the other folds (nested grid search) | 0.952 | 0.951 | 0.990 | 0.046 ± 0.007 | 0.039 | 0.381 | 1215k + 94M frozen + 1196k + 300M frozen + 2114k + 316M frozen + 2114k + 1215k | 166.69 | ✔ |

**Selected: E20 – Weighted ensemble 0.2 E10 + 0.1 E11 + 0.3 E15 + 0.3 E16 + 0.1 E13** — lowest EER on uz/en/ru = 0.039 (AUC 0.990).
Rule: lowest EER on uz/en/ru; a model within 0.005 of the best that is at least 20% faster is preferred.

Confusion matrix of the selected model (out-of-fold, rows = true, cols = predicted):

| | pred Human | pred AI |
|---|---|---|
| true Human | 28331 | 938 |
| true AI | 1848 | 26973 |

![ROC](roc_best.png)

## Selected model: detection per attack type

| Type | Recordings | Correct |
|---|---|---|
| Real human | 29269 | 96.8% |
| Neural TTS (Microsoft) | 9675 | 98.3% |
| User-reported mistakes | 147 | 38.8% |
| Neural TTS (Google) | 1500 | 87.5% |
| Other AI | 34 | 73.5% |
| Neural TTS (Piper / VITS) | 3780 | 92.2% |
| AI played through a real speaker | 126 | 39.7% |
| Classic TTS (Windows SAPI) | 180 | 95.0% |
| Voice changer: speed+pitch | 1675 | 81.6% |
| Voice changer: formant / gender | 2579 | 92.3% |
| Voice changer: pitch shift | 3118 | 97.8% |
| Voice changer: robot | 1089 | 98.7% |
| Vocoder resynthesis | 2173 | 94.6% |
| Neural TTS (online voice site, en / ru) | 126 | 82.5% |
| Voice cloning (XTTS-v2) | 2619 | 89.0% |

## Selected model: accuracy per language

| Language | Recordings | Human correct | AI caught |
|---|---|---|---|
| en | 23112 | 95.4% | 94.7% |
| ru | 18295 | 98.8% | 91.4% |
| team | 830 | 48.8% | 66.3% |
| uz | 15853 | 99.3% | 96.1% |
