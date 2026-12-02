# Experiments

5-fold cross-validation grouped by speaker / TTS voice; metrics per recording (clean + degraded versions). EER = equal error rate (lower is better), the standard anti-spoofing metric.

| # | Approach | What changed | Accuracy | F1 (AI) | ROC-AUC | EER | **EER uz/en/ru** | EER (top-half windows) | Params | ms / 2 s window | Selected |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 | Baseline (majority class) | - | 0.505 | 0.000 | 0.500 | 0.500 ± 0.000 | 0.500 | 0.500 | - | 0.02 |  |
| E2 | Logistic regression | 99 hand-crafted acoustic features | 0.644 | 0.724 | 0.684 | 0.386 ± 0.025 | 0.384 | 0.388 | - | 1.51 |  |
| E3 | Random forest (old demo) | same features, 300 trees | 0.645 | 0.736 | 0.741 | 0.351 ± 0.009 | 0.350 | 0.353 | - | 62.64 |  |
| E4 | SVM (RBF) | same features | 0.642 | 0.724 | 0.711 | 0.363 ± 0.018 | 0.361 | 0.365 | - | 0.83 |  |
| E5 | Random forest + augmentation | + replay/codec/noise augmented copies | 0.759 | 0.756 | 0.854 | 0.240 ± 0.017 | 0.238 | 0.245 | - | 66.67 |  |
| E6 | VoxCNN (own) - no augmentation | log-mel, 4 conv blocks | 0.689 | 0.731 | 0.780 | 0.310 ± 0.012 | 0.308 | 0.308 | 313k | 3.11 |  |
| E7 | VoxCNN (own) - small + augmentation | 4x fewer channels, + aug + SpecAugment | 0.855 | 0.850 | 0.933 | 0.146 ± 0.017 | 0.142 | 0.159 | 83k | 6.04 |  |
| E8 | VoxCNN (own) + augmentation | + replay/codec/noise aug + SpecAugment | 0.883 | 0.879 | 0.953 | 0.117 ± 0.014 | 0.113 | 0.128 | 313k | 0.89 |  |
| E10 | VoxCNN-wide (own) + augmentation | 2x channels (more capacity) | 0.904 | 0.900 | 0.964 | 0.098 ± 0.008 | 0.094 | 0.107 | 1215k | 2.9 |  |
| E11 | WavLM-Base+ (pretrained, frozen) + own MLP | self-supervised speech features (reused) + our classifier | 0.913 | 0.909 | 0.969 | 0.091 ± 0.011 | 0.086 | 0.099 | 94M frozen + 1196k | 25.0 |  |
| E15 | XLS-R 300M (pretrained, frozen, 128 languages) + own MLP | multilingual encoder: its pretraining includes Uzbek and Russian | 0.942 | 0.941 | 0.984 | 0.060 ± 0.012 | 0.054 | 0.064 | 300M frozen + 2114k | 70.0 |  |
| E16 | WavLM-Large (pretrained, frozen) + own MLP | 3x bigger WavLM | 0.944 | 0.942 | 0.985 | 0.059 ± 0.012 | 0.053 | 0.064 | 316M frozen + 2114k | 70.0 |  |
| E13 | VoxCNN-wide (own) on linear-frequency spectrogram + aug | linear bands keep high-frequency TTS/vocoder artefacts (LFCC front-end) | 0.897 | 0.894 | 0.961 | 0.104 ± 0.008 | 0.101 | 0.115 | 1215k | 0.88 |  |
| E9 | Ensemble E5 + E10 | average of best classical + best CNN | 0.901 | 0.897 | 0.963 | 0.097 ± 0.008 | 0.093 | 0.103 | - + 1215k | 69.57 |  |
| E12 | Ensemble E10 + E11 | average of our CNN + WavLM classifier | 0.930 | 0.928 | 0.981 | 0.068 ± 0.009 | 0.063 | 0.080 | 1215k + 94M frozen + 1196k | 27.9 |  |
| E14 | Ensemble E10 + E13 + E11 | average of mel CNN + linear-spectrogram CNN + WavLM classifier | 0.931 | 0.929 | 0.982 | 0.067 ± 0.009 | 0.062 | 0.076 | 1215k + 1215k + 94M frozen + 1196k | 28.78 |  |
| E17 | Ensemble E10 + E15 | average of our CNN + XLS-R 300M classifier | 0.944 | 0.942 | 0.986 | 0.056 ± 0.009 | 0.051 | 0.062 | 1215k + 300M frozen + 2114k | 72.9 |  |
| E18 | Ensemble E10 + E16 | average of our CNN + WavLM-Large classifier | 0.945 | 0.943 | 0.986 | 0.056 ± 0.011 | 0.050 | 0.063 | 1215k + 316M frozen + 2114k | 72.9 |  |
| E19 | Ensemble E10 + E11 + E15 + E16 | average of our CNN + every frozen-encoder classifier | 0.949 | 0.948 | 0.989 | 0.048 ± 0.011 | 0.041 | 0.054 | 1215k + 94M frozen + 1196k + 300M frozen + 2114k + 316M frozen + 2114k | 167.9 | ✔ |
| E20 | Weighted ensemble E10×0.2 + E11×0.1 + E15×0.3 + E16×0.3 + E13×0.1 | weights chosen on the other folds (nested grid search) | 0.951 | 0.950 | 0.990 | 0.046 ± 0.011 | 0.039 | nan | 1215k + 94M frozen + 1196k + 300M frozen + 2114k + 316M frozen + 2114k + 1215k | 168.78 |  |

**Selected: E19 – Ensemble E10 + E11 + E15 + E16** — uz/en/ru EER 0.041 is within 0.005 of the best (0.039) and the model is faster/smaller (AUC 0.989).
Rule: lowest EER on the focus languages (uz/en/ru); models within 0.005 of the best count as equal and the fastest one wins. Focus languages are oversampled x1 in training.

Confusion matrix of the selected model (out-of-fold, rows = true, cols = predicted):

| | pred Human | pred AI |
|---|---|---|
| true Human | 28287 | 982 |
| true AI | 1945 | 26750 |

![ROC](roc_best.png)

## Selected model: detection per attack type

| Type | Recordings | Correct |
|---|---|---|
| Real human | 29269 | 96.6% |
| Neural TTS (Microsoft) | 9675 | 98.1% |
| User-reported mistakes | 147 | 38.1% |
| Neural TTS (Google) | 1500 | 88.1% |
| Other AI | 34 | 61.8% |
| Neural TTS (Piper / VITS) | 3780 | 93.7% |
| AI played through a real speaker | 126 | 36.5% |
| Classic TTS (Windows SAPI) | 180 | 90.0% |
| Voice changer: speed+pitch | 1675 | 80.3% |
| Voice changer: formant / gender | 2579 | 90.8% |
| Voice changer: pitch shift | 3118 | 97.8% |
| Voice changer: robot | 1089 | 98.3% |
| Vocoder resynthesis | 2173 | 92.4% |
| Voice cloning (XTTS-v2) | 2619 | 87.8% |

## Selected model: accuracy per language

| Language | Recordings | Human correct | AI caught |
|---|---|---|---|
| en | 23025 | 95.5% | 94.3% |
| ru | 18256 | 98.5% | 91.1% |
| team | 830 | 46.1% | 65.7% |
| uz | 15853 | 99.2% | 95.6% |
