# Experiments

5-fold cross-validation grouped by speaker / TTS voice; metrics per recording (clean + degraded versions). EER = equal error rate (lower is better), the standard anti-spoofing metric.

| # | Approach | What changed | Accuracy | F1 (AI) | ROC-AUC | EER | **EER uz/en/ru** | EER (top-half windows) | Params | ms / 2 s window | Selected |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 | Baseline (majority class) | - | 0.505 | 0.000 | 0.500 | 0.500 ± 0.000 | 0.500 | 0.500 | - | 0.01 |  |
| E2 | Logistic regression | 99 hand-crafted acoustic features | 0.644 | 0.724 | 0.684 | 0.386 ± 0.025 | 0.384 | 0.388 | - | 0.19 |  |
| E3 | Random forest (old demo) | same features, 300 trees | 0.645 | 0.736 | 0.741 | 0.351 ± 0.009 | 0.350 | 0.353 | - | 28.17 |  |
| E4 | SVM (RBF) | same features | 0.642 | 0.724 | 0.711 | 0.363 ± 0.018 | 0.361 | 0.365 | - | 0.4 |  |
| E5 | Random forest + augmentation | + replay/codec/noise augmented copies | 0.759 | 0.756 | 0.854 | 0.240 ± 0.017 | 0.238 | 0.245 | - | 28.58 |  |
| E6 | VoxCNN (own) - no augmentation | log-mel, 4 conv blocks | 0.687 | 0.732 | 0.777 | 0.310 ± 0.015 | 0.308 | 0.307 | 313k | 0.94 |  |
| E7 | VoxCNN (own) - small + augmentation | 4x fewer channels, + aug + SpecAugment | 0.854 | 0.849 | 0.932 | 0.147 ± 0.015 | 0.143 | 0.160 | 83k | 0.97 |  |
| E8 | VoxCNN (own) + augmentation | + replay/codec/noise aug + SpecAugment | 0.884 | 0.879 | 0.952 | 0.118 ± 0.013 | 0.114 | 0.129 | 313k | 1.96 |  |
| E10 | VoxCNN-wide (own) + augmentation | 2x channels (more capacity) | 0.904 | 0.901 | 0.964 | 0.097 ± 0.007 | 0.093 | 0.107 | 1215k | 1.79 |  |
| E11 | WavLM-Base+ (pretrained, frozen) + own MLP | self-supervised speech features (reused) + our classifier | 0.913 | 0.909 | 0.969 | 0.091 ± 0.011 | 0.086 | 0.099 | 94M frozen + 1196k | 25.0 |  |
| E13 | VoxCNN-wide (own) on linear-frequency spectrogram + aug | linear bands keep high-frequency TTS/vocoder artefacts (LFCC front-end) | 0.897 | 0.895 | 0.961 | 0.104 ± 0.011 | 0.101 | 0.113 | 1215k | 1.04 |  |
| E9 | Ensemble E5 + E10 | average of best classical + best CNN | 0.901 | 0.898 | 0.963 | 0.096 ± 0.008 | 0.092 | 0.103 | - + 1215k | 30.37 |  |
| E12 | Ensemble E10 + E11 | average of our CNN + WavLM classifier | 0.931 | 0.929 | 0.980 | 0.069 ± 0.009 | 0.063 | 0.079 | 1215k + 94M frozen + 1196k | 26.79 | ✔ |
| E14 | Ensemble E10 + E13 + E11 | average of mel CNN + linear-spectrogram CNN + WavLM classifier | 0.931 | 0.928 | 0.982 | 0.067 ± 0.008 | 0.062 | 0.076 | 1215k + 1215k + 94M frozen + 1196k | 27.83 |  |

**Selected: E12 – Ensemble E10 + E11** — uz/en/ru EER 0.063 is within 0.005 of the best (0.062) and the model is faster/smaller (AUC 0.980).
Rule: lowest EER on the focus languages (uz/en/ru); models within 0.005 of the best count as equal and the fastest one wins. Focus languages are oversampled x1 in training.

Confusion matrix of the selected model (out-of-fold, rows = true, cols = predicted):

| | pred Human | pred AI |
|---|---|---|
| true Human | 27896 | 1373 |
| true AI | 2613 | 26082 |

![ROC](roc_best.png)

## Selected model: detection per attack type

| Type | Recordings | Correct |
|---|---|---|
| Real human | 29269 | 95.3% |
| Neural TTS (Microsoft) | 9675 | 96.7% |
| User-reported mistakes | 147 | 35.4% |
| Neural TTS (Google) | 1500 | 86.3% |
| Other AI | 34 | 58.8% |
| Neural TTS (Piper / VITS) | 3780 | 90.1% |
| AI played through a real speaker | 126 | 27.8% |
| Classic TTS (Windows SAPI) | 180 | 91.1% |
| Voice changer: speed+pitch | 1675 | 73.0% |
| Voice changer: formant / gender | 2579 | 89.4% |
| Voice changer: pitch shift | 3118 | 95.8% |
| Voice changer: robot | 1089 | 98.7% |
| Vocoder resynthesis | 2173 | 91.7% |
| Voice cloning (XTTS-v2) | 2619 | 83.2% |

## Selected model: accuracy per language

| Language | Recordings | Human correct | AI caught |
|---|---|---|---|
| en | 23025 | 93.1% | 92.3% |
| ru | 18256 | 97.4% | 88.3% |
| team | 830 | 54.3% | 60.2% |
| uz | 15853 | 98.5% | 93.6% |
