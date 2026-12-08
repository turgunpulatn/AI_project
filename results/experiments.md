# Experiments

5-fold cross-validation grouped by speaker / TTS voice / sentence; metrics per recording (clean + augmented versions). EER = equal error rate (lower is better), the standard anti-spoofing metric. *Real mic* = the team's own laptop-microphone recordings (live speech and AI played from a phone), original versions only. *ms / 2 s window* = one window through the model on the GPU in half precision, a frozen encoder included (classical models: CPU); differences of about 1 ms are measurement noise.

| # | Approach | What changed | Accuracy | F1 (AI) | ROC-AUC | EER | **EER uz/en/ru** | EER real mic | Params | ms / 2 s window | Selected |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 | Baseline (majority class) | - | 0.511 | 0.000 | 0.500 | 0.500 ± 0.000 | 0.500 | 0.524 | - | 0.01 |  |
| E2 | Logistic regression | 99 hand-crafted acoustic features | 0.640 | 0.699 | 0.702 | 0.372 ± 0.020 | 0.365 | 0.573 | - | 0.36 |  |
| E3 | Random forest (old demo) | same features, 300 trees | 0.640 | 0.724 | 0.745 | 0.348 ± 0.013 | 0.342 | 0.593 | - | 80.92 |  |
| E4 | SVM (RBF) | same features | 0.641 | 0.696 | 0.724 | 0.353 ± 0.013 | 0.345 | 0.585 | - | 0.94 |  |
| E5 | Random forest + augmentation | + replay/codec/noise augmented copies | 0.756 | 0.748 | 0.849 | 0.245 ± 0.016 | 0.238 | 0.522 | - | 80.95 |  |
| E6 | VoxCNN (own) - no augmentation | log-mel, 4 conv blocks | 0.690 | 0.729 | 0.788 | 0.299 ± 0.009 | 0.293 | 0.387 | 313k | 1.24 |  |
| E7 | VoxCNN (own) - small + augmentation | 4x fewer channels, + aug + SpecAugment | 0.853 | 0.846 | 0.931 | 0.148 ± 0.009 | 0.140 | 0.411 | 83k | 1.1 |  |
| E8 | VoxCNN (own) + augmentation | + replay/codec/noise aug + SpecAugment | 0.885 | 0.879 | 0.950 | 0.120 ± 0.009 | 0.111 | 0.393 | 313k | 1.24 |  |
| E10 | VoxCNN-wide (own) + augmentation | 2x channels (more capacity) | 0.903 | 0.898 | 0.963 | 0.100 ± 0.008 | 0.091 | 0.389 | 1215k | 1.2 |  |
| E11 | WavLM-Base+ (pretrained, frozen) + own MLP | self-supervised speech features (reused) + our classifier | 0.910 | 0.905 | 0.966 | 0.096 ± 0.012 | 0.086 | 0.409 | 94M frozen + 1196k | 10.03 |  |
| E15 | XLS-R 300M (pretrained, frozen, 128 languages) + own MLP | multilingual encoder: its pretraining includes Uzbek and Russian | 0.941 | 0.939 | 0.983 | 0.063 ± 0.012 | 0.051 | 0.361 | 300M frozen + 2114k | 10.43 |  |
| E16 | WavLM-Large (pretrained, frozen) + own MLP | 3x bigger WavLM | 0.940 | 0.937 | 0.982 | 0.064 ± 0.011 | 0.053 | 0.322 | 316M frozen + 2114k | 17.18 |  |
| E13 | VoxCNN-wide (own) on linear-frequency spectrogram + aug | linear bands keep high-frequency TTS/vocoder artefacts (LFCC front-end) | 0.893 | 0.888 | 0.957 | 0.112 ± 0.010 | 0.102 | 0.331 | 1215k | 1.09 |  |
| E21 | XLS-R 300M fine-tuned (LoRA, first 16 layers) + own head | the encoder itself adapts to our task (small LoRA updates), trained on raw audio | 0.907 | 0.906 | 0.971 | 0.091 ± 0.008 | 0.081 | 0.363 | 300M (16 of 24 layers used) + 2.9M trained | 15.46 |  |
| E9 | Ensemble E5 + E10 | average of best classical + best CNN | 0.898 | 0.892 | 0.959 | 0.101 ± 0.007 | 0.091 | 0.373 | - + 1215k | 82.15 |  |
| E12 | Ensemble E10 + E11 | average of our CNN + WavLM classifier | 0.929 | 0.925 | 0.978 | 0.073 ± 0.009 | 0.062 | 0.397 | 1215k + 94M frozen + 1196k | 11.23 |  |
| E14 | Ensemble E10 + E13 + E11 | average of mel CNN + linear-spectrogram CNN + WavLM classifier | 0.927 | 0.924 | 0.979 | 0.071 ± 0.008 | 0.061 | 0.311 | 1215k + 1215k + 94M frozen + 1196k | 12.32 |  |
| E17 | Ensemble E10 + E15 | average of our CNN + XLS-R 300M classifier | 0.942 | 0.939 | 0.984 | 0.060 ± 0.009 | 0.050 | 0.331 | 1215k + 300M frozen + 2114k | 11.63 |  |
| E18 | Ensemble E10 + E16 | average of our CNN + WavLM-Large classifier | 0.942 | 0.939 | 0.983 | 0.061 ± 0.009 | 0.050 | 0.353 | 1215k + 316M frozen + 2114k | 18.38 |  |
| E19 | Ensemble E10 + E11 + E15 + E16 | average of our CNN + every frozen-encoder classifier | 0.946 | 0.944 | 0.987 | 0.053 ± 0.010 | 0.041 | 0.349 | 1215k + 94M frozen + 1196k + 300M frozen + 2114k + 316M frozen + 2114k | 38.84 |  |
| E22 | Ensemble E10 + E21 | average of our CNN + fine-tuned XLS-R | 0.926 | 0.924 | 0.977 | 0.075 ± 0.006 | 0.064 | 0.363 | 1215k + 300M (16 of 24 layers used) + 2.9M trained | 16.66 |  |
| E23 | Ensemble E10 + E11 + E15 + E16 + E21 | E19 + fine-tuned XLS-R | 0.947 | 0.945 | 0.987 | 0.053 ± 0.010 | 0.042 | 0.355 | 1215k + 94M frozen + 1196k + 300M frozen + 2114k + 316M frozen + 2114k + 300M (16 of 24 layers used) + 2.9M trained | 54.3 |  |
| E20 | Weighted ensemble 0.2 E10 + 0.1 E11 + 0.3 E15 + 0.3 E16 + 0.1 E13 | weights chosen on the other folds (nested grid search) | 0.948 | 0.946 | 0.988 | 0.051 ± 0.010 | 0.040 | 0.329 | 1215k + 94M frozen + 1196k + 300M frozen + 2114k + 316M frozen + 2114k + 1215k | 39.93 | ✔ |

**Selected: E20 – Weighted ensemble 0.2 E10 + 0.1 E11 + 0.3 E15 + 0.3 E16 + 0.1 E13** — lowest EER on uz/en/ru = 0.040 (AUC 0.988).
Rule: lowest EER on uz/en/ru; a model within 0.005 of the best that is at least 20% faster is preferred.

Confusion matrix of the selected model (out-of-fold, rows = true, cols = predicted):

| | pred Human | pred AI |
|---|---|---|
| true Human | 29399 | 976 |
| true AI | 2119 | 26951 |

![ROC](roc_best.png)

## Selected model: detection per attack type

| Type | Recordings | Correct |
|---|---|---|
| Real human | 30375 | 96.8% |
| Neural TTS (Microsoft) | 9675 | 98.1% |
| User-reported mistakes | 399 | 19.3% |
| Neural TTS (Google) | 1500 | 89.7% |
| Other AI | 34 | 5.9% |
| Neural TTS (Piper / VITS) | 3777 | 91.4% |
| AI played through a real speaker | 126 | 37.3% |
| Classic TTS (Windows SAPI) | 180 | 92.2% |
| Voice changer: speed+pitch | 1675 | 79.9% |
| Voice changer: formant / gender | 2579 | 92.6% |
| Voice changer: pitch shift | 3118 | 98.0% |
| Voice changer: robot | 1089 | 98.2% |
| Vocoder resynthesis | 2173 | 94.8% |
| Neural TTS (online voice site, en / ru) | 126 | 90.5% |
| Voice cloning (XTTS-v2) | 2619 | 89.8% |

## Selected model: accuracy per language

| Language | Recordings | Human correct | AI caught |
|---|---|---|---|
| en | 23109 | 95.2% | 95.0% |
| ru | 18295 | 98.6% | 91.0% |
| team | 2188 | 84.5% | 36.7% |
| uz | 15853 | 99.3% | 96.0% |
