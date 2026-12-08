# Experiments

5-fold cross-validation grouped by speaker / TTS voice / sentence; metrics per recording (clean + augmented versions). EER = equal error rate (lower is better), the standard anti-spoofing metric. *Real mic* = the team's own laptop-microphone recordings (live speech and AI played from a phone), original versions only. *ms / 2 s window* = one window through the model on the GPU in half precision, a frozen encoder included (classical models: CPU); differences of about 1 ms are measurement noise.

| # | Approach | What changed | Accuracy | F1 (AI) | ROC-AUC | EER | **EER uz/en/ru** | EER real mic | Params | ms / 2 s window | Selected |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 | Baseline (majority class) | - | 0.511 | 0.000 | 0.500 | 0.500 ± 0.000 | 0.500 | 0.521 | - | 0.02 |  |
| E2 | Logistic regression | 99 hand-crafted acoustic features | 0.637 | 0.699 | 0.701 | 0.374 ± 0.021 | 0.366 | 0.601 | - | 0.48 |  |
| E3 | Random forest (old demo) | same features, 300 trees | 0.638 | 0.724 | 0.744 | 0.349 ± 0.017 | 0.344 | 0.583 | - | 79.63 |  |
| E4 | SVM (RBF) | same features | 0.639 | 0.702 | 0.724 | 0.352 ± 0.010 | 0.347 | 0.540 | - | 1.34 |  |
| E5 | Random forest + augmentation | + replay/codec/noise augmented copies | 0.754 | 0.746 | 0.849 | 0.245 ± 0.014 | 0.238 | 0.486 | - | 84.37 |  |
| E6 | VoxCNN (own) - no augmentation | log-mel, 4 conv blocks | 0.684 | 0.727 | 0.777 | 0.313 ± 0.010 | 0.308 | 0.434 | 313k | 1.0 |  |
| E7 | VoxCNN (own) - small + augmentation | 4x fewer channels, + aug + SpecAugment | 0.855 | 0.849 | 0.931 | 0.145 ± 0.010 | 0.137 | 0.415 | 83k | 1.0 |  |
| E8 | VoxCNN (own) + augmentation | + replay/codec/noise aug + SpecAugment | 0.879 | 0.872 | 0.947 | 0.124 ± 0.005 | 0.115 | 0.407 | 313k | 2.09 |  |
| E10 | VoxCNN-wide (own) + augmentation | 2x channels (more capacity) | 0.901 | 0.896 | 0.962 | 0.102 ± 0.009 | 0.094 | 0.363 | 1215k | 1.01 |  |
| E11 | WavLM-Base+ (pretrained, frozen) + own MLP | self-supervised speech features (reused) + our classifier | 0.909 | 0.904 | 0.964 | 0.097 ± 0.013 | 0.088 | 0.365 | 94M frozen + 1196k | 10.56 |  |
| E15 | XLS-R 300M (pretrained, frozen, 128 languages) + own MLP | multilingual encoder: its pretraining includes Uzbek and Russian | 0.938 | 0.936 | 0.981 | 0.065 ± 0.012 | 0.053 | 0.341 | 300M frozen + 2114k | 9.6 |  |
| E16 | WavLM-Large (pretrained, frozen) + own MLP | 3x bigger WavLM | 0.937 | 0.934 | 0.980 | 0.066 ± 0.013 | 0.056 | 0.397 | 316M frozen + 2114k | 17.1 |  |
| E13 | VoxCNN-wide (own) on linear-frequency spectrogram + aug | linear bands keep high-frequency TTS/vocoder artefacts (LFCC front-end) | 0.889 | 0.884 | 0.956 | 0.115 ± 0.008 | 0.106 | 0.332 | 1215k | 1.11 |  |
| E21 | XLS-R 300M fine-tuned (LoRA, first 16 layers) + own head | the encoder itself adapts to our task (small LoRA updates), trained on raw audio | 0.908 | 0.908 | 0.971 | 0.091 ± 0.009 | 0.081 | 0.377 | 300M (16 of 24 layers used) + 2.9M trained | 15.04 |  |
| E9 | Ensemble E5 + E10 | average of best classical + best CNN | 0.896 | 0.890 | 0.959 | 0.103 ± 0.007 | 0.094 | 0.407 | - + 1215k | 85.38 |  |
| E12 | Ensemble E10 + E11 | average of our CNN + WavLM classifier | 0.926 | 0.922 | 0.977 | 0.074 ± 0.010 | 0.063 | 0.377 | 1215k + 94M frozen + 1196k | 11.57 |  |
| E14 | Ensemble E10 + E13 + E11 | average of mel CNN + linear-spectrogram CNN + WavLM classifier | 0.925 | 0.921 | 0.978 | 0.073 ± 0.007 | 0.062 | 0.336 | 1215k + 1215k + 94M frozen + 1196k | 12.68 |  |
| E17 | Ensemble E10 + E15 | average of our CNN + XLS-R 300M classifier | 0.939 | 0.936 | 0.983 | 0.062 ± 0.008 | 0.051 | 0.365 | 1215k + 300M frozen + 2114k | 10.61 |  |
| E18 | Ensemble E10 + E16 | average of our CNN + WavLM-Large classifier | 0.938 | 0.935 | 0.982 | 0.063 ± 0.010 | 0.052 | 0.375 | 1215k + 316M frozen + 2114k | 18.11 |  |
| E19 | Ensemble E10 + E11 + E15 + E16 | average of our CNN + every frozen-encoder classifier | 0.944 | 0.941 | 0.986 | 0.054 ± 0.009 | 0.042 | 0.387 | 1215k + 94M frozen + 1196k + 300M frozen + 2114k + 316M frozen + 2114k | 38.27 |  |
| E22 | Ensemble E10 + E21 | average of our CNN + fine-tuned XLS-R | 0.925 | 0.922 | 0.978 | 0.074 ± 0.006 | 0.064 | 0.355 | 1215k + 300M (16 of 24 layers used) + 2.9M trained | 16.05 |  |
| E23 | Ensemble E10 + E11 + E15 + E16 + E21 | E19 + fine-tuned XLS-R | 0.945 | 0.943 | 0.987 | 0.053 ± 0.008 | 0.041 | 0.363 | 1215k + 94M frozen + 1196k + 300M frozen + 2114k + 316M frozen + 2114k + 300M (16 of 24 layers used) + 2.9M trained | 53.31 |  |
| E20 | Weighted ensemble 0.2 E10 + 0.3 E15 + 0.3 E16 + 0.1 E13 + 0.1 E21 | weights chosen on the other folds (nested grid search) | 0.946 | 0.944 | 0.987 | 0.053 ± 0.009 | 0.040 | 0.355 | 1215k + 300M frozen + 2114k + 316M frozen + 2114k + 1215k + 300M (16 of 24 layers used) + 2.9M trained | 43.86 | ✔ |

**Selected: E20 – Weighted ensemble 0.2 E10 + 0.3 E15 + 0.3 E16 + 0.1 E13 + 0.1 E21** — lowest EER on uz/en/ru = 0.040 (AUC 0.987).
Rule: lowest EER on uz/en/ru; a model within 0.005 of the best that is at least 20% faster is preferred.

Confusion matrix of the selected model (out-of-fold, rows = true, cols = predicted):

| | pred Human | pred AI |
|---|---|---|
| true Human | 29312 | 1063 |
| true AI | 2122 | 26951 |

![ROC](roc_best.png)

## Selected model: detection per attack type

| Type | Recordings | Correct |
|---|---|---|
| Real human | 30375 | 96.5% |
| Neural TTS (Microsoft) | 9675 | 98.2% |
| User-reported mistakes | 399 | 21.8% |
| Neural TTS (Google) | 1500 | 87.9% |
| Other AI | 34 | 8.8% |
| Neural TTS (Piper / VITS) | 3780 | 91.1% |
| AI played through a real speaker | 126 | 35.7% |
| Classic TTS (Windows SAPI) | 180 | 93.3% |
| Voice changer: speed+pitch | 1675 | 80.2% |
| Voice changer: formant / gender | 2579 | 92.6% |
| Voice changer: pitch shift | 3118 | 98.2% |
| Voice changer: robot | 1089 | 98.2% |
| Vocoder resynthesis | 2173 | 94.4% |
| Neural TTS (online voice site, en / ru) | 126 | 90.5% |
| Voice cloning (XTTS-v2) | 2619 | 90.2% |

## Selected model: accuracy per language

| Language | Recordings | Human correct | AI caught |
|---|---|---|---|
| en | 23112 | 95.1% | 94.9% |
| ru | 18295 | 98.5% | 90.9% |
| team | 2188 | 81.2% | 39.1% |
| uz | 15853 | 99.3% | 96.1% |
