# Team microphone recordings (out-of-fold)

Real recordings made with this laptop's microphone: team members speaking (live, at different distances) and AI voices played from a phone into the mic. Original recordings only, no augmented copies. *Live far* = `me-*__live` clips recorded with `scripts/collect/record_live.py` away from the laptop.

| # | Approach | Recordings (human / AI) | EER | Human called human | AI caught | Live far: human |
|---|---|---|---|---|---|---|
| E2 | Logistic regression | 74 / 52 | 0.526 | 9.5% | 84.6% | 7.7% |
| E3 | Random forest (old demo) | 74 / 52 | 0.514 | 0.0% | 100.0% | 0.0% |
| E4 | SVM (RBF) | 74 / 52 | 0.454 | 4.1% | 98.1% | 3.8% |
| E5 | Random forest + augmentation | 74 / 52 | 0.444 | 54.1% | 63.5% | 61.5% |
| E6 | VoxCNN (own) - no augmentation | 74 / 52 | 0.474 | 60.8% | 51.9% | 53.8% |
| E7 | VoxCNN (own) - small + augmentation | 74 / 52 | 0.405 | 68.9% | 48.1% | 67.3% |
| E8 | VoxCNN (own) + augmentation | 74 / 52 | 0.388 | 68.9% | 53.8% | 63.5% |
| E10 | VoxCNN-wide (own) + augmentation | 74 / 52 | 0.358 | 74.3% | 55.8% | 69.2% |
| E11 | WavLM-Base+ (pretrained, frozen) + own MLP | 74 / 52 | 0.507 | 29.7% | 65.4% | 5.8% |
| E15 | XLS-R 300M (pretrained, frozen, 128 languages) + own MLP | 74 / 52 | 0.388 | 40.5% | 80.8% | 21.2% |
| E16 | WavLM-Large (pretrained, frozen) + own MLP | 74 / 52 | 0.411 | 44.6% | 71.2% | 26.9% |
| E13 | VoxCNN-wide (own) on linear-frequency spectrogram + aug | 74 / 52 | 0.381 | 48.6% | 82.7% | 40.4% |
| E9 | Ensemble E5 + E10 | 74 / 52 | 0.365 | 70.3% | 59.6% | 65.4% |
| E12 | Ensemble E10 + E11 | 74 / 52 | 0.398 | 48.6% | 67.3% | 30.8% |
| E14 | Ensemble E10 + E13 + E11 | 74 / 52 | 0.335 | 55.4% | 67.3% | 42.3% |
| E17 | Ensemble E10 + E15 | 74 / 52 | 0.365 | 59.5% | 67.3% | 48.1% |
| E18 | Ensemble E10 + E16 | 74 / 52 | 0.365 | 58.1% | 67.3% | 46.2% |
| E19 | Ensemble E10 + E11 + E15 + E16 | 74 / 52 | 0.342 | 45.9% | 67.3% | 26.9% |
| E20 | Weighted ensemble E10×0.2 + E11×0.1 + E15×0.3 + E16×0.3 + E13×0.1 | 74 / 52 | 0.372 | 45.9% | 67.3% | 28.8% |
