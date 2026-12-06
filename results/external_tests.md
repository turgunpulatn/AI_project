# Tests on recordings outside the dataset

Made by `scripts/evaluate.py`. *mic* = the same clip through a simulated speaker -> laptop microphone (unseen: phone speaker, holdout: laptop speaker).

## Unseen voices and speakers: Ensemble E10 + E11 + E15 + E16 (`models/`)

| Source | uz | ru | en | all | all, mic copy |
|---|---|---|---|---|---|
| Human (FLEURS test speakers), correct | 100.0% (40) | 100.0% (40) | 100.0% (40) | 100.0% (120) | 96.7% (120) |
| MMS-TTS (new engine), caught | 100.0% (30) | 100.0% (30) | 100.0% (30) | 100.0% (90) | 76.7% (90) |
| Piper, new voices, caught | – | 96.7% (30) | 100.0% (28) | 98.3% (58) | 79.3% (58) |

## All tests, every model version

| | Ensemble E10 + E11 + E15 + E16 (`models/`) |
|---|---|
| unseen: EER clean | 0.000 |
| unseen: EER mic copies | 0.064 |
| unseen: accuracy clean | 99.6% (268) |
| unseen: accuracy mic copies | 86.2% (268) |
| holdout: EER clean | 0.000 |
| holdout: EER mic copies | 0.000 |
| holdout: accuracy clean | 100.0% (168) |
| holdout: accuracy mic copies | 100.0% (168) |
