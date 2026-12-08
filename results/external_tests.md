# Tests on recordings outside the dataset

Made by `scripts/evaluate.py`. *mic* = the same clip through a simulated speaker -> laptop microphone (unseen: phone speaker, holdout: laptop speaker).

## Unseen voices and speakers: Weighted ensemble 0.2 E10 + 0.1 E11 + 0.3 E15 + 0.3 E16 + 0.1 E13 (`models/`)

| Source | uz | ru | en | all | all, mic copy |
|---|---|---|---|---|---|
| Human (FLEURS test speakers), correct | 100.0% (40) | 100.0% (40) | 100.0% (40) | 100.0% (120) | 97.5% (120) |
| MMS-TTS (new engine), caught | 100.0% (30) | 100.0% (30) | 100.0% (30) | 100.0% (90) | 85.6% (90) |
| Piper, new voices, caught | – | 100.0% (30) | 100.0% (28) | 100.0% (58) | 69.0% (58) |

## All tests, every model version

| | Weighted ensemble 0.2 E10 + 0.1 E11 + 0.3 E15 + 0.3 E16 + 0.1 E13 (`models/`) |
|---|---|
| unseen: EER clean | 0.000 |
| unseen: EER mic copies | 0.052 |
| unseen: accuracy clean | 100.0% (268) |
| unseen: accuracy mic copies | 87.3% (268) |
| holdout: EER clean | 0.000 |
| holdout: EER mic copies | 0.000 |
| holdout: accuracy clean | 100.0% (168) |
| holdout: accuracy mic copies | 100.0% (168) |
