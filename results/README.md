# Results index

Every number in the main README comes from a file here. All are written by scripts, never edited by hand.

| File | Made by | What it shows |
|---|---|---|
| `experiments.md`, `experiments.csv` | `train.py` | all experiments E1-E20: accuracy, F1, ROC-AUC, EER, speed, size; selected model; per-attack and per-language accuracy |
| `roc_best.png` | `train.py` | ROC curves of all experiments |
| `breakdown.json` | `train.py` | per-attack / per-language accuracy (used by the app's *How it works* tab) |
| `training_log.txt` | `train.py` | console log of the run behind the current model |
| `data_report.md`, `preprocessing_example.png` | `scripts/features/prepare_data.py` | data counts per class / language / attack; before-after cleaning figure |
| `team_mic.md` | `scripts/evaluate/team_mic_eval.py` | every experiment on the team's real microphone recordings |
| `ensemble_search.md` | `scripts/evaluate/ensemble_search.py` | weighted vs plain-average ensembles |
| `unseen_voices.md`, `unseen_voices.json` | `scripts/evaluate/unseen_eval.py` | voices / speakers / TTS engine not in training, clean and phone→mic |
| `holdout_comparison.json` | `scripts/evaluate/holdout_eval.py` | 336 new clips, several model versions side by side |
| `mic_channel.md` | manual test, see README | AI played from a phone into the laptop mic |
| `playback.md` | `train_playback.py` | the "played from a device" detector |
| `experiments_14lang.md` | earlier `train.py` run | the first 14-language run, kept for comparison |
