# Results index

Every number in the main README comes from a file here. All of them are written by the scripts, never by hand.

| File | Made by | What it shows |
|---|---|---|
| `experiments.md`, `experiments.csv` | `scripts/train.py` | all experiments E1-E23: accuracy, F1, ROC-AUC, EER, EER on uz/en/ru, EER on the team's real mic recordings, size, speed; the selected model, its confusion matrix, accuracy per attack type and language |
| `roc_best.png` | `scripts/train.py` | ROC curves of all experiments |
| `breakdown.json` | `scripts/train.py` | accuracy per attack type and language (shown in the app's *How it works* tab) |
| `training_log.txt` | `scripts/train.py` | its console output for the current model (copied from the console) |
| `data_report.md`, `preprocessing_example.png` | `scripts/prepare_data.py` | counts per class / language / attack; the audio before and after cleaning |
| `external_tests.md` | `scripts/evaluate.py` | unseen voices / speakers / TTS engine and the holdout set, clean and through a speaker into a mic |
| `playback.md` | `scripts/train_playback.py` | the "played from a device" detector |
| `mic_channel.md` | hand test, see the README | AI voices played from a phone into the laptop mic |
