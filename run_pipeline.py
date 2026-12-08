"""The whole project in one command, step by step.

  python run_pipeline.py              # all steps (needs the downloads described in README)
  python run_pipeline.py --skip-data  # only features + training (reuse dataset/ as it is, e.g. after new recordings)

Every step can be re-run: the data steps skip files that already exist. These are exactly the settings
of the model in models/. Times on an RTX 4060: features ~40 min, training ~5 h (2.5 h of it fine-tuning XLS-R), playback detector ~10 min.
"""
import os
import subprocess
import sys

PY = sys.executable
DL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "downloads_raw")

DATA_STEPS = [  # 1. data
    # real human speech: FLEURS uz / ru / en + LibriSpeech
    [PY, "scripts/import_human.py", "--fleurs", os.path.join(DL, "fleurs"), "--librispeech", os.path.join(DL, "dev-clean.tar.gz")],
    # AI speech: 5 TTS / cloning engines
    [PY, "scripts/generate_ai.py", "--engine", "sapi", "--per-voice", "20"],
    [PY, "scripts/generate_ai.py", "--engine", "edge", "--per-lang", "150"],
    [PY, "scripts/generate_ai.py", "--engine", "gtts", "--per-lang", "60", "--langs", "uz", "ru", "en"],
    [PY, "scripts/generate_ai.py", "--engine", "piper", "--per-voice", "45"],
    # more voice identities (ru / uz had only 2 native voices each); the unseen-test voices stay out
    [PY, "scripts/generate_ai.py", "--engine", "edge-extra", "--per-voice", "25", "--langs", "ru", "uz"],
    [PY, "scripts/generate_ai.py", "--engine", "piper", "--per-voice", "30", "--langs", "en", "--voices",
     "en_GB-cori-medium", "en_GB-jenny_dioco-medium", "en_GB-northern_english_male-medium", "en_US-joe-medium",
     "en_US-john-medium", "en_US-norman-medium", "en_US-hfc_female-medium", "en_US-sam-medium"],
    # Ukrainian / Kazakh / Bulgarian / Turkish voices reading ru and uz text (few native voices exist)
    [PY, "scripts/generate_ai.py", "--engine", "piper-cross", "--per-voice", "60", "--langs", "ru", "uz"],
    [PY, "scripts/generate_ai.py", "--engine", "xtts", "--per-lang", "40"],
    # voice changers and vocoder made from real voices
    [PY, "scripts/make_fakes.py", "--fraction", "0.3"],
]
TRAIN_STEPS = [
    [PY, "scripts/prepare_data.py"],                     # 2. features
    [PY, "scripts/train.py"],                            # 3. experiments + final model
    [PY, "scripts/train_playback.py"],                   #    second model (never replaces a better one)
]

if __name__ == "__main__":
    for cmd in (TRAIN_STEPS if "--skip-data" in sys.argv else DATA_STEPS + TRAIN_STEPS):
        print("\n>>>", " ".join(cmd[1:]), flush=True)
        if subprocess.run(cmd).returncode != 0:
            sys.exit("!! step failed; fix it and run again (finished data steps are skipped)")
