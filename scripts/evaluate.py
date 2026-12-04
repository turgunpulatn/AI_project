"""Step 4 - tests on recordings that are NOT in the dataset (cross-validation only reuses the dataset).

  unseen   the harder test: voices, speakers and a TTS engine never used in training
             human  FLEURS *test* speakers (training used train + dev; FLEURS splits share no speakers)
             AI     Meta MMS-TTS (an engine not in training) and 6 Piper voices kept out of training
  holdout  new clips of known kinds: FLEURS dev clips that were not imported, fresh Microsoft TTS phrases,
           voice-changer copies of the holdout humans
  Every clip is also scored as a simulated copy through a speaker -> laptop mic (same simulator as training,
  so that part checks robustness to the channel, it is not an unseen channel).

  python scripts/evaluate.py --build                        # create both test sets once (needs internet)
  python scripts/evaluate.py                                # score models/ -> results/external_tests.md
  python scripts/evaluate.py --models models ../old_models  # compare model versions on the same clips
"""
import argparse
import asyncio
import glob
import io
import os
import random
import sys
import tarfile
import urllib.request
import wave

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from voxcheck import audio as A  # noqa: E402
from voxcheck.augment import phone_to_laptop_mic, replay  # noqa: E402
from voxcheck.data import uz_to_cyrillic  # noqa: E402
from voxcheck.detector import Detector  # noqa: E402
from voxcheck.training import eer  # noqa: E402

DL = os.path.join(os.path.dirname(ROOT), "downloads_raw")
SETS = {"unseen": os.path.join(DL, "unseen"), "holdout": os.path.join(DL, "holdout")}
FLEURS = {"uz": "uz_uz", "ru": "ru_ru", "en": "en_us"}
MMS = {"uz": "facebook/mms-tts-uzb-script_cyrillic", "ru": "facebook/mms-tts-rus", "en": "facebook/mms-tts-eng"}
PIPER_UNSEEN = {"ru": ["ru_RU-irina-medium", "ru_RU-ruslan-medium"],
                "en": ["en_US-amy-medium", "en_US-ryan-medium", "en_US-lessac-medium", "en_US-kristin-medium"]}
EDGE = {"uz": ["uz-UZ-SardorNeural", "uz-UZ-MadinaNeural"], "ru": ["ru-RU-DmitryNeural", "ru-RU-SvetlanaNeural"],
        "en": ["en-US-AndrewNeural", "en-GB-SoniaNeural", "en-AU-NatashaNeural", "en-IN-PrabhatNeural"]}


def texts(lang, rnd, n, lo=40, hi=220):
    pool = [l.strip() for l in open(os.path.join(ROOT, "texts", f"tts_texts_{lang}_fleurs.txt"), encoding="utf-8")
            if lo < len(l.strip()) < hi]
    return rnd.sample(pool, n)


def save16k(path, y, sr):
    import librosa
    A.save_wav(path, y if sr == A.SR else librosa.resample(y, orig_sr=sr, target_sr=A.SR))


# ------------------------------------------------------------------ building the test sets (once)
def build_unseen(out, n_human=40, n_mms=30, n_piper=30):
    import soundfile as sf
    import torch
    from piper import PiperVoice
    from transformers import AutoTokenizer, VitsModel
    rnd = random.Random(7)
    for lang, code in FLEURS.items():
        got = len(glob.glob(os.path.join(out, f"human_{lang}_*")))         # stream the archive, stop after n clips
        url = f"https://huggingface.co/datasets/google/fleurs/resolve/main/data/{code}/audio/test.tar.gz"
        with urllib.request.urlopen(url, timeout=60) as r, tarfile.open(fileobj=r, mode="r|gz") as tar:
            for m in tar:
                if got >= n_human:
                    break
                if m.isfile() and m.name.endswith(".wav"):
                    y, sr = sf.read(io.BytesIO(tar.extractfile(m).read()), dtype="float32")
                    if 3 <= len(y) / sr <= 20:
                        save16k(os.path.join(out, f"human_{lang}_{got:02d}.wav"), y, sr)
                        got += 1
        tok, model = AutoTokenizer.from_pretrained(MMS[lang]), VitsModel.from_pretrained(MMS[lang]).eval()
        torch.manual_seed(0)
        for i, t in enumerate(texts(lang, rnd, n_mms)):
            with torch.no_grad():
                y = model(**tok(uz_to_cyrillic(t) if lang == "uz" else t, return_tensors="pt")).waveform[0].numpy()
            save16k(os.path.join(out, f"ai-mms_{lang}_{i:02d}.wav"), y / (np.abs(y).max() + 1e-9) * 0.8,
                    model.config.sampling_rate)
        for v in PIPER_UNSEEN.get(lang, []):
            mp = os.path.join(DL, "piper", v + ".onnx")
            if not os.path.exists(mp):
                loc, name, q = v.split("-")
                for ext in (".onnx", ".onnx.json"):
                    urllib.request.urlretrieve("https://huggingface.co/rhasspy/piper-voices/resolve/main/"
                                               f"{loc.split('_')[0]}/{loc}/{name}/{q}/{v}{ext}", mp.replace(".onnx", ext))
            voice = PiperVoice.load(mp)
            for i, t in enumerate(texts(lang, rnd, n_piper // len(PIPER_UNSEEN[lang]))):
                with wave.open(os.path.join(out, f"ai-piper_{lang}_{v.split('-')[1]}{i:02d}.wav"), "wb") as wf:
                    voice.synthesize_wav(t, wf)
    rng = np.random.default_rng(7)
    for f in sorted(os.listdir(out)):
        if "_mic" not in f:
            y = phone_to_laptop_mic(A.load_audio(os.path.join(out, f)), rng)
            A.save_wav(os.path.join(out, os.path.splitext(f)[0] + "_mic.wav"), y)


def build_holdout(out, per_lang=30):
    import edge_tts
    import make_fakes
    rnd, rng = random.Random(2026), np.random.default_rng(2026)
    used = {os.path.basename(f).split("__")[1][:-4] for f in glob.glob(os.path.join(ROOT, "dataset", "human", "fl-*"))}
    for lang, code in FLEURS.items():
        pool = [f for f in glob.glob(os.path.join(DL, "fleurs", code, "dev", "*.wav")) if os.path.basename(f)[:-4] not in used]
        for i, f in enumerate(rnd.sample(pool, min(per_lang, len(pool)))):
            y = A.load_audio(f)
            A.save_wav(os.path.join(out, f"human_{lang}_{i:02d}.wav"), y)
            att = ["vcpitch", "vcgender", "vcclassic"][i % 3]
            A.save_wav(os.path.join(out, f"ai-{att}_{lang}_{i:02d}.wav"), make_fakes.apply(y, att, rng))
        phrases = texts(lang, rnd, per_lang, 30, 200)

        async def tts():
            for i, t in enumerate(phrases):
                path = os.path.join(out, f"ai-tts_{lang}_{i:02d}.mp3")
                for _ in range(3):
                    try:
                        await asyncio.wait_for(edge_tts.Communicate(t, rnd.choice(EDGE[lang])).save(path), 45)
                        break
                    except Exception:  # noqa: BLE001
                        await asyncio.sleep(2)
        asyncio.run(tts())
    for f in sorted(glob.glob(os.path.join(out, "*.*"))):
        if "_mic" not in f:
            A.save_wav(os.path.splitext(f)[0] + "_mic.wav", replay(A.load_audio(f), rng))


# ------------------------------------------------------------------ scoring
def score(detector, folder):
    """-> list of dict(file, src, lang, mic, y, p) for every clip in a test set."""
    rows = []
    for f in sorted(os.listdir(folder)):
        try:
            p = detector.analyze(os.path.join(folder, f))["ai"] / 100
        except ValueError:
            continue
        src, lang = f.split("_")[:2]
        mic = "_mic" in f or "_replay" in f                     # the speaker -> microphone copy of a clip
        rows.append(dict(src=src, lang=lang, mic=mic, y=int(src != "human"), p=p))
    return rows


def acc(rows):
    return f"{np.mean([(r['p'] >= .5) == r['y'] for r in rows]):.1%} ({len(rows)})" if rows else "–"


def eer_of(rows):
    ys = [r["y"] for r in rows]
    return f"{eer(ys, [r['p'] for r in rows]):.3f}" if len(set(ys)) == 2 else "–"


def report(results, names, approaches):
    """results[model][set] -> rows.  First model = detailed table, all models = summary."""
    md = ["# Tests on recordings outside the dataset", "", "Made by `scripts/evaluate.py`. *mic* = the same clip through "
          "a simulated speaker -> laptop microphone (unseen: phone speaker, holdout: laptop speaker).", ""]
    first = results[names[0]].get("unseen")
    if first:
        md += [f"## Unseen voices and speakers: {approaches[0]} (`{names[0]}/`)", "", "| Source | uz | ru | en | all | all, mic copy |",
               "|---|---|---|---|---|---|"]
        for src, label in (("human", "Human (FLEURS test speakers), correct"), ("ai-mms", "MMS-TTS (new engine), caught"),
                           ("ai-piper", "Piper, new voices, caught")):
            rs = [r for r in first if r["src"] == src]
            md.append(f"| {label} | " + " | ".join(acc([r for r in rs if r["lang"] == lg and not r["mic"]]) for lg in FLEURS)
                      + f" | {acc([r for r in rs if not r['mic']])} | {acc([r for r in rs if r['mic']])} |")
        md.append("")
    md += ["## All tests, every model version", "", "| | " + " | ".join(f"{a} (`{n}/`)" for n, a in zip(names, approaches)) + " |", "|---|" + "---|" * len(names)]
    lines = {}
    for name in names:
        for test, rows in results[name].items():
            clean, mic = [r for r in rows if not r["mic"]], [r for r in rows if r["mic"]]
            for key, val in ((f"{test}: EER clean", eer_of(clean)), (f"{test}: EER mic copies", eer_of(mic)),
                             (f"{test}: accuracy clean", acc(clean)), (f"{test}: accuracy mic copies", acc(mic))):
                lines.setdefault(key, []).append(val)
    md += [f"| {k} | " + " | ".join(v) + " |" for k, v in lines.items()]
    open(os.path.join(ROOT, "results", "external_tests.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # names contain "×" / Cyrillic: never crash on a cp1251 console
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="create the test sets in ../downloads_raw/ (needs internet)")
    ap.add_argument("--models", nargs="*", default=["models"], help="model folders to compare")
    a = ap.parse_args()
    if a.build:
        for name, folder in SETS.items():
            os.makedirs(folder, exist_ok=True)
            (build_unseen if name == "unseen" else build_holdout)(folder)
            print(f"{name}: {len(os.listdir(folder))} files in {folder}")
    results, approaches = {}, []
    for m in a.models:
        det = Detector(os.path.abspath(m))
        results[m] = {name: score(det, folder) for name, folder in SETS.items() if os.path.isdir(folder)}
        approaches.append(det.meta["approach"])
    report(results, a.models, approaches)


if __name__ == "__main__":
    main()
