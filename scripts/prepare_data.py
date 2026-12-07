"""Step 2 - features: dataset/human, dataset/ai (any audio format) -> dataset/processed/

    decode -> remove silence -> loudness -> K augmented copies (voxcheck/augment.py) -> 2 s windows
    -> per window:  log-mel and linear spectrograms (our CNN), 99 hand-crafted features (classical models),
                    features of the 3 frozen encoders (WavLM-Base+, XLS-R 300M, WavLM-Large),
                    the raw window itself (the fine-tuned XLS-R learns from the audio)

Outputs (one row per window, same order everywhere):
    mel.npy, lin.npy, wavlm.npy, xlsr.npy, wavlml.npy, wav.npy   float16, written to disk as they are made (never all in RAM)
    dataset.npz    label, group, language, attack type, file id, augmentation id, hand-crafted features
    manifest.csv   one line per file;  results/data_report.md  counts per class / language / attack

The label is the folder (human = 0, ai = 1); group, language and attack come from the file name (voxcheck/data.py).
Each file's augmentation is seeded with its file id, so the same dataset always gives the same windows.

    python scripts/prepare_data.py            (~35 min for 19k files on an RTX 4060)
"""
import argparse
import csv
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from voxcheck import audio as A  # noqa: E402
from voxcheck.augment import augment, replay  # noqa: E402
from voxcheck.data import ATTACK_NAMES, attack_of, group_of, lang_of, list_audio, supported  # noqa: E402
from voxcheck.models import ENCODERS, embed, load_encoder  # noqa: E402

PROC = os.path.join(ROOT, "dataset", "processed")
LABELS = {"human": 0, "ai": 1}


def process(job):
    """One file -> its windows (original + augmented copies) and their features. Runs in a worker process."""
    path, label, file_id, n_aug, max_win = job
    rng = np.random.default_rng(file_id)
    out = {"mel": [], "lin": [], "hc": [], "wav": [], "aug": [], "info": None, "err": None}
    try:
        raw = A.load_audio(path)
        y = A.clean(raw)
        out["info"] = dict(raw_s=len(raw) / A.SR, clean_s=len(y) / A.SR,
                           raw_rms_db=20 * np.log10(np.sqrt(np.mean(raw ** 2)) + 1e-9),
                           clean_rms_db=20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-9) if len(y) else -99)
        if len(y) < A.MIN_SPEECH_S * A.SR:
            out["err"] = "less than 1 s of speech after cleaning"
            return path, label, file_id, out
        versions = [y] + [A.clean(augment(y, rng)) for _ in range(n_aug)]
        for aug_id, v in enumerate(versions):
            if len(v) < A.SR // 2:
                continue
            ws = A.windows(v)
            if max_win and len(ws) > max_win:           # evenly spaced subset: long files do not dominate
                ws = ws[np.linspace(0, len(ws) - 1, max_win).round().astype(int)]
            for w in ws:
                out["mel"].append(A.logmel(w).astype(np.float16))
                out["lin"].append(A.linspec(w).astype(np.float16))
                out["hc"].append(A.handcrafted(w))
                out["wav"].append(w.astype(np.float16))
                out["aug"].append(aug_id)
    except Exception as e:  # noqa: BLE001
        out["err"] = str(e)[:120]
    return path, label, file_id, out


def build_jobs(a):
    """Files of the supported languages. Real microphone data (team recordings, speaker replays, corrections)
    is rare but exactly what the live demo sees, so it gets `boost` x more augmented copies."""
    jobs, metas = [], []
    for folder, label in LABELS.items():
        for path in list_audio(os.path.join(ROOT, "dataset", folder)):
            f = os.path.basename(path)
            if os.path.getsize(path) <= 1000 or not supported(f):
                continue
            rare = "__replay-" in f or f.startswith("me-")
            jobs.append((path, label, len(jobs), a.aug * (a.boost if rare else 1), a.max_windows))
            metas.append((group_of(f), lang_of(f), attack_of(f, label)))
    return jobs, metas


class RawWriter:
    """Appends float16 rows to dataset/processed/<name>.raw, then turns the stream into <name>.npy."""

    def __init__(self, name, row_shape):
        self.name, self.row_shape, self.n = name, tuple(row_shape), 0
        self.path = os.path.join(PROC, name + ".raw")
        self.f = open(self.path, "wb")

    def write(self, rows):
        self.f.write(np.asarray(rows, np.float16).tobytes())
        self.n += len(rows)

    def finish(self):
        self.f.close()
        src = np.memmap(self.path, dtype=np.float16, mode="r", shape=(self.n, *self.row_shape))
        dst = np.lib.format.open_memmap(os.path.join(PROC, self.name + ".npy"), mode="w+", dtype=np.float16,
                                        shape=(self.n, *self.row_shape))
        for s in range(0, self.n, 5000):
            dst[s:s + 5000] = src[s:s + 5000]
        dst.flush()
        del src, dst
        os.remove(self.path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aug", type=int, default=2, help="augmented copies per file")
    ap.add_argument("--max-windows", type=int, default=2, help="max 2 s windows per recording version")
    ap.add_argument("--boost", type=int, default=3, help="x more augmented copies for real microphone data")
    ap.add_argument("--encoders", nargs="*", default=list(ENCODERS), choices=list(ENCODERS))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()

    jobs, metas = build_jobs(a)
    if not jobs:
        sys.exit("No audio found in dataset/human or dataset/ai")
    print(f"{len(jobs)} files (uz / en / ru), {a.aug} augmented copies each, <= {a.max_windows} windows per version")
    os.makedirs(PROC, exist_ok=True)
    spec_shape = A.logmel(np.zeros(int(A.WIN_S * A.SR), np.float32)).shape
    writers = {n: RawWriter(n, spec_shape) for n in ("mel", "lin")}
    writers["wav"] = RawWriter("wav", (int(A.WIN_S * A.SR),))
    for e in a.encoders:
        load_encoder(e)
        writers[e] = RawWriter(e, (ENCODERS[e][2] * 2 * len(ENCODERS[e][1]),))
    wav_buf = []

    def flush_encoders(force=False):            # the encoders run on the GPU in batches of ~1000 windows
        if wav_buf and (force or len(wav_buf) >= 960):
            W = np.stack(wav_buf).astype(np.float32)
            for e in a.encoders:
                writers[e].write(embed(W, e))
            wav_buf.clear()

    hc, y, groups, langs, attacks, files, augs, manifest = [], [], [], [], [], [], [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for s in range(0, len(jobs), 400):      # submit in blocks: results never pile up in RAM
            for path, label, file_id, out in ex.map(process, jobs[s:s + 400], chunksize=4):
                g, lang, att = metas[file_id]
                n = len(out["mel"])
                manifest.append(dict(file=os.path.relpath(path, ROOT), label=label, group=g, lang=lang, attack=att,
                                     windows=n, status="ok" if not out["err"] else "skipped: " + out["err"],
                                     **{k: round(float(v), 2) for k, v in (out["info"] or {}).items()}))
                if n:
                    writers["mel"].write(out["mel"])
                    writers["lin"].write(out["lin"])
                    writers["wav"].write(out["wav"])
                    wav_buf.extend(out["wav"])
                    flush_encoders()
                    hc += out["hc"]; augs += out["aug"]; files += [file_id] * n
                    y += [label] * n; groups += [g] * n; langs += [lang] * n; attacks += [att] * n
            print(f"  {min(s + 400, len(jobs))}/{len(jobs)} files", flush=True)
    flush_encoders(force=True)
    for w in writers.values():
        w.finish()
    for e in set(ENCODERS) - set(a.encoders):   # never leave features of an older dataset behind
        if os.path.exists(os.path.join(PROC, e + ".npy")):
            os.remove(os.path.join(PROC, e + ".npy"))
    np.savez_compressed(os.path.join(PROC, "dataset.npz"), hc=np.stack(hc), y=np.array(y, np.int64),
                        group=np.array(groups), lang=np.array(langs), attack=np.array(attacks),
                        file_id=np.array(files), aug=np.array(augs))
    with open(os.path.join(PROC, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "label", "group", "lang", "attack", "windows", "status", "raw_s",
                                          "clean_s", "raw_rms_db", "clean_rms_db"])
        w.writeheader()
        w.writerows(manifest)
    write_report(manifest)
    print(f"Saved {len(y)} windows -> dataset/processed/")


def write_report(manifest):
    """results/data_report.md: counts per class, language and attack type; before / after cleaning."""
    ok = [m for m in manifest if m["status"] == "ok"]
    L = ["# Data report", "", "| Class | Files | Skipped | Groups | Raw audio (min) | After cleaning (min) | Windows (incl. aug) |",
         "|---|---|---|---|---|---|---|"]
    for name, lab in LABELS.items():
        ms = [m for m in manifest if m["label"] == lab]
        oks = [m for m in ms if m["status"] == "ok"]
        L.append(f"| {name} | {len(ms)} | {len(ms) - len(oks)} | {len({m['group'] for m in oks})} | "
                 f"{sum(m.get('raw_s', 0) for m in ms) / 60:.1f} | {sum(m['clean_s'] for m in oks) / 60:.1f} | "
                 f"{sum(m['windows'] for m in oks)} |")
    L += ["", "## Per language (files)", "", "| Language | Human | AI |", "|---|---|---|"]
    lc = Counter((m["lang"], m["label"]) for m in ok)
    L += [f"| {lang} | {lc[(lang, 0)]} | {lc[(lang, 1)]} |" for lang in sorted({m["lang"] for m in ok})]
    L += ["", "## AI files per attack type", "", "| Attack | Files |", "|---|---|"]
    L += [f"| {ATTACK_NAMES.get(att, att)} | {n} |" for att, n in Counter(m["attack"] for m in ok if m["label"] == 1).most_common()]
    if ok:
        L += ["", f"Mean loudness before: {np.mean([m['raw_rms_db'] for m in ok]):.1f} dBFS "
                  f"(std {np.std([m['raw_rms_db'] for m in ok]):.1f}) -> after: "
                  f"{np.mean([m['clean_rms_db'] for m in ok]):.1f} dBFS (std {np.std([m['clean_rms_db'] for m in ok]):.1f})",
              f"Silence removed: {sum(m['raw_s'] - m['clean_s'] for m in ok) / 60:.1f} min", "",
              "![before/after](preprocessing_example.png)"]
        try:
            make_figure(os.path.join(ROOT, ok[0]["file"]), os.path.join(ROOT, "results", "preprocessing_example.png"))
        except Exception as e:  # noqa: BLE001
            print("figure skipped:", e)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    open(os.path.join(ROOT, "results", "data_report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L[:6]))


def make_figure(path, fig_path):
    import librosa
    import librosa.display
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    raw = A.load_audio(path)
    y = A.clean(raw)
    fig, ax = plt.subplots(3, 1, figsize=(10, 8))
    for a, sig, title in zip(ax, [raw, y, A.clean(replay(y, np.random.default_rng(0)))],
                             ["1. raw input", "2. after silence removal + loudness normalisation",
                              "3. augmented copy: played through a speaker in a room"]):
        m = librosa.power_to_db(librosa.feature.melspectrogram(y=sig, sr=A.SR, n_mels=A.N_MELS), ref=np.max)
        librosa.display.specshow(m, sr=A.SR, x_axis="time", y_axis="mel", ax=a)
        a.set_title(f"{title}  ({len(sig) / A.SR:.1f} s)")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
