"""Second model - PLAYBACK detector: is the voice coming LIVE from a person, or PLAYED through a loudspeaker
(phone, laptop, speaker)? For anti-fraud that is a warning sign on its own: an AI voice (or a recording of a
real person) played into a microphone is a replay attack.

  playback = 1   REAL replays recorded on this laptop (dataset/*/*__replay-*, AI played from a phone into the app)
                 + simulated phone / laptop-speaker replays of a sample of all other recordings
  live     = 0   team recordings spoken LIVE into the laptop microphone (dataset/human/me-*)
                 + the same sample WITHOUT a loudspeaker (direct, room echo, laptop mic)
Every example (both classes) also gets a random codec + noise, so the detector cannot use those as cues.

Compared with grouped 5-fold CV: P1 our VoxCNN on log-mel, P2 our MLP on WavLM-Base+ features.
Chosen by the EER on the REAL recordings only (what the demo faces).

    python train_playback.py
A model that is worse than the one in use (or above the EER limit) is saved as models/playback_candidate.pt
and never replaces models/playback.pt.
"""
import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from voxcheck import audio as A
from voxcheck.augment import codec_and_noise, laptop_mic, phone_speaker, replay, room
from voxcheck.data import MANIPULATIONS, list_audio
from voxcheck.models import embed, save_checkpoint
from voxcheck.training import eer, predict, to_tensor, train_cnn, train_mlp

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(ROOT, "models")
CNN = (16, 32, 64, 128)


def is_mic_feedback(path):
    """Feedback clips ("the answer was wrong") are a microphone recording OR an uploaded file. Only mic clips
    went through a real speaker / mic. New clips say so in the name (feedback-mic-* / feedback-file-*);
    older untagged clips are judged by their noise floor (a microphone always has hiss, a file can be silent)."""
    name = os.path.basename(path)
    if "__feedback-" not in name or "__feedback-mic-" in name:
        return True
    if "__feedback-file-" in name:
        return False
    y = A.load_audio(path)
    n = len(y) // 320 * 320
    if n == 0:
        return False
    rms = np.sqrt(np.mean(y[:n].reshape(-1, 320) ** 2, axis=1)) + 1e-10
    return 20 * np.log10(np.percentile(rms, 5) / rms.max()) > -70


def make_examples(job):
    """One source file -> list of (window, label, kind). Runs in a worker process."""
    path, mode, seed = job
    rng = np.random.default_rng(seed)
    out = []
    try:
        y = A.clean(A.load_audio(path))
        if len(y) < A.SR:
            return path, out
        y = y[: 8 * A.SR]
        if mode in ("real_replay", "live"):            # real recording + 3 codec / noise copies
            lab, kind = (1, "real_replay") if mode == "real_replay" else (0, "live_mic")
            versions = [(y, lab, kind)] + [(codec_and_noise(y, rng), lab, kind) for _ in range(3)]
        else:                                           # sample of the big dataset: one direct, one simulated replay
            direct = y if rng.random() < 0.5 else room(y, rng)
            if rng.random() < 0.5:                      # live voice into a laptop mic (hiss + AGC) is still LIVE
                direct = laptop_mic(direct, rng)
            if rng.random() < 0.6:                      # played from a phone (most common attack) ...
                played = phone_speaker(y, rng)
                if rng.random() < 0.7:
                    played = room(played, rng)
            else:                                       # ... or from a laptop / bluetooth speaker
                played = replay(y, rng)
            if rng.random() < 0.8:
                played = laptop_mic(played, rng)
            versions = [(codec_and_noise(direct, rng), 0, "direct"), (codec_and_noise(played, rng), 1, "sim_replay")]
        for v, lab, kind in versions:
            v = A.clean(v)
            if len(v) >= A.SR:
                ws = A.windows(v)
                ws = ws[np.linspace(0, len(ws) - 1, min(3, len(ws))).round().astype(int)]
                out += [(w.astype(np.float16), lab, kind) for w in ws]
    except Exception as e:  # noqa: BLE001
        print("skip", os.path.basename(path), str(e)[:80])
    return path, out


def pick_files(n_sample):
    human, ai = (list_audio(os.path.join(ROOT, "dataset", lab)) for lab in ("human", "ai"))
    name = os.path.basename
    # real device -> mic recordings: scripted speaker replays + AI voices the team played into the app's mic
    # (dataset/ai/me-*, but not digital voice-changer copies, and feedback only if recorded with the mic)
    mic_ai = [f for f in ai if name(f).startswith("me-") and name(f).split("__")[-1].split("-")[0] not in
              (MANIPULATIONS - {"feedback"}) and is_mic_feedback(f)]
    real = [f for f in human + ai if "__replay-" in f] + mic_ai
    # live voices: team mic recordings + "It was a human" feedback recorded with the microphone
    live = [f for f in human if name(f).startswith(("me-", "human_")) and "__replay-" not in f
            and ("__feedback-" not in f or "__feedback-mic-" in f)]
    used = set(real) | set(live)
    rest = [f for f in human + ai if f not in used]
    return real, live, random.Random(0).sample(rest, min(n_sample, len(rest))), len(mic_ai)


def cross_validate(W, Y, K, G, epochs):
    mel = to_tensor(np.stack([A.logmel(w.astype(np.float32)).astype(np.float16) for w in W]))
    emb = to_tensor(embed(W.astype(np.float32), "wavlm"))
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=1).split(W, Y, G))
    real = np.isin(K, ["real_replay", "live_mic"])
    phone = (Y == 1) & np.char.startswith(G.astype(str), "live:me-")     # AI played from a phone into the app's mic
    res = {}
    for name, kind, X in [("P1 VoxCNN (own) on log-mel", "cnn", mel), ("P2 WavLM features + own MLP", "mlp", emb)]:
        oof = np.zeros(len(Y))
        for tr, te in folds:
            m = train_cnn(X, Y[tr], tr, CNN, epochs) if kind == "cnn" else train_mlp(X, Y[tr], tr, epochs)
            oof[te] = predict(m, X, te)
        r = dict(acc=float(((oof >= .5) == Y).mean()), auc=float(roc_auc_score(Y, oof)), eer=eer(Y, oof))
        if real.any() and len(set(Y[real])) == 2:
            yr, pr = Y[real], oof[real]
            r.update(real_acc=float(((pr >= .5) == yr).mean()), real_auc=float(roc_auc_score(yr, pr)), real_eer=eer(yr, pr),
                     real_live_ok=float((pr[yr == 0] < .5).mean()), real_replay_caught=float((pr[yr == 1] >= .5).mean()))
        if phone.any():
            clips = {}
            for g, p in zip(G[phone], oof[phone]):
                clips.setdefault(g, []).append(p)
            r.update(phone_mic_caught=float(np.mean([np.mean(v) >= .5 for v in clips.values()])), phone_mic_clips=len(clips))
        res[name] = (kind, X, r)
        print(name, {k: round(v, 3) for k, v in r.items()}, flush=True)
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # names contain "×" / Cyrillic: never crash on a cp1251 console
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=2500, help="recordings sampled from the big dataset for simulation")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--force", action="store_true", help="replace models/playback.pt even if the new model is worse")
    ap.add_argument("--max-real-eer", type=float, default=0.20, help="only enable the detector below this real-recording EER")
    a = ap.parse_args()
    real, live, sample, n_mic_ai = pick_files(a.sample)
    print(f"real replays {len(real)} | live mic recordings {len(live)} | sampled for simulation {len(sample)}")
    if len(live) < 20:
        sys.exit("Need at least 20 live microphone recordings (Collect data tab) - record more first.")
    jobs = ([(f, "real_replay", i) for i, f in enumerate(real)] + [(f, "live", 10_000 + i) for i, f in enumerate(live)]
            + [(f, "sim", 20_000 + i) for i, f in enumerate(sample)])
    W, Y, K, G = [], [], [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (path, examples) in enumerate(ex.map(make_examples, jobs, chunksize=4), 1):
            name = os.path.basename(path)
            group = "live:" + name if name.startswith("me-") else name.split("__")[0]   # each live take = own group
            for w, lab, kind in examples:
                W.append(w); Y.append(lab); K.append(kind); G.append(group)
            if i % 500 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    W, Y, K, G = np.stack(W), np.array(Y), np.array(K), np.array(G)
    print(f"windows: {len(Y)}  playback={int(Y.sum())}  live/direct={int((Y == 0).sum())}")
    res = cross_validate(W, Y, K, G, a.epochs)

    # choose by EER on the REAL subset; a tie goes to our own CNN
    best = min(res, key=lambda n: (round(res[n][2].get("real_eer", res[n][2]["eer"]), 3), res[n][0] != "cnn"))
    kind, X, r_best = res[best]
    real_eer = r_best.get("real_eer", 1.0)
    enabled = real_eer < a.max_real_eer
    # never throw away a working detector for a worse one
    cur_path = os.path.join(MODELS, "playback_meta.json")
    cur = json.load(open(cur_path)) if os.path.exists(cur_path) else {}
    cur_ok = bool(cur.get("enabled")) and os.path.exists(os.path.join(MODELS, "playback.pt"))
    replace = enabled and (a.force or not cur_ok or real_eer <= cur.get("real_eer", 1.0))
    tag = "" if replace else "_candidate"
    why = f"above the {a.max_real_eer:.2f} limit" if not enabled else f"worse than the model in use ({cur.get('real_eer', 1.0):.3f})"
    print(f"selected: {best}; real-recording EER {real_eer:.3f} -> " +
          ("ENABLED in the app (models/playback.pt)" if replace else f"{why}: saved as models/playback_candidate.pt"))
    if replace and os.path.exists(os.path.join(MODELS, "playback_candidate.pt")):
        os.remove(os.path.join(MODELS, "playback_candidate.pt"))
    rows = np.arange(len(Y))
    m = train_cnn(X, Y, rows, CNN, a.epochs) if kind == "cnn" else train_mlp(X, Y, rows, a.epochs)
    save_checkpoint(os.path.join(MODELS, f"playback{tag}.pt"), m, "mel" if kind == "cnn" else "wavlm")
    json.dump({"approach": best, "trained_at": time.strftime("%Y-%m-%d %H:%M"), "enabled": bool(enabled),
               "real_eer": real_eer, "threshold_real_eer": a.max_real_eer, "n_real_replays": len(real), "n_live": len(live),
               "results": {n: r for n, (_, _, r) in res.items()}},
              open(os.path.join(MODELS, f"playback{tag}_meta.json"), "w"), indent=2)

    md = ["# Playback (replay) detector" + (" - candidate, NOT used by the app" if tag else ""), "",
          f"Data: {len(real)} real replays recorded through a speaker into this laptop's mic ({n_mic_ai} of them AI "
          f"voices played from a phone/laptop into the app), {len(live)} live microphone recordings, "
          f"{len(sample)} recordings with simulated phone / laptop-speaker replay. 5-fold CV grouped by source.", "",
          "| Model | Acc (all) | EER (all) | **EER (real only)** | Live voice accepted | Real replay caught | Phone→mic AI caught |",
          "|---|---|---|---|---|---|---|"]
    for n, (_, _, r) in res.items():
        f = lambda k: f"{r[k]:.1%}" if k in r else "–"
        md.append(f"| {n}{' ✔' if n == best else ''} | {r['acc']:.1%} | {r['eer']:.3f} | {r.get('real_eer', float('nan')):.3f} | "
                  f"{f('real_live_ok')} | {f('real_replay_caught')} | {f('phone_mic_caught')} ({r.get('phone_mic_clips', 0)} clips) |")
    md += ["", f"Selected: **{best}**. EER on real recordings {real_eer:.3f}: " +
           ("below the limit, so the detector is **enabled** in the app." if replace else
            why + ", so it is **not used** (kept as models/playback_candidate.pt). More live and replay recordings are needed.")]
    open(os.path.join(ROOT, "results", f"playback{tag}.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
