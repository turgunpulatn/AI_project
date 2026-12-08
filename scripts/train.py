"""Step 3 - experiments, model selection and the final model.

Every experiment is scored with the SAME 5-fold cross-validation, grouped by speaker / TTS voice / sentence
(a voice is never in training and test at the same time), and the SAME metrics per recording,
exactly as the app scores a file (window probabilities averaged).

    1. run the experiments E1-E21 (classical models, our CNN, classifiers on frozen encoders, fine-tuned XLS-R)
    2. combine the out-of-fold predictions into ensembles E9-E23 (no extra training)
    3. pick the model: lowest EER on uz / en / ru; within 0.005 of the best, a model at least 20% faster wins
    4. retrain the picked model on ALL data -> models/, write results/

    python scripts/train.py            (~5 h on an RTX 4060, of which ~2.5 h fine-tuning XLS-R)
    python scripts/train.py --quick    (5% of the data, 1 epoch, saves nothing: checks that the code runs)

Every finished experiment's fold predictions are kept in dataset/processed/cv_<id>.pkl: after a crash or a sleeping
laptop, running train.py again continues where it stopped (only for the same data, folds and settings).

Outputs: results/experiments.md + .csv (table), roc_best.png, breakdown.json; models/model_meta.json + model files.
"""
import argparse
import csv
import itertools
import json
import os
import pickle
import sys
import time

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, roc_curve
from sklearn.model_selection import StratifiedGroupKFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from voxcheck import audio as A  # noqa: E402
from voxcheck.data import ATTACK_NAMES, LANGS  # noqa: E402
from voxcheck.models import count_params, embed, save_checkpoint, unload_encoders  # noqa: E402
from voxcheck.training import (AMP, DEV, FeatureStore, classical_model, eer, metrics, per_recording,  # noqa: E402
                               predict, train_cnn, train_mlp, train_xlsr)

PROC = os.path.join(ROOT, "dataset", "processed")
RESULTS, MODELS = os.path.join(ROOT, "results"), os.path.join(ROOT, "models")

# id, approach, model kind, input features, trained on augmented copies?, network config, what changed
EXPERIMENTS = [
    ("E1", "Baseline (majority class)", "sk", "majority", False, {}, "-"),
    ("E2", "Logistic regression", "sk", "logreg", False, {}, "99 hand-crafted acoustic features"),
    ("E3", "Random forest (old demo)", "sk", "rf", False, {}, "same features, 300 trees"),
    ("E4", "SVM (RBF)", "sk", "svm", False, {}, "same features"),
    ("E5", "Random forest + augmentation", "sk", "rf", True, {}, "+ replay/codec/noise augmented copies"),
    ("E6", "VoxCNN (own) - no augmentation", "cnn", "mel", False,
     {"channels": (16, 32, 64, 128), "specaug": False}, "log-mel, 4 conv blocks"),
    ("E7", "VoxCNN (own) - small + augmentation", "cnn", "mel", True,
     {"channels": (8, 16, 32, 64), "specaug": True}, "4x fewer channels, + aug + SpecAugment"),
    ("E8", "VoxCNN (own) + augmentation", "cnn", "mel", True,
     {"channels": (16, 32, 64, 128), "specaug": True}, "+ replay/codec/noise aug + SpecAugment"),
    ("E10", "VoxCNN-wide (own) + augmentation", "cnn", "mel", True,
     {"channels": (32, 64, 128, 256), "specaug": True}, "2x channels (more capacity)"),
    ("E11", "WavLM-Base+ (pretrained, frozen) + own MLP", "mlp", "wavlm", True, {},
     "self-supervised speech features (reused) + our classifier"),
    ("E15", "XLS-R 300M (pretrained, frozen, 128 languages) + own MLP", "mlp", "xlsr", True, {},
     "multilingual encoder: its pretraining includes Uzbek and Russian"),
    ("E16", "WavLM-Large (pretrained, frozen) + own MLP", "mlp", "wavlml", True, {}, "3x bigger WavLM"),
    ("E13", "VoxCNN-wide (own) on linear-frequency spectrogram + aug", "cnn", "lin", True,
     {"channels": (32, 64, 128, 256), "specaug": True}, "linear bands keep high-frequency TTS/vocoder artefacts (LFCC front-end)"),
    ("E21", "XLS-R 300M fine-tuned (LoRA, first 16 layers) + own head", "ft", "wav", True, {"layers": 16, "epochs": 2},
     "the encoder itself adapts to our task (small LoRA updates), trained on raw audio"),
]
# id, members, what changed.  Ensembles average the members' probabilities; E20 learns weights (nested, see below).
ENSEMBLES = [
    ("E9", ["E5", "E10"], "average of best classical + best CNN"),
    ("E12", ["E10", "E11"], "average of our CNN + WavLM classifier"),
    ("E14", ["E10", "E13", "E11"], "average of mel CNN + linear-spectrogram CNN + WavLM classifier"),
    ("E17", ["E10", "E15"], "average of our CNN + XLS-R 300M classifier"),
    ("E18", ["E10", "E16"], "average of our CNN + WavLM-Large classifier"),
    ("E19", ["E10", "E11", "E15", "E16"], "average of our CNN + every frozen-encoder classifier"),
    ("E22", ["E10", "E21"], "average of our CNN + fine-tuned XLS-R"),
    ("E23", ["E10", "E11", "E15", "E16", "E21"], "E19 + fine-tuned XLS-R"),
]
WEIGHTED = ("E20", ["E10", "E11", "E15", "E16", "E13", "E21"], "weights chosen on the other folds (nested grid search)")
ENCODER_SIZE = {"wavlm": "94M", "xlsr": "300M", "wavlml": "316M"}       # parameters of the frozen encoders


class Data:
    """Per-window labels and metadata from dataset/processed/dataset.npz."""

    def __init__(self, quick=False):
        d = np.load(os.path.join(PROC, "dataset.npz"))
        self.hc, self.y, self.group, self.lang = d["hc"], d["y"], d["group"], d["lang"]
        self.attack, self.file_id, self.aug = d["attack"], d["file_id"], d["aug"]
        self.rec = self.file_id.astype(np.int64) * 100 + self.aug        # one recording = one file x one augmented version
        self.rows = np.where(self.file_id % 20 == 0)[0] if quick else np.arange(len(self.y))


# ------------------------------------------------------------------ cross-validation
def fit_model(exp, D, feats, rows, epochs):
    _, _, kind, feat, _, cfg, _ = exp
    if kind == "sk":
        return classical_model(feat).fit(D.hc[rows], D.y[rows])
    if kind == "cnn":
        return train_cnn(feats.get(feat), D.y[rows], rows, cfg["channels"], epochs, cfg["specaug"])
    if kind == "ft":                                       # fine-tuning: few epochs (~15 min each), not --epochs
        return train_xlsr(feats.get(feat), D.y[rows], rows, min(epochs, cfg["epochs"]), cfg["layers"])
    return train_mlp(feats.get(feat), D.y[rows], rows, epochs)


def predict_model(exp, model, D, feats, rows):
    return model.predict_proba(D.hc[rows])[:, 1] if exp[2] == "sk" else predict(model, feats.get(exp[3]), rows)


def speed_and_size(exp, model, D):
    """(parameters, milliseconds per 2 s window) of one trained model, run as in the app: networks on the GPU in half
    precision, a frozen encoder included (computing its features is part of the cost). Median of 20 after 3 warm-up
    calls. The GPU works asynchronously, so the clock stops only after torch.cuda.synchronize(); without it only the
    start of the work was timed (the same CNN once measured 7.0 and 2.4 ms)."""
    kind, feat = exp[2], exp[3]
    w = np.random.default_rng(0).standard_normal((1, int(A.WIN_S * A.SR))).astype(np.float32) * 0.1  # any sound will do
    if kind == "sk":
        x, call, size = D.hc[:1], model.predict_proba, "-"
    elif kind == "cnn":
        x, call = torch.from_numpy(A.SPECTROGRAMS[feat](w[0]))[None, None].to(DEV), model
        size = f"{count_params(model) / 1e3:.0f}k"
    elif kind == "mlp":
        x, call = w, (lambda v: model(torch.from_numpy(embed(v, feat)).to(DEV).float()))
        size = f"{ENCODER_SIZE[feat]} frozen + {count_params(model) / 1e3:.0f}k"
    else:                                                  # "ft": half precision like the app (model not used after this)
        trained = sum(p.numel() for p in model.parameters() if p.requires_grad)
        x, call = torch.from_numpy(w).to(DEV), (model.half() if DEV == "cuda" else model)
        size = f"300M ({model.layers} of 24 layers used) + {trained / 1e6:.1f}M trained"
    times = []
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=AMP and kind == "cnn"):
        for _ in range(23):
            t = time.perf_counter()
            call(x)
            if DEV == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t) * 1000)
    if kind == "mlp":
        unload_encoders()                                  # GPU memory is needed for the next experiments
    return size, round(float(np.median(times[3:])), 2)


class Scorer:
    """Turns window predictions of every fold into the row of the results table."""

    def __init__(self, D, folds):
        self.D, self.folds = D, folds

    def recordings(self, p, te, agg="mean"):
        D = self.D
        y, pr = per_recording(p, D.rec[te], D.y[te], agg)
        uniq, first = np.unique(D.rec[te], return_index=True)
        return y, pr, uniq, D.lang[te][first]

    def __call__(self, fold_p):
        per_fold, top, langs_eer, oof = [], [], [], []
        for p, (_, te) in zip(fold_p, self.folds):
            y, pr, rec, lang = self.recordings(p, te)
            per_fold.append(metrics(y, pr))
            top.append(metrics(*self.recordings(p, te, "top")[:2])["eer"])
            m = np.isin(lang, list(LANGS))
            langs_eer.append(eer(y[m], pr[m]))
            oof.append((y, pr, rec, lang))
        res = {k: float(np.nanmean([f[k] for f in per_fold])) for k in per_fold[0]}
        y, p, rec, lang = (np.concatenate(v) for v in zip(*oof))
        mic = (lang == "team") & (rec % 100 == 0)          # the team's real microphone recordings, original version
        res.update(eer_std=float(np.nanstd([f["eer"] for f in per_fold])), eer_top=float(np.nanmean(top)),
                   eer_focus=float(np.mean(langs_eer)),
                   eer_mic=eer(y[mic], p[mic]) if len(set(y[mic])) == 2 and np.ptp(p[mic]) > 0 else float("nan"))
        return res, (y, p, rec)


def weighted_ensemble(member_ids, fold_p, scorer, step=0.1):
    """Weighted average; weights are multiples of 0.1 that minimise the uz/en/ru EER. NESTED: the weights used
    on each test fold are chosen on the other folds only, so the score is not tuned on its own test data."""
    n = int(round(1 / step))
    W = np.array([c + (n - sum(c),) for c in itertools.product(range(n + 1), repeat=len(member_ids) - 1)
                  if sum(c) <= n], float) / n
    S = []                                                 # uz/en/ru EER of every weight vector on every fold
    for f, (_, te) in enumerate(scorer.folds):
        recs = [scorer.recordings(fold_p[m][f], te) for m in member_ids]
        y, lang = recs[0][0], recs[0][3]
        P, m = np.stack([r[1] for r in recs], 1), np.isin(lang, list(LANGS))
        S.append([eer(y[m], P[m] @ w) for w in W])
    S = np.array(S).T
    picked = [W[np.argmin(np.delete(S, f, 1).mean(1))] for f in range(len(scorer.folds))]
    p = [sum(w_ * fold_p[m][f] for w_, m in zip(w, member_ids)) for f, w in enumerate(picked)]
    print("E20 nested weights per fold:", ["/".join(f"{x:.1f}" for x in w) for w in picked])
    return p, W[np.argmin(S.mean(1))]                      # final weights: chosen on all folds


def cross_validate(D, feats, folds, epochs, resume=True):
    scorer, rows, fold_p, oof = Scorer(D, folds), [], {}, {}
    data_key = (os.path.getmtime(os.path.join(PROC, "dataset.npz")), epochs, [len(te) for _, te in folds])
    for exp in EXPERIMENTS:
        eid, name, kind, feat, use_aug, cfg, changed = exp
        if kind != "sk" and not feats.has(feat):
            print(f"{eid} skipped (no dataset/processed/{feat}.npy)")
            continue
        cache, key = os.path.join(PROC, f"cv_{eid}.pkl"), repr((exp, data_key))
        if resume and os.path.exists(cache):
            with open(cache, "rb") as f:
                saved = pickle.load(f)
            if saved["key"] == key:                        # finished in an earlier run on the same data
                fold_p[eid] = saved["fold_p"]
                res, oof[eid] = scorer(fold_p[eid])
                rows.append({**saved["row"], **res})
                print_row(rows[-1])
                continue
        t0, fold_p[eid] = time.time(), []
        for tr, te in folds:
            tr = tr if use_aug else tr[D.aug[tr] == 0]
            model = fit_model(exp, D, feats, tr, epochs)
            fold_p[eid].append(predict_model(exp, model, D, feats, te))
        res, oof[eid] = scorer(fold_p[eid])
        params, ms = speed_and_size(exp, model, D)
        rows.append(dict(id=eid, approach=name, changed=changed, kind=kind, feat=feat, use_aug=use_aug, cfg=cfg,
                         params=params, ms_per_window=ms, train_s=round(time.time() - t0, 1), **res))
        print_row(rows[-1])
        if resume:
            with open(cache, "wb") as f:
                pickle.dump({"key": key, "fold_p": fold_p[eid], "row": rows[-1]}, f)

    by_id = {r["id"]: r for r in rows}
    ensembles = [(e, m, c, None) for e, m, c in ENSEMBLES] + [WEIGHTED + ("weighted",)]
    for eid, members, changed, weighted in ensembles:
        if not all(m in by_id for m in members):
            continue
        if weighted:
            fold_p[eid], w = weighted_ensemble(members, fold_p, scorer)
            members, w = [m for m, x in zip(members, w) if x > 0], [float(x) for x in w if x > 0]
            name = "Weighted ensemble " + " + ".join(f"{x:.1f} {m}" for m, x in zip(members, w))
        else:
            fold_p[eid] = [np.mean(ps, axis=0) for ps in zip(*(fold_p[m] for m in members))]
            name, w = "Ensemble " + " + ".join(members), None
        res, oof[eid] = scorer(fold_p[eid])
        rows.append(dict(id=eid, approach=name, changed=changed, kind="ens", feat="ens", use_aug=True, cfg={},
                         members=members, weights=w, params=" + ".join(str(by_id[m]["params"]) for m in members),
                         ms_per_window=round(sum(by_id[m]["ms_per_window"] for m in members), 2), train_s=0, **res))
        print_row(rows[-1])
    return rows, oof


def print_row(r):
    print(f"{r['id']:4s} {r['approach'][:55]:55s} acc={r['acc']:.3f} auc={r['auc']:.3f} EER={r['eer']:.3f}  "
          f"EER(uz/en/ru)={r['eer_focus']:.3f}  EER(real mic)={r['eer_mic']:.3f}", flush=True)


def select(rows, tol):
    """Lowest uz/en/ru EER wins; a model within `tol` of it that is clearly faster (at least 20%) is preferred.
    (Without the 20% a 1 ms timer difference between two equally slow ensembles would decide.)"""
    cand = [r for r in rows if r["feat"] != "majority" and not np.isnan(r["eer_focus"])]
    top = min(cand, key=lambda r: r["eer_focus"])
    fast = [r for r in cand if r["eer_focus"] <= top["eer_focus"] + tol and r["ms_per_window"] <= 0.8 * top["ms_per_window"]]
    pick = min(fast, key=lambda r: (r["ms_per_window"], r["eer_focus"])) if fast else top
    why = (f"lowest EER on uz/en/ru = {top['eer_focus']:.3f}" if pick is top else
           f"uz/en/ru EER {pick['eer_focus']:.3f} is within {tol} of the best ({top['eer_focus']:.3f}) "
           f"and the model is at least 20% faster")
    return pick, why


# ------------------------------------------------------------------ results and final model
def write_results(rows, oof, best, why, D, k, tol):
    os.makedirs(RESULTS, exist_ok=True)
    keys = ["id", "approach", "changed", "acc", "f1", "auc", "eer", "eer_std", "eer_focus", "eer_top", "eer_mic",
            "params", "ms_per_window", "train_s"]
    with open(os.path.join(RESULTS, "experiments.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    yb, pb, rb = oof[best["id"]]
    cm = confusion_matrix(yb, (pb >= 0.5).astype(int), labels=[0, 1])
    md = ["# Experiments", "", f"{k}-fold cross-validation grouped by speaker / TTS voice / sentence; metrics per recording "
          "(clean + augmented versions). EER = equal error rate (lower is better), the standard anti-spoofing metric. "
          "*Real mic* = the team's own laptop-microphone recordings (live speech and AI played from a phone), original versions only. "
          "*ms / 2 s window* = one window through the model on the GPU in half precision, a frozen encoder included "
          "(classical models: CPU); differences of about 1 ms are measurement noise.",
          "", "| # | Approach | What changed | Accuracy | F1 (AI) | ROC-AUC | EER | **EER uz/en/ru** | EER real mic | Params | ms / 2 s window | Selected |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['id']} | {r['approach']} | {r['changed']} | {r['acc']:.3f} | {r['f1']:.3f} | {r['auc']:.3f} | "
                  f"{r['eer']:.3f} ± {r['eer_std']:.3f} | {r['eer_focus']:.3f} | {r['eer_mic']:.3f} | {r['params']} | "
                  f"{r['ms_per_window']} | {'✔' if r is best else ''} |")
    md += ["", f"**Selected: {best['id']} – {best['approach']}** — {why} (AUC {best['auc']:.3f}).",
           f"Rule: lowest EER on uz/en/ru; a model within {tol} of the best that is at least 20% faster is preferred.",
           "", "Confusion matrix of the selected model (out-of-fold, rows = true, cols = predicted):", "",
           "| | pred Human | pred AI |", "|---|---|---|",
           f"| true Human | {cm[0, 0]} | {cm[0, 1]} |", f"| true AI | {cm[1, 0]} | {cm[1, 1]} |", "", "![ROC](roc_best.png)"]
    md += breakdown(yb, pb, rb, D)
    with open(os.path.join(RESULTS, "experiments.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(5, 5))
    for r in rows:
        if r["feat"] != "majority":
            fpr, tpr, _ = roc_curve(*oof[r["id"]][:2])
            plt.plot(fpr, tpr, lw=2.5 if r is best else 1, label=f"{r['id']} AUC={r['auc']:.2f}")
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("False positive rate (human called AI)")
    plt.ylabel("True positive rate (AI caught)")
    plt.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS, "roc_best.png"), dpi=110)


def breakdown(yb, pb, rb, D):
    """Accuracy of the selected model per attack type and per language (also for the app: breakdown.json)."""
    uniq, first = np.unique(D.rec, return_index=True)
    pos = np.searchsorted(uniq, rb)
    r_att, r_lang, pred = D.attack[first][pos], D.lang[first][pos], (pb >= 0.5).astype(int)
    out = {"attack": [], "lang": []}
    md = ["", "## Selected model: detection per attack type", "", "| Type | Recordings | Correct |", "|---|---|---|"]
    for att in sorted(set(r_att), key=lambda x: (x != "human", x)):
        m = r_att == att
        acc = float((pred[m] == yb[m]).mean())
        out["attack"].append({"key": str(att), "name": ATTACK_NAMES.get(att, att), "n": int(m.sum()), "acc": acc})
        md.append(f"| {ATTACK_NAMES.get(att, att)} | {int(m.sum())} | {acc:.1%} |")
    md += ["", "## Selected model: accuracy per language", "", "| Language | Recordings | Human correct | AI caught |",
           "|---|---|---|---|"]
    for lg in sorted(set(r_lang)):
        m = r_lang == lg
        h, a = m & (yb == 0), m & (yb == 1)
        hum = float((pred[h] == 0).mean()) if h.any() else None
        ai = float((pred[a] == 1).mean()) if a.any() else None
        out["lang"].append({"key": str(lg), "n": int(m.sum()), "human_acc": hum, "ai_acc": ai})
        md.append(f"| {lg} | {int(m.sum())} | " + " | ".join("–" if v is None else f"{v:.1%}" for v in (hum, ai)) + " |")
    with open(os.path.join(RESULTS, "breakdown.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    return md


def train_final(best, rows, D, feats, epochs, k):
    """Retrain the selected model (every member of an ensemble) on ALL data and save it for the app.
    All members are trained BEFORE the old model is removed: a crash midway leaves the working model in place."""
    by_id = {r["id"]: r for r in rows}
    exps = {e[0]: e for e in EXPERIMENTS}
    trained = []
    for mid in best.get("members") or [best["id"]]:
        idx = np.arange(len(D.y)) if by_id[mid]["use_aug"] else np.where(D.aug == 0)[0]
        trained.append((exps[mid], fit_model(exps[mid], D, feats, idx, epochs)))
    os.makedirs(MODELS, exist_ok=True)
    for old in os.listdir(MODELS):
        if old.startswith("voxcheck_model"):
            os.remove(os.path.join(MODELS, old))
    files = []
    for i, (exp, model) in enumerate(trained):
        if exp[2] == "sk":
            import joblib
            files.append(f"voxcheck_model_{i}.joblib")
            joblib.dump(model, os.path.join(MODELS, files[-1]))
        else:
            files.append(f"voxcheck_model_{i}_{exp[3]}.pt")
            save_checkpoint(os.path.join(MODELS, files[-1]), model, exp[3])
        print("Saved -> models/" + files[-1], flush=True)
    agg = "top" if best["eer_top"] < best["eer"] else "mean"
    meta = {key: best[key] for key in ("id", "approach", "kind", "feat", "acc", "f1", "auc", "eer", "eer_focus", "eer_top")}
    meta.update(file=",".join(files), weights=best.get("weights"), agg=agg, folds=k, trained_on_windows=len(D.y),
                n_files=int(len(np.unique(D.file_id))), trained_at=time.strftime("%Y-%m-%d %H:%M"))
    with open(os.path.join(MODELS, "model_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"window aggregation: {agg}  (EER mean={best['eer']:.3f}, top-half={best['eer_top']:.3f})")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Cyrillic text: never crash on a cp1251 console
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20, help="20 beat 12 for our CNN (out-of-fold EER 0.096 -> 0.090)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--tol", type=float, default=0.005, help="EER difference that still counts as equal")
    ap.add_argument("--quick", action="store_true", help="5%% of the data, 1 epoch, nothing saved")
    a = ap.parse_args()
    D, feats = Data(a.quick), FeatureStore(PROC)
    epochs = 1 if a.quick else a.epochs
    y, g = D.y[D.rows], D.group[D.rows]
    k = max(2, min(a.folds, *(len(np.unique(g[y == c])) for c in (0, 1))))
    folds = [(D.rows[tr], D.rows[te]) for tr, te in
             StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=42).split(D.hc[D.rows], y, g)]
    print(f"windows={len(D.rows)}  files={len(np.unique(D.file_id[D.rows]))}  human={int((y == 0).sum())}  "
          f"ai={int((y == 1).sum())}  device={DEV}  {k}-fold grouped cross-validation\n")
    rows, oof = cross_validate(D, feats, folds, epochs, resume=not a.quick)
    best, why = select(rows, a.tol)
    print(f"\nSelected: {best['id']} {best['approach']}  ({why})")
    if a.quick:
        print("--quick: nothing saved")
        return
    write_results(rows, oof, best, why, D, k, a.tol)
    print("Retraining selected model on all data ...")
    train_final(best, rows, D, feats, a.epochs, k)


if __name__ == "__main__":
    main()
