"""Experiments + model selection + final training.

Every approach is evaluated with the SAME grouped cross-validation folds
(a speaker / TTS voice is never in train and test at once) and the SAME metrics,
computed per recording (window probabilities averaged, exactly like the web app).

Outputs
  results/experiments.csv / experiments.md   comparison table (for the slides)
  results/roc_best.png                        ROC of the selected model
  models/voxcheck_model.pt|.joblib            final model, retrained on all data
  models/model_meta.json                      what was selected and why

Usage:  python train.py              (all experiments)
        python train.py --epochs 8   (faster)
"""
import argparse
import csv
import json
import os
import time

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from voxcheck.model import VoxCNN, spec_augment, count_params
from voxcheck.sk_models import FastSVM

ROOT = os.path.dirname(os.path.abspath(__file__))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))


# ------------------------------------------------------------------ metrics
def eer(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2)


def metrics(y, p):
    pred = (p >= 0.5).astype(int)
    two = len(set(y)) == 2
    return dict(acc=accuracy_score(y, pred), f1=f1_score(y, pred, zero_division=0),
                auc=roc_auc_score(y, p) if two else np.nan, eer=eer(y, p) if two else np.nan)


def per_recording(p_win, rec_ids, y_win, agg="mean"):
    """window probabilities -> one score per recording (file x aug version).
    agg="mean": plain average;  agg="top": average of the most AI-like half of the windows
    (a few clearly fake seconds are not diluted by the rest - what a fraud detector wants)."""
    _, inv = np.unique(rec_ids, return_inverse=True)
    n = np.bincount(inv)
    y = (np.bincount(inv, weights=y_win) / n).round().astype(int)
    if agg == "mean":
        return y, np.bincount(inv, weights=p_win) / n
    order = np.lexsort((-p_win, inv))                    # group by recording, highest p first
    inv_s, p_s = inv[order], p_win[order]
    start = np.r_[0, np.cumsum(n)[:-1]]
    rank = np.arange(len(p_s)) - start[inv_s]
    keep = rank < np.ceil(n[inv_s] / 2)
    return y, np.bincount(inv_s[keep], weights=p_s[keep]) / np.bincount(inv_s[keep])


# ------------------------------------------------------------------ models
def sk_model(name):
    if name == "majority":
        return DummyClassifier(strategy="prior")
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"))
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=0)
    if name == "svm":
        return FastSVM(C=3.0)
    raise ValueError(name)


BS = 128 if DEV == "cuda" else 64
AMP = DEV == "cuda"


torch.backends.cudnn.benchmark = DEV == "cuda"


def to_source(mel):
    """Put the whole float16 feature array on the GPU once if it fits (fast batch sampling);
    otherwise load it into RAM as a CPU tensor (never sample batches from a memory-mapped file:
    random reads from disk made one fold take 8 hours)."""
    if DEV == "cuda":
        free, _ = torch.cuda.mem_get_info()
        if mel.size * 2 < free * 0.6:
            return torch.from_numpy(np.ascontiguousarray(mel)).to(DEV)
    return torch.from_numpy(np.array(mel))


class Specs:
    """Spectrogram sources by name ("mel" / "lin"). Only ONE is kept on the GPU at a time: both together
    (2 x 2.8 GB) do not fit next to the WavLM features on an 8 GB card."""

    def __init__(self, arrays):
        self.arrays, self.name, self.t = arrays, None, None

    def get(self, name):
        if name != self.name:
            self.t = None
            if DEV == "cuda":
                torch.cuda.empty_cache()
            self.t, self.name = to_source(self.arrays[name]), name
            print(f"  {name} spectrograms on: {self.t.device}", flush=True)
        return self.t


class Embs:
    """Frozen-encoder features by name (voxcheck/ssl.py ENCODERS: wavlm / xlsr / wavlml), one on the GPU at a time."""

    def __init__(self, proc):
        from voxcheck import ssl
        self.paths = {e: os.path.join(proc, f"{e}.npy") for e in ssl.ENCODERS}
        self.name, self.t = None, None

    def has(self, name):
        return os.path.exists(self.paths.get(name, ""))

    def get(self, name):
        if name != self.name:
            self.t = None
            if DEV == "cuda":
                torch.cuda.empty_cache()
            self.t, self.name = to_source(np.load(self.paths[name])), name
            print(f"  {name} features {tuple(self.t.shape)} on: {self.t.device}", flush=True)
        return self.t


def train_cnn(X, y, cfg, epochs, seed=0, rows=None):
    """X: numpy array or tensor from to_source(); rows: which rows of X to train on (y is already rows-aligned)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if not torch.is_tensor(X):
        X = to_source(X)
    rows_t = torch.as_tensor(np.arange(len(y)) if rows is None else rows, device=X.device)
    model = VoxCNN(channels=cfg["channels"], dropout=0.3).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=1e-3)
    steps = epochs * int(np.ceil(len(y) / BS))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.get("lr", 1e-3), total_steps=max(steps, 1))
    pos_w = torch.tensor((y == 0).sum() / max((y == 1).sum(), 1), dtype=torch.float32, device=DEV)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    yt = torch.from_numpy(y.astype(np.float32)).to(DEV)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(yt), device=DEV)
        for i in range(0, len(perm), BS):
            idx = perm[i:i + BS]
            xb = X[rows_t[idx.to(rows_t.device)]].to(DEV, non_blocking=True).float().unsqueeze(1)
            if cfg.get("specaug"):
                xb = spec_augment(xb)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=AMP):
                loss = loss_fn(model(xb).float(), yt[idx])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
    return model.eval()


@torch.no_grad()
def predict_cnn(model, X, rows=None):
    out = []
    rows = np.arange(len(X)) if rows is None else np.asarray(rows)
    for i in range(0, len(rows), 1024):
        r = rows[i:i + 1024]
        if torch.is_tensor(X):
            xb = X[torch.as_tensor(r, device=X.device)].to(DEV).float().unsqueeze(1)
        else:
            xb = torch.from_numpy(np.ascontiguousarray(X[r])).to(DEV).float().unsqueeze(1)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=AMP):
            out.append(torch.sigmoid(model(xb).float()).cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def train_mlp(E, y, epochs, rows, seed=0):
    """E: tensor (N, dim) float16 (GPU if it fits); rows: training rows."""
    from voxcheck.model import VoxMLP
    torch.manual_seed(seed)
    rows_t = torch.as_tensor(rows, device=E.device)
    sub = E[rows_t[torch.randperm(len(rows_t), device=E.device)[:20000]]].float()
    model = VoxMLP(E.shape[1]).to(DEV)
    model.mu.copy_(sub.mean(0).to(DEV)); model.sd.copy_(sub.std(0).clamp_min(1e-3).to(DEV))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    bs = 256
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=epochs * int(np.ceil(len(rows) / bs)))
    pos_w = torch.tensor((y == 0).sum() / max((y == 1).sum(), 1), dtype=torch.float32, device=DEV)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    yt = torch.from_numpy(y.astype(np.float32)).to(DEV)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(yt), device=DEV)
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            xb = E[rows_t[idx.to(rows_t.device)]].to(DEV).float()
            xb = xb + 0.05 * torch.randn_like(xb) * model.sd          # light feature noise
            loss = loss_fn(model(xb), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    return model.eval()


@torch.no_grad()
def predict_mlp(model, E, rows):
    out = []
    for i in range(0, len(rows), 4096):
        r = torch.as_tensor(rows[i:i + 4096], device=E.device)
        out.append(torch.sigmoid(model(E[r].to(DEV).float())).cpu().numpy())
    return np.concatenate(out) if out else np.array([])


EXPERIMENTS = [
    # id, name, kind, features, train on augmented copies?, config, what changed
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
    ("E16", "WavLM-Large (pretrained, frozen) + own MLP", "mlp", "wavlml", True, {},
     "3x bigger WavLM"),
    ("E13", "VoxCNN-wide (own) on linear-frequency spectrogram + aug", "cnn", "lin", True,
     {"channels": (32, 64, 128, 256), "specaug": True}, "linear bands keep high-frequency TTS/vocoder artefacts (LFCC front-end)"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--only", nargs="*", help="run only these experiment ids, e.g. E2 E8")
    ap.add_argument("--tol", type=float, default=0.005, help="EER tolerance for preferring a faster model")
    ap.add_argument("--focus-weight", type=int, default=1,
                    help="oversample the focus languages (uz, en, ru) this many times in every training fold")
    ap.add_argument("--reselect", action="store_true",
                    help="skip cross-validation; reuse results/cv_cache.joblib and only redo selection + final model")
    a = ap.parse_args()

    proc = os.path.join(ROOT, "dataset", "processed")
    d = np.load(os.path.join(proc, "dataset.npz"))
    hc, y, group, file_, aug = d["hc"], d["y"], d["group"], d["file_id"], d["aug"]
    lang, attack = d["lang"], d["attack"]
    mel = np.load(os.path.join(proc, "mel.npy"), mmap_mode="r")   # memory-mapped: no extra RAM copy
    rec = file_.astype(np.int64) * 100 + aug
    lin_path = os.path.join(proc, "lin.npy")
    lin = np.load(lin_path, mmap_mode="r") if os.path.exists(lin_path) else None
    specs = Specs({"mel": mel, "lin": lin})
    embs = Embs(proc)
    if a.reselect:
        c = joblib.load(os.path.join(ROOT, "results", "cv_cache.joblib"))
        if not any(r["id"] == "E20" for r in c["rows"]):          # cache from before E20 existed
            w_row = weighted_ensemble(c["rows"], c["oof"], c["k"], y, group, hc, rec, lang)
            if w_row:
                c["rows"].append(w_row)
                print(f"E20 {w_row['approach']}  EER={w_row['eer']:.3f}  EER(uz/en/ru)={w_row['eer_focus']:.3f}  (nested)")
                joblib.dump(c, os.path.join(ROOT, "results", "cv_cache.joblib"))
        return finish(c["rows"], c["oof"], c["k"], a, data=(mel, hc, y, aug, file_, rec, lang, attack), srcs=specs,
                      embs=embs)
    print(f"windows={len(y)}  files={len(np.unique(file_))}  human={int((y == 0).sum())}  ai={int((y == 1).sum())}"
          f"  device={DEV}")

    g_per_class = [len(np.unique(group[y == c])) for c in (0, 1)]
    split_groups = group
    if min(g_per_class) < 2:
        print("!! fewer than 2 speakers/voices in a class -> falling back to per-file splitting "
              "(scores will be optimistic; collect more speakers)")
        split_groups = file_.astype(str)
        g_per_class = [len(np.unique(file_[y == c])) for c in (0, 1)]
    k = max(2, min(a.folds, min(g_per_class)))
    folds = list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=42).split(hc, y, split_groups))
    print(f"{k}-fold grouped cross-validation\n")
    from voxcheck.meta import FOCUS_LANGS
    uniq_rec, first_idx = np.unique(rec, return_index=True)
    rec_lang = lang[first_idx]

    def focus_eer(fold_preds):
        """mean EER over folds, using only recordings in the focus languages (uz / en / ru)"""
        out = []
        for p_, (_, te_) in zip(fold_preds, folds):
            yr_, pr_ = per_recording(p_, rec[te_], y[te_])
            lg = rec_lang[np.searchsorted(uniq_rec, np.unique(rec[te_]))]
            m_ = np.isin(lg, list(FOCUS_LANGS))
            if m_.any() and len(set(yr_[m_])) == 2:
                out.append(metrics(yr_[m_], pr_[m_])["eer"])
        return float(np.mean(out)) if out else float("nan")

    focus_rows = np.isin(lang, list(FOCUS_LANGS))

    rows, oof, fold_p = [], {}, {}
    for eid, name, kind, feat, use_aug, cfg, changed in EXPERIMENTS:
        if a.only and eid not in a.only:
            continue
        if kind == "mlp" and not embs.has(feat):
            print(f"{eid} skipped (no dataset/processed/{feat}.npy)")
            continue
        if feat == "lin" and lin is None:
            print(f"{eid} skipped (no dataset/processed/lin.npy)")
            continue
        spec_src = None                                   # drop the old reference so Specs can free GPU memory
        spec_src = specs.get(feat) if kind == "cnn" else None
        emb_src = embs.get(feat) if kind == "mlp" else None
        t0 = time.time()
        fold_m, ys, ps, fps, rs = [], [], [], [], []
        for tr, te in folds:
            if not use_aug:
                tr = tr[aug[tr] == 0]
            if a.focus_weight > 1:
                tr = np.concatenate([tr] + [tr[focus_rows[tr]]] * (a.focus_weight - 1))
            if kind == "sk":
                m = sk_model(feat).fit(hc[tr], y[tr])
                p = m.predict_proba(hc[te])[:, 1]
            elif kind == "mlp":
                m = train_mlp(emb_src, y[tr], a.epochs, rows=tr)
                p = predict_mlp(m, emb_src, rows=te)
            else:
                m = train_cnn(spec_src, y[tr], cfg, a.epochs, rows=tr)
                p = predict_cnn(m, spec_src, rows=te)
            fps.append(p)
            yr, pr = per_recording(p, rec[te], y[te])
            fold_m.append(metrics(yr, pr))
            ys.append(yr); ps.append(pr); rs.append(np.unique(rec[te]))
        fold_p[eid] = fps
        eer_top = float(np.nanmean([metrics(*per_recording(p_, rec[te_], y[te_], "top"))["eer"]
                                    for p_, (_, te_) in zip(fps, folds)]))
        res = {k_: float(np.nanmean([f[k_] for f in fold_m])) for k_ in fold_m[0]}
        res_std = {k_: float(np.nanstd([f[k_] for f in fold_m])) for k_ in fold_m[0]}
        eer_focus = focus_eer(fps)
        oof[eid] = (np.concatenate(ys), np.concatenate(ps), np.concatenate(rs))

        # inference speed + size on one window
        if kind == "sk":
            ms_list = []
            for _ in range(5):
                t = time.perf_counter(); m.predict_proba(hc[:1]); ms_list.append((time.perf_counter() - t) * 1000)
            ms = float(np.median(ms_list)); params = "-"
        elif kind == "mlp":
            big = {"wavlm": ("94M", 25.0), "xlsr": ("300M", 70.0), "wavlml": ("316M", 70.0)}[feat]   # encoder on GPU dominates
            ms, params = big[1], f"{big[0]} frozen + {sum(p_.numel() for p_ in m.parameters()) / 1e3:.0f}k"
        else:
            ms_list = []
            with torch.no_grad():
                xb = torch.from_numpy(mel[:1]).float().unsqueeze(1).to(DEV)
                for _ in range(5):
                    t = time.perf_counter(); m(xb); ms_list.append((time.perf_counter() - t) * 1000)
            ms = float(np.median(ms_list)); params = f"{count_params(m) / 1e3:.0f}k"
        row = dict(id=eid, approach=name, changed=changed, acc=res["acc"], f1=res["f1"], auc=res["auc"],
                   eer=res["eer"], eer_std=res_std["eer"], params=params, ms_per_window=round(ms, 2),
                   train_s=round(time.time() - t0, 1), kind=kind, feat=feat, use_aug=use_aug, cfg=cfg,
                   eer_top=eer_top, eer_focus=eer_focus)
        rows.append(row)
        print(f"{eid} {name:38s} acc={res['acc']:.3f} f1={res['f1']:.3f} auc={res['auc']:.3f} "
              f"EER={res['eer']:.3f}±{res_std['eer']:.3f}  EER(uz/en/ru)={eer_focus:.3f}  "
              f"EER(top-half)={eer_top:.3f}  ({row['train_s']}s)", flush=True)

    spec_src = None
    # ---------------- ensembles = mean probability of the members (no extra training)
    best_of = lambda kind: min((r for r in rows if r["kind"] == kind and r["feat"] != "majority"
                                and not np.isnan(r["eer"])), key=lambda r: r["eer"], default=None)

    def ensemble(eid, members, changed):
        fold_m, ys, ps, rs, fps = [], [], [], [], []
        for f_i, (tr, te) in enumerate(folds):
            fps.append(np.mean([fold_p[r_["id"]][f_i] for r_ in members], axis=0))
            yr, pr = per_recording(fps[-1], rec[te], y[te])
            fold_m.append(metrics(yr, pr)); ys.append(yr); ps.append(pr); rs.append(np.unique(rec[te]))
        fold_p[eid] = fps
        res = {k_: float(np.nanmean([f[k_] for f in fold_m])) for k_ in fold_m[0]}
        eer_top = float(np.nanmean([metrics(*per_recording(p_, rec[te_], y[te_], "top"))["eer"]
                                    for p_, (_, te_) in zip(fps, folds)]))
        oof[eid] = (np.concatenate(ys), np.concatenate(ps), np.concatenate(rs))
        eer_focus = focus_eer(fps)
        rows.append(dict(id=eid, approach="Ensemble " + " + ".join(r_["id"] for r_ in members), changed=changed,
                         eer_focus=eer_focus, acc=res["acc"], f1=res["f1"], auc=res["auc"], eer=res["eer"],
                         eer_std=float(np.nanstd([f["eer"] for f in fold_m])), eer_top=eer_top,
                         params=" + ".join(str(r_["params"]) for r_ in members),
                         ms_per_window=round(sum(r_["ms_per_window"] for r_ in members), 2),
                         train_s=0, kind="ens", feat="ens", use_aug=True, cfg={}, members=list(members)))
        r = rows[-1]
        print(f"{eid} {r['approach']:38s} acc={r['acc']:.3f} f1={r['f1']:.3f} auc={r['auc']:.3f} "
              f"EER={r['eer']:.3f}  EER(uz/en/ru)={eer_focus:.3f}  EER(top-half)={eer_top:.3f}")

    sk_r = best_of("sk")
    mlp_r = next((r for r in rows if r["id"] == "E11"), None) or best_of("mlp")   # E12 = CNN + WavLM-Base+, as before
    cnn_r = min((r for r in rows if r["kind"] == "cnn" and r["feat"] == "mel" and not np.isnan(r["eer"])),
                key=lambda r: r["eer"], default=None)            # best mel CNN (keeps E9 / E12 comparable to before)
    lin_r = next((r for r in rows if r["kind"] == "cnn" and r["feat"] == "lin"), None)
    if sk_r and cnn_r:
        ensemble("E9", [sk_r, cnn_r], "average of best classical + best CNN")
    if cnn_r and mlp_r:
        ensemble("E12", [cnn_r, mlp_r], "average of our CNN + WavLM classifier")
    if cnn_r and lin_r and mlp_r:
        ensemble("E14", [cnn_r, lin_r, mlp_r], "average of mel CNN + linear-spectrogram CNN + WavLM classifier")
    new_ssl = [r for r in rows if r["kind"] == "mlp" and r["id"] in ("E15", "E16")]
    for eid, r in zip(("E17", "E18"), new_ssl):
        if cnn_r:
            ensemble(eid, [cnn_r, r], f"average of our CNN + {r['approach'].split(' (')[0]} classifier")
    all_ssl = [r for r in rows if r["kind"] == "mlp"]
    if cnn_r and len(all_ssl) > 1:
        ensemble("E19", [cnn_r] + all_ssl, "average of our CNN + every frozen-encoder classifier")

    w_row = weighted_ensemble(rows, oof, k, y, split_groups, hc, rec, lang)
    if w_row:
        rows.append(w_row)
        print(f"E20 {w_row['approach']:38s} acc={w_row['acc']:.3f} auc={w_row['auc']:.3f} EER={w_row['eer']:.3f}  "
              f"EER(uz/en/ru)={w_row['eer_focus']:.3f}  (nested)")
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    joblib.dump({"rows": rows, "oof": oof, "k": k}, os.path.join(ROOT, "results", "cv_cache.joblib"))
    emb_src = None
    finish(rows, oof, k, a, data=(mel, hc, y, aug, file_, rec, lang, attack), srcs=specs, embs=embs)


def weighted_ensemble(rows, oof, k, y, group, hc, rec, lang, step=0.1):
    """E20: weighted average of the strong models. Weights are a grid search (multiples of `step`), scored NESTED:
    the weights used on each test fold are chosen on the other folds only, so the EER is not tuned on its own test data.
    Works on the out-of-fold recording scores (= window average, as the ensembles use mean aggregation)."""
    import itertools
    from voxcheck.meta import FOCUS_LANGS
    cand = [r for r in rows if r["id"] in ("E10", "E13", "E11", "E15", "E16") and r["id"] in oof]
    if len(cand) < 2:
        return None
    y0, _, rec0 = oof[cand[0]["id"]]
    P = np.stack([oof[r["id"]][1] for r in cand], 1)
    assert all((oof[r["id"]][2] == rec0).all() for r in cand)
    folds = list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=42).split(hc, y, group))
    fold_of = np.empty(len(rec0), int)
    pos = {r_: i for i, r_ in enumerate(rec0)}
    for f, (_, te) in enumerate(folds):
        for r_ in np.unique(rec[te]):
            fold_of[pos[r_]] = f
    uniq, first = np.unique(rec, return_index=True)
    focus = np.isin(lang[first][np.searchsorted(uniq, rec0)], list(FOCUS_LANGS))
    n_steps = int(round(1 / step))
    W = np.array([list(c) + [n_steps - sum(c)] for c in itertools.product(range(n_steps + 1), repeat=len(cand) - 1)
                  if sum(c) <= n_steps], float) / n_steps
    masks = [(fold_of == f) & focus for f in range(k)]
    S = np.array([[eer(y0[m], P[m] @ w) for m in masks] for w in W])          # focus EER per weight vector and fold
    picked = [W[np.argmin(np.delete(S, f, 1).mean(1))] for f in range(k)]
    fold_m, foc = [], []
    for f, w in enumerate(picked):
        m = fold_of == f
        fold_m.append(metrics(y0[m], P[m] @ w))
        foc.append(eer(y0[masks[f]], P[masks[f]] @ w))
    w_all = W[np.argmin(S.mean(1))]
    mem = [(r, float(w)) for r, w in zip(cand, w_all) if w > 0]
    res = {k_: float(np.nanmean([f_[k_] for f_ in fold_m])) for k_ in fold_m[0]}
    p_all = np.empty(len(rec0))
    for f, w in enumerate(picked):
        p_all[fold_of == f] = P[fold_of == f] @ w
    oof["E20"] = (y0, p_all, rec0)
    print("E20 nested weights per fold:", ["/".join(f"{x:.1f}" for x in w) for w in picked])
    return dict(id="E20", approach="Weighted ensemble " + " + ".join(f"{r['id']}×{w:.1f}" for r, w in mem),
                changed="weights chosen on the other folds (nested grid search)", eer_focus=float(np.mean(foc)),
                acc=res["acc"], f1=res["f1"], auc=res["auc"], eer=res["eer"],
                eer_std=float(np.nanstd([f_["eer"] for f_ in fold_m])), eer_top=float("nan"),
                params=" + ".join(str(r["params"]) for r, _ in mem),
                ms_per_window=round(sum(r["ms_per_window"] for r, _ in mem), 2), train_s=0, kind="ens", feat="ens",
                use_aug=True, cfg={}, members=[r for r, _ in mem], weights=[w for _, w in mem])


def _sel_eer(r):
    """selection metric: EER on the focus languages (uz / en / ru) when available, else overall EER"""
    v = r.get("eer_focus")
    return r["eer"] if v is None or np.isnan(v) else v


def select(rows, tol):
    """Lowest mean EER on the focus languages wins; but if a faster/smaller model is within `tol` of it
    (statistically the same), prefer the faster one (Occam's razor)."""
    cand = [r for r in rows if r["feat"] != "majority" and not np.isnan(r["eer"])]
    min_eer = min(_sel_eer(r) for r in cand)
    near = [r for r in cand if _sel_eer(r) <= min_eer + tol]
    return min(near, key=lambda r: (r["ms_per_window"], _sel_eer(r))), min_eer


def breakdown(yb, pb, rb, rec, lang, attack):
    """Accuracy of the selected model per attack type and per language (out-of-fold recordings).
    Also written to results/breakdown.json for the web app."""
    from voxcheck.meta import ATTACK_NAMES
    uniq, first = np.unique(rec, return_index=True)
    pos = np.searchsorted(uniq, rb)
    r_att, r_lang = attack[first][pos], lang[first][pos]
    pred = (pb >= 0.5).astype(int)
    out = {"attack": [], "lang": []}
    md = ["", "## Selected model: detection per attack type", "",
          "| Type | Recordings | Correct |", "|---|---|---|"]
    for att in sorted(set(r_att), key=lambda x: (x != "human", x)):
        m = r_att == att
        acc = float((pred[m] == yb[m]).mean())
        out["attack"].append({"key": str(att), "name": ATTACK_NAMES.get(att, att), "n": int(m.sum()), "acc": acc})
        md.append(f"| {ATTACK_NAMES.get(att, att)} | {int(m.sum())} | {acc:.1%} |")
    md += ["", "## Selected model: accuracy per language", "",
           "| Language | Recordings | Human correct | AI caught |", "|---|---|---|---|"]
    for lg in sorted(set(r_lang)):
        m = r_lang == lg
        h, s_ = m & (yb == 0), m & (yb == 1)
        hc_ = float((pred[h] == 0).mean()) if h.any() else None
        ac_ = float((pred[s_] == 1).mean()) if s_.any() else None
        out["lang"].append({"key": str(lg), "n": int(m.sum()), "human_acc": hc_, "ai_acc": ac_})
        f = lambda v: "–" if v is None else f"{v:.1%}"
        md.append(f"| {lg} | {int(m.sum())} | {f(hc_)} | {f(ac_)} |")
    json.dump(out, open(os.path.join(ROOT, "results", "breakdown.json"), "w"), indent=1)
    return md


def finish(rows, oof, k, a, data, srcs=None, embs=None):
    mel, hc, y, aug, file_, rec, lang, attack = data
    best, min_eer = select(rows, a.tol)
    why = (f"lowest EER on uz/en/ru = {_sel_eer(best):.3f}" if _sel_eer(best) == min_eer else
           f"uz/en/ru EER {_sel_eer(best):.3f} is within {a.tol} of the best ({min_eer:.3f}) and the model is faster/smaller")
    print(f"\nSelected: {best['id']} {best['approach']}  ({why})")
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "experiments.csv"), "w", newline="", encoding="utf-8") as f:
        keys = ["id", "approach", "changed", "acc", "f1", "auc", "eer", "eer_std", "eer_focus", "eer_top", "params",
                "ms_per_window", "train_s"]
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    yb, pb, rb = oof[best["id"]]
    cm = confusion_matrix(yb, (pb >= 0.5).astype(int), labels=[0, 1])
    md = ["# Experiments", "", f"{k}-fold cross-validation grouped by speaker / TTS voice; metrics per recording "
          "(clean + degraded versions). EER = equal error rate (lower is better), the standard anti-spoofing metric.",
          "", "| # | Approach | What changed | Accuracy | F1 (AI) | ROC-AUC | EER | **EER uz/en/ru** | EER (top-half windows) | Params | ms / 2 s window | Selected |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        sel = "✔" if r is best else ""
        md.append(f"| {r['id']} | {r['approach']} | {r['changed']} | {r['acc']:.3f} | {r['f1']:.3f} | "
                  f"{r['auc']:.3f} | {r['eer']:.3f} ± {r['eer_std']:.3f} | {r.get('eer_focus', float('nan')):.3f} | {r.get('eer_top', float('nan')):.3f} | {r['params']} | {r['ms_per_window']} | {sel} |")
    md += ["", f"**Selected: {best['id']} – {best['approach']}** — {why} (AUC {best['auc']:.3f}).",
           f"Rule: lowest EER on the focus languages (uz/en/ru); models within {a.tol} of the best count as equal and "
           "the fastest one wins. Focus languages are oversampled x" + str(getattr(a, "focus_weight", 1)) + " in training.",
           "", "Confusion matrix of the selected model (out-of-fold, rows = true, cols = predicted):", "",
           "| | pred Human | pred AI |", "|---|---|---|",
           f"| true Human | {cm[0, 0]} | {cm[0, 1]} |", f"| true AI | {cm[1, 0]} | {cm[1, 1]} |", "",
           "![ROC](roc_best.png)"]
    md += breakdown(yb, pb, rb, rec, lang, attack)
    open(os.path.join(ROOT, "results", "experiments.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(5, 5))
    for r in rows:
        if r["feat"] == "majority":
            continue
        fpr, tpr, _ = roc_curve(*oof[r["id"]][:2])
        plt.plot(fpr, tpr, lw=2.5 if r is best else 1, label=f"{r['id']} AUC={r['auc']:.2f}")
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("False positive rate (human called AI)"); plt.ylabel("True positive rate (AI caught)")
    plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig(os.path.join(ROOT, "results", "roc_best.png"), dpi=110)

    # ---------------- final model on ALL data
    print("Retraining selected model on all data ...")
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    for old in os.listdir(os.path.join(ROOT, "models")):
        if old.startswith("voxcheck_model"):
            os.remove(os.path.join(ROOT, "models", old))

    def fit_save(r, suffix=""):
        idx = np.arange(len(y)) if r["use_aug"] else np.where(aug == 0)[0]
        if r["kind"] == "sk":
            m = sk_model(r["feat"]).fit(hc[idx], y[idx])
            path = os.path.join(ROOT, "models", f"voxcheck_model{suffix}.joblib")
            joblib.dump(m, path)
        elif r["kind"] == "mlp":
            from voxcheck import ssl
            enc = r["feat"]
            m = train_mlp(embs.get(enc), y[idx], a.epochs, rows=idx)
            path = os.path.join(ROOT, "models", f"voxcheck_model{suffix}_{enc}.pt")
            torch.save({"kind": "mlp", "feat": enc, "dim": ssl.dim(enc), "ssl": ssl.ENCODERS[enc][0],
                        "layers": list(ssl.ENCODERS[enc][1]), "state_dict": m.cpu().state_dict()}, path)
        else:
            m = train_cnn(srcs.get(r["feat"]), y[idx], r["cfg"], a.epochs, rows=idx)
            path = os.path.join(ROOT, "models", f"voxcheck_model{suffix}.pt")
            torch.save({"state_dict": m.cpu().state_dict(), "channels": list(r["cfg"]["channels"]), "feat": r["feat"]}, path)
        print(f"Saved -> {path}")
        return os.path.basename(path), int(len(idx))

    if best["kind"] == "ens":
        files = [fit_save(m_, f"_{i}")[0] for i, m_ in enumerate(best["members"])]
        path, n_idx = ",".join(files), len(y)
    else:
        path, n_idx = fit_save(best)
    meta = {k_: best[k_] for k_ in ("id", "approach", "kind", "feat", "acc", "f1", "auc", "eer")}
    agg = "top" if best.get("eer_top", 1) < best["eer"] else "mean"
    print(f"window aggregation: {agg}  (EER mean={best['eer']:.3f}, top-half={best.get('eer_top', float('nan')):.3f})")
    meta.update(file=path, trained_on_windows=n_idx, folds=k, agg=agg, eer_top=best.get("eer_top"),
                eer_focus=best.get("eer_focus"), weights=best.get("weights"),
                n_files=int(len(np.unique(file_))), trained_at=time.strftime("%Y-%m-%d %H:%M"))
    json.dump(meta, open(os.path.join(ROOT, "models", "model_meta.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
