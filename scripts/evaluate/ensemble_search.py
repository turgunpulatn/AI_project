"""Does a WEIGHTED ensemble beat the plain average?  (run after train.py)

Uses the out-of-fold scores in results/cv_cache.joblib. The weights are chosen on 4 folds and scored on the
5th (nested), so the reported EER is not tuned on its own test data. Writes results/ensemble_search.md.

Usage:  python scripts/evaluate/ensemble_search.py [--members E10 E11 E15 E16]
"""
import argparse
import itertools
import os
import sys

import joblib
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from train import eer  # noqa: E402
from voxcheck.meta import FOCUS_LANGS  # noqa: E402


def grid(n, step):
    """all weight vectors with n entries, multiples of `step`, summing to 1"""
    k = int(round(1 / step))
    for c in itertools.product(range(k + 1), repeat=n - 1):
        if sum(c) <= k:
            yield np.array(list(c) + [k - sum(c)]) / k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", nargs="*")
    ap.add_argument("--step", type=float, default=0.1)
    a = ap.parse_args()
    c = joblib.load(os.path.join(ROOT, "results", "cv_cache.joblib"))
    rows = {r["id"]: r for r in c["rows"]}
    members = a.members or [r["id"] for r in c["rows"] if r["kind"] in ("cnn", "mlp")]
    y0, _, rec0 = c["oof"][members[0]]
    P = []
    for m in members:
        y, p, rec = c["oof"][m]
        assert (rec == rec0).all() and (y == y0).all(), m
        P.append(p)
    P = np.stack(P, 1)

    # recording -> fold / language, recomputed exactly like train.py
    d = np.load(os.path.join(ROOT, "dataset", "processed", "dataset.npz"))
    yw, group, file_, aug, lang = d["y"], d["group"], d["file_id"], d["aug"], d["lang"]
    recw = file_.astype(np.int64) * 100 + aug
    folds = list(StratifiedGroupKFold(n_splits=c["k"], shuffle=True, random_state=42).split(d["hc"], yw, group))
    fold_of = {}
    for i, (_, te) in enumerate(folds):
        for r in np.unique(recw[te]):
            fold_of[r] = i
    uniq, first = np.unique(recw, return_index=True)
    rec_lang = dict(zip(uniq, lang[first]))
    fo = np.array([fold_of[r] for r in rec0])
    focus = np.array([rec_lang[r] in FOCUS_LANGS for r in rec0])

    def fold_eer(w, mask):
        return float(np.mean([eer(y0[(fo == f) & mask], P[(fo == f) & mask] @ w) for f in np.unique(fo[mask])]))

    out = ["# Weighted ensembles", "", "Out-of-fold scores from `results/cv_cache.joblib`. EER on uz/en/ru, mean over folds. "
           "*Nested*: the weights for each fold are chosen on the other folds only.", "",
           "| Members | Plain average | Best weights (all folds, optimistic) | **Nested weighted** | Weights picked per fold |",
           "|---|---|---|---|---|"]
    combos = [list(s) for n in range(2, len(members) + 1) for s in itertools.combinations(range(len(members)), n)]
    best = None
    for idx in combos:
        sub = P[:, idx]
        ws = list(grid(len(idx), a.step))
        plain = float(np.mean([eer(y0[(fo == f) & focus], sub[(fo == f) & focus].mean(1)) for f in np.unique(fo)]))
        # optimistic: weights tuned on everything
        def score(w, mask_fn):
            return np.mean([eer(y0[(fo == f) & focus], sub[(fo == f) & focus] @ w) for f in mask_fn])
        allf = np.unique(fo)
        opt = min(ws, key=lambda w: score(w, allf))
        nested, picked = [], []
        for f in allf:
            w_f = min(ws, key=lambda w: score(w, [g for g in allf if g != f]))
            picked.append(w_f)
            nested.append(eer(y0[(fo == f) & focus], sub[(fo == f) & focus] @ w_f))
        nested = float(np.mean(nested))
        name = " + ".join(members[i] for i in idx)
        wtxt = "; ".join("/".join(f"{x:.1f}" for x in w) for w in picked)
        out.append(f"| {name} | {plain:.4f} | {score(opt, allf):.4f} ({'/'.join(f'{x:.1f}' for x in opt)}) | **{nested:.4f}** | {wtxt} |")
        print(out[-1], flush=True)
        if best is None or nested < best[0]:
            best = (nested, name, opt, plain)
    out += ["", f"Best nested: **{best[1]}**, EER {best[0]:.4f} (plain average of the same members {best[3]:.4f}), "
                f"weights fitted on all folds: {'/'.join(f'{x:.1f}' for x in best[2])}."]
    open(os.path.join(ROOT, "results", "ensemble_search.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    print(out[-1])


if __name__ == "__main__":
    main()
