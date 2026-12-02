"""How does each experiment do on the team's REAL microphone recordings?  (run after train.py)

Uses the out-of-fold scores in results/cv_cache.joblib, so every recording is scored by a model that did not
train on it (or on its speaker). Only the original recordings (no augmented copies) are counted.
Writes results/team_mic.md.
"""
import csv
import os
import sys

import joblib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from train import eer  # noqa: E402


def main():
    c = joblib.load(os.path.join(ROOT, "results", "cv_cache.joblib"))
    man = list(csv.DictReader(open(os.path.join(ROOT, "dataset", "processed", "manifest.csv"), encoding="utf-8")))
    names = [os.path.basename(m["file"]) for m in man]
    team = lambda n: n.startswith(("me-", "human_", "ai_"))
    out = ["# Team microphone recordings (out-of-fold)", "",
           "Real recordings made with this laptop's microphone: team members speaking (live, at different distances) and "
           "AI voices played from a phone into the mic. Original recordings only, no augmented copies. "
           "*Live far* = `me-*__live` clips recorded with `scripts/collect/record_live.py` away from the laptop.", "",
           "| # | Approach | Recordings (human / AI) | EER | Human called human | AI caught | Live far: human |",
           "|---|---|---|---|---|---|---|"]
    for r in c["rows"]:
        if r["id"] not in c["oof"] or r.get("feat") == "majority":
            continue
        y, p, rec = c["oof"][r["id"]]
        fid, aug = rec // 100, rec % 100
        m = np.array([aug_ == 0 and team(names[f]) for f, aug_ in zip(fid, aug)])
        far = m & np.array(["__live" in names[f] for f in fid])
        if m.sum() == 0 or len(set(y[m])) < 2:
            continue
        yy, pp = y[m], p[m]
        out.append(f"| {r['id']} | {r['approach']} | {int((yy == 0).sum())} / {int((yy == 1).sum())} | {eer(yy, pp):.3f} | "
                   f"{np.mean(pp[yy == 0] < .5):.1%} | {np.mean(pp[yy == 1] >= .5):.1%} | "
                   f"{np.mean(p[far] < .5):.1%} |")
    open(os.path.join(ROOT, "results", "team_mic.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
