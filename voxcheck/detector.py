"""Inference: loads the saved models once (never trains) and scores an audio file.

models/model_meta.json says which model files form the selected model ("file", comma separated for an
ensemble) and how to combine them ("weights", "agg"). Each file holds one network plus the input it needs
(spectrogram or frozen-encoder features). models/playback.pt is the optional "played from a device" detector.

    audio -> 2 s windows -> every member scores every window -> (weighted) average
          -> one score per recording: mean of the windows ("agg": "mean") or of the most AI-like half ("top")
"""
import json
import os
import time

import numpy as np
import torch

from . import audio as A
from .models import ENCODERS, embed, load_checkpoint, load_encoder

MODELS = os.path.join(A.ROOT, "models")


def aggregate(p_win, agg="mean"):
    if agg == "top" and len(p_win) > 1:
        return float(np.mean(np.sort(p_win)[-int(np.ceil(len(p_win) / 2)):]))
    return float(np.mean(p_win))


class Detector:
    def __init__(self, models_dir=MODELS):
        meta_path = os.path.join(models_dir, "model_meta.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError("No trained model. Run: python scripts/prepare_data.py && python train.py")
        with open(meta_path) as f:
            self.meta = json.load(f)
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        self.members = [self._load(os.path.join(models_dir, name.strip())) for name in self.meta["file"].split(",")]
        self.weights = self.meta.get("weights")           # None = plain average
        if self.weights is not None and len(self.weights) != len(self.members):
            raise ValueError("model_meta.json: number of weights does not match the number of model files")
        pb = os.path.join(models_dir, "playback.pt")
        self.playback = self._load(pb) if os.path.exists(pb) else None
        # warm-up: librosa / numba / torch compile on the first call (~7 s) -> at startup, not during the demo
        noise = (np.random.default_rng(0).standard_normal(2 * A.SR) * 0.1).astype(np.float32)
        self._scores(A.windows(noise), {})

    @staticmethod
    def _load(path):
        if path.endswith(".joblib"):                      # classical model on hand-crafted features
            import joblib
            return joblib.load(path), "hc"
        net, feat = load_checkpoint(path)
        if feat in ENCODERS:
            load_encoder(feat)
        return net, feat

    @staticmethod
    def _features(feat, wins, cache):
        """Each input is computed once per request and shared by all models that need it."""
        if feat not in cache:
            if feat in A.SPECTROGRAMS:
                cache[feat] = torch.from_numpy(np.stack([A.SPECTROGRAMS[feat](w) for w in wins])).unsqueeze(1)
            elif feat in ENCODERS:
                cache[feat] = torch.from_numpy(embed(wins, feat).astype(np.float32))
            else:
                cache[feat] = np.stack([A.handcrafted(w) for w in wins])
        return cache[feat]

    @staticmethod
    def _run(model, x):
        if isinstance(model, torch.nn.Module):
            with torch.inference_mode():
                return torch.sigmoid(model(x)).numpy()
        return model.predict_proba(x)[:, 1]

    def _scores(self, wins, cache):
        """-> (AI probability per window, playback probability per window or None)"""
        p = [self._run(m, self._features(feat, wins, cache)) for m, feat in self.members]
        p_ai = np.average(p, axis=0, weights=self.weights)
        pb = self._run(self.playback[0], self._features(self.playback[1], wins, cache)) if self.playback else None
        return p_ai, pb

    def analyze(self, path):
        t0 = time.perf_counter()
        raw = A.load_audio(path)
        wins = A.prepare(raw)                             # ValueError for silence / too short
        p_win, pb = self._scores(wins, {})
        ai = aggregate(p_win, self.meta.get("agg", "mean"))
        margin = abs(ai - 0.5) * 2
        return {
            "prediction": "AI-generated" if ai >= 0.5 else "Human",
            "ai": round(ai * 100, 1),
            "human": round((1 - ai) * 100, 1),
            "confidence": "high" if margin > 0.6 else "medium" if margin > 0.3 else "low",
            "playback": None if pb is None else round(float(np.mean(pb)) * 100, 1),
            "timeline": [round(float(p) * 100, 1) for p in p_win],     # AI % per 2 s window, 1 s step
            "duration_s": round(len(raw) / A.SR, 1),
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "model": self.meta["approach"],
        }
