"""Inference: loads the saved models once (never trains) and scores an audio file.

models/model_meta.json says which model files form the selected model ("file", comma separated for an
ensemble) and how to combine them ("weights", "agg"). Each file holds one network plus the input it needs
(spectrogram, frozen-encoder features, or the raw audio for the fine-tuned XLS-R).
models/playback.pt is the optional "played from a device" detector.

    uploaded file:     audio -> 2 s windows -> every member scores every window -> (weighted) average
                       -> one score per recording: mean of the windows ("agg": "mean") or of the most AI-like half ("top")
    microphone input:  AI only if the playback detector says "played from a device" (threshold calibrated on real
                       microphone recordings: models/playback_meta.json, train_playback.py) AND the voice score above
                       says AI; score = the smaller of the two. A real person's video played from a phone is played,
                       but not AI.
"""
import json
import os
import time

import numpy as np
import torch

from . import audio as A
from .models import ENCODERS, embed, load_checkpoint, load_encoder

MODELS = os.path.join(A.ROOT, "models")


def calibrated(p, threshold):
    """Rescale a score so that the decision threshold becomes 50% (0 -> 0, threshold -> 0.5, 1 -> 1)."""
    p = np.asarray(p, float)
    return np.where(p < threshold, 0.5 * p / threshold, 0.5 + 0.5 * (p - threshold) / (1 - threshold))


def aggregate(p_win, agg="mean"):
    if agg == "top" and len(p_win) > 1:
        return float(np.mean(np.sort(p_win)[-int(np.ceil(len(p_win) / 2)):]))
    return float(np.mean(p_win))


class Detector:
    def __init__(self, models_dir=MODELS):
        meta_path = os.path.join(models_dir, "model_meta.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError("No trained model. Run: python scripts/prepare_data.py && python scripts/train.py")
        with open(meta_path) as f:
            self.meta = json.load(f)
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        self.members = [self._load(os.path.join(models_dir, name.strip())) for name in self.meta["file"].split(",")]
        self.weights = self.meta.get("weights")           # None = plain average
        if self.weights is not None and len(self.weights) != len(self.members):
            raise ValueError("model_meta.json: number of weights does not match the number of model files")
        pb = os.path.join(models_dir, "playback.pt")
        self.playback = self._load(pb) if os.path.exists(pb) else None
        pb_meta = os.path.join(models_dir, "playback_meta.json")
        self.mic_threshold = json.load(open(pb_meta)).get("mic_threshold") if self.playback and os.path.exists(pb_meta) else None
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
            elif feat == "wav":                           # fine-tuned XLS-R: the raw windows
                cache[feat] = torch.from_numpy(np.stack(wins).astype(np.float32))
            elif feat in ENCODERS:
                cache[feat] = torch.from_numpy(embed(wins, feat).astype(np.float32))
            else:
                cache[feat] = np.stack([A.handcrafted(w) for w in wins])
        return cache[feat]

    @staticmethod
    def _run(model, x):
        if isinstance(model, torch.nn.Module):
            with torch.inference_mode():
                return torch.cat([torch.sigmoid(model(x[i:i + 64]).float()).cpu() for i in range(0, len(x), 64)]).numpy()
        return model.predict_proba(x)[:, 1]

    def _scores(self, wins, cache):
        """-> (AI probability per window, playback probability per window or None)"""
        p = [self._run(m, self._features(feat, wins, cache)) for m, feat in self.members]
        p_ai = np.average(p, axis=0, weights=self.weights)
        pb = self._run(self.playback[0], self._features(self.playback[1], wins, cache)) if self.playback else None
        return p_ai, pb

    def analyze(self, path, mic=False):
        """mic=True: recorded with the microphone in the app. Then AI = played from a device AND the voice sounds AI
        (score = the smaller of the two). A recorded human (e.g. a video played from a phone) is played, but not AI."""
        t0 = time.perf_counter()
        raw = A.load_audio(path)
        wins = A.prepare(raw)                             # ValueError for silence / too short
        p_voice, pb = self._scores(wins, {})
        voice = aggregate(p_voice, self.meta.get("agg", "mean"))
        by_playback = mic and pb is not None and self.mic_threshold is not None
        played = float(calibrated(np.mean(pb), self.mic_threshold)) if by_playback else None
        p_win = np.minimum(calibrated(pb, self.mic_threshold), p_voice) if by_playback else p_voice
        ai = min(played, voice) if by_playback else voice
        margin = abs(ai - 0.5) * 2
        return {
            "prediction": "AI-generated" if ai >= 0.5 else "Human",
            "ai": round(ai * 100, 1),
            "human": round((1 - ai) * 100, 1),
            "confidence": "high" if margin > 0.6 else "medium" if margin > 0.3 else "low",
            "playback": None if pb is None else round(float(np.mean(pb)) * 100, 1),
            "timeline": [round(float(p) * 100, 1) for p in p_win],     # AI % per 2 s window, 1 s step
            "decided_by": "playback" if by_playback else "voice",
            "played": None if played is None else round(played * 100, 1),  # microphone: % played from a device (50 = threshold)
            "voice_ai": round(voice * 100, 1),                           # the voice model alone
            "duration_s": round(len(raw) / A.SR, 1),
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "model": self.meta["approach"],
        }
