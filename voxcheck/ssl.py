"""Self-supervised speech encoders - REUSED, pretrained, FROZEN feature extractors.
Only the small classifiers on top are trained by the team (see train.py, E11 / E15 / E16).

  wavlm  : microsoft/wavlm-base-plus      (MIT, 94M,  English-only pretraining)
  xlsr   : facebook/wav2vec2-xls-r-300m   (Apache-2.0, 300M, 128 languages incl. Uzbek and Russian)
  wavlml : microsoft/wavlm-large          (MIT, 316M, English-only pretraining)

Per 2 s window: mean and standard deviation over time of a few hidden layers.
Lower/middle layers keep acoustic detail (vocoder / replay artefacts), higher layers more phonetic information.
"""
import numpy as np

ENCODERS = {
    "wavlm": ("microsoft/wavlm-base-plus", (4, 8, 12), 768),
    "xlsr": ("facebook/wav2vec2-xls-r-300m", (4, 8, 12, 16), 1024),
    "wavlml": ("microsoft/wavlm-large", (4, 8, 12, 16), 1024),
}

# backward compatible names (WavLM-Base+)
MODEL_ID, LAYERS, _H = ENCODERS["wavlm"]
DIM = 2 * len(LAYERS) * _H

_models = {}
_device = None


def dim(name="wavlm"):
    _, layers, hidden = ENCODERS[name]
    return 2 * len(layers) * hidden


def available():
    import importlib.util
    return importlib.util.find_spec("transformers") is not None


def load(name="wavlm", device=None):
    global _device
    if name not in _models:
        import torch
        from transformers import AutoModel
        _device = _device or device or ("cuda" if torch.cuda.is_available() else "cpu")
        m = AutoModel.from_pretrained(ENCODERS[name][0]).to(_device).eval()
        if _device == "cuda":
            m = m.half()
        _models[name] = m
    return _models[name]


def embed(windows, batch=48, name="wavlm"):
    """windows: (N, 32000) float32 at 16 kHz -> (N, dim(name)) float16"""
    import torch
    m = load(name)
    layers = ENCODERS[name][1]
    if ENCODERS[name][2] > 768:
        batch = min(batch, 24)
    out = []
    for i in range(0, len(windows), batch):
        x = torch.from_numpy(np.ascontiguousarray(windows[i:i + batch], dtype=np.float32))
        x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-5)
        x = x.to(_device, dtype=next(m.parameters()).dtype)
        with torch.inference_mode():
            hs = m(x, output_hidden_states=True).hidden_states
        feats = []
        for layer in layers:
            h = hs[layer].float()
            feats += [h.mean(1), h.std(1)]
        out.append(torch.cat(feats, 1).cpu().numpy().astype(np.float16))
    return np.concatenate(out) if out else np.zeros((0, dim(name)), np.float16)
