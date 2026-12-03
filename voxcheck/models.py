"""The networks.

  VoxCNN   our own convolutional network on a spectrogram, written and trained from scratch
  VoxMLP   our small classifier on top of a frozen pretrained speech encoder
  ENCODERS the reused, pretrained, FROZEN speech encoders (never trained by us):
             wavlm   microsoft/wavlm-base-plus      MIT,        94M params, English pretraining
             xlsr    facebook/wav2vec2-xls-r-300m   Apache-2.0, 300M params, 128 languages incl. Uzbek and Russian
             wavlml  microsoft/wavlm-large          MIT,        316M params, English pretraining
           Per 2 s window we keep the mean and std over time of a few hidden layers: lower layers keep
           acoustic detail (vocoder / replay artefacts), higher layers more phonetic information.
"""
import numpy as np
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """2 x (3x3 conv, batch norm, ReLU), then 2x2 max pooling."""

    def __init__(self, c_in, c_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.MaxPool2d(2))

    def forward(self, x):
        return self.net(x)


class VoxCNN(nn.Module):
    """(batch, 1, 64 bands, 201 frames) -> one logit; sigmoid = probability the voice is AI."""

    def __init__(self, channels=(16, 32, 64, 128), dropout=0.3):
        super().__init__()
        # strided stem halves time and frequency first: ~4x fewer operations
        self.stem = nn.Sequential(nn.Conv2d(1, channels[0], 3, stride=2, padding=1, bias=False),
                                  nn.BatchNorm2d(channels[0]), nn.ReLU(inplace=True))
        self.features = nn.Sequential(*[ConvBlock(a, b) for a, b in zip((channels[0],) + tuple(channels[:-1]), channels)])
        c_in = channels[-1]
        self.head = nn.Sequential(nn.Linear(2 * c_in, 64), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, x):
        h = self.features(self.stem(x)).mean(dim=2)               # average over frequency -> (batch, C, time)
        h = torch.cat([h.mean(-1), h.amax(-1)], dim=1)            # mean + max over time
        return self.head(h).squeeze(1)


class VoxMLP(nn.Module):
    """Classifier on frozen-encoder features. Feature normalisation is stored inside, so the app needs nothing else."""

    def __init__(self, dim, hidden=256, dropout=0.3):
        super().__init__()
        self.register_buffer("mu", torch.zeros(dim))
        self.register_buffer("sd", torch.ones(dim))
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, x):
        return self.net((x - self.mu) / self.sd).squeeze(1)


def spec_augment(x, max_f=8, max_t=20):
    """SpecAugment (training only): hide one random frequency band and one time span per example."""
    B, _, F, T = x.shape
    dev = x.device
    f = torch.randint(0, max_f + 1, (B, 1), device=dev)
    t = torch.randint(0, max_t + 1, (B, 1), device=dev)
    f0 = (torch.rand(B, 1, device=dev) * (F - f + 1)).long()
    t0 = (torch.rand(B, 1, device=dev) * (T - t + 1)).long()
    fr, tr = torch.arange(F, device=dev)[None], torch.arange(T, device=dev)[None]
    fm = (fr >= f0) & (fr < f0 + f)
    tm = (tr >= t0) & (tr < t0 + t)
    return x.masked_fill(fm[:, None, :, None] | tm[:, None, None, :], 0.0)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


# ------------------------------------------------------------------ frozen pretrained encoders
ENCODERS = {  # name: (Hugging Face id, hidden layers used, hidden size)
    "wavlm": ("microsoft/wavlm-base-plus", (4, 8, 12), 768),
    "xlsr": ("facebook/wav2vec2-xls-r-300m", (4, 8, 12, 16), 1024),
    "wavlml": ("microsoft/wavlm-large", (4, 8, 12, 16), 1024),
}
_loaded = {}


def encoder_dim(name):
    _, layers, hidden = ENCODERS[name]
    return 2 * len(layers) * hidden


def load_encoder(name):
    """Downloaded from Hugging Face on first use, then cached. GPU in half precision when there is one."""
    if name not in _loaded:
        from transformers import AutoModel
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = AutoModel.from_pretrained(ENCODERS[name][0]).to(dev).eval()
        _loaded[name] = m.half() if dev == "cuda" else m
    return _loaded[name]


@torch.inference_mode()
def embed(windows, name, batch=48):
    """(N, 32000) windows at 16 kHz -> (N, encoder_dim(name)) float16 features."""
    m = load_encoder(name)
    p = next(m.parameters())
    layers = ENCODERS[name][1]
    batch = batch if ENCODERS[name][2] <= 768 else min(batch, 24)
    out = []
    for i in range(0, len(windows), batch):
        x = torch.from_numpy(np.ascontiguousarray(windows[i:i + batch], dtype=np.float32))
        x = ((x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-5)).to(p.device, dtype=p.dtype)
        hs = m(x, output_hidden_states=True).hidden_states
        out.append(torch.cat([s for l in layers for s in (hs[l].float().mean(1), hs[l].float().std(1))], 1)
                   .cpu().numpy().astype(np.float16))
    return np.concatenate(out) if out else np.zeros((0, encoder_dim(name)), np.float16)


# ------------------------------------------------------------------ saved models
def save_checkpoint(path, model, feat, **extra):
    """feat = the input the model needs: "mel" / "lin" (spectrogram) or an encoder name."""
    if isinstance(model, VoxCNN):
        extra["channels"] = [b.net[0].out_channels for b in model.features]
    else:
        extra["dim"] = model.mu.numel()
    torch.save({"kind": "mlp" if isinstance(model, VoxMLP) else "cnn", "feat": feat,
                "state_dict": model.cpu().state_dict(), **extra}, path)


def load_checkpoint(path):
    """-> (network in eval mode, feat)."""
    ck = torch.load(path, map_location="cpu")
    if ck.get("kind") == "mlp":
        net, feat = VoxMLP(ck["dim"]), ck.get("feat", "wavlm")
    else:
        net, feat = VoxCNN(channels=tuple(ck["channels"])), ck.get("feat", "mel")
    net.load_state_dict(ck["state_dict"])
    return net.eval(), feat
