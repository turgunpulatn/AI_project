"""The networks.

  VoxCNN   our own convolutional network on a spectrogram, written and trained from scratch
  VoxMLP   our small classifier on top of a frozen pretrained speech encoder
  VoxXLSR  XLS-R fine-tuned on our task with LoRA (small trainable updates inside the encoder) + our head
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


def unload_encoders():
    """Free the memory of the loaded encoders (train.py loads them only to time them)."""
    _loaded.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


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


# ------------------------------------------------------------------ fine-tuned encoder (LoRA)
class LoRALinear(nn.Module):
    """A frozen Linear layer W plus a small trainable low-rank update B·A (LoRA, Hu et al. 2021):
    y = W x + (alpha / r) · B A x.  B starts at zero, so training starts from the unchanged encoder.
    Only A and B are trained and saved: ~16k numbers per layer instead of ~1M."""

    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.randn(r, base.in_features) / base.in_features ** 0.5)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x):
        return self.base(x) + (x @ self.A.t().to(x.dtype)) @ self.B.t().to(x.dtype) * self.scale


class VoxXLSR(nn.Module):
    """XLS-R 300M FINE-TUNED on our task: raw 2 s window (batch, 32000) -> one logit.

    Unlike VoxMLP (encoder frozen, features computed once), the encoder itself adapts to AI-voice detection:
      - only the first `layers` of the 24 transformer layers are kept (lower/middle layers carry the acoustic
        artefacts; half the layers = half the time),
      - every linear layer inside them gets a LoRA update (the 300M original weights stay frozen),
      - the convolutional front-end stays frozen,
      - head: learned weighted sum of the layer outputs -> mean + std over time -> small MLP.
    Saved file = LoRA updates + head only (~10 MB); the original encoder is downloaded as for the frozen models."""

    def __init__(self, layers=12, r=8):
        super().__init__()
        from transformers import Wav2Vec2Model
        enc = Wav2Vec2Model.from_pretrained(ENCODERS["xlsr"][0])
        enc.encoder.layers = enc.encoder.layers[:layers]
        enc.encoder.layer_norm = nn.Identity()        # (belonged to layer 24) keep the real layer outputs
        enc.requires_grad_(False)
        # Without this, transformers makes the audio input require a gradient, and every training step also runs the
        # backward pass through the frozen CNN front-end: same LoRA gradients, but 25% slower and +1 GB of GPU memory.
        enc.freeze_feature_encoder()
        for layer in enc.encoder.layers:
            for parent in (layer.attention, layer.feed_forward):
                for name, child in list(parent.named_children()):
                    if isinstance(child, nn.Linear):
                        setattr(parent, name, LoRALinear(child, r))
        self.enc, self.layers, self.r = enc, layers, r
        hidden = enc.config.hidden_size
        self.layer_w = nn.Parameter(torch.zeros(layers + 1))
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Sequential(nn.Linear(2 * hidden, 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, 1))

    def forward(self, x):
        p = self.layer_w
        x = x.to(p.device, torch.float32)
        x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-5)    # as for the frozen encoders
        hs = torch.stack(self.enc(x.to(next(self.enc.parameters()).dtype), output_hidden_states=True).hidden_states)
        h = self.norm((torch.softmax(p, 0).view(-1, 1, 1, 1).to(hs.dtype) * hs).sum(0))
        return self.head(torch.cat([h.mean(1), h.std(1)], 1)).squeeze(1)

    def trained_state(self):
        """Only what we trained: LoRA matrices, layer weights, head."""
        return {k: v for k, v in self.state_dict().items() if not k.startswith("enc.") or k.endswith((".A", ".B"))}


# ------------------------------------------------------------------ saved models
def save_checkpoint(path, model, feat, **extra):
    """feat = the input the model needs: "mel" / "lin" (spectrogram), an encoder name, or "wav" (raw audio)."""
    if isinstance(model, VoxXLSR):
        kind, state, extra = "xlsr_lora", model.trained_state(), {**extra, "layers": model.layers, "r": model.r}
    elif isinstance(model, VoxCNN):
        kind, state, extra = "cnn", model.state_dict(), {**extra, "channels": [b.net[0].out_channels for b in model.features]}
    else:
        kind, state, extra = "mlp", model.state_dict(), {**extra, "dim": model.mu.numel()}
    torch.save({"kind": kind, "feat": feat, "state_dict": {k: v.cpu() for k, v in state.items()}, **extra}, path)


def load_checkpoint(path):
    """-> (network in eval mode, feat). The fine-tuned XLS-R goes to the GPU (half precision) when there is one."""
    ck = torch.load(path, map_location="cpu")
    if ck.get("kind") == "xlsr_lora":
        net = VoxXLSR(ck["layers"], ck["r"])
        missing = set(net.trained_state()) - set(ck["state_dict"])
        if missing:
            raise ValueError(f"{path}: missing {sorted(missing)[:3]}")
        net.load_state_dict(ck["state_dict"], strict=False)
        if torch.cuda.is_available():
            net = net.cuda().half()
        return net.eval(), ck["feat"]
    if ck.get("kind") == "mlp":
        net, feat = VoxMLP(ck["dim"]), ck.get("feat", "wavlm")
    else:
        net, feat = VoxCNN(channels=tuple(ck["channels"])), ck.get("feat", "mel")
    net.load_state_dict(ck["state_dict"])
    return net.eval(), feat
