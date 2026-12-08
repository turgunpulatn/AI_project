"""Training tools shared by train.py and train_playback.py: metrics, feature storage, one training loop."""
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve

from .models import VoxCNN, VoxMLP, VoxXLSR, spec_augment

DEV = "cuda" if torch.cuda.is_available() else "cpu"
AMP = DEV == "cuda"                      # mixed precision on the GPU
torch.backends.cudnn.benchmark = AMP
torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))


# ------------------------------------------------------------------ metrics
def eer(y, p):
    """Equal error rate: the threshold where "human called AI" and "AI called human" are equally frequent.
    The standard anti-spoofing metric (lower is better)."""
    fpr, tpr, _ = roc_curve(y, p)
    i = np.nanargmin(np.abs(1 - tpr - fpr))
    return float((fpr[i] + 1 - tpr[i]) / 2)


def metrics(y, p):
    two = len(set(y)) == 2
    pred = (p >= 0.5).astype(int)
    return dict(acc=accuracy_score(y, pred), f1=f1_score(y, pred, zero_division=0),
                auc=roc_auc_score(y, p) if two else np.nan, eer=eer(y, p) if two else np.nan)


def per_recording(p_win, rec, y_win, agg="mean"):
    """Window probabilities -> one score per recording, as the app does.
    agg="top": mean of the most AI-like half of the windows (a few clearly fake seconds are not diluted)."""
    _, inv = np.unique(rec, return_inverse=True)
    n = np.bincount(inv)
    y = (np.bincount(inv, weights=y_win) / n).round().astype(int)
    if agg == "mean":
        return y, np.bincount(inv, weights=p_win) / n
    order = np.lexsort((-p_win, inv))                     # group by recording, highest p first
    inv_s, p_s = inv[order], p_win[order]
    rank = np.arange(len(p_s)) - np.r_[0, np.cumsum(n)[:-1]][inv_s]
    keep = rank < np.ceil(n[inv_s] / 2)
    return y, np.bincount(inv_s[keep], weights=p_s[keep]) / np.bincount(inv_s[keep])


# ------------------------------------------------------------------ features in memory
def to_tensor(arr):
    """Whole float16 feature array on the GPU if it fits (fast batches), else in RAM.
    Never sample batches from a memory-mapped file: random disk reads made one fold take 8 hours."""
    t = torch.from_numpy(np.array(arr))                  # a writable copy in RAM
    return t.to(DEV) if DEV == "cuda" and t.numel() * 2 < torch.cuda.mem_get_info()[0] * 0.6 else t


class WavStore:
    """The raw 2 s windows (wav.npy, ~7 GB) stay on disk; X[rows] reads just those rows.
    (Random reads of 64 KB rows are fast enough: the fine-tuned encoder needs only ~100 windows per second.)"""

    def __init__(self, path):
        self.a, self.device = np.load(path, mmap_mode="r"), torch.device("cpu")

    def __getitem__(self, rows):
        return torch.from_numpy(self.a[np.asarray(rows.cpu() if torch.is_tensor(rows) else rows)].astype(np.float32))


class FeatureStore:
    """Big feature arrays (spectrograms, encoder features) by name, loaded from dataset/processed/<name>.npy.
    Only one is kept in (GPU) memory at a time: two together do not fit on an 8 GB card.
    "wav" (raw audio windows for the fine-tuned encoder) is read from disk instead."""

    def __init__(self, folder):
        self.folder, self.name, self.t = folder, None, None

    def has(self, name):
        return os.path.exists(os.path.join(self.folder, f"{name}.npy"))

    def get(self, name):
        if name != self.name:
            self.t = None
            if DEV == "cuda":
                torch.cuda.empty_cache()
            if name == "wav":                            # GPU memory is now free for fine-tuning
                self.t, self.name = WavStore(os.path.join(self.folder, "wav.npy")), name
                return self.t
            self.t, self.name = to_tensor(np.load(os.path.join(self.folder, f"{name}.npy"), mmap_mode="r")), name
            print(f"  {name} features {tuple(self.t.shape)} on {self.t.device}", flush=True)
        return self.t


# ------------------------------------------------------------------ one training loop for both networks
def fit(model, X, y, rows, epochs, lr, weight_decay, batch, prep, amp):
    """AdamW + one-cycle learning rate, class-balanced BCE loss, random batches of X[rows].
    prep(xb) turns a batch into network input (and adds training-time augmentation)."""
    rows_t = torch.as_tensor(rows, device=X.device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(epochs * int(np.ceil(len(y) / batch)), 1))
    pos_w = torch.tensor((y == 0).sum() / max((y == 1).sum(), 1), dtype=torch.float32, device=DEV)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    yt = torch.from_numpy(y.astype(np.float32)).to(DEV)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(yt), device=DEV)
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            xb = prep(X[rows_t[idx.to(rows_t.device)]].to(DEV, non_blocking=True).float())
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                loss = loss_fn(model(xb).float(), yt[idx])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
    return model.eval()


@torch.no_grad()
def predict(model, X, rows):
    is_cnn, is_ft = isinstance(model, VoxCNN), isinstance(model, VoxXLSR)
    batch, out = (1024 if is_cnn else 64 if is_ft else 4096), []
    rows = np.asarray(rows)
    for i in range(0, len(rows), batch):
        xb = X[torch.as_tensor(rows[i:i + batch], device=X.device)].to(DEV).float()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=AMP and not isinstance(model, VoxMLP)):
            out.append(torch.sigmoid(model(xb.unsqueeze(1) if is_cnn else xb).float()).cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def train_cnn(X, y, rows, channels, epochs, specaug=True, seed=0):
    """Our VoxCNN on a spectrogram tensor X (N, 64, 201)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = VoxCNN(channels=channels, dropout=0.3).to(DEV)
    prep = (lambda xb: spec_augment(xb.unsqueeze(1))) if specaug else (lambda xb: xb.unsqueeze(1))
    return fit(model, X, y, rows, epochs, lr=1e-3, weight_decay=1e-3, batch=128 if DEV == "cuda" else 64,
               prep=prep, amp=AMP)


def train_mlp(E, y, rows, epochs, seed=0):
    """Our small MLP on frozen-encoder features E (N, dim). Light Gaussian feature noise as augmentation."""
    torch.manual_seed(seed)
    rows_t = torch.as_tensor(rows, device=E.device)
    sub = E[rows_t[torch.randperm(len(rows_t), device=E.device)[:20000]]].float()
    model = VoxMLP(E.shape[1]).to(DEV)
    model.mu.copy_(sub.mean(0).to(DEV))
    model.sd.copy_(sub.std(0).clamp_min(1e-3).to(DEV))
    return fit(model, E, y, rows, epochs, lr=1e-3, weight_decay=1e-2, batch=256,
               prep=lambda xb: xb + 0.05 * torch.randn_like(xb) * model.sd, amp=False)


def train_xlsr(W, y, rows, epochs, layers=16, seed=0):
    """Fine-tune XLS-R with LoRA on raw windows W (WavStore). Only the LoRA updates and the head learn
    (~3M numbers); the encoder's own time masking (SpecAugment on its features) and layer drop stay on as in
    its pretraining. ~105 windows / s on an RTX 4060: one epoch over 90k windows ~ 15 min."""
    torch.manual_seed(seed)
    model = VoxXLSR(layers).to(DEV)
    return fit(model, W, y, rows, epochs, lr=3e-4, weight_decay=1e-2, batch=16, prep=lambda xb: xb, amp=AMP)


# ------------------------------------------------------------------ classical models (99 hand-crafted features)
class FastSVM(BaseEstimator, ClassifierMixin):
    """RBF-SVM with a sigmoid of the margin as probability. SVC(probability=True) runs an extra internal
    5-fold CV (~5x slower); a sigmoid is monotonic, so AUC and EER are identical."""

    def __init__(self, C=3.0, max_train=8000):
        self.C, self.max_train = C, max_train

    def fit(self, X, y):
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        if len(y) > self.max_train:                       # SVM is O(n^2): subsample large sets
            idx = np.random.default_rng(0).choice(len(y), self.max_train, replace=False)
            X, y = X[idx], y[idx]
        self.pipe_ = make_pipeline(StandardScaler(), SVC(C=self.C, class_weight="balanced", cache_size=1000)).fit(X, y)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-2 * self.pipe_.decision_function(X)))
        return np.c_[1 - p, p]

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def classical_model(name):
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return {"majority": lambda: DummyClassifier(strategy="prior"),
            "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced")),
            "rf": lambda: RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=0),
            "svm": lambda: FastSVM(C=3.0)}[name]()
