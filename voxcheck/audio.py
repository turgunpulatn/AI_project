"""Audio in, model input out. Used by BOTH training and the web app, so the model always sees
exactly the same preprocessing.

    decode (ffmpeg, libsndfile fallback) -> 16 kHz mono -> remove silence -> loudness -20 dBFS
    -> 2 s windows (1 s step) -> log-mel spectrogram | linear spectrogram | 99 hand-crafted features
"""
import glob
import logging
import os
import shutil
import subprocess

import librosa
import numpy as np

SR = 16000
WIN_S, HOP_S = 2.0, 1.0      # window fed to the model, step between windows
N_MELS, N_FFT, HOP_LEN = 64, 512, 160      # 10 ms hop -> 201 frames per 2 s window
MIN_SPEECH_S = 1.0
MAX_AUDIO_S = 60.0
VOICE_MIN_DB = 6.0           # voice_spread_db: every speech recording we have gives >= 10 dB, steady noise < 3.5 dB

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
log = logging.getLogger("voxcheck.audio")


# ------------------------------------------------------------------ decoding
def ffmpeg_bin():
    exe = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    local = [os.path.join(ROOT, "tools", "ffmpeg", exe)] + sorted(glob.glob(os.path.join(ROOT, "ffmpeg-*", "bin", exe)))
    found = next((p for p in local if os.path.exists(p)), None) or shutil.which("ffmpeg")
    if not found:
        raise RuntimeError("ffmpeg not found. Put ffmpeg.exe in tools/ffmpeg/ or install it on PATH.")
    return found


def _decode_ffmpeg(path, sr, max_s):
    cmd = [ffmpeg_bin(), "-v", "error", "-nostdin", "-i", path, "-t", str(max_s), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    proc = subprocess.run(cmd, capture_output=True, stdin=subprocess.DEVNULL, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", "replace").strip()[-300:] or f"exit {proc.returncode}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _decode_soundfile(path, sr, max_s):
    import soundfile as sf
    with sf.SoundFile(path) as f:
        y = f.read(frames=int(max_s * f.samplerate), dtype="float32", always_2d=True).mean(axis=1)
        file_sr = f.samplerate
    return (librosa.resample(y, orig_sr=file_sr, target_sr=sr) if file_sr != sr else y).astype(np.float32)


def load_audio(path, sr=SR, max_s=MAX_AUDIO_S):
    """Any audio file -> float32 mono at `sr` (16 kHz). ffmpeg first (handles webm / m4a / opus too),
    libsndfile as a fallback, so a broken ffmpeg can never take the demo down."""
    errors = []
    for name, decode in (("ffmpeg", _decode_ffmpeg), ("soundfile", _decode_soundfile)):
        try:
            y = decode(path, sr, max_s)
            if y.size:
                if errors:
                    log.warning("decoded %s with %s after: %s", os.path.basename(path), name, "; ".join(errors))
                return y
            errors.append(f"{name}: no samples")
        except Exception as e:  # noqa: BLE001
            errors.append(f"{name}: {str(e)[:300]}")
    log.error("could not decode %s: %s", path, " | ".join(errors))
    if all("no samples" in e for e in errors):
        raise ValueError("Audio file is empty.")
    raise ValueError("Could not read this file as audio. Please upload wav, mp3, ogg, m4a or webm.")


def save_wav(path, y, sr=SR):
    import soundfile as sf
    sf.write(path, np.clip(y, -1, 1), sr, subtype="PCM_16")


def worker_pool(n):
    """n processes for per-file work (features, fakes). A worker handles one file at a time, so its math library
    gets ONE thread: by default each worker starts a thread per CPU core and reserves ~1.5 GB of memory for them,
    and 22 such workers needed more memory than Windows could give (WinError 1455). The scripts that use this
    import torch only inside their main process for the same reason (+0.7 GB per worker)."""
    from concurrent.futures import ProcessPoolExecutor
    os.environ["OPENBLAS_NUM_THREADS"] = "1"            # read by numpy when a new worker process starts
    return ProcessPoolExecutor(n)


# ------------------------------------------------------------------ cleaning and windows
def clean(y, top_db=35, target_dbfs=-20.0):
    """Remove DC and silence, normalise loudness. Returns an EMPTY array for (near) digital silence."""
    if y.size == 0:
        return np.zeros(0, np.float32)
    y = y - np.mean(y)
    if np.max(np.abs(y)) < 1e-3:                          # peak below -60 dBFS: nothing to analyse
        return np.zeros(0, np.float32)
    intervals = librosa.effects.split(y, top_db=top_db, frame_length=1024, hop_length=256)
    if len(intervals):
        # keep speech + 50 ms around it. A mask, not cut-and-join: around a pause shorter than 100 ms the padded
        # parts overlap, and joining them repeated that audio (2.7% of all audio, in 84% of the files)
        keep, pad = np.zeros(len(y), bool), int(0.05 * SR)
        for s, e in intervals:
            keep[max(0, s - pad):e + pad] = True
        y = y[keep]
    y = y * (10 ** (target_dbfs / 20) / (np.sqrt(np.mean(y ** 2)) + 1e-9))
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def voice_spread_db(y):
    """How much louder the loudest moments of a recording are than its pauses, in dB. A voice gives 10 dB or more,
    steady background sound (room hiss, hum, rumble) less than 3.5 dB. Loudness of 32 ms frames in the speech band
    300-4000 Hz (a DC offset, mains hum and fan rumble lie below it): the loudest 5% minus the quietest 10%.
    Digital silence is left out, and a near-empty speech band (below about -80 dBFS) counts as silent."""
    S = np.abs(librosa.stft(y, n_fft=512, hop_length=256, center=False)) ** 2
    f = librosa.fft_frequencies(sr=SR, n_fft=512)
    band = S[(f >= 300) & (f <= 4000)].sum(axis=0)
    sound = librosa.feature.rms(y=y, frame_length=512, hop_length=256, center=False)[0] > 1e-4
    db = 10 * np.log10(band[sound] + 1e-4)
    return float(np.percentile(db, 95) - np.percentile(db, 10)) if len(db) else 0.0


def windows(y):
    """Fixed 2 s windows with a 1 s step; a short clip is repeated to fill one window."""
    win, hop = int(WIN_S * SR), int(HOP_S * SR)
    if len(y) < win:
        y = np.tile(y, int(np.ceil(win / max(len(y), 1))))[:win]
    return np.stack([y[s:s + win] for s in range(0, len(y) - win + 1, hop)])


def prepare(y_raw):
    """Raw audio -> cleaned windows (for the app). Raises ValueError when there is not enough speech or no voice."""
    y = clean(y_raw)
    if len(y) < MIN_SPEECH_S * SR:
        raise ValueError("Not enough speech detected (need at least 1 second of voice).")
    if voice_spread_db(y_raw) < VOICE_MIN_DB:       # else a silent recording is turned up and judged like a voice
        raise ValueError("No voice found, only steady background sound.")
    return windows(y)


# ------------------------------------------------------------------ features of one 2 s window
def _standardise(m):
    return ((m - m.mean()) / (m.std() + 1e-6)).astype(np.float32)


def logmel(w):
    """64 mel bands x 201 frames, in dB, standardised per window (input of VoxCNN)."""
    m = librosa.feature.melspectrogram(y=w, sr=SR, n_fft=N_FFT, hop_length=HOP_LEN, n_mels=N_MELS, fmin=20, fmax=SR // 2)
    return _standardise(librosa.power_to_db(m, ref=1.0, top_db=80.0))


_LIN_FB = None


def linspec(w):
    """64 equal-width bands 0-8 kHz (the LFCC front-end used in anti-spoofing). Mel bands get wide above
    ~2 kHz and blur the high frequencies where vocoder artefacts live; linear bands keep them."""
    global _LIN_FB
    if _LIN_FB is None:                                   # triangular filters, built once
        n_bins = N_FFT // 2 + 1
        edges = np.linspace(0, n_bins - 1, N_MELS + 2)
        k = np.arange(n_bins)[None, :]
        lo, mid, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
        _LIN_FB = np.maximum(0, np.minimum((k - lo) / (mid - lo), (hi - k) / (hi - mid))).astype(np.float32)
    S = np.abs(librosa.stft(w, n_fft=N_FFT, hop_length=HOP_LEN)) ** 2
    return _standardise(librosa.power_to_db(_LIN_FB @ S, ref=1.0, top_db=80.0))


def handcrafted(w):
    """99 summary numbers for the classical models: MFCC + deltas (mean, std) and spectral shape."""
    S = np.abs(librosa.stft(w, n_fft=N_FFT, hop_length=HOP_LEN))
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(
        librosa.feature.melspectrogram(S=S ** 2, sr=SR, n_fft=N_FFT, n_mels=N_MELS)), n_mfcc=20)
    d1 = librosa.feature.delta(mfcc)
    feats = [mfcc.mean(1), mfcc.std(1), d1.mean(1), d1.std(1)]
    for f in (librosa.feature.spectral_centroid(S=S, sr=SR, n_fft=N_FFT),
              librosa.feature.spectral_bandwidth(S=S, sr=SR, n_fft=N_FFT),
              librosa.feature.spectral_rolloff(S=S, sr=SR, n_fft=N_FFT),
              librosa.feature.spectral_flatness(S=S, n_fft=N_FFT),
              librosa.feature.zero_crossing_rate(w, frame_length=N_FFT, hop_length=HOP_LEN),
              librosa.feature.rms(S=S, frame_length=N_FFT)):
        feats.append([f.mean(), f.std()])
    feats.append(librosa.feature.spectral_contrast(S=S, sr=SR, n_fft=N_FFT).mean(1))
    return np.concatenate([np.ravel(f) for f in feats]).astype(np.float32)


SPECTROGRAMS = {"mel": logmel, "lin": linspec}
