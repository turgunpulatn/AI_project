"""Channel simulation for training (never used in the app).

A fake voice in real fraud rarely arrives clean: it is played from a phone, recorded by a laptop mic,
sent over a phone line or a codec. If training only saw clean files, "clean = AI, noisy = human" would be
an easy shortcut. So every recording gets random copies through these channels, BOTH classes alike.
"""
import os
import subprocess
import tempfile

import numpy as np
from scipy.signal import butter, fftconvolve, lfilter, sosfilt

from .audio import SR, ffmpeg_bin, load_audio, save_wav

CODECS = [None,
          ("libmp3lame", "mp3", ["32k", "64k", "128k"]),
          ("libopus", "ogg", ["12k", "24k", "48k"]),
          ("aac", "m4a", ["48k", "96k"])]


def _norm(y, peak=0.7):
    return (y / (np.max(np.abs(y)) + 1e-9) * peak).astype(np.float32)


def _sos(order, freq, btype):
    return butter(order, freq, btype=btype, fs=SR, output="sos")


def room_ir(rng):
    """Synthetic room impulse response: direct sound + exponentially decaying diffuse tail."""
    rt60 = rng.uniform(0.15, 0.8)
    n = int(SR * rt60)
    ir = rng.standard_normal(n) * np.exp(-6.9 * (np.arange(n) / SR) / rt60)
    ir[: int(0.002 * SR)] = 0
    ir[0] = 1.0 / rng.uniform(0.3, 1.0)                   # direct-to-reverb ratio
    return (ir / np.sqrt(np.sum(ir ** 2))).astype(np.float32)


def room(y, rng):
    return fftconvolve(y, room_ir(rng))[: len(y)].astype(np.float32)


def _peak_eq(y, f0, gain_db, q):
    """Peaking-EQ biquad (RBJ cookbook): boost / cut gain_db around f0."""
    a_, w0 = 10 ** (gain_db / 40), 2 * np.pi * f0 / SR
    alpha = np.sin(w0) / (2 * q)
    return lfilter([1 + alpha * a_, -2 * np.cos(w0), 1 - alpha * a_], [1 + alpha / a_, -2 * np.cos(w0), 1 - alpha / a_], y)


def replay(y, rng):
    """Played through a small laptop / bluetooth loudspeaker in a room and recorded again."""
    y = sosfilt(_sos(2, [rng.uniform(150, 450), rng.uniform(4000, 7500)], "band"), y)
    f0 = rng.uniform(600, 3000)                           # cheap-speaker resonance
    y = y + rng.uniform(0.2, 0.8) * sosfilt(_sos(2, [f0 * 0.8, f0 * 1.2], "band"), y)
    y = np.tanh(rng.uniform(1, 3) * y / (np.max(np.abs(y)) + 1e-9))          # speaker distortion
    y = fftconvolve(y, room_ir(rng))[: len(y)]
    return _norm(sosfilt(_sos(1, 80, "high"), y))


def phone_speaker(y, rng):
    """Played from a PHONE loudspeaker (the usual way an AI voice reaches a laptop mic): tiny driver,
    almost no energy below 300-700 Hz, peaky 1-4 kHz resonances, distortion. Measured on our real
    phone -> laptop-mic recordings (results/mic_channel.md)."""
    y = sosfilt(_sos(int(rng.choice([2, 4])), rng.uniform(200, 600), "high"), y)
    y = sosfilt(_sos(4, rng.uniform(5000, 7800), "low"), y)
    for _ in range(int(rng.integers(1, 4))):
        y = _peak_eq(y, rng.uniform(800, 4500), rng.uniform(3, 10), rng.uniform(1, 4))
    return _norm(np.tanh(rng.uniform(1, 4) * y / (np.max(np.abs(y)) + 1e-9)))


def laptop_mic(y, rng):
    """Recorded by a built-in laptop microphone through the browser: high-pass, presence tilt, the mic's
    own hiss and automatic gain control that lifts the noise between words. Applied to BOTH classes, so
    "sounds like a laptop mic" can never mean "human"."""
    y = sosfilt(_sos(2, rng.uniform(40, 150), "high"), y)
    if rng.random() < 0.6:
        y = _peak_eq(y, rng.uniform(2000, 6000), rng.uniform(-4, 4), 1.0)
    hiss = rng.standard_normal(len(y))                    # self-noise 12-30 dB below speech: hiss + rumble
    rumble = sosfilt(_sos(2, rng.uniform(100, 300), "low"), rng.standard_normal(len(y)))
    hiss = hiss / np.std(hiss) + rng.uniform(0.5, 2.0) * rumble / (np.std(rumble) + 1e-9)
    snr = rng.uniform(12, 30)
    y = y + hiss * np.sqrt((np.mean(y ** 2) + 1e-9) / 10 ** (snr / 10) / (np.mean(hiss ** 2) + 1e-9))
    frame = int(0.02 * SR)                                # AGC: slow gain that lifts the quiet parts
    n = int(np.ceil(len(y) / frame))
    env = np.sqrt(np.mean(np.pad(y, (0, n * frame - len(y))).reshape(n, frame) ** 2, axis=1)) + 1e-6
    k = int(rng.integers(5, 25))                          # 100-500 ms smoothing
    env = np.convolve(env, np.ones(k) / k, mode="same")
    gain = np.clip((np.max(env) / env) ** rng.uniform(0.2, 0.6), 1.0, 10.0)
    return _norm(y * np.interp(np.arange(len(y)), np.arange(n) * frame + frame / 2, gain))


def ffmpeg_roundtrip(y, filters=(), codec=None, bitrate=None):
    """Pass audio through ffmpeg filters and / or a lossy codec and decode it back."""
    if not filters and not codec:
        return y
    with tempfile.TemporaryDirectory() as td:
        src, dst = os.path.join(td, "in.wav"), os.path.join(td, "out." + (codec[1] if codec else "wav"))
        save_wav(src, y)
        cmd = [ffmpeg_bin(), "-v", "error", "-nostdin", "-y", "-i", src]
        if filters:
            cmd += ["-af", ",".join(filters)]
        if codec:
            cmd += ["-c:a", codec[0], "-b:a", str(bitrate)]
        subprocess.run(cmd + [dst], check=True, capture_output=True)
        return load_audio(dst)


def add_noise(y, rng, snr_db):
    noise = rng.standard_normal(len(y)).astype(np.float32)
    return y + noise * np.sqrt((np.mean(y ** 2) + 1e-9) / 10 ** (snr_db / 10) / (np.mean(noise ** 2) + 1e-9))


def augment(y, rng):
    """One random real-world copy of a recording:
    50%: played from a loudspeaker (laptop or phone) -> laptop mic;  15%: room echo only;  rest: direct.
    Then a random band limit / phone line / codec, background noise and gain."""
    r = rng.random()
    played = r < 0.5
    if r < 0.2:
        y = replay(y, rng)
    elif r < 0.5:
        y = phone_speaker(y, rng)
        if rng.random() < 0.7:
            y = room(y, rng)
    elif r < 0.65:
        y = room(y, rng)
    if rng.random() < (0.8 if played else 0.4):
        y = laptop_mic(y, rng)
    hp = int(rng.choice([0, 80, 150, 300]))
    lp = int(rng.choice([0, 0, 3400, 5000, 7000]))
    codec = CODECS[rng.integers(len(CODECS))]
    if rng.random() < 0.15:                               # narrow-band phone call: 3.4 kHz + low bitrate
        lp, codec = 3400, ("libmp3lame", "mp3", ["16k", "24k"])
    filters = ([f"highpass=f={hp}"] if hp else []) + ([f"lowpass=f={lp}"] if lp else [])
    if filters or codec:
        y = ffmpeg_roundtrip(y, filters, codec, rng.choice(codec[2]) if codec else None)
    snr = rng.uniform(10, 40)
    noise = rng.standard_normal(len(y)).astype(np.float32)
    if rng.random() < 0.5:                                # pinkish noise
        noise = np.cumsum(noise)
        noise -= np.convolve(noise, np.ones(400) / 400, mode="same")
    noise *= np.sqrt((np.mean(y ** 2) + 1e-9) / (10 ** (snr / 10)) / (np.mean(noise ** 2) + 1e-9))
    return np.clip((y + noise) * rng.uniform(0.5, 1.5), -1, 1).astype(np.float32)


def codec_and_noise(y, rng):
    """Light treatment for the playback detector: a random codec + noise + gain (no loudspeaker, no room)."""
    codec = [None, ("libopus", "ogg", ["16k", "24k", "48k"]), ("libmp3lame", "mp3", ["64k", "128k"]),
             ("aac", "m4a", ["64k"])][rng.integers(4)]
    if codec:
        y = ffmpeg_roundtrip(y, codec=codec, bitrate=rng.choice(codec[2]))
    y = add_noise(y, rng, rng.uniform(20, 45))
    return np.clip(y * rng.uniform(0.5, 1.5), -1, 1).astype(np.float32)


def phone_to_laptop_mic(y, rng):
    """Fixed chain used to make test copies: phone speaker -> room -> laptop mic."""
    return laptop_mic(room(phone_speaker(y, rng), rng), rng)
