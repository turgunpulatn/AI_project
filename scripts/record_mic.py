"""Step 1 - REAL microphone data on the demo laptop (what the live demo actually hears).

  python scripts/record_mic.py live --name pulat --minutes 5
      You read sentences out loud (move closer / further now and then). Cut into ~4 s clips:
      dataset/human/me-<name>__live-<session>-<n>.wav
  python scripts/record_mic.py replay --n 300
      The laptop PLAYS dataset recordings through its speakers and records them with its own microphone
      (the "voice played into the mic" attack). BOTH classes are replayed and keep their label, so the model
      learns "AI vs human", not "replayed vs live":  dataset/<label>/<source group>__replay-<id>.wav
  python scripts/record_mic.py devices

Both use the same microphone path, so live and replayed clips differ only in whether a loudspeaker was involved.
Tips for replay: Windows volume ~50-70 %, a normally quiet room, vary the setup between sessions.
"""
import argparse
import hashlib
import os
import random
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from voxcheck import audio as A  # noqa: E402
from voxcheck.data import LANGS, attack_of, group_of, lang_of, list_audio  # noqa: E402


def list_mics():
    """(name, dshow alternative name) of every Windows microphone."""
    out = subprocess.run([A.ffmpeg_bin(), "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
                         capture_output=True, text=True, encoding="utf-8", errors="ignore").stderr.splitlines()
    mics, last = [], None
    for line in out:
        if "(audio)" in line:
            last = line.split('"')[1]
        elif last and "Alternative name" in line:
            mics.append((last, line.split('"')[1]))
            last = None
    return mics


def open_mic(mic, tries=6):
    """Open the microphone as ONE continuous stream. The Realtek driver sometimes opens "dead"
    (digital silence), so check the first second and reopen if needed. -> (process, thread, chunks, start time)"""
    for _ in range(tries):
        p = subprocess.Popen([A.ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-f", "dshow", "-audio_buffer_size", "50",
                              "-i", f"audio={mic}", "-ac", "1", "-ar", str(A.SR), "-f", "f32le", "-"], stdout=subprocess.PIPE)
        buf, t0 = [], [None]

        def reader():
            while chunk := p.stdout.read(3200):
                if t0[0] is None:
                    t0[0] = time.perf_counter()
                buf.append(chunk)

        th = threading.Thread(target=reader, daemon=True)
        th.start()
        time.sleep(1.5)
        x = np.frombuffer(b"".join(buf), dtype=np.float32)
        if x.size and np.max(np.abs(x[len(x) // 3:])) > 0.004:       # alive: room noise is above this
            return p, th, buf, t0
        p.kill()
        th.join(2)
        time.sleep(0.5)
    return None


def stop(rec):
    p, th, buf, _ = rec
    p.terminate()
    th.join(5)
    raw = b"".join(buf)                  # ffmpeg stopped mid-write may leave a partial last sample: drop it
    return np.frombuffer(raw[: len(raw) // 4 * 4], dtype=np.float32).copy()


# ------------------------------------------------------------------ live speech
def record_live(mic, name, minutes):
    sents = [l.strip() for l in open(os.path.join(ROOT, "texts", "sentences.txt"), encoding="utf-8") if l.strip()]
    for lang in ("uz", "ru", "en"):
        p = os.path.join(ROOT, "texts", f"tts_texts_{lang}_fleurs.txt")
        if os.path.exists(p):
            sents += [l.strip() for l in open(p, encoding="utf-8") if 20 < len(l.strip()) < 140][:60]
    random.shuffle(sents)
    rec = open_mic(mic)
    if rec is None:
        sys.exit("microphone opened silent several times - check that it is not muted, then run again")
    rec[2].clear()
    t0, total = time.time(), minutes * 60
    print(f"\n  RECORDING {minutes:g} min - read each sentence out loud (uz / ru / en).")
    print("  Move closer / further from the laptop now and then. Ctrl+C stops early.\n")
    try:
        for i in range(10 ** 6):
            if time.time() - t0 >= total:
                break
            left = int(total - (time.time() - t0))
            print(f"  [{left // 60}:{left % 60:02d} left]  {sents[i % len(sents)]}", flush=True)
            time.sleep(6)
    except KeyboardInterrupt:
        print("\n  stopped early")
    y = stop(rec)
    session, seg, n = time.strftime("%H%M"), int(4 * A.SR), 0
    for s in range(0, len(y) - seg + 1, seg):              # ~4 s clips that really contain speech
        piece = y[s:s + seg]
        if len(A.clean(piece)) >= 1.5 * A.SR and np.max(np.abs(piece)) >= 0.01:
            A.save_wav(os.path.join(ROOT, "dataset", "human", f"me-{name}__live-{session}-{n:03d}.wav"), piece)
            n += 1
    print(f"  saved {n} live clips -> dataset/human/me-{name}__live-{session}-*.wav")


# ------------------------------------------------------------------ speaker replays
def pick_sources(n, rnd):
    """Half human, half AI; spread over languages and attack types (uz / en / ru get 3x more turns)."""
    picks = []
    for label in ("human", "ai"):
        buckets = {}
        for f in list_audio(os.path.join(ROOT, "dataset", label)):
            if "__replay-" not in f and os.path.getsize(f) > 1000:
                buckets.setdefault((lang_of(f), attack_of(f, label)), []).append(f)
        for v in buckets.values():
            rnd.shuffle(v)
        keys = list(buckets)
        keys += [k for k in keys if k[0] in LANGS] * 2
        rnd.shuffle(keys)
        k, chosen = 0, []
        while len(chosen) < n // 2 and any(buckets.values()):
            b = buckets[keys[k % len(keys)]]
            k += 1
            if b:
                chosen.append(b.pop())
        picks += [(label, f) for f in chosen]
    rnd.shuffle(picks)
    return picks


def record_batch(batch, mic, td, max_s):
    """Play clips back-to-back into ONE continuous recording, then cut each one out
    (found by cross-correlation with the original)."""
    from scipy.signal import correlate
    rec = open_mic(mic)
    if rec is None:
        print("  microphone opened silent several times - batch skipped")
        return None
    ffplay = os.path.join(os.path.dirname(A.ffmpeg_bin()), "ffplay" + (".exe" if os.name == "nt" else ""))
    clips = []
    for label, src in batch:
        y = A.clean(A.load_audio(src))
        if len(y) < A.SR:
            continue
        y = y[: int(max_s * A.SR)] * 0.9 / (np.max(np.abs(y)) + 1e-9)
        A.save_wav(os.path.join(td, "play.wav"), y)
        t_start = time.perf_counter()
        subprocess.run([ffplay, "-nodisp", "-autoexit", "-loglevel", "quiet", os.path.join(td, "play.wav")])
        clips.append((label, src, y, t_start))
        time.sleep(0.4)
    time.sleep(1.0)
    t0 = rec[3][0]
    r = stop(rec)
    if not clips:
        return []
    # the driver starts with an unknown delay: find the FIRST clip in the whole recording,
    # then apply the same offset to the clock-based position of every other clip
    y0, ts0 = clips[0][2], clips[0][3]
    c0 = np.abs(correlate(r[: int((ts0 - t0 + 8) * A.SR) + len(y0)], y0, mode="valid", method="fft"))
    offset = int(np.argmax(c0)) - int((ts0 - t0) * A.SR)
    out = []
    for label, src, y, t_start in clips:
        guess = int((t_start - t0) * A.SR) + offset
        lo, hi = max(0, guess - int(0.3 * A.SR)), min(len(r), guess + len(y) + int(1.2 * A.SR))
        if hi - lo < len(y):
            continue
        start = lo + int(np.argmax(np.abs(correlate(r[lo:hi], y, mode="valid", method="fft"))))
        seg = r[start:start + len(y)]
        if 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9) >= -52 and np.max(np.abs(seg)) >= 0.01:   # really captured
            out.append(((label, src), seg))
    print(f"  batch: {len(out)}/{len(clips)} clips captured", flush=True)
    return out


def record_replays(mic, n, batch_size, max_s):
    picks = pick_sources(n, random.Random(int(time.time())))
    print(f"replaying {len(picks)} recordings - the laptop will play audio out loud")
    done, failed = 0, 0
    with tempfile.TemporaryDirectory() as td:
        for b in range(0, len(picks), batch_size):
            got = record_batch(picks[b:b + batch_size], mic, td, max_s)
            if got is None:
                failed += 1
                if failed >= 3:
                    sys.exit("microphone keeps returning silence: check volume / mute / privacy settings.")
                continue
            for (label, src), seg in got:
                h = hashlib.md5(f"{src}{time.time()}".encode()).hexdigest()[:8]
                A.save_wav(os.path.join(ROOT, "dataset", label, f"{group_of(src)}__replay-{h}.wav"), seg)
                done += 1
            print(f"  {min(b + batch_size, len(picks))}/{len(picks)}  saved {done}", flush=True)
    print(f"done: {done} real replays saved")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["live", "replay", "devices"])
    ap.add_argument("--name", help="live: speaker name, e.g. pulat")
    ap.add_argument("--minutes", type=float, default=5, help="live: recording length")
    ap.add_argument("--n", type=int, default=300, help="replay: number of recordings")
    ap.add_argument("--batch", type=int, default=30, help="replay: clips per continuous recording")
    ap.add_argument("--max-seconds", type=float, default=7.0)
    ap.add_argument("--mic", help="dshow device (alternative name); default = first microphone")
    a = ap.parse_args()
    mics = list_mics()
    if a.mode == "devices" or not mics:
        print("\n".join(f"{n}  ->  {alt}" for n, alt in mics) or "no microphone found")
        return
    mic = a.mic or mics[0][1]
    print(f"microphone: {next((n for n, alt in mics if alt == mic), mic)}")
    if a.mode == "live":
        name = "".join(ch for ch in (a.name or "").lower() if ch.isalnum() or ch == "-")[:30]
        if not name:
            sys.exit("give your name: --name pulat")
        record_live(mic, name, a.minutes)
    else:
        record_replays(mic, a.n, a.batch, a.max_seconds)


if __name__ == "__main__":
    main()
