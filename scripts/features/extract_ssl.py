"""Extract features of extra frozen speech encoders (voxcheck/ssl.py) for the SAME windows as prepare_data.py.

prepare_data.py seeds every file's augmentation with its file id, so running the same job list again gives
exactly the same 2 s windows. This script rebuilds them, checks they match dataset/processed/mel.npy, and writes
dataset/processed/<encoder>.npy (one row per window, same order).

Usage:  python scripts/features/extract_ssl.py --enc xlsr wavlml   (use the same --aug / --max-windows / --boost as prepare_data.py)
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "features"))
from voxcheck import audio as A  # noqa: E402
from voxcheck import ssl  # noqa: E402
import prepare_data as P  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc", nargs="+", default=["xlsr", "wavlml"], choices=sorted(ssl.ENCODERS))
    ap.add_argument("--aug", type=int, default=2)
    ap.add_argument("--max-windows", type=int, default=2)
    ap.add_argument("--boost", type=int, default=3)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()

    d = np.load(os.path.join(P.PROC, "dataset.npz"))
    N, file_ids = len(d["y"]), d["file_id"]
    mel = np.load(os.path.join(P.PROC, "mel.npy"), mmap_mode="r")
    jobs, _, _ = P.build_jobs(a)
    jobs = [j + (True,) for j in jobs]                      # waveforms only
    print(f"{len(jobs)} files, {N} windows expected, encoders: {a.enc}", flush=True)
    for e in a.enc:
        ssl.load(e)
    outs = {e: np.lib.format.open_memmap(os.path.join(P.PROC, f"{e}.npy.part"), mode="w+",
                                         dtype=np.float16, shape=(N, ssl.dim(e))) for e in a.enc}
    pos, buf, checked, t0 = 0, [], 0, time.time()
    rng = np.random.default_rng(0)

    def flush():
        nonlocal pos, buf
        if buf:
            W = np.stack(buf).astype(np.float32)
            for e in a.enc:
                outs[e][pos:pos + len(W)] = ssl.embed(W, name=e)
            pos += len(W)
            buf = []

    with ProcessPoolExecutor(a.workers) as ex:
        for s in range(0, len(jobs), 400):
            for path, label, fid, out in ex.map(P.process, jobs[s:s + 400], chunksize=4):
                n = len(out["wav"])
                start = pos + len(buf)
                # the windows must line up with mel.npy: same count per file, same spectrogram
                exp = int((file_ids[start:start + n] == fid).sum()) if n else 0
                assert exp == n and (n == 0 or start + n <= N), (path, n, exp)
                if n and (checked < 50 or rng.random() < 0.01):
                    k = int(rng.integers(n))
                    # windows are stored as float16 here, so expect tiny rounding; a wrong window differs by many dB
                    diff = np.abs(A.logmel(out["wav"][k].astype(np.float32)).astype(np.float16).astype(np.float32)
                                  - mel[start + k].astype(np.float32))
                    assert diff.max() < 1.0 and diff.mean() < 0.02, (path, k, diff.max(), diff.mean())
                    checked += 1
                buf += out["wav"]
                if len(buf) >= 960:
                    flush()
            print(f"  {min(s + 400, len(jobs))}/{len(jobs)} files, {pos} windows, {time.time() - t0:.0f}s", flush=True)
    flush()
    assert pos == N, (pos, N)
    for e in list(outs):
        m = outs.pop(e)                                     # drop every reference, or Windows keeps the file locked
        m.flush()
        bad = int((~np.isfinite(m[::97].astype(np.float32))).sum())
        assert bad == 0, f"{e}: {bad} non-finite values (fp16 overflow?)"
        del m
        os.replace(os.path.join(P.PROC, f"{e}.npy.part"), os.path.join(P.PROC, f"{e}.npy"))
        print(f"Saved dataset/processed/{e}.npy  ({N} x {ssl.dim(e)})")
    print(f"checked {checked} windows against mel.npy - all identical")


if __name__ == "__main__":
    main()
