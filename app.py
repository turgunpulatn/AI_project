"""VoxCheck web demo.   python app.py  ->  http://127.0.0.1:5000   (python app.py --port 5050 for another port)

Tabs: Check a voice (/analyze) · Collect data (/collect, /stats) · How it works (/about).
The app only LOADS the trained models (voxcheck/detector.py); it never trains.
"""
import csv
import hmac
import json
import logging
import math
import os
import re
import socket
import sys
import tempfile
import threading
import time
import uuid

from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from voxcheck import audio as A
from voxcheck.data import list_audio, supported
from voxcheck.detector import Detector

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("voxcheck.app")

ROOT = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(ROOT, "dataset")
RESULTS = os.path.join(ROOT, "results")
SAMPLES = os.path.join(ROOT, "static", "samples")
# When the app is shared over the internet (scripts/share.ps1) the team access code VOX_ACCESS_CODE is required.
ACCESS_CODE = os.environ.get("VOX_ACCESS_CODE", "").strip()
CONSENT_VERSION = "v2"                   # bump when the consent text on the page changes (v2: shorter, same meaning)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024
app.config["TEMPLATES_AUTO_RELOAD"] = True

try:
    detector, load_error = Detector(), None
except Exception as e:  # noqa: BLE001
    detector, load_error = None, str(e)


def self_test():
    """Run one demo sample through decoding and the model at startup. None if OK, else the reason."""
    if detector is None:
        return "model not loaded: " + str(load_error)
    samples = list_audio(SAMPLES)
    try:
        if samples:
            detector.analyze(samples[0])
        return None
    except Exception as e:  # noqa: BLE001
        log.exception("self-test failed")
        return f"{type(e).__name__}: {e}"


health_error = self_test()


class Upload:
    """The uploaded audio as a temporary file that is always deleted afterwards."""

    def __enter__(self):
        f = request.files.get("audio")
        if f is None or not f.filename:
            raise ValueError("No audio received.")
        ext = os.path.splitext(f.filename)[1].lower()
        fd, self.path = tempfile.mkstemp(suffix=ext if re.fullmatch(r"\.[a-z0-9]{1,5}", ext) else ".bin", prefix="vox_")
        os.close(fd)
        try:
            f.save(self.path)
            if os.path.getsize(self.path) == 0:
                raise ValueError("Uploaded file is empty.")
        except BaseException:            # __exit__ does not run when __enter__ fails: delete the file here
            self.__exit__()
            raise
        return self.path

    def __exit__(self, *exc):
        try:
            os.remove(self.path)
        except (OSError, AttributeError):
            pass


def error(message, status, need=None):
    return jsonify({"error": message, **({"need": need} if need else {})}), status


def code_ok():
    """True for local use (no code set) or when the request carries the right code."""
    return not ACCESS_CODE or hmac.compare_digest(request.form.get("code", "").strip(), ACCESS_CODE)


# ------------------------------------------------------------------ check a voice
@app.route("/")
def index():
    p = os.path.join(ROOT, "texts", "sentences.txt")
    sentences = [s.strip() for s in open(p, encoding="utf-8") if s.strip()] if os.path.exists(p) else []
    return render_template("index.html", meta=detector.meta if detector else None, sentences=sentences,
                           samples=[os.path.basename(f) for f in list_audio(SAMPLES)])


@app.route("/analyze", methods=["POST"])
def analyze():
    if detector is None:
        return error("Model not loaded: " + load_error, 503)
    if not code_ok():
        return error("Wrong or missing team access code.", 403, "code")
    try:
        with Upload() as path:
            return jsonify(detector.analyze(path, mic=request.form.get("source") == "mic"))
    except ValueError as e:
        return error(str(e), 400)
    except Exception:  # noqa: BLE001
        log.exception("analyze failed")
        return error("Could not process this file.", 500)


@app.route("/check_code", methods=["POST"])
def check_code():
    return jsonify({"ok": True}) if code_ok() else error("Wrong code.", 403, "code")


# ------------------------------------------------------------------ collect data
_consent_lock = threading.Lock()


def save_recording(label, name, speaker):
    """Save the uploaded recording as dataset/<label>/<name>.wav and log the consent.
    -> (saved path, None) or (None, error response)"""
    if label not in ("human", "ai"):
        return None, error("Unknown label.", 400)
    if not code_ok():
        return None, error("Wrong or missing team access code.", 403, "code")
    if request.form.get("consent") != "yes":
        return None, error("Please confirm the consent checkbox first.", 403, "consent")
    try:
        with Upload() as path:
            y = A.load_audio(path)
        if len(A.clean(y)) < A.MIN_SPEECH_S * A.SR:
            raise ValueError("Not enough speech in this recording.")
        if A.voice_spread_db(y) < A.VOICE_MIN_DB:
            raise ValueError("No voice found, only steady background sound.")
    except ValueError as e:
        return None, error(str(e), 400)
    os.makedirs(os.path.join(DATASET, label), exist_ok=True)
    rel = f"dataset/{label}/{name}.wav"
    A.save_wav(os.path.join(DATASET, label, name + ".wav"), y)
    with _consent_lock:                  # dataset/consent_log.csv: who agreed, when, to which text, for which file
        log_path = os.path.join(DATASET, "consent_log.csv")
        new = not os.path.exists(log_path)
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "speaker", "file", "consent_version"])
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), speaker, rel, CONSENT_VERSION])
    return rel, None


def count_files(pattern):
    return sum(pattern in os.path.basename(f) for lab in ("human", "ai") for f in list_audio(os.path.join(DATASET, lab)))


@app.route("/collect", methods=["POST"])
def collect():
    """Collect data tab: a labelled recording by a named team member."""
    speaker = re.sub(r"[^\w-]", "", request.form.get("speaker", "").strip().lower().replace(" ", "-"))
    speaker = re.sub(r"_+", "_", speaker)[:30].strip("_")     # "__" separates group and id in file names
    if not speaker:
        return error("Enter a speaker name first.", 400)
    saved, err = save_recording(request.form.get("label", "human"), f"me-{speaker}__{uuid.uuid4().hex[:8]}", speaker)
    return err or jsonify({"saved": saved, "count_for_speaker": count_files(f"me-{speaker}__")})


@app.route("/feedback", methods=["POST"])
def feedback():
    """"The answer was wrong": keep the recording with the CORRECT label for the next training run.
    The name records the source (mic / file): only microphone clips were really spoken or played into a mic,
    so only they may count as real replays in train_playback.py."""
    source = request.form.get("source")
    source = source if source in ("mic", "file") else "unknown"
    saved, err = save_recording(request.form.get("label"), f"me-feedback__feedback-{source}-{uuid.uuid4().hex[:8]}", "feedback")
    return err or jsonify({"saved": saved, "total_feedback": count_files("__feedback-")})


@app.route("/stats")
def stats():
    out = {}
    for label, groups_key in (("human", "human_speakers"), ("ai", "ai_voices")):
        files = [os.path.basename(f) for f in list_audio(os.path.join(DATASET, label)) if supported(f)]
        out[f"{label}_files"] = len(files)
        out[groups_key] = len({os.path.splitext(f)[0].split("__")[0] for f in files})
    return jsonify(out)


# ------------------------------------------------------------------ how it works
def read_json(path):
    def finite(x):                       # NaN / inf are not valid JSON: the browser would reject the whole response
        if isinstance(x, float) and not math.isfinite(x):
            return None
        if isinstance(x, dict):
            return {k: finite(v) for k, v in x.items()}
        return [finite(v) for v in x] if isinstance(x, list) else x
    return finite(json.load(open(path, encoding="utf-8"))) if os.path.exists(path) else None


@app.route("/about")
def about():
    """Experiment table, data summary and per-attack results for the "How it works" tab."""
    p = os.path.join(RESULTS, "experiments.csv")
    exps = list(csv.DictReader(open(p, encoding="utf-8"))) if os.path.exists(p) else []
    data = {}
    p = os.path.join(DATASET, "processed", "manifest.csv")
    if os.path.exists(p):
        rows = [r for r in csv.DictReader(open(p, encoding="utf-8")) if r["status"] == "ok"]
        for lab, name in (("0", "human"), ("1", "ai")):
            rs = [r for r in rows if r["label"] == lab]
            data[name] = {"files": len(rs), "groups": len({r["group"] for r in rs}),
                          "minutes": round(sum(float(r["clean_s"] or 0) for r in rs) / 60, 1)}
    return jsonify({"experiments": exps, "data": data,
                    "breakdown": read_json(os.path.join(RESULTS, "breakdown.json")),
                    "playback": read_json(os.path.join(ROOT, "models", "playback_meta.json")),
                    "selected": detector.meta.get("id") if detector else None,
                    "roc": os.path.exists(os.path.join(RESULTS, "roc_best.png")),
                    "prep": os.path.exists(os.path.join(RESULTS, "preprocessing_example.png"))})


@app.route("/results/<name>")
def result_image(name):
    if name not in ("roc_best.png", "preprocessing_example.png"):
        abort(404)
    return send_from_directory(RESULTS, name, max_age=0)


@app.route("/health")
def health():
    """Can this server really analyse audio? (checked by the page on load)"""
    return jsonify({"ok": detector is not None and health_error is None, "pid": os.getpid(),
                    "model": detector.meta.get("approach") if detector else None,
                    "error": load_error if detector is None else health_error, "code_required": bool(ACCESS_CODE)})


@app.errorhandler(413)
def too_large(_):
    return error("File too large (max 25 MB).", 413)


# ------------------------------------------------------------------ start
def port_owner(port):
    """PID listening on 127.0.0.1:<port>, or None if free. On Windows two programs can share a port and
    requests then reach the OLD one, so we refuse to start a second VoxCheck instead."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
        s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    try:
        s.bind(("127.0.0.1", port))
        return None
    except OSError:
        pass
    finally:
        s.close()
    try:
        import subprocess
        out = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True, timeout=10).stdout
        for parts in (line.split() for line in out.splitlines()):
            if len(parts) >= 5 and parts[1].endswith(f":{port}") and parts[3] == "LISTENING":
                return parts[4]
    except Exception:  # noqa: BLE001
        pass
    return "unknown"


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Cyrillic text: never crash on a cp1251 console
    import argparse
    import werkzeug.serving
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.environ.get("VOX_PORT", 5000)))
    port = ap.parse_args().port
    owner = port_owner(port)
    if owner:
        print(f"\n !! Port {port} is already in use (process {owner}) - probably an older VoxCheck window.\n"
              f"    Close that window, or stop it with:   Stop-Process -Id {owner}\n"
              f"    or start this one on another port:    python app.py --port {port + 1}\n")
        sys.exit(1)
    werkzeug.serving.BaseWSGIServer.allow_reuse_address = False      # no other program may take the port later
    if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
        bind = werkzeug.serving.BaseWSGIServer.server_bind

        def exclusive_bind(self):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            bind(self)
        werkzeug.serving.BaseWSGIServer.server_bind = exclusive_bind
    print(" * Model:", detector.meta["approach"] if detector else "NOT LOADED - " + str(load_error))
    print(" * Self-test:", "OK - audio decoding and model work" if health_error is None else "FAILED - " + health_error)
    print(" * Saving recordings:", "needs the team access code (VOX_ACCESS_CODE)" if ACCESS_CODE else "open (local use)")
    print(f" * Open  http://127.0.0.1:{port}\n")
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
