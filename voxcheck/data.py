"""What a file name says about a recording: its group, language and attack type.

    dataset/<human|ai>/<group>__<rest>.<ext>

  group  speaker / TTS voice / FLEURS sentence. A group is never split between training and test folds.
  rest   "<lang>-<n>"     TTS reading a language different from the voice's own
         "<attack>-<id>"  a manipulated copy of a human recording; it keeps the source's group,
                          so the original and its fake always land in the same fold

  ls-1272__1272-128104-0000.flac        human, en (LibriSpeech speaker 1272)
  fl-uz-s1591__4967621184651376579.wav  human, uz (FLEURS sentence 1591)
  me-gulbara__a1b2c3d4.wav              human, team microphone recording
  edge-ru-ru-dmitry__0003.mp3           AI, Microsoft neural TTS
  voicelab-en__en-000.wav               AI, voices made on an online TTS site (group = site + language)
  fl-ru-s20__vcgender-9f3e.wav          AI, voice changer applied to a real Russian voice
  fl-tr-s77__xtts-tr-0004.wav           AI, XTTS voice clone of that speaker
"""
import os
import re

AUDIO_EXT = (".wav", ".mp3", ".flac", ".ogg", ".webm", ".m4a", ".opus")
LANGS = {"uz", "en", "ru"}                    # the languages VoxCheck supports
# every language code that can appear in a file name (the dataset folder still holds older files in other languages)
KNOWN_LANGS = LANGS | {"kk", "ky", "tg", "tr", "az", "ar", "hi", "zh", "de", "es", "fr"}
MANIPULATIONS = {"vcpitch", "vcgender", "vcclassic", "vcrobot", "vocoder", "xtts", "replay", "feedback"}
ATTACK_NAMES = {
    "human": "Real human", "edge": "Neural TTS (Microsoft)", "sapi": "Classic TTS (Windows SAPI)",
    "gtts": "Neural TTS (Google)", "piper": "Neural TTS (Piper / VITS)", "xtts": "Voice cloning (XTTS-v2)",
    "vcpitch": "Voice changer: pitch shift", "vcgender": "Voice changer: formant / gender",
    "vcclassic": "Voice changer: speed+pitch", "vcrobot": "Voice changer: robot", "vocoder": "Vocoder resynthesis",
    "voicelab": "Neural TTS (online voice site, en / ru)",
    "replay": "AI played through a real speaker", "feedback": "User-reported mistakes", "other": "Other AI",
}


def _parts(fname):
    stem = os.path.splitext(os.path.basename(fname))[0]
    return stem.split("__", 1) if "__" in stem else [stem]


def group_of(fname):
    return _parts(fname)[0]


def is_team(fname):
    """A real recording made by the team with the laptop microphone."""
    return os.path.basename(fname).startswith(("me-", "human_", "ai_"))


def lang_of(fname):
    p = _parts(fname)
    if len(p) > 1:
        tok = p[1].split("-")
        if tok[0] in KNOWN_LANGS:
            return tok[0]
        if tok[0] == "xtts" and len(tok) > 1 and tok[1] in KNOWN_LANGS:
            return tok[1]
    g = p[0]
    t = g.split("-")
    if g.startswith("fl-") and len(t) > 1:
        return t[1]
    if g.startswith("ls-"):
        return "en"
    if g.startswith(("edge-", "gtts-", "piper-")) and len(t) > 1:
        return t[1] if t[1] in KNOWN_LANGS else "other"
    if g.startswith("sapi-"):
        return "ru" if "irina" in g else "en"
    return "team" if is_team(fname) else "other"


def attack_of(fname, label):
    if label in (0, "human"):
        return "human"
    p = _parts(fname)
    if len(p) > 1 and p[1].split("-")[0] in MANIPULATIONS:
        return p[1].split("-")[0]
    head = p[0].split("-")[0]
    return head if head in ATTACK_NAMES else "other"


def supported(fname):
    """Uzbek / English / Russian, or a team recording (other languages are skipped)."""
    lg = lang_of(fname)
    return lg not in KNOWN_LANGS or lg in LANGS


def list_audio(folder):
    """Audio files in a folder, sorted (sorting keeps file ids stable between runs)."""
    if not os.path.isdir(folder):
        return []
    return [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.lower().endswith(AUDIO_EXT)]


# ------------------------------------------------------------------ Uzbek Latin -> Cyrillic (some TTS voices read only Cyrillic)
_UZ_CYR = [("o'", "ў"), ("g'", "ғ"), ("sh", "ш"), ("ch", "ч"), ("yo", "ё"), ("yu", "ю"), ("ya", "я"), ("ye", "е"),
           ("a", "а"), ("b", "б"), ("d", "д"), ("e", "е"), ("f", "ф"), ("g", "г"), ("h", "ҳ"), ("i", "и"), ("j", "ж"),
           ("k", "к"), ("l", "л"), ("m", "м"), ("n", "н"), ("o", "о"), ("p", "п"), ("q", "қ"), ("r", "р"), ("s", "с"),
           ("t", "т"), ("u", "у"), ("v", "в"), ("x", "х"), ("y", "й"), ("z", "з"), ("c", "с"), ("w", "в"), ("'", "ъ")]


def uz_to_cyrillic(t):
    """Word-initial e -> э, other e -> е (Uzbek Cyrillic spelling)."""
    t = re.sub(r"[‘’ʻʼ`]", "'", t.lower())
    t = re.sub(r"\be", "э", t)
    for a, b in _UZ_CYR:
        t = t.replace(a, b)
    return t
