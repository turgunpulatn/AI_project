"""Latin Uzbek -> Cyrillic Uzbek (some TTS voices only read Cyrillic)."""
import re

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
