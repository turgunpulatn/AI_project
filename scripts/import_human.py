"""Step 1 - real human speech into dataset/human, from two public corpora (both CC-BY-4.0):

  FLEURS (Google), uz / ru / en   fl-<lang>-s<sentence>__<id>.wav   group = sentence (FLEURS has no speaker ids)
  LibriSpeech dev-clean, en       ls-<speaker>__<utt>.flac          group = speaker

The transcripts are written to texts/ so the AI half of the dataset (scripts/generate_ai.py) says the same
kind of sentences in the same languages: the content can never give the label away.

  python scripts/import_human.py --fleurs ../downloads_raw/fleurs --librispeech ../downloads_raw/dev-clean.tar.gz
FLEURS: <fleurs>/<code>/dev.tar.gz + dev.tsv from huggingface.co/datasets/google/fleurs;  LibriSpeech: openslr.org/12
"""
import argparse
import csv
import os
import random
import shutil
import tarfile
from collections import defaultdict

import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "dataset", "human")
FLEURS_LANGS = {"uz_uz": "uz", "ru_ru": "ru", "en_us": "en"}


def extract_once(archive, folder, marker):
    if not os.path.isdir(os.path.join(folder, marker)):
        print("extracting", os.path.basename(archive), "...")
        with tarfile.open(archive) as t:
            t.extractall(folder, filter="data")


def import_fleurs(root, per_lang, split, rnd):
    """Up to per_lang utterances of 2-25 s per language, round-robin over sentences (many sentences and speakers)."""
    csv.field_size_limit(10 ** 7)
    for code, lang in FLEURS_LANGS.items():
        d = os.path.join(root, code)
        arc, tsv = os.path.join(d, f"{split}.tar.gz"), os.path.join(d, f"{split}.tsv")
        if not (os.path.exists(arc) and os.path.exists(tsv)):
            print(f"{code}: missing, skipped")
            continue
        extract_once(arc, d, split)
        by_sent, texts = defaultdict(list), set()
        for r in csv.reader(open(tsv, encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(r) >= 3:
                texts.add(r[2].strip())
                if os.path.exists(os.path.join(d, split, r[1])):
                    by_sent[r[0]].append(os.path.join(d, split, r[1]))
        for v in by_sent.values():
            rnd.shuffle(v)
        sids = list(by_sent)
        rnd.shuffle(sids)
        n, k = 0, 0
        while n < per_lang and any(by_sent[s] for s in sids):
            s = sids[k % len(sids)]
            k += 1
            if by_sent[s]:
                p = by_sent[s].pop()
                if 2.0 <= sf.info(p).duration <= 25.0:
                    dst = os.path.join(OUT, f"fl-{lang}-s{s}__{os.path.splitext(os.path.basename(p))[0]}.wav")
                    if not os.path.exists(dst):
                        shutil.copy(p, dst)
                    n += 1
        suffix = "" if split == "dev" else "_" + split
        with open(os.path.join(ROOT, "texts", f"tts_texts_{lang}_fleurs{suffix}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(sorted(t for t in texts if 3 <= len(t.split()) <= 40)))
        print(f"FLEURS {code}: {n} utterances from {len(by_sent)} sentences")


def import_librispeech(archive, per_speaker, rnd):
    """Up to per_speaker utterances of 2-15 s per speaker; the transcripts of the OTHER utterances become TTS text."""
    folder = os.path.join(os.path.dirname(ROOT), "downloads_raw", "librispeech")
    extract_once(archive, folder, "LibriSpeech")
    base = os.path.join(folder, "LibriSpeech")
    split = next(d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d)))
    utts = defaultdict(list)                              # speaker -> [(path, text)]
    for dirpath, _, files in os.walk(os.path.join(base, split)):
        for f in files:
            if f.endswith(".trans.txt"):
                for line in open(os.path.join(dirpath, f), encoding="utf-8"):
                    uid, text = line.strip().split(" ", 1)
                    utts[uid.split("-")[0]].append((os.path.join(dirpath, uid + ".flac"), text))
    copied, texts = 0, []
    for spk, items in sorted(utts.items()):
        rnd.shuffle(items)
        n = 0
        for path, text in items:
            if n < per_speaker and 2.0 <= sf.info(path).duration <= 15.0:
                shutil.copy(path, os.path.join(OUT, f"ls-{spk}__{os.path.splitext(os.path.basename(path))[0]}.flac"))
                n += 1
            elif 4 <= len(text.split()) <= 30:
                texts.append(text.capitalize() + ".")
        copied += n
    rnd.shuffle(texts)
    with open(os.path.join(ROOT, "texts", "tts_texts_en.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(texts))
    print(f"LibriSpeech: {copied} utterances from {len(utts)} speakers, {len(texts)} unused transcripts -> texts/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fleurs", help="folder with <code>/dev.tar.gz + dev.tsv")
    ap.add_argument("--fleurs-per-lang", type=int, default=350)
    ap.add_argument("--fleurs-split", default="dev", choices=["dev", "train", "test"])
    ap.add_argument("--librispeech", help="dev-clean.tar.gz")
    ap.add_argument("--per-speaker", type=int, default=25)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.fleurs:
        import_fleurs(a.fleurs, a.fleurs_per_lang, a.fleurs_split, random.Random(42))
    if a.librispeech:
        import_librispeech(a.librispeech, a.per_speaker, random.Random(42))
    if not (a.fleurs or a.librispeech):
        ap.print_help()


if __name__ == "__main__":
    main()
