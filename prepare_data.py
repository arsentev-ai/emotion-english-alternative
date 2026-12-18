"""Training pool and test sets for the 7-class English emotion model (the same classes as
j-hartmann/emotion-english-distilroberta-base): anger, disgust, fear, joy, neutral, sadness, surprise.

Training (commercial-friendly licenses only):
  * GoEmotions train + validation (Apache-2.0), mapped to Ekman's six emotions + neutral;
  * XED English (CC BY 4.0, Ohman et al. 2020), emotion lines and neutral lines.
5% of the pool is held out as the exam that picks the best training wave.
Training texts are cleaned (punctuation spacing normalised, see clean()); test texts keep their original form,
only whitespace is normalised (see ws()).

Test sets (scored once, never used for training): GoEmotions test (with the authors' Ekman mapping), MELD test (GPL-3.0),
DailyDialog test (CC BY-NC-SA 4.0), dair-ai/emotion test (research and education only), tweet_eval emotion test.

    python prepare_data.py data      ->  data/train.jsonl, data/exam.jsonl, data/foreign.json

The synthetic sentences that were also used for the released model are not distributed (see README, Reproduce).
"""
import collections
import csv
import io
import json
import os
import random
import re
import sys
import urllib.request
import zipfile

from datasets import load_dataset

O = sys.argv[1]
os.makedirs(O, exist_ok=True)
random.seed(11)
L = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
EK = {"anger": ["anger", "annoyance"], "disgust": ["disgust"], "fear": ["fear", "nervousness"],
      "joy": ["joy", "amusement", "excitement", "gratitude", "love", "admiration"],
      "sadness": ["sadness", "disappointment", "grief", "remorse"],
      "surprise": ["surprise"], "neutral": ["neutral"]}
# Ambiguous GoEmotions labels (approval, disapproval, realization, confusion, curiosity, caring, desire, optimism,
# pride, relief, embarrassment) are dropped: in the usual GoEmotions-to-Ekman mapping they turn questions into
# "surprise" and politeness into "joy".
fine2ek = {f: e for e, fs in EK.items() for f in fs}
# Test set only: the Ekman mapping published by the GoEmotions authors (google-research/goemotions,
# data/ekman_mapping.json); comments whose labels fall into more than one Ekman class are left out
# (4,968 of the 5,427 test comments).
EKMAN_OFFICIAL = {"anger": ["anger", "annoyance", "disapproval"], "disgust": ["disgust"], "fear": ["fear", "nervousness"],
                  "joy": ["joy", "amusement", "approval", "excitement", "gratitude", "love", "optimism", "relief", "pride",
                          "admiration", "desire", "caring"],
                  "sadness": ["sadness", "disappointment", "embarrassment", "grief", "remorse"],
                  "surprise": ["surprise", "realization", "confusion", "curiosity"], "neutral": ["neutral"]}
official2ek = {f: e for e, fs in EKMAN_OFFICIAL.items() for f in fs}
# DailyDialog: the authors' download link no longer serves the file; the Internet Archive keeps a copy of the same URL.
DAILYDIALOG_URLS = ["http://yanran.li/files/ijcnlp_dailydialog.zip",
                    "https://web.archive.org/web/20210805035316id_/http://yanran.li/files/ijcnlp_dailydialog.zip"]


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=120).read()


def clean(t):
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r" ([.,!?;:%)\]])", r"\1", t)
    t = re.sub(r"([(\[]) ", r"\1", t)
    t = re.sub(r" (n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", t)
    return t


def ws(t):
    # test sets keep their original form: only whitespace is normalised
    return re.sub(r"\s+", " ", t).strip()


def spaced(t):
    # the same sentence with spaces around punctuation, as in subtitles and DailyDialog:
    # this surface feature must not carry the label
    t = re.sub(r"([.,!?;:])", r" \1 ", t)
    t = re.sub(r"(n't|'s|'re|'ve|'ll|'d|'m)\b", r" \1", t)
    return re.sub(r"\s+", " ", t).strip()


def goemo(split, mapping=fine2ek, prep=clean):
    d = load_dataset("google-research-datasets/go_emotions", "simplified", split=split)
    names = d.features["labels"].feature.names
    out = []
    for r in d:
        fs = [names[i] for i in r["labels"]]
        if any(f not in mapping for f in fs):
            continue
        ek = {mapping[f] for f in fs}
        if len(ek) == 1:
            out.append((prep(r["text"]), L.index(ek.pop())))
    return out


pool = [(t, y, "goemo") for t, y in goemo("train") + goemo("validation")]
# XED en: 1 anger 2 anticipation 3 disgust 4 fear 5 joy 6 sadness 7 surprise 8 trust
xm = {1: "anger", 3: "disgust", 4: "fear", 5: "joy", 6: "sadness", 7: "surprise"}
xed = get("https://raw.githubusercontent.com/Helsinki-NLP/XED/master/AnnotatedData/en-annotated.tsv").decode("utf8")
nx = 0
for line in xed.splitlines():
    if "\t" not in line:
        continue
    t, labs = line.rsplit("\t", 1)
    try:
        ls = {int(x) for x in labs.split(",")}
    except ValueError:
        continue
    ek = {xm[x] for x in ls if x in xm}
    if len(ek) == 1 and not (ls - set(xm)) and len(t.split()) >= 3:
        pool.append((clean(t), L.index(ek.pop()), "xed"))
        nx += 1
neu = get("https://raw.githubusercontent.com/Helsinki-NLP/XED/master/AnnotatedData/neu_en.txt").decode("utf8")
nn = 0
for line in neu.splitlines():
    t = line.split("\t")[-1] if "\t" in line else line
    if len(t.split()) >= 3:
        pool.append((clean(t), L.index("neutral"), "xed"))
        nn += 1
seen, P = set(), []
for t, y, s in pool:
    k = t.lower()
    if t and k not in seen:
        seen.add(k)
        P.append({"text": t, "label": y, "src": s})
random.shuffle(P)
ne = len(P) // 20
for r in P[ne:]:
    if random.random() < 0.25:
        r["text"] = spaced(r["text"])
for name, rows in (("exam", P[:ne]), ("train", P[ne:])):
    with open(f"{O}/{name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
print("pool", len(P), "xed emotion", nx, "xed neutral", nn, "exam", ne, collections.Counter(L[r["label"]] for r in P))

# --- test sets (evaluation only) ---
F = {}
F["goemotions_test"] = [{"text": t, "label": y} for t, y in goemo("test", official2ek, ws)]
try:
    raw = get("https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/test_sent_emo.csv").decode("utf8", "replace")
    F["meld_test"] = [{"text": ws(r["Utterance"].replace("\x92", "'")), "label": L.index(r["Emotion"])}
                      for r in csv.DictReader(io.StringIO(raw)) if r["Emotion"] in L]
except Exception as e:
    print("MELD not available:", e)
try:
    for url in DAILYDIALOG_URLS:
        blob = get(url)
        if blob[:2] == b"PK":
            break
    z = zipfile.ZipFile(io.BytesIO(blob))
    inner = zipfile.ZipFile(io.BytesIO(z.read("ijcnlp_dailydialog/test.zip")))
    names = inner.namelist()
    tx = [n for n in names if n.endswith("dialogues_test.txt")][0]
    em = [n for n in names if n.endswith("dialogues_emotion_test.txt")][0]
    dm = {0: "neutral", 1: "anger", 2: "disgust", 3: "fear", 4: "joy", 5: "sadness", 6: "surprise"}
    out = []
    for dl, el in zip(inner.read(tx).decode("utf8").splitlines(), inner.read(em).decode("utf8").splitlines()):
        us = [u for u in dl.split("__eou__") if u.strip()]
        es = el.split()
        for u, e in zip(us, es):
            out.append({"text": ws(u), "label": L.index(dm[int(e)])})
    F["dailydialog_test"] = out
except Exception as e:
    print("DailyDialog not available:", e)
d = load_dataset("dair-ai/emotion", "split", split="test")
dmap = {0: "sadness", 1: "joy", 2: "joy", 3: "anger", 4: "fear", 5: "surprise"}  # love -> joy
F["dair_emotion_test"] = [{"text": r["text"], "label": L.index(dmap[r["label"]])} for r in d]
d = load_dataset("cardiffnlp/tweet_eval", "emotion", split="test")
tmap = {0: "anger", 1: "joy", 2: "joy", 3: "sadness"}  # optimism -> joy
F["tweeteval_emotion_test"] = [{"text": r["text"], "label": L.index(tmap[r["label"]])} for r in d]
json.dump(F, open(f"{O}/foreign.json", "w"))
print({k: len(v) for k, v in F.items()})
