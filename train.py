"""Fine-tune a base model on the 7 emotion classes.

    python train.py data answerdotai/ModernBERT-base runs/v1 [waves]

A wave is one pass over data/train.jsonl, followed by the exam on data/exam.jsonl (5% held out).
The best wave by exam macro-F1 (7 classes) is saved to runs/v1/best; training stops after 2 waves without gain.
The number of waves (default 6) also sets the length of the learning-rate schedule.
Settings: LR=3e-5, BS=32, ML=128 (max tokens), bf16 autocast (AMP=0 to turn it off). Needs a CUDA GPU.
"""
import collections
import contextlib
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

AMP = os.environ.get("AMP", "1") == "1"
ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16) if AMP else contextlib.nullcontext()
D, BASE, OUT = sys.argv[1:4]
WAVES = int(sys.argv[4]) if len(sys.argv) > 4 else 6
LR = float(os.environ.get("LR", 3e-5))
BS = int(os.environ.get("BS", 32))
ML = int(os.environ.get("ML", 128))
L = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(0)
random.seed(0)
tr = [json.loads(line) for line in open(f"{D}/train.jsonl")]
ex = [json.loads(line) for line in open(f"{D}/exam.jsonl")]
cnt = collections.Counter(r["label"] for r in tr)
# class weights: square root of inverse class frequency
w = torch.tensor([(len(tr) / (7 * cnt[i])) ** 0.5 for i in range(7)], dtype=torch.float).cuda()
tok = AutoTokenizer.from_pretrained(BASE)
m = AutoModelForSequenceClassification.from_pretrained(
    BASE, num_labels=7, id2label=dict(enumerate(L)), label2id={lab: i for i, lab in enumerate(L)}).cuda()
log = open(f"{OUT}/log.txt", "a")


def say(s):
    print(s, flush=True)
    log.write(s + "\n")
    log.flush()


def predict(texts):
    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 128):
            b = tok(texts[i:i + 128], truncation=True, max_length=ML, padding=True, return_tensors="pt").to("cuda")
            with ac():
                out.append(m(**b).logits.float().cpu())
    m.train()
    return torch.cat(out).numpy()


def f1(y, p, labs):
    fs = []
    for c in labs:
        tp = sum(1 for a, b in zip(y, p) if a == c and b == c)
        fp = sum(1 for a, b in zip(y, p) if a != c and b == c)
        fn = sum(1 for a, b in zip(y, p) if a == c and b != c)
        fs.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(fs))


def exam():
    lg = predict([r["text"] for r in ex])
    p = lg.argmax(1).tolist()
    y = [r["label"] for r in ex]
    return f1(y, p, range(7)), float(np.mean([a == b for a, b in zip(y, p)]))


f0, a0 = exam()
say(f"start {BASE} train {len(tr)} exam {len(ex)} classes {dict(cnt)} LR={LR} BS={BS}")
say(f"wave 0 macroF1 {f0:.4f} acc {a0:.4f}")
opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01)
steps = WAVES * math.ceil(len(tr) / BS)
# 6% linear warm-up, then linear decay to zero
sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / (0.06 * steps)) * max(0.0, 1 - s / steps))
best, bad = -1.0, 0
for wv in range(1, WAVES + 1):
    random.shuffle(tr)
    t0 = time.time()
    tot = 0.0
    for i in range(0, len(tr), BS):
        bt = tr[i:i + BS]
        b = tok([r["text"] for r in bt], truncation=True, max_length=ML, padding=True, return_tensors="pt").to("cuda")
        with ac():
            lg = m(**b).logits.float()
        loss = F.cross_entropy(lg, torch.tensor([r["label"] for r in bt]).cuda(), weight=w, label_smoothing=0.05)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sch.step()
        opt.zero_grad()
        tot += loss.item()
    fe, ae = exam()
    say(f"wave {wv} macroF1 {fe:.4f} acc {ae:.4f} loss {tot / math.ceil(len(tr) / BS):.4f} {time.time() - t0:.0f}s")
    if fe > best:
        best, bad = fe, 0
        m.save_pretrained(f"{OUT}/best")
        tok.save_pretrained(f"{OUT}/best")
        say(f"  best wave {wv}")
    else:
        bad += 1
        if bad >= 2:
            say("stop: 2 waves without gain")
            break
say(f"RESULT best exam macroF1 {best:.4f} (before training {f0:.4f})")
