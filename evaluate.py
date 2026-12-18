"""Score emotion models on the five public test sets, once, with the same rules for every model.

    python prepare_data.py data
    python evaluate.py data/foreign.json arsentev-ai/emotion-english-alternative j-hartmann/emotion-english-distilroberta-base

Model labels are mapped to the 7 shared classes by name (anger, disgust, fear, joy, neutral, sadness, surprise).
Where a test set lacks some classes (dair-ai/emotion has no neutral or disgust; tweet_eval has only anger, joy and
sadness after optimism -> joy), the prediction is the argmax over the classes present in that set, for every model.
Metric: macro-F1 over those classes; accuracy is printed too. Texts are cut to 128 tokens.
All numbers are written to results-local.json.
"""
import json
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

L = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def f1(y, p, labs):
    fs = []
    for c in labs:
        tp = sum(1 for a, b in zip(y, p) if a == c and b == c)
        fp = sum(1 for a, b in zip(y, p) if a != c and b == c)
        fn = sum(1 for a, b in zip(y, p) if a == c and b != c)
        fs.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(fs))


def main():
    sets = json.load(open(sys.argv[1]))
    res = {}
    for mid in sys.argv[2:]:
        tok = AutoTokenizer.from_pretrained(mid)
        m = AutoModelForSequenceClassification.from_pretrained(mid).to(DEVICE).eval()
        idx = [[i for i, n in m.config.id2label.items() if n.lower() == lab][0] for lab in L]
        npar = sum(p.numel() for p in m.parameters()) / 1e6
        for name, rows in sets.items():
            labs = sorted({r["label"] for r in rows})
            t0 = time.time()
            lg = []
            with torch.no_grad():
                for i in range(0, len(rows), 128):
                    b = tok([r["text"] for r in rows[i:i + 128]], truncation=True, max_length=128, padding=True,
                            return_tensors="pt").to(DEVICE)
                    lg.append(m(**b).logits.float().cpu())
            lg = torch.cat(lg)[:, idx].numpy()
            mask = np.full(7, -1e9)
            mask[labs] = 0
            p = (lg + mask).argmax(1).tolist()
            y = [r["label"] for r in rows]
            r = {"macroF1": round(f1(y, p, labs), 4), "acc": round(float(np.mean([a == b for a, b in zip(y, p)])), 4), "n": len(rows)}
            res.setdefault(mid, {})[name] = r
            print(f"{mid} | {name} | macroF1 {r['macroF1']:.4f} | acc {r['acc']:.4f} | n {len(rows)} | "
                  f"{npar:.0f}M params | {time.time() - t0:.1f} s", flush=True)
    json.dump(res, open("results-local.json", "w"), indent=1)


if __name__ == "__main__":
    main()
