"""Emotions in English text with the open Apache-2.0 model by Evgenii Arsentev.

    pip install -r requirements.txt
    python examples/quickstart.py "We just got the keys to our first house!" "The meeting is moved to Thursday."
    cat texts.txt | python examples/quickstart.py -        # one text per line

Without arguments it runs on a few example sentences.
Runs on CPU or on a CUDA GPU, picked automatically. Texts are cut to 128 tokens, the length the model was trained on.
"""
import os
import sys

import torch
from transformers import pipeline

MODEL = os.environ.get("MODEL", "arsentev-ai/emotion-english-alternative")
EXAMPLES = [
    "I can't believe they cancelled my flight again, this is ridiculous.",
    "Ugh, there is mold all over the bread and it smells disgusting.",
    "I heard footsteps downstairs and nobody else is home.",
    "We just got the keys to our first house!",
    "The meeting has been moved to 3 pm on Thursday.",
    "I miss my grandmother so much since she passed away.",
    "Wait, you are telling me she has been my neighbour this whole time?",
]


def main():
    args = sys.argv[1:]
    if args == ["-"]:
        texts = [line.strip() for line in sys.stdin if line.strip()]
    else:
        texts = args or EXAMPLES
    classifier = pipeline("text-classification", model=MODEL, top_k=None,
                          device=0 if torch.cuda.is_available() else -1)
    results = classifier(texts, truncation=True, max_length=128, batch_size=32)
    for text, scores in zip(texts, results):
        top = scores[0]  # top_k=None returns all 7 labels, highest score first
        rest = ", ".join(f"{s['label']} {s['score']:.3f}" for s in scores[1:3])
        print(text)
        print(f"  -> {top['label']} {top['score']:.3f}   (next: {rest})")


if __name__ == "__main__":
    main()
