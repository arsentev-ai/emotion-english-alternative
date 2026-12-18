<p align="center">
  <img alt="Emotion English by Evgenii Arsentev: open Apache-2.0 alternative to emotion-english-distilroberta-base" src="assets/banner.png" width="100%">
</p>

# Emotion English — open Apache-2.0 alternative to j-hartmann/emotion-english-distilroberta-base (7 Ekman emotions)

**An open alternative to j-hartmann/emotion-english-distilroberta-base that you can use in commercial products (the original has no license), with higher macro-F1 on 4 of 5 public test sets: it finds anger, disgust, fear, joy, neutral, sadness and surprise in English text. By Evgenii Arsentev.** Same seven labels and the same `pipeline("text-classification", ...)` call as [j-hartmann/emotion-english-distilroberta-base](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base), so switching is a one-line change. The original is behind on GoEmotions, tweet_eval, MELD and DailyDialog, and ahead on dair-ai/emotion, a dataset it was trained on.

<p align="center">
  <a href="https://huggingface.co/arsentev-ai/emotion-english-alternative"><img alt="Hugging Face model" src="https://img.shields.io/badge/%F0%9F%A4%97%20model-emotion--english--alternative-ffcc4d"></a>
  <a href="https://github.com/arsentev-ai/emotion-english-alternative"><img alt="GitHub code and evaluation" src="https://img.shields.io/badge/GitHub-code%20%26%20evaluation-24292f?logo=github"></a>
  <a href="CHANGELOG.md"><img alt="Version 1.0.0" src="https://img.shields.io/badge/version-1.0.0-59636e"></a>
  <a href="https://doi.org/10.5281/zenodo.25379591"><img alt="DOI 10.5281/zenodo.25379591" src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25379591-2a78d6"></a>
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-2a78d6">
  <img alt="Commercial use allowed" src="https://img.shields.io/badge/commercial%20use-allowed-1baf7a">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776ab?logo=python&logoColor=white">
  <img alt="transformers 4.48 or newer" src="https://img.shields.io/badge/transformers-%E2%89%A54.48-59636e">
  <img alt="Macro-F1 0.757 on tweet_eval emotion" src="https://img.shields.io/badge/macro--F1%20tweet__eval-0.757-59636e">
  <img alt="150M parameters" src="https://img.shields.io/badge/parameters-150M-59636e">
  <img alt="Weights: safetensors" src="https://img.shields.io/badge/weights-safetensors-59636e">
</p>

## TL;DR

- **What:** emotion classification of English text into Ekman's six basic emotions plus neutral: anger, disgust, fear, joy, neutral, sadness, surprise. One score per label, summing to 1.
- **License:** **Apache-2.0**, commercial use allowed. j-hartmann/emotion-english-distilroberta-base has no license, so it grants no permission to use it in a product.
- **Drop-in:** the same labels in the same order and the same `pipeline("text-classification", model=..., top_k=None)` call; change the model name and nothing else.
- **Quality:** macro-F1 **0.538** vs 0.418 on GoEmotions, **0.757** vs 0.671 on tweet_eval, **0.368** vs 0.357 on MELD, **0.305** vs 0.282 on DailyDialog; **0.679 vs 0.849 on dair-ai/emotion, where the original is better** (it was trained on that dataset).
- **Model:** fine-tuned from [answerdotai/ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base) (Apache-2.0) on GoEmotions (Apache-2.0), XED English (CC BY 4.0) and synthetic sentences. 150M parameters, about 3 times slower than the 82M original.

## At a glance

| | |
|---|---|
| Task | Emotion classification, single label, 7 classes |
| Labels | `anger`, `disgust`, `fear`, `joy`, `neutral`, `sadness`, `surprise` (the same as j-hartmann/emotion-english-distilroberta-base) |
| Language | English |
| Input | Text; trained and evaluated on up to 128 tokens (a sentence or a short post) |
| Output | A score for each of the 7 labels (softmax) |
| Architecture | ModernBERT-base encoder, mean pooling, linear classifier |
| Parameters | 150M |
| Weights | `model.safetensors`, float32, 598 MB |
| Macro-F1 | GoEmotions **0.538** · tweet_eval **0.757** · MELD **0.368** · DailyDialog **0.305** · dair-ai/emotion 0.679 |
| Requirements | `transformers>=4.48.0` (tested with 4.48.0 and 5.27.1, identical scores) |
| License | Apache-2.0 (base model Apache-2.0, training data Apache-2.0 and CC BY 4.0, see [NOTICE](NOTICE)) |
| Commercial use | yes |
| Author | Evgenii Arsentev ([ORCID 0000-0002-9120-7298](https://orcid.org/0000-0002-9120-7298)) |

## Results

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/chart-results-dark.svg">
    <img alt="Macro-F1, this model vs j-hartmann/emotion-english-distilroberta-base: GoEmotions 0.538 vs 0.418, tweet_eval 0.757 vs 0.671, MELD 0.368 vs 0.357, DailyDialog 0.305 vs 0.282, dair-ai/emotion 0.679 vs 0.849." src="assets/chart-results-light.svg" width="100%">
  </picture>
</p>

Macro-F1 (higher is better) on the test split of each set. Same script, same texts and same rules for both models.

| Test set | Classes | This model (Apache-2.0) | [j-hartmann](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base) (no license) |
|---|---|---|---|
| GoEmotions test ¹, Reddit comments (n = 4,968) | 7 | **0.538** | 0.418 |
| tweet_eval emotion test, tweets (n = 1,421) | 3 | **0.757** | 0.671 |
| MELD test, TV-series dialogue (n = 2,610) | 7 | **0.368** | 0.357 |
| DailyDialog test, everyday dialogue (n = 7,740) | 7 | **0.305** | 0.282 |
| dair-ai/emotion test ², "i feel ..." posts (n = 2,000) | 5 | 0.679 | **0.849** |
| Mean of the five | | **0.529** | 0.515 |

¹ home set of this model: trained on the GoEmotions train split, test held out. ² home set of j-hartmann: dair-ai/emotion is in its training data.

**The fair reading.** Each model has one home set. GoEmotions is ours (we trained on its train split), dair-ai/emotion is the original's. tweet_eval, MELD and DailyDialog were not used to train this model, and it is ahead on all three: +0.086, +0.011 and +0.023. On MELD and DailyDialog the gap is small, so call it on par or better there, not a clear win. Note also that the original's card lists GoEmotions, MELD and SemEval-2018 tweets among its own training sources, without saying which splits it held out.

**Where it loses: dair-ai/emotion.** The original scores 0.849 there, this model 0.679. dair-ai/emotion is part of the original's training data; we did not train on it (its license allows research and education only). Read the [Limitations](#limitations) before choosing.

Accuracy of this model, for reference: GoEmotions 0.644, tweet_eval 0.759, MELD 0.503, DailyDialog 0.631, dair-ai/emotion 0.736.

### Evaluation protocol

- **Label mapping to the 7 shared classes:** love → joy in dair-ai/emotion, optimism → joy in tweet_eval. GoEmotions test uses the Ekman mapping published by the GoEmotions authors (for example annoyance → anger, curiosity → surprise, approval → joy) and keeps the 4,968 of 5,427 test comments whose labels fall into one Ekman class. Training used a stricter mapping that drops ambiguous labels such as approval or curiosity.
- **Classes per set:** tweet_eval has 4 labels (anger, joy, optimism, sadness), so 3 classes after the mapping; dair-ai/emotion has 6 labels, so 5 classes, with no neutral and no disgust. For both models the prediction is the highest-scoring class among the classes that exist in the set.
- **Metric:** macro-F1 over the classes of the set, so rare emotions count as much as frequent ones.
- **Texts as published:** test texts keep their original form, only whitespace is normalised (DailyDialog and MELD keep their spaces before punctuation). DailyDialog comes from the authors' download link or, since that link no longer serves the file, from its Internet Archive copy.
- **Same conditions for every model:** same script ([`evaluate.py`](evaluate.py)), same texts ([`prepare_data.py`](prepare_data.py)), texts cut to 128 tokens. All numbers are in [`results.json`](results.json).
- **Re-run before release:** `prepare_data.py` + `evaluate.py` from this repository, run again on CPU, gave every number in the table above for both models.

## Example output

Real output of [`examples/quickstart.py`](examples/quickstart.py) on sentences written for this page (each text, then the top label and score and the next two):

```
I can't believe they cancelled my flight again, this is ridiculous.
  -> anger 0.581   (next: surprise 0.262, disgust 0.069)
Ugh, there is mold all over the bread and it smells disgusting.
  -> disgust 0.975   (next: fear 0.006, surprise 0.005)
I heard footsteps downstairs and nobody else is home.
  -> fear 0.684   (next: surprise 0.191, neutral 0.053)
We just got the keys to our first house!
  -> joy 0.828   (next: neutral 0.095, surprise 0.033)
The meeting has been moved to 3 pm on Thursday.
  -> neutral 0.879   (next: disgust 0.034, sadness 0.022)
I miss my grandmother so much since she passed away.
  -> sadness 0.946   (next: fear 0.014, joy 0.014)
Wait, you are telling me she has been my neighbour this whole time?
  -> surprise 0.943   (next: anger 0.024, neutral 0.017)
```

All seven sentences get the emotion a reader would give them. The first one also gets some `surprise` (0.26): the model spreads its score when a sentence carries two feelings.

## Quick start

```
pip install -r requirements.txt    # torch, transformers (tested versions pinned)
python examples/quickstart.py "We just got the keys to our first house!"
```

The code below is the same as in the original model card, with the model name changed:

```python
from transformers import pipeline

classifier = pipeline("text-classification",
                      model="arsentev-ai/emotion-english-alternative", top_k=None)
classifier("I love this!")
```

Output (scores rounded to 4 decimals):

```python
[[{'label': 'joy', 'score': 0.9338},
  {'label': 'disgust', 'score': 0.0188},
  {'label': 'fear', 'score': 0.0124},
  {'label': 'anger', 'score': 0.0113},
  {'label': 'surprise', 'score': 0.0113},
  {'label': 'neutral', 'score': 0.0067},
  {'label': 'sadness', 'score': 0.0057}]]
```

- **transformers version:** 4.48.0 or newer (the first release with ModernBERT). Tested with 4.48.0 and 5.27.1; the scores are identical.
- **Coming from the original's `return_all_scores=True`:** it still works on transformers 4.x (with a deprecation warning), but transformers 5.x ignores it and returns only the top label. Use `top_k=None`, which works on both and returns all seven labels, highest score first.
- **Long texts:** the model was trained on up to 128 tokens. For longer texts pass `truncation=True, max_length=128`, or split the text into sentences and score each one.

## Use it for / do not use it for

| Use it for | Do not use it for |
|---|---|
| Commercial products, where a model without a license cannot be used | Decisions about a single person: hiring, credit, health, policing |
| Emotion tags for English reviews, support tickets, chat messages and social posts | Diagnosing mental health or measuring how someone "really" feels |
| Dashboards that count emotions over many texts | Non-English text: trained and tested on English only |
| Annotating, filtering and balancing text datasets | Long documents in one piece (see the 128-token note above) |

## Limitations

- **dair-ai/emotion favours the original:** it is in the original's training data, hence its 0.849. Its license allows research and education only, so we did not train on it. We wrote synthetic sentences from scratch in a similar short first-person form ("i feel ..."); that raised our score on it from 0.55 to 0.68. No dair-ai/emotion text was used: every synthetic sentence was compared with all dair-ai/emotion splits, and the 2 that shared 8 words in a row were removed.
- **Bigger and slower:** 150M parameters against 82M; about 3 times slower than the original.
- **MELD and DailyDialog are hard for both models:** they are single lines from conversations, scored without the conversation around them. DailyDialog is almost all neutral, which is why accuracy there (0.631) is far above macro-F1 (0.305).
- **Different classes per test set:** tweet_eval has 4 labels (anger, joy, optimism counted as joy, sadness), dair-ai/emotion has 6 (love counted as joy; no neutral and no disgust). Both models are scored the same way, but these numbers do not measure all seven classes.
- **The test sets were looked at during development:** results on them were checked after 5 training runs (three times while finding errors in the training data, then after each run that added synthetic sentences). The best wave within a run was always picked by our own held-out exam, and the last three variants of the training settings were chosen by the exam alone, without looking at the test sets.
- **GoEmotions is our home set** (trained on its train split, test held out), so the 0.538 vs 0.418 there is not an independent comparison.
- **English only; up to 128 tokens.** One label per text: mixed feelings are spread over several scores, not returned as several labels.

## Reproduce

The training and evaluation code is in this repository; the data comes from public datasets.

```
pip install -r requirements-train.txt
python prepare_data.py data                               # pool, 5% exam, 5 test sets
python train.py data answerdotai/ModernBERT-base runs/v1  # needs a CUDA GPU
python evaluate.py data/foreign.json runs/v1/best \
    arsentev-ai/emotion-english-alternative \
    j-hartmann/emotion-english-distilroberta-base
```

- **Base model:** answerdotai/ModernBERT-base.
- **Loss and optimiser:** cross-entropy with class weights (square root of inverse class frequency), label smoothing 0.05; AdamW, learning rate 3e-5, batch 32, 6% warm-up then linear decay, texts up to 128 tokens, bf16.
- **Waves:** one wave is one pass over the training data, followed by an exam on 5% of the pool held out (3,048 sentences). The best wave is kept; training stops after 2 waves without gain. The best was wave 2, exam macro-F1 0.7367. Each wave took about 3 minutes on one GPU.
- **Training data, commercial licenses only:**
  - [GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions) train and validation (Apache-2.0): only comments whose labels map to one Ekman class without doubt; labels that cannot be mapped that way are dropped.
  - [XED](https://github.com/Helsinki-NLP/XED) English (CC BY 4.0, Öhman et al. 2020): emotion lines and neutral lines. Punctuation was normalised, and 25% of the lines of every class were re-spaced the way subtitles are ("word , word ."). Without that, the model learned that a space before punctuation means an emotion.
  - ~11.3k synthetic sentences written from scratch by an LLM (Claude Haiku); no dair-ai/emotion texts were used
- **Evaluation only:** dair-ai/emotion, MELD and DailyDialog (research-only, GPL and NC-SA licenses), tweet_eval and the GoEmotions test split were never used for training.
- **What a rerun gives:** `prepare_data.py` rebuilds the five test sets and the GoEmotions + XED training pool exactly as they were used for this release (checked file by file). The synthetic sentences are not distributed, so a model trained on that pool alone is not this model; it was not evaluated for this release, and since the synthetic sentences raised the dair-ai/emotion score from 0.55 to 0.68 during development, expect a lower score there. Other GPUs and library versions can also change the last digit.

## Data and licenses

| Component | Source | License | Used for |
|---|---|---|---|
| Base model | [answerdotai/ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base) | Apache-2.0 | starting weights |
| Training data | [GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions), Demszky et al. 2020 | Apache-2.0 | training and held-out exam |
| Training data | [XED](https://github.com/Helsinki-NLP/XED) English, Öhman et al. 2020; labels mapped to Ekman classes, punctuation normalised | CC BY 4.0 | training and held-out exam |
| Training data | Synthetic English sentences (see Reproduce) | made for this model, not distributed | training and held-out exam |
| Test sets | GoEmotions test, [tweet_eval](https://huggingface.co/datasets/cardiffnlp/tweet_eval) emotion, [MELD](https://github.com/declare-lab/MELD), [DailyDialog](https://huggingface.co/datasets/li2017dailydialog/daily_dialog), [dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion) | Apache-2.0 / see source / GPL-3.0 / CC BY-NC-SA 4.0 / research and education only | evaluation only, not redistributed |
| This model | weights, code, model card | **Apache-2.0** | you |

**Not used:** the original model or its outputs (neither as a teacher nor for labels), and no text from dair-ai/emotion, MELD or DailyDialog in training.

XED is used under CC BY 4.0: Emily Öhman, Marc Pàmies, Kaisla Kajava and Jörg Tiedemann. 2020. *XED: A Multilingual Dataset for Sentiment Analysis and Emotion Detection.* COLING 2020. https://github.com/Helsinki-NLP/XED

## Files

- [`examples/quickstart.py`](examples/quickstart.py): emotions for your own texts (CPU or GPU).
- [`evaluate.py`](evaluate.py): the scoring script for this model and the original.
- [`prepare_data.py`](prepare_data.py), [`train.py`](train.py): data and training.
- [`results.json`](results.json): all numbers from this page.
- [`requirements.txt`](requirements.txt) (inference), [`requirements-train.txt`](requirements-train.txt) (data, training, evaluation).
- [`CHANGELOG.md`](CHANGELOG.md), [`CITATION.cff`](CITATION.cff), [`CONTRIBUTING.md`](CONTRIBUTING.md), [`SECURITY.md`](SECURITY.md).

## Support and contributing

- **Wrong prediction or a bug?** [Open a bug report](https://github.com/arsentev-ai/emotion-english-alternative/issues/new?template=bug_report.yml).
- **Tested it on your own data?** Share the numbers, matching or not, with the [independent result](https://github.com/arsentev-ai/emotion-english-alternative/issues/new?template=reproduction.yml) template.
- **Vulnerability?** Report privately, see [`SECURITY.md`](SECURITY.md). Pull requests: see [`CONTRIBUTING.md`](CONTRIBUTING.md).

## License

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). The base model [answerdotai/ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base) is Apache-2.0; the training data is GoEmotions (Apache-2.0) and XED English (CC BY 4.0). This model is independent and is not affiliated with or endorsed by the author of j-hartmann/emotion-english-distilroberta-base; that model is named only to describe what this model can replace.

## Citation

```bibtex
@software{arsentev_2026_emotion_english_alternative,
  author  = {Arsentev, Evgenii},
  title   = {Emotion English: an open Apache-2.0 alternative to emotion-english-distilroberta-base (7 Ekman emotions)},
  year    = {2026},
  version = {1.0.0},
  doi     = {10.5281/zenodo.25379591},
  url     = {https://huggingface.co/arsentev-ai/emotion-english-alternative}
}
```

## Author

Evgenii Arsentev ([ORCID 0000-0002-9120-7298](https://orcid.org/0000-0002-9120-7298)), researcher and developer of open-source AI tools. More models: [huggingface.co/arsentev-ai](https://huggingface.co/arsentev-ai) · code: [github.com/arsentev-ai](https://github.com/arsentev-ai) · [arsentev.ai](https://arsentev.ai)
