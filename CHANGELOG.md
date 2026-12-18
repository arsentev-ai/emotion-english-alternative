# Changelog

All notable changes to this project are listed here. Versions follow [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-18

First release.

### Added
- Model weights (`model.safetensors`, float32, 150M parameters), fine-tuned from answerdotai/ModernBERT-base
  on GoEmotions, XED English and synthetic sentences. SHA-256: `b7738aadbc08021c9cb82f363068eaacf73603c6da21938f3ff4e0df3568f65a`.
- The same seven labels and pipeline call as j-hartmann/emotion-english-distilroberta-base (drop-in replacement).
- Works with transformers 4.48.0 and newer (tested with 4.48.0 and 5.27.1).
- Evaluation on GoEmotions, tweet_eval, MELD, DailyDialog and dair-ai/emotion against the original; all numbers in `results.json`.
- `evaluate.py`, `prepare_data.py`, `train.py`.
- `examples/quickstart.py`, model card, `CITATION.cff`, `SECURITY.md`, `CONTRIBUTING.md`, issue templates.
