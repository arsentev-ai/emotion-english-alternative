# Contributing

Thank you for helping. The most useful contributions, in order:

1. **Independent results.** Tested the model on your own texts or re-ran [`evaluate.py`](evaluate.py)?
   Open an [independent result](https://github.com/arsentev-ai/emotion-english-alternative/issues/new?template=reproduction.yml) report.
   Matching and non-matching numbers are both welcome.
2. **Wrong predictions and bugs** in loading, inference or the scripts: [bug report](https://github.com/arsentev-ai/emotion-english-alternative/issues/new?template=bug_report.yml)
   (what you ran, what you got, what you expected; share texts only if you are allowed to share them publicly).
3. **Pull requests** for the scripts, documentation and integrations.

## Pull requests

- Keep changes small and focused; one topic per PR.
- If a change affects a reported number, include the command and its full output.
- Do not change the pinned versions in `requirements*.txt` without re-running what they pin.
- Run the script you changed at least once (`python examples/quickstart.py` is a quick end-to-end check).
- Never include personal data or texts you are not allowed to share.

## Versioning

[Semantic Versioning](https://semver.org/): new weights = minor or major version; documentation and tooling only = patch version.
Every release has a tag, a GitHub release and an entry in [`CHANGELOG.md`](CHANGELOG.md).

## Security

See [`SECURITY.md`](SECURITY.md). Please report vulnerabilities privately, not in public issues.
