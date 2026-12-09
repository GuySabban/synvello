# Contributing to Synvello

Thank you for contributing to Synvello.

## Development Setup

```bash
python3.10 -m venv .venv
.venv/bin/pip install -e ".[dev,stt]"
.venv/bin/pytest -v
```

For reproducible pinned dependencies, see `requirements.lock`.

## Licensing Rules

- Synvello core code is Apache-2.0.
- Do not add GPL/AGPL dependencies to core `[project.dependencies]`. Optional GPL components (such as `piper-tts`) must stay isolated in optional extras and be documented in `NOTICE`.
- Do not add non-permissive or gated model weights as defaults.

## Pull Request Checklist

- All tests in `tests/` pass (`pytest -v`).
- Any security or lifecycle change includes regression tests.
- Benchmark numbers cite the exact commit SHA, model endpoints, sample size, and measurement boundaries.
