# Contributing

Thanks for helping improve YoloFlow.

## Setup

```bash
bash scripts/setup.sh
source .venv/bin/activate
export PYTHONPATH="$(pwd)/backend"
cd frontend && npm install && cd ..
```

## Checks before a PR

```bash
pytest
cd frontend && npm run build
```

CI runs the same on GitHub Actions (CPU PyTorch, pinned `backend/requirements.txt`).

## Scope

- Keep changes focused; avoid drive-by refactors.
- Training behavior changes often touch AGPL-licensed Ultralytics — document user-visible impact in the PR.
- Do not commit weights, datasets, SQLite DBs, or local acceptance dumps under `data/`.

## Security

This project ships without authentication for local/dev use. If you change defaults that bind services to non-loopback interfaces, call that out in the PR.