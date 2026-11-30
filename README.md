# YoloFlow

[![ci](https://github.com/czmir/YoloFlow/actions/workflows/ci.yml/badge.svg)](https://github.com/czmir/YoloFlow/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![中文说明](https://img.shields.io/badge/docs-中文-red)](README.zh-CN.md)

Self-hosted **Ultralytics YOLO workbench** for individuals and small teams: import datasets, train on CPU (or CUDA when available), track experiments and model versions, export ONNX, and run image, video, and tiled large-image inference.

**What it is:** a local engineering loop around Ultralytics — validation, job control, registry, compare, and a thin UI.

**What it is not:** a hosted SaaS, a distributed trainer, or a replacement for Ultralytics itself.

> **Licenses:** YoloFlow application code is **MIT**. Training and most inference use **Ultralytics (AGPL-3.0)**. MIT here does not relicense Ultralytics. See [Licenses](#licenses) and [NOTICE.md](NOTICE.md).

## Screenshots

![Full vs sliced inference](docs/images/ui-compare-slices.png)

[PyTorch vs ONNX](docs/images/ui-compare-onnx.png) · [Demo GIF](docs/images/inference-compare-demo.gif)

![Home](docs/images/ui-home.png) · ![Training](docs/images/ui-training.png) · ![Datasets](docs/images/ui-datasets.png) · ![Experiments](docs/images/ui-experiments.png)

<p>
  <img src="docs/images/ui-inference.png" width="48%" alt="Inference" />
  <img src="docs/images/ui-resources.png" width="48%" alt="Resources WebSocket" />
</p>

![UI walkthrough](docs/images/yoloflow-ui-demo.gif)

## Features

- **Datasets** — YOLO YAML / folder scan / zip import, validation, train-val split, previews
- **Training** — SQLite-backed queue, cancel / pause / resume, checkpoint verify, resume from `last.pt`
- **Workers** — in-process queue or standalone `worker/main.py` with CAS claim (no double-run on one job)
- **Experiments & models** — metrics, compare, registry, SHA-256, ONNX export, PT vs ONNX compare
- **Inference** — single / batch / video, class-aware tiled NMS, JSON/CSV export
- **Deploy** — optional ONNX Runtime sidecar (`deploy/ort_server`, Compose profile `ort`)
- **Ops** — job log tail + SSE, resource WebSocket; CPU CI on GitHub Actions

## Quick start

Pinned dependencies: `backend/requirements.txt` (same versions in CI).

### Linux

```bash
git clone https://github.com/czmir/YoloFlow.git
cd YoloFlow
bash scripts/setup.sh
source .venv/bin/activate
export PYTHONPATH="$(pwd)/backend"
uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
# second terminal:
cd frontend && npm run dev
```

Or `bash scripts/start-dev.sh`, then `bash scripts/verify-quickstart.sh`.

### Windows

```powershell
.\scripts\setup.ps1
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = "$PWD\backend"
.\scripts\start-dev.ps1
```

CPU-only PyTorch: see `scripts/setup.ps1` comments or the [PyTorch CPU index](https://download.pytorch.org/whl/cpu).

### Docker

```bash
docker compose up --build
# API http://127.0.0.1:8000  UI http://127.0.0.1:5173
docker compose --profile ort up ort-inference   # optional ORT sidecar
```

Compose sets `YOLOFLOW_EMBEDDED_WORKER=false` on the API so only the `worker` service claims jobs.

## Documentation

- [Architecture](docs/architecture.md) — queue, workers, inference, security defaults
- [Small-object benchmark](docs/small-object-benchmark.md) — full vs tiled example on COCO128
- [ORT sidecar](deploy/ort_server/README.md)

## API sample

```bash
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/api/v1/training/jobs \
  -H 'content-type: application/json' \
  -d '{"name":"demo","dataset_id":1,"epochs":3,"batch_size":4,"imgsz":320}'
curl -s -X POST http://127.0.0.1:8000/api/v1/inference/detect \
  -F "file=@image.jpg" -F "job_id=1"
```

Resource WebSocket: `ws://127.0.0.1:8000/ws/resources` (snapshot ~1 Hz; send `ping` → `pong`).

## Known limits

- Single-node SQLite; CAS prevents double-claim on the **same** job, not cluster scheduling.
- Pause/cancel take effect at epoch end.
- Default path targets CPU and nano-scale weights.
- Zip import and weight paths are restricted; see `docs/architecture.md`.

## Licenses

| Piece | License |
| --- | --- |
| YoloFlow (this repository) | MIT — [LICENSE](LICENSE) |
| Ultralytics | **AGPL-3.0** (or commercial license from Ultralytics) |
| Other dependencies | their upstream licenses |

Distributing a binary or network service that includes Ultralytics may trigger AGPL-3.0 source-offer obligations for that combination.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Bug reports and PRs welcome; run `pytest` and frontend build locally.

## CI

GitHub Actions: pinned CPU torch, `pytest`, `tsc`, and `vite build` (see `.github/workflows/ci.yml`).