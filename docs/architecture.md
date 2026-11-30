# Architecture

YoloFlow is a single-node workbench around [Ultralytics](https://github.com/ultralytics/ultralytics). Training and export call into Ultralytics; this repository owns dataset validation, job orchestration, the model registry, inference helpers, and the web UI.

## Layout

| Path | Role |
| --- | --- |
| `backend/` | FastAPI API, SQLite, embedded or external worker hook |
| `frontend/` | Vite + React UI |
| `worker/` | Optional standalone job poller |
| `deploy/ort_server/` | Optional ONNX Runtime HTTP sidecar |
| `tests/` | pytest (CPU, no GPU required) |
| `scripts/` | Setup, verification, and reproducibility helpers |

Runtime data lives under `data/` (gitignored): SQLite DB, imported datasets, per-job workspaces, uploads.

## Request flow

```mermaid
flowchart TB
  subgraph ui [React UI]
    Pages[Datasets / Training / Experiments / Inference]
  end
  subgraph api [FastAPI]
    DB[(SQLite WAL)]
    Q[Training queue + CAS claim]
    REG[Model registry]
  end
  subgraph worker [Worker optional]
    POLL[claim_pending_job]
    TRAIN[ultralytics_trainer]
  end
  ui <-->|REST + WebSocket| api
  Q --> POLL
  POLL --> TRAIN
  TRAIN --> DB
  REG --> DB
```

## Training queue

Two execution modes share the same claim function (`claim_pending_job`):

1. **Embedded worker** — API process runs `TrainingQueue.kick()` (handy for local dev).
2. **Standalone worker** — `worker/main.py` polls and claims jobs.

Docker Compose sets `YOLOFLOW_EMBEDDED_WORKER=false` on the API so only the `worker` service claims tasks.

Claiming is a compare-and-swap SQL `UPDATE` on `training_jobs` while `status = 'pending'`. Only one process wins per job row.

Pause, cancel, and resume are cooperative: `JobControlCallback` checks flags at **epoch boundaries**, not mid-batch.

Orphan recovery re-queues `running` jobs whose heartbeat is older than `YOLOFLOW_JOB_LEASE_SECONDS` (default 90s).

## Job attempt fencing

Each claim gets an attempt directory under `data/workspaces/`. Metrics, status updates, and registry writes are tied to the active attempt so a stale process cannot overwrite a newer run after lease expiry.

```mermaid
stateDiagram-v2
    [*] --> pending
    pending --> running: claim
    running --> paused: cooperative pause
    paused --> pending: unpause
    running --> pending: expired lease recovered
    running --> succeeded: fenced artifact publication
    running --> failed: training error
    running --> cancelled: cooperative cancel
    pending --> cancelled: cancel
    paused --> cancelled: cancel
```

## Inference

- **Full image** — standard Ultralytics predict path.
- **Tiled large images** — sliding windows with overlap; **class-aware NMS** suppresses duplicates within a class only.
- **ONNX** — export via registry; optional `deploy/ort_server` for HTTP detect.

See [small-object benchmark](small-object-benchmark.md) for a worked CPU example of full vs tiled inference.

## Security (single-node defaults)

There is no built-in authentication. Zip import rejects path traversal; `.pt` loads are restricted to built-in Ultralytics names or paths under `data/`. Do not expose the API on untrusted networks without a reverse proxy and auth.

## Licenses

Application code in this repository is MIT. Ultralytics is **AGPL-3.0**. See [NOTICE.md](../NOTICE.md) and the license section in [README.md](../README.md).