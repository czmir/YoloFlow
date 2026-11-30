# YoloFlow

[![ci](https://github.com/czmir/YoloFlow/actions/workflows/ci.yml/badge.svg)](https://github.com/czmir/YoloFlow/actions/workflows/ci.yml)
[English](README.md)

面向个人与小团队的**自托管 Ultralytics YOLO 工作台**：导入数据集、在 CPU（或 CUDA）上训练、管理实验与模型版本、导出 ONNX，支持图片 / 视频 / 大图切片推理。

**是什么：** 围绕 Ultralytics 的本地工程闭环（校验、任务队列、注册、对比、薄 UI）。

**不是什么：** 托管 SaaS、分布式训练框架、或 Ultralytics 的替代品。

> **许可：** 本仓库应用代码为 **MIT**；训练与大部分推理依赖 **Ultralytics（AGPL-3.0）**。MIT 不能将 Ultralytics 再许可为 MIT。见下方「许可证」与 [NOTICE.md](NOTICE.md)。

## 截图

详见英文 README；资源在 [`docs/images/`](docs/images/)。

![推理首页](docs/images/ui-home.png) · ![训练](docs/images/ui-training.png) · ![数据集](docs/images/ui-datasets.png)

![UI 演示](docs/images/yoloflow-ui-demo.gif)

## 功能概览

- 数据集：YAML / 目录 / zip、校验、划分、预览
- 训练：SQLite 队列、暂停 / 取消 / 继续、checkpoint、`last.pt` 续训
- Worker：进程内或独立 `worker/main.py`，CAS 抢占同一 job
- 实验与模型：指标、注册表、ONNX、PT 与 ONNX 对比
- 推理：单张、批量、视频、类别感知切片 NMS、导出 JSON/CSV
- 可选 ORT 侧车：`docker compose --profile ort`

## 快速开始

依赖钉在 `backend/requirements.txt`，与 CI 一致。

### Linux

```bash
bash scripts/setup.sh
source .venv/bin/activate
export PYTHONPATH="$(pwd)/backend"
uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
# 另一终端：
cd frontend && npm run dev
```

`bash scripts/start-dev.sh` · 自检 `bash scripts/verify-quickstart.sh`

### Windows

```powershell
.\scripts\setup.ps1
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = "$PWD\backend"
.\scripts\start-dev.ps1
```

### Docker

```bash
docker compose up --build
docker compose --profile ort up ort-inference
```

Compose 中 API 的 `YOLOFLOW_EMBEDDED_WORKER=false`，仅 `worker` 服务抢占任务。

## 文档

- [架构说明](docs/architecture.md)
- [小目标对比实验](docs/small-object-benchmark.md)
- [ORT 侧车](deploy/ort_server/README.md)

在 **Inference** 页可对比整图与切片、PyTorch 与 ONNX（需已导出 ONNX 的模型）。

## API 示例

```bash
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/api/v1/training/jobs \
  -H 'content-type: application/json' \
  -d '{"name":"demo","dataset_id":1,"epochs":3,"batch_size":4,"imgsz":320}'
```

资源 WebSocket：`ws://127.0.0.1:8000/ws/resources`，发送 `ping` 收到 `pong`。

## 已知限制

- 单机 SQLite；暂停/取消在 **epoch 结束** 生效
- 默认面向 CPU 与轻量权重；zip 与权重路径有限制（见架构文档）

## 许可证

| 部分 | 许可 |
| --- | --- |
| YoloFlow 本仓库代码 | MIT — [LICENSE](LICENSE) |
| Ultralytics | **AGPL-3.0**（或 Ultralytics 商业许可） |

分发含 Ultralytics 的二进制或网络服务时，AGPL 源码提供义务可能适用于该组合。

## 贡献

见 [CONTRIBUTING.md](CONTRIBUTING.md)。