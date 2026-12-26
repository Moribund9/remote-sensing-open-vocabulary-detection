# Remote-Sensing Open-Vocabulary Detection

A research and demonstration project for open-vocabulary object detection on remote-sensing imagery. It combines a YOLO-World-based model backend with a Flask web application for dataset management, model comparison, and image detection.

## Repository layout

```text
remote-sensing-open-vocabulary-detection/
├─ backend/                 model code, configs, demos, and training tools
├─ frontend/                Flask web application and static assets
├─ requirements-backend.txt
├─ requirements-frontend.txt
├─ .env.example
├─ .gitignore
└─ THIRD_PARTY_NOTICES.md
```

## Main capabilities

- Open-vocabulary object detection with text prompts
- Remote-sensing dataset upload and management pages
- Model upload and comparison pages
- Detection result visualization
- DIOR and remote-sensing training configurations
- Custom feature and neck modules used in the research experiments

## Environment

The original experiments use Python 3.9/3.10, PyTorch 2.0.x, and CUDA-compatible GPU hardware. The exact PyTorch wheel should match the CUDA version on the target machine.

Install the model stack first:

```bash
python -m pip install -r requirements-backend.txt
python -m pip install -r requirements-frontend.txt
```

The model stack depends on the OpenMMLab ecosystem. Follow the official installation guidance for a compatible `mmcv`, PyTorch, and CUDA combination if the pinned wheels are unavailable for your platform.

## Running the web application

The web application expects model configuration files under `backend/configs/`. Checkpoints are intentionally excluded from this repository because they are large binary artifacts. Place compatible checkpoints under `backend/checkpoints/` and update the model metadata or route configuration as needed.

```bash
cd frontend
python app.py
```

Open `http://localhost:5000/` in a browser. Runtime uploads and datasets are written to `frontend/runtime/` by default. Set `RUNTIME_ROOT`, `UPLOAD_FOLDER`, or `DATASET_FOLDER` to use another location.

## Running model demos

The command-line inference entry point is in `backend/image_demo.py`. Run it from the backend directory so the local model package is importable:

```bash
cd backend
python image_demo.py <config> <checkpoint> <image> "vehicle,building,aircraft" --output-dir demo_outputs
```

The repository does not include trained checkpoints or full datasets. Download or train them separately and keep them outside Git, or use Git LFS with an explicit storage plan.

## Reproducibility notes

- Record the GPU, CUDA, PyTorch, and OpenMMLab versions used for each experiment.
- Keep dataset paths and checkpoint paths in local configuration rather than source files.
- Store evaluation summaries and selected visualizations under `docs/` when they are ready to share.

## Third-party code

The repository contains YOLO-World and MMYOLO-related code under `backend/third_party/`. See `THIRD_PARTY_NOTICES.md` and retain all upstream license and attribution files.

## License

Choose and add a project license before making the repository public. Third-party components remain subject to their own licenses.
