# The Machine — Surveillance Interface

Person of Interest HUD simulator. Real-time face detection + identification
with a surveillance-style heads-up display inspired by *Person of Interest*'s
"The Machine".

## Features

- Native Qt/OpenGL camera window with independent capture and inference
- YuNet face detection, ArcFace recognition and CUDA acceleration on NVIDIA GPUs
- YOLOX body detection and ByteTrack tracking
- Identity matching against a local photo folder — ADMIN is yellow, unrecognized subjects stay white
- Segmented tracking boxes: solid L-corners, dashed edges, perpendicular centre ticks
- Smooth box tracking with lerp interpolation
- Original-series white/yellow HUD, identity confirmation and OpenGL film effects

## Requirements

- Python 3.10 on Windows
- A webcam

```bash
uv sync --python 3.10
uv run python setup_mpov.py --arcface
```

## Setup

1. Clone the repo
2. Put 3–5 photos of yourself in `known_faces/` (jpg or png, front-facing, different lighting)
3. Run:

```bash
uv run python mpov_view.py
```

Or double-click `run.bat` on Windows.

Press **H** for performance, **X** for film effects, **F** for fullscreen,
or **Q** to close. See [MPOV.md](MPOV.md) for GPU, capture mode and rollback details.

## Legacy viewer configuration

The original viewer remains available with `uv run python machine_vision.py`.
Its tunable parameters are at the top of `machine_vision.py`:

| Parameter | Default | Description |
|---|---|---|
| `TOLERANCE` | 0.5 | Face match strictness |
| `RECOGNITION_INTERVAL` | 30 | Frames between re-identification |
| `LERP_FACTOR` | 0.15 | Box movement smoothing |
| `PROCESS_SCALE` | 0.25 | Detection downscale (speed vs accuracy) |
| `BOX_SCALE` | 1.20 | Face box size multiplier |
| `BOX_OFFSET_Y` | -15 | Vertical box offset (negative = up) |
| `HUD_COLOR` | (0, 215, 255) | Primary accent (#FFD700 gold) |
| `CORNER_LEN` | 20 | Corner arm length |
| `DASH_LEN` / `GAP_LEN` | 8 / 8 | Dash pattern |
| `TICK_HALF` | 6 | Centre tick half-length |

## File Structure

```
CameraView/
├── mpov_view.py         # Default native viewer
├── mpov/                # Capture, inference, native rendering and models
├── machine_vision.py    # Legacy viewer
├── hud_scan_runner.py   # One-shot subprocess adapter used by Daily
├── run.bat              # Windows launcher
├── known_faces/         # Your photos (not tracked in git)
└── pyproject.toml       # Standalone uv dependencies
```

## Running inside POI

From the POI root, use `uv run python CameraView/mpov_view.py`. `run.bat` selects the parent POI environment when `.gitmodules` is present; standalone checkouts use this project's environment.

Face photos, caches, downloaded models and generated reports remain local and are excluded from Git. Only `known_faces/.gitkeep` is tracked. The existing PyInstaller spec targets the legacy viewer; the native viewer uses the uv launchers.

Daily launches `hud_scan_runner.py <duration_seconds>` with its own interpreter.
The runner writes `ADMIN_FIRST` on first detection, then `ADMIN` or `NONE` at
exit. These stdout lines are protocol messages, not formatted console logs.
The runner defaults to the native viewer. Set `POI_CAMERA_VIEW=legacy` to use
the original window for Daily scans.
