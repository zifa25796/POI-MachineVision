# MPOV camera experiment

## Run

Use the POI root uv environment (Python 3.10):

```powershell
uv sync --extra mpov
uv run --extra mpov python CameraView/setup_mpov.py --arcface
uv run --extra mpov python CameraView/mpov_view.py
```

`CameraView/run_mpov.bat` launches the same view. Standalone installation uses
`uv sync --python 3.10 --extra mpov` inside CameraView, followed by
`uv run --extra mpov python setup_mpov.py --arcface`.

The approved daily default opens a native Qt/OpenGL window, with no browser or local HTTP
video transport. The window stays on top by default, including after returning
from fullscreen. X toggles the film effect, F toggles fullscreen, H shows video
FPS/inference Hz/frame age, and Q, Escape or the window close button releases
the camera and stops both workers. No video is recorded. A screenshot is only
saved when explicitly requested with `--screenshot`.

The default `--camera-mode smooth` requests 640×480 at 30 fps. This machine's
camera actually delivers about 30 fps in that mode, but only about 13 fps at
1280×720 even when no models run. Use `--camera-mode detail` for 720p with that
speed tradeoff. Image aspect ratio is preserved in either mode.

`--device auto` chooses CUDA when available. `--device cuda` requires the GPU
provider and fails if it cannot initialize. `--device cpu` is an explicit
fallback. The optional dependency set installs one ONNX Runtime GPU package,
including its CPU provider, with project-local CUDA/cuDNN libraries. System
CUDA and global PATH settings are not changed. On Windows, library search
directories are added only inside the current process for cuDNN's lazy loader.

The earlier browser prototype remains available with `--web`. It is not the
default; `--port` is only meaningful for that browser mode. Its serial capture
path remains as historical comparison, not as the optimized native path.

For a display-only demo without camera/model access:

```powershell
uv run --extra mpov python CameraView/mpov_view.py --demo
```

The demo uses procedural silhouettes and scripted identities, visibly marked
DEMONSTRATION. Demo identities never trigger Daily's ADMIN result.

## Display and recognition

The original Canvas HUD and WebGL film pass come from
[rosehahah/the-machine](https://github.com/rosehahah/the-machine), pinned in
`mpov/UPSTREAM.json`. Their MIT license is in `mpov/web/vendor/LICENSE`.
The native window ports the shader to desktop OpenGL and the HUD geometry to
Qt's painter. The local application adds acquisition, white/yellow confirmation
flashes, lost-target fading, a small identity card and aspect-preserving display.
The look follows the upstream S3–S5 interpretation; exact fidelity to every
scene has not been independently established.

The backend is independent of that project's server and recognition code:

- YuNet detects faces on a frame whose longest side is at most 960 pixels.
- Five landmarks align a 112×112 crop for the InsightFace ArcFace
  `w600k_r50` model. ONNX Runtime uses CUDA on supported NVIDIA devices.
- SFace is available with `--engine sface` for comparison.
- YOLOX detects bodies; ByteTrack maintains camera-local track IDs.
- Capture, inference and native rendering run independently. A single latest
  frame slot overwrites older frames; inference never builds a backlog. The
  inference target defaults to 15 Hz and is adjustable with `--inference-hz`.
- Three consecutive positive face observations confirm ADMIN. One negative
  observation removes confirmation. A body can retain the visual identity for
  at most 1.5 seconds without a fresh match; Daily only receives success on a
  frame with a new, confirmed face match. Pending identities are rechecked at
  0.2-second intervals, confirmed identities at 0.5-second intervals. Results
  over 350 ms old cannot confirm identity and clear accumulated votes.
  This is recognition, not liveness
  verification; a photograph may match.

All files in `known_faces/` are treated as ADMIN enrollment, as in the legacy
viewer. Each image must contain exactly one detected face, at least 48 pixels
on its shorter side. Enrollment embeddings remain in memory. Photos, models,
reports, screenshots and local replay fixtures are excluded from Git.

Performance timing uses `perf_counter`, since Python 3.10's Windows monotonic
clock has a roughly 16 ms resolution. Reports separate camera capture rate,
distinct frames drawn, paint rate and inference Hz. Host-read-to-render-start
latency excludes sensor exposure, driver buffering and screen presentation.
Timing distributions cover at most the latest 3,000 samples.

Recognition uses the original camera image before any display treatment.
Default cosine thresholds are 0.50 for ArcFace and 0.40 for SFace. They are
initial experiment settings, not calibrated false-accept guarantees. Override
with `--threshold` only when evaluating labeled data.

`mpov/models.json` pins official sources and SHA256 hashes. The setup script
verifies downloads and saves a local receipt. InsightFace pretrained weights
carry non-commercial research terms, separate from the display code's MIT
license. There is no threat prediction, criminality score, stranger enrollment
or external identity lookup.

## Daily and rollback

`run.bat`, `run_mpov.bat` and Daily's runner now use the native viewer by
default. Native dependencies are normal project dependencies, so plain
`uv sync` and `uv run` preserve the runtime. The old `--extra mpov` spelling
remains compatible. No environment override is required:

```powershell
uv run python Daily/app.py
```

Use one camera consumer at a time. Stop a standalone live viewer before asking
Daily to scan. `hud_scan_runner.py` keeps its `ADMIN_FIRST`, then `ADMIN` or
`NONE` stdout protocol. A model or capture failure raises an error rather than
returning a successful identity result.

To select legacy for a Daily process:

```powershell
$env:POI_CAMERA_VIEW = 'legacy'
uv run python Daily/app.py
```

POI's complete pre-change backup and restore evidence are documented in
`docs/MPOV_CHANGE_PLAN.md` at the parent repository root. Do not use a hard reset
to discard unrelated Daily work. The full backup includes its uncommitted files.
The web-prototype checkpoint before this native conversion is also documented
in `docs/MPOV_NATIVE_VALIDATION.md`.
The user-approved default rollout is recorded in `docs/CAMERA_ROLLOUT.md`.

## Validation

```powershell
uv run --extra mpov python -m unittest discover -s CameraView/tests -v
uv run --extra mpov python CameraView/evaluate_mpov.py
uv run --extra mpov python CameraView/mpov_view.py --device cuda --duration 12 --report CameraView/mpov/runtime/camera-check.json
```

The evaluation leaves each local enrollment photo out of its comparison
gallery in turn. It reports genuine matches, detection coverage and timings.
It has no impostor cohort and cannot estimate general accuracy or false
acceptance. Labeled live footage is still needed for weak light, head turns,
occlusion, multiple people and unknown subjects. Human visual acceptance and
a live ADMIN check remain separate from automated checks.

Use `--headless --duration 12` to test capture and inference without a window;
such reports deliberately leave display FPS null. Current GPU/native evidence
is recorded in the parent's `docs/MPOV_NATIVE_VALIDATION.md`.
