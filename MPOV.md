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

The display opens at `http://127.0.0.1:8766`. Press X to toggle the film effect,
F for fullscreen and Q to release the camera. Stop also releases the camera;
Ctrl+C in the terminal exits the local server. Closing a browser tab alone does
not stop capture. No video is recorded. The server binds to loopback only.

For a display-only demo without camera/model access:

```powershell
uv run --extra mpov python CameraView/mpov_view.py --demo --port 8768
```

The demo uses procedural silhouettes and scripted identities, visibly marked
DEMONSTRATION. Demo identities never trigger Daily's ADMIN result.

## Display and recognition

The unmodified Canvas HUD and WebGL film pass come from
[rosehahah/the-machine](https://github.com/rosehahah/the-machine), pinned in
`mpov/UPSTREAM.json`. Their MIT license is in `mpov/web/vendor/LICENSE`.
The local application adds acquisition, white/yellow confirmation flashes,
lost-target fading, a small identity card and aspect-preserving camera display.
The look follows the upstream S3–S5 interpretation; exact fidelity to every
scene has not been independently established.

The backend is independent of that project's server and recognition code:

- YuNet detects faces on a frame whose longest side is at most 960 pixels.
- Five landmarks align a 112×112 crop for the InsightFace ArcFace
  `w600k_r50` model. ONNX Runtime uses CPU execution initially.
- SFace is available with `--engine sface` for comparison.
- YOLOX detects bodies; ByteTrack maintains camera-local track IDs.
- Three consecutive positive face observations confirm ADMIN. One negative
  observation removes confirmation. A body can retain the visual identity for
  at most 1.5 seconds without a fresh match; Daily only receives success on a
  frame with a new, confirmed face match. This is recognition, not liveness
  verification; a photograph may match.

All files in `known_faces/` are treated as ADMIN enrollment, as in the legacy
viewer. Each image must contain exactly one detected face, at least 48 pixels
on its shorter side. Enrollment embeddings remain in memory. Photos, models,
reports, screenshots and local replay fixtures are excluded from Git.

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

Legacy `machine_vision.py` and `run.bat` remain the default. To opt Daily into
the new display for the current PowerShell session:

```powershell
$env:POI_CAMERA_VIEW = 'mpov'
uv run --extra mpov python Daily/app.py
```

Use one camera consumer at a time. Stop a standalone live viewer before asking
Daily to scan. `hud_scan_runner.py` keeps its `ADMIN_FIRST`, then `ADMIN` or
`NONE` stdout protocol. A model or capture failure raises an error rather than
returning a successful identity result.

To return to legacy for a new Daily process:

```powershell
$env:POI_CAMERA_VIEW = 'legacy'
uv run python Daily/app.py
```

POI's complete pre-change backup and restore evidence are documented in
`docs/MPOV_CHANGE_PLAN.md` at the parent repository root. Do not use a hard reset
to discard unrelated Daily work. The full backup includes its uncommitted files.

## Validation

```powershell
uv run --extra mpov python -m unittest discover -s CameraView/tests -v
uv run --extra mpov python CameraView/evaluate_mpov.py
uv run --extra mpov python CameraView/mpov_view.py --headless --duration 12 --port 8767 --report CameraView/mpov/runtime/camera-check.json
```

The evaluation leaves each local enrollment photo out of its comparison
gallery in turn. It reports genuine matches, detection coverage and timings.
It has no impostor cohort and cannot estimate general accuracy or false
acceptance. Labeled live footage is still needed for weak light, head turns,
occlusion, multiple people and unknown subjects. Human visual acceptance and
a live ADMIN check remain separate from automated checks.
