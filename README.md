# AstraFit 3D

**AstraFit 3D** is a local-first, desktop 3D RGB-D bike fitting application designed for **Windows 10 (64-bit) Lenovo Legion Y-Series** laptops paired with an **Orbbec Astra Pro** (UVC RGB + 850 nm OpenNI2 Structured Light Depth). When no camera is connected, the backend automatically enters **`SIMULATION_MODE`** with physically consistent synthetic 3D RGB-D cyclist kinematics for offline development and testing.

For the full engineering blueprint, see [astrafit_3d_complete_functional_technical_specification.md](./astrafit_3d_complete_functional_technical_specification.md).

---

## Core Features

- **True 3D Metric Tracking:** Depth-to-Color (D2C) aligned 16-bit millimeter depth deprojection (`1800–2200 mm` working distance, `1200–2600 mm` automatic depth masking without requiring a green screen).
- **Hybrid Pose + Neon Sticker Tracking (`±2–4 mm`):** MediaPipe Pose ROI guidance with HSV centroid snapping (`NEON_GREEN`, `NEON_PINK`, `NEON_ORANGE`, `r = 35 px` circular ROI, `3×3` morphology, `30–900 px²` contour area filter, nearest-centroid lock) and occlusion fallback (`<= 3`-frame dropout interpolation).
- **Multi-Revolution Biomechanical Engine:** 15–20 s capture, least-squares 2D circle-fit crank angle sync (`0° = TDC`, `90° = 3 o'clock`, `180° = BDC`), `< 50 RPM` cadence & standing-up rejection, Savitzky-Golay smoothing (`window=7, polyorder=2`), and `CubicSpline` `0°–360°` phase averaging.
- **Commercial Studio Workflow:**
  - Guided setup, `9×6` (`25 mm`) checkerboard D2C calibration (`data/calibration.json`), and contactless 5-click bike baseline measurement (with 2D wheelbase fallback).
  - **Before vs. After Ghost Overlay** with live numeric angle deltas.
  - **Left vs. Right Symmetry Pass** (`> 3°` knee extension or `> 5 mm` wobble flagging).
  - **Rider Intake & Pain Map** weighted **Auto-Optimize Fit Solver** (`ΔSaddle Height`, `ΔSetback`, `ΔStem`, `ΔSpacers`).
  - **Dynamic Aero CdA & Watts @ 35 km/h** estimator.
  - **+60m Fatigue-Drift Simulator** (`Low / Moderate / High` breakdown risk).
  - **New-Bike Frame Matcher** (spacers `0–40 mm` & stem `70–130 mm` validation against target frames).
  - **SQLite Persistence** (`data/astrafit.db`) and **1-Page Printable PDF Fit Report**.

---

## Repository Structure

```text
astrafit3d/
├── backend/
│   ├── main.py                 # FastAPI app, REST endpoints, 30 Hz WebSocket stream
│   ├── config.py               # Camera defaults, OpenNI2 path, HSV presets, frame catalog
│   ├── camera_manager.py       # Dual-stream daemon thread: UVC RGB + OpenNI2 Depth + SIMULATION_MODE
│   ├── calibration.py          # Checkerboard D2C calibration & 5-click bike measurement
│   ├── tracker.py              # Hybrid MediaPipe Pose + HSV neon sticker centroid snapper
│   ├── biomechanics.py         # 3D angles, circle-fit crank phase, SavGol & CubicSpline averaging
│   ├── solver.py               # Auto-Optimize, Pain Map weights, Aero CdA, Fatigue-Drift, Frame Matcher
│   ├── database.py             # SQLite schema & CRUD operations
│   └── models.py               # Pydantic request/response schemas
├── frontend/
│   ├── index.html              # Production studio UI (HTML5 Canvas + Tailwind CSS)
│   └── report_template.html    # 1-page printable PDF Fit Report template (Jinja2)
├── data/
│   └── calibration.json        # Saved camera intrinsics & extrinsics
├── tests/                      # Unit & E2E acceptance test suite (pytest)
├── start_astrafit.bat          # One-click Windows 10 desktop launcher
├── requirements.txt
├── pyproject.toml
└── astrafit_3d_complete_functional_technical_specification.md
```

---

## Deploying & Running on Windows 10 (Lenovo Legion Y-Series)

### 1. Prerequisites
1. **Python 3.10 or 3.11 (64-bit):** Install from [python.org](https://www.python.org/downloads/windows/) and check **"Add Python to PATH"**.
2. **Orbbec Astra Pro Driver & OpenNI2 x64 (`v2.3.0.86`):**
   - Install the Orbbec Windows camera driver.
   - Extract the OpenNI2 x64 `Redist` directory (containing `OpenNI2.dll` and `OpenNI2\Drivers`) to:
     ```text
     C:\Program Files\OpenNI2\Redist
     ```
   - *(Optional)* Override the path via environment variable:
     ```powershell
     setx OPENNI2_REDIST "D:\path\to\OpenNI2\Redist"
     ```
3. **USB 3.0 Stability (Critical on Lenovo Legion):**
   - Plug the Astra Pro directly into a **native USB 3.0 Type-A** port (avoid passive hubs).
   - **Disable USB Selective Suspend:** *Control Panel → Power Options → Change plan settings → Change advanced power settings → USB settings → USB selective suspend setting → Disabled* (both Battery and Plugged in).
   - **Disable USB Root Hub Power Saving:** *Device Manager → Universal Serial Bus controllers → USB Root Hub (USB 3.0) → Properties → Power Management* → uncheck *"Allow the computer to turn off this device to save power"*.

### 2. Installation (PowerShell)
```powershell
git clone https://github.com/prajuaba/astrafit3d.git
cd astrafit3d

py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
# If PowerShell blocks activation, run once:
# Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

python -m pip install --upgrade pip
pip install -r requirements.txt

# Install Windows hardware & pose packages:
pip install openni mediapipe
```

### 3. Launching the App
Double-click **`start_astrafit.bat`** or run from PowerShell:
```powershell
.\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000
```
Open **Chrome or Edge** at `http://127.0.0.1:8000`.

> **Camera Index Note:** On Lenovo Legion laptops, index `0` is the built-in webcam, so AstraFit 3D defaults to `rgb_index = 1` (`backend/config.py`).

### 4. First-Time Studio Checklist
1. Position the Astra Pro perpendicular to the bike (`1.8 m – 2.2 m` away, `~0.95 m` height, `0°` pitch/roll) with indoor LED/fluorescent lighting (no direct sunlight).
2. Confirm the top header shows **Green Z-distance (`1800–2200 mm`)**, `~25–30 FPS`, and no `SIMULATION MODE` badge.
3. In **Calibrate & Frame**, run the **9×6 Checkerboard (`25 mm`)** capture (12 pairs) and **5-Click Bike Baseline Measurement**.
4. Apply the 6 neon sticker dots (`NEON_GREEN`, `NEON_PINK`, or `NEON_ORANGE`) and verify **`6/6 Locked`**.
5. Run **Record Right Pass (15 s)** → **Save Baseline (Ghost)** → flip bike → **Record Left Pass** → **Auto-Optimize Fit** → **Export PDF Report**.

---

## Development Quick Start (Linux / macOS / Simulation Mode)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Without an attached Orbbec Astra Pro, the server automatically starts in **`SIMULATION_MODE`**.

---

## API Reference

| Method & Endpoint | Description |
| :--- | :--- |
| `GET /` | Serves the AstraFit 3D studio frontend |
| `GET /api/health` | Camera, OpenNI2, FPS, frame drops, and median depth status |
| `POST /api/camera/config` | Configure RGB index, depth mask `[z_min, z_max]`, tracking mode, and HSV color |
| `POST /api/calibration/measure` | 3D deprojection & bike baseline measurement (with 2D wheelbase fallback) |
| `POST /api/calibration/checkerboard/capture` | Capture `9×6` checkerboard pair and persist `data/calibration.json` |
| `GET/POST /api/riders`, `GET/POST /api/bikes` | Rider profile, Pain Map, and bike geometry CRUD |
| `POST /api/session/record` | Multi-revolution capture (`0°–360°` averaged telemetry + SQLite persistence) |
| `POST/DELETE /api/session/baseline` | Save or clear Before/After Ghost Overlay baseline |
| `GET /api/symmetry/latest`, `POST /api/symmetry/compare` | Left vs. Right symmetry evaluation |
| `POST /api/solver/optimize` | Auto-Optimize fit solver, Pain Map weights, Aero CdA, and +60m Fatigue-Drift |
| `GET /api/frames/catalog`, `GET /api/frames/match` | New-Bike Frame Matcher (spacers & stem recommendations) |
| `GET /api/report/{session_id}` | 1-page printable PDF Fit Report |
| `WS /ws/live` | 30 Hz live RGB/Depth frames, 3D keypoints, angles, lock status, and diagnostics |

---

## Running Tests

```bash
pytest -v
```
Validates 3D wheelbase accuracy (`±10 mm`), `HYBRID_STICKER` static RMS jitter (`≤ 4 mm` over 100 frames), occlusion fallback, multi-revolution crank-phase averaging, solver rules, and the full end-to-end REST + WebSocket workflow.
