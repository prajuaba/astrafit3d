"""Configuration constants, camera defaults, HSV presets, and frame catalog."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
FRONTEND_DIR = PROJECT_ROOT / "frontend"
DB_PATH = DATA_DIR / "astrafit.db"
CALIBRATION_PATH = DATA_DIR / "calibration.json"

DATA_DIR.mkdir(parents=True, exist_ok=True)

# Default OpenNI2 Redist path on Windows 10 x64 (override with OPENNI2_REDIST env var)
DEFAULT_OPENNI2_REDIST = os.environ.get(
    "OPENNI2_REDIST",
    r"C:\Program Files\OpenNI2\Redist",
)

# HSV Sticker Presets (OpenCV H: 0-179, S: 0-255, V: 0-255)
HSV_PRESETS: Dict[str, Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = {
    "NEON_GREEN": ((35, 100, 100), (85, 255, 255)),
    "NEON_PINK": ((140, 90, 100), (175, 255, 255)),
    "NEON_ORANGE": ((5, 120, 120), (25, 255, 255)),
}

# BGR colors used in SIMULATION_MODE to render synthetic neon sticker dots
SIM_STICKER_BGR: Dict[str, Tuple[int, int, int]] = {
    "NEON_GREEN": (40, 255, 57),     # H~60, S~215, V~255
    "NEON_PINK": (195, 40, 255),     # H~157, S~215, V~255
    "NEON_ORANGE": (20, 140, 255),   # H~15, S~235, V~255
}

# Tracker hyperparameters (FR-2)
ROI_SEARCH_RADIUS_PX = 35
MIN_STICKER_AREA_PX = 30
MAX_STICKER_AREA_PX = 900
DEPTH_PATCH_SIZE = 5
MAX_OCCLUSION_INTERP_FRAMES = 3

# Depth active range & optimal working distance (Section 2 & FR-1)
DEFAULT_Z_MIN_MM = 1200
DEFAULT_Z_MAX_MM = 2600
OPTIMAL_Z_MIN_MM = 1800
OPTIMAL_Z_MAX_MM = 2200

# Default Orbbec Astra Pro 640x480 pinhole intrinsics
DEFAULT_INTRINSICS = {
    "fx": 570.3422,
    "fy": 570.3422,
    "cx": 319.5,
    "cy": 239.5,
    "width": 640,
    "height": 480,
    "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
    "R": [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    "T": [0.0, 0.0, 0.0],
    "calibrated": False,
    "reprojection_error": None,
}

# Biomechanical optimal zones by goal (FR-3 & FR-4)
OPTIMAL_ZONES: Dict[str, Dict[str, Tuple[float, float]]] = {
    "endurance": {
        "max_knee_ext": (140.0, 150.0),
        "closed_hip_angle": (48.0, 58.0),
        "torso_angle": (35.0, 45.0),
        "shoulder_flexion": (80.0, 90.0),
        "elbow_flexion": (150.0, 165.0),
        "kops_mm": (-10.0, 10.0),
        "lateral_knee_wobble_mm": (0.0, 6.0),
    },
    "race": {
        "max_knee_ext": (142.0, 150.0),
        "closed_hip_angle": (45.0, 54.0),
        "torso_angle": (28.0, 38.0),
        "shoulder_flexion": (84.0, 94.0),
        "elbow_flexion": (145.0, 162.0),
        "kops_mm": (-5.0, 15.0),
        "lateral_knee_wobble_mm": (0.0, 6.0),
    },
    "gravel": {
        "max_knee_ext": (138.0, 148.0),
        "closed_hip_angle": (50.0, 60.0),
        "torso_angle": (38.0, 48.0),
        "shoulder_flexion": (78.0, 88.0),
        "elbow_flexion": (148.0, 165.0),
        "kops_mm": (-12.0, 8.0),
        "lateral_knee_wobble_mm": (0.0, 7.0),
    },
    "minivelo": {
        "max_knee_ext": (138.0, 148.0),
        "closed_hip_angle": (52.0, 64.0),
        "torso_angle": (42.0, 55.0),
        "shoulder_flexion": (75.0, 88.0),
        "elbow_flexion": (150.0, 168.0),
        "kops_mm": (-15.0, 10.0),
        "lateral_knee_wobble_mm": (0.0, 7.0),
    },
    "rehab": {
        "max_knee_ext": (138.0, 146.0),
        "closed_hip_angle": (52.0, 62.0),
        "torso_angle": (42.0, 52.0),
        "shoulder_flexion": (75.0, 85.0),
        "elbow_flexion": (150.0, 165.0),
        "kops_mm": (-10.0, 10.0),
        "lateral_knee_wobble_mm": (0.0, 6.0),
    },
}

# Target Frame Geometry Catalog for New-Bike Frame Matcher (FR-4.7)
TARGET_FRAMES: Dict[str, Dict[str, float | str]] = {
    "Endurance 52": {
        "name": "Endurance 52",
        "category": "endurance",
        "stack_mm": 555.0,
        "reach_mm": 374.0,
        "head_tube_angle_deg": 72.0,
    },
    "Endurance 54": {
        "name": "Endurance 54",
        "category": "endurance",
        "stack_mm": 575.0,
        "reach_mm": 382.0,
        "head_tube_angle_deg": 72.5,
    },
    "Endurance 56": {
        "name": "Endurance 56",
        "category": "endurance",
        "stack_mm": 596.0,
        "reach_mm": 390.0,
        "head_tube_angle_deg": 73.0,
    },
    "Aero Race 54": {
        "name": "Aero Race 54",
        "category": "race",
        "stack_mm": 536.0,
        "reach_mm": 392.0,
        "head_tube_angle_deg": 73.0,
    },
    "Aero Race 56": {
        "name": "Aero Race 56",
        "category": "race",
        "stack_mm": 558.0,
        "reach_mm": 401.0,
        "head_tube_angle_deg": 73.5,
    },
    "Gravel 54": {
        "name": "Gravel 54",
        "category": "gravel",
        "stack_mm": 584.0,
        "reach_mm": 386.0,
        "head_tube_angle_deg": 71.0,
    },
    "20\" Mini-Velo": {
        "name": "20\" Mini-Velo",
        "category": "minivelo",
        "stack_mm": 540.0,
        "reach_mm": 365.0,
        "head_tube_angle_deg": 72.0,
    },
}


@dataclass
class RuntimeConfig:
    """Mutable runtime configuration shared across camera, tracker, and API."""

    rgb_index: int = 1
    frame_width: int = 640
    frame_height: int = 480
    target_fps: int = 30
    z_min_mm: int = DEFAULT_Z_MIN_MM
    z_max_mm: int = DEFAULT_Z_MAX_MM
    depth_mask_enabled: bool = True
    tracking_mode: str = "HYBRID_STICKER"  # MARKERLESS | HYBRID_STICKER
    sticker_color: str = "NEON_GREEN"      # NEON_GREEN | NEON_PINK | NEON_ORANGE
    openni2_redist: str = DEFAULT_OPENNI2_REDIST
    force_simulation: bool = False
    sim_side: str = "right"                # right | left
    sim_cadence_rpm: float = 84.0
    sim_saddle_delta_mm: float = 0.0       # allows testing before/after in simulation
    sim_reach_delta_mm: float = 0.0
    sim_stack_delta_mm: float = 0.0
    sim_static_mode: bool = False          # freeze pedaling for jitter / measurement tests
    intrinsics: Dict = field(default_factory=lambda: dict(DEFAULT_INTRINSICS))

    def load_calibration(self, path: Path = CALIBRATION_PATH) -> Dict:
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                self.intrinsics.update(data)
            except (json.JSONDecodeError, OSError):
                pass
        return self.intrinsics

    def save_calibration(self, data: Dict, path: Path = CALIBRATION_PATH) -> None:
        self.intrinsics.update(data)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.intrinsics, indent=2), encoding="utf-8")
