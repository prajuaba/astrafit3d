"""Camera D2C checkerboard calibration and 4-click contactless bike baseline measurement."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.config import DEPTH_PATCH_SIZE, RuntimeConfig


def sample_median_depth_mm(
    depth_mm: np.ndarray,
    u: float,
    v: float,
    patch_size: int = DEPTH_PATCH_SIZE,
) -> float:
    """Sample median valid (>0 mm) depth in a patch_size x patch_size window around (u, v)."""
    h, w = depth_mm.shape[:2]
    ui = int(round(u))
    vi = int(round(v))
    half = patch_size // 2
    x0 = max(0, ui - half)
    x1 = min(w, ui + half + 1)
    y0 = max(0, vi - half)
    y1 = min(h, vi + half + 1)
    patch = depth_mm[y0:y1, x0:x1]
    valid = patch[patch > 0]
    if valid.size == 0:
        return 0.0
    return float(np.median(valid))


def deproject_pixel_to_3d(
    u: float,
    v: float,
    z_mm: float,
    intrinsics: Dict[str, Any],
) -> Tuple[float, float, float]:
    """Pinhole 3D deprojection (Section 5) returning (X, Y, Z) in millimeters."""
    fx = float(intrinsics["fx"])
    fy = float(intrinsics["fy"])
    cx = float(intrinsics["cx"])
    cy = float(intrinsics["cy"])
    x_mm = ((u - cx) * z_mm) / fx
    y_mm = ((v - cy) * z_mm) / fy
    return (float(x_mm), float(y_mm), float(z_mm))


class StereoCalibrator:
    """9x6 checkerboard (25 mm squares) calibration manager persisting data/calibration.json."""

    BOARD_SIZE = (9, 6)
    SQUARE_SIZE_MM = 25.0
    TARGET_PAIRS = 12

    def __init__(self, config: RuntimeConfig) -> None:
        self.config = config
        self._obj_points: List[np.ndarray] = []
        self._img_points: List[np.ndarray] = []
        self._objp = np.zeros((self.BOARD_SIZE[0] * self.BOARD_SIZE[1], 3), np.float32)
        self._objp[:, :2] = (
            np.mgrid[0 : self.BOARD_SIZE[0], 0 : self.BOARD_SIZE[1]].T.reshape(-1, 2)
            * self.SQUARE_SIZE_MM
        )
        self._image_size: Optional[Tuple[int, int]] = None

    def reset(self) -> None:
        self._obj_points.clear()
        self._img_points.clear()

    @property
    def captured_count(self) -> int:
        return len(self._img_points)

    def add_frame(self, rgb: np.ndarray) -> Dict[str, Any]:
        """Detect 9x6 checkerboard corners; calibrate & save once TARGET_PAIRS collected."""
        gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        self._image_size = (gray.shape[1], gray.shape[0])
        found, corners = cv2.findChessboardCorners(
            gray,
            self.BOARD_SIZE,
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
        )
        if not found or corners is None:
            return {
                "captured_pairs": self.captured_count,
                "target_pairs": self.TARGET_PAIRS,
                "board_detected": False,
                "calibrated": bool(self.config.intrinsics.get("calibrated", False)),
                "reprojection_error": self.config.intrinsics.get("reprojection_error"),
                "intrinsics": None,
            }

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        self._obj_points.append(self._objp.copy())
        self._img_points.append(refined)

        calibrated = False
        reproj_err = None
        intrinsics_out = None
        if self.captured_count >= self.TARGET_PAIRS:
            calibrated, reproj_err, intrinsics_out = self.solve_and_save()

        return {
            "captured_pairs": self.captured_count,
            "target_pairs": self.TARGET_PAIRS,
            "board_detected": True,
            "calibrated": calibrated,
            "reprojection_error": reproj_err,
            "intrinsics": intrinsics_out,
        }

    def solve_and_save(self) -> Tuple[bool, Optional[float], Optional[Dict[str, Any]]]:
        if len(self._img_points) < 3 or self._image_size is None:
            return False, None, None
        rms, mtx, dist, _rvecs, _tvecs = cv2.calibrateCamera(
            self._obj_points, self._img_points, self._image_size, None, None
        )
        data = {
            "fx": float(mtx[0, 0]),
            "fy": float(mtx[1, 1]),
            "cx": float(mtx[0, 2]),
            "cy": float(mtx[1, 2]),
            "width": int(self._image_size[0]),
            "height": int(self._image_size[1]),
            "dist_coeffs": [float(x) for x in dist.ravel().tolist()],
            "calibrated": True,
            "reprojection_error": float(rms),
        }
        self.config.save_calibration(data)
        return True, float(rms), dict(self.config.intrinsics)


def measure_bike_geometry(
    clicks: List[Dict[str, Any]],
    depth_mm: np.ndarray,
    intrinsics: Dict[str, Any],
    known_wheelbase_mm: Optional[float] = None,
    fallback_z_mm: float = 2000.0,
) -> Dict[str, Any]:
    """Deproject clicked RGB bike contact points to 3D mm and compute bike baseline geometry.

    Supported click names: bb, saddle, handlebar, front_axle, rear_axle.
    Automatically applies 2D fallback scaling (known_wheelbase_mm / pixel_dist) if depth
    returns 0 mm on thin tubes.
    """
    click_map: Dict[str, Tuple[float, float]] = {
        c["name"]: (float(c["u"]), float(c["v"])) for c in clicks
    }

    points_3d: Dict[str, Tuple[float, float, float]] = {}
    missing_depth: List[str] = []

    for name, (u, v) in click_map.items():
        z = sample_median_depth_mm(depth_mm, u, v, patch_size=DEPTH_PATCH_SIZE)
        if z <= 0.0:
            missing_depth.append(name)
        else:
            points_3d[name] = deproject_pixel_to_3d(u, v, z, intrinsics)

    used_2d_fallback = False
    scale_mm_per_px: Optional[float] = None

    # 2D fallback if any point returned 0 mm depth
    if missing_depth:
        used_2d_fallback = True
        if (
            known_wheelbase_mm is not None
            and known_wheelbase_mm > 0
            and "front_axle" in click_map
            and "rear_axle" in click_map
        ):
            fa = click_map["front_axle"]
            ra = click_map["rear_axle"]
            px_dist = math.hypot(fa[0] - ra[0], fa[1] - ra[1])
            if px_dist > 1e-3:
                scale_mm_per_px = known_wheelbase_mm / px_dist
        if scale_mm_per_px is None:
            # Estimate Z from valid points or fallback_z_mm
            valid_zs = [p[2] for p in points_3d.values()]
            z_est = float(np.median(valid_zs)) if valid_zs else fallback_z_mm
            scale_mm_per_px = z_est / float(intrinsics["fx"])

        # Reconstruct missing points using the estimated plane depth
        z_plane = scale_mm_per_px * float(intrinsics["fx"])
        for name in missing_depth:
            u, v = click_map[name]
            points_3d[name] = deproject_pixel_to_3d(u, v, z_plane, intrinsics)

    def _dist_3d(p1: Tuple[float, float, float], p2: Tuple[float, float, float]) -> float:
        return math.sqrt(
            (p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2 + (p1[2] - p2[2]) ** 2
        )

    saddle_height_mm: Optional[float] = None
    saddle_setback_mm: Optional[float] = None
    stack_mm: Optional[float] = None
    reach_mm: Optional[float] = None
    wheelbase_mm: Optional[float] = None

    if "bb" in points_3d and "saddle" in points_3d:
        bb = points_3d["bb"]
        sad = points_3d["saddle"]
        saddle_height_mm = round(_dist_3d(bb, sad), 1)
        saddle_setback_mm = round(abs(bb[0] - sad[0]), 1)

    if "bb" in points_3d and "handlebar" in points_3d:
        bb = points_3d["bb"]
        bar = points_3d["handlebar"]
        # Image +Y is downward, so BB Y > Handlebar Y -> vertical stack = bb_y - bar_y
        stack_mm = round(abs(bb[1] - bar[1]), 1)
        reach_mm = round(abs(bar[0] - bb[0]), 1)

    if "front_axle" in points_3d and "rear_axle" in points_3d:
        wheelbase_mm = round(_dist_3d(points_3d["front_axle"], points_3d["rear_axle"]), 1)

    return {
        "saddle_height_mm": saddle_height_mm,
        "saddle_setback_mm": saddle_setback_mm,
        "stack_mm": stack_mm,
        "reach_mm": reach_mm,
        "wheelbase_mm": wheelbase_mm,
        "used_2d_fallback": used_2d_fallback,
        "scale_mm_per_px": round(scale_mm_per_px, 4) if scale_mm_per_px is not None else None,
        "points_3d": {k: [round(v[0], 1), round(v[1], 1), round(v[2], 1)] for k, v in points_3d.items()},
    }
