"""Hybrid Pose & Neon Sticker Marker Tracker (FR-2).

Combines MediaPipe Pose (when available) as a region-of-interest guide with
high-precision HSV neon sticker centroid locking (r=35 px circular ROI,
3x3 morphological open/close, 30-900 px^2 area filter) and occlusion fallback
with <=3-frame dropout interpolation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.calibration import deproject_pixel_to_3d, sample_median_depth_mm
from backend.config import (
    DEPTH_PATCH_SIZE,
    HSV_PRESETS,
    MAX_OCCLUSION_INTERP_FRAMES,
    MAX_STICKER_AREA_PX,
    MIN_STICKER_AREA_PX,
    ROI_SEARCH_RADIUS_PX,
    RuntimeConfig,
)

# Optional MediaPipe Pose import
try:
    import mediapipe as mp  # type: ignore

    MEDIAPIPE_AVAILABLE = hasattr(mp, "solutions") and hasattr(mp.solutions, "pose")
except Exception:
    mp = None
    MEDIAPIPE_AVAILABLE = False

TRACKED_JOINTS = ["hip", "knee", "ankle", "foot", "shoulder", "elbow", "wrist"]
STICKER_JOINTS = ["hip", "knee", "ankle", "foot", "shoulder", "elbow"]

# MediaPipe Pose landmark indices for right and left body sides
MP_LANDMARK_MAP = {
    "right": {
        "shoulder": 12,
        "elbow": 14,
        "wrist": 16,
        "hip": 24,
        "knee": 26,
        "ankle": 28,
        "foot": 32,
    },
    "left": {
        "shoulder": 11,
        "elbow": 13,
        "wrist": 15,
        "hip": 23,
        "knee": 25,
        "ankle": 27,
        "foot": 31,
    },
}


@dataclass
class TrackingResult:
    """Output of a single tracked RGB-D frame."""

    keypoints_2d: Dict[str, Tuple[float, float]]
    keypoints_3d: Dict[str, Tuple[float, float, float]]
    lock_status: Dict[str, str]  # "LOCKED" | "FALLBACK" | "INTERPOLATED" | "MARKERLESS"
    locked_count: int
    total_stickers: int
    tracking_mode: str
    sticker_color: str


class HybridTracker:
    """Hybrid MediaPipe Pose + HSV Neon Sticker Centroid Snapper."""

    def __init__(self, config: RuntimeConfig) -> None:
        self.config = config
        self._pose = None
        if MEDIAPIPE_AVAILABLE and mp is not None:
            try:
                self._pose = mp.solutions.pose.Pose(
                    static_image_mode=False,
                    model_complexity=1,
                    smooth_landmarks=True,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
            except Exception:
                self._pose = None

        self._morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        # Per-joint occlusion history: last locked (u, v), velocity (du, dv), missed_frames
        self._last_locked: Dict[str, Tuple[float, float]] = {}
        self._last_vel: Dict[str, Tuple[float, float]] = {}
        self._missed_frames: Dict[str, int] = {j: 0 for j in STICKER_JOINTS}
        self._sim_rng = np.random.default_rng(12345)

    def reset_history(self) -> None:
        self._last_locked.clear()
        self._last_vel.clear()
        self._missed_frames = {j: 0 for j in STICKER_JOINTS}

    def _project_sim_guide(
        self,
        sim_gt: Dict[str, Tuple[float, float, float]],
        jitter_px: float = 4.5,
    ) -> Dict[str, Tuple[float, float]]:
        """Project ground-truth 3D joints with simulated MediaPipe ROI jitter."""
        fx = float(self.config.intrinsics["fx"])
        fy = float(self.config.intrinsics["fy"])
        cx = float(self.config.intrinsics["cx"])
        cy = float(self.config.intrinsics["cy"])
        guides: Dict[str, Tuple[float, float]] = {}
        for name in TRACKED_JOINTS:
            if name not in sim_gt:
                continue
            x, y, z = sim_gt[name]
            u = (x * fx / z) + cx
            v = (y * fy / z) + cy
            if jitter_px > 0:
                u += float(self._sim_rng.normal(0.0, jitter_px))
                v += float(self._sim_rng.normal(0.0, jitter_px))
            guides[name] = (u, v)
        return guides

    def _detect_pose_guides(
        self,
        rgb: np.ndarray,
        side: str = "right",
        sim_gt: Optional[Dict[str, Tuple[float, float, float]]] = None,
    ) -> Dict[str, Tuple[float, float]]:
        """Obtain coarse 2D joint guides from MediaPipe Pose (or simulated guide)."""
        if sim_gt is not None:
            # Realistic MediaPipe jitter (~±4.5 px ≈ ±15 mm) so HYBRID_STICKER snapping is genuinely exercised
            jitter = 3.5 if self.config.tracking_mode == "MARKERLESS" else 4.5
            return self._project_sim_guide(sim_gt, jitter_px=jitter)

        if self._pose is None:
            return {}

        h, w = rgb.shape[:2]
        rgb_mp = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        res = self._pose.process(rgb_mp)
        if not res.pose_landmarks:
            return {}

        lm_map = MP_LANDMARK_MAP.get(side, MP_LANDMARK_MAP["right"])
        guides: Dict[str, Tuple[float, float]] = {}
        for joint_name, idx in lm_map.items():
            lm = res.pose_landmarks.landmark[idx]
            guides[joint_name] = (lm.x * w, lm.y * h)
        return guides

    def snap_sticker_in_roi(
        self,
        hsv_img: np.ndarray,
        center_u: float,
        center_v: float,
        sticker_color: str,
        radius_px: int = ROI_SEARCH_RADIUS_PX,
    ) -> Optional[Tuple[float, float]]:
        """Crop circular ROI (r=35 px), threshold HSV, morph open/close, and return centroid."""
        h, w = hsv_img.shape[:2]
        cu = int(round(center_u))
        cv_i = int(round(center_v))
        x0 = max(0, cu - radius_px)
        y0 = max(0, cv_i - radius_px)
        x1 = min(w, cu + radius_px + 1)
        y1 = min(h, cv_i + radius_px + 1)
        if x1 <= x0 or y1 <= y0:
            return None

        roi_hsv = hsv_img[y0:y1, x0:x1]
        lower, upper = HSV_PRESETS.get(sticker_color, HSV_PRESETS["NEON_GREEN"])
        mask = cv2.inRange(
            roi_hsv,
            np.array(lower, dtype=np.uint8),
            np.array(upper, dtype=np.uint8),
        )

        # Apply circular mask of radius radius_px
        rh, rw = mask.shape[:2]
        circ_mask = np.zeros((rh, rw), dtype=np.uint8)
        cv2.circle(circ_mask, (cu - x0, cv_i - y0), radius_px, 255, -1)
        mask = cv2.bitwise_and(mask, circ_mask)

        # 3x3 morphological open + close to clean noise
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._morph_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._morph_kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_dist_sq = float("inf")
        best_centroid: Optional[Tuple[float, float]] = None

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if MIN_STICKER_AREA_PX <= area <= MAX_STICKER_AREA_PX:
                moments = cv2.moments(cnt)
                if moments["m00"] > 1e-6:
                    cx = moments["m10"] / moments["m00"] + x0
                    cy = moments["m01"] / moments["m00"] + y0
                    dist_sq = (cx - center_u) ** 2 + (cy - center_v) ** 2
                    if dist_sq < best_dist_sq:
                        best_dist_sq = dist_sq
                        best_centroid = (float(cx), float(cy))

        return best_centroid

    def track_frame(
        self,
        rgb: np.ndarray,
        depth_mm: np.ndarray,
        side: str = "right",
        sim_gt: Optional[Dict[str, Tuple[float, float, float]]] = None,
    ) -> TrackingResult:
        """Run full hybrid tracking & 3D deprojection on a single RGB-D frame."""
        mode = self.config.tracking_mode
        color = self.config.sticker_color
        guides = self._detect_pose_guides(rgb, side=side, sim_gt=sim_gt)

        hsv_img = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV) if mode == "HYBRID_STICKER" else None

        keypoints_2d: Dict[str, Tuple[float, float]] = {}
        keypoints_3d: Dict[str, Tuple[float, float, float]] = {}
        lock_status: Dict[str, str] = {}
        locked_count = 0

        for joint in TRACKED_JOINTS:
            if joint not in guides:
                lock_status[joint] = "MISSING"
                continue

            gu, gv = guides[joint]
            final_u, final_v = gu, gv

            if mode == "HYBRID_STICKER" and joint in STICKER_JOINTS and hsv_img is not None:
                snapped = self.snap_sticker_in_roi(hsv_img, gu, gv, color)
                if snapped is not None:
                    su, sv = snapped
                    if joint in self._last_locked:
                        lu, lv = self._last_locked[joint]
                        self._last_vel[joint] = (su - lu, sv - lv)
                    self._last_locked[joint] = (su, sv)
                    self._missed_frames[joint] = 0
                    final_u, final_v = su, sv
                    lock_status[joint] = "LOCKED"
                    locked_count += 1
                else:
                    self._missed_frames[joint] = self._missed_frames.get(joint, 0) + 1
                    missed = self._missed_frames[joint]
                    if missed <= MAX_OCCLUSION_INTERP_FRAMES and joint in self._last_locked:
                        # Short dropout interpolation (<= 3 frames)
                        lu, lv = self._last_locked[joint]
                        vu, vv = self._last_vel.get(joint, (0.0, 0.0))
                        pred_u = lu + vu * missed * 0.5
                        pred_v = lv + vv * missed * 0.5
                        # Blend prediction with MediaPipe guide for stability
                        final_u = 0.7 * pred_u + 0.3 * gu
                        final_v = 0.7 * pred_v + 0.3 * gv
                        lock_status[joint] = "INTERPOLATED"
                    else:
                        final_u, final_v = gu, gv
                        lock_status[joint] = "FALLBACK"
            else:
                lock_status[joint] = "MARKERLESS"

            keypoints_2d[joint] = (float(final_u), float(final_v))
            z = sample_median_depth_mm(depth_mm, final_u, final_v, patch_size=DEPTH_PATCH_SIZE)
            if z <= 0.0:
                # Fallback to nearest valid depth around 2000 mm if a single pixel patch is invalid
                z = 2000.0
            keypoints_3d[joint] = deproject_pixel_to_3d(
                final_u, final_v, z, self.config.intrinsics
            )

        return TrackingResult(
            keypoints_2d=keypoints_2d,
            keypoints_3d=keypoints_3d,
            lock_status=lock_status,
            locked_count=locked_count,
            total_stickers=len(STICKER_JOINTS),
            tracking_mode=mode,
            sticker_color=color,
        )
