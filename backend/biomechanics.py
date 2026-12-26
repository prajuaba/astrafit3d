"""3D Biomechanical Engine: joint angles, circle-fit crank phase, SavGol smoothing, CubicSpline averaging."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter


def angle_3d(
    a: Tuple[float, float, float] | np.ndarray,
    b: Tuple[float, float, float] | np.ndarray,
    c: Tuple[float, float, float] | np.ndarray,
) -> float:
    """3D joint angle in degrees at vertex B given points A, B, C (Section 5)."""
    pa = np.asarray(a, dtype=np.float64)
    pb = np.asarray(b, dtype=np.float64)
    pc = np.asarray(c, dtype=np.float64)
    u = pa - pb
    v = pc - pb
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu < 1e-6 or nv < 1e-6:
        return 0.0
    cos_val = float(np.dot(u, v) / (nu * nv))
    cos_val = max(-1.0, min(1.0, cos_val))
    return float(math.degrees(math.acos(cos_val)))


def compute_frame_angles(
    kp3d: Dict[str, Tuple[float, float, float]],
    side: str = "right",
) -> Dict[str, float]:
    """Compute instantaneous 3D biomechanical angles and offsets from a single frame."""
    facing = 1.0 if side == "right" else -1.0
    metrics: Dict[str, float] = {}

    if all(k in kp3d for k in ("hip", "knee", "ankle")):
        metrics["knee_angle"] = round(angle_3d(kp3d["hip"], kp3d["knee"], kp3d["ankle"]), 2)
        mean_z_ha = 0.5 * (kp3d["hip"][2] + kp3d["ankle"][2])
        metrics["lateral_knee_offset_mm"] = round(kp3d["knee"][2] - mean_z_ha, 2)

    if all(k in kp3d for k in ("shoulder", "hip", "knee")):
        metrics["hip_angle"] = round(angle_3d(kp3d["shoulder"], kp3d["hip"], kp3d["knee"]), 2)

    if all(k in kp3d for k in ("hip", "shoulder")):
        # Image +Y is down, so upward vertical rise is (hip_y - shoulder_y)
        dx = abs(kp3d["shoulder"][0] - kp3d["hip"][0])
        dy = kp3d["hip"][1] - kp3d["shoulder"][1]
        metrics["torso_angle"] = round(math.degrees(math.atan2(dy, max(dx, 1e-6))), 2)

    if all(k in kp3d for k in ("hip", "shoulder", "elbow")):
        metrics["shoulder_flexion"] = round(
            angle_3d(kp3d["hip"], kp3d["shoulder"], kp3d["elbow"]), 2
        )

    if all(k in kp3d for k in ("shoulder", "elbow", "wrist")):
        metrics["elbow_flexion"] = round(
            angle_3d(kp3d["shoulder"], kp3d["elbow"], kp3d["wrist"]), 2
        )

    if all(k in kp3d for k in ("knee", "foot")):
        # Positive KOPS = knee forward of pedal spindle along facing direction
        metrics["kops_mm"] = round((kp3d["knee"][0] - kp3d["foot"][0]) * facing, 2)

    return metrics


def fit_circle_2d(xs: np.ndarray, ys: np.ndarray) -> Tuple[float, float, float]:
    """Least-squares algebraic (Kasa) 2D circle fit returning (cx, cy, radius)."""
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if x.size < 3:
        return float(np.mean(x)), float(np.mean(y)), 170.0

    # Solve x^2 + y^2 = A*x + B*y + C
    mat = np.column_stack([x, y, np.ones_like(x)])
    rhs = x * x + y * y
    coeffs, _, _, _ = np.linalg.lstsq(mat, rhs, rcond=None)
    cx = 0.5 * coeffs[0]
    cy = 0.5 * coeffs[1]
    r_sq = coeffs[2] + cx * cx + cy * cy
    radius = math.sqrt(max(r_sq, 1.0))
    return float(cx), float(cy), float(radius)


def compute_crank_angles_deg(
    foot_x: np.ndarray,
    foot_y: np.ndarray,
    side: str = "right",
) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """Determine crank angle theta in [0, 360) deg (0=TDC, 90=3 o'clock forward, 180=BDC).

    Uses least-squares circle fit on the foot/ankle sagittal (X, Y) trajectory.
    """
    cx, cy, r = fit_circle_2d(foot_x, foot_y)
    facing = 1.0 if side == "right" else -1.0
    # Forward horizontal offset along bike travel direction:
    dx = (foot_x - cx) * facing
    # Upward vertical offset (image +Y is down, so up is cy - y):
    dy_up = cy - foot_y
    # 0 deg at TDC (dx=0, dy_up>0), 90 deg at 3 o'clock (dx>0, dy_up=0), 180 deg at BDC (dx=0, dy_up<0)
    theta_rad = np.arctan2(dx, dy_up)
    theta_deg = np.mod(np.degrees(theta_rad), 360.0)
    return theta_deg, (cx, cy, r)


def smooth_trajectory_savgol(
    points: np.ndarray,
    window_length: int = 7,
    polyorder: int = 2,
) -> np.ndarray:
    """Apply Savitzky-Golay filter (window=7, polyorder=2) along axis 0 to suppress 30 fps jitter."""
    arr = np.asarray(points, dtype=np.float64)
    n = arr.shape[0]
    if n < 5:
        return arr.copy()
    win = min(window_length, n if n % 2 == 1 else n - 1)
    if win <= polyorder:
        return arr.copy()
    return savgol_filter(arr, window_length=win, polyorder=polyorder, axis=0)


@dataclass
class MultiRevSample:
    timestamp: float
    keypoints_3d: Dict[str, Tuple[float, float, float]]


def analyze_multi_revolution(
    samples: List[MultiRevSample],
    side: str = "right",
    min_cadence_rpm: float = 50.0,
) -> Dict[str, Any]:
    """Run full FR-3 multi-revolution biomechanical analysis over a recorded window.

    Steps:
    1. Smooth 3D joint trajectories with Savitzky-Golay (window=7, polyorder=2).
    2. Fit 2D circle to foot/ankle trajectory to sync crank angle theta in [0, 360).
    3. Reject frames where cadence < 50 RPM or rider stands up (hip rises > 60 mm).
    4. Bin & interpolate continuous 0-360 deg curves via CubicSpline.
    5. Extract FR-3 summary metrics.
    """
    required_joints = ("hip", "knee", "ankle", "foot", "shoulder", "elbow", "wrist")
    valid_samples = [
        s for s in samples if all(j in s.keypoints_3d for j in required_joints)
    ]
    n_total = len(samples)
    if len(valid_samples) < 10:
        raise ValueError("Insufficient valid tracked frames for multi-revolution analysis.")

    timestamps = np.array([s.timestamp for s in valid_samples], dtype=np.float64)
    # Build (N, 3) arrays per joint and apply Savitzky-Golay smoothing
    smoothed: Dict[str, np.ndarray] = {}
    for j in required_joints:
        raw = np.array([s.keypoints_3d[j] for s in valid_samples], dtype=np.float64)
        smoothed[j] = smooth_trajectory_savgol(raw, window_length=7, polyorder=2)

    # Crank angle sync from foot trajectory
    crank_deg, circle_fit = compute_crank_angles_deg(
        smoothed["foot"][:, 0], smoothed["foot"][:, 1], side=side
    )

    # Compute instantaneous cadence (RPM) from unwrapped crank angle
    unwrapped_rad = np.unwrap(np.radians(crank_deg))
    dt = np.gradient(timestamps)
    dt = np.where(dt <= 1e-4, 1.0 / 30.0, dt)
    dtheta_dt = np.abs(np.gradient(unwrapped_rad) / dt)  # rad/s
    inst_rpm = dtheta_dt * 60.0 / (2.0 * math.pi)
    # Smooth cadence estimate
    inst_rpm_smooth = smooth_trajectory_savgol(inst_rpm, window_length=7, polyorder=2)

    # Standing-up detection: hip rises > 60 mm above median seated hip Y (image +Y down, so standing = smaller Y)
    median_hip_y = float(np.median(smoothed["hip"][:, 1]))
    seated_mask = (median_hip_y - smoothed["hip"][:, 1]) <= 60.0
    cadence_mask = inst_rpm_smooth >= min_cadence_rpm
    accepted_mask = seated_mask & cadence_mask

    # If everything was rejected (e.g., short/slow test clip), keep seated frames as fallback
    if int(np.sum(accepted_mask)) < 8:
        accepted_mask = seated_mask if int(np.sum(seated_mask)) >= 8 else np.ones(len(valid_samples), dtype=bool)

    idx = np.where(accepted_mask)[0]
    accepted_count = int(idx.size)
    avg_cadence = float(np.median(inst_rpm_smooth[idx]))
    total_revs = int(max(1, round(abs(unwrapped_rad[idx[-1]] - unwrapped_rad[idx[0]]) / (2.0 * math.pi))))

    # Compute per-frame metrics on smoothed accepted frames
    knee_arr = np.empty(accepted_count, dtype=np.float64)
    hip_arr = np.empty(accepted_count, dtype=np.float64)
    torso_arr = np.empty(accepted_count, dtype=np.float64)
    shoulder_arr = np.empty(accepted_count, dtype=np.float64)
    elbow_arr = np.empty(accepted_count, dtype=np.float64)
    kops_arr = np.empty(accepted_count, dtype=np.float64)
    wobble_arr = np.empty(accepted_count, dtype=np.float64)
    theta_acc = crank_deg[idx]

    for k, i in enumerate(idx):
        frame_kp = {j: tuple(smoothed[j][i]) for j in required_joints}
        m = compute_frame_angles(frame_kp, side=side)
        knee_arr[k] = m["knee_angle"]
        hip_arr[k] = m["hip_angle"]
        torso_arr[k] = m["torso_angle"]
        shoulder_arr[k] = m["shoulder_flexion"]
        elbow_arr[k] = m["elbow_flexion"]
        kops_arr[k] = m["kops_mm"]
        wobble_arr[k] = m["lateral_knee_offset_mm"]

    # Bin into 36 phase buckets (every 10 deg) and interpolate continuous 0..355 deg curve via CubicSpline
    grid_deg = np.arange(0.0, 360.0, 5.0)  # 72 points

    def _fit_periodic_curve(values: np.ndarray) -> np.ndarray:
        bin_edges = np.linspace(0.0, 360.0, 37)
        bin_centers = []
        bin_means = []
        for b in range(36):
            mask = (theta_acc >= bin_edges[b]) & (theta_acc < bin_edges[b + 1])
            if np.any(mask):
                bin_centers.append(0.5 * (bin_edges[b] + bin_edges[b + 1]))
                bin_means.append(float(np.mean(values[mask])))
        if len(bin_centers) < 4:
            return np.full_like(grid_deg, float(np.mean(values)))
        # Wrap endpoints periodically for smooth 0/360 continuity
        x_pts = np.array([bin_centers[-1] - 360.0] + bin_centers + [bin_centers[0] + 360.0])
        y_pts = np.array([bin_means[-1]] + bin_means + [bin_means[0]])
        cs = CubicSpline(x_pts, y_pts, bc_type="not-a-knot")
        return cs(grid_deg)

    knee_curve = _fit_periodic_curve(knee_arr)
    hip_curve = _fit_periodic_curve(hip_arr)
    wobble_curve = _fit_periodic_curve(wobble_arr)
    kops_curve = _fit_periodic_curve(kops_arr)

    # Extract FR-3 metrics from continuous curves
    # Max Knee Extension at BDC (~165-195 deg)
    bdc_mask = (grid_deg >= 165.0) & (grid_deg <= 195.0)
    max_knee_ext = float(np.max(knee_curve[bdc_mask])) if np.any(bdc_mask) else float(np.max(knee_curve))

    # Closed Hip Angle at TDC (~350-20 deg)
    tdc_mask = (grid_deg >= 350.0) | (grid_deg <= 20.0)
    closed_hip_angle = float(np.min(hip_curve[tdc_mask])) if np.any(tdc_mask) else float(np.min(hip_curve))

    # KOPS at 3 o'clock (theta = 90 deg -> index 18 on 5-deg grid)
    kops_at_90 = float(kops_curve[int(round(90.0 / 5.0))])

    # Lateral knee wobble peak-to-peak across downstroke (0..180 deg)
    downstroke_mask = (grid_deg >= 0.0) & (grid_deg <= 180.0)
    ds_wobble = wobble_curve[downstroke_mask]
    lateral_wobble_pp = float(np.max(ds_wobble) - np.min(ds_wobble)) if ds_wobble.size else 0.0

    summary_metrics = {
        "max_knee_ext": round(max_knee_ext, 1),
        "closed_hip_angle": round(closed_hip_angle, 1),
        "torso_angle": round(float(np.mean(torso_arr)), 1),
        "shoulder_flexion": round(float(np.mean(shoulder_arr)), 1),
        "elbow_flexion": round(float(np.mean(elbow_arr)), 1),
        "kops_mm": round(kops_at_90, 1),
        "lateral_knee_wobble_mm": round(lateral_wobble_pp, 1),
    }

    return {
        "frames_captured": n_total,
        "frames_accepted": accepted_count,
        "revolutions_detected": total_revs,
        "avg_cadence_rpm": round(avg_cadence, 1),
        "circle_fit": {
            "cx_mm": round(circle_fit[0], 1),
            "cy_mm": round(circle_fit[1], 1),
            "radius_mm": round(circle_fit[2], 1),
        },
        "metrics": summary_metrics,
        "crank_angles_deg": [float(x) for x in grid_deg.tolist()],
        "curves": {
            "knee_angle": [round(float(x), 2) for x in knee_curve.tolist()],
            "hip_angle": [round(float(x), 2) for x in hip_curve.tolist()],
            "lateral_knee_offset_mm": [round(float(x), 2) for x in wobble_curve.tolist()],
            "kops_mm": [round(float(x), 2) for x in kops_curve.tolist()],
        },
    }
