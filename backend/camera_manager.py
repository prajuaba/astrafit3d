"""Dual-stream camera manager: UVC RGB + OpenNI2 Depth + Depth Masking + SIMULATION_MODE.

Runs in a dedicated background daemon thread with a thread-safe ring buffer
so API / WebSocket consumers never block frame acquisition.
"""

from __future__ import annotations

import collections
import math
import platform
import threading
import time
from dataclasses import dataclass, field
from typing import Deque, Dict, Optional, Tuple

import cv2
import numpy as np

from backend.config import (
    OPTIMAL_Z_MAX_MM,
    OPTIMAL_Z_MIN_MM,
    RuntimeConfig,
    SIM_STICKER_BGR,
)

# Optional OpenNI2 import (Windows / Orbbec Astra Pro hardware)
try:
    from openni import openni2, _openni2 as c_api  # type: ignore

    OPENNI_AVAILABLE = True
except Exception:
    openni2 = None
    c_api = None
    OPENNI_AVAILABLE = False


@dataclass
class FramePacket:
    """Synchronized RGB + 16-bit Depth (mm) frame packet."""

    timestamp: float
    frame_id: int
    rgb: np.ndarray                 # HxWx3 uint8 BGR
    depth_mm: np.ndarray            # HxW uint16 millimeters
    masked_rgb: np.ndarray          # Depth-masked BGR for preview
    masked_depth_mm: np.ndarray     # Depth-masked uint16 (0 outside [z_min, z_max])
    median_depth_mm: float
    simulation_mode: bool
    sim_ground_truth: Optional[Dict[str, Tuple[float, float, float]]] = None


class SyntheticCyclistGenerator:
    """Physically consistent 3D RGB-D cyclist & road bike generator for SIMULATION_MODE.

    Projects 3D millimeter bike + rider kinematics through the active pinhole intrinsics
    onto 640x480 RGB and 16-bit millimeter depth images, drawing high-contrast neon
    sticker dots on the 6 anatomical landmarks + Bottom Bracket.
    """

    def __init__(self, config: RuntimeConfig) -> None:
        self.config = config
        self._start_time = time.monotonic()
        self._static_theta = math.radians(175.0)  # near BDC when frozen

    def _project(self, x_mm: float, y_mm: float, z_mm: float) -> Tuple[int, int]:
        fx = float(self.config.intrinsics["fx"])
        fy = float(self.config.intrinsics["fy"])
        cx = float(self.config.intrinsics["cx"])
        cy = float(self.config.intrinsics["cy"])
        u = int(round((x_mm * fx / z_mm) + cx))
        v = int(round((y_mm * fy / z_mm) + cy))
        return u, v

    @staticmethod
    def _solve_2link_ik(
        p0: Tuple[float, float],
        p2: Tuple[float, float],
        l1: float,
        l2: float,
        bend_dir: float,
    ) -> Tuple[float, float]:
        """2D analytical inverse kinematics for hip->knee->ankle or shoulder->elbow->wrist."""
        dx = p2[0] - p0[0]
        dy = p2[1] - p0[1]
        d = math.hypot(dx, dy)
        d = max(abs(l1 - l2) + 1e-3, min(l1 + l2 - 1e-3, d))
        cos_a = (l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)
        cos_a = max(-1.0, min(1.0, cos_a))
        a = math.acos(cos_a)
        base = math.atan2(dy, dx)
        angle = base + bend_dir * a
        return (p0[0] + l1 * math.cos(angle), p0[1] + l1 * math.sin(angle))

    def generate(self, frame_id: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, Tuple[float, float, float]]]:
        w, h = self.config.frame_width, self.config.frame_height
        # Base studio wall at 3100 mm (outside [1200, 2600] depth mask)
        rgb = np.full((h, w, 3), (30, 34, 42), dtype=np.uint8)
        # Subtle matte studio backdrop grid
        for gx in range(0, w, 40):
            cv2.line(rgb, (gx, 0), (gx, h), (36, 41, 50), 1)
        for gy in range(0, h, 40):
            cv2.line(rgb, (0, gy), (w, gy), (36, 41, 50), 1)

        depth = np.full((h, w), 3100, dtype=np.uint16)

        # Direction sign: +1 when facing right (right-side capture), -1 when facing left
        facing = 1.0 if self.config.sim_side == "right" else -1.0
        z_plane = 2000.0  # optimal working distance (1800-2200 mm)

        # Crank angle theta: 0 = TDC (top), 90 = 3 o'clock forward, 180 = BDC (bottom)
        if self.config.sim_static_mode:
            theta = self._static_theta
        else:
            elapsed = time.monotonic() - self._start_time
            rps = self.config.sim_cadence_rpm / 60.0
            theta = (elapsed * rps * 2.0 * math.pi) % (2.0 * math.pi)

        # Coordinate system (camera pinhole): +X right, +Y down, +Z forward from camera
        # Bottom Bracket at (0, +220 mm, 2000 mm)
        bb_x, bb_y = 0.0, 220.0
        wheel_r = 340.0
        # Wheelbase = 990 mm (rear axle -415, front axle +575 along facing dir)
        rear_axle = (bb_x - facing * 415.0, bb_y - 68.0)
        front_axle = (bb_x + facing * 575.0, bb_y - 68.0)

        # Bike contact points (with live simulation offsets for before/after testing)
        saddle_h_offset = self.config.sim_saddle_delta_mm
        reach_offset = self.config.sim_reach_delta_mm
        stack_offset = self.config.sim_stack_delta_mm

        # Saddle top center (~680 mm above BB, ~205 mm setback behind BB)
        saddle = (
            bb_x - facing * 205.0,
            bb_y - (645.0 + saddle_h_offset),
        )
        # Handlebar hoods (effective stack ~600 mm, effective reach ~485 mm)
        handlebar = (
            bb_x + facing * (485.0 + reach_offset),
            bb_y - (600.0 + stack_offset),
        )

        # Crank & pedal (170 mm crank)
        crank_len = 170.0
        pedal_x = bb_x + facing * crank_len * math.sin(theta)
        pedal_y = bb_y - crank_len * math.cos(theta)

        # Foot (5th metatarsal near pedal) & ankle (~135 mm behind/above pedal with slight ankling)
        ankling = math.radians(16.0 + 6.0 * math.sin(theta - 0.6))
        foot = (pedal_x, pedal_y)
        ankle = (
            foot[0] - facing * 135.0 * math.cos(ankling),
            foot[1] - 135.0 * math.sin(ankling),
        )

        # Hip (Greater Trochanter slightly above saddle)
        hip = (saddle[0] + facing * 15.0, saddle[1] - 38.0)

        # Knee via 2-link IK (femur=435 mm, tibia=425 mm) -> ~144 deg max knee ext at BDC
        # In camera coords (+Y down), knee is in front of hip-ankle line:
        # for facing=+1, bend_dir=-1 shifts knee to +X (forward); for facing=-1, bend_dir=+1 shifts to -X
        femur = 435.0
        tibia = 425.0
        knee = self._solve_2link_ik(hip, ankle, femur, tibia, bend_dir=-facing)

        # Left side slightly asymmetric by ~2.5 deg for realistic symmetry demo
        torso_len = 515.0
        torso_angle_deg = 40.5 + (stack_offset * 0.12) - (reach_offset * 0.08)
        if self.config.sim_side == "left":
            torso_angle_deg -= 1.0
        torso_rad = math.radians(torso_angle_deg)
        shoulder = (
            hip[0] + facing * torso_len * math.cos(torso_rad),
            hip[1] - torso_len * math.sin(torso_rad),
        )

        wrist = (handlebar[0], handlebar[1] - 12.0)
        upper_arm = 305.0
        forearm = 265.0
        # Elbow bends downward (+Y): bend_dir=+facing bends elbow toward +Y
        elbow = self._solve_2link_ik(shoulder, wrist, upper_arm, forearm, bend_dir=facing)

        # Subtle Z-axis lateral knee wobble across downstroke (~4.2 mm right, ~6.8 mm left)
        wobble_amp = 2.1 if self.config.sim_side == "right" else 3.4
        z_knee = z_plane + wobble_amp * math.sin(2.0 * theta)
        z_hip = z_plane
        z_ankle = z_plane
        z_foot = z_plane
        z_shoulder = z_plane
        z_elbow = z_plane
        z_wrist = z_plane

        # Tiny realistic sensor noise (±0.35 px / ±0.8 mm) except negligible in static
        rng = np.random.default_rng(frame_id + 42)
        z_noise = 0.6 if self.config.sim_static_mode else 1.2

        # Draw bike in RGB + Depth (at z_plane)
        p_rear = self._project(rear_axle[0], rear_axle[1], z_plane)
        p_front = self._project(front_axle[0], front_axle[1], z_plane)
        p_bb = self._project(bb_x, bb_y, z_plane)
        p_saddle = self._project(saddle[0], saddle[1], z_plane)
        p_bar = self._project(handlebar[0], handlebar[1], z_plane)
        p_head = self._project(bb_x + facing * 420.0, bb_y - 540.0, z_plane)
        p_seat_cluster = self._project(bb_x - facing * 170.0, bb_y - 535.0, z_plane)
        wheel_r_px = int(round(wheel_r * float(self.config.intrinsics["fx"]) / z_plane))

        # Wheels
        for center in (p_rear, p_front):
            cv2.circle(rgb, center, wheel_r_px, (72, 82, 96), 5)
            cv2.circle(rgb, center, 10, (140, 155, 175), -1)
            cv2.circle(depth, center, wheel_r_px, int(z_plane), 8)
            cv2.circle(depth, center, 14, int(z_plane), -1)

        # Frame tubes
        frame_segments = [
            (p_rear, p_bb),
            (p_rear, p_seat_cluster),
            (p_bb, p_seat_cluster),
            (p_seat_cluster, p_saddle),
            (p_bb, p_head),
            (p_seat_cluster, p_head),
            (p_head, p_front),
            (p_head, p_bar),
        ]
        for a, b in frame_segments:
            cv2.line(rgb, a, b, (95, 110, 130), 6, cv2.LINE_AA)
            cv2.line(depth, a, b, int(z_plane), 12)

        # Saddle & handlebar pads
        cv2.line(rgb, (p_saddle[0] - 24, p_saddle[1]), (p_saddle[0] + 24, p_saddle[1]), (45, 50, 58), 8)
        cv2.circle(rgb, p_bar, 9, (55, 65, 80), -1)
        cv2.circle(depth, p_saddle, 16, int(z_plane), -1)
        cv2.circle(depth, p_bar, 16, int(z_plane), -1)

        # Project rider joints
        joints_3d: Dict[str, Tuple[float, float, float]] = {
            "hip": (hip[0], hip[1], z_hip),
            "knee": (knee[0], knee[1], z_knee),
            "ankle": (ankle[0], ankle[1], z_ankle),
            "foot": (foot[0], foot[1], z_foot),
            "shoulder": (shoulder[0], shoulder[1], z_shoulder),
            "elbow": (elbow[0], elbow[1], z_elbow),
            "wrist": (wrist[0], wrist[1], z_wrist),
            "bb": (bb_x, bb_y, z_plane),
        }
        pts_2d = {k: self._project(*v) for k, v in joints_3d.items()}

        # Draw rider body silhouette (dark cycling kit for high sticker contrast)
        limbs = [
            ("hip", "knee", 26, (50, 55, 68)),
            ("knee", "ankle", 20, (68, 74, 88)),
            ("ankle", "foot", 14, (45, 48, 56)),
            ("hip", "shoulder", 32, (58, 66, 82)),
            ("shoulder", "elbow", 18, (64, 72, 88)),
            ("elbow", "wrist", 14, (74, 82, 98)),
        ]
        for j1, j2, thickness, color in limbs:
            p1, p2 = pts_2d[j1], pts_2d[j2]
            z_mid = int(round((joints_3d[j1][2] + joints_3d[j2][2]) * 0.5 + rng.normal(0, z_noise)))
            cv2.line(rgb, p1, p2, color, thickness, cv2.LINE_AA)
            cv2.line(depth, p1, p2, z_mid, thickness + 4)

        # Rider head / helmet
        head_x = shoulder[0] + facing * 135.0
        head_y = shoulder[1] - 95.0
        p_head_rider = self._project(head_x, head_y, z_plane)
        cv2.circle(rgb, p_head_rider, 20, (82, 92, 110), -1)
        cv2.circle(depth, p_head_rider, 22, int(z_plane), -1)

        # Draw 6+1 high-contrast neon sticker dots on joints + BB
        sticker_bgr = SIM_STICKER_BGR.get(self.config.sticker_color, SIM_STICKER_BGR["NEON_GREEN"])
        sticker_joints = ["hip", "knee", "ankle", "foot", "shoulder", "elbow", "bb"]
        for name in sticker_joints:
            px, py = pts_2d[name]
            z_val = int(round(joints_3d[name][2] + rng.normal(0, z_noise)))
            cv2.circle(rgb, (px, py), 6, sticker_bgr, -1, cv2.LINE_AA)
            cv2.circle(depth, (px, py), 9, max(500, z_val), -1)

        # Wrist depth patch
        cv2.circle(depth, pts_2d["wrist"], 9, int(round(z_wrist)), -1)

        return rgb, depth, joints_3d


class CameraManager:
    """Thread-safe dual-stream camera manager (UVC RGB + OpenNI2 Depth) with SIMULATION_MODE."""

    MAX_OPENNI_RETRIES = 3

    def __init__(self, config: RuntimeConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._buffer: Deque[FramePacket] = collections.deque(maxlen=4)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._rgb_cap: Optional[cv2.VideoCapture] = None
        self._openni_dev = None
        self._depth_stream = None

        self.rgb_ok: bool = False
        self.depth_ok: bool = False
        self.simulation_mode: bool = False
        self.camera_warning: Optional[str] = None
        self.fps: float = 0.0
        self.frame_drops: int = 0
        self._frame_id: int = 0
        self._sim = SyntheticCyclistGenerator(config)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._init_hardware()
        self._thread = threading.Thread(target=self._capture_loop, name="AstraFitCameraThread", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._release_hardware()

    def reconfigure(self) -> None:
        """Re-initialize hardware when rgb_index or simulation setting changes."""
        was_running = self._thread is not None and self._thread.is_alive()
        if was_running:
            self.stop()
            self.start()
        else:
            self._init_hardware()

    def _init_hardware(self) -> None:
        self._release_hardware()
        self.rgb_ok = False
        self.depth_ok = False
        self.camera_warning = None

        if self.config.force_simulation:
            self.simulation_mode = True
            self.camera_warning = "Running in forced SIMULATION_MODE."
            return

        # 1. Try UVC RGB stream
        try:
            backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
            cap = cv2.VideoCapture(self.config.rgb_index, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.frame_width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.frame_height)
                cap.set(cv2.CAP_PROP_FPS, self.config.target_fps)
                ok, test_frame = cap.read()
                if ok and test_frame is not None:
                    self._rgb_cap = cap
                    self.rgb_ok = True
                else:
                    cap.release()
            else:
                cap.release()
        except Exception as exc:
            self.camera_warning = f"RGB init failed: {exc}"

        # 2. Try OpenNI2 Depth stream
        if OPENNI_AVAILABLE and openni2 is not None:
            try:
                if not openni2.is_initialized():
                    openni2.initialize(self.config.openni2_redist)
                dev = openni2.Device.open_any()
                depth_stream = dev.create_depth_stream()
                depth_stream.set_video_mode(
                    c_api.OniVideoMode(
                        pixelFormat=c_api.OniPixelFormat.ONI_PIXEL_FORMAT_DEPTH_1_MM,
                        resolutionX=self.config.frame_width,
                        resolutionY=self.config.frame_height,
                        fps=self.config.target_fps,
                    )
                )
                depth_stream.start()
                self._openni_dev = dev
                self._depth_stream = depth_stream
                self.depth_ok = True
            except Exception as exc:
                self.camera_warning = f"OpenNI2 depth unavailable ({exc}); entering SIMULATION_MODE."

        # 3. Graceful degradation to SIMULATION_MODE (NFR-3)
        if not (self.rgb_ok and self.depth_ok):
            self._release_hardware()
            self.simulation_mode = True
            if not self.camera_warning:
                self.camera_warning = (
                    "Orbbec Astra Pro / OpenNI2 not detected; running in SIMULATION_MODE."
                )
        else:
            self.simulation_mode = False

    def _release_hardware(self) -> None:
        if self._rgb_cap is not None:
            try:
                self._rgb_cap.release()
            except Exception:
                pass
            self._rgb_cap = None
        if self._depth_stream is not None:
            try:
                self._depth_stream.stop()
            except Exception:
                pass
            self._depth_stream = None
        if self._openni_dev is not None:
            try:
                self._openni_dev.close()
            except Exception:
                pass
            self._openni_dev = None

    def _apply_depth_mask(
        self, rgb: np.ndarray, depth_mm: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        if not self.config.depth_mask_enabled:
            return rgb.copy(), depth_mm.copy()

        mask = (depth_mm >= self.config.z_min_mm) & (depth_mm <= self.config.z_max_mm)
        masked_depth = np.where(mask, depth_mm, 0).astype(np.uint16)
        # Keep foreground vivid; dim background cleanly for studio overlay without green screen
        masked_rgb = np.where(mask[:, :, None], rgb, (rgb * 0.18).astype(np.uint8))
        return masked_rgb, masked_depth

    @staticmethod
    def _compute_center_median_depth(depth_mm: np.ndarray) -> float:
        h, w = depth_mm.shape[:2]
        roi = depth_mm[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
        valid = roi[(roi > 400) & (roi < 2900)]
        if valid.size == 0:
            valid = roi[roi > 0]
        if valid.size == 0:
            return 0.0
        return float(np.median(valid))

    def _capture_loop(self) -> None:
        target_dt = 1.0 / max(1, self.config.target_fps)
        fps_window: Deque[float] = collections.deque(maxlen=30)
        openni_retries = 0

        while not self._stop_event.is_set():
            t0 = time.monotonic()
            sim_gt = None

            if self.simulation_mode:
                rgb, depth_mm, sim_gt = self._sim.generate(self._frame_id)
            else:
                try:
                    ok, rgb_raw = self._rgb_cap.read()  # type: ignore[union-attr]
                    if not ok or rgb_raw is None:
                        self.frame_drops += 1
                        time.sleep(0.01)
                        continue
                    if rgb_raw.shape[1] != self.config.frame_width or rgb_raw.shape[0] != self.config.frame_height:
                        rgb = cv2.resize(rgb_raw, (self.config.frame_width, self.config.frame_height))
                    else:
                        rgb = rgb_raw

                    d_frame = self._depth_stream.read_frame()  # type: ignore[union-attr]
                    d_buf = d_frame.get_buffer_as_uint16()
                    depth_mm = np.frombuffer(d_buf, dtype=np.uint16).reshape(
                        (self.config.frame_height, self.config.frame_width)
                    )
                    openni_retries = 0
                except Exception as exc:
                    self.frame_drops += 1
                    openni_retries += 1
                    if openni_retries >= self.MAX_OPENNI_RETRIES:
                        self.camera_warning = f"OpenNI2 timeout after {self.MAX_OPENNI_RETRIES} retries ({exc}); switched to SIMULATION_MODE."
                        self._release_hardware()
                        self.rgb_ok = False
                        self.depth_ok = False
                        self.simulation_mode = True
                    time.sleep(0.05)
                    continue

            masked_rgb, masked_depth = self._apply_depth_mask(rgb, depth_mm)
            median_z = self._compute_center_median_depth(masked_depth if self.config.depth_mask_enabled else depth_mm)

            self._frame_id += 1
            packet = FramePacket(
                timestamp=time.time(),
                frame_id=self._frame_id,
                rgb=rgb,
                depth_mm=depth_mm,
                masked_rgb=masked_rgb,
                masked_depth_mm=masked_depth,
                median_depth_mm=median_z,
                simulation_mode=self.simulation_mode,
                sim_ground_truth=sim_gt,
            )

            with self._lock:
                self._buffer.append(packet)

            now = time.monotonic()
            fps_window.append(now)
            if len(fps_window) >= 2:
                span = fps_window[-1] - fps_window[0]
                if span > 0:
                    self.fps = (len(fps_window) - 1) / span

            elapsed = now - t0
            sleep_s = target_dt - elapsed
            if sleep_s > 0:
                time.sleep(sleep_s)

    def get_latest_frame(self) -> Optional[FramePacket]:
        with self._lock:
            if not self._buffer:
                return None
            return self._buffer[-1]

    def get_distance_status(self, median_depth_mm: float) -> str:
        if OPTIMAL_Z_MIN_MM <= median_depth_mm <= OPTIMAL_Z_MAX_MM:
            return "GREEN"
        if 1500.0 <= median_depth_mm <= 2500.0:
            return "AMBER"
        return "RED"
