"""FastAPI backend server for AstraFit 3D: REST endpoints, WebSocket 30 Hz stream, and PDF report rendering."""

from __future__ import annotations

import asyncio
import base64
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from jinja2 import Environment, FileSystemLoader, select_autoescape

from backend.biomechanics import MultiRevSample, analyze_multi_revolution, compute_frame_angles
from backend.calibration import StereoCalibrator, measure_bike_geometry
from backend.camera_manager import CameraManager
from backend.config import DB_PATH, FRONTEND_DIR, RuntimeConfig, TARGET_FRAMES
from backend.database import Database
from backend.models import (
    BaselineSaveRequest,
    BikeCreate,
    BikeMeasureRequest,
    BikeMeasureResponse,
    BikeResponse,
    CameraConfigRequest,
    CameraConfigResponse,
    CheckerboardCaptureResponse,
    FrameMatchResponse,
    HealthResponse,
    OptimizeRequest,
    OptimizeResponse,
    RiderCreate,
    RiderResponse,
    SessionRecordRequest,
    SessionRecordResponse,
    SymmetryCompareRequest,
    SymmetryCompareResponse,
)
from backend.solver import (
    compare_symmetry,
    estimate_aero_cda,
    evaluate_metric_alerts,
    match_target_frame,
    optimize_fit,
    simulate_fatigue_drift,
)
from backend.tracker import HybridTracker


class AppState:
    """Shared runtime state for camera, tracker, calibrator, database, and live overlays."""

    def __init__(self, db_path: Path | str = DB_PATH, force_simulation: bool = False) -> None:
        self.config = RuntimeConfig(force_simulation=force_simulation)
        self.config.load_calibration()
        self.db = Database(db_path=db_path)
        self.camera = CameraManager(self.config)
        self.tracker = HybridTracker(self.config)
        self.calibrator = StereoCalibrator(self.config)

        # In-memory live workflow state (Before/After Ghost, Symmetry, Snapshots)
        self.baseline_metrics: Optional[Dict[str, float]] = None
        self.baseline_skeleton_2d: Optional[Dict[str, List[float]]] = None
        self.baseline_contact_points: Optional[Dict[str, float]] = None
        self.symmetry_passes: Dict[str, Dict[str, float]] = {}  # {"right": ..., "left": ...}
        self.session_snapshots: Dict[int, str] = {}              # session_id -> base64 JPEG
        self.last_tracked_2d: Dict[str, List[float]] = {}
        self.last_angles: Dict[str, float] = {}


def _encode_jpeg_b64(img: np.ndarray, quality: int = 75) -> str:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _encode_depth_colormap_b64(depth_mm: np.ndarray, z_min: int, z_max: int) -> str:
    span = max(1, z_max - z_min)
    norm = np.clip((depth_mm.astype(np.float32) - z_min) / span, 0.0, 1.0)
    u8 = (255.0 * (1.0 - norm)).astype(np.uint8)
    u8 = np.where(depth_mm > 0, u8, 0)
    colored = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    colored[depth_mm == 0] = (12, 16, 24)
    return _encode_jpeg_b64(colored, quality=65)


def create_app(db_path: Path | str = DB_PATH, force_simulation: bool = False) -> FastAPI:
    state = AppState(db_path=db_path, force_simulation=force_simulation)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        state.camera.start()
        # Wait briefly for first frame packet
        deadline = time.monotonic() + 2.0
        while state.camera.get_latest_frame() is None and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        try:
            yield
        finally:
            state.camera.stop()

    app = FastAPI(
        title="AstraFit 3D",
        description="Local-first 3D RGB-D bike fitting application (Orbbec Astra Pro + Hybrid Sticker Tracking)",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.astrafit = state

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    jinja_env = Environment(
        loader=FileSystemLoader(str(FRONTEND_DIR)),
        autoescape=select_autoescape(["html", "xml"]),
    )

    # --- Frontend Entrypoint ---
    @app.get("/", response_class=HTMLResponse)
    async def serve_frontend() -> HTMLResponse:
        index_path = FRONTEND_DIR / "index.html"
        if not index_path.exists():
            return HTMLResponse("<h1>AstraFit 3D Frontend Missing</h1>", status_code=404)
        return HTMLResponse(index_path.read_text(encoding="utf-8"))

    # --- Health & Camera Config ---
    @app.get("/api/health", response_model=HealthResponse)
    async def get_health() -> HealthResponse:
        pkt = state.camera.get_latest_frame()
        median_z = pkt.median_depth_mm if pkt else 0.0
        return HealthResponse(
            rgb_ok=state.camera.rgb_ok or state.camera.simulation_mode,
            depth_ok=state.camera.depth_ok or state.camera.simulation_mode,
            fps=round(state.camera.fps, 1),
            frame_drops=state.camera.frame_drops,
            median_depth_mm=round(median_z, 1),
            distance_status=state.camera.get_distance_status(median_z),  # type: ignore[arg-type]
            simulation_mode=state.camera.simulation_mode,
            tracking_mode=state.config.tracking_mode,
            sticker_color=state.config.sticker_color,
            depth_mask_enabled=state.config.depth_mask_enabled,
            camera_warning=state.camera.camera_warning,
        )

    @app.post("/api/camera/config", response_model=CameraConfigResponse)
    async def update_camera_config(req: CameraConfigRequest) -> CameraConfigResponse:
        need_reinit = False
        if req.rgb_index is not None and req.rgb_index != state.config.rgb_index:
            state.config.rgb_index = req.rgb_index
            need_reinit = True
        if req.z_min is not None:
            state.config.z_min_mm = req.z_min
        if req.z_max is not None:
            state.config.z_max_mm = req.z_max
        if req.depth_mask_enabled is not None:
            state.config.depth_mask_enabled = req.depth_mask_enabled
        if req.mode is not None:
            state.config.tracking_mode = req.mode
            state.tracker.reset_history()
        if req.sticker_color is not None:
            state.config.sticker_color = req.sticker_color
            state.tracker.reset_history()
        if req.sim_side is not None:
            state.config.sim_side = req.sim_side
            state.tracker.reset_history()
        if req.sim_saddle_delta_mm is not None:
            state.config.sim_saddle_delta_mm = req.sim_saddle_delta_mm
        if req.sim_reach_delta_mm is not None:
            state.config.sim_reach_delta_mm = req.sim_reach_delta_mm
        if req.sim_stack_delta_mm is not None:
            state.config.sim_stack_delta_mm = req.sim_stack_delta_mm
        if req.sim_static_mode is not None:
            state.config.sim_static_mode = req.sim_static_mode

        if need_reinit and not state.config.force_simulation:
            state.camera.reconfigure()

        return CameraConfigResponse(
            rgb_index=state.config.rgb_index,
            z_min=state.config.z_min_mm,
            z_max=state.config.z_max_mm,
            depth_mask_enabled=state.config.depth_mask_enabled,
            mode=state.config.tracking_mode,
            sticker_color=state.config.sticker_color,
            simulation_mode=state.camera.simulation_mode,
            sim_side=state.config.sim_side,
        )

    # --- Calibration & 4-Click Bike Measurement ---
    @app.post("/api/calibration/measure", response_model=BikeMeasureResponse)
    async def calibrate_measure_bike(req: BikeMeasureRequest) -> BikeMeasureResponse:
        pkt = state.camera.get_latest_frame()
        if pkt is None:
            raise HTTPException(status_code=503, detail="Camera stream not ready yet.")
        result = measure_bike_geometry(
            clicks=[c.model_dump() for c in req.clicks],
            depth_mm=pkt.depth_mm,
            intrinsics=state.config.intrinsics,
            known_wheelbase_mm=req.known_wheelbase_mm,
            fallback_z_mm=pkt.median_depth_mm if pkt.median_depth_mm > 0 else 2000.0,
        )
        if req.bike_id is not None:
            state.db.update_bike_measurements(
                bike_id=req.bike_id,
                saddle_height_mm=result["saddle_height_mm"],
                saddle_setback_mm=result["saddle_setback_mm"],
                frame_stack_mm=result["stack_mm"],
                frame_reach_mm=result["reach_mm"],
                wheelbase_mm=result["wheelbase_mm"],
            )
        return BikeMeasureResponse(**result)

    @app.post("/api/calibration/checkerboard/capture", response_model=CheckerboardCaptureResponse)
    async def capture_checkerboard() -> CheckerboardCaptureResponse:
        pkt = state.camera.get_latest_frame()
        if pkt is None:
            raise HTTPException(status_code=503, detail="Camera stream not ready yet.")
        res = state.calibrator.add_frame(pkt.rgb)
        return CheckerboardCaptureResponse(**res)

    @app.post("/api/calibration/checkerboard/reset")
    async def reset_checkerboard() -> Dict[str, Any]:
        state.calibrator.reset()
        return {"captured_pairs": 0, "target_pairs": state.calibrator.TARGET_PAIRS}

    # --- Riders & Bikes CRUD ---
    @app.get("/api/riders", response_model=List[RiderResponse])
    async def list_riders() -> List[RiderResponse]:
        return [RiderResponse(**r) for r in state.db.list_riders()]

    @app.post("/api/riders", response_model=RiderResponse)
    async def create_rider(req: RiderCreate) -> RiderResponse:
        rider = state.db.create_rider(
            name=req.name,
            height_mm=req.height_mm,
            inseam_mm=req.inseam_mm,
            flexibility_score=req.flexibility_score,
            goal=req.goal,
            pain_points=req.pain_points,
        )
        return RiderResponse(**rider)

    @app.put("/api/riders/{rider_id}", response_model=RiderResponse)
    async def update_rider(rider_id: int, req: RiderCreate) -> RiderResponse:
        updated = state.db.update_rider_intake(
            rider_id=rider_id,
            goal=req.goal,
            flexibility_score=req.flexibility_score,
            pain_points=req.pain_points,
        )
        if not updated:
            raise HTTPException(status_code=404, detail="Rider not found.")
        return RiderResponse(**updated)

    @app.get("/api/bikes", response_model=List[BikeResponse])
    async def list_bikes(rider_id: Optional[int] = None) -> List[BikeResponse]:
        return [BikeResponse(**b) for b in state.db.list_bikes(rider_id=rider_id)]

    @app.post("/api/bikes", response_model=BikeResponse)
    async def create_bike(req: BikeCreate) -> BikeResponse:
        bike = state.db.create_bike(**req.model_dump())
        return BikeResponse(**bike)

    # --- Multi-Revolution Recording & Sessions ---
    @app.post("/api/session/record", response_model=SessionRecordResponse)
    async def record_session(req: SessionRecordRequest) -> SessionRecordResponse:
        if state.camera.simulation_mode:
            state.config.sim_side = req.side

        samples: List[MultiRevSample] = []
        last_frame_id = -1
        snapshot_rgb = None
        last_kp2d: Dict[str, List[float]] = {}

        t_end = time.monotonic() + req.duration_s
        while time.monotonic() < t_end:
            pkt = state.camera.get_latest_frame()
            if pkt is not None and pkt.frame_id != last_frame_id:
                last_frame_id = pkt.frame_id
                tr = state.tracker.track_frame(
                    pkt.rgb,
                    pkt.masked_depth_mm if state.config.depth_mask_enabled else pkt.depth_mm,
                    side=req.side,
                    sim_gt=pkt.sim_ground_truth,
                )
                samples.append(MultiRevSample(timestamp=pkt.timestamp, keypoints_3d=tr.keypoints_3d))
                snapshot_rgb = pkt.masked_rgb
                last_kp2d = {k: [round(v[0], 1), round(v[1], 1)] for k, v in tr.keypoints_2d.items()}
            await asyncio.sleep(0.015)

        try:
            analysis = analyze_multi_revolution(samples, side=req.side)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        metrics = analysis["metrics"]
        cda, power_delta = estimate_aero_cda(metrics["torso_angle"])

        # Track symmetry pass in memory
        state.symmetry_passes[req.side] = metrics

        baseline_to_store = state.baseline_metrics
        if req.save_as_baseline:
            state.baseline_metrics = dict(metrics)
            state.baseline_skeleton_2d = last_kp2d
            baseline_to_store = state.baseline_metrics

        session = state.db.create_session(
            rider_id=req.rider_id,
            bike_id=req.bike_id,
            side=req.side,
            tracking_mode=state.config.tracking_mode,
            sticker_color=state.config.sticker_color,
            baseline_metrics=baseline_to_store,
            final_metrics=metrics,
            aero_cda=cda,
        )
        session_id = int(session["id"])
        if snapshot_rgb is not None:
            state.session_snapshots[session_id] = _encode_jpeg_b64(snapshot_rgb, quality=80)

        return SessionRecordResponse(
            session_id=session_id,
            side=req.side,
            frames_captured=analysis["frames_captured"],
            frames_accepted=analysis["frames_accepted"],
            revolutions_detected=analysis["revolutions_detected"],
            avg_cadence_rpm=analysis["avg_cadence_rpm"],
            metrics=metrics,
            curves=analysis["curves"],
            crank_angles_deg=analysis["crank_angles_deg"],
            aero_cda=cda,
            aero_power_delta_w=power_delta,
            baseline_saved=req.save_as_baseline,
        )

    @app.get("/api/sessions")
    async def list_sessions(rider_id: Optional[int] = None) -> List[Dict[str, Any]]:
        return state.db.list_sessions(rider_id=rider_id)

    @app.post("/api/session/baseline")
    async def save_baseline(req: BaselineSaveRequest) -> Dict[str, Any]:
        metrics = req.metrics or state.last_angles
        if not metrics:
            raise HTTPException(status_code=400, detail="No metrics available to save as baseline.")
        state.baseline_metrics = dict(metrics)
        state.baseline_skeleton_2d = req.skeleton_2d or state.last_tracked_2d
        if req.contact_points:
            state.baseline_contact_points = dict(req.contact_points)
        if req.session_id is not None:
            state.db.update_session(req.session_id, baseline_metrics=state.baseline_metrics)
        return {
            "saved": True,
            "baseline_metrics": state.baseline_metrics,
            "baseline_skeleton_2d": state.baseline_skeleton_2d,
        }

    @app.delete("/api/session/baseline")
    async def clear_baseline() -> Dict[str, Any]:
        state.baseline_metrics = None
        state.baseline_skeleton_2d = None
        state.baseline_contact_points = None
        return {"cleared": True}

    # --- Symmetry Pass ---
    @app.post("/api/symmetry/compare", response_model=SymmetryCompareResponse)
    async def symmetry_compare(req: SymmetryCompareRequest) -> SymmetryCompareResponse:
        res = compare_symmetry(req.right_metrics, req.left_metrics)
        return SymmetryCompareResponse(**res)

    @app.get("/api/symmetry/latest")
    async def symmetry_latest() -> Dict[str, Any]:
        r = state.symmetry_passes.get("right")
        l = state.symmetry_passes.get("left")
        comparison = compare_symmetry(r, l) if (r and l) else None
        return {"right": r, "left": l, "comparison": comparison}

    # --- Auto-Optimize Solver & Fatigue Simulation ---
    @app.post("/api/solver/optimize", response_model=OptimizeResponse)
    async def solver_optimize(req: OptimizeRequest) -> OptimizeResponse:
        res = optimize_fit(
            metrics=req.metrics,
            pain_points=req.pain_points,
            goal=req.goal,
            flexibility_score=req.flexibility_score,
        )
        if req.session_id is not None:
            state.db.update_session(
                req.session_id,
                adjustments={
                    "delta_saddle_h": res["delta_saddle_h"],
                    "delta_setback": res["delta_setback"],
                    "delta_stem": res["delta_stem"],
                    "delta_spacers": res["delta_spacers"],
                },
                recommendations=res["recommendations"],
                aero_cda=res["aero_cda"],
            )
        return OptimizeResponse(**res)

    # --- New-Bike Frame Matcher ---
    @app.get("/api/frames/catalog")
    async def frames_catalog() -> List[Dict[str, Any]]:
        return list(TARGET_FRAMES.values())

    @app.get("/api/frames/match", response_model=FrameMatchResponse)
    async def frames_match(
        eff_stack: float = Query(..., description="Fitted effective cockpit stack in mm"),
        eff_reach: float = Query(..., description="Fitted effective cockpit reach in mm"),
        target_frame: str = Query(..., description="Target frame name from catalog"),
    ) -> FrameMatchResponse:
        try:
            res = match_target_frame(eff_stack, eff_reach, target_frame)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        return FrameMatchResponse(**res)

    # --- 1-Page Printable PDF Fit Report ---
    @app.get("/api/report/{session_id}", response_class=HTMLResponse)
    async def render_report(session_id: int) -> HTMLResponse:
        session = state.db.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail=f"Session {session_id} not found.")

        rider = state.db.get_rider(session["rider_id"]) if session.get("rider_id") else None
        bike = state.db.get_bike(session["bike_id"]) if session.get("bike_id") else None

        final_m = session.get("final_metrics") or {}
        base_m = session.get("baseline_metrics") or state.baseline_metrics or {}
        goal = (rider or {}).get("goal", "endurance")
        flex = (rider or {}).get("flexibility_score", 3)
        pains = (rider or {}).get("pain_points", [])

        alerts = evaluate_metric_alerts(final_m, goal=goal)
        cda, power_delta = estimate_aero_cda(float(final_m.get("torso_angle", 41.0)))
        fatigue = simulate_fatigue_drift(final_m, flexibility_score=flex, pain_points=pains)

        sym_r = state.symmetry_passes.get("right")
        sym_l = state.symmetry_passes.get("left")
        symmetry = compare_symmetry(sym_r, sym_l) if (sym_r and sym_l) else None

        snapshot_b64 = state.session_snapshots.get(session_id)
        if not snapshot_b64:
            pkt = state.camera.get_latest_frame()
            if pkt is not None:
                snapshot_b64 = _encode_jpeg_b64(pkt.masked_rgb, quality=80)

        template = jinja_env.get_template("report_template.html")
        html = template.render(
            session=session,
            rider=rider or {"name": "Walk-In Rider", "height_mm": 1750, "inseam_mm": 820, "goal": goal, "flexibility_score": flex, "pain_points": pains},
            bike=bike or {"label": "Current Bike", "saddle_height_mm": 715, "saddle_setback_mm": 65, "frame_stack_mm": 575, "frame_reach_mm": 382, "stem_length_mm": 100, "spacers_mm": 20, "crank_length_mm": 170},
            baseline_metrics=base_m,
            final_metrics=final_m,
            alerts=alerts,
            adjustments=session.get("adjustments") or {},
            recommendations=session.get("recommendations") or [],
            aero_cda=cda,
            aero_power_delta_w=power_delta,
            fatigue=fatigue,
            symmetry=symmetry,
            snapshot_b64=snapshot_b64,
        )
        return HTMLResponse(html)

    # --- 30 Hz Live Telemetry WebSocket ---
    @app.websocket("/ws/live")
    async def ws_live(websocket: WebSocket) -> None:
        await websocket.accept()
        last_sent_id = -1
        try:
            while True:
                pkt = state.camera.get_latest_frame()
                if pkt is None or pkt.frame_id == last_sent_id:
                    await asyncio.sleep(0.01)
                    continue
                last_sent_id = pkt.frame_id

                t_proc_start = time.perf_counter()
                tr = state.tracker.track_frame(
                    pkt.rgb,
                    pkt.masked_depth_mm if state.config.depth_mask_enabled else pkt.depth_mm,
                    side=state.config.sim_side,
                    sim_gt=pkt.sim_ground_truth,
                )
                angles = compute_frame_angles(tr.keypoints_3d, side=state.config.sim_side)
                cda, power_delta = estimate_aero_cda(angles.get("torso_angle", 41.0))
                proc_ms = (time.perf_counter() - t_proc_start) * 1000.0

                kp2d_json = {k: [round(v[0], 1), round(v[1], 1)] for k, v in tr.keypoints_2d.items()}
                kp3d_json = {
                    k: [round(v[0], 1), round(v[1], 1), round(v[2], 1)]
                    for k, v in tr.keypoints_3d.items()
                }
                state.last_tracked_2d = kp2d_json
                state.last_angles = angles

                # Compute numeric Before -> After deltas if baseline is locked
                deltas: Dict[str, float] = {}
                if state.baseline_metrics:
                    for key in ("torso_angle", "shoulder_flexion", "elbow_flexion", "kops_mm"):
                        if key in angles and key in state.baseline_metrics:
                            deltas[key] = round(angles[key] - state.baseline_metrics[key], 1)

                payload = {
                    "frame_id": pkt.frame_id,
                    "timestamp": pkt.timestamp,
                    "frame_b64": _encode_jpeg_b64(pkt.masked_rgb, quality=72),
                    "depth_b64": _encode_depth_colormap_b64(
                        pkt.masked_depth_mm if state.config.depth_mask_enabled else pkt.depth_mm,
                        state.config.z_min_mm,
                        state.config.z_max_mm,
                    ),
                    "keypoints_2d": kp2d_json,
                    "keypoints_3d": kp3d_json,
                    "baseline_skeleton_2d": state.baseline_skeleton_2d,
                    "angles": angles,
                    "baseline_deltas": deltas,
                    "lock_status": tr.lock_status,
                    "aero_cda": cda,
                    "aero_power_delta_w": power_delta,
                    "diagnostics": {
                        "fps": round(state.camera.fps, 1),
                        "proc_ms": round(proc_ms, 1),
                        "frame_drops": state.camera.frame_drops,
                        "median_depth_mm": round(pkt.median_depth_mm, 1),
                        "distance_status": state.camera.get_distance_status(pkt.median_depth_mm),
                        "simulation_mode": pkt.simulation_mode,
                        "tracking_mode": tr.tracking_mode,
                        "sticker_color": tr.sticker_color,
                        "locked_count": tr.locked_count,
                        "total_stickers": tr.total_stickers,
                        "side": state.config.sim_side,
                    },
                }
                await websocket.send_json(payload)
                await asyncio.sleep(0.025)  # ~30 Hz cap
        except WebSocketDisconnect:
            return
        except Exception:
            return

    return app


app = create_app()
