"""Full End-to-End API & WebSocket Acceptance Test (Section 8.5 AC-3)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import create_app


def test_full_e2e_commercial_session(tmp_path: Path):
    """AC-3: Calibrate -> Capture Right -> Save Baseline -> Capture Left -> Symmetry -> Optimize -> Report + WS."""
    app = create_app(db_path=tmp_path / "test_astrafit.db", force_simulation=True)

    with TestClient(app) as client:
        # 1. Health check
        h = client.get("/api/health")
        assert h.status_code == 200
        hdata = h.json()
        assert hdata["simulation_mode"] is True
        assert hdata["rgb_ok"] is True
        assert hdata["depth_ok"] is True
        assert hdata["distance_status"] == "GREEN"

        # 2. Frontend index
        idx = client.get("/")
        assert idx.status_code == 200
        assert "AstraFit 3D" in idx.text

        # 3. Camera config update
        cfg_res = client.post(
            "/api/camera/config",
            json={"mode": "HYBRID_STICKER", "sticker_color": "NEON_GREEN", "depth_mask_enabled": True},
        )
        assert cfg_res.status_code == 200
        assert cfg_res.json()["mode"] == "HYBRID_STICKER"

        # 4. Create Rider & Bike
        rider = client.post(
            "/api/riders",
            json={
                "name": "Test Cyclist",
                "height_mm": 1780,
                "inseam_mm": 835,
                "flexibility_score": 3,
                "goal": "endurance",
                "pain_points": ["lower_back"],
            },
        ).json()
        bike = client.post(
            "/api/bikes",
            json={"rider_id": rider["id"], "label": "Endurance Carbon 54"},
        ).json()

        # 5. Calibrate / 5-Click Bike Baseline Measurement
        meas = client.post(
            "/api/calibration/measure",
            json={
                "bike_id": bike["id"],
                "clicks": [
                    {"name": "bb", "u": 319.5, "v": 302.2},
                    {"name": "saddle", "u": 258.2, "v": 108.3},
                    {"name": "handlebar", "u": 457.8, "v": 131.1},
                    {"name": "front_axle", "u": 483.5, "v": 282.8},
                    {"name": "rear_axle", "u": 201.2, "v": 282.8},
                ],
            },
        )
        assert meas.status_code == 200
        mdata = meas.json()
        assert abs(mdata["wheelbase_mm"] - 990.0) <= 12.0

        # 6. Record Right Pass (1.5 s quick capture for fast CI)
        rec_r = client.post(
            "/api/session/record",
            json={
                "duration_s": 1.5,
                "side": "right",
                "rider_id": rider["id"],
                "bike_id": bike["id"],
                "save_as_baseline": True,
            },
        )
        assert rec_r.status_code == 200
        rdata = rec_r.json()
        assert rdata["frames_accepted"] >= 10
        assert "max_knee_ext" in rdata["metrics"]
        assert len(rdata["curves"]["knee_angle"]) == 72

        # 7. Save Baseline explicitly & Record Left Pass
        base_res = client.post(
            "/api/session/baseline",
            json={"session_id": rdata["session_id"], "metrics": rdata["metrics"]},
        )
        assert base_res.status_code == 200

        rec_l = client.post(
            "/api/session/record",
            json={
                "duration_s": 1.5,
                "side": "left",
                "rider_id": rider["id"],
                "bike_id": bike["id"],
            },
        )
        assert rec_l.status_code == 200
        ldata = rec_l.json()

        # 8. Symmetry comparison
        sym = client.get("/api/symmetry/latest")
        assert sym.status_code == 200
        assert sym.json()["comparison"] is not None

        # 9. Auto-Optimize solver
        opt = client.post(
            "/api/solver/optimize",
            json={
                "metrics": ldata["metrics"],
                "pain_points": ["lower_back"],
                "goal": "endurance",
                "flexibility_score": 3,
                "session_id": ldata["session_id"],
            },
        )
        assert opt.status_code == 200
        odata = opt.json()
        assert "delta_saddle_h" in odata
        assert "fatigue_simulation" in odata

        # 10. Frame Matcher
        fm = client.get(
            "/api/frames/match",
            params={"eff_stack": 615, "eff_reach": 480, "target_frame": "Endurance 54"},
        )
        assert fm.status_code == 200
        assert fm.json()["status"] == "OPTIMAL"

        # 11. 1-Page Printable Fit Report
        rep = client.get(f"/api/report/{ldata['session_id']}")
        assert rep.status_code == 200
        assert "Test Cyclist" in rep.text
        assert "Recommended Mechanical Adjustments" in rep.text

        # 12. WebSocket live stream
        with client.websocket_connect("/ws/live") as ws:
            msg = ws.receive_json()
            assert "frame_b64" in msg and len(msg["frame_b64"]) > 100
            assert "depth_b64" in msg and len(msg["depth_b64"]) > 100
            assert "keypoints_3d" in msg
            assert "angles" in msg
            assert msg["diagnostics"]["locked_count"] == 6
