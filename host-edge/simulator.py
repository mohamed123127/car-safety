"""Synthetic Edge simulator aligned with the unified Partner 1 (care-safety)
+ Partner 2 (DriverMonitoring) schemas.

Emits:
  - Sensors (care-safety): speed, light, fog, road_roughness
  - Sensors (DriverMonitoring ESP32 IMU + steering): steering, ax, ay, az, gx, gy, gz
  - AI 3-model outputs: driver_state_label, eye_state_label, mouth_state_label, danger
  - Fog decision policy: fog.decision.make_decision

All events are tagged simulated=True and forwarded to Fog Gateway (:8100).

Usage:
  python -m edge.simulator --fog http://localhost:8100 --drivers 3 --count 30 --scenario increasing
"""
import argparse
import random
import time
import uuid
from datetime import datetime, timezone

import requests

from fog.decision import make_decision

# Returns (fatigue_prob, eye_closed_prob, yawn_prob, speed, light, fog, road_roughness)
SCENARIOS = {
    "normal": lambda i, n: (
        random.uniform(0.05, 0.25),
        random.uniform(0.05, 0.25),
        random.uniform(0.05, 0.20),
        random.uniform(50, 90),
        random.uniform(40, 95),
        random.uniform(0, 20),
        random.uniform(5, 30),
    ),
    "increasing": lambda i, n: (
        min(1.0, 0.1 + 0.9 * i / max(1, n - 1) + random.uniform(-0.07, 0.07)),
        min(1.0, 0.08 + 0.85 * i / max(1, n - 1) + random.uniform(-0.08, 0.08)),
        min(1.0, 0.05 + 0.75 * i / max(1, n - 1) + random.uniform(-0.08, 0.08)),
        min(135.0, 60 + 0.8 * i + random.uniform(-6, 6)),
        max(5.0, 80.0 - 1.2 * i + random.uniform(-5, 5)),
        min(95.0, 10.0 + 1.4 * i + random.uniform(-5, 5)),
        min(95.0, 15.0 + 1.2 * i + random.uniform(-5, 5)),
    ),
    "high": lambda i, n: (
        random.uniform(0.75, 0.98),
        random.uniform(0.65, 0.98),
        random.uniform(0.55, 0.95),
        random.uniform(105, 135),
        random.uniform(3, 14),
        random.uniform(75, 95),
        random.uniform(70, 95),
    ),
    "road_hazard": lambda i, n: (
        random.uniform(0.10, 0.35),
        random.uniform(0.10, 0.35),
        random.uniform(0.05, 0.30),
        random.uniform(102, 130),
        random.uniform(5, 14),
        random.uniform(72, 92),
        random.uniform(68, 92),
    ),
}


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def post(fog: str, kind: str, data: dict):
    r = requests.post(f"{fog}/ingest", json={"type": kind, "data": data}, timeout=5)
    r.raise_for_status()
    return r.json()


def build_prediction_payload(fatigue_p: float, eye_p: float, mouth_p: float) -> dict:
    driver_label = "FATIGUE" if fatigue_p >= 0.6 else "ACTIVE"
    eye_label = "CLOSED" if eye_p >= 0.5 else "OPEN"
    mouth_label = "YAWN" if mouth_p >= 0.5 else "NO YAWN"
    danger = driver_label == "FATIGUE" or eye_label == "CLOSED" or mouth_label == "YAWN"
    return {
        "driver_state": {"label": driver_label, "confidence": round(fatigue_p if driver_label == "FATIGUE" else 1 - fatigue_p, 4), "positive_score": round(fatigue_p, 4)},
        "eye_state": {"label": eye_label, "confidence": round(eye_p if eye_label == "CLOSED" else 1 - eye_p, 4), "positive_score": round(eye_p, 4), "face_found": True},
        "mouth_state": {"label": mouth_label, "confidence": round(mouth_p if mouth_label == "YAWN" else 1 - mouth_p, 4), "positive_score": round(mouth_p, 4)},
        "driver_state_label": driver_label,
        "eye_state_label": eye_label,
        "mouth_state_label": mouth_label,
        "danger": danger,
        "model_source": "simulated_keras_3task",
    }


def run(fog: str, drivers: int, count: int, interval: float, scenario: str, seed: int | None):
    if seed is not None:
        random.seed(seed)

    gen = SCENARIOS[scenario]
    for i in range(count):
        for d in range(1, drivers + 1):
            driver = f"driver_{d:03d}"
            device = f"edge_{d:03d}"

            fatigue_p, eye_p, mouth_p, speed, light, fog_val, roughness = gen(i, count)
            ts = now_iso()

            sensors = {
                "device_id": device,
                "driver_id": driver,
                "speed": round(speed, 1),
                "light": round(light, 1),
                "fog": round(fog_val, 1),
                "road_roughness": round(roughness, 1),
                "steering": random.randint(1400, 2600),
                "ax": round(random.uniform(-0.4, 0.4), 3),
                "ay": round(random.uniform(-0.4, 0.4), 3),
                "az": round(9.75 + random.uniform(-0.2, 0.2), 3),
                "gx": round(random.uniform(-0.08, 0.08), 3),
                "gy": round(random.uniform(-0.08, 0.08), 3),
                "gz": round(random.uniform(-0.08, 0.08), 3),
            }

            post(fog, "reading", {
                "message_id": str(uuid.uuid4()),
                "device_id": device,
                "driver_id": driver,
                "timestamp": ts,
                "values": sensors,
                "simulated": True,
            })

            ai_pred = build_prediction_payload(fatigue_p, eye_p, mouth_p)
            decision = make_decision(ai_pred, sensors)
            level = decision["alert_level"]

            if ai_pred["danger"]:
                pred_label = "drowsy"
                risk_score = round(max(0.75, fatigue_p), 3)
            elif level in ("WARNING", "CRITICAL"):
                pred_label = "alert"
                risk_score = round(0.8 if level == "CRITICAL" else 0.58, 3)
            else:
                pred_label = "normal"
                risk_score = round(min(0.45, fatigue_p), 3)

            pred_msg_id = str(uuid.uuid4())
            ack = post(fog, "prediction", {
                "message_id": pred_msg_id,
                "device_id": device,
                "driver_id": driver,
                "timestamp": ts,
                "prediction": pred_label,
                "confidence": ai_pred["driver_state"]["confidence"],
                "fatigue_score": risk_score,
                "model_version": "sim-keras-3task-v1",
                "model_location": "fog",
                "deployment_config": "simulator",
                "inference_time_ms": round(random.uniform(15, 45), 1),
                "simulated": True,
                "extra": {
                    "driver_state_label": ai_pred["driver_state_label"],
                    "eye_state_label": ai_pred["eye_state_label"],
                    "mouth_state_label": ai_pred["mouth_state_label"],
                    "danger": ai_pred["danger"],
                    "alert_level": level,
                    "reasons": decision["reasons"],
                    "sensors": sensors,
                },
            })

            if decision["alert"]:
                post(fog, "alert", {
                    "message_id": str(uuid.uuid4()),
                    "prediction_message_id": pred_msg_id,
                    "device_id": device,
                    "driver_id": driver,
                    "timestamp": ts,
                    "level": "critical" if level == "CRITICAL" else "warning",
                    "reason": "; ".join(decision["reasons"] or [decision["message"]]),
                    "simulated": True,
                })

            print(
                f"[{i+1}/{count}] {driver} {pred_label:7s} level={level:8s} "
                f"drv={ai_pred['driver_state_label']:7s} eye={ai_pred['eye_state_label']:6s} "
                f"mouth={ai_pred['mouth_state_label']:7s} spd={speed:.0f} fog={fog_val:.0f} "
                f"gateway={ack['status']}"
            )
            requests.post(f"{fog}/heartbeat", json={"device_id": device, "layer": "edge"}, timeout=5)

        time.sleep(interval)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Smart Driver Safety – Synthetic Simulator")
    p.add_argument("--fog", default="http://localhost:8100")
    p.add_argument("--drivers", type=int, default=3)
    p.add_argument("--count", type=int, default=30)
    p.add_argument("--interval", type=float, default=0.5)
    p.add_argument("--scenario", choices=SCENARIOS, default="increasing")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    run(a.fog, a.drivers, a.count, a.interval, a.scenario, a.seed)
