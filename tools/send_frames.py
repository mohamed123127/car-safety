#!/usr/bin/env python3
"""Send a folder of JPEGs to the Edge /frame endpoint.

With --dashboard, also publish each image to Fog over MQTT and forward the
Edge TinyML result through the Fog gateway so both model locations reach Cloud.
"""
import argparse
import json
import os
import re
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np


def load_project_env(project_root: Path) -> None:
    """Read missing settings from the project's .env without overriding shell values."""
    env_file = project_root / ".env"
    if not env_file.is_file():
        return
    for line in env_file.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def small_jpg(path: Path) -> bytes:
    """Resize/re-encode for the Edge board (320 px max, 512 KB max)."""
    encoded = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")

    height, width = image.shape[:2]
    scale = min(1.0, 320 / max(width, height))
    if scale < 1.0:
        image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)

    while True:
        ok, result = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if ok and len(result) <= 512 * 1024:
            return result.tobytes()
        height, width = image.shape[:2]
        if max(width, height) <= 64:
            raise ValueError(f"Could not compress image below 512 KB: {path}")
        image = cv2.resize(image, (max(1, round(width * 0.8)), max(1, round(height * 0.8))),
                           interpolation=cv2.INTER_AREA)


def edge_events(response: str, filename: str) -> list[dict]:
    """Map the ESP32 /frame text result to Cloud prediction/alert envelopes."""
    fields = response.strip().split(",")
    if len(fields) < 9:
        raise ValueError(f"Unexpected Edge /frame response for {filename}: {response!r}")
    state = fields[3].strip().upper()
    left, right = float(fields[4]), float(fields[5])
    closed_count = int(fields[6])
    searched = fields[7] == "1"
    inference_ms = max(0.0, float(fields[8]))
    now = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    sleepy = state == "SLEEPY"
    eyes_closed = state == "EYES_CLOSED"
    label = "drowsy" if sleepy else "alert" if eyes_closed else "normal" if state == "AWAKE" else "unknown"
    fatigue_score = 0.9 if sleepy else 0.55 if eyes_closed else 0.1 if state == "AWAKE" else None
    prediction_id = str(uuid.uuid4())
    prediction = {
        "type": "prediction",
        "data": {
            "message_id": prediction_id,
            "device_id": "esp32-sim-01",
            "driver_id": "driver_001",
            "timestamp": now,
            "prediction": label,
            "confidence": None,
            "fatigue_score": fatigue_score,
            "model_version": "esp32-tiny-eye-v1",
            "model_location": "edge",
            "deployment_config": "edge_frame_folder_test",
            "inference_time_ms": inference_ms,
            "simulated": True,
            "extra": {
                "source_image": filename,
                "edge_state": state,
                "driver_state_label": "FATIGUE" if sleepy else "ACTIVE" if state == "AWAKE" else None,
                "eye_state_label": "CLOSED" if eyes_closed or sleepy else "OPEN" if state == "AWAKE" else "UNKNOWN",
                "danger": sleepy,
                "closed_eye_count": closed_count,
                "left_eye_score": left,
                "right_eye_score": right,
                "face_searched": searched,
            },
        },
    }
    events = [prediction]
    if sleepy or eyes_closed:
        events.append({
            "type": "alert",
            "data": {
                "message_id": str(uuid.uuid4()),
                "prediction_message_id": prediction_id,
                "device_id": "esp32-sim-01",
                "driver_id": "driver_001",
                "timestamp": now,
                "level": "critical" if sleepy else "warning",
                "reason": f"Edge TinyML reported {state.lower()} in {filename}",
                "simulated": True,
            },
        })
    return events


def forward_edge_events(gateway_url: str, events: list[dict]) -> None:
    for event in events:
        request = urllib.request.Request(
            f"{gateway_url.rstrip('/')}/ingest",
            data=json.dumps(event).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            result = json.loads(response.read().decode("utf-8"))
        print(f"  Edge event -> Fog gateway: {result['status']}")


def connect_fog_mqtt(project_root: Path):
    try:
        import paho.mqtt.client as mqtt
    except ImportError as exc:
        raise RuntimeError("--dashboard needs paho-mqtt; install the project requirements") from exc

    broker = os.getenv("MQTT_HOST", "localhost")
    port = int(os.getenv("MQTT_PORT", "8883"))
    ca_path = os.getenv("MQTT_CA_CERT", "certs/mqtt/ca.crt")
    ca_file = Path(ca_path)
    if not ca_file.is_absolute():
        ca_file = project_root / ca_file
    if os.getenv("MQTT_TLS", "true").lower() in ("1", "true", "yes") and not ca_file.is_file():
        raise FileNotFoundError(f"MQTT CA certificate not found: {ca_file}")

    connected = threading.Event()
    reason = [None]
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"edge-folder-test-{os.getpid()}")
    username = os.getenv("MQTT_USERNAME", "")
    if username:
        client.username_pw_set(username, os.getenv("MQTT_PASSWORD", ""))
    if os.getenv("MQTT_TLS", "true").lower() in ("1", "true", "yes"):
        client.tls_set(ca_certs=str(ca_file), cert_reqs=ssl.CERT_REQUIRED)

    def on_connect(_client, _userdata, _flags, reason_code, _properties):
        reason[0] = reason_code
        connected.set()

    client.on_connect = on_connect
    client.connect(broker, port, keepalive=60)
    client.loop_start()
    if not connected.wait(10) or reason[0] != 0:
        client.loop_stop()
        raise ConnectionError(f"Could not connect to MQTT broker {broker}:{port}")
    print(f"Connected to Fog MQTT broker {broker}:{port}")
    return client


def main() -> None:
    parser = argparse.ArgumentParser(description="Send face images to Edge TinyML and optionally Fog Keras.")
    parser.add_argument("folder", nargs="?", default="photos", help="Folder containing JPG/JPEG files")
    parser.add_argument("interval_ms", nargs="?", type=int, default=500, help="Delay between images")
    parser.add_argument("url", nargs="?", default="http://localhost:8180", help="Edge Wokwi forwarded URL")
    parser.add_argument("--dashboard", action="store_true",
                        help="also publish to Fog Keras and forward Edge results to the dashboard")
    parser.add_argument("--start-index", type=int, default=0,
                        help="start at this zero-based image index (useful to resume a folder run)")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    load_project_env(project_root)
    folder = Path(args.folder)
    if not folder.is_absolute():
        folder = project_root / folder
    names = sorted(
        (p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg")),
        key=lambda p: [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", p.name)],
    ) if folder.is_dir() else []
    if not names:
        raise SystemExit(f"No JPG/JPEG photos found in {folder}")
    if args.start_index < 0 or args.start_index >= len(names):
        raise SystemExit(f"--start-index must be between 0 and {len(names) - 1}")
    names = names[args.start_index:]

    gateway_url = os.getenv("FOG_GATEWAY_URL", "http://localhost:8100")
    sensor_topic = os.getenv("MQTT_SENSOR_TOPIC", "driver-safety/edge/sensors")
    image_topic = os.getenv("MQTT_IMAGE_TOPIC", "driver-safety/edge/camera/image")
    mqtt_client = connect_fog_mqtt(project_root) if args.dashboard else None

    if mqtt_client:
        sensor_data = {
            "device_id": "face-folder-test",
            "driver_id": "driver_001",
            "speed": 78.0,
            "light": 45.0,
            "fog": 20.0,
            "road_roughness": 25.0,
        }
        info = mqtt_client.publish(sensor_topic, json.dumps(sensor_data), qos=1)
        info.wait_for_publish(timeout=5)

    try:
        for index, path in enumerate(names):
            started = time.time()
            body = small_jpg(path)
            headers = {
                "Content-Type": "image/jpeg",
                "X-Time": str(index * args.interval_ms),
                "X-Name": urllib.parse.quote(path.name),
            }
            if index == 0:
                headers["X-Detect"] = "1"
            request = urllib.request.Request(f"{args.url.rstrip('/')}/frame", data=body, headers=headers)
            edge_result = None
            try:
                with urllib.request.urlopen(request, timeout=180) as response:
                    edge_result = response.read().decode().strip()
                print(f"Edge {path.name}: {edge_result}")
            except urllib.error.HTTPError as error:
                print(f"{path.name}: Edge returned {error.code}: {error.read().decode().strip()}")
            except OSError as error:
                print(f"{path.name}: Edge request failed at {args.url}: {error}")

            if args.dashboard and edge_result:
                try:
                    forward_edge_events(gateway_url, edge_events(edge_result, path.name))
                except Exception as error:
                    print(f"  Edge result could not reach Fog gateway: {error}")

            if mqtt_client:
                try:
                    publish = mqtt_client.publish(image_topic, payload=body, qos=1)
                    publish.wait_for_publish(timeout=10)
                    print(f"  Keras image -> Fog MQTT: published to {image_topic}")
                except Exception as error:
                    print(f"  Keras image could not reach Fog MQTT: {error}")
            time.sleep(max(0, args.interval_ms / 1000 - (time.time() - started)))
    finally:
        if mqtt_client:
            mqtt_client.disconnect()
            mqtt_client.loop_stop()


if __name__ == "__main__":
    main()
