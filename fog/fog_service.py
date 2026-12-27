"""Fog MQTT service: receives image/sensor data over MQTT, runs Keras models,
returns prediction/alerts to Edge via MQTT, and forwards events to the Fog HTTP Gateway
(for Store-and-Forward -> Cloud DB -> Dashboard).
"""
import json
import os
import ssl
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import requests

try:
    import paho.mqtt.client as mqtt
except ImportError:
    mqtt = None

try:
    from fog.decision import make_decision
except ImportError:
    from decision import make_decision


def _import_inference():
    try:
        from fog.model_inference import load_models, infer_image_bytes
    except ImportError:
        from model_inference import load_models, infer_image_bytes
    return load_models, infer_image_bytes

BROKER = os.getenv("MQTT_HOST", "localhost")
PORT = int(os.getenv("MQTT_PORT", "8883"))
USERNAME = os.getenv("MQTT_USERNAME", "")
PASSWORD = os.getenv("MQTT_PASSWORD", "")
CLIENT_ID = os.getenv("MQTT_CLIENT_ID", "fog-service-team01")
USE_TLS = os.getenv("MQTT_TLS", "true").lower() in ("1", "true", "yes")
CA_CERT = os.getenv("MQTT_CA_CERT", "certs/mqtt/ca.crt").strip()

SENSOR_TOPIC = os.getenv("MQTT_SENSOR_TOPIC", "driver-safety/edge/sensors")
IMAGE_TOPIC = os.getenv("MQTT_IMAGE_TOPIC", "driver-safety/edge/camera/image")
EDGE_RESULT_TOPIC = os.getenv("MQTT_EDGE_RESULT_TOPIC", "driver-safety/fog/prediction")
ALERT_TOPIC = os.getenv("MQTT_ALERT_TOPIC", "driver-safety/fog/alert")
ESP32_TOPIC = os.getenv("MQTT_ESP32_TOPIC", "m2i2a/driver-monitor/edge/telemetry")

FOG_GATEWAY_URL = os.getenv("FOG_GATEWAY_URL", "http://127.0.0.1:8100").rstrip("/")
DEFAULT_DRIVER_ID = os.getenv("DEFAULT_DRIVER_ID", "driver_001")

# Models are loaded at startup, not once per image.
MODELS = None
latest_sensors = {}
state_lock = threading.Lock()


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def publish_json(client, topic, data):
    result = client.publish(topic, json.dumps(data, ensure_ascii=False), qos=1, retain=False)
    if result.rc != mqtt.MQTT_ERR_SUCCESS:
        print(f"Publish failed to {topic}, rc={result.rc}")
    return result


def build_gateway_events(result: dict, inf_ms: float | None = None) -> list[dict]:
    """Convert a Fog MQTT inference/decision result into Fog Gateway Envelope events."""
    ts = result.get("timestamp") or now_iso()
    device_id = result.get("device_id", "unknown_device")
    sensors = result.get("sensors") or {}
    driver_id = sensors.get("driver_id", DEFAULT_DRIVER_ID)
    pred = result.get("prediction") or {}
    decision = result.get("decision") or {}

    raw_score = (pred.get("driver_state") or {}).get("positive_score")
    base_score = float(raw_score) if raw_score is not None else (0.85 if pred.get("danger") else 0.15)
    level = str(decision.get("alert_level", "NORMAL")).upper()

    if pred.get("danger"):
        pred_label = "drowsy"
        fatigue_score = round(max(0.75, base_score), 4)
    elif level == "CRITICAL":
        pred_label = "alert"
        fatigue_score = round(max(0.75, base_score), 4)
    elif level == "WARNING":
        pred_label = "alert"
        fatigue_score = round(max(0.5, base_score), 4)
    else:
        pred_label = "normal"
        fatigue_score = round(min(0.49, base_score), 4)

    conf = (pred.get("driver_state") or {}).get("confidence")
    pred_msg_id = str(uuid.uuid4())
    events = []

    if sensors:
        events.append({
            "type": "reading",
            "data": {
                "message_id": str(uuid.uuid4()),
                "device_id": device_id,
                "driver_id": driver_id,
                "timestamp": ts,
                "values": sensors,
                "simulated": False,
            },
        })

    events.append({
        "type": "prediction",
        "data": {
            "message_id": pred_msg_id,
            "device_id": device_id,
            "driver_id": driver_id,
            "timestamp": ts,
            "prediction": pred_label,
            "confidence": float(conf) if conf is not None else None,
            "fatigue_score": fatigue_score,
            "model_version": "keras-3task-v1",
            "model_location": "fog",
            "deployment_config": "fog_mqtt_keras",
            "inference_time_ms": round(inf_ms, 2) if inf_ms is not None else None,
            "simulated": False,
            "extra": {
                "driver_state_label": pred.get("driver_state_label"),
                "eye_state_label": pred.get("eye_state_label"),
                "mouth_state_label": pred.get("mouth_state_label"),
                "danger": pred.get("danger"),
                "alert_level": level,
                "reasons": decision.get("reasons", []),
                "sensors": sensors,
            },
        },
    })

    if decision.get("alert"):
        events.append({
            "type": "alert",
            "data": {
                "message_id": str(uuid.uuid4()),
                "prediction_message_id": pred_msg_id,
                "device_id": device_id,
                "driver_id": driver_id,
                "timestamp": ts,
                "level": "critical" if level == "CRITICAL" else "warning",
                "reason": "; ".join(decision.get("reasons") or [decision.get("message", "Fog alert")]),
                "simulated": False,
            },
        })

    return events


def forward_to_gateway(events: list[dict]):
    """Best-effort HTTP forward to Fog Store-and-Forward Gateway (:8100/ingest)."""
    if not FOG_GATEWAY_URL:
        return
    for ev in events:
        try:
            requests.post(f"{FOG_GATEWAY_URL}/ingest", json=ev, timeout=5.0)
        except requests.RequestException as exc:
            print(f"Fog Gateway forward skipped ({FOG_GATEWAY_URL}): {exc}")
            break


def on_connect(client, userdata, flags, reason_code, properties):
    if reason_code == 0:
        print(f"Connected to EMQX {BROKER}:{PORT}")
        topics = [(SENSOR_TOPIC, 1), (IMAGE_TOPIC, 1)]
        if ESP32_TOPIC:
            topics.append((ESP32_TOPIC, 1))
        client.subscribe(topics)
        for t, _ in topics:
            print("Subscribed:", t)
        print("Fog ready for sensor data and image payloads.")
    else:
        print("MQTT connection failed, code:", reason_code)


def handle_image(client, image_payload):
    try:
        _, infer_image_bytes = _import_inference()
        t0 = time.perf_counter()
        prediction = infer_image_bytes(image_payload, MODELS)
        inf_ms = (time.perf_counter() - t0) * 1000.0
        with state_lock:
            sensors = dict(latest_sensors)
        decision = make_decision(prediction, sensors)
        result = {
            "timestamp": now_iso(),
            "device_id": sensors.get("device_id", "unknown_device"),
            "prediction": prediction,
            "decision": decision,
            "sensors": sensors,
        }
        # Return model results and final Fog decision to Edge via MQTT.
        publish_json(client, EDGE_RESULT_TOPIC, result)
        # Also publish the alert stream for Cloud/dashboard subscribers.
        publish_json(client, ALERT_TOPIC, result)
        # Forward into Store-and-Forward Fog Gateway -> Cloud DB -> Dashboard.
        forward_to_gateway(build_gateway_events(result, inf_ms=inf_ms))
        print("\n--- IMAGE INFERENCE / FOG RESULT ---")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        print("Published result to Edge topic:", EDGE_RESULT_TOPIC)
        print("Published alert to Cloud topic:", ALERT_TOPIC)
    except Exception as exc:
        error = {"timestamp": now_iso(), "error": str(exc), "source_topic": IMAGE_TOPIC}
        print("Image inference failed:", exc)
        publish_json(client, EDGE_RESULT_TOPIC, error)


def on_message(client, userdata, msg):
    global latest_sensors
    if msg.topic == SENSOR_TOPIC:
        try:
            data = json.loads(msg.payload.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("Sensor payload must be a JSON object")
            with state_lock:
                latest_sensors = data
            print("Received sensor data:", data)
            forward_to_gateway([{
                "type": "reading",
                "data": {
                    "message_id": str(uuid.uuid4()),
                    "device_id": data.get("device_id", "unknown_device"),
                    "driver_id": data.get("driver_id", DEFAULT_DRIVER_ID),
                    "timestamp": now_iso(),
                    "values": data,
                    "simulated": False,
                },
            }])
        except Exception as exc:
            print("Invalid sensor message:", exc)
    elif ESP32_TOPIC and msg.topic == ESP32_TOPIC:
        try:
            data = json.loads(msg.payload.decode("utf-8"))
            if isinstance(data, dict):
                merged = dict(data.get("sensors") or {})
                merged["device_id"] = data.get("device", "esp32-sim-01")
                merged["alarm"] = bool(data.get("alarm", False))
                merged["edge_eye"] = data.get("eye")
                merged["edge_mouth"] = data.get("mouth")
                merged["edge_driver"] = data.get("driver")
                with state_lock:
                    latest_sensors = {**latest_sensors, **merged}
                forward_to_gateway([{
                    "type": "reading",
                    "data": {
                        "message_id": str(uuid.uuid4()),
                        "device_id": merged["device_id"],
                        "driver_id": merged.get("driver_id", DEFAULT_DRIVER_ID),
                        "timestamp": now_iso(),
                        "values": merged,
                        "simulated": True,
                    },
                }])
                print("Received ESP32 telemetry:", merged)
        except Exception as exc:
            print("Invalid ESP32 telemetry:", exc)
    elif msg.topic == IMAGE_TOPIC:
        # Image MQTT payload should be raw JPEG or PNG bytes, not JSON/base64.
        print(f"Received image payload ({len(msg.payload)} bytes); running Keras inference...")
        handle_image(client, msg.payload)


def on_disconnect(client, userdata, disconnect_flags, reason_code, properties):
    print("MQTT disconnected; reason:", reason_code)


def main():
    global MODELS
    if mqtt is None:
        raise RuntimeError("paho-mqtt is required to run fog_service (pip install paho-mqtt)")
    load_models, _ = _import_inference()
    default_models = str(Path(__file__).resolve().parent.parent / "models")
    model_dir = os.getenv("MODEL_DIR", default_models)
    print("Loading trained .keras models from:", model_dir)
    MODELS = load_models(model_dir)
    print("All Keras models loaded. Starting Fog MQTT service...")

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=CLIENT_ID)
    if USERNAME:
        client.username_pw_set(USERNAME, PASSWORD)
    if USE_TLS:
        client.tls_set(ca_certs=CA_CERT or None, cert_reqs=ssl.CERT_REQUIRED)
    client.on_connect = on_connect
    client.on_message = on_message
    client.on_disconnect = on_disconnect

    client.connect(BROKER, PORT, keepalive=60)
    client.loop_forever()


if __name__ == "__main__":
    main()
