"""Stream a video file (or webcam) + sensors to the Fog MQTT service.

Publishes:
  - Sensor JSON to MQTT_SENSOR_TOPIC (driver-safety/edge/sensors)
  - Raw JPEG frame bytes to MQTT_IMAGE_TOPIC (driver-safety/edge/camera/image)

Usage:
  python -m edge.stream_video --video "data/guy dozing off.mp4" --interval 1.0 --max-frames 30
"""
import argparse
import json
import os
import random
import ssl
import sys
import threading
import time
from pathlib import Path

import cv2
import paho.mqtt.client as mqtt

BROKER = os.getenv("MQTT_HOST", "localhost")
PORT = int(os.getenv("MQTT_PORT", "8883"))
USERNAME = os.getenv("MQTT_USERNAME", "")
PASSWORD = os.getenv("MQTT_PASSWORD", "")
USE_TLS = os.getenv("MQTT_TLS", "true").lower() in ("1", "true", "yes")
CA_CERT = os.getenv("MQTT_CA_CERT", "certs/mqtt/ca.crt").strip()
SENSOR_TOPIC = os.getenv("MQTT_SENSOR_TOPIC", "driver-safety/edge/sensors")
IMAGE_TOPIC = os.getenv("MQTT_IMAGE_TOPIC", "driver-safety/edge/camera/image")
RESULT_TOPIC = os.getenv("MQTT_EDGE_RESULT_TOPIC", "driver-safety/fog/prediction")


def load_base_sensors(sensor_file: str | None) -> dict:
    if sensor_file and Path(sensor_file).is_file():
        with open(sensor_file, encoding="utf-8") as fh:
            data = json.load(fh)
        return {k: v for k, v in data.items() if not str(k).startswith("_")}
    return {
        "device_id": "edge_cam_01",
        "driver_id": "driver_001",
        "speed": 78.0,
        "light": 45.0,
        "fog": 20.0,
        "road_roughness": 25.0,
    }


def main():
    p = argparse.ArgumentParser(description="Stream driver video frames + sensors to Fog via MQTT")
    p.add_argument("--video", default=None, help="Video file path (e.g. 'data/guy dozing off.mp4')")
    p.add_argument("--camera", type=int, default=0, help="Webcam index if --video is omitted")
    p.add_argument("--sensor-file", default="data/sensors.json", help="Base sensor JSON file")
    p.add_argument("--interval", type=float, default=1.0, help="Seconds between sent frames")
    p.add_argument("--max-frames", type=int, default=0, help="Stop after N sent frames (0 = until video ends)")
    p.add_argument("--loop", action="store_true", help="Loop video when it ends")
    p.add_argument("--gui", action="store_true", help="Show OpenCV preview window")
    args = p.parse_args()

    src = args.video if args.video else args.camera
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"Cannot open video source: {src}", file=sys.stderr)
        raise SystemExit(1)

    connected = threading.Event()
    conn_rc = [None]

    def on_connect(client, userdata, flags, reason_code, properties):
        conn_rc[0] = reason_code
        if reason_code == 0:
            client.subscribe(RESULT_TOPIC, qos=1)
            connected.set()
            print(f"Connected to MQTT {BROKER}:{PORT}")
        else:
            print(f"MQTT connection failed: {reason_code}")
            connected.set()

    def on_message(client, userdata, msg):
        try:
            res = json.loads(msg.payload.decode("utf-8"))
            if "error" in res:
                print("FOG ERROR:", res["error"])
                return
            pred = res.get("prediction") or {}
            dec = res.get("decision") or {}
            print(
                f"FOG RESULT -> driver={pred.get('driver_state_label')} "
                f"eye={pred.get('eye_state_label')} mouth={pred.get('mouth_state_label')} "
                f"level={dec.get('alert_level')} reasons={dec.get('reasons')}"
            )
        except Exception as exc:
            print("Result parse error:", exc)

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"edge-video-{os.getpid()}")
    if USERNAME:
        client.username_pw_set(USERNAME, PASSWORD)
    if USE_TLS:
        client.tls_set(ca_certs=CA_CERT or None, cert_reqs=ssl.CERT_REQUIRED)
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(BROKER, PORT, keepalive=60)
    client.loop_start()

    if not connected.wait(timeout=10) or conn_rc[0] != 0:
        print("Failed to connect to MQTT broker.")
        client.loop_stop()
        cap.release()
        raise SystemExit(1)

    base_sensors = load_base_sensors(args.sensor_file)
    sent = 0
    last_send = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if args.video and args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break

            now = time.time()
            if now - last_send >= args.interval:
                last_send = now
                sensors = dict(base_sensors)
                sensors["speed"] = round(float(sensors.get("speed", 75.0)) + random.uniform(-4, 4), 1)
                client.publish(SENSOR_TOPIC, json.dumps(sensors), qos=1)

                ok_jpg, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok_jpg:
                    info = client.publish(IMAGE_TOPIC, payload=buf.tobytes(), qos=1)
                    info.wait_for_publish(timeout=5)
                    sent += 1
                    print(f"[{sent}] Sent frame ({len(buf)} bytes) + sensors speed={sensors['speed']}")
                    if args.max_frames and sent >= args.max_frames:
                        break

            if args.gui:
                cv2.imshow("Edge Driver Video -> Fog MQTT", frame)
                if cv2.waitKey(20) & 0xFF == ord("q"):
                    break
            else:
                time.sleep(0.03)
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        time.sleep(1.5)
        cap.release()
        if args.gui:
            cv2.destroyAllWindows()
        client.disconnect()
        client.loop_stop()
        print(f"Finished. Total frames sent: {sent}")


if __name__ == "__main__":
    main()
