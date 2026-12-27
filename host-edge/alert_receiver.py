"""Edge MQTT alert receiver (from mohamed-chaib/care-safety)."""
import json
import os
import ssl
import paho.mqtt.client as mqtt

BROKER = os.getenv("MQTT_HOST", "localhost")
PORT = int(os.getenv("MQTT_PORT", "8883"))
USERNAME = os.getenv("MQTT_USERNAME", "")
PASSWORD = os.getenv("MQTT_PASSWORD", "")
USE_TLS = os.getenv("MQTT_TLS", "true").lower() in ("1", "true", "yes")
CA_CERT = os.getenv("MQTT_CA_CERT", "certs/mqtt/ca.crt").strip()
ALERT_TOPIC = os.getenv("MQTT_ALERT_TOPIC", "driver-safety/fog/alert")


def on_connect(client, userdata, flags, reason_code, properties):
    if reason_code == 0:
        print("Connected to EMQX!")
        client.subscribe(ALERT_TOPIC, qos=1)
        print(f"Subscribed to: {ALERT_TOPIC}")
        print("Waiting for Fog alerts...\n")
    else:
        print("Connection failed:", reason_code)


def on_message(client, userdata, msg):
    try:
        data = json.loads(msg.payload.decode("utf-8"))
        decision = data.get("decision") or data

        print("\n" + "=" * 40)
        print("       FOG ALERT RECEIVED")
        print("=" * 40)
        print("Alert:", decision.get("alert"))
        print("Level:", decision.get("alert_level"))
        print("Message:", decision.get("message"))

        reasons = decision.get("reasons", [])
        if reasons:
            print("\nReasons:")
            for reason in reasons:
                print(f" - {reason}")

        print("\nComplete data:")
        print(json.dumps(data, indent=4, ensure_ascii=False))
        print("=" * 40)
    except json.JSONDecodeError:
        print("Invalid JSON received:", msg.payload)


def main():
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="edge-alert-receiver")
    if USERNAME:
        client.username_pw_set(USERNAME, PASSWORD)
    if USE_TLS:
        client.tls_set(ca_certs=CA_CERT or None, cert_reqs=ssl.CERT_REQUIRED)
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(BROKER, PORT, 60)
    print("Edge alert receiver started...")
    client.loop_forever()


if __name__ == "__main__":
    main()
