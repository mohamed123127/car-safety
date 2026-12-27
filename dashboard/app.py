"""Streamlit dashboard — Smart Driver Safety (Edge / Fog / Cloud).
Env: CLOUD_URL, FOG_URL, API_KEY

Tabs:
  Live        – real-time risk score + 3-model breakdown (driver, eye, mouth)
  Alerts      – alert feed with reason column
  Historical  – filterable predictions table + CSV export
  Sensors     – latest sensor values per driver (care-safety + ESP32 IMU/steering)
  Devices     – device registry + fog status
"""
import os
import time

import pandas as pd
import requests
import streamlit as st

CLOUD = os.getenv("CLOUD_URL", "http://127.0.0.1:8000").rstrip("/")
FOG = os.getenv("FOG_URL", "http://127.0.0.1:8100").rstrip("/")
HEAD = {"X-API-Key": os.environ["API_KEY"]} if os.getenv("API_KEY") else {}

st.set_page_config(page_title="Smart Driver Safety", layout="wide", page_icon="🚗")
st.title("🚗 Smart Driver Safety — Edge / Fog / Cloud Monitor")
st.caption("Edge: ESP32 TinyML + Camera/Sensors  |  Fog: MQTT + 3 Keras/TFLite Models + Store-and-Forward  |  Cloud: FastAPI + DB")


def get(base, path, **params):
    try:
        r = requests.get(
            base + path,
            params={k: v for k, v in params.items() if v not in (None, "")},
            headers=HEAD,
            timeout=4,
        )
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


with st.sidebar:
    st.header("⚙️ Controls")
    auto = st.checkbox("Auto-refresh (3 s)", value=False)
    st.button("🔄 Refresh now")
    st.markdown("---")
    st.markdown("**AI Models (DriverMonitoring)**")
    st.markdown("- `driver_state_best.keras` (`ACTIVE` / `FATIGUE`)")
    st.markdown("- `eye_state_best.keras` (`OPEN` / `CLOSED`)")
    st.markdown("- `mouth_state_best.keras` (`NO YAWN` / `YAWN`)")
    st.markdown("- ESP32 TinyML INT8 (`tiny_models.h`)")
    st.markdown("---")
    st.markdown("**Sensors**")
    st.markdown("- Fog policy: `speed`, `light`, `fog`, `road_roughness`")
    st.markdown("- ESP32 Wokwi: MPU6050 IMU (`ax..gz`), `steering`")

health_cloud = get(CLOUD, "/health")
fog_status = get(FOG, "/status")
stats = get(CLOUD, "/api/v1/stats") or {}

st.subheader("System Overview")
cols = st.columns(7)
cols[0].metric("☁️ Cloud API", "🟢 UP" if health_cloud else "🔴 DOWN")
cols[1].metric("🌫️ Fog Gateway", "🟢 UP" if fog_status else "🔴 DOWN")
cols[2].metric(
    "🔗 Fog→Cloud",
    ("🟢 UP" if fog_status["cloud_up"] else "🔴 DOWN") if fog_status else "n/a",
)
cols[3].metric("📦 Fog buffer", fog_status["buffered"] if fog_status else "n/a")
cols[4].metric("🔮 Predictions", stats.get("predictions", 0))
cols[5].metric("🚨 Alerts", stats.get("alerts", 0))
cols[6].metric("🧑‍💼 Drivers", stats.get("drivers", 0))

cols2 = st.columns(4)
cols2[0].metric("📡 Readings", stats.get("readings", 0))
cols2[1].metric("💤 Drowsy pred.", stats.get("predictions_by_label", {}).get("drowsy", 0))
cols2[2].metric("⚠️ Warnings", stats.get("alerts_by_level", {}).get("warning", 0))
cols2[3].metric("🆘 Critical", stats.get("alerts_by_level", {}).get("critical", 0))

if fog_status and fog_status.get("last_error"):
    st.warning(f"⚠️ Fog cannot reach Cloud: {fog_status['last_error']}")

tab_live, tab_alerts, tab_hist, tab_sensors, tab_dev = st.tabs(
    ["📈 Live", "🚨 Alerts", "📋 Historical", "🔬 Sensors", "🖥️ Devices & Fog"]
)

with tab_live:
    preds = get(CLOUD, "/api/v1/predictions", limit=400)
    if preds:
        df = pd.DataFrame(preds)
        df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601")

        if "extra" in df.columns:
            extra_df = df["extra"].apply(lambda x: x if isinstance(x, dict) else {})
            for col in ("driver_state_label", "eye_state_label", "mouth_state_label", "danger", "alert_level"):
                if any(col in e for e in extra_df):
                    df[col] = extra_df.apply(lambda e: e.get(col))

        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown("**Risk Score over time (by driver)**")
            piv = df.pivot_table(index="timestamp", columns="driver_id", values="fatigue_score", aggfunc="mean")
            st.line_chart(piv)

        with col_r:
            st.markdown("**Prediction labels distribution**")
            st.bar_chart(pd.Series(stats.get("predictions_by_label", {})))

        st.markdown("**Inference location breakdown**")
        loc_data = stats.get("predictions_by_model_location", {})
        if loc_data:
            st.dataframe(pd.DataFrame(loc_data).T, use_container_width=True)

        if "danger" in df.columns:
            danger_cols = [
                c for c in ("timestamp", "driver_id", "driver_state_label", "eye_state_label", "mouth_state_label", "alert_level", "fatigue_score")
                if c in df.columns
            ]
            danger_df = df[df["danger"] == True][danger_cols].sort_values("timestamp", ascending=False).head(10)
            if not danger_df.empty:
                st.markdown("**⚠️ Most recent FATIGUE / DANGER detections**")
                st.dataframe(danger_df, use_container_width=True)
    else:
        st.info("No predictions yet. Start fog_service / simulator or publish an image via MQTT.")

with tab_alerts:
    al = get(CLOUD, "/api/v1/alerts", limit=300)
    if al:
        adf = pd.DataFrame(al)
        adf["timestamp"] = pd.to_datetime(adf["timestamp"], format="ISO8601")
        st.dataframe(adf.sort_values("timestamp", ascending=False), use_container_width=True)
    else:
        st.info("No alerts yet.")

with tab_hist:
    f = st.columns(5)
    driver = f[0].text_input("Driver ID")
    label = f[1].selectbox("Prediction", ["", "normal", "alert", "drowsy"])
    mver = f[2].text_input("Model version")
    cfg = f[3].text_input("Deployment config")
    has_al = f[4].selectbox("Alert status", ["any", "with alert", "no alert"])
    ha = {"any": None, "with alert": "true", "no alert": "false"}[has_al]

    rows = get(
        CLOUD,
        "/api/v1/predictions",
        driver_id=driver,
        prediction=label,
        model_version=mver,
        deployment_config=cfg,
        has_alert=ha,
        limit=2000,
    )
    hdf = pd.DataFrame(rows) if rows else pd.DataFrame()
    st.dataframe(hdf, use_container_width=True)
    if not hdf.empty:
        st.download_button("⬇️ Export CSV", hdf.to_csv(index=False), "predictions.csv", "text/csv")

with tab_sensors:
    readings = get(CLOUD, "/api/v1/readings", limit=500)
    if readings:
        rdf = pd.DataFrame(readings)
        rdf["timestamp"] = pd.to_datetime(rdf["timestamp"], format="ISO8601")

        vals = rdf["values"].apply(lambda x: x if isinstance(x, dict) else {})
        sensor_keys = ["speed", "light", "fog", "road_roughness", "steering", "ax", "ay", "az"]
        for col in sensor_keys:
            if any(col in v for v in vals):
                rdf[col] = vals.apply(lambda v: v.get(col))

        drivers = rdf["driver_id"].unique().tolist()
        sel_driver = st.selectbox("Select driver", ["All"] + sorted(drivers))
        view = rdf if sel_driver == "All" else rdf[rdf["driver_id"] == sel_driver]

        c1, c2 = st.columns(2)
        with c1:
            if "speed" in view.columns:
                st.markdown("**🚀 Speed over time (km/h)**")
                st.line_chart(view.pivot_table(index="timestamp", columns="driver_id", values="speed", aggfunc="mean"))
        with c2:
            if "light" in view.columns:
                st.markdown("**💡 Ambient light over time**")
                st.line_chart(view.pivot_table(index="timestamp", columns="driver_id", values="light", aggfunc="mean"))

        c3, c4 = st.columns(2)
        with c3:
            if "fog" in view.columns:
                st.markdown("**🌫️ Fog level over time**")
                st.line_chart(view.pivot_table(index="timestamp", columns="driver_id", values="fog", aggfunc="mean"))
        with c4:
            if "road_roughness" in view.columns:
                st.markdown("**🛣️ Road roughness over time**")
                st.line_chart(view.pivot_table(index="timestamp", columns="driver_id", values="road_roughness", aggfunc="mean"))

        if "steering" in view.columns:
            st.markdown("**🛞 ESP32 Steering angle (ADC)**")
            st.line_chart(view.pivot_table(index="timestamp", columns="driver_id", values="steering", aggfunc="mean"))

        st.markdown("**Latest sensor readings**")
        display_cols = [
            c for c in ["timestamp", "driver_id", "speed", "light", "fog", "road_roughness", "steering", "ax", "ay", "az", "simulated"]
            if c in view.columns
        ]
        st.dataframe(view[display_cols].sort_values("timestamp", ascending=False).head(100), use_container_width=True)
    else:
        st.info("No sensor readings yet.")

with tab_dev:
    st.markdown("**Cloud device registry**")
    devices = get(CLOUD, "/api/v1/devices")
    st.dataframe(pd.DataFrame(devices or []), use_container_width=True)

    st.markdown("**Fog gateway status**")
    st.json(fog_status or {"error": "Fog unreachable"})

if auto:
    time.sleep(3)
    st.rerun()
