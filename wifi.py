import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import joblib
import os

# ── PAGE CONFIG ───────────────────────────────────────
st.set_page_config(
    page_title="WiFi Intelligence System",
    page_icon="📡",
    layout="wide"
)

# ── CUSTOM CSS ────────────────────────────────────────
st.markdown("""
<style>
.metric-card {
    background-color: #111827;
    padding: 15px;
    border-radius: 12px;
    text-align: center;
    color: white;
}
.big-font {
    font-size: 22px;
    font-weight: bold;
}
.small-font {
    font-size: 14px;
    color: #9CA3AF;
}
</style>
""", unsafe_allow_html=True)

# ── LOAD DATA ─────────────────────────────────────────
@st.cache_data(ttl=10)
def load_data():
    path = r"C:\Users\user\Downloads\bandwidth_optimization_dataset_fixed (5).csv"
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    required_cols = [
        "latency_ms","bandwidth_mbps","num_users",
        "packet_loss_pct","signal_strength_dbm",
        "health_score","anomaly_predicted",
        "anomaly_score","anomaly_type"
    ]
    for col in required_cols:
        if col not in df.columns:
            df[col] = 0
    return df

# ── LOAD MODELS ───────────────────────────────────────
@st.cache_resource
def load_models():
    models = {}
    for name, path in [
        ("anomaly", "anomaly_model.pkl"),
        ("classifier", "classifier_model.pkl"),
        ("forecaster", "forecaster_model.pkl")
    ]:
        if os.path.exists(path):
            models[name] = joblib.load(path)
    return models

# ── ROOT CAUSE ────────────────────────────────────────
def get_root_cause(row):
    if row["packet_loss_pct"] > 10:
        return "High Packet Loss", "critical", "Check signal / router"
    if row["signal_strength_dbm"] < -80:
        return "Weak Signal", "high", "Add repeater"
    if row["latency_ms"] > 100:
        return "High Latency", "medium", "Possible congestion"
    return "Healthy", "low", "All good"

# ── LOAD ──────────────────────────────────────────────
df = load_data()
models = load_models()

# ── SIDEBAR ───────────────────────────────────────────
st.sidebar.title("⚙️ Controls")
time_window = st.sidebar.slider("Last N hours", 1, 72, 24)
auto_refresh = st.sidebar.checkbox("Auto Refresh", value=False)

cutoff = df["timestamp"].max() - timedelta(hours=time_window)
df_view = df[df["timestamp"] >= cutoff]
latest = df_view.iloc[-1]

# ── HEADER ────────────────────────────────────────────
st.title("📡 AI-Powered WiFi Intelligence System")
st.caption(f"Last updated: {df_view['timestamp'].max()}")

# ── KPI CARDS ─────────────────────────────────────────
st.subheader("📊 Network Overview")

col1, col2, col3, col4 = st.columns(4)

def metric_card(title, value, color):
    return f"""
    <div class="metric-card">
        <div class="small-font">{title}</div>
        <div class="big-font" style="color:{color}">{value}</div>
    </div>
    """

col1.markdown(metric_card("Health Score", f"{latest['health_score']:.0f}", "#22c55e"), unsafe_allow_html=True)
col2.markdown(metric_card("Latency", f"{latest['latency_ms']:.1f} ms", "#f59e0b"), unsafe_allow_html=True)
col3.markdown(metric_card("Bandwidth", f"{latest['bandwidth_mbps']:.1f} Mbps", "#3b82f6"), unsafe_allow_html=True)
col4.markdown(metric_card("Users", int(latest["num_users"]), "#ec4899"), unsafe_allow_html=True)

st.markdown("---")

# ── ALERT SYSTEM ──────────────────────────────────────
cause, severity, action = get_root_cause(latest)

if latest["anomaly_predicted"] == 1:
    st.error(f"🚨 {cause} • {severity.upper()} • {action}")
elif severity == "medium":
    st.warning(f"⚠️ {cause} • {action}")
else:
    st.success("✅ Network Healthy")

# ── TREND CHART ───────────────────────────────────────
st.subheader("📈 Network Trends")

fig = go.Figure()
fig.add_trace(go.Scatter(x=df_view["timestamp"], y=df_view["bandwidth_mbps"], name="Bandwidth"))
fig.add_trace(go.Scatter(x=df_view["timestamp"], y=df_view["latency_ms"], name="Latency", line=dict(dash="dot")))
fig.update_layout(template="plotly_dark", height=350)
st.plotly_chart(fig, use_container_width=True)

# ── ANOMALY TIMELINE ──────────────────────────────────
st.subheader("🚨 Anomaly Timeline")

anom_df = df_view[df_view["anomaly_predicted"] == 1]

fig2 = px.scatter(anom_df, x="timestamp", y="anomaly_score", size="anomaly_score", color="anomaly_type")
fig2.update_layout(template="plotly_dark", height=300)
st.plotly_chart(fig2, use_container_width=True)

# ── GAUGE ─────────────────────────────────────────────
st.subheader("📡 Network Health")

fig3 = go.Figure(go.Indicator(
    mode="gauge+number",
    value=latest["health_score"],
    gauge={
        'axis': {'range': [0, 100]},
        'steps': [
            {'range': [0, 40], 'color': "red"},
            {'range': [40, 70], 'color': "orange"},
            {'range': [70, 100], 'color': "green"}
        ]
    }
))
st.plotly_chart(fig3, use_container_width=True)

# ── SCATTER ───────────────────────────────────────────
st.subheader("👥 Users vs Bandwidth")

fig4 = px.scatter(df_view, x="num_users", y="bandwidth_mbps", size="latency_ms", color="anomaly_predicted")
fig4.update_layout(template="plotly_dark", height=300)
st.plotly_chart(fig4, use_container_width=True)

# ── HEATMAP ───────────────────────────────────────────
st.subheader("🌡️ Usage Heatmap")

df_view["hour"] = df_view["timestamp"].dt.hour
heat = df_view.groupby("hour")["num_users"].mean().reset_index()

fig5 = px.imshow([heat["num_users"].values], 
                 labels=dict(x="Hour", y="Users", color="Avg Users"), 
                 x=heat["hour"])
fig5.update_layout(template="plotly_dark", height=300)
st.plotly_chart(fig5, use_container_width=True)

# ── FORECAST ──────────────────────────────────────────
st.subheader("🔮 Traffic Forecast")

if "forecaster" in models:
    try:
        feats = df_view.tail(10).fillna(0)
        preds = models["forecaster"].predict(feats.select_dtypes(include=np.number))
        times = [df_view["timestamp"].max() + timedelta(minutes=5*(i+1)) for i in range(len(preds))]

        fig6 = go.Figure()
        fig6.add_trace(go.Scatter(x=df_view["timestamp"].tail(50), y=df_view["bandwidth_mbps"].tail(50), name="Actual"))
        fig6.add_trace(go.Scatter(x=times, y=preds, name="Forecast", line=dict(dash="dash")))
        fig6.update_layout(template="plotly_dark", height=250)
        st.plotly_chart(fig6, use_container_width=True)
    except:
        st.info("Forecast error")
else:
    st.info("Train forecaster model")

# ── RCA TABLE ─────────────────────────────────────────
st.subheader("🧠 Root Cause Analysis")

recent = df_view[df_view["anomaly_predicted"] == 1].tail(5)

if recent.empty:
    st.success("No anomalies")
else:
    for _, row in recent.iterrows():
        cause, sev, action = get_root_cause(row)
        st.write(f"{row['timestamp']} | {cause} | {sev.upper()} | {action}")

# ── RAW DATA ──────────────────────────────────────────
with st.expander("📊 Raw Data"):
    st.dataframe(df_view.tail(100))

# ── AUTO REFRESH ──────────────────────────────────────
if auto_refresh:
    st.experimental_rerun()
