import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import time
import json
from datetime import timedelta
from integrated_sim import IntegratedSimulation

# ─── Page Config ───
st.set_page_config(page_title="Nanobot Research Dashboard", layout="wide")

st.markdown("""
<style>
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 15px;
        border: 1px solid #dfe1e6;
    }
    .stButton>button {
        border-radius: 5px;
    }
</style>
""", unsafe_allow_html=True)

# ─── Constants ───
LIVE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live_state.json")

# ─── Session State ───
if 'sim' not in st.session_state:
    st.session_state.sim = IntegratedSimulation()
    st.session_state.running = False
    st.session_state.history_df = pd.DataFrame(
        columns=["time", "energy", "dist_to_target", "concentration", "state"]
    )
    st.session_state.latency_log = []

# ─── Sidebar ───
st.sidebar.header("🔬 Experiment Configuration")
with st.sidebar.expander("Physics Parameters", expanded=True):
    st.slider("Gradient Strength", 5.0, 100.0, 30.0, key="grad_strength")
    st.slider("Noise Injection (%)", 0, 20, 5, key="noise_level")
    st.slider("Flow Turbulence Factor", 0.0, 2.0, 1.0, key="turbulence")
    st.slider("Diffusion Coefficient", 1.0, 20.0, 8.0, key="diff_coeff")

with st.sidebar.expander("Deployment Controls", expanded=False):
    st.slider("Simulation Fidelity", 1, 20, 5, key="fidelity")

st.sidebar.divider()
col_ctrl1, col_ctrl2 = st.sidebar.columns(2)
if col_ctrl1.button("▶ START", use_container_width=True):
    st.session_state.running = True
if col_ctrl2.button("⏸ PAUSE", use_container_width=True):
    st.session_state.running = False

if st.sidebar.button("🔄 RESET EXPERIMENT", use_container_width=True):
    st.session_state.sim.reset()
    st.session_state.running = False
    st.session_state.history_df = pd.DataFrame(
        columns=["time", "energy", "dist_to_target", "concentration", "state"]
    )
    st.session_state.latency_log = []
    st.info("Experiment Reset.")
    st.rerun()

st.sidebar.divider()
st.sidebar.subheader("📥 Data Export")
if st.sidebar.button("Export Results (CSV)"):
    if not st.session_state.history_df.empty:
        csv = st.session_state.history_df.to_csv(index=False)
        st.sidebar.download_button(
            label="Download CSV", data=csv,
            file_name=f"sim_results_{int(time.time())}.csv", mime="text/csv"
        )
st.sidebar.caption(f"Bridge Path: {LIVE_FILE}")

# ─── Title ───
st.title("🔬 Nanobot Autonomous Navigation Research Dashboard")
st.markdown("---")


# ═══════════════════════════════════════════════════════════════════
# Live dashboard — rendered either as a fast-cycling st.fragment
# (~5 Hz, Streamlit ≥ 1.37) or via the classic st.rerun() loop.
# The simulation writes live_state.json every tick so Blender's
# timer-based driver always gets fresh data.
# ═══════════════════════════════════════════════════════════════════
def _render_live():
    sim = st.session_state.sim

    # ─── Drive simulation ───
    if st.session_state.running:
        sim.engine_force_mag = st.session_state.get("grad_strength", 30.0)
        fidelity = st.session_state.get("fidelity", 5)

        t0 = time.time()
        for _ in range(fidelity):
            sim.step()
        dt = time.time() - t0

        # Record data
        latest = sim.history[-1] if sim.history else None
        if latest:
            dist = float(
                np.linalg.norm(
                    np.array(latest["pos"]) - np.array(sim.env.biomarker.source_pos)
                )
            )
            wiggers = latest.get("wiggers", {})
            new_row = {
                "time": latest["time"],
                "energy": latest["energy"],
                "dist_to_target": dist,
                "concentration": latest["concentration"],
                "state": latest["state"],
                "lv_pressure": wiggers.get("lv_pressure", 0),
                "lv_volume": wiggers.get("lv_volume", 0),
                "aortic_pressure": wiggers.get("aortic_pressure", 0),
            }
            st.session_state.history_df = pd.concat(
                [st.session_state.history_df, pd.DataFrame([new_row])],
                ignore_index=True,
            ).tail(500)

        # Latency
        st.session_state.latency_log.append(dt)
        if len(st.session_state.latency_log) > 20:
            st.session_state.latency_log.pop(0)

        if sim.is_distorted:
            st.session_state.running = False
            st.warning(f"TERMINATED: {sim.state}")

    # Ensure 'latest' is accessible for rendering even if not running
    latest = sim.history[-1] if sim.history else None

    # ─── Row 1: Metrics + Trajectory ───
    r1c1, r1c2 = st.columns([1, 1])

    with r1c1:
        st.subheader("📊 Performance Metrics")
        m_col1, m_col2, m_col3 = st.columns(3)

        current_state = sim.state
        state_colors = {
            "INIT": "gray", "NAVIGATING": "blue", "GRADIENT_LOCKED": "purple",
            "DIFFUSING": "green", "COMPLETED": "gold", "FAILED": "red",
        }
        st.markdown(
            f"**Status:** <span style='color:{state_colors.get(current_state, 'black')}; "
            f"font-size: 20px;'>● {current_state}</span>",
            unsafe_allow_html=True,
        )

        metrics = sim.metrics
        m_col1.metric("Arrival", f"{metrics['arrival_time'] or 'N/A'} s")
        m_col2.metric(
            "Energy/mm",
            f"{metrics['energy_consumed'] / (metrics['total_path_length'] or 1):.2f}",
        )
        path_eff = (
            (metrics["initial_distance"] / metrics["total_path_length"]) * 100
            if metrics["total_path_length"] > 0
            else 0
        )
        m_col3.metric("Efficiency", f"{path_eff:.1f}%")

    with r1c2:
        st.subheader("📍 Live 2D Trajectory Projection")
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.set_facecolor("#f8f9fa")

        for c in [
            plt.Circle((20, 50), 12, color="red", alpha=0.1),
            plt.Circle((25, 20), 14, color="red", alpha=0.15),
            plt.Circle((60, 50), 12, color="blue", alpha=0.1),
            plt.Circle((70, 20), 16, color="blue", alpha=0.15),
        ]:
            ax.add_artist(c)

        target_pos = sim.env.biomarker.source_pos
        ax.scatter(target_pos[0], target_pos[1], color="green", marker="X", s=100, label="Target")

        bot_pos = sim.nanobot_pos
        ax.scatter(bot_pos[0], bot_pos[1], color="gold", s=80, edgecolors="black", label="Nanobot")

        if latest:
            bot_hist = sim.history
            if len(bot_hist) > 1:
                h_pos = np.array([h["pos"] for h in bot_hist[-200:]])
                ax.plot(h_pos[:, 0], h_pos[:, 1], color="gold", alpha=0.4, linewidth=1)

            # Particles
            p_pos = np.array(latest.get("particles", []))
            if len(p_pos) > 0:
                ax.scatter(p_pos[:, 0], p_pos[:, 1], color="red", s=5, alpha=0.3, label="Blood Cells")

        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
        ax.legend(prop={"size": 8}, loc='upper right')
        st.pyplot(fig)
        plt.close(fig)

    # ─── Row 2: Charts ───
    st.divider()
    st.subheader("📈 Temporal Analysis")
    r2c1, r2c2, r2c3 = st.columns(3)

    hist_df = st.session_state.history_df
    with r2c1:
        st.write("Distance-to-Target")
        if not hist_df.empty:
            st.line_chart(hist_df.set_index("time")["dist_to_target"])
    with r2c2:
        st.write("Energy Consumption Curve")
        if not hist_df.empty:
            st.line_chart(hist_df.set_index("time")["energy"])
    with r2c3:
        st.write("Target Concentration Detection")
        if not hist_df.empty:
            st.line_chart(hist_df.set_index("time")["concentration"])

    # ─── Row 2.5: Wiggers Diagram ───
    st.divider()
    st.subheader("🩺 Clinical Diagnostics (Wiggers Diagram)")
    w_col1, w_col2 = st.columns([2, 1])
    
    with w_col1:
        st.write("**Pressure Curves (mmHg)**")
        if not hist_df.empty:
            st.line_chart(hist_df.set_index("time")[["lv_pressure", "aortic_pressure"]])
            
    with w_col2:
        st.write("**Ventricular Volume (ml)**")
        if not hist_df.empty:
            st.line_chart(hist_df.set_index("time")["lv_volume"])

    # ─── Row 3: Logs & Stats ───
    st.divider()
    r3c1, r3c2 = st.columns([1, 1])

    with r3c1:
        st.subheader("📋 System Telemetry Log")
        log_df = pd.DataFrame(sim.history[-10:])
        if not log_df.empty:
            st.dataframe(
                log_df[["time", "state", "action", "energy"]].tail(5),
                use_container_width=True, hide_index=True,
            )

    with r3c2:
        st.subheader("📊 Statistical Summary")
        if sim.state in ["COMPLETED", "FAILED"]:
            sc1, sc2 = st.columns(2)
            m = sim.metrics
            sc1.write(f"**Final Arrival Time:** {m['arrival_time'] or 'N/A'} s")
            sc1.write(f"**Energy Remaining:** {sim.nanobot_energy:.2f} mAh")
            sc2.write(f"**Outcome:** {'SUCCESS' if sim.state == 'COMPLETED' else 'FAILURE'}")
            sc2.write(
                f"**Path Efficiency:** {(m['initial_distance']/m['total_path_length'])*100:.1f}%"
                if m["total_path_length"] > 0
                else "N/A"
            )
        else:
            st.info("Simulation in progress. Statistics will finalize upon completion.")

    # ─── Footer: Bridge status ───
    st.divider()
    fcol1, _fcol2, fcol3 = st.columns(3)

    bridge_status = "🔴 Disconnected"
    try:
        if os.path.exists(LIVE_FILE):
            with open(LIVE_FILE, "r") as f:
                ls = json.load(f)
            age = time.time() - ls.get("timestamp", 0)
            if age < 5:
                bridge_status = f"🟢 Connected ({age:.1f}s ago)"
            else:
                bridge_status = f"🟡 Stale ({age:.0f}s ago)"
        else:
            bridge_status = "⚪ No Bridge File"
    except Exception:
        bridge_status = "❌ Read Error"

    fcol1.write(f"**Blender Link:** {bridge_status}")

    if st.session_state.latency_log:
        avg_latency = np.mean(st.session_state.latency_log)
        fcol3.write(f"**Sync Rate:** {1.0 / (avg_latency + 0.001):.1f} FPS")


# ─── Attach the live dashboard ───
_has_fragment = hasattr(st, "fragment")

if _has_fragment:
    # Streamlit >= 1.37 — only the fragment re-renders at ~5 Hz
    live_dashboard = st.fragment(run_every=timedelta(milliseconds=200))(_render_live)
    live_dashboard()
else:
    # Fallback for older Streamlit — full page rerun loop
    _render_live()
    if st.session_state.running:
        time.sleep(0.05)
        st.rerun()
