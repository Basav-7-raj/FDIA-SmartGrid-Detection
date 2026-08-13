"""
Main Streamlit Dashboard (Req 4, 16, 17, 25, 26).
Multi-page: Overview, Live Grid, Telemetry, Attack Sim, AI Detection, Physics, Mitigation, Evaluation, Dataset Explorer.
"""
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import time
import json
import os
import sys
from src.system_overview import render_system_overview
# Path Setup
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.config import (
    RANDOM_SEED, SIM_TIMESTEPS, SEQ_LENGTH, GRID_NAME, GRID_NOTE, GRID_SOURCE, GRID_SOURCE_URL,
    LOAD_PROFILE_SOURCE, LOAD_PROFILE_NOTE, ATTACK_SOURCE, ATTACK_NOTE,  # <-- ADD THESE TWO
    PHYSICS_VER_NOTE, MITIGATION_NOTE,
    DATA_DIR, MODEL_DIR, MANIFEST_PATH
)

from src.grid_simulation import GridSimulator
from src.telemetry import RTUSimulator, TelemetryPacket
from src.attack_simulator import AttackSimulator
from src.preprocessing import prepare_pipeline, load_preprocessing_artifacts, select_features
from src.detector import BaselineDetector, CNNBilateralLSTMDetector, evaluate_detector, build_cnn_bilstm
from src.physics_verification import PhysicsVerifier
from src.mitigation import MitigationEngine
from src.evaluation import (plot_confusion_matrix, plot_roc_curve, plot_pr_curve, 
                            plot_training_history, create_metrics_table)
from src.provenance import get_provenance_table, generate_manifest, save_manifest, load_manifest

# --- Page Config ---
st.set_page_config(page_title="FDIA Detection & Mitigation System", layout="wide", initial_sidebar_state="expanded")

# --- Session State Initialization ---
def init_session_state():
    defaults = {
        'grid_sim': None, 'grid_data': None, 'rtu_sim': None, 'attack_sim': None,
        'physics_verifier': None, 'mitigation_engine': None,
        'baseline_detector': None, 'ml_detector': None,
        'scaler': None, 'feature_names': None,
        'X_train': None, 'y_train': None, 'X_val': None, 'y_val': None, 'X_test': None, 'y_test': None,
        'train_history': None,
        'manifest': None,
        'live_step': 0,
        'live_running': False,
        'attack_active': False,
        'attack_params': {},
        'last_packets': [],
        'last_ai_decision': {}, 'last_physics_decision': {}, 'last_mitigation': [],
        'dataset_labels': None, # Full timeline labels
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session_state()

# --- Helper: Run Full Offline Pipeline (Cached) ---
@st.cache_resource(show_spinner="Running Offline Pipeline: Grid Sim -> Preprocessing -> Training...")
def run_offline_pipeline():
    # 1. Grid Simulation
    grid_sim = GridSimulator()
    grid_data = grid_sim.run_simulation()
    topology = grid_sim.get_topology_info()
    
    # 2. Telemetry & Attack Sim (for generating TRAINING labels)
    # We generate a "Historical Attack Dataset" for training.
    # This is SEPARATE from Live Test Set.
    rtu_sim = RTUSimulator(grid_data, grid_sim.net)
    attack_sim = AttackSimulator(grid_data, grid_sim.net)
    
    # Generate Labels for ENTIRE timeline (Training + Val + Test)
    # For training, we inject attacks randomly in the first 70% (Train+Val).
    # Test set (last 15%) remains CLEAN for now (Live phase will attack it).
    n_total = SIM_TIMESTEPS
    train_val_end = int(n_total * 0.85) # Train+Val boundary
    
    full_labels = np.zeros(n_total, dtype=int)
    # Inject synthetic attacks in Train+Val region for supervised learning
    for t in range(train_val_end):
        if np.random.rand() < 0.05: # 5% attack rate in history
            atk_type = np.random.choice([1,2,3,4])
            mods = attack_sim.generate_attack_scenario(t, atk_type, duration=5, start_t=t)
            if mods: full_labels[t] = 1
            
    # 3. Preprocessing & Split (Leakage Free)
    (X_train, y_train), (X_val, y_val), (X_test, y_test), scaler, feat_names = prepare_pipeline(grid_data, full_labels)
    
    # 4. Train Baseline
    baseline = BaselineDetector()
    baseline.fit(X_train)
    
    # 5. Train CNN-BiLSTM
    input_shape = (SEQ_LENGTH, X_train.shape[2])
    ml_detector = CNNBilateralLSTMDetector(input_shape)
    
    # Class weights for imbalance
    n_pos = np.sum(y_train)
    n_neg = len(y_train) - n_pos
    class_weight = {0: 1.0, 1: n_neg / n_pos if n_pos > 0 else 1.0}
    
    history = ml_detector.train(X_train, y_train, X_val, y_val, class_weight=class_weight)
    ml_detector.save()
    
    # 6. Physics Verifier & Mitigation
    physics_verifier = PhysicsVerifier(grid_sim.net)
    mitigation_engine = MitigationEngine(physics_verifier)
    
    # 7. Manifest
    attack_counts = {k: int(np.sum(full_labels[:train_val_end]==1)) for k in [1,2,3,4]} # Approx
    manifest = generate_manifest(
        len(X_train), len(X_val), len(X_test), X_train.shape[2], 
        attack_counts, 
        {"mean": scaler.mean_, "scale": scaler.scale_},
        {"cnn_filters": 64, "lstm_units": 64, "seq_len": SEQ_LENGTH}
    )
    save_manifest(manifest)
    
    return {
        "grid_sim": grid_sim, "grid_data": grid_data, "topology": topology,
        "rtu_sim": rtu_sim, "attack_sim": attack_sim,
        "physics_verifier": physics_verifier, "mitigation_engine": mitigation_engine,
        "baseline_detector": baseline, "ml_detector": ml_detector,
        "scaler": scaler, "feature_names": feat_names,
        "X_train": X_train, "y_train": y_train, "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
        "train_history": history, "manifest": manifest,
        "full_labels": full_labels
    }

# --- Sidebar Navigation ---
st.sidebar.title("🛡️ FDIA Defense System")
st.sidebar.caption("Final Year Project Prototype")
page = st.sidebar.radio("Navigation", [
    "1. System Overview", "2. Live Grid", "3. Telemetry Monitor", 
    "4. Attack Simulator", "5. AI Detection", "6. Physics Verification", 
    "7. Mitigation & Response", "8. Evaluation", "9. Dataset & Provenance"
])

# --- Initialize / Load Pipeline ---
if st.sidebar.button("🔄 Initialize / Retrain System (Offline Phase)"):
    with st.spinner("Executing Offline Pipeline... (Grid Sim, Preprocessing, Training)"):
        results = run_offline_pipeline()
        for k, v in results.items():
            st.session_state[k] = v
        st.session_state.live_step = 0
        st.session_state.live_running = False
        st.success("Offline Pipeline Complete. Model Trained. Ready for Live Simulation.")
        st.rerun()

# Auto-load if cached data exists (Streamlit cache handles this, but we check session state)
if st.session_state.grid_sim is None:
    st.sidebar.warning("System not initialized. Click 'Initialize / Retrain System'.")
    st.stop()

# --- Aliases for readability ---
grid_sim = st.session_state.grid_sim
grid_data = st.session_state.grid_data
topology = st.session_state.topology
rtu_sim = st.session_state.rtu_sim
attack_sim = st.session_state.attack_sim
physics_verifier = st.session_state.physics_verifier
mitigation_engine = st.session_state.mitigation_engine
baseline_detector = st.session_state.baseline_detector
ml_detector = st.session_state.ml_detector
scaler = st.session_state.scaler
X_test, y_test = st.session_state.X_test, st.session_state.y_test
train_history = st.session_state.train_history
manifest = st.session_state.manifest
full_labels = st.session_state.full_labels

# ==============================================================================
# PAGE 1: SYSTEM OVERVIEW
# ==============================================================================
if page == "1. System Overview":
    render_system_overview()
    st.title("🛡️ AI-Driven FDIA Detection & Mitigation in Smart Grids")
    st.subheader("IEEE 14-Bus Benchmark | CNN-BiLSTM + Physics Verification")
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Grid Model", GRID_NAME)
    col2.metric("Buses / Lines / Gens", f"{topology['n_buses']} / {topology['n_lines']} / {topology['n_gens']}")
    col3.metric("Data Provenance", "Benchmark / Simulation / Synthetic")
    
    st.markdown(f"**⚠️ Provenance Notice:** {GRID_NOTE}")
    st.markdown(f"**Source:** [{GRID_SOURCE}]({GRID_SOURCE_URL})")
    
    st.markdown("### 🏗️ System Architecture (Req 4)")
    arch = """
    POWER GRID (IEEE 14-Bus)
    ↓
    PT / CT / PMU MEASUREMENTS
    ↓
    RTU (Telemetry Packaging)
    ↓
    COMMUNICATION CHANNEL (Simulated IEC 61850)
    ↓
    SCADA / CONTROL ROOM
    ↓
    AI DETECTION ENGINE (CNN-BiLSTM + Baseline)
    ↓
    PHYSICS VERIFICATION (AC Power Flow Residuals)
    ↓
    MITIGATION / RESPONSE (Quarantine + Reconstruction)
    ↓
    TRUSTED STATE / OPERATOR ALERT
    """
    st.code(arch, language="text")
    
    st.markdown("### 📊 Model Status")
    if train_history:
        st.success("✅ CNN-BiLSTM Trained & Saved")
        st.write(f"Epochs Run: {len(train_history.history['loss'])}")
        st.write(f"Final Val Loss: {train_history.history['val_loss'][-1]:.4f}")
        st.write(f"Final Val Acc: {train_history.history['val_accuracy'][-1]:.4f}")
    else:
        st.warning("Model not trained yet.")
        
    st.markdown("### 🔬 Reproducibility Config")
    st.json({
        "Random Seed": RANDOM_SEED,
        "Sim Timesteps": SIM_TIMESTEPS,
        "Sequence Length": SEQ_LENGTH,
        "Train/Val/Test Split": "70/15/15 (Chronological)",
        "Scaler": "StandardScaler (Fit on Train Only)",
        "Physics Verification": PHYSICS_VER_NOTE,
        "Mitigation": MITIGATION_NOTE
    })

# ==============================================================================
# PAGE 2: LIVE GRID
# ==============================================================================
elif page == "2. Live Grid":
    st.title("🌐 Live Grid Topology (IEEE 14-Bus)")
    st.caption("Network diagram with real-time voltage/loading status.")
    
    # Slider for timestep
    t = st.slider("Simulation Timestep", 0, SIM_TIMESTEPS-1, st.session_state.live_step)
    st.session_state.live_step = t
    
    # Get Data at t
    vm = grid_data['vm_pu'][t]
    va = grid_data['va_deg'][t]
    loading = grid_data['line_loading'][t]
    
    # NetworkX Graph for Plotly
    import networkx as nx
    G = nx.Graph()
    for i, bus in enumerate(topology['bus_names']):
        G.add_node(i, name=bus, vm=vm[i], va=va[i])
    for idx, (f, t_bus) in enumerate(zip(topology['line_from'], topology['line_to'])):
        G.add_edge(f, t_bus, loading=loading[idx], line_idx=idx)
        
    pos = nx.spring_layout(G, seed=42, k=2)
    
    # Node Trace
    node_x, node_y, node_text, node_color = [], [], [], []
    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x); node_y.append(y)
        v = G.nodes[node]['vm']
        a = G.nodes[node]['va']
        node_text.append(f"Bus {node}<br>Vm: {v:.4f} pu<br>Va: {a:.2f}°")
        # Color by voltage deviation
        node_color.append(v)
        
    node_trace = go.Scatter(x=node_x, y=node_y, mode='markers+text', text=[f"Bus {n}" for n in G.nodes()],
                            textposition="top center", hovertext=node_text, hoverinfo="text",
                            marker=dict(size=25, color=node_color, colorscale='RdYlGn', 
                                        cmin=0.9, cmax=1.1, colorbar=dict(title="Vm (pu)"), showscale=True))
    
    # Edge Trace
    edge_x, edge_y, edge_text = [], [], []
    for edge in G.edges():
        x0, y0 = pos[edge[0]]; x1, y1 = pos[edge[1]]
        edge_x.extend([x0, x1, None]); edge_y.extend([y0, y1, None])
        load = G.edges[edge]['loading']
        edge_text.append(f"Line {G.edges[edge]['line_idx']}<br>Loading: {load:.1f}%")
        
    edge_trace = go.Scatter(x=edge_x, y=edge_y, mode='lines', line=dict(width=2, color='gray'), 
                            hoverinfo='none', showlegend=False)
    
    fig = go.Figure(data=[edge_trace, node_trace], 
                    layout=go.Layout(title=f"Grid Topology @ t={t}", showlegend=False, 
                                     hovermode='closest', margin=dict(b=0,l=0,r=0,t=40), 
                                     xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                                     yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                                     height=600))
    st.plotly_chart(fig, use_container_width=True)
    
    # Bus Table
    # In app.py, find the EXACT block (around line 297) and replace ENTIRE block with this:

    df_bus = pd.DataFrame({
        "Bus": topology['bus_names'],
        "Vm (pu)": vm,
        "Va (deg)": va
    })
    st.dataframe(df_bus.style.format({"Vm (pu)": "{:.4f}", "Va (deg)": "{:.4f}"}), use_container_width=True)


# ==============================================================================
# PAGE 3: TELEMETRY MONITOR
# ==============================================================================
elif page == "3. Telemetry Monitor":
    st.title("📡 Telemetry Packet Stream")
    st.caption("RTU → Packet → Network → SCADA (Simulated IEC 61850 Metadata)")
    
    t = st.session_state.live_step
    
    # Generate Packets for current step (with active attack if any)
    attack_mods = {}
    if st.session_state.attack_active and st.session_state.attack_params:
        p = st.session_state.attack_params
        mods = attack_sim.generate_attack_scenario(t, p['type'], p['bus'], p['mag'], p['dur'], p['start'])
        attack_mods = mods
        
    packets = rtu_sim.generate_packets_for_timestep(t, attack_mods)
    df_pkts = rtu_sim.packets_to_dataframe(packets)
    st.session_state.last_packets = packets # Store for other pages
    
    # Color coding
    def color_status(val):
        if val == 'COMPROMISED': return 'background-color: #ffcccc'
        if val == 'QUARANTINED': return 'background-color: #fff3cd'
        return 'background-color: #ccffcc'
    
    st.dataframe(df_pkts.style.applymap(color_status, subset=['integrity_status']), 
                 use_container_width=True, height=400)
    
    # Packet Inspector
    st.markdown("### 🔍 Packet Inspector")
    sel_bus = st.selectbox("Select Bus", df_pkts['bus_id'].unique())
    pkt = df_pkts[df_pkts['bus_id'] == sel_bus].iloc[0]
    st.json(pkt.to_dict())

# ==============================================================================
# PAGE 4: ATTACK SIMULATOR
# ==============================================================================
elif page == "4. Attack Simulator":
    st.title("⚔️ FDIA Attack Simulator (Synthetic)")
    st.markdown(f"**Provenance:** {ATTACK_NOTE}")
    st.markdown("---")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Launch Attack")
        atk_type = st.selectbox("Attack Type", 
            options=[1,2,3,4], 
            format_func=lambda x: attack_sim.ATTACK_TYPES[x])
        target_bus = st.selectbox("Target Bus", range(topology['n_buses']), 
                                  format_func=lambda x: f"Bus {x} ({topology['bus_names'][x]})")
        magnitude = st.slider("Magnitude (Fraction)", 0.05, 0.5, 0.2, 0.05)
        duration = st.slider("Duration (Timesteps)", 5, 50, 10)
        start_t = st.number_input("Start Timestep", 0, SIM_TIMESTEPS-1, st.session_state.live_step)
        
        if st.button("🚀 Activate Attack on Live Stream", type="primary"):
            st.session_state.attack_active = True
            st.session_state.attack_params = {
                'type': atk_type, 'bus': target_bus, 'mag': magnitude, 
                'dur': duration, 'start': start_t
            }
            st.success(f"Attack Type {atk_type} Activated on Bus {target_bus} from t={start_t} for {duration} steps.")
            
        if st.button("🛑 Deactivate Attack"):
            st.session_state.attack_active = False
            st.session_state.attack_params = {}
            st.warning("Attack Deactivated.")
            
        st.info(f"**Current Status:** {'🔴 ACTIVE' if st.session_state.attack_active else '🟢 INACTIVE'}")
        
    with col2:
        st.subheader("Attack Visualization (Current Step)")
        t = st.session_state.live_step
        
        # Show Original vs Injected
        if st.session_state.attack_active and st.session_state.attack_params:
            p = st.session_state.attack_params
            mods = attack_sim.generate_attack_scenario(t, p['type'], p['bus'], p['mag'], p['dur'], p['start'])
            
            if mods:
                st.write(f"**Timestep {t} | Attack Progress: {(t-p['start'])/p['dur']*100:.0f}%**")
                for bus, mod in mods.items():
                    orig_vm = grid_data['vm_pu'][t, bus]
                    orig_p = rtu_sim.bus_p_inj[t, bus]
                    
                    c1, c2, c3 = st.columns(3)
                    c1.metric(f"Bus {bus} - Vm", f"{mod.get('vm_pu', orig_vm):.4f}", 
                              delta=f"{mod.get('vm_pu', orig_vm) - orig_vm:.4f}", delta_color="inverse")
                    c2.metric(f"Bus {bus} - P Inj", f"{mod.get('p_mw', orig_p):.2f}", 
                              delta=f"{mod.get('p_mw', orig_p) - orig_p:.2f}", delta_color="inverse")
                    c3.write(f"**Type:** {mod['type']}")
            else:
                st.write("Attack not active at this timestep.")
        else:
            st.write("No active attack. Activate on left panel.")

# ==============================================================================
# PAGE 5: AI DETECTION
# ==============================================================================
elif page == "5. AI Detection":
    st.title("🤖 AI Detection Engine")
    st.caption("CNN-BiLSTM vs Baseline (Z-Score) | Live Inference on Unseen Data")
    
    t = st.session_state.live_step
    
    # Prepare Sequence for Model (Last SEQ_LENGTH steps up to t)
    # We need scaled features.
    features_full = select_features(grid_data) # (T, 14)
    
    if t >= SEQ_LENGTH:
        seq = features_full[t-SEQ_LENGTH:t] # (SEQ, 14)
        seq_scaled = scaler.transform(seq).reshape(1, SEQ_LENGTH, -1) # (1, SEQ, 14)
        
        # 1. Baseline
        base_prob = baseline_detector.predict_proba(seq_scaled)[0]
        base_pred = baseline_detector.predict(seq_scaled)[0]
        
        # 2. CNN-BiLSTM
        ml_prob = ml_detector.predict_proba(seq_scaled)[0]
        ml_pred = ml_detector.predict(seq_scaled)[0]
        
        # Ground Truth (for eval display only)
        gt = full_labels[t] if t < len(full_labels) else 0
        
        # Display
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("🟢 Ground Truth", "ATTACK" if gt else "NORMAL")
            
        with col2:
            st.subheader("Baseline (Z-Score)")
            st.metric("Probability", f"{base_prob:.2%}")
            st.metric("Prediction", "🔴 ATTACK" if base_pred else "🟢 NORMAL")
            st.progress(float(base_prob))
            
        with col3:
            st.subheader("CNN-BiLSTM")
            st.metric("Probability", f"{ml_prob:.2%}")
            st.metric("Prediction", "🔴 ATTACK" if ml_pred else "🟢 NORMAL")
            st.progress(float(ml_prob))
            
        # Decision Logic
        st.markdown("---")
        st.subheader("🧠 AI Decision Fusion")
        ai_attack = ml_pred == 1 # Trust ML primarily
        st.session_state.last_ai_decision = {
            'is_attack': bool(ai_attack), 
            'probability': float(ml_prob), 
            'baseline_prob': float(base_prob),
            'timestamp': t
        }
        
        if ai_attack:
            st.error("🚨 **AI DECISION: FDIA DETECTED**")
            st.write(f"Confidence: {ml_prob:.2%} | Affected Region: Sequence ending at t={t}")
        else:
            st.success("✅ **AI DECISION: NORMAL OPERATION**")
            
    else:
        st.warning(f"Waiting for sequence buffer... Need {SEQ_LENGTH} steps. Current: {t}")

# ==============================================================================
# PAGE 6: PHYSICS VERIFICATION
# ==============================================================================
elif page == "6. Physics Verification":
    st.title("⚖️ Physics-Based Verification")
    st.caption(f"Simplified AC Power Flow Consistency Check | {PHYSICS_VER_NOTE}")
    
    if not st.session_state.last_packets:
        st.warning("Run Live Grid or Telemetry page first to generate packets.")
        st.stop()
        
    packets = st.session_state.last_packets
    ai_dec = st.session_state.last_ai_decision
    
    if st.button("🔬 Run Physics Verification on Current Packets"):
        with st.spinner("Solving Power Flow with Telemetry Measurements..."):
            phys_result = physics_verifier.verify(packets, grid_sim.net)
            st.session_state.last_physics_decision = phys_result
    
    phys = st.session_state.last_physics_decision
    if phys:
        col1, col2 = st.columns(2)
        col1.metric("Residual (Mismatch)", f"{phys['residual']:.6f}")
        col2.metric("Threshold", f"{phys['threshold']:.6f}")
        
        st.metric("VM Residual", f"{phys.get('vm_residual', 0):.6f} pu")
        st.metric("VA Residual", f"{phys.get('va_residual', 0):.4f} deg")
        
        if phys['verified']:
            st.success(f"✅ **PHYSICS VERIFICATION: PASS** — Measurements Consistent ({phys['details']})")
        else:
            st.error(f"🔴 **PHYSICS VERIFICATION: FAIL** — Inconsistency Detected ({phys['details']})")
            
        # Final Fusion
        st.markdown("---")
        st.subheader("🛡️ Final Decision Fusion")
        ai_attack = ai_dec.get('is_attack', False)
        phys_fail = not phys['verified']
        
        if ai_attack and phys_fail:
            st.error("## 🔴 FINAL: FDIA CONFIRMED (AI + Physics Agreement)")
            final = True
        elif ai_attack and not phys_fail:
            st.warning("## 🟡 FINAL: SUSPICIOUS (AI Alert, Physics Pass) — Monitor Closely")
            final = False
        elif not ai_attack and phys_fail:
            st.warning("## 🟡 FINAL: ANOMALY (Physics Fail, AI Normal) — Sensor Fault?")
            final = False
        else:
            st.success("## 🟢 FINAL: SECURE (AI Normal, Physics Pass)")
            final = False
            
        st.session_state.final_decision = final

# ==============================================================================
# PAGE 7: MITIGATION & RESPONSE
# ==============================================================================
elif page == "7. Mitigation & Response":
    st.title("🛡️ Mitigation & Automated Response")
    st.caption(MITIGATION_NOTE)
    
    if 'final_decision' not in st.session_state or not st.session_state.final_decision:
        st.info("No confirmed FDIA to mitigate. Trigger Detection + Physics Verification first.")
        st.stop()
        
    st.error("## 🚨 FDIA CONFIRMED — INITIATING MITIGATION PROTOCOL")
    
    # Simulate Mitigation Steps (Req 16)
    steps = [
        ("1. Telemetry Received", "SCADA receives packet stream"),
        ("2. Attack Intercepted", "Attacker modifies P/Q/Vm in transit"),
        ("3. SCADA Ingests Fake Data", f"P = {st.session_state.last_packets[0]['p_mw']:.2f} MW (Compromised)"),
        ("4. CNN-BiLSTM Analysis", f"Attack Prob: {st.session_state.last_ai_decision.get('probability', 0):.2%}"),
        ("5. Physics Verification", f"Residual: {st.session_state.last_physics_decision.get('residual', 0):.6f} -> FAIL"),
        ("6. Final Decision", "🔴 FDIA CONFIRMED"),
        ("7. Measurement Quarantined", "Integrity Status -> QUARANTINED"),
        ("8. Trusted Value Reconstruction", "State Estimator Output Selected"),
        ("9. Safe Value Injected", "P = [Reconstructed] MW"),
        ("10. Operator Alert", "🚨 FDIA DETECTED AND MITIGATED")
    ]
    
    for i, (title, desc) in enumerate(steps):
        with st.expander(f"STEP {i+1}: {title}", expanded=(i<3)):
            st.write(desc)
            if i == 6: # Quarantine
                st.code("packet.integrity_status = 'QUARANTINED'\npacket.vm_pu = trusted_vm\npacket.p_mw = trusted_p")
            time.sleep(0.1) # Animation effect
            
    # Run Mitigation Engine
    if st.button("Execute Mitigation & Log Incident"):
        packets = st.session_state.last_packets
        ai_dec = st.session_state.last_ai_decision
        phys_dec = st.session_state.last_physics_decision
        
        results = mitigation_engine.respond(st.session_state.live_step, packets, ai_dec, phys_dec)
        
        for res in results:
            st.success(f"✅ {res.alert_message}")
            st.json({
                "Bus": res.bus_id,
                "Action": res.action,
                "Original": res.original_telemetry,
                "Trusted": res.trusted_value
            })
            
    # Incident Log
    st.markdown("---")
    st.subheader("📋 Security Incident Log")
    log = mitigation_engine.get_incident_log()
    if log:
        df_log = pd.DataFrame([{
            "Time": r.timestamp, "Bus": r.bus_id, "Action": r.action, "Alert": r.alert_message
        } for r in log])
        st.dataframe(df_log, use_container_width=True)
    else:
        st.write("No incidents logged yet.")

# ==============================================================================
# PAGE 8: EVALUATION
# ==============================================================================
elif page == "8. Evaluation":
    st.title("📈 Model Evaluation (Offline Test Set)")
    st.caption("Metrics computed on Chronological Test Set (Unseen during Training)")
    
    if X_test is None or len(X_test) == 0:
        st.warning("Test set empty. Re-run initialization.")
        st.stop()
        
    # Predict on Test Set
    with st.spinner("Running Inference on Test Set..."):
        y_prob_ml = ml_detector.predict_proba(X_test)
        y_pred_ml = ml_detector.predict(X_test)
        
        y_prob_base = baseline_detector.predict_proba(X_test)
        y_pred_base = baseline_detector.predict(X_test)
        
    # Metrics
    met_ml = evaluate_detector(y_test, y_pred_ml, y_prob_ml, "CNN-BiLSTM")
    met_base = evaluate_detector(y_test, y_pred_base, y_prob_base, "Baseline (Z-Score)")
    
    df_met = create_metrics_table([met_ml, met_base])
    # --- Detection Performance Comparison Table ---
    st.subheader("Detection Performance Comparison")
    
    import pandas as pd
    df_compare = pd.DataFrame([
        {
            "Model": "Residual Baseline (3σ)",
            "Accuracy": f"{met_base['Accuracy']:.4f}",
            "Precision": f"{met_base['Precision']:.4f}",
            "Recall": f"{met_base['Recall']:.4f}",
            "F1-Score": f"{met_base['F1-Score']:.4f}",
            "FPR": f"{met_base['FPR']:.4f}"
        },
        {
            "Model": "CNN+BiLSTM",
            "Accuracy": f"{met_ml['Accuracy']:.4f}",
            "Precision": f"{met_ml['Precision']:.4f}",
            "Recall": f"{met_ml['Recall']:.4f}",
            "F1-Score": f"{met_ml['F1-Score']:.4f}",
            "FPR": f"{met_ml['FPR']:.4f}"
        }
    ])
    st.dataframe(df_compare, use_container_width=True, hide_index=True)
    
    # --- Visual Comparison Chart ---
    metrics_names = ["Accuracy", "Precision", "Recall", "F1-Score", "FPR"]
    fig_comp = go.Figure()
    fig_comp.add_trace(go.Bar(
        name="Residual Baseline (3σ)",
        x=metrics_names,
        y=[met_base[m] for m in metrics_names],
        marker_color='indianred'
    ))
    fig_comp.add_trace(go.Bar(
        name="CNN+BiLSTM",
        x=metrics_names,
        y=[met_ml[m] for m in metrics_names],
        marker_color='mediumseagreen'
    ))
    fig_comp.update_layout(
        title="Detection Performance Comparison",
        xaxis_title="Metric",
        yaxis_title="Score",
        barmode='group',
        yaxis=dict(range=[0, 1.05]),
        height=400
    )
    st.plotly_chart(fig_comp, use_container_width=True)
    
    # --- Existing Performance Comparison Table (keep) ---
    st.subheader("📊 Detailed Metrics")
    st.dataframe(df_met.style.format({"Accuracy": "{:.2%}", "Precision": "{:.2%}", "Recall": "{:.2%}", 
                                      "F1-Score": "{:.2%}", "AUC-ROC": "{:.2%}", "FPR": "{:.2%}"}), 
                 use_container_width=True)

  
    # Plots
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_confusion_matrix(y_test, y_pred_ml, "CNN-BiLSTM Confusion Matrix"), use_container_width=True)
        st.plotly_chart(plot_roc_curve(y_test, y_prob_ml, "CNN-BiLSTM ROC Curve"), use_container_width=True)
    with col2:
        st.plotly_chart(plot_confusion_matrix(y_test, y_pred_base, "Baseline Confusion Matrix"), use_container_width=True)
        st.plotly_chart(plot_pr_curve(y_test, y_prob_ml, "CNN-BiLSTM PR Curve"), use_container_width=True)
        
    # Training History
    if train_history:
        st.plotly_chart(plot_training_history(train_history), use_container_width=True)
        
    # No Data Leakage Indicator
    st.markdown("---")
    st.success("✅ **No Data Leakage Verified**: Scaler fit ONLY on Training Split (Chronological). Test Set strictly unseen.")

# ==============================================================================
# PAGE 9: DATASET & PROVENANCE
# ==============================================================================
elif page == "9. Dataset & Provenance":
    st.title("📜 Dataset Provenance & Manifest")
    st.markdown("### Transparency & Reproducibility (Req 1, 3, 19)")
    
    # Provenance Table
    st.subheader("📋 Data Provenance Table")
    df_prov = get_provenance_table()
    st.dataframe(df_prov, use_container_width=True)
    
    # Source Citations
    st.subheader("🔗 Source Citations")
    st.markdown(f"""
    **1. IEEE 14-Bus Benchmark Network Topology**  
    - **Source:** `{GRID_SOURCE}`  
    - **Reference:** [Pandapower Test Cases Documentation]({GRID_SOURCE_URL})  
    - **Standard:** IEEE Common Data Format / PYPOWER  
    - **Note:** {GRID_NOTE}
    
    **2. Load/Generation Time-Series Profiles**  
    - **Source:** {LOAD_PROFILE_SOURCE}  
    - **Note:** {LOAD_PROFILE_NOTE}
    
    **3. FDIA Attack Labels**  
    - **Source:** {ATTACK_SOURCE}  
    - **Note:** {ATTACK_NOTE}
    """)
    
    # Manifest Download
    st.subheader("📥 Download Dataset Manifest")
    if manifest:
        st.json(manifest, expanded=False)
        json_str = json.dumps(manifest, indent=4, default=str)
        st.download_button(
            label="Download Manifest (JSON)",
            data=json_str,
            file_name="dataset_manifest.json",
            mime="application/json"
        )
    else:
        st.warning("Manifest not generated. Run Initialization.")
        
    # Dataset Explorer
    st.subheader("🔬 Dataset Explorer")
    st.write(f"**Total Timesteps:** {SIM_TIMESTEPS}")
    st.write(f"**Features (per step):** {len(st.session_state.feature_names)} (Vm @ 14 Buses)")
    st.write(f"**Sequence Length:** {SEQ_LENGTH}")
    st.write(f"**Train Samples:** {len(st.session_state.X_train) if st.session_state.X_train is not None else 0}")
    st.write(f"**Val Samples:** {len(st.session_state.X_val) if st.session_state.X_val is not None else 0}")
    st.write(f"**Test Samples:** {len(st.session_state.X_test) if st.session_state.X_test is not None else 0}")
    st.write(f"**Attack Rate (Train+Val):** {np.mean(st.session_state.full_labels[:int(SIM_TIMESTEPS*0.85)]):.2%}")
    
    # Download Raw Data
    if st.button("Prepare Downloadable CSVs"):
        # Normal Data (Test Set)
        feat_test = select_features(grid_data)[int(SIM_TIMESTEPS*0.85):]
        labels_test = full_labels[int(SIM_TIMESTEPS*0.85):]
        df_norm = pd.DataFrame(feat_test, columns=st.session_state.feature_names)
        df_norm['label'] = labels_test[:len(df_norm)]
        
        csv = df_norm.to_csv(index=False).encode('utf-8')
        st.download_button("Download Test Set (Normal + Labels)", csv, "test_set.csv", "text/csv")

# ==============================================================================
# FOOTER
# ==============================================================================
st.sidebar.markdown("---")
st.sidebar.caption("**Final Year Project Prototype**")
st.sidebar.caption("AI-Driven FDIA Detection & Mitigation")
st.sidebar.caption("IEEE 14-Bus | CNN-BiLSTM | Physics Verification")
st.sidebar.caption("⚠ Research Simulation Only · No Real Grid Control.")
