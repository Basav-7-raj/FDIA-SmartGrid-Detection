"""
Main Streamlit Dashboard
AI-Driven FDIA Detection & Mitigation in Smart Grids

Pipeline:
IEEE 14-Bus Grid
        ->
Grid Simulation
        ->
RTU Telemetry
        ->
FDIA Attack Simulator
        ->
Modified Telemetry
        ->
Feature Extraction
        ->
Scaling
        ->
Sequence Creation
        ->
CNN-BiLSTM + Baseline
        ->
Physics Verification
        ->
Decision Fusion
        ->
Mitigation

All UI emojis have been removed.
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import time
import json
import os
import sys

from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------------------------
# Path Setup
# ------------------------------------------------------------------------------

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# ------------------------------------------------------------------------------
# Project Imports
# ------------------------------------------------------------------------------

from src.system_overview import render_system_overview

from src.config import (
    RANDOM_SEED,
    SIM_TIMESTEPS,
    SEQ_LENGTH,
    GRID_NAME,
    GRID_NOTE,
    GRID_SOURCE,
    GRID_SOURCE_URL,
    LOAD_PROFILE_SOURCE,
    LOAD_PROFILE_NOTE,
    ATTACK_SOURCE,
    ATTACK_NOTE,
    PHYSICS_VER_NOTE,
    MITIGATION_NOTE,
    DATA_DIR,
    MODEL_DIR,
    MANIFEST_PATH,
    TRAIN_RATIO,
    VAL_RATIO,
)

from src.grid_simulation import GridSimulator
from src.telemetry import RTUSimulator, TelemetryPacket
from src.attack_simulator import AttackSimulator
from src.detector import (
    BaselineDetector,
    CNNBilateralLSTMDetector,
    evaluate_detector,
)
from src.physics_verification import PhysicsVerifier
from src.mitigation import MitigationEngine

from src.evaluation import (
    plot_confusion_matrix,
    plot_roc_curve,
    plot_pr_curve,
    plot_training_history,
    create_metrics_table,
)

from src.provenance import (
    get_provenance_table,
    generate_manifest,
    save_manifest,
)

# ------------------------------------------------------------------------------
# Page Configuration
# ------------------------------------------------------------------------------

st.set_page_config(
    page_title="FDIA Detection & Mitigation System",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------------------
# Session State
# ------------------------------------------------------------------------------

def init_session_state():

    defaults = {
        "grid_sim": None,
        "grid_data": None,
        "topology": None,
        "rtu_sim": None,
        "attack_sim": None,

        "physics_verifier": None,
        "mitigation_engine": None,

        "baseline_detector": None,
        "ml_detector": None,

        "scaler": None,
        "feature_names": None,
        "model_features": None,

        "X_train": None,
        "y_train": None,
        "X_val": None,
        "y_val": None,
        "X_test": None,
        "y_test": None,

        "train_history": None,
        "manifest": None,

        "live_step": 0,
        "live_running": False,

        "attack_active": False,
        "attack_params": {},

        "last_packets": [],
        "last_ai_decision": {},
        "last_physics_decision": {},
        "last_mitigation": [],

        "final_decision": False,

        "full_labels": None,
        "attack_type_labels": None,
    }

    for key, value in defaults.items():

        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()

# ------------------------------------------------------------------------------
# Feature Helpers
# ------------------------------------------------------------------------------

def packets_to_feature_row(packets):
    """
    Convert one complete telemetry timestep into one ML feature vector.

    Features:
        14 Vm values
        14 Va values
        14 P values
        14 Q values

    Total for IEEE 14-bus:
        56 features
    """

    vm = np.array(
        [packet.vm_pu for packet in packets],
        dtype=np.float32
    )

    va = np.array(
        [packet.va_deg for packet in packets],
        dtype=np.float32
    )

    p = np.array(
        [packet.p_mw for packet in packets],
        dtype=np.float32
    )

    q = np.array(
        [packet.q_mvar for packet in packets],
        dtype=np.float32
    )

    return np.concatenate(
        [vm, va, p, q]
    ).astype(np.float32)


def create_feature_names(n_buses):
    """
    Create feature names corresponding to packets_to_feature_row().
    """

    return (
        [f"Vm_Bus_{i}" for i in range(n_buses)]
        +
        [f"Va_Bus_{i}" for i in range(n_buses)]
        +
        [f"P_Bus_{i}" for i in range(n_buses)]
        +
        [f"Q_Bus_{i}" for i in range(n_buses)]
    )


def create_sequences_local(
    data,
    labels,
    seq_length
):
    """
    Creates sequences where the LAST timestep of the sequence
    is also the label timestep.

    Shape:
        X -> (samples, seq_length, features)
        y -> (samples,)
    """

    X = []
    y = []

    if len(data) < seq_length:
        return (
            np.empty(
                (0, seq_length, data.shape[1]),
                dtype=np.float32
            ),
            np.empty((0,), dtype=np.int32)
        )

    for end in range(seq_length - 1, len(data)):

        start = end - seq_length + 1

        X.append(
            data[start:end + 1]
        )

        y.append(
            labels[end]
        )

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.int32)
    )


def build_model_dataset(
    feature_matrix,
    labels
):
    """
    Chronological train/validation/test split.

    Scaling is fitted ONLY on training data.

    No random shuffle.
    """

    n = len(feature_matrix)

    train_end = int(
        n * TRAIN_RATIO
    )

    val_end = train_end + int(
        n * VAL_RATIO
    )

    raw_train = feature_matrix[:train_end]
    raw_val = feature_matrix[train_end:val_end]
    raw_test = feature_matrix[val_end:]

    y_train_raw = labels[:train_end]
    y_val_raw = labels[train_end:val_end]
    y_test_raw = labels[val_end:]

    scaler = StandardScaler()

    scaler.fit(
        raw_train
    )

    train_scaled = scaler.transform(
        raw_train
    ).astype(np.float32)

    val_scaled = scaler.transform(
        raw_val
    ).astype(np.float32)

    test_scaled = scaler.transform(
        raw_test
    ).astype(np.float32)

    X_train, y_train = create_sequences_local(
        train_scaled,
        y_train_raw,
        SEQ_LENGTH
    )

    X_val, y_val = create_sequences_local(
        val_scaled,
        y_val_raw,
        SEQ_LENGTH
    )

    X_test, y_test = create_sequences_local(
        test_scaled,
        y_test_raw,
        SEQ_LENGTH
    )

    return (
        (X_train, y_train),
        (X_val, y_val),
        (X_test, y_test),
        scaler,
    )


# ------------------------------------------------------------------------------
# Generate Live Attack Modifications
# ------------------------------------------------------------------------------

def get_attack_modifications(
    t,
    attack_sim,
    attack_active,
    attack_params
):

    if not attack_active:
        return {}

    if not attack_params:
        return {}

    params = attack_params

    return attack_sim.generate_attack_scenario(
        t=t,
        attack_type=params["type"],
        target_bus=params["bus"],
        magnitude=params["mag"],
        duration=params["dur"],
        start_t=params["start"],
    )


# ------------------------------------------------------------------------------
# Generate Packets For Any Timestep
# ------------------------------------------------------------------------------

def generate_live_packets(
    t,
    rtu_sim,
    attack_sim,
    attack_active,
    attack_params
):

    modifications = get_attack_modifications(
        t=t,
        attack_sim=attack_sim,
        attack_active=attack_active,
        attack_params=attack_params,
    )

    packets = rtu_sim.generate_packets_for_timestep(
        t,
        modifications
    )

    return packets


# ------------------------------------------------------------------------------
# Build Live AI Sequence
# ------------------------------------------------------------------------------

def get_live_feature_sequence(
    t,
    seq_length,
    rtu_sim,
    attack_sim,
    attack_active,
    attack_params
):
    """
    Builds the exact same type of feature sequence used by training.

    IMPORTANT:
    The active attack is applied before feature extraction.

    Therefore:

        Attack
           ->
        Telemetry
           ->
        Features
           ->
        Scaler
           ->
        CNN-BiLSTM
    """

    if t < seq_length - 1:
        return None

    rows = []

    start = t - seq_length + 1

    for step in range(
        start,
        t + 1
    ):

        packets = generate_live_packets(
            t=step,
            rtu_sim=rtu_sim,
            attack_sim=attack_sim,
            attack_active=attack_active,
            attack_params=attack_params,
        )

        row = packets_to_feature_row(
            packets
        )

        rows.append(row)

    return np.asarray(
        rows,
        dtype=np.float32
    )


# ------------------------------------------------------------------------------
# Offline Pipeline
# ------------------------------------------------------------------------------

@st.cache_resource(
    show_spinner="Running offline pipeline..."
)
def run_offline_pipeline():

    # --------------------------------------------------------------------------
    # 1. Grid Simulation
    # --------------------------------------------------------------------------

    grid_sim = GridSimulator()

    grid_data = grid_sim.run_simulation()

    topology = grid_sim.get_topology_info()

    # --------------------------------------------------------------------------
    # 2. RTU + Attack Simulator
    # --------------------------------------------------------------------------

    rtu_sim = RTUSimulator(
        grid_data,
        grid_sim.net
    )

    attack_sim = AttackSimulator(
        grid_data,
        grid_sim.net
    )

    # --------------------------------------------------------------------------
    # 3. Generate Clean Feature Matrix
    # --------------------------------------------------------------------------

    n_total = SIM_TIMESTEPS
    n_buses = topology["n_buses"]

    feature_names = create_feature_names(
        n_buses
    )

    # --------------------------------------------------------------------------
    # 4. Generate Attack-Injected Historical Dataset
    # --------------------------------------------------------------------------

    feature_rows = []

    full_labels = np.zeros(
        n_total,
        dtype=np.int32
    )

    attack_type_labels = np.zeros(
        n_total,
        dtype=np.int32
    )

    attack_counts = {
        1: 0,
        2: 0,
        3: 0,
        4: 0,
    }

    # Reproducible random generator
    rng = np.random.default_rng(
        RANDOM_SEED
    )

    for t in range(n_total):

        attack_modifications = {}

        # Generate attacks across the complete timeline.
        # Test attacks remain unseen by the model because they are
        # separated chronologically before training.
        if rng.random() < 0.05:

            attack_type = int(
                rng.choice(
                    [1, 2, 3, 4]
                )
            )

            target_bus = int(
                rng.integers(
                    0,
                    attack_sim.n_buses
                )
            )

            magnitude = 0.20

            duration = 10

            attack_modifications = (
                attack_sim.generate_attack_scenario(
                    t=t,
                    attack_type=attack_type,
                    target_bus=target_bus,
                    magnitude=magnitude,
                    duration=duration,
                    start_t=t,
                )
            )

            if attack_modifications:

                full_labels[t] = 1

                attack_type_labels[t] = (
                    attack_type
                )

                attack_counts[
                    attack_type
                ] += 1

        # Generate telemetry AFTER attack injection.
        packets = rtu_sim.generate_packets_for_timestep(
            t,
            attack_modifications
        )

        row = packets_to_feature_row(
            packets
        )

        feature_rows.append(
            row
        )

    feature_matrix = np.asarray(
        feature_rows,
        dtype=np.float32
    )

    # --------------------------------------------------------------------------
    # 5. Preprocessing
    # --------------------------------------------------------------------------

    (
        train_data,
        val_data,
        test_data,
        scaler,
    ) = build_model_dataset(
        feature_matrix,
        full_labels
    )

    (
        X_train,
        y_train
    ) = train_data

    (
        X_val,
        y_val
    ) = val_data

    (
        X_test,
        y_test
    ) = test_data

    # --------------------------------------------------------------------------
    # 6. Baseline Detector
    # --------------------------------------------------------------------------

    baseline = BaselineDetector()

    baseline.fit(
        X_train
    )

    # --------------------------------------------------------------------------
    # 7. CNN-BiLSTM
    # --------------------------------------------------------------------------

    input_shape = (
        SEQ_LENGTH,
        X_train.shape[2]
    )

    ml_detector = CNNBilateralLSTMDetector(
        input_shape
    )

    # Class weights
    n_pos = int(
        np.sum(y_train)
    )

    n_neg = int(
        len(y_train) - n_pos
    )

    if n_pos > 0:

        positive_weight = (
            n_neg / n_pos
        )

    else:

        positive_weight = 1.0

    class_weight = {
        0: 1.0,
        1: positive_weight,
    }

    # --------------------------------------------------------------------------
    # 8. Train Model
    # --------------------------------------------------------------------------

    history = ml_detector.train(
        X_train,
        y_train,
        X_val,
        y_val,
        class_weight=class_weight,
    )

    ml_detector.save()

    # --------------------------------------------------------------------------
    # 9. Physics + Mitigation
    # --------------------------------------------------------------------------

    physics_verifier = PhysicsVerifier(
        grid_sim.net
    )

    mitigation_engine = MitigationEngine(
        physics_verifier
    )

    # --------------------------------------------------------------------------
    # 10. Manifest
    # --------------------------------------------------------------------------

    manifest = generate_manifest(
        len(X_train),
        len(X_val),
        len(X_test),
        X_train.shape[2],
        attack_counts,
        {
            "mean": scaler.mean_,
            "scale": scaler.scale_,
        },
        {
            "cnn_filters": 64,
            "lstm_units": 64,
            "seq_len": SEQ_LENGTH,
            "features": feature_names,
        },
    )

    save_manifest(
        manifest
    )

    # --------------------------------------------------------------------------
    # Return
    # --------------------------------------------------------------------------

    return {
        "grid_sim": grid_sim,
        "grid_data": grid_data,
        "topology": topology,

        "rtu_sim": rtu_sim,
        "attack_sim": attack_sim,

        "physics_verifier": physics_verifier,
        "mitigation_engine": mitigation_engine,

        "baseline_detector": baseline,
        "ml_detector": ml_detector,

        "scaler": scaler,
        "feature_names": feature_names,
        "model_features": feature_matrix,

        "X_train": X_train,
        "y_train": y_train,

        "X_val": X_val,
        "y_val": y_val,

        "X_test": X_test,
        "y_test": y_test,

        "train_history": history,
        "manifest": manifest,

        "full_labels": full_labels,
        "attack_type_labels": attack_type_labels,
    }


# ------------------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------------------

st.sidebar.title(
    "FDIA Defense System"
)

st.sidebar.caption(
    "Final Year Project Prototype"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "1. System Overview",
        "2. Live Grid",
        "3. Telemetry Monitor",
        "4. Attack Simulator",
        "5. AI Detection",
        "6. Physics Verification",
        "7. Mitigation & Response",
        "8. Evaluation",
        "9. Dataset & Provenance",
    ],
)

# ------------------------------------------------------------------------------
# Initialize / Retrain
# ------------------------------------------------------------------------------

if st.sidebar.button(
    "Initialize / Retrain System"
):

    # Clear previous cached pipeline so a new model is trained.
    run_offline_pipeline.clear()

    with st.spinner(
        "Executing offline pipeline..."
    ):

        results = run_offline_pipeline()

        for key, value in results.items():

            st.session_state[key] = value

        st.session_state.live_step = 0
        st.session_state.live_running = False
        st.session_state.attack_active = False
        st.session_state.attack_params = {}
        st.session_state.last_packets = []
        st.session_state.last_ai_decision = {}
        st.session_state.last_physics_decision = {}
        st.session_state.final_decision = False

    st.success(
        "Offline pipeline complete. Model trained."
    )

    st.rerun()


# ------------------------------------------------------------------------------
# Stop if System Not Initialized
# ------------------------------------------------------------------------------

if st.session_state.grid_sim is None:

    st.sidebar.warning(
        "System not initialized. Click Initialize / Retrain System."
    )

    st.stop()


# ------------------------------------------------------------------------------
# Aliases
# ------------------------------------------------------------------------------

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

X_test = st.session_state.X_test
y_test = st.session_state.y_test

train_history = st.session_state.train_history
manifest = st.session_state.manifest

full_labels = st.session_state.full_labels


# ==============================================================================
# PAGE 1: SYSTEM OVERVIEW
# ==============================================================================

if page == "1. System Overview":

    render_system_overview()

    st.title(
        "AI-Driven FDIA Detection & Mitigation in Smart Grids"
    )

    st.subheader(
        "IEEE 14-Bus Benchmark | CNN-BiLSTM + Physics Verification"
    )

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Grid Model",
        GRID_NAME
    )

    col2.metric(
        "Buses / Lines / Gens",
        f"{topology['n_buses']} / "
        f"{topology['n_lines']} / "
        f"{topology['n_gens']}"
    )

    col3.metric(
        "Data Provenance",
        "Benchmark / Simulation / Synthetic"
    )

    st.markdown(
        f"**Provenance Notice:** {GRID_NOTE}"
    )

    st.markdown(
        f"**Source:** [{GRID_SOURCE}]({GRID_SOURCE_URL})"
    )

    st.markdown(
        "### System Architecture"
    )

    arch = """
POWER GRID (IEEE 14-Bus)
        |
        v
PT / CT / PMU MEASUREMENTS
        |
        v
RTU TELEMETRY
        |
        v
COMMUNICATION CHANNEL
(Simulated IEC 61850 Metadata)
        |
        v
SCADA / CONTROL ROOM
        |
        v
FDIA ATTACK INJECTION
        |
        v
MODIFIED TELEMETRY
        |
        v
AI DETECTION ENGINE
(CNN-BiLSTM + Baseline)
        |
        v
PHYSICS VERIFICATION
(AC Power Flow Residuals)
        |
        v
DECISION FUSION
        |
        v
MITIGATION / RESPONSE
        |
        v
TRUSTED STATE / OPERATOR ALERT
"""

    st.code(
        arch,
        language="text"
    )

    st.markdown(
        "### Model Status"
    )

    if train_history:

        st.success(
            "CNN-BiLSTM trained and saved"
        )

        st.write(
            f"Epochs Run: "
            f"{len(train_history.history['loss'])}"
        )

        st.write(
            f"Final Validation Loss: "
            f"{train_history.history['val_loss'][-1]:.4f}"
        )

        st.write(
            f"Final Validation Accuracy: "
            f"{train_history.history['val_accuracy'][-1]:.4f}"
        )

    else:

        st.warning(
            "Model not trained yet."
        )

    st.markdown(
        "### Reproducibility Configuration"
    )

    st.json(
        {
            "Random Seed": RANDOM_SEED,
            "Simulation Timesteps": SIM_TIMESTEPS,
            "Sequence Length": SEQ_LENGTH,
            "Train/Validation/Test": "70/15/15 Chronological",
            "Scaler": "StandardScaler fitted only on training data",
            "Model Features": len(
                st.session_state.feature_names
            ),
            "Physics Verification": PHYSICS_VER_NOTE,
            "Mitigation": MITIGATION_NOTE,
        }
    )


# ==============================================================================
# PAGE 2: LIVE GRID
# ==============================================================================

elif page == "2. Live Grid":

    st.title(
        "Live Grid Topology (IEEE 14-Bus)"
    )

    st.caption(
        "Network diagram with simulation voltage and loading status."
    )

    t = st.slider(
        "Simulation Timestep",
        0,
        SIM_TIMESTEPS - 1,
        st.session_state.live_step,
    )

    st.session_state.live_step = t

    vm = grid_data["vm_pu"][t]
    va = grid_data["va_deg"][t]
    loading = grid_data["line_loading"][t]

    import networkx as nx

    G = nx.Graph()

    for i, bus in enumerate(
        topology["bus_names"]
    ):

        G.add_node(
            i,
            name=bus,
            vm=vm[i],
            va=va[i],
        )

    for idx, (
        f,
        t_bus
    ) in enumerate(
        zip(
            topology["line_from"],
            topology["line_to"]
        )
    ):

        G.add_edge(
            f,
            t_bus,
            loading=loading[idx],
            line_idx=idx,
        )

    pos = nx.spring_layout(
        G,
        seed=42,
        k=2,
    )

    node_x = []
    node_y = []
    node_text = []
    node_color = []

    for node in G.nodes():

        x, y = pos[node]

        node_x.append(x)
        node_y.append(y)

        v = G.nodes[node]["vm"]
        a = G.nodes[node]["va"]

        node_text.append(
            f"Bus {node}"
            f"<br>Vm: {v:.4f} pu"
            f"<br>Va: {a:.2f}°"
        )

        node_color.append(v)

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=[
            f"Bus {n}"
            for n in G.nodes()
        ],
        textposition="top center",
        hovertext=node_text,
        hoverinfo="text",
        marker=dict(
            size=25,
            color=node_color,
            colorscale="RdYlGn",
            cmin=0.9,
            cmax=1.1,
            colorbar=dict(
                title="Vm (pu)"
            ),
            showscale=True,
        ),
    )

    edge_x = []
    edge_y = []

    for edge in G.edges():

        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]

        edge_x.extend(
            [x0, x1, None]
        )

        edge_y.extend(
            [y0, y1, None]
        )

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        line=dict(
            width=2,
            color="gray"
        ),
        hoverinfo="none",
        showlegend=False,
    )

    fig = go.Figure(
        data=[
            edge_trace,
            node_trace
        ],
        layout=go.Layout(
            title=f"Grid Topology @ t={t}",
            showlegend=False,
            hovermode="closest",
            margin=dict(
                b=0,
                l=0,
                r=0,
                t=40,
            ),
            xaxis=dict(
                showgrid=False,
                zeroline=False,
                showticklabels=False,
            ),
            yaxis=dict(
                showgrid=False,
                zeroline=False,
                showticklabels=False,
            ),
            height=600,
        ),
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    df_bus = pd.DataFrame(
        {
            "Bus": topology["bus_names"],
            "Vm (pu)": vm,
            "Va (deg)": va,
        }
    )

    st.dataframe(
        df_bus.style.format(
            {
                "Vm (pu)": "{:.4f}",
                "Va (deg)": "{:.4f}",
            }
        ),
        use_container_width=True,
    )


# ==============================================================================
# PAGE 3: TELEMETRY MONITOR
# ==============================================================================

elif page == "3. Telemetry Monitor":

    st.title(
        "Telemetry Packet Stream"
    )

    st.caption(
        "RTU -> Packet -> Network -> SCADA"
    )

    t = st.session_state.live_step

    packets = generate_live_packets(
        t=t,
        rtu_sim=rtu_sim,
        attack_sim=attack_sim,
        attack_active=st.session_state.attack_active,
        attack_params=st.session_state.attack_params,
    )

    st.session_state.last_packets = packets

    df_pkts = rtu_sim.packets_to_dataframe(
        packets
    )

    def color_status(val):

        if val == "COMPROMISED":
            return "background-color: #ffcccc"

        if val == "QUARANTINED":
            return "background-color: #fff3cd"

        return "background-color: #ccffcc"

    st.dataframe(
        df_pkts.style.applymap(
            color_status,
            subset=["integrity_status"]
        ),
        use_container_width=True,
        height=400,
    )

    compromised = int(
        (
            df_pkts["integrity_status"]
            == "COMPROMISED"
        ).sum()
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Current Timestep",
        t
    )

    col2.metric(
        "Total Packets",
        len(df_pkts)
    )

    col3.metric(
        "Compromised Packets",
        compromised
    )

    st.markdown(
        "### Packet Inspector"
    )

    sel_bus = st.selectbox(
        "Select Bus",
        df_pkts["bus_id"].unique()
    )

    pkt = df_pkts[
        df_pkts["bus_id"] == sel_bus
    ].iloc[0]

    st.json(
        pkt.to_dict()
    )


# ==============================================================================
# PAGE 4: ATTACK SIMULATOR
# ==============================================================================

elif page == "4. Attack Simulator":

    st.title(
        "FDIA Attack Simulator"
    )

    st.markdown(
        f"**Provenance:** {ATTACK_NOTE}"
    )

    st.markdown("---")

    col1, col2 = st.columns(
        [1, 2]
    )

    with col1:

        st.subheader(
            "Launch Attack"
        )

        atk_type = st.selectbox(
            "Attack Type",
            options=[
                1,
                2,
                3,
                4
            ],
            format_func=lambda x:
                attack_sim.ATTACK_TYPES[x],
        )

        # Bus 0 is the external-grid/slack bus and is not a
# suitable target for P-injection manipulation.
        valid_target_buses = list(range(1, topology["n_buses"]))

        target_bus = st.selectbox(
        "Target Bus",
            valid_target_buses,
            format_func=lambda x:
                f"Bus {x} "
                f"({topology['bus_names'][x]})",
            )


        magnitude = st.slider(
            "Magnitude (Fraction)",
            0.05,
            0.5,
            0.2,
            0.05,
        )

        duration = st.slider(
            "Duration (Timesteps)",
            5,
            50,
            10,
        )

        start_t = st.number_input(
            "Start Timestep",
            0,
            SIM_TIMESTEPS - 1,
            st.session_state.live_step,
        )

        if st.button(
            "Activate Attack on Live Stream",
            type="primary",
        ):

            st.session_state.attack_active = True

            st.session_state.attack_params = {
                "type": atk_type,
                "bus": target_bus,
                "mag": magnitude,
                "dur": duration,
                "start": int(start_t),
            }

            st.session_state.last_ai_decision = {}
            st.session_state.last_physics_decision = {}
            st.session_state.final_decision = False

            st.success(
                f"Attack activated on Bus {target_bus} "
                f"from timestep {start_t} "
                f"for {duration} steps."
            )

            st.rerun()

        if st.button(
            "Deactivate Attack"
        ):

            st.session_state.attack_active = False
            st.session_state.attack_params = {}

            st.session_state.last_ai_decision = {}
            st.session_state.last_physics_decision = {}
            st.session_state.final_decision = False

            st.warning(
                "Attack deactivated."
            )

            st.rerun()

        if st.session_state.attack_active:

            params = st.session_state.attack_params

            current_t = st.session_state.live_step

            if current_t < params["start"]:

                status = (
                    f"SCHEDULED "
                    f"(starts at t={params['start']})"
                )

            elif current_t < (
                params["start"]
                + params["dur"]
            ):

                status = "ACTIVE"

            else:

                status = "COMPLETED"

        else:

            status = "INACTIVE"

        st.info(
            f"Current Status: {status}"
        )

    with col2:

        st.subheader(
            "Attack Visualization"
        )

        t = st.session_state.live_step

        if (
            st.session_state.attack_active
            and st.session_state.attack_params
        ):

            params = st.session_state.attack_params

            mods = attack_sim.generate_attack_scenario(
                t=t,
                attack_type=params["type"],
                target_bus=params["bus"],
                magnitude=params["mag"],
                duration=params["dur"],
                start_t=params["start"],
            )

            if mods:

                progress = (
                    (t - params["start"])
                    / params["dur"]
                    * 100
                )

                progress = max(
                    0,
                    min(
                        progress,
                        100
                    )
                )

                st.write(
                    f"Timestep {t} | "
                    f"Attack Progress: "
                    f"{progress:.0f}%"
                )

                for bus, mod in mods.items():

                    orig_vm = (
                        grid_data["vm_pu"][
                            t,
                            bus
                        ]
                    )

                    orig_p = (
                        rtu_sim.bus_p_inj[
                            t,
                            bus
                        ]
                    )

                    new_vm = mod.get(
                        "vm_pu",
                        orig_vm
                    )

                    new_p = mod.get(
                        "p_mw",
                        orig_p
                    )

                    c1, c2, c3 = st.columns(3)

                    c1.metric(
                        f"Bus {bus} - Vm",
                        f"{new_vm:.4f}",
                        delta=f"{new_vm - orig_vm:.4f}",
                        delta_color="inverse",
                    )

                    c2.metric(
                        f"Bus {bus} - P Inj",
                        f"{new_p:.2f}",
                        delta=f"{new_p - orig_p:.2f}",
                        delta_color="inverse",
                    )

                    c3.write(
                        f"Type: {mod['type']}"
                    )

            else:

                st.write(
                    "Attack is not active at the current timestep."
                )

        else:

            st.write(
                "No active attack."
            )


# ==============================================================================
# PAGE 5: AI DETECTION
# ==============================================================================

elif page == "5. AI Detection":

    st.title(
        "AI Detection Engine"
    )

    st.caption(
        "CNN-BiLSTM vs Baseline (Z-Score) | "
        "Live Inference on Telemetry"
    )

    t = st.session_state.live_step

    if t >= SEQ_LENGTH - 1:

        # ----------------------------------------------------------------------
        # CRITICAL FIX:
        #
        # The AI now receives telemetry AFTER the attack has been applied.
        #
        # Old flow:
        # Grid Data -> AI
        #
        # New flow:
        # Grid -> RTU -> Attack -> Telemetry -> Features -> AI
        # ----------------------------------------------------------------------

        seq = get_live_feature_sequence(
            t=t,
            seq_length=SEQ_LENGTH,
            rtu_sim=rtu_sim,
            attack_sim=attack_sim,
            attack_active=st.session_state.attack_active,
            attack_params=st.session_state.attack_params,
        )

        if seq is None:

            st.warning(
                "Waiting for enough telemetry history."
            )

            st.stop()

        # ----------------------------------------------------------------------
        # Scale using ONLY the training-fitted scaler
        # ----------------------------------------------------------------------

        seq_scaled = scaler.transform(
            seq
        ).astype(
            np.float32
        )

        seq_scaled = seq_scaled.reshape(
            1,
            SEQ_LENGTH,
            -1
        )

        # ----------------------------------------------------------------------
        # Baseline
        # ----------------------------------------------------------------------

        base_prob = float(
            baseline_detector.predict_proba(
                seq_scaled
            )[0]
        )

        base_pred = int(
            baseline_detector.predict(
                seq_scaled
            )[0]
        )

        # ----------------------------------------------------------------------
        # CNN-BiLSTM
        # ----------------------------------------------------------------------

        ml_prob = float(
            ml_detector.predict_proba(
                seq_scaled
            )[0]
        )

        ml_pred = int(
            ml_detector.predict(
                seq_scaled
            )[0]
        )

        # ----------------------------------------------------------------------
        # LIVE GROUND TRUTH
        # ----------------------------------------------------------------------

        live_attack_active = False

        if (
            st.session_state.attack_active
            and st.session_state.attack_params
        ):

            params = st.session_state.attack_params

            live_attack_active = (
                params["start"]
                <= t
                <
                params["start"]
                + params["dur"]
            )

        gt = int(
            live_attack_active
        )

        # ----------------------------------------------------------------------
        # Display
        # ----------------------------------------------------------------------

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Ground Truth",
                "ATTACK"
                if gt
                else "NORMAL"
            )

        with col2:

            st.subheader(
                "Baseline (Z-Score)"
            )

            st.metric(
                "Probability",
                f"{base_prob:.2%}"
            )

            st.metric(
                "Prediction",
                "ATTACK"
                if base_pred
                else "NORMAL"
            )

            st.progress(
                min(
                    max(
                        base_prob,
                        0.0
                    ),
                    1.0
                )
            )

        with col3:

            st.subheader(
                "CNN-BiLSTM"
            )

            st.metric(
                "Probability",
                f"{ml_prob:.2%}"
            )

            st.metric(
                "Prediction",
                "ATTACK"
                if ml_pred
                else "NORMAL"
            )

            st.progress(
                min(
                    max(
                        ml_prob,
                        0.0
                    ),
                    1.0
                )
            )

        # ----------------------------------------------------------------------
        # Show Attack Telemetry Status
        # ----------------------------------------------------------------------

        st.markdown("---")

        if live_attack_active:

            st.warning(
                "Attack is currently modifying the telemetry stream."
            )

            params = st.session_state.attack_params

            st.write(
                f"Attack Type: "
                f"{attack_sim.ATTACK_TYPES[params['type']]}"
            )

            st.write(
                f"Target Bus: Bus {params['bus']}"
            )

        # ----------------------------------------------------------------------
        # AI Decision
        # ----------------------------------------------------------------------

        st.markdown("---")

        st.subheader(
            "AI Decision"
        )

        ai_attack = (
            ml_pred == 1
        )

        st.session_state.last_ai_decision = {
            "is_attack": bool(
                ai_attack
            ),
            "probability": float(
                ml_prob
            ),
            "baseline_prob": float(
                base_prob
            ),
            "timestamp": t,
            "ground_truth": gt,
        }

        if ai_attack:

            st.error(
                "AI DECISION: FDIA DETECTED"
            )

            st.write(
                f"Confidence: {ml_prob:.2%} | "
                f"Sequence ending at timestep {t}"
            )

        else:

            st.success(
                "AI DECISION: NORMAL OPERATION"
            )

            st.write(
                f"Model confidence for attack: "
                f"{ml_prob:.2%}"
            )

    else:

        st.warning(
            f"Waiting for sequence buffer. "
            f"Need {SEQ_LENGTH} timesteps. "
            f"Current timestep: {t}"
        )


# ==============================================================================
# PAGE 6: PHYSICS VERIFICATION
# ==============================================================================

elif page == "6. Physics Verification":

    st.title(
        "Physics-Based Verification"
    )

    st.caption(
        f"Simplified AC Power Flow Consistency Check | "
        f"{PHYSICS_VER_NOTE}"
    )

    # Always generate packets for current timestep
    # so physics verification uses the same live attack state.

    t = st.session_state.live_step

    packets = generate_live_packets(
        t=t,
        rtu_sim=rtu_sim,
        attack_sim=attack_sim,
        attack_active=st.session_state.attack_active,
        attack_params=st.session_state.attack_params,
    )

    st.session_state.last_packets = packets

    ai_dec = (
        st.session_state.last_ai_decision
    )

    if st.button(
        "Run Physics Verification on Current Packets"
    ):

        with st.spinner(
            "Solving power flow with telemetry measurements..."
        ):

            phys_result = (
                physics_verifier.verify(
                    packets,
                    grid_sim.net,
                    grid_data,
                    t
                )
            )

            st.session_state.last_physics_decision = (
                phys_result
            )

    phys = (
        st.session_state.last_physics_decision
    )

    if phys:
        # ----------------------------------------------------------
        # Main residuals
        # ----------------------------------------------------------

        col1, col2 = st.columns(2)

        col1.metric(
            "Residual (Mismatch)",
            f"{phys['residual']:.6f}"
        )

        col2.metric(
            "Threshold",
            f"{phys['threshold']:.6f}"
        )

        # ----------------------------------------------------------
        # Voltage residuals
        # ----------------------------------------------------------

        col1, col2 = st.columns(2)

        col1.metric(
            "VM Residual",
            f"{phys.get('vm_residual', 0):.6f} pu"
        )

        col2.metric(
            "VA Residual",
            f"{phys.get('va_residual', 0):.4f} deg"
        )

        # ----------------------------------------------------------
        # POWER residuals
        # ----------------------------------------------------------

        col1, col2 = st.columns(2)

        col1.metric(
            "P Residual",
            f"{phys.get('p_residual', 0):.4f} MW"
        )

        col2.metric(
            "Q Residual",
            f"{phys.get('q_residual', 0):.4f} MVAR"
        )

        if phys["verified"]:

            st.success(
                "PHYSICS VERIFICATION: PASS"
            )

            st.write(
                phys["details"]
            )

        else:

            st.error(
                "PHYSICS VERIFICATION: FAIL"
            )

            st.write(
                phys["details"]
            )

        # ----------------------------------------------------------------------
        # Final Decision Fusion
        # ----------------------------------------------------------------------

        st.markdown("---")

        st.subheader(
            "Final Decision Fusion"
        )

        ai_attack = (
            ai_dec.get(
                "is_attack",
                False
            )
        )

        phys_fail = (
            not phys["verified"]
        )

        if ai_attack and phys_fail:

            st.error(
                "FINAL: FDIA CONFIRMED "
                "(AI + Physics Agreement)"
            )

            final = True

        elif ai_attack and not phys_fail:

            st.warning(
                "FINAL: SUSPICIOUS "
                "(AI Alert, Physics Pass)"
            )

            final = False

        elif (
            not ai_attack
            and phys_fail
        ):

            st.warning(
                "FINAL: ANOMALY "
                "(Physics Fail, AI Normal)"
            )

            final = False

        else:

            st.success(
                "FINAL: SECURE "
                "(AI Normal, Physics Pass)"
            )

            final = False

        st.session_state.final_decision = final


# ==============================================================================
# PAGE 7: MITIGATION & RESPONSE
# ==============================================================================

elif page == "7. Mitigation & Response":

    st.title(
        "Mitigation & Automated Response"
    )

    st.caption(
        MITIGATION_NOTE
    )

    # Generate current packets
    t = st.session_state.live_step

    packets = generate_live_packets(
        t=t,
        rtu_sim=rtu_sim,
        attack_sim=attack_sim,
        attack_active=st.session_state.attack_active,
        attack_params=st.session_state.attack_params,
    )

    st.session_state.last_packets = packets

    if (
        "final_decision"
        not in st.session_state
        or not st.session_state.final_decision
    ):

        st.info(
            "No confirmed FDIA to mitigate. "
            "Run AI Detection and Physics Verification first."
        )

        st.stop()

    st.error(
        "FDIA CONFIRMED - INITIATING MITIGATION PROTOCOL"
    )

    # Find compromised packet
    compromised_packet = None

    for packet in packets:

        if packet.integrity_status == "COMPROMISED":

            compromised_packet = packet
            break

    if compromised_packet is None:

        compromised_packet = packets[0]

    steps = [
        (
            "Telemetry Received",
            "SCADA receives the packet stream."
        ),
        (
            "Attack Intercepted",
            "Attacker modifies telemetry measurements."
        ),
        (
            "SCADA Ingests Data",
            f"P = {compromised_packet.p_mw:.2f} MW"
        ),
        (
            "CNN-BiLSTM Analysis",
            f"Attack Probability: "
            f"{st.session_state.last_ai_decision.get('probability', 0):.2%}"
        ),
        (
            "Physics Verification",
            f"Residual: "
            f"{st.session_state.last_physics_decision.get('residual', 0):.6f}"
        ),
        (
            "Final Decision",
            "FDIA CONFIRMED"
        ),
        (
            "Measurement Quarantined",
            "Integrity Status -> QUARANTINED"
        ),
        (
            "Trusted Value Reconstruction",
            "Trusted state estimation output selected."
        ),
        (
            "Safe Value Injected",
            "Reconstructed trusted measurement selected."
        ),
        (
            "Operator Alert",
            "FDIA detected and mitigation initiated."
        ),
    ]

    for i, (
        title,
        desc
    ) in enumerate(steps):

        with st.expander(
            f"STEP {i + 1}: {title}",
            expanded=(i < 3)
        ):

            st.write(
                desc
            )

            if i == 6:

                st.code(
                    "packet.integrity_status = 'QUARANTINED'\n"
                    "packet.vm_pu = trusted_vm\n"
                    "packet.p_mw = trusted_p"
                )

            time.sleep(
                0.05
            )

    if st.button(
        "Execute Mitigation & Log Incident"
    ):

        ai_dec = (
            st.session_state.last_ai_decision
        )

        phys_dec = (
            st.session_state.last_physics_decision
        )

        results = mitigation_engine.respond(
            st.session_state.live_step,
            packets,
            ai_dec,
            phys_dec,
        )

        for result in results:

            st.success(
                result.alert_message
            )

            st.json(
                {
                    "Bus": result.bus_id,
                    "Action": result.action,
                    "Original": result.original_telemetry,
                    "Trusted": result.trusted_value,
                }
            )

    st.markdown("---")

    st.subheader(
        "Security Incident Log"
    )

    log = (
        mitigation_engine.get_incident_log()
    )

    if log:

        df_log = pd.DataFrame(
            [
                {
                    "Time": record.timestamp,
                    "Bus": record.bus_id,
                    "Action": record.action,
                    "Alert": record.alert_message,
                }
                for record in log
            ]
        )

        st.dataframe(
            df_log,
            use_container_width=True
        )

    else:

        st.write(
            "No incidents logged yet."
        )


# ==============================================================================
# PAGE 8: EVALUATION
# ==============================================================================

elif page == "8. Evaluation":

    st.title(
        "Model Evaluation"
    )

    st.caption(
        "Chronological unseen test set"
    )

    if (
        X_test is None
        or len(X_test) == 0
    ):

        st.warning(
            "Test set is empty. Re-run initialization."
        )

        st.stop()

    with st.spinner(
        "Running inference on test set..."
    ):

        y_prob_ml = (
            ml_detector.predict_proba(
                X_test
            )
        )

        y_pred_ml = (
            ml_detector.predict(
                X_test
            )
        )

        y_prob_base = (
            baseline_detector.predict_proba(
                X_test
            )
        )

        y_pred_base = (
            baseline_detector.predict(
                X_test
            )
        )

    met_ml = evaluate_detector(
        y_test,
        y_pred_ml,
        y_prob_ml,
        "CNN-BiLSTM"
    )

    met_base = evaluate_detector(
        y_test,
        y_pred_base,
        y_prob_base,
        "Baseline (Z-Score)"
    )

    # --------------------------------------------------------------------------
    # Comparison Table
    # --------------------------------------------------------------------------

    st.subheader(
        "Detection Performance Comparison"
    )

    df_compare = pd.DataFrame(
        [
            {
                "Model": "Residual Baseline (3σ)",
                "Accuracy": f"{met_base['Accuracy']:.4f}",
                "Precision": f"{met_base['Precision']:.4f}",
                "Recall": f"{met_base['Recall']:.4f}",
                "F1-Score": f"{met_base['F1-Score']:.4f}",
                "FPR": f"{met_base['FPR']:.4f}",
            },
            {
                "Model": "CNN+BiLSTM",
                "Accuracy": f"{met_ml['Accuracy']:.4f}",
                "Precision": f"{met_ml['Precision']:.4f}",
                "Recall": f"{met_ml['Recall']:.4f}",
                "F1-Score": f"{met_ml['F1-Score']:.4f}",
                "FPR": f"{met_ml['FPR']:.4f}",
            },
        ]
    )

    st.dataframe(
        df_compare,
        use_container_width=True,
        hide_index=True,
    )

    # --------------------------------------------------------------------------
    # Metrics Chart
    # --------------------------------------------------------------------------

    metrics_names = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "FPR",
    ]

    fig_comp = go.Figure()

    fig_comp.add_trace(
        go.Bar(
            name="Residual Baseline (3σ)",
            x=metrics_names,
            y=[
                met_base[m]
                for m in metrics_names
            ],
        )
    )

    fig_comp.add_trace(
        go.Bar(
            name="CNN+BiLSTM",
            x=metrics_names,
            y=[
                met_ml[m]
                for m in metrics_names
            ],
        )
    )

    fig_comp.update_layout(
        title="Detection Performance Comparison",
        xaxis_title="Metric",
        yaxis_title="Score",
        barmode="group",
        yaxis=dict(
            range=[
                0,
                1.05
            ]
        ),
        height=400,
    )

    st.plotly_chart(
        fig_comp,
        use_container_width=True
    )

    # --------------------------------------------------------------------------
    # Detailed Metrics
    # --------------------------------------------------------------------------

    st.subheader(
        "Detailed Metrics"
    )

    df_met = create_metrics_table(
        [
            met_ml,
            met_base
        ]
    )

    st.dataframe(
        df_met.style.format(
            {
                "Accuracy": "{:.2%}",
                "Precision": "{:.2%}",
                "Recall": "{:.2%}",
                "F1-Score": "{:.2%}",
                "AUC-ROC": "{:.2%}",
                "FPR": "{:.2%}",
            }
        ),
        use_container_width=True,
    )

    # --------------------------------------------------------------------------
    # Plots
    # --------------------------------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        st.plotly_chart(
            plot_confusion_matrix(
                y_test,
                y_pred_ml,
                "CNN-BiLSTM Confusion Matrix"
            ),
            use_container_width=True
        )

        st.plotly_chart(
            plot_roc_curve(
                y_test,
                y_prob_ml,
                "CNN-BiLSTM ROC Curve"
            ),
            use_container_width=True
        )

    with col2:

        st.plotly_chart(
            plot_confusion_matrix(
                y_test,
                y_pred_base,
                "Baseline Confusion Matrix"
            ),
            use_container_width=True
        )

        st.plotly_chart(
            plot_pr_curve(
                y_test,
                y_prob_ml,
                "CNN-BiLSTM PR Curve"
            ),
            use_container_width=True
        )

    # --------------------------------------------------------------------------
    # Training History
    # --------------------------------------------------------------------------

    if train_history:

        st.plotly_chart(
            plot_training_history(
                train_history
            ),
            use_container_width=True
        )

    st.markdown("---")

    st.success(
        "No Data Leakage: "
        "Scaler fitted only on chronological training data. "
        "Validation and test data were transformed using the "
        "training-fitted scaler."
    )


# ==============================================================================
# PAGE 9: DATASET & PROVENANCE
# ==============================================================================

elif page == "9. Dataset & Provenance":

    st.title(
        "Dataset Provenance & Manifest"
    )

    st.markdown(
        "### Transparency & Reproducibility"
    )

    # --------------------------------------------------------------------------
    # Provenance
    # --------------------------------------------------------------------------

    st.subheader(
        "Data Provenance Table"
    )

    df_prov = (
        get_provenance_table()
    )

    st.dataframe(
        df_prov,
        use_container_width=True
    )

    # --------------------------------------------------------------------------
    # Sources
    # --------------------------------------------------------------------------

    st.subheader(
        "Source Citations"
    )

    st.markdown(
        f"""
**1. IEEE 14-Bus Benchmark Network Topology**

- Source: `{GRID_SOURCE}`
- Reference: [Pandapower Test Cases Documentation]({GRID_SOURCE_URL})
- Standard: IEEE Common Data Format / PYPOWER
- Note: {GRID_NOTE}

**2. Load/Generation Time-Series Profiles**

- Source: {LOAD_PROFILE_SOURCE}
- Note: {LOAD_PROFILE_NOTE}

**3. FDIA Attack Labels**

- Source: {ATTACK_SOURCE}
- Note: {ATTACK_NOTE}
"""
    )

    # --------------------------------------------------------------------------
    # Manifest
    # --------------------------------------------------------------------------

    st.subheader(
        "Dataset Manifest"
    )

    if manifest:

        st.json(
            manifest,
            expanded=False
        )

        json_str = json.dumps(
            manifest,
            indent=4,
            default=str
        )

        st.download_button(
            label="Download Manifest (JSON)",
            data=json_str,
            file_name="dataset_manifest.json",
            mime="application/json",
        )

    else:

        st.warning(
            "Manifest not generated. Run initialization."
        )

    # --------------------------------------------------------------------------
    # Dataset Explorer
    # --------------------------------------------------------------------------

    st.subheader(
        "Dataset Explorer"
    )

    feature_count = len(
        st.session_state.feature_names
    )

    st.write(
        f"Total Timesteps: {SIM_TIMESTEPS}"
    )

    st.write(
        f"Features per timestep: {feature_count}"
    )

    st.write(
        f"Sequence Length: {SEQ_LENGTH}"
    )

    st.write(
        f"Train Samples: "
        f"{len(st.session_state.X_train)}"
    )

    st.write(
        f"Validation Samples: "
        f"{len(st.session_state.X_val)}"
    )

    st.write(
        f"Test Samples: "
        f"{len(st.session_state.X_test)}"
    )

    train_val_end = int(
        SIM_TIMESTEPS
        * (
            TRAIN_RATIO
            + VAL_RATIO
        )
    )

    attack_rate = np.mean(
        st.session_state.full_labels[
            :train_val_end
        ]
    )

    st.write(
        f"Attack Rate in Train + Validation: "
        f"{attack_rate:.2%}"
    )

    # --------------------------------------------------------------------------
    # Attack Type Distribution
    # --------------------------------------------------------------------------

    if (
        st.session_state.attack_type_labels
        is not None
    ):

        type_labels = (
            st.session_state.attack_type_labels
        )

        attack_distribution = pd.DataFrame(
            {
                "Attack Type": [
                    "Single-Bus Measurement Manipulation",
                    "Multi-Bus Coordinated Attack",
                    "Stealthy Correlated FDIA",
                    "Gradual Ramping Attack",
                ],
                "Count": [
                    int(
                        np.sum(
                            type_labels == 1
                        )
                    ),
                    int(
                        np.sum(
                            type_labels == 2
                        )
                    ),
                    int(
                        np.sum(
                            type_labels == 3
                        )
                    ),
                    int(
                        np.sum(
                            type_labels == 4
                        )
                    ),
                ],
            }
        )

        st.subheader(
            "Attack Distribution"
        )

        st.dataframe(
            attack_distribution,
            use_container_width=True,
            hide_index=True,
        )

    # --------------------------------------------------------------------------
    # Feature Information
    # --------------------------------------------------------------------------

    st.subheader(
        "Model Features"
    )

    feature_df = pd.DataFrame(
        {
            "Feature Index": range(
                len(
                    st.session_state.feature_names
                )
            ),
            "Feature": (
                st.session_state.feature_names
            ),
        }
    )

    st.dataframe(
        feature_df,
        use_container_width=True,
        hide_index=True,
    )

    # --------------------------------------------------------------------------
    # Download Dataset
    # --------------------------------------------------------------------------

    if st.button(
        "Prepare Downloadable CSV"
    ):

        model_features = (
            st.session_state.model_features
        )

        labels = (
            st.session_state.full_labels
        )

        df_dataset = pd.DataFrame(
            model_features,
            columns=(
                st.session_state.feature_names
            )
        )

        df_dataset["label"] = labels

        csv = (
            df_dataset
            .to_csv(
                index=False
            )
            .encode("utf-8")
        )

        st.download_button(
            "Download Complete Dataset",
            csv,
            "fdia_dataset.csv",
            "text/csv",
        )


# ==============================================================================
# FOOTER
# ==============================================================================

st.sidebar.markdown("---")

st.sidebar.caption(
    "Final Year Project Prototype"
)

st.sidebar.caption(
    "AI-Driven FDIA Detection & Mitigation"
)

st.sidebar.caption(
    "IEEE 14-Bus | CNN-BiLSTM | Physics Verification"
)

st.sidebar.caption(
    "Research Simulation Only - No Real Grid Control"
)