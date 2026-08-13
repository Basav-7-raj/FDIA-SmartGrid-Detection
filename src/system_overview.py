import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import pandapower as pp
import pandapower.networks as pn
from datetime import datetime


def get_grid_data():
    """
    Load IEEE 14-bus benchmark and run a power flow.
    This is a benchmark simulation, not live utility data.
    """

    net = pn.case14()
    pp.runpp(net)

    bus_vm = net.res_bus.vm_pu.to_numpy()
    bus_va = net.res_bus.va_degree.to_numpy()
    bus_p = net.res_bus.p_mw.to_numpy()
    bus_q = net.res_bus.q_mvar.to_numpy()

    return net, bus_vm, bus_va, bus_p, bus_q


def create_topology_figure(net):
    import networkx as nx

    fig = go.Figure()

    # -------------------------------------------------
    # Create graph from IEEE 14-bus network
    # -------------------------------------------------
    G = nx.Graph()

    for bus in net.bus.index:
        G.add_node(int(bus))

    for _, line in net.line.iterrows():
        from_bus = int(line.from_bus)
        to_bus = int(line.to_bus)
        G.add_edge(from_bus, to_bus)

    # Generate positions automatically
    pos = nx.spring_layout(
        G,
        seed=42,
        k=1.5
    )

    # -------------------------------------------------
    # Draw transmission lines
    # -------------------------------------------------
    for from_bus, to_bus in G.edges():

        x1, y1 = pos[from_bus]
        x2, y2 = pos[to_bus]

        fig.add_trace(
            go.Scatter(
                x=[x1, x2],
                y=[y1, y2],
                mode="lines",
                line=dict(width=2),
                hoverinfo="none",
                showlegend=False
            )
        )

    # -------------------------------------------------
    # Draw buses
    # -------------------------------------------------
    bus_x = []
    bus_y = []
    bus_text = []
    bus_labels = []

    for bus in net.bus.index:

        x, y = pos[int(bus)]

        bus_x.append(x)
        bus_y.append(y)

        voltage = float(net.res_bus.loc[bus, "vm_pu"])

        bus_labels.append(str(int(bus) + 1))

        bus_text.append(
            f"Bus {int(bus) + 1}<br>"
            f"Voltage: {voltage:.3f} pu"
        )

    fig.add_trace(
        go.Scatter(
            x=bus_x,
            y=bus_y,
            mode="markers+text",
            text=bus_labels,
            textposition="top center",
            marker=dict(
                size=22,
                line=dict(width=2)
            ),
            hovertext=bus_text,
            hoverinfo="text",
            name="Buses"
        )
    )

    # -------------------------------------------------
    # Layout
    # -------------------------------------------------
    fig.update_layout(
        title="IEEE 14-Bus Grid Topology",
        height=430,
        margin=dict(
            l=10,
            r=10,
            t=50,
            b=10
        ),
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False
        ),
        yaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False
        ),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False
    )

    return fig

def create_voltage_chart(bus_vm):
    buses = list(range(1, len(bus_vm) + 1))

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=buses,
            y=bus_vm,
            mode="lines+markers",
            name="Voltage",
            line=dict(width=3),
            marker=dict(size=7),
            hovertemplate=(
                "Bus %{x}<br>"
                "Voltage: %{y:.3f} pu"
                "<extra></extra>"
            )
        )
    )

    # Nominal voltage
    fig.add_hline(
        y=1.0,
        line_dash="dash",
        annotation_text="Nominal 1.00 pu"
    )

    # Lower limit
    fig.add_hline(
        y=0.95,
        line_dash="dot",
        annotation_text="Lower Limit"
    )

    # Upper limit
    fig.add_hline(
        y=1.05,
        line_dash="dot",
        annotation_text="Upper Limit"
    )

    fig.update_layout(
        title="Bus Voltage Profile",
        xaxis_title="Bus Number",
        yaxis_title="Voltage (pu)",
        yaxis=dict(range=[0.90, 1.10]),
        height=350,
        margin=dict(l=10, r=10, t=50, b=10)
    )

    return fig

def create_power_chart(bus_p, bus_q):

    buses = list(range(1, len(bus_p) + 1))

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=buses,
            y=bus_p,
            name="Active Power (MW)"
        )
    )

    fig.add_trace(
        go.Bar(
            x=buses,
            y=bus_q,
            name="Reactive Power (MVAr)"
        )
    )

    fig.update_layout(
        title="Bus Power Measurements",
        xaxis_title="Bus Number",
        yaxis_title="Power",
        barmode="group",
        height=350
    )

    return fig


def render_system_overview():

    st.title("🛡️ AI-Driven FDIA Detection & Mitigation in Smart Grids")

    st.subheader(
        "IEEE 14-Bus Benchmark | CNN-BiLSTM + Physics Verification"
    )

    st.caption(
        "Benchmark / simulated smart-grid environment — "
        "not live operational utility data"
    )

    # ==========================================
    # LOAD GRID
    # ==========================================

    try:

        net, bus_vm, bus_va, bus_p, bus_q = get_grid_data()

    except Exception as e:

        st.error(f"Grid simulation error: {e}")
        return

    # ==========================================
    # TOP INFORMATION CARDS
    # ==========================================

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric(
            "Total Buses",
            len(net.bus)
        )

    with c2:
        st.metric(
            "Transmission Lines",
            len(net.line)
        )

    with c3:
        st.metric(
            "Generators",
            len(net.gen) + len(net.ext_grid)
        )

    with c4:

        min_voltage = float(np.min(bus_vm))

        status = (
            "Normal"
            if 0.95 <= min_voltage <= 1.05
            else "Deviation"
        )

        st.metric(
            "Grid Status",
            status
        )

    st.divider()

    # ==========================================
    # GRID TOPOLOGY + REAL TIME METRICS
    # ==========================================

    left, right = st.columns([1.45, 1])

    with left:

        st.markdown("### ⚡ Grid Topology")

        topology_fig = create_topology_figure(net)

        st.plotly_chart(
            topology_fig,
            use_container_width=True
        )

    with right:

        st.markdown("### 📊 Real-Time Grid Metrics")

        avg_voltage = float(np.mean(bus_vm))

        total_p = float(np.sum(np.abs(bus_p)))
        total_q = float(np.sum(np.abs(bus_q)))

        st.metric(
            "Voltage (pu)",
            f"{avg_voltage:.3f}",
            f"Min {np.min(bus_vm):.3f}"
        )

        st.metric(
            "Active Power",
            f"{total_p:.2f} MW"
        )

        st.metric(
            "Reactive Power",
            f"{total_q:.2f} MVAr"
        )

        st.metric(
            "Last Updated",
            datetime.now().strftime("%H:%M:%S")
        )

    st.divider()

    # ==========================================
    # VOLTAGE PROFILE
    # ==========================================

    st.markdown("### 📈 Telemetry Trend — Voltage Magnitude")

    voltage_fig = create_voltage_chart(bus_vm)

    st.plotly_chart(
        voltage_fig,
        use_container_width=True
    )

    # ==========================================
    # POWER PROFILE
    # ==========================================

    st.markdown("### ⚡ Active & Reactive Power")

    power_fig = create_power_chart(
        bus_p,
        bus_q
    )

    st.plotly_chart(
        power_fig,
        use_container_width=True
    )

    # ==========================================
    # BUS TELEMETRY TABLE
    # ==========================================

    st.markdown("### 📡 Current Bus Telemetry")

    df = pd.DataFrame(
        {
            "Bus": np.arange(1, len(bus_vm) + 1),
            "Voltage (pu)": np.round(bus_vm, 4),
            "Angle (deg)": np.round(bus_va, 4),
            "Active Power (MW)": np.round(bus_p, 4),
            "Reactive Power (MVAr)": np.round(bus_q, 4)
        }
    )

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    # ==========================================
    # ALERT SUMMARY
    # ==========================================

    st.markdown("### 🚨 Alert Summary")

    abnormal_buses = []

    for i, voltage in enumerate(bus_vm):

        if voltage < 0.95 or voltage > 1.05:

            abnormal_buses.append(
                {
                    "Bus": f"Bus {i + 1}",
                    "Voltage": f"{voltage:.4f} pu",
                    "Status": "⚠️ Voltage Deviation"
                }
            )

    if abnormal_buses:

        st.dataframe(
            pd.DataFrame(abnormal_buses),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.success(
            "✓ No voltage-limit violations detected in the current power-flow state."
        )

    # ==========================================
    # PROJECT PIPELINE
    # ==========================================

    st.divider()

    st.markdown("### 🔄 FDIA Detection Pipeline")

    pipeline = st.columns(7)

    steps = [
        "⚡ IEEE 14-Bus",
        "📡 Telemetry",
        "⚔️ FDIA",
        "🧹 Preprocessing",
        "🧠 CNN-BiLSTM",
        "⚖️ Physics Check",
        "🛡️ Mitigation"
    ]

    for col, step in zip(pipeline, steps):

        with col:

            st.info(step)