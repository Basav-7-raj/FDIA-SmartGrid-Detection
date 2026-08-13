"""
Central Configuration, Reproducibility Seeds, and Paths.
"""
import os
from pathlib import Path

# --- Reproducibility ---
RANDOM_SEED = 42
PYTHON_VERSION = "3.10+"  # Informational

# --- Paths ---
ROOT_DIR = Path(__file__).parent.parent.resolve()
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "models"
MANIFEST_PATH = ROOT_DIR / "dataset_manifest.json"

DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

# --- IEEE 14-Bus Benchmark Config ---
# Source: pandapower.networks.case14() -> IEEE Common Data Format / PYPOWER
GRID_NAME = "IEEE 14-Bus Benchmark System"
GRID_SOURCE = "pandapower.networks.case14() (IEEE Common Data Format / PYPOWER)"
GRID_SOURCE_URL = "https://pandapower.readthedocs.io/en/stable/networks/power_system_test_cases.html"
GRID_NOTE = "BENCHMARK/TEST SYSTEM — NOT LIVE OPERATIONAL UTILITY DATA"

# --- Simulation Config ---
SIM_TIMESTEPS = 2000          # Total timesteps to simulate
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15             # Chronological split: Train -> Val -> Test
SEQ_LENGTH = 20               # Sequence length for CNN-BiLSTM (20 timesteps ~ 4s @ 5Hz)
N_FEATURES = 14               # Features per bus (Vm, Va, P, Q, Pl, Ql, GenP, GenQ, etc.) *selected buses*

# --- Load Profile Config (Simulated Realistic Profiles) ---
# Since SimBench requires external download, we use reproducible synthetic profiles
# based on IEEE 14-bus typical daily curves (sinusoidal + noise) labeled clearly.
LOAD_PROFILE_SOURCE = "Controlled Simulation: IEEE 14-bus typical daily profiles (sinusoidal + Gaussian noise)"
LOAD_PROFILE_NOTE = "SIMULATION-DERIVED BENCHMARK TELEMETRY — NOT REAL SMART METER DATA"

# --- Attack Config ---
ATTACK_SOURCE = "Synthetic FDIA Attack Simulator (Custom Implementation)"
ATTACK_NOTE = "SYNTHETIC FDIA ATTACK DATA GENERATED FROM BENCHMARK/SIMULATION TELEMETRY"

# --- Model Config ---
CNN_FILTERS = 64
KERNEL_SIZE = 3
LSTM_UNITS = 64
DROPOUT_RATE = 0.3
LEARNING_RATE = 1e-3
BATCH_SIZE = 64
EPOCHS = 50
PATIENCE = 10

# --- Physics Verification ---
PHYSICS_VER_NOTE = "Simplified AC Power Flow Consistency Check (Newton-Raphson Residuals) — NOT PRODUCTION STATE ESTIMATOR"

# --- Mitigation ---
MITIGATION_NOTE = "Simulated Mitigation Response — NO PHYSICAL HARDWARE CONTROL"

# --- Visualization Thresholds ---
Z_SCORE_THRESHOLD = 3.0
FDIA_PROB_THRESHOLD = 0.5
RESIDUAL_THRESHOLD = 1e-3  # Power flow mismatch threshold (p.u.)
