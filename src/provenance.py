"""
Dataset Provenance & Manifest Generation (Requirement 1, 3, 19).
"""
import json
import pandas as pd
from datetime import datetime
from typing import Dict, List, Any
from src.config import (
    ROOT_DIR, MANIFEST_PATH, GRID_NAME, GRID_SOURCE, GRID_SOURCE_URL, GRID_NOTE,
    LOAD_PROFILE_SOURCE, LOAD_PROFILE_NOTE, ATTACK_SOURCE, ATTACK_NOTE,
    SIM_TIMESTEPS, SEQ_LENGTH, N_FEATURES, RANDOM_SEED, PHYSICS_VER_NOTE, MITIGATION_NOTE
)

def get_provenance_table() -> pd.DataFrame:
    """Returns the mandatory Data Provenance Table (Req 3)."""
    data = {
        "Data Component": [
            "IEEE 14-bus Topology",
            "Load Profiles",
            "Generation Profiles",
            "Voltage Measurements (Vm, Va)",
            "Active Power (P) / Reactive Power (Q)",
            "Line Loading / Branch Flows",
            "FDIA Labels (Ground Truth)"
        ],
        "Source": [
            GRID_SOURCE,
            LOAD_PROFILE_SOURCE,
            LOAD_PROFILE_SOURCE,
            "pandapower Power Flow Results (Newton-Raphson)",
            "pandapower Power Flow Results (Newton-Raphson)",
            "pandapower Power Flow Results (Newton-Raphson)",
            ATTACK_SOURCE
        ],
        "Type": [
            "Benchmark",
            "Time Series",
            "Time Series",
            "Simulation-Derived",
            "Simulation-Derived",
            "Simulation-Derived",
            "Synthetic"
        ],
        "Original or Generated": [
            "External (Public Benchmark)",
            "Generated (Controlled Simulation)",
            "Generated (Controlled Simulation)",
            "Generated (Simulation)",
            "Generated (Simulation)",
            "Generated (Simulation)",
            "Generated (Attack Simulator)"
        ],
        "Used For": [
            "Grid Model / Topology",
            "Normal Operation Simulation",
            "Normal Operation Simulation",
            "Detection Features (AI & Physics)",
            "Detection Features (AI & Physics)",
            "Detection Features / Physics Verification",
            "Supervised Learning Labels"
        ]
    }
    return pd.DataFrame(data)

def generate_manifest(
    n_train: int, n_val: int, n_test: int, 
    n_features: int, attack_counts: Dict, 
    scaler_params: Dict, model_config: Dict
) -> Dict:
    """Generates the Dataset Manifest JSON (Req 3 Download Button)."""
    manifest = {
        "dataset_name": "IEEE14_FDIA_Benchmark_v1.0",
        "project_title": "AI-Driven False Data Injection Attack Detection and Mitigation in Smart Grids",
        "creation_timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "random_seed": RANDOM_SEED,
        "python_version": "3.10+",
        "key_dependencies": {
            "pandapower": "2.15.0",
            "tensorflow": "2.16.1",
            "scikit-learn": "1.5.0",
            "numpy": "1.26.4"
        },
        "data_components": [
            {
                "name": "Grid Topology",
                "source": GRID_SOURCE,
                "source_url": GRID_SOURCE_URL,
                "type": "Benchmark",
                "provenance_note": GRID_NOTE,
                "variables": ["bus", "line", "trafo", "gen", "load", "sgen"],
                "samples": 1,
                "features": "N/A"
            },
            {
                "name": "Load/Gen Profiles",
                "source": LOAD_PROFILE_SOURCE,
                "type": "Time Series",
                "provenance_note": LOAD_PROFILE_NOTE,
                "variables": ["p_mw", "q_mvar", "scaling_factor"],
                "samples": SIM_TIMESTEPS,
                "features": "14 buses x 2 (P, Q)"
            },
            {
                "name": "Telemetry Measurements",
                "source": "pandapower.runpp (Newton-Raphson)",
                "type": "Simulation-Derived",
                "provenance_note": "Simulation-derived benchmark telemetry.",
                "variables": ["vm_pu", "va_deg", "p_mw", "q_mvar", "loading_percent"],
                "samples": SIM_TIMESTEPS,
                "features": n_features
            },
            {
                "name": "FDIA Attack Labels",
                "source": ATTACK_SOURCE,
                "type": "Synthetic",
                "provenance_note": ATTACK_NOTE,
                "variables": ["label_binary", "attack_type", "target_bus", "magnitude"],
                "samples": SIM_TIMESTEPS,
                "features": 4,
                "attack_distribution": attack_counts
            }
        ],
        "preprocessing": {
            "scaler_type": "StandardScaler",
            "scaler_fitted_on": "Training Set Only (Chronological Split)",
            "scaler_params_mean": scaler_params.get("mean", []).tolist() if hasattr(scaler_params.get("mean"), 'tolist') else scaler_params.get("mean", []),
            "scaler_params_scale": scaler_params.get("scale", []).tolist() if hasattr(scaler_params.get("scale"), 'tolist') else scaler_params.get("scale", []),
            "sequence_length": SEQ_LENGTH,
            "train_val_test_split": f"{int(100*0.7)}/{int(100*0.15)}/{int(100*0.15)} (Chronological)",
            "train_samples": n_train,
            "val_samples": n_val,
            "test_samples": n_test,
            "data_leakage_prevention": "Scaler fit ONLY on training data. Attack injection applied POST-split for test set simulation."
        },
        "model_configuration": model_config,
        "physics_verification": {
            "method": "AC Power Flow Residual (Newton-Raphson Mismatch)",
            "note": PHYSICS_VER_NOTE
        },
        "mitigation": {
            "method": "Measurement Quarantine + State Estimation Reconstruction",
            "note": MITIGATION_NOTE
        },
        "limitations": [
            "IEEE 14-bus is a benchmark test case, not a real utility grid.",
            "Load profiles are simulated approximations, not real smart meter data.",
            "Attacks are synthetic constructs; real APTs may differ.",
            "Physics verification uses simplified NR residuals, not a full WLS State Estimator.",
            "No hardware-in-the-loop, no real DNP3/IEC61850 stack.",
            "System is a research prototype; NOT for operational deployment."
        ]
    }
    return manifest

def save_manifest(manifest: Dict):
    with open(MANIFEST_PATH, 'w') as f:
        json.dump(manifest, f, indent=4, default=str)

def load_manifest() -> Dict:
    if MANIFEST_PATH.exists():
        with open(MANIFEST_PATH, 'r') as f:
            return json.load(f)
    return {}
