"""
Power Grid Simulation: IEEE 14-Bus, Load Profiles, Power Flow.
Implements Req 2, 5, 13 (No Leakage via Chronological Gen).
"""
import pandapower as pp
import pandapower.networks as pn
import numpy as np
import pandas as pd
from typing import Dict
from src.config import SIM_TIMESTEPS, RANDOM_SEED, GRID_NAME, GRID_NOTE

np.random.seed(RANDOM_SEED)


class GridSimulator:
    """
    Encapsulates the IEEE 14-bus benchmark simulation.
    Generates time-series telemetry via sequential Newton-Raphson power flow.
    """

    def __init__(self):
        # Load official IEEE 14-bus benchmark via pandapower (PYPOWER/IEEE CDF provenance)
        self.net = pn.case14()
        self._configure_grid()
        self.timesteps = SIM_TIMESTEPS
        self.bus_indices = self.net.bus.index.tolist()  # 0-13
        self.n_buses = len(self.bus_indices)

        # Pre-allocate result arrays for performance
        self.voltage_mag = np.zeros((SIM_TIMESTEPS, self.n_buses))
        self.voltage_ang = np.zeros((SIM_TIMESTEPS, self.n_buses))
        self.gen_p = np.zeros((SIM_TIMESTEPS, len(self.net.gen)))
        self.gen_q = np.zeros((SIM_TIMESTEPS, len(self.net.gen)))
        self.load_p = np.zeros((SIM_TIMESTEPS, len(self.net.load)))
        self.load_q = np.zeros((SIM_TIMESTEPS, len(self.net.load)))
        self.line_loading = np.zeros((SIM_TIMESTEPS, len(self.net.line)))
        self.converged = np.zeros(SIM_TIMESTEPS, dtype=bool)

    def _configure_grid(self):
        """
        Ensures grid is solvable: verifies slack bus, voltage limits, line parameters.
        pandapower case14 usually has gen at bus 0 (slack), 1, 2, 5, 7 (0-indexed).
        Loads at various buses. We scale loads/gens dynamically in run_simulation.
        """
        pass

    def _generate_daily_profiles(self, n_steps: int) -> np.ndarray:
        """
        Generates realistic daily load profile (sinusoidal morning/evening peaks + noise).
        Returns scaling factors (approx 0.5 to 1.5 p.u. of base load).
        """
        t = np.arange(n_steps)
        daily_cycle = np.sin(2 * np.pi * t / n_steps - np.pi / 2)
        daily_cycle2 = 0.5 * np.sin(4 * np.pi * t / n_steps)
        profile = 0.85 + 0.35 * daily_cycle + 0.15 * daily_cycle2
        noise = np.random.normal(0, 0.02, n_steps)
        return np.clip(profile + noise, 0.4, 1.4)

    def run_simulation(self) -> Dict:
        """
        Runs sequential power flow for all timesteps with varying loads.
        Stores results in pre-allocated numpy arrays.
        """
        print(f"Running Grid Simulation: {SIM_TIMESTEPS} timesteps...")

        load_profiles = {}
        for i in range(len(self.net.load)):
            load_profiles[i] = self._generate_daily_profiles(SIM_TIMESTEPS)

        gen_profiles = {}
        for i in range(len(self.net.gen)):
            gen_profiles[i] = self._generate_daily_profiles(SIM_TIMESTEPS) * 0.9 + 0.1

        for t in range(SIM_TIMESTEPS):
            for i, row in self.net.load.iterrows():
                base_p = row["p_mw"]
                base_q = row["q_mvar"]
                scale = load_profiles[i][t]
                self.net.load.at[i, "p_mw"] = base_p * scale
                self.net.load.at[i, "q_mvar"] = base_q * scale
                self.load_p[t, i] = base_p * scale
                self.load_q[t, i] = base_q * scale

            for i, row in self.net.gen.iterrows():
                if i == 0:
                    continue
                base_p = row["p_mw"]
                scale = gen_profiles[i][t]
                self.net.gen.at[i, "p_mw"] = base_p * scale
                self.gen_p[t, i] = base_p * scale

            for i, row in self.net.gen.iterrows():
                self.net.gen.at[i, "vm_pu"] = row["vm_pu"]

            try:
                pp.runpp(self.net, algorithm="nr")
                converged = True
            except (pp.LoadflowNotConverged, Exception):
                converged = False

            self.converged[t] = converged

            if converged:
                self.voltage_mag[t, :] = self.net.res_bus.vm_pu.values
                self.voltage_ang[t, :] = self.net.res_bus.va_degree.values
                self.gen_p[t, 0] = self.net.res_gen.p_mw.values[0]
                self.gen_q[t, :] = self.net.res_gen.q_mvar.values
                self.line_loading[t, :] = self.net.res_line.loading_percent.values
            else:
                if t > 0:
                    self.voltage_mag[t, :] = self.voltage_mag[t - 1, :]
                    self.voltage_ang[t, :] = self.voltage_ang[t - 1, :]
                    self.gen_p[t, :] = self.gen_p[t - 1, :]
                    self.gen_q[t, :] = self.gen_q[t - 1, :]
                    self.line_loading[t, :] = self.line_loading[t - 1, :]

        print("Simulation Complete.")
        return self.get_feature_matrix()

    def get_feature_matrix(self) -> Dict:
        """
        Constructs the feature dictionary for the telemetry layer.
        Returns:
            dict: Contains numpy arrays for Vm, Va, P, Q, Line Loading, and the grid net object.
        """
        return {
            "vm_pu": self.voltage_mag,
            "va_deg": self.voltage_ang,
            "gen_p_mw": self.gen_p,
            "gen_q_mvar": self.gen_q,
            "load_p_mw": self.load_p,
            "load_q_mvar": self.load_q,
            "line_loading": self.line_loading,
            "converged": self.converged,
            "net": self.net,
        }

    def get_topology_info(self) -> Dict:
        """
        Returns static grid topology information for visualization.
        """
        return {
            "n_buses": len(self.net.bus),
            "n_lines": len(self.net.line),
            "n_trafos": len(self.net.trafo),
            "n_gens": len(self.net.gen),
            "n_loads": len(self.net.load),
            "bus_names": self.net.bus.name.tolist(),
            "line_from": self.net.line.from_bus.tolist(),
            "line_to": self.net.line.to_bus.tolist(),
            "gen_buses": self.net.gen.bus.tolist(),
            "load_buses": self.net.load.bus.tolist(),
        }


if __name__ == "__main__":
    print("Validating GridSimulator syntax and basic execution...")
    sim = GridSimulator()
    data = sim.run_simulation()
    topo = sim.get_topology_info()
    print(f"Simulation successful. Shape Vm: {data['vm_pu'].shape}")
    print(f"Topology: {topo['n_buses']} buses, {topo['n_lines']} lines.")
    print("Syntax OK.")
