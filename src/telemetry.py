"""
Telemetry Layer: RTU, Packet Structure, Protocol Metadata (Req 6, 7).
"""
import numpy as np
import pandas as pd
from dataclasses import dataclass, asdict
from typing import List, Dict, Any
from src.config import GRID_NOTE

@dataclass
class TelemetryPacket:
    packet_id: int
    timestamp: float       # Simulation step
    bus_id: int            # Target bus
    vm_pu: float           # Voltage Magnitude
    va_deg: float          # Voltage Angle
    p_mw: float            # Active Power Injection (Gen - Load)
    q_mvar: float          # Reactive Power Injection
    line_loading_pct: float # Max adjacent line loading
    source_rtu: str        # e.g., "RTU_BUS_3"
    protocol: str = "Simulated_IEC_61850_GOOSE" # Metadata only
    integrity_status: str = "VERIFIED"         # VERIFIED, COMPROMISED, QUARANTINED
    is_attacked: bool = False
    attack_type: str = "NONE"
    ground_truth_label: int = 0 # 0=Normal, 1=FDIA

    def to_dict(self):
        return asdict(self)

class RTUSimulator:
    """Simulates RTU scanning buses and creating packets."""
    def __init__(self, grid_data: Dict, grid_net):
        self.grid_data = grid_data
        self.net = grid_net
        self.n_buses = len(grid_data['vm_pu'][0])
        self.packet_counter = 0
        
        # Map buses to RTUs (1 RTU per bus for simplicity)
        self.rtu_map = {bus: f"RTU_BUS_{bus}" for bus in range(self.n_buses)}
        
        # Calculate injections P, Q per bus (Gen - Load)
        self.bus_p_inj = np.zeros_like(grid_data['vm_pu'])
        self.bus_q_inj = np.zeros_like(grid_data['vm_pu'])
        self.max_line_loading = np.zeros_like(grid_data['vm_pu'])
        
        self._precompute_injections()

    def _precompute_injections(self):
        T = self.grid_data['vm_pu'].shape[0]
        gen_buses = self.net.gen.bus.values
        load_buses = self.net.load.bus.values
        
        for t in range(T):
            p_inj = np.zeros(self.n_buses)
            q_inj = np.zeros(self.n_buses)
            
            # Gen injection
            for i, bus in enumerate(gen_buses):
                p_inj[bus] += self.grid_data['gen_p_mw'][t, i]
                q_inj[bus] += self.grid_data['gen_q_mvar'][t, i]
            
            # Load consumption (negative injection)
            for i, bus in enumerate(load_buses):
                p_inj[bus] -= self.grid_data['load_p_mw'][t, i]
                q_inj[bus] -= self.grid_data['load_q_mvar'][t, i]
            
            self.bus_p_inj[t, :] = p_inj
            self.bus_q_inj[t, :] = q_inj
            
            # Max adjacent line loading per bus
            line_loading = self.grid_data['line_loading'][t, :] # (n_lines,)
            bus_max_load = np.zeros(self.n_buses)
            for l_idx, row in self.net.line.iterrows():
                f, t_bus = row['from_bus'], row['to_bus']
                load = line_loading[l_idx]
                bus_max_load[f] = max(bus_max_load[f], load)
                bus_max_load[t_bus] = max(bus_max_load[t_bus], load)
            self.max_line_loading[t, :] = bus_max_load

    def generate_packets_for_timestep(self, t: int, attack_modifications: Dict[int, Dict] = None) -> List[TelemetryPacket]:
        """
        Generates one packet per bus for timestep t.
        attack_modifications: {bus_id: {field: new_value, ...}}
        """
        packets = []
        if attack_modifications is None:
            attack_modifications = {}

        for bus in range(self.n_buses):
            self.packet_counter += 1
            rtu_id = self.rtu_map[bus]
            
            # Base values
            vm = self.grid_data['vm_pu'][t, bus]
            va = self.grid_data['va_deg'][t, bus]
            p = self.bus_p_inj[t, bus]
            q = self.bus_q_inj[t, bus]
            ll = self.max_line_loading[t, bus]
            
            integrity = "VERIFIED"
            attacked = False
            atk_type = "NONE"
            label = 0
            
            # Apply Attack if targeted
            if bus in attack_modifications:
                mods = attack_modifications[bus]
                attacked = True
                integrity = "COMPROMISED"
                label = 1
                atk_type = mods.get('type', 'UNKNOWN')
                
                # Modify specific measurements
                if 'vm_pu' in mods: vm = mods['vm_pu']
                if 'va_deg' in mods: va = mods['va_deg']
                if 'p_mw' in mods: p = mods['p_mw']
                if 'q_mvar' in mods: q = mods['q_mvar']

            pkt = TelemetryPacket(
                packet_id=self.packet_counter,
                timestamp=t,
                bus_id=bus,
                vm_pu=round(vm, 6),
                va_deg=round(va, 4),
                p_mw=round(p, 4),
                q_mvar=round(q, 4),
                line_loading_pct=round(ll, 2),
                source_rtu=rtu_id,
                protocol="Simulated_IEC_61850_GOOSE (Metadata Only)",
                integrity_status=integrity,
                is_attacked=attacked,
                attack_type=atk_type,
                ground_truth_label=label
            )
            packets.append(pkt)
        return packets

    def packets_to_dataframe(self, packets: List[TelemetryPacket]) -> pd.DataFrame:
        return pd.DataFrame([p.to_dict() for p in packets])
