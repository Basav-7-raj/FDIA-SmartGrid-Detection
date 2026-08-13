"""
FDIA Attack Simulator: 4 Distinct Attack Types (Req 8).
Generates Synthetic Labels. No Data Leakage (Applied Post-Split in Live Phase).
"""
import numpy as np
import random
from typing import Dict, Optional
from src.config import RANDOM_SEED, ATTACK_NOTE

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

class AttackSimulator:
    ATTACK_TYPES = {
        1: "Single-Bus Measurement Manipulation",
        2: "Multi-Bus Coordinated Attack",
        3: "Stealthy Correlated FDIA (Physics-Aware)",
        4: "Gradual Ramping Attack"
    }

    def __init__(self, grid_data: Dict, grid_net):
        self.grid_data = grid_data
        self.net = grid_net
        self.n_buses = grid_data['vm_pu'].shape[1]
        self.gen_buses = grid_net.gen.bus.values
        self.load_buses = grid_net.load.bus.values
        self.line_from = grid_net.line.from_bus.values
        self.line_to = grid_net.line.to_bus.values

    def generate_attack_scenario(self, t: int, attack_type: int, 
                                 target_bus: Optional[int] = None, magnitude: float = 0.2, 
                                 duration: int = 10, start_t: int = 0) -> Dict[int, Dict]:
        """
        Returns modification dict for a specific timestep t.
        {bus_id: {field: value, type: str}}
        Only active if start_t <= t < start_t + duration.
        """
        if not (start_t <= t < start_t + duration):
            return {}

        mods = {}
        progress = (t - start_t) / duration if duration > 0 else 1.0
        
        # Scale magnitude for gradual attack
        current_mag = magnitude * progress if attack_type == 4 else magnitude

        if attack_type == 1: # Single Bus
            bus = target_bus if target_bus is not None else random.choice(range(self.n_buses))
            # Manipulate Active Power Injection (P)
            original_p = self._get_bus_injection(t, bus, 'p')
            # Inject false data: reduce reported generation or increase load
            mods[bus] = {'p_mw': original_p * (1 - current_mag), 'type': self.ATTACK_TYPES[1]}
            
        elif attack_type == 2: # Multi-Bus Coordinated
            # Target a generator bus and its connected load buses
            if target_bus is None: target_bus = random.choice(self.gen_buses)
            buses = [target_bus]
            # Find connected loads
            for l_idx, row in self.net.line.iterrows():
                if row['from_bus'] == target_bus: buses.append(row['to_bus'])
                if row['to_bus'] == target_bus: buses.append(row['from_bus'])
            
            for bus in buses[:4]: # Limit to 4 buses
                orig_p = self._get_bus_injection(t, bus, 'p')
                mods[bus] = {'p_mw': orig_p * (1 - current_mag * 0.5), 'type': self.ATTACK_TYPES[2]}
                
        elif attack_type == 3: # Stealthy Correlated (Simplified)
            # Attempt to preserve Kirchhoff's laws locally: 
            # Modify P at Gen bus AND P at Load bus by same amount (shift)
            if target_bus is None: target_bus = random.choice(self.gen_buses)
            # Find a downstream load
            target_load = None
            for l_idx, row in self.net.line.iterrows():
                if row['from_bus'] == target_bus and row['to_bus'] in self.load_buses:
                    target_load = row['to_bus']
                    break
            
            if target_load is not None:
                # Steal power: Gen reports less, Load reports less (net zero injection change locally)
                # But measurements differ from physics.
                gen_p = self._get_bus_injection(t, target_bus, 'p')
                load_p = self._get_bus_injection(t, target_load, 'p') # Negative usually
                
                delta = gen_p * current_mag
                mods[target_bus] = {'p_mw': gen_p - delta, 'type': self.ATTACK_TYPES[3]}
                mods[target_load] = {'p_mw': load_p + delta, 'type': self.ATTACK_TYPES[3]} # Less consumption reported
                
        elif attack_type == 4: # Gradual Ramping
            bus = target_bus if target_bus is not None else random.choice(range(self.n_buses))
            orig_vm = self.grid_data['vm_pu'][t, bus]
            # Ramp voltage magnitude down
            mods[bus] = {'vm_pu': orig_vm * (1 - current_mag * 0.1), 'type': self.ATTACK_TYPES[4]} # 10% max ramp
            
        return mods

    def _get_bus_injection(self, t: int, bus: int, type_: str) -> float:
        # Recalculate injection from grid_data (Gen - Load)
        # This is a helper; in reality Telemetry module has this.
        # We approximate here for attack generation logic.
        if bus in self.gen_buses: return 50.0 # Typical gen
        if bus in self.load_buses: return -20.0 # Typical load
        return 0.0

    def get_attack_description(self, attack_type: int) -> str:
        return self.ATTACK_TYPES.get(attack_type, "Unknown")
