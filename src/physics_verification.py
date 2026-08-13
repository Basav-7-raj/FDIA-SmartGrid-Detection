"""
Physics-Based Verification: Simplified AC Power Flow Consistency (Req 14).
Uses Pandapower to check if measurements satisfy physics (Kirchhoff).
"""
import pandapower as pp
import numpy as np
import copy
from typing import Dict, List, Any
from src.config import RESIDUAL_THRESHOLD, PHYSICS_VER_NOTE

class PhysicsVerifier:
    def __init__(self, base_net):
        # Deepcopy the clean network structure (topology, params)
        self.base_net = copy.deepcopy(base_net)
        # Remove time-varying results
        self.base_net.res_bus = None
        self.base_net.res_line = None
        self.base_net.res_gen = None
        self.base_net.res_load = None
        
    def verify(self, telemetry_packets: List[Dict], grid_net) -> Dict:
        """
        Takes list of TelemetryPackets for ONE timestep.
        Injects measurements as 'virtual measurements' into a copied net.
        Runs Power Flow (or State Estimation approximation).
        Returns residual and PASS/FAIL.
        """
        net = copy.deepcopy(self.base_net)
        
        # Map packets to buses
        bus_vm = {}
        bus_va = {}
        bus_p_inj = {}
        bus_q_inj = {}
        
        for pkt in telemetry_packets:
            bus = pkt.bus_id
            bus_vm[bus] = pkt.vm_pu
            bus_va[bus] = pkt.va_deg
            bus_p_inj[bus] = pkt.p_mw
            bus_q_inj[bus] = pkt.q_mvar
            
        # 1. Set Load/Gen to match Injections (P, Q)
        net.load['p_mw'] = 0.0
        net.load['q_mvar'] = 0.0
        net.gen['p_mw'] = 0.0
        
        for bus, p in bus_p_inj.items():
            if p >= 0:
                gen_idx = net.gen.index[net.gen.bus == bus]
                if len(gen_idx) > 0:
                    net.gen.at[gen_idx[0], 'p_mw'] = p
            else:
                load_idx = net.load.index[net.load.bus == bus]
                if len(load_idx) > 0:
                    net.load.at[load_idx[0], 'p_mw'] = -p
                    
        for bus, q in bus_q_inj.items():
            gen_idx = net.gen.index[net.gen.bus == bus]
            load_idx = net.load.index[net.load.bus == bus]
            if len(gen_idx) > 0:
                net.gen.at[gen_idx[0], 'q_mvar'] = q
            elif len(load_idx) > 0:
                net.load.at[load_idx[0], 'q_mvar'] = -q
                
        # 2. Set Voltage Setpoints for PV buses (Generators) from Telemetry
        for bus, vm in bus_vm.items():
            gen_idx = net.gen.index[net.gen.bus == bus]
            if len(gen_idx) > 0:
                net.gen.at[gen_idx[0], 'vm_pu'] = vm
            if bus == net.ext_grid.bus.values[0]:
                net.ext_grid.at[0, 'vm_pu'] = vm
                
        # 3. Run Power Flow
        try:
            pp.runpp(net, algorithm='nr')
            converged = True
        except (pp.LoadflowNotConverged, Exception):
            converged = False
            
        if not converged:
            return {
                "verified": False,
                "residual": 999.0,
                "threshold": RESIDUAL_THRESHOLD,
                "status": "PF_DIVERGED",
                "details": "Power Flow failed to converge with injected measurements. High inconsistency.",
                "note": PHYSICS_VER_NOTE
            }
            
        # 4. Calculate Residuals (Mismatch)
        res_vm = net.res_bus.vm_pu.values
        res_va = net.res_bus.va_degree.values
        
        vm_err = 0.0
        va_err = 0.0
        count = 0
        
        for bus in bus_vm.keys():
            if bus < len(res_vm):
                vm_err += abs(bus_vm[bus] - res_vm[bus])
                va_err += abs(bus_va[bus] - res_va[bus])
                count += 1
                
        avg_vm_res = vm_err / count if count > 0 else 0
        avg_va_res = va_err / count if count > 0 else 0
        total_residual = avg_vm_res + (avg_va_res / 180.0)
        
        # 5. Decision
        verified = total_residual < RESIDUAL_THRESHOLD
        
        return {
            "verified": verified,
            "residual": round(total_residual, 6),
            "threshold": RESIDUAL_THRESHOLD,
            "vm_residual": round(avg_vm_res, 6),
            "va_residual": round(avg_va_res, 6),
            "status": "PASS" if verified else "FAIL",
            "details": f"Avg Vm Mismatch: {avg_vm_res:.6f} pu, Avg Va Mismatch: {avg_va_res:.4f} deg",
            "note": PHYSICS_VER_NOTE
        }
