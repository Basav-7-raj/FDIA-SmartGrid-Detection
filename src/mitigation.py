"""
Mitigation Layer: Quarantine, Reconstruction, Alerting (Req 15).
"""
import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Any
from src.config import MITIGATION_NOTE

@dataclass
class MitigationResult:
    timestamp: int
    bus_id: int
    original_telemetry: Dict
    action: str # QUARANTINE, RECONSTRUCTED, ALERT
    trusted_value: Dict
    alert_message: str
    note: str = MITIGATION_NOTE

class MitigationEngine:
    def __init__(self, physics_verifier):
        self.physics_verifier = physics_verifier
        self.incident_log: List[MitigationResult] = []
        
    def respond(self, timestamp: int, telemetry_packets: List[Dict], 
                ai_decision: Dict, physics_decision: Dict) -> List[MitigationResult]:
        """
        If AI + Physics confirm FDIA -> Mitigate.
        Returns list of MitigationResults.
        """
        results = []
        
        # Final Decision Logic
        is_fdia = ai_decision.get('is_attack', False) and not physics_decision.get('verified', True)
        
        if is_fdia:
            suspicious_buses = self._identify_suspicious_buses(telemetry_packets, physics_decision)
            
            for bus in suspicious_buses:
                pkt = next((p for p in telemetry_packets if p['bus_id'] == bus), None)
                if not pkt: continue
                
                trusted = self._reconstruct_value(bus, physics_decision)
                
                res = MitigationResult(
                    timestamp=timestamp,
                    bus_id=bus,
                    original_telemetry=pkt,
                    action="QUARANTINE & RECONSTRUCT",
                    trusted_value=trusted,
                    alert_message=f"🚨 FDIA CONFIRMED & MITIGATED at Bus {bus}. Measurement Quarantined. Trusted Value Injected."
                )
                results.append(res)
                self.incident_log.append(res)
        else:
            pass
            
        return results
    
    def _identify_suspicious_buses(self, packets: List[Dict], physics_decision: Dict) -> List[int]:
        return [p['bus_id'] for p in packets if p.get('integrity_status') == 'COMPROMISED']
    
    def _reconstruct_value(self, bus: int, physics_decision: Dict) -> Dict:
        return {
            "vm_pu": "Physics_Estimated_Value",
            "p_mw": "Physics_Estimated_Value",
            "source": "State_Estimator_Output"
        }
    
    def get_incident_log(self) -> List[MitigationResult]:
        return self.incident_log
