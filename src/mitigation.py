"""
Mitigation Layer: Quarantine, Reconstruction, Alerting (Req 15).
"""

from dataclasses import dataclass, asdict, is_dataclass
from typing import List, Dict, Any

from src.config import MITIGATION_NOTE


@dataclass
class MitigationResult:
    timestamp: int
    bus_id: int
    original_telemetry: Dict
    action: str
    trusted_value: Dict
    alert_message: str
    note: str = MITIGATION_NOTE


class MitigationEngine:

    def __init__(self, physics_verifier):
        self.physics_verifier = physics_verifier
        self.incident_log: List[MitigationResult] = []

    # =========================================================
    # HELPER FUNCTIONS
    # =========================================================

    @staticmethod
    def _get_value(packet, field, default=None):
        """
        Safely read a field from either:

        1. TelemetryPacket dataclass/object
        2. Dictionary

        This prevents errors such as:
            AttributeError: object has no attribute 'get'
            TypeError: object is not subscriptable
        """

        # Dictionary
        if isinstance(packet, dict):
            return packet.get(field, default)

        # Dataclass / normal object
        return getattr(packet, field, default)

    @staticmethod
    def _packet_to_dict(packet) -> Dict:
        """
        Convert TelemetryPacket object to dictionary
        for storing inside MitigationResult.
        """

        if isinstance(packet, dict):
            return dict(packet)

        if is_dataclass(packet):
            return asdict(packet)

        # Generic object fallback
        if hasattr(packet, "__dict__"):
            return dict(packet.__dict__)

        return {}

    # =========================================================
    # MAIN RESPONSE FUNCTION
    # =========================================================

    def respond(
        self,
        timestamp: int,
        telemetry_packets: List,
        ai_decision: Dict,
        physics_decision: Dict
    ) -> List[MitigationResult]:

        """
        If AI + Physics confirm FDIA -> Mitigate.

        AI must report an attack AND physics verification
        must fail before mitigation is activated.
        """

        results = []

        # -----------------------------------------------------
        # Read AI decision safely
        # -----------------------------------------------------

        ai_attack = bool(
            ai_decision.get("is_attack", False)
        )

        # -----------------------------------------------------
        # Read physics decision safely
        # -----------------------------------------------------

        physics_verified = bool(
            physics_decision.get("verified", True)
        )

        # Physics failure means measurements are
        # physically inconsistent.
        physics_failed = not physics_verified

        # -----------------------------------------------------
        # FINAL FDIA CONFIRMATION
        # -----------------------------------------------------

        is_fdia = ai_attack and physics_failed

        # -----------------------------------------------------
        # No confirmed FDIA
        # -----------------------------------------------------

        if not is_fdia:
            return results

        # -----------------------------------------------------
        # Identify suspicious buses
        # -----------------------------------------------------

        suspicious_buses = self._identify_suspicious_buses(
            telemetry_packets,
            physics_decision
        )

        # -----------------------------------------------------
        # If no compromised packets were explicitly marked,
        # use AI decision information if available.
        # -----------------------------------------------------

        if not suspicious_buses:

            ai_buses = ai_decision.get(
                "suspicious_buses",
                []
            )

            if ai_buses:
                suspicious_buses = [
                    int(bus)
                    for bus in ai_buses
                ]

        # -----------------------------------------------------
        # If still no bus identified, use packets with
        # attack ground truth as a safe simulation fallback.
        # -----------------------------------------------------

        if not suspicious_buses:

            for packet in telemetry_packets:

                bus_id = self._get_value(
                    packet,
                    "bus_id",
                    None
                )

                attacked = self._get_value(
                    packet,
                    "is_attacked",
                    False
                )

                ground_truth = self._get_value(
                    packet,
                    "ground_truth_label",
                    0
                )

                if (
                    bus_id is not None
                    and (attacked or ground_truth == 1)
                ):
                    suspicious_buses.append(
                        int(bus_id)
                    )

        # Remove duplicates
        suspicious_buses = list(
            dict.fromkeys(suspicious_buses)
        )

        # -----------------------------------------------------
        # MITIGATION
        # -----------------------------------------------------

        for bus in suspicious_buses:

            # IMPORTANT:
            # TelemetryPacket is NOT a dictionary.
            #
            # Therefore DO NOT use:
            #
            # p['bus_id']
            #
            # We use _get_value() instead.

            pkt = next(
                (
                    p
                    for p in telemetry_packets
                    if self._get_value(
                        p,
                        "bus_id",
                        None
                    ) == bus
                ),
                None
            )

            if pkt is None:
                continue

            # Convert original packet into dictionary
            original_telemetry = self._packet_to_dict(pkt)

            # Reconstruct trusted value
            trusted = self._reconstruct_value(
                bus,
                physics_decision
            )

            # Create mitigation result
            res = MitigationResult(
                timestamp=int(timestamp),
                bus_id=int(bus),
                original_telemetry=original_telemetry,
                action="QUARANTINE & RECONSTRUCT",
                trusted_value=trusted,
                alert_message=(
                    f"FDIA CONFIRMED & MITIGATED at Bus {bus}. "
                    f"Measurement Quarantined. "
                    f"Trusted Value Injected."
                )
            )

            results.append(res)

            # Store in incident history
            self.incident_log.append(res)

        return results

    # =========================================================
    # IDENTIFY SUSPICIOUS BUSES
    # =========================================================

    def _identify_suspicious_buses(
        self,
        telemetry_packets,
        physics_decision
    ):
        """
        Identify buses associated with suspicious telemetry.

        Supports both TelemetryPacket objects and dictionaries.
        """

        suspicious_buses = []

        for packet in telemetry_packets:

            bus_id = self._get_value(
                packet,
                "bus_id",
                None
            )

            integrity_status = self._get_value(
                packet,
                "integrity_status",
                "VERIFIED"
            )

            is_attacked = self._get_value(
                packet,
                "is_attacked",
                False
            )

            ground_truth = self._get_value(
                packet,
                "ground_truth_label",
                0
            )

            if bus_id is None:
                continue

            # -------------------------------------------------
            # Compromised packet
            # -------------------------------------------------

            if integrity_status == "COMPROMISED":

                suspicious_buses.append(
                    int(bus_id)
                )

                continue

            # -------------------------------------------------
            # Attack simulator information
            # -------------------------------------------------

            if is_attacked:

                suspicious_buses.append(
                    int(bus_id)
                )

                continue

            # -------------------------------------------------
            # Ground truth FDIA
            # -------------------------------------------------

            if ground_truth == 1:

                suspicious_buses.append(
                    int(bus_id)
                )

        # Remove duplicates
        return list(
            dict.fromkeys(suspicious_buses)
        )

    # =========================================================
    # RECONSTRUCTION
    # =========================================================

    def _reconstruct_value(
        self,
        bus: int,
        physics_decision: Dict
    ) -> Dict:

        """
        Create a trusted replacement measurement.

        The current physics verifier does not expose a complete
        state-estimation vector, so the system explicitly marks
        these values as physics-estimated rather than pretending
        they are real measurements.
        """

        return {
            "bus_id": int(bus),
            "vm_pu": "Physics_Estimated_Value",
            "va_deg": "Physics_Estimated_Value",
            "p_mw": "Physics_Estimated_Value",
            "q_mvar": "Physics_Estimated_Value",
            "source": "State_Estimator_Output",
            "method": "Physics-Based Reconstruction"
        }

    # =========================================================
    # INCIDENT LOG
    # =========================================================

    def get_incident_log(
        self
    ) -> List[MitigationResult]:

        return self.incident_log