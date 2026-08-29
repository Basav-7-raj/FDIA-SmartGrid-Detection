"""
Physics-Based Verification

Independent verification of attacked telemetry against the
clean simulated physical operating point.

The attacked telemetry is NEVER used to construct the
reference state.
"""

import copy
import numpy as np
import pandapower as pp

from src.config import RESIDUAL_THRESHOLD, PHYSICS_VER_NOTE


class PhysicsVerifier:

    def __init__(self, base_net):

        self.base_net = copy.deepcopy(base_net)

        self.base_net.res_bus = None
        self.base_net.res_line = None
        self.base_net.res_gen = None
        self.base_net.res_load = None


    def verify(
        self,
        telemetry_packets,
        grid_net,
        grid_data,
        timestep
    ):

        # ==========================================================
        # 1. BUILD CLEAN PHYSICAL REFERENCE
        # ==========================================================

        net = copy.deepcopy(self.base_net)

        # Clean time-varying values
        net.load["p_mw"] = 0.0
        net.load["q_mvar"] = 0.0

        net.gen["p_mw"] = 0.0
        net.gen["q_mvar"] = 0.0


        # ----------------------------------------------------------
        # Apply CLEAN generation
        # ----------------------------------------------------------

        for i, bus in enumerate(net.gen.bus.values):

            net.gen.at[
                net.gen.index[i],
                "p_mw"
            ] = float(
                grid_data["gen_p_mw"][timestep, i]
            )

            net.gen.at[
                net.gen.index[i],
                "q_mvar"
            ] = float(
                grid_data["gen_q_mvar"][timestep, i]
            )


        # ----------------------------------------------------------
        # Apply CLEAN loads
        # ----------------------------------------------------------

        for i, bus in enumerate(net.load.bus.values):

            net.load.at[
                net.load.index[i],
                "p_mw"
            ] = float(
                grid_data["load_p_mw"][timestep, i]
            )

            net.load.at[
                net.load.index[i],
                "q_mvar"
            ] = float(
                grid_data["load_q_mvar"][timestep, i]
            )


        # ==========================================================
        # 2. RUN CLEAN AC POWER FLOW
        # ==========================================================

        try:

            pp.runpp(
                net,
                algorithm="nr",
                numba=False
            )

        except Exception as e:

            return {
                "verified": False,
                "residual": 999.0,
                "threshold": RESIDUAL_THRESHOLD,
                "vm_residual": 999.0,
                "va_residual": 999.0,
                "p_residual": 999.0,
                "q_residual": 999.0,
                "status": "PF_DIVERGED",
                "suspicious_buses": [],
                "details": (
                    f"Clean reference power flow failed: {e}"
                ),
                "note": PHYSICS_VER_NOTE
            }


        # ==========================================================
        # 3. CLEAN REFERENCE VALUES
        # ==========================================================

        ref_vm = net.res_bus.vm_pu.values
        ref_va = net.res_bus.va_degree.values


        # Clean P/Q injection per bus

        ref_p = np.zeros(len(net.bus))
        ref_q = np.zeros(len(net.bus))


        # Generation = positive injection

        for i, bus in enumerate(net.gen.bus.values):

            ref_p[int(bus)] += float(
                grid_data["gen_p_mw"][timestep, i]
            )

            ref_q[int(bus)] += float(
                grid_data["gen_q_mvar"][timestep, i]
            )


        # Load = negative injection

        for i, bus in enumerate(net.load.bus.values):

            ref_p[int(bus)] -= float(
                grid_data["load_p_mw"][timestep, i]
            )

            ref_q[int(bus)] -= float(
                grid_data["load_q_mvar"][timestep, i]
            )


        # ==========================================================
        # 4. COMPARE ATTACKED TELEMETRY AGAINST CLEAN STATE
        # ==========================================================

        vm_errors = []
        va_errors = []
        p_errors = []
        q_errors = []

        suspicious_buses = []

        per_bus = {}


        # Use system base MVA for normalization

        base_mva = float(
            getattr(net, "sn_mva", 100.0)
        )

        if base_mva <= 0:
            base_mva = 100.0


        for packet in telemetry_packets:

            # Support both dataclass and dict

            if hasattr(packet, "bus_id"):

                bus = int(packet.bus_id)
                vm = float(packet.vm_pu)
                va = float(packet.va_deg)
                p = float(packet.p_mw)
                q = float(packet.q_mvar)

            else:

                bus = int(packet["bus_id"])
                vm = float(packet["vm_pu"])
                va = float(packet["va_deg"])
                p = float(packet["p_mw"])
                q = float(packet["q_mvar"])


            if bus >= len(ref_vm):
                continue


            # ------------------------------------------------------
            # Individual residuals
            # ------------------------------------------------------

            vm_err = abs(
                vm - ref_vm[bus]
            )

            va_err = abs(
                va - ref_va[bus]
            )

            # Normalize MW/MVAR into per-unit

            p_err = abs(
                p - ref_p[bus]
            ) / base_mva

            q_err = abs(
                q - ref_q[bus]
            ) / base_mva


            # Combined bus residual

            bus_residual = max(
                vm_err,
                va_err / 180.0,
                p_err,
                q_err
            )


            per_bus[bus] = {
                "vm_error": vm_err,
                "va_error": va_err,
                "p_error_mw": abs(
                    p - ref_p[bus]
                ),
                "q_error_mvar": abs(
                    q - ref_q[bus]
                ),
                "residual": bus_residual
            }


            vm_errors.append(vm_err)
            va_errors.append(va_err)
            p_errors.append(p_err)
            q_errors.append(q_err)


            if bus_residual >= RESIDUAL_THRESHOLD:

                suspicious_buses.append(bus)


        # ==========================================================
        # 5. FINAL RESIDUAL
        # ==========================================================

        avg_vm_res = (
            float(np.mean(vm_errors))
            if vm_errors else 0.0
        )

        avg_va_res = (
            float(np.mean(va_errors))
            if va_errors else 0.0
        )

        avg_p_res = (
            float(np.mean(p_errors))
            if p_errors else 0.0
        )

        avg_q_res = (
            float(np.mean(q_errors))
            if q_errors else 0.0
        )


        # IMPORTANT:
        # Use MAX residual so a few compromised buses
        # cannot be hidden by 12 normal buses.

        max_residual = max(
            [
                per_bus[b]["residual"]
                for b in per_bus
            ],
            default=0.0
        )


        # ==========================================================
        # 6. PHYSICS DECISION
        # ==========================================================

        verified = (
            max_residual < RESIDUAL_THRESHOLD
        )


        suspicious_buses = sorted(
            set(suspicious_buses)
        )


        # ==========================================================
        # 7. RETURN COMPLETE RESULT
        # ==========================================================

        return {

            "verified": verified,

            "residual": round(
                max_residual,
                6
            ),

            "threshold": RESIDUAL_THRESHOLD,

            "vm_residual": round(
                avg_vm_res,
                6
            ),

            "va_residual": round(
                avg_va_res,
                6
            ),

            "p_residual": round(
                avg_p_res * base_mva,
                6
            ),

            "q_residual": round(
                avg_q_res * base_mva,
                6
            ),

            "status": (
                "PASS"
                if verified
                else "FAIL"
            ),

            "suspicious_buses":
                suspicious_buses,

            "per_bus":
                per_bus,

            "trusted_state": {
                "vm_pu": ref_vm.tolist(),
                "va_deg": ref_va.tolist(),
                "p_mw": ref_p.tolist(),
                "q_mvar": ref_q.tolist()
            },

            "details": (
                f"Vm mismatch: "
                f"{avg_vm_res:.6f} pu | "
                f"Va mismatch: "
                f"{avg_va_res:.4f} deg | "
                f"P mismatch: "
                f"{avg_p_res * base_mva:.4f} MW | "
                f"Q mismatch: "
                f"{avg_q_res * base_mva:.4f} MVAR | "
                f"Max residual: "
                f"{max_residual:.6f}"
            ),

            "note": PHYSICS_VER_NOTE
        }