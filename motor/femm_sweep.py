"""Flux linkages, torque and co-energy of the 8/6 motor with FEMM 4.2: 61 rotor angles times 13 currents.

Opens the model SRM_8_6_geom_v12f_NS.fem in this folder, in which the coils of opposite poles have opposite
polarity, and solves 793 cases with phase A excited (about 20 minutes). Output: srm_v12f_NS_lookup.csv. Needs
FEMM 4.2 (Windows) and the Python package pyfemm. The angles are those of the model file, in which phase A is
aligned at 40 deg; prepare_table.py counts them from the aligned position.
"""

import csv
import os
import sys
import tempfile
import time

import femm
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------------ paths
MODEL   = os.path.join(HERE, "SRM_8_6_geom_v12f_NS.fem")
OUT_CSV = os.path.join(HERE, "srm_v12f_NS_lookup.csv")
WORK    = os.path.join(tempfile.gettempdir(), "srm_v12f_sweep.fem")

# ------------------------------------------------------------------ circuits and groups of the model file
PHASES       = ["A", "B", "C", "D"]
ROTOR_GROUPS = [10, 11]
ALL_GROUPS   = [10, 11, 20, 21, 30, 50] + [100 + k for k in range(8)]

THETA_DEG  = np.arange(0.0, 60.0 + 0.5, 1.0)
CURRENTS_A = [0.5, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0, 12.5, 15.0, 17.5, 20.0, 22.5, 25.0]


def start_femm():
    try:
        femm.openfemm()
    except Exception as err:
        print("FEMM did not start:", err)
        sys.exit("FEMM 4.2 is needed: https://www.femm.info/wiki/Download")


def rotate_rotor(delta_deg):
    if abs(delta_deg) < 1e-12:
        return
    femm.mi_clearselected()
    for g in ROTOR_GROUPS:
        femm.mi_selectgroup(g)
    femm.mi_moverotate(0, 0, delta_deg)
    femm.mi_clearselected()


def solve(current):
    for ph in PHASES:
        femm.mi_modifycircprop(ph, 1, current if ph == "A" else 0.0)
    femm.mi_saveas(WORK)                           # the model file itself is not changed
    femm.mi_analyze(1)
    femm.mi_loadsolution()
    psi = [femm.mo_getcircuitproperties(ph)[2] for ph in PHASES]
    femm.mo_clearblock()
    for g in ALL_GROUPS:
        femm.mo_groupselectblock(g)
    w_prime = femm.mo_blockintegral(17)            # co-energy, without group 0 (shaft and one stator pole of phase D)
    femm.mo_close()
    return psi, w_prime


def main():
    if not os.path.isfile(MODEL):
        sys.exit("File not found: " + MODEL)
    start_femm()
    femm.opendocument(MODEL)

    # ---- quick check before the long sweep
    rotate_rotor(40.0)
    psi_a, w_a = solve(0.5)
    rotate_rotor(-30.0)
    psi_u, _ = solve(0.5)
    rotate_rotor(-10.0)
    print("Check at 0.5 A")
    print(f"  aligned   L_A = {psi_a[0] / 0.5 * 1e3:7.2f} mH   (326)")
    print(f"  unaligned L_A = {psi_u[0] / 0.5 * 1e3:7.2f} mH   (28)")
    print(f"  co-energy / (psi i / 2) = {w_a / (0.5 * psi_a[0] * 0.5):.3f}   (close to 1)")

    # ---- sweep
    n_t, n_i = len(THETA_DEG), len(CURRENTS_A)
    psi = np.zeros((4, n_t, n_i))
    w = np.zeros((n_t, n_i))
    previous, start = 0.0, time.time()
    for it, theta in enumerate(THETA_DEG):
        rotate_rotor(theta - previous)
        previous = theta
        for ii, current in enumerate(CURRENTS_A):
            p, w[it, ii] = solve(current)
            psi[:, it, ii] = p
        left = (time.time() - start) / (it + 1) * (n_t - it - 1) / 60.0
        print(f"  theta = {theta:4.0f} deg   {it + 1}/{n_t}   about {left:.1f} min left")
    rotate_rotor(-previous)

    torque = np.gradient(w, np.deg2rad(THETA_DEG), axis=0)

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["theta_deg", "I_A", "psi_A_Wb", "psi_B_Wb", "psi_C_Wb",
                      "psi_D_Wb", "T_em_Nm", "W_prime_J"])
        for it, theta in enumerate(THETA_DEG):
            for ii, current in enumerate(CURRENTS_A):
                out.writerow([theta, current, *psi[:, it, ii], torque[it, ii], w[it, ii]])
    femm.closefemm()
    print(f"\nSaved {OUT_CSV}")


if __name__ == "__main__":
    main()
