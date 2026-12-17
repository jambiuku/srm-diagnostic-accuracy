"""From the FEMM output (srm_v12f_NS_lookup.csv) to the table that the drive uses (flux_table.csv).

The FEMM model was saved with its rotor turned: in its angles phase A is aligned at 40 deg. Here the
angles are counted from the aligned position. The result is compared with the table of an independent
finite-element code (independent_fe.py)."""
import os

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

HERE = os.path.dirname(os.path.abspath(__file__))


def aligned_position(table):
    """Angle about which the flux of phase A is symmetric and largest."""
    psi = table[table.theta_deg < 60].pivot(index="theta_deg", columns="I_A", values="psi_A_Wb")
    f = CubicSpline(np.r_[psi.index.values, 60], np.r_[psi.values, psi.values[:1]], axis=0, bc_type="periodic")
    x, candidates = np.arange(0.5, 30, 0.5), np.arange(0, 60, 0.01)
    asymmetry = [np.sqrt(np.mean((f((d + x) % 60) - f((d - x) % 60)) ** 2)) for d in candidates]
    d = candidates[np.argmin(asymmetry)]
    return max((d, (d + 30) % 60), key=lambda a: f(a)[0])


if __name__ == "__main__":
    raw = pd.read_csv(os.path.join(HERE, "srm_v12f_NS_lookup.csv"))
    aligned = aligned_position(raw)
    print(f"phase A is aligned at {aligned:.2f} deg of the FEMM angles")
    table = raw[raw.theta_deg < 60].copy()
    table["theta_deg"] = (table.theta_deg - round(aligned)) % 60
    table = table.sort_values(["theta_deg", "I_A"])
    table = pd.concat([table, table[table.theta_deg == 0].assign(theta_deg=60.0)], ignore_index=True)
    table.to_csv(os.path.join(HERE, "flux_table.csv"), index=False, float_format="%.10g")

    other = pd.read_csv(os.path.join(HERE, "independent_fe_table.csv"))
    both = other.merge(table, on=["theta_deg", "I_A"], suffixes=("_own", ""))
    full_scale = both.psi_A_Wb.max()
    for x in "ABCD":
        d = (both[f"psi_{x}_Wb_own"] - both[f"psi_{x}_Wb"]).abs().max()
        print(f"psi_{x}: largest difference to the independent code {100 * d / full_scale:.2f} % of full scale")
