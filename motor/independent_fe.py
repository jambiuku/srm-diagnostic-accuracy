"""Independent two-dimensional magnetostatic finite-element model of the motor, used to check the FEMM table.

First-order triangles (package `triangle`), Newton iteration, B-H curve of M-19 steel from the FEMM library.
Usage:  python independent_fe.py     (two tables of 793 points, a few minutes)

independent_fe_table.csv   the motor of the paper
larger_gap_table.csv       the same motor with an air gap of 0.6158 mm instead of 0.28 mm, so that its aligned inductance
                           at 0.5 A equals the value read on the laboratory motor (163.95 mH)
"""
import math
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp
import triangle
from scipy.interpolate import PchipInterpolator
from scipy.sparse.linalg import splu

MU0 = 4e-7 * np.pi
# geometry (mm, degrees): shaft, rotor root and pole radius, stator bore, slot bottom, outer radius, outer boundary
R_SHAFT, R_ROOT, R_ROTOR, R_BORE, R_SLOT, R_OUTER, R_BOUNDARY = 7.0, 17.5, 32.70, 32.98, 47.98, 59.98, 80.0
STATOR_POLE_ARC, ROTOR_POLE_WIDTH = 17.97, 12.2
STACK, TURNS = 0.030, 333                               # m, turns per pole
STACKING_FACTOR = 0.98
H_M19 = np.array([
    0, 15.120714, 22.718292, 27.842733, 31.871434, 35.365044, 38.600588, 41.736202, 44.873979, 48.087807, 51.437236,
    54.975221, 58.752993, 62.823644, 67.245285, 72.084406, 77.420100, 83.350021, 89.999612, 97.537353, 106.201406,
    116.348464, 128.547329, 143.765431, 163.754169, 191.868158, 234.833507, 306.509769, 435.255202, 674.911968,
    1108.325569, 1813.085468, 2801.217421, 4053.653117, 5591.106890, 7448.318413, 9708.815670, 12486.931615,
    16041.483644, 21249.420624, 31313.495878, 53589.446877, 88477.484601, 124329.410540, 159968.569300,
    197751.604272, 234024.751347])                      # A/m, for B = 0, 0.05, 0.10 ... T
B_M19 = 0.05 * np.arange(len(H_M19))
ROTOR, STATOR, FIRST_COIL = 2, 5, 10                    # region numbers


def steel():
    """Tables over B: reluctivity, its derivative by B^2, stored energy density."""
    curve = PchipInterpolator(B_M19, H_M19)
    b_low, b_high = np.linspace(0, 2.3, 2301), np.linspace(2.301, 4, 1700)
    h_low = curve(b_low)
    b_iron, h_iron = np.r_[b_low, b_high], np.r_[h_low, h_low[-1] + (b_high - 2.3) / MU0]
    b_mean = STACKING_FACTOR * b_iron + (1 - STACKING_FACTOR) * MU0 * h_iron
    b = np.linspace(0, 4, 8001)
    h = np.interp(b, b_mean, h_iron)
    slope = np.gradient(h, b)
    nu = np.where(b > 0, h / np.where(b > 0, b, 1), slope[0])
    nu[0] = nu[1]
    d_nu = np.where(b > 0.002, (slope - nu) / (2 * np.where(b > 0, b, 1) ** 2), 0)
    energy = np.r_[0, np.cumsum((h[1:] + h[:-1]) / 2 * np.diff(b))]
    return b, nu, d_nu, energy


class Mesh:
    """Triangulation for one rotor angle (deg) and rotor radius (mm); gap_step: element length along the air gap (mm)."""

    def __init__(self, angle, r_rotor=R_ROTOR, gap_step=0.20):
        points, segments, known = [], [], {}

        def node(r, a):
            x, y = r * math.cos(math.radians(a)), r * math.sin(math.radians(a))
            key = (round(x, 5), round(y, 5))
            if key not in known:
                known[key] = len(points)
                points.append((x, y))
            return known[key]

        def connect(nodes):
            segments.extend((a, b) for a, b in zip(nodes[:-1], nodes[1:]) if a != b)

        def arc(r, a1, a2, step):
            n = max(1, int(math.ceil(math.radians(a2 - a1) * r / step)))
            connect([node(r, a1 + (a2 - a1) * j / n) for j in range(n + 1)])

        def line(p, q, step):
            (r1, a1), (r2, a2) = p, q
            x1, y1 = r1 * math.cos(math.radians(a1)), r1 * math.sin(math.radians(a1))
            x2, y2 = r2 * math.cos(math.radians(a2)), r2 * math.sin(math.radians(a2))
            n = max(1, int(math.ceil(math.hypot(x2 - x1, y2 - y1) / step)))
            xy = [(x1 + (x2 - x1) * j / n, y1 + (y2 - y1) * j / n) for j in range(n + 1)]
            connect([node(math.hypot(x, y), math.degrees(math.atan2(y, x))) for x, y in xy])

        arc(R_SHAFT, 0, 180, 1.0)
        arc(R_SHAFT, 180, 360, 1.0)
        half_root = math.degrees(math.asin(ROTOR_POLE_WIDTH / 2 / R_ROOT))
        half_tip = math.degrees(math.asin(ROTOR_POLE_WIDTH / 2 / r_rotor))
        for k in range(6):                                              # rotor poles
            c = angle + 60 * k
            line((R_ROOT, c - half_root), (r_rotor, c - half_tip), 1.0)
            line((R_ROOT, c + half_root), (r_rotor, c + half_tip), 1.0)
            arc(r_rotor, c - half_tip, c + half_tip, gap_step)
            arc(R_ROOT, c + half_root, c + 60 - half_root, 1.0)
        arc((r_rotor + R_BORE) / 2, 0, 360, gap_step)                   # middle of the air gap
        half = STATOR_POLE_ARC / 2
        for k in range(8):                                              # stator poles and half slots
            c = 45 * k
            arc(R_BORE, c - half, c + half, gap_step)
            arc(R_BORE, c + half, c + 22.5, gap_step * 1.6)
            arc(R_BORE, c + 22.5, c + 45 - half, gap_step * 1.6)
            line((R_BORE, c - half), (R_SLOT, c - half), 1.0)
            line((R_BORE, c + half), (R_SLOT, c + half), 1.0)
            line((R_BORE, c + 22.5), (R_SLOT, c + 22.5), 1.5)
            arc(R_SLOT, c + half, c + 22.5, 1.5)
            arc(R_SLOT, c + 22.5, c + 45 - half, 1.5)
        arc(R_OUTER, 0, 360, 3.0)
        arc(R_BOUNDARY, 0, 360, 6.0)

        at = lambda r, a: (r * math.cos(math.radians(a)), r * math.sin(math.radians(a)))
        regions = [[*at(0, 0), 1, 4], [*at(12.2, angle), ROTOR, 2.0], [*at(25, angle + 30), 3, 1.5],
                   [*at((r_rotor + 3 * R_BORE) / 4, 22.5), 4, 0.03], [*at(54, 22.5), STATOR, 3.0], [*at(70, 10), 6, 15]]
        for k in range(8):
            regions += [[*at(40, 45 * k + 16), FIRST_COIL + 2 * k, 2.5], [*at(40, 45 * k + 29), FIRST_COIL + 1 + 2 * k, 2.5]]
        mesh = triangle.triangulate(dict(vertices=np.array(points), segments=np.array(segments), regions=np.array(regions)), "pq28Aa")
        self.p, self.t = mesh["vertices"] * 1e-3, mesh["triangles"]
        self.region = mesh["triangle_attributes"].ravel().round().astype(int)

        x, y = self.p[self.t, 0], self.p[self.t, 1]
        b = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], 1)
        c = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], 1)
        double_area = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]
        self.area, self.gx, self.gy = double_area / 2, b / double_area[:, None], c / double_area[:, None]
        self.gg = self.gx[:, :, None] * self.gx[:, None, :] + self.gy[:, :, None] * self.gy[:, None, :]
        self.n = len(self.p)
        self.free = np.where(np.hypot(*self.p.T) < R_BOUNDARY * 1e-3 * 0.9999)[0]       # A = 0 on the outer boundary
        number = -np.ones(self.n, int)
        number[self.free] = np.arange(len(self.free))
        self.row, self.col = number[np.repeat(self.t, 3, 1)], number[np.tile(self.t, (1, 3))]
        self.inside = (self.row >= 0) & (self.col >= 0)
        self.iron = (self.region == ROTOR) | (self.region == STATOR)


def solve(angle, currents, opposite_polarity=True, excited=0, r_rotor=R_ROTOR):
    """Flux linkages of the four phases and co-energy with only one phase excited."""
    m = Mesh(angle, r_rotor)
    b_table, nu_table, d_nu_table, e_table = steel()
    polarity = [1] * 4 + [-1 if opposite_polarity else 1] * 4
    turns = np.zeros((4, m.n))                                          # turns density of each phase, at the nodes
    for k in range(8):
        for region, tooth, n in ((FIRST_COIL + 2 * k, k, -TURNS * polarity[k]),
                                 (FIRST_COIL + 1 + 2 * k, (k + 1) % 8, TURNS * polarity[(k + 1) % 8])):
            e = m.region == region
            np.add.at(turns[tooth % 4], m.t[e].ravel(), np.repeat(n * m.area[e] / 3 / m.area[e].sum(), 3))

    A, rows = np.zeros(m.n), []
    for current in currents:
        source = turns[excited] * current

        def residual(A):
            a = A[m.t]
            dx, dy = (a * m.gx).sum(1), (a * m.gy).sum(1)
            B = np.sqrt(dx * dx + dy * dy)
            nu, d_nu = np.full(len(B), 1 / MU0), np.zeros(len(B))
            nu[m.iron], d_nu[m.iron] = np.interp(B[m.iron], b_table, nu_table), np.interp(B[m.iron], b_table, d_nu_table)
            g = m.gx * dx[:, None] + m.gy * dy[:, None]
            r = np.zeros(m.n)
            np.add.at(r, m.t.ravel(), ((nu * m.area)[:, None] * g).ravel())
            return B, nu, d_nu, g, (r - source)[m.free]

        state = residual(A)
        norm, target = np.linalg.norm(state[4]), 1e-7 * np.linalg.norm(source[m.free])
        for _ in range(60):                                             # Newton iteration with step halving
            B, nu, d_nu, g, r = state
            K = ((nu * m.area)[:, None, None] * m.gg + 2 * (d_nu * m.area)[:, None, None] * g[:, :, None] * g[:, None, :]).reshape(len(B), 9)
            matrix = sp.csc_matrix((K[m.inside], (m.row[m.inside], m.col[m.inside])), shape=(len(m.free),) * 2)
            change = splu(matrix, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True)).solve(-r)
            step = 1.0
            while True:
                trial = A.copy()
                trial[m.free] += step * change
                new = residual(trial)
                if np.linalg.norm(new[4]) < norm or step < 0.05:
                    break
                step /= 2
            A, state, norm = trial, new, np.linalg.norm(new[4])
            if norm < target:
                break
        B, nu = state[0], state[1]
        energy = B * B / (2 * MU0)
        energy[m.iron] = np.interp(B[m.iron], b_table, e_table)
        co_energy = ((B * nu * B - energy) * m.area * STACK).sum()
        rows.append([angle, current, *(STACK * (turns @ A)), co_energy])
    return rows


if __name__ == "__main__":
    from multiprocessing import Pool
    currents = [0.5, 1, 2, 3, 5, 7.5, 10, 12.5, 15, 17.5, 20, 22.5, 25]
    columns = ["theta_deg", "I_A", "psi_A_Wb", "psi_B_Wb", "psi_C_Wb", "psi_D_Wb", "W_prime_J"]
    for name, r_rotor in (("independent_fe_table.csv", R_ROTOR), ("larger_gap_table.csv", R_BORE - 0.6158)):
        with Pool() as pool:
            result = pool.starmap(solve, [(float(a), currents, True, 0, r_rotor) for a in range(61)])
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
        pd.DataFrame([r for rows in result for r in rows], columns=columns).to_csv(path, index=False, float_format="%.10g")
