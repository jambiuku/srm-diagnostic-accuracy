"""Python interface of the drive simulation (drive.c).

The C code is compiled at first use. Any of these compilers will do: gcc, clang, or the one that
`pip install ziglang` brings (no administrator rights needed, also for Windows). To name another one,
set the environment variable CC. By hand:
    Linux / macOS:  gcc -O3 -march=native -shared -fPIC -o libdrive.so drive.c -lm
    Windows:        gcc -O3 -march=native -shared -o libdrive.dll drive.c -lm
"""
import ctypes
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline, PchipInterpolator

HERE = os.path.dirname(os.path.abspath(__file__))


def _compiled_library():
    """Path of the compiled drive.c; compiles it if there is no library or drive.c is newer."""
    windows = sys.platform == "win32"
    path, source = os.path.join(HERE, "libdrive.dll" if windows else "libdrive.so"), os.path.join(HERE, "drive.c")
    if os.path.exists(path) and os.path.getmtime(path) >= os.path.getmtime(source):
        return path
    compilers = [[os.environ["CC"]]] if os.environ.get("CC") else [["gcc"], ["clang"], [sys.executable, "-m", "ziglang", "cc"]]
    options = ["-O3", "-shared"] + ([] if windows else ["-fPIC"]) + ["-o", path, source, "-lm"]
    messages = []
    for compiler in compilers:
        for processor in (["-march=native"], []):                       # the second one where the first is not known
            try:
                done = subprocess.run(compiler + processor + options, capture_output=True, text=True)
            except OSError:
                messages.append(f"{compiler[0]}: not found")
                break
            if done.returncode == 0:
                return path
            messages.append(f"{' '.join(compiler[-2:])}: {done.stderr.strip()[-300:]}")
    raise RuntimeError("drive.c could not be compiled. Install a C compiler, for example with: pip install ziglang\n" + "\n".join(messages))


_loaded = None


def library():
    """The compiled drive.c, loaded once per process."""
    global _loaded
    if _loaded is None:
        _loaded = ctypes.CDLL(_compiled_library())
        floats, doubles = (np.ctypeslib.ndpointer(dtype=t, flags="C") for t in (np.float32, np.float64))
        _loaded.drive.restype = ctypes.c_long
        _loaded.drive.argtypes = [floats, doubles, ctypes.c_int, floats, ctypes.c_long]
    return _loaded


# parameters of drive.c, in its order, with their default values
PARAMETERS = dict(
    Vs=240,           # supply voltage (V)
    ripple=6,         # amplitude of the supply ripple (V)
    f_ripple=120,     # its frequency (Hz)
    R_source=0.5,     # source resistance (ohm)
    C_bus=1e-3,       # bus capacitor (F)
    Vce0=1.0,         # IGBT: threshold voltage (V)
    Rce=0.05,         #       slope resistance (ohm)
    Vf0=0.9,          # diode: threshold voltage (V)
    Rf=0.05,          #        slope resistance (ohm)
    R=9.1,            # winding resistance (ohm)
    J=6.5e-4,         # moment of inertia of rotor, coupling and load (kg m2)
    B=1e-3,           # viscous friction (N m s/rad)
    T_load=1.0,       # load torque (N m)
    speed=1200,       # speed reference (rpm)
    Kp=0.3,           # speed controller, proportional gain (A s/rad)
    Ki=6,             #                   integral gain (A/rad)
    I_limit=4,        # current limit (A)
    band=0.1,         # hysteresis band, +- (A)
    angle_on=28,      # turn-on angle from the aligned position (deg)
    angle_off=56,     # turn-off angle (deg)
    angle0=0,         # initial rotor position (deg)
    t_end=0.95,       # duration (s)
    dt=1e-6,          # integration step (s)
    control_every=10, # steps per control period
    t_record=0.48,    # start of the recording (s)
    fault=0,          # 0 healthy; 1, 3, 5, 7 upper and 2, 4, 6, 8 lower switch of phase A, B, C, D open
    t_fault=0.5,      # fault instant (s)
    coupling=1,       # flux linkage between phases: 1 on, 0 off
    Ct=2e-9,          # terminal capacitance (F)
    g=1 / 24e6,       # leakage conductance of one blocking device (S)
    g_sensor1=0,      # conductance of the first terminal voltage sensor (S)
    g_sensor2=1 / 25e3,  # conductance of the second one (S); this is the sensor of the campaign
    ideal_bus=0,
    fixed_speed=0,
)

COLUMNS = (["t"] + [f"i{p}" for p in "ABCD"] + [f"vt{p}_sensor1" for p in "ABCD"] + [f"vt{p}_sensor2" for p in "ABCD"]
           + ["vB", "v_bus", "speed"] + [f"gates{p}" for p in "ABCD"] + ["torque", "angle"])


class Motor:
    """Flux linkages psi_A..psi_D of a motor with only phase A excited, as a function of the rotor
    angle (0 deg: phase A aligned) and of the current. Torque comes from the co-energy of the same flux."""

    def __init__(self, table):
        table = pd.read_csv(table) if isinstance(table, str) else table
        i = np.r_[0, np.sort(table.I_A.unique())]
        angle = np.sort(table.theta_deg.unique())
        current_grid, angle_grid = np.linspace(0, 25, 251), np.linspace(0, 60, 241)
        psi = {x: np.c_[np.zeros(61), table.pivot(index="theta_deg", columns="I_A", values=f"psi_{x}_Wb").values]
               for x in "ABCD"}
        # symmetry of the machine about the aligned position; opposite poles have opposite polarity
        own = (psi["A"] + psi["A"][::-1]) / 2
        to_B = (psi["B"] - psi["D"][::-1]) / 2
        to_D = (psi["D"] - psi["B"][::-1]) / 2
        to_C = (psi["C"] - psi["C"][::-1]) / 2

        def refine(m):
            """values, derivative by current, derivative by angle (rad) on the fine grid"""
            f = PchipInterpolator(i, m, axis=1)
            value, slope = f(current_grid), f.derivative()(current_grid)
            for x in (value, slope):
                x[0] = x[-1] = (x[0] + x[-1]) / 2
            a = CubicSpline(angle, value, axis=0, bc_type="periodic")
            b = CubicSpline(angle, slope, axis=0, bc_type="periodic")
            return a(angle_grid), b(angle_grid), a(angle_grid, 1) * 180 / np.pi

        self.psi, d_current, d_angle = refine(own)
        self.torque = np.c_[np.zeros(241), np.cumsum((d_angle[:, 1:] + d_angle[:, :-1]) / 2 * 0.1, axis=1)]
        mutual = [refine(x) for x in (to_D, to_C, to_B)]
        self._table = np.ascontiguousarray(np.stack(
            [d_current, d_angle, self.torque] + [m[1] for m in mutual] + [m[2] for m in mutual], axis=2).astype(np.float32))
        # sign of the flux that phase j sends into phase k, from the polarity N-N-N-N-S-S-S-S of the eight poles
        place = [0, 3, 2, 1]
        self._sign = np.array([[1.0 if place[k] >= place[j] else -1.0 for j in range(4)] for k in range(4)]).ravel()

    def simulate(self, every=20, **changes):
        """Simulate one run; `changes` replaces values of PARAMETERS. Returns one row every `every` steps, see COLUMNS."""
        unknown = set(changes) - set(PARAMETERS)
        if unknown:
            raise KeyError(f"unknown parameter: {sorted(unknown)}")
        q = {**PARAMETERS, **changes}
        q["speed"] = q["speed"] * np.pi / 30
        rows = int((q["t_end"] - q["t_record"]) / q["dt"] / every) + 2
        out = np.zeros((rows, len(COLUMNS)), np.float32)
        p = np.r_[np.array([q[name] for name in PARAMETERS], float), self._sign]
        n = library().drive(self._table, p, every, out, rows)
        return out[:n]
