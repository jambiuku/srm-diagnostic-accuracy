"""Voltage of the floating terminal: waveforms, separation of the states against sensor resistance,
leakage, capacitance, speed and window length (Section V-C of the paper)."""
import numpy as np
import pandas as pd

from campaign import in_parallel, motor
from descriptors import SAMPLE_TIME
from drive.drive import COLUMNS

SPEEDS = (300, 500, 800, 1200, 1500, 1800)
SENSOR_PAIRS = ((1e4, 2.5e4), (1e5, 1e6), (1e7, 1e12))        # ohm; two sensors are computed in one run
column = COLUMNS.index


def _angle(o):
    return np.unwrap(o[:, column("angle")].astype(float), period=360.0)


def _period_means(x, angle, first=0):
    """Mean of x over one electrical period for every starting sample."""
    c = np.r_[0, np.cumsum(x.astype(float))]
    i = np.arange(first, int(np.searchsorted(angle, angle[-1] - 60.0)))
    j = np.searchsorted(angle, angle[i] + 60.0)
    return (c[j] - c[i]) / (j - i)


def levels(speed, Ct_nF, leakage_uA, R1, R2, ripple=6, f_ripple=120, coupling=1):
    """Range of the mean terminal voltage of phase A: healthy, upper open, lower open; two sensor resistances."""
    level = {}
    for state in (0, 1, 2):
        o = motor().simulate(speed=speed, T_load=1.0, angle0=10, Ct=Ct_nF * 1e-9, g=leakage_uA * 1e-6 / 240, fault=state,
                             t_end=0.85, t_record=0.54, g_sensor1=1 / R1, g_sensor2=1 / R2, ripple=ripple,
                             f_ripple=f_ripple, coupling=coupling)
        for s in (1, 2):
            m = _period_means(o[:, column(f"vtA_sensor{s}")], _angle(o), first=int(0.01 / SAMPLE_TIME))
            level[s, state] = (m.min(), m.max())
    rows = []
    for s, Rs in ((1, R1), (2, R2)):
        healthy, upper, lower = (level[s, k] for k in (0, 1, 2))
        rows.append(dict(rpm=speed, Ct_nF=Ct_nF, leakage_uA=leakage_uA, Rs_ohm=Rs, ripple=ripple, f_ripple=f_ripple, coupling=coupling,
                         upper_max=upper[1], healthy_min=healthy[0], healthy_max=healthy[1], lower_min=lower[0],
                         upper_lower=lower[0] - upper[1],
                         all_states=min(healthy[0] - upper[1], lower[0] - healthy[1])))
    return rows


def parasitic_sweep():
    grid = [(n, C, leak, *pair, 6, 120) for n in SPEEDS for C in (0.5, 2, 10) for leak in (1, 10, 100) for pair in SENSOR_PAIRS]
    bus = [(n, 2, 10, 2.5e4, 1e6, r, f) for n in SPEEDS for r, f in ((0, 120), (12, 120), (24, 120), (24, 5), (48, 5))]
    tasks = [(*a, 1) for a in grid + bus] + [(*a, 0) for a in grid]
    return pd.DataFrame([row for rows in in_parallel(levels, tasks, chunk=4) for row in rows])


def waveform(speed=1200, load=1.0):
    """Phase A in steady state after the fault, from turn-on, over three electrical periods (10 uA, 2 nF)."""
    out = {}
    for state in (0, 1, 2):
        o = motor().simulate(every=2, speed=speed, T_load=load, g=10e-6 / 240, fault=state, t_end=0.72, t_record=0.65)
        angle = _angle(o)
        start = np.ceil((angle[0] - 28) / 60) * 60 + 28
        a, b = np.searchsorted(angle, [start, start + 180])
        out[state] = pd.DataFrame(dict(angle=angle[a:b] - start, current=o[a:b, column("iA")], no_load=o[a:b, column("vtA_sensor1")],
                                       sensor_25k=o[a:b, column("vtA_sensor2")]))
    return out


def separation_by_window(speed):
    """Smallest difference between lower and upper open over all positions of the window; 25 kohm sensor."""
    level = {}
    for state in (1, 2):
        o = motor().simulate(speed=speed, T_load=1.0, angle0=10, g=10e-6 / 240, fault=state, t_end=0.95, t_record=0.60)
        x = o[:, column("vtA_sensor2")]
        c = np.r_[0, np.cumsum(x.astype(float))]
        means = [_period_means(x, _angle(o))] + [(c[w:] - c[:-w]) / w for w in (250, 500, 1000)]
        level[state] = [(m.min(), m.max()) for m in means]
    return [speed] + [level[2][k][0] - level[1][k][1] for k in range(4)]


def window_sweep():
    speeds = list(range(300, 1201, 50)) + list(range(1300, 1801, 100))
    return pd.DataFrame(in_parallel(separation_by_window, [(n,) for n in speeds], chunk=1),
                        columns=["rpm", "one_period", "5ms", "10ms", "20ms"])
