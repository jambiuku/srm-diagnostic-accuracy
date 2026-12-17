"""Simulation campaign: operating points, random draws, measuring chain and windows.

Every run has its own random seed, built from (campaign number, training or test set, operating point,
state, run number), so that each run can be repeated alone:

    from campaign import simulate_run
    info, windows = simulate_run(0, 5, 2, 7)     # training set, sixth operating point, state T2, run 7
"""
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.signal import lfilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from descriptors import NOMINAL, SAMPLE_TIME  # noqa: E402
from drive.drive import COLUMNS, Motor, library  # noqa: E402

CAMPAIGN = 20261216
TRAINING, TEST = 0, 1
RUNS = {TRAINING: 20, TEST: 10}                       # runs per state and operating point
OPERATING_POINTS = [(300, 1.0), (500, 1.0), (500, 2.0), (800, 1.0), (800, 2.0),
                    (1200, 1.0), (1200, 1.5), (1200, 2.0), (1500, 1.0), (1800, 1.0)]       # rpm, N m
STATES = range(9)                                     # 0 healthy, 1..8 = T1..T8
DELAYS_MS = [0, 5, 10, 20, 50]                        # waiting times after the fault
WINDOWS_MS = [5, 10, 20, 0]                           # window lengths; 0 = one electrical period (60 deg)
RATED_NOISE_DB = 50.0                                 # noise level below the nominal range
OTHER_NOISE_DB = (40, 30, 20, 10)

# first-order response of each channel: transducer 40 us to 90 %, speed 200 Hz, torque 1 kHz
TIME_CONSTANTS = np.array([0] * 4 + [40e-6 / np.log(10)] * 5 + [1 / (2 * np.pi * 200), 1 / (2 * np.pi * 1000)])

# Cases that test the assumed data (Section VI-C): changed parameters, flux table, recording after the fault (s)
VARIANTS = {
    "inertia_half": (dict(J=3.25e-4), "flux_table.csv", 1.0),
    "inertia_double": (dict(J=1.3e-3), "flux_table.csv", 1.0),
    "friction_zero": (dict(B=0.0), "flux_table.csv", 1.0),
    "friction_triple": (dict(B=3e-3), "flux_table.csv", 1.0),
    "independent_flux_table": ({}, "independent_fe_table.csv", 0.345),
    "measured_aligned_inductance": ({}, "larger_gap_table.csv", 1.0),
}

_motors = {}


def motor(table="flux_table.csv"):
    if table not in _motors:
        _motors[table] = Motor(os.path.join(HERE, "motor", table))
    return _motors[table]


def generators(split, point, state, run):
    """Two random generators per run: one for the physical draws, one for the measurement noise."""
    seed = np.random.SeedSequence([CAMPAIGN, split, point, state, run])
    return [np.random.default_rng(s) for s in seed.spawn(2)]


def draw(rng, speed, load):
    """Physical quantities that change from run to run."""
    u = rng.uniform
    return dict(
        speed=speed,
        T_load=load * u(0.95, 1.05),
        Vs=240 * u(0.95, 1.05),
        R=9.1 * u(1.0, 1.2),                                          # cold to 20 % above
        angle0=u(0, 60),
        t_fault=u(0.50, 0.60),
        Ct=10 ** u(np.log10(0.5e-9), np.log10(5e-9)),
        g=10 ** u(-6, np.log10(2e-5)) / 240,                          # 1 to 20 uA per device at 240 V
    )


def channels(o):
    """The eleven channels of descriptors.CHANNELS from the output of the drive."""
    c = COLUMNS.index
    return np.c_[o[:, c("iA"):c("iD") + 1], o[:, c("vB")], o[:, c("vtA_sensor2"):c("vtD_sensor2") + 1],
                 o[:, c("speed")], o[:, c("torque")]].astype(np.float64)


def measure(x, rng, noise_db=RATED_NOISE_DB):
    """Measuring chain: response time, additive white noise referred to the nominal range, 12-bit quantization."""
    y = x.copy()
    for j, tau in enumerate(TIME_CONSTANTS):
        if tau > 0:
            a = np.exp(-SAMPLE_TIME / tau)
            y[:, j] = lfilter([1 - a], [1, -a], x[:, j], zi=[a * x[0, j]])[0]
    y += rng.standard_normal(y.shape) * NOMINAL * 10 ** (-noise_db / 20)
    step = 2.8 * NOMINAL / 4096
    return np.clip(np.round(y / step) * step, -1.4 * NOMINAL, 1.4 * NOMINAL)


class WindowStatistics:
    """Mean, mean square, maximum and minimum of y[a:b]."""

    def __init__(self, y):
        zero = np.zeros(y.shape[1])
        self.y = y
        self.sum = np.vstack([zero, np.cumsum(y, 0)])
        self.sum_of_squares = np.vstack([zero, np.cumsum(y * y, 0)])

    def __call__(self, a, b):
        n = b - a
        return np.r_[(self.sum[b] - self.sum[a]) / n, (self.sum_of_squares[b] - self.sum_of_squares[a]) / n,
                     self.y[a:b].max(0), self.y[a:b].min(0)].reshape(4, -1)


def simulate_run(split, point, state, run, variant=None):
    """One run from standstill. Returns its description and the statistics of all its windows."""
    changes, table, recording = VARIANTS[variant] if variant else ({}, "flux_table.csv", 0.345)
    speed, load = OPERATING_POINTS[point]
    rng_physics, rng_noise = generators(split, point, state, run)
    p = draw(rng_physics, speed, load)
    tf = p["t_fault"]
    o = motor(table).simulate(fault=state, t_end=tf + recording, t_record=tf - 0.050, **p, **changes)
    n = len(o)
    t = float(o[0, 0]) + np.arange(n) * SAMPLE_TIME
    angle = np.unwrap(o[:, COLUMNS.index("angle")].astype(float), period=360.0)
    statistics = WindowStatistics(measure(channels(o), rng_noise))

    after_fault = lambda ms: int(round((tf + ms * 1e-3 - t[0]) / SAMPLE_TIME))
    one_period_later = lambda i: int(np.searchsorted(angle, angle[i] + 60.0))
    one_period_earlier = lambda i: int(np.searchsorted(angle, angle[i] - 60.0))

    main, i = [], after_fault(50)                    # eight consecutive windows of one electrical period
    for _ in range(8):
        j = one_period_later(i)
        assert j < n
        main.append((i, j))
        i = j
    windows = dict(
        main=main,
        ten_ms=[(after_fault(50) + 500 * k, after_fault(50) + 500 * (k + 1)) for k in range(8)],
        grid=[(after_fault(d), one_period_later(after_fault(d)) if w == 0 else after_fault(d) + int(w * 50))
              for d in DELAYS_MS for w in WINDOWS_MS],
        before=[(one_period_earlier(after_fault(0)), after_fault(0))],
    )
    if split == TEST:                                # window that slides in steps of 1 ms, for the latency
        windows["sliding"] = [(one_period_earlier(after_fault(ms)), after_fault(ms)) for ms in range(121)]
    result = {name: (np.array([statistics(a, b) for a, b in w], np.float32), np.array([b - a for a, b in w], np.int32))
              for name, w in windows.items()}

    c, steady = COLUMNS.index, t > tf + 0.05
    currents = o[:, c("iA"):c("iD") + 1]
    info = dict(split=split, point=point, rpm=speed, load=load, state=state, run=run, **p,
                speed_before=float(o[t < tf, c("speed")].mean()), speed_after=float(o[steady, c("speed")].mean()),
                speed_min=float(o[steady, c("speed")].min()), I_rms=float(np.sqrt((currents[steady] ** 2).mean())),
                I_peak=float(currents.max()), torque=float(o[steady, c("torque")].mean()), v_bus=float(o[steady, c("v_bus")].mean()))
    return info, result


def simulate_noise(split, point, state, run):
    """The eight main windows of the same run with stronger noise on the waveforms: (4 levels, 8, 4, 11)."""
    speed, load = OPERATING_POINTS[point]
    p = draw(generators(split, point, state, run)[0], speed, load)
    tf = p["t_fault"]
    o = motor().simulate(fault=state, t_end=tf + 0.345, t_record=tf + 0.045, **p)
    angle = np.unwrap(o[:, COLUMNS.index("angle")].astype(float), period=360.0)
    x, i, windows = channels(o), int(round((tf + 0.05 - float(o[0, 0])) / SAMPLE_TIME)), []
    for _ in range(8):
        j = int(np.searchsorted(angle, angle[i] + 60.0))
        windows.append((i, j))
        i = j
    out = []
    for level, seed in zip(OTHER_NOISE_DB, np.random.SeedSequence([7, split, point, state, run]).spawn(4)):
        statistics = WindowStatistics(measure(x, np.random.default_rng(seed), level))
        out.append([statistics(a, b) for a, b in windows])
    return np.array(out, np.float32)


def all_runs(split):
    return [(split, p, s, r) for p in range(len(OPERATING_POINTS)) for s in STATES for r in range(RUNS[split])]


def _call(task):
    function, arguments = task
    return function(*arguments)


def in_parallel(function, arguments, processes=None, chunk=10):
    library()                                        # compile once, before the processes start
    with ProcessPoolExecutor(processes or min(os.cpu_count(), 60), mp_context=mp.get_context("spawn")) as pool:
        return list(pool.map(_call, [(function, a) for a in arguments], chunksize=chunk))


def build(split, folder):
    """Simulate all runs of the training or test campaign and save them."""
    name = "training" if split == TRAINING else "test"
    results = in_parallel(simulate_run, all_runs(split))
    pd.DataFrame([r[0] for r in results]).to_csv(os.path.join(folder, f"{name}_runs.csv"), index=False)
    arrays = {}
    for key in results[0][1]:
        arrays[key] = np.stack([r[1][key][0] for r in results])
        arrays[key + "_samples"] = np.stack([r[1][key][1] for r in results])
    np.savez_compressed(os.path.join(folder, f"{name}_windows.npz"), **arrays)


def build_noise(folder):
    """Save the main windows at the four stronger noise levels."""
    np.savez_compressed(os.path.join(folder, "noise_windows.npz"),
                        training=np.stack(in_parallel(simulate_noise, all_runs(TRAINING))),
                        test=np.stack(in_parallel(simulate_noise, all_runs(TEST))))
