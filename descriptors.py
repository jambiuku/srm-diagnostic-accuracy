"""Descriptors, sensor sets, classifiers and decision rules."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

CHANNELS = ["iA", "iB", "iC", "iD", "vB", "vAt", "vBt", "vCt", "vDt", "speed", "torque"]
NOMINAL = np.array([5, 5, 5, 5, 250, 250, 250, 250, 250, 2000, 5.0])   # nominal range (A, V, rpm, N m)
SAMPLE_TIME = 20e-6                                                    # s
COMMANDED_FRACTION = 28 / 60                                           # D in the paper

SENSOR_SETS = {                                    # columns of CHANNELS
    "S8": [0, 1, 2, 4, 7, 8, 9, 10],               # original eight sensors
    "S10": [0, 1, 2, 4, 7, 8, 9, 10, 5, 6],        # ... plus vAt and vBt
    "V": [5, 6, 7, 8],                             # four terminal voltages
    "VI": [5, 6, 7, 8, 0, 1, 2, 3],                # four terminal voltages and four phase currents (recommended)
}

# States: 0 healthy, 1..8 = T1..T8. A window is stored as four statistics per channel:
MEAN, MEAN_SQUARE, MAXIMUM, MINIMUM = range(4)


def descriptors(statistics, samples, channels):
    """Mean, rms, standard deviation, energy and crest factor of each channel.

    statistics: (..., 4, 11) mean, mean square, maximum and minimum of each window; samples: window length."""
    s = np.asarray(statistics)[..., channels].astype(np.float64)
    mean, mean_square, high, low = (s[..., k, :] for k in range(4))
    rms = np.sqrt(np.maximum(mean_square, 0))
    std = np.sqrt(np.maximum(mean_square - mean * mean, 0))
    energy = mean_square * (np.asarray(samples)[..., None] * SAMPLE_TIME)
    crest = np.maximum(abs(high), abs(low)) / np.maximum(rms, 1e-9)
    x = np.concatenate([mean, rms, std, energy, crest], -1)
    return x.reshape(-1, x.shape[-1]).astype(np.float32)


def classifier(name, seed=0, jobs=2):
    """The three classifiers of the paper. Their settings were fixed before the campaign."""
    if name == "RF":
        return RandomForestClassifier(300, min_samples_leaf=10, max_features="sqrt", n_jobs=jobs, random_state=seed)
    if name == "KNN":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(7, metric="manhattan", n_jobs=jobs))
    return make_pipeline(StandardScaler(), SVC(kernel="poly", degree=3, C=1000, gamma=0.1, cache_size=1500))


def _currents_voltages(statistics):
    s = np.asarray(statistics, float)
    return np.sqrt(s[..., MEAN_SQUARE, :4]), s[..., MEAN, 5:9]          # rms currents, mean terminal voltages


def rule_voltages_currents(statistics, fraction=0.30, V_dc=240.0):
    """No training. The phase with the lowest rms current is open if that current is below 30 % of the median
    of the four; its mean terminal voltage names the switch (threshold D V_dc / 2)."""
    current, voltage = _currents_voltages(statistics)
    k = current.argmin(-1)
    lowest = np.take_along_axis(current, k[..., None], -1)[..., 0]
    v = np.take_along_axis(voltage, k[..., None], -1)[..., 0]
    switch = np.where(v > COMMANDED_FRACTION * V_dc / 2, 2 * k + 2, 2 * k + 1)
    return np.where(lowest >= fraction * np.median(current, -1), 0, switch)


def rule_voltages(statistics, low=12.0, high=100.0):
    """No training, voltages only: below 12 V the upper switch is open, above 100 V the lower one."""
    _, voltage = _currents_voltages(statistics)
    k_low, k_high = voltage.argmin(-1), voltage.argmax(-1)
    return np.where(voltage.min(-1) < low, 2 * k_low + 1, np.where(voltage.max(-1) > high, 2 * k_high + 2, 0))


def rule_with_check(statistics):
    """Rule on voltages and currents that compares both quantities of each phase. 9 = sensor fault reported."""
    current, voltage = _currents_voltages(statistics)
    no_current = current < 0.30 * np.median(current, -1)[..., None]
    upper, lower = voltage < 12, voltage > 100
    out_of_range = (current > 1.35 * NOMINAL[:4]).any(-1) | (voltage > 1.35 * NOMINAL[5:9]).any(-1)
    contradiction = (no_current & ~upper & ~lower).any(-1) | (~no_current & (upper | lower)).any(-1) | (no_current.sum(-1) > 1)
    k = no_current.argmax(-1)
    v = np.take_along_axis(voltage, k[..., None], -1)[..., 0]
    state = np.where(no_current.sum(-1) == 1, np.where(v > 100, 2 * k + 2, 2 * k + 1), 0)
    return np.where(out_of_range | contradiction, 9, state)
