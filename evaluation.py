"""Evaluation of the diagnostic functions: procedures, waiting time and latency, sensor subsets,
robustness, failed sensors and Monte Carlo evaluation of the transducer errors."""
import os

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.model_selection import StratifiedKFold

from campaign import DELAYS_MS, OPERATING_POINTS, OTHER_NOISE_DB, TEST, VARIANTS, WINDOWS_MS, all_runs, in_parallel, simulate_run
from descriptors import (NOMINAL, SENSOR_SETS, classifier, descriptors, rule_voltages, rule_voltages_currents, rule_with_check)

POINT_NAMES = [f"{n}/{load:g}" for n, load in OPERATING_POINTS]
SPEED_OF_POINT = np.array([n for n, _ in OPERATING_POINTS])
CLASSIFIERS = ("RF", "KNN", "SVM")
PROCEDURES = ("random", "run_grouped", "LOCO", "LOSO")


class Data:
    """Windows, states and runs of both campaigns."""

    def __init__(self, folder):
        self.folder = folder
        load = lambda name: dict(np.load(os.path.join(folder, name)))
        self.train, self.test = load("training_windows.npz"), load("test_windows.npz")
        self.train_runs = pd.read_csv(os.path.join(folder, "training_runs.csv"))
        self.test_runs = pd.read_csv(os.path.join(folder, "test_runs.csv"))
        eight = lambda v: np.repeat(np.asarray(v), 8)                 # eight windows per run
        self.y, self.point, self.run = (eight(self.train_runs[c]) for c in ("state", "point", "run"))
        self.y_test, self.point_test = (eight(self.test_runs[c]) for c in ("state", "point"))
        self._frozen = {}

    def X(self, sensors, which="main", test=False):
        w = self.test if test else self.train
        return descriptors(w[which], w[which + "_samples"], SENSOR_SETS[sensors])

    def frozen(self, sensors, name):
        """Function trained on all training runs."""
        if (sensors, name) not in self._frozen:
            self._frozen[sensors, name] = classifier(name).fit(self.X(sensors), self.y)
        return self._frozen[sensors, name]


# --------------------------------------------------------------------------- evaluation procedures
def folds(data, procedure):
    """Training and test indices of every fold."""
    if procedure == "random":                                         # windows, whatever their run
        s = StratifiedKFold(5, shuffle=True, random_state=0)
        return list(s.split(data.y, data.point * 9 + data.y))
    group = {"run_grouped": data.run % 5,                             # run r goes to fold r mod 5
             "LOCO": data.point,                                      # one operating point left out
             "LOSO": SPEED_OF_POINT[data.point]}[procedure]           # one speed left out
    return [(np.where(group != g)[0], np.where(group == g)[0]) for g in np.unique(group)]


def type_A_uncertainty(fold_accuracies):
    """Corrected variance of Nadeau and Bengio for K-fold cross-validation."""
    a = np.asarray(fold_accuracies)
    return np.sqrt((1 / len(a) + 1 / (len(a) - 1)) * a.var(ddof=1))


def cross_validation(data, sensors, name, procedure):
    """Prediction for every window by the function that was trained without its fold."""
    X, prediction = data.X(sensors), np.full(len(data.y), -1)
    for train, test in folds(data, procedure):
        prediction[test] = classifier(name).fit(X[train], data.y[train]).predict(X[test])
    return prediction


def function_per_point(data, sensors, name="RF"):
    """Run-grouped evaluation with a separate function for each operating point."""
    X, prediction = data.X(sensors), np.full(len(data.y), -1)
    for p in range(len(OPERATING_POINTS)):
        for f in range(5):
            train = np.where((data.point == p) & (data.run % 5 != f))[0]
            test = np.where((data.point == p) & (data.run % 5 == f))[0]
            prediction[test] = classifier(name).fit(X[train], data.y[train]).predict(X[test])
    return prediction


def procedures(data):
    """Accuracy (%) of every procedure, sensor set and classifier; predictions are returned too."""
    rows, predictions = [], {}
    for sensors in SENSOR_SETS:
        for name in CLASSIFIERS:
            for procedure in PROCEDURES:
                p = cross_validation(data, sensors, name, procedure)
                predictions[sensors, name, procedure] = p
                ok = p == data.y
                u = type_A_uncertainty([ok[t].mean() for _, t in folds(data, procedure)]) if procedure in ("random", "run_grouped") else np.nan
                rows.append([sensors, name, procedure, 100 * ok.mean(), 100 * u] + [100 * ok[data.point == k].mean() for k in range(10)])
            p = data.frozen(sensors, name).predict(data.X(sensors, test=True))
            predictions[sensors, name, "test"] = p
            ok = p == data.y_test
            rows.append([sensors, name, "independent_test", 100 * ok.mean(), np.nan] + [100 * ok[data.point_test == k].mean() for k in range(10)])
    for sensors in ("S8", "VI"):
        p = function_per_point(data, sensors)
        predictions[sensors, "RF", "per_point"] = p
        rows.append([sensors, "RF", "function_per_point", 100 * (p == data.y).mean(), np.nan] + [100 * (p == data.y)[data.point == k].mean() for k in range(10)])
    return pd.DataFrame(rows, columns=["sensors", "classifier", "procedure", "accuracy", "u_A"] + POINT_NAMES), predictions


def interval_by_runs(correct, seed=11, repeats=5000):
    """Standard error and 95 % interval (%) of the accuracy by resampling runs, not windows."""
    rng, per_run = np.random.default_rng(seed), np.asarray(correct, float).reshape(-1, 8).mean(1)
    m = np.array([per_run[rng.integers(0, len(per_run), len(per_run))].mean() for _ in range(repeats)])
    return 100 * m.std(ddof=1), 100 * np.quantile(m, 0.025), 100 * np.quantile(m, 0.975)


def lower_bound(runs, alpha=0.05):
    """One-sided Clopper-Pearson bound when none of the runs has an error."""
    return alpha ** (1 / runs)


def false_alarms_before_fault(data):
    return pd.DataFrame([[s, c, int((data.frozen(s, c).predict(data.X(s, "before", test=True)) != 0).sum())]
                         for s in SENSOR_SETS for c in CLASSIFIERS], columns=["sensors", "classifier", "windows_called_faulty_of_900"])


def accuracy_with_priors(recall, priors, weights):
    """Equation (1): recall[operating point, state], state probabilities and operating-point weights."""
    return (np.asarray(weights)[:, None] * np.asarray(priors)[None] * recall).sum()


# --------------------------------------------------------------------------- waiting time, window length, latency
def ten_ms_windows(data):
    rows = []
    for sensors in SENSOR_SETS:
        p = classifier("RF").fit(data.X(sensors, "ten_ms"), data.y).predict(data.X(sensors, "ten_ms", test=True))
        rows.append([sensors, "RF"] + [100 * (p == data.y_test)[data.point_test == k].mean() for k in range(10)])
    for sensors, rule in (("VI", rule_voltages_currents), ("V", rule_voltages)):
        p = rule(data.test["ten_ms"]).ravel()
        rows.append([sensors, "rule"] + [100 * (p == data.y_test)[data.point_test == k].mean() for k in range(10)])
    return pd.DataFrame(rows, columns=["sensors", "classifier"] + POINT_NAMES)


def delay_and_window(data, sensors="VI"):
    """Accuracy for each waiting time and window length; one RF per window length, trained with all waiting times."""
    state, slow, rows = data.test_runs.state.values, data.test_runs.rpm.values <= 500, []
    for w, length in enumerate(WINDOWS_MS):
        k = [d * len(WINDOWS_MS) + w for d in range(len(DELAYS_MS))]
        c = SENSOR_SETS[sensors]
        f = classifier("RF").fit(descriptors(data.train["grid"][:, k], data.train["grid_samples"][:, k], c), np.repeat(data.train_runs.state.values, len(k)))
        for d, j in zip(DELAYS_MS, k):
            ok = f.predict(descriptors(data.test["grid"][:, [j]], data.test["grid_samples"][:, [j]], c)) == state
            rows.append([sensors, length or "one period", d, 100 * ok[slow].mean(), 100 * ok[~slow].mean()])
    return pd.DataFrame(rows, columns=["sensors", "window_ms", "delay_ms", "accuracy_300_500rpm", "accuracy_800_1800rpm"])


def latency(data):
    """Time after the fault until the decision is correct and stays correct; one decision per ms."""
    w, n, state = data.test["sliding"], data.test["sliding_samples"], data.test_runs.state.values
    decide = {"rule VI": rule_voltages_currents(w)}
    for s in ("VI", "S10"):
        decide[f"RF {s}"] = data.frozen(s, "RF").predict(descriptors(w, n, SENSOR_SETS[s])).reshape(w.shape[:2])
    rows = []
    for name, d in decide.items():
        ok = d == state[:, None]
        last_error = np.array([np.max(np.where(~r)[0], initial=-1) + 1 for r in ok])
        wrong_switch = ((d != 0) & ~ok).any(1)
        false_faults = int((d[state == 0] != 0).sum())
        for speed in np.unique(data.test_runs.rpm):
            q = (state > 0) & (data.test_runs.rpm.values == speed)
            rows.append([name, speed, np.median(last_error[q]), last_error[q].max(), last_error[q].max() / (1e4 / speed), 100 * wrong_switch[q].mean(), false_faults])
    return pd.DataFrame(rows, columns=["method", "rpm", "median_ms", "worst_ms", "worst_periods", "runs_with_wrong_switch_on_the_way_%", "false_faults_in_healthy_runs"])


# --------------------------------------------------------------------------- sensor subsets
SUBSETS = [("speed, torque", [9, 10], None), ("iA iB iC", [0, 1, 2], None), ("iA iB iC iD", [0, 1, 2, 3], 4),
           ("four currents, vAt", [0, 1, 2, 3, 5], 3), ("four currents, vAt vBt", [0, 1, 2, 3, 5, 6], 2), ("four currents, vAt vBt vCt", [0, 1, 2, 3, 5, 6, 7], 1),
           ("VI: four currents, four voltages", SENSOR_SETS["VI"], 0), ("iA iB iC, four voltages", [0, 1, 2, 5, 6, 7, 8], 0), ("V: four voltages", SENSOR_SETS["V"], 0),
           ("S8: original eight", SENSOR_SETS["S8"], 2), ("S8 and iD", SENSOR_SETS["S8"] + [3], 2), ("S8 and vAt", SENSOR_SETS["S8"] + [5], 1), ("S10", SENSOR_SETS["S10"], 0)]


def sensor_subsets(data):
    """RF accuracy and bound 1 - m/9, with m phases without a terminal-to-rail voltage."""
    rows = []
    for name, channels, m in SUBSETS:
        X = descriptors(data.train["main"], data.train["main_samples"], channels)
        Xt = descriptors(data.test["main"], data.test["main_samples"], channels)
        p = np.full(len(data.y), -1)
        for a, b in folds(data, "run_grouped"):
            p[b] = classifier("RF").fit(X[a], data.y[a]).predict(X[b])
        ok = classifier("RF").fit(X, data.y).predict(Xt) == data.y_test
        rows.append([name, len(channels), np.nan if m is None else 100 * (1 - m / 9), 100 * (p == data.y).mean(), 100 * ok.mean(), *interval_by_runs(ok)[1:]])
    return pd.DataFrame(rows, columns=["channels", "number", "bound", "run_grouped", "test", "test_low", "test_high"])


# --------------------------------------------------------------------------- robustness
def gain_offset(statistics, gain, offset):
    """Statistics of y' = (1 + gain) y + offset. Exact for mean, mean square, maximum and minimum."""
    s, a = np.asarray(statistics, np.float64), 1 + np.asarray(gain)
    mean, square, high, low = (s[..., k, :] for k in range(4))
    return np.stack([a * mean + offset, a * a * square + 2 * a * offset * mean + offset * offset, a * high + offset, a * low + offset], -2)


def decide(data, sensors, name, statistics, samples):
    if name == "rule":
        return (rule_voltages_currents if sensors == "VI" else rule_voltages)(statistics).ravel()
    return data.frozen(sensors, name).predict(descriptors(statistics, samples, SENSOR_SETS[sensors]))


METHODS = [(s, c) for s in SENSOR_SETS for c in CLASSIFIERS] + [("V", "rule"), ("VI", "rule")]


def beyond_rated_conditions(data, noise):
    """Accuracy (%) of the frozen functions with stronger noise, gain errors and offsets."""
    w, n, y, rng = data.test["main"], data.test["main_samples"], data.y_test, np.random.default_rng(5)
    two, y_two, rows = slice(0, 8, 4), np.repeat(data.test_runs.state.values, 2), []
    sign = lambda: rng.choice([-1, 1], 11)
    for s, c in METHODS:
        row = [s, c, (decide(data, s, c, w, n) == y).mean()] + [(decide(data, s, c, noise["test"][:, k], n) == y).mean() for k in range(4)]
        for g in (0.02, 0.05, 0.10):
            row.append(np.mean([(decide(data, s, c, gain_offset(w[:, two], g * sign(), 0.0), n[:, two]) == y_two).mean() for _ in range(10)]))
        for o in (0.01, 0.02, 0.05):
            row.append(np.mean([(decide(data, s, c, gain_offset(w[:, two], 0.0, o * NOMINAL * sign()), n[:, two]) == y_two).mean() for _ in range(10)]))
        rows.append(row[:2] + [100 * v for v in row[2:]])
    names = ["rated"] + [f"noise_{d}dB" for d in OTHER_NOISE_DB] + ["gain_2%", "gain_5%", "gain_10%", "offset_1%", "offset_2%", "offset_5%"]
    return pd.DataFrame(rows, columns=["sensors", "classifier"] + names)


def trained_at_the_same_noise(data, noise):
    rows = []
    for s in SENSOR_SETS:
        for c in ("RF", "KNN"):
            X = lambda part, k, n: descriptors(noise[part][:, k], n, SENSOR_SETS[s])
            rows.append([s, c] + [100 * (classifier(c).fit(X("training", k, data.train["main_samples"]), data.y)
                                         .predict(X("test", k, data.test["main_samples"])) == data.y_test).mean() for k in range(4)])
    return pd.DataFrame(rows, columns=["sensors", "classifier"] + [f"noise_{d}dB" for d in OTHER_NOISE_DB])


def with_failed_sensor(statistics, channel, failure, before):
    """Windows in which one sensor gives zero, full scale or its last mean value before the fault."""
    s, noise = np.array(statistics, np.float64), NOMINAL * 10 ** -2.5
    if failure == "zero":
        values = (0, noise[channel] ** 2, 3.3 * noise[channel], -3.3 * noise[channel])
    elif failure == "full scale":
        v = 1.4 * NOMINAL[channel]
        values = (v, v * v, v, v)
    else:
        v = before[:, channel][:, None]
        values = (v, v * v, v, v)
    for k, value in enumerate(values):
        s[..., k, channel] = value
    return s


def failed_sensors(data):
    """One failed sensor at a time, average over the sensors of the set of that kind (%)."""
    w, n, y = data.test["main"], data.test["main_samples"], data.y_test
    before, healthy, rows = data.test["before"][:, 0, 0, :], data.y_test == 0, []
    for failure in ("zero", "full scale", "frozen"):
        for kind, channels in (("voltage", [4, 5, 6, 7, 8]), ("current", [0, 1, 2, 3])):
            windows = {j: with_failed_sensor(w, j, failure, before) for j in channels}
            for s, c in METHODS + [("VI", "rule + check")]:
                used = [j for j in channels if j in SENSOR_SETS[s]]
                if not used:
                    continue
                p = np.stack([rule_with_check(windows[j]).ravel() if c == "rule + check" else decide(data, s, c, windows[j], n) for j in used])
                rows.append([failure, kind, s, c, 100 * (p == y).mean(), 100 * ((p != 0) & (p != 9))[:, healthy].mean(), 100 * (p == 9).mean(), 100 * ((p != y) & (p != 9)).mean()])
    return pd.DataFrame(rows, columns=["failure", "sensor", "sensors", "classifier", "correct", "false_switch_fault_when_healthy", "sensor_fault_reported", "wrong_without_warning"])


def assumed_data(data):
    """The functions trained on the main campaign, tested on the cases of campaign.VARIANTS."""
    rows = []
    for name in VARIANTS:
        runs = in_parallel(simulate_run, [(*r, name) for r in all_runs(TEST)])
        w, n = (np.stack([r[1]["main"][k] for r in runs]) for k in (0, 1))
        speed = min(r[0]["speed_min"] / r[0]["rpm"] for r in runs)
        for s in SENSOR_SETS:
            row = [name, s] + [100 * (decide(data, s, c, w, n) == data.y_test).mean() for c in CLASSIFIERS]
            rows.append(row + [100 * (decide(data, s, "rule", w, n) == data.y_test).mean() if s in ("V", "VI") else np.nan, speed])
    return pd.DataFrame(rows, columns=["case", "sensors", *CLASSIFIERS, "rule", "lowest_speed_to_reference"])


# --------------------------------------------------------------------------- Type B evaluation
# limits +-a of rectangular distributions: gain in % of the reading, offset in % of the nominal range
#                    iA..iD       vB vAt..vDt   speed torque
GAIN_LIMITS = {
    "transducer":   [0.65] * 4 + [0.8] * 5 + [0.1, 0.5],
    "resistor 1":   [0.5] * 4 + [0.5] * 5 + [0, 0],
    "resistor 2":   [0] * 4 + [0.5] * 5 + [0, 0],
    "calibration":  [0.5] * 4 + [0.5] * 5 + [0, 0],                   # common to all sensors of a group
}
OFFSET_LIMITS = {"at 25 C": [0.4] * 4 + [0.6] * 5 + [0, 0.5], "drift": [1.2] * 4 + [1.4] * 5 + [0, 0.5]}
GROUP = np.array([0] * 4 + [1] * 5 + [2, 3])


def rectangular(rng, limits, correlation):
    """One value per channel; `correlation` acts between the sensors of a group (Gaussian copula)."""
    z = np.sqrt(correlation) * rng.standard_normal(4)[GROUP] + np.sqrt(1 - correlation) * rng.standard_normal(11)
    return np.array(limits) / 100 * (2 * norm.cdf(z) - 1)


def measuring_chain(rng, scale, correlation, runs):
    """Gain and offset errors of one realization. The offset drifts along the campaign (a random instant per run)."""
    gain = sum(rectangular(rng, a, 1.0 if name == "calibration" else correlation) for name, a in GAIN_LIMITS.items())
    start, drift = (rectangular(rng, OFFSET_LIMITS[k], correlation) for k in ("at 25 C", "drift"))
    instant = rng.uniform(0, 1, runs)[:, None, None]
    return scale * gain, scale * NOMINAL * (start + instant * drift)


def monte_carlo(data, trainings=10, tests=100, scaled=60):
    """1000 realizations at rated limits (ten training chains, 100 test chains each) and scaled or correlated limits."""
    four = slice(None, None, 2)
    w, n, y = data.test["main"][:, four], data.test["main_samples"][:, four], np.repeat(data.test_runs.state.values, 4)
    runs, runs_test = len(data.train_runs), len(data.test_runs)
    code = {"S8": "S8", "S10": "S10", "V": "V4", "VI": "VI"}           # only for the random seeds
    accuracy, rows = {}, []

    def realizations(f, sensors, rng, scale, correlation, m):
        return np.array([(f.predict(descriptors(gain_offset(w, *measuring_chain(rng, scale, correlation, runs_test)), n, SENSOR_SETS[sensors])) == y).mean() for _ in range(m)])

    for s in SENSOR_SETS:
        rng, values = np.random.default_rng([8, len(code[s]), sum(map(ord, code[s]))]), []
        for k in range(trainings):
            X = descriptors(gain_offset(data.train["main"], *measuring_chain(rng, 1.0, 0.0, runs)), data.train["main_samples"], SENSOR_SETS[s])
            values.append(realizations(classifier("RF", seed=k).fit(X, data.y), s, rng, 1.0, 0.0, tests))
        accuracy[s] = np.array(values)
    for s in SENSOR_SETS:
        rng = np.random.default_rng([9, sum(map(ord, code[s]))])
        for scale, correlation in ((1, 0), (1, 0.5), (1, 1), (2, 0), (5, 0), (10, 0), (10, 0.5), (10, 1), (20, 0)):
            a = realizations(data.frozen(s, "RF"), s, rng, scale, correlation, scaled)
            rows.append([s, scale, correlation, 100 * a.mean(), 100 * a.std(ddof=1), 100 * a.min()])
    return accuracy, pd.DataFrame(rows, columns=["sensors", "scale", "correlation", "mean", "sd", "worst"])


def monte_carlo_other_methods(data, methods=("KNN", "SVM", "rule"), trainings=10, tests=30):
    """Rated limits for KNN, SVM and the rules, as in monte_carlo(): 300 realizations for each classifier and sensor
    set (ten training chains, 30 test chains each), 1000 test chains for each rule."""
    four = slice(None, None, 2)
    w, n, y = data.test["main"][:, four], data.test["main_samples"][:, four], np.repeat(data.test_runs.state.values, 4)
    runs, runs_test, rows = len(data.train_runs), len(data.test_runs), []
    for c in methods:
        for s in (SENSOR_SETS if c != "rule" else ("V", "VI")):
            rng, values = np.random.default_rng([10, *map(ord, s + c)]), []
            for _ in range(trainings if c != "rule" else 1):
                if c != "rule":
                    X = descriptors(gain_offset(data.train["main"], *measuring_chain(rng, 1.0, 0.0, runs)), data.train["main_samples"], SENSOR_SETS[s])
                    f = classifier(c).fit(X, data.y)
                for _ in range(tests if c != "rule" else 1000):
                    x = gain_offset(w, *measuring_chain(rng, 1.0, 0.0, runs_test))
                    p = f.predict(descriptors(x, n, SENSOR_SETS[s])) if c != "rule" else (rule_voltages_currents if s == "VI" else rule_voltages)(x).ravel()
                    values.append((p == y).mean())
            a = np.array(values)
            rows.append([s, c, len(a), 100 * a.mean(), 100 * a.std(ddof=1), int((a < 1).sum())])
            print(*rows[-1], flush=True)
    return pd.DataFrame(rows, columns=["sensors", "method", "realizations", "mean", "u_B", "realizations_with_any_error"])


def accuracies_as_table(accuracy):
    """Result of monte_carlo() as a table with one row per realization."""
    return pd.DataFrame([[s, i, j, v] for s, a in accuracy.items() for i, row in enumerate(a) for j, v in enumerate(row)],
                        columns=["sensors", "training_chain", "test_chain", "accuracy"])


# --------------------------------------------------------------------------- predictions on disk
def save_predictions(predictions, path):
    """Keys are (sensors, classifier, procedure); one state per window."""
    np.savez_compressed(path, **{"__".join(k): v.astype(np.int8) for k, v in predictions.items()})


def load_predictions(path):
    with np.load(path) as z:
        return {tuple(k.split("__")): z[k] for k in z.files}
