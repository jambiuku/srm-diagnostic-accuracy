"""Uncertainty of the accuracy, bounds, and the accuracy under other state probabilities and operating-point weights.

Reads results/procedures.csv, predictions.npz and monte_carlo.csv (steps `procedures` and `monte_carlo`)."""
import os

import numpy as np
import pandas as pd

import evaluation as ev

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
STRUCTURAL_BOUND = 7 / 9                       # original eight sensors, nine equally probable states


def uncertainty():
    """u_A, u_B, u_c and U = 2 u_c for the original eight sensors; lower bound for sets without any error."""
    t = pd.read_csv(os.path.join(RESULTS, "procedures.csv")).set_index(["sensors", "classifier", "procedure"])
    mc, rows = pd.read_csv(os.path.join(RESULTS, "monte_carlo.csv")).groupby("sensors").accuracy, []
    for s in ev.SENSOR_SETS:
        a, u_A = t.loc[(s, "RF", "run_grouped"), ["accuracy", "u_A"]]
        u_B = 100 * mc.get_group(s).std()
        if a < 100:
            u_c = np.hypot(u_A, u_B)
            rows.append([s, a, u_A, u_B, u_c, 2 * u_c, np.nan])
        else:                                  # no error in the 900 independent runs: one-sided 95 % bound
            rows.append([s, a, np.nan, np.nan, np.nan, np.nan, 100 * ev.lower_bound(900)])
    return pd.DataFrame(rows, columns=["sensors", "accuracy", "u_A", "u_B", "u_c", "U_k2", "lower_bound_95"])


def definitional_differences():
    """Accuracy with random windows, and at speeds absent from the training, against the run-grouped accuracy (points)."""
    t = pd.read_csv(os.path.join(RESULTS, "procedures.csv")).pivot(index=["sensors", "classifier"], columns="procedure", values="accuracy")
    return pd.DataFrame({"random_minus_grouped": t.random - t.run_grouped, "grouped_minus_LOSO": t.run_grouped - t.LOSO,
                         "random_minus_bound": t.random - 100 * STRUCTURAL_BOUND}).loc["S8"].reset_index()


def recall(data, prediction):
    """Share of correct windows of each state at each operating point (independent test)."""
    return np.array([[(prediction[(data.point_test == p) & (data.y_test == s)] == s).mean() for s in range(9)] for p in range(10)])


def state_probabilities(data, predictions):
    """Accuracy of the same random forest when the healthy state is more probable; bound 1 - sum of min(pi_i, pi_j)."""
    r, rows = recall(data, predictions["S8", "RF", "test"]), []
    for healthy in (1 / 9, 0.5, 0.9, 0.99):
        pi = np.r_[healthy, np.full(8, (1 - healthy) / 8)]
        rows.append([healthy, 100 * ev.accuracy_with_priors(r, pi, np.full(10, 0.1)), 100 * (1 - 2 * pi[1]), 100 * r[:, 1:].mean()])
    return pd.DataFrame(rows, columns=["P_healthy", "accuracy", "bound", "mean_recall_of_faults"])


def operating_point_weights(data, predictions):
    """95 % range of the accuracy for random weights of the operating points (Dirichlet, all parameters 1)."""
    r, w = recall(data, predictions["S8", "RF", "test"]).mean(1), np.random.default_rng(3).dirichlet(np.ones(10), 20000)
    return 100 * np.quantile(w @ r, [0.025, 0.975])


def main():
    data = ev.Data(os.path.join(os.path.dirname(RESULTS), "data"))
    predictions = ev.load_predictions(os.path.join(RESULTS, "predictions.npz"))
    tables = {"uncertainty": uncertainty(), "definitional_differences": definitional_differences(), "state_probabilities": state_probabilities(data, predictions)}
    for name, t in tables.items():
        t.to_csv(os.path.join(RESULTS, name + ".csv"), index=False, float_format="%.6g")
        print(t.round(2).to_string(index=False), "\n")
    print("accuracy for random weights of the operating points, 95 %% range: %.1f to %.1f %%" % tuple(operating_point_weights(data, predictions)))
    print("lower bounds without an error: 900 runs %.3f %%, 100 runs %.2f %%, 90 runs %.2f %%, 2700 runs %.3f %%" % tuple(100 * ev.lower_bound(n) for n in (900, 100, 90, 2700)))


if __name__ == "__main__":
    main()
