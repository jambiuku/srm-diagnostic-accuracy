"""Run the whole study:  python run_all.py            (about two and a half hours on two cores)
Single steps:            python run_all.py simulate terminal procedures delay subsets robustness assumptions monte_carlo
                                           monte_carlo_other budget figures

simulate      all runs of the training and test campaigns, and the runs with stronger noise (about 10 min)
terminal      sweeps of the terminal voltage
procedures    cross-validation, independent test, functions per operating point (about 45 min, most of it the SVM on eight sensors)
delay         waiting time, window length, latency
subsets       sensor subsets
robustness    noise, gain, offset, failed sensors
assumptions   test runs with other inertia, friction and flux linkages (5400 runs, about 20 min)
monte_carlo   1000 realizations of the transducer errors per sensor set, and scaled limits (about 10 min)
monte_carlo_other  the same for the other classifiers and the rules (about 40 min, most of it the SVM on eight sensors)
budget        uncertainty budget, lower bounds, other state probabilities and operating-point weights
figures       Figs. 2(b) and 3 to 8

The data of the paper are in data/, so only `simulate`, `terminal` and `assumptions` need the drive program.
"""
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import campaign  # noqa: E402
import evaluation as ev  # noqa: E402
import terminal_voltage as tv  # noqa: E402
DATA, RESULTS = os.path.join(HERE, "data"), os.path.join(HERE, "results")
_data = None


def data():
    global _data
    if _data is None:
        _data = ev.Data(DATA)
    return _data


def table(frame, name):
    frame.to_csv(os.path.join(RESULTS, name), index=False, float_format="%.6g")
    print(frame.round(2).to_string(index=False))


def simulate():
    campaign.build(campaign.TRAINING, DATA)
    campaign.build(campaign.TEST, DATA)
    campaign.build_noise(DATA)


def terminal():
    table(tv.parasitic_sweep(), "parasitic_sweep.csv")
    table(tv.window_sweep(), "window_sweep.csv")
    w = tv.waveform()
    pd.concat([d.assign(state=s) for s, d in w.items()]).to_csv(os.path.join(RESULTS, "waveforms.csv"), index=False, float_format="%.6g")


def procedures():
    t, predictions = ev.procedures(data())
    table(t, "procedures.csv")
    ev.save_predictions(predictions, os.path.join(RESULTS, "predictions.npz"))
    table(ev.false_alarms_before_fault(data()), "false_alarms_before_fault.csv")


def delay():
    table(ev.ten_ms_windows(data()), "ten_ms_windows.csv")
    table(pd.concat([ev.delay_and_window(data(), s) for s in ("VI", "S10")]), "delay_and_window.csv")
    table(ev.latency(data()), "latency.csv")


def subsets():
    table(ev.sensor_subsets(data()), "sensor_subsets.csv")


def robustness():
    noise = np.load(os.path.join(DATA, "noise_windows.npz"))
    noise = {k: noise[k] for k in noise.files}
    table(ev.beyond_rated_conditions(data(), noise), "beyond_rated_conditions.csv")
    table(ev.trained_at_the_same_noise(data(), noise), "trained_at_the_same_noise.csv")
    table(ev.failed_sensors(data()), "failed_sensors.csv")


def assumptions():
    table(ev.assumed_data(data()), "assumed_data.csv")


def monte_carlo():
    accuracy, scaled = ev.monte_carlo(data())
    ev.accuracies_as_table(accuracy).to_csv(os.path.join(RESULTS, "monte_carlo.csv"), index=False)
    table(scaled, "monte_carlo_scaled.csv")
    for s, a in accuracy.items():
        print(f"{s}: mean {100 * a.mean():.2f} %, u_B {100 * a.std(ddof=1):.2f} pp, realizations with any error {(a < 1).sum()} of {a.size}")


def monte_carlo_other():
    table(ev.monte_carlo_other_methods(data()), "monte_carlo_other_methods.csv")


def budget():
    import budget as b
    b.main()


def figures():
    import figures as f
    f.style()
    for name, draw in f.FIGURES.items():
        draw().savefig(os.path.join(RESULTS, name + ".pdf"))


STEPS = [simulate, terminal, procedures, delay, subsets, robustness, assumptions, monte_carlo, monte_carlo_other, budget, figures]

if __name__ == "__main__":
    wanted = sys.argv[1:] or [s.__name__ for s in STEPS]
    unknown = set(wanted) - {s.__name__ for s in STEPS}
    if unknown:
        sys.exit(f"unknown step: {', '.join(sorted(unknown))}\n{__doc__}")
    os.makedirs(DATA, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)
    for step in STEPS:
        if step.__name__ in wanted:
            start = time.time()
            print(f"\n=== {step.__name__}", flush=True)
            step()
            print(f"=== {step.__name__}: {(time.time() - start) / 60:.1f} min", flush=True)
