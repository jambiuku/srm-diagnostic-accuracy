"""Figs. 2(b) and 3 to 8 of the paper, drawn at their final size, from the files in motor/, data/ and results/."""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator

from campaign import DELAYS_MS, OPERATING_POINTS, WINDOWS_MS
from drive.drive import Motor
from evaluation import POINT_NAMES

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE, COLUMN = 7.13, 3.48                                # widths of a figure in the paper (in)
NAVY, BLUE, LIGHT, ORANGE, BROWN, GREY = "#0B2E57", "#1F5FA8", "#4A7FBC", "#C8501E", "#8A6D3B", "#6B6B6B"
DARK_ORANGE, DARK_BROWN, DARK_LIGHT, SHADE = "#A8400F", "#6E562D", "#33659B", "#EFE9D8"
BOUND = 700 / 9                                          # original eight sensors (%)


def style():
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.frameon": False, "legend.handletextpad": 0.4, "legend.borderaxespad": 0.1,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 2.5, "ytick.major.pad": 2, "axes.labelpad": 2.5,
        "pdf.fonttype": 42, "savefig.bbox": "standard", "savefig.dpi": 400})


def row(height, places, bottom, top=0.05, width=PAGE):
    """Axes side by side; places = (left edge, width) of each one, all lengths in inches."""
    fig = plt.figure(figsize=(width, height))
    return fig, [fig.add_axes([x / width, bottom / height, w / width, (height - bottom - top) / height]) for x, w in places]


def label(fig, axes, texts=None):
    """(a), (b), (c) below the panels."""
    for k, a in enumerate(axes):
        box = a.get_position()
        fig.text((box.x0 + box.x1) / 2, 0.012, f"({'abc'[k]})" + (" " + texts[k] if texts and texts[k] else ""), ha="center", va="bottom", fontsize=8)


def operating_points(a):
    """Two rows below the axis: speed and load."""
    a.set_xlim(-0.6, 9.6)
    a.set_xticks(range(10), [f"{n}\n{load:g}" for n, load in OPERATING_POINTS], linespacing=1.15)
    a.annotate("rpm\nN·m", (0, 0), (-4, -5.2), xycoords="axes fraction", textcoords="offset points", ha="right", va="top", fontsize=7, linespacing=1.15)


def read(name):
    return pd.read_csv(os.path.join(HERE, "results", name))


def magnetization():
    """Fig. 2(b): flux linkage of one phase, as used by the drive."""
    m, current = Motor(os.path.join(HERE, "motor", "flux_table.csv")), np.linspace(0, 25, 251)
    k = current <= 10
    fig, (a,) = row(1.50, [(0.38, 1.27)], 0.31, 0.05, 1.70)
    a.axvspan(0, 4.2, color=SHADE, lw=0, zorder=0)                          # currents of the drive
    for degrees, color, dark, x, y in ((0, NAVY, NAVY, 8.4, 0.585), (10, BLUE, BLUE, 8.4, 0.428), (20, LIGHT, DARK_LIGHT, 6.2, 0.310), (30, BROWN, DARK_BROWN, 7.9, 0.155)):
        a.plot(current[k], m.psi[degrees * 4, k], color=color, lw=1.3)
        a.text(x, y, f"{degrees}°", color=dark, fontsize=7.5, ha="center", va="center")
    a.set(xlim=(0, 10), ylim=(0, 0.63), xticks=[0, 2, 4, 6, 8, 10], yticks=[0, 0.2, 0.4, 0.6], xlabel="Phase current (A)", ylabel="Flux linkage (Wb)")
    return fig


def terminal_voltage():
    """Fig. 3: phase A over one electrical period."""
    w = dict(tuple(read("waveforms.csv").groupby("state")))
    height, left, width = 2.80, 0.45, 2.95
    fig = plt.figure(figsize=(COLUMN, height))
    ax = [fig.add_axes([left / COLUMN, y / height, width / COLUMN, h / height]) for y, h in ((2.08, 0.67), (1.21, 0.78), (0.34, 0.78))]
    one = {s: d[d.angle.between(0, 60, inclusive="left")] for s, d in w.items()}
    for a, t in zip(ax, "abc"):
        a.axvspan(0, 28, color=SHADE, lw=0, zorder=0)
        a.set(xlim=(0, 60), xticks=range(0, 61, 10))
        a.text(0.998, 0.985, f"({t})", transform=a.transAxes, ha="right", va="top")
        if t != "c":
            a.tick_params(labelbottom=False)
    ax[0].plot(one[0].angle, one[0].current, color=GREY, lw=1.1)
    ax[0].set(ylabel="$i_A$ (A)", ylim=(-0.06, 2.35), yticks=[0, 1, 2])
    ax[0].text(14, 1.93, "phase A commanded on", ha="center", fontsize=7.5)
    ax[0].text(59.5, 0.62, "healthy", ha="right", fontsize=7.5, color="#555555")
    for a, k, text in ((ax[1], "sensor_25k", "$R_s$ = 25 k$\\Omega$"), (ax[2], "no_load", "$R_s\\rightarrow\\infty$")):
        a.plot(one[0].angle, one[0][k], color=GREY, lw=0.7, zorder=2)
        a.plot(one[1].angle, one[1][k], color=BLUE, lw=1.5, zorder=4)
        a.plot(one[2].angle, one[2][k], color=ORANGE, lw=1.5, ls=(0, (5, 1.2)), zorder=3)
        a.set(ylabel="$v_{At}$ (V)", ylim=(-16, 305), yticks=[0, 120, 240])
        a.text(59.5, 165, text, ha="right", va="center", fontsize=7.5)
    ax[1].text(14, 262, "lower open", color=DARK_ORANGE, ha="center", fontsize=7.5)
    ax[1].text(35, 262, "healthy", color="#555555", ha="center", fontsize=7.5)
    ax[1].text(50, 34, "upper open", color=BLUE, ha="center", fontsize=7.5)
    ax[2].set_xlabel("Rotor angle after turn-on of phase A (deg)")
    fig.align_ylabels(ax)
    return fig


def procedures_and_bound():
    """Fig. 4: evaluation procedures at each operating point; accuracy against the number of terminal sensors."""
    t, s = read("procedures.csv"), read("sensor_subsets.csv")
    rf = t[(t.sensors == "S8") & (t.classifier == "RF")].set_index("procedure")[POINT_NAMES]
    fig, (a, b) = row(1.95, [(0.46, 3.85), (4.86, 2.22)], 0.47)
    x = np.arange(10)
    a.axhline(BOUND, color="k", lw=0.8, ls=":")
    a.vlines(x, rf.loc["run_grouped"], rf.loc["random"], color="#BBBBBB", lw=0.8, zorder=0)
    for name, color, marker, dx, text in (("random", ORANGE, "s", 0, "random windows"), ("run_grouped", NAVY, "o", -0.1, "new runs (run-grouped)"), ("LOSO", LIGHT, "D", 0.1, "new speeds (LOSO)")):
        a.plot(x + dx, rf.loc[name], marker, color=color, ms=4.4, mfc="white" if name == "LOSO" else color, mec=color, mew=1, label=text)
    operating_points(a)
    a.set(ylabel="Accuracy (%)", ylim=(72.5, 97), yticks=[75, 80, 85, 90, 95])
    a.legend(loc="upper center", ncols=3, columnspacing=1.6, handlelength=1)
    a.text(9.6, 74.2, "bound 77.8 %", ha="right", va="center", fontsize=7.5)
    q = s.iloc[2:7]                                       # four currents and 0 to 4 terminal voltages
    n = np.arange(5)
    b.plot(n, q.bound, "_", color="k", ms=15, mew=1.1, label="structural bound")
    b.errorbar(n, q.test, yerr=[q.test - q.test_low, q.test_high - q.test], fmt="o", color=NAVY, ms=4.4, lw=1, capsize=2, label="RF, 900 test runs")
    b.set(xticks=n, xlabel="Phases with a terminal voltage sensor", ylabel="Accuracy (%)", ylim=(46, 104), xlim=(-0.5, 4.5), yticks=[50, 60, 70, 80, 90, 100])
    handles, names = b.get_legend_handles_labels()
    b.legend([Line2D([], [], color="k", lw=1.1), handles[-1]], names, loc="lower right", handlelength=1.4, handletextpad=0.6)
    label(fig, (a, b))
    return fig


def separation():
    """Fig. 5: levels of the mean terminal voltage and separation of the states."""
    runs = pd.concat([pd.read_csv(os.path.join(HERE, "data", f"{k}_runs.csv")) for k in ("training", "test")])
    v = np.concatenate([np.load(os.path.join(HERE, "data", f"{k}_windows.npz"))["main"] for k in ("training", "test")])[:, :, 0, 5:9]
    sweep, windows, state, point = read("parasitic_sweep.csv"), read("window_sweep.csv"), runs.state.values, runs.point.values
    fig, ax = row(2.05, [(0.47, 2.35), (3.28, 1.64), (5.42, 1.66)], 0.47)
    a = ax[0]
    for p in range(10):
        pick = lambda f: np.concatenate([v[(point == p) & f(k)][:, :, k].ravel() for k in range(4)])
        for values, color, marker in ((pick(lambda k: state == 2 * k + 1), BLUE, "v"),
                                      (pick(lambda k: (state != 2 * k + 1) & (state != 2 * k + 2)), GREY, "o"),
                                      (pick(lambda k: state == 2 * k + 2), ORANGE, "^")):
            a.plot([p, p], [values.min(), values.max()], color=color, lw=3.2, solid_capstyle="butt")
            a.plot(p, np.median(values), marker, ms=4, mfc="white", mec=color, mew=1)
    a.axhline(56, color="k", lw=0.7, ls=":")
    a.text(9.6, 46, "threshold of the rule", ha="right", va="center", fontsize=7.5)
    operating_points(a)
    a.set(ylabel="Mean terminal voltage (V)", ylim=(-7, 150), yticks=range(0, 141, 20))
    a.text(9.6, 138, "lower open", color=DARK_ORANGE, ha="right", va="center", fontsize=7.5)
    a.text(-0.35, 86, "phases without fault", color="#555555", va="center", fontsize=7.5)
    a.text(9.6, 15, "upper open", color=BLUE, ha="right", va="center", fontsize=7.5)

    a, q = ax[1], sweep[(sweep.ripple == 6) & (sweep.f_ripple == 120) & (sweep.coupling == 1)]
    place = np.array([1e4, 2.5e4, 1e5, 1e6, 1e7, 1.6e8])  # the last one stands for a sensor without load
    for speed, color, marker in ((300, BLUE, "o"), (800, LIGHT, "s"), (1800, NAVY, "D")):
        smallest = q[q.rpm == speed].groupby("Rs_ohm")[["upper_lower", "all_states"]].min()
        for k, line, face in (("upper_lower", "-", color), ("all_states", "--", "white")):
            a.plot(place[:5], smallest[k].values[:5], line, color=color, lw=1.1)
            a.plot(place, smallest[k].values, marker, mfc=face, mec=color, mew=1, ms=3.8, label=None if k == "all_states" else "1800 rpm" if speed == 1800 else f"{speed}")
    a.axhline(28 / 60 * 238, color="k", lw=0.7, ls=":")
    a.set_xscale("log")
    a.xaxis.set_major_locator(FixedLocator([1e4, 1e5, 1e6, 1e7, 1.6e8]))
    a.xaxis.set_major_formatter(FixedFormatter(["10 k", "100 k", "1 M", "10 M", "$\\infty$"]))
    a.xaxis.set_minor_locator(FixedLocator([]))
    a.set(xlim=(6e3, 3.5e8), ylim=(-7, 150), yticks=range(0, 141, 20), xlabel="Sensor resistance ($\\Omega$)", ylabel="Separation (V)")
    a.text(0.02, 138, "upper from lower open", fontsize=7.5, va="center", transform=a.get_yaxis_transform())
    a.text(0.02, 85, "all three states, voltages alone", fontsize=7.5, va="center", transform=a.get_yaxis_transform())
    a.legend(loc="lower right", ncols=3, columnspacing=0.9, handlelength=0.9)

    a = ax[2]
    for speed, color in ((533.3, ORANGE), (1066.7, BROWN)):
        a.axvline(speed, color=color, lw=0.8, ls=":")
    for k, color, marker in (("one_period", NAVY, "o"), ("20ms", LIGHT, "s"), ("10ms", ORANGE, "^"), ("5ms", BROWN, "v")):
        a.plot(windows.rpm, windows[k], "-", color=color, lw=1.2, marker=marker, ms=2.8)
    a.axhline(0, color="k", lw=0.6)
    a.set(ylim=(-7, 150), yticks=range(0, 141, 20), xlim=(250, 1850), xticks=[300, 600, 900, 1200, 1500, 1800], xlabel="Speed (rpm)", ylabel="Upper from lower open (V)")
    for text, x, y, color in (("one period", 1600, 126, NAVY), ("20 ms", 745, 103, DARK_LIGHT), ("10 ms", 880, 40, DARK_ORANGE), ("5 ms", 1390, 30, DARK_BROWN)):
        a.text(x, y, text, color=color, fontsize=7.5, ha="center", va="center")
    label(fig, ax)
    return fig


def delay_and_latency():
    """Fig. 6: accuracy against waiting time and window length; time to identify the switch."""
    grid, t = read("delay_and_window.csv"), read("latency.csv")
    grid = grid[grid.sensors == "VI"]
    shades = LinearSegmentedColormap.from_list("", ["#F3F1EA", "#A9C4E0", "#1F5FA8"])
    fig, ax = row(1.95, [(0.45, 1.95), (2.50, 1.95), (4.93, 2.15)], 0.47)
    for a, k in ((ax[0], "accuracy_300_500rpm"), (ax[1], "accuracy_800_1800rpm")):
        m = grid[k].values.reshape(len(WINDOWS_MS), len(DELAYS_MS)).T
        a.imshow(m, cmap=shades, vmin=60, vmax=100, aspect="auto")
        a.set_xticks(range(4), ["5 ms", "10 ms", "20 ms", "one period"])
        a.set_yticks(range(5), DELAYS_MS if a is ax[0] else [""] * 5)
        a.set(xlabel="Window length", ylabel="Waiting time (ms)" if a is ax[0] else "")
        a.tick_params(length=0)
        a.spines[:].set_visible(False)
        a.set_xticks(np.arange(0.5, 3), minor=True)
        a.set_yticks(np.arange(0.5, 4), minor=True)
        a.grid(which="minor", color="white", lw=0.8)
        a.tick_params(which="minor", length=0)
        for (d, w), v in np.ndenumerate(m):
            a.text(w, d, f"{v:.0f}" if v == 100 or v < 99.5 else f"{v:.1f}", ha="center", va="center", fontsize=7.5, color="white" if v > 93 else "black")
    a, n = ax[2], np.linspace(280, 1870, 200)
    a.plot(n, 1e4 / n, color="k", lw=0.8, ls=":")
    for name, text, color, marker, dx in (("rule VI", "rule", NAVY, "o", -14), ("RF VI", "RF", ORANGE, "^", 14)):
        q = t[t.method == name]
        a.vlines(q.rpm + dx, q.median_ms, q.worst_ms, color=color, lw=0.9, zorder=0)
        a.plot(q.rpm + dx, q.worst_ms, marker, color=color, ms=4.6, label=f"{text}, worst run")
        a.plot(q.rpm + dx, q.median_ms, marker, mfc="white", mec=color, mew=1, ms=4.6, label=f"{text}, median")
    a.set(xlim=(230, 1870), ylim=(0, 39), xticks=[300, 600, 900, 1200, 1500, 1800], xlabel="Speed (rpm)", ylabel="Time to identify the switch (ms)")
    handles, names = a.get_legend_handles_labels()
    a.legend(handles + [Line2D([], [], color="k", lw=0.8, ls=":")], names + ["one electrical period"], loc="upper right", handlelength=1.3, labelspacing=0.25)
    label(fig, ax, ["300 and 500 rpm", "800 to 1800 rpm", ""])
    return fig


def type_B():
    """Fig. 7: Monte Carlo evaluation of the transducer errors."""
    accuracy, scaled, rng = read("monte_carlo.csv"), read("monte_carlo_scaled.csv"), np.random.default_rng(4)
    accuracy = 100 * accuracy[accuracy.sensors == "S8"].accuracy.values
    fig, ax = row(1.90, [(0.45, 1.80), (2.80, 1.80), (5.06, 2.02)], 0.47)
    a = ax[0]
    a.hist(accuracy, bins=np.arange(74.9, 80.2, 0.25), color="#A9C4E0", edgecolor="white", lw=0.5)
    a.axvline(BOUND, color="k", lw=0.8, ls=":")
    a.set(xlabel="Accuracy with eight sensors (%)", ylabel="Realizations", xlim=(74.8, 80.3), ylim=(0, 165), yticks=[0, 50, 100, 150], xticks=[75, 76, 77, 78, 79, 80])
    a.text(77.9, 156, "bound", fontsize=7.5, va="center")
    a, m = ax[1], np.arange(20, 1001, 10)
    spread = np.array([[x[:k].std(ddof=1) for k in m] for x in (accuracy[rng.permutation(1000)] for _ in range(40))])
    a.plot(m, spread[:12].T, color="#B9C9DC", lw=0.5)
    a.plot(m, spread.mean(0), color=NAVY, lw=1.4)
    a.set(ylim=(0, 1.05), xlim=(0, 1020), xlabel="Number of realizations", ylabel="$u_B$ (percentage points)", yticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0])
    a.legend([Line2D([], [], color=NAVY, lw=1.4), Line2D([], [], color="#B9C9DC", lw=0.9)], ["average of 40 orders", "12 single orders"], loc="lower right", handlelength=1.6)
    a, scales = ax[2], [1, 2, 5, 10, 20]
    for s, color, marker, name in (("S10", LIGHT, "s", "ten sensors"), ("VI", NAVY, "o", "voltages + currents"), ("V", ORANGE, "^", "four voltages"), ("S8", GREY, "D", "original eight")):
        q = scaled[(scaled.sensors == s) & (scaled.correlation == 0)].set_index("scale").loc[scales]
        a.plot(scales, q["mean"], "-", color=color, marker=marker, ms=4, lw=1.2, label=name)
        a.plot(scales, q.worst, ":", color=color, lw=0.9)
    a.set_xscale("log")
    a.xaxis.set_major_locator(FixedLocator(scales))
    a.xaxis.set_major_formatter(FixedFormatter([str(k) for k in scales]))
    a.xaxis.set_minor_locator(FixedLocator([]))
    a.set(ylim=(45, 104), xlim=(0.9, 23), xlabel="Factor $\\lambda$ on all error limits", ylabel="Accuracy (%)", yticks=[50, 60, 70, 80, 90, 100])
    a.legend(loc="lower left", handlelength=1.6, labelspacing=0.25)
    label(fig, ax)
    return fig


def failed_sensor():
    """Fig. 8: false switch faults and wrong decisions with one failed sensor."""
    t = read("failed_sensors.csv").set_index(["sensors", "classifier", "sensor", "failure"])
    methods = [("V", "rule", "Voltages: rule"), ("V", "RF", "Voltages: RF"), ("VI", "RF", "Voltages + currents: RF"), ("VI", "KNN", "Voltages + currents: KNN"),
               ("VI", "rule", "Voltages + currents: rule"), ("VI", "rule + check", "Voltages + currents: rule + check")]
    failures = [(k, f) for k in ("voltage", "current") for f in ("zero", "full scale", "frozen")]
    shades = LinearSegmentedColormap.from_list("", ["#F6F4EE", "#E9B79A", "#B5451A"])
    fig, ax = row(1.78, [(1.66, 2.68), (4.42, 2.68)], 0.46)
    for a, column in ((ax[0], "false_switch_fault_when_healthy"), (ax[1], "wrong_without_warning")):
        m = np.array([[t[column].get((s, c, kind, f), np.nan) for kind, f in failures] for s, c, _ in methods])
        a.imshow(np.nan_to_num(m), cmap=shades, vmin=0, vmax=100, aspect="auto")
        a.set_xticks(range(6), ["0 V", "max.", "frozen", "0 A", "max.", "frozen"])
        a.set_yticks(range(6), [name for *_, name in methods] if a is ax[0] else [""] * 6, fontsize=7.5)
        a.spines[:].set_visible(False)
        a.set_xticks(np.arange(0.5, 5), minor=True)
        a.set_yticks(np.arange(0.5, 5), minor=True)
        a.grid(which="minor", color="white", lw=0.8)
        a.tick_params(which="both", length=0)
        a.axvline(2.5, color="white", lw=4)
        for x, text in ((1, "failed voltage sensor"), (4, "failed current sensor")):
            a.annotate(text, (x, 0), (0, -13), xycoords=("data", "axes fraction"), textcoords="offset points", ha="center", va="top", fontsize=7.5)
        for (r, c), v in np.ndenumerate(m):
            a.text(c, r, "–" if np.isnan(v) else f"{v:.0f}", ha="center", va="center", fontsize=7.5, color=GREY if np.isnan(v) else "white" if v > 60 else "black")
    label(fig, ax, ["Healthy windows reported as a switch fault (%)", "Windows with a wrong state and no warning (%)"])
    return fig


FIGURES = {"fig_magnetization": magnetization, "fig_terminal_voltage": terminal_voltage, "fig_procedure_bound": procedures_and_bound, "fig_separation": separation,
           "fig_delay_latency": delay_and_latency, "fig_type_b": type_B, "fig_failed_sensor": failed_sensor}

if __name__ == "__main__":
    style()
    for name, draw in FIGURES.items():
        figure = draw()
        figure.savefig(os.path.join(HERE, "results", name + ".pdf"))
        plt.close(figure)
        print("saved", name)
