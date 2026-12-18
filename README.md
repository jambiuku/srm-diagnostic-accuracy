# Diagnostic accuracy as a measurand: code and data

Simulation model, data, evaluation and figure code of the paper

> F. Sánchez, M. I. Milanés-Montero, E. Romero-Cadaval, A. Navas-Fonseca, "Diagnostic Accuracy as a Measurand:
> Evaluation Procedure, Observability Bound, and Uncertainty Budget for Open-Circuit Fault Diagnosis in Switched
> Reluctance Motor Drives", submitted to *IEEE Transactions on Instrumentation and Measurement*.

All results are from simulation. The motor model is based on a laboratory 8/6 motor, but no measurement on a real
drive is included.

## What is here

| Folder or file | Content |
|---|---|
| `motor/` | FEMM model and flux-linkage table of the 8/6 motor, the script that made the table, and an independent finite-element check |
| `drive/` | Drive model in C (asymmetric bridge, nonideal devices, floating terminals, DC bus, speed and current control) with a Python interface |
| `campaign.py` | Operating points, random draws, measuring chain, windows |
| `descriptors.py` | Descriptors, sensor sets, classifiers, rules without training |
| `terminal_voltage.py` | Sweeps of the terminal voltage |
| `evaluation.py` | Evaluation procedures, latency, sensor subsets, robustness, failed sensors, Monte Carlo evaluation |
| `budget.py` | Uncertainty budget, lower bounds, other state probabilities and weights |
| `figures.py` | Draws Figs. 2(b) and 3 to 8 |
| `run_all.py` | Runs everything, or single steps |
| `data/` | Random draws and window statistics of the 2700 runs (1800 training, 900 test) |
| `results/` | Tables behind the results of the paper; the step `figures` writes the figures here |

## How to run

Python 3.12 or later. Tested with Python 3.13 on Linux; the programs use nothing that is special to Linux.

```
pip install -r requirements.txt
python run_all.py                     # everything, about two and a half hours on two cores
python run_all.py subsets figures     # single steps, with the data in data/
```

The drive program `drive/drive.c` is compiled at first use, with `gcc`, `clang` or, if neither is installed, the
compiler of the Python package `ziglang` (in `requirements.txt`; no administrator rights needed). Only the steps
`simulate`, `terminal` and `assumptions` need it.

The slowest steps are `procedures` (about 45 min) and `monte_carlo_other` (about 40 min), because of the support
vector machine on the eight sensors. The header of `run_all.py` lists all steps.

Every run has its own random seed, so a single run can be repeated:

```python
from campaign import simulate_run
info, windows = simulate_run(0, 5, 2, 7)   # training set, 1200 rpm and 1 N m, lower switch of phase A open (T2), run 7
```

Waveforms of any case:

```python
from campaign import motor
from drive.drive import COLUMNS
o = motor().simulate(speed=1200, T_load=1.0, fault=1, t_fault=0.5, t_end=0.7)   # T1 opens at 0.5 s
print(COLUMNS)                                                                  # meaning of the columns of o
```

## Where the results of the paper come from

| Paper | Step | File in `results/` |
|---|---|---|
| Fig. 2(b) | `figures` | `fig_magnetization.pdf` (from `motor/flux_table.csv`) |
| Fig. 3 | `terminal`, `figures` | `waveforms.csv`, `fig_terminal_voltage.pdf` |
| Fig. 4, Table VII | `procedures` | `procedures.csv`, `predictions.npz`, `fig_procedure_bound.pdf` |
| Fig. 5 | `simulate`, `terminal` | `parasitic_sweep.csv`, `window_sweep.csv`, `fig_separation.pdf` |
| Fig. 6 | `delay` | `delay_and_window.csv`, `latency.csv`, `ten_ms_windows.csv`, `fig_delay_latency.pdf` |
| Fig. 7, Section V-G | `monte_carlo`, `monte_carlo_other` | `monte_carlo.csv`, `monte_carlo_scaled.csv`, `monte_carlo_other_methods.csv`, `fig_type_b.pdf` |
| Fig. 8 | `robustness` | `failed_sensors.csv`, `fig_failed_sensor.pdf` |
| Table VI | `simulate` | `data/training_runs.csv` |
| Table VIII | `subsets` | `sensor_subsets.csv` |
| Table IX | `robustness` | `beyond_rated_conditions.csv`, `trained_at_the_same_noise.csv` |
| Section VI-C, assumed data | `assumptions` | `assumed_data.csv` |
| Table X | `budget` | `uncertainty.csv`, `definitional_differences.csv`, `state_probabilities.csv` |

The files `fig_....pdf` are not stored here. `python run_all.py figures` draws them from the stored data in a few
seconds. The circuit drawings (Fig. 1) and the photo of the motor (Fig. 2(a)) are only in the paper.

## Data

`data/training_runs.csv` and `data/test_runs.csv`: one row per run, in the order of the first axis of the window files.

| Column | Meaning |
|---|---|
| `split`, `point`, `state`, `run` | 0 training or 1 test; operating point 0 to 9; state 0 healthy, 1 to 8 = T1 to T8 open; run number |
| `rpm`, `load` | reference speed (rpm) and load torque (N m) of the operating point |
| `speed` | speed reference given to the drive (equal to `rpm`) |
| `T_load`, `Vs`, `R`, `angle0`, `t_fault`, `Ct`, `g` | values drawn for this run: load torque (N m), supply voltage (V), phase resistance (ohm), initial rotor angle (deg), instant of the fault (s; drawn but not applied in healthy runs), terminal capacitance (F), leakage conductance of one device (S) |
| `speed_before`, `speed_after`, `speed_min` | mean speed before the fault; mean and lowest speed from 50 ms after it (rpm) |
| `I_rms`, `I_peak`, `torque`, `v_bus` | rms of the four phase currents, highest current (A), mean torque (N m), mean bus voltage (V) |

`data/training_windows.npz` and `data/test_windows.npz`: statistics of the measured channels in each window, as arrays
(run, window, statistic, channel). Statistics: mean, mean square, maximum, minimum. Channels: `iA iB iC iD` (A), `vB`
(voltage across winding B, V), `vAt vBt vCt vDt` (terminal to negative rail, V), `speed` (rpm), `torque` (N m). The
arrays `..._samples` hold the length of each window in samples of 20 us.

| Array | Windows |
|---|---|
| `main` | eight consecutive windows of one electrical period (60 deg), the first one 50 ms after the fault |
| `ten_ms` | eight windows of 10 ms |
| `grid` | five waiting times (0, 5, 10, 20, 50 ms) times four lengths (5, 10, 20 ms, one period) |
| `before` | the last period before the fault |
| `sliding` | test set only: one period, ending 0 to 120 ms after the fault in steps of 1 ms |

The five descriptors (mean, rms, standard deviation, energy, crest factor) follow from these statistics
(`descriptors.descriptors`). Gain and offset errors act exactly on them, which the Monte Carlo evaluation uses.

`data/noise_windows.npz`: the windows `main` of the same runs with noise 40, 30, 20 and 10 dB below the nominal range
(arrays `training` and `test`; run, noise level, window, statistic, channel).

## Motor table

`motor/srm_v12f_NS_lookup.csv` is the output of FEMM for coils of opposite polarity on opposite poles: 61 rotor angles
times 13 currents, flux linkages of the four phases, torque and co-energy with phase A excited. It was made with
`motor/femm_sweep.py` from the model file `motor/SRM_8_6_geom_v12f_NS.fem` (the script that was run also set the coil
polarity and saved this model file; the sweep is the same). `motor/prepare_table.py` counts the angles from the aligned
position and writes `motor/flux_table.csv`, the table that the drive reads. `motor/independent_fe.py` is a separate
finite-element program (needs `pip install triangle`) with the same geometry and steel; the two flux linkages of the
excited phase differ by less than 1.2 % of full scale (`independent_fe_table.csv`).

The inductance of the laboratory motor was read at standstill with the multimeter of an NI ELVIS II station (1 V peak at
1 kHz, range up to 100 mH): 30.60 mH unaligned and 163.95 mH aligned. The model gives 27.6 and 326 mH at 0.5 A. The
paper does not use these readings: the aligned one is above the range of the instrument, and the test signal magnetizes
the iron to less than 1 mT, where the permeability is much lower than at working currents. `motor/larger_gap_table.csv`
is the table of the same motor with a larger air gap (0.62 instead of 0.28 mm), for which the aligned inductance equals
this reading. The step `assumptions` repeats the test runs with it; the conclusions of the paper are the same.

## Notes on repeatability

The drive uses `float` and compiler optimization for the local processor, so the last digits of the waveforms can differ
between computers. The stored data are the ones of the paper. Random forests use fixed seeds; a different version of
scikit-learn can change single windows.

## Use of AI

The programs were written with the help of an AI assistant (Claude, Anthropic), under the responsibility of the authors.

## License

Code: MIT (`LICENSE`). Data, tables and the FEMM model: CC BY 4.0 (`LICENSE-DATA.md`).
