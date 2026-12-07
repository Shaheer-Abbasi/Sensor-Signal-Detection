# Peak Detection and Instability Identification in Bearing Vibration Sensors

COSC 4364, Project 4. Finite difference stencils and Richardson extrapolation are used to compute velocity and jerk from bearing accelerometer data, then flag abnormal jerk automatically.

## Setup

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Run any script from the project folder, for example `.venv/bin/python main_project_jerk_flags.py`. Every script prints its results and saves its figures to `figures/`.

## Files

| File | What it does |
|---|---|
| `finite_differences.py` | Forward, backward, centered 3-point and centered 5-point stencils for the 1st and 2nd derivative, plus `richardson_extrapolate`. Every other script imports from here. |
| `mini_project_1_stencils.py` | Mini Project 1. Tests every stencil on clean signals with known derivatives, measures convergence order, finds the best step size h, and shows how noise gets amplified. |
| `mini_project_2_richardson.py` | Mini Project 2. Uses Richardson extrapolation to raise forward differences from order 1 to 2 and the 3-point stencil from order 2 to 4 (then 6). Shows that 3-point + Richardson is the same as the 5-point stencil. |
| `main_project_jerk_flags.py` | Main project. Loads the bearing data, band-pass filters it (10 Hz to 5 kHz), integrates for velocity, differentiates for jerk (3-point + Richardson), sets a threshold from each healthy recording, and flags jerk peaks. Runs bearing 1 in detail, then all 20 bearings. Takes about 30 s. |
| `requirements.txt` | numpy, scipy, matplotlib. |
| `data/` | The 60 raw `.mat` files (about 300 MB). |
| `figures/` | All saved plots, described below. |

## Data

The data is UORED-VAFCLS from the University of Ottawa: Sehri, Dumond & Bouchard (2023), "University of Ottawa constant load and speed rolling-element bearing vibration and acoustic fault signature datasets", *Data in Brief* 49. Source: https://data.mendeley.com/datasets/y2px5tg92h. License: CC BY 4.0.

- 20 bearings: 1-5 inner race faults, 6-10 outer race, 11-15 ball, 16-20 cage.
- Each bearing has three recordings, named `{fault}_{bearing}_{state}.mat`. State 0 is healthy, 1 is a developing fault, 2 is faulty. Example: `I_1_2` is bearing 1, inner race, faulty. Healthy files use the letter `H`.
- Each file holds a 420,000 × 5 array: 10 s at 42,000 samples per second.
- Columns: 0 acceleration (m/s²), 1 microphone (V), 2 speed (RPM, first row only), 3 load (N, first row only), 4 temperature (°C). Only column 0 is used.
- Load is 400 N, except the ball fault runs, which have no load.

## Figures

### Mini Project 1 (`mini_project_1_stencils.py`)

| Figure | What it shows |
|---|---|
| `mp1_stencils_on_clean_signal.png` | All four stencils on a clean 50 Hz + 180 Hz signal sampled at 5 kHz. Top row: estimated 1st and 2nd derivatives against the exact ones. Bottom row: absolute error over time. Each step up in order cuts the error by about 10-100×. |
| `mp1_total_error_vs_h.png` | Total error vs step size h at one point of sin(x), on log-log axes. Error falls with slope 1, 2 or 4 (the stencil's order) until round-off error takes over and it climbs again. Dots mark each stencil's best h. Left: 1st derivative. Right: 2nd derivative. |
| `mp1_noise_amplification.png` | Left: a tiny amount of noise (0.1%) turns into visible jitter in the derivative. Right: rms error vs h. On clean samples it keeps falling. On noisy samples it turns back up below the best h (about 4.3 kHz sampling). |

### Mini Project 2 (`mini_project_2_richardson.py`)

| Figure | What it shows |
|---|---|
| `mp2_richardson_convergence.png` | Error vs h for each stencil before and after Richardson extrapolation. The dashed "3-pt + Richardson" line sits on top of the 5-point line, and two Richardson levels reach order 6. Right panel: the same for the 2nd derivative. |
| `mp2_richardson_on_sampled_signal.png` | Error over time on the sampled test signal. Richardson cuts the 3-point error from 3.06 to 0.029, matching the 5-point stencil. |

### Main project (`main_project_jerk_flags.py`)

| Figure | What it shows |
|---|---|
| `main_profiles_full.png` | Bearing 1, full record. Rows: acceleration, velocity, jerk. Columns: healthy, developing fault, faulty. Dashed lines are the jerk threshold and red triangles are flagged peaks. |
| `main_profiles_zoom.png` | The same layout zoomed into 100 ms, so individual impacts and their flags are visible. |
| `main_raw_vs_filtered_jerk.png` | Jerk computed from raw vs band-passed acceleration over 10 ms. Shows why the filter is needed before differentiating. |
| `main_flags_per_second.png` | Bar chart of jerk flags per second for bearing 1: 0.1 healthy, 188.8 developing, 170.9 faulty. |
| `main_all_bearings_flags.png` | Flags per second for all 20 bearings and all three states, grouped by fault type. Healthy runs sit near zero and faults sit well above. |

### Data check

| Figure | What it shows |
|---|---|
| `inspect_bearing_1.png` | A one-off look at bearing 1's raw acceleration before writing the main script: the full record, a 50 ms zoom, and the power spectrum. It was used to choose the 10 Hz and 5 kHz filter cutoffs. The script that made it was removed after the main script took over its checks. |

## Results

- At an alarm level of 1 flag per second, 19 of 20 developing faults and 20 of 20 faulty bearings are flagged. 3 of 20 healthy runs also trip it (bearings 8, 9 and 16).
- The one missed developing fault is bearing 13. Its healthy recording is unusually loud, which pushes its threshold about 10× higher than the others.
- Flag rate separates healthy from damaged, but not developing from faulty: in 6 of 20 bearings the developing state flags more.
- Each threshold is set from, and tested on, the same healthy recording, so the false alarm count is optimistic.
