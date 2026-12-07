import os

import numpy as np
import scipy.io
import scipy.signal
import scipy.integrate
import matplotlib.pyplot as plt

from finite_differences import (
    centered_3_point_first,
    centered_5_point_first,
    richardson_extrapolate,
)

os.makedirs("figures", exist_ok=True)

# Settings (data: UORED-VAFCLS bearing dataset)

sample_rate = 42000.0                 # Hz
time_step = 1.0 / sample_rate

bearing_files = ["H_1_0", "I_1_1", "I_1_2"]
state_labels = ["healthy", "developing fault", "faulty"]

low_cut = 10.0        # Hz, removes slow sensor drift
high_cut = 5000.0     # Hz, most vibration energy is below
threshold_multiplier = 8.0            # times the healthy jerk spread
minimum_peak_spacing = 0.003          # s, one impact rings for a few ms
edge_trim = 0.25                      # s cut from each end

# Plot styling
plt.rcParams.update({
    "axes.edgecolor": "#666666",
    "axes.labelcolor": "#191919",
    "xtick.color": "#666666",
    "ytick.color": "#666666",
    "axes.grid": True,
    "grid.color": "#e7e7e7",
    "grid.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})
signal_color = "#257de0"
threshold_color = "#666666"
flag_color = "#ec4647"
raw_color = "#f2a600"


# Load acceleration (column 0, m/s^2)

raw_accelerations = []
for name in bearing_files:
    table = scipy.io.loadmat(f"data/{name}.mat")[name]
    raw_accelerations.append(table[:, 0])

time = np.arange(len(raw_accelerations[0])) * time_step
print(f"Loaded {len(bearing_files)} files, {len(time)} samples each ({time[-1] + time_step:.1f} s)")


# Band-pass filter

# Zero-phase filter keeps peaks in place
band_pass = scipy.signal.butter(4, [low_cut, high_cut], btype="bandpass", fs=sample_rate, output="sos")
high_pass = scipy.signal.butter(4, low_cut, btype="highpass", fs=sample_rate, output="sos")

accelerations = []
for raw in raw_accelerations:
    accelerations.append(scipy.signal.sosfiltfilt(band_pass, raw))


# Velocity: integrate acceleration

velocities = []
for acceleration in accelerations:
    velocity = scipy.integrate.cumulative_trapezoid(acceleration, dx=time_step, initial=0)
    # High-pass removes drift from integrating
    velocity = scipy.signal.sosfiltfilt(high_pass, velocity)
    velocities.append(velocity * 1000)     # m/s -> mm/s


# Jerk: differentiate acceleration

def richardson_jerk(acceleration):
    # Fine estimate: 3-point with step h
    fine = centered_3_point_first(acceleration, time_step)

    # Coarse estimate: step 2h at every sample
    # Even and odd samples each have spacing 2h
    coarse = np.empty(len(acceleration))
    coarse[0::2] = centered_3_point_first(acceleration[0::2], 2 * time_step)
    coarse[1::2] = centered_3_point_first(acceleration[1::2], 2 * time_step)

    return richardson_extrapolate(coarse, fine, error_order=2)

jerks = []
raw_jerks = []
for acceleration, raw in zip(accelerations, raw_accelerations):
    jerks.append(richardson_jerk(acceleration))
    raw_jerks.append(richardson_jerk(raw))

# Drop the ends, filters misbehave there
edge_samples = int(edge_trim * sample_rate)
keep = slice(edge_samples, -edge_samples)
time = time[keep]
raw_accelerations = [signal[keep] for signal in raw_accelerations]
accelerations = [signal[keep] for signal in accelerations]
velocities = [signal[keep] for signal in velocities]
jerks = [signal[keep] for signal in jerks]
raw_jerks = [signal[keep] for signal in raw_jerks]

# Check: should match the 5-point stencil
interior = slice(4, -4)
five_point_jerk = centered_5_point_first(accelerations[0], time_step)
largest_difference = np.max(np.abs(jerks[0] - five_point_jerk)[interior])
print(f"Richardson jerk vs 5-point jerk: largest difference {largest_difference:.2e} m/s^3"
      f" (jerk scale {np.max(np.abs(five_point_jerk)):.2e})")


# Threshold from the healthy recording

# Robust std from MAD, ignores big spikes
healthy_jerk = jerks[0]
healthy_median = np.median(healthy_jerk)
healthy_robust_std = 1.4826 * np.median(np.abs(healthy_jerk - healthy_median))
jerk_threshold = threshold_multiplier * healthy_robust_std

print(f"\nHealthy jerk robust std {healthy_robust_std:.3g} m/s^3,"
      f" threshold = {threshold_multiplier:g} x std = {jerk_threshold:.3g} m/s^3")


# Flag jerk peaks above the threshold

minimum_peak_distance = int(minimum_peak_spacing * sample_rate)
duration = len(time) * time_step

flag_indices = []
flags_per_second = []
for jerk in jerks:
    peaks, _ = scipy.signal.find_peaks(np.abs(jerk), height=jerk_threshold, distance=minimum_peak_distance)
    flag_indices.append(peaks)
    flags_per_second.append(len(peaks) / duration)

print("\nstate              rms accel   rms velocity   rms jerk     raw rms jerk   flags   flags/s")
print("                   (m/s^2)     (mm/s)         (m/s^3)      (m/s^3)")
for index in range(len(bearing_files)):
    print(f"{state_labels[index]:18s} {np.sqrt(np.mean(accelerations[index] ** 2)):8.2f}"
          f"    {np.sqrt(np.mean(velocities[index] ** 2)):8.3f}"
          f"       {np.sqrt(np.mean(jerks[index] ** 2)):9.3g}"
          f"    {np.sqrt(np.mean(raw_jerks[index] ** 2)):9.3g}"
          f"      {len(flag_indices[index]):5d}   {flags_per_second[index]:7.1f}")


# Figures

def draw_profiles(window_start, window_end, file_name, title):
    # Rows: accel, velocity, jerk. Columns: states
    in_window = (time >= window_start) & (time < window_end)
    use_milliseconds = window_end - window_start < 1.0
    plot_time = time[in_window] * (1000 if use_milliseconds else 1)

    figure, axes = plt.subplots(3, len(bearing_files), figsize=(16, 9), sharex=True, sharey="row")
    for column in range(len(bearing_files)):
        axes[0, column].plot(plot_time, accelerations[column][in_window], color=signal_color, linewidth=0.6)
        axes[1, column].plot(plot_time, velocities[column][in_window], color=signal_color, linewidth=0.6)
        axes[2, column].plot(plot_time, jerks[column][in_window], color=signal_color, linewidth=0.6)

        # Threshold lines and flags on jerk row
        axes[2, column].axhline(jerk_threshold, color=threshold_color, linestyle="--", linewidth=1)
        axes[2, column].axhline(-jerk_threshold, color=threshold_color, linestyle="--", linewidth=1)
        flags = flag_indices[column]
        flags = flags[(time[flags] >= window_start) & (time[flags] < window_end)]
        axes[2, column].plot(time[flags] * (1000 if use_milliseconds else 1), jerks[column][flags],
                             "v", color=flag_color, markersize=8)
        axes[2, column].set_title(f"{len(flags)} jerk flags (red)", fontsize=9, color="#666666")

        axes[0, column].set_title(state_labels[column])
        axes[2, column].set_xlabel("time (ms)" if use_milliseconds else "time (s)")

    axes[0, 0].set_ylabel("acceleration (m/s^2)")
    axes[1, 0].set_ylabel("velocity (mm/s)")
    axes[2, 0].set_ylabel("jerk (m/s^3)")
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(file_name, dpi=150)
    plt.close(figure)

draw_profiles(time[0], time[-1] + time_step, "figures/main_profiles_full.png",
              f"Bearing 1 (inner race): full record, dashed = jerk threshold ({jerk_threshold:.3g} m/s^3)")
draw_profiles(5.0, 5.1, "figures/main_profiles_zoom.png",
              "Bearing 1 (inner race): 100 ms window at t = 5 s")

# Raw vs filtered jerk
zoom = (time >= 5.0) & (time < 5.01)
figure, axes = plt.subplots(1, len(bearing_files), figsize=(16, 4.5), sharey=True)
for column in range(len(bearing_files)):
    axes[column].plot(time[zoom] * 1000, raw_jerks[column][zoom], color=raw_color, linewidth=1, label="raw data")
    axes[column].plot(time[zoom] * 1000, jerks[column][zoom], color=signal_color, linewidth=1.5, label="band-passed")
    axes[column].set_title(state_labels[column])
    axes[column].set_xlabel("time (ms)")
    axes[column].legend(loc="upper right", fontsize=8)
axes[0].set_ylabel("jerk (m/s^3)")
figure.suptitle("Jerk from raw vs band-passed acceleration (10 ms window)")
figure.tight_layout()
figure.savefig("figures/main_raw_vs_filtered_jerk.png", dpi=150)
plt.close(figure)

# Flags per second for each state
figure, axis = plt.subplots(figsize=(7, 4.5))
bars = axis.bar(state_labels, flags_per_second, color=signal_color, width=0.6)
axis.bar_label(bars, labels=[f"{rate:.1f}" for rate in flags_per_second], padding=3)
axis.set_ylabel("jerk flags per second")
axis.set_title("Abnormal jerk flags, bearing 1 (inner race)")
axis.grid(axis="x", visible=False)
axis.set_axisbelow(True)
figure.tight_layout()
figure.savefig("figures/main_flags_per_second.png", dpi=150)
plt.close(figure)

print("\nSaved figures/main_profiles_full.png")
print("Saved figures/main_profiles_zoom.png")
print("Saved figures/main_raw_vs_filtered_jerk.png")
print("Saved figures/main_flags_per_second.png")


# All 20 bearings

# Each bearing's threshold comes from its healthy run
# Bearings 1-5 inner, 6-10 outer, 11-15 ball, 16-20 cage

def filtered_jerk(file_name):
    # Same steps as above, jerk only
    raw = scipy.io.loadmat(f"data/{file_name}.mat")[file_name][:, 0]
    acceleration = scipy.signal.sosfiltfilt(band_pass, raw)
    return richardson_jerk(acceleration)[edge_samples:-edge_samples]

fault_names = {"I": "inner race", "O": "outer race", "B": "ball", "C": "cage"}
fault_letters = ["I"] * 5 + ["O"] * 5 + ["B"] * 5 + ["C"] * 5
bearing_numbers = list(range(1, 21))

all_healthy_rates = []
all_developing_rates = []
all_faulty_rates = []

print("\nAll bearings: flags per second, threshold = "
      f"{threshold_multiplier:g} x robust std of each bearing's healthy jerk")
print("bearing  fault        threshold (m/s^3)   healthy   developing   faulty")
for bearing, letter in zip(bearing_numbers, fault_letters):
    healthy = filtered_jerk(f"H_{bearing}_0")
    developing = filtered_jerk(f"{letter}_{bearing}_1")
    faulty = filtered_jerk(f"{letter}_{bearing}_2")

    robust_std = 1.4826 * np.median(np.abs(healthy - np.median(healthy)))
    threshold = threshold_multiplier * robust_std
    record_length = len(healthy) * time_step

    rates = []
    for jerk in [healthy, developing, faulty]:
        peaks, _ = scipy.signal.find_peaks(np.abs(jerk), height=threshold, distance=minimum_peak_distance)
        rates.append(len(peaks) / record_length)

    all_healthy_rates.append(rates[0])
    all_developing_rates.append(rates[1])
    all_faulty_rates.append(rates[2])
    print(f"{bearing:5d}    {fault_names[letter]:11s}  {threshold:12.3g}"
          f"        {rates[0]:7.1f}   {rates[1]:9.1f}   {rates[2]:7.1f}")

# A file counts as flagged at 1 flag/s
alarm_rate = 1.0
print(f"\nFiles with at least {alarm_rate:g} flag/s:"
      f"  healthy {sum(rate >= alarm_rate for rate in all_healthy_rates)}/20,"
      f"  developing {sum(rate >= alarm_rate for rate in all_developing_rates)}/20,"
      f"  faulty {sum(rate >= alarm_rate for rate in all_faulty_rates)}/20")

# Plot flags per second for every bearing
figure, axis = plt.subplots(figsize=(13, 5.5))
axis.plot(bearing_numbers, all_healthy_rates, "o", color="#257de0", markersize=8, label="healthy")
axis.plot(bearing_numbers, all_developing_rates, "s", color="#f47230", markersize=8, label="developing fault")
axis.plot(bearing_numbers, all_faulty_rates, "^", color="#00b894", markersize=9, label="faulty")

# Mark the fault-type groups
for group_start, letter in zip([1, 6, 11, 16], ["I", "O", "B", "C"]):
    if group_start > 1:
        axis.axvline(group_start - 0.5, color="#e7e7e7", linewidth=1.5)
    axis.text(group_start + 2, 1.02, fault_names[letter], transform=axis.get_xaxis_transform(),
              ha="center", color="#666666", fontsize=10)

axis.set_xticks(bearing_numbers)
axis.set_xlabel("bearing number")
axis.set_ylabel("jerk flags per second")
axis.set_title("Abnormal jerk flags for all 20 bearings (threshold set per bearing from its healthy run)", pad=24)
axis.grid(axis="x", visible=False)
axis.legend(loc="upper left", fontsize=9)
figure.tight_layout()
figure.savefig("figures/main_all_bearings_flags.png", dpi=150)
plt.close(figure)
print("Saved figures/main_all_bearings_flags.png")
