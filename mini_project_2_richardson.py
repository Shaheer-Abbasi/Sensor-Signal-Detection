import os

import numpy as np
import matplotlib.pyplot as plt

from finite_differences import (
    forward_difference_first,
    centered_3_point_first,
    centered_5_point_first,
    centered_3_point_second,
    centered_5_point_second,
    richardson_extrapolate,
)

os.makedirs("figures", exist_ok=True)

# Plot styling, one colour per method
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
    "lines.linewidth": 2,
    "legend.frameon": False,
})
forward_color = "#257de0"
forward_richardson_color = "#f47230"
centered_3_color = "#00b894"
centered_3_richardson_color = "#f2a600"
second_level_color = "#ee7fac"
centered_5_color = "#6a4ce2"


# Convergence at a single point

# f = sin(x) at x0 = 0.7, exact answers known
x0 = 0.7
exact_first_at_x0 = np.cos(x0)
exact_second_at_x0 = -np.sin(x0)

# Apply a stencil at x0 with step h
def estimate_at_x0(stencil, h):
    samples = np.sin(x0 + np.array([-2, -1, 0, 1, 2]) * h)
    return stencil(samples, h)[2]

step_sizes = np.logspace(np.log10(0.3), -12, 121)

forward_errors = []
forward_richardson_errors = []
centered_3_errors = []
centered_3_richardson_errors = []
second_level_errors = []
centered_5_errors = []

second_centered_3_errors = []
second_centered_3_richardson_errors = []
second_centered_5_errors = []

for h in step_sizes:
    # Forward O(h), boosted with p = 1
    forward_fine = estimate_at_x0(forward_difference_first, h)
    forward_coarse = estimate_at_x0(forward_difference_first, 2 * h)
    forward_boosted = richardson_extrapolate(forward_coarse, forward_fine, error_order=1)

    # Centered 3-point O(h^2), boosted with p = 2
    centered_fine = estimate_at_x0(centered_3_point_first, h)
    centered_coarse = estimate_at_x0(centered_3_point_first, 2 * h)
    centered_coarser = estimate_at_x0(centered_3_point_first, 4 * h)
    centered_boosted = richardson_extrapolate(centered_coarse, centered_fine, error_order=2)

    # Second level: boost again with p = 4
    centered_boosted_coarse = richardson_extrapolate(centered_coarser, centered_coarse, error_order=2)
    second_level = richardson_extrapolate(centered_boosted_coarse, centered_boosted, error_order=4)

    # 5-point stencil for comparison
    centered_5 = estimate_at_x0(centered_5_point_first, h)

    forward_errors.append(abs(forward_fine - exact_first_at_x0))
    forward_richardson_errors.append(abs(forward_boosted - exact_first_at_x0))
    centered_3_errors.append(abs(centered_fine - exact_first_at_x0))
    centered_3_richardson_errors.append(abs(centered_boosted - exact_first_at_x0))
    second_level_errors.append(abs(second_level - exact_first_at_x0))
    centered_5_errors.append(abs(centered_5 - exact_first_at_x0))

    # 2nd derivative: 3-point boosted with p = 2
    second_fine = estimate_at_x0(centered_3_point_second, h)
    second_coarse = estimate_at_x0(centered_3_point_second, 2 * h)
    second_boosted = richardson_extrapolate(second_coarse, second_fine, error_order=2)
    second_5 = estimate_at_x0(centered_5_point_second, h)

    second_centered_3_errors.append(abs(second_fine - exact_second_at_x0))
    second_centered_3_richardson_errors.append(abs(second_boosted - exact_second_at_x0))
    second_centered_5_errors.append(abs(second_5 - exact_second_at_x0))

forward_errors = np.array(forward_errors)
forward_richardson_errors = np.array(forward_richardson_errors)
centered_3_errors = np.array(centered_3_errors)
centered_3_richardson_errors = np.array(centered_3_richardson_errors)
second_level_errors = np.array(second_level_errors)
centered_5_errors = np.array(centered_5_errors)
second_centered_3_errors = np.array(second_centered_3_errors)
second_centered_3_richardson_errors = np.array(second_centered_3_richardson_errors)
second_centered_5_errors = np.array(second_centered_5_errors)

# Order = log-log slope at large h
truncation_region = (step_sizes >= 0.05) & (step_sizes <= 0.3)

def measured_order(errors):
    slope, _ = np.polyfit(np.log10(step_sizes[truncation_region]),
                          np.log10(errors[truncation_region]), 1)
    return slope

def smallest_error(errors):
    best_index = np.argmin(errors)
    return step_sizes[best_index], errors[best_index]

print("Part 1: Richardson extrapolation on f(x) = sin(x) at x0 = 0.7")
print("  method                               measured order   best h     smallest error")
print(f"  1st forward                          {measured_order(forward_errors):6.2f}"
      f"           {smallest_error(forward_errors)[0]:.1e}    {smallest_error(forward_errors)[1]:.1e}")
print(f"  1st forward + Richardson             {measured_order(forward_richardson_errors):6.2f}"
      f"           {smallest_error(forward_richardson_errors)[0]:.1e}    {smallest_error(forward_richardson_errors)[1]:.1e}")
print(f"  1st centered 3-pt                    {measured_order(centered_3_errors):6.2f}"
      f"           {smallest_error(centered_3_errors)[0]:.1e}    {smallest_error(centered_3_errors)[1]:.1e}")
print(f"  1st centered 3-pt + Richardson       {measured_order(centered_3_richardson_errors):6.2f}"
      f"           {smallest_error(centered_3_richardson_errors)[0]:.1e}    {smallest_error(centered_3_richardson_errors)[1]:.1e}")
print(f"  1st centered 3-pt + 2 Richardson     {measured_order(second_level_errors):6.2f}"
      f"           {smallest_error(second_level_errors)[0]:.1e}    {smallest_error(second_level_errors)[1]:.1e}")
print(f"  1st centered 5-pt                    {measured_order(centered_5_errors):6.2f}"
      f"           {smallest_error(centered_5_errors)[0]:.1e}    {smallest_error(centered_5_errors)[1]:.1e}")
print(f"  2nd centered 3-pt                    {measured_order(second_centered_3_errors):6.2f}"
      f"           {smallest_error(second_centered_3_errors)[0]:.1e}    {smallest_error(second_centered_3_errors)[1]:.1e}")
print(f"  2nd centered 3-pt + Richardson       {measured_order(second_centered_3_richardson_errors):6.2f}"
      f"           {smallest_error(second_centered_3_richardson_errors)[0]:.1e}    {smallest_error(second_centered_3_richardson_errors)[1]:.1e}")
print(f"  2nd centered 5-pt                    {measured_order(second_centered_5_errors):6.2f}"
      f"           {smallest_error(second_centered_5_errors)[0]:.1e}    {smallest_error(second_centered_5_errors)[1]:.1e}")

# Plot error vs h for every method
figure, (first_axis, second_axis) = plt.subplots(1, 2, figsize=(13, 5.5))

first_axis.loglog(step_sizes, forward_errors, color=forward_color,
                  label=f"forward (order {measured_order(forward_errors):.1f})")
first_axis.loglog(step_sizes, forward_richardson_errors, color=forward_richardson_color,
                  label=f"forward + Richardson (order {measured_order(forward_richardson_errors):.1f})")
first_axis.loglog(step_sizes, centered_3_errors, color=centered_3_color,
                  label=f"centered 3-pt (order {measured_order(centered_3_errors):.1f})")
first_axis.loglog(step_sizes, centered_5_errors, color=centered_5_color, linewidth=5, alpha=0.35,
                  label=f"centered 5-pt (order {measured_order(centered_5_errors):.1f})")
first_axis.loglog(step_sizes, centered_3_richardson_errors, color=centered_3_richardson_color,
                  linestyle="--", label=f"centered 3-pt + Richardson (order {measured_order(centered_3_richardson_errors):.1f})")
first_axis.loglog(step_sizes, second_level_errors, color=second_level_color,
                  label=f"centered 3-pt + 2 Richardson levels (order {measured_order(second_level_errors):.1f})")
first_axis.set_title("1st derivative of sin(x) at x = 0.7")
first_axis.set_xlabel("step size h")
first_axis.set_ylabel("total |error|")
first_axis.invert_xaxis()
first_axis.legend(loc="upper center", fontsize=8)

second_axis.loglog(step_sizes, second_centered_3_errors, color=centered_3_color,
                   label=f"centered 3-pt (order {measured_order(second_centered_3_errors):.1f})")
second_axis.loglog(step_sizes, second_centered_5_errors, color=centered_5_color, linewidth=5, alpha=0.35,
                   label=f"centered 5-pt (order {measured_order(second_centered_5_errors):.1f})")
second_axis.loglog(step_sizes, second_centered_3_richardson_errors, color=centered_3_richardson_color,
                   linestyle="--", label=f"centered 3-pt + Richardson (order {measured_order(second_centered_3_richardson_errors):.1f})")
second_axis.set_title("2nd derivative of sin(x) at x = 0.7")
second_axis.set_xlabel("step size h")
second_axis.set_ylabel("total |error|")
second_axis.invert_xaxis()
second_axis.legend(loc="upper center", fontsize=8)

figure.suptitle("Richardson extrapolation raises the order (dashed 3-pt + Richardson lies on the 5-pt line)")
figure.tight_layout()
figure.savefig("figures/mp2_richardson_convergence.png", dpi=150)
plt.close(figure)


# 3-point plus Richardson equals 5-point

# (4 D(h) - D(2h)) / 3 is the 5-point formula
print()
print("Part 2: |(3-pt + Richardson) - (5-pt)| at the same h")
for h in [1e-1, 1e-2, 1e-3]:
    boosted = richardson_extrapolate(estimate_at_x0(centered_3_point_first, 2 * h),
                                     estimate_at_x0(centered_3_point_first, h), error_order=2)
    five_point = estimate_at_x0(centered_5_point_first, h)
    print(f"  h = {h:.0e}:  1st derivative difference {abs(boosted - five_point):.1e}")
for h in [1e-1, 1e-2, 1e-3]:
    boosted = richardson_extrapolate(estimate_at_x0(centered_3_point_second, 2 * h),
                                     estimate_at_x0(centered_3_point_second, h), error_order=2)
    five_point = estimate_at_x0(centered_5_point_second, h)
    print(f"  h = {h:.0e}:  2nd derivative difference {abs(boosted - five_point):.1e}")


# Richardson on a sampled signal

# Same test signal as Mini Project 1
def vibration_signal(t):
    return np.sin(2 * np.pi * 50 * t) + 0.3 * np.sin(2 * np.pi * 180 * t)

def vibration_first_derivative(t):
    return (2 * np.pi * 50) * np.cos(2 * np.pi * 50 * t) \
        + 0.3 * (2 * np.pi * 180) * np.cos(2 * np.pi * 180 * t)

sample_rate = 5000.0
time_step = 1.0 / sample_rate
time = np.arange(0, 0.04, time_step)
signal = vibration_signal(time)
exact = vibration_first_derivative(time)

# Fine uses every sample, coarse every other
# Compare at even samples, where both exist
fine = centered_3_point_first(signal, time_step)[::2]
coarse = centered_3_point_first(signal[::2], 2 * time_step)
boosted = richardson_extrapolate(coarse, fine, error_order=2)
five_point = centered_5_point_first(signal, time_step)[::2]

even_time = time[::2]
even_exact = exact[::2]
interior = slice(2, -2)   # skip end points

print()
print("Part 3: sampled 50 Hz + 180 Hz signal, fs = 5000 Hz, max interior error")
print(f"  centered 3-pt                 {np.max(np.abs(fine - even_exact)[interior]):.3e}")
print(f"  centered 3-pt + Richardson    {np.max(np.abs(boosted - even_exact)[interior]):.3e}")
print(f"  centered 5-pt                 {np.max(np.abs(five_point - even_exact)[interior]):.3e}")

# Plot error over time
figure, axis = plt.subplots(figsize=(12, 4.5))
axis.semilogy(even_time[interior] * 1000, np.abs(fine - even_exact)[interior],
              color=centered_3_color, label="centered 3-pt")
axis.semilogy(even_time[interior] * 1000, np.abs(five_point - even_exact)[interior],
              color=centered_5_color, linewidth=5, alpha=0.35, label="centered 5-pt")
axis.semilogy(even_time[interior] * 1000, np.abs(boosted - even_exact)[interior],
              color=centered_3_richardson_color, linestyle="--", label="centered 3-pt + Richardson")
axis.set_title("1st derivative error on the sampled signal (fs = 5000 Hz)")
axis.set_xlabel("time (ms)")
axis.set_ylabel("|error|")
axis.legend(loc="lower right", fontsize=8)
figure.tight_layout()
figure.savefig("figures/mp2_richardson_on_sampled_signal.png", dpi=150)
plt.close(figure)

print()
print("Saved figures/mp2_richardson_convergence.png")
print("Saved figures/mp2_richardson_on_sampled_signal.png")
