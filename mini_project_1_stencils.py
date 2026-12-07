import os

import numpy as np
import matplotlib.pyplot as plt

from finite_differences import (
    forward_difference_first,
    backward_difference_first,
    centered_3_point_first,
    centered_5_point_first,
    forward_difference_second,
    backward_difference_second,
    centered_3_point_second,
    centered_5_point_second,
)

os.makedirs("figures", exist_ok=True)

# Plot styling, one colour per stencil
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
exact_color = "#191919"
forward_color = "#257de0"
backward_color = "#f47230"
centered_3_color = "#00b894"
centered_5_color = "#6a4ce2"


# Stencils on a sampled vibration-like signal

# Test signal: 50 Hz plus 180 Hz
def vibration_signal(t):
    return np.sin(2 * np.pi * 50 * t) + 0.3 * np.sin(2 * np.pi * 180 * t)

def vibration_first_derivative(t):
    return (2 * np.pi * 50) * np.cos(2 * np.pi * 50 * t) \
        + 0.3 * (2 * np.pi * 180) * np.cos(2 * np.pi * 180 * t)

def vibration_second_derivative(t):
    return -(2 * np.pi * 50) ** 2 * np.sin(2 * np.pi * 50 * t) \
        - 0.3 * (2 * np.pi * 180) ** 2 * np.sin(2 * np.pi * 180 * t)

sample_rate = 5000.0                  # Hz
time_step = 1.0 / sample_rate
time = np.arange(0, 0.04, time_step)  # two 50 Hz cycles
signal = vibration_signal(time)

exact_first = vibration_first_derivative(time)
exact_second = vibration_second_derivative(time)

first_forward = forward_difference_first(signal, time_step)
first_backward = backward_difference_first(signal, time_step)
first_centered_3 = centered_3_point_first(signal, time_step)
first_centered_5 = centered_5_point_first(signal, time_step)

second_forward = forward_difference_second(signal, time_step)
second_backward = backward_difference_second(signal, time_step)
second_centered_3 = centered_3_point_second(signal, time_step)
second_centered_5 = centered_5_point_second(signal, time_step)

# Skip end points, they use simpler stencils
interior = slice(2, -2)

print("Part 1: max interior error on the sampled signal (fs = 5000 Hz)")
print(f"  1st derivative  forward    {np.max(np.abs(first_forward - exact_first)[interior]):.3e}")
print(f"  1st derivative  backward   {np.max(np.abs(first_backward - exact_first)[interior]):.3e}")
print(f"  1st derivative  centered 3 {np.max(np.abs(first_centered_3 - exact_first)[interior]):.3e}")
print(f"  1st derivative  centered 5 {np.max(np.abs(first_centered_5 - exact_first)[interior]):.3e}")
print(f"  2nd derivative  forward    {np.max(np.abs(second_forward - exact_second)[interior]):.3e}")
print(f"  2nd derivative  backward   {np.max(np.abs(second_backward - exact_second)[interior]):.3e}")
print(f"  2nd derivative  centered 3 {np.max(np.abs(second_centered_3 - exact_second)[interior]):.3e}")
print(f"  2nd derivative  centered 5 {np.max(np.abs(second_centered_5 - exact_second)[interior]):.3e}")

# Plot derivatives (top) and errors (bottom)
figure, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
time_ms = time * 1000

axes[0, 0].plot(time_ms, exact_first, color=exact_color, label="exact")
axes[0, 0].plot(time_ms, first_forward, color=forward_color, linestyle="--", label="forward")
axes[0, 0].plot(time_ms, first_backward, color=backward_color, linestyle="--", label="backward")
axes[0, 0].plot(time_ms, first_centered_3, color=centered_3_color, linestyle=":", label="centered 3-pt")
axes[0, 0].plot(time_ms, first_centered_5, color=centered_5_color, linestyle=":", label="centered 5-pt")
axes[0, 0].set_title("1st derivative")
axes[0, 0].set_ylabel("f'(t)")
axes[0, 0].legend(loc="upper right", fontsize=8)

axes[0, 1].plot(time_ms, exact_second, color=exact_color, label="exact")
axes[0, 1].plot(time_ms, second_forward, color=forward_color, linestyle="--", label="forward")
axes[0, 1].plot(time_ms, second_backward, color=backward_color, linestyle="--", label="backward")
axes[0, 1].plot(time_ms, second_centered_3, color=centered_3_color, linestyle=":", label="centered 3-pt")
axes[0, 1].plot(time_ms, second_centered_5, color=centered_5_color, linestyle=":", label="centered 5-pt")
axes[0, 1].set_title("2nd derivative")
axes[0, 1].set_ylabel("f''(t)")
axes[0, 1].legend(loc="upper right", fontsize=8)

axes[1, 0].semilogy(time_ms[interior], np.abs(first_forward - exact_first)[interior], color=forward_color, label="forward")
axes[1, 0].semilogy(time_ms[interior], np.abs(first_backward - exact_first)[interior], color=backward_color, label="backward")
axes[1, 0].semilogy(time_ms[interior], np.abs(first_centered_3 - exact_first)[interior], color=centered_3_color, label="centered 3-pt")
axes[1, 0].semilogy(time_ms[interior], np.abs(first_centered_5 - exact_first)[interior], color=centered_5_color, label="centered 5-pt")
axes[1, 0].set_ylabel("|error|")
axes[1, 0].set_xlabel("time (ms)")
axes[1, 0].legend(loc="lower right", fontsize=8)

axes[1, 1].semilogy(time_ms[interior], np.abs(second_forward - exact_second)[interior], color=forward_color, label="forward")
axes[1, 1].semilogy(time_ms[interior], np.abs(second_backward - exact_second)[interior], color=backward_color, label="backward")
axes[1, 1].semilogy(time_ms[interior], np.abs(second_centered_3 - exact_second)[interior], color=centered_3_color, label="centered 3-pt")
axes[1, 1].semilogy(time_ms[interior], np.abs(second_centered_5 - exact_second)[interior], color=centered_5_color, label="centered 5-pt")
axes[1, 1].set_ylabel("|error|")
axes[1, 1].set_xlabel("time (ms)")
axes[1, 1].legend(loc="lower right", fontsize=8)

figure.suptitle("Stencils on a clean 50 Hz + 180 Hz signal, fs = 5000 Hz")
figure.tight_layout()
figure.savefig("figures/mp1_stencils_on_clean_signal.png", dpi=150)
plt.close(figure)


# Error vs step size h at one point

# f = sin(x) at x0 = 0.7, exact answers known
x0 = 0.7
exact_first_at_x0 = np.cos(x0)
exact_second_at_x0 = -np.sin(x0)

step_sizes = np.logspace(-1, -13, 121)
offsets = np.array([-2, -1, 0, 1, 2])   # x0 sits at index 2

forward_first_errors = []
backward_first_errors = []
centered_3_first_errors = []
centered_5_first_errors = []
forward_second_errors = []
backward_second_errors = []
centered_3_second_errors = []
centered_5_second_errors = []

for h in step_sizes:
    samples = np.sin(x0 + offsets * h)

    forward_first_errors.append(abs(forward_difference_first(samples, h)[2] - exact_first_at_x0))
    backward_first_errors.append(abs(backward_difference_first(samples, h)[2] - exact_first_at_x0))
    centered_3_first_errors.append(abs(centered_3_point_first(samples, h)[2] - exact_first_at_x0))
    centered_5_first_errors.append(abs(centered_5_point_first(samples, h)[2] - exact_first_at_x0))

    forward_second_errors.append(abs(forward_difference_second(samples, h)[2] - exact_second_at_x0))
    backward_second_errors.append(abs(backward_difference_second(samples, h)[2] - exact_second_at_x0))
    centered_3_second_errors.append(abs(centered_3_point_second(samples, h)[2] - exact_second_at_x0))
    centered_5_second_errors.append(abs(centered_5_point_second(samples, h)[2] - exact_second_at_x0))

forward_first_errors = np.array(forward_first_errors)
backward_first_errors = np.array(backward_first_errors)
centered_3_first_errors = np.array(centered_3_first_errors)
centered_5_first_errors = np.array(centered_5_first_errors)
forward_second_errors = np.array(forward_second_errors)
backward_second_errors = np.array(backward_second_errors)
centered_3_second_errors = np.array(centered_3_second_errors)
centered_5_second_errors = np.array(centered_5_second_errors)

# Order = log-log slope at large h
truncation_region = (step_sizes >= 1e-2) & (step_sizes <= 1e-1)

def measured_order(errors):
    slope, _ = np.polyfit(np.log10(step_sizes[truncation_region]),
                          np.log10(errors[truncation_region]), 1)
    return slope

# Best h gives the smallest total error
def best_step(errors):
    best_index = np.argmin(errors)
    return step_sizes[best_index], errors[best_index]

machine_epsilon = np.finfo(float).eps

print()
print("Part 2: error vs h for f(x) = sin(x) at x0 = 0.7")
print(f"  machine epsilon = {machine_epsilon:.2e}")
print("  stencil                 measured order   best h      smallest error   theory best h")
print(f"  1st forward             {measured_order(forward_first_errors):6.2f}"
      f"           {best_step(forward_first_errors)[0]:.1e}     {best_step(forward_first_errors)[1]:.1e}"
      f"          ~eps^(1/2) = {machine_epsilon ** (1 / 2):.1e}")
print(f"  1st backward            {measured_order(backward_first_errors):6.2f}"
      f"           {best_step(backward_first_errors)[0]:.1e}     {best_step(backward_first_errors)[1]:.1e}"
      f"          ~eps^(1/2) = {machine_epsilon ** (1 / 2):.1e}")
print(f"  1st centered 3-pt       {measured_order(centered_3_first_errors):6.2f}"
      f"           {best_step(centered_3_first_errors)[0]:.1e}     {best_step(centered_3_first_errors)[1]:.1e}"
      f"          ~eps^(1/3) = {machine_epsilon ** (1 / 3):.1e}")
print(f"  1st centered 5-pt       {measured_order(centered_5_first_errors):6.2f}"
      f"           {best_step(centered_5_first_errors)[0]:.1e}     {best_step(centered_5_first_errors)[1]:.1e}"
      f"          ~eps^(1/5) = {machine_epsilon ** (1 / 5):.1e}")
print(f"  2nd forward             {measured_order(forward_second_errors):6.2f}"
      f"           {best_step(forward_second_errors)[0]:.1e}     {best_step(forward_second_errors)[1]:.1e}"
      f"          ~eps^(1/3) = {machine_epsilon ** (1 / 3):.1e}")
print(f"  2nd backward            {measured_order(backward_second_errors):6.2f}"
      f"           {best_step(backward_second_errors)[0]:.1e}     {best_step(backward_second_errors)[1]:.1e}"
      f"          ~eps^(1/3) = {machine_epsilon ** (1 / 3):.1e}")
print(f"  2nd centered 3-pt       {measured_order(centered_3_second_errors):6.2f}"
      f"           {best_step(centered_3_second_errors)[0]:.1e}     {best_step(centered_3_second_errors)[1]:.1e}"
      f"          ~eps^(1/4) = {machine_epsilon ** (1 / 4):.1e}")
print(f"  2nd centered 5-pt       {measured_order(centered_5_second_errors):6.2f}"
      f"           {best_step(centered_5_second_errors)[0]:.1e}     {best_step(centered_5_second_errors)[1]:.1e}"
      f"          ~eps^(1/6) = {machine_epsilon ** (1 / 6):.1e}")

# Plot total error vs h, mark minimums
figure, (first_axis, second_axis) = plt.subplots(1, 2, figsize=(13, 5.5))

first_axis.loglog(step_sizes, forward_first_errors, color=forward_color,
                  label=f"forward (order {measured_order(forward_first_errors):.1f})")
first_axis.loglog(step_sizes, backward_first_errors, color=backward_color, linestyle="--",
                  label=f"backward (order {measured_order(backward_first_errors):.1f})")
first_axis.loglog(step_sizes, centered_3_first_errors, color=centered_3_color,
                  label=f"centered 3-pt (order {measured_order(centered_3_first_errors):.1f})")
first_axis.loglog(step_sizes, centered_5_first_errors, color=centered_5_color,
                  label=f"centered 5-pt (order {measured_order(centered_5_first_errors):.1f})")
first_axis.loglog(*best_step(forward_first_errors), "o", color=forward_color, markersize=8)
first_axis.loglog(*best_step(centered_3_first_errors), "o", color=centered_3_color, markersize=8)
first_axis.loglog(*best_step(centered_5_first_errors), "o", color=centered_5_color, markersize=8)
first_axis.set_title("1st derivative of sin(x) at x = 0.7")
first_axis.set_xlabel("step size h")
first_axis.set_ylabel("total |error|")
first_axis.invert_xaxis()
first_axis.legend(loc="upper center", fontsize=8)
first_axis.annotate("truncation error\n(shrinks with h)", xy=(2e-4, 1e-4), color="#666666", fontsize=9)
first_axis.annotate("round-off error\n(grows as h shrinks)", xy=(1e-9, 1e-12), color="#666666", fontsize=9)

second_axis.loglog(step_sizes, forward_second_errors, color=forward_color,
                   label=f"forward (order {measured_order(forward_second_errors):.1f})")
second_axis.loglog(step_sizes, backward_second_errors, color=backward_color, linestyle="--",
                   label=f"backward (order {measured_order(backward_second_errors):.1f})")
second_axis.loglog(step_sizes, centered_3_second_errors, color=centered_3_color,
                   label=f"centered 3-pt (order {measured_order(centered_3_second_errors):.1f})")
second_axis.loglog(step_sizes, centered_5_second_errors, color=centered_5_color,
                   label=f"centered 5-pt (order {measured_order(centered_5_second_errors):.1f})")
second_axis.loglog(*best_step(forward_second_errors), "o", color=forward_color, markersize=8)
second_axis.loglog(*best_step(centered_3_second_errors), "o", color=centered_3_color, markersize=8)
second_axis.loglog(*best_step(centered_5_second_errors), "o", color=centered_5_color, markersize=8)
second_axis.set_title("2nd derivative of sin(x) at x = 0.7")
second_axis.set_xlabel("step size h")
second_axis.set_ylabel("total |error|")
second_axis.invert_xaxis()
second_axis.legend(loc="upper center", fontsize=8)

figure.suptitle("Total error vs step size: truncation falls until round-off takes over (dots = best h)")
figure.tight_layout()
figure.savefig("figures/mp1_total_error_vs_h.png", dpi=150)
plt.close(figure)


# Noise amplification

# Same signal with small random noise
random_generator = np.random.default_rng(seed=0)
noise_level = 1e-3          # 0.1% of signal amplitude

sample_rates = np.logspace(np.log10(2000), np.log10(200000), 25)
clean_rms_errors = []
noisy_rms_errors = []

for rate in sample_rates:
    step = 1.0 / rate
    sweep_time = np.arange(0, 0.04, step)
    clean_samples = vibration_signal(sweep_time)
    noisy_samples = clean_samples + noise_level * random_generator.standard_normal(len(sweep_time))
    exact = vibration_first_derivative(sweep_time)

    clean_derivative = centered_3_point_first(clean_samples, step)
    noisy_derivative = centered_3_point_first(noisy_samples, step)
    clean_rms_errors.append(np.sqrt(np.mean((clean_derivative - exact)[2:-2] ** 2)))
    noisy_rms_errors.append(np.sqrt(np.mean((noisy_derivative - exact)[2:-2] ** 2)))

clean_rms_errors = np.array(clean_rms_errors)
noisy_rms_errors = np.array(noisy_rms_errors)
best_rate_index = np.argmin(noisy_rms_errors)

print()
print("Part 3: centered 3-point 1st derivative with noise std = 1e-3")
print(f"  best sample rate on noisy data = {sample_rates[best_rate_index]:.0f} Hz"
      f"  (rms error {noisy_rms_errors[best_rate_index]:.3f})")
print(f"  at the highest rate {sample_rates[-1]:.0f} Hz the rms error is {noisy_rms_errors[-1]:.3f}")

# One noisy example for the time plot
example_rate = 50000.0
example_step = 1.0 / example_rate
example_time = np.arange(0, 0.04, example_step)
example_noisy = vibration_signal(example_time) + noise_level * random_generator.standard_normal(len(example_time))
example_exact = vibration_first_derivative(example_time)
example_derivative = centered_3_point_first(example_noisy, example_step)

# Plot noisy derivative and rms error vs h
figure, (time_axis, sweep_axis) = plt.subplots(1, 2, figsize=(13, 5))

time_axis.plot(example_time * 1000, example_derivative, color=forward_color, linewidth=1,
               label="centered 3-pt on noisy samples")
time_axis.plot(example_time * 1000, example_exact, color=exact_color, label="exact")
time_axis.set_title("Noise std 0.001 becomes large derivative noise (fs = 50 kHz)")
time_axis.set_xlabel("time (ms)")
time_axis.set_ylabel("f'(t)")
time_axis.legend(loc="upper right", fontsize=8)

sweep_steps = 1.0 / sample_rates
sweep_axis.loglog(sweep_steps, clean_rms_errors, color=centered_3_color, label="clean samples")
sweep_axis.loglog(sweep_steps, noisy_rms_errors, color=forward_color, label="noisy samples")
sweep_axis.loglog(sweep_steps[best_rate_index], noisy_rms_errors[best_rate_index], "o",
                  color=forward_color, markersize=8)
sweep_axis.set_title("rms error of centered 3-pt vs step size")
sweep_axis.set_xlabel("step size h = 1 / sample rate (s)")
sweep_axis.set_ylabel("rms |error|")
sweep_axis.invert_xaxis()
sweep_axis.legend(loc="upper left", fontsize=8)

figure.tight_layout()
figure.savefig("figures/mp1_noise_amplification.png", dpi=150)
plt.close(figure)

print()
print("Saved figures/mp1_stencils_on_clean_signal.png")
print("Saved figures/mp1_total_error_vs_h.png")
print("Saved figures/mp1_noise_amplification.png")
