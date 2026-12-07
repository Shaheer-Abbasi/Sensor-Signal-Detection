import numpy as np


# First derivative stencils

def forward_difference_first(samples, h):
    # (f(x+h) - f(x)) / h, error O(h)
    derivative = np.empty(len(samples))
    derivative[:-1] = (samples[1:] - samples[:-1]) / h

    # Last point: use backward difference
    derivative[-1] = (samples[-1] - samples[-2]) / h
    return derivative


def backward_difference_first(samples, h):
    # (f(x) - f(x-h)) / h, error O(h)
    derivative = np.empty(len(samples))
    derivative[1:] = (samples[1:] - samples[:-1]) / h

    # First point: use forward difference
    derivative[0] = (samples[1] - samples[0]) / h
    return derivative


def centered_3_point_first(samples, h):
    # (f(x+h) - f(x-h)) / 2h, error O(h^2)
    derivative = np.empty(len(samples))
    derivative[1:-1] = (samples[2:] - samples[:-2]) / (2 * h)

    # End points: one-sided differences
    derivative[0] = (samples[1] - samples[0]) / h
    derivative[-1] = (samples[-1] - samples[-2]) / h
    return derivative


def centered_5_point_first(samples, h):
    # (-f(x+2h) + 8f(x+h) - 8f(x-h) + f(x-2h)) / 12h, error O(h^4)
    derivative = np.empty(len(samples))
    derivative[2:-2] = (
        -samples[4:] + 8 * samples[3:-1] - 8 * samples[1:-3] + samples[:-4]
    ) / (12 * h)

    # Next-to-end points: use 3-point stencil
    derivative[1] = (samples[2] - samples[0]) / (2 * h)
    derivative[-2] = (samples[-1] - samples[-3]) / (2 * h)

    # End points: one-sided differences
    derivative[0] = (samples[1] - samples[0]) / h
    derivative[-1] = (samples[-1] - samples[-2]) / h
    return derivative


# Second derivative stencils

def forward_difference_second(samples, h):
    # (f(x+2h) - 2f(x+h) + f(x)) / h^2, error O(h)
    derivative = np.empty(len(samples))
    derivative[:-2] = (samples[2:] - 2 * samples[1:-1] + samples[:-2]) / h**2

    # Last two points copy their neighbour
    derivative[-2] = derivative[-3]
    derivative[-1] = derivative[-3]
    return derivative


def backward_difference_second(samples, h):
    # (f(x) - 2f(x-h) + f(x-2h)) / h^2, error O(h)
    derivative = np.empty(len(samples))
    derivative[2:] = (samples[2:] - 2 * samples[1:-1] + samples[:-2]) / h**2

    # First two points copy their neighbour
    derivative[0] = derivative[2]
    derivative[1] = derivative[2]
    return derivative


def centered_3_point_second(samples, h):
    # (f(x+h) - 2f(x) + f(x-h)) / h^2, error O(h^2)
    derivative = np.empty(len(samples))
    derivative[1:-1] = (samples[2:] - 2 * samples[1:-1] + samples[:-2]) / h**2

    # End points copy their neighbour
    derivative[0] = derivative[1]
    derivative[-1] = derivative[-2]
    return derivative


def centered_5_point_second(samples, h):
    # (-f(x+2h) + 16f(x+h) - 30f(x) + 16f(x-h) - f(x-2h)) / 12h^2, error O(h^4)
    derivative = np.empty(len(samples))
    derivative[2:-2] = (
        -samples[4:] + 16 * samples[3:-1] - 30 * samples[2:-2]
        + 16 * samples[1:-3] - samples[:-4]
    ) / (12 * h**2)

    # Next-to-end points: use 3-point stencil
    derivative[1] = (samples[2] - 2 * samples[1] + samples[0]) / h**2
    derivative[-2] = (samples[-1] - 2 * samples[-2] + samples[-3]) / h**2

    # End points copy their neighbour
    derivative[0] = derivative[1]
    derivative[-1] = derivative[-2]
    return derivative


# Richardson extrapolation

def richardson_extrapolate(coarse_estimate, fine_estimate, error_order):
    # Cancels the C*h^p error term of both estimates
    # coarse uses step 2h, fine uses step h
    factor = 2**error_order
    return (factor * fine_estimate - coarse_estimate) / (factor - 1)
