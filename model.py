"""Jointly fit two Gaussian bands, frame offsets and one decay window per film."""
import numpy as np
from scipy.optimize import minimize
from spectra import REFERENCE_END, long_band, measured_peak, reference_mask
from time_terms import setup, temporal

S_FLOOR = 683.364   # Lower bound on the S center (nm)
S_PENALTY = 0.001   # Penalty on squared S absorbance across the spectrum
MIN_SPAN = 0.12     # Minimum decay duration (s)
# Scaling for M height, center, sigma, S height, relative center, sigma and baseline.
SCALE = np.array([0.12, 10., 7., 0.16, 0.6, 12., 0.065])
OFFSET = np.array([0.5, 735, 30, 0.1, 0.5, 24, 0.04])


def cubic(t, start, stop):
    """Return the cubic weight and its partial derivatives with respect to both endpoints."""
    u = np.clip((t - start) / (stop - start), 0., 1.)
    deriv = 6 * u * (1 - u) / (stop - start)
    return 1 - u * u * (3 - 2 * u), deriv * (1 - u), deriv * u


def band(x, height, center, sigma):
    """Evaluate a Gaussian and keep its unit profile and reduced coordinate for the gradient."""
    u = (x - center[:, None]) / sigma[:, None]
    shape = np.exp(-0.5 * u * u)
    return height[:, None] * shape, shape, u


def initial_values(x, y):
    """Estimate starting values from peak positions, ranges and long-wavelength tails."""
    peak = measured_peak(x, y)
    base = np.clip(np.median(y[:, -5:], axis=1), -0.09, 0.30)
    height = np.ptp(y, axis=1)
    fraction = np.clip((peak - 715) / 65, 0, 1)
    return np.column_stack([
        height * (1 - 0.25 * 0.45), peak + 8 * (1 - fraction), 30 + 9 * fraction,
        height * 0.25 + 0.06 * fraction, np.full(len(y), 0.55), np.full(len(y), 22.), base
    ])


def solve(data, stride=1, init=None, ftol=1e-9):
    """Optimize all frames in one pass at the requested wavelength stride."""
    t, wavelengths, measured, reference, stages = data
    # Each pass uses every recorded frame.
    x = wavelengths[::stride].copy()
    y = measured[:, ::stride].copy()
    ref = reference[::stride].copy()
    weights = np.where(long_band(x), 3.0, 1.0)
    early = reference_mask(t)
    info = setup(t, y, measured[early, ::stride])

    # Map two unit variables to the feasible time interval ending at stage III.
    cap = stages[-1]
    room = cap - REFERENCE_END - MIN_SPAN

    def limits(z):
        start = REFERENCE_END + z[-2] * room
        stop = start + MIN_SPAN + z[-1] * (cap - start - MIN_SPAN)
        return start, stop

    def pack(p):
        return ((p - OFFSET) / SCALE).ravel()

    # Both bands are nonnegative. S has zero height during the reference interval.
    lower = np.tile([0., 704, 13, 0, 0, 12, -0.10], (len(t), 1))
    upper = np.tile([np.inf, 822, 75, np.inf, 1, 36, 0.40], (len(t), 1))
    upper[early, 3] = 0
    bounds = list(zip(pack(lower), pack(upper))) + [(0., 1.), (0., 1.)]
    if init is None:
        # Stage II and III endpoints initialize the window. Both endpoints can move.
        p0 = np.clip(initial_values(x, y), lower, upper)
        init = np.r_[pack(p0), (stages[1] - REFERENCE_END) / room, 1.]

    def objective(z):
        # The fifth coordinate is the fractional position of S within its allowed interval.
        p = z[:-2].reshape(-1, 7) * SCALE + OFFSET
        start, stop = limits(z)
        c, ca, cb = cubic(t, start, stop)
        span = np.minimum(p[:, 1] - 10, 731) - S_FLOOR
        center_s = S_FLOOR + p[:, 4] * span
        m, gm, um = band(x, p[:, 0], p[:, 1], p[:, 2])
        s, gs, us = band(x, p[:, 3], center_s, p[:, 5])

        # Weight the total residual. Apply temporal penalties to M and S only.
        residual = m + p[:, 6, None] + c[:, None] * ref - y + s
        loss = np.sum(weights * residual * residual + S_PENALTY * s * s)
        db = 2 * weights * residual
        grad_m = db.copy()
        grad_s = 2 * (weights * residual + S_PENALTY * s)
        loss += temporal(info, m, s, grad_m, grad_s)

        # Project spectral gradients onto height, center, width and offset.
        g = np.zeros_like(p)
        for col, grad, shape, u, peak in ((0, grad_m, gm, um, m), (3, grad_s, gs, us, s)):
            g[:, col] = np.sum(grad * shape, axis=1)
            tmp = grad * peak * u
            g[:, col + 1] = np.sum(tmp, axis=1) / p[:, col + 2]
            g[:, col + 2] = np.sum(tmp * u, axis=1) / p[:, col + 2]
        g[:, 6] = db.sum(axis=1)
        # When the upper bound for S follows M, include the chain rule for the M center.
        g[:, 1] += g[:, 4] * p[:, 4] * (p[:, 1] < 741)
        g[:, 4] *= span
        # Both window coordinates receive contributions from all frames.
        dc = db @ ref
        gv = room * (dc @ (ca + (1 - z[-1]) * cb))
        gw = (cap - start - MIN_SPAN) * (dc @ cb)
        return loss / len(x), np.r_[(g * SCALE).ravel(), gv, gw] / len(x)

    result = minimize(
        objective, init, jac=True, method='L-BFGS-B', bounds=bounds,
        options=dict(maxiter=4500, maxcor=16, gtol=2e-6, ftol=ftol)
    )
    # Convert the optimized relative S position to a wavelength for export.
    p = result.x[:-2].reshape(-1, 7) * SCALE + OFFSET
    p[:, 4] = S_FLOOR + p[:, 4] * (np.minimum(731, p[:, 1] - 10) - S_FLOOR)
    start, stop = limits(result.x)
    frames = np.arange(len(t))
    return dict(z=result.x, ids=frames, use=frames, p=p, c=cubic(t, start, stop)[0],
                start=start, stop=stop, loss=result.fun, nit=result.nit,
                success=result.success, reason=str(result.message))
