"""Adaptive temporal penalties on the two component spectra."""
import numpy as np

FRAME = 0.03       # Reference interval (s)
LAG = 0.60         # Target separation (s)
FIRST = 0.75       # Base coefficient for first differences
CROSS = 0.12       # Maximum coefficient for longer intervals


def setup(t, y, base):
    """Precompute time pairs and weights from the observations once per pass."""
    # Variance across wavelengths removes uniform offsets in early pair differences.
    m, n = np.triu_indices(len(base), 1)
    noise2 = max(float(np.median(np.var(base[m] - base[n], axis=1))), 1e-16)

    # Use actual frame intervals. Relax the penalty when spectral shape changes rapidly.
    q = FRAME / np.diff(t)
    change = np.var(np.diff(y, axis=0), axis=1)
    speed2 = np.maximum(0, change - noise2) * q**2
    first = FIRST * q * (0.25 + 0.75 / (1 + speed2 / noise2))

    # Pair each frame with the nearest sample 0.60 s earlier. Break ties toward the past.
    j = np.flatnonzero(t >= LAG)
    right = np.searchsorted(t, t[j] - LAG)
    left = np.maximum(right - 1, 0)
    i = np.where(abs(t[right] - t[j] + LAG) < abs(t[left] - t[j] + LAG), right, left)
    valid = i < j
    i, j = i[valid], j[valid]
    net = np.maximum(0, np.var(y[j] - y[i], axis=1) - noise2)
    cross = CROSS / (1 + net / (9 * noise2))**2
    return first[:, None], i, j, cross[:, None]


def temporal(info, m, s, grad_m, grad_s):
    """Return temporal loss and accumulate the derivatives in the gradient arrays."""
    first, i, j, weight = info
    a, b = m[j] - m[i], s[j] - s[i]

    # Opposing changes incur an additional cost only where the product is negative.
    neg = np.minimum(a * b, 0.)
    ratio = neg / (a * a + b * b + 1e-16)
    anti = 4 * neg * ratio
    da = 8 * ratio * (b - a * ratio)
    db = 8 * ratio * (a - b * ratio)

    # Combine the ordinary and opposing changes. Endpoints receive opposite gradients.
    loss = np.sum(weight * (0.5 * (a * a + b * b + anti)))
    for grad, value in ((grad_m, 0.5 * a + 0.25 * da), (grad_s, 0.5 * b + 0.25 * db)):
        force = 2 * weight * value
        grad[j] += force
        np.add.at(grad, i, -force)  # An earlier frame can appear in several pairs.

    # Penalize adjacent spectral differences without imposing monotonicity.
    for values, grad in ((m, grad_m), (s, grad_s)):
        step = np.diff(values, axis=0)
        loss += np.sum(first * step**2)
        adj = 2 * first * step
        grad[1:] += adj
        grad[:-1] -= adj
    return loss
