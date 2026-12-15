"""Input matrices, stage boundaries, initial residual and Gaussian spectra."""

import csv
from pathlib import Path
import re

import numpy as np
from scipy.special import ndtr
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares


ROOT = Path(__file__).resolve().parent
# Fit each processing condition independently.
GROUPS = ("HT", "RT", "RT-VA")

# End of the initial interval, in seconds.
REFERENCE_END = 0.30
# FWHM / sigma for a Gaussian.
FWHM_FACTOR = 2.354820045


def reference_mask(time):
    """Include both endpoints, allowing for rounding in the timestamps."""
    return (time >= 0) & (time <= REFERENCE_END + 1e-8)


def rms_mau(values, axis=None):
    """Root mean square in mAU. Use axis=1 for one value per frame."""
    return np.sqrt(np.mean(values * values, axis=axis)) * 1000


# Cumulative end times (s) for stages I, II and III from Table S3.
STAGE_BOUNDARIES = {
    "HT": (1.92, 2.55, 3.66),
    "RT": (34.86, 39.81, 42.96),
    "RT-VA": (4.89, 6.57, 7.20),
}


WAVELENGTH_HEADER = re.compile(r"A_([0-9.]+)nm_AU", re.IGNORECASE)


# Read the time column followed by absorbance at each sampled wavelength.
def load_matrix(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream))
    try:
        wavelength = np.array([
            # Accept numeric headers or unit-labelled columns.
            float(match.group(1) if (match := WAVELENGTH_HEADER.fullmatch(field.strip())) else field)
            for field in header[1:]
        ])
    except ValueError as exc:
        raise ValueError(f"{path}: expected wavelength_nm columns after the time column.") from exc
    matrix = np.loadtxt(path, delimiter=",", skiprows=1, encoding="utf-8-sig", ndmin=2)
    time, absorbance = matrix[:, 0], matrix[:, 1:]
    if absorbance.shape[1] != wavelength.size or not np.isfinite(matrix).all():
        raise ValueError(f"{path}: expected finite absorbance and one column per wavelength.")
    # Sort wavelengths and their corresponding intensities together.
    order = np.argsort(wavelength)
    wavelength, absorbance = wavelength[order], absorbance[:, order]
    if (
        time.size < 12 or wavelength.size < 25 or wavelength[0] > 705 or wavelength[-1] < 850
        or not np.isfinite(wavelength).all() or np.any(np.diff(wavelength) <= 0)
        or np.any(np.diff(time) <= 0)
    ):
        raise ValueError(f"{path}: expected increasing time and unique wavelengths covering both bands.")
    # Set the time origin to the first acquisition.
    return time - time[0], wavelength, absorbance


def gaussian(wavelength, height, center, sigma):
    return height * np.exp(-0.5 * ((wavelength - center) / sigma) ** 2)


# Fit the initial median spectrum with one Gaussian and a constant.
def one_gaussian(wavelength, observed):
    h = max(float(np.ptp(observed)), 0.01)
    level = np.clip(np.median(observed[-8:]), -0.09, 0.49)
    # Initial height, center, standard deviation and offset.
    guess = np.array([h, np.clip(wavelength[np.argmax(observed)], 706, 805), 31, level])
    return least_squares(
        lambda w: gaussian(wavelength, *w[:3]) + w[3] - observed,
        guess,
        bounds=([0, 700, 10, -0.1], [max(3.0, 3 * h), 835, 85, 0.5]),
        x_scale=[0.5, 40, 25, 0.1],
    ).x


# Construct a separate, fixed residual template for each film.
def initial_reference(time, wavelength, measured):
    initial = reference_mask(time)
    if np.count_nonzero(initial) < 3:
        raise ValueError(f"The run needs at least three frames between 0 and {REFERENCE_END:.2f} s.")
    # Use the pointwise median without smoothing along wavelength.
    initial_spectrum = np.median(measured[initial], axis=0)
    reference_peak = one_gaussian(wavelength, initial_spectrum)
    # The residual includes any departure from the initial single Gaussian.
    reference = initial_spectrum - gaussian(wavelength, *reference_peak[:3]) - reference_peak[3]

    return reference


# The same fixed interval is used at every time point.
def long_band(x):
    return (x >= 790) & (x <= 850)


# Smooth only to locate the maximum for initialization and display.
def measured_peak(x, intensity):
    smooth = gaussian_filter1d(intensity, sigma=2, axis=-1)
    return x[np.argmax(smooth, axis=-1)]


def load(name):
    """Return times, wavelengths, observations, template and stage boundaries."""
    path = ROOT / "input" / f"{name}_absorbance_matrix.csv"
    t, x, y = load_matrix(path)
    return t, x, y, initial_reference(t, x, y), STAGE_BOUNDARIES[name]


def observe(p, x):
    """Evaluate M and S and integrate each over the measured wavelength range."""
    m = gaussian(x, p[:, 0, None], p[:, 1, None], p[:, 2, None])
    s = gaussian(x, p[:, 3, None], p[:, 4, None], p[:, 5, None])

    def area(height, center, sigma):
        # The common sqrt(2 pi) factor cancels in the area ratio.
        return height * sigma * (ndtr((x[-1] - center) / sigma) - ndtr((x[0] - center) / sigma))

    m_area, s_area = area(*p[:, :3].T), area(*p[:, 3:6].T)
    return m, s, 100 * s_area / np.maximum(m_area + s_area, 1e-12)
