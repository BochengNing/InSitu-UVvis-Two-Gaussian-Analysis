"""Fit all three in situ absorption matrices and generate an offline report."""

import base64
import csv
from datetime import datetime
import json
import os

# Set thread limits before importing NumPy and SciPy.
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

from model import solve
from spectra import FWHM_FACTOR, GROUPS, ROOT, load, measured_peak, observe, rms_mau

SUMMARY_COLUMNS = [
    "group", "frames", "start_s", "stop_s", "max_M_FWHM_nm", "time_of_max_s",
    "full_RMSE_mAU", "warm_iterations", "iterations",
]
FRAME_COLUMNS = [
    "frame", "time_s", "M_height_AU", "M_center_nm", "M_sigma_nm", "M_FWHM_nm",
    "S_height_AU", "S_center_nm", "S_sigma_nm", "S_FWHM_nm", "A_AU", "c",
    "S_percent", "rmse_mAU", "opposite_mAU", "S_center_below_edge", "S_near_zero",
]


def diagnostics(group, result):
    """Compute the in-band share of S, unweighted RMSE and opposing changes."""
    t, x, y, ref, _ = group
    p = result["p"]
    m, s, share = observe(p, x)
    error = m + s + p[:, 6, None] + result["c"][:, None] * ref - y

    # This diagnostic compares with 20 frames earlier or the first frame.
    # The optimization uses actual elapsed time in time_terms.py.
    previous = np.maximum(np.arange(len(t)) - 20, 0)
    u, v = m - m[previous], s - s[previous]
    opposite = np.where(u * v < 0, np.minimum(abs(u), abs(v)), 0)
    return share, rms_mau(error, 1), rms_mau(opposite, 1)


def fit_group(name, dest):
    """Run both passes for one film and export its tables and report data."""
    group = load(name)
    t, x, y, ref, stage = group

    # Keep every time point for both passes.
    print(name, "1/2  Initial fit on a reduced wavelength grid", flush=True)
    warm = solve(group, stride=7, ftol=1e-8)
    print(name, "2/2  Refinement on the full grid", flush=True)
    result = solve(group, init=warm["z"])
    if not (warm["success"] and result["success"]):
        raise RuntimeError(
            f"{name} failed to converge. Optimizer messages: "
            f"{warm['reason']} / {result['reason']}"
        )

    np.savez_compressed(
        dest / f"{name}.npz", **result, reference=ref, time=t, wavelength=x
    )
    p, c = result["p"], result["c"]
    share, error, cancel = diagnostics(group, result)
    width = p[:, 2] * FWHM_FACTOR
    table = np.column_stack([
        np.arange(1, len(t) + 1), t, p[:, :3], width, p[:, 3:6],
        p[:, 5] * FWHM_FACTOR, p[:, 6], c, share, error, cancel,
        p[:, 4] < x[0], p[:, 3] < 1e-6,
    ])
    np.savetxt(
        dest / f"{name}_parameters.csv", table, delimiter=",",
        header=",".join(FRAME_COLUMNS), comments="",
    )
    np.savetxt(
        dest / f"{name}_R0.csv", np.column_stack([x, ref]), delimiter=",",
        header="wavelength_nm,R0_AU", comments="",
    )

    # Embed all measurements as little-endian float64 in the offline viewer.
    entry = dict(
        t=t, x=x, y=base64.b64encode(y.astype("<f8").tobytes()).decode(),
        stage=stage, ref=ref, raw=measured_peak(x, y),
        fit=dict(p=p, share=share, c=c, error=error, cancel=cancel),
    )
    summary = [
        name, len(t), result["start"], result["stop"], width.max(),
        t[width.argmax()], np.sqrt(np.mean(error**2)), warm["nit"], result["nit"],
    ]
    print(name, "maximum M FWHM", round(width.max(), 3), "nm", flush=True)
    return entry, summary


def main():
    template_path = ROOT / "report_template.html"
    if not template_path.is_file():
        raise FileNotFoundError(f"Missing report template at {template_path}")

    dest = ROOT / datetime.now().strftime("results_%Y%m%d_%H%M%S_%f")
    dest.mkdir()
    print("Run directory", dest, flush=True)
    data, rows = {}, []
    for name in GROUPS:
        data[name], summary = fit_group(name, dest)
        rows.append(summary)

    with (dest / "summary.csv").open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.writer(out)
        writer.writerow(SUMMARY_COLUMNS)
        writer.writerows(rows)

    template = template_path.read_text(encoding="utf-8")
    if template.count("__PAYLOAD__") != 1:
        raise ValueError("The report template must contain one __PAYLOAD__ marker.")
    payload = json.dumps(
        dict(data=data, rows=rows), default=lambda a: a.tolist(),
        separators=(",", ":"), allow_nan=False,
    )
    (dest / "report.html").write_text(
        template.replace("__PAYLOAD__", payload), encoding="utf-8"
    )
    print("Results saved in", dest)


if __name__ == "__main__":
    main()
