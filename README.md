# Two-Gaussian analysis of in situ UV–vis absorption spectra

This repository reproduces the analysis of the L8-BO absorption band during blade coating of PM6:L8-BO films. It contains the three measured absorbance matrices and the analysis described in **Note S1** of the Supporting Information. Each film is fitted independently, using all its time points in both optimization passes.

## Run the analysis

Download and extract the repository. Open a terminal in the folder containing `fit.py`. Use a Python environment with NumPy and SciPy. The reference calculation used Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0.

```bash
python -m pip install -r requirements.txt
python fit.py
```

Only `fit.py` needs to be run. It processes HT, RT and RT-VA in order. RT has the most frames and usually takes the longest. Each run creates a new `results_*` folder beside the script. Wait for the **Results saved in** message, then open **report.html** in a browser. It works offline. The program reads no previous fit results.

## Input data

The first column of each `input/*_absorbance_matrix.csv` file gives time in seconds. Each remaining column gives absorbance in AU at the wavelength in its header, in nm. The analysis sets the first frame to 0 s. All three matrices contain 503 wavelengths from 690.364 to 899.797 nm at a time interval of 0.03 s.

| Film | Coating condition | Frames | Last frame (s) | End of stages I / II / III (s) |
| --- | --- | ---: | ---: | --- |
| HT | Heated substrate | 412 | 12.33 | 1.92 / 2.55 / 3.66 |
| RT | Room temperature | 1,995 | 59.82 | 34.86 / 39.81 / 42.96 |
| RT-VA | Room temperature with vacuum assistance | 401 | 12.00 | 4.89 / 6.57 / 7.20 |

Stage boundaries come from Table S3 and are supplied in `spectra.py`. They are specific to these recordings. The stage III endpoint sets the latest allowed end of the initial correction. The fit continues through the last recorded frame.

## Check a run

Compare the new `summary.csv` with the reference calculation below. The values are rounded for comparison. The maximum width is taken over the **full recording**. Its time does not define the end of film formation.

| Film | Decay start (s) | Decay end (s) | Maximum M FWHM (nm) | Time of maximum (s) | Full-spectrum RMSE (mAU) |
| --- | ---: | ---: | ---: | ---: | ---: |
| HT | 2.5385 | 3.6600 | 158.654 | 2.88 | 4.470 |
| RT | 40.6157 | 42.9600 | 90.540 | 42.09 | 5.721 |
| RT-VA | 6.7109 | 7.2000 | 90.970 | 11.10 | 2.893 |

The fitted decay end reaches its upper bound in all three films. These times therefore reflect the imposed stage III limits. The reported RMSE is unweighted and covers every frame and wavelength. Local residuals can be larger. Inspect individual spectra in the report, especially around 6.3–7.0 s for RT-VA. Small numerical differences can arise across platforms and optimizer versions.

## Model and fitting procedure

The fit uses two symmetric Gaussian bands in wavelength space, a wavelength-independent baseline and a fixed initial residual profile.

$$
\widehat{Y}(\lambda,t) = M(\lambda,t) + S(\lambda,t) + A(t) + c(t)R_0(\lambda)
$$

- **M** tracks the moving main band. **S** accounts for short-wavelength absorption, including the developing shoulder. The decomposition alone cannot identify a distinct molecular species or determine its population.
- Each Gaussian has a height, a center and a standard deviation. FWHM is approximately 2.35482 times the standard deviation. Heights are nonnegative. The M center lies between 704 and 822 nm. The S center lies between 683.364 nm and the lower of 731 nm and the M center minus 10 nm. The allowed standard deviations are 13–75 nm for M and 12–36 nm for S. The baseline ranges from −0.10 to 0.40 AU.
- **Initial correction.** At each wavelength, the median of the first 11 frames (0–0.30 s inclusive) defines the initial spectrum. Subtracting a fitted single Gaussian and a constant gives the fixed profile R₀. The height of S is zero throughout this interval. A Gaussian filter is used only to locate maxima for initialization and display. The initial median and the observations used in the fit are unsmoothed.
- **Decay.** For a start time a and an end time b, set u to (t − a)/(b − a) clipped to [0, 1]. The correction weight is c = 1 − 3u² + 2u³. Both endpoints are optimized jointly with the spectral parameters. The start must be at least 0.30 s and the duration at least 0.12 s. The stage II and III endpoints initialize the search.
- **Objective.** Squared residuals of the total spectrum have weight 3 at 790–850 nm and 1 elsewhere. A penalty of 0.001 times the sum of squared S absorbances discourages unnecessary S contributions. Adaptive penalties on M and S compare adjacent spectra and spectra about 0.60 s apart. The latter also penalizes opposing changes in the two bands. The weights decrease as the measured spectral shape changes more rapidly.
- **Optimization.** SciPy L-BFGS-B uses analytical gradients. A first pass samples every seventh wavelength. A second pass reoptimizes all parameters at all 503 wavelengths. No time points are interpolated.

## Files and outputs

| Source | Role |
| --- | --- |
| `fit.py` | Runs both passes and writes tables and the interactive report |
| `spectra.py` | Loads measurements, defines stage boundaries and constructs R₀ |
| `model.py` | Defines the model, parameter bounds, objective and gradient |
| `time_terms.py` | Computes the adaptive temporal weights and penalties |
| `report_template.html` | Provides the offline viewer used to generate each report |

The report exports the selected frame and each time trace as CSV. Frame numbers start at 1. Residuals in the viewer are measured minus fitted absorbance, in mAU.

- `summary.csv` gives one row per film, including both iteration counts.
- `*_parameters.csv` gives one row per frame. `S_percent` is 100 times the integrated S area divided by the summed M and S areas within the measured wavelength interval. `opposite_mAU` summarizes opposing changes over 20 frames, using the first frame as the reference for earlier times. Interpret the S center and width cautiously when `S_near_zero` or `S_center_below_edge` is 1.
- `*_R0.csv` gives the residual template in AU for each wavelength.
- `*.npz` stores the fit and optimizer state. The seven columns of `p` are M height, center, standard deviation, S height, center, standard deviation and the baseline A, in that order.
