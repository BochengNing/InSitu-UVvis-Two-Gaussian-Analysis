# Two-Gaussian analysis of in situ UV–vis spectra

The code and measured spectra in this repository reproduce the two-Gaussian analysis of L8-BO absorption during blade coating of PM6:L8-BO films (**Note S1**, Supporting Information). The code fits all frames of each film jointly and processes the three films independently.

## Run the analysis

Download and extract the repository. Open a terminal in the folder containing [`fit.py`](fit.py) and run both commands in the same Python environment.

```bash
python -m pip install -r requirements.txt
python fit.py
```

The script processes HT, RT and RT-VA in sequence. Each run starts from the three measured matrices and creates a new `results_*` folder. When the terminal displays **Results saved in**, open **`report.html`** in that folder. The offline report displays each spectrum and its residuals (measured minus fitted absorbance, in mAU). You can export individual frames and time traces as CSV files.

The reference run used Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. [`requirements.txt`](requirements.txt) lists the minimum package versions specified for this project.

## Measurements

The first column of each CSV file in [`input/`](input/) gives time in seconds. The other columns give absorbance (AU) at the wavelengths listed in the header (nm). Each spectrum contains **503 wavelengths spanning 690.364–899.797 nm**. Spectra were recorded every **0.03 s**, with time measured from the first frame.

| Film | Coating condition | Frames | Last frame (s) | Stage I / II / III ends (s) |
| --- | --- | ---: | ---: | --- |
| [HT](input/HT_absorbance_matrix.csv) | Heated substrate | 412 | 12.33 | 1.92 / 2.55 / 3.66 |
| [RT](input/RT_absorbance_matrix.csv) | Room temperature | 1,995 | 59.82 | 34.86 / 39.81 / 42.96 |
| [RT‑VA](input/RT-VA_absorbance_matrix.csv) | Room temperature, vacuum assisted | 401 | 12.00 | 4.89 / 6.57 / 7.20 |

The stage boundaries in [`spectra.py`](spectra.py) are cumulative times derived from the durations in **Table S3**. They apply to these recordings. The stage III endpoint sets the latest time at which the initial correction can reach zero. Fitting continues through the last frame.

## Reference results

Compare `summary.csv` with the rounded values below. The decay interval refers to the initial correction. The full width at half maximum (FWHM) of the moving band M is evaluated over the full recording. The root mean square error (RMSE) gives equal weight to every frame and wavelength.

| Film | Decay interval (s) | Max. M FWHM (nm) | Time of max. (s) | RMSE (mAU) |
| --- | ---: | ---: | ---: | ---: |
| HT | 2.5385–3.6600 | 158.654 | 2.88 | 4.470 |
| RT | 40.6157–42.9600 | 90.540 | 42.09 | 5.721 |
| RT‑VA | 6.7109–7.2000 | 90.970 | 11.10 | 2.893 |

For all three films, the fitted correction ends at the upper bound set by stage III. The time of maximum FWHM does not define the end of film formation.

## Spectral model

$$
\widehat{Y}(\lambda,t) = M(\lambda,t) + S(\lambda,t) + A(t) + c(t)R_0(\lambda)
$$

The moving band **M** tracks the position, width and intensity of the main L8-BO absorption band. **S** describes the short-wavelength contribution, including the emerging shoulder. Both bands are symmetric Gaussians in wavelength space. **A** is a wavelength-independent baseline fitted separately for each frame.

### Initial correction

The initial spectrum is the pointwise median of the first 11 frames (0–0.30 s inclusive). Subtracting a fitted single Gaussian and a constant baseline gives the fixed residual profile R₀. The height of S is fixed at zero over this interval. The fit and the initial median use unsmoothed measurements. Gaussian smoothing is used only to locate maxima for initialization and display.

For decay start $a$ and end $b$, the correction weight follows a cubic function.

$$
u = \min\left(1,\max\left(0,\frac{t-a}{b-a}\right)\right), \qquad c(t) = 1-3u^2+2u^3
$$

The optimizer estimates both endpoints jointly with the spectral parameters. The end times of stages II and III supply the initial guesses. Decay starts no earlier than 0.30 s, lasts at least 0.12 s and ends by the close of stage III.

### Fitting procedure

SciPy's L-BFGS-B optimizer uses analytical gradients. The first pass uses every seventh wavelength. The second pass refines all parameters using all 503 wavelengths. Both passes use every frame.

The squared residual of the total spectrum has weight 3 at 790–850 nm and 1 elsewhere. A weak penalty on the squared absorbance of S limits its contribution. Adaptive temporal penalties compare M and S spectra in adjacent frames and in frames approximately 0.60 s apart. The latter term also penalizes opposing changes in M and S at the same wavelength.

<details>
<summary>Parameter bounds and regularization coefficients</summary>

| Parameter | M | S |
| --- | --- | --- |
| Height (AU) | Nonnegative | Nonnegative, fixed at zero through 0.30 s |
| Center (nm) | 704–822 | 683.364 to the smaller of 731 and the M center minus 10 nm |
| Standard deviation (nm) | 13–75 | 12–36 |

The baseline ranges from −0.10 to 0.40 AU. The FWHM of each Gaussian is approximately 2.35482 times its standard deviation. The coefficient of the squared S penalty is 0.001. The adjacent-frame penalty has a base coefficient of 0.75 at the reference interval of 0.03 s. The coefficient for the 0.60 s comparison is at most 0.12. Both penalties relax as the measured spectral shape changes more rapidly.

</details>

## Output files

| File | Contents |
| --- | --- |
| `report.html` | Interactive spectra, residuals and parameter traces |
| `summary.csv` | One row per film, including iteration counts for both passes |
| `*_parameters.csv` | One row per frame, numbered from 1 |
| `*_R0.csv` | Initial residual profile in AU at each wavelength |
| `*.npz` | Fitted parameters, time and wavelength axes, correction and optimization results |

`S_percent` gives the area of S as a percentage of the summed areas of M and S within the measured wavelength range. It does not measure a molecular population. Interpret the S center and width cautiously when `S_near_zero` or `S_center_below_edge` is 1.

`opposite_mAU` measures opposing changes in M and S relative to the spectrum 20 frames earlier. For the first 20 frames, the reference is the first frame. In each NumPy archive, the columns of `p` give the height, center and standard deviation of M, followed by the same three quantities for S and the baseline A.

## Source files

| File | Role |
| --- | --- |
| [`fit.py`](fit.py) | Runs both passes and writes the results |
| [`spectra.py`](spectra.py) | Reads the measurements, defines stage boundaries and constructs R₀ |
| [`model.py`](model.py) | Defines the spectral model, bounds, objective and gradient |
| [`time_terms.py`](time_terms.py) | Computes the adaptive temporal weights and penalties |
| [`report_template.html`](report_template.html) | Provides the template for the offline report |
