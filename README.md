# Vesicle fluctuation analysis — figures and calculations

Code accompanying the undergraduate thesis

> **Study of the mechanical properties of lipid membranes using giant vesicles and thermal fluctuation analysis**
> Dynna Rangel Peñafiel — Physics Department, Universidad de los Andes, Bogotá
> Director: Chad Leidy, PhD — December 2026

This repository contains the code that produced every figure and every
uncertainty reported in the thesis. Each script is self-contained, carries a
docstring explaining what the figure shows and why each choice was made, and
can be run on its own.

---

## What is here

```
src/
    vfa_core.py     contour detection from the video frames
    vfa_stats.py    autocorrelation time, effective sample size, error bars
    vfa_model.py    the Canham–Helfrich expression and the fits
figures/
    _common.py      shared plotting style and acquisition parameters
    fig09_four_vesicles.py
    fig10_angular_correlation.py
    fig11_fourier_spectrum.py
    fig12_mode_time_series.py
    fig13_legendre_linear.py
    fig14_spectrum_fit.py
    tableA1_uncertainties.py
    tableA2_weighting_schemes.py
data/
    legendre_amplitudes.txt   (see data/README.md)
```

## Which script makes which figure

| Thesis | Figure | Script |
|---|---|---|
| §5.2 | Fig. 9 — the four vesicles with their detected contours | `figures/fig09_four_vesicles.py` |
| §5.4 | Fig. 10 — angular correlation function with its two bands | `figures/fig10_angular_correlation.py` |
| §5.5 | Fig. 11 — Fourier mode amplitudes | `figures/fig11_fourier_spectrum.py` |
| §5.5 | Fig. 12 — time series of selected modes | `figures/fig12_mode_time_series.py` |
| §5.6 | Fig. 13 — Legendre spectrum, linear scale | `figures/fig13_legendre_linear.py` |
| §5.7 | Fig. 14 — Legendre spectrum with the fit, **κ and Σ̃** | `figures/fig14_spectrum_fit.py` |
| App. A | Table A.1 — error bar of each amplitude | `figures/tableA1_uncertainties.py` |
| App. A | Table A.2 — the fit under three weightings | `figures/tableA2_weighting_schemes.py` |

The two table scripts print LaTeX directly, so the numbers in the document
cannot drift away from the numbers the code produces.

## Running it

```bash
pip install -r requirements.txt

python figures/fig14_spectrum_fit.py data/ output/
```

Every script takes the same two arguments: the directory holding the data
files, and the directory to write into.

To regenerate everything that does not need the raw videos:

```bash
for s in fig10_angular_correlation fig11_fourier_spectrum \
         fig12_mode_time_series fig13_legendre_linear \
         fig14_spectrum_fit tableA1_uncertainties tableA2_weighting_schemes; do
    python figures/$s.py data/ output/
done
```

`fig09_four_vesicles.py` additionally needs the `.tif` recordings — see
`data/README.md`.

---

## The main result

Running `fig14_spectrum_fit.py` on vesicle V4, segment 5 (1288 frames, 22.0 s)
gives

```
kappa = 48.8 +- 10.2 kT
Sigma = -3.27 +- 2.14
```

against the values the collaborating group reported independently for the same
segment, κ = 48.558 and Σ̃ = −2.791.

## How the uncertainties are built

This is the part of the analysis worth reading the code for, and it lives in
`src/vfa_stats.py`.

A recording of 1288 frames does **not** contain 1288 independent measurements
of the membrane shape. The membrane takes a finite time to change, so one
frame and the next show almost the same configuration. The number of
independent configurations is estimated from the integral autocorrelation time
of each mode,

```
tau_l  = 1 + 2 * sum_k rho_l(k)        truncated at the first negative rho
N_ef   = T / tau_l
SEM    = sigma_l / sqrt(N_ef)          and NOT sigma_l / sqrt(T)
```

For the mode `l = 2`, `tau` is 4.57 s and the segment lasts 22.0 s, so
`N_ef = 4.8`. Dividing by `sqrt(1288)` instead of `sqrt(4.8)` would make that
error bar about 16 times too small.

The uncertainties on κ and Σ̃ come from the covariance matrix of the fit. The
weighting used by the collaborating group divides each residual by
`var(xi_l)`, which works as a relative weight between modes but is not the
uncertainty of the point, so the covariance matrix is rescaled by `chi2/dof`.
`tableA2_weighting_schemes.py` repeats the fit under three different weightings
and shows that the three values of κ agree within their uncertainties.

---

## Attribution

The experimental work, the protocol and its optimisation, the selection of the
vesicles and the interpretation of the results are the author's.

The quantitative fluctuation analysis of the ten segments was carried out
independently by Avneesh Singh, under the supervision of Dr. Tripta Bhatia at
IISER Mohali. The files under `data/` are their output, and the code here reads
them.

The code in this repository was developed by the author with the assistance of
Claude (Anthropic); every result it produces was checked against the
experimental data and against the values reported by the collaborating group.
See the corresponding declaration in the thesis.

## License

MIT — see `LICENSE`.
