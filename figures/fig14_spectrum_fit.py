"""
Figure 14 -- Legendre spectrum with the fit, and the value of kappa.
====================================================================

This is the figure the whole thesis builds towards: the measured amplitudes
<xi_l> on a logarithmic axis, with the Canham-Helfrich prediction fitted to
them, giving kappa and Sigma_tilde.

Choices made here, and why
--------------------------
modes fitted, l = 2 to 9
    From l = 10 onwards the measured amplitude is of the same size as its own
    error bar (for l = 10: amplitude 1.21e-6, error bar 0.72e-6). A point that
    cannot be distinguished from zero does not constrain the model, and
    including it only adds noise. Those modes are still DRAWN, as open
    symbols, so the reader can see where the data stops being informative
    instead of having to take it on trust.

error bars
    Standard error of the mean, corrected for temporal correlation:
    SEM = sigma / sqrt(N_ef) with N_ef = T / tau_l. See src/vfa_stats.py.

weighting
    The residual of each mode is divided by var(xi_l), which is the scheme
    used by the collaborating group (Giant Vesicle Book, Eq. 14.14). It is
    used here so that the result can be compared directly with the value they
    reported for this same segment. The covariance matrix is rescaled by
    chi2/dof, because var(xi_l) is a relative weight and not an uncertainty.
    src/vfa_model.py explains this in more detail, and the robustness of the
    result against this choice is checked in tableA2_weighting_schemes.py.

Expected output for V4 segment 5:
    kappa = 48.8 +- 10.2 kT,  Sigma_tilde = -3.27 +- 2.14
    Collaborators reported     48.558          and         -2.791

Usage
-----
    python figures/fig14_spectrum_fit.py data/ output/
"""

import os

import numpy as np

from _common import parse_args, plt, FPS, BLUE, RED

import vfa_stats as st
from vfa_model import load_amplitudes, model, fit

data_dir, out_dir = parse_args()

L_FIT = np.arange(2, 10)        # modes included in the fit
L_SHOW = np.arange(2, 16)       # modes drawn

A = load_amplitudes(os.path.join(data_dir, "legendre_amplitudes.txt"))
n_frames = A.shape[0]

mean = A[:, L_SHOW].mean(axis=0)
err = np.array([st.sem(A[:, l]) for l in L_SHOW])

(kappa, sig), (d_kappa, d_sig), chi2_dof = fit(A, 2, 9, weighting="variance")
print(f"kappa = {kappa:.1f} +- {d_kappa:.1f} kT")
print(f"Sigma = {sig:+.2f} +- {d_sig:.2f}")
print(f"chi2/dof (against SEM) = {chi2_dof:.2f}")

fig, ax = plt.subplots(figsize=(7.0, 5.2))

# Only positive amplitudes can go on a log axis. Any mode that came out
# negative is skipped here -- that happens at high l where the amplitude is
# pure noise, and silently dropping those points is exactly the trap this
# script avoids by also drawing the open symbols.
positive = mean > 0
fitted = np.isin(L_SHOW, L_FIT) & positive
shown = (~np.isin(L_SHOW, L_FIT)) & positive

ax.errorbar(L_SHOW[fitted], mean[fitted], yerr=err[fitted],
            fmt="o", ms=6, color=BLUE, capsize=3, lw=1.1,
            label="modes included in the fit")
ax.errorbar(L_SHOW[shown], mean[shown], yerr=err[shown],
            fmt="o", ms=6, mfc="white", mec=BLUE, color=BLUE,
            capsize=3, lw=1.1, label="modes not included")

xx = np.linspace(L_FIT[0], L_FIT[-1] + 0.4, 300)
ax.plot(xx, model(xx, kappa, sig), color=RED, lw=2.0,
        label=(rf"fit:  $\kappa$ = {kappa:.1f} $\pm$ {d_kappa:.1f} $k_BT$,  "
               rf"$\tilde{{\Sigma}}$ = {sig:.2f} $\pm$ {d_sig:.2f}"))

ax.set_yscale("log")
ax.set_xlim(L_SHOW[0] - 0.6, L_SHOW[-1] + 0.6)
ax.set_xticks(range(2, 16, 2))
ax.set_xlabel(r"Legendre mode  $l$")
ax.set_ylabel(r"$\langle \xi_l \rangle$")
ax.legend(frameon=False, fontsize=9.5, loc="upper right")

fig.savefig(os.path.join(out_dir, "spectrum_fit_EN.png"))
print(f"wrote spectrum_fit_EN.png  ({n_frames} frames, {n_frames / FPS:.1f} s)")
