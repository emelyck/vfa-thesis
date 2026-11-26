"""
Figure 10 -- Time-averaged angular correlation function <Xi(gamma)>.
====================================================================

What the figure shows
---------------------
The angular correlation function compares the deformation of the contour at
two points separated by an angle gamma. It is averaged over all the frames of
the segment, and drawn with TWO shaded bands that mean different things:

  light band, +-1 sigma(gamma)
      The spread of the instantaneous Xi(gamma, t) across frames. This is a
      property of the VESICLE: how different the contour configurations are
      from one image to the next. Recording for longer does not shrink it.

  dark band, +- sigma(gamma) / sqrt(N_ef(gamma))
      The standard error of the mean. This is a property of the MEASUREMENT:
      how well the averaged curve is known. Recording for longer does shrink
      it. Only this band is relevant when fitting.

Both are drawn because they answer different questions, and confusing them is
the usual mistake: quoting sigma as if it were the uncertainty of the average
overstates the error, and quoting sigma/sqrt(T) understates it.

N_ef is computed separately at every angle, because the temporal correlations
of Xi(gamma, t) differ with the angular separation: some separations lose
their correlation quickly and others slowly. For this vesicle N_ef ranges from
about 3.9 to 40.6 with a median of 5.6, so the dark band is not of uniform
width.

Usage
-----
    python figures/fig10_angular_correlation.py data/ output/
"""

import os

import numpy as np

from _common import parse_args, plt, FPS, BLUE, RED

import vfa_stats as st

data_dir, out_dir = parse_args()

# ----------------------------------------------------------------------
# Input: one row per frame, one column per angular separation gamma.
# ----------------------------------------------------------------------
Xi = np.genfromtxt(
    os.path.join(data_dir, "angular_correlation.txt"), skip_header=1, delimiter=","
)
if np.isnan(Xi[:, -1]).all():
    Xi = Xi[:, :-1]

n_frames, n_angles = Xi.shape
gamma = np.linspace(0.0, 360.0, n_angles, endpoint=False)

# ----------------------------------------------------------------------
# The two bands, computed column by column (one column = one angle).
# ----------------------------------------------------------------------
mean = Xi.mean(axis=0)
sigma = Xi.std(axis=0, ddof=1)

# N_ef has to be estimated at EVERY angle separately -- see the docstring.
n_ef = np.array([st.n_effective(Xi[:, j]) for j in range(n_angles)])
sem = sigma / np.sqrt(n_ef)

print(f"frames = {n_frames}, duration = {n_frames / FPS:.1f} s")
print(f"N_ef: min {n_ef.min():.1f}, max {n_ef.max():.1f}, median {np.median(n_ef):.1f}")

# ----------------------------------------------------------------------
# Plot.
# ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.2, 4.8))

ax.fill_between(gamma, mean - sigma, mean + sigma,
                color=BLUE, alpha=0.15, lw=0,
                label=r"$\pm\,1\sigma$  (variability between images)")
ax.fill_between(gamma, mean - sem, mean + sem,
                color=BLUE, alpha=0.45, lw=0,
                label=r"$\pm\,\sigma/\sqrt{N_{\mathrm{ef}}}$  (error of the mean)")
ax.plot(gamma, mean, color=BLUE, lw=1.6, label=r"$\langle \Xi(\gamma) \rangle$")

ax.axhline(0.0, color=RED, lw=0.8, ls=":")

ax.set_xlim(0, 360)
ax.set_xticks(range(0, 361, 45))
ax.set_xlabel(r"angular separation  $\gamma$  (degrees)")
ax.set_ylabel(r"$\langle \Xi(\gamma) \rangle$")
ax.legend(frameon=False, fontsize=9.5)

fig.savefig(os.path.join(out_dir, "fig_correlacion_angular.png"))
print("wrote fig_correlacion_angular.png")
