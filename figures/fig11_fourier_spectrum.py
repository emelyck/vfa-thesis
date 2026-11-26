"""
Figure 11 -- Average amplitude of the Fourier modes <|a_n|>.
============================================================

What the figure shows
---------------------
The mean amplitude of each Fourier mode of the contour, for n = 2 to 30. The
amplitudes fall with the mode number: low modes are large-scale deformations
of the whole vesicle and are cheap in bending energy, high modes are
small-scale wiggles and are expensive, so thermal energy excites them less.

Note on notation
----------------
This figure uses the FOURIER decomposition of the contour, indexed by n. It
is a different (though related) decomposition from the Legendre one indexed
by l that is used everywhere else in the analysis, and the two should not be
mixed up: the quantity fitted to obtain kappa is the Legendre amplitude
<xi_l>, not <|a_n|>.

Usage
-----
    python figures/fig11_fourier_spectrum.py data/ output/
"""

import os

import numpy as np

from _common import parse_args, plt, BLUE

data_dir, out_dir = parse_args()

N_SHOW = 30

A = np.genfromtxt(
    os.path.join(data_dir, "fourier_amplitudes.txt"), skip_header=1, delimiter=","
)
if np.isnan(A[:, -1]).all():
    A = A[:, :-1]

nn = np.arange(2, min(N_SHOW + 1, A.shape[1]))
mean = np.abs(A[:, nn]).mean(axis=0)

fig, ax = plt.subplots(figsize=(7.0, 4.8))
ax.plot(nn, mean, "o-", color=BLUE, ms=5, lw=1.2)

ax.set_xlabel(r"Fourier mode  $n$")
ax.set_ylabel(r"$\langle |a_n| \rangle$")
ax.set_xlim(nn[0] - 0.8, nn[-1] + 0.8)

fig.savefig(os.path.join(out_dir, "fig4_espectro_fourier.png"))
print(f"wrote fig4_espectro_fourier.png  (modes {nn[0]}-{nn[-1]})")
