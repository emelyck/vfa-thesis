"""
Figure 13 -- Legendre amplitude spectrum on a LINEAR scale.
===========================================================

What the figure shows
---------------------
<xi_l> against l, without a log axis. The point of this figure is twofold:

1. It makes visible that l = 0 and l = 1 come out NEGATIVE. A log axis would
   silently drop them, and they are exactly the two modes that have to be
   excluded from the analysis:

     l = 1 : E_1 = kappa (1-1)(1+2)[2 + Sigma] = 0 identically. This mode is a
             rigid translation of the vesicle, costs no bending energy, and is
             removed in practice by recentring the contour in every frame.
     l = 0 : E_0 = -2 kappa Sigma, which does NOT vanish. This mode is a
             uniform change of the radius, and it is excluded because the
             enclosed volume is constrained, not because its energy is zero.
             (Getting this reason right matters -- the two modes are dropped
             for different physical reasons.)

   Their negative measured values therefore have no meaning as fluctuation
   amplitudes.

2. It shows why the next figure needs a log axis: from l ~ 4 onwards every
   amplitude is indistinguishable from zero on a linear scale.

Usage
-----
    python figures/fig13_legendre_linear.py data/ output/
"""

import os

import numpy as np
from matplotlib.ticker import MultipleLocator

from _common import parse_args, plt, BLUE, RED

from vfa_model import load_amplitudes

data_dir, out_dir = parse_args()

L_SHOW = 20            # how many modes to put on the x axis

A = load_amplitudes(os.path.join(data_dir, "legendre_amplitudes.txt"))

ll = np.arange(0, min(L_SHOW + 1, A.shape[1]))
mean = A[:, ll].mean(axis=0)

fig, ax = plt.subplots(figsize=(7.0, 4.8))

# Modes excluded from the analysis drawn in a different colour, so the reader
# can see at a glance which points are not part of the measurement.
excluded = ll < 2
ax.plot(ll[~excluded], mean[~excluded], "o-", color=BLUE, ms=5, lw=1.2,
        label=r"$l \geq 2$  (used in the analysis)")
ax.plot(ll[excluded], mean[excluded], "s", color=RED, ms=6,
        label=r"$l = 0, 1$  (excluded)")

ax.axhline(0.0, color="0.4", lw=0.8, ls=":")

ax.set_xlim(-0.6, L_SHOW + 0.6)
ax.xaxis.set_major_locator(MultipleLocator(2))
ax.set_xlabel(r"Legendre mode  $l$")
ax.set_ylabel(r"$\langle \xi_l \rangle$")
ax.legend(frameon=False, fontsize=9.5)

fig.savefig(os.path.join(out_dir, "fig_espectro_lineal.png"))

for l in ll[:6]:
    print(f"l={l:2d}  <xi_l> = {mean[l]:+.3e}")
print("wrote fig_espectro_lineal.png")
