"""
Figure 12 -- Time evolution of selected Legendre modes.
=======================================================

What the figure shows
---------------------
Four stacked panels, one per mode (l = 14, 9, 4, 2 from top to bottom), each
showing the instantaneous amplitude xi_l(t) over the 22 s of the segment. The
dashed line in each panel is the time average <xi_l>, and the value printed on
the right is <xi_l> +- SEM.

Each panel is normalised to its own maximum. Without that normalisation the
l = 2 panel would be about 650 times taller than the l = 14 one and the fast
modes would be invisible. The printed values on the right carry the real
scale, so nothing is lost.

What to read from it
--------------------
Two things change with the mode number, and both matter later:

  amplitude  -- falls from 778e-6 (l = 2) to 1.2e-6 (l = 14), a factor ~650.
                Large-scale deformations are cheap in bending energy, small
                ones are expensive.
  speed      -- the integral autocorrelation time falls from 4.57 s (l = 2) to
                0.23 s (l = 14). The slow modes are the ones poorly sampled by
                a 22 s recording, and they are also the ones that carry most of
                the information about kappa. That tension is the main
                limitation of this measurement.

Usage
-----
    python figures/fig12_mode_time_series.py data/ output/
"""

import os

import numpy as np

from _common import parse_args, plt, FPS, BLACK, RED

import vfa_stats as st
from vfa_model import load_amplitudes

data_dir, out_dir = parse_args()

MODES = [14, 9, 4, 2]          # top to bottom

A = load_amplitudes(os.path.join(data_dir, "legendre_amplitudes.txt"))
n_frames = A.shape[0]
t = np.arange(n_frames) / FPS

fig, axes = plt.subplots(len(MODES), 1, figsize=(8.6, 6.4), sharex=True)

for ax, l in zip(axes, MODES):
    x = A[:, l]
    s = st.summary(x, FPS)

    # Normalise to the panel maximum so all four panels are readable.
    scale = np.abs(x).max()
    ax.plot(t, x / scale, color=BLACK, lw=0.6)
    ax.axhline(s["mean"] / scale, color=RED, lw=1.2, ls="--")

    ax.set_ylabel(rf"$\xi_{{{l}}}$", rotation=0, labelpad=16, va="center")
    ax.set_yticks([])

    # Real value and its uncertainty, printed on the right of each panel.
    label = (rf"$\langle\xi_{{{l}}}\rangle$ = "
             rf"({s['mean'] * 1e6:.1f} $\pm$ {s['sem'] * 1e6:.1f})"
             r"$\times 10^{-6}$")
    ax.text(1.013, 0.5, label, transform=ax.transAxes,
            fontsize=9, va="center", ha="left")

    print(f"l={l:2d}  <xi>={s['mean']:.3e}  SEM={s['sem']:.3e}  "
          f"tau={s['tau_s']:.2f} s  N_ef={s['n_ef']:.1f}")

axes[-1].set_xlabel("time (s)")
axes[-1].set_xlim(0, t[-1])

fig.subplots_adjust(right=0.74, hspace=0.18)
fig.savefig(os.path.join(out_dir, "fig_series_modos.png"))
print("wrote fig_series_modos.png")
