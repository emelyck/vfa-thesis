"""
Table A.1 -- Quantities entering the error bar of each Legendre amplitude.
==========================================================================

Prints the table of Appendix A directly as LaTeX, so that the numbers in the
document cannot drift away from the numbers the code produces.

Columns: l, <xi_l>, sigma_l, tau_l (s), N_ef, SEM.

The point of the table is the third and fourth columns. The autocorrelation
time falls from 4.57 s at l = 2 to under a second from l = 6 onwards, so the
same 22 s recording samples the fast modes far better than the slow ones:
N_ef goes from 4.8 to over 100. The measurement is limited by l = 2 and l = 3,
which are precisely the modes that carry most of the information about kappa.

Usage
-----
    python figures/tableA1_uncertainties.py data/ output/
"""

import os

import numpy as np

from _common import parse_args, FPS

import vfa_stats as st
from vfa_model import load_amplitudes

data_dir, out_dir = parse_args()

A = load_amplitudes(os.path.join(data_dir, "legendre_amplitudes.txt"))
n_frames = A.shape[0]

lines = []
for l in range(2, 13):
    s = st.summary(A[:, l], FPS)
    lines.append(
        f"    {l:<2d} & {s['mean'] * 1e6:6.2f} & {s['sigma'] * 1e6:6.2f} & "
        f"{s['tau_s']:4.2f} & {s['n_ef']:5.1f} & {s['sem'] * 1e6:5.2f} \\\\"
    )
    if l == 9:
        lines.append(r"    \hline")       # separates fitted from non-fitted

table = r"""\begin{table}[htbp]
    \centering
    \caption{Quantities entering Equations~(\ref{eq:tau}) and (\ref{eq:sem}) for
    vesicle V4, segment 5. Amplitudes in units of $10^{-6}$. The modes $l=2$ to
    $l=9$ are the ones included in the fit.}
    \label{tab:incertidumbres}
    \begin{tabular}{cccccc}
    \hline
    $l$ & $\langle\xi_l\rangle$ & $\sigma_l$ & $\tau_l$ (s) & $N_{\mathrm{ef}}$ & $\sigma_{\bar{\xi}_l}$ \\
    \hline
""" + "\n".join(lines) + r"""
    \hline
    \end{tabular}
\end{table}"""

print(f"% {n_frames} frames, {n_frames / FPS:.1f} s")
print(table)

with open(os.path.join(out_dir, "tableA1.tex"), "w") as f:
    f.write(table + "\n")
print("\n% wrote tableA1.tex")
