"""
Table A.2 -- The fit repeated with three different weightings.
==============================================================

The weighting used in the chi-square is a choice, and a result that depended
on it would not be a measurement. This script repeats the fit over the same
eight modes with three different weights and prints the comparison as LaTeX.

  var(xi_l)   the scheme used by the collaborating group, so that the value
              quoted in the thesis can be compared directly with theirs
  SEM         the statistically correct weight
  sigma       the plain standard deviation

Expected output:

    var    48.8 +- 10.2      -3.27 +- 2.14
    SEM    46.3 +-  6.4      -3.27 +- 0.50
    sigma  43.0 +- 22.5      -3.07 +- 1.75

The three values of kappa agree within their uncertainties, which is what
licenses quoting a single number in the main text.

Usage
-----
    python figures/tableA2_weighting_schemes.py data/ output/
"""

import os

from _common import parse_args

from vfa_model import load_amplitudes, fit

data_dir, out_dir = parse_args()

A = load_amplitudes(os.path.join(data_dir, "legendre_amplitudes.txt"))

SCHEMES = [
    ("variance", r"$\mathrm{var}(\xi_l)$, as used by the collaborators"),
    ("sem", r"$\sigma_{\bar{\xi}_l}$, standard error of the mean"),
    ("sigma", r"$\sigma_l$, standard deviation"),
]

rows = []
for key, label in SCHEMES:
    (k, s), (dk, ds), chi2 = fit(A, 2, 9, weighting=key)
    print(f"{key:9s} kappa = {k:5.1f} +- {dk:4.1f}   "
          f"Sigma = {s:+5.2f} +- {ds:4.2f}   chi2/dof = {chi2:.2f}")
    rows.append(f"    {label} & ${k:.1f} \\pm {dk:.1f}$ & ${s:.2f} \\pm {ds:.2f}$ \\\\")

table = r"""\begin{table}[htbp]
    \centering
    \caption{Values of $\kappa$ and $\tilde{\Sigma}$ obtained with three
    different weightings of the $\chi^2$, over the modes $l=2$ to $l=9$ of
    vesicle V4, segment 5.}
    \label{tab:esquemas}
    \begin{tabular}{lcc}
    \hline
    Weighting & $\kappa$ ($k_BT$) & $\tilde{\Sigma}$ \\
    \hline
""" + "\n".join(rows) + r"""
    \hline
    \end{tabular}
\end{table}"""

print()
print(table)

with open(os.path.join(out_dir, "tableA2.tex"), "w") as f:
    f.write(table + "\n")
print("\n% wrote tableA2.tex")
