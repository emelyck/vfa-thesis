"""
Shared setup for every figure script.
=====================================

Puts src/ on the import path and fixes one plotting style for the whole
thesis, so that all figures share the same fonts, line widths and colours.

Every figure script in this folder is run the same way:

    python figures/figXX_name.py  <data_dir>  <output_dir>

Author: Dynna Rangel Penafiel
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")          # no display needed; write straight to file
import matplotlib.pyplot as plt

# Make src/ importable from any figure script.
_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(os.path.dirname(_HERE), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

# ----------------------------------------------------------------------
# Acquisition parameters of the Andor camera, from Table 1 of the thesis.
# ----------------------------------------------------------------------
FPS = 58.455334        # frames per second
PIXEL_UM = 0.1625      # micrometres per pixel: 6.5 um sensor pixel / 40x

# ----------------------------------------------------------------------
# Plotting style. Serif fonts to match the Palatino text of the document.
# ----------------------------------------------------------------------
BLUE = "#1F4E79"
RED = "#C1440E"
ORANGE = "#FF8C1A"
BLACK = "#1A1A1A"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.linewidth": 0.9,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def parse_args():
    """Read <data_dir> and <output_dir> from the command line."""
    if len(sys.argv) < 3:
        script = os.path.basename(sys.argv[0])
        sys.exit(f"usage: python figures/{script} <data_dir> <output_dir>")
    data_dir, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    return data_dir, out_dir
