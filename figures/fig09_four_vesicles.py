"""
Figure 9 -- The four vesicles used in the analysis.
===================================================

What the figure shows
---------------------
Two rows of four panels, one column per vesicle.

  top row (a-d)
      First frame of each video with the detected contour drawn on top in
      orange. This is the check that the detection is following the membrane
      and not an artefact: if the orange line sits on the halo instead of on
      the bilayer, it shows here.

  bottom row (e-h)
      Sixty contours taken along the recording, drawn on top of each other and
      centred at the ORIGIN -- not at their position in the image. Recentring
      every contour removes the drift of the vesicle through the field of
      view, which is the l = 1 mode and carries no bending energy. What is
      left is the shape of the membrane. The dashed circle has radius equal to
      the mean radius, so the gap between the blue contours and the dashed
      line is the deformation.

      All four panels share one scale in micrometres, so the sizes are
      directly comparable.

      V1, V2 and V3 produce an almost empty panel: the contours fall on the
      dashed circle. That emptiness is the result, not a failure of the
      figure -- those three vesicles are under tension and do not fluctuate.

Membrane polarity
-----------------
The membrane does not look the same in all four videos. In V1, V2 and V3 it
is a bright ring on a darker background; in V4 it is the opposite. The edge
detector has to be told which to look for, via the `border` argument. Using
the wrong one locks the contour onto the inner edge of the halo and the radius
comes out about 7 % too small.

Input
-----
This script needs the .tif recordings, which are not in the repository because
of their size. See data/README.md. A 100-frame excerpt of each video is enough
to reproduce the figure.

Usage
-----
    python figures/fig09_four_vesicles.py data/videos/ output/
"""

import os
import types

import numpy as np

from _common import parse_args, plt, PIXEL_UM, BLUE, ORANGE

import vfa_core as core

data_dir, out_dir = parse_args()

# (label, filename, number of radial directions, membrane polarity, scale bar)
#
# N_ANG is chosen so that neighbouring directions are about 3 pixels apart on
# the contour. Using more directions than that does not add information, it
# just resamples the same pixels, so it scales with the radius.
VESICLES = [
    ("V1", "5_rad.tif",  64, "claro",  2.0),
    ("V2", "14_rad.tif", 256, "claro",  5.0),
    ("V3", "17_rad.tif", 256, "claro",  5.0),
    ("V4", "20_rad.tif", 256, "oscuro", 5.0),
]

N_OVERLAY = 60        # how many contours to draw in the bottom row


def detector_config(n_ang, border):
    """Settings handed to the contour detector in src/vfa_core.py."""
    c = types.SimpleNamespace()
    c.N_ANG = n_ang          # radial directions per frame
    c.BORDE = border         # "claro" = bright membrane, "oscuro" = dark
    c.SUAVIZADO = 1.0        # smoothing of the intensity profile
    c.N_PLANTILLA = 20       # frames used to build the reference template
    c.CENTRO = None          # centre found automatically
    c.RADIO_APROX = None     # radius found automatically
    c.MAX_ATIPICOS = 0.10    # reject a frame if >10 % of directions fail
    c.IMAGENES_RODAJE = 20   # warm-up frames
    return c


# ----------------------------------------------------------------------
# Detect the contours of all four vesicles.
# ----------------------------------------------------------------------
results = []
for label, fname, n_ang, border, bar in VESICLES:
    video = core.Video(os.path.join(data_dir, fname))
    radii_px, centres = core.extraer_contornos(
        video, 0, video.n, detector_config(n_ang, border)
    )

    # Drop any frame where the detector failed on at least one direction.
    good = np.isfinite(radii_px).all(axis=1)
    radii_px, centres = radii_px[good], centres[good]
    print(f"{label}: {good.sum()}/{len(good)} usable contours")

    radii = radii_px * PIXEL_UM
    mean_radius = radii.mean()

    results.append(dict(label=label, video=video, radii_px=radii_px,
                        radii=radii, centres=centres, n_ang=n_ang,
                        mean_radius=mean_radius, bar=bar))
    print(f"    mean radius = {mean_radius:.2f} um")

# One common scale for the bottom row.
r_max = 1.08 * max(r["radii"].max() for r in results)

# ----------------------------------------------------------------------
# Draw.
# ----------------------------------------------------------------------
fig, ax = plt.subplots(2, 4, figsize=(14.2, 7.4))

for k, r in enumerate(results):
    phi = np.linspace(0, 2 * np.pi, r["n_ang"], endpoint=False)
    image = r["video"][0]
    cx, cy = r["centres"][0]

    # --- top row: raw frame with the detected contour -------------------
    a = ax[0, k]
    half = min(1.30 * r["radii_px"][0].max(),
               image.shape[1] / 2.0, image.shape[0] / 2.0)

    def window(centre, total, half=half):
        """Square crop around the vesicle, shifted to stay inside the image."""
        lo, hi = centre - half, centre + half
        if lo < 0:
            lo, hi = 0.0, 2 * half
        if hi > total:
            lo, hi = total - 2 * half, float(total)
        return lo, hi

    x0, x1 = window(cx, image.shape[1])
    y0, y1 = window(cy, image.shape[0])

    a.imshow(image, cmap="gray")
    X = cx + np.cos(phi) * r["radii_px"][0]
    Y = cy + np.sin(phi) * r["radii_px"][0]
    a.plot(np.append(X, X[0]), np.append(Y, Y[0]), color=ORANGE, lw=1.3)
    a.set_xlim(x0, x1)
    a.set_ylim(y1, y0)          # inverted: image rows run downwards
    a.set_xticks([])
    a.set_yticks([])

    bar_px = r["bar"] / PIXEL_UM
    xb = x1 - 0.10 * (x1 - x0) - bar_px
    yb = y1 - 0.10 * (y1 - y0)
    a.plot([xb, xb + bar_px], [yb, yb], color="w", lw=3.5, solid_capstyle="butt")
    a.text(xb + bar_px / 2, yb - 0.035 * (y1 - y0),
           f"{r['bar']:g} " + r"$\mu$m", color="w",
           ha="center", va="bottom", fontsize=9)
    a.set_title(f"({'abcd'[k]}) {r['label']}\n"
                rf"$\bar R$ = {r['mean_radius']:.2f} $\mu$m", fontsize=10)

    # --- bottom row: contours superimposed, centred at the origin --------
    b = ax[1, k]
    step = max(1, len(r["radii"]) // N_OVERLAY)
    for j in range(0, len(r["radii"]), step):
        rr = r["radii"][j]
        xx, yy = rr * np.cos(phi), rr * np.sin(phi)
        b.plot(np.append(xx, xx[0]), np.append(yy, yy[0]),
               color=BLUE, lw=0.5, alpha=0.3)

    th = np.linspace(0, 2 * np.pi, 400)
    b.plot(r["mean_radius"] * np.cos(th), r["mean_radius"] * np.sin(th),
           "k--", lw=1.0)
    b.set_xlim(-r_max, r_max)
    b.set_ylim(-r_max, r_max)
    b.set_aspect("equal")
    b.set_xlabel(r"x ($\mu$m)", fontsize=9)
    if k == 0:
        b.set_ylabel(r"y ($\mu$m)", fontsize=9)
    else:
        b.set_yticklabels([])
    b.tick_params(labelsize=8)
    b.set_title(f"({'efgh'[k]})", fontsize=10)

fig.tight_layout()
fig.savefig(os.path.join(out_dir, "cuatro_vesiculas.png"), dpi=190)
print("wrote cuatro_vesiculas.png")
