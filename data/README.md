# Data

## What is here

| File | What it is |
|---|---|
| `legendre_amplitudes.txt` | Time series of the Legendre amplitudes ξ_l(t), one row per frame, one column per mode starting at l = 0. Vesicle V4, segment 5: 1288 frames, 22.0 s. |
| `fourier_amplitudes.txt` | Time series of the Fourier amplitudes a_n(t), same segment. |
| `mean_radius.txt` | Mean contour radius per frame, in pixels. |

These files were produced by the collaborating group (Avneesh Singh, under the
supervision of Dr. Tripta Bhatia, IISER Mohali) from the recordings made for
this thesis.

## What is not here

The raw `.tif` recordings are not in the repository: each one is 10,000 frames
and far too large for git. `figures/fig09_four_vesicles.py` needs them.

A 100-frame excerpt of each video is enough to reproduce Figure 9. Put the
excerpts in `data/videos/` with these names:

```
data/videos/5_rad.tif
data/videos/14_rad.tif
data/videos/17_rad.tif
data/videos/20_rad.tif
```

and run

```bash
python figures/fig09_four_vesicles.py data/videos/ output/
```

The full recordings are available from the author on request.

## A note on `time_auto_correlation.txt`

The collaborators also provided a precomputed temporal autocorrelation file.
It is **not** used here, because it is inconsistent with the amplitudes in
`legendre_amplitudes.txt`: it gives C_2(11 s) = +1.39, which is above 1 and
therefore impossible for a normalised autocorrelation, and C_l(0) disagrees
with var(ξ_l) by a factor of 11.5 for l = 2.

All autocorrelations in this repository are computed directly from the raw
amplitudes instead — see `src/vfa_stats.py`.
