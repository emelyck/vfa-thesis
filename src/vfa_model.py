"""
The Canham-Helfrich fluctuation model and the fits based on it.
===============================================================

This module holds the theoretical expression that is compared with the
measured Legendre amplitudes, and the three weighting schemes used to fit it.

The model
---------
Expanding the Canham-Helfrich energy to second order around a sphere and
applying the equipartition theorem gives, for each spherical-harmonic
component,

    <|u_lm|^2> = kT / E_l,      E_l = kappa (l-1)(l+2) [ l(l+1) + Sigma_tilde ]

The quantity actually measured from the images is the Legendre amplitude
xi_l, which is related to the above by the addition theorem of the spherical
harmonics. Because the vesicle has no preferred direction in space,
<|u_lm|^2> does not depend on m, so the 2l+1 components of a given l all
contribute equally:

    <xi_l> = (2l+1)/(4 pi) * <|u_lm|^2>

That (2l+1)/(4pi) factor is the whole content of `model()` below, and leaving
it out is the easiest way to get a wrong kappa.

Author: Dynna Rangel Penafiel
"""

import numpy as np
from scipy.optimize import curve_fit


def model(l, kappa, sigma_tilde):
    """Expected time-averaged Legendre amplitude <xi_l>, in units of kT = 1.

    Parameters
    ----------
    l : array_like
        Mode number. Must be >= 2: the expression is singular at l = 1
        (the factor (l-1) vanishes) and l = 0 is excluded by volume
        conservation, not by the prefactor.
    kappa : float
        Bending rigidity, in units of kT.
    sigma_tilde : float
        Reduced tension, dimensionless. Negative means flaccid.
    """
    l = np.asarray(l, dtype=float)
    return (2 * l + 1) / (4 * np.pi) / (
        kappa * (l - 1) * (l + 2) * (l * (l + 1) + sigma_tilde)
    )


def fit(amplitudes, l_min=2, l_max=9, weighting="variance", p0=(45.0, -3.0)):
    """Fit kappa and Sigma_tilde to the measured amplitudes.

    Parameters
    ----------
    amplitudes : ndarray, shape (n_frames, n_modes)
        The full time series of Legendre amplitudes, as returned by
        `load_amplitudes`. Column index = mode number l.
    l_min, l_max : int
        Range of modes included in the fit, inclusive. The default 2..9 is the
        range used in the thesis: from l = 10 onwards the measured amplitudes
        are of the same size as their own error bars and therefore do not
        constrain the model.
    weighting : {"variance", "sem", "sigma"}
        Which quantity divides the residual of each mode.

        "variance" : var(xi_l). This is the scheme used by the collaborating
            group, taken from the Giant Vesicle Book (Eq. 14.14). It is a
            RELATIVE weight, not an uncertainty, so the covariance matrix it
            produces has no absolute meaning and has to be rescaled by
            chi2/dof -- see the note on `absolute_sigma` below. This is the
            scheme used for the value quoted in the thesis, so that it can be
            compared directly with the value the collaborators reported.
        "sem" : the standard error of the mean, corrected for temporal
            correlation. This is the statistically correct weight.
        "sigma" : the plain standard deviation.

    Returns
    -------
    (kappa, sigma_tilde), (d_kappa, d_sigma_tilde), chi2_per_dof

    Note on absolute_sigma
    ----------------------
    `absolute_sigma=False` tells curve_fit to rescale the covariance matrix by
    chi2/dof. That is what we want here: it amounts to assuming the weights
    are correct up to one common scale factor. With absolute_sigma=True and
    the "variance" weighting, the reported parameter errors come out as
    +-0.00, which is obviously meaningless.
    """
    from vfa_stats import sem as sem_of  # src/ is on sys.path (see figures/)

    ll = np.arange(l_min, l_max + 1)
    mean = amplitudes[:, ll].mean(axis=0)

    # `absolute` records whether the weight is a genuine uncertainty of the
    # data point. If it is, curve_fit can use the covariance matrix as it
    # stands. If it is only a relative weight, the matrix has to be rescaled
    # by chi2/dof, which is what absolute_sigma=False does.
    if weighting == "variance":
        w = amplitudes[:, ll].std(axis=0, ddof=1) ** 2
        absolute = False          # var(xi_l) is a relative weight -> rescale
    elif weighting == "sigma":
        w = amplitudes[:, ll].std(axis=0, ddof=1)
        absolute = True
    elif weighting == "sem":
        w = np.array([sem_of(amplitudes[:, l]) for l in ll])
        absolute = True
    else:
        raise ValueError(f"unknown weighting: {weighting!r}")

    popt, pcov = curve_fit(
        model, ll, mean, p0=p0, sigma=w, absolute_sigma=absolute, maxfev=80000
    )
    perr = np.sqrt(np.diag(pcov))

    # chi2 per degree of freedom, always reported against the SEM so that the
    # three weighting schemes can be compared on the same footing.
    sem_all = np.array([sem_of(amplitudes[:, l]) for l in ll])
    chi2 = np.sum(((mean - model(ll, *popt)) / sem_all) ** 2)
    dof = len(ll) - 2

    return tuple(popt), tuple(perr), chi2 / dof


def load_amplitudes(path):
    """Read a legendre_amplitudes.txt file.

    Format: one header line, then one line per frame, comma separated, one
    column per mode starting at l = 0. A trailing comma on each line produces
    an all-NaN last column, which is dropped here.
    """
    a = np.genfromtxt(path, skip_header=1, delimiter=",")
    if np.isnan(a[:, -1]).all():
        a = a[:, :-1]
    return a
