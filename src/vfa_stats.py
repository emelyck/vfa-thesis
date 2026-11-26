"""
Statistical tools for vesicle fluctuation analysis.
===================================================

This module contains the three quantities that every uncertainty reported in
the thesis is built from: the integral autocorrelation time of a time series,
the effective number of independent configurations it contains, and the
resulting standard error of the mean.

Why this module exists
----------------------
A recording of 1288 frames does NOT contain 1288 independent measurements of
the membrane shape. The membrane takes a finite time to change, so a frame and
the next one show almost the same configuration. Treating them as independent
would make every error bar far too small.

For the mode l = 2 of the vesicle analysed in the thesis, the integral
autocorrelation time is 4.57 s while the segment lasts 22.0 s. The recording
therefore holds about 4.8 independent configurations of that mode, not 1288,
and the correct error bar is sqrt(1288 / 4.8) ~ 16 times larger than the naive
one.

Author: Dynna Rangel Penafiel
"""

import numpy as np


def autocorrelation(x, max_lag=None):
    """Normalised autocorrelation function rho(k) of a 1-D time series.

    rho(k) = <dx(t) dx(t+k)> / <dx(t)^2>,  with dx = x - mean(x)

    The mean is subtracted first, otherwise a non-zero mean would dominate the
    product and every series would look perfectly correlated.

    The calculation goes through the FFT (Wiener-Khinchin theorem) because a
    direct double loop over 1288 frames and all lags is slow. The series is
    zero-padded to twice its length so that the circular correlation computed
    by the FFT equals the linear one we actually want.

    Parameters
    ----------
    x : array_like
        The time series, one value per frame.
    max_lag : int, optional
        Largest lag to return. Defaults to len(x) // 4, because the estimate of
        rho(k) becomes very noisy once k approaches the length of the series:
        there are only len(x) - k pairs available at lag k.

    Returns
    -------
    rho : ndarray
        rho[0] = 1 by construction, then rho[1], rho[2], ...
    """
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    n = len(x)
    if max_lag is None:
        max_lag = max(2, n // 4)

    # Zero-pad to 2n, transform, multiply by the conjugate, transform back.
    f = np.fft.rfft(x, 2 * n)
    acov = np.fft.irfft(f * np.conj(f))[:max_lag]

    # Divide by the number of pairs available at each lag (unbiased in count).
    acov = acov / (n - np.arange(max_lag))

    return acov / acov[0]


def integral_time(x):
    """Integral autocorrelation time tau, in units of FRAMES.

        tau = 1 + 2 * sum_{k=1}^{k*} rho(k)

    The sum is truncated at the last lag before rho first becomes negative.
    This truncation is standard practice: the tail of rho(k) is dominated by
    noise that does not average to zero, so summing the whole thing makes tau
    diverge instead of converge.

    Returns at least 1.0. A value of 1.0 means consecutive frames are already
    independent, which is the best case.

    Note the unit: this returns FRAMES. Divide by the frame rate to get
    seconds. (This was the source of a units bug during development, so it is
    stated explicitly here.)
    """
    rho = autocorrelation(x)
    tau = 1.0
    for k in range(1, len(rho)):
        if rho[k] <= 0:
            break
        tau += 2.0 * rho[k]
    return max(1.0, tau)


def n_effective(x):
    """Effective number of statistically independent configurations.

        N_ef = T / tau

    where T is the number of frames. Both T and tau are in frames, so the
    ratio is dimensionless.
    """
    return len(x) / integral_time(x)


def sem(x):
    """Standard error of the mean, corrected for temporal correlation.

        SEM = sigma / sqrt(N_ef)        <- correct
        SEM = sigma / sqrt(T)           <- WRONG when frames are correlated

    sigma is the sample standard deviation (ddof=1) of the series.
    """
    x = np.asarray(x, dtype=float)
    return x.std(ddof=1) / np.sqrt(n_effective(x))


def summary(x, fps):
    """Everything about one time series, as a dict. Used to build Table A.1.

    Returns mean, sigma, tau in seconds, N_ef and SEM.
    """
    x = np.asarray(x, dtype=float)
    tau_frames = integral_time(x)
    n_ef = len(x) / tau_frames
    return {
        "mean": x.mean(),
        "sigma": x.std(ddof=1),
        "tau_s": tau_frames / fps,
        "n_ef": n_ef,
        "sem": x.std(ddof=1) / np.sqrt(n_ef),
    }
