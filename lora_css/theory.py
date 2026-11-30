"""Analytical symbol error rate references.

After ideal dechirping the N FFT bins behave like noncoherent orthogonal
M-ary signalling (M = N = 2**SF): the correct bin is Rician, the other M-1
bins are Rayleigh, all independent. With Es/N0 = gamma and unit noise
variance per bin, 2|X_correct|^2 is noncentral chi-square (2 dof, noncentrality
2*gamma) and each wrong bin satisfies P(2|X|^2 < x) = 1 - exp(-x/2), so

    P_e = int_0^inf [1 - (1 - e^{-x/2})^{M-1}] f_ncx2(x; 2, 2 gamma) dx.

This is evaluated by numerical quadrature, which unlike the textbook
alternating binomial sum stays accurate for M up to 4096.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import integrate, stats


def esn0_from_snr(snr_db: float, sf: int) -> float:
    """Linear Es/N0 for an SNR measured in the chirp bandwidth."""
    return (1 << sf) * 10.0 ** (snr_db / 10.0)


def _log_error_kernel(x: float, m: int) -> float:
    """log of 1 - (1 - e^{-x/2})^{M-1}: probability a noise bin beats level x."""
    if x <= 0.0:
        return 0.0
    if x > 60.0:  # e^{-x/2} tiny: kernel = (M-1) e^{-x/2} to double precision
        return math.log(m - 1) - x / 2.0
    return math.log(-math.expm1((m - 1) * math.log1p(-math.exp(-x / 2.0))))


def ser_noncoherent(m: int, esn0: float) -> float:
    """Exact SER of noncoherent orthogonal M-ary detection (quadrature).

    The integrand is normalised by its maximum (found on a grid) so the
    quadrature works in relative terms and stays accurate even when the
    result is far below 1e-15.
    """
    lam = 2.0 * esn0
    mean = 2.0 + lam
    sd = math.sqrt(2.0 * (2.0 + 2.0 * lam))
    hi = mean + 14.0 * sd

    def log_f(x):
        return _log_error_kernel(x, m) + float(stats.ncx2.logpdf(x, 2, lam))

    grid = np.linspace(1e-9, hi, 4001)
    e = np.exp(-grid / 2.0)
    with np.errstate(divide="ignore"):
        log_ker = np.where(grid > 60.0, math.log(m - 1) - grid / 2.0,
                           np.log(-np.expm1((m - 1) * np.log1p(-np.minimum(e, 1 - 1e-16)))))
    logs = log_ker + stats.ncx2.logpdf(grid, 2, lam)
    i_max = int(np.argmax(logs))
    x_max, log_max = grid[i_max], logs[i_max]
    knee = 2.0 * math.log(m - 1) if m > 2 else 0.0
    pts = sorted({p for p in (x_max, knee, mean) if 0.0 < p < hi})
    val, _ = integrate.quad(lambda x: math.exp(log_f(x) - log_max), 0.0, hi,
                            points=pts or None, limit=400, epsabs=0.0, epsrel=1e-10)
    return float(min(max(val * math.exp(log_max), 0.0), 1.0))


def ser_lora(sf: int, snr_db: float) -> float:
    return ser_noncoherent(1 << sf, esn0_from_snr(snr_db, sf))


def ser_binomial(m: int, esn0: float) -> float:
    """Textbook closed form (only numerically safe for small M, e.g. <= 16)."""
    total = 0.0
    for k in range(1, m):
        total += ((-1) ** (k + 1)) * math.comb(m - 1, k) / (k + 1) * math.exp(-k * esn0 / (k + 1))
    return total


def ser_union_bound(m: int, esn0: float) -> float:
    """Union bound: (M-1) times the binary noncoherent pairwise error."""
    return min(1.0, (m - 1) * 0.5 * math.exp(-esn0 / 2.0))


def per_uncoded(ser: float, n_symbols: int) -> float:
    """Packet error rate when every symbol must be correct (independent errors)."""
    return 1.0 - (1.0 - ser) ** n_symbols


def snr_for_ser(sf: int, target: float = 1e-2) -> float:
    """SNR (dB) at which the theoretical SER equals ``target``."""
    from scipy.optimize import brentq
    return brentq(lambda s: ser_lora(sf, s) - target, -40.0, 10.0, xtol=1e-4)


__all__ = ["esn0_from_snr", "ser_noncoherent", "ser_lora", "ser_binomial",
           "ser_union_bound", "per_uncoded", "snr_for_ser"]


if __name__ == "__main__":  # pragma: no cover
    for sf in range(7, 13):
        print(sf, round(snr_for_ser(sf), 2), np.round([ser_lora(sf, s) for s in (-20, -15, -10)], 5))
