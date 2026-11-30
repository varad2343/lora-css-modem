"""Chirp generation, modulation and FFT demodulation.

Conventions
-----------
* Sample rate equals the chirp bandwidth B (critical sampling), so one
  symbol lasts N = 2**SF samples and the N possible cyclic shifts are
  exactly orthogonal after dechirping.
* Frequencies are expressed in "bins": one bin is B / N Hz.
* An upchirp carrying symbol k starts at frequency (k/N - 1/2)*B, sweeps
  upward at B**2/N Hz/s and wraps from +B/2 to -B/2.
"""
from __future__ import annotations

import numpy as np

VALID_SF = (7, 8, 9, 10, 11, 12)


def symbol_len(sf: int) -> int:
    if sf not in VALID_SF:
        raise ValueError(f"spreading factor must be one of {VALID_SF}, got {sf}")
    return 1 << sf


def chirp_phase(t, k: float, n: int) -> np.ndarray:
    """Phase in radians of an upchirp carrying symbol ``k`` at time ``t``.

    ``t`` is measured in samples from the start of the symbol and may be
    fractional, which lets the transmitter model a sub-sample delay exactly.
    The instantaneous frequency (cycles/sample) is ``(k + t)/n - 1/2`` before
    the wrap point ``t = n - k`` and one cycle/sample lower after it.
    """
    t = np.asarray(t, dtype=float)
    wrap = np.maximum(0.0, t - (n - k))
    return 2.0 * np.pi * (t * t / (2.0 * n) + (k / n - 0.5) * t - wrap)


def upchirp(sf: int, k: int = 0) -> np.ndarray:
    """Discrete upchirp of symbol ``k`` (length 2**SF)."""
    n = symbol_len(sf)
    idx = np.arange(n, dtype=float)
    return np.exp(1j * 2.0 * np.pi * (idx * idx / (2.0 * n) + (k / n - 0.5) * idx))


def downchirp(sf: int) -> np.ndarray:
    """Base downchirp, the complex conjugate of the base upchirp."""
    return np.conj(upchirp(sf, 0))


def modulate(symbols, sf: int) -> np.ndarray:
    """Concatenate one upchirp per symbol (vectorised)."""
    n = symbol_len(sf)
    symbols = np.asarray(symbols, dtype=np.int64)
    if symbols.size and (symbols.min() < 0 or symbols.max() >= n):
        raise ValueError("symbol value out of range")
    idx = np.arange(n, dtype=float)[None, :]
    k = symbols[:, None].astype(float)
    phase = 2.0 * np.pi * (idx * idx / (2.0 * n) + (k / n - 0.5) * idx)
    return np.exp(1j * phase).reshape(-1)


def dechirp_spectrum(windows: np.ndarray, sf: int, down: bool = False,
                     zero_pad: int = 1) -> np.ndarray:
    """FFT of dechirped windows.

    ``windows`` has shape (..., N). With ``down=False`` the windows are
    multiplied by the conjugate base upchirp (to demodulate upchirps); with
    ``down=True`` they are multiplied by the base upchirp (to turn downchirps
    into tones). Returns the complex spectrum of length N*zero_pad.
    """
    n = symbol_len(sf)
    ref = upchirp(sf, 0)
    mixed = windows * (ref if down else np.conj(ref))
    return np.fft.fft(mixed, n=n * zero_pad, axis=-1)


def demodulate(samples, sf: int, freq_corr_bins: float = 0.0, frac_delay: float = 0.0,
               n_candidates: int = 3) -> np.ndarray:
    """Hard-decision FFT demodulator for symbol-aligned samples.

    ``freq_corr_bins`` removes a residual tone offset (CFO plus fractional
    timing) before the FFT.

    ``frac_delay`` is the residual sub-sample timing offset delta (samples,
    |delta| <= 0.5) between the window grid and the true symbol start. At
    critical sampling the frequency wrap of symbol k then falls between two
    samples, which adds a phase step of 2*pi*delta to the dechirped tone from
    sample N - k + delta onward and splits the FFT peak when |delta| ~ 0.5.
    When ``frac_delay`` is non-zero the ``n_candidates`` strongest FFT bins
    and their +-2 neighbours are re-scored with a template that includes this step (noncoherent
    correlation with the exact hypothesis waveform) and the best one wins.
    """
    n = symbol_len(sf)
    samples = np.asarray(samples)
    n_sym = samples.size // n
    win = samples[: n_sym * n].reshape(n_sym, n)
    idx = np.arange(n)
    if freq_corr_bins:
        win = win * np.exp(-1j * 2.0 * np.pi * freq_corr_bins * idx / n)
    z = win * np.conj(upchirp(sf, 0))
    spec = np.fft.fft(z, axis=-1)
    if not frac_delay:
        return np.argmax(np.abs(spec), axis=-1)
    # With |delta| near 0.5 the step nearly inverts part of the tone, so the
    # true bin can be a spectral null between two side peaks: re-score the
    # strongest bins together with their +-2 neighbours.
    top = np.argsort(np.abs(spec), axis=-1)[:, -n_candidates:]
    cand = ((top[:, :, None] + np.arange(-2, 3)[None, None, :]) % n).reshape(n_sym, -1)
    step = np.exp(-1j * 2.0 * np.pi * frac_delay) - 1.0
    out = np.empty(n_sym, dtype=np.int64)
    for a in range(0, n_sym, 32):
        c = cand[a:a + 32]                                                   # (S, L)
        start = np.ceil(n - c + frac_delay)                                  # first wrapped sample
        tail_mask = idx[None, None, :] >= start[:, :, None]                  # (S, L, N)
        kernel = np.exp(-1j * 2.0 * np.pi * c[:, :, None] * idx[None, None, :] / n)
        tail = np.sum(np.where(tail_mask, z[a:a + 32, None, :] * kernel, 0.0), axis=-1)
        full = np.take_along_axis(spec[a:a + 32], c, axis=-1)
        score = np.abs(full + step * tail)
        out[a:a + 32] = np.take_along_axis(c, np.argmax(score, axis=-1)[:, None], axis=-1)[:, 0]
    return out
