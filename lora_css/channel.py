"""Channel impairments: carrier frequency offset, phase and complex AWGN.

SNR convention: signal power (1 for a unit-amplitude chirp) divided by the
noise power in the signal bandwidth B. Because the sample rate equals B, this
is simply the per-sample SNR. After dechirping and an N-point FFT the energy
per symbol to noise density ratio is Es/N0 = N * SNR (processing gain 2**SF).
"""
from __future__ import annotations

import numpy as np


def awgn(x: np.ndarray, snr_db: float, rng: np.random.Generator,
         signal_power: float = 1.0) -> np.ndarray:
    """Add circular complex Gaussian noise with variance P/SNR per sample."""
    var = signal_power / (10.0 ** (snr_db / 10.0))
    noise = np.sqrt(var / 2.0) * (rng.standard_normal(x.shape)
                                  + 1j * rng.standard_normal(x.shape))
    return x + noise


def apply_cfo(x: np.ndarray, cfo_bins: float, n: int, phase: float = 0.0) -> np.ndarray:
    """Frequency offset of ``cfo_bins`` * B/N Hz plus a constant phase."""
    k = np.arange(x.size)
    return x * np.exp(1j * (2.0 * np.pi * cfo_bins * k / n + phase))
