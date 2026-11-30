"""Receiver: preamble detection, timing/CFO estimation and payload decoding.

Estimation principle
--------------------
For a window that starts ``d`` samples after a symbol boundary (``d`` may be
fractional) and a carrier offset of ``f`` bins:

* dechirping a base upchirp gives a tone at bin ``d + f``  (k_up)
* dechirping a base downchirp gives a tone at bin ``f - d`` (k_down)

so ``f = (k_up + k_down) / 2`` and ``d = (k_up - k_down) / 2``. The halving
leaves an N/2 ambiguity which is resolved by assuming |f| < N/4 bins, i.e. the
CFO must stay below a quarter of the bandwidth.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .chirp import dechirp_spectrum, demodulate
from .frame import DecodeResult, LoraConfig, decode_payload, n_payload_symbols

ZERO_PAD = 8


def _wrap(x: float, n: int) -> float:
    """Wrap into [-n/2, n/2)."""
    return (x + n / 2.0) % n - n / 2.0


def fractional_peak(power: np.ndarray, zero_pad: int, n: int) -> float:
    """Peak location in bins from a zero-padded power spectrum.

    Parabolic interpolation on the magnitude around the strongest bin.
    """
    mag = np.sqrt(power)
    m = int(np.argmax(mag))
    a, b, c = mag[m - 1], mag[m], mag[(m + 1) % mag.size]
    denom = a - 2.0 * b + c
    frac = 0.5 * (a - c) / denom if denom != 0 else 0.0
    return ((m + frac) / zero_pad) % n


def solve_offsets(k_up: float, k_down: float, n: int) -> tuple[float, float]:
    """Return (d, f): window misalignment in samples [0, n) and CFO in bins."""
    best = None
    half = ((k_up - k_down) / 2.0) % n
    for d in (half % n, (half + n / 2.0) % n):
        f = _wrap(k_up - d, n)
        if best is None or abs(f) < abs(best[1]):
            best = (d, f)
    return best


@dataclass
class SyncResult:
    frame_start: float          # estimated start of the frame in samples
    cfo_bins: float             # estimated carrier offset in bins
    residual_bins: float        # tone offset removed from aligned payload symbols
    frac_delay: float           # sub-sample timing residual of the aligned grid
    payload_start: int          # integer sample index of first payload symbol
    sync_word_ok: bool


def detect_preamble(rx: np.ndarray, cfg: LoraConfig, n_int: int | None = None,
                    p_fa: float = 1e-6):
    """Detect the preamble by noncoherent integration over ``n_int`` windows.

    Windows are N samples long on an arbitrary grid. Inside the preamble every
    window yields a tone at the same bin regardless of misalignment, so the
    power spectra of consecutive windows add up at that bin while noise bins
    follow a Gamma(n_int) law. The block statistic is the peak divided by the
    median bin (a noise-floor estimate) and the threshold is set from the
    Gamma tail for a false-alarm probability ``p_fa`` per block.
    Returns (first_window, last_window) of the strongest block or None.
    """
    n = cfg.n
    k = n_int or max(2, cfg.n_preamble - 2)
    nw = rx.size // n
    if nw < k:
        return None
    spec = np.abs(dechirp_spectrum(rx[: nw * n].reshape(nw, n), cfg.sf)) ** 2
    csum = np.concatenate([np.zeros((1, n)), np.cumsum(spec, axis=0)])
    blocks = csum[k:] - csum[:-k]                                  # (nw-k+1, n)
    peak = blocks.max(axis=1)
    ratio = peak / np.median(blocks, axis=1) * stats.gamma.median(k)
    thr = stats.gamma.isf(p_fa / n, k)
    hits = np.nonzero(ratio > thr)[0]
    if hits.size == 0:
        return None
    seg = np.arange(hits[0], min(hits[0] + cfg.n_preamble, blocks.shape[0]))
    i_best = int(seg[np.argmax(peak[seg])])
    return i_best, i_best + k - 1


def _down_peak_power(rx: np.ndarray, start: float, cfg: LoraConfig) -> float:
    n = cfg.n
    s = int(round(start))
    if s < 0 or s + n > rx.size:
        return 0.0
    spec = dechirp_spectrum(rx[s:s + n], cfg.sf, down=True, zero_pad=2)
    return float(np.max(np.abs(spec) ** 2))


def _refine(rx: np.ndarray, cfg: LoraConfig, p_int: int, f_coarse: float):
    """Fine (tau, f) from windows aligned to integer frame start ``p_int``."""
    n = cfg.n
    up_starts = [p_int + i * n for i in range(1, cfg.n_preamble - 1)]
    dn_starts = [p_int + (cfg.n_preamble + 2 + i) * n for i in range(2)]
    if up_starts[0] < 0 or dn_starts[-1] + n > rx.size:
        return None
    up = np.stack([rx[s:s + n] for s in up_starts])
    dn = np.stack([rx[s:s + n] for s in dn_starts])
    k_up = fractional_peak(np.sum(np.abs(dechirp_spectrum(up, cfg.sf, zero_pad=ZERO_PAD)) ** 2,
                                  axis=0), ZERO_PAD, n)
    k_dn = fractional_peak(np.sum(np.abs(dechirp_spectrum(dn, cfg.sf, down=True,
                                                          zero_pad=ZERO_PAD)) ** 2, axis=0),
                           ZERO_PAD, n)
    # aligned window: k_up = f - delta, k_down = f + delta, delta = tau - p_int
    delta = _wrap(k_dn - k_up, n) / 2.0
    f = _wrap(k_up + delta, n)
    if abs(_wrap(f - f_coarse, n)) > 2.0:  # refinement must not jump far
        return None
    return p_int + delta, f


def synchronize(rx: np.ndarray, cfg: LoraConfig) -> SyncResult | None:
    n = cfg.n
    det = detect_preamble(rx, cfg)
    if det is None:
        return None
    i0, i1 = det
    win = np.stack([rx[i * n:(i + 1) * n] for i in range(i0, i1 + 1)])
    p_up = np.sum(np.abs(dechirp_spectrum(win, cfg.sf, zero_pad=ZERO_PAD)) ** 2, axis=0)
    k_up = fractional_peak(p_up, ZERO_PAD, n)

    # locate a window lying inside the downchirps (they are the only symbols
    # that turn into a tone when multiplied by the upchirp)
    cands = [j for j in range(i1 + 1, i1 + 7) if (j + 1) * n <= rx.size]
    if not cands:
        return None
    powers = [_down_peak_power(rx, j * n, cfg) for j in cands]
    j_dn = cands[int(np.argmax(powers))]
    p_dn = np.abs(dechirp_spectrum(rx[j_dn * n:(j_dn + 1) * n], cfg.sf, down=True,
                                   zero_pad=ZERO_PAD)) ** 2
    k_down = fractional_peak(p_dn, ZERO_PAD, n)

    d, f = solve_offsets(k_up, k_down, n)
    c = j_dn * n - d  # a symbol boundary within +-2 symbols of the first downchirp
    best, best_score = None, -1.0
    for p_sfd in (c + k * n for k in range(-2, 3)):
        score = _down_peak_power(rx, p_sfd, cfg) + _down_peak_power(rx, p_sfd + n, cfg)
        if score > best_score:
            best, best_score = p_sfd, score
    tau = best - (cfg.n_preamble + 2) * n

    # Refinement on symbol-aligned windows. Grid windows straddle symbol
    # boundaries, and with a fractional offset the dechirped tone then has a
    # phase step that biases the peak; aligned windows avoid this.
    for _ in range(2):
        refined = _refine(rx, cfg, int(round(tau)), f)
        if refined is None:
            break
        tau, f = refined
    p_int = int(round(tau))
    delta = tau - p_int
    resid = f - delta

    sync_starts = [p_int + (cfg.n_preamble + i) * n for i in range(2)]
    if sync_starts[0] < 0 or sync_starts[1] + n > rx.size:
        return None
    sync_rx = np.concatenate([rx[s:s + n] for s in sync_starts])
    got = tuple(int(v) for v in demodulate(sync_rx, cfg.sf, resid, delta))
    return SyncResult(frame_start=float(tau), cfo_bins=float(f), residual_bins=float(resid),
                      frac_delay=float(delta), payload_start=p_int + cfg.payload_offset,
                      sync_word_ok=got == cfg.sync_symbols)


def receive(rx: np.ndarray, cfg: LoraConfig, payload_len: int):
    """Full receive chain. Returns (DecodeResult or None, SyncResult or None)."""
    sync = synchronize(rx, cfg)
    if sync is None or not sync.sync_word_ok:
        return None, sync
    n_sym = n_payload_symbols(cfg, payload_len)
    s0 = sync.payload_start
    if s0 < 0 or s0 + n_sym * cfg.n > rx.size:
        return None, sync
    symbols = demodulate(rx[s0:s0 + n_sym * cfg.n], cfg.sf, sync.residual_bins, sync.frac_delay)
    return decode_payload(symbols, payload_len, cfg), sync


__all__ = ["SyncResult", "DecodeResult", "detect_preamble", "synchronize", "receive",
           "solve_offsets", "fractional_peak"]
