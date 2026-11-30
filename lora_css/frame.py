"""Frame format and transmitter.

Frame layout (all chirps N = 2**SF samples unless noted)::

    | n_preamble base upchirps | 2 sync-word upchirps | 2.25 downchirps | payload |

The payload is implicit-header: the receiver is told the payload length and
coding rate in advance. Payload bytes are followed by a CRC-16, whitened,
split into nibbles, Hamming encoded, diagonally interleaved in blocks of SF
codewords and finally Gray mapped onto symbols.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import coding
from .chirp import chirp_phase, symbol_len


@dataclass(frozen=True)
class LoraConfig:
    sf: int = 7
    cr: int = 4             # parity bits per nibble: 0 (uncoded), 3 (4/7), 4 (4/8)
    n_preamble: int = 8
    sync_word: int = 0x34
    use_crc: bool = True
    use_whitening: bool = True

    @property
    def n(self) -> int:
        return symbol_len(self.sf)

    @property
    def sync_symbols(self) -> tuple[int, int]:
        return ((self.sync_word >> 4) * 8, (self.sync_word & 0xF) * 8)

    @property
    def payload_offset(self) -> int:
        """Samples from frame start to first payload symbol."""
        return (self.n_preamble + 2) * self.n + (9 * self.n) // 4


def n_payload_symbols(cfg: LoraConfig, payload_len: int) -> int:
    n_bytes = payload_len + (2 if cfg.use_crc else 0)
    n_nib = 2 * n_bytes
    n_blocks = -(-n_nib // cfg.sf)
    return n_blocks * coding.codeword_len(cfg.cr)


def encode_payload(payload: bytes, cfg: LoraConfig) -> np.ndarray:
    """Bytes -> payload symbol values."""
    data = bytes(payload)
    if cfg.use_crc:
        data += coding.crc16(bytes(payload)).to_bytes(2, "big")
    if cfg.use_whitening:
        data = coding.whiten(data)
    nib_bits = coding.bytes_to_nibble_bits(data)
    cw = coding.hamming_encode(nib_bits, cfg.cr)
    n_cw = cw.shape[0]
    pad = (-n_cw) % cfg.sf
    if pad:
        cw = np.concatenate([cw, coding.hamming_encode(np.zeros((pad, 4)), cfg.cr)])
    symbols = []
    for b in range(cw.shape[0] // cfg.sf):
        sym_bits = coding.interleave(cw[b * cfg.sf:(b + 1) * cfg.sf], cfg.sf)
        symbols.append(coding.bits_to_int(sym_bits))
    values = np.concatenate(symbols)
    return coding.gray_decode(values)


@dataclass
class DecodeResult:
    payload: bytes
    crc_ok: bool
    n_corrected: int
    n_uncorrectable: int


def decode_payload(symbols, payload_len: int, cfg: LoraConfig) -> DecodeResult:
    """Payload symbol values -> bytes, CRC flag and FEC statistics."""
    values = coding.gray_encode(np.asarray(symbols, dtype=np.int64))
    n = coding.codeword_len(cfg.cr)
    n_bytes = payload_len + (2 if cfg.use_crc else 0)
    n_nib = 2 * n_bytes
    blocks = []
    for b in range(values.size // n):
        sym_bits = coding.int_to_bits(values[b * n:(b + 1) * n], cfg.sf)
        blocks.append(coding.deinterleave(sym_bits, cfg.sf))
    cw = np.concatenate(blocks)[:n_nib]
    nib_bits, n_corr, n_unc = coding.hamming_decode(cw, cfg.cr)
    data = coding.nibble_bits_to_bytes(nib_bits)
    if cfg.use_whitening:
        data = coding.whiten(data)
    if cfg.use_crc:
        body, rx_crc = data[:payload_len], int.from_bytes(data[payload_len:], "big")
        crc_ok = coding.crc16(body) == rx_crc
    else:
        body, crc_ok = data, True
    return DecodeResult(body, crc_ok, n_corr, n_unc)


def frame_segments(cfg: LoraConfig, payload_symbols) -> list[tuple[float, float, int, int]]:
    """List of (start, length, direction, k); direction +1 up, -1 down."""
    n = cfg.n
    segs = []
    t = 0.0
    for _ in range(cfg.n_preamble):
        segs.append((t, n, +1, 0))
        t += n
    for k in cfg.sync_symbols:
        segs.append((t, n, +1, k))
        t += n
    for length in (n, n, n / 4):
        segs.append((t, length, -1, 0))
        t += length
    for k in np.asarray(payload_symbols, dtype=np.int64):
        segs.append((t, n, +1, int(k)))
        t += n
    return segs


def frame_length(cfg: LoraConfig, n_payload_syms: int) -> int:
    return cfg.payload_offset + n_payload_syms * cfg.n


def frame_waveform(cfg: LoraConfig, payload_symbols, n_samples: int | None = None,
                   delay: float = 0.0) -> np.ndarray:
    """Baseband frame sampled at t = n - delay (delay may be fractional).

    The waveform is evaluated from the analytic chirp phase, so a fractional
    delay is an exact time shift of the continuous transmit signal rather than
    an interpolation of the sampled one. Samples outside the frame are zero.
    """
    segs = frame_segments(cfg, payload_symbols)
    total = segs[-1][0] + segs[-1][1]
    if n_samples is None:
        n_samples = int(np.ceil(total + delay))
    t = np.arange(n_samples, dtype=float) - delay
    out = np.zeros(n_samples, dtype=complex)
    starts = np.array([s[0] for s in segs])
    inside = (t >= 0) & (t < total)
    ti = t[inside]
    seg_idx = np.searchsorted(starts, ti, side="right") - 1
    lengths = np.array([s[1] for s in segs])[seg_idx]
    dirs = np.array([s[2] for s in segs])[seg_idx]
    ks = np.array([s[3] for s in segs], dtype=float)[seg_idx]
    tloc = ti - starts[seg_idx]
    assert np.all(tloc < lengths + 1e-9)
    phase = chirp_phase(tloc, ks, cfg.n)
    out[inside] = np.exp(1j * dirs * phase)
    return out
