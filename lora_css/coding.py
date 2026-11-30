"""Bit-level coding chain: CRC, whitening, Hamming FEC, interleaving, Gray map.

The chain is modelled on the structure of LoRa PHY (Hamming-type FEC with
coding rates 4/(4+cr), a diagonal interleaver spreading each codeword across
symbols, and Gray mapping) but the exact bit orders, polynomials and seeds
are this project's own choices. It is not bit-compatible with Semtech
hardware.
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Gray mapping
# ---------------------------------------------------------------------------


def gray_encode(x):
    """Binary to reflected Gray code."""
    x = np.asarray(x, dtype=np.int64)
    return x ^ (x >> 1)


def gray_decode(g):
    """Reflected Gray code back to binary (prefix XOR)."""
    g = np.asarray(g, dtype=np.int64).copy()
    shift = 1
    while shift < 64:
        g ^= g >> shift
        shift <<= 1
    return g


# ---------------------------------------------------------------------------
# CRC-16 (CCITT polynomial 0x1021, init 0xFFFF, no reflection, no xorout)
# ---------------------------------------------------------------------------


def crc16(data: bytes) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


# ---------------------------------------------------------------------------
# Whitening: PN9 sequence from LFSR x^9 + x^5 + 1, seed 0x1FF
# ---------------------------------------------------------------------------


def pn9_bits(n_bits: int, seed: int = 0x1FF) -> np.ndarray:
    state = seed & 0x1FF
    out = np.empty(n_bits, dtype=np.uint8)
    for i in range(n_bits):
        out[i] = state & 1
        fb = (state ^ (state >> 5)) & 1
        state = (state >> 1) | (fb << 8)
    return out


def whiten(data: bytes) -> bytes:
    """XOR data with the PN9 sequence (self-inverse)."""
    if not data:
        return b""
    bits = pn9_bits(8 * len(data)).reshape(-1, 8)
    mask = (bits << np.arange(8, dtype=np.uint8)).sum(axis=1).astype(np.uint8)
    return bytes(np.frombuffer(data, dtype=np.uint8) ^ mask)


# ---------------------------------------------------------------------------
# Hamming FEC on 4-bit nibbles
#   cr = 0 : uncoded (4 bits)
#   cr = 3 : Hamming(7,4), corrects 1 error
#   cr = 4 : extended Hamming(8,4), corrects 1, detects 2
# ---------------------------------------------------------------------------

# Parity equations (data bits d0..d3)
_P = np.array([[1, 1, 0, 1],   # p0 = d0 ^ d1 ^ d3
               [1, 0, 1, 1],   # p1 = d0 ^ d2 ^ d3
               [0, 1, 1, 1]],  # p2 = d1 ^ d2 ^ d3
              dtype=np.uint8)
# Parity check matrix H = [P | I3] for codeword [d0 d1 d2 d3 p0 p1 p2]
_H = np.concatenate([_P, np.eye(3, dtype=np.uint8)], axis=1)
# syndrome (as integer s0 + 2 s1 + 4 s2) -> bit position to flip (-1: none)
_SYN_TO_POS = np.full(8, -1, dtype=np.int64)
for _pos in range(7):
    _s = int(_H[0, _pos]) + 2 * int(_H[1, _pos]) + 4 * int(_H[2, _pos])
    _SYN_TO_POS[_s] = _pos

VALID_CR = (0, 3, 4)


def codeword_len(cr: int) -> int:
    if cr not in VALID_CR:
        raise ValueError(f"cr must be one of {VALID_CR}")
    return 4 + cr


def hamming_encode(data_bits: np.ndarray, cr: int) -> np.ndarray:
    """Encode (k, 4) data bits into (k, 4+cr) codeword bits."""
    d = np.asarray(data_bits, dtype=np.uint8).reshape(-1, 4)
    if cr == 0:
        return d.copy()
    parity = (d @ _P.T) % 2
    cw = np.concatenate([d, parity.astype(np.uint8)], axis=1)
    if cr == 4:
        overall = cw.sum(axis=1) % 2
        cw = np.concatenate([cw, overall[:, None].astype(np.uint8)], axis=1)
    return cw.astype(np.uint8)


def hamming_decode(codewords: np.ndarray, cr: int):
    """Syndrome decoding.

    Returns ``(data_bits (k,4), n_corrected, n_detected_uncorrectable)``.
    """
    n = codeword_len(cr)
    r = np.asarray(codewords, dtype=np.uint8).reshape(-1, n).copy()
    if cr == 0:
        return r.copy(), 0, 0
    syn_bits = (r[:, :7] @ _H.T) % 2
    syn = syn_bits[:, 0] + 2 * syn_bits[:, 1] + 4 * syn_bits[:, 2]
    pos = _SYN_TO_POS[syn]
    rows = np.arange(r.shape[0])
    if cr == 3:
        fix = pos >= 0
        r[rows[fix], pos[fix]] ^= 1
        return r[:, :4].copy(), int(fix.sum()), 0
    # extended code: use overall parity to separate single from double errors
    parity_fail = (r.sum(axis=1) % 2) == 1
    single = parity_fail & (syn != 0)
    double = (~parity_fail) & (syn != 0)
    r[rows[single], pos[single]] ^= 1
    corrected = int(single.sum()) + int((parity_fail & (syn == 0)).sum())
    return r[:, :4].copy(), corrected, int(double.sum())


# ---------------------------------------------------------------------------
# Diagonal interleaver: SF codewords of n bits -> n symbols of SF bits.
# Symbol j holds bit j of every codeword, rotated so that symbol bit i comes
# from codeword (i + j) mod SF. One corrupted symbol therefore damages at
# most one bit of each codeword.
# ---------------------------------------------------------------------------


def interleave(cw_block: np.ndarray, sf: int) -> np.ndarray:
    c = np.asarray(cw_block, dtype=np.uint8)
    rows, n = c.shape
    if rows != sf:
        raise ValueError("block must contain SF codewords")
    s = np.empty((n, sf), dtype=np.uint8)
    for j in range(n):
        for i in range(sf):
            s[j, i] = c[(i + j) % sf, j]
    return s


def deinterleave(sym_bits: np.ndarray, sf: int) -> np.ndarray:
    s = np.asarray(sym_bits, dtype=np.uint8)
    n, cols = s.shape
    if cols != sf:
        raise ValueError("symbols must carry SF bits")
    c = np.empty((sf, n), dtype=np.uint8)
    for j in range(n):
        for i in range(sf):
            c[(i + j) % sf, j] = s[j, i]
    return c


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def bits_to_int(bits: np.ndarray) -> np.ndarray:
    """Rows of bits (LSB first) -> integers."""
    b = np.asarray(bits, dtype=np.int64)
    return (b << np.arange(b.shape[-1], dtype=np.int64)).sum(axis=-1)


def int_to_bits(values, width: int) -> np.ndarray:
    v = np.asarray(values, dtype=np.int64)
    return ((v[..., None] >> np.arange(width, dtype=np.int64)) & 1).astype(np.uint8)


def bytes_to_nibble_bits(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
    nib = np.empty(2 * arr.size, dtype=np.int64)
    nib[0::2] = arr & 0xF
    nib[1::2] = arr >> 4
    return int_to_bits(nib, 4)


def nibble_bits_to_bytes(bits: np.ndarray) -> bytes:
    nib = bits_to_int(bits)
    return bytes((nib[0::2] | (nib[1::2] << 4)).astype(np.uint8))
