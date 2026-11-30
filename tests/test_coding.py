"""Coding chain checked against brute force and library references."""
import binascii
import itertools

import numpy as np
import pytest

from lora_css import coding
from lora_css.frame import LoraConfig, decode_payload, encode_payload


def reflected_gray(width):
    """Gray code by the reflect-and-prefix construction (independent of XOR)."""
    codes = [0]
    for b in range(width):
        codes = codes + [c | (1 << b) for c in reversed(codes)]
    return np.array(codes)


@pytest.mark.parametrize("width", [1, 3, 7, 12])
def test_gray_matches_reflected_construction(width):
    x = np.arange(1 << width)
    ref = reflected_gray(width)
    assert np.array_equal(coding.gray_encode(x), ref)
    assert np.array_equal(coding.gray_decode(ref), x)


def test_adjacent_symbols_differ_in_one_bit():
    # TX maps bits v -> symbol gray_decode(v); a +-1 symbol error at the RX
    # must then cost exactly one bit.
    sf = 9
    v = np.arange(1 << sf)
    s = coding.gray_decode(v)
    for err in (+1, -1):
        v_hat = coding.gray_encode((s + err) % (1 << sf))
        flips = np.array([bin(int(a ^ b)).count("1") for a, b in zip(v, v_hat)])
        assert np.all(flips == 1)


def test_crc16_matches_binascii():
    rng = np.random.default_rng(1)
    for length in (0, 1, 5, 64, 255):
        data = rng.integers(0, 256, length, dtype=np.uint8).tobytes()
        assert coding.crc16(data) == binascii.crc_hqx(data, 0xFFFF)


def test_pn9_is_maximal_length_sequence():
    seq = coding.pn9_bits(2 * 511)
    assert np.array_equal(seq[:511], seq[511:])         # period divides 511
    assert seq[:511].sum() == 256                        # m-sequence balance
    for p in (7, 73):                                    # 511 = 7 * 73
        assert not np.array_equal(seq[:p], seq[p:2 * p])


def test_whitening_is_self_inverse():
    data = bytes(range(200))
    assert coding.whiten(coding.whiten(data)) == data
    assert coding.whiten(data) != data


def all_words(n):
    return np.array(list(itertools.product([0, 1], repeat=n)), dtype=np.uint8)


@pytest.mark.parametrize("cr,dmin", [(3, 3), (4, 4)])
def test_hamming_minimum_distance(cr, dmin):
    book = coding.hamming_encode(all_words(4), cr)
    dist = (book[:, None, :] != book[None, :, :]).sum(axis=2)
    assert dist[~np.eye(16, dtype=bool)].min() == dmin


@pytest.mark.parametrize("cr", [3, 4])
def test_hamming_decoder_equals_bruteforce_nearest_codeword(cr):
    n = 4 + cr
    data = all_words(4)
    book = coding.hamming_encode(data, cr)
    rx = all_words(n)
    dist = (rx[:, None, :] != book[None, :, :]).sum(axis=2)     # (2^n, 16)
    dec, _, _ = coding.hamming_decode(rx, cr)
    for i in range(rx.shape[0]):
        best = np.flatnonzero(dist[i] == dist[i].min())
        if best.size == 1 and dist[i].min() <= 1:               # unique, correctable
            assert np.array_equal(dec[i], data[best[0]]), rx[i]


def test_extended_hamming_detects_all_double_errors():
    data = all_words(4)
    book = coding.hamming_encode(data, 4)
    count = 0
    for i, j in itertools.combinations(range(8), 2):
        r = book.copy()
        r[:, i] ^= 1
        r[:, j] ^= 1
        _, _, unc = coding.hamming_decode(r, 4)
        assert unc == 16
        count += 1
    assert count == 28


@pytest.mark.parametrize("sf", [7, 10, 12])
def test_interleaver_roundtrip_and_burst_spreading(sf):
    rng = np.random.default_rng(sf)
    for n in (4, 7, 8):
        c = rng.integers(0, 2, (sf, n)).astype(np.uint8)
        s = coding.interleave(c, sf)
        assert s.shape == (n, sf)
        assert np.array_equal(coding.deinterleave(s, sf), c)
        for j in range(n):            # wipe out one whole symbol
            bad = s.copy()
            bad[j] ^= 1
            errs = (coding.deinterleave(bad, sf) != c).sum(axis=1)
            assert errs.max() <= 1 and errs.sum() == sf


@pytest.mark.parametrize("sf", [7, 8, 9, 10, 11, 12])
@pytest.mark.parametrize("cr", [0, 3, 4])
def test_payload_roundtrip(sf, cr):
    cfg = LoraConfig(sf=sf, cr=cr)
    payload = bytes(np.random.default_rng(sf + cr).integers(0, 256, 23, dtype=np.uint8))
    res = decode_payload(encode_payload(payload, cfg), len(payload), cfg)
    assert res.payload == payload and res.crc_ok


@pytest.mark.parametrize("sf", [7, 9, 12])
@pytest.mark.parametrize("cr", [3, 4])
def test_any_single_symbol_error_is_corrected(sf, cr):
    cfg = LoraConfig(sf=sf, cr=cr)
    rng = np.random.default_rng(100 + sf)
    payload = bytes(rng.integers(0, 256, 10, dtype=np.uint8))
    syms = encode_payload(payload, cfg)
    for pos in range(syms.size):
        bad = syms.copy()
        bad[pos] = (bad[pos] + rng.integers(1, cfg.n)) % cfg.n
        res = decode_payload(bad, len(payload), cfg)
        assert res.payload == payload and res.crc_ok


def test_uncoded_symbol_error_is_caught_by_crc():
    cfg = LoraConfig(sf=8, cr=0)
    payload = b"hello css"
    syms = encode_payload(payload, cfg)
    syms[3] ^= 1
    assert not decode_payload(syms, len(payload), cfg).crc_ok
