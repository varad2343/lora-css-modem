"""Chirp generation and demodulation against independent references."""
import numpy as np
import pytest

from lora_css.channel import awgn
from lora_css.chirp import chirp_phase, demodulate, modulate, upchirp
from lora_css.theory import snr_for_ser
from lora_css.frame import LoraConfig, frame_waveform


def test_symbol_k_is_cyclic_shift_of_base_chirp():
    # Independent construction: a CSS symbol is the base chirp rotated by k
    # samples (up to a constant phase).
    sf, n = 8, 256
    base = upchirp(sf, 0)
    for k in (0, 1, 77, 255):
        ref = np.roll(base, -k)
        x = modulate([k], sf)
        corr = np.abs(np.vdot(ref, x))
        assert corr == pytest.approx(n, rel=1e-9)


def test_chirps_are_orthogonal_sf7():
    sf, n = 7, 128
    basis = modulate(np.arange(n), sf).reshape(n, n)
    gram = basis.conj() @ basis.T
    assert np.allclose(np.abs(gram), n * np.eye(n), atol=1e-6)


def test_continuous_phase_matches_discrete_chirp_at_integer_times():
    sf, n = 9, 512
    t = np.arange(n, dtype=float)
    for k in (0, 5, 300, 511):
        cont = np.exp(1j * chirp_phase(t, k, n))
        assert np.allclose(cont, upchirp(sf, k), atol=1e-9)


@pytest.mark.parametrize("sf", [7, 8])
def test_fft_demod_equals_bruteforce_correlator(sf):
    # O(N^2) noncoherent maximum-likelihood detector built from rolled base
    # chirps, no FFT involved.
    n = 1 << sf
    rng = np.random.default_rng(10 + sf)
    tx = rng.integers(0, n, 200)
    rx = awgn(modulate(tx, sf), snr_for_ser(sf, 0.3), rng)
    base = upchirp(sf, 0)
    refs = np.stack([np.roll(base, -k) for k in range(n)])          # (N, N)
    ml = np.argmax(np.abs(rx.reshape(-1, n) @ refs.conj().T), axis=1)
    fft = demodulate(rx, sf)
    assert np.array_equal(ml, fft)
    assert np.count_nonzero(fft != tx) > 0  # the comparison was not trivial


@pytest.mark.parametrize("sf", [7, 8, 9, 10, 11, 12])
def test_noiseless_roundtrip(sf):
    n = 1 << sf
    rng = np.random.default_rng(sf)
    tx = rng.integers(0, n, 64)
    tx[:2] = [0, n - 1]
    assert np.array_equal(demodulate(modulate(tx, sf), sf), tx)


def test_half_sample_delay_needs_wrap_aware_demod():
    cfg = LoraConfig(sf=7)
    n = cfg.n
    rng = np.random.default_rng(4)
    syms = rng.integers(0, n, 300)
    delay = 200.5
    x = frame_waveform(cfg, syms, None, delay)
    p = int(np.floor(delay))
    frac = delay - p
    seg = x[p + cfg.payload_offset:p + cfg.payload_offset + syms.size * n]
    plain = demodulate(seg, cfg.sf, -frac)
    aware = demodulate(seg, cfg.sf, -frac, frac)
    assert np.count_nonzero(plain != syms) > 10
    assert np.array_equal(aware, syms)
