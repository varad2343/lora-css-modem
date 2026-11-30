"""Preamble detection and offset estimation against injected ground truth."""
import numpy as np
import pytest

from lora_css.channel import apply_cfo, awgn
from lora_css.frame import LoraConfig, encode_payload, frame_length, frame_waveform
from lora_css.receiver import receive, solve_offsets, synchronize


def make_packet(cfg, rng, snr_db, delay, cfo, payload_len=12):
    payload = bytes(rng.integers(0, 256, payload_len, dtype=np.uint8))
    syms = encode_payload(payload, cfg)
    total = int(np.ceil(delay + frame_length(cfg, syms.size))) + 2 * cfg.n
    x = frame_waveform(cfg, syms, total, delay)
    x = apply_cfo(x, cfo, cfg.n, phase=float(rng.uniform(0, 2 * np.pi)))
    return awgn(x, snr_db, rng), payload


def test_solve_offsets_inverts_tone_model():
    rng = np.random.default_rng(0)
    n = 1024
    for _ in range(500):
        d = rng.uniform(0, n)
        f = rng.uniform(-n / 4 + 0.01, n / 4 - 0.01)
        d_hat, f_hat = solve_offsets((d + f) % n, (f - d) % n, n)
        assert abs((d_hat - d + n / 2) % n - n / 2) < 1e-9
        assert f_hat == pytest.approx(f, abs=1e-9)


@pytest.mark.parametrize("sf", [7, 8, 9, 10, 11, 12])
def test_offsets_recovered_at_high_snr(sf):
    cfg = LoraConfig(sf=sf)
    rng = np.random.default_rng(50 + sf)
    for _ in range(4):
        delay = rng.uniform(cfg.n, 3 * cfg.n)          # fractional samples
        cfo = rng.uniform(-cfg.n / 8, cfg.n / 8)       # includes integer bins
        rx, payload = make_packet(cfg, rng, 10.0, delay, cfo)
        res, sync = receive(rx, cfg, len(payload))
        assert sync is not None and sync.sync_word_ok
        assert sync.frame_start == pytest.approx(delay, abs=0.05)
        assert sync.cfo_bins == pytest.approx(cfo, abs=0.05)
        assert res.crc_ok and res.payload == payload


def test_offsets_recovered_near_sensitivity():
    cfg = LoraConfig(sf=7)
    rng = np.random.default_rng(77)
    t_err, f_err = [], []
    for _ in range(40):
        delay = rng.uniform(cfg.n, 3 * cfg.n)
        cfo = rng.uniform(-cfg.n / 8, cfg.n / 8)
        rx, _ = make_packet(cfg, rng, -5.0, delay, cfo)
        sync = synchronize(rx, cfg)
        assert sync is not None
        t_err.append(sync.frame_start - delay)
        f_err.append(sync.cfo_bins - cfo)
    assert np.sqrt(np.mean(np.square(t_err))) < 0.1
    assert np.sqrt(np.mean(np.square(f_err))) < 0.1


@pytest.mark.parametrize("sf", [7, 10])
def test_no_detection_on_noise_only(sf):
    cfg = LoraConfig(sf=sf)
    rng = np.random.default_rng(5)
    hits = 0
    for _ in range(100 if sf == 7 else 20):
        rx = awgn(np.zeros(40 * cfg.n, dtype=complex), 0.0, rng)
        hits += synchronize(rx, cfg) is not None
    assert hits == 0


def test_large_cfo_beyond_quarter_band_is_not_claimed():
    # documented limit: |CFO| < N/4 bins. Outside it the estimate aliases.
    cfg = LoraConfig(sf=8)
    rng = np.random.default_rng(3)
    rx, _ = make_packet(cfg, rng, 20.0, 300.0, cfo=0.3 * cfg.n)
    sync = synchronize(rx, cfg)
    assert sync is None or abs(sync.cfo_bins - 0.3 * cfg.n) > 1.0
