"""Monte Carlo symbol/packet error rates against the analytical reference."""
import math

import numpy as np
import pytest

from lora_css import theory
from lora_css.frame import LoraConfig, n_payload_symbols
from lora_css.sim import simulate_per, simulate_ser


def within_binomial(errors, trials, p, z=4.0):
    mean = trials * p
    sd = math.sqrt(trials * p * (1 - p))
    return abs(errors - mean) <= z * sd + 1.0


@pytest.mark.parametrize("sf", [7, 8, 9, 10, 11, 12])
def test_simulated_ser_matches_theory(sf):
    rng = np.random.default_rng(1000 + sf)
    n_sym = 3000 if sf <= 10 else 1500
    for target in (0.2, 0.02):
        snr = theory.snr_for_ser(sf, target)
        p = theory.ser_lora(sf, snr)
        err, n = simulate_ser(sf, snr, n_sym, rng)
        assert within_binomial(err, n, p), (sf, snr, err / n, p)


def test_uncoded_genie_per_matches_symbol_independence():
    cfg = LoraConfig(sf=7, cr=0)
    rng = np.random.default_rng(7)
    snr = theory.snr_for_ser(7, 0.01)
    # integer frame start: a sub-sample offset adds a further loss (see README)
    stats = simulate_per(cfg, snr, 400, rng, payload_len=8, max_cfo_bins=10.0, genie_sync=True,
                         fractional_delay=False)
    n_sym = n_payload_symbols(cfg, 8)
    p = theory.per_uncoded(theory.ser_lora(7, snr), n_sym)
    assert within_binomial(stats.sent - stats.ok, stats.sent, p), (stats.per, p)


def test_hamming_coding_reduces_per():
    rng = np.random.default_rng(8)
    unc = simulate_per(LoraConfig(sf=7, cr=0), -8.0, 200, rng, genie_sync=True)
    cod = simulate_per(LoraConfig(sf=7, cr=4), -8.0, 200, rng, genie_sync=True)
    assert cod.per < 0.5 * unc.per
