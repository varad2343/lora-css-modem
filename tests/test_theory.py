"""The quadrature SER formula against closed forms and bounds."""
import math

import numpy as np
import pytest

from lora_css import theory


@pytest.mark.parametrize("g", [0.1, 1.0, 4.0, 12.0, 30.0])
def test_binary_case_equals_closed_form(g):
    # noncoherent binary orthogonal: Pe = 1/2 exp(-Es/2N0)
    assert theory.ser_noncoherent(2, g) == pytest.approx(0.5 * math.exp(-g / 2), rel=1e-6)


@pytest.mark.parametrize("m", [4, 8, 16])
@pytest.mark.parametrize("g", [0.5, 3.0, 10.0, 25.0])
def test_small_m_equals_binomial_sum(m, g):
    assert theory.ser_noncoherent(m, g) == pytest.approx(theory.ser_binomial(m, g), rel=1e-6)


@pytest.mark.parametrize("sf", [7, 9, 12])
def test_between_pairwise_and_union_bounds(sf):
    m = 1 << sf
    for snr in np.arange(-24.0, -4.0, 2.0):
        g = theory.esn0_from_snr(snr, sf)
        pe = theory.ser_noncoherent(m, g)
        lower = 0.5 * math.exp(-g / 2)
        assert lower <= pe * (1 + 1e-9)
        assert pe <= theory.ser_union_bound(m, g) * (1 + 1e-7)


def test_ser_decreases_with_snr_and_processing_gain():
    for sf in range(7, 13):
        vals = [theory.ser_lora(sf, s) for s in np.arange(-25, -5, 1.0)]
        assert all(a >= b for a, b in zip(vals, vals[1:]))
    # each SF step must buy between 2 and 3 dB at SER = 1e-2 (3 dB of
    # processing gain minus the cost of one more competing bit)
    req = [theory.snr_for_ser(sf) for sf in range(7, 13)]
    steps = -np.diff(req)
    assert np.all(steps > 2.0) and np.all(steps < 3.0)
