# lora-css-modem

![lora-css-modem technical overview](docs/figure.jpg)

A chirp spread spectrum (CSS) modem simulator in Python/NumPy, modelled on the LoRa
physical layer. It covers spreading factors 7–12 and includes preamble detection, timing
and carrier-frequency-offset (CFO) estimation, Gray mapping, Hamming FEC with diagonal
interleaving, and CRC-16. Symbol and packet error rates are measured against SNR and
checked against the exact theoretical SER of noncoherent orthogonal M-ary signalling.

> **This is LoRa-like, not LoRa.** It uses the same modulation principle and a similar
> frame and coding structure. The bit ordering, whitening sequence, CRC placement, sync
> word mapping and header format are this project's own choices, so it cannot exchange
> packets with Semtech LoRa radios. It also has nothing to do with LoRaWAN, the MAC and
> network layer: it is **not LoRaWAN compatible**.

## Features

- **Modulation.** `N = 2^SF` samples per symbol at a sample rate equal to the bandwidth B.
  Symbol k is the base upchirp cyclically shifted by k. Demodulation is dechirp + N-point
  FFT + argmax, for SF 7–12.
- **Frame.** Eight base upchirps, two sync-word symbols, 2.25 downchirps, then an
  implicit-header payload.
- **Coding chain.**
  - payload + CRC-16 (CCITT 0x1021)
  - PN9 whitening
  - Hamming(7,4) (CR 4/7) or extended Hamming(8,4) (CR 4/8), or uncoded
  - diagonal interleaver over SF codewords (one corrupted symbol costs at most one bit per
    codeword)
  - Gray mapping (a ±1 symbol error costs one bit)
- **Preamble detection.** Noncoherent integration of 6 dechirped windows, on an arbitrary
  window grid, with a Gamma-distribution CFAR threshold (10⁻⁶ false alarms per block).
- **Timing and CFO estimation.**
  - An upchirp turns into a tone at `d + f` and a downchirp at `f − d` (d = window
    misalignment, f = CFO in bins), which separates integer timing from integer CFO.
  - Fractional values come from zero-padded FFTs with parabolic peak interpolation.
  - A second pass on symbol-aligned windows removes the bias caused by windows that
    straddle a symbol boundary.
  - SFD position ambiguity is resolved by downchirp energy.
- **Sub-sample timing.**
  - The transmitter evaluates the analytic chirp phase at `t = n − delay`, so a
    fractional delay is an exact time shift of the continuous waveform.
  - At critical sampling this places each symbol's frequency wrap between samples. That
    adds a phase step to the dechirped tone and can split the FFT peak.
  - The demodulator re-scores the strongest bins with a template that includes the step.
- **Theory reference.** Exact SER of noncoherent orthogonal M-ary detection, by quadrature
  of the Rician/Rayleigh integral. Unlike the alternating binomial sum, it stays accurate
  for M = 4096.

SNR convention: signal power over noise power in the bandwidth B, which equals the
per-sample SNR here. After dechirping, Es/N0 = 2^SF · SNR.

## How to run

```bash
python -m pip install -r requirements.txt
python -m pytest                 # 93 tests, about 25 s
python scripts/demo.py           # writes docs/lora_performance.png and docs/results.md (several minutes)
python scripts/demo.py --quick   # smaller smoke-test version
python tools/mutation_check.py   # injects 6 bugs one at a time, checks the tests fail
```

No install step is needed. `pyproject.toml` puts the repository root on the pytest path.

## Measured results

All numbers below come from one run of `python scripts/demo.py` (350 s). The full tables
are in [docs/results.md](docs/results.md).

**SER vs theory (AWGN, ideal sync).** Simulated with 20 000 symbols per point for SF 7–10
and 6 000 for SF 11–12.

| SF | SNR for SER = 1e-2, theory [dB] | SNR for SER = 1e-2, simulated [dB] |
|---|---|---|
| 7  | −9.01  | −9.01  |
| 8  | −11.72 | −11.71 |
| 9  | −14.47 | −14.48 |
| 10 | −17.23 | −17.16 |
| 11 | −20.01 | −19.91 |
| 12 | −22.80 | −22.82 |

- **Gain per SF step.** The simulated gain per SF step at SER = 1e-2 is 2.70, 2.77, 2.68,
  2.75 and 2.91 dB. That is 3 dB of extra processing gain, minus the cost of one more bit
  per symbol.
- **Agreement with theory.** Over all points with at least 50 errors, the largest relative
  deviation from theory is 30 %. For comparison, one binomial standard deviation at
  50 errors is about 14 %.
- **Unit-test check.** The test suite separately checks agreement within 4σ at SER ≈ 0.2
  and 0.02 for every SF.

**PER vs SNR.** 16-byte payload + CRC-16, 300 packets per point. Each packet has a random
fractional start delay, a random CFO up to ±N/8 bins and a random phase. "Genie" means the
receiver is given the true timing and CFO.

| SF7 | −11 | −10 | −9 | −8 | −7 | −6 dB |
|---|---|---|---|---|---|---|
| uncoded, real sync | 0.967 | 0.827 | 0.510 | 0.190 | 0.037 | 0.003 |
| uncoded, genie     | 0.940 | 0.737 | 0.410 | 0.147 | 0.027 | 0.000 |
| CR 4/8, real sync  | 0.907 | 0.600 | 0.213 | 0.057 | 0.010 | 0.003 |
| CR 4/8, genie      | 0.773 | 0.417 | 0.107 | 0.013 | 0.003 | 0.000 |

| SF9 | −16 | −15 | −14 | −13 | −12 | −11 dB |
|---|---|---|---|---|---|---|
| uncoded, real sync | 0.947 | 0.697 | 0.393 | 0.103 | 0.013 | 0.000 |
| uncoded, genie     | 0.897 | 0.650 | 0.350 | 0.070 | 0.017 | 0.007 |
| CR 4/8, real sync  | 0.803 | 0.437 | 0.147 | 0.013 | 0.003 | 0.000 |
| CR 4/8, genie      | 0.637 | 0.367 | 0.103 | 0.000 | 0.000 | 0.000 |

- **Coding gain.** Hamming(8,4) with interleaving gives roughly 1 dB at PER ≈ 0.1.
- **Sync loss.** Real synchronisation costs a further ~0.5–1 dB against genie timing near
  sensitivity.

**Sub-sample timing offset.** SF7 at −9.01 dB (theoretical SER 1e-2), 20 000 symbols:

| fractional delay | 0 | 0.125 | 0.25 | 0.375 | 0.5 samples |
|---|---|---|---|---|---|
| SER, plain FFT demod      | 0.0106 | 0.0197 | 0.1525 | 0.4899 | 0.6021 |
| SER, wrap-aware demod     | 0.0106 | 0.0097 | 0.0246 | 0.0459 | 0.0544 |

At a half-sample offset the wrap-aware demodulator reduces the SER about elevenfold
(0.6021 → 0.0544). The SER is still about 5× higher than with zero offset, because the
hypothesis templates are no longer orthogonal. This residual loss is not recovered here
(see Limitations).

**Synchronisation accuracy.** Random fractional delay, CFO up to ±N/8 bins, SNR at the
theoretical SER = 1e-2 point:

| SF | SNR [dB] | packets | synced with correct sync word | RMS timing error [samples] | RMS CFO error [bins] |
|---|---|---|---|---|---|
| 7  | −9  | 60 | 56 | 0.040 | 0.0358 |
| 9  | −14 | 60 | 59 | 0.037 | 0.0336 |
| 12 | −23 | 25 | 24 | 0.032 | 0.0323 |

![SER and PER vs SNR](docs/lora_performance.png)

## Tests and their independent references

| area | reference |
|---|---|
| chirp generation | symbol k equals the base chirp rolled by k; the Gram matrix of all 128 SF7 chirps is N·I; the continuous-time phase equals the discrete chirp at integer times |
| FFT demodulator | an O(N²) brute-force correlator against all N rolled chirps (no FFT) gives identical decisions under noise (SF7, SF8) |
| Gray mapping | reflect-and-prefix Gray code construction; ±1 symbol errors give exactly one bit error |
| CRC-16 | `binascii.crc_hqx(data, 0xFFFF)` |
| whitening | PN9 maximal-length properties (period 511, 256 ones) |
| Hamming | brute-force nearest-codeword decoding over all 2^n received words; minimum distances 3 and 4; all 28 double errors detected by (8,4) |
| interleaver + FEC | any single wrong payload symbol is corrected, for SF 7/9/12 and CR 4/7 and 4/8 |
| theory | M = 2 closed form ½·e^(−Es/2N0); binomial sum for M ≤ 16; pairwise lower bound and union upper bound for M up to 4096 |
| SER simulation | binomial 4σ agreement with theory at SER ≈ 0.2 and 0.02 for every SF 7–12 |
| uncoded PER | equals 1 − (1 − SER)^n_symbols with genie sync |
| synchronisation | injected fractional delay and CFO (including integer bins) recovered within 0.05 samples / 0.05 bins at 10 dB SNR for every SF; RMS error < 0.1 at SF7, −5 dB |
| detection | no detections in noise-only buffers |

### Deliberately injected bugs

`python tools/mutation_check.py` applies each bug, runs `pytest -x`, and restores the
file. All 6 were caught:

| injected bug | first failing test |
|---|---|
| noise standard deviation `sqrt(var)` instead of `sqrt(var/2)` per I/Q component | `test_ser.py::test_simulated_ser_matches_theory[7]` |
| CFO sign error in the up/down chirp solver | `test_sync.py::test_solve_offsets_inverts_tone_model` |
| Hamming syndrome table points at the wrong bit | `test_coding.py::test_hamming_decoder_equals_bruteforce_nearest_codeword[3]` |
| deinterleaver rotates the wrong way | `test_coding.py::test_interleaver_roundtrip_and_burst_spreading[7]` |
| Gray encoder shifts left instead of right | `test_coding.py::test_gray_matches_reflected_construction[1]` |
| theory noncentrality Es/N0 instead of 2·Es/N0 | `test_ser.py::test_simulated_ser_matches_theory[7]` |

## Layout

```
lora_css/chirp.py      chirp generation, modulation, (wrap-aware) FFT demodulation
lora_css/coding.py     Gray, CRC-16, PN9 whitening, Hamming(7,4)/(8,4), interleaver
lora_css/frame.py      frame format, payload encode/decode, analytic frame waveform
lora_css/channel.py    AWGN, CFO, phase
lora_css/receiver.py   preamble detection, timing/CFO estimation, packet receiver
lora_css/theory.py     exact noncoherent M-ary SER, bounds, uncoded PER
lora_css/sim.py        Monte Carlo SER and PER
scripts/demo.py        figure and result tables
tools/mutation_check.py bug-injection check
```

## Limitations

- **Not LoRa or LoRaWAN compatible.** This is a LoRa-like PHY simulation. There is no
  explicit header, low-data-rate optimisation, CR 4/5–4/6 or LoRaWAN MAC, and the bit
  ordering, whitening and sync word are not Semtech's.
- **Channel and receiver model.**
  - AWGN only: no fading, multipath, interference or collisions.
  - No sampling clock offset, so the CFO does not cause timing drift over a packet.
  - The receiver works at critical sampling (1 sample per chip) and has no front-end
    filter.
- **Residual loss at fractional timing offsets.** The wrap-aware demodulator recovers most
  of the loss, but at a 0.5-sample offset the SER is still about 5× that at zero offset
  (measured above). Oversampling with fine timing correction would be needed to remove it.
  The re-scoring only checks the 3 strongest bins ±2, so it is near-ML, not exact ML.
- **CFO range.** The estimator assumes |CFO| < N/4 bins, a quarter of the bandwidth.
  Beyond that the estimate aliases (there is a test for this).
- **Synchronisation losses.** Preamble detection and SFD selection are simple. Near
  sensitivity they lose a few packets that genie timing would decode (tables above), and
  the false-alarm rate was checked only on a limited number of noise-only buffers.
- **Theory covers SER only.** It is uncoded SER with ideal sync. There is no analytic
  reference for coded PER, which is only measured.
- **Statistics.** Monte Carlo results come from a few thousand symbols or a few hundred
  packets per point, so values below about 1e-3 are not resolved.
- **CI not run yet.** The CI workflow (`.github/workflows/ci.yml`) is written for
  ubuntu-latest but has not been run on GitHub.
