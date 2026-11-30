"""Monte Carlo simulations: symbol error rate and packet error rate vs SNR."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .channel import apply_cfo, awgn
from .chirp import demodulate, modulate, symbol_len
from .frame import LoraConfig, encode_payload, frame_length, frame_waveform, n_payload_symbols
from .receiver import receive


def simulate_ser(sf: int, snr_db: float, n_symbols: int, rng: np.random.Generator,
                 chunk: int = 256) -> tuple[int, int]:
    """Ideal-sync SER. Returns (errors, symbols)."""
    n = symbol_len(sf)
    errors = 0
    done = 0
    while done < n_symbols:
        m = min(chunk, n_symbols - done)
        tx = rng.integers(0, n, m)
        rx = awgn(modulate(tx, sf), snr_db, rng)
        errors += int(np.count_nonzero(demodulate(rx, sf) != tx))
        done += m
    return errors, n_symbols


@dataclass
class PacketStats:
    sent: int = 0
    ok: int = 0
    missed_sync: int = 0
    bad_payload: int = 0

    @property
    def per(self) -> float:
        return 1.0 - self.ok / self.sent if self.sent else float("nan")


def simulate_per(cfg: LoraConfig, snr_db: float, n_packets: int, rng: np.random.Generator,
                 payload_len: int = 16, max_cfo_bins: float = 0.0,
                 genie_sync: bool = False, fractional_delay: bool = True) -> PacketStats:
    """Packet error rate with random delay (fractional), CFO and phase.

    With ``genie_sync=True`` the receiver is handed the exact payload position
    and residual tone, isolating demodulation + FEC from synchronisation.
    With ``fractional_delay=False`` the frame start is an integer sample.
    """
    from .chirp import demodulate as demod
    from .frame import decode_payload

    n = cfg.n
    n_sym = n_payload_symbols(cfg, payload_len)
    stats = PacketStats()
    for _ in range(n_packets):
        payload = rng.integers(0, 256, payload_len, dtype=np.uint8).tobytes()
        syms = encode_payload(payload, cfg)
        delay = float(rng.uniform(n, 3 * n))
        if not fractional_delay:
            delay = float(np.round(delay))
        total = int(np.ceil(delay + frame_length(cfg, n_sym))) + 2 * n
        cfo = float(rng.uniform(-max_cfo_bins, max_cfo_bins)) if max_cfo_bins else 0.0
        x = frame_waveform(cfg, syms, total, delay)
        x = apply_cfo(x, cfo, n, phase=float(rng.uniform(0, 2 * np.pi)))
        rx = awgn(x, snr_db, rng)
        stats.sent += 1
        if genie_sync:
            p_int = int(round(delay))
            s0 = p_int + cfg.payload_offset
            frac = delay - p_int
            res = decode_payload(demod(rx[s0:s0 + n_sym * n], cfg.sf, cfo - frac, frac),
                                 payload_len, cfg)
        else:
            res, _ = receive(rx, cfg, payload_len)
            if res is None:
                stats.missed_sync += 1
                continue
        if res.crc_ok and res.payload == payload:
            stats.ok += 1
        else:
            stats.bad_payload += 1
    return stats
