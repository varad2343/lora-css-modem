"""Generate the performance figure and result tables in docs/.

    python scripts/demo.py            # full run (a few minutes)
    python scripts/demo.py --quick    # fewer trials, for a smoke test

Outputs docs/lora_performance.png and docs/results.md.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lora_css import theory  # noqa: E402
from lora_css.channel import apply_cfo, awgn  # noqa: E402
from lora_css.chirp import demodulate  # noqa: E402
from lora_css.frame import LoraConfig, encode_payload, frame_length, frame_waveform  # noqa: E402
from lora_css.receiver import synchronize  # noqa: E402
from lora_css.sim import simulate_per, simulate_ser  # noqa: E402

DOCS = ROOT / "docs"


def snr_at(target, snrs, rates):
    """Interpolate the SNR where a measured curve crosses ``target`` (log domain)."""
    r = np.log10(np.maximum(rates, 1e-12))
    for i in range(len(snrs) - 1):
        if rates[i] >= target > rates[i + 1] and rates[i + 1] > 0:
            f = (r[i] - np.log10(target)) / (r[i] - r[i + 1])
            return snrs[i] + f * (snrs[i + 1] - snrs[i])
    return float("nan")


def ser_sweep(quick):
    out = {}
    for sf in range(7, 13):
        n_sym = (2000 if quick else 20000) if sf <= 10 else (1000 if quick else 6000)
        start = np.floor(theory.snr_for_ser(sf, 0.5))
        snrs = np.arange(start, start + 7.0, 1.0)
        rng = np.random.default_rng(sf)
        sim = []
        for s in snrs:
            e, n = simulate_ser(sf, s, n_sym, rng)
            sim.append(e / n)
        out[sf] = (snrs, np.array(sim), n_sym)
    return out


def per_sweep(quick):
    n_pk = 60 if quick else 300
    curves = {}
    for sf, snrs in ((7, np.arange(-11.0, -4.0, 1.0)), (9, np.arange(-16.0, -9.0, 1.0))):
        for cr in (0, 4):
            cfg = LoraConfig(sf=sf, cr=cr)
            for genie in (False, True):
                rng = np.random.default_rng(100 * sf + 10 * cr + genie)
                per = [simulate_per(cfg, s, n_pk, rng, payload_len=16,
                                    max_cfo_bins=cfg.n / 8, genie_sync=genie).per for s in snrs]
                curves[(sf, cr, genie)] = (snrs, np.array(per))
    return curves, n_pk


def frac_delay_table(quick):
    sf, n_sym = 7, (3000 if quick else 20000)
    cfg = LoraConfig(sf=sf)
    snr = theory.snr_for_ser(sf, 0.01)
    rows = []
    for frac in (0.0, 0.125, 0.25, 0.375, 0.5):
        rng = np.random.default_rng(int(frac * 1000) + 1)
        syms = rng.integers(0, cfg.n, n_sym)
        delay = 300.0 + frac
        x = awgn(frame_waveform(cfg, syms, None, delay), snr, rng)
        p = int(np.floor(delay))
        seg = x[p + cfg.payload_offset:p + cfg.payload_offset + n_sym * cfg.n]
        plain = np.mean(demodulate(seg, sf, -frac) != syms)
        aware = np.mean(demodulate(seg, sf, -frac, frac) != syms) if frac else plain
        rows.append((frac, plain, aware))
    return snr, n_sym, rows


def sync_table(quick):
    rows = []
    for sf in (7, 9, 12):
        cfg = LoraConfig(sf=sf)
        n_pk = (15 if quick else 60) if sf < 12 else (8 if quick else 25)
        snr = round(theory.snr_for_ser(sf, 0.01))
        rng = np.random.default_rng(500 + sf)
        t_err, f_err, found = [], [], 0
        for _ in range(n_pk):
            syms = encode_payload(bytes(16), cfg)
            delay = rng.uniform(cfg.n, 3 * cfg.n)
            cfo = rng.uniform(-cfg.n / 8, cfg.n / 8)
            total = int(np.ceil(delay + frame_length(cfg, syms.size))) + 2 * cfg.n
            x = apply_cfo(frame_waveform(cfg, syms, total, delay), cfo, cfg.n,
                          phase=rng.uniform(0, 2 * np.pi))
            sync = synchronize(awgn(x, snr, rng), cfg)
            if sync is not None and sync.sync_word_ok and abs(sync.frame_start - delay) < cfg.n / 2:
                found += 1
                t_err.append(sync.frame_start - delay)
                f_err.append(sync.cfo_bins - cfo)
        rows.append((sf, snr, n_pk, found, float(np.sqrt(np.mean(np.square(t_err)))),
                     float(np.sqrt(np.mean(np.square(f_err))))))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    DOCS.mkdir(exist_ok=True)
    t0 = time.time()

    ser = ser_sweep(args.quick)
    per, n_pk = per_sweep(args.quick)
    fd_snr, fd_n, fd_rows = frac_delay_table(args.quick)
    sync_rows = sync_table(args.quick)

    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
    colors = plt.cm.viridis(np.linspace(0, 0.9, 6))
    for c, sf in zip(colors, range(7, 13)):
        snrs, sim, _ = ser[sf]
        fine = np.linspace(snrs[0] - 1, snrs[-1] + 1, 60)
        ax[0].semilogy(fine, [theory.ser_lora(sf, s) for s in fine], color=c, lw=1.4)
        ax[0].semilogy(snrs, np.where(sim > 0, sim, np.nan), "o", color=c, ms=5, label=f"SF{sf}")
    ax[0].set(xlabel="SNR in bandwidth B [dB]", ylabel="symbol error rate", ylim=(1e-4, 1),
              title="SER, AWGN, ideal sync: markers = simulation, lines = theory")
    ax[0].grid(True, which="both", alpha=0.3)
    ax[0].legend(ncol=2, fontsize=9)

    styles = {(0, False): ("C0", "-", "uncoded, real sync"), (0, True): ("C0", "--", "uncoded, genie sync"),
              (4, False): ("C3", "-", "CR 4/8, real sync"), (4, True): ("C3", "--", "CR 4/8, genie sync")}
    for (sf, cr, genie), (snrs, p) in per.items():
        col, ls, lab = styles[(cr, genie)]
        marker = "o" if sf == 7 else "s"
        ax[1].semilogy(snrs, np.where(p > 0, p, np.nan), ls, color=col, marker=marker, ms=4,
                       label=f"SF{sf} {lab}")
    ax[1].set(xlabel="SNR in bandwidth B [dB]", ylabel="packet error rate", ylim=(1e-3, 1.05),
              title=f"PER, 16-byte payload + CRC, {n_pk} packets/point,\nrandom delay and CFO up to N/8 bins")
    ax[1].grid(True, which="both", alpha=0.3)
    ax[1].legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(DOCS / "lora_performance.png", dpi=130)

    lines = ["# Measured results", "",
             f"Generated by `python scripts/demo.py{' --quick' if args.quick else ''}` "
             f"in {time.time() - t0:.0f} s.", "",
             "## SER: simulation vs theory (ideal sync, AWGN)", "",
             "| SF | symbols/point | SNR for SER=1e-2, theory [dB] | SNR for SER=1e-2, simulated [dB] |",
             "|---|---|---|---|"]
    req_sim = []
    for sf in range(7, 13):
        snrs, sim, n_sym = ser[sf]
        s_sim = snr_at(1e-2, snrs, sim)
        req_sim.append(s_sim)
        lines.append(f"| {sf} | {n_sym} | {theory.snr_for_ser(sf, 1e-2):.2f} | {s_sim:.2f} |")
    steps = -np.diff(req_sim)
    lines += ["", "Simulated SNR gain per SF step at SER=1e-2: "
              + ", ".join(f"{s:.2f}" for s in steps) + " dB.", "",
              "Largest |simulated - theory| / theory over all SER points with >= 50 errors: "]
    worst = 0.0
    for sf in range(7, 13):
        snrs, sim, n_sym = ser[sf]
        for s, p in zip(snrs, sim):
            if p * n_sym >= 50:
                th = theory.ser_lora(sf, s)
                worst = max(worst, abs(p - th) / th)
    lines[-1] += f"{100 * worst:.1f} %."
    lines.append("")
    lines += ["## PER vs SNR", "", "| SF | CR | sync | " + " | ".join(
        f"{s:.0f} dB" for s in per[(7, 0, False)][0]) + " |", "|---|---|---|" + "---|" * 7]
    for sf in (7, 9):
        snrs = per[(sf, 0, False)][0]
        if sf == 9:
            lines += ["", "| SF | CR | sync | " + " | ".join(f"{s:.0f} dB" for s in snrs) + " |",
                      "|---|---|---|" + "---|" * 7]
        for cr in (0, 4):
            for genie in (False, True):
                p = per[(sf, cr, genie)][1]
                lines.append(f"| {sf} | {'4/8' if cr else 'none'} | {'genie' if genie else 'real'} | "
                             + " | ".join(f"{v:.3f}" for v in p) + " |")
    lines += ["", f"## Sub-sample timing offset (SF7, SNR {fd_snr:.2f} dB, {fd_n} symbols)", "",
              "| fractional delay [samples] | SER plain FFT demod | SER wrap-aware demod |",
              "|---|---|---|"]
    for frac, plain, aware in fd_rows:
        lines.append(f"| {frac:.3f} | {plain:.4f} | {aware:.4f} |")
    lines += ["", "## Synchronisation accuracy (random fractional delay, CFO up to N/8 bins)", "",
              "| SF | SNR [dB] | packets | synced (sync word ok) | RMS timing error [samples] | "
              "RMS CFO error [bins] |", "|---|---|---|---|---|---|"]
    for sf, snr, n_pk2, found, te, fe in sync_rows:
        lines.append(f"| {sf} | {snr} | {n_pk2} | {found} | {te:.3f} | {fe:.4f} |")
    (DOCS / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
