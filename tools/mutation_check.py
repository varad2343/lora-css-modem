"""Inject deliberate bugs one at a time and confirm the test suite fails.

Usage:  python tools/mutation_check.py

Each mutation replaces one exact source fragment, runs ``pytest -x``, records
which test failed first, and restores the original file (also on error).
Not collected by pytest (lives outside tests/).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MUTATIONS = [
    ("noise variance not split between I and Q (3 dB too much noise)",
     "lora_css/channel.py", "np.sqrt(var / 2.0)", "np.sqrt(var)"),
    ("CFO sign error in up/down chirp offset solver",
     "lora_css/receiver.py", "f = _wrap(k_up - d, n)", "f = _wrap(k_up + d, n)"),
    ("Hamming syndrome table points at the wrong bit",
     "lora_css/coding.py", "_SYN_TO_POS[_s] = _pos", "_SYN_TO_POS[_s] = (_pos + 1) % 7"),
    ("deinterleaver rotates the wrong way",
     "lora_css/coding.py", "c[(i + j) % sf, j] = s[j, i]", "c[(i - j) % sf, j] = s[j, i]"),
    ("Gray encoder shifts left instead of right",
     "lora_css/coding.py", "return x ^ (x >> 1)", "return x ^ (x << 1)"),
    ("theory uses Es/N0 instead of 2 Es/N0 as noncentrality",
     "lora_css/theory.py", "lam = 2.0 * esn0", "lam = esn0"),
]


def run_pytest() -> tuple[bool, str]:
    proc = subprocess.run([sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider"],
                          cwd=ROOT, capture_output=True, text=True)
    failed = [ln for ln in proc.stdout.splitlines() if ln.startswith("FAILED")]
    return proc.returncode == 0, failed[0] if failed else proc.stdout.strip().splitlines()[-1]


def main() -> int:
    caught = 0
    for desc, rel, old, new in MUTATIONS:
        path = ROOT / rel
        original = path.read_bytes()
        text = original.decode("utf-8")
        if text.count(old) != 1:
            print(f"[skip] {desc}: fragment not found exactly once in {rel}")
            continue
        try:
            path.write_bytes(text.replace(old, new).encode("utf-8"))
            passed, info = run_pytest()
        finally:
            path.write_bytes(original)
        status = "SURVIVED" if passed else "caught"
        caught += not passed
        print(f"[{status}] {desc}\n          {info}")
    print(f"{caught}/{len(MUTATIONS)} mutations caught")
    return 0 if caught == len(MUTATIONS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
