"""Rebuild all 3 Singapore Toto prediction dashboards from the latest PastData.xlsx on disk.

Usage:
    python update_all.py
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from diagnostics import load_toto_data


SCRIPTS = [
    ("Model 1 (Random EV & Wheel)", "model1_random_ev.py", "model1_random_ev.html"),
    ("Model 2A (Non-Random Hit-Rate)", "model2a_nonrandom_hitrate.py", "model2a_nonrandom_hitrate.html"),
    ("Model 2B (Non-Random EV Arbitrage)", "model2b_nonrandom_arbitrage.py", "model2b_nonrandom_arbitrage.html"),
]


def main() -> int:
    root = Path(__file__).resolve().parent
    df, meta = load_toto_data(str(root / "PastData.xlsx"))
    last = df.iloc[-1]
    print("=" * 72)
    print(
        f"PastData.xlsx: {meta['n_draws']:,} draws "
        f"(#{meta['draw_min']} {meta['date_min']} -> #{meta['draw_max']} {meta['date_max']})"
    )
    print(
        f"Latest Draw #{int(last['draw'])}: "
        f"[{int(last['n1'])}, {int(last['n2'])}, {int(last['n3'])}, "
        f"{int(last['n4'])}, {int(last['n5'])}, {int(last['n6'])}] + {int(last['add'])}"
    )
    print("=" * 72)

    t0_all = time.perf_counter()
    for label, script_name, html_name in SCRIPTS:
        t0 = time.perf_counter()
        print(f"\n>>> Running {label} ({script_name})...")
        proc = subprocess.run([sys.executable, str(root / script_name)], cwd=str(root))
        dt = time.perf_counter() - t0
        if proc.returncode != 0:
            print(f"[ERROR] {script_name} exited with code {proc.returncode}")
            return proc.returncode
        html_path = root / html_name
        size_kb = html_path.stat().st_size / 1024 if html_path.exists() else 0.0
        print(f"[OK] Updated {html_name} ({size_kb:.1f} KB) in {dt:.1f}s")

    total = time.perf_counter() - t0_all
    print("\n" + "=" * 72)
    print(f"All 3 dashboards rebuilt successfully in {total:.1f}s.")
    print("Tip: You can also load an updated PastData.xlsx or add a new draw directly inside any HTML!")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
