"""Comprehensive pattern and anomaly scan on Singapore Toto PastData.xlsx."""

from __future__ import annotations

from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from diagnostics import load_toto_data


def main() -> None:
    df, _ = load_toto_data("PastData.xlsx")
    n = len(df)
    main = df[["n1", "n2", "n3", "n4", "n5", "n6"]].to_numpy()
    add = df["add"].to_numpy()
    all7 = np.column_stack([main, add])

    bin_main = np.zeros((n, 49), dtype=np.int16)
    bin_main[np.arange(n)[:, None], main - 1] = 1
    bin_add = np.zeros((n, 49), dtype=np.int16)
    bin_add[np.arange(n), add - 1] = 1
    bin_all7 = bin_main + bin_add

    print("=== 1. INDIVIDUAL BALLS: EXTREME Z-SCORES & MAIN-VS-ADD CONTRAST ===")
    c_main = bin_main.sum(axis=0)
    c_add = bin_add.sum(axis=0)
    c_all7 = bin_all7.sum(axis=0)
    e_m, sd_m = n * 6 / 49, np.sqrt(n * (6 / 49) * (43 / 49))
    e_a, sd_a = n * 1 / 49, np.sqrt(n * (1 / 49) * (48 / 49))
    e_7, sd_7 = n * 7 / 49, np.sqrt(n * (7 / 49) * (42 / 49))

    z_m = (c_main - e_m) / sd_m
    z_a = (c_add - e_a) / sd_a
    z_7 = (c_all7 - e_7) / sd_7

    print("Balls with |z| >= 1.8 in Main 6:")
    for b in np.where(np.abs(z_m) >= 1.8)[0]:
        print(f"  Ball {b+1:2d}: main={c_main[b]:3d} (z={z_m[b]:+.2f}), add={c_add[b]:2d} (z={z_a[b]:+.2f}), all7={c_all7[b]:3d} (z={z_7[b]:+.2f})")

    print("Balls with |z| >= 1.8 in Additional:")
    for b in np.where(np.abs(z_a) >= 1.8)[0]:
        print(f"  Ball {b+1:2d}: add={c_add[b]:2d} (z={z_a[b]:+.2f}), main={c_main[b]:3d} (z={z_m[b]:+.2f}), all7={c_all7[b]:3d} (z={z_7[b]:+.2f})")

    # Check Ball 45 across halves and 4 quartiles
    q_splits = np.array_split(bin_main, 4, axis=0)
    q_splits7 = np.array_split(bin_all7, 4, axis=0)
    print("\nBall 45 across 4 chronological quartiles (expected main ~38.3, all7 ~44.6 per quartile):")
    for idx, (qm, q7) in enumerate(zip(q_splits, q_splits7), 1):
        print(f"  Q{idx} (n={len(qm)}): main={qm[:, 44].sum():2d}, all7={q7[:, 44].sum():2d}")

    print("Ball 15 across 4 chronological quartiles:")
    for idx, (qm, q7) in enumerate(zip(q_splits, q_splits7), 1):
        print(f"  Q{idx} (n={len(qm)}): main={qm[:, 14].sum():2d}, all7={q7[:, 14].sum():2d}")

    print("\n=== 2. DECADES, LAST DIGITS, AND 7x7 SLIP GRID ===")
    decades = [(1, 9), (10, 19), (20, 29), (30, 39), (40, 49)]
    obs_dec = [int(np.sum((main >= lo) & (main <= hi))) for lo, hi in decades]
    exp_dec = [n * 6 * (hi - lo + 1) / 49 for lo, hi in decades]
    chi2_dec, p_dec = stats.chisquare(obs_dec, exp_dec)
    print(f"Decades (main 6): chi2={chi2_dec:.2f}, p={p_dec:.4f}")
    for (lo, hi), o, e in zip(decades, obs_dec, exp_dec):
        print(f"  {lo:2d}-{hi:2d}: obs={o:4d}, exp={e:6.1f} (diff={o-e:+.1f})")

    last_digits = np.bincount((main % 10).ravel(), minlength=10)
    # Digit 0 has 4 numbers (10,20,30,40), digits 1..9 have 5 numbers each
    exp_ld = np.array([4 if d == 0 else 5 for d in range(10)]) * (n * 6 / 49)
    chi2_ld, p_ld = stats.chisquare(last_digits, exp_ld)
    print(f"Last digits 0-9: chi2={chi2_ld:.2f}, p={p_ld:.4f}")
    print("  obs vs exp:", [(d, int(last_digits[d]), round(exp_ld[d], 1)) for d in range(10)])

    # 7x7 grid: row = (num-1)//7, col = (num-1)%7
    rows_g = np.bincount(((main - 1) // 7).ravel(), minlength=7)
    cols_g = np.bincount(((main - 1) % 7).ravel(), minlength=7)
    exp_g = np.full(7, n * 6 / 7)
    print(f"7x7 slip rows: chi2={stats.chisquare(rows_g, exp_g)[0]:.2f}, p={stats.chisquare(rows_g, exp_g)[1]:.4f}, counts={rows_g.tolist()}")
    print(f"7x7 slip cols: chi2={stats.chisquare(cols_g, exp_g)[0]:.2f}, p={stats.chisquare(cols_g, exp_g)[1]:.4f}, counts={cols_g.tolist()}")

    print("\n=== 3. ORDER STATISTICS, SPANS, AND ADJACENT GAPS (CONSECUTIVE DEEP DIVE) ===")
    for pos in range(6):
        obs_m = main[:, pos].mean()
        exp_m = 50 * (pos + 1) / 7
        print(f"  Pos #{pos+1}: obs mean={obs_m:5.2f} (exp {exp_m:5.2f}), min={main[:,pos].min()}, max={main[:,pos].max()}")
    spans = main[:, 5] - main[:, 0]
    print(f"  Span (#6-#1): obs mean={spans.mean():.2f} (exp {50*5/7:.2f}), min={spans.min()}, max={spans.max()}")

    # Check distribution of gaps d = 1..10 between ANY pair in the same draw
    print("Within-draw pairwise differences |a - b| = d (for d=1..10):")
    for d in range(1, 11):
        # Number of pairs with |a-b| = d in 1..49 is (49 - d)
        count_d = 0
        for row in main:
            # fast check using sorted row
            s = set(row)
            count_d += sum(1 for x in row if (x + d) in s)
        exp_d = n * (49 - d) * (6 * 5) / (49 * 48)
        # Approx variance via binomial/normal per draw
        per_draw = np.array([sum(1 for x in row if (x + d) in set(row)) for row in main])
        se = per_draw.std(ddof=1) / np.sqrt(n)
        z = (per_draw.mean() - exp_d / n) / se
        p = 2 * stats.norm.sf(abs(z))
        print(f"  diff={d:2d}: total={count_d:4d} (exp {exp_d:6.1f}), mean/draw={per_draw.mean():.4f} (exp {exp_d/n:.4f}), z={z:+.2f}, p={p:.4f}")

    # Consecutive pairs across 4 quartiles (to see if z=-1.93 is consistent or localized)
    consec_per_draw = np.sum(np.diff(main, axis=1) == 1, axis=1)
    print("Consecutive pairs (diff=1) across 4 chronological quartiles (exp=0.6122/draw):")
    for idx, q in enumerate(np.array_split(consec_per_draw, 4), 1):
        print(f"  Q{idx}: mean={q.mean():.4f} (n={len(q)})")
    # Consecutive triples (e.g., 10,11,12)
    triples_consec = sum(
        1
        for row in main
        for i in range(4)
        if row[i + 1] == row[i] + 1 and row[i + 2] == row[i] + 2
    )
    exp_triples_consec = n * 47 * (6 * 5 * 4) / (49 * 48 * 47)
    print(f"Consecutive triples (e.g. a,a+1,a+2): obs={triples_consec}, exp={exp_triples_consec:.1f}")

    # Also check consecutive pairs when including Additional ball (all 7 sorted)
    all7_sorted = np.sort(all7, axis=1)
    consec7 = np.sum(np.diff(all7_sorted, axis=1) == 1, axis=1)
    exp_consec7 = 7 * 6 / 49  # 48 * 7*6/(49*48) = 42/49 = 0.8571
    z_c7 = (consec7.mean() - exp_consec7) / (consec7.std(ddof=1) / np.sqrt(n))
    print(f"Consecutive pairs in ALL 7 balls: obs={consec7.mean():.4f} (exp {exp_consec7:.4f}), z={z_c7:+.2f}, p={2*stats.norm.sf(abs(z_c7)):.4f}")

    print("\n=== 4. TRIPLETS, HISTORICAL OVERLAPS & MAIN-ADD COUPLING ===")
    trip_counter = Counter()
    for row in main:
        for t in combinations(row, 3):
            trip_counter[t] += 1
    exp_trip = n * (6 * 5 * 4) / (49 * 48 * 47)
    print(f"Triplets (18,424 total, exp={exp_trip:.3f} each): top 5 = {trip_counter.most_common(5)}")

    # Pairwise overlap between ALL historical draw pairs (n*(n-1)/2 = 780,625 pairs)
    ov_mat = bin_main @ bin_main.T
    iu, ju = np.triu_indices(n, k=1)
    ov_vals = ov_mat[iu, ju]
    ov_counts = np.bincount(ov_vals, minlength=7)
    total_draw_pairs = len(ov_vals)
    exp_ov = stats.hypergeom.pmf(np.arange(7), 49, 6, 6) * total_draw_pairs
    print(f"All-pairs historical draw overlap (total {total_draw_pairs:,} pairs):")
    for m_cnt in range(7):
        print(f"  {m_cnt} matches: obs={ov_counts[m_cnt]:7d}, exp={exp_ov[m_cnt]:10.2f}")
    if ov_counts[5] > 0 or ov_counts[6] > 0:
        high_idx = np.where(ov_vals >= 5)[0]
        for idx in high_idx:
            i, j = iu[idx], ju[idx]
            print(
                f"  High match ({ov_vals[idx]}): Draw {df.iloc[i]['draw']} ({df.iloc[i]['date'].strftime('%Y-%m-%d')}) {main[i].tolist()}"
                f"  vs  Draw {df.iloc[j]['draw']} ({df.iloc[j]['date'].strftime('%Y-%m-%d')}) {main[j].tolist()}"
            )

    # Additional -> next draw Main, and Main -> next draw Additional
    add_to_next_main = np.sum(bin_add[:-1] * bin_main[1:])
    exp_a2m = (n - 1) * 6 / 49
    sd_a2m = np.sqrt((n - 1) * (6 / 49) * (43 / 49))
    z_a2m = (add_to_next_main - exp_a2m) / sd_a2m

    main_to_next_add = np.sum(bin_main[:-1] * bin_add[1:])
    z_m2a = (main_to_next_add - exp_a2m) / sd_a2m

    add_to_next_add = np.sum(bin_add[:-1] * bin_add[1:])
    exp_a2a = (n - 1) * 1 / 49
    z_a2a = (add_to_next_add - exp_a2a) / np.sqrt((n - 1) * (1 / 49) * (48 / 49))

    print(f"Cross-draw transitions (n={n-1}):")
    print(f"  Add(t) in Main(t+1): obs={add_to_next_main} (exp {exp_a2m:.1f}), z={z_a2m:+.2f}, p={2*stats.norm.sf(abs(z_a2m)):.4f}")
    print(f"  Add(t+1) in Main(t): obs={main_to_next_add} (exp {exp_a2m:.1f}), z={z_m2a:+.2f}, p={2*stats.norm.sf(abs(z_m2a)):.4f}")
    print(f"  Add(t) == Add(t+1):  obs={add_to_next_add} (exp {exp_a2a:.1f}), z={z_a2a:+.2f}, p={2*stats.norm.sf(abs(z_a2a)):.4f}")

    print("\n=== 5. STREAKS, DROUGHTS & RECENT 100-DRAW WINDOW ===")
    max_streak_ball, max_streak_len = 0, 0
    max_drought_ball, max_drought_len = 0, 0
    current_droughts = []
    for b in range(49):
        col = bin_main[:, b]
        # streaks of 1s
        cur = 0
        for v in col:
            if v == 1:
                cur += 1
                if cur > max_streak_len:
                    max_streak_len, max_streak_ball = cur, b + 1
            else:
                cur = 0
        # droughts of 0s
        cur0 = 0
        for v in col:
            if v == 0:
                cur0 += 1
                if cur0 > max_drought_len:
                    max_drought_len, max_drought_ball = cur0, b + 1
            else:
                cur0 = 0
        # current drought at end of dataset
        last_idx = np.where(col == 1)[0][-1]
        current_droughts.append((b + 1, int(n - 1 - last_idx)))

    print(f"Longest consecutive-draw streak (main 6): Ball {max_streak_ball} appeared {max_streak_len} draws in a row")
    print(f"Longest drought (main 6): Ball {max_drought_ball} absent for {max_drought_len} consecutive draws")
    current_droughts.sort(key=lambda x: x[1], reverse=True)
    print(f"Longest CURRENT droughts as of {df['date'].iloc[-1].strftime('%Y-%m-%d')}: {current_droughts[:5]}")

    # Last 100 draws hot/cold
    c100 = bin_main[-100:].sum(axis=0)
    e100 = 100 * 6 / 49
    sd100 = np.sqrt(100 * (6 / 49) * (43 / 49))
    z100 = (c100 - e100) / sd100
    ord100 = np.argsort(c100)
    print(f"Last 100 draws (exp={e100:.1f}):")
    print(f"  Hottest: {[(int(i+1), int(c100[i]), round(float(z100[i]), 2)) for i in ord100[-5:][::-1]]}")
    print(f"  Coldest: {[(int(i+1), int(c100[i]), round(float(z100[i]), 2)) for i in ord100[:5]]}")

    print("\n=== 6. YEARLY DRIFT & DAY-OF-WEEK (INCLUDING FRIDAY SPECIALS) ===")
    df["year"] = df["date"].dt.year
    df["sum6"] = main.sum(axis=1)
    df["consec"] = consec_per_draw
    yr_stats = df.groupby("year").agg(
        draws=("draw", "count"),
        mean_sum=("sum6", "mean"),
        mean_consec=("consec", "mean"),
    )
    print("Yearly summary:")
    print(yr_stats.to_string())

    df["dow"] = df["date"].dt.day_name()
    dow_stats = df.groupby("dow").agg(
        draws=("draw", "count"),
        mean_sum=("sum6", "mean"),
        mean_consec=("consec", "mean"),
    )
    print("\nDay-of-week summary:")
    print(dow_stats.to_string())

    # Rolling 100-draw chi2 scan for localized non-uniformity
    fpc = 48 / 43
    max_q_win = (0.0, -1)
    for start in range(0, n - 100 + 1, 25):
        cw = bin_main[start : start + 100].sum(axis=0)
        qw = float(np.sum((cw - e100) ** 2 / e100) * fpc)
        if qw > max_q_win[0]:
            max_q_win = (qw, start)
    s_idx = max_q_win[1]
    p_win = stats.chi2.sf(max_q_win[0], df=48)
    print(
        f"\nPeak 100-draw rolling window FPC-Q: Q={max_q_win[0]:.2f} (p_unadj={p_win:.4f}) "
        f"at draws {df.iloc[s_idx]['draw']}..{df.iloc[s_idx+99]['draw']} "
        f"({df.iloc[s_idx]['date'].strftime('%Y-%m-%d')} to {df.iloc[s_idx+99]['date'].strftime('%Y-%m-%d')})"
    )


if __name__ == "__main__":
    main()
