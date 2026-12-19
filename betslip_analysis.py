"""Cross-check PastData.xlsx winning numbers and anomalies against the 9x6 asymmetric Singapore Toto bet slip."""

from __future__ import annotations

import numpy as np
from scipy import stats

from diagnostics import load_toto_data


def coords_9x6(num: int) -> tuple[int, int]:
    """Return (row, col) 0-indexed on the 9-column x 6-row Singapore Toto bet slip."""
    return (num - 1) // 9, (num - 1) % 9


def pair_family_test(main: np.ndarray, pair_set: set[tuple[int, int]], label: str) -> dict:
    """Test how often pairs in pair_set co-occur in the 6 main balls vs exact expectation."""
    n = len(main)
    N, k = 49, 6
    per_draw = np.empty(n, dtype=int)
    for idx, row in enumerate(main):
        cnt = 0
        for i in range(k):
            a = int(row[i])
            for j in range(i + 1, k):
                if (a, int(row[j])) in pair_set:
                    cnt += 1
        per_draw[idx] = cnt

    m = len(pair_set)
    exp_per_draw = m * (k * (k - 1)) / (N * (N - 1))
    obs_mean = float(per_draw.mean())
    se = float(per_draw.std(ddof=1) / np.sqrt(n))
    z = (obs_mean - exp_per_draw) / se if se > 0 else 0.0
    p = float(2 * stats.norm.sf(abs(z)))
    return {
        "label": label,
        "n_pairs_in_family": m,
        "obs_total": int(per_draw.sum()),
        "exp_total": exp_per_draw * n,
        "obs_mean": obs_mean,
        "exp_mean": exp_per_draw,
        "z": z,
        "p": p,
        "per_draw": per_draw,
    }


def main() -> None:
    df, _ = load_toto_data("PastData.xlsx")
    n = len(df)
    main = df[["n1", "n2", "n3", "n4", "n5", "n6"]].to_numpy()
    add = df["add"].to_numpy()
    all7 = np.column_stack([main, add])

    bin_main = np.zeros((n, 49), dtype=np.int16)
    bin_main[np.arange(n)[:, None], main - 1] = 1
    bin_all7 = bin_main.copy()
    bin_all7[np.arange(n), add - 1] = 1

    c_main = bin_main.sum(axis=0)
    c_all7 = bin_all7.sum(axis=0)
    e_m = n * 6 / 49
    sd_m = np.sqrt(n * (6 / 49) * (43 / 49))
    z_m = (c_main - e_m) / sd_m

    print("=" * 76)
    print("1. EXACT 9x6 BET SLIP HEATMAP (MAIN 6 COUNTS & Z-SCORES)")
    print("=" * 76)
    for r in range(6):
        row_str = []
        for c in range(9):
            num = r * 9 + c + 1
            if num <= 49:
                row_str.append(f"{num:2d}:{c_main[num-1]:3d}({z_m[num-1]:+.1f})")
            else:
                row_str.append("   [QP/VOID] ")
        print(f"Row {r+1}: " + " ".join(row_str))

    print("\n" + "=" * 76)
    print("2. ROWS (1-6) & COLUMNS (1-9) ON THE ASYMMETRIC 9x6 GRID (MAIN 6)")
    print("=" * 76)
    fpc = 48 / 43

    row_sizes = [9, 9, 9, 9, 9, 4]
    row_obs = []
    row_exp = []
    for r in range(6):
        nums = [r * 9 + c + 1 for c in range(row_sizes[r])]
        obs = int(sum(c_main[x - 1] for x in nums))
        exp = n * 6 * len(nums) / 49
        row_obs.append(obs)
        row_exp.append(exp)
        # Exact variance of count of balls in subset of size S per draw is Hypergeom(49, S, 6)
        S = len(nums)
        var_draw = 6 * (S / 49) * ((49 - S) / 49) * ((49 - 6) / 48)
        z_r = (obs - exp) / np.sqrt(n * var_draw)
        print(f"  Row {r+1} ({nums[0]:2d}-{nums[-1]:2d}, size {S}): obs={obs:4d}, exp={exp:6.1f}, diff={obs-exp:+6.1f}, z={z_r:+.2f}, p={2*stats.norm.sf(abs(z_r)):.4f}")
    q_rows = float(np.sum((np.array(row_obs) - np.array(row_exp)) ** 2 / np.array(row_exp)) * fpc)
    print(f"  Overall Row homogeneity (FPC-Q, df=5): Q={q_rows:.2f}, p={stats.chi2.sf(q_rows, df=5):.4f}")

    # Also check Row 6 stub (46-49) in ALL 7 balls!
    stub_nums = [46, 47, 48, 49]
    stub_all7 = int(sum(c_all7[x - 1] for x in stub_nums))
    stub_exp7 = n * 7 * 4 / 49
    var_stub7 = 7 * (4 / 49) * (45 / 49) * (42 / 48)
    z_stub7 = (stub_all7 - stub_exp7) / np.sqrt(n * var_stub7)
    print(f"  [Row 6 stub 46-49 in ALL 7]: obs={stub_all7}, exp={stub_exp7:.1f}, z={z_stub7:+.2f}, p={2*stats.norm.sf(abs(z_stub7)):.4f}")
    for x in stub_nums:
        print(f"    Ball {x}: main={c_main[x-1]} (z={z_m[x-1]:+.2f}), all7={c_all7[x-1]} (exp {n*7/49:.1f})")

    print()
    col_obs = []
    col_exp = []
    for c in range(9):
        nums = [r * 9 + c + 1 for r in range(6) if r * 9 + c + 1 <= 49]
        S = len(nums)
        obs = int(sum(c_main[x - 1] for x in nums))
        exp = n * 6 * S / 49
        col_obs.append(obs)
        col_exp.append(exp)
        var_draw = 6 * (S / 49) * ((49 - S) / 49) * (43 / 48)
        z_c = (obs - exp) / np.sqrt(n * var_draw)
        print(f"  Col {c+1} (size {S}, {nums}): obs={obs:4d}, exp={exp:6.1f}, diff={obs-exp:+6.1f}, z={z_c:+.2f}, p={2*stats.norm.sf(abs(z_c)):.4f}")
    q_cols = float(np.sum((np.array(col_obs) - np.array(col_exp)) ** 2 / np.array(col_exp)) * fpc)
    print(f"  Overall Col homogeneity (FPC-Q, df=8): Q={q_cols:.2f}, p={stats.chi2.sf(q_cols, df=8):.4f}")

    print("\n" + "=" * 76)
    print("3. ASYMMETRIC SLIP ZONES (LEFT 6x4 vs RIGHT 5x5, BORDER vs INTERIOR, CORNERS)")
    print("=" * 76)
    # Define geometric zones on the L-shaped 9x6 slip
    left_6x4 = {x for x in range(1, 50) if (x - 1) % 9 < 4}        # 24 numbers (cols 1-4)
    right_5x5 = {x for x in range(1, 50) if (x - 1) % 9 >= 4}      # 25 numbers (cols 5-9)
    # Border of the L-shaped polygon:
    # row==0 or col==0 or col==8 or (row==5) or (row==4 and col>=4)
    border = set()
    for x in range(1, 50):
        r, c = coords_9x6(x)
        if r == 0 or c == 0 or c == 8 or r == 5 or (r == 4 and c >= 4):
            border.add(x)
    interior = set(range(1, 50)) - border
    # Outer corners of the L-shape: 1, 9, 45, 46, 49
    corners = {1, 9, 45, 46, 49}
    # Cells directly adjacent to QP/VOID cutout: 41, 42, 43, 44, 45 (above) and 49 (left)
    cutout_adj = {41, 42, 43, 44, 45, 49}
    birthday = set(range(1, 32))
    non_birthday = set(range(32, 50))

    for z_name, z_set in [
        ("Left block (Cols 1-4, 6x4)", left_6x4),
        ("Right block (Cols 5-9, 5x5)", right_5x5),
        ("Interior (non-border)", interior),
        ("Perimeter / Border", border),
        ("Polygon corners (1,9,45,46,49)", corners),
        ("Adjacent to QP/VOID cutout (41-45,49)", cutout_adj),
        ("Birthday region (1-31)", birthday),
        ("Non-birthday region (32-49)", non_birthday),
    ]:
        S = len(z_set)
        obs = int(sum(c_main[x - 1] for x in z_set))
        exp = n * 6 * S / 49
        var_draw = 6 * (S / 49) * ((49 - S) / 49) * (43 / 48)
        z = (obs - exp) / np.sqrt(n * var_draw)
        print(f"  {z_name:38s} (S={S:2d}): obs={obs:4d}, exp={exp:6.1f}, z={z:+.2f}, p={2*stats.norm.sf(abs(z)):.4f}")

    print("\n" + "=" * 76)
    print("4. EXACT 9x6 GRID NEIGHBORHOODS (HORIZONTAL, VERTICAL, DIAGONAL, WRAP)")
    print("=" * 76)
    horiz_true = set()
    horiz_wrap = set()
    vert_true = set()
    diag_se = set()   # dr=+1, dc=+1 (diff = +10)
    diag_sw = set()   # dr=+1, dc=-1 (diff = +8)
    same_row = set()
    same_col = set()

    for a in range(1, 50):
        ra, ca = coords_9x6(a)
        for b in range(a + 1, 50):
            rb, cb = coords_9x6(b)
            if ra == rb:
                same_row.add((a, b))
                if cb == ca + 1:
                    horiz_true.add((a, b))
            if b - a == 1 and ra != rb:
                horiz_wrap.add((a, b))
            if ca == cb:
                same_col.add((a, b))
                if rb == ra + 1:
                    vert_true.add((a, b))
            if rb == ra + 1 and cb == ca + 1:
                diag_se.add((a, b))
            if rb == ra + 1 and cb == ca - 1:
                diag_sw.add((a, b))

    for pset, label in [
        (horiz_true, "True horizontal neighbors (same row, diff=1)"),
        (horiz_wrap, "Row-wrap diff=1 pairs (9-10,18-19,27-28,36-37,45-46)"),
        (vert_true,  "True vertical neighbors (same col, diff=9)"),
        (diag_se,    "True SE diagonal neighbors (dr=+1,dc=+1, diff=10)"),
        (diag_sw,    "True SW diagonal neighbors (dr=+1,dc=-1, diff=8)"),
        (horiz_true | vert_true, "4-connected neighbors (horiz + vert)"),
        (horiz_true | vert_true | diag_se | diag_sw, "8-connected neighbors (king moves)"),
        (same_row,   "Any same-row pair"),
        (same_col,   "Any same-column pair (diff=9,18,27,36,45)"),
    ]:
        res = pair_family_test(main, pset, label)
        print(
            f"  {res['label']:52s} (m={res['n_pairs_in_family']:3d}): "
            f"obs={res['obs_total']:4d} (exp {res['exp_total']:6.1f}), z={res['z']:+.2f}, p={res['p']:.4f}"
        )

    # Break down Vertical neighbors (diff=9) by Left block (Cols 1-4) vs Right block (Cols 5-9)
    # and by Row transition (R1-R2, R2-R3, R3-R4, R4-R5, R5-R6)
    print("\nBreakdown of Vertical Neighbors (diff=9) on the 9x6 Grid:")
    v_left = {(a, b) for (a, b) in vert_true if coords_9x6(a)[1] < 4}
    v_right = {(a, b) for (a, b) in vert_true if coords_9x6(a)[1] >= 4}
    for pset, lbl in [(v_left, "Vertical links in Cols 1-4 (depth 6)"), (v_right, "Vertical links in Cols 5-9 (depth 5)")]:
        r = pair_family_test(main, pset, lbl)
        print(f"  {lbl:40s} (m={r['n_pairs_in_family']:2d}): obs={r['obs_total']:3d} (exp {r['exp_total']:5.1f}), z={r['z']:+.2f}, p={r['p']:.4f}")

    for row_top in range(5):
        v_r = {(a, b) for (a, b) in vert_true if coords_9x6(a)[0] == row_top}
        r = pair_family_test(main, v_r, f"Row {row_top+1} -> Row {row_top+2}")
        print(f"  {r['label']:40s} (m={r['n_pairs_in_family']:2d}): obs={r['obs_total']:3d} (exp {r['exp_total']:5.1f}), z={r['z']:+.2f}, p={r['p']:.4f}")

    # Check Monday vs Thursday for vertical neighbors (diff=9) and true horizontal neighbors
    dow = df["date"].dt.day_name().to_numpy()
    v_all = pair_family_test(main, vert_true, "vert")["per_draw"]
    h_all = pair_family_test(main, horiz_true, "horiz")["per_draw"]
    print("\nDay-of-week check for True Horizontal vs True Vertical neighbors:")
    for name, arr, exp_m in [
        ("True Horizontal", h_all, len(horiz_true) * 30 / (49 * 48)),
        ("True Vertical (diff=9)", v_all, len(vert_true) * 30 / (49 * 48)),
    ]:
        mon = arr[dow == "Monday"]
        thu = arr[dow == "Thursday"]
        fri = arr[dow == "Friday"]
        print(
            f"  {name:24s} (exp={exp_m:.4f}): Mon={mon.mean():.4f} (n={len(mon)}), "
            f"Thu={thu.mean():.4f} (n={len(thu)}), Fri={fri.mean():.4f} (n={len(fri)})"
        )

    # Check 2D spatial centroid on the 9x6 grid vs exact theoretical centroid
    all_r = np.array([coords_9x6(x)[0] for x in range(1, 50)])
    all_c = np.array([coords_9x6(x)[1] for x in range(1, 50)])
    exp_r, exp_c = all_r.mean(), all_c.mean()
    obs_r = np.mean((main - 1) // 9)
    obs_c = np.mean((main - 1) % 9)
    print(f"\n2D Grid Centroid (0-indexed): obs=({obs_r:.3f}, {obs_c:.3f}) vs exact uniform=({exp_r:.3f}, {exp_c:.3f})")


if __name__ == "__main__":
    main()
