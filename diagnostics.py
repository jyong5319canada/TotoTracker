"""Data integrity and statistical randomness diagnostics for Singapore Toto (6/49)."""

from __future__ import annotations

import numpy as np
import openpyxl
import pandas as pd
from scipy import stats


def load_toto_data(path: str = "PastData.xlsx") -> tuple[pd.DataFrame, dict]:
    """Load PastData.xlsx and check for trailing columns/rows and data quality."""
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb[wb.sheetnames[0]]
    rows = list(ws.iter_rows(values_only=True))
    wb.close()

    header = rows[0]
    extra_col_nonnull = sum(
        1
        for r in rows[1:]
        for v in r[10:]
        if v is not None
    )

    records = []
    empty_rows = 0
    malformed_rows = []
    for idx, r in enumerate(rows[1:], start=2):
        core = r[:10]
        if all(v is None for v in core):
            empty_rows += 1
            continue
        if any(v is None for v in core):
            malformed_rows.append((idx, core))
            continue
        records.append(core)

    cols = ["no", "draw", "date", "n1", "n2", "n3", "n4", "n5", "n6", "add"]
    df = pd.DataFrame(records, columns=cols)
    df["date"] = pd.to_datetime(df["date"])
    for c in ["no", "draw", "n1", "n2", "n3", "n4", "n5", "n6", "add"]:
        df[c] = df[c].astype(int)

    df = df.sort_values(["date", "draw"]).reset_index(drop=True)

    # Validate row-level integrity
    main_arr = df[["n1", "n2", "n3", "n4", "n5", "n6"]].to_numpy()
    add_arr = df["add"].to_numpy()

    in_range_main = bool(np.all((main_arr >= 1) & (main_arr <= 49)))
    in_range_add = bool(np.all((add_arr >= 1) & (add_arr <= 49)))
    strictly_sorted = bool(np.all(np.diff(main_arr, axis=1) > 0))
    add_distinct = bool(np.all(np.all(main_arr != add_arr[:, None], axis=1)))

    draw_diffs = np.diff(df["draw"].to_numpy())
    missing_draws = []
    for i, d in enumerate(draw_diffs):
        if d != 1:
            missing_draws.append((int(df["draw"].iloc[i]), int(df["draw"].iloc[i + 1]), int(d)))

    meta = {
        "sheet_names": wb.sheetnames if hasattr(wb, "sheetnames") else ["Sheet1"],
        "header_first_10": header[:10],
        "extra_col_nonnull": extra_col_nonnull,
        "empty_rows_skipped": empty_rows,
        "malformed_rows": malformed_rows,
        "n_draws": len(df),
        "draw_min": int(df["draw"].min()),
        "draw_max": int(df["draw"].max()),
        "date_min": df["date"].min().strftime("%Y-%m-%d"),
        "date_max": df["date"].max().strftime("%Y-%m-%d"),
        "duplicate_draws": int(df["draw"].duplicated().sum()),
        "duplicate_dates": int(df["date"].duplicated().sum()),
        "missing_draw_gaps": missing_draws,
        "in_range_main": in_range_main,
        "in_range_add": in_range_add,
        "strictly_sorted": strictly_sorted,
        "add_distinct_from_main": add_distinct,
        "day_of_week_counts": df["date"].dt.day_name().value_counts().to_dict(),
    }
    return df, meta


def uniformity_test(counts: np.ndarray, n_draws: int, k: int, n_sim: int = 10000, seed: int = 42) -> dict:
    """Exact finite-population-corrected chi-squared test + Monte Carlo verification."""
    N = 49
    expected = n_draws * k / N
    # Exact covariance-adjusted chi-squared statistic for sampling without replacement
    raw_chi2 = float(np.sum((counts - expected) ** 2 / expected))
    fpc_factor = (N - 1) / (N - k)
    q_stat = raw_chi2 * fpc_factor
    p_asymp = float(stats.chi2.sf(q_stat, df=N - 1))

    # Individual z-scores using exact hypergeometric/binomial marginal variance
    p_marg = k / N
    sd_marg = np.sqrt(n_draws * p_marg * (1 - p_marg))
    z_scores = (counts - expected) / sd_marg
    two_sided_p = 2 * stats.norm.sf(np.abs(z_scores))
    min_p = float(np.min(two_sided_p))
    bonf_min_p = min(1.0, min_p * N)

    # Monte Carlo p-value for Q and max |z|
    rng = np.random.default_rng(seed)
    # Vectorized simulation of n_sim draws? Loop over n_sim with multinomial? No, exact without replacement!
    # Generating n_sim * n_draws hypergeometric draws of 6 from 49 directly is fast in chunks.
    q_sim = np.empty(n_sim)
    maxz_sim = np.empty(n_sim)
    # Use multivariate normal exact covariance? Even better: exact without-replacement simulation via argsort or chunked choice.
    # For n_sim=5000 and n_draws~1200, exact sampling of 6M rows is ~0.8s if done smartly.
    sim_n = min(n_sim, 5000)
    q_sim = np.empty(sim_n)
    maxz_sim = np.empty(sim_n)
    for s in range(sim_n):
        # Fast exact sampling of k from 49 without replacement across n_draws draws:
        # Draw random floats (n_draws, 49) and argpartition top k
        u = rng.random((n_draws, N))
        picks = np.argpartition(u, k, axis=1)[:, :k]
        sim_counts = np.bincount(picks.ravel(), minlength=N)
        q_sim[s] = np.sum((sim_counts - expected) ** 2 / expected) * fpc_factor
        maxz_sim[s] = np.max(np.abs((sim_counts - expected) / sd_marg))

    p_mc_q = float((np.sum(q_sim >= q_stat) + 1) / (sim_n + 1))
    obs_max_z = float(np.max(np.abs(z_scores)))
    p_mc_maxz = float((np.sum(maxz_sim >= obs_max_z) + 1) / (sim_n + 1))

    order = np.argsort(counts)
    bottom5 = [(int(i + 1), int(counts[i]), float(z_scores[i])) for i in order[:5]]
    top5 = [(int(i + 1), int(counts[i]), float(z_scores[i])) for i in order[-5:][::-1]]

    return {
        "k": k,
        "expected": expected,
        "q_stat": q_stat,
        "df": N - 1,
        "p_asymp": p_asymp,
        "p_mc_q": p_mc_q,
        "obs_max_abs_z": obs_max_z,
        "p_mc_max_abs_z": p_mc_maxz,
        "bonferroni_min_p": bonf_min_p,
        "top5": top5,
        "bottom5": bottom5,
    }


def pairwise_cooccurrence_test(binary_mat: np.ndarray, n_sim: int = 2000, seed: int = 123) -> dict:
    """Test all 1,176 pairs of balls for excess or deficit co-occurrence via Monte Carlo."""
    n_draws, N = binary_mat.shape
    k = int(binary_mat.sum(axis=1)[0])
    cooc = binary_mat.T @ binary_mat
    triu_i, triu_j = np.triu_indices(N, k=1)
    pair_counts = cooc[triu_i, triu_j]

    p_pair = k * (k - 1) / (N * (N - 1))
    exp_pair = n_draws * p_pair
    sd_pair = np.sqrt(n_draws * p_pair * (1 - p_pair))
    z_pairs = (pair_counts - exp_pair) / sd_pair

    obs_ss = float(np.sum((pair_counts - exp_pair) ** 2 / exp_pair))
    obs_max_z = float(np.max(np.abs(z_pairs)))

    rng = np.random.default_rng(seed)
    ss_sim = np.empty(n_sim)
    maxz_sim = np.empty(n_sim)
    for s in range(n_sim):
        u = rng.random((n_draws, N))
        picks = np.argpartition(u, k, axis=1)[:, :k]
        sim_bin = np.zeros((n_draws, N), dtype=np.int16)
        sim_bin[np.arange(n_draws)[:, None], picks] = 1
        sim_cooc = sim_bin.T @ sim_bin
        sc = sim_cooc[triu_i, triu_j]
        ss_sim[s] = np.sum((sc - exp_pair) ** 2 / exp_pair)
        maxz_sim[s] = np.max(np.abs((sc - exp_pair) / sd_pair))

    p_mc_ss = float((np.sum(ss_sim >= obs_ss) + 1) / (n_sim + 1))
    p_mc_maxz = float((np.sum(maxz_sim >= obs_max_z) + 1) / (n_sim + 1))

    top_idx = np.argsort(pair_counts)[-5:][::-1]
    bot_idx = np.argsort(pair_counts)[:5]
    top_pairs = [
        ((int(triu_i[idx] + 1), int(triu_j[idx] + 1)), int(pair_counts[idx]), float(z_pairs[idx]))
        for idx in top_idx
    ]
    bot_pairs = [
        ((int(triu_i[idx] + 1), int(triu_j[idx] + 1)), int(pair_counts[idx]), float(z_pairs[idx]))
        for idx in bot_idx
    ]

    return {
        "expected_pair_count": exp_pair,
        "obs_ss": obs_ss,
        "p_mc_ss": p_mc_ss,
        "obs_max_abs_z": obs_max_z,
        "p_mc_max_abs_z": p_mc_maxz,
        "top5_pairs": top_pairs,
        "bottom5_pairs": bot_pairs,
    }


def temporal_tests(binary_mat: np.ndarray) -> dict:
    """Lag overlap tests, per-ball lag-1 autocorrelation, and gap hazard check."""
    n_draws, N = binary_mat.shape
    k = int(binary_mat.sum(axis=1)[0])

    # Overlap between draw t and draw t+lag
    # Null: Hypergeometric(N=49, K=6, n=6)
    mu_ov = k * k / N
    var_ov = k * (k / N) * ((N - k) / N) * ((N - k) / (N - 1))
    lag_results = {}
    for lag in [1, 2, 3, 5, 10]:
        overlaps = np.sum(binary_mat[:-lag] * binary_mat[lag:], axis=1)
        m = float(np.mean(overlaps))
        se = np.sqrt(var_ov / len(overlaps))
        z = (m - mu_ov) / se
        p = float(2 * stats.norm.sf(abs(z)))
        lag_results[lag] = {"obs_mean": m, "exp_mean": mu_ov, "z": float(z), "p": p}

    # Per-ball lag-1 autocorrelation
    ac1 = []
    for b in range(N):
        x = binary_mat[:, b].astype(float)
        x_c = x - x.mean()
        r = np.dot(x_c[:-1], x_c[1:]) / np.dot(x_c, x_c)
        ac1.append(r)
    ac1 = np.array(ac1)
    # Under null, each ac1 has mean ~ -1/n_draws and sd ~ 1/sqrt(n_draws)
    # Combined z-test on mean ac1 (accounting for slight negative cross-ball correlation via permutation/exact? Wait: mean(ac1) is proportional to lag-1 overlap!)
    max_abs_ac1 = float(np.max(np.abs(ac1)))
    ac1_pvals = 2 * stats.norm.sf(np.abs(ac1) * np.sqrt(n_draws))
    min_ac1_bonf = min(1.0, float(np.min(ac1_pvals) * N))

    # Empirical hazard rate by gap since last appearance (Gambler's Fallacy test)
    # For each draw t and ball b, record gap g (1 = appeared in t-1, 2 = t-2, ...)
    last_seen = np.full(N, -1, dtype=int)
    gap_trials = {}
    gap_hits = {}
    for t in range(n_draws):
        drawn = binary_mat[t]
        for b in range(N):
            if last_seen[b] >= 0:
                g = t - last_seen[b]
                bucket = g if g <= 15 else (20 if g <= 25 else 30)
                gap_trials[bucket] = gap_trials.get(bucket, 0) + 1
                gap_hits[bucket] = gap_hits.get(bucket, 0) + int(drawn[b])
            if drawn[b]:
                last_seen[b] = t

    # Compare hazard for "hot" (gap <= 5), "medium" (6..12), "overdue" (gap >= 13)
    buckets_3 = {"gap_1_5": [0, 0], "gap_6_12": [0, 0], "gap_13_plus": [0, 0]}
    last_seen[:] = -1
    for t in range(n_draws):
        drawn = binary_mat[t]
        for b in range(N):
            if last_seen[b] >= 0:
                g = t - last_seen[b]
                key = "gap_1_5" if g <= 5 else ("gap_6_12" if g <= 12 else "gap_13_plus")
                buckets_3[key][0] += int(drawn[b])
                buckets_3[key][1] += 1
            if drawn[b]:
                last_seen[b] = t

    table_3 = np.array([[v[0], v[1] - v[0]] for v in buckets_3.values()])
    chi2_haz, p_haz, _, _ = stats.chi2_contingency(table_3)
    hazard_summary = {
        key: {"hits": v[0], "trials": v[1], "rate": v[0] / v[1]}
        for key, v in buckets_3.items()
    }

    return {
        "lag_overlaps": lag_results,
        "mean_ball_ac1": float(np.mean(ac1)),
        "max_abs_ball_ac1": max_abs_ac1,
        "min_ball_ac1_bonf_p": min_ac1_bonf,
        "hazard_summary": hazard_summary,
        "expected_hit_rate": k / N,
        "hazard_chi2": float(chi2_haz),
        "hazard_p": float(p_haz),
    }


def structural_tests(main_arr: np.ndarray) -> dict:
    """Test draw sums, odd/even split, low/high split, and consecutive pairs."""
    n_draws, k = main_arr.shape
    N = 49

    # 1. Sum of 6 main numbers
    sums = main_arr.sum(axis=1)
    exp_sum_mean = k * (N + 1) / 2  # 150.0
    exp_sum_var = k * (N ** 2 - 1) / 12 * (N - k) / (N - 1)  # 1075.0
    z_sum = (sums.mean() - exp_sum_mean) / np.sqrt(exp_sum_var / n_draws)
    p_sum_mean = float(2 * stats.norm.sf(abs(z_sum)))
    # Variance ratio test via chi2 approximation
    obs_sum_var = float(np.var(sums, ddof=1))

    # 2. Odd count distribution vs Hypergeometric(49, 25, 6)
    odd_counts = np.sum(main_arr % 2 == 1, axis=1)
    obs_odd = np.bincount(odd_counts, minlength=k + 1)
    exp_odd = stats.hypergeom.pmf(np.arange(k + 1), N, 25, k) * n_draws
    chi2_odd, p_odd = stats.chisquare(obs_odd, exp_odd)

    # 3. Low (1..24) count distribution vs Hypergeometric(49, 24, 6)
    low_counts = np.sum(main_arr <= 24, axis=1)
    obs_low = np.bincount(low_counts, minlength=k + 1)
    exp_low = stats.hypergeom.pmf(np.arange(k + 1), N, 24, k) * n_draws
    chi2_low, p_low = stats.chisquare(obs_low, exp_low)

    # 4. Consecutive pairs per draw (e.g., 14 & 15)
    consec = np.sum(np.diff(main_arr, axis=1) == 1, axis=1)
    # Exact mean = (N-1) * k*(k-1)/(N*(N-1)) = k*(k-1)/N = 30/49
    exp_consec = k * (k - 1) / N
    # Exact variance via Monte Carlo or indicator covariance; sample SE is accurate for n_draws>1000
    se_consec = np.std(consec, ddof=1) / np.sqrt(n_draws)
    z_consec = (consec.mean() - exp_consec) / se_consec
    p_consec = float(2 * stats.norm.sf(abs(z_consec)))

    return {
        "sum_obs_mean": float(sums.mean()),
        "sum_exp_mean": exp_sum_mean,
        "sum_z": float(z_sum),
        "sum_p": p_sum_mean,
        "sum_obs_std": float(np.sqrt(obs_sum_var)),
        "sum_exp_std": float(np.sqrt(exp_sum_var)),
        "odd_chi2": float(chi2_odd),
        "odd_p": float(p_odd),
        "low_chi2": float(chi2_low),
        "low_p": float(p_low),
        "consec_obs_mean": float(consec.mean()),
        "consec_exp_mean": exp_consec,
        "consec_z": float(z_consec),
        "consec_p": p_consec,
    }


def stationarity_and_subgroup_tests(df: pd.DataFrame, binary_mat: np.ndarray, n_sim: int = 2000, seed: int = 99) -> dict:
    """Check stability across time (first half vs second half, quartiles) and Mon vs Thu draws."""
    n_draws, N = binary_mat.shape
    k = int(binary_mat.sum(axis=1)[0])
    fpc = (N - 1) / (N - k)

    # Split half homogeneity
    mid = n_draws // 2
    c1 = binary_mat[:mid].sum(axis=0)
    c2 = binary_mat[mid:].sum(axis=0)
    table_half = np.vstack([c1, c2])
    chi2_half, _, _, _ = stats.chi2_contingency(table_half)
    q_half = float(chi2_half * fpc)
    p_half = float(stats.chi2.sf(q_half, df=N - 1))

    # 4-quartile homogeneity
    splits = np.array_split(binary_mat, 4, axis=0)
    table_q4 = np.vstack([s.sum(axis=0) for s in splits])
    chi2_q4, _, _, _ = stats.chi2_contingency(table_q4)
    q_q4 = float(chi2_q4 * fpc)
    p_q4 = float(stats.chi2.sf(q_q4, df=3 * (N - 1)))

    # Monday vs Thursday homogeneity
    dow = df["date"].dt.day_name()
    mon_mask = (dow == "Monday").to_numpy()
    thu_mask = (dow == "Thursday").to_numpy()
    c_mon = binary_mat[mon_mask].sum(axis=0)
    c_thu = binary_mat[thu_mask].sum(axis=0)
    table_mt = np.vstack([c_mon, c_thu])
    chi2_mt, _, _, _ = stats.chi2_contingency(table_mt)
    q_mt = float(chi2_mt * fpc)
    p_mt = float(stats.chi2.sf(q_mt, df=N - 1))

    return {
        "split_half": {"n1": mid, "n2": n_draws - mid, "q_stat": q_half, "df": N - 1, "p": p_half},
        "quartiles": {"q_stat": q_q4, "df": 3 * (N - 1), "p": p_q4},
        "mon_vs_thu": {
            "n_mon": int(mon_mask.sum()),
            "n_thu": int(thu_mask.sum()),
            "q_stat": q_mt,
            "df": N - 1,
            "p": p_mt,
        },
    }


def main() -> None:
    df, meta = load_toto_data("PastData.xlsx")

    print("=" * 72)
    print("1. DATA INTEGRITY & SCHEMA SUMMARY")
    print("=" * 72)
    for key, val in meta.items():
        print(f"  {key}: {val}")

    n_draws = len(df)
    main_arr = df[["n1", "n2", "n3", "n4", "n5", "n6"]].to_numpy()
    add_arr = df["add"].to_numpy()
    all7_arr = np.column_stack([main_arr, add_arr])

    # Build binary indicator matrices
    bin_main = np.zeros((n_draws, 49), dtype=np.int16)
    bin_main[np.arange(n_draws)[:, None], main_arr - 1] = 1

    bin_add = np.zeros((n_draws, 49), dtype=np.int16)
    bin_add[np.arange(n_draws), add_arr - 1] = 1

    bin_all7 = bin_main + bin_add

    print("\n" + "=" * 72)
    print("2. INDIVIDUAL BALL UNIFORMITY (FINITE-POPULATION CORRECTED CHI2 + MC)")
    print("=" * 72)
    for label, counts, k in [
        ("Main 6 balls", bin_main.sum(axis=0), 6),
        ("Additional ball only", bin_add.sum(axis=0), 1),
        ("All 7 drawn balls", bin_all7.sum(axis=0), 7),
    ]:
        res = uniformity_test(counts, n_draws, k)
        print(f"\n[{label}] (expected count per ball = {res['expected']:.2f})")
        print(f"  FPC-adjusted Q = {res['q_stat']:.2f} (df={res['df']}), p_asymp = {res['p_asymp']:.4f}, p_MC = {res['p_mc_q']:.4f}")
        print(f"  Max |z| = {res['obs_max_abs_z']:.2f}, p_MC(max|z|) = {res['p_mc_max_abs_z']:.4f}, Bonferroni min p = {res['bonferroni_min_p']:.4f}")
        print(f"  Top 5 (ball, count, z):    {[(b, c, round(z, 2)) for b, c, z in res['top5']]}")
        print(f"  Bottom 5 (ball, count, z): {[(b, c, round(z, 2)) for b, c, z in res['bottom5']]}")

    print("\n" + "=" * 72)
    print("3. PAIRWISE CO-OCCURRENCE TEST (MAIN 6 BALLS, 1,176 PAIRS)")
    print("=" * 72)
    pair_res = pairwise_cooccurrence_test(bin_main)
    print(f"  Expected co-occurrence per pair = {pair_res['expected_pair_count']:.2f}")
    print(f"  Global SS = {pair_res['obs_ss']:.2f}, p_MC = {pair_res['p_mc_ss']:.4f}")
    print(f"  Max |z| = {pair_res['obs_max_abs_z']:.2f}, p_MC(max|z|) = {pair_res['p_mc_max_abs_z']:.4f}")
    print(f"  Top 5 pairs ((a,b), count, z):    {[(p, c, round(z, 2)) for p, c, z in pair_res['top5_pairs']]}")
    print(f"  Bottom 5 pairs ((a,b), count, z): {[(p, c, round(z, 2)) for p, c, z in pair_res['bottom5_pairs']]}")

    print("\n" + "=" * 72)
    print("4. TEMPORAL INDEPENDENCE & GAP HAZARD (MAIN 6 BALLS)")
    print("=" * 72)
    temp_res = temporal_tests(bin_main)
    print("  Lag overlap (expected = 0.7347):")
    for lag, d in temp_res["lag_overlaps"].items():
        print(f"    Lag {lag:2d}: obs = {d['obs_mean']:.4f}, z = {d['z']:+.2f}, p = {d['p']:.4f}")
    print(f"  Per-ball lag-1 autocorrelation: mean = {temp_res['mean_ball_ac1']:+.4f}, max |r| = {temp_res['max_abs_ball_ac1']:.4f}, Bonferroni min p = {temp_res['min_ball_ac1_bonf_p']:.4f}")
    print(f"  Gap hazard rate (expected = {temp_res['expected_hit_rate']:.4f}): chi2 = {temp_res['hazard_chi2']:.2f}, p = {temp_res['hazard_p']:.4f}")
    for key, d in temp_res["hazard_summary"].items():
        print(f"    {key:12s}: {d['hits']:4d} / {d['trials']:5d} = {d['rate']:.4f}")

    print("\n" + "=" * 72)
    print("5. DRAW-LEVEL STRUCTURAL PROPERTIES (MAIN 6 BALLS)")
    print("=" * 72)
    struct_res = structural_tests(main_arr)
    print(f"  Sum of 6: obs mean = {struct_res['sum_obs_mean']:.2f} (exp {struct_res['sum_exp_mean']:.2f}), z = {struct_res['sum_z']:+.2f}, p = {struct_res['sum_p']:.4f}")
    print(f"            obs std  = {struct_res['sum_obs_std']:.2f} (exp {struct_res['sum_exp_std']:.2f})")
    print(f"  Odd/Even split vs Hypergeom(49,25,6): chi2 = {struct_res['odd_chi2']:.2f}, p = {struct_res['odd_p']:.4f}")
    print(f"  Low(1-24)/High split vs Hypergeom(49,24,6): chi2 = {struct_res['low_chi2']:.2f}, p = {struct_res['low_p']:.4f}")
    print(f"  Consecutive pairs/draw: obs = {struct_res['consec_obs_mean']:.4f} (exp {struct_res['consec_exp_mean']:.4f}), z = {struct_res['consec_z']:+.2f}, p = {struct_res['consec_p']:.4f}")

    print("\n" + "=" * 72)
    print("6. STATIONARITY & SUBGROUP HOMOGENEITY (MAIN 6 BALLS)")
    print("=" * 72)
    stat_res = stationarity_and_subgroup_tests(df, bin_main)
    sh = stat_res["split_half"]
    print(f"  First half ({sh['n1']}) vs Second half ({sh['n2']}): Q = {sh['q_stat']:.2f} (df={sh['df']}), p = {sh['p']:.4f}")
    q4 = stat_res["quartiles"]
    print(f"  4-Quartile homogeneity: Q = {q4['q_stat']:.2f} (df={q4['df']}), p = {q4['p']:.4f}")
    mt = stat_res["mon_vs_thu"]
    print(f"  Monday ({mt['n_mon']}) vs Thursday ({mt['n_thu']}): Q = {mt['q_stat']:.2f} (df={mt['df']}), p = {mt['p']:.4f}")


if __name__ == "__main__":
    main()
