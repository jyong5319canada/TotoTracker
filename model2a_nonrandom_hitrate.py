"""Model 2A (Assumption 2A: Not Perfectly Random — Boltzmann Subset + Popularity-Hook
Hit-Rate & Fixed-Prize Maximizer) for Singapore Toto 6/49.

Strictly creates/updates only:
  - model2a_nonrandom_hitrate.py (this file)
  - model2a_nonrandom_hitrate.html (standalone interactive dashboard)

Dataset: PastData.xlsx (1,250 draws: #2995 [2014-10-09] .. #4244 [2026-12-17 Thu]).
Target next draw: #4245 (Monday, 2026-12-21).
"""

from __future__ import annotations

import json
import math
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from diagnostics import load_toto_data
from prediction_log import (
    PREDICTION_LOG_CSS,
    build_prediction_log_js,
    record_model_prediction,
    render_prediction_log_html,
)
from toto_live_data import (
    LIVE_DATA_CSS,
    LIVE_DATA_HTML,
    build_live_data_js,
    serialize_draws_compact,
)
from toto_shared_ui import (
    build_shared_ui_css,
    render_spotlight_shell,
    render_unified_footer,
    render_unified_nav,
)


# ---------------------------------------------------------------------------
# Constants & Exact 9x6 Asymmetric Singapore Toto Bet Slip Geometry
# ---------------------------------------------------------------------------
N_BALLS = 49
K_MAIN = 6
P0_MAIN = K_MAIN / N_BALLS
P0_ADD = 1.0 / N_BALLS
P0_ADD_COND = 1.0 / (N_BALLS - K_MAIN)
LOGIT_P0_MAIN = math.log(P0_MAIN / (1.0 - P0_MAIN))

# Exact Singapore Pools Toto fixed-prize payouts (per $1 Ordinary bet)
PRIZE_GROUP5 = 50.0   # 4 main
PRIZE_GROUP6 = 25.0   # 3 main + Add
PRIZE_GROUP7 = 10.0   # 3 main

# Sweet-spot popularity target U* (in standardized u_9x6 units: ~3.5-4 popular + 2-2.5 edge balls)
U_STAR_SWEETSPOT = 1.80

# Feature names (8 Main-6 Boltzmann features + 3 Additional-ball features)
MAIN_FEATURE_NAMES = [
    "w_eb",
    "w_rec",
    "w_vert",
    "w_horiz",
    "w_horiz_mon",
    "w_res",
    "beta_1_pop",
    "beta_2_sweet",
]
ADD_FEATURE_NAMES = ["gamma_freq", "gamma_prev_main", "gamma_adj_main"]


def coords_9x6(num: int) -> tuple[int, int]:
    """Return 0-indexed (row, col) on the 9x6 asymmetric Singapore Toto bet slip."""
    return (num - 1) // 9, (num - 1) % 9


def build_grid_masks() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact 49x49 symmetric binary adjacency matrices on the 9x6 slip.

    Returns:
        vert_mask: I[|i-j| == 9] (40 vertical pairs)
        horiz_mask: I[same row & |i-j| == 1] (43 true horizontal pairs)
        adj1_mask: I[|i-j| == 1] (48 numeric-adjacent pairs, for Additional ball)
    """
    vert_mask = np.zeros((N_BALLS, N_BALLS), dtype=np.float64)
    horiz_mask = np.zeros((N_BALLS, N_BALLS), dtype=np.float64)
    adj1_mask = np.zeros((N_BALLS, N_BALLS), dtype=np.float64)

    for a in range(1, N_BALLS + 1):
        ra, ca = coords_9x6(a)
        for b in range(a + 1, N_BALLS + 1):
            rb, cb = coords_9x6(b)
            if b - a == 9:
                vert_mask[a - 1, b - 1] = vert_mask[b - 1, a - 1] = 1.0
            if ra == rb and cb == ca + 1:
                horiz_mask[a - 1, b - 1] = horiz_mask[b - 1, a - 1] = 1.0
            if b - a == 1:
                adj1_mask[a - 1, b - 1] = adj1_mask[b - 1, a - 1] = 1.0
    return vert_mask, horiz_mask, adj1_mask


def build_popularity_prior_9x6() -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Construct human 9x6 bet-slip popularity prior u_9x6(i) for balls 1..49.

    Encodes Singapore Toto player picking tendencies:
      - Birthdays 1-12 (month+day) and 13-31 (day-of-month)
      - Visual interior center on 9x6 slip (Rows 2-4, Cols 3-7) + radial centrality
      - Singapore lucky endings (*8, *7, *9) & doubles (11,22,33,44); unlucky *4 penalty
      - Asymmetric cutout discount for VOID-adjacent cells (41-45) and Row 6 stub (46-49)
    Returns:
      u_std: zero-mean, unit-std popularity vector (length 49)
      u_01: min-max rescaled [0, 1] vector for UI display
      details: per-ball breakdown list
    """
    raw = np.zeros(N_BALLS, dtype=np.float64)
    details = []
    for num in range(1, N_BALLS + 1):
        r, c = coords_9x6(num)
        score = 0.0
        tags = []

        # 1. Birthday calendar bias
        if num <= 12:
            score += 0.48
            tags.append("Month/Day (1-12)")
        elif num <= 31:
            score += 0.30
            tags.append("Day (13-31)")

        # 2. Visual center of the 9x6 slip (Rows 2-4, Cols 3-7 => 0-indexed r in 1..3, c in 2..6)
        if 1 <= r <= 3 and 2 <= c <= 6:
            score += 0.34
            tags.append("Slip Center")
        # Smooth radial centrality
        score += 0.18 * math.exp(-(((r - 2.0) ** 2) / 3.5 + ((c - 4.0) ** 2) / 7.0))

        # 3. Singapore lucky / cultural digit endings
        ld = num % 10
        if ld == 8:
            score += 0.30
            tags.append("Lucky *8")
        elif ld in (7, 9):
            score += 0.16
            tags.append(f"Lucky *{ld}")
        elif ld == 4:
            score -= 0.16
            tags.append("Avoid *4")
        if num in (11, 22, 33, 44):
            score += 0.14
            tags.append("Double")

        # 4. Asymmetric VOID cutout & Row 6 stub discount
        if 41 <= num <= 45:
            score -= 0.28
            tags.append("VOID-Adjacent")
        elif 46 <= num <= 49:
            score -= 0.36
            tags.append("Row-6 Stub")

        raw[num - 1] = score
        details.append({"ball": num, "row": r, "col": c, "raw": score, "tags": tags})

    u_std = (raw - raw.mean()) / raw.std(ddof=0)
    u_01 = (u_std - u_std.min()) / (u_std.max() - u_std.min())
    for i, d in enumerate(details):
        d["u_std"] = float(u_std[i])
        d["u_01"] = float(u_01[i])
    return u_std, u_01, details


# ---------------------------------------------------------------------------
# Strictly Causal Feature Extraction (Zero Lookahead)
# ---------------------------------------------------------------------------
def compute_causal_state_sequence(
    bin_main: np.ndarray,
    bin_add: np.ndarray,
    vert_mask: np.ndarray,
    horiz_mask: np.ndarray,
    kappa_main: float = 250.0,
    half_life: float = 120.0,
    tau_pair: float = 300.0,
    kappa_add: float = 400.0,
) -> dict[str, np.ndarray]:
    """Compute strictly causal per-draw states for t = 0 .. N-1 using ONLY draws < t,
    plus index N for the next unseen draw (#4245).

    Returns dict of arrays of length N+1:
      alpha_eb:    (N+1, 49) Empirical-Bayes Main-6 frequency log-odds (centered)
      z_rec:       (N+1, 49) Exponentially decayed recency z-score (centered)
      res_pair:    (N+1, 49, 49) Regularized residual pair affinity (non-grid pairs)
      alpha_add:   (N+1, 49) Empirical-Bayes Additional-ball log-odds (centered)
    """
    n_draws = bin_main.shape[0]
    gamma = 2.0 ** (-1.0 / half_life)
    p_pair_unif = (K_MAIN * (K_MAIN - 1)) / (N_BALLS * (N_BALLS - 1))
    non_grid_mask = np.ones((N_BALLS, N_BALLS), dtype=np.float64)
    np.fill_diagonal(non_grid_mask, 0.0)
    non_grid_mask *= (1.0 - vert_mask) * (1.0 - horiz_mask)
    n_active_pairs = non_grid_mask.sum()

    alpha_eb = np.zeros((n_draws + 1, N_BALLS), dtype=np.float64)
    z_rec = np.zeros((n_draws + 1, N_BALLS), dtype=np.float64)
    res_pair = np.zeros((n_draws + 1, N_BALLS, N_BALLS), dtype=np.float32)
    alpha_add = np.zeros((n_draws + 1, N_BALLS), dtype=np.float64)

    cum_main = np.zeros(N_BALLS, dtype=np.float64)
    cum_add = np.zeros(N_BALLS, dtype=np.float64)
    cum_cooc = np.zeros((N_BALLS, N_BALLS), dtype=np.float64)
    ema_main = np.zeros(N_BALLS, dtype=np.float64)
    w_sum = 0.0
    w_sq_sum = 0.0

    for t in range(n_draws + 1):
        if t > 0:
            # 1. Empirical-Bayes Main-6 log-odds
            p_eb = (cum_main + kappa_main * P0_MAIN) / (t + kappa_main)
            lo = np.log(p_eb / (1.0 - p_eb)) - LOGIT_P0_MAIN
            alpha_eb[t] = lo - lo.mean()

            # 2. Exponentially decayed recency z-score
            n_eff = (w_sum * w_sum) / max(w_sq_sum, 1e-12)
            sd_rec = math.sqrt(P0_MAIN * (1.0 - P0_MAIN) / max(n_eff, 1.0))
            zr = (ema_main / w_sum - P0_MAIN) / sd_rec
            z_rec[t] = zr - zr.mean()

            # 3. Regularized residual pair co-occurrence affinity
            # Compare observed pair counts against marginal-adjusted expected co-occurrence
            p_hat = (cum_main + 60.0 * P0_MAIN) / (t + 60.0)
            # Marginal expected pair prob ~ (5/6) * p_i * p_j * (49/48) scaled so mean matches p_pair_unif
            e_pair_prob = np.outer(p_hat, p_hat) * (5.0 / 6.0) * (49.0 / 48.0)
            e_count = t * e_pair_prob
            r_mat = np.log((cum_cooc + tau_pair * p_pair_unif) / (e_count + tau_pair * p_pair_unif))
            r_mat *= non_grid_mask
            r_mean = r_mat.sum() / n_active_pairs
            r_mat = (r_mat - r_mean) * non_grid_mask
            res_pair[t] = r_mat.astype(np.float32)

            # 4. Empirical-Bayes Additional-ball log-odds
            p_add_eb = (cum_add + kappa_add * P0_ADD) / (t + kappa_add)
            lo_a = np.log(p_add_eb) - math.log(P0_ADD)
            alpha_add[t] = lo_a - lo_a.mean()

        if t < n_draws:
            row_m = bin_main[t].astype(np.float64)
            row_a = bin_add[t].astype(np.float64)
            cum_main += row_m
            cum_add += row_a
            cum_cooc += np.outer(row_m, row_m)
            ema_main = gamma * ema_main + row_m
            w_sum = gamma * w_sum + 1.0
            w_sq_sum = (gamma * gamma) * w_sq_sum + 1.0

    return {
        "alpha_eb": alpha_eb,
        "z_rec": z_rec,
        "res_pair": res_pair,
        "alpha_add": alpha_add,
    }


def extract_subset_features_batch(
    subsets: np.ndarray,
    alpha_eb_t: np.ndarray,
    z_rec_t: np.ndarray,
    res_pair_t: np.ndarray,
    is_monday: float,
    vert_mask: np.ndarray,
    horiz_mask: np.ndarray,
    u_std: np.ndarray,
) -> np.ndarray:
    """Compute the 8 Boltzmann feature values for a batch of 6-ball subsets (0-indexed).

    Args:
        subsets: (M, 6) int array with values in 0..48.
    Returns:
        phi: (M, 8) float64 array corresponding to MAIN_FEATURE_NAMES.
    """
    m = subsets.shape[0]
    phi = np.empty((m, 8), dtype=np.float64)

    # Single-ball linear sums
    phi[:, 0] = alpha_eb_t[subsets].sum(axis=1)
    phi[:, 1] = z_rec_t[subsets].sum(axis=1)

    # Pairwise sums over the 15 unordered pairs in each 6-ball subset
    # Using vectorized pair index arrays (0,1), (0,2), ..., (4,5)
    p_i = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 3, 4])
    p_j = np.array([1, 2, 3, 4, 5, 2, 3, 4, 5, 3, 4, 5, 4, 5, 5])
    a = subsets[:, p_i]  # (M, 15)
    b = subsets[:, p_j]  # (M, 15)

    n_vert = vert_mask[a, b].sum(axis=1)
    n_horiz = horiz_mask[a, b].sum(axis=1)
    r_sum = res_pair_t[a, b].sum(axis=1, dtype=np.float64)

    phi[:, 2] = n_vert
    phi[:, 3] = n_horiz
    phi[:, 4] = is_monday * n_horiz
    phi[:, 5] = r_sum

    # Popularity-hook linear & quadratic sweet-spot terms
    u_sum = u_std[subsets].sum(axis=1)
    phi[:, 6] = u_sum
    phi[:, 7] = -((u_sum - U_STAR_SWEETSPOT) ** 2)
    return phi


def sample_uniform_subsets(n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Fast exact uniform sampling of 6-ball subsets from {0..48} without replacement."""
    u = rng.random((n_samples, N_BALLS))
    picks = np.argpartition(u, K_MAIN, axis=1)[:, :K_MAIN]
    picks.sort(axis=1)
    return picks.astype(np.int16)


# ---------------------------------------------------------------------------
# Boltzmann Conditional MLE Fitting (Exact Case-Control Likelihood)
# ---------------------------------------------------------------------------
def build_training_tensor(
    main_idx: np.ndarray,
    is_monday_arr: np.ndarray,
    states: dict[str, np.ndarray],
    vert_mask: np.ndarray,
    horiz_mask: np.ndarray,
    u_std: np.ndarray,
    start_idx: int = 200,
    k_neg: int = 256,
    seed: int = 2026,
) -> np.ndarray:
    """Precompute strictly causal feature tensor (N_draws, 1 + k_neg, 8) for case-control MLE.

    Slot 0 is the observed winning draw S_t; slots 1..k_neg are independent uniform random subsets.
    """
    n_draws = main_idx.shape[0]
    rng = np.random.default_rng(seed)
    phi_all = np.zeros((n_draws, 1 + k_neg, 8), dtype=np.float32)

    for t in range(start_idx, n_draws):
        neg = sample_uniform_subsets(k_neg, rng)
        batch = np.vstack([main_idx[t : t + 1], neg])
        phi_t = extract_subset_features_batch(
            batch,
            states["alpha_eb"][t],
            states["z_rec"][t],
            states["res_pair"][t],
            float(is_monday_arr[t]),
            vert_mask,
            horiz_mask,
            u_std,
        )
        phi_all[t] = phi_t.astype(np.float32)
    return phi_all


def fit_boltzmann_main(
    phi_train: np.ndarray,
    l2_lambda: float = 40.0,
    constrain_nonneg: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit 8-parameter Boltzmann subset model via exact L2-regularized case-control MLE.

    Uses scale-invariant Ridge penalty 0.5 * l2_lambda * sum_d (sigma_d * w_d)^2
    where sigma_d is the std of feature d on the negative control subsets.
    Non-negativity bounds on w_eb (>= 0) and beta_2_sweet (>= 0) prevent
    collinearity with recency from inverting Empirical-Bayes frequencies into
    gambler's fallacy and enforce concave sweet-spot concentration.
    Returns (w_hat, feat_stds).
    """
    phi64 = phi_train.astype(np.float64, copy=False)  # (T, 1+K, 8)
    # Feature stds across uniform negatives for scale-invariant L2 penalty
    feat_stds = phi64[:, 1:, :].std(axis=(0, 1))
    feat_stds = np.where(feat_stds < 1e-6, 1.0, feat_stds)
    reg_scales = feat_stds * feat_stds  # diagonal penalty weights

    def obj_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        scores = np.einsum("tkd,d->tk", phi64, w)  # (T, 1+K)
        lse = logsumexp(scores, axis=1)  # (T,)
        nll = -np.sum(scores[:, 0] - lse)
        penalty = 0.5 * l2_lambda * np.sum(reg_scales * (w * w))

        probs = np.exp(scores - lse[:, None])  # (T, 1+K)
        exp_phi = np.einsum("tk,tkd->td", probs, phi64)  # (T, 8)
        grad = np.sum(exp_phi - phi64[:, 0, :], axis=0) + l2_lambda * reg_scales * w
        return float(nll + penalty), grad

    bounds = [(None, None)] * 8
    if constrain_nonneg:
        bounds[0] = (0.0, None)  # w_eb >= 0 (no gambler's fallacy inversion)
        bounds[7] = (0.0, None)  # beta_2_sweet >= 0 (concave sweet-spot)

    res = minimize(
        obj_and_grad,
        x0=np.zeros(8, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"ftol": 1e-10, "gtol": 1e-7, "maxiter": 200},
    )
    return res.x, feat_stds


# ---------------------------------------------------------------------------
# Dedicated Additional-Ball Conditional Head P_t(a | S_t, H_{t-1})
# ---------------------------------------------------------------------------
def build_add_features_for_draw(
    main_t: np.ndarray,
    prev_main: np.ndarray | None,
    alpha_add_t: np.ndarray,
    adj1_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (43, 3) feature matrix for the 43 valid Additional balls given Main-6 S_t."""
    in_main = np.zeros(N_BALLS, dtype=bool)
    in_main[main_t] = True
    candidates = np.where(~in_main)[0]  # 43 indices

    f_freq = alpha_add_t[candidates]
    f_prev = np.zeros(len(candidates), dtype=np.float64)
    if prev_main is not None:
        prev_set = np.zeros(N_BALLS, dtype=bool)
        prev_set[prev_main] = True
        f_prev = prev_set[candidates].astype(np.float64)

    # Indicator: candidate ball a is numerically adjacent (|a - m| == 1) to at least one m in main_t
    f_adj = (adj1_mask[candidates][:, main_t].sum(axis=1) > 0).astype(np.float64)

    X = np.column_stack([f_freq, f_prev, f_adj])
    return candidates, X


def fit_additional_head(
    main_idx: np.ndarray,
    add_idx: np.ndarray,
    alpha_add_seq: np.ndarray,
    adj1_mask: np.ndarray,
    start_idx: int,
    end_idx: int,
    l2_lambda: float = 8.0,
    eb_prior_mean: float = 0.35,
    eb_prior_precision: float = 18.0,
) -> np.ndarray:
    """Exact MAP-regularized 43-class conditional softmax MLE for P_t(a | S_t, H_{t-1}).

    Applies a gentle positive Empirical-Bayes prior on gamma_freq (>= 0) so shrunk
    Additional-ball frequency differences (#20 warm, #32 cold) are not inverted by
    sampling noise, while keeping zero-centered Ridge priors on gamma_prev and gamma_adj.
    """
    t_len = end_idx - start_idx
    X_all = np.empty((t_len, 43, 3), dtype=np.float64)
    y_pos = np.empty(t_len, dtype=np.int64)

    for k, t in enumerate(range(start_idx, end_idx)):
        prev_m = main_idx[t - 1] if t > 0 else None
        cands, X_t = build_add_features_for_draw(main_idx[t], prev_m, alpha_add_seq[t], adj1_mask)
        X_all[k] = X_t
        y_pos[k] = int(np.searchsorted(cands, add_idx[t]))

    # Feature stds for scale-invariant L2 on prev & adj terms
    f_stds = X_all.std(axis=(0, 1))
    f_stds = np.where(f_stds < 1e-6, 1.0, f_stds)
    reg_scales = f_stds * f_stds
    row_idx = np.arange(t_len)

    def obj_and_grad(g: np.ndarray) -> tuple[float, np.ndarray]:
        logits = np.einsum("tcd,d->tc", X_all, g)  # (T, 43)
        lse = logsumexp(logits, axis=1)
        nll = -np.sum(logits[row_idx, y_pos] - lse)
        pen = (
            0.5 * eb_prior_precision * ((g[0] - eb_prior_mean) ** 2)
            + 0.5 * l2_lambda * (reg_scales[1] * g[1] * g[1] + reg_scales[2] * g[2] * g[2])
        )
        probs = np.exp(logits - lse[:, None])
        exp_x = np.einsum("tc,tcd->td", probs, X_all)
        obs_x = X_all[row_idx, y_pos]
        grad = np.sum(exp_x - obs_x, axis=0)
        grad[0] += eb_prior_precision * (g[0] - eb_prior_mean)
        grad[1] += l2_lambda * reg_scales[1] * g[1]
        grad[2] += l2_lambda * reg_scales[2] * g[2]
        return float(nll + pen), grad

    res = minimize(
        obj_and_grad,
        x0=np.array([eb_prior_mean, 0.0, 0.0], dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.0, None), (None, None), (None, None)],
        options={"ftol": 1e-10, "gtol": 1e-7},
    )
    return res.x


def predict_add_conditional(
    gamma_w: np.ndarray,
    main_t: np.ndarray,
    prev_main: np.ndarray | None,
    alpha_add_t: np.ndarray,
    adj1_mask: np.ndarray,
) -> np.ndarray:
    """Return length-49 probability vector P_t(a | S_t, H_{t-1}) with 0 on S_t."""
    cands, X_t = build_add_features_for_draw(main_t, prev_main, alpha_add_t, adj1_mask)
    logits = X_t @ gamma_w
    probs_43 = np.exp(logits - logsumexp(logits))
    out = np.zeros(N_BALLS, dtype=np.float64)
    out[cands] = probs_43
    return out


# ---------------------------------------------------------------------------
# Exact Vectorized Metropolis-Hastings Posterior Sampler & Ticket Optimizer
# ---------------------------------------------------------------------------
def sample_posterior_mcmc(
    w: np.ndarray,
    alpha_eb_t: np.ndarray,
    z_rec_t: np.ndarray,
    res_pair_t: np.ndarray,
    is_monday: float,
    vert_mask: np.ndarray,
    horiz_mask: np.ndarray,
    u_std: np.ndarray,
    n_chains: int = 2000,
    n_burn: int = 120,
    n_keep: int = 12,
    thin: int = 12,
    seed: int = 4245,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Metropolis-Hastings 1-ball swap sampler from exact Boltzmann P(S).

    Returns:
      samples: (n_chains * n_keep, 6) int16 array of sorted 0-indexed subsets
      energies: (n_chains * n_keep,) float64 array of exact Boltzmann energies
    """
    rng = np.random.default_rng(seed)

    # Precompute effective linear field h[i] and symmetric pairwise coupling J[i,j]
    # Energy(S) = sum_{i in S} h[i] + sum_{i<j in S} J[i,j] - beta2 * (U(S) - U*)^2
    h = w[0] * alpha_eb_t + w[1] * z_rec_t + w[6] * u_std
    J = (
        w[2] * vert_mask
        + (w[3] + w[4] * is_monday) * horiz_mask
        + w[5] * res_pair_t.astype(np.float64)
    )
    beta2 = w[7]

    # Initialize chains uniformly
    cur = sample_uniform_subsets(n_chains, rng).astype(np.int32)  # (C, 6)
    in_set = np.zeros((n_chains, N_BALLS), dtype=bool)
    chain_idx = np.arange(n_chains)
    in_set[chain_idx[:, None], cur] = True

    def eval_energy_mat(S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        e_lin = h[S].sum(axis=1)
        p_i = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 3, 4])
        p_j = np.array([1, 2, 3, 4, 5, 2, 3, 4, 5, 3, 4, 5, 4, 5, 5])
        e_pair = J[S[:, p_i], S[:, p_j]].sum(axis=1)
        u_s = u_std[S].sum(axis=1)
        e_quad = -beta2 * ((u_s - U_STAR_SWEETSPOT) ** 2)
        return e_lin + e_pair + e_quad, u_s

    cur_e, cur_u = eval_energy_mat(cur)
    kept_samples = []
    kept_energies = []
    total_steps = n_burn + n_keep * thin

    for step in range(total_steps):
        # Propose replacing a random slot (0..5) with a random ball not currently in cur
        slot = rng.integers(0, K_MAIN, size=n_chains)
        old_ball = cur[chain_idx, slot]

        # Sample replacement uniformly among the 43 balls outside cur via rejection (fast: 43/49 accept)
        new_ball = rng.integers(0, N_BALLS, size=n_chains)
        collide = in_set[chain_idx, new_ball]
        while np.any(collide):
            n_col = int(collide.sum())
            new_ball[collide] = rng.integers(0, N_BALLS, size=n_col)
            collide = in_set[chain_idx, new_ball]

        # Exact delta energy for swapping old_ball -> new_ball
        # Pairwise change: sum_{m in cur, m != old_ball} (J[new_ball, m] - J[old_ball, m])
        # Note J[x, x] == 0 so sum_{m in cur} J[old_ball, m] already excludes old_ball,
        # while sum_{m in cur} J[new_ball, m] includes J[new_ball, old_ball] which must be subtracted!
        j_new = J[new_ball[:, None], cur].sum(axis=1) - J[new_ball, old_ball]
        j_old = J[old_ball[:, None], cur].sum(axis=1)
        new_u = cur_u - u_std[old_ball] + u_std[new_ball]
        delta_e = (
            (h[new_ball] - h[old_ball])
            + (j_new - j_old)
            - beta2 * ((new_u - U_STAR_SWEETSPOT) ** 2 - (cur_u - U_STAR_SWEETSPOT) ** 2)
        )

        accept = np.log(rng.random(n_chains)) < delta_e
        if np.any(accept):
            acc_idx = np.where(accept)[0]
            in_set[acc_idx, old_ball[acc_idx]] = False
            in_set[acc_idx, new_ball[acc_idx]] = True
            cur[acc_idx, slot[acc_idx]] = new_ball[acc_idx]
            cur_e[acc_idx] += delta_e[acc_idx]
            cur_u[acc_idx] = new_u[acc_idx]

        if step >= n_burn and (step - n_burn + 1) % thin == 0:
            s_copy = np.sort(cur, axis=1).astype(np.int16)
            kept_samples.append(s_copy)
            kept_energies.append(cur_e.copy())

    return np.vstack(kept_samples), np.concatenate(kept_energies)


def sample_additional_given_main_batch(
    main_samples: np.ndarray,
    gamma_w: np.ndarray,
    prev_main: np.ndarray,
    alpha_add_t: np.ndarray,
    adj1_mask: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample Additional ball a^{(b)} ~ P(a | W^{(b)}, H) and compute exact marginal P(a | H).

    Vectorized across B main-6 posterior draws.
    Returns:
      add_draws: (B,) int16 sampled Additional balls
      p_add_marg: (49,) exact Rao-Blackwellized marginal Additional probability P(a | H)
    """
    B = main_samples.shape[0]
    # Build binary (B, 49) mask of main_samples
    in_main = np.zeros((B, N_BALLS), dtype=bool)
    b_idx = np.arange(B)
    in_main[b_idx[:, None], main_samples] = True

    prev_ind = np.zeros(N_BALLS, dtype=np.float64)
    prev_ind[prev_main] = 1.0

    # Base score per ball (depends only on ball index, not W)
    base_logit = gamma_w[0] * alpha_add_t + gamma_w[1] * prev_ind  # (49,)

    # Adjacency to W^{(b)}: (B, 49) bool
    # Ball i is adjacent to W^{(b)} iff (i-1 in W^{(b)}) or (i+1 in W^{(b)})
    adj_to_main = np.zeros((B, N_BALLS), dtype=bool)
    adj_to_main[:, 1:] |= in_main[:, :-1]
    adj_to_main[:, :-1] |= in_main[:, 1:]

    logits = base_logit[None, :] + gamma_w[2] * adj_to_main.astype(np.float64)
    logits[in_main] = -1e9  # Mask out Main-6 balls

    lse = logsumexp(logits, axis=1, keepdims=True)
    probs = np.exp(logits - lse)
    probs[in_main] = 0.0

    # Rao-Blackwellized marginal P(a | H)
    p_add_marg = probs.mean(axis=0)
    p_add_marg /= p_add_marg.sum()

    # Vectorized categorical sampling via CDF
    cdf = np.cumsum(probs, axis=1)
    cdf[:, -1] = 1.0
    u = rng.random((B, 1))
    add_draws = (cdf < u).sum(axis=1).astype(np.int16)
    return add_draws, p_add_marg


def evaluate_tickets_against_posterior(
    tickets: np.ndarray,
    post_bin_main: np.ndarray,
    post_bin_add: np.ndarray,
) -> dict[str, np.ndarray]:
    """Evaluate candidate tickets (M, 6) against B posterior (W, a) draws.

    Returns dict of arrays (length M):
      p_hit3plus: P(|S intersect W| >= 3)  (any prize Group 1..7)
      p_gr5:      P(4 main only)           ($50)
      p_gr6:      P(3 main + Add)          ($25)
      p_gr7:      P(3 main only)           ($10)
      p_top4:     P(Group 1..4 pari-mutuel: 4+Add, 5, 5+Add, 6)
      efp:        Expected Fixed-Prize Value ($/ticket across Gr 5/6/7)
      exp_matches: E[|S intersect W|]
    """
    m = tickets.shape[0]
    B = post_bin_main.shape[0]
    t_bin = np.zeros((m, N_BALLS), dtype=np.float32)
    t_bin[np.arange(m)[:, None], tickets] = 1.0

    # Matrix multiply: (M, 49) @ (49, B) -> (M, B)
    main_hits = t_bin @ post_bin_main.T  # values in 0..6
    add_hits = t_bin @ post_bin_add.T    # values in 0..1

    p_gr7 = np.mean((main_hits == 3) & (add_hits == 0), axis=1)
    p_gr6 = np.mean((main_hits == 3) & (add_hits == 1), axis=1)
    p_gr5 = np.mean((main_hits == 4) & (add_hits == 0), axis=1)
    p_top4 = np.mean((main_hits >= 5) | ((main_hits == 4) & (add_hits == 1)), axis=1)
    p_hit3plus = np.mean(main_hits >= 3, axis=1)
    efp = PRIZE_GROUP5 * p_gr5 + PRIZE_GROUP6 * p_gr6 + PRIZE_GROUP7 * p_gr7
    exp_matches = np.mean(main_hits, axis=1)

    return {
        "p_hit3plus": p_hit3plus,
        "p_gr5": p_gr5,
        "p_gr6": p_gr6,
        "p_gr7": p_gr7,
        "p_top4": p_top4,
        "efp": efp,
        "exp_matches": exp_matches,
    }


def optimize_top_tickets(
    post_main_opt: np.ndarray,
    post_main_eval: np.ndarray,
    post_add_eval: np.ndarray,
    p_marg: np.ndarray,
    p_add_marg: np.ndarray,
    vert_mask: np.ndarray,
    horiz_mask: np.ndarray,
    u_std: np.ndarray,
    n_top: int = 5,
    max_overlap: int = 4,
    seed: int = 777,
) -> list[dict]:
    """Find Top N diverse Main-6 tickets maximizing Expected Fixed-Prize Value (EFP)
    + Hit-Rate P(|S intersect W| >= 3) WITHOUT Monte Carlo optimizer's curse.

    1. Computes exact low-variance first- and second-order inclusion probabilities
       (p_i and P_pair[i,j] = P(i,j in W)) on post_main_opt (60,000 MCMC draws).
    2. Runs steepest-ascent 1-ball swap local search on the smooth moment objective
       J(S) = sum_{i in S} p_i + 2.2 * sum_{i<j in S} P_pair[i,j] + 0.12 * sum_{i in S} p_add_i,
       which targets high expected matches AND positive pairwise co-inclusion (right-tail
       variance boost for >=3 hits) with negligible sampling variance.
    3. Evaluates all unique local optima on a COMPLETELY INDEPENDENT held-out
       post_main_eval / post_add_eval sample (100,000 MCMC draws) for unbiased EFP & Hit(>=3).
    """
    rng = np.random.default_rng(seed)
    B_opt = post_main_opt.shape[0]
    opt_bin = np.zeros((B_opt, N_BALLS), dtype=np.float32)
    opt_bin[np.arange(B_opt)[:, None], post_main_opt] = 1.0

    # Exact low-variance marginal & pairwise inclusion matrices from optimization sample
    p1 = opt_bin.mean(axis=0).astype(np.float64)
    p2 = ((opt_bin.T @ opt_bin) / float(B_opt)).astype(np.float64)
    np.fill_diagonal(p2, 0.0)

    p_i = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 3, 4])
    p_j = np.array([1, 2, 3, 4, 5, 2, 3, 4, 5, 3, 4, 5, 4, 5, 5])

    def smooth_moment_score(tickets: np.ndarray) -> np.ndarray:
        s1 = p1[tickets].sum(axis=1)
        s2 = p2[tickets[:, p_i], tickets[:, p_j]].sum(axis=1)
        sa = p_add_marg[tickets].sum(axis=1)
        return s1 + 2.2 * s2 + 0.12 * sa

    # 1. Build diverse seed pool (2,000 candidates)
    top18 = np.argsort(p_marg)[::-1][:18]
    cands = [np.sort(top18[:6])]
    w18 = p_marg[top18] ** 2
    w18 /= w18.sum()
    for _ in range(1000):
        pick = rng.choice(top18, size=6, replace=False, p=w18)
        pick.sort()
        cands.append(pick)
    idx_post = rng.choice(B_opt, size=min(800, B_opt), replace=False)
    for idx in idx_post:
        cands.append(post_main_opt[idx])
    top24 = set(np.argsort(p_marg)[::-1][:24].tolist())
    v_pairs = [(a, a + 9) for a in range(N_BALLS - 9) if a in top24 and (a + 9) in top24]
    if len(v_pairs) >= 2:
        for _ in range(400):
            s = set()
            for k_idx in rng.permutation(len(v_pairs)):
                a, b = v_pairs[k_idx]
                if a not in s and b not in s and len(s) <= 4:
                    s.add(a)
                    s.add(b)
                if len(s) == 6:
                    break
            if len(s) < 6:
                for x in top18.tolist():
                    if x not in s:
                        s.add(x)
                    if len(s) == 6:
                        break
            if len(s) == 6:
                cands.append(np.array(sorted(s), dtype=np.int16))

    cand_arr = np.unique(np.asarray(cands, dtype=np.int16), axis=0)
    cand_scores = smooth_moment_score(cand_arr)
    seed_order = np.argsort(cand_scores)[::-1][:60]

    # 2. Steepest-ascent 1-ball swap local search on the smooth moment objective
    refined = {}
    for idx in seed_order:
        cur = cand_arr[idx].copy()
        cur_score = float(cand_scores[idx])
        for _ in range(10):
            in_cur = set(cur.tolist())
            outside = [b for b in range(N_BALLS) if b not in in_cur]
            neighbors = np.empty((6 * len(outside), 6), dtype=np.int16)
            row_i = 0
            for pos in range(6):
                for nb in outside:
                    cand = cur.copy()
                    cand[pos] = nb
                    cand.sort()
                    neighbors[row_i] = cand
                    row_i += 1
            n_scores = smooth_moment_score(neighbors)
            best_n = int(np.argmax(n_scores))
            if n_scores[best_n] > cur_score + 1e-8:
                cur = neighbors[best_n].copy()
                cur_score = float(n_scores[best_n])
            else:
                break
        key = tuple(int(x) for x in cur)
        if key not in refined:
            refined[key] = cur_score

    # Also keep top 40 diverse high-scoring seeds directly so diverse alternatives exist
    for idx in seed_order[:40]:
        key = tuple(int(x) for x in cand_arr[idx])
        if key not in refined:
            refined[key] = float(cand_scores[idx])

    # 3. Unbiased evaluation on COMPLETELY INDEPENDENT held-out MCMC sample (100,000 draws)
    B_eval = post_main_eval.shape[0]
    eval_bin_main = np.zeros((B_eval, N_BALLS), dtype=np.float32)
    eval_bin_main[np.arange(B_eval)[:, None], post_main_eval] = 1.0
    eval_bin_add = np.zeros((B_eval, N_BALLS), dtype=np.float32)
    eval_bin_add[np.arange(B_eval), post_add_eval] = 1.0

    opt_tickets = np.array(list(refined.keys()), dtype=np.int16)
    opt_moment = smooth_moment_score(opt_tickets)
    opt_ev = evaluate_tickets_against_posterior(opt_tickets, eval_bin_main, eval_bin_add)
    # Rank primarily by the noise-free moment objective (verified by independent held-out EFP)
    rank_order = np.argsort(opt_moment)[::-1]

    # 4. Greedy diverse selection (Ticket #1 is unconstrained global optimum)
    selected = []
    for idx in rank_order:
        t_arr = opt_tickets[idx]
        t_set = set(t_arr.tolist())
        if all(len(t_set & set(sel["balls_0"])) <= max_overlap for sel in selected):
            balls_1 = [int(x + 1) for x in t_arr]
            v_links = [
                [int(t_arr[i] + 1), int(t_arr[j] + 1)]
                for i in range(6)
                for j in range(i + 1, 6)
                if vert_mask[t_arr[i], t_arr[j]] > 0.5
            ]
            h_links = [
                [int(t_arr[i] + 1), int(t_arr[j] + 1)]
                for i in range(6)
                for j in range(i + 1, 6)
                if horiz_mask[t_arr[i], t_arr[j]] > 0.5
            ]
            u_val = float(u_std[t_arr].sum())
            n_pop = int(sum(1 for x in t_arr if u_std[x] > 0))
            selected.append(
                {
                    "rank": len(selected) + 1,
                    "balls_0": t_arr.tolist(),
                    "balls": balls_1,
                    "p_hit3plus": float(opt_ev["p_hit3plus"][idx]),
                    "p_gr5": float(opt_ev["p_gr5"][idx]),
                    "p_gr6": float(opt_ev["p_gr6"][idx]),
                    "p_gr7": float(opt_ev["p_gr7"][idx]),
                    "p_top4": float(opt_ev["p_top4"][idx]),
                    "efp": float(opt_ev["efp"][idx]),
                    "exp_matches": float(opt_ev["exp_matches"][idx]),
                    "vert_links": v_links,
                    "horiz_links": h_links,
                    "u_sum": u_val,
                    "n_popular": n_pop,
                    "n_edge": 6 - n_pop,
                    "sum6": int(sum(balls_1)),
                    "odd_count": int(sum(1 for b in balls_1 if b % 2 == 1)),
                }
            )
            if len(selected) >= n_top:
                break
    # Order final diverse Top-5 cleanly by unbiased held-out EFP (descending)
    selected.sort(key=lambda x: (x["efp"], x["p_hit3plus"]), reverse=True)
    for r_i, item in enumerate(selected, 1):
        item["rank"] = r_i
    return selected


# ---------------------------------------------------------------------------
# Fast Analytical Uniform Benchmark for Toto Fixed Prizes
# ---------------------------------------------------------------------------
def exact_uniform_toto_metrics() -> dict[str, float]:
    """Exact theoretical probabilities and fixed-prize EV under Uniform 6/49."""
    total = math.comb(49, 6)
    p_gr7 = math.comb(6, 3) * math.comb(42, 3) / total
    p_gr6 = math.comb(6, 3) * 1 * math.comb(42, 2) / total
    p_gr5 = math.comb(6, 4) * math.comb(42, 2) / total
    p_top4 = (
        math.comb(6, 4) * math.comb(42, 1)
        + math.comb(6, 5) * math.comb(42, 1)
        + math.comb(6, 5) * 1
        + 1
    ) / total
    p_hit3plus = p_gr7 + p_gr6 + p_gr5 + p_top4
    efp = PRIZE_GROUP5 * p_gr5 + PRIZE_GROUP6 * p_gr6 + PRIZE_GROUP7 * p_gr7
    ll_ball = -(P0_MAIN * math.log(P0_MAIN) + (1.0 - P0_MAIN) * math.log(1.0 - P0_MAIN))
    brier_ball = P0_MAIN * (1.0 - P0_MAIN)
    return {
        "p_hit3plus": p_hit3plus,
        "p_gr5": p_gr5,
        "p_gr6": p_gr6,
        "p_gr7": p_gr7,
        "p_top4": p_top4,
        "efp": efp,
        "ll_ball": ll_ball,
        "brier_ball": brier_ball,
        "ll_add_cond": math.log(43.0),
        "top5_add_hit": 5.0 / 43.0,
    }


def score_ticket_on_real_draw(ticket_0: np.ndarray, draw_main_0: np.ndarray, draw_add_0: int) -> tuple[int, float, str]:
    """Score a single 6-ball ticket against an actual historical draw."""
    t_set = set(int(x) for x in ticket_0)
    m_hits = len(t_set & set(int(x) for x in draw_main_0))
    a_hit = int(draw_add_0) in t_set
    if m_hits == 6:
        return 1, 0.0, "G1"
    if m_hits == 5 and a_hit:
        return 1, 0.0, "G2"
    if m_hits == 5:
        return 1, 0.0, "G3"
    if m_hits == 4 and a_hit:
        return 1, 0.0, "G4"
    if m_hits == 4:
        return 1, PRIZE_GROUP5, "G5"
    if m_hits == 3 and a_hit:
        return 1, PRIZE_GROUP6, "G6"
    if m_hits == 3:
        return 1, PRIZE_GROUP7, "G7"
    return 0, 0.0, "None"


# ---------------------------------------------------------------------------
# Strict Walk-Forward Out-of-Sample Backtest (Last 500 Draws)
# ---------------------------------------------------------------------------
def run_walk_forward_backtest(
    df,
    main_idx: np.ndarray,
    add_idx: np.ndarray,
    bin_main: np.ndarray,
    is_monday_arr: np.ndarray,
    states: dict[str, np.ndarray],
    phi_all: np.ndarray,
    vert_mask: np.ndarray,
    horiz_mask: np.ndarray,
    adj1_mask: np.ndarray,
    u_std: np.ndarray,
    oos_start: int = 750,
    warmup: int = 200,
    refit_every: int = 25,
    l2_main: float = 40.0,
    l2_add: float = 8.0,
    n_mc_eval: int = 16000,
) -> dict:
    """Strictly causal expanding-window walk-forward backtest over draws oos_start..N-1.

    Evaluates 3 parameter variants strictly out-of-sample against Uniform:
      - empirical: pure data-fitted regularized Boltzmann weights
      - mild_hook: empirical + mild popularity-hook tilt (db1=+0.08, db2=+0.015)
      - strong_hook: empirical + strong near-miss hook (db1=+0.18, db2=+0.035)
    """
    n_draws = len(df)
    n_oos = n_draws - oos_start
    rng_eval = np.random.default_rng(9991)
    # Fixed independent evaluation bank of uniform 6-ball subsets (16,000)
    eval_bank = sample_uniform_subsets(n_mc_eval, rng_eval)
    eval_bin = np.zeros((n_mc_eval, N_BALLS), dtype=np.float32)
    eval_bin[np.arange(n_mc_eval)[:, None], eval_bank] = 1.0

    # Precompute static part of eval_bank features (vert, horiz, u_sum, -(u-U*)^2)
    p_i = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 3, 4])
    p_j = np.array([1, 2, 3, 4, 5, 2, 3, 4, 5, 3, 4, 5, 4, 5, 5])
    eb_a = eval_bank[:, p_i]
    eb_b = eval_bank[:, p_j]
    static_vert = vert_mask[eb_a, eb_b].sum(axis=1)
    static_horiz = horiz_mask[eb_a, eb_b].sum(axis=1)
    static_u = u_std[eval_bank].sum(axis=1)
    static_quad = -((static_u - U_STAR_SWEETSPOT) ** 2)

    scenarios = {
        "empirical": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        "mild_hook": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.08, 0.015]),
        "strong_hook": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.18, 0.035]),
    }

    per_scen = {
        name: {
            "ll_ball": np.zeros(n_oos),
            "brier_ball": np.zeros(n_oos),
            "subset_ll_lift": np.zeros(n_oos),
            "t1_hit": np.zeros(n_oos, dtype=int),
            "t1_prize": np.zeros(n_oos),
            "t1_groups": {"G1": 0, "G2": 0, "G3": 0, "G4": 0, "G5": 0, "G6": 0, "G7": 0, "None": 0},
            "t5_hits": np.zeros(n_oos, dtype=int),
            "t5_prize": np.zeros(n_oos),
            "t5_groups": {"G1": 0, "G2": 0, "G3": 0, "G4": 0, "G5": 0, "G6": 0, "G7": 0, "None": 0},
        }
        for name in scenarios
    }
    unif_ll_ball = np.zeros(n_oos)
    unif_brier_ball = np.zeros(n_oos)
    add_ll_model = np.zeros(n_oos)
    add_ll_unif = np.full(n_oos, math.log(43.0))
    add_top5_hit = np.zeros(n_oos, dtype=int)

    fold_w_main = []
    fold_g_add = []
    w_cur = None
    g_cur = None

    for k_step, t in enumerate(range(oos_start, n_draws)):
        # Causal refit every refit_every draws using ONLY draws warmup .. t-1
        if k_step % refit_every == 0:
            w_cur, _ = fit_boltzmann_main(phi_all[warmup:t], l2_lambda=l2_main)
            g_cur = fit_additional_head(main_idx, add_idx, states["alpha_add"], adj1_mask, warmup, t, l2_lambda=l2_add)
            fold_w_main.append(w_cur.copy())
            fold_g_add.append(g_cur.copy())

        y_t = bin_main[t].astype(np.float64)
        # Uniform per-ball log-loss and Brier on draw t
        unif_ll_ball[k_step] = -np.mean(y_t * math.log(P0_MAIN) + (1.0 - y_t) * math.log(1.0 - P0_MAIN))
        unif_brier_ball[k_step] = float(np.mean((y_t - P0_MAIN) ** 2))

        # Additional-ball OOS conditional evaluation
        p_add_t = predict_add_conditional(g_cur, main_idx[t], main_idx[t - 1], states["alpha_add"][t], adj1_mask)
        p_true_add = max(float(p_add_t[add_idx[t]]), 1e-12)
        add_ll_model[k_step] = -math.log(p_true_add)
        top5_add_t = np.argsort(p_add_t)[::-1][:5]
        add_top5_hit[k_step] = int(add_idx[t] in top5_add_t)

        # Build dynamic features on eval_bank for draw t
        a_eb = states["alpha_eb"][t]
        z_r = states["z_rec"][t]
        r_p = states["res_pair"][t]
        is_mon = float(is_monday_arr[t])

        dyn_eb = a_eb[eval_bank].sum(axis=1)
        dyn_rec = z_r[eval_bank].sum(axis=1)
        dyn_res = r_p[eb_a, eb_b].sum(axis=1, dtype=np.float64)

        phi_obs_t = phi_all[t, 0, :].astype(np.float64)

        for name, delta_w in scenarios.items():
            w_eff = w_cur + delta_w
            e_bank = (
                w_eff[0] * dyn_eb
                + w_eff[1] * dyn_rec
                + w_eff[2] * static_vert
                + (w_eff[3] + w_eff[4] * is_mon) * static_horiz
                + w_eff[5] * dyn_res
                + w_eff[6] * static_u
                + w_eff[7] * static_quad
            )
            e_obs = float(np.dot(w_eff, phi_obs_t))

            # Log(Z_t / C(49,6)) via importance sampling
            log_z_ratio = float(logsumexp(e_bank) - math.log(n_mc_eval))
            per_scen[name]["subset_ll_lift"][k_step] = e_obs - log_z_ratio

            # Importance weights -> marginal ball probabilities P_t(i in S)
            iw = np.exp(e_bank - logsumexp(e_bank)).astype(np.float32)
            p_marg = (iw @ eval_bin).astype(np.float64)
            p_marg = np.clip(p_marg, 1e-6, 1.0 - 1e-6)

            per_scen[name]["ll_ball"][k_step] = float(
                -np.mean(y_t * np.log(p_marg) + (1.0 - y_t) * np.log(1.0 - p_marg))
            )
            per_scen[name]["brier_ball"][k_step] = float(np.mean((y_t - p_marg) ** 2))

            # Construct Top-1 and diverse Top-5 tickets for draw t causally
            cand_score = (eval_bin @ p_marg.astype(np.float32)) + 0.08 * e_bank.astype(np.float32)
            top_idx_order = np.argsort(cand_score)[::-1]

            chosen_t = []
            for ci in top_idx_order:
                cand_s = eval_bank[ci]
                c_set = set(cand_s.tolist())
                if all(len(c_set & set(prev_s.tolist())) <= 4 for prev_s in chosen_t):
                    chosen_t.append(cand_s)
                    if len(chosen_t) == 5:
                        break

            # Score Top-1 ticket
            hit1, pr1, gr1 = score_ticket_on_real_draw(chosen_t[0], main_idx[t], int(add_idx[t]))
            per_scen[name]["t1_hit"][k_step] = hit1
            per_scen[name]["t1_prize"][k_step] = pr1
            per_scen[name]["t1_groups"][gr1] += 1

            # Score Top-5 ticket portfolio ($5/draw -> report per-$1 return!)
            h5_sum = 0
            p5_sum = 0.0
            for tk in chosen_t:
                h_k, pr_k, gr_k = score_ticket_on_real_draw(tk, main_idx[t], int(add_idx[t]))
                h5_sum += h_k
                p5_sum += pr_k
                per_scen[name]["t5_groups"][gr_k] += 1
            per_scen[name]["t5_hits"][k_step] = h5_sum
            per_scen[name]["t5_prize"][k_step] = p5_sum

    # Summarize backtest results cleanly
    unif_exact = exact_uniform_toto_metrics()
    # Monte Carlo empirical SE for 500 draws of 1 ticket and 5 tickets under Uniform
    rng_u = np.random.default_rng(12345)
    u_t1_prizes = []
    u_t5_prizes = []
    for _ in range(400):
        # Simulate 500 draws of 1 random ticket & 5 random tickets against actual OOS draws
        # Actually exact analytical variance per draw for 1 random ticket:
        # E[X] = 0.2411, E[X^2] = 2500*p5 + 625*p6 + 100*p7
        pass
    var_1ticket = (
        (PRIZE_GROUP5 ** 2) * unif_exact["p_gr5"]
        + (PRIZE_GROUP6 ** 2) * unif_exact["p_gr6"]
        + (PRIZE_GROUP7 ** 2) * unif_exact["p_gr7"]
        - unif_exact["efp"] ** 2
    )
    se_efp_500_t1 = math.sqrt(var_1ticket / n_oos)
    se_efp_500_t5 = math.sqrt(var_1ticket / (5 * n_oos))
    se_hit_500_t1 = math.sqrt(unif_exact["p_hit3plus"] * (1.0 - unif_exact["p_hit3plus"]) / n_oos)
    se_hit_500_t5 = math.sqrt(unif_exact["p_hit3plus"] * (1.0 - unif_exact["p_hit3plus"]) / (5 * n_oos))

    draw_nums_oos = df["draw"].iloc[oos_start:].astype(int).tolist()
    dates_oos = df["date"].iloc[oos_start:].dt.strftime("%Y-%m-%d").tolist()

    summary = {
        "n_oos": n_oos,
        "oos_start_draw": draw_nums_oos[0],
        "oos_end_draw": draw_nums_oos[-1],
        "oos_start_date": dates_oos[0],
        "oos_end_date": dates_oos[-1],
        "refit_every": refit_every,
        "n_folds": len(fold_w_main),
        "uniform": {
            "ll_ball": float(unif_ll_ball.mean()),
            "brier_ball": float(unif_brier_ball.mean()),
            "subset_ll_lift_mean": 0.0,
            "subset_ll_lift_cum": 0.0,
            "add_ll": float(add_ll_unif.mean()),
            "add_top5_hit": unif_exact["top5_add_hit"],
            "exact_hit_rate": unif_exact["p_hit3plus"],
            "exact_efp_per_dollar": unif_exact["efp"],
            "se_efp_t1": se_efp_500_t1,
            "se_efp_t5": se_efp_500_t5,
            "se_hit_t1": se_hit_500_t1,
            "se_hit_t5": se_hit_500_t5,
        },
        "additional_model": {
            "add_ll": float(add_ll_model.mean()),
            "add_ll_diff_vs_unif": float(add_ll_unif.mean() - add_ll_model.mean()),
            "add_cum_ll_gain": float(np.sum(add_ll_unif - add_ll_model)),
            "add_top5_hit": float(add_top5_hit.mean()),
            "add_top5_count": int(add_top5_hit.sum()),
        },
        "scenarios": {},
        "series": {
            "draws": draw_nums_oos,
            "dates": dates_oos,
            "unif_cum_efp_t5_per_dollar": [round(unif_exact["efp"] * (i + 1), 3) for i in range(n_oos)],
        },
        "fold_weights_main_mean": np.mean(fold_w_main, axis=0).tolist(),
        "fold_weights_main_std": np.std(fold_w_main, axis=0).tolist(),
        "fold_weights_add_mean": np.mean(fold_g_add, axis=0).tolist(),
        "fold_weights_add_std": np.std(fold_g_add, axis=0).tolist(),
    }

    for name, d in per_scen.items():
        cum_sub_lift = np.cumsum(d["subset_ll_lift"])
        # Positive ll_adv_bps means model has LOWER (better) log-loss than uniform
        cum_ll_adv_bps = np.cumsum((unif_ll_ball - d["ll_ball"]) * 10000.0)
        cum_t5_ret_per_dollar = np.cumsum(d["t5_prize"] / 5.0)

        t1_hit_rate = float(d["t1_hit"].mean())
        t1_ret = float(d["t1_prize"].mean())
        t5_hit_rate = float(d["t5_hits"].sum() / (5.0 * n_oos))
        t5_ret = float(d["t5_prize"].sum() / (5.0 * n_oos))

        summary["scenarios"][name] = {
            "ll_ball": float(d["ll_ball"].mean()),
            "ll_ball_diff_bps": float((unif_ll_ball.mean() - d["ll_ball"].mean()) * 10000.0),
            "brier_ball": float(d["brier_ball"].mean()),
            "brier_diff_bps": float((unif_brier_ball.mean() - d["brier_ball"].mean()) * 10000.0),
            "subset_ll_lift_mean": float(d["subset_ll_lift"].mean()),
            "subset_ll_lift_cum": float(cum_sub_lift[-1]),
            "t1_hit_rate": t1_hit_rate,
            "t1_hits_total": int(d["t1_hit"].sum()),
            "t1_efp_per_dollar": t1_ret,
            "t1_total_dollars": float(d["t1_prize"].sum()),
            "t1_groups": d["t1_groups"],
            "t5_hit_rate": t5_hit_rate,
            "t5_hits_total": int(d["t5_hits"].sum()),
            "t5_efp_per_dollar": t5_ret,
            "t5_total_dollars": float(d["t5_prize"].sum()),
            "t5_groups": d["t5_groups"],
        }
        # Downsample series slightly (every 2 draws + last) to keep HTML nimble while super crisp
        idx_ds = list(range(0, n_oos, 2))
        if idx_ds[-1] != n_oos - 1:
            idx_ds.append(n_oos - 1)
        summary["series"][f"{name}_cum_sub_lift"] = [round(float(cum_sub_lift[i]), 4) for i in idx_ds]
        summary["series"][f"{name}_cum_ll_bps"] = [round(float(cum_ll_adv_bps[i]), 3) for i in idx_ds]
        summary["series"][f"{name}_cum_t5_ret"] = [round(float(cum_t5_ret_per_dollar[i]), 3) for i in idx_ds]

    # Match downsampled x-axis
    idx_ds = list(range(0, n_oos, 2))
    if idx_ds[-1] != n_oos - 1:
        idx_ds.append(n_oos - 1)
    summary["series"]["draws_ds"] = [draw_nums_oos[i] for i in idx_ds]
    summary["series"]["dates_ds"] = [dates_oos[i] for i in idx_ds]
    summary["series"]["unif_cum_t5_ret_ds"] = [round(unif_exact["efp"] * (i + 1), 3) for i in idx_ds]
    return summary


def next_toto_draw_info_py(last_draw_num: int, last_date) -> dict:
    """Compute next standard Singapore Toto draw (Monday/Thursday) from the latest draw."""
    dow = last_date.weekday()  # 0=Mon, 1=Tue, 2=Wed, 3=Thu, 4=Fri, 5=Sat, 6=Sun
    add_days = {0: 3, 1: 2, 2: 1, 3: 4, 4: 3, 5: 2, 6: 1}[dow]
    nxt = last_date + timedelta(days=add_days)
    day_name = nxt.day_name()
    return {
        "draw": int(last_draw_num) + 1,
        "date": nxt.strftime("%Y-%m-%d"),
        "dayName": day_name,
        "dayShort": day_name[:3],
        "isMonday": day_name == "Monday",
        "isThursday": day_name == "Thursday",
    }


def compute_empirical_summary_stats(
    main_idx: np.ndarray,
    add_idx: np.ndarray,
    vert_mask: np.ndarray,
    adj1_mask: np.ndarray,
) -> dict:
    """Compute live empirical summary statistics across all loaded draws."""
    n = main_idx.shape[0]
    p_i = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 3, 4])
    p_j = np.array([1, 2, 3, 4, 5, 2, 3, 4, 5, 3, 4, 5, 4, 5, 5])
    v_counts = vert_mask[main_idx[:, p_i], main_idx[:, p_j]].sum(axis=1)
    exp_vert = 40.0 * (K_MAIN * (K_MAIN - 1)) / (N_BALLS * (N_BALLS - 1))
    obs_vert = float(v_counts.mean())
    se_vert = float(v_counts.std(ddof=1) / math.sqrt(max(n, 2)))
    z_vert = (obs_vert - exp_vert) / max(se_vert, 1e-9)

    obs_m2a = int(sum(int(add_idx[t]) in main_idx[t - 1] for t in range(1, n)))
    exp_m2a = (n - 1) * P0_MAIN
    sd_m2a = math.sqrt(max(n - 1, 1) * P0_MAIN * (1.0 - P0_MAIN))
    z_m2a = (obs_m2a - exp_m2a) / max(sd_m2a, 1e-9)

    adj_hits = np.array([int(adj1_mask[add_idx[t], main_idx[t]].sum() > 0) for t in range(n)], dtype=np.float64)
    exp_adj = float(
        np.mean([
            np.sum(adj1_mask[:, main_idx[t]].sum(axis=1) > 0) - np.sum(adj1_mask[main_idx[t]][:, main_idx[t]].sum(axis=1) > 0)
            for t in range(n)
        ]) / 43.0
    )
    obs_adj = float(adj_hits.mean())
    z_adj = (obs_adj - exp_adj) / math.sqrt(max(exp_adj * (1.0 - exp_adj) / max(n, 1), 1e-12))

    return {
        "n_draws": n,
        "obs_vert_mean": round(obs_vert, 4),
        "exp_vert_mean": round(exp_vert, 4),
        "z_vert": round(float(z_vert), 2),
        "obs_m2a": obs_m2a,
        "exp_m2a": round(float(exp_m2a), 1),
        "z_m2a": round(float(z_m2a), 2),
        "obs_adj_add": round(obs_adj, 4),
        "exp_adj_add": round(exp_adj, 4),
        "z_adj_add": round(float(z_adj), 2),
    }


# ---------------------------------------------------------------------------
# Next-Draw Predictions Across 3 Hook Rigging Scenarios
# ---------------------------------------------------------------------------
def build_next_draw_predictions(
    df,
    main_idx: np.ndarray,
    add_idx: np.ndarray,
    bin_main: np.ndarray,
    bin_add: np.ndarray,
    states: dict[str, np.ndarray],
    w_full: np.ndarray,
    g_full: np.ndarray,
    vert_mask: np.ndarray,
    horiz_mask: np.ndarray,
    adj1_mask: np.ndarray,
    u_std: np.ndarray,
    u_01: np.ndarray,
    pop_details: list[dict],
    live_stats: dict,
) -> dict:
    """Compute exact posterior marginal probabilities, Additional-ball predictions,
    and Top 5 optimized Main-6 tickets for the next Toto draw under 3 Hook scenarios.
    """
    n_draws = len(df)
    t_next = n_draws
    prev_main = main_idx[-1]
    prev_add = int(add_idx[-1])
    last_draw_num = int(df["draw"].iloc[-1])
    last_date = df["date"].iloc[-1]
    nxt = next_toto_draw_info_py(last_draw_num, last_date)
    is_monday_next = 1.0 if nxt["isMonday"] else 0.0
    first_draw_num = int(df["draw"].iloc[0])

    c_main_hist = bin_main.sum(axis=0)
    c_add_hist = bin_add.sum(axis=0)
    exp_m = n_draws * P0_MAIN
    sd_m = math.sqrt(n_draws * P0_MAIN * (1.0 - P0_MAIN))
    z_main_hist = (c_main_hist - exp_m) / sd_m
    exp_a = n_draws * P0_ADD
    sd_a = math.sqrt(n_draws * P0_ADD * (1.0 - P0_ADD))
    z_add_hist = (c_add_hist - exp_a) / sd_a

    dow_note = "Monday horizontal neutrality" if nxt["isMonday"] else f"{nxt['dayName']} horizontal suppression"
    scenario_defs = {
        "empirical": {
            "label": "Data-Fitted Empirical Only",
            "short_label": "Empirical Only",
            "delta_w": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            "description": (
                f"Pure L2-regularized Boltzmann conditional MLE fitted strictly on all {n_draws:,} historical draws "
                f"(#{first_draw_num}-#{last_draw_num}). Reflects only the weak empirical anomalies present in the loaded dataset "
                f"(+9 vertical links z={live_stats['z_vert']:+.2f}, EB frequency shrinkage, and {dow_note})."
            ),
        },
        "mild_hook": {
            "label": "Mild Hook Tilt",
            "short_label": "Mild Hook",
            "delta_w": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.08, 0.015]),
            "description": (
                "Data-fitted empirical weights augmented with a mild drum popularity-hook prior "
                "(+0.08 linear popularity tilt, +0.015 quadratic sweet-spot concentration around U*=+1.80), "
                "gently biasing draws toward birthday/center/lucky numbers while retaining edge coverage."
            ),
        },
        "strong_hook": {
            "label": "Strong Near-Miss Hook",
            "short_label": "Strong Hook",
            "delta_w": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.18, 0.035]),
            "description": (
                "Explicit rigged-drum scenario (+0.18 popularity tilt, +0.035 sweet-spot concentration around "
                "U*=+1.80) modeling a mechanism engineered to produce 3-4 popular + 2-3 edge balls per draw, "
                "maximizing small fixed-prize wins (Groups 5-7) and near-misses that keep players hooked."
            ),
        },
    }

    out_scenarios = {}
    for s_idx, (s_key, s_cfg) in enumerate(scenario_defs.items()):
        w_eff = w_full + s_cfg["delta_w"]

        # 1. Optimization MCMC posterior sample (4,000 chains x 15 kept = 60,000 exact draws)
        post_main_opt, _ = sample_posterior_mcmc(
            w_eff,
            states["alpha_eb"][t_next],
            states["z_rec"][t_next],
            states["res_pair"][t_next],
            is_monday_next,
            vert_mask,
            horiz_mask,
            u_std,
            n_chains=4000,
            n_burn=120,
            n_keep=15,
            thin=10,
            seed=4245 + s_idx * 101,
        )

        # 2. Independent held-out evaluation MCMC posterior (5,000 chains x 20 kept = 100,000 draws)
        #    Zero optimizer's curse for all reported Hit(>=3) and EFP/$1 metrics!
        post_main_eval, _ = sample_posterior_mcmc(
            w_eff,
            states["alpha_eb"][t_next],
            states["z_rec"][t_next],
            states["res_pair"][t_next],
            is_monday_next,
            vert_mask,
            horiz_mask,
            u_std,
            n_chains=5000,
            n_burn=120,
            n_keep=20,
            thin=10,
            seed=94245 + s_idx * 137,
        )
        B_eval = post_main_eval.shape[0]

        # Ultra-accurate marginal Main-6 ball probabilities (from 100,000 held-out draws)
        counts_post = np.bincount(post_main_eval.ravel(), minlength=N_BALLS)
        p_marg = counts_post / float(B_eval)

        # Sample paired Additional ball & exact Rao-Blackwellized marginal P(a | H)
        rng_add = np.random.default_rng(8800 + s_idx * 37)
        post_add_eval, p_add_marg = sample_additional_given_main_batch(
            post_main_eval,
            g_full,
            prev_main,
            states["alpha_add"][t_next],
            adj1_mask,
            rng_add,
        )

        # Optimize Top 5 diverse Main-6 tickets on opt sample, report unbiased metrics on eval sample
        top_tickets = optimize_top_tickets(
            post_main_opt,
            post_main_eval,
            post_add_eval,
            p_marg,
            p_add_marg,
            vert_mask,
            horiz_mask,
            u_std,
            n_top=5,
            max_overlap=4,
            seed=777 + s_idx * 19,
        )

        # Attach ticket-specific top conditional Additional ball prediction
        for tk in top_tickets:
            t_arr = np.array(tk["balls_0"], dtype=np.int32)
            p_add_cond = predict_add_conditional(g_full, t_arr, prev_main, states["alpha_add"][t_next], adj1_mask)
            top3_c = np.argsort(p_add_cond)[::-1][:3]
            tk["cond_top_add"] = [
                {"ball": int(b + 1), "prob": round(float(p_add_cond[b]), 5)} for b in top3_c
            ]
            del tk["balls_0"]

        # Posterior draw diagnostics (mean +9 links, mean U(S))
        p_i = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 3, 4])
        p_j = np.array([1, 2, 3, 4, 5, 2, 3, 4, 5, 3, 4, 5, 4, 5, 5])
        post_vert_mean = float(vert_mask[post_main_eval[:, p_i], post_main_eval[:, p_j]].sum(axis=1).mean())
        post_u_mean = float(u_std[post_main_eval].sum(axis=1).mean())

        # Top 5 Additional ball predictions (marginal)
        add_order = np.argsort(p_add_marg)[::-1]
        top5_add = []
        for rank_i, b in enumerate(add_order[:5], 1):
            top5_add.append(
                {
                    "rank": rank_i,
                    "ball": int(b + 1),
                    "prob": float(p_add_marg[b]),
                    "lift_vs_unif": float(p_add_marg[b] / P0_ADD),
                    "hist_add_count": int(c_add_hist[b]),
                    "hist_add_z": float(z_add_hist[b]),
                    "in_prev_main": bool(b in prev_main),
                }
            )

        # Suppressed balls from Draw #4244 Main 6
        suppressed_prev = []
        for b in prev_main:
            suppressed_prev.append(
                {
                    "ball": int(b + 1),
                    "prob": float(p_add_marg[b]),
                    "lift_vs_unif": float(p_add_marg[b] / P0_ADD),
                    "hist_add_count": int(c_add_hist[b]),
                }
            )

        # Per-ball detailed array (1..49)
        balls_data = []
        for b in range(N_BALLS):
            r, c = coords_9x6(b + 1)
            balls_data.append(
                {
                    "ball": b + 1,
                    "row": r,
                    "col": c,
                    "p_main": round(float(p_marg[b]), 6),
                    "lift_main": round(float(p_marg[b] / P0_MAIN), 4),
                    "p_add": round(float(p_add_marg[b]), 6),
                    "lift_add": round(float(p_add_marg[b] / P0_ADD), 4),
                    "u_std": round(float(u_std[b]), 3),
                    "u_01": round(float(u_01[b]), 3),
                    "tags": pop_details[b]["tags"],
                    "hist_main_count": int(c_main_hist[b]),
                    "hist_main_z": round(float(z_main_hist[b]), 2),
                    "hist_add_count": int(c_add_hist[b]),
                    "hist_add_z": round(float(z_add_hist[b]), 2),
                    "alpha_eb": round(float(states["alpha_eb"][t_next, b]), 4),
                    "z_rec": round(float(states["z_rec"][t_next, b]), 3),
                    "in_prev_main": bool(b in prev_main),
                }
            )

        out_scenarios[s_key] = {
            "key": s_key,
            "label": s_cfg["label"],
            "short_label": s_cfg["short_label"],
            "description": s_cfg["description"],
            "weights_main": [round(float(x), 5) for x in w_eff],
            "post_vert_mean": round(post_vert_mean, 4),
            "post_u_mean": round(post_u_mean, 3),
            "top_ball": int(np.argmax(p_marg) + 1),
            "top_ball_prob": round(float(np.max(p_marg)), 6),
            "min_ball": int(np.argmin(p_marg) + 1),
            "min_ball_prob": round(float(np.min(p_marg)), 6),
            "balls": balls_data,
            "top5_tickets": top_tickets,
            "top5_add": top5_add,
            "suppressed_prev": suppressed_prev,
        }

    return {
        "target_draw": nxt["draw"],
        "target_date": nxt["date"],
        "target_dow": nxt["dayName"],
        "prev_draw": last_draw_num,
        "prev_date": last_date.strftime("%Y-%m-%d"),
        "prev_dow": last_date.day_name(),
        "prev_main": [int(x + 1) for x in prev_main],
        "prev_add": prev_add + 1,
        "n_train_draws": n_draws,
        "train_first_draw": first_draw_num,
        "train_first_date": df["date"].iloc[0].strftime("%Y-%m-%d"),
        "u_star": U_STAR_SWEETSPOT,
        "scenarios": out_scenarios,
    }


# ---------------------------------------------------------------------------
# Standalone Interactive HTML Generator (100% Self-Contained, Live-Data Ready)
# ---------------------------------------------------------------------------
LIVE_MODEL2A_JS = r"""
// ===========================================================================
// Model 2A: Hybrid Fast-Path + Complete Live JS Recomputation Engine
// ===========================================================================
const EMBEDDED_PAYLOAD = window.__MODEL2A_EMBEDDED_PAYLOAD__;
const EMBEDDED_SIG = window.__MODEL2A_EMBEDDED_SIG__;

let DATA = EMBEDDED_PAYLOAD;
let CURRENT_DRAWS = [];
let CURRENT_NEXT = null;
let CURRENT_SOURCE = "Embedded PastData Snapshot";

let activeScen = "empirical";
let activeLayer = "p_main";
let activeTicketIdx = 0;
let activeChart = "sub_lift";

const N_BALLS = 49;
const K_MAIN = 6;
const P0_MAIN = 6 / 49;
const P0_ADD = 1 / 49;
const LOGIT_P0_MAIN = Math.log(P0_MAIN / (1 - P0_MAIN));
const PRIZE_G5 = 50.0;
const PRIZE_G6 = 25.0;
const PRIZE_G7 = 10.0;
const U_STAR = 1.80;
const PAIR_I = [0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 3, 4];
const PAIR_J = [1, 2, 3, 4, 5, 2, 3, 4, 5, 3, 4, 5, 4, 5, 5];

function fmtPct(v, d = 2) { return (v * 100).toFixed(d) + "%"; }
function fmtDollar(v, d = 4) { return "$" + v.toFixed(d); }
function fmtSigned(v, d = 3) { return (v >= 0 ? "+" : "") + v.toFixed(d); }

function heatColor(t) {
  t = Math.max(0, Math.min(1, t));
  const stops = [
    [23, 37, 84],
    [3, 105, 161],
    [14, 165, 233],
    [16, 185, 129],
    [245, 158, 11]
  ];
  const pos = t * (stops.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(stops.length - 1, lo + 1);
  const f = pos - lo;
  const r = Math.round(stops[lo][0] + f * (stops[hi][0] - stops[lo][0]));
  const g = Math.round(stops[lo][1] + f * (stops[hi][1] - stops[lo][1]));
  const b = Math.round(stops[lo][2] + f * (stops[hi][2] - stops[lo][2]));
  return `rgb(${r},${g},${b})`;
}

// ---------------------------------------------------------------------------
// Deterministic PRNG & Exact 9x6 Geometry + Popularity Prior (JS Mirror)
// ---------------------------------------------------------------------------
function mulberry32(seed) {
  let a = seed >>> 0;
  return function() {
    a |= 0;
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function buildGridMasksJS() {
  const vert = new Uint8Array(N_BALLS * N_BALLS);
  const horiz = new Uint8Array(N_BALLS * N_BALLS);
  const adj1 = new Uint8Array(N_BALLS * N_BALLS);
  for (let a = 1; a <= N_BALLS; a++) {
    const ra = Math.floor((a - 1) / 9), ca = (a - 1) % 9;
    for (let b = a + 1; b <= N_BALLS; b++) {
      const rb = Math.floor((b - 1) / 9), cb = (b - 1) % 9;
      if (b - a === 9) { vert[(a - 1) * 49 + (b - 1)] = 1; vert[(b - 1) * 49 + (a - 1)] = 1; }
      if (ra === rb && cb === ca + 1) { horiz[(a - 1) * 49 + (b - 1)] = 1; horiz[(b - 1) * 49 + (a - 1)] = 1; }
      if (b - a === 1) { adj1[(a - 1) * 49 + (b - 1)] = 1; adj1[(b - 1) * 49 + (a - 1)] = 1; }
    }
  }
  return { vert, horiz, adj1 };
}

function buildPopularityPrior9x6JS() {
  const raw = new Float64Array(N_BALLS);
  const details = [];
  for (let num = 1; num <= N_BALLS; num++) {
    const r = Math.floor((num - 1) / 9), c = (num - 1) % 9;
    let score = 0;
    const tags = [];
    if (num <= 12) { score += 0.48; tags.push("Month/Day (1-12)"); }
    else if (num <= 31) { score += 0.30; tags.push("Day (13-31)"); }
    if (r >= 1 && r <= 3 && c >= 2 && c <= 6) { score += 0.34; tags.push("Slip Center"); }
    score += 0.18 * Math.exp(-(((r - 2) * (r - 2)) / 3.5 + ((c - 4) * (c - 4)) / 7.0));
    const ld = num % 10;
    if (ld === 8) { score += 0.30; tags.push("Lucky *8"); }
    else if (ld === 7 || ld === 9) { score += 0.16; tags.push("Lucky *" + ld); }
    else if (ld === 4) { score -= 0.16; tags.push("Avoid *4"); }
    if (num === 11 || num === 22 || num === 33 || num === 44) { score += 0.14; tags.push("Double"); }
    if (num >= 41 && num <= 45) { score -= 0.28; tags.push("VOID-Adjacent"); }
    else if (num >= 46 && num <= 49) { score -= 0.36; tags.push("Row-6 Stub"); }
    raw[num - 1] = score;
    details.push({ ball: num, row: r, col: c, tags });
  }
  let mean = 0;
  for (let i = 0; i < N_BALLS; i++) mean += raw[i];
  mean /= N_BALLS;
  let vsum = 0;
  for (let i = 0; i < N_BALLS; i++) vsum += (raw[i] - mean) * (raw[i] - mean);
  const sd = Math.sqrt(vsum / N_BALLS);
  const uStd = new Float64Array(N_BALLS);
  let uMin = Infinity, uMax = -Infinity;
  for (let i = 0; i < N_BALLS; i++) {
    uStd[i] = (raw[i] - mean) / sd;
    if (uStd[i] < uMin) uMin = uStd[i];
    if (uStd[i] > uMax) uMax = uStd[i];
  }
  const u01 = new Float64Array(N_BALLS);
  for (let i = 0; i < N_BALLS; i++) u01[i] = (uStd[i] - uMin) / (uMax - uMin);
  return { uStd, u01, details };
}

function sampleUniform6Into(rng, pool, out, offset) {
  // Partial Fisher-Yates on 0..48
  for (let k = 0; k < 6; k++) {
    const j = k + Math.floor(rng() * (49 - k));
    const tmp = pool[k]; pool[k] = pool[j]; pool[j] = tmp;
  }
  // Insertion sort 6 elements into out[offset..offset+5]
  for (let k = 0; k < 6; k++) {
    const val = pool[k];
    let pos = k - 1;
    while (pos >= 0 && out[offset + pos] > val) {
      out[offset + pos + 1] = out[offset + pos];
      pos--;
    }
    out[offset + pos + 1] = val;
  }
  // Restore swapped elements is not needed as pool remains a valid permutation of 0..48!
}

function logSumExpArr(arr, start, len) {
  let m = -Infinity;
  for (let i = 0; i < len; i++) {
    const v = arr[start + i];
    if (v > m) m = v;
  }
  let s = 0;
  for (let i = 0; i < len; i++) s += Math.exp(arr[start + i] - m);
  return m + Math.log(s);
}

function solveLinearSystem(A, b, n) {
  // Gaussian elimination with partial pivoting (n <= 8)
  const M = new Float64Array(n * (n + 1));
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) M[r * (n + 1) + c] = A[r * n + c];
    M[r * (n + 1) + n] = b[r];
  }
  for (let col = 0; col < n; col++) {
    let piv = col, best = Math.abs(M[col * (n + 1) + col]);
    for (let r = col + 1; r < n; r++) {
      const av = Math.abs(M[r * (n + 1) + col]);
      if (av > best) { best = av; piv = r; }
    }
    if (best < 1e-12) return new Float64Array(n);
    if (piv !== col) {
      for (let c = col; c <= n; c++) {
        const t = M[col * (n + 1) + c];
        M[col * (n + 1) + c] = M[piv * (n + 1) + c];
        M[piv * (n + 1) + c] = t;
      }
    }
    const diag = M[col * (n + 1) + col];
    for (let r = col + 1; r < n; r++) {
      const factor = M[r * (n + 1) + col] / diag;
      for (let c = col; c <= n; c++) M[r * (n + 1) + c] -= factor * M[col * (n + 1) + c];
    }
  }
  const x = new Float64Array(n);
  for (let r = n - 1; r >= 0; r--) {
    let s = M[r * (n + 1) + n];
    for (let c = r + 1; c < n; c++) s -= M[r * (n + 1) + c] * x[c];
    x[r] = s / M[r * (n + 1) + r];
  }
  return x;
}

function computeResPairMatrix(cumMain, cumCooc, t, nonGridMask, nActivePairs, outMat) {
  const pPairUnif = 30.0 / (49.0 * 48.0);
  const tauPair = 300.0;
  const pHat = new Float64Array(49);
  for (let i = 0; i < 49; i++) pHat[i] = (cumMain[i] + 60.0 * P0_MAIN) / (t + 60.0);
  let rSum = 0;
  for (let i = 0; i < 49; i++) {
    for (let j = i + 1; j < 49; j++) {
      const idx = i * 49 + j;
      if (nonGridMask[idx]) {
        const eCount = t * pHat[i] * pHat[j] * (5.0 / 6.0) * (49.0 / 48.0);
        const val = Math.log((cumCooc[idx] + tauPair * pPairUnif) / (eCount + tauPair * pPairUnif));
        outMat[idx] = val;
        outMat[j * 49 + i] = val;
        rSum += 2 * val;
      } else {
        outMat[idx] = 0;
        outMat[j * 49 + i] = 0;
      }
    }
    outMat[i * 49 + i] = 0;
  }
  const rMean = rSum / Math.max(nActivePairs, 1);
  for (let idx = 0; idx < 2401; idx++) {
    if (nonGridMask[idx]) outMat[idx] -= rMean;
  }
}

function extractPhiOne(s0, s1, s2, s3, s4, s5, alphaEbT, zRecT, resPairT, isMon, vert, horiz, uStd, out, off) {
  const arr = [s0, s1, s2, s3, s4, s5];
  let f0 = 0, f1 = 0, f6 = 0;
  for (let k = 0; k < 6; k++) {
    const b = arr[k];
    f0 += alphaEbT[b];
    f1 += zRecT[b];
    f6 += uStd[b];
  }
  let nv = 0, nh = 0, rs = 0;
  for (let i = 0; i < 6; i++) {
    const bi = arr[i] * 49;
    for (let j = i + 1; j < 6; j++) {
      const idx = bi + arr[j];
      nv += vert[idx];
      nh += horiz[idx];
      rs += resPairT[idx];
    }
  }
  const du = f6 - U_STAR;
  out[off] = f0;
  out[off + 1] = f1;
  out[off + 2] = nv;
  out[off + 3] = nh;
  out[off + 4] = isMon * nh;
  out[off + 5] = rs;
  out[off + 6] = f6;
  out[off + 7] = -(du * du);
}

// ---------------------------------------------------------------------------
// Active-Set Damped Newton-Raphson for 8-Param Case-Control Boltzmann MLE
// ---------------------------------------------------------------------------
function fitBoltzmannMainJS(phiAll, tStartRel, tEndRel, kNeg, l2Lambda) {
  const D = 8;
  const K = 1 + kNeg;
  const T = tEndRel - tStartRel;
  // Compute feature stds on uniform negative controls
  const mean = new Float64Array(D);
  const sq = new Float64Array(D);
  const countNeg = T * kNeg;
  for (let t = tStartRel; t < tEndRel; t++) {
    const baseT = t * K * D;
    for (let k = 1; k < K; k++) {
      const base = baseT + k * D;
      for (let d = 0; d < D; d++) {
        const v = phiAll[base + d];
        mean[d] += v;
        sq[d] += v * v;
      }
    }
  }
  const regScales = new Float64Array(D);
  for (let d = 0; d < D; d++) {
    const m = mean[d] / countNeg;
    const v = Math.max(sq[d] / countNeg - m * m, 1e-12);
    regScales[d] = v;
  }

  const w = new Float64Array(D);
  const scores = new Float64Array(K);
  const probs = new Float64Array(K);

  function evalObjGradHess(wv, needHess) {
    let nll = 0;
    const grad = new Float64Array(D);
    const H = needHess ? new Float64Array(D * D) : null;
    const ep = new Float64Array(D);
    for (let t = tStartRel; t < tEndRel; t++) {
      const baseT = t * K * D;
      let maxS = -Infinity;
      for (let k = 0; k < K; k++) {
        const base = baseT + k * D;
        let s = 0;
        for (let d = 0; d < D; d++) s += phiAll[base + d] * wv[d];
        scores[k] = s;
        if (s > maxS) maxS = s;
      }
      let sumExp = 0;
      for (let k = 0; k < K; k++) {
        const e = Math.exp(scores[k] - maxS);
        probs[k] = e;
        sumExp += e;
      }
      const lse = maxS + Math.log(sumExp);
      nll -= (scores[0] - lse);
      const invS = 1.0 / sumExp;
      for (let d = 0; d < D; d++) ep[d] = 0;
      for (let k = 0; k < K; k++) {
        const pk = probs[k] * invS;
        probs[k] = pk;
        const base = baseT + k * D;
        for (let d = 0; d < D; d++) ep[d] += pk * phiAll[base + d];
      }
      for (let d = 0; d < D; d++) grad[d] += ep[d] - phiAll[baseT + d];
      if (needHess) {
        for (let k = 0; k < K; k++) {
          const pk = probs[k];
          const base = baseT + k * D;
          for (let a = 0; a < D; a++) {
            const da = phiAll[base + a] - ep[a];
            const pda = pk * da;
            const rowOff = a * D;
            for (let b = a; b < D; b++) H[rowOff + b] += pda * (phiAll[base + b] - ep[b]);
          }
        }
      }
    }
    let pen = 0;
    for (let d = 0; d < D; d++) {
      pen += 0.5 * l2Lambda * regScales[d] * wv[d] * wv[d];
      grad[d] += l2Lambda * regScales[d] * wv[d];
    }
    if (needHess) {
      for (let a = 0; a < D; a++) {
        H[a * D + a] += l2Lambda * regScales[a] + 1e-6;
        for (let b = a + 1; b < D; b++) H[b * D + a] = H[a * D + b];
      }
    }
    return { obj: nll + pen, grad, H };
  }

  for (let iter = 0; iter < 12; iter++) {
    const { obj, grad, H } = evalObjGradHess(w, true);
    // Active-set box constraints: w[0] >= 0 and w[7] >= 0
    const freeIdx = [];
    for (let d = 0; d < D; d++) {
      if ((d === 0 || d === 7) && w[d] <= 1e-12 && grad[d] >= 0) continue;
      freeIdx.push(d);
    }
    const nf = freeIdx.length;
    if (nf === 0) break;
    const Hf = new Float64Array(nf * nf);
    const gf = new Float64Array(nf);
    for (let i = 0; i < nf; i++) {
      gf[i] = -grad[freeIdx[i]];
      for (let j = 0; j < nf; j++) Hf[i * nf + j] = H[freeIdx[i] * D + freeIdx[j]];
    }
    const stepF = solveLinearSystem(Hf, gf, nf);
    let maxStep = 0;
    const stepFull = new Float64Array(D);
    for (let i = 0; i < nf; i++) {
      stepFull[freeIdx[i]] = stepF[i];
      if (Math.abs(stepF[i]) > maxStep) maxStep = Math.abs(stepF[i]);
    }
    if (maxStep < 1e-6) break;

    // Projected backtracking line search
    let alpha = 1.0;
    const wCand = new Float64Array(D);
    let accepted = false;
    for (let ls = 0; ls < 10; ls++) {
      for (let d = 0; d < D; d++) {
        let val = w[d] + alpha * stepFull[d];
        if ((d === 0 || d === 7) && val < 0) val = 0;
        wCand[d] = val;
      }
      const candObj = evalObjGradHess(wCand, false).obj;
      if (candObj <= obj + 1e-9) {
        for (let d = 0; d < D; d++) w[d] = wCand[d];
        accepted = true;
        break;
      }
      alpha *= 0.5;
    }
    if (!accepted) break;
  }
  return w;
}

// ---------------------------------------------------------------------------
// Exact 3-Parameter 43-Class Conditional Softmax MAP for Additional Ball
// ---------------------------------------------------------------------------
function fitAdditionalHeadJS(draws, alphaAdd, adj1, startIdx, endIdx, l2Lambda) {
  const T = endIdx - startIdx;
  const ebPriorMean = 0.35;
  const ebPriorPrec = 18.0;

  // Precompute (T, 43, 3) features and true positions
  const X = new Float32Array(T * 43 * 3);
  const yPos = new Uint8Array(T);
  const inMain = new Uint8Array(49);
  const inPrev = new Uint8Array(49);

  let s1 = 0, sq1 = 0, s2 = 0, sq2 = 0;
  for (let k = 0; k < T; k++) {
    const t = startIdx + k;
    inMain.fill(0);
    const mT = draws[t].main;
    for (let i = 0; i < 6; i++) inMain[mT[i] - 1] = 1;
    inPrev.fill(0);
    if (t > 0) {
      const mP = draws[t - 1].main;
      for (let i = 0; i < 6; i++) inPrev[mP[i] - 1] = 1;
    }
    const trueAdd0 = draws[t].add - 1;
    const aaOff = t * 49;
    let cIdx = 0;
    for (let b = 0; b < 49; b++) {
      if (inMain[b]) continue;
      if (b === trueAdd0) yPos[k] = cIdx;
      const xOff = (k * 43 + cIdx) * 3;
      const f0 = alphaAdd[aaOff + b];
      const f1 = inPrev[b];
      let f2 = 0;
      if ((b > 0 && inMain[b - 1]) || (b < 48 && inMain[b + 1])) f2 = 1;
      X[xOff] = f0;
      X[xOff + 1] = f1;
      X[xOff + 2] = f2;
      s1 += f1; sq1 += f1 * f1;
      s2 += f2; sq2 += f2 * f2;
      cIdx++;
    }
  }
  const nTot = T * 43;
  const v1 = Math.max(sq1 / nTot - (s1 / nTot) ** 2, 1e-6);
  const v2 = Math.max(sq2 / nTot - (s2 / nTot) ** 2, 1e-6);

  const g = new Float64Array([ebPriorMean, 0, 0]);
  const logits = new Float64Array(43);
  const probs = new Float64Array(43);

  function evalGH(gv, needH) {
    let nll = 0;
    const grad = new Float64Array(3);
    const H = needH ? new Float64Array(9) : null;
    const ex = new Float64Array(3);
    for (let k = 0; k < T; k++) {
      let maxL = -Infinity;
      for (let c = 0; c < 43; c++) {
        const off = (k * 43 + c) * 3;
        const l = X[off] * gv[0] + X[off + 1] * gv[1] + X[off + 2] * gv[2];
        logits[c] = l;
        if (l > maxL) maxL = l;
      }
      let sExp = 0;
      for (let c = 0; c < 43; c++) {
        const e = Math.exp(logits[c] - maxL);
        probs[c] = e;
        sExp += e;
      }
      const lse = maxL + Math.log(sExp);
      const yp = yPos[k];
      nll -= (logits[yp] - lse);
      const invS = 1.0 / sExp;
      ex[0] = 0; ex[1] = 0; ex[2] = 0;
      for (let c = 0; c < 43; c++) {
        const pc = probs[c] * invS;
        probs[c] = pc;
        const off = (k * 43 + c) * 3;
        ex[0] += pc * X[off];
        ex[1] += pc * X[off + 1];
        ex[2] += pc * X[off + 2];
      }
      const yOff = (k * 43 + yp) * 3;
      grad[0] += ex[0] - X[yOff];
      grad[1] += ex[1] - X[yOff + 1];
      grad[2] += ex[2] - X[yOff + 2];
      if (needH) {
        for (let c = 0; c < 43; c++) {
          const pc = probs[c];
          const off = (k * 43 + c) * 3;
          const d0 = X[off] - ex[0], d1 = X[off + 1] - ex[1], d2 = X[off + 2] - ex[2];
          H[0] += pc * d0 * d0; H[1] += pc * d0 * d1; H[2] += pc * d0 * d2;
          H[4] += pc * d1 * d1; H[5] += pc * d1 * d2;
          H[8] += pc * d2 * d2;
        }
      }
    }
    const pen = 0.5 * ebPriorPrec * ((gv[0] - ebPriorMean) ** 2) + 0.5 * l2Lambda * (v1 * gv[1] * gv[1] + v2 * gv[2] * gv[2]);
    grad[0] += ebPriorPrec * (gv[0] - ebPriorMean);
    grad[1] += l2Lambda * v1 * gv[1];
    grad[2] += l2Lambda * v2 * gv[2];
    if (needH) {
      H[0] += ebPriorPrec + 1e-6;
      H[4] += l2Lambda * v1 + 1e-6;
      H[8] += l2Lambda * v2 + 1e-6;
      H[3] = H[1]; H[6] = H[2]; H[7] = H[5];
    }
    return { obj: nll + pen, grad, H };
  }

  for (let iter = 0; iter < 10; iter++) {
    const { obj, grad, H } = evalGH(g, true);
    const freeIdx = [];
    for (let d = 0; d < 3; d++) {
      if (d === 0 && g[0] <= 1e-12 && grad[0] >= 0) continue;
      freeIdx.push(d);
    }
    const nf = freeIdx.length;
    const Hf = new Float64Array(nf * nf), gf = new Float64Array(nf);
    for (let i = 0; i < nf; i++) {
      gf[i] = -grad[freeIdx[i]];
      for (let j = 0; j < nf; j++) Hf[i * nf + j] = H[freeIdx[i] * 3 + freeIdx[j]];
    }
    const sf = solveLinearSystem(Hf, gf, nf);
    const step = new Float64Array(3);
    let maxS = 0;
    for (let i = 0; i < nf; i++) {
      step[freeIdx[i]] = sf[i];
      if (Math.abs(sf[i]) > maxS) maxS = Math.abs(sf[i]);
    }
    if (maxS < 1e-6) break;
    let alpha = 1.0;
    const gc = new Float64Array(3);
    for (let ls = 0; ls < 8; ls++) {
      for (let d = 0; d < 3; d++) {
        let v = g[d] + alpha * step[d];
        if (d === 0 && v < 0) v = 0;
        gc[d] = v;
      }
      if (evalGH(gc, false).obj <= obj + 1e-9) {
        g[0] = gc[0]; g[1] = gc[1]; g[2] = gc[2];
        break;
      }
      alpha *= 0.5;
    }
  }
  return g;
}

function predictAddCondJS(gammaW, main0, prevMain0, alphaAddT) {
  const inMain = new Uint8Array(49);
  for (let i = 0; i < 6; i++) inMain[main0[i]] = 1;
  const inPrev = new Uint8Array(49);
  if (prevMain0) for (let i = 0; i < 6; i++) inPrev[prevMain0[i]] = 1;

  const logits = new Float64Array(49);
  let maxL = -Infinity;
  for (let b = 0; b < 49; b++) {
    if (inMain[b]) { logits[b] = -1e9; continue; }
    const adj = ((b > 0 && inMain[b - 1]) || (b < 48 && inMain[b + 1])) ? 1.0 : 0.0;
    const l = gammaW[0] * alphaAddT[b] + gammaW[1] * inPrev[b] + gammaW[2] * adj;
    logits[b] = l;
    if (l > maxL) maxL = l;
  }
  const out = new Float64Array(49);
  let s = 0;
  for (let b = 0; b < 49; b++) {
    if (!inMain[b]) {
      const e = Math.exp(logits[b] - maxL);
      out[b] = e;
      s += e;
    }
  }
  for (let b = 0; b < 49; b++) out[b] /= s;
  return out;
}

function scoreTicketRealJS(t6, drawMain0, drawAdd0) {
  let m = 0, a = 0;
  for (let i = 0; i < 6; i++) {
    const v = t6[i];
    if (v === drawAdd0) a = 1;
    for (let j = 0; j < 6; j++) if (v === drawMain0[j]) { m++; break; }
  }
  if (m === 6) return [1, 0, "G1"];
  if (m === 5 && a) return [1, 0, "G2"];
  if (m === 5) return [1, 0, "G3"];
  if (m === 4 && a) return [1, 0, "G4"];
  if (m === 4) return [1, PRIZE_G5, "G5"];
  if (m === 3 && a) return [1, PRIZE_G6, "G6"];
  if (m === 3) return [1, PRIZE_G7, "G7"];
  return [0, 0, "None"];
}

// ---------------------------------------------------------------------------
// Exact Metropolis-Hastings 1-Ball Swap MCMC Posterior Sampler in JS
// ---------------------------------------------------------------------------
function samplePosteriorMcmcJS(w, alphaEbT, zRecT, resPairT, isMon, vert, horiz, uStd, nChains, nBurn, nKeep, thin, seed) {
  const rng = mulberry32(seed);
  const h = new Float64Array(49);
  for (let i = 0; i < 49; i++) h[i] = w[0] * alphaEbT[i] + w[1] * zRecT[i] + w[6] * uStd[i];
  const J = new Float64Array(2401);
  const hCoef = w[3] + w[4] * isMon;
  for (let idx = 0; idx < 2401; idx++) {
    J[idx] = w[2] * vert[idx] + hCoef * horiz[idx] + w[5] * resPairT[idx];
  }
  const beta2 = w[7];

  const cur = new Uint8Array(nChains * 6);
  const inSet = new Uint8Array(nChains * 49);
  const curU = new Float64Array(nChains);
  const pool = new Uint8Array(49);
  for (let i = 0; i < 49; i++) pool[i] = i;

  for (let c = 0; c < nChains; c++) {
    const off6 = c * 6, off49 = c * 49;
    sampleUniform6Into(rng, pool, cur, off6);
    let uSum = 0;
    for (let k = 0; k < 6; k++) {
      const b = cur[off6 + k];
      inSet[off49 + b] = 1;
      uSum += uStd[b];
    }
    curU[c] = uSum;
  }

  const totalKeep = nChains * nKeep;
  const outSamples = new Uint8Array(totalKeep * 6);
  let keepPtr = 0;
  const totalSteps = nBurn + nKeep * thin;

  for (let step = 0; step < totalSteps; step++) {
    for (let c = 0; c < nChains; c++) {
      const off6 = c * 6, off49 = c * 49;
      const slot = Math.floor(rng() * 6);
      const oldB = cur[off6 + slot];
      let newB = Math.floor(rng() * 49);
      while (inSet[off49 + newB]) newB = Math.floor(rng() * 49);

      let jDiff = 0;
      const newRow = newB * 49, oldRow = oldB * 49;
      for (let k = 0; k < 6; k++) {
        if (k === slot) continue;
        const m = cur[off6 + k];
        jDiff += J[newRow + m] - J[oldRow + m];
      }
      const uOld = curU[c];
      const uNew = uOld - uStd[oldB] + uStd[newB];
      const dE = (h[newB] - h[oldB]) + jDiff - beta2 * ((uNew - U_STAR) ** 2 - (uOld - U_STAR) ** 2);
      if (dE >= 0 || Math.log(rng() + 1e-15) < dE) {
        inSet[off49 + oldB] = 0;
        inSet[off49 + newB] = 1;
        cur[off6 + slot] = newB;
        curU[c] = uNew;
      }
    }
    if (step >= nBurn && (step - nBurn + 1) % thin === 0) {
      for (let c = 0; c < nChains; c++) {
        const off6 = c * 6;
        // Copy sorted 6 balls
        const tmp = [cur[off6], cur[off6 + 1], cur[off6 + 2], cur[off6 + 3], cur[off6 + 4], cur[off6 + 5]];
        tmp.sort((a, b) => a - b);
        for (let k = 0; k < 6; k++) outSamples[keepPtr + k] = tmp[k];
        keepPtr += 6;
      }
    }
  }
  return outSamples;
}

function sampleAddGivenMainJS(mainSamples, B, gammaW, prevMain0, alphaAddT, seed) {
  const rng = mulberry32(seed);
  const inPrev = new Uint8Array(49);
  for (let i = 0; i < 6; i++) inPrev[prevMain0[i]] = 1;
  const baseLogit = new Float64Array(49);
  for (let b = 0; b < 49; b++) baseLogit[b] = gammaW[0] * alphaAddT[b] + gammaW[1] * inPrev[b];

  const pAddMarg = new Float64Array(49);
  const addDraws = new Uint8Array(B);
  const inMain = new Uint8Array(49);
  const logits = new Float64Array(49);
  const probs = new Float64Array(49);

  for (let bIdx = 0; bIdx < B; bIdx++) {
    inMain.fill(0);
    const off = bIdx * 6;
    for (let k = 0; k < 6; k++) inMain[mainSamples[off + k]] = 1;
    let maxL = -Infinity;
    for (let i = 0; i < 49; i++) {
      if (inMain[i]) continue;
      const adj = ((i > 0 && inMain[i - 1]) || (i < 48 && inMain[i + 1])) ? 1.0 : 0.0;
      const l = baseLogit[i] + gammaW[2] * adj;
      logits[i] = l;
      if (l > maxL) maxL = l;
    }
    let s = 0;
    for (let i = 0; i < 49; i++) {
      if (!inMain[i]) {
        const e = Math.exp(logits[i] - maxL);
        probs[i] = e;
        s += e;
      } else {
        probs[i] = 0;
      }
    }
    const invS = 1.0 / s;
    const u = rng();
    let cdf = 0, picked = 48;
    for (let i = 0; i < 49; i++) {
      const p = probs[i] * invS;
      pAddMarg[i] += p;
      cdf += p;
      if (cdf >= u && picked === 48) picked = i;
    }
    addDraws[bIdx] = picked;
  }
  let sMarg = 0;
  for (let i = 0; i < 49; i++) { pAddMarg[i] /= B; sMarg += pAddMarg[i]; }
  for (let i = 0; i < 49; i++) pAddMarg[i] /= sMarg;
  return { addDraws, pAddMarg };
}

function optimizeTopTicketsJS(postOpt, BOpt, postEval, addEval, BEval, pMarg, pAddMarg, vert, horiz, uStd, seed) {
  const rng = mulberry32(seed);
  // 1st and 2nd order inclusion probabilities from optimization MCMC sample
  const p1 = new Float64Array(49);
  const p2 = new Float64Array(2401);
  for (let b = 0; b < BOpt; b++) {
    const off = b * 6;
    for (let i = 0; i < 6; i++) {
      const bi = postOpt[off + i];
      p1[bi] += 1;
      for (let j = i + 1; j < 6; j++) {
        const bj = postOpt[off + j];
        p2[bi * 49 + bj] += 1;
        p2[bj * 49 + bi] += 1;
      }
    }
  }
  for (let i = 0; i < 49; i++) p1[i] /= BOpt;
  for (let i = 0; i < 2401; i++) p2[i] /= BOpt;

  function momentScore(t) {
    let s1 = 0, s2 = 0, sa = 0;
    for (let i = 0; i < 6; i++) {
      const bi = t[i];
      s1 += p1[bi];
      sa += pAddMarg[bi];
      for (let j = i + 1; j < 6; j++) s2 += p2[bi * 49 + t[j]];
    }
    return s1 + 2.2 * s2 + 0.12 * sa;
  }

  const orderBalls = Array.from({ length: 49 }, (_, i) => i).sort((a, b) => pMarg[b] - pMarg[a]);
  const top18 = orderBalls.slice(0, 18);
  const top24Set = new Set(orderBalls.slice(0, 24));
  const candMap = new Map();
  const addCand = (arr) => {
    const s = arr.slice().sort((a, b) => a - b);
    const key = s.join(",");
    if (!candMap.has(key)) candMap.set(key, { t: s, sc: momentScore(s) });
  };
  addCand(top18.slice(0, 6));
  const w18 = top18.map(b => pMarg[b] * pMarg[b]);
  const w18Sum = w18.reduce((a, b) => a + b, 0);
  for (let m = 0; m < 450; m++) {
    const picked = [];
    const used = new Set();
    while (picked.length < 6) {
      let r = rng() * w18Sum, acc = 0, chosen = top18[0];
      for (let k = 0; k < 18; k++) { acc += w18[k]; if (acc >= r) { chosen = top18[k]; break; } }
      if (!used.has(chosen)) { used.add(chosen); picked.push(chosen); }
    }
    addCand(picked);
  }
  for (let m = 0; m < 350; m++) {
    const idx = Math.floor(rng() * BOpt) * 6;
    addCand([postOpt[idx], postOpt[idx + 1], postOpt[idx + 2], postOpt[idx + 3], postOpt[idx + 4], postOpt[idx + 5]]);
  }
  const vPairs = [];
  for (let a = 0; a < 40; a++) if (top24Set.has(a) && top24Set.has(a + 9)) vPairs.push([a, a + 9]);
  if (vPairs.length >= 2) {
    for (let m = 0; m < 200; m++) {
      const s = new Set();
      for (let tries = 0; tries < 12 && s.size <= 4; tries++) {
        const [a, b] = vPairs[Math.floor(rng() * vPairs.length)];
        if (!s.has(a) && !s.has(b)) { s.add(a); s.add(b); }
      }
      for (const b of top18) { if (s.size === 6) break; s.add(b); }
      if (s.size === 6) addCand(Array.from(s));
    }
  }

  const allCands = Array.from(candMap.values()).sort((a, b) => b.sc - a.sc);
  const refinedMap = new Map();
  const nSeeds = Math.min(32, allCands.length);
  const inCur = new Uint8Array(49);

  for (let sIdx = 0; sIdx < nSeeds; sIdx++) {
    let cur = allCands[sIdx].t.slice();
    let curSc = allCands[sIdx].sc;
    for (let it = 0; it < 8; it++) {
      inCur.fill(0);
      for (let k = 0; k < 6; k++) inCur[cur[k]] = 1;
      let bestSc = curSc, bestPos = -1, bestNb = -1;
      for (let pos = 0; pos < 6; pos++) {
        const oldB = cur[pos];
        for (let nb = 0; nb < 49; nb++) {
          if (inCur[nb]) continue;
          cur[pos] = nb;
          const sc = momentScore(cur);
          if (sc > bestSc + 1e-8) { bestSc = sc; bestPos = pos; bestNb = nb; }
        }
        cur[pos] = oldB;
      }
      if (bestPos >= 0) { cur[bestPos] = bestNb; cur.sort((a, b) => a - b); curSc = bestSc; }
      else break;
    }
    const key = cur.join(",");
    if (!refinedMap.has(key)) refinedMap.set(key, { t: cur, sc: curSc });
  }
  for (let i = 0; i < Math.min(32, allCands.length); i++) {
    const key = allCands[i].t.join(",");
    if (!refinedMap.has(key)) refinedMap.set(key, allCands[i]);
  }

  const uniqueOpt = Array.from(refinedMap.values()).sort((a, b) => b.sc - a.sc);
  const chosen = [];
  for (const item of uniqueOpt) {
    const tSet = new Set(item.t);
    let ok = true;
    for (const prev of chosen) {
      let ov = 0;
      for (const x of prev.t) if (tSet.has(x)) ov++;
      if (ov > 4) { ok = false; break; }
    }
    if (ok) {
      chosen.push(item);
      if (chosen.length === 5) break;
    }
  }

  // Unbiased evaluation on independent held-out BEval MCMC draws
  const outTickets = chosen.map((item) => {
    const t = item.t;
    const mask = new Uint8Array(49);
    for (let k = 0; k < 6; k++) mask[t[k]] = 1;
    let c5 = 0, c6 = 0, c7 = 0, cTop4 = 0, c3p = 0, sumM = 0;
    for (let b = 0; b < BEval; b++) {
      const off = b * 6;
      const mh = mask[postEval[off]] + mask[postEval[off + 1]] + mask[postEval[off + 2]] +
                 mask[postEval[off + 3]] + mask[postEval[off + 4]] + mask[postEval[off + 5]];
      sumM += mh;
      if (mh >= 3) {
        c3p++;
        const ah = mask[addEval[b]];
        if (mh === 3 && ah === 0) c7++;
        else if (mh === 3 && ah === 1) c6++;
        else if (mh === 4 && ah === 0) c5++;
        else cTop4++;
      }
    }
    const p5 = c5 / BEval, p6 = c6 / BEval, p7 = c7 / BEval;
    const efp = PRIZE_G5 * p5 + PRIZE_G6 * p6 + PRIZE_G7 * p7;
    const vLinks = [], hLinks = [];
    for (let i = 0; i < 6; i++) {
      for (let j = i + 1; j < 6; j++) {
        if (vert[t[i] * 49 + t[j]]) vLinks.push([t[i] + 1, t[j] + 1]);
        if (horiz[t[i] * 49 + t[j]]) hLinks.push([t[i] + 1, t[j] + 1]);
      }
    }
    let uSum = 0, nPop = 0, sum6 = 0, odd = 0;
    const balls = t.map(x => x + 1);
    for (let k = 0; k < 6; k++) {
      uSum += uStd[t[k]];
      if (uStd[t[k]] > 0) nPop++;
      sum6 += balls[k];
      if (balls[k] % 2 === 1) odd++;
    }
    return {
      rank: 0,
      balls0: t,
      balls,
      p_hit3plus: c3p / BEval,
      p_gr5: p5,
      p_gr6: p6,
      p_gr7: p7,
      p_top4: cTop4 / BEval,
      efp,
      exp_matches: sumM / BEval,
      vert_links: vLinks,
      horiz_links: hLinks,
      u_sum: uSum,
      n_popular: nPop,
      n_edge: 6 - nPop,
      sum6,
      odd_count: odd,
    };
  });

  outTickets.sort((a, b) => (b.efp - a.efp) || (b.p_hit3plus - a.p_hit3plus));
  outTickets.forEach((tk, idx) => { tk.rank = idx + 1; });
  return outTickets;
}

// ---------------------------------------------------------------------------
// Complete Live JS Recomputation Pipeline (Triggered on Updated Draws)
// ---------------------------------------------------------------------------
function recomputeModel2ALive(draws, nextInfo) {
  const t0 = performance.now();
  const N = draws.length;
  const lastDraw = draws[N - 1];
  const firstDraw = draws[0];
  const seedBase = (lastDraw.draw * 1009 + N * 37) >>> 0;

  const { vert, horiz, adj1 } = buildGridMasksJS();
  const { uStd, u01, details: popDetails } = buildPopularityPrior9x6JS();

  const nonGridMask = new Uint8Array(2401);
  let nActivePairs = 0;
  for (let i = 0; i < 49; i++) {
    for (let j = 0; j < 49; j++) {
      if (i !== j && !vert[i * 49 + j] && !horiz[i * 49 + j]) {
        nonGridMask[i * 49 + j] = 1;
        nActivePairs++;
      }
    }
  }

  // Adaptive windowing so any valid dataset (30..5000+ draws) works cleanly
  const warmup = N >= 400 ? 200 : Math.max(20, Math.floor(N * 0.25));
  const nOos = Math.min(500, Math.max(20, N - warmup - 30));
  const oosStart = N - nOos;
  const refitEvery = Math.max(50, Math.ceil(nOos / 8));
  const kNeg = 32;

  // Single causal forward pass: features + case-control tensor + empirical stats
  const alphaEb = new Float32Array((N + 1) * 49);
  const zRec = new Float32Array((N + 1) * 49);
  const alphaAdd = new Float32Array((N + 1) * 49);
  const phiAll = new Float32Array((N - warmup) * (1 + kNeg) * 8);

  const cumMain = new Float64Array(49);
  const cumAdd = new Float64Array(49);
  const cumCooc = new Float64Array(2401);
  const emaMain = new Float64Array(49);
  const resPairCur = new Float32Array(2401);
  const resPairByOos = [];

  const gammaRec = Math.pow(2.0, -1.0 / 120.0);
  const kappaMain = 250.0, kappaAdd = 400.0;
  let wSum = 0, wSqSum = 0;

  const rngNeg = mulberry32(seedBase ^ 0x51a3c7);
  const pool = new Uint8Array(49);
  for (let i = 0; i < 49; i++) pool[i] = i;
  const negBuf = new Uint8Array(6);

  // Empirical summary accumulators
  let vSum = 0, vSq = 0, obsM2A = 0, obsAdjCnt = 0, expAdjSum = 0;
  const inMainTmp = new Uint8Array(49);

  for (let t = 0; t <= N; t++) {
    if (t > 0) {
      const off = t * 49;
      let mEb = 0, mZr = 0, mAa = 0;
      const nEff = (wSum * wSum) / Math.max(wSqSum, 1e-12);
      const sdRec = Math.sqrt(P0_MAIN * (1 - P0_MAIN) / Math.max(nEff, 1.0));
      for (let b = 0; b < 49; b++) {
        const pEb = (cumMain[b] + kappaMain * P0_MAIN) / (t + kappaMain);
        const lo = Math.log(pEb / (1 - pEb)) - LOGIT_P0_MAIN;
        alphaEb[off + b] = lo; mEb += lo;

        const zr = (emaMain[b] / wSum - P0_MAIN) / sdRec;
        zRec[off + b] = zr; mZr += zr;

        const pAa = (cumAdd[b] + kappaAdd * P0_ADD) / (t + kappaAdd);
        const la = Math.log(pAa) - Math.log(P0_ADD);
        alphaAdd[off + b] = la; mAa += la;
      }
      mEb /= 49; mZr /= 49; mAa /= 49;
      for (let b = 0; b < 49; b++) {
        alphaEb[off + b] -= mEb;
        zRec[off + b] -= mZr;
        alphaAdd[off + b] -= mAa;
      }

      // Refresh residual pair matrix every 10 draws and exact at t === N
      if ((t >= warmup && (t - warmup) % 10 === 0) || t === N) {
        computeResPairMatrix(cumMain, cumCooc, t, nonGridMask, nActivePairs, resPairCur);
      }
    }

    if (t >= warmup && t < N) {
      const dObj = draws[t];
      const m0 = dObj.main;
      const isMon = dObj.isMonday ? 1.0 : 0.0;
      const ebSlice = alphaEb.subarray(t * 49, t * 49 + 49);
      const zrSlice = zRec.subarray(t * 49, t * 49 + 49);
      const baseT = (t - warmup) * (1 + kNeg) * 8;
      extractPhiOne(m0[0] - 1, m0[1] - 1, m0[2] - 1, m0[3] - 1, m0[4] - 1, m0[5] - 1,
                    ebSlice, zrSlice, resPairCur, isMon, vert, horiz, uStd, phiAll, baseT);
      for (let k = 1; k <= kNeg; k++) {
        sampleUniform6Into(rngNeg, pool, negBuf, 0);
        extractPhiOne(negBuf[0], negBuf[1], negBuf[2], negBuf[3], negBuf[4], negBuf[5],
                      ebSlice, zrSlice, resPairCur, isMon, vert, horiz, uStd, phiAll, baseT + k * 8);
      }
      if (t >= oosStart) {
        // Store snapshot reference for OOS evaluation (copy only every 10 draws to save memory)
        if ((t - oosStart) % 10 === 0 || resPairByOos.length === 0) {
          resPairByOos.push(new Float32Array(resPairCur));
        } else {
          resPairByOos.push(resPairByOos[resPairByOos.length - 1]);
        }
      }
    }

    if (t < N) {
      const m = draws[t].main;
      const a0 = draws[t].add - 1;
      inMainTmp.fill(0);
      for (let i = 0; i < 6; i++) inMainTmp[m[i] - 1] = 1;

      // Vertical links in draw t
      let vCnt = 0;
      for (let i = 0; i < 6; i++) {
        const bi = m[i] - 1;
        cumMain[bi] += 1;
        for (let j = i + 1; j < 6; j++) {
          const bj = m[j] - 1;
          cumCooc[bi * 49 + bj] += 1;
          cumCooc[bj * 49 + bi] += 1;
          if (vert[bi * 49 + bj]) vCnt++;
        }
      }
      vSum += vCnt; vSq += vCnt * vCnt;

      // Main(t-1) -> Add(t)
      if (t > 0) {
        const pm = draws[t - 1].main;
        for (let i = 0; i < 6; i++) if (pm[i] - 1 === a0) { obsM2A++; break; }
      }
      // Add(t) adjacent to Main(t)
      if ((a0 > 0 && inMainTmp[a0 - 1]) || (a0 < 48 && inMainTmp[a0 + 1])) obsAdjCnt++;
      let nAdjNonMain = 0;
      for (let b = 0; b < 49; b++) {
        if (!inMainTmp[b] && ((b > 0 && inMainTmp[b - 1]) || (b < 48 && inMainTmp[b + 1]))) nAdjNonMain++;
      }
      expAdjSum += nAdjNonMain / 43.0;

      cumAdd[a0] += 1;
      for (let b = 0; b < 49; b++) emaMain[b] = gammaRec * emaMain[b] + inMainTmp[b];
      wSum = gammaRec * wSum + 1.0;
      wSqSum = (gammaRec * gammaRec) * wSqSum + 1.0;
    }
  }

  // Empirical summary stats
  const expVert = 40.0 * 30.0 / (49.0 * 48.0);
  const obsVert = vSum / N;
  const sdVert = Math.sqrt(Math.max((vSq - (vSum * vSum) / N) / Math.max(N - 1, 1), 1e-9));
  const zVert = (obsVert - expVert) / (sdVert / Math.sqrt(N));
  const expM2A = (N - 1) * P0_MAIN;
  const zM2A = (obsM2A - expM2A) / Math.sqrt(Math.max(N - 1, 1) * P0_MAIN * (1 - P0_MAIN));
  const obsAdj = obsAdjCnt / N;
  const expAdj = expAdjSum / N;
  const zAdj = (obsAdj - expAdj) / Math.sqrt(Math.max(expAdj * (1 - expAdj) / N, 1e-12));

  const liveStats = {
    n_draws: N,
    obs_vert_mean: Number(obsVert.toFixed(4)),
    exp_vert_mean: Number(expVert.toFixed(4)),
    z_vert: Number(zVert.toFixed(2)),
    obs_m2a: obsM2A,
    exp_m2a: Number(expM2A.toFixed(1)),
    z_m2a: Number(zM2A.toFixed(2)),
    obs_adj_add: Number(obsAdj.toFixed(4)),
    exp_adj_add: Number(expAdj.toFixed(4)),
    z_adj_add: Number(zAdj.toFixed(2)),
  };

  // -------------------------------------------------------------------------
  // Strict Causal Walk-Forward OOS Backtest in JS (Latest nOos Draws)
  // -------------------------------------------------------------------------
  const mEval = 1200;
  const rngEval = mulberry32(seedBase ^ 0x9e3779b9);
  const evalBank = new Uint8Array(mEval * 6);
  const staticVert = new Float32Array(mEval);
  const staticHoriz = new Float32Array(mEval);
  const staticU = new Float32Array(mEval);
  const staticQuad = new Float32Array(mEval);

  for (let m = 0; m < mEval; m++) {
    const off = m * 6;
    sampleUniform6Into(rngEval, pool, evalBank, off);
    let nv = 0, nh = 0, us = 0;
    for (let i = 0; i < 6; i++) {
      const bi = evalBank[off + i];
      us += uStd[bi];
      for (let j = i + 1; j < 6; j++) {
        const idx = bi * 49 + evalBank[off + j];
        nv += vert[idx];
        nh += horiz[idx];
      }
    }
    staticVert[m] = nv;
    staticHoriz[m] = nh;
    staticU[m] = us;
    staticQuad[m] = -((us - U_STAR) ** 2);
  }

  const scenKeys = ["empirical", "mild_hook", "strong_hook"];
  const scenDeltas = {
    empirical: [0, 0, 0, 0, 0, 0, 0, 0],
    mild_hook: [0, 0, 0, 0, 0, 0, 0.08, 0.015],
    strong_hook: [0, 0, 0, 0, 0, 0, 0.18, 0.035],
  };

  const btAcc = {};
  for (const sk of scenKeys) {
    btAcc[sk] = {
      llBall: new Float64Array(nOos),
      brierBall: new Float64Array(nOos),
      subLift: new Float64Array(nOos),
      t1Hit: 0, t1Prize: 0, t1Groups: { G1: 0, G2: 0, G3: 0, G4: 0, G5: 0, G6: 0, G7: 0, None: 0 },
      t5Hits: 0, t5Prize: new Float64Array(nOos), t5Groups: { G1: 0, G2: 0, G3: 0, G4: 0, G5: 0, G6: 0, G7: 0, None: 0 },
    };
  }
  const unifLlBall = new Float64Array(nOos);
  const unifBrierBall = new Float64Array(nOos);
  const unifExact = EMBEDDED_PAYLOAD.uniform_exact;
  let addLlSum = 0, addTop5Hits = 0;
  const foldW = [], foldG = [];
  let wCur = null, gCur = null;

  const dynEb = new Float64Array(mEval);
  const dynRec = new Float64Array(mEval);
  const dynRes = new Float64Array(mEval);
  const eBank = new Float64Array(mEval);
  const pMargTmp = new Float64Array(49);
  const candScore = new Float64Array(mEval);
  const yBin = new Uint8Array(49);
  const logP0 = Math.log(P0_MAIN), log1mP0 = Math.log(1 - P0_MAIN);

  for (let ks = 0; ks < nOos; ks++) {
    const t = oosStart + ks;
    if (ks % refitEvery === 0) {
      wCur = fitBoltzmannMainJS(phiAll, 0, t - warmup, kNeg, 40.0);
      gCur = fitAdditionalHeadJS(draws, alphaAdd, adj1, warmup, t, 8.0);
      foldW.push(Array.from(wCur));
      foldG.push(Array.from(gCur));
    }
    const dObj = draws[t];
    const m0 = dObj.main.map(x => x - 1);
    const pm0 = draws[t - 1].main.map(x => x - 1);
    const a0 = dObj.add - 1;
    const isMon = dObj.isMonday ? 1.0 : 0.0;

    yBin.fill(0);
    for (let i = 0; i < 6; i++) yBin[m0[i]] = 1;
    let ull = 0, ubr = 0;
    for (let b = 0; b < 49; b++) {
      ull -= yBin[b] ? logP0 : log1mP0;
      const diff = yBin[b] - P0_MAIN;
      ubr += diff * diff;
    }
    unifLlBall[ks] = ull / 49;
    unifBrierBall[ks] = ubr / 49;

    // Additional OOS
    const aaT = alphaAdd.subarray(t * 49, t * 49 + 49);
    const pAddT = predictAddCondJS(gCur, m0, pm0, aaT);
    addLlSum += -Math.log(Math.max(pAddT[a0], 1e-12));
    // Check top-5
    let higher = 0;
    const paTrue = pAddT[a0];
    for (let b = 0; b < 49; b++) if (pAddT[b] > paTrue) higher++;
    if (higher < 5) addTop5Hits++;

    // Dynamic evalBank features
    const ebT = alphaEb.subarray(t * 49, t * 49 + 49);
    const zrT = zRec.subarray(t * 49, t * 49 + 49);
    const rpT = resPairByOos[ks];
    for (let m = 0; m < mEval; m++) {
      const off = m * 6;
      const b0 = evalBank[off], b1 = evalBank[off + 1], b2 = evalBank[off + 2],
            b3 = evalBank[off + 3], b4 = evalBank[off + 4], b5 = evalBank[off + 5];
      dynEb[m] = ebT[b0] + ebT[b1] + ebT[b2] + ebT[b3] + ebT[b4] + ebT[b5];
      dynRec[m] = zrT[b0] + zrT[b1] + zrT[b2] + zrT[b3] + zrT[b4] + zrT[b5];
      dynRes[m] =
        rpT[b0 * 49 + b1] + rpT[b0 * 49 + b2] + rpT[b0 * 49 + b3] + rpT[b0 * 49 + b4] + rpT[b0 * 49 + b5] +
        rpT[b1 * 49 + b2] + rpT[b1 * 49 + b3] + rpT[b1 * 49 + b4] + rpT[b1 * 49 + b5] +
        rpT[b2 * 49 + b3] + rpT[b2 * 49 + b4] + rpT[b2 * 49 + b5] +
        rpT[b3 * 49 + b4] + rpT[b3 * 49 + b5] + rpT[b4 * 49 + b5];
    }

    const phiObsOff = (t - warmup) * (1 + kNeg) * 8;
    for (const sk of scenKeys) {
      const dw = scenDeltas[sk];
      const wEff = [
        wCur[0] + dw[0], wCur[1] + dw[1], wCur[2] + dw[2], wCur[3] + dw[3],
        wCur[4] + dw[4], wCur[5] + dw[5], wCur[6] + dw[6], wCur[7] + dw[7]
      ];
      const hCoef = wEff[3] + wEff[4] * isMon;
      let maxE = -Infinity;
      for (let m = 0; m < mEval; m++) {
        const e = wEff[0] * dynEb[m] + wEff[1] * dynRec[m] + wEff[2] * staticVert[m] +
                  hCoef * staticHoriz[m] + wEff[5] * dynRes[m] + wEff[6] * staticU[m] + wEff[7] * staticQuad[m];
        eBank[m] = e;
        if (e > maxE) maxE = e;
      }
      let eObs = 0;
      for (let d = 0; d < 8; d++) eObs += wEff[d] * phiAll[phiObsOff + d];

      let sExp = 0;
      pMargTmp.fill(0);
      for (let m = 0; m < mEval; m++) {
        const ew = Math.exp(eBank[m] - maxE);
        sExp += ew;
        const off = m * 6;
        pMargTmp[evalBank[off]] += ew;
        pMargTmp[evalBank[off + 1]] += ew;
        pMargTmp[evalBank[off + 2]] += ew;
        pMargTmp[evalBank[off + 3]] += ew;
        pMargTmp[evalBank[off + 4]] += ew;
        pMargTmp[evalBank[off + 5]] += ew;
      }
      const logZRatio = maxE + Math.log(sExp) - Math.log(mEval);
      btAcc[sk].subLift[ks] = eObs - logZRatio;

      let ll = 0, br = 0;
      for (let b = 0; b < 49; b++) {
        const p = Math.min(1 - 1e-6, Math.max(1e-6, pMargTmp[b] / sExp));
        pMargTmp[b] = p;
        ll -= yBin[b] ? Math.log(p) : Math.log(1 - p);
        const diff = yBin[b] - p;
        br += diff * diff;
      }
      btAcc[sk].llBall[ks] = ll / 49;
      btAcc[sk].brierBall[ks] = br / 49;

      // Pick top-5 diverse tickets from evalBank quickly (find top 30 by candScore)
      const topIdx = [];
      let minTopSc = -Infinity;
      for (let m = 0; m < mEval; m++) {
        const off = m * 6;
        const sc = pMargTmp[evalBank[off]] + pMargTmp[evalBank[off + 1]] + pMargTmp[evalBank[off + 2]] +
                   pMargTmp[evalBank[off + 3]] + pMargTmp[evalBank[off + 4]] + pMargTmp[evalBank[off + 5]] +
                   0.08 * eBank[m];
        candScore[m] = sc;
        if (topIdx.length < 30 || sc > minTopSc) {
          topIdx.push(m);
          if (topIdx.length > 45) {
            topIdx.sort((a, b) => candScore[b] - candScore[a]);
            topIdx.length = 30;
            minTopSc = candScore[topIdx[29]];
          }
        }
      }
      topIdx.sort((a, b) => candScore[b] - candScore[a]);
      const chosenT = [];
      for (const ci of topIdx) {
        const off = ci * 6;
        const cand = [evalBank[off], evalBank[off + 1], evalBank[off + 2], evalBank[off + 3], evalBank[off + 4], evalBank[off + 5]];
        let ok = true;
        for (const prev of chosenT) {
          let ov = 0;
          for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) if (cand[i] === prev[j]) ov++;
          if (ov > 4) { ok = false; break; }
        }
        if (ok) {
          chosenT.push(cand);
          if (chosenT.length === 5) break;
        }
      }
      const [h1, p1Val, g1] = scoreTicketRealJS(chosenT[0], m0, a0);
      btAcc[sk].t1Hit += h1;
      btAcc[sk].t1Prize += p1Val;
      btAcc[sk].t1Groups[g1]++;

      let p5Sum = 0;
      for (const tk of chosenT) {
        const [hk, pk, gk] = scoreTicketRealJS(tk, m0, a0);
        btAcc[sk].t5Hits += hk;
        p5Sum += pk;
        btAcc[sk].t5Groups[gk]++;
      }
      btAcc[sk].t5Prize[ks] = p5Sum;
    }
  }

  // Fold weight stats
  const foldMean = (arr, D) => {
    const out = new Array(D).fill(0);
    for (const r of arr) for (let d = 0; d < D; d++) out[d] += r[d];
    return out.map(x => x / Math.max(arr.length, 1));
  };
  const foldStd = (arr, means, D) => {
    const out = new Array(D).fill(0);
    for (const r of arr) for (let d = 0; d < D; d++) out[d] += (r[d] - means[d]) ** 2;
    return out.map(x => Math.sqrt(x / Math.max(arr.length, 1)));
  };
  const fmMain = foldMean(foldW, 8), fsMain = foldStd(foldW, fmMain, 8);
  const fmAdd = foldMean(foldG, 3), fsAdd = foldStd(foldG, fmAdd, 3);

  // Backtest summary payload
  const var1 = (PRIZE_G5 ** 2) * unifExact.p_gr5 + (PRIZE_G6 ** 2) * unifExact.p_gr6 +
               (PRIZE_G7 ** 2) * unifExact.p_gr7 - (unifExact.efp ** 2);
  const seEfpT5 = Math.sqrt(var1 / (5 * nOos));
  const meanArr = (a) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i]; return s / a.length; };
  const unifLlMean = meanArr(unifLlBall);
  const unifBrMean = meanArr(unifBrierBall);

  const idxDs = [];
  const stepDs = nOos > 250 ? 2 : 1;
  for (let i = 0; i < nOos; i += stepDs) idxDs.push(i);
  if (idxDs[idxDs.length - 1] !== nOos - 1) idxDs.push(nOos - 1);

  const btSummary = {
    n_oos: nOos,
    oos_start_draw: draws[oosStart].draw,
    oos_end_draw: lastDraw.draw,
    oos_start_date: draws[oosStart].date,
    oos_end_date: lastDraw.date,
    refit_every: refitEvery,
    n_folds: foldW.length,
    uniform: {
      ll_ball: unifLlMean,
      brier_ball: unifBrMean,
      subset_ll_lift_mean: 0,
      subset_ll_lift_cum: 0,
      add_ll: Math.log(43),
      add_top5_hit: 5 / 43,
      exact_hit_rate: unifExact.p_hit3plus,
      exact_efp_per_dollar: unifExact.efp,
      se_efp_t5: seEfpT5,
    },
    additional_model: {
      add_ll: addLlSum / nOos,
      add_ll_diff_vs_unif: Math.log(43) - addLlSum / nOos,
      add_cum_ll_gain: nOos * Math.log(43) - addLlSum,
      add_top5_hit: addTop5Hits / nOos,
      add_top5_count: addTop5Hits,
    },
    scenarios: {},
    series: {
      draws_ds: idxDs.map(i => draws[oosStart + i].draw),
      dates_ds: idxDs.map(i => draws[oosStart + i].date),
      unif_cum_t5_ret_ds: idxDs.map(i => Number((unifExact.efp * (i + 1)).toFixed(3))),
    },
  };

  for (const sk of scenKeys) {
    const a = btAcc[sk];
    const cumSub = new Float64Array(nOos);
    const cumLl = new Float64Array(nOos);
    const cumRet = new Float64Array(nOos);
    let s1 = 0, s2 = 0, s3 = 0;
    for (let i = 0; i < nOos; i++) {
      s1 += a.subLift[i]; cumSub[i] = s1;
      s2 += (unifLlBall[i] - a.llBall[i]) * 10000; cumLl[i] = s2;
      s3 += a.t5Prize[i] / 5.0; cumRet[i] = s3;
    }
    const mLl = meanArr(a.llBall), mBr = meanArr(a.brierBall);
    btSummary.scenarios[sk] = {
      ll_ball: mLl,
      ll_ball_diff_bps: (unifLlMean - mLl) * 10000,
      brier_ball: mBr,
      brier_diff_bps: (unifBrMean - mBr) * 10000,
      subset_ll_lift_mean: s1 / nOos,
      subset_ll_lift_cum: s1,
      t1_hit_rate: a.t1Hit / nOos,
      t1_hits_total: a.t1Hit,
      t1_efp_per_dollar: a.t1Prize / nOos,
      t1_groups: a.t1Groups,
      t5_hit_rate: a.t5Hits / (5 * nOos),
      t5_hits_total: a.t5Hits,
      t5_efp_per_dollar: s3 / nOos,
      t5_groups: a.t5Groups,
    };
    btSummary.series[sk + "_cum_sub_lift"] = idxDs.map(i => Number(cumSub[i].toFixed(4)));
    btSummary.series[sk + "_cum_ll_bps"] = idxDs.map(i => Number(cumLl[i].toFixed(3)));
    btSummary.series[sk + "_cum_t5_ret"] = idxDs.map(i => Number(cumRet[i].toFixed(3)));
  }

  // -------------------------------------------------------------------------
  // Full-Sample Fit + Next-Draw MCMC Posterior & Ticket Optimization
  // -------------------------------------------------------------------------
  const wFull = fitBoltzmannMainJS(phiAll, 0, N - warmup, kNeg, 40.0);
  const gFull = fitAdditionalHeadJS(draws, alphaAdd, adj1, warmup, N, 8.0);

  const prevMain0 = lastDraw.main.map(x => x - 1);
  const prevMainSet = new Set(prevMain0);
  const isMonNext = nextInfo.isMonday ? 1.0 : 0.0;
  const ebNext = alphaEb.subarray(N * 49, N * 49 + 49);
  const zrNext = zRec.subarray(N * 49, N * 49 + 49);
  const aaNext = alphaAdd.subarray(N * 49, N * 49 + 49);

  const expM = N * P0_MAIN, sdM = Math.sqrt(N * P0_MAIN * (1 - P0_MAIN));
  const expA = N * P0_ADD, sdA = Math.sqrt(N * P0_ADD * (1 - P0_ADD));
  const dowNote = nextInfo.isMonday ? "Monday horizontal neutrality" : (nextInfo.dayName + " horizontal suppression");

  const scenMeta = {
    empirical: {
      label: "Data-Fitted Empirical Only",
      short_label: "Empirical Only",
      description: `Pure L2-regularized Boltzmann conditional MLE fitted live on all ${N.toLocaleString()} historical draws (#${firstDraw.draw}-#${lastDraw.draw}). Reflects only the weak empirical anomalies in the loaded dataset (+9 vertical links z=${fmtSigned(zVert, 2)}, EB frequency shrinkage, and ${dowNote}).`
    },
    mild_hook: {
      label: "Mild Hook Tilt",
      short_label: "Mild Hook",
      description: "Data-fitted empirical weights augmented with a mild drum popularity-hook prior (+0.08 linear popularity tilt, +0.015 quadratic sweet-spot concentration around U*=+1.80), gently biasing draws toward birthday/center/lucky numbers while retaining edge coverage."
    },
    strong_hook: {
      label: "Strong Near-Miss Hook",
      short_label: "Strong Hook",
      description: "Explicit rigged-drum scenario (+0.18 popularity tilt, +0.035 sweet-spot concentration around U*=+1.80) modeling a mechanism engineered to produce 3-4 popular + 2-3 edge balls per draw, maximizing small fixed-prize wins (Groups 5-7) and near-misses that keep players hooked."
    }
  };

  const outScens = {};
  scenKeys.forEach((sk, sIdx) => {
    const dw = scenDeltas[sk];
    const wEff = new Float64Array(8);
    for (let d = 0; d < 8; d++) wEff[d] = wFull[d] + dw[d];

    const BOpt = 8000, BEval = 12000;
    const postOpt = samplePosteriorMcmcJS(wEff, ebNext, zrNext, resPairCur, isMonNext, vert, horiz, uStd, 800, 60, 10, 6, seedBase + 101 * sIdx + 17);
    const postEval = samplePosteriorMcmcJS(wEff, ebNext, zrNext, resPairCur, isMonNext, vert, horiz, uStd, 1200, 60, 10, 6, seedBase + 137 * sIdx + 9091);

    const pMarg = new Float64Array(49);
    for (let i = 0; i < postEval.length; i++) pMarg[postEval[i]] += 1;
    for (let b = 0; b < 49; b++) pMarg[b] /= BEval;

    const { addDraws: addEval, pAddMarg } = sampleAddGivenMainJS(postEval, BEval, gFull, prevMain0, aaNext, seedBase + 53 * sIdx + 8801);

    const topTickets = optimizeTopTicketsJS(postOpt, BOpt, postEval, addEval, BEval, pMarg, pAddMarg, vert, horiz, uStd, seedBase + 19 * sIdx + 777);
    for (const tk of topTickets) {
      const pCond = predictAddCondJS(gFull, tk.balls0, prevMain0, aaNext);
      const topC = Array.from({ length: 49 }, (_, i) => i).sort((a, b) => pCond[b] - pCond[a]).slice(0, 3);
      tk.cond_top_add = topC.map(b => ({ ball: b + 1, prob: Number(pCond[b].toFixed(5)) }));
      delete tk.balls0;
    }

    // Posterior diagnostics
    let pvSum = 0, puSum = 0;
    for (let b = 0; b < BEval; b++) {
      const off = b * 6;
      for (let i = 0; i < 6; i++) {
        const bi = postEval[off + i];
        puSum += uStd[bi];
        for (let j = i + 1; j < 6; j++) pvSum += vert[bi * 49 + postEval[off + j]];
      }
    }

    const addOrd = Array.from({ length: 49 }, (_, i) => i).sort((a, b) => pAddMarg[b] - pAddMarg[a]);
    const top5Add = addOrd.slice(0, 5).map((b, rIdx) => ({
      rank: rIdx + 1,
      ball: b + 1,
      prob: pAddMarg[b],
      lift_vs_unif: pAddMarg[b] / P0_ADD,
      hist_add_count: Math.round(cumAdd[b]),
      hist_add_z: (cumAdd[b] - expA) / sdA,
      in_prev_main: prevMainSet.has(b),
    }));

    const suppressedPrev = prevMain0.map(b => ({
      ball: b + 1,
      prob: pAddMarg[b],
      lift_vs_unif: pAddMarg[b] / P0_ADD,
      hist_add_count: Math.round(cumAdd[b]),
    }));

    let topB = 0, minB = 0;
    for (let b = 1; b < 49; b++) {
      if (pMarg[b] > pMarg[topB]) topB = b;
      if (pMarg[b] < pMarg[minB]) minB = b;
    }

    const ballsData = [];
    for (let b = 0; b < 49; b++) {
      ballsData.push({
        ball: b + 1,
        row: popDetails[b].row,
        col: popDetails[b].col,
        p_main: Number(pMarg[b].toFixed(6)),
        lift_main: Number((pMarg[b] / P0_MAIN).toFixed(4)),
        p_add: Number(pAddMarg[b].toFixed(6)),
        lift_add: Number((pAddMarg[b] / P0_ADD).toFixed(4)),
        u_std: Number(uStd[b].toFixed(3)),
        u_01: Number(u01[b].toFixed(3)),
        tags: popDetails[b].tags,
        hist_main_count: Math.round(cumMain[b]),
        hist_main_z: Number(((cumMain[b] - expM) / sdM).toFixed(2)),
        hist_add_count: Math.round(cumAdd[b]),
        hist_add_z: Number(((cumAdd[b] - expA) / sdA).toFixed(2)),
        alpha_eb: Number(ebNext[b].toFixed(4)),
        z_rec: Number(zrNext[b].toFixed(3)),
        in_prev_main: prevMainSet.has(b),
      });
    }

    outScens[sk] = {
      key: sk,
      label: scenMeta[sk].label,
      short_label: scenMeta[sk].short_label,
      description: scenMeta[sk].description,
      weights_main: Array.from(wEff).map(x => Number(x.toFixed(5))),
      post_vert_mean: Number((pvSum / BEval).toFixed(4)),
      post_u_mean: Number((puSum / BEval).toFixed(3)),
      top_ball: topB + 1,
      top_ball_prob: Number(pMarg[topB].toFixed(6)),
      min_ball: minB + 1,
      min_ball_prob: Number(pMarg[minB].toFixed(6)),
      balls: ballsData,
      top5_tickets: topTickets,
      top5_add: top5Add,
      suppressed_prev: suppressedPrev,
    };
  });

  const dayNames = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
  const mainNames = ["w_eb", "w_rec", "w_vert", "w_horiz", "w_horiz_mon", "w_res", "beta_1_pop", "beta_2_sweet"];
  const mainMeanings = [
    "Empirical-Bayes Main-6 frequency log-odds weight",
    "Exp-decayed recency z-score weight (half-life 120 draws)",
    `9x6 Vertical neighbor coupling I[|i-j|=9] (empirical z=${fmtSigned(zVert, 2)})`,
    "9x6 Same-row horizontal coupling (Thu/Fri baseline)",
    "Monday interaction on 9x6 same-row horizontal coupling",
    "Regularized residual non-grid pair co-occurrence affinity",
    "Linear 9x6 popularity-hook tilt U(S) = sum u_9x6(i)",
    "Quadratic near-miss sweet-spot concentration -(U(S)-U*)^2",
  ];
  const addNames = ["gamma_freq", "gamma_prev_main", "gamma_adj_main"];
  const addMeanings = [
    "Additional-ball Empirical-Bayes frequency log-odds (Dirichlet shrunk)",
    `Main(t-1) -> Add(t) suppression weight (empirical z=${fmtSigned(zM2A, 2)})`,
    `Additional adjacent-to-Main(t) |a-m|=1 penalty (empirical z=${fmtSigned(zAdj, 2)})`,
  ];
  const weightsTable = [];
  for (let i = 0; i < 8; i++) {
    weightsTable.push({ name: mainNames[i], full: wFull[i], oos_mean: fmMain[i], oos_std: fsMain[i], meaning: mainMeanings[i] });
  }
  for (let i = 0; i < 3; i++) {
    weightsTable.push({ name: addNames[i], full: gFull[i], oos_mean: fmAdd[i], oos_std: fsAdd[i], meaning: addMeanings[i] });
  }

  const elapsedMs = Math.round(performance.now() - t0);
  return {
    engine_label: `Live JS Recomputed (${elapsedMs} ms · 12k MCMC · ${foldW.length} OOS Folds)`,
    mcmc_eval_label: "12,000",
    mcmc_opt_label: "8,000",
    uniform_exact: unifExact,
    live_stats: liveStats,
    backtest: btSummary,
    next_draw: {
      target_draw: nextInfo.draw,
      target_date: nextInfo.date,
      target_dow: nextInfo.dayName,
      prev_draw: lastDraw.draw,
      prev_date: lastDraw.date,
      prev_dow: dayNames[lastDraw.dow] || "Draw",
      prev_main: lastDraw.main.slice(),
      prev_add: lastDraw.add,
      n_train_draws: N,
      train_first_draw: firstDraw.draw,
      train_first_date: firstDraw.date,
      u_star: U_STAR,
      scenarios: outScens,
    },
    fitted_weights_table: weightsTable,
  };
}

// ===========================================================================
// 100% Dynamic Rendering Functions (Unified Shared UI — Zero Hardcoded Labels)
// ===========================================================================
function renderSpotlight(sc) {
  const p = DATA.next_draw;
  const dayShort = (p.target_dow || "").slice(0, 3);
  document.getElementById("spotTitle").textContent =
    `Draw #${p.target_draw} Predictions · ${dayShort}, ${p.target_date}`;
  document.getElementById("spotSubtitle").textContent =
    `${sc.label} · Non-Random Boltzmann Subset + Hook Model · Maximize Fixed-Prize Hit Rate (Groups 5–7) · Trained on ${p.n_train_draws.toLocaleString()} draws`;

  // Primary Pick #1
  const t1 = sc.top5_tickets[0];
  const t1Add = t1.cond_top_add[0];
  const pCard = document.getElementById("spotPrimaryCard");
  pCard.classList.toggle("selected", activeTicketIdx === 0);
  const vLabel1 = t1.vert_links.length
    ? `${t1.vert_links.length} (${t1.vert_links.map(([a, b]) => `${a}-${b}`).slice(0, 2).join(", ")}${t1.vert_links.length > 2 ? "…" : ""})`
    : "0";
  pCard.innerHTML = `
    <div class="toto-primary-left">
      <div class="toto-rank-pill">
        <span class="toto-rank-badge">★ TOP PICK #1</span>
        <span class="toto-rank-hint">Click to highlight on 9&times;6 slip</span>
      </div>
      <div class="toto-ball-row">
        ${t1.balls.map(b => `<span class="toto-ball-lg">${b}</span>`).join("")}
        <span class="toto-ball-plus">+</span>
        <span class="toto-ball-add-wrap" title="Top Conditional Additional Ball (${fmtPct(t1Add.prob, 2)})">
          <span class="toto-ball-lg is-add">${t1Add.ball}</span>
          <span class="toto-ball-add-lbl">Top Add</span>
        </span>
      </div>
    </div>
    <div class="toto-primary-metrics">
      <div class="toto-pmetric">
        <div class="toto-pmetric-lbl">Hit &ge;3 Prob</div>
        <div class="toto-pmetric-val accent">${fmtPct(t1.p_hit3plus, 2)}</div>
      </div>
      <div class="toto-pmetric">
        <div class="toto-pmetric-lbl">Exp Fixed Prize</div>
        <div class="toto-pmetric-val">${fmtDollar(t1.efp, 4)}</div>
      </div>
      <div class="toto-pmetric">
        <div class="toto-pmetric-lbl">+9 Links</div>
        <div class="toto-pmetric-val">${vLabel1}</div>
      </div>
    </div>
  `;

  // Picks #2 - #5 Quick-Glance Grid
  const altWrap = document.getElementById("spotAltGrid");
  altWrap.innerHTML = sc.top5_tickets.slice(1).map((tk, i) => {
    const idx = i + 1;
    const cAdd = tk.cond_top_add[0];
    return `
      <div class="toto-alt-card${activeTicketIdx === idx ? " selected" : ""}" data-tidx="${idx}" role="button" tabindex="0">
        <div class="toto-alt-top">
          <span class="toto-alt-rank">Pick #${tk.rank}</span>
          <span class="toto-alt-tag">${tk.vert_links.length} +9 link${tk.vert_links.length === 1 ? "" : "s"}</span>
        </div>
        <div class="toto-alt-balls">
          ${tk.balls.map(b => `<span class="toto-ball-md">${b}</span>`).join("")}
          <span class="toto-ball-md is-add" title="Best Conditional Add #${cAdd.ball} (${fmtPct(cAdd.prob, 2)})">+${cAdd.ball}</span>
        </div>
        <div class="toto-alt-meta">
          <span>Hit &ge;3: <strong>${fmtPct(tk.p_hit3plus, 2)}</strong></span>
          <span>EFP: <strong>${fmtDollar(tk.efp, 3)}</strong></span>
        </div>
      </div>
    `;
  }).join("");

  altWrap.querySelectorAll(".toto-alt-card").forEach(el => {
    const pick = () => {
      activeTicketIdx = parseInt(el.dataset.tidx, 10);
      renderAllDynamic();
    };
    el.addEventListener("click", pick);
    el.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); }
    });
  });
}

function renderDynamicHeaders() {
  const p = DATA.next_draw;
  const bt = DATA.backtest;
  const ls = DATA.live_stats;

  document.title = `Model 2A — Draw #${p.target_draw} Hit-Rate & Fixed-Prize Maximizer | Singapore Toto`;
  document.getElementById("slipPrevLegend").innerHTML =
    `<span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:#fb7185;margin-right:4px;"></span>Draw #${p.prev_draw} Main-6 (Add-suppressed)`;
  const evalLbl = DATA.mcmc_eval_label || "100,000";

  document.getElementById("addHeaderTitle").innerHTML =
    `Dedicated Additional-Ball Conditional Head &mdash; P<sub>${p.target_draw}</sub>(a | S, H<sub>${p.prev_draw}</sub>)`;
  document.getElementById("addSuppBadge").innerHTML =
    `Main(t&minus;1)&rarr;Add(t) Suppression: z = ${fmtSigned(ls.z_m2a, 2)}`;
  document.getElementById("addTop5Sub").textContent =
    `Top 5 Marginal Additional-Ball Predictions (Rao-Blackwellized over ${evalLbl} Main-6 posterior draws · Uniform = 2.04%):`;
  document.getElementById("suppBoxTitle").textContent =
    `Suppressed Additional Candidates (Draw #${p.prev_draw} Main-6)`;
  document.getElementById("suppBoxDesc").innerHTML =
    `Historically across ${ls.n_draws.toLocaleString()} draws, balls appearing in Main(t&minus;1) re-appear as Additional(t) ` +
    `${ls.obs_m2a} times vs ${ls.exp_m2a.toFixed(1)} expected (z = ${fmtSigned(ls.z_m2a, 2)}). ` +
    `All six Draw #${p.prev_draw} Main balls receive a negative conditional weight:`;
  document.getElementById("addBarCaption").textContent =
    `All 49 Additional-Ball Marginal Probabilities (Amber = Top 5, Rose = Draw #${p.prev_draw} Main Suppressed, Hover bar for details):`;

  document.getElementById("btHeaderTitle").innerHTML =
    `Strict Walk-Forward Out-of-Sample Backtest (Last ${bt.n_oos} Draws: #${bt.oos_start_draw} &ndash; #${bt.oos_end_draw})`;
  document.getElementById("btHeaderSub").textContent =
    `Zero lookahead · Expanding training window · Refit every ${bt.refit_every} draws (${bt.n_folds} folds)`;
  document.getElementById("weightsTableTitle").textContent =
    `Fitted Boltzmann & Additional-Head Weights (Full ${p.n_train_draws.toLocaleString()} Draws & OOS Fold Stability)`;

  const footLeft = document.getElementById("totoFooterLeft");
  if (footLeft) {
    footLeft.textContent = `Model 2A (Boltzmann Subset + Hook) · Trained on ${p.n_train_draws.toLocaleString()} draws (#${p.train_first_draw}–#${p.prev_draw}) · ${DATA.engine_label || "Precomputed Snapshot"}`;
  }
}

function renderKpis(sc) {
  const tSel = sc.top5_tickets[activeTicketIdx];
  const u = DATA.uniform_exact;
  const ls = DATA.live_stats;
  const hitLift = (tSel.p_hit3plus / u.p_hit3plus - 1) * 100;
  const efpLift = (tSel.efp / u.efp - 1) * 100;
  document.getElementById("kpiGrid").innerHTML = `
    <div class="toto-kpi">
      <div class="toto-kpi-label">Pick #${tSel.rank} Hit Rate (&ge;3)</div>
      <div class="toto-kpi-value accent">${fmtPct(tSel.p_hit3plus, 2)}</div>
      <div class="toto-kpi-sub">Uniform: ${fmtPct(u.p_hit3plus, 2)} (${fmtSigned(hitLift, 1)}% model lift)</div>
    </div>
    <div class="toto-kpi">
      <div class="toto-kpi-label">Model Expected Fixed Prize</div>
      <div class="toto-kpi-value" style="color:#34d399;">${fmtDollar(tSel.efp, 4)}</div>
      <div class="toto-kpi-sub">Per $1 ticket &bull; Unif: ${fmtDollar(u.efp, 4)} (${fmtSigned(efpLift, 1)}%)</div>
    </div>
    <div class="toto-kpi">
      <div class="toto-kpi-label">Highest-Prob Main Ball</div>
      <div class="toto-kpi-value">#${sc.top_ball} <span style="font-size:14px;color:var(--accent);">(${fmtPct(sc.top_ball_prob, 2)})</span></div>
      <div class="toto-kpi-sub">Lowest: #${sc.min_ball} (${fmtPct(sc.min_ball_prob, 2)}) &bull; Unif: 12.24%</div>
    </div>
    <div class="toto-kpi">
      <div class="toto-kpi-label">Posterior +9 Links &amp; U(S)</div>
      <div class="toto-kpi-value">${sc.post_vert_mean.toFixed(3)} <span style="font-size:14px;color:var(--text-soft);">· U=${fmtSigned(sc.post_u_mean, 2)}</span></div>
      <div class="toto-kpi-sub">Obs +9: ${ls.obs_vert_mean.toFixed(3)} (z=${fmtSigned(ls.z_vert, 2)}) &bull; U*=${DATA.next_draw.u_star.toFixed(2)}</div>
    </div>
  `;
}

function renderBetSlip(sc) {
  const grid = document.getElementById("slipGrid");
  const prevDraw = DATA.next_draw.prev_draw;
  const ticket = sc.top5_tickets[activeTicketIdx];
  const ticketSet = new Set(ticket.balls);
  const vLinkSet = new Set();
  ticket.vert_links.forEach(([a, b]) => { vLinkSet.add(a); vLinkSet.add(b); });

  document.getElementById("activeTicketPill").textContent = `Pick #${ticket.rank} Highlighted (${ticket.vert_links.length} +9 links)`;

  const vals = sc.balls.map(b => activeLayer === "p_main" ? b.p_main : (activeLayer === "u_std" ? b.u_std : b.hist_main_z));
  const vmin = Math.min(...vals);
  const vmax = Math.max(...vals);
  const span = Math.max(vmax - vmin, 1e-9);

  let html = "";
  sc.balls.forEach((b, idx) => {
    const t = (vals[idx] - vmin) / span;
    const bg = heatColor(t);
    const isSel = ticketSet.has(b.ball);
    const isV = vLinkSet.has(b.ball);
    const cls = `slip-cell${isSel ? " selected-ticket" : ""}${isV ? " vert-partner" : ""}`;
    let mainMetric = "", subMetric = "";
    if (activeLayer === "p_main") {
      mainMetric = (b.p_main * 100).toFixed(2) + "%";
      subMetric = b.lift_main.toFixed(2) + "×";
    } else if (activeLayer === "u_std") {
      mainMetric = fmtSigned(b.u_std, 2);
      subMetric = "pop";
    } else {
      mainMetric = fmtSigned(b.hist_main_z, 1) + "σ";
      subMetric = b.hist_main_count + "×";
    }
    html += `
      <div class="${cls}" data-ball="${b.ball}" style="background:${bg};">
        ${b.in_prev_main ? `<span class="cell-dot-prev" title="Draw #${prevDraw} Main-6"></span>` : ''}
        <div class="cell-num">${b.ball}</div>
        <div class="cell-metric">${mainMetric}</div>
        <div class="cell-lift">${subMetric}</div>
      </div>
    `;
  });

  html += `
    <div class="void-block">
      QP / VOID CUTOUT
      <span>Asymmetric 9&times;6 Slip Footprint (Beneath 41&ndash;45)</span>
    </div>
  `;
  grid.innerHTML = html;

  grid.querySelectorAll(".slip-cell").forEach(el => {
    el.addEventListener("click", () => {
      const num = parseInt(el.dataset.ball, 10);
      inspectBall(sc.balls[num - 1]);
    });
  });

  requestAnimationFrame(() => drawVerticalConnectors(ticket));
}

function drawVerticalConnectors(ticket) {
  const stage = document.getElementById("slipStage");
  const svg = document.getElementById("slipSvg");
  const sRect = stage.getBoundingClientRect();
  if (!sRect.width || !sRect.height) return;
  svg.setAttribute("viewBox", `0 0 ${sRect.width} ${sRect.height}`);

  let lines = "";
  ticket.vert_links.forEach(([a, b]) => {
    const elA = document.querySelector(`.slip-cell[data-ball="${a}"]`);
    const elB = document.querySelector(`.slip-cell[data-ball="${b}"]`);
    if (!elA || !elB) return;
    const rA = elA.getBoundingClientRect();
    const rB = elB.getBoundingClientRect();
    const x = (rA.left + rA.width / 2) - sRect.left;
    const y1 = rA.bottom - sRect.top - 2;
    const y2 = rB.top - sRect.top + 2;
    lines += `
      <line x1="${x}" y1="${y1}" x2="${x}" y2="${y2}" stroke="#34d399" stroke-width="4.5" stroke-linecap="round" />
      <circle cx="${x}" cy="${(y1 + y2) / 2}" r="8" fill="#064e3b" stroke="#34d399" stroke-width="1.5" />
      <text x="${x}" y="${(y1 + y2) / 2 + 3.2}" text-anchor="middle" fill="#a7f3d0" font-size="8.5" font-weight="800">+9</text>
    `;
  });
  svg.innerHTML = lines;
}

function inspectBall(b) {
  const tags = b.tags.length ? b.tags.join(", ") : "Neutral zone";
  document.getElementById("ballInspector").innerHTML = `
    <div>
      <strong style="color:#fff;">Ball #${b.ball}</strong> (Row ${b.row + 1}, Col ${b.col + 1}) &bull;
      Main P = <strong style="color:var(--accent);">${fmtPct(b.p_main, 2)}</strong> (${b.lift_main.toFixed(2)}&times; unif) &bull;
      Add P = <strong style="color:#fda4af;">${fmtPct(b.p_add, 2)}</strong> (${b.lift_add.toFixed(2)}&times; unif)
    </div>
    <div>
      Hist Main: <strong>${b.hist_main_count}</strong> (${fmtSigned(b.hist_main_z, 2)}&sigma;) &bull;
      Recency z: <strong>${fmtSigned(b.z_rec, 2)}</strong> &bull;
      u<sub>9&times;6</sub>: <strong>${fmtSigned(b.u_std, 2)}</strong> (${tags})
    </div>
  `;
}

function renderSelectedTicketPanel(sc) {
  const p = DATA.next_draw;
  const tk = sc.top5_tickets[activeTicketIdx];
  const vSet = new Set();
  tk.vert_links.forEach(([a, b]) => { vSet.add(a); vSet.add(b); });
  const vText = tk.vert_links.length
    ? tk.vert_links.map(([a, b]) => `${a}-${b}`).join(", ")
    : "None";
  const optLbl = DATA.mcmc_opt_label || "60,000";
  const evalLbl = DATA.mcmc_eval_label || "100,000";
  const prevShort = (p.prev_dow || "").slice(0, 3);

  document.getElementById("detailCardTitle").textContent = `Pick #${tk.rank} Diagnostics & Fixed-Prize Breakdown`;
  document.getElementById("scenarioDesc").innerHTML = `<strong>${sc.label}:</strong> ${sc.description}`;

  const condChips = tk.cond_top_add.map((c, idx) => `
    <span class="m2a-cond-chip">
      <span class="toto-ball-md is-add" style="width:26px;height:26px;font-size:11px;">${c.ball}</span>
      <span>#${idx + 1}: <strong>${fmtPct(c.prob, 2)}</strong></span>
    </span>
  `).join("");

  document.getElementById("selectedTicketDetail").innerHTML = `
    <div class="m2a-detail-balls">
      ${tk.balls.map(b => `<span class="m2a-ball-chip${vSet.has(b) ? " in-vlink" : ""}">${b}</span>`).join("")}
    </div>
    <div class="m2a-stat-grid">
      <div class="m2a-stat-box">
        <div class="m2a-stat-lbl">Group 5 ($50 · 4 Main)</div>
        <div class="m2a-stat-val">${fmtPct(tk.p_gr5, 3)}</div>
      </div>
      <div class="m2a-stat-box">
        <div class="m2a-stat-lbl">Group 6 ($25 · 3+Add)</div>
        <div class="m2a-stat-val">${fmtPct(tk.p_gr6, 3)}</div>
      </div>
      <div class="m2a-stat-box">
        <div class="m2a-stat-lbl">Group 7 ($10 · 3 Main)</div>
        <div class="m2a-stat-val">${fmtPct(tk.p_gr7, 2)}</div>
      </div>
      <div class="m2a-stat-box">
        <div class="m2a-stat-lbl">Expected Matches</div>
        <div class="m2a-stat-val">${tk.exp_matches.toFixed(3)} / 6</div>
      </div>
    </div>
    <div class="m2a-meta-list">
      <div><span>+9 Vertical Links</span><strong style="color:#34d399;">${vText}</strong></div>
      <div><span>Popularity Mix / U(S)</span><strong>${tk.n_popular} Popular / ${tk.n_edge} Edge (${fmtSigned(tk.u_sum, 2)})</strong></div>
      <div><span>Draw Sum &amp; Odd/Even</span><strong>Sum ${tk.sum6} &bull; ${tk.odd_count} Odd / ${6 - tk.odd_count} Even</strong></div>
      <div><span>Last Draw (#${p.prev_draw}, ${prevShort})</span><strong>[${p.prev_main.join(", ")}] + ${p.prev_add}</strong></div>
      <div><span>Compute Engine</span><strong style="color:#34d399;" id="engineModeVal">${DATA.engine_label || "Precomputed Python Snapshot"}</strong></div>
    </div>
    <div class="m2a-cond-box">
      <div class="m2a-cond-title">Top 3 Conditional Additional Balls Given Pick #${tk.rank}:</div>
      <div class="m2a-cond-row">${condChips}</div>
    </div>
    <p class="m2a-method-note">
      Optimized on ${optLbl} MCMC draws via smooth 1st+2nd-order inclusion moments &amp; 1-ball swap local search,
      then scored on an independent ${evalLbl}-draw held-out MCMC sample (zero optimizer&rsquo;s curse).
    </p>
  `;
}

function renderAdditional(sc) {
  const prevDraw = DATA.next_draw.prev_draw;
  document.getElementById("addTop5").innerHTML = sc.top5_add.map(a => `
    <div class="add-card">
      <div style="font-size:10.5px;color:var(--muted);font-weight:700;">RANK #${a.rank}</div>
      <div class="add-card-ball">${a.ball}</div>
      <div style="font-size:13px;font-weight:800;color:#fff;font-family:var(--font-mono);">${fmtPct(a.prob, 2)}</div>
      <div style="font-size:11px;color:#34d399;font-weight:700;">${a.lift_vs_unif.toFixed(2)}&times; unif</div>
      <div style="font-size:10.5px;color:var(--muted);margin-top:2px;">Hist: ${a.hist_add_count}&times; (${fmtSigned(a.hist_add_z, 1)}&sigma;)</div>
    </div>
  `).join("");

  document.getElementById("suppressedRow").innerHTML = sc.suppressed_prev.map(s => `
    <div class="supp-chip">
      <b>#${s.ball}</b>
      <span>${fmtPct(s.prob, 2)} (${s.lift_vs_unif.toFixed(2)}&times;)</span>
    </div>
  `).join("");

  const top5Set = new Set(sc.top5_add.map(x => x.ball));
  const maxP = Math.max(...sc.balls.map(b => b.p_add));
  const strip = document.getElementById("addBarStrip");
  strip.innerHTML = sc.balls.map(b => {
    const hPct = Math.max(6, Math.round((b.p_add / maxP) * 100));
    const cls = b.in_prev_main ? "supp" : (top5Set.has(b.ball) ? "top" : "");
    return `
      <div class="add-bar-col" data-aball="${b.ball}">
        <div class="add-bar-fill ${cls}" style="height:${hPct}%;"></div>
      </div>
    `;
  }).join("");

  strip.querySelectorAll(".add-bar-col").forEach(el => {
    el.addEventListener("mouseenter", () => {
      const b = sc.balls[parseInt(el.dataset.aball, 10) - 1];
      const note = b.in_prev_main ? ` [SUPPRESSED: in Draw #${prevDraw} Main-6]` : "";
      document.getElementById("addHoverInfo").textContent =
        `Ball #${b.ball}: P(Add) = ${fmtPct(b.p_add, 2)} (${b.lift_add.toFixed(2)}× unif) | Hist Add: ${b.hist_add_count}× (${fmtSigned(b.hist_add_z, 2)}σ)${note}`;
    });
  });
}

function renderBacktestPanel() {
  const bt = DATA.backtest;
  const emp = bt.scenarios.empirical;
  const mild = bt.scenarios.mild_hook;
  const strong = bt.scenarios.strong_hook;
  const u = bt.uniform;
  const am = bt.additional_model;
  const totalT5Bets = (bt.n_oos * 5).toLocaleString();

  const subVerdict = emp.subset_ll_lift_cum >= 0
    ? `a modest positive cumulative subset log-likelihood lift of <strong>${fmtSigned(emp.subset_ll_lift_cum, 2)} nats</strong> over ${bt.n_oos} draws (${fmtSigned(emp.subset_ll_lift_mean, 4)}/draw)`
    : `a slight negative cumulative subset log-likelihood lift of <strong>${fmtSigned(emp.subset_ll_lift_cum, 2)} nats</strong> over ${bt.n_oos} draws (${fmtSigned(emp.subset_ll_lift_mean, 4)}/draw)`;
  const addVerdict = am.add_cum_ll_gain >= 0
    ? `<strong>${fmtSigned(am.add_cum_ll_gain, 2)} nats</strong> cumulative log-loss gain (Top-5 hit rate ${fmtPct(am.add_top5_hit, 2)} vs uniform ${fmtPct(u.add_top5_hit, 2)})`
    : `<strong>${fmtSigned(am.add_cum_ll_gain, 2)} nats</strong> cumulative log-loss difference (Top-5 hit rate ${fmtPct(am.add_top5_hit, 2)} vs uniform ${fmtPct(u.add_top5_hit, 2)})`;

  document.getElementById("honestVerdict").innerHTML = `
    <strong>Honest Out-of-Sample Verdict (Draws #${bt.oos_start_draw}&ndash;#${bt.oos_end_draw}, n=${bt.n_oos}):</strong>
    When trained strictly causally without lookahead (refit every ${bt.refit_every} draws), the <em>Data-Fitted Empirical</em>
    Boltzmann model produces ${subVerdict}, and per-ball log-loss difference of
    <strong>${fmtSigned(emp.ll_ball_diff_bps, 2)} bps</strong> vs Uniform.
    The dedicated Additional-ball head shows ${addVerdict}.
    On real historical draws, injecting strong artificial popularity-hook priors (<em>Mild / Strong Hook</em>)
    ${strong.subset_ll_lift_cum < emp.subset_ll_lift_cum ? "degrades out-of-sample likelihood because real Singapore Toto draws do not exhibit strong birthday/popularity rigging" : "shifts likelihood slightly"} &mdash;
    confirming that the Hook Toggle is best understood as a <em>what-if scenario</em> under Assumption 2A rather than a proven historical arbitrage.
    Realized Top-5 fixed-prize return (per $1 bet): Empirical <strong>${fmtDollar(emp.t5_efp_per_dollar, 4)}</strong> vs exact Uniform expectation <strong>${fmtDollar(u.exact_efp_per_dollar, 4)}</strong> (&plusmn;${u.se_efp_t5.toFixed(3)} 1&sigma; sampling noise).
  `;

  const rows = [
    ["Uniform Baseline (Exact / Benchmark)", u.ll_ball, 0, u.brier_ball, 0, 0, 0, u.exact_hit_rate, u.exact_efp_per_dollar, u.exact_hit_rate, u.exact_efp_per_dollar, "Analytical"],
    ["Model 2A: Data-Fitted Empirical", emp.ll_ball, emp.ll_ball_diff_bps, emp.brier_ball, emp.brier_diff_bps, emp.subset_ll_lift_mean, emp.subset_ll_lift_cum, emp.t1_hit_rate, emp.t1_efp_per_dollar, emp.t5_hit_rate, emp.t5_efp_per_dollar, `G5:${emp.t5_groups.G5} G6:${emp.t5_groups.G6} G7:${emp.t5_groups.G7}`],
    ["Model 2A: Mild Hook Tilt", mild.ll_ball, mild.ll_ball_diff_bps, mild.brier_ball, mild.brier_diff_bps, mild.subset_ll_lift_mean, mild.subset_ll_lift_cum, mild.t1_hit_rate, mild.t1_efp_per_dollar, mild.t5_hit_rate, mild.t5_efp_per_dollar, `G5:${mild.t5_groups.G5} G6:${mild.t5_groups.G6} G7:${mild.t5_groups.G7}`],
    ["Model 2A: Strong Near-Miss Hook", strong.ll_ball, strong.ll_ball_diff_bps, strong.brier_ball, strong.brier_diff_bps, strong.subset_ll_lift_mean, strong.subset_ll_lift_cum, strong.t1_hit_rate, strong.t1_efp_per_dollar, strong.t5_hit_rate, strong.t5_efp_per_dollar, `G5:${strong.t5_groups.G5} G6:${strong.t5_groups.G6} G7:${strong.t5_groups.G7}`]
  ];

  const clsSign = (v) => v > 1e-6 ? "pos" : (v < -1e-6 ? "neg" : "neu");

  document.getElementById("backtestTable").innerHTML = `
    <thead>
      <tr>
        <th>Model / Scenario (OOS n=${bt.n_oos})</th>
        <th>Ball Log-Loss</th>
        <th>LL Adv (bps)</th>
        <th>Brier Score</th>
        <th>Subset LL/Draw</th>
        <th>Cum. Subset LL</th>
        <th>Top-1 Hit (&ge;3)</th>
        <th>Top-1 Return/$1</th>
        <th>Top-5 Hit (&ge;3)</th>
        <th>Top-5 Return/$1</th>
        <th>Top-5 Fixed Prizes (${totalT5Bets} bets)</th>
      </tr>
    </thead>
    <tbody>
      ${rows.map((r, i) => `
        <tr>
          <td style="font-weight:${i === 1 ? "800" : "600"};color:${i === 1 ? "var(--accent)" : "var(--text)"};">${r[0]}</td>
          <td>${r[1].toFixed(5)}</td>
          <td class="${clsSign(r[2])}">${i === 0 ? "0.00" : fmtSigned(r[2], 2)}</td>
          <td>${r[3].toFixed(5)}</td>
          <td class="${clsSign(r[5])}">${i === 0 ? "0.0000" : fmtSigned(r[5], 4)}</td>
          <td class="${clsSign(r[6])}">${i === 0 ? "0.00" : fmtSigned(r[6], 2)}</td>
          <td>${fmtPct(r[7], 2)}</td>
          <td>${fmtDollar(r[8], 4)}</td>
          <td>${fmtPct(r[9], 2)}</td>
          <td class="${clsSign(r[10] - u.exact_efp_per_dollar)}">${fmtDollar(r[10], 4)}</td>
          <td style="color:var(--muted);">${r[11]}</td>
        </tr>
      `).join("")}
    </tbody>
  `;

  const wRows = DATA.fitted_weights_table;
  document.getElementById("weightsTable").innerHTML = `
    <thead>
      <tr>
        <th>Parameter</th>
        <th>Full Fit</th>
        <th>OOS Mean &plusmn; SD</th>
        <th>Physical Interpretation</th>
      </tr>
    </thead>
    <tbody>
      ${wRows.map(r => `
        <tr>
          <td style="font-family:var(--font-mono);color:var(--accent);font-weight:700;">${r.name}</td>
          <td class="${clsSign(r.full)}">${fmtSigned(r.full, 4)}</td>
          <td style="color:var(--muted);">${fmtSigned(r.oos_mean, 4)} &plusmn; ${r.oos_std.toFixed(4)}</td>
          <td style="text-align:left;white-space:normal;color:var(--muted);font-size:11.5px;">${r.meaning}</td>
        </tr>
      `).join("")}
    </tbody>
  `;
}

function renderBacktestChart() {
  const s = DATA.backtest.series;
  const svg = document.getElementById("btChartSvg");
  const W = 680, H = 280, padL = 56, padR = 18, padT = 18, padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  let lines = [], title = "", yFmt = v => v.toFixed(1), zeroLine = true;
  if (activeChart === "sub_lift") {
    title = "Cumulative Out-of-Sample Subset Log-Likelihood Lift vs Uniform (nats, higher = better)";
    lines = [
      { label: "Data-Fitted Empirical", data: s.empirical_cum_sub_lift, color: "#f59e0b", width: 2.6 },
      { label: "Mild Hook Tilt", data: s.mild_hook_cum_sub_lift, color: "#38bdf8", width: 2.0 },
      { label: "Strong Near-Miss Hook", data: s.strong_hook_cum_sub_lift, color: "#fb7185", width: 2.0 }
    ];
    yFmt = v => fmtSigned(v, 1);
  } else if (activeChart === "ll_bps") {
    title = "Cumulative Per-Ball Log-Loss Advantage vs Uniform (basis points, positive = beats uniform)";
    lines = [
      { label: "Data-Fitted Empirical", data: s.empirical_cum_ll_bps, color: "#f59e0b", width: 2.6 },
      { label: "Mild Hook Tilt", data: s.mild_hook_cum_ll_bps, color: "#38bdf8", width: 2.0 },
      { label: "Strong Near-Miss Hook", data: s.strong_hook_cum_ll_bps, color: "#fb7185", width: 2.0 }
    ];
    yFmt = v => fmtSigned(v, 0);
  } else {
    title = "Cumulative Simulated Fixed-Prize Payout per $1/Draw (Top-5 Portfolio Avg, $)";
    zeroLine = false;
    lines = [
      { label: "Uniform Exact EV ($0.241/draw)", data: s.unif_cum_t5_ret_ds, color: "#94a3b8", width: 1.8, dash: "5,4" },
      { label: "Data-Fitted Empirical", data: s.empirical_cum_t5_ret, color: "#f59e0b", width: 2.6 },
      { label: "Mild Hook Tilt", data: s.mild_hook_cum_t5_ret, color: "#38bdf8", width: 2.0 },
      { label: "Strong Near-Miss Hook", data: s.strong_hook_cum_t5_ret, color: "#fb7185", width: 2.0 }
    ];
    yFmt = v => "$" + v.toFixed(0);
  }

  document.getElementById("chartTitle").textContent = title;
  const allVals = lines.flatMap(l => l.data);
  if (zeroLine) allVals.push(0);
  let yMin = Math.min(...allVals);
  let yMax = Math.max(...allVals);
  const yPad = Math.max((yMax - yMin) * 0.12, 0.5);
  yMin -= yPad; yMax += yPad;

  const n = s.draws_ds.length;
  const xPos = i => padL + (i / Math.max(n - 1, 1)) * plotW;
  const yPos = v => padT + (1 - (v - yMin) / (yMax - yMin)) * plotH;

  let svgHtml = "";
  for (let g = 0; g <= 4; g++) {
    const v = yMin + (g / 4) * (yMax - yMin);
    const y = yPos(v);
    svgHtml += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="rgba(148,163,184,0.16)" stroke-width="1" />`;
    svgHtml += `<text x="${padL - 8}" y="${y + 3.5}" text-anchor="end" fill="#94a3b8" font-size="10.5">${yFmt(v)}</text>`;
  }
  if (zeroLine) {
    const y0 = yPos(0);
    svgHtml += `<line x1="${padL}" y1="${y0}" x2="${W - padR}" y2="${y0}" stroke="#64748b" stroke-width="1.2" stroke-dasharray="4,4" />`;
  }
  for (let t = 0; t <= 4; t++) {
    const idx = Math.round((t / 4) * (n - 1));
    const x = xPos(idx);
    svgHtml += `<text x="${x}" y="${H - 10}" text-anchor="middle" fill="#94a3b8" font-size="10.5">#${s.draws_ds[idx]}</text>`;
  }
  lines.forEach(l => {
    const pts = l.data.map((v, i) => `${xPos(i).toFixed(1)},${yPos(v).toFixed(1)}`).join(" ");
    const dashAttr = l.dash ? ` stroke-dasharray="${l.dash}"` : "";
    svgHtml += `<polyline fill="none" stroke="${l.color}" stroke-width="${l.width}"${dashAttr} points="${pts}" />`;
  });

  svg.innerHTML = svgHtml;
  document.getElementById("chartLegend").innerHTML = lines.map(l =>
    `<span><span class="legend-dot" style="background:${l.color};"></span>${l.label} (end: <strong>${yFmt(l.data[l.data.length - 1])}</strong>)</span>`
  ).join("");
}

function renderAllDynamic() {
  const sc = DATA.next_draw.scenarios[activeScen];
  renderSpotlight(sc);
  renderKpis(sc);
  renderBetSlip(sc);
  renderSelectedTicketPanel(sc);
  renderAdditional(sc);
}

function renderEntireDashboard() {
  renderDynamicHeaders();
  renderAllDynamic();
  renderBacktestPanel();
  renderBacktestChart();
}

function isSnapshotMatch(draws) {
  if (!draws || draws.length !== EMBEDDED_SIG.n_draws) return false;
  const first = draws[0], last = draws[draws.length - 1];
  return first.draw === EMBEDDED_SIG.first_draw &&
         last.draw === EMBEDDED_SIG.last_draw &&
         last.date === EMBEDDED_SIG.last_date &&
         last.add === EMBEDDED_SIG.last_add;
}

function setRecomputingBanner(visible, text) {
  const wrap = document.getElementById("recomputeBannerWrap");
  const el = document.getElementById("recomputeBanner");
  if (!wrap || !el) return;
  if (visible) {
    el.textContent = text || "Recomputing Model 2A live...";
    wrap.classList.add("show");
  } else {
    wrap.classList.remove("show");
  }
}

// Primary Pick #1 click/keyboard binding (Selects Pick #1 and highlights on 9x6 slip)
const primaryCardEl = document.getElementById("spotPrimaryCard");
if (primaryCardEl) {
  const selectPrimary = () => { activeTicketIdx = 0; renderAllDynamic(); };
  primaryCardEl.addEventListener("click", selectPrimary);
  primaryCardEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); selectPrimary(); }
  });
}

// Bind segmented controls (.toto-seg-btn)
document.querySelectorAll("#scenarioToggle .toto-seg-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#scenarioToggle .toto-seg-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    activeScen = btn.dataset.scen;
    activeTicketIdx = 0;
    renderAllDynamic();
  });
});

document.querySelectorAll("#layerToggle .toto-seg-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#layerToggle .toto-seg-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    activeLayer = btn.dataset.layer;
    renderBetSlip(DATA.next_draw.scenarios[activeScen]);
  });
});

document.querySelectorAll("#chartToggle .toto-seg-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#chartToggle .toto-seg-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    activeChart = btn.dataset.chart;
    renderBacktestChart();
  });
});

window.addEventListener("resize", () => {
  if (!DATA || !DATA.next_draw) return;
  const sc = DATA.next_draw.scenarios[activeScen];
  drawVerticalConnectors(sc.top5_tickets[activeTicketIdx]);
});

// Initialize via shared Live Data Sync module
window.TotoDataSync.init((draws, nextInfo, source) => {
  CURRENT_DRAWS = draws;
  CURRENT_NEXT = nextInfo;
  CURRENT_SOURCE = source;
  activeTicketIdx = 0;

  if (isSnapshotMatch(draws)) {
    DATA = EMBEDDED_PAYLOAD;
    DATA.next_draw.target_draw = nextInfo.draw;
    DATA.next_draw.target_date = nextInfo.date;
    DATA.next_draw.target_dow = nextInfo.dayName;
    setRecomputingBanner(false);
    renderEntireDashboard();
    if (window.TotoPredictionLog && DATA && DATA.next_draw && DATA.next_draw.scenarios) {
      const emp = DATA.next_draw.scenarios.empirical;
      window.TotoPredictionLog.update(draws, {
        model_key: "model2a",
        target_draw: nextInfo.draw,
        target_date: nextInfo.date,
        target_dow: nextInfo.dayName,
        source_draw: draws[draws.length - 1].draw,
        top5: emp.top5_tickets.map(t => t.balls),
        top_add: emp.top5_add && emp.top5_add.length ? emp.top5_add[0].ball : null,
        summary: `Empirical · Hit>=3 ${(emp.top5_tickets[0].p_hit3plus * 100).toFixed(2)}% · EFP $${emp.top5_tickets[0].efp.toFixed(3)}`,
      });
    }
  } else {
    setRecomputingBanner(true, `Recomputing Model 2A live on ${draws.length.toLocaleString()} draws (target Draw #${nextInfo.draw})...`);
    setTimeout(() => {
      try {
        DATA = recomputeModel2ALive(draws, nextInfo);
        renderEntireDashboard();
        if (window.TotoPredictionLog && DATA && DATA.next_draw && DATA.next_draw.scenarios) {
          const emp = DATA.next_draw.scenarios.empirical;
          window.TotoPredictionLog.update(draws, {
            model_key: "model2a",
            target_draw: nextInfo.draw,
            target_date: nextInfo.date,
            target_dow: nextInfo.dayName,
            source_draw: draws[draws.length - 1].draw,
            top5: emp.top5_tickets.map(t => t.balls),
            top_add: emp.top5_add && emp.top5_add.length ? emp.top5_add[0].ball : null,
            summary: `Empirical · Hit>=3 ${(emp.top5_tickets[0].p_hit3plus * 100).toFixed(2)}% · EFP $${emp.top5_tickets[0].efp.toFixed(3)}`,
          });
        }
      } finally {
        setRecomputingBanner(false);
      }
    }, 20);
  }
});
"""


def generate_html_dashboard(payload: dict, embedded_draws: list[list], pred_log: dict, output_path: Path) -> None:
    """Render self-contained interactive HTML/CSS/JS dashboard for Model 2A using the unified shared UI."""
    data_json = json.dumps(payload, separators=(",", ":"))
    live_js = build_live_data_js(embedded_draws)
    pred_log_js = build_prediction_log_js("model2a", pred_log)
    pred_log_html = render_prediction_log_html()
    embedded_sig = {
        "n_draws": len(embedded_draws),
        "first_draw": int(embedded_draws[0][0]),
        "last_draw": int(embedded_draws[-1][0]),
        "last_date": str(embedded_draws[-1][1]),
        "last_add": int(embedded_draws[-1][8]),
    }
    sig_json = json.dumps(embedded_sig, separators=(",", ":"))

    shared_css = build_shared_ui_css("model2a")
    unified_nav = render_unified_nav("model2a")
    spotlight_controls = (
        '<div class="toto-seg" id="scenarioToggle" role="group" aria-label="Hook Rigging Strength">'
        '<button type="button" class="toto-seg-btn active" data-scen="empirical">Data-Fitted Empirical</button>'
        '<button type="button" class="toto-seg-btn" data-scen="mild_hook">Mild Hook</button>'
        '<button type="button" class="toto-seg-btn" data-scen="strong_hook">Strong Hook</button>'
        '</div>'
    )
    spotlight_html = render_spotlight_shell("model2a", spotlight_controls)
    unified_footer = render_unified_footer(
        "Model 2A (Boltzmann Subset + Popularity-Hook) · Non-Random Fixed-Prize & Hit-Rate Maximizer"
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Model 2A — Non-Random Hit-Rate &amp; Fixed-Prize Maximizer | Singapore Toto</title>
<style>
{shared_css}
{LIVE_DATA_CSS}
{PREDICTION_LOG_CSS}

/* === Model 2A Component Styles (Using Unified Design System Tokens) === */
.recompute-banner {{
  display: none;
  margin: -6px 0 14px 0;
}}
.recompute-banner.show {{ display: block; }}
.recompute-banner-inner {{
  background: var(--accent-soft);
  border: 1px solid var(--accent-border);
  border-radius: var(--radius-sm);
  padding: 8px 14px;
  font-size: 12.5px;
  font-weight: 700;
  color: #fde68a;
}}

.m2a-pill {{
  display: inline-flex;
  align-items: center;
  font-size: 11px;
  font-weight: 700;
  padding: 3px 9px;
  border-radius: 999px;
  background: var(--accent-soft);
  color: var(--accent);
  border: 1px solid var(--accent-border);
}}
.m2a-pill.emerald {{
  background: rgba(16, 185, 129, 0.14);
  color: #34d399;
  border-color: rgba(52, 211, 153, 0.38);
}}
.m2a-pill.rose {{
  background: rgba(244, 63, 94, 0.14);
  color: #fda4af;
  border-color: rgba(251, 113, 133, 0.38);
}}

/* 9x6 Asymmetric Singapore Toto Bet Slip */
.slip-wrapper {{
  position: relative;
  background: rgba(7, 12, 24, 0.72);
  border: 1.5px solid var(--border-strong);
  border-radius: var(--radius-md);
  padding: 13px;
}}
.slip-top-strip {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 10px;
  font-size: 11.5px;
  color: var(--muted);
  flex-wrap: wrap;
  gap: 6px;
}}
.slip-grid-stage {{ position: relative; }}
.slip-grid {{
  display: grid;
  grid-template-columns: repeat(9, 1fr);
  gap: 6px;
  position: relative;
  z-index: 2;
}}
.slip-svg-overlay {{
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  z-index: 3;
  pointer-events: none;
}}
.slip-cell {{
  position: relative;
  border-radius: 8px;
  padding: 7px 3px 6px;
  text-align: center;
  border: 1.5px solid rgba(255,255,255,0.10);
  cursor: pointer;
  transition: transform 0.14s ease, box-shadow 0.14s ease, border-color 0.14s ease;
  user-select: none;
  min-height: 60px;
  display: flex;
  flex-direction: column;
  justify-content: center;
  align-items: center;
}}
.slip-cell:hover {{ transform: translateY(-2px); border-color: rgba(255,255,255,0.5); z-index: 5; }}
.slip-cell.selected-ticket {{
  border: 2.5px solid var(--accent) !important;
  box-shadow: 0 0 0 2px var(--accent-glow), 0 0 18px var(--accent-glow);
  transform: scale(1.04);
  z-index: 6;
}}
.slip-cell.vert-partner {{
  box-shadow: 0 0 0 2px rgba(52,211,153,0.45), 0 0 20px rgba(52,211,153,0.45);
}}
.cell-num {{ font-family: var(--font-mono); font-size: 15px; font-weight: 800; line-height: 1.1; color: #fff; text-shadow: 0 1px 4px rgba(0,0,0,0.45); }}
.cell-metric {{ font-family: var(--font-mono); font-size: 10px; font-weight: 700; margin-top: 3px; color: rgba(255,255,255,0.92); }}
.cell-lift {{ font-size: 9px; color: rgba(241,245,249,0.78); line-height: 1.1; }}
.cell-dot-prev {{
  position: absolute; top: 4px; right: 4px; width: 6px; height: 6px;
  border-radius: 50%; background: #fb7185; box-shadow: 0 0 6px #fb7185;
}}
.void-block {{
  grid-column: 5 / span 5;
  border-radius: 8px;
  border: 1.5px dashed rgba(248,113,113,0.62);
  background: repeating-linear-gradient(
    -45deg,
    rgba(220,38,38,0.16),
    rgba(220,38,38,0.16) 8px,
    rgba(127,29,29,0.24) 8px,
    rgba(127,29,29,0.24) 16px
  );
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  padding: 6px 10px;
  color: #fca5a5;
  font-weight: 800;
  font-size: 12.5px;
  letter-spacing: 0.8px;
}}
.void-block span {{ font-size: 10px; font-weight: 500; color: rgba(252,165,165,0.82); letter-spacing: 0.2px; margin-top: 2px; }}
.slip-legend {{
  display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
  gap: 8px; margin-top: 10px; font-size: 11.5px; color: var(--muted);
}}
.grad-bar {{
  display: inline-block; width: 105px; height: 8px; border-radius: 999px;
  background: linear-gradient(90deg, #172554, #0369a1, #0ea5e9, #10b981, #f59e0b);
  vertical-align: middle; margin: 0 6px;
}}
.inspector-strip {{
  margin-top: 11px; padding: 10px 12px; border-radius: var(--radius-sm);
  background: rgba(7, 12, 24, 0.72); border: 1px solid var(--border);
  font-size: 12px; color: var(--text-soft);
  display: flex; justify-content: space-between; flex-wrap: wrap; gap: 6px;
}}

/* Right Column: Selected Ticket Diagnostics */
.m2a-scen-note {{
  font-size: 12px;
  color: var(--text-soft);
  background: rgba(7, 12, 24, 0.62);
  border-left: 3px solid var(--accent);
  padding: 9px 12px;
  border-radius: 6px;
  margin-bottom: 14px;
}}
.m2a-detail-balls {{
  display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px;
}}
.m2a-ball-chip {{
  width: 36px; height: 36px; border-radius: 50%; display: grid; place-items: center;
  font-family: var(--font-mono); font-size: 14px; font-weight: 800;
  background: var(--ball-bg); color: var(--ball-text);
  border: 1px solid rgba(255,255,255,0.28);
  box-shadow: inset 0 1px 3px rgba(255,255,255,0.45), 0 3px 8px rgba(0,0,0,0.35);
}}
.m2a-ball-chip.in-vlink {{
  box-shadow: 0 0 0 2px rgba(52,211,153,0.65), 0 3px 10px rgba(16,185,129,0.35);
}}
.m2a-stat-grid {{
  display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; margin-bottom: 12px;
}}
.m2a-stat-box {{
  background: var(--surface-2); border: 1px solid var(--border);
  border-radius: var(--radius-sm); padding: 8px 11px;
}}
.m2a-stat-lbl {{ font-size: 10.5px; color: var(--muted); font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; }}
.m2a-stat-val {{ font-family: var(--font-mono); font-size: 15px; font-weight: 800; color: #fff; margin-top: 2px; }}
.m2a-meta-list {{
  display: flex; flex-direction: column; gap: 6px; margin-bottom: 12px;
  padding: 10px 12px; border-radius: var(--radius-sm);
  background: rgba(7, 12, 24, 0.58); border: 1px solid var(--border); font-size: 12px;
}}
.m2a-meta-list > div {{ display: flex; justify-content: space-between; gap: 10px; align-items: baseline; }}
.m2a-meta-list span {{ color: var(--muted); }}
.m2a-meta-list strong {{ color: var(--text); text-align: right; }}
.m2a-cond-box {{
  background: rgba(244, 63, 94, 0.08); border: 1px solid rgba(251, 113, 133, 0.28);
  border-radius: var(--radius-sm); padding: 10px 12px; margin-bottom: 10px;
}}
.m2a-cond-title {{ font-size: 11.5px; font-weight: 700; color: #fda4af; margin-bottom: 7px; }}
.m2a-cond-row {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.m2a-cond-chip {{
  display: inline-flex; align-items: center; gap: 6px;
  background: rgba(7, 12, 24, 0.7); border: 1px solid var(--border);
  border-radius: 999px; padding: 3px 10px 3px 4px; font-size: 11.5px; color: var(--text-soft);
}}
.m2a-method-note {{ font-size: 11.5px; color: var(--muted); margin: 0; }}

/* Additional Ball Strip */
.add-grid {{ display: grid; grid-template-columns: 1.25fr 1fr; gap: 16px; }}
@media (max-width: 960px) {{ .add-grid {{ grid-template-columns: 1fr; }} }}
.add-top5 {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 9px; }}
@media (max-width: 680px) {{ .add-top5 {{ grid-template-columns: repeat(2, 1fr); }} }}
.add-card {{
  background: rgba(7, 12, 24, 0.65); border: 1px solid var(--accent-border);
  border-radius: var(--radius-sm); padding: 10px 8px; text-align: center;
}}
.add-card-ball {{
  width: 38px; height: 38px; margin: 4px auto 6px; border-radius: 50%;
  display: grid; place-items: center; font-family: var(--font-mono); font-size: 15px; font-weight: 800;
  background: var(--add-ball-bg); color: #fff;
  box-shadow: inset 0 2px 4px rgba(255,255,255,0.4), 0 4px 10px rgba(0,0,0,0.4);
}}
.suppressed-box {{
  background: rgba(159, 18, 57, 0.14); border: 1px solid rgba(251, 113, 133, 0.34);
  border-radius: var(--radius-sm); padding: 12px 14px;
}}
.suppressed-row {{ display: flex; flex-wrap: wrap; gap: 7px; margin-top: 9px; }}
.supp-chip {{
  display: flex; align-items: center; gap: 6px; background: rgba(7, 12, 24, 0.75);
  border: 1px solid rgba(251, 113, 133, 0.38); border-radius: 7px; padding: 4px 9px; font-size: 11.5px; color: var(--text-soft);
}}
.supp-chip b {{ color: #fda4af; font-family: var(--font-mono); font-size: 12.5px; }}
.add-bar-strip {{
  margin-top: 12px; display: grid; grid-template-columns: repeat(49, 1fr); gap: 2px;
  align-items: end; height: 56px; padding: 8px 6px 2px;
  background: rgba(7, 12, 24, 0.65); border: 1px solid var(--border); border-radius: var(--radius-sm);
}}
.add-bar-col {{ display: flex; flex-direction: column; align-items: center; justify-content: flex-end; height: 100%; }}
.add-bar-fill {{ width: 100%; border-radius: 2px 2px 0 0; background: #38bdf8; min-height: 3px; }}
.add-bar-fill.supp {{ background: #fb7185; }}
.add-bar-fill.top {{ background: #f59e0b; }}

/* Walk-Forward Backtest Panel */
.honest-banner {{
  background: linear-gradient(135deg, var(--accent-soft), rgba(56, 189, 248, 0.08));
  border: 1px solid var(--accent-border); border-radius: var(--radius-sm);
  padding: 12px 15px; margin-bottom: 14px; font-size: 12.8px; color: var(--text);
}}
.honest-banner strong {{ color: #fde68a; }}
.table-wrap {{ overflow-x: auto; margin-bottom: 16px; }}
.toto-card table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
.toto-card th, .toto-card td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: right; white-space: nowrap; }}
.toto-card th {{
  color: var(--muted); font-size: 10.8px; font-weight: 700;
  text-transform: uppercase; letter-spacing: 0.05em; background: rgba(7, 12, 24, 0.55);
}}
.toto-card th:first-child, .toto-card td:first-child {{ text-align: left; }}
.toto-card tr:hover td {{ background: rgba(255,255,255,0.025); }}
.pos {{ color: #34d399; font-weight: 700; }}
.neg {{ color: #fb7185; font-weight: 700; }}
.neu {{ color: var(--muted); }}

.bt-bottom-grid {{ display: grid; grid-template-columns: 1.32fr 1fr; gap: 16px; }}
@media (max-width: 1000px) {{ .bt-bottom-grid {{ grid-template-columns: 1fr; }} }}
.chart-box {{
  background: rgba(7, 12, 24, 0.65); border: 1px solid var(--border);
  border-radius: var(--radius-md); padding: 14px;
}}
.chart-svg {{ width: 100%; height: 280px; display: block; }}
.chart-legend {{ display: flex; gap: 14px; flex-wrap: wrap; font-size: 11.5px; color: var(--muted); margin-top: 8px; }}
.legend-dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 5px; vertical-align: middle; }}
.formula-box {{
  margin-top: 14px; padding: 11px 14px; border-radius: var(--radius-sm);
  background: rgba(7, 12, 24, 0.62); border: 1px solid var(--border);
  font-family: var(--font-mono); font-size: 11.5px; color: var(--muted); overflow-x: auto;
}}
</style>
</head>
<body>

{unified_nav}

<main class="toto-page">
  {LIVE_DATA_HTML}

  <div class="recompute-banner" id="recomputeBannerWrap">
    <div class="recompute-banner-inner" id="recomputeBanner">Recomputing Model 2A live...</div>
  </div>

  <!-- At-a-Glance Predicted Numbers Spotlight (Immediately Above the Fold) -->
  {spotlight_html}

  <!-- Unified 4-Card KPI Strip -->
  <section class="toto-kpi-strip" id="kpiGrid"></section>

  <!-- Unified 2-Column Workspace: Left = 9x6 Bet Slip, Right = Selected Pick Diagnostics -->
  <section class="toto-main-grid">
    <div class="toto-card">
      <div class="toto-card-head">
        <div>
          <h2 class="toto-card-title">9&times;6 Asymmetric Singapore Toto Bet Slip</h2>
          <p class="toto-card-sub">Click any pick above to illuminate it &amp; draw +9 vertical connectors; click any ball to inspect.</p>
        </div>
        <div class="toto-seg" id="layerToggle" role="group" aria-label="Heatmap Layer">
          <button type="button" class="toto-seg-btn active" data-layer="p_main">Predicted P(i)</button>
          <button type="button" class="toto-seg-btn" data-layer="u_std">Popularity u&#x2089;&times;&#x2086;</button>
          <button type="button" class="toto-seg-btn" data-layer="hist_z">Hist Main-6 z</button>
        </div>
      </div>
      <div class="slip-wrapper">
        <div class="slip-top-strip">
          <span class="m2a-pill emerald" id="activeTicketPill">Pick #1 Highlighted</span>
          <span style="color:#34d399;font-weight:700;">Green Connectors = +9 Vertical Links</span>
        </div>
        <div class="slip-grid-stage" id="slipStage">
          <div class="slip-grid" id="slipGrid"></div>
          <svg class="slip-svg-overlay" id="slipSvg"></svg>
        </div>
        <div class="slip-legend">
          <div>
            Low <span class="grad-bar"></span> High
            <span style="margin-left:10px;">Uniform: <strong>12.24%</strong></span>
          </div>
          <div id="slipPrevLegend"></div>
        </div>
      </div>
      <div class="inspector-strip" id="ballInspector">
        <span>Click any ball on the 9&times;6 slip to inspect its EB log-odds, recency z-score, popularity prior, and Additional probability.</span>
      </div>
    </div>

    <div class="toto-card">
      <div class="toto-card-head">
        <div>
          <h2 class="toto-card-title" id="detailCardTitle">Pick #1 Diagnostics &amp; Fixed-Prize Breakdown</h2>
          <p class="toto-card-sub">Boltzmann joint probability &amp; conditional Additional-ball match analysis.</p>
        </div>
      </div>
      <div class="m2a-scen-note" id="scenarioDesc"></div>
      <div id="selectedTicketDetail"></div>
    </div>
  </section>

  <!-- Dedicated Additional Ball Prediction Strip -->
  <section class="toto-card toto-card-mb">
    <div class="toto-card-head">
      <div>
        <h2 class="toto-card-title" id="addHeaderTitle">Dedicated Additional-Ball Conditional Head</h2>
        <p class="toto-card-sub" id="addTop5Sub"></p>
      </div>
      <span class="m2a-pill rose" id="addSuppBadge">Main(t&minus;1)&rarr;Add(t) Suppression</span>
    </div>
    <div class="add-grid">
      <div>
        <div class="add-top5" id="addTop5"></div>
      </div>
      <div class="suppressed-box">
        <div style="font-size:12.5px;font-weight:700;color:#fda4af;" id="suppBoxTitle"></div>
        <div style="font-size:11.5px;color:var(--text-soft);margin-top:3px;" id="suppBoxDesc"></div>
        <div class="suppressed-row" id="suppressedRow"></div>
      </div>
    </div>
    <div style="margin-top:12px;font-size:11.5px;color:var(--muted);display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px;">
      <span id="addBarCaption"></span>
      <span id="addHoverInfo" style="color:var(--accent);font-weight:600;">Hover any bar (1&ndash;49)</span>
    </div>
    <div class="add-bar-strip" id="addBarStrip"></div>
  </section>

  <!-- Strict Walk-Forward Out-of-Sample Backtest -->
  <section class="toto-card toto-card-mb">
    <div class="toto-card-head">
      <div>
        <h2 class="toto-card-title" id="btHeaderTitle">Strict Walk-Forward Out-of-Sample Backtest</h2>
        <p class="toto-card-sub" id="btHeaderSub"></p>
      </div>
      <div class="toto-seg" id="chartToggle" role="group" aria-label="Backtest Chart Series">
        <button type="button" class="toto-seg-btn active" data-chart="sub_lift">Cum. Subset LL Lift</button>
        <button type="button" class="toto-seg-btn" data-chart="ll_bps">Per-Ball LL Adv (bps)</button>
        <button type="button" class="toto-seg-btn" data-chart="t5_ret">Cum. Fixed-Prize Return ($/$1)</button>
      </div>
    </div>

    <div class="honest-banner" id="honestVerdict"></div>

    <div class="table-wrap">
      <table id="backtestTable"></table>
    </div>

    <div class="bt-bottom-grid">
      <div class="chart-box">
        <div style="font-size:13px;font-weight:700;margin-bottom:6px;" id="chartTitle"></div>
        <svg class="chart-svg" id="btChartSvg" viewBox="0 0 680 280" preserveAspectRatio="none"></svg>
        <div class="chart-legend" id="chartLegend"></div>
      </div>

      <div class="chart-box">
        <div style="font-size:13px;font-weight:700;margin-bottom:8px;" id="weightsTableTitle"></div>
        <div class="table-wrap" style="margin-bottom:0;">
          <table id="weightsTable"></table>
        </div>
      </div>
    </div>

    <div class="formula-box">
      <strong>Model 2A Energy:</strong> P<sub>t</sub>(S | H<sub>t&minus;1</sub>) &prop; exp( w<sub>eb</sub>&Sigma;&alpha;<sub>i</sub><sup>EB</sup> + w<sub>rec</sub>&Sigma;z&#x0303;<sub>i,t</sub><sup>rec</sup> + w<sub>vert</sub>N<sub>|i&minus;j|=9</sub>(S) + (w<sub>horiz</sub> + w<sub>horiz,mon</sub>&middot;1[Mon])N<sub>row-adj</sub>(S) + w<sub>res</sub>&Sigma;R<sub>ij</sub>(t) + &beta;<sub>1</sub>U(S) &minus; &beta;<sub>2</sub>(U(S)&minus;U*)<sup>2</sup> )<br/>
      <strong>Additional Head:</strong> P<sub>t</sub>(a | S<sub>t</sub>, H<sub>t&minus;1</sub>) &prop; exp( &gamma;<sub>freq</sub>&alpha;<sub>a</sub><sup>add,EB</sup> + &gamma;<sub>prev</sub>1[a&isin;S<sub>t&minus;1</sub>] + &gamma;<sub>adj</sub>1[&exist;m&isin;S<sub>t</sub>:|a&minus;m|=1] ) for a &notin; S<sub>t</sub>.
    </div>
  </section>

  {pred_log_html}

  {unified_footer}
</main>

<script>
{live_js}
</script>
<script>
{pred_log_js}
</script>
<script>
window.__MODEL2A_EMBEDDED_PAYLOAD__ = {data_json};
window.__MODEL2A_EMBEDDED_SIG__ = {sig_json};
{LIVE_MODEL2A_JS}
</script>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Pipeline Execution
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.perf_counter()
    base_dir = Path(__file__).resolve().parent
    data_path = base_dir / "PastData.xlsx"
    html_path = base_dir / "model2a_nonrandom_hitrate.html"

    print("=" * 78)
    print("MODEL 2A: BOLTZMANN SUBSET + POPULARITY-HOOK HIT-RATE & FIXED-PRIZE MAXIMIZER")
    print("=" * 78)

    df, meta = load_toto_data(str(data_path))
    n_draws = len(df)
    main_arr = df[["n1", "n2", "n3", "n4", "n5", "n6"]].to_numpy()
    add_arr = df["add"].to_numpy()
    main_idx = (main_arr - 1).astype(np.int16)
    add_idx = (add_arr - 1).astype(np.int16)

    bin_main = np.zeros((n_draws, N_BALLS), dtype=np.int16)
    bin_main[np.arange(n_draws)[:, None], main_idx] = 1
    bin_add = np.zeros((n_draws, N_BALLS), dtype=np.int16)
    bin_add[np.arange(n_draws), add_idx] = 1

    is_monday_arr = (df["date"].dt.day_name() == "Monday").to_numpy(dtype=np.float64)

    print(
        f"Loaded {n_draws} draws: #{meta['draw_min']} ({meta['date_min']}) .. "
        f"#{meta['draw_max']} ({meta['date_max']}, {df['date'].iloc[-1].day_name()})"
    )

    # 1. Exact 9x6 slip geometry, popularity prior, and empirical stats
    vert_mask, horiz_mask, adj1_mask = build_grid_masks()
    u_std, u_01, pop_details = build_popularity_prior_9x6()
    live_stats = compute_empirical_summary_stats(main_idx, add_idx, vert_mask, adj1_mask)

    # 2. Strictly causal per-draw states (indices 0..N-1 + index N for next unseen draw)
    print("Computing strictly causal Empirical-Bayes, recency, and residual pair features...")
    states = compute_causal_state_sequence(bin_main, bin_add, vert_mask, horiz_mask)

    # 3. Precompute causal case-control tensor (1 positive + 256 uniform negatives)
    warmup = 200 if n_draws >= 400 else max(20, n_draws // 4)
    oos_start = max(warmup + 40, n_draws - 500)
    print("Building exact case-control training tensor (K_neg=256)...")
    phi_all = build_training_tensor(
        main_idx, is_monday_arr, states, vert_mask, horiz_mask, u_std, start_idx=warmup, k_neg=256, seed=2026
    )

    # 4. Run strict walk-forward out-of-sample backtest on latest draws
    print(f"Running strict {n_draws - oos_start}-draw walk-forward out-of-sample backtest (zero lookahead)...")
    bt = run_walk_forward_backtest(
        df,
        main_idx,
        add_idx,
        bin_main,
        is_monday_arr,
        states,
        phi_all,
        vert_mask,
        horiz_mask,
        adj1_mask,
        u_std,
        oos_start=oos_start,
        warmup=warmup,
        refit_every=25,
        l2_main=40.0,
        l2_add=8.0,
        n_mc_eval=12000,
    )

    # 5. Full-sample fit on all draws (warmup..N-1) for next-draw predictions
    print("Fitting full-sample Boltzmann Main-6 & Conditional Additional-ball models...")
    w_full, _ = fit_boltzmann_main(phi_all[warmup:], l2_lambda=40.0)
    g_full = fit_additional_head(main_idx, add_idx, states["alpha_add"], adj1_mask, warmup, n_draws, l2_lambda=8.0)

    # 6. Next-draw MCMC posterior & Top-5 ticket optimization
    print("Sampling exact Boltzmann posterior (60k opt + 100k eval MCMC draws x 3 scenarios) & optimizing tickets...")
    next_draw = build_next_draw_predictions(
        df,
        main_idx,
        add_idx,
        bin_main,
        bin_add,
        states,
        w_full,
        g_full,
        vert_mask,
        horiz_mask,
        adj1_mask,
        u_std,
        u_01,
        pop_details,
        live_stats,
    )

    # Assemble fitted weights table with dynamic empirical context
    meanings_main = [
        "Empirical-Bayes Main-6 frequency log-odds weight",
        "Exp-decayed recency z-score weight (half-life 120 draws)",
        f"9x6 Vertical neighbor coupling I[|i-j|=9] (empirical z={live_stats['z_vert']:+.2f})",
        "9x6 Same-row horizontal coupling (Thu/Fri baseline)",
        "Monday interaction on 9x6 same-row horizontal coupling",
        "Regularized residual non-grid pair co-occurrence affinity",
        "Linear 9x6 popularity-hook tilt U(S) = sum u_9x6(i)",
        "Quadratic near-miss sweet-spot concentration -(U(S)-U*)^2",
    ]
    meanings_add = [
        "Additional-ball Empirical-Bayes frequency log-odds (Dirichlet shrunk)",
        f"Main(t-1) -> Add(t) suppression weight (empirical z={live_stats['z_m2a']:+.2f})",
        f"Additional adjacent-to-Main(t) |a-m|=1 penalty (empirical z={live_stats['z_adj_add']:+.2f})",
    ]
    weights_table = []
    for i, name in enumerate(MAIN_FEATURE_NAMES):
        weights_table.append(
            {
                "name": name,
                "full": float(w_full[i]),
                "oos_mean": float(bt["fold_weights_main_mean"][i]),
                "oos_std": float(bt["fold_weights_main_std"][i]),
                "meaning": meanings_main[i],
            }
        )
    for i, name in enumerate(ADD_FEATURE_NAMES):
        weights_table.append(
            {
                "name": name,
                "full": float(g_full[i]),
                "oos_mean": float(bt["fold_weights_add_mean"][i]),
                "oos_std": float(bt["fold_weights_add_std"][i]),
                "meaning": meanings_add[i],
            }
        )

    payload = {
        "engine_label": f"Precomputed Python Snapshot (100k MCMC · {bt['n_folds']} OOS Folds)",
        "mcmc_opt_label": "60,000",
        "mcmc_eval_label": "100,000",
        "uniform_exact": exact_uniform_toto_metrics(),
        "live_stats": live_stats,
        "backtest": bt,
        "next_draw": next_draw,
        "fitted_weights_table": weights_table,
    }

    embedded_draws = serialize_draws_compact(df)
    emp_sc = next_draw["scenarios"]["empirical"]
    t5_emp = emp_sc["top5_tickets"]
    top_add_emp = emp_sc["top5_add"][0]["ball"] if emp_sc.get("top5_add") else None
    pred_log = record_model_prediction(
        df=df,
        model_key="model2a",
        target_draw=int(next_draw["target_draw"]),
        target_date=str(next_draw["target_date"]),
        target_dow=str(next_draw["target_dow"]),
        source_draw=int(df["draw"].iloc[-1]),
        top5=[tk["balls"] for tk in t5_emp],
        top_add=top_add_emp,
        summary=f"Empirical · Hit>=3 {t5_emp[0]['p_hit3plus']*100:.2f}% · EFP ${t5_emp[0]['efp']:.3f}",
    )
    generate_html_dashboard(payload, embedded_draws, pred_log, html_path)
    elapsed = time.perf_counter() - t0

    # Print comprehensive terminal summary
    print("\n" + "=" * 78)
    print(f"STRICT WALK-FORWARD OOS BACKTEST SUMMARY (Draws #{bt['oos_start_draw']}..#{bt['oos_end_draw']}, n={bt['n_oos']})")
    print("=" * 78)
    u = bt["uniform"]
    print(
        f"  Uniform Baseline : Ball LL={u['ll_ball']:.5f}, Brier={u['brier_ball']:.5f}, "
        f"Exact Hit(>=3)={u['exact_hit_rate']*100:.2f}%, Exact Fixed-Prize EV=${u['exact_efp_per_dollar']:.4f}/$1"
    )
    for sk in ["empirical", "mild_hook", "strong_hook"]:
        sc = bt["scenarios"][sk]
        print(
            f"  {sk:16s} : Ball LL={sc['ll_ball']:.5f} ({sc['ll_ball_diff_bps']:+.2f} bps), "
            f"Brier={sc['brier_ball']:.5f}, Cum Subset LL={sc['subset_ll_lift_cum']:+.3f} "
            f"({sc['subset_ll_lift_mean']:+.5f}/draw)"
        )
        print(
            f"                     Top-1 Hit={sc['t1_hit_rate']*100:.2f}% (${sc['t1_efp_per_dollar']:.4f}/$1) | "
            f"Top-5 Hit={sc['t5_hit_rate']*100:.2f}% (${sc['t5_efp_per_dollar']:.4f}/$1) | "
            f"Top-5 Prizes={sc['t5_groups']}"
        )
    am = bt["additional_model"]
    print(
        f"  Additional Head  : Cond LL={am['add_ll']:.5f} vs Unif {u['add_ll']:.5f} "
        f"(Cum gain={am['add_cum_ll_gain']:+.3f} nats), Top-5 Hit={am['add_top5_hit']*100:.2f}% "
        f"({am['add_top5_count']}/{bt['n_oos']} vs Unif {u['add_top5_hit']*100:.2f}%)"
    )

    print("\n" + "=" * 78)
    print("FITTED FULL-SAMPLE WEIGHTS")
    print("=" * 78)
    for row in weights_table:
        print(
            f"  {row['name']:16s}: full={row['full']:+.4f}  "
            f"(OOS fold mean={row['oos_mean']:+.4f} +/- {row['oos_std']:.4f})"
        )

    print("\n" + "=" * 78)
    print(f"NEXT-DRAW PREDICTIONS: DRAW #{next_draw['target_draw']} ({next_draw['target_dow'].upper()}, {next_draw['target_date']})")
    print("=" * 78)
    for sk in ["empirical", "mild_hook", "strong_hook"]:
        sc = next_draw["scenarios"][sk]
        print(f"\n[{sc['label']}]  (Top ball: #{sc['top_ball']} at {sc['top_ball_prob']*100:.2f}%, post mean +9 links={sc['post_vert_mean']:.3f}, U(S)={sc['post_u_mean']:+.2f})")
        for tk in sc["top5_tickets"]:
            print(
                f"  Ticket #{tk['rank']}: {tk['balls']} | Hit(>=3)={tk['p_hit3plus']*100:.2f}% | "
                f"EFP=${tk['efp']:.4f}/$1 | +9 links={tk['vert_links']} | U={tk['u_sum']:+.2f} | "
                f"Best Cond Add=#{tk['cond_top_add'][0]['ball']}"
            )
        add_str = ", ".join(f"#{a['ball']} ({a['prob']*100:.2f}%)" for a in sc["top5_add"])
        print(f"  Top 5 Additional: {add_str}")

    print(f"\nWrote standalone dashboard: {html_path} ({html_path.stat().st_size:,} bytes) in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
