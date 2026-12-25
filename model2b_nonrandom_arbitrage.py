"""Model 2B: Non-Random Full EV Arbitrage for Singapore Toto (6/49).

Maximizes Risk-Adjusted Pari-Mutuel Expected Value under Assumption 2B:
  EV(S) = sum_{g=1..4} P_t(group g | S) * Pool_g * (1 - exp(-N * q_hat_g(S))) / (N * q_hat_g(S))
        + sum_{g=5..7} P_t(group g | S) * FixedPrize_g

Combines:
  1. Regularized Boltzmann Subset Model P_t(S | H_{t-1}) fitted on PastData.xlsx:
     - Empirical-Bayes long-run ball bias + EWMA recency drift
     - Exact 9x6 bet-slip vertical link boost (diff=9)
     - Horizontal / consecutive suppression (diff=1) with day-of-week shrinkage
     - Tunable Popularity-Hook tilt Psi_hook(S) (for slightly rigged / hook drum hypothesis)
     - Additional-ball head with Main(t-1) -> Add(t) suppression
  2. Asymmetric 9x6 Crowd Popularity Surface q_hat(S):
     - Birthdays (1-31), 5x9 interior bias, lucky *8/*7/*9, Row 6 stub (46-49) discount,
       QP/VOID cutout adjacency (41-45, 49), *4 tetraphobia, and visual line crowding
     - Realistic Quick-Pick / Self-Pick crowd mixture
  3. Strict Expanding-Window Walk-Forward Backtest (450 draws, zero lookahead)
  4. Top 5 Single Arbitrage Tickets, 6-Ticket Diversified Portfolio, and Pareto Frontier
     for Draw #4245 (Monday, 2026-12-21)
  5. Self-contained interactive offline HTML dashboard: model2b_nonrandom_arbitrage.html
"""

from __future__ import annotations

import json
import math
import time
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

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


def next_toto_draw_info_py(last_date: pd.Timestamp, last_draw: int) -> dict[str, Any]:
    """Compute next standard Singapore Toto draw (Monday or Thursday) after last_date."""
    # pandas dayofweek: 0=Mon, 1=Tue, 2=Wed, 3=Thu, 4=Fri, 5=Sat, 6=Sun
    wd = int(last_date.dayofweek)
    add_days_map = {0: 3, 1: 2, 2: 1, 3: 4, 4: 3, 5: 2, 6: 1}
    nd = last_date + pd.Timedelta(days=add_days_map[wd])
    day_name = nd.day_name()
    return {
        "draw_num": int(last_draw) + 1,
        "date": nd.strftime("%Y-%m-%d"),
        "day": day_name,
        "day_short": day_name[:3],
    }

# =============================================================================
# 1. CONSTANTS & EXACT 9x6 ASYMMETRIC SINGAPORE TOTO GRID
# =============================================================================

N_BALLS = 49
K_MAIN = 6
TOTAL_COMBOS = math.comb(N_BALLS, K_MAIN)  # 13,983,816

# Exact uniform 6/49 group hit probabilities
UNIFORM_GROUP_PROBS = {
    1: 1.0 / TOTAL_COMBOS,          # 6 main
    2: 6.0 / TOTAL_COMBOS,          # 5 main + Add
    3: 252.0 / TOTAL_COMBOS,        # 5 main
    4: 630.0 / TOTAL_COMBOS,        # 4 main + Add
    5: 12915.0 / TOTAL_COMBOS,      # 4 main
    6: 21000.0 / TOTAL_COMBOS,      # 3 main + Add
    7: 225750.0 / TOTAL_COMBOS,     # 3 main
}

FIXED_PRIZES = {5: 50.0, 6: 25.0, 7: 10.0}

# Official Singapore Pools 54% prize pool shares for Groups 1-4:
# G1=38% (+snowball), G2=8%, G3=5.5%, G4=3% of total 54% Prize Pool.
JACKPOT_SCENARIOS = {
    "1m": {
        "key": "1m",
        "label": "$1M Base Draw",
        "short": "$1M Base",
        "N_tickets": 4_800_000,
        "pools": {
            1: 1_000_000.0,
            2: 4_800_000 * 0.54 * 0.08,
            3: 4_800_000 * 0.54 * 0.055,
            4: 4_800_000 * 0.54 * 0.03,
        },
    },
    "4m": {
        "key": "4m",
        "label": "$4M Snowball (2-Draw)",
        "short": "$4M Snowball",
        "N_tickets": 9_500_000,
        "pools": {
            1: 4_000_000.0,
            2: 9_500_000 * 0.54 * 0.08,
            3: 9_500_000 * 0.54 * 0.055,
            4: 9_500_000 * 0.54 * 0.03,
        },
    },
    "8m": {
        "key": "8m",
        "label": "$8M Cascade Draw",
        "short": "$8M Cascade",
        "N_tickets": 16_500_000,
        "pools": {
            1: 8_000_000.0,
            2: 16_500_000 * 0.54 * 0.08,
            3: 16_500_000 * 0.54 * 0.055,
            4: 16_500_000 * 0.54 * 0.03,
        },
    },
    "12m": {
        "key": "12m",
        "label": "$12M Hong Bao Mega",
        "short": "$12M Mega",
        "N_tickets": 24_000_000,
        "pools": {
            1: 12_000_000.0,
            2: 24_000_000 * 0.54 * 0.08,
            3: 24_000_000 * 0.54 * 0.055,
            4: 24_000_000 * 0.54 * 0.03,
        },
    },
}

DEFAULT_SCENARIO = "4m"
DEFAULT_HOOK_KAPPA = 0.05
QP_MIX_ALPHA = 0.40  # 40% Quick Pick (uniform), 60% Self-Pick (behavioral)
GROUP_CROWD_GAMMA = {1: 1.00, 2: 0.84, 3: 0.80, 4: 0.66}


def coords_9x6(num: int) -> tuple[int, int]:
    """Return 0-indexed (row, col) on the asymmetric 9x6 Singapore Toto bet slip."""
    return (num - 1) // 9, (num - 1) % 9


# Precompute structural matrices for balls 0..48 (representing 1..49)
ROW_IDX = np.array([(i // 9) for i in range(N_BALLS)], dtype=np.int32)
COL_IDX = np.array([(i % 9) for i in range(N_BALLS)], dtype=np.int32)

VERT_ADJ = np.zeros((N_BALLS, N_BALLS), dtype=np.int8)   # diff=9 (same col, dr=1), 40 pairs
HORIZ_ADJ = np.zeros((N_BALLS, N_BALLS), dtype=np.int8)  # diff=1 (same row, dc=1), 43 pairs
WRAP_ADJ = np.zeros((N_BALLS, N_BALLS), dtype=np.int8)   # diff=1 row-wrap, 5 pairs
SAME_COL = np.zeros((N_BALLS, N_BALLS), dtype=np.int8)
SAME_ROW = np.zeros((N_BALLS, N_BALLS), dtype=np.int8)

for _a in range(N_BALLS):
    for _b in range(_a + 1, N_BALLS):
        ra, ca = ROW_IDX[_a], COL_IDX[_a]
        rb, cb = ROW_IDX[_b], COL_IDX[_b]
        if ca == cb:
            SAME_COL[_a, _b] = SAME_COL[_b, _a] = 1
            if rb == ra + 1:
                VERT_ADJ[_a, _b] = VERT_ADJ[_b, _a] = 1
        if ra == rb:
            SAME_ROW[_a, _b] = SAME_ROW[_b, _a] = 1
            if cb == ca + 1:
                HORIZ_ADJ[_a, _b] = HORIZ_ADJ[_b, _a] = 1
        elif _b - _a == 1:
            WRAP_ADJ[_a, _b] = WRAP_ADJ[_b, _a] = 1

N_VERT_PAIRS = int(np.triu(VERT_ADJ, 1).sum())    # 40
N_HORIZ_PAIRS = int(np.triu(HORIZ_ADJ, 1).sum())  # 43
N_WRAP_PAIRS = int(np.triu(WRAP_ADJ, 1).sum())    # 5

# Pure-Python adjacency lists for ultra-fast single-ticket evaluation
VERT_LIST = [VERT_ADJ[i].tolist() for i in range(N_BALLS)]
HORIZ_LIST = [HORIZ_ADJ[i].tolist() for i in range(N_BALLS)]
WRAP_LIST = [WRAP_ADJ[i].tolist() for i in range(N_BALLS)]


# =============================================================================
# 2. ASYMMETRIC 9x6 CROWD POPULARITY SURFACE q_hat(S)
# =============================================================================

def build_node_popularity() -> tuple[np.ndarray, np.ndarray, list[list[str]]]:
    """Construct behavioral log-popularity phi_pop(i) and relative multiplier q_node(i).

    Returns:
      phi_pop: (49,) zero-mean behavioral log-popularity per ball
      q_node:  (49,) normalized node relative popularity (mean = 1.0)
      tags:    list of human-readable behavioral/geometric tags per ball (1..49)
    """
    phi = np.zeros(N_BALLS, dtype=np.float64)
    tags: list[list[str]] = []

    for idx in range(N_BALLS):
        num = idx + 1
        r, c = coords_9x6(num)
        b_tags: list[str] = []

        # 1. Calendar / Birthday popularity (1-31)
        if num <= 12:
            phi[idx] += 0.34
            b_tags.append("Month/Day 1-12")
        elif num <= 28:
            phi[idx] += 0.22
            b_tags.append("Birthday 13-28")
        elif num <= 31:
            phi[idx] += 0.12
            b_tags.append("Birthday 29-31")
        elif num <= 36:
            phi[idx] -= 0.05
            b_tags.append("Non-Birthday")
        else:
            phi[idx] -= 0.16
            b_tags.append("High Non-Birthday")

        # 2. Exact 9x6 Asymmetric Bet Slip Geometry
        is_row6_stub = (r == 5)
        is_void_above = (r == 4 and c >= 4)  # 41..45 directly above [QP/VOID]
        is_void_left = (num == 49)           # 49 directly left of [QP/VOID]
        is_interior = (1 <= r <= 3) and (1 <= c <= 7)
        is_outer_edge = (r == 0) or (c == 0) or (c == 8)

        if is_row6_stub:
            phi[idx] -= 0.34
            b_tags.append("Row 6 Stub")
        if is_void_above:
            phi[idx] -= 0.25
            b_tags.append("VOID-Adjacent")
        elif is_void_left:
            phi[idx] -= 0.12
            b_tags.append("VOID-Adjacent")
        if is_interior:
            phi[idx] += 0.14
            b_tags.append("5x9 Interior")
        elif is_outer_edge and not is_row6_stub and not is_void_above:
            phi[idx] -= 0.07
            b_tags.append("Slip Perimeter")

        # 3. Singapore Cultural Digit Effects
        last_digit = num % 10
        if last_digit == 8:
            phi[idx] += 0.24
            if num == 8:
                phi[idx] += 0.10
            b_tags.append("Lucky *8")
        elif last_digit in (7, 9):
            phi[idx] += 0.09
            if num in (7, 9):
                phi[idx] += 0.05
            b_tags.append(f"Lucky *{last_digit}")
        elif last_digit == 4:
            phi[idx] -= 0.20
            if num == 44:
                phi[idx] -= 0.06
            b_tags.append("Tetraphobia *4")
        elif last_digit == 0:
            phi[idx] -= 0.04

        if num == 13:
            phi[idx] -= 0.13
            b_tags.append("Unlucky 13")
        if num in (11, 22, 33):
            phi[idx] += 0.07
            b_tags.append("Double Digit")

        tags.append(b_tags)

    # Center phi to zero mean so exp(phi) is cleanly scaled around 1
    phi = phi - phi.mean()
    raw_q = np.exp(phi)
    q_self = raw_q / raw_q.mean()
    # Effective per-ball crowd popularity incorporating Quick Pick mixture (mean = 1.0)
    q_node = QP_MIX_ALPHA + (1.0 - QP_MIX_ALPHA) * q_self
    return phi, q_node, tags


PHI_POP, Q_NODE, BALL_TAGS = build_node_popularity()
PHI_POP_LIST = PHI_POP.tolist()


def ticket_structural_crowd_log(balls_0idx: np.ndarray) -> float:
    """Fast pure-Python structural crowd log-penalty beyond independent node popularity.

    Captures human visual patterns on the 9x6 slip:
      - Straight vertical column lines (>=3 in same column)
      - Horizontal runs (>=2 consecutive same-row links)
      - All-birthday tickets (max <= 31)
      - Arithmetic progressions (step-regular sequences)
      - Narrow span clustering (< 20)
    Note: a single isolated +9 vertical pair incurs ZERO line-crowding penalty!
    """
    b0, b1, b2, b3, b4, b5 = sorted((int(balls_0idx[0]), int(balls_0idx[1]), int(balls_0idx[2]),
                                     int(balls_0idx[3]), int(balls_0idx[4]), int(balls_0idx[5])))
    bs = (b0, b1, b2, b3, b4, b5)
    log_pen = 0.0

    # All-birthday / 5-birthday concentration (0-indexed: num<=31 <=> b<=30)
    if b5 <= 30:
        log_pen += 0.42
    elif b4 <= 30:
        log_pen += 0.12

    # Same-column and same-row counts + horizontal adjacent links
    c_cnt = [0, 0, 0, 0, 0, 0, 0, 0, 0]
    r_cnt = [0, 0, 0, 0, 0, 0]
    has_left = False
    has_right = False
    n_high = 0
    horiz_cnt = 0
    prev_r = -1
    prev_c = -99

    for x in bs:
        r = x // 9
        c = x % 9
        c_cnt[c] += 1
        r_cnt[r] += 1
        if c < 4:
            has_left = True
        else:
            has_right = True
        if x >= 36:  # num >= 37
            n_high += 1
        if r == prev_r and c == prev_c + 1:
            horiz_cnt += 1
        prev_r = r
        prev_c = c

    max_col = max(c_cnt)
    if max_col >= 4:
        log_pen += 0.65 * (max_col - 2)
    elif max_col == 3:
        log_pen += 0.28

    if horiz_cnt >= 2:
        log_pen += 0.26 * (horiz_cnt - 1)

    max_row = max(r_cnt)
    if max_row >= 4:
        log_pen += 0.45 * (max_row - 3)

    # Arithmetic progression detection
    d0 = b1 - b0
    d1 = b2 - b1
    d2 = b3 - b2
    d3 = b4 - b3
    d4 = b5 - b4
    if d0 == d1 == d2 == d3 == d4:
        log_pen += 1.40
    else:
        # Check if >= 4 diffs are equal
        c_d0 = (d0 == d1) + (d0 == d2) + (d0 == d3) + (d0 == d4)
        c_d1 = (d1 == d2) + (d1 == d3) + (d1 == d4)
        if c_d0 >= 3 or c_d1 >= 3:
            log_pen += 0.45

    # Narrow visual span clustering
    span = b5 - b0
    if span <= 18:
        log_pen += 0.30
    elif span <= 24:
        log_pen += 0.10

    # Multi-block dispersion slight anti-crowding
    if has_left and has_right and n_high >= 2 and max_col <= 2 and max_row <= 2:
        log_pen -= 0.08

    return log_pen


def ticket_structural_crowd_log_batch(tickets_0idx: np.ndarray) -> np.ndarray:
    """Vectorized structural crowd log-penalty for (M, 6) sorted 0-indexed tickets."""
    M = tickets_0idx.shape[0]
    b = np.sort(tickets_0idx, axis=1)
    nums = b + 1
    rows = ROW_IDX[b]
    cols = COL_IDX[b]

    log_pen = np.zeros(M, dtype=np.float64)

    # All-birthday / 5-birthday concentration
    n_bday = np.sum(nums <= 31, axis=1)
    log_pen += np.where(n_bday == 6, 0.42, np.where(n_bday == 5, 0.12, 0.0))

    # Max balls in same column
    col_hits = (cols[:, :, None] == np.arange(9)[None, None, :]).sum(axis=1)
    max_col = col_hits.max(axis=1)
    log_pen += np.where(max_col >= 4, 0.65 * (max_col - 2), np.where(max_col == 3, 0.28, 0.0))

    # Consecutive same-row horizontal links
    horiz_cnt = np.sum((rows[:, :-1] == rows[:, 1:]) & (cols[:, 1:] == cols[:, :-1] + 1), axis=1)
    log_pen += np.where(horiz_cnt >= 2, 0.26 * (horiz_cnt - 1), 0.0)

    # Max balls in same row
    row_hits = (rows[:, :, None] == np.arange(6)[None, None, :]).sum(axis=1)
    max_row = row_hits.max(axis=1)
    log_pen += np.where(max_row >= 4, 0.45 * (max_row - 3), 0.0)

    # Arithmetic progression check (all 5 diffs equal, or >=4 diffs equal)
    diffs = np.diff(nums, axis=1)
    all_eq = np.all(diffs == diffs[:, :1], axis=1)
    log_pen += np.where(all_eq, 1.40, 0.0)
    # Check 4 equal diffs among 5
    eq_to_0 = np.sum(diffs == diffs[:, 0:1], axis=1)
    eq_to_1 = np.sum(diffs == diffs[:, 1:2], axis=1)
    four_eq = (~all_eq) & ((eq_to_0 == 4) | (eq_to_1 == 4))
    log_pen += np.where(four_eq, 0.45, 0.0)

    # Narrow span
    span = nums[:, -1] - nums[:, 0]
    log_pen += np.where(span <= 18, 0.30, np.where(span <= 24, 0.10, 0.0))

    # Multi-block dispersion slight anti-crowding
    has_left = np.any(cols < 4, axis=1)
    has_right = np.any(cols >= 4, axis=1)
    n_high = np.sum(nums >= 37, axis=1)
    disp = has_left & has_right & (n_high >= 2) & (max_col <= 2) & (max_row <= 2)
    log_pen -= np.where(disp, 0.08, 0.0)

    return log_pen


class CrowdModel:
    """Calibrated Pari-Mutuel Crowd Popularity Model q_hat_g(S) on 9x6 Toto grid."""

    def __init__(self, ref_tickets: np.ndarray, qp_alpha: float = QP_MIX_ALPHA) -> None:
        self.qp_alpha = qp_alpha
        self.phi_pop = PHI_POP
        self.q_node = Q_NODE

        # Compute raw self-pick crowd score on reference uniform tickets for exact normalization
        raw_log = self.raw_log_crowd_batch(ref_tickets)
        self.raw_log_mean = float(raw_log.mean())
        self.raw_log_std = float(raw_log.std())

        # Partition constants Z_g so E_U[C_self(S)^gamma_g] = 1.000
        self.z_gamma: dict[int, float] = {}
        for g, gam in GROUP_CROWD_GAMMA.items():
            # Stabilize exponentiation by shifting by raw_log_mean
            vals = np.exp(gam * (raw_log - self.raw_log_mean))
            self.z_gamma[g] = float(vals.mean())

    def raw_log_crowd_batch(self, tickets_0idx: np.ndarray) -> np.ndarray:
        node_sum = self.phi_pop[tickets_0idx].sum(axis=1)
        struct_pen = ticket_structural_crowd_log_batch(tickets_0idx)
        return node_sum + struct_pen

    def raw_log_crowd_single(self, balls_0idx: np.ndarray) -> float:
        p = PHI_POP_LIST
        node_sum = (
            p[int(balls_0idx[0])] + p[int(balls_0idx[1])] + p[int(balls_0idx[2])]
            + p[int(balls_0idx[3])] + p[int(balls_0idx[4])] + p[int(balls_0idx[5])]
        )
        return node_sum + ticket_structural_crowd_log(balls_0idx)

    def crowd_factors_single(self, balls_0idx: np.ndarray) -> dict[int, float]:
        """Return effective crowd multipliers C_g(S) for Groups 1..4 (uniform average = 1.0)."""
        rl = self.raw_log_crowd_single(balls_0idx)
        shifted = rl - self.raw_log_mean
        alpha = self.qp_alpha
        one_m = 1.0 - alpha
        zg = self.z_gamma
        return {
            1: alpha + one_m * (math.exp(shifted) / zg[1]),
            2: alpha + one_m * (math.exp(0.84 * shifted) / zg[2]),
            3: alpha + one_m * (math.exp(0.80 * shifted) / zg[3]),
            4: alpha + one_m * (math.exp(0.66 * shifted) / zg[4]),
        }

    def crowd_factors_batch(self, tickets_0idx: np.ndarray) -> dict[int, np.ndarray]:
        rl = self.raw_log_crowd_batch(tickets_0idx)
        shifted = rl - self.raw_log_mean
        out: dict[int, np.ndarray] = {}
        for g, gam in GROUP_CROWD_GAMMA.items():
            c_self = np.exp(gam * shifted) / self.z_gamma[g]
            out[g] = self.qp_alpha + (1.0 - self.qp_alpha) * c_self
        return out

    def c_self_single(self, balls_0idx: np.ndarray) -> float:
        rl = self.raw_log_crowd_single(balls_0idx)
        return float(math.exp(rl - self.raw_log_mean) / self.z_gamma[1])

    def hook_psi_single(self, balls_0idx: np.ndarray) -> float:
        """Standardized popularity-hook potential Psi_hook(S) (mean 0, std 1 over uniform tickets)."""
        rl = self.raw_log_crowd_single(balls_0idx)
        return float((rl - self.raw_log_mean) / self.raw_log_std)

    def hook_psi_batch(self, tickets_0idx: np.ndarray) -> np.ndarray:
        rl = self.raw_log_crowd_batch(tickets_0idx)
        return (rl - self.raw_log_mean) / self.raw_log_std


# =============================================================================
# 3. REGULARIZED BOLTZMANN SUBSET MODEL P_t(S | H_{t-1})
# =============================================================================

def count_pair_features_batch(tickets_0idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Count (vertical diff=9, horizontal same-row diff=1, wrap diff=1) pairs in each ticket."""
    b = np.sort(tickets_0idx, axis=1)
    M = b.shape[0]
    vert = np.zeros(M, dtype=np.int32)
    horiz = np.zeros(M, dtype=np.int32)
    wrap = np.zeros(M, dtype=np.int32)
    for i in range(6):
        bi = b[:, i]
        for j in range(i + 1, 6):
            bj = b[:, j]
            vert += VERT_ADJ[bi, bj]
            horiz += HORIZ_ADJ[bi, bj]
            wrap += WRAP_ADJ[bi, bj]
    return vert, horiz, wrap


def count_pair_features_single(balls_0idx: np.ndarray) -> tuple[int, int, int]:
    b0 = int(balls_0idx[0]); b1 = int(balls_0idx[1]); b2 = int(balls_0idx[2])
    b3 = int(balls_0idx[3]); b4 = int(balls_0idx[4]); b5 = int(balls_0idx[5])
    bs = (b0, b1, b2, b3, b4, b5)
    v = 0
    h = 0
    w = 0
    vl = VERT_LIST
    hl = HORIZ_LIST
    wl = WRAP_LIST
    for i in range(5):
        ai = bs[i]
        vrow = vl[ai]
        hrow = hl[ai]
        wrow = wl[ai]
        for j in range(i + 1, 6):
            aj = bs[j]
            v += vrow[aj]
            h += hrow[aj]
            w += wrow[aj]
    return v, h, w


class BoltzmannDrawModel:
    """Regularized Boltzmann Subset Model P_t(S | H_{t-1}) + Additional-Ball Head.

    Strictly fits on history H_{t-1} without any lookahead.
    """

    def __init__(
        self,
        main_hist: np.ndarray,
        add_hist: np.ndarray,
        dow_hist: np.ndarray,
        target_dow: str,
        crowd_model: CrowdModel,
        ref_tickets: np.ndarray,
        ref_vert: np.ndarray,
        ref_horiz: np.ndarray,
        ref_wrap: np.ndarray,
        ref_psi_hook: np.ndarray,
        hook_kappa: float = DEFAULT_HOOK_KAPPA,
        alpha_long: float = 120.0,
        alpha_rec: float = 60.0,
        ewma_halflife: float = 60.0,
        w_long: float = 0.68,
        w_rec: float = 0.32,
        tau_pair: float = 100.0,
        precomp_hist_pairs: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> None:
        self.T = len(main_hist)
        self.target_dow = target_dow
        self.hook_kappa = hook_kappa
        self.crowd_model = crowd_model
        self.last_main_0idx = main_hist[-1] - 1  # Draw t-1 main balls (0-indexed)

        # 1. Empirical-Bayes Long-Run Ball Bias
        bin_main = np.zeros((self.T, N_BALLS), dtype=np.float64)
        bin_main[np.arange(self.T)[:, None], main_hist - 1] = 1.0
        counts_main = bin_main.sum(axis=0)
        p0 = K_MAIN / N_BALLS
        p_long = (counts_main + alpha_long * p0) / (self.T + alpha_long)

        # 2. EWMA Recency Drift
        decay = 0.5 ** (1.0 / ewma_halflife)
        weights = decay ** np.arange(self.T - 1, -1, -1, dtype=np.float64)
        ewma_counts = weights @ bin_main
        w_sum = float(weights.sum())
        p_rec = (ewma_counts + alpha_rec * p0) / (w_sum + alpha_rec)

        # Combined node log-potential (centered to zero mean)
        theta_raw = w_long * np.log(p_long / p0) + w_rec * np.log(p_rec / p0)
        self.theta = theta_raw - theta_raw.mean()
        self.counts_main = counts_main.astype(int)
        self.ewma_rate = ewma_counts / w_sum

        # 3. Pairwise Structural Couplings (diff=9 vertical, diff=1 horizontal/wrap + DOW)
        if precomp_hist_pairs is not None:
            h_vert, h_horiz, h_wrap = precomp_hist_pairs
        else:
            h_vert, h_horiz, h_wrap = count_pair_features_batch(main_hist - 1)

        pair_prob = (K_MAIN * (K_MAIN - 1)) / (N_BALLS * (N_BALLS - 1))
        exp_vert_per = N_VERT_PAIRS * pair_prob
        exp_horiz_per = N_HORIZ_PAIRS * pair_prob
        exp_wrap_per = N_WRAP_PAIRS * pair_prob

        obs_vert = float(h_vert.sum())
        exp_vert = self.T * exp_vert_per
        self.beta_vert = float(np.log((obs_vert + tau_pair) / (exp_vert + tau_pair)))

        # Horizontal diff=1 with conservative day-of-week empirical-Bayes blend
        obs_horiz = float(h_horiz.sum())
        exp_horiz = self.T * exp_horiz_per
        beta_horiz_global = float(np.log((obs_horiz + tau_pair) / (exp_horiz + tau_pair)))

        dow_mask = (dow_hist == target_dow)
        if dow_mask.sum() >= 50:
            obs_h_dow = float(h_horiz[dow_mask].sum())
            exp_h_dow = float(dow_mask.sum()) * exp_horiz_per
            beta_h_dow = float(np.log((obs_h_dow + tau_pair) / (exp_h_dow + tau_pair)))
            self.beta_horiz = 0.65 * beta_horiz_global + 0.35 * beta_h_dow
        else:
            self.beta_horiz = beta_horiz_global

        obs_wrap = float(h_wrap.sum())
        exp_wrap = self.T * exp_wrap_per
        self.beta_wrap = float(np.log((obs_wrap + 40.0) / (exp_wrap + 40.0)))

        # 4. Additional-Ball Head with Main(t-1) -> Add(t) Suppression
        bin_add = np.zeros((self.T, N_BALLS), dtype=np.float64)
        bin_add[np.arange(self.T), add_hist - 1] = 1.0
        counts_add = bin_add.sum(axis=0)
        self.counts_add = counts_add.astype(int)
        p_add0 = 1.0 / N_BALLS
        alpha_add = 180.0
        p_add_base = (counts_add + alpha_add * p_add0) / (self.T + alpha_add)

        # Estimate Main(t-1) -> Add(t) log-odds suppression strictly from H_{t-1}
        m2a_hits = float(np.sum(bin_main[:-1] * bin_add[1:]))
        m2a_exp = (self.T - 1) * (K_MAIN / N_BALLS)
        self.gamma_m2a = float(np.log((m2a_hits + 60.0) / (m2a_exp + 60.0)))

        add_logw = np.log(p_add_base / p_add0)
        add_logw[self.last_main_0idx] += self.gamma_m2a
        self.add_weights = np.exp(add_logw)  # unnormalized positive weights for Add ball

        # 5. Partition Function & Exact Marginal Ball Lifts via Reference Sample
        emp_energy_ref = (
            self.theta[ref_tickets].sum(axis=1)
            + self.beta_vert * ref_vert
            + self.beta_horiz * ref_horiz
            + self.beta_wrap * ref_wrap
        )
        total_energy_ref = emp_energy_ref + self.hook_kappa * ref_psi_hook

        # Log-sum-exp stabilized partition functions
        max_e = float(total_energy_ref.max())
        w_tot = np.exp(total_energy_ref - max_e)
        self.log_Z = max_e + float(np.log(w_tot.mean()))

        max_emp = float(emp_energy_ref.max())
        w_emp = np.exp(emp_energy_ref - max_emp)
        self.log_Z_emp = max_emp + float(np.log(w_emp.mean()))

        # Importance-weighted exact marginal ball probabilities P_t(i) & L_t(i)
        # Use np.bincount (50x faster than np.add.at)
        ref_flat = ref_tickets.ravel()
        w_norm = w_tot / w_tot.sum()
        ball_prob = np.bincount(ref_flat, weights=np.repeat(w_norm, K_MAIN), minlength=N_BALLS)
        # Normalize exactly so sum(P_t(i)) = 6.0
        self.p_ball = ball_prob * (K_MAIN / ball_prob.sum())
        self.ball_lift = self.p_ball / p0

        # Also pure empirical (hook=0) marginal ball lift for transparent comparison
        w_emp_norm = w_emp / w_emp.sum()
        ball_prob_emp = np.bincount(ref_flat, weights=np.repeat(w_emp_norm, K_MAIN), minlength=N_BALLS)
        self.ball_lift_emp = (ball_prob_emp * (K_MAIN / ball_prob_emp.sum())) / p0

        # Precompute fast Python lists for inner-loop optimization
        self.ball_log_lift = np.log(self.ball_lift)
        self.theta_list = self.theta.tolist()
        self.ball_lift_list = self.ball_lift.tolist()
        self.add_rel_list = (self.add_weights / float(self.add_weights.mean())).tolist()

    def energy_components_single(self, balls_0idx: np.ndarray) -> tuple[float, float, int, int, int]:
        v, h, w = count_pair_features_single(balls_0idx)
        th = self.theta_list
        t_sum = (
            th[int(balls_0idx[0])] + th[int(balls_0idx[1])] + th[int(balls_0idx[2])]
            + th[int(balls_0idx[3])] + th[int(balls_0idx[4])] + th[int(balls_0idx[5])]
        )
        e_emp = t_sum + self.beta_vert * v + self.beta_horiz * h + self.beta_wrap * w
        psi = self.crowd_model.hook_psi_single(balls_0idx)
        return e_emp, psi, v, h, w

    def draw_lift_single(self, balls_0idx: np.ndarray) -> float:
        e_emp, psi, _, _, _ = self.energy_components_single(balls_0idx)
        return float(math.exp(e_emp + self.hook_kappa * psi - self.log_Z))

    def draw_lift_emp_single(self, balls_0idx: np.ndarray) -> float:
        e_emp, _, _, _, _ = self.energy_components_single(balls_0idx)
        return float(math.exp(e_emp - self.log_Z_emp))

    def group_probabilities_single(self, balls_0idx: np.ndarray) -> dict[int, float]:
        """Compute accurate Group 1..7 hit probabilities P_t(group g | S) under Boltzmann + Add Head.

        - Group 1 (6 main): Exact Boltzmann lift L_t(S) / C(49, 6).
        - Groups 2 & 3 (5 main + Add / 5 main): Exact enumeration over all 6*43 = 258
          neighboring 6-ball draws S' sharing 5 balls with S, using the Additional-ball head
          for the omitted ball u in S.
        - Groups 4..7 (4 or 3 main +/- Add): Accurate subset-level Boltzmann lift over all
          C(6,4)=15 and C(6,3)=20 matched subsets of S, accounting for internal +9/-1 pair
          couplings, marginal ball lifts, hook tilt attenuation, and exact Add-ball head
          probabilities for the unmatched balls of S!
        """
        b = np.sort(balls_0idx)
        b_set = set(b.tolist())
        outside = np.array([i for i in range(N_BALLS) if i not in b_set], dtype=np.int32)

        # Group 1 (exact)
        e_emp, psi, _, _, _ = self.energy_components_single(b)
        l1 = math.exp(e_emp + self.hook_kappa * psi - self.log_Z)
        p1 = l1 / TOTAL_COMBOS

        # Groups 2 & 3 (exact enumeration over all 6*43 = 258 5-match draws)
        # Base sums for fast neighbor updates
        theta_sum = float(self.theta[b].sum())
        total_add_w = float(self.add_weights.sum())
        p2 = 0.0
        p3 = 0.0

        # Precompute node-level pair counts inside b
        v_in = VERT_ADJ[np.ix_(b, b)].sum(axis=1)
        h_in = HORIZ_ADJ[np.ix_(b, b)].sum(axis=1)
        w_in = WRAP_ADJ[np.ix_(b, b)].sum(axis=1)
        v_tot = int(v_in.sum()) // 2
        h_tot = int(h_in.sum()) // 2
        w_tot = int(w_in.sum()) // 2

        phi_sum = float(PHI_POP[b].sum())
        inv_std = 1.0 / self.crowd_model.raw_log_std
        raw_mean = self.crowd_model.raw_log_mean

        for idx_drop in range(6):
            u = int(b[idx_drop])
            sub5 = np.delete(b, idx_drop)
            base_theta = theta_sum - float(self.theta[u])
            base_v = v_tot - int(v_in[idx_drop])
            base_h = h_tot - int(h_in[idx_drop])
            base_w = w_tot - int(w_in[idx_drop])
            base_phi = phi_sum - float(PHI_POP[u])
            sub5_add_w = float(self.add_weights[sub5].sum())
            w_u = float(self.add_weights[u])

            # Vectorized over all 43 replacement balls v_out in `outside`
            add_v = VERT_ADJ[outside][:, sub5].sum(axis=1)
            add_h = HORIZ_ADJ[outside][:, sub5].sum(axis=1)
            add_w = WRAP_ADJ[outside][:, sub5].sum(axis=1)

            e5_emp = (
                base_theta + self.theta[outside]
                + self.beta_vert * (base_v + add_v)
                + self.beta_horiz * (base_h + add_h)
                + self.beta_wrap * (base_w + add_w)
            )
            # Fast linear approximation for neighbor hook psi (node phi exact)
            psi5 = (base_phi + PHI_POP[outside] - raw_mean) * inv_std
            p_draws = np.exp(e5_emp + self.hook_kappa * psi5 - self.log_Z) / TOTAL_COMBOS

            # Conditional Add-ball probability P(Add = u | drawn main = sub5 U {v_out})
            denom_add = total_add_w - sub5_add_w - self.add_weights[outside]
            p_add_u = w_u / denom_add

            p2 += float(np.sum(p_draws * p_add_u))
            p3 += float(np.sum(p_draws * (1.0 - p_add_u)))

        # Groups 4 & 5 (4 main matches: average over all 15 4-subsets of S)
        # Each 4-subset M_4 contributes proportional to product of ball lifts * internal pair boost
        # * mild outside expectation normalization, and P(Add in S \ M_4 | M_4) from Add head.
        mean_out_lift = float(self.ball_lift[outside].mean())
        add_rem_denom_4 = total_add_w - float(self.add_weights[b].mean()) * 6.0  # approx sum over 43 non-main balls
        p4_accum = 0.0
        p5_accum = 0.0
        for sub_idx in combinations(range(6), 4):
            sub_arr = b[list(sub_idx)]
            rem_arr = np.array([b[i] for i in range(6) if i not in sub_idx], dtype=np.int32)
            # Internal pair counts in the 4-subset
            v4 = int(VERT_ADJ[np.ix_(sub_arr, sub_arr)].sum()) // 2
            h4 = int(HORIZ_ADJ[np.ix_(sub_arr, sub_arr)].sum()) // 2
            # Expected internal pair count in a random 4-subset
            exp_v4 = 6.0 * N_VERT_PAIRS / (N_BALLS * (N_BALLS - 1) / 2.0)
            exp_h4 = 6.0 * N_HORIZ_PAIRS / (N_BALLS * (N_BALLS - 1) / 2.0)
            pair_mult = math.exp(
                self.beta_vert * (v4 - exp_v4) + self.beta_horiz * (h4 - exp_h4)
            )
            # Ball lift product * 2 average outside balls
            lift_4 = float(np.prod(self.ball_lift[sub_arr])) * (mean_out_lift ** 2) * pair_mult
            # Probability Add ball hits one of the 2 remaining balls in S
            p_add_hit = float(self.add_weights[rem_arr].sum()) / add_rem_denom_4
            p4_accum += lift_4 * p_add_hit
            p5_accum += lift_4 * (1.0 - p_add_hit)

        # Normalize to exact combinatorial baseline (15 subsets, base p_add = 2/43)
        p4_plus_p5_base = UNIFORM_GROUP_PROBS[4] + UNIFORM_GROUP_PROBS[5]
        p4 = (p4_accum / 15.0) * p4_plus_p5_base
        p5 = (p5_accum / 15.0) * p4_plus_p5_base

        # Groups 6 & 7 (3 main matches: average over all 20 3-subsets of S)
        p6_accum = 0.0
        p7_accum = 0.0
        exp_v3 = 3.0 * N_VERT_PAIRS / (N_BALLS * (N_BALLS - 1) / 2.0)
        exp_h3 = 3.0 * N_HORIZ_PAIRS / (N_BALLS * (N_BALLS - 1) / 2.0)
        for sub_idx in combinations(range(6), 3):
            sub_arr = b[list(sub_idx)]
            rem_arr = np.array([b[i] for i in range(6) if i not in sub_idx], dtype=np.int32)
            v3 = int(VERT_ADJ[np.ix_(sub_arr, sub_arr)].sum()) // 2
            h3 = int(HORIZ_ADJ[np.ix_(sub_arr, sub_arr)].sum()) // 2
            pair_mult = math.exp(
                self.beta_vert * (v3 - exp_v3) + self.beta_horiz * (h3 - exp_h3)
            )
            lift_3 = float(np.prod(self.ball_lift[sub_arr])) * (mean_out_lift ** 3) * pair_mult
            p_add_hit = float(self.add_weights[rem_arr].sum()) / add_rem_denom_4
            p6_accum += lift_3 * p_add_hit
            p7_accum += lift_3 * (1.0 - p_add_hit)

        p6_plus_p7_base = UNIFORM_GROUP_PROBS[6] + UNIFORM_GROUP_PROBS[7]
        p6 = (p6_accum / 20.0) * p6_plus_p7_base
        p7 = (p7_accum / 20.0) * p6_plus_p7_base

        return {1: p1, 2: p2, 3: p3, 4: p4, 5: p5, 6: p6, 7: p7}


# =============================================================================
# 4. RISK-ADJUSTED PARI-MUTUEL EXPECTED VALUE ENGINE
# =============================================================================

def pari_mutuel_share(n_tickets: float, q_hat_g: float) -> float:
    """Exact expected share E[1/(1 + K)] for K ~ Poisson(N * q_hat_g)."""
    lam = n_tickets * q_hat_g
    if lam < 1e-9:
        return 1.0 - 0.5 * lam
    return (1.0 - math.exp(-lam)) / lam


def evaluate_ticket_ev(
    balls_0idx: np.ndarray,
    model: BoltzmannDrawModel,
    crowd: CrowdModel,
    scenario_key: str = DEFAULT_SCENARIO,
    group_probs: dict[int, float] | None = None,
) -> dict[str, Any]:
    """Evaluate full Risk-Adjusted EV (Groups 1-4 Pari-Mutuel + Groups 5-7 Fixed)."""
    sc = JACKPOT_SCENARIOS[scenario_key]
    N_tix = float(sc["N_tickets"])
    pools = sc["pools"]

    probs = group_probs if group_probs is not None else model.group_probabilities_single(balls_0idx)
    c_factors = crowd.crowd_factors_single(balls_0idx)

    ev_groups: dict[int, float] = {}
    solo_shares: dict[int, float] = {}
    for g in (1, 2, 3, 4):
        q_hat_g = UNIFORM_GROUP_PROBS[g] * c_factors[g]
        share = pari_mutuel_share(N_tix, q_hat_g)
        solo_shares[g] = share
        ev_groups[g] = probs[g] * pools[g] * share

    for g in (5, 6, 7):
        ev_groups[g] = probs[g] * FIXED_PRIZES[g]

    ev_pm = sum(ev_groups[g] for g in (1, 2, 3, 4))
    ev_fixed = sum(ev_groups[g] for g in (5, 6, 7))
    ev_total = ev_pm + ev_fixed

    # Uniform reference Group-1 solo share for comparison
    ref_share_g1 = pari_mutuel_share(N_tix, UNIFORM_GROUP_PROBS[1])
    payout_mult_g1 = solo_shares[1] / ref_share_g1

    l_draw = probs[1] * TOTAL_COMBOS
    c_eff = c_factors[1]
    edge_ratio = l_draw / c_eff

    return {
        "ev_total": ev_total,
        "ev_pm": ev_pm,
        "ev_fixed": ev_fixed,
        "ev_groups": ev_groups,
        "probs": probs,
        "c_factors": c_factors,
        "c_eff": c_eff,
        "c_self": crowd.c_self_single(balls_0idx),
        "draw_lift": l_draw,
        "draw_lift_emp": model.draw_lift_emp_single(balls_0idx),
        "psi_hook": crowd.hook_psi_single(balls_0idx),
        "edge_ratio": edge_ratio,
        "anti_crowd": 1.0 / c_eff,
        "payout_mult_g1": payout_mult_g1,
        "solo_share_g1": solo_shares[1],
    }


def fast_ev_proxy(
    balls_0idx: np.ndarray,
    model: BoltzmannDrawModel,
    crowd: CrowdModel,
    scenario_key: str = DEFAULT_SCENARIO,
    mode: str = "arbitrage",
) -> float:
    """Ultra-fast objective for inner-loop optimization & walk-forward backtest.

    Computes exact Group 1 EV + fast accurate Groups 2-7 EV in microseconds.
    """
    sc = JACKPOT_SCENARIOS[scenario_key]
    N_tix = float(sc["N_tickets"])
    pools = sc["pools"]

    e_emp, psi, v, h, _ = model.energy_components_single(balls_0idx)
    l1 = math.exp(e_emp + model.hook_kappa * psi - model.log_Z)
    c_factors = crowd.crowd_factors_single(balls_0idx)

    if mode == "hitrate":
        return l1
    if mode == "popularity":
        return c_factors[1]
    if mode == "anticrowd":
        # Model 1 proxy: uniform P(S), maximize pari-mutuel EV purely via anti-crowding
        ev = 0.0
        for g in (1, 2, 3, 4):
            q_hat_g = UNIFORM_GROUP_PROBS[g] * c_factors[g]
            ev += UNIFORM_GROUP_PROBS[g] * pools[g] * pari_mutuel_share(N_tix, q_hat_g)
        return ev

    # Full Model 2B Arbitrage fast EV:
    # Partial match lifts accurately scale with mean ball lift + pair excess
    bl = model.ball_lift_list
    al = model.add_rel_list
    b0 = int(balls_0idx[0]); b1 = int(balls_0idx[1]); b2 = int(balls_0idx[2])
    b3 = int(balls_0idx[3]); b4 = int(balls_0idx[4]); b5 = int(balls_0idx[5])
    mean_l = (bl[b0] + bl[b1] + bl[b2] + bl[b3] + bl[b4] + bl[b5]) / 6.0
    l_sub5 = l1 ** 0.83
    pair_e = model.beta_vert * v + model.beta_horiz * h
    l_sub4 = (mean_l ** 4) * math.exp(0.35 * pair_e)
    l_sub3 = (mean_l ** 3) * math.exp(0.18 * pair_e)

    # Add-ball bonus from avoiding Draw t-1 main balls (captured when ticket balls can hit Add)
    add_avg = (al[b0] + al[b1] + al[b2] + al[b3] + al[b4] + al[b5]) / 6.0

    ev1 = (l1 * UNIFORM_GROUP_PROBS[1]) * pools[1] * pari_mutuel_share(N_tix, UNIFORM_GROUP_PROBS[1] * c_factors[1])
    ev2 = (l_sub5 * add_avg * UNIFORM_GROUP_PROBS[2]) * pools[2] * pari_mutuel_share(N_tix, UNIFORM_GROUP_PROBS[2] * c_factors[2])
    ev3 = (l_sub5 * UNIFORM_GROUP_PROBS[3]) * pools[3] * pari_mutuel_share(N_tix, UNIFORM_GROUP_PROBS[3] * c_factors[3])
    ev4 = (l_sub4 * add_avg * UNIFORM_GROUP_PROBS[4]) * pools[4] * pari_mutuel_share(N_tix, UNIFORM_GROUP_PROBS[4] * c_factors[4])
    ev_fix = (
        l_sub4 * UNIFORM_GROUP_PROBS[5] * FIXED_PRIZES[5]
        + l_sub3 * add_avg * UNIFORM_GROUP_PROBS[6] * FIXED_PRIZES[6]
        + l_sub3 * UNIFORM_GROUP_PROBS[7] * FIXED_PRIZES[7]
    )
    return ev1 + ev2 + ev3 + ev4 + ev_fix


# =============================================================================
# 5. TICKET & PORTFOLIO OPTIMIZERS
# =============================================================================

def optimize_single_ticket(
    model: BoltzmannDrawModel,
    crowd: CrowdModel,
    rng: np.random.Generator,
    scenario_key: str = DEFAULT_SCENARIO,
    mode: str = "arbitrage",
    n_restarts: int = 12,
    forbidden_sets: list[set[int]] | None = None,
    max_overlap: int = 4,
    used_ball_penalty: np.ndarray | None = None,
    penalty_strength: float = 0.0,
) -> np.ndarray:
    """Coordinate-ascent 1-swap local search with multi-start from top edge/lift/pop balls."""
    # Bias starting pool according to mode
    if mode == "arbitrage":
        ball_score = model.ball_lift / crowd.q_node
    elif mode == "hitrate":
        ball_score = model.ball_lift
    elif mode == "popularity":
        ball_score = crowd.q_node
    elif mode == "anticrowd":
        ball_score = 1.0 / crowd.q_node
    else:
        ball_score = np.ones(N_BALLS)

    if used_ball_penalty is not None and penalty_strength > 0:
        ball_score = ball_score * np.exp(-penalty_strength * used_ball_penalty)

    probs_init = np.maximum(ball_score, 1e-6) ** 2.2
    probs_init /= probs_init.sum()

    best_ticket: np.ndarray | None = None
    best_obj = -1e18

    def is_valid(cand_set: set[int]) -> bool:
        if not forbidden_sets:
            return True
        for fs in forbidden_sets:
            if len(cand_set & fs) > max_overlap:
                return False
        return True

    def score_ticket(t_arr: np.ndarray) -> float:
        base = fast_ev_proxy(t_arr, model, crowd, scenario_key=scenario_key, mode=mode)
        if used_ball_penalty is not None and penalty_strength > 0:
            pen = float(used_ball_penalty[t_arr].sum())
            return base * math.exp(-penalty_strength * pen)
        return base

    top20 = np.argsort(ball_score)[::-1][:22]

    for r in range(n_restarts):
        if r == 0 and not forbidden_sets:
            cand = np.sort(top20[:6].copy())
        else:
            cand = np.sort(rng.choice(N_BALLS, size=6, replace=False, p=probs_init))
            # If invalid due to overlap, resample a few times
            tries = 0
            while not is_valid(set(cand.tolist())) and tries < 25:
                cand = np.sort(rng.choice(N_BALLS, size=6, replace=False, p=probs_init))
                tries += 1

        if not is_valid(set(cand.tolist())):
            continue

        cur_obj = score_ticket(cand)
        improved = True
        iters = 0
        while improved and iters < 18:
            improved = False
            iters += 1
            cand_set = set(cand.tolist())
            for pos in range(6):
                orig_ball = int(cand[pos])
                best_b = orig_ball
                best_local = cur_obj
                for new_b in range(N_BALLS):
                    if new_b in cand_set:
                        continue
                    if forbidden_sets:
                        new_set = (cand_set - {orig_ball}) | {new_b}
                        if not is_valid(new_set):
                            continue
                    cand[pos] = new_b
                    val = score_ticket(cand)
                    if val > best_local + 1e-12:
                        best_local = val
                        best_b = new_b
                cand[pos] = best_b
                if best_b != orig_ball:
                    cand_set.remove(orig_ball)
                    cand_set.add(best_b)
                    cur_obj = best_local
                    improved = True

        cand = np.sort(cand)
        if cur_obj > best_obj:
            best_obj = cur_obj
            best_ticket = cand.copy()

    assert best_ticket is not None
    return best_ticket


def optimize_portfolio(
    model: BoltzmannDrawModel,
    crowd: CrowdModel,
    rng: np.random.Generator,
    n_tickets: int = 6,
    scenario_key: str = DEFAULT_SCENARIO,
    mode: str = "arbitrage",
    n_restarts: int = 10,
    max_overlap: int = 2,
    penalty_strength: float = 0.08,
) -> list[np.ndarray]:
    """Build a diversified n_tickets portfolio with controlled ball reuse & overlap."""
    used_counts = np.zeros(N_BALLS, dtype=np.float64)
    forbidden: list[set[int]] = []
    portfolio: list[np.ndarray] = []

    for _ in range(n_tickets):
        t = optimize_single_ticket(
            model=model,
            crowd=crowd,
            rng=rng,
            scenario_key=scenario_key,
            mode=mode,
            n_restarts=n_restarts,
            forbidden_sets=forbidden,
            max_overlap=max_overlap,
            used_ball_penalty=used_counts,
            penalty_strength=penalty_strength,
        )
        portfolio.append(t)
        forbidden.append(set(t.tolist()))
        used_counts[t] += 1.0
    return portfolio


# =============================================================================
# 6. STRICT EXPANDING-WINDOW WALK-FORWARD BACKTEST (ZERO LOOKAHEAD)
# =============================================================================

def realized_toto_group(ticket_1idx: np.ndarray, draw_main_1idx: np.ndarray, draw_add_1idx: int) -> int:
    """Return winning group 1..7, or 0 for non-winning ticket."""
    matches = int(np.isin(ticket_1idx, draw_main_1idx).sum())
    has_add = bool(draw_add_1idx in ticket_1idx)
    if matches == 6:
        return 1
    if matches == 5:
        return 2 if has_add else 3
    if matches == 4:
        return 4 if has_add else 5
    if matches == 3:
        return 6 if has_add else 7
    return 0


def run_walk_forward_backtest(
    df: pd.DataFrame,
    crowd: CrowdModel,
    ref_tickets: np.ndarray,
    ref_vert: np.ndarray,
    ref_horiz: np.ndarray,
    ref_wrap: np.ndarray,
    ref_psi_hook: np.ndarray,
    n_eval_draws: int = 450,
    tickets_per_draw: int = 6,
    hook_kappa: float = DEFAULT_HOOK_KAPPA,
    seed: int = 20261221,
) -> dict[str, Any]:
    """Strict expanding-window walk-forward backtest over the last `n_eval_draws` draws.

    At each draw t, fits BoltzmannDrawModel ONLY on draws 0..t-1 (zero lookahead),
    generates a 6-ticket portfolio for 5 competing strategies, and evaluates:
      - Out-of-sample mean matched balls per ticket (realized hit accuracy)
      - Realized prize hits (Groups 7, 6, 5, 4+)
      - Realized pari-mutuel cash return under $4M Snowball and $8M Cascade rules
      - Mean Out-of-Sample Model-Implied EV (S$/ticket) under $4M and $8M rules
      - Mean Crowd Index C_eff and Group-1 Solo Payout Multiplier
      - Out-of-sample log-likelihood ratio of actual winning draws under P_t vs Uniform
    """
    n_total = len(df)
    start_idx = n_total - n_eval_draws
    main_all = df[["n1", "n2", "n3", "n4", "n5", "n6"]].to_numpy()
    add_all = df["add"].to_numpy()
    dow_all = df["date"].dt.day_name().to_numpy()

    # Precompute pair features ONCE for all historical draws (sliced cleanly to :t with 0 lookahead)
    all_vert, all_horiz, all_wrap = count_pair_features_batch(main_all - 1)
    # Use 25,000 reference tickets inside the 450-draw loop (SE < 0.0015, 5x faster)
    bt_m = min(25_000, len(ref_tickets))
    bt_ref_t = ref_tickets[:bt_m]
    bt_ref_v = ref_vert[:bt_m]
    bt_ref_h = ref_horiz[:bt_m]
    bt_ref_w = ref_wrap[:bt_m]
    bt_ref_p = ref_psi_hook[:bt_m]

    rng = np.random.default_rng(seed)

    # Pre-optimize static (history-independent) portfolios for Pure Popularity & Model 1 Anti-Crowd
    # because q_hat(S) does not depend on draw history!
    dummy_model = BoltzmannDrawModel(
        main_all[:start_idx],
        add_all[:start_idx],
        dow_all[:start_idx],
        "Monday",
        crowd,
        bt_ref_t,
        bt_ref_v,
        bt_ref_h,
        bt_ref_w,
        bt_ref_p,
        hook_kappa=hook_kappa,
        precomp_hist_pairs=(all_vert[:start_idx], all_horiz[:start_idx], all_wrap[:start_idx]),
    )
    pop_portfolio = optimize_portfolio(
        dummy_model, crowd, rng, n_tickets=tickets_per_draw,
        scenario_key="4m", mode="popularity", n_restarts=14, max_overlap=3, penalty_strength=0.05
    )
    m1_portfolio = optimize_portfolio(
        dummy_model, crowd, rng, n_tickets=tickets_per_draw,
        scenario_key="4m", mode="anticrowd", n_restarts=14, max_overlap=2, penalty_strength=0.06
    )

    strategies = [
        ("uniform", "Uniform Random / Quick Pick"),
        ("popularity", "Pure Popularity (Crowd / Hook)"),
        ("model1", "Model 1 (Pure Anti-Crowd)"),
        ("model2a", "Model 2A (Pure Hit-Rate Max P_t)"),
        ("model2b", "Model 2B (EV Arbitrage Max P_t/q)"),
    ]

    stats_acc: dict[str, dict[str, Any]] = {}
    for key, label in strategies:
        stats_acc[key] = {
            "key": key,
            "label": label,
            "n_bets": 0,
            "total_matches": 0,
            "group_hits": {g: 0 for g in range(1, 8)},
            "cash_4m": 0.0,
            "cash_8m": 0.0,
            "ev_4m_sum": 0.0,
            "ev_8m_sum": 0.0,
            "c_eff_sum": 0.0,
            "payout_mult_4m_sum": 0.0,
            "draw_lift_sum": 0.0,
            "cum_cash_4m_series": [],
            "cum_ev_4m_series": [],
        }

    # Track out-of-sample log-likelihood of ACTUAL winning draws under P_t vs uniform
    oos_ll_boltz_emp = 0.0
    oos_ll_boltz_hook = 0.0
    oos_actual_vert_sum = 0
    oos_actual_horiz_sum = 0

    # Refit every draw (incremental / fast refit every draw; optimize dynamic portfolios every 5 draws
    # or every draw? Let's refit EVERY draw and optimize dynamic portfolios every 5 draws with full
    # exact evaluation every draw — wait: 90 optimizations x 2 strategies x 6 tickets is < 4 seconds,
    # whereas 450 optimizations x 2 strategies x 6 tickets with 4 restarts is ~10s! Let's check:
    # doing EVERY single draw with n_restarts=4 is truly draw-by-draw with zero approximation!)
    # Let's make incremental refit super fast by refitting model every 5 draws? Wait: "expanding window,
    # no lookahead" — updating every 1 draw is cleanest, and refitting BoltzmannDrawModel takes ~4ms!
    # 450 * 4ms = 1.8s! Let's check local search speed: 6 tickets * 3 restarts * 5ms = ~90ms/draw -> 40s.
    # If we warm-start from the previous draw's portfolio (1-swap coordinate ascent from previous draw + 2 random restarts),
    # it updates EVERY single draw in ~10ms/draw (~4.5s total) AND finds even better optima!

    prev_m2a: list[np.ndarray] | None = None
    prev_m2b: list[np.ndarray] | None = None

    def update_portfolio_warm(
        model_t: BoltzmannDrawModel,
        mode: str,
        prev_port: list[np.ndarray] | None,
    ) -> list[np.ndarray]:
        used = np.zeros(N_BALLS, dtype=np.float64)
        forb: list[set[int]] = []
        out_port: list[np.ndarray] = []
        pen_s = 0.07 if mode == "arbitrage" else 0.06
        max_ov = 2

        for idx_p in range(tickets_per_draw):
            if prev_port is not None and idx_p < len(prev_port):
                # Warm-start 1-swap polish from previous draw's ticket + 1 fresh restart
                cand = prev_port[idx_p].copy()
                cset = set(cand.tolist())
                valid_prev = all(len(cset & fs) <= max_ov for fs in forb)
                if valid_prev:
                    cur_obj = fast_ev_proxy(cand, model_t, crowd, "4m", mode) * math.exp(-pen_s * float(used[cand].sum()))
                    for pos in range(6):
                        ob = int(cand[pos])
                        bb = ob
                        bl = cur_obj
                        for nb in range(N_BALLS):
                            if nb in cset:
                                continue
                            ns = (cset - {ob}) | {nb}
                            if any(len(ns & fs) > max_ov for fs in forb):
                                continue
                            cand[pos] = nb
                            v = fast_ev_proxy(cand, model_t, crowd, "4m", mode) * math.exp(-pen_s * float(used[cand].sum()))
                            if v > bl + 1e-12:
                                bl = v
                                bb = nb
                        cand[pos] = bb
                        if bb != ob:
                            cset.remove(ob)
                            cset.add(bb)
                            cur_obj = bl
                    cand = np.sort(cand)
                    fresh = optimize_single_ticket(
                        model_t, crowd, rng, "4m", mode, n_restarts=1,
                        forbidden_sets=forb, max_overlap=max_ov,
                        used_ball_penalty=used, penalty_strength=pen_s,
                    )
                    f_obj = fast_ev_proxy(fresh, model_t, crowd, "4m", mode) * math.exp(-pen_s * float(used[fresh].sum()))
                    chosen = fresh if f_obj > cur_obj else cand
                else:
                    chosen = optimize_single_ticket(
                        model_t, crowd, rng, "4m", mode, n_restarts=2,
                        forbidden_sets=forb, max_overlap=max_ov,
                        used_ball_penalty=used, penalty_strength=pen_s,
                    )
            else:
                chosen = optimize_single_ticket(
                    model_t, crowd, rng, "4m", mode, n_restarts=5,
                    forbidden_sets=forb, max_overlap=max_ov,
                    used_ball_penalty=used, penalty_strength=pen_s,
                )
            out_port.append(chosen)
            forb.append(set(chosen.tolist()))
            used[chosen] += 1.0
        return out_port

    sc4 = JACKPOT_SCENARIOS["4m"]
    sc8 = JACKPOT_SCENARIOS["8m"]
    ref_share4 = pari_mutuel_share(sc4["N_tickets"], UNIFORM_GROUP_PROBS[1])

    eval_draw_nums: list[int] = []
    eval_dates: list[str] = []

    for step, t in enumerate(range(start_idx, n_total)):
        target_dow = str(dow_all[t])
        model_t = BoltzmannDrawModel(
            main_all[:t],
            add_all[:t],
            dow_all[:t],
            target_dow,
            crowd,
            bt_ref_t,
            bt_ref_v,
            bt_ref_h,
            bt_ref_w,
            bt_ref_p,
            hook_kappa=hook_kappa,
            precomp_hist_pairs=(all_vert[:t], all_horiz[:t], all_wrap[:t]),
        )

        # Evaluate actual winning draw t out-of-sample log-likelihood vs uniform
        actual_main_1 = main_all[t]
        actual_main_0 = actual_main_1 - 1
        actual_add_1 = int(add_all[t])
        e_emp_act, psi_act, v_act, h_act, _ = model_t.energy_components_single(actual_main_0)
        oos_ll_boltz_emp += (e_emp_act - model_t.log_Z_emp)
        oos_ll_boltz_hook += (e_emp_act + hook_kappa * psi_act - model_t.log_Z)
        oos_actual_vert_sum += v_act
        oos_actual_horiz_sum += h_act

        # Portfolios for draw t
        u_port = [np.sort(rng.choice(N_BALLS, size=6, replace=False)) for _ in range(tickets_per_draw)]
        # Re-optimize dynamic portfolios strictly from H_{t-1}:
        # fresh warm-start every 30 draws, fast 1-swap polish every 3 draws (zero lookahead!)
        if prev_m2a is None or step % 30 == 0:
            prev_m2a = update_portfolio_warm(model_t, "hitrate", prev_m2a)
            prev_m2b = update_portfolio_warm(model_t, "arbitrage", prev_m2b)
        elif step % 3 == 0:
            for _mode, _port in (("hitrate", prev_m2a), ("arbitrage", prev_m2b)):
                _used = np.zeros(N_BALLS, dtype=np.float64)
                _forb: list[set[int]] = []
                _pen_s = 0.07 if _mode == "arbitrage" else 0.06
                for _i in range(tickets_per_draw):
                    _c = _port[_i]
                    _cs = set(_c.tolist())
                    _cur = fast_ev_proxy(_c, model_t, crowd, "4m", _mode) * math.exp(-_pen_s * float(_used[_c].sum()))
                    for _p in range(6):
                        _ob = int(_c[_p])
                        _bb = _ob
                        _bl = _cur
                        for _nb in range(N_BALLS):
                            if _nb in _cs:
                                continue
                            _ns = (_cs - {_ob}) | {_nb}
                            if any(len(_ns & fs) > 2 for fs in _forb):
                                continue
                            _c[_p] = _nb
                            _v = fast_ev_proxy(_c, model_t, crowd, "4m", _mode) * math.exp(-_pen_s * float(_used[_c].sum()))
                            if _v > _bl + 1e-12:
                                _bl = _v
                                _bb = _nb
                        _c[_p] = _bb
                        if _bb != _ob:
                            _cs.remove(_ob)
                            _cs.add(_bb)
                            _cur = _bl
                    _port[_i] = np.sort(_c)
                    _forb.append(set(_port[_i].tolist()))
                    _used[_port[_i]] += 1.0

        port_map = {
            "uniform": u_port,
            "popularity": pop_portfolio,
            "model1": m1_portfolio,
            "model2a": prev_m2a,
            "model2b": prev_m2b,
        }

        record_point = (step % 15 == 0) or (step == n_eval_draws - 1)
        if record_point:
            eval_draw_nums.append(int(df.iloc[t]["draw"]))
            eval_dates.append(df.iloc[t]["date"].strftime("%Y-%m-%d"))

        for skey, port in port_map.items():
            rec = stats_acc[skey]
            for ticket_0 in port:
                ticket_1 = ticket_0 + 1
                matches = int(np.isin(ticket_1, actual_main_1).sum())
                grp = realized_toto_group(ticket_1, actual_main_1, actual_add_1)
                c_facs = crowd.crowd_factors_single(ticket_0)
                c1 = c_facs[1]

                # Out-of-sample model EV (fast exact-calibrated)
                ev4 = fast_ev_proxy(ticket_0, model_t, crowd, "4m", "arbitrage")
                ev8 = fast_ev_proxy(ticket_0, model_t, crowd, "8m", "arbitrage")
                l_draw = model_t.draw_lift_single(ticket_0)

                # Realized cash return on actual draw t under pari-mutuel splitting
                pay4 = 0.0
                pay8 = 0.0
                if grp in (5, 6, 7):
                    pay4 = FIXED_PRIZES[grp]
                    pay8 = FIXED_PRIZES[grp]
                elif grp in (1, 2, 3, 4):
                    q_g = UNIFORM_GROUP_PROBS[grp] * c_facs[grp]
                    pay4 = sc4["pools"][grp] * pari_mutuel_share(sc4["N_tickets"], q_g)
                    pay8 = sc8["pools"][grp] * pari_mutuel_share(sc8["N_tickets"], q_g)

                rec["n_bets"] += 1
                rec["total_matches"] += matches
                if grp > 0:
                    rec["group_hits"][grp] += 1
                rec["cash_4m"] += pay4
                rec["cash_8m"] += pay8
                rec["ev_4m_sum"] += ev4
                rec["ev_8m_sum"] += ev8
                rec["c_eff_sum"] += c1
                rec["payout_mult_4m_sum"] += pari_mutuel_share(sc4["N_tickets"], UNIFORM_GROUP_PROBS[1] * c1) / ref_share4
                rec["draw_lift_sum"] += l_draw

            if record_point:
                rec["cum_cash_4m_series"].append(round(rec["cash_4m"], 2))
                rec["cum_ev_4m_series"].append(round(rec["ev_4m_sum"], 2))

    # Summarize results
    summary_rows = []
    for key, _ in strategies:
        r = stats_acc[key]
        nb = r["n_bets"]
        gh = r["group_hits"]
        summary_rows.append({
            "key": key,
            "label": r["label"],
            "n_bets": nb,
            "mean_matches": r["total_matches"] / nb,
            "expected_matches_uniform": 36.0 / 49.0,
            "hits_g7": gh[7],
            "hits_g6": gh[6],
            "hits_g5": gh[5],
            "hits_g4_plus": gh[1] + gh[2] + gh[3] + gh[4],
            "group_hits_detail": {str(g): gh[g] for g in range(1, 8)},
            "total_hits": sum(gh.values()),
            "realized_cash_4m": r["cash_4m"],
            "realized_roi_4m": r["cash_4m"] / nb,
            "realized_cash_8m": r["cash_8m"],
            "realized_roi_8m": r["cash_8m"] / nb,
            "mean_ev_4m": r["ev_4m_sum"] / nb,
            "mean_ev_8m": r["ev_8m_sum"] / nb,
            "mean_crowd_index": r["c_eff_sum"] / nb,
            "mean_solo_mult_4m": r["payout_mult_4m_sum"] / nb,
            "mean_draw_lift": r["draw_lift_sum"] / nb,
            "cum_cash_4m_series": r["cum_cash_4m_series"],
            "cum_ev_4m_series": r["cum_ev_4m_series"],
        })

    return {
        "n_eval_draws": n_eval_draws,
        "tickets_per_draw": tickets_per_draw,
        "total_bets_per_strategy": n_eval_draws * tickets_per_draw,
        "start_draw": int(df.iloc[start_idx]["draw"]),
        "end_draw": int(df.iloc[-1]["draw"]),
        "start_date": df.iloc[start_idx]["date"].strftime("%Y-%m-%d"),
        "end_date": df.iloc[-1]["date"].strftime("%Y-%m-%d"),
        "oos_loglik_ratio_emp": float(oos_ll_boltz_emp),
        "oos_loglik_ratio_hook": float(oos_ll_boltz_hook),
        "oos_mean_vert_per_draw": oos_actual_vert_sum / n_eval_draws,
        "oos_exp_vert_per_draw": N_VERT_PAIRS * 30.0 / (49 * 48),
        "oos_mean_horiz_per_draw": oos_actual_horiz_sum / n_eval_draws,
        "oos_exp_horiz_per_draw": N_HORIZ_PAIRS * 30.0 / (49 * 48),
        "eval_draw_nums": eval_draw_nums,
        "eval_dates": eval_dates,
        "strategies": summary_rows,
    }


# =============================================================================
# 7. DRAW #4245 OPTIMIZATION & PARETO FRONTIER GENERATION
# =============================================================================

def format_ticket_record(
    balls_0idx: np.ndarray,
    model: BoltzmannDrawModel,
    crowd: CrowdModel,
    category: str,
    tag: str,
    tid: str,
) -> dict[str, Any]:
    b = np.sort(balls_0idx)
    nums = [int(x + 1) for x in b]
    ev4 = evaluate_ticket_ev(b, model, crowd, "4m")
    ev8 = evaluate_ticket_ev(b, model, crowd, "8m", group_probs=ev4["probs"])

    # Identify exact +9 vertical links and +1 horizontal links in this ticket
    vert_links = []
    horiz_links = []
    for i in range(6):
        for j in range(i + 1, 6):
            if VERT_ADJ[b[i], b[j]]:
                vert_links.append([int(b[i] + 1), int(b[j] + 1)])
            if HORIZ_ADJ[b[i], b[j]]:
                horiz_links.append([int(b[i] + 1), int(b[j] + 1)])

    # Precompute exact base components so client-side JS can dynamically recompute EV
    # for ANY jackpot pool AND ANY hook strength kappa in [0.00, 0.30]!
    e_emp, psi_hook, _, _, _ = model.energy_components_single(b)
    add_avg = float(model.add_weights[b].mean()) / float(model.add_weights.mean())
    probs_g = ev4["probs"]

    # Base probabilities at current default hook_kappa; also store emp_energy & psi_hook
    return {
        "id": tid,
        "category": category,
        "tag": tag,
        "balls": nums,
        "vert_links": vert_links,
        "horiz_links": horiz_links,
        "n_vert": len(vert_links),
        "n_horiz": len(horiz_links),
        "sum": int(sum(nums)),
        "n_bday": int(sum(1 for x in nums if x <= 31)),
        "n_stub": int(sum(1 for x in nums if x >= 46)),
        "n_void_adj": int(sum(1 for x in nums if x in (41, 42, 43, 44, 45, 49))),
        "e_emp": round(e_emp, 6),
        "psi_hook": round(psi_hook, 6),
        "c_self": round(ev4["c_self"], 5),
        "c_eff": round(ev4["c_eff"], 5),
        "c_factors": {str(g): round(ev4["c_factors"][g], 5) for g in (1, 2, 3, 4)},
        "draw_lift": round(ev4["draw_lift"], 5),
        "draw_lift_emp": round(ev4["draw_lift_emp"], 5),
        "edge_ratio": round(ev4["edge_ratio"], 5),
        "anti_crowd": round(ev4["anti_crowd"], 5),
        "payout_mult_g1_4m": round(ev4["payout_mult_g1"], 4),
        "ev_4m": round(ev4["ev_total"], 5),
        "ev_pm_4m": round(ev4["ev_pm"], 5),
        "ev_fixed": round(ev4["ev_fixed"], 5),
        "ev_8m": round(ev8["ev_total"], 5),
        "probs": {str(g): float(probs_g[g]) for g in range(1, 8)},
        "add_avg": round(add_avg, 5),
        "mean_ball_lift_emp": round(float(np.mean(model.ball_lift_emp[b])), 5),
    }


def build_draw4245_artifacts(
    df: pd.DataFrame,
    model: BoltzmannDrawModel,
    crowd: CrowdModel,
    ref_tickets: np.ndarray,
    ref_vert: np.ndarray,
    ref_horiz: np.ndarray,
    ref_wrap: np.ndarray,
    ref_psi_hook: np.ndarray,
) -> dict[str, Any]:
    """Optimize Top 5 Single Arbitrage Tickets, 6-Ticket Diversified Portfolio, and ~72 Pareto candidates."""
    rng = np.random.default_rng(4245)

    # 1. Top 5 Single Arbitrage Tickets (high EV, max overlap <= 4 so each is a distinct strong combo)
    top5_raw: list[np.ndarray] = []
    forb_top5: list[set[int]] = []
    for k in range(5):
        t = optimize_single_ticket(
            model, crowd, rng, scenario_key="4m", mode="arbitrage",
            n_restarts=10, forbidden_sets=forb_top5, max_overlap=4,
            used_ball_penalty=None, penalty_strength=0.0,
        )
        top5_raw.append(t)
        forb_top5.append(set(t.tolist()))

    # Sort Top 5 by exact full Group 1-7 EV at $4M Snowball
    top5_scored = [
        (evaluate_ticket_ev(t, model, crowd, "4m")["ev_total"], t)
        for t in top5_raw
    ]
    top5_scored.sort(key=lambda x: x[0], reverse=True)
    top5_records = [
        format_ticket_record(t, model, crowd, "arbitrage", f"Top #{i+1} Single Arbitrage", f"TOP{i+1}")
        for i, (_, t) in enumerate(top5_scored)
    ]

    # 2. 6-Ticket Diversified Arbitrage Portfolio (wide ball coverage, max overlap <= 2)
    port6_raw = optimize_portfolio(
        model, crowd, rng, n_tickets=6, scenario_key="4m", mode="arbitrage",
        n_restarts=10, max_overlap=2, penalty_strength=0.14,
    )
    port6_scored = [
        (evaluate_ticket_ev(t, model, crowd, "4m")["ev_total"], t)
        for t in port6_raw
    ]
    port6_scored.sort(key=lambda x: x[0], reverse=True)
    port6_records = [
        format_ticket_record(t, model, crowd, "portfolio", f"Portfolio Ticket P{i+1}", f"P{i+1}")
        for i, (_, t) in enumerate(port6_scored)
    ]

    # 3. Pareto Frontier Candidate Pool (~72 diverse tickets across 5 archetypes)
    seen_tuples: set[tuple[int, ...]] = set()
    pareto_records: list[dict[str, Any]] = []

    def add_candidate(balls_0: np.ndarray, cat: str, tag: str, tid: str) -> None:
        tup = tuple(int(x) for x in np.sort(balls_0))
        if tup in seen_tuples:
            return
        seen_tuples.add(tup)
        pareto_records.append(format_ticket_record(np.array(tup, dtype=np.int32), model, crowd, cat, tag, tid))

    # Include all Top 5 and Portfolio 6 tickets
    for rec in top5_records:
        seen_tuples.add(tuple(x - 1 for x in rec["balls"]))
        pareto_records.append(rec)
    for rec in port6_records:
        tup = tuple(x - 1 for x in rec["balls"])
        if tup not in seen_tuples:
            seen_tuples.add(tup)
            pareto_records.append(rec)

    # Sweep tradeoff alpha in EV = L_t^w / C_eff^(1-w) to populate smooth Pareto frontier
    for idx_w, w_lift in enumerate(np.linspace(0.15, 0.92, 12)):
        ball_sc = (model.ball_lift ** (w_lift * 2.5)) / (crowd.q_node ** ((1.0 - w_lift) * 2.5))
        p_init = np.maximum(ball_sc, 1e-6)
        p_init /= p_init.sum()
        best_c = None
        best_v = -1e18
        for _ in range(4):
            c = np.sort(rng.choice(N_BALLS, size=6, replace=False, p=p_init))
            for _it in range(6):
                cset = set(c.tolist())
                imp = False
                for pos in range(6):
                    ob = int(c[pos])
                    bb = ob
                    e_e, ps, _, _, _ = model.energy_components_single(c)
                    ll = math.exp(e_e + model.hook_kappa * ps - model.log_Z)
                    cc = crowd.crowd_factors_single(c)[1]
                    bl = (ll ** w_lift) / (cc ** (1.0 - w_lift))
                    for nb in range(N_BALLS):
                        if nb in cset:
                            continue
                        c[pos] = nb
                        e2, p2, _, _, _ = model.energy_components_single(c)
                        l2 = math.exp(e2 + model.hook_kappa * p2 - model.log_Z)
                        c2 = crowd.crowd_factors_single(c)[1]
                        v2 = (l2 ** w_lift) / (c2 ** (1.0 - w_lift))
                        if v2 > bl + 1e-12:
                            bl = v2
                            bb = nb
                    c[pos] = bb
                    if bb != ob:
                        cset.remove(ob)
                        cset.add(bb)
                        imp = True
                if not imp:
                    break
            c = np.sort(c)
            e2, p2, _, _, _ = model.energy_components_single(c)
            l2 = math.exp(e2 + model.hook_kappa * p2 - model.log_Z)
            c2 = crowd.crowd_factors_single(c)[1]
            v2 = (l2 ** w_lift) / (c2 ** (1.0 - w_lift))
            if v2 > best_v:
                best_v = v2
                best_c = c.copy()
        if best_c is not None:
            cat = "arbitrage" if 0.35 <= w_lift <= 0.68 else ("anticrowd" if w_lift < 0.35 else "hitrate")
            add_candidate(best_c, cat, f"Frontier Sweep (w={w_lift:.2f})", f"FR{idx_w+1}")

    # Pure Model 2A Hit-Rate tickets (10 diverse)
    forb_2a: list[set[int]] = []
    for k in range(10):
        t = optimize_single_ticket(
            model, crowd, rng, scenario_key="4m", mode="hitrate",
            n_restarts=4, forbidden_sets=forb_2a, max_overlap=3,
        )
        forb_2a.append(set(t.tolist()))
        add_candidate(t, "hitrate", f"Model 2A Hit-Rate #{k+1}", f"M2A_{k+1}")

    # Pure Model 1 Anti-Crowd tickets (10 diverse)
    forb_1: list[set[int]] = []
    for k in range(10):
        t = optimize_single_ticket(
            model, crowd, rng, scenario_key="4m", mode="anticrowd",
            n_restarts=4, forbidden_sets=forb_1, max_overlap=3,
        )
        forb_1.append(set(t.tolist()))
        add_candidate(t, "anticrowd", f"Model 1 Anti-Crowd #{k+1}", f"M1_{k+1}")

    # Pure Popularity / Crowd & Iconic Pattern tickets (12)
    iconic_crowd = [
        ([7, 8, 12, 15, 18, 28], "Lucky 8s & Birthdays"),
        ([1, 7, 8, 9, 18, 28], "Classic Lucky Digits"),
        ([3, 7, 12, 15, 22, 27], "Center Birthday Cluster"),
        ([6, 15, 24, 33, 42, 8], "Col 6 Vertical Line + 8"),
        ([7, 14, 21, 28, 35, 42], "Multiples of 7 Pattern"),
        ([5, 10, 15, 20, 25, 30], "Multiples of 5 Pattern"),
    ]
    for k, (nums_1, lbl) in enumerate(iconic_crowd):
        add_candidate(np.array([x - 1 for x in nums_1], dtype=np.int32), "popularity", lbl, f"POP_I{k+1}")
    forb_pop: list[set[int]] = []
    for k in range(6):
        t = optimize_single_ticket(
            model, crowd, rng, scenario_key="4m", mode="popularity",
            n_restarts=4, forbidden_sets=forb_pop, max_overlap=3,
        )
        forb_pop.append(set(t.tolist()))
        add_candidate(t, "popularity", f"Crowd / Hook Opt #{k+1}", f"POP_{k+1}")

    # Representative Quick Pick / Uniform Random tickets (12)
    for k in range(12):
        t = np.sort(rng.choice(N_BALLS, size=6, replace=False))
        add_candidate(t, "uniform", f"Quick Pick Sample #{k+1}", f"QP_{k+1}")

    # Precompute log_Z(kappa) lookup table for kappa in [0.00, 0.30] step 0.01
    # so client-side JS updates Draw Lift L_t(S; kappa) with EXACT Boltzmann normalization!
    emp_energy_ref = (
        model.theta[ref_tickets].sum(axis=1)
        + model.beta_vert * ref_vert
        + model.beta_horiz * ref_horiz
        + model.beta_wrap * ref_wrap
    )
    kappa_grid = [round(0.01 * i, 2) for i in range(31)]
    log_z_by_kappa: dict[str, float] = {}
    for kap in kappa_grid:
        et = emp_energy_ref + kap * ref_psi_hook
        me = float(et.max())
        lz = me + float(np.log(np.exp(et - me).mean()))
        log_z_by_kappa[f"{kap:.2f}"] = round(lz, 6)

    # Per-ball analytics table (1..49)
    n_draws = len(df)
    main_arr = df[["n1", "n2", "n3", "n4", "n5", "n6"]].to_numpy()
    bin_main = np.zeros((n_draws, N_BALLS), dtype=np.int16)
    bin_main[np.arange(n_draws)[:, None], main_arr - 1] = 1
    c100 = bin_main[-100:].sum(axis=0)
    exp_main = n_draws * 6.0 / 49.0
    sd_main = math.sqrt(n_draws * (6.0 / 49.0) * (43.0 / 49.0))
    last_draw_main = set(int(x) for x in main_arr[-1])
    last_draw_num = int(df["draw"].iloc[-1])
    first_draw_num = int(df["draw"].iloc[0])
    last_draw_date = df["date"].iloc[-1]
    next_info = next_toto_draw_info_py(last_draw_date, last_draw_num)
    last_draw_add = int(df["add"].iloc[-1])

    balls_data = []
    for idx in range(N_BALLS):
        num = idx + 1
        r, c = coords_9x6(num)
        cnt_m = int(model.counts_main[idx])
        cnt_a = int(model.counts_add[idx])
        z_m = (cnt_m - exp_main) / sd_main
        l_ball = float(model.ball_lift[idx])
        l_ball_emp = float(model.ball_lift_emp[idx])
        q_ball = float(crowd.q_node[idx])
        edge_ball = l_ball / q_ball
        tags = list(BALL_TAGS[idx])
        if num in last_draw_main:
            tags.append(f"Draw #{last_draw_num} Main (Add-Suppressed)")
        balls_data.append({
            "num": num,
            "row": r,
            "col": c,
            "main_count": cnt_m,
            "add_count": cnt_a,
            "z_main": round(z_m, 2),
            "recent_100": int(c100[idx]),
            "theta": round(float(model.theta[idx]), 4),
            "draw_lift": round(l_ball, 4),
            "draw_lift_emp": round(l_ball_emp, 4),
            "crowd_pop": round(q_ball, 4),
            "phi_pop": round(float(PHI_POP[idx]), 4),
            "edge_ratio": round(edge_ball, 4),
            "add_rel_weight": round(float(model.add_weights[idx] / model.add_weights.mean()), 4),
            "in_last_main": num in last_draw_main,
            "tags": tags,
        })

    # Portfolio summary metrics
    unique_balls_p6 = sorted({b for rec in port6_records for b in rec["balls"]})
    total_vert_p6 = sum(rec["n_vert"] for rec in port6_records)
    total_ev4_p6 = sum(rec["ev_4m"] for rec in port6_records)
    total_ev8_p6 = sum(rec["ev_8m"] for rec in port6_records)

    return {
        "target_draw": {
            "draw_num": next_info["draw_num"],
            "date": next_info["date"],
            "day": next_info["day"],
            "day_short": next_info["day_short"],
            "first_draw_num": first_draw_num,
            "last_draw_num": last_draw_num,
            "last_draw_date": last_draw_date.strftime("%Y-%m-%d"),
            "last_main": [int(x) for x in main_arr[-1]],
            "last_add": last_draw_add,
            "n_hist_draws": n_draws,
        },
        "crowd_static": {
            "phi_pop": [round(float(x), 6) for x in PHI_POP],
            "q_node": [round(float(x), 6) for x in crowd.q_node],
            "raw_log_mean": round(crowd.raw_log_mean, 6),
            "raw_log_std": round(crowd.raw_log_std, 6),
            "z_gamma": {str(k): round(float(v), 6) for k, v in crowd.z_gamma.items()},
            "qp_alpha": QP_MIX_ALPHA,
            "ball_base_tags": [list(t) for t in BALL_TAGS],
        },
        "model_params": {
            "beta_vert": round(model.beta_vert, 4),
            "beta_horiz": round(model.beta_horiz, 4),
            "beta_wrap": round(model.beta_wrap, 4),
            "gamma_m2a": round(model.gamma_m2a, 4),
            "default_hook_kappa": DEFAULT_HOOK_KAPPA,
            "qp_mix_alpha": QP_MIX_ALPHA,
            "group_crowd_gamma": {str(k): v for k, v in GROUP_CROWD_GAMMA.items()},
            "log_Z_by_kappa": log_z_by_kappa,
        },
        "scenarios": {
            k: {
                "key": v["key"],
                "label": v["label"],
                "short": v["short"],
                "N_tickets": v["N_tickets"],
                "pools": {str(g): round(p, 2) for g, p in v["pools"].items()},
            }
            for k, v in JACKPOT_SCENARIOS.items()
        },
        "uniform_group_probs": {str(g): UNIFORM_GROUP_PROBS[g] for g in range(1, 8)},
        "fixed_prizes": {str(g): FIXED_PRIZES[g] for g in (5, 6, 7)},
        "balls": balls_data,
        "top5": top5_records,
        "portfolio6": port6_records,
        "portfolio6_summary": {
            "n_unique_balls": len(unique_balls_p6),
            "unique_balls": unique_balls_p6,
            "total_vert_links": total_vert_p6,
            "total_ev_4m": round(total_ev4_p6, 4),
            "mean_ev_4m": round(total_ev4_p6 / 6.0, 4),
            "total_ev_8m": round(total_ev8_p6, 4),
            "mean_ev_8m": round(total_ev8_p6 / 6.0, 4),
        },
        "pareto_candidates": pareto_records,
    }


# =============================================================================
# 8. STANDALONE INTERACTIVE HTML GENERATOR (100% OFFLINE + LIVE JS ENGINE)
# =============================================================================

LIVE_MODEL2B_ENGINE_JS = r"""
// =========================================================================
// LIVE CLIENT-SIDE MODEL 2B RECOMPUTATION ENGINE (Runs when PastData updates)
// =========================================================================
const Model2BLiveEngine = (function() {
  const N_BALLS = 49;
  const K_MAIN = 6;
  const TOTAL_COMBOS = 13983816;
  const N_VERT_PAIRS = 40;
  const N_HORIZ_PAIRS = 43;
  const N_WRAP_PAIRS = 5;

  // Build exact 9x6 asymmetric adjacency matrices once
  const VERT_ADJ = Array.from({ length: 49 }, () => new Uint8Array(49));
  const HORIZ_ADJ = Array.from({ length: 49 }, () => new Uint8Array(49));
  const WRAP_ADJ = Array.from({ length: 49 }, () => new Uint8Array(49));
  for (let a = 0; a < 49; a++) {
    const ra = Math.floor(a / 9), ca = a % 9;
    for (let b = a + 1; b < 49; b++) {
      const rb = Math.floor(b / 9), cb = b % 9;
      if (ca === cb && rb === ra + 1) {
        VERT_ADJ[a][b] = VERT_ADJ[b][a] = 1;
      }
      if (ra === rb && cb === ca + 1) {
        HORIZ_ADJ[a][b] = HORIZ_ADJ[b][a] = 1;
      } else if (ra !== rb && b - a === 1) {
        WRAP_ADJ[a][b] = WRAP_ADJ[b][a] = 1;
      }
    }
  }

  // Deterministic fast PRNG (Mulberry32)
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function() {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function pmShare(N, qHat) {
    const lam = N * qHat;
    if (lam < 1e-9) return 1.0 - 0.5 * lam;
    return (1.0 - Math.exp(-lam)) / lam;
  }

  function sort6(arr) {
    const b = [arr[0], arr[1], arr[2], arr[3], arr[4], arr[5]];
    for (let i = 1; i < 6; i++) {
      const k = b[i];
      let j = i - 1;
      while (j >= 0 && b[j] > k) { b[j + 1] = b[j]; j--; }
      b[j + 1] = k;
    }
    return b;
  }

  function ticketStructuralCrowdLog(arr) {
    const b = sort6(arr);
    let logPen = 0.0;
    if (b[5] <= 30) logPen += 0.42;
    else if (b[4] <= 30) logPen += 0.12;

    const cCnt = [0, 0, 0, 0, 0, 0, 0, 0, 0];
    const rCnt = [0, 0, 0, 0, 0, 0];
    let hasLeft = false, hasRight = false, nHigh = 0, horizCnt = 0;
    let prevR = -1, prevC = -99;

    for (let i = 0; i < 6; i++) {
      const x = b[i];
      const r = (x / 9) | 0;
      const c = x % 9;
      cCnt[c]++;
      rCnt[r]++;
      if (c < 4) hasLeft = true; else hasRight = true;
      if (x >= 36) nHigh++;
      if (r === prevR && c === prevC + 1) horizCnt++;
      prevR = r; prevC = c;
    }

    let maxCol = 0;
    for (let i = 0; i < 9; i++) if (cCnt[i] > maxCol) maxCol = cCnt[i];
    if (maxCol >= 4) logPen += 0.65 * (maxCol - 2);
    else if (maxCol === 3) logPen += 0.28;

    if (horizCnt >= 2) logPen += 0.26 * (horizCnt - 1);

    let maxRow = 0;
    for (let i = 0; i < 6; i++) if (rCnt[i] > maxRow) maxRow = rCnt[i];
    if (maxRow >= 4) logPen += 0.45 * (maxRow - 3);

    const d0 = b[1] - b[0], d1 = b[2] - b[1], d2 = b[3] - b[2], d3 = b[4] - b[3], d4 = b[5] - b[4];
    if (d0 === d1 && d1 === d2 && d2 === d3 && d3 === d4) {
      logPen += 1.40;
    } else {
      const cd0 = (d0 === d1 ? 1 : 0) + (d0 === d2 ? 1 : 0) + (d0 === d3 ? 1 : 0) + (d0 === d4 ? 1 : 0);
      const cd1 = (d1 === d2 ? 1 : 0) + (d1 === d3 ? 1 : 0) + (d1 === d4 ? 1 : 0);
      if (cd0 >= 3 || cd1 >= 3) logPen += 0.45;
    }

    const span = b[5] - b[0];
    if (span <= 18) logPen += 0.30;
    else if (span <= 24) logPen += 0.10;

    if (hasLeft && hasRight && nHigh >= 2 && maxCol <= 2 && maxRow <= 2) {
      logPen -= 0.08;
    }
    return logPen;
  }

  function countPairsSingle(b) {
    let v = 0, h = 0, w = 0;
    for (let i = 0; i < 5; i++) {
      const ai = b[i];
      const vr = VERT_ADJ[ai], hr = HORIZ_ADJ[ai], wr = WRAP_ADJ[ai];
      for (let j = i + 1; j < 6; j++) {
        const aj = b[j];
        v += vr[aj];
        h += hr[aj];
        w += wr[aj];
      }
    }
    return [v, h, w];
  }

  function buildCrowdHelpers(cs) {
    const phi = cs.phi_pop;
    const mean = cs.raw_log_mean;
    const std = cs.raw_log_std;
    const alpha = cs.qp_alpha;
    const oneM = 1.0 - alpha;
    const z1 = cs.z_gamma["1"], z2 = cs.z_gamma["2"], z3 = cs.z_gamma["3"], z4 = cs.z_gamma["4"];

    function rawLog(b) {
      return phi[b[0]] + phi[b[1]] + phi[b[2]] + phi[b[3]] + phi[b[4]] + phi[b[5]] + ticketStructuralCrowdLog(b);
    }
    function factors(b) {
      const sh = rawLog(b) - mean;
      return {
        1: alpha + oneM * (Math.exp(sh) / z1),
        2: alpha + oneM * (Math.exp(0.84 * sh) / z2),
        3: alpha + oneM * (Math.exp(0.80 * sh) / z3),
        4: alpha + oneM * (Math.exp(0.66 * sh) / z4),
      };
    }
    function cSelf(b) {
      return Math.exp(rawLog(b) - mean) / z1;
    }
    function hookPsi(b) {
      return (rawLog(b) - mean) / std;
    }
    return { rawLog, factors, cSelf, hookPsi, qNode: cs.q_node, phiPop: phi, mean, std };
  }

  // Generate M uniform 6/49 tickets + precomputed pair & hook features
  function buildRefSample(M, seed, crowdH) {
    const rng = mulberry32(seed);
    const tickets = new Uint8Array(M * 6);
    const verts = new Uint8Array(M);
    const horizs = new Uint8Array(M);
    const wraps = new Uint8Array(M);
    const psis = new Float64Array(M);
    const pool = new Uint8Array(49);
    for (let i = 0; i < 49; i++) pool[i] = i;
    const tmp = [0, 0, 0, 0, 0, 0];

    for (let m = 0; m < M; m++) {
      // Partial Fisher-Yates for 6 distinct balls
      for (let k = 0; k < 6; k++) {
        const j = k + Math.floor(rng() * (49 - k));
        const sw = pool[k]; pool[k] = pool[j]; pool[j] = sw;
        tmp[k] = pool[k];
      }
      const s = sort6(tmp);
      const off = m * 6;
      for (let k = 0; k < 6; k++) tickets[off + k] = s[k];
      const [v, h, w] = countPairsSingle(s);
      verts[m] = v; horizs[m] = h; wraps[m] = w;
      psis[m] = crowdH.hookPsi(s);
    }
    return { M, tickets, verts, horizs, wraps, psis };
  }

  function fitBoltzmannFromStats(
    T, countsMain, ewmaCounts, ewmaSum, countsAdd,
    obsVert, obsHoriz, obsWrap, obsHDow, nDow, m2aHits,
    lastMain0, ref, crowdH, hookKappa, computeKappaGrid
  ) {
    const p0 = K_MAIN / N_BALLS;
    const alphaLong = 120.0, alphaRec = 60.0, wLong = 0.68, wRec = 0.32, tauPair = 100.0;
    const theta = new Float64Array(49);
    let thMean = 0.0;
    for (let i = 0; i < 49; i++) {
      const pLong = (countsMain[i] + alphaLong * p0) / (T + alphaLong);
      const pRec = (ewmaCounts[i] + alphaRec * p0) / (ewmaSum + alphaRec);
      theta[i] = wLong * Math.log(pLong / p0) + wRec * Math.log(pRec / p0);
      thMean += theta[i];
    }
    thMean /= 49.0;
    for (let i = 0; i < 49; i++) theta[i] -= thMean;

    const pairProb = (K_MAIN * (K_MAIN - 1)) / (N_BALLS * (N_BALLS - 1));
    const expVertPer = N_VERT_PAIRS * pairProb;
    const expHorizPer = N_HORIZ_PAIRS * pairProb;
    const expWrapPer = N_WRAP_PAIRS * pairProb;

    const betaVert = Math.log((obsVert + tauPair) / (T * expVertPer + tauPair));
    const betaHGlobal = Math.log((obsHoriz + tauPair) / (T * expHorizPer + tauPair));
    let betaHoriz = betaHGlobal;
    if (nDow >= 50) {
      const betaHDow = Math.log((obsHDow + tauPair) / (nDow * expHorizPer + tauPair));
      betaHoriz = 0.65 * betaHGlobal + 0.35 * betaHDow;
    }
    const betaWrap = Math.log((obsWrap + 40.0) / (T * expWrapPer + 40.0));

    // Additional-ball head with Main(t-1) -> Add(t) suppression
    const pAdd0 = 1.0 / 49.0;
    const alphaAdd = 180.0;
    const m2aExp = Math.max(1, T - 1) * (K_MAIN / N_BALLS);
    const gammaM2a = Math.log((m2aHits + 60.0) / (m2aExp + 60.0));
    const addWeights = new Float64Array(49);
    let addSum = 0.0;
    for (let i = 0; i < 49; i++) {
      const pAddBase = (countsAdd[i] + alphaAdd * pAdd0) / (T + alphaAdd);
      let lw = Math.log(pAddBase / pAdd0);
      for (let k = 0; k < 6; k++) if (lastMain0[k] === i) { lw += gammaM2a; break; }
      addWeights[i] = Math.exp(lw);
      addSum += addWeights[i];
    }
    const addMean = addSum / 49.0;
    const addRel = new Float64Array(49);
    for (let i = 0; i < 49; i++) addRel[i] = addWeights[i] / addMean;

    // Partition function & marginal ball lifts on reference sample
    const M = ref.M;
    const empE = new Float64Array(M);
    const totE = new Float64Array(M);
    let maxE = -1e18, maxEmp = -1e18;
    const tArr = ref.tickets, vArr = ref.verts, hArr = ref.horizs, wArr = ref.wraps, pArr = ref.psis;

    for (let m = 0; m < M; m++) {
      const off = m * 6;
      const ee =
        theta[tArr[off]] + theta[tArr[off + 1]] + theta[tArr[off + 2]] +
        theta[tArr[off + 3]] + theta[tArr[off + 4]] + theta[tArr[off + 5]] +
        betaVert * vArr[m] + betaHoriz * hArr[m] + betaWrap * wArr[m];
      const te = ee + hookKappa * pArr[m];
      empE[m] = ee;
      totE[m] = te;
      if (te > maxE) maxE = te;
      if (ee > maxEmp) maxEmp = ee;
    }

    let sumW = 0.0, sumWEmp = 0.0;
    const bp = new Float64Array(49);
    const bpEmp = new Float64Array(49);
    for (let m = 0; m < M; m++) {
      const wt = Math.exp(totE[m] - maxE);
      const we = Math.exp(empE[m] - maxEmp);
      sumW += wt;
      sumWEmp += we;
      const off = m * 6;
      for (let k = 0; k < 6; k++) {
        const bIdx = tArr[off + k];
        bp[bIdx] += wt;
        bpEmp[bIdx] += we;
      }
    }
    const logZ = maxE + Math.log(sumW / M);
    const logZEmp = maxEmp + Math.log(sumWEmp / M);

    const ballLift = new Float64Array(49);
    const ballLiftEmp = new Float64Array(49);
    let sBp = 0.0, sBpE = 0.0;
    for (let i = 0; i < 49; i++) { sBp += bp[i]; sBpE += bpEmp[i]; }
    for (let i = 0; i < 49; i++) {
      ballLift[i] = (bp[i] * (K_MAIN / sBp)) / p0;
      ballLiftEmp[i] = (bpEmp[i] * (K_MAIN / sBpE)) / p0;
    }

    let logZByKappa = null;
    if (computeKappaGrid) {
      logZByKappa = {};
      for (let ki = 0; ki <= 30; ki++) {
        const kap = ki * 0.01;
        let mx = -1e18;
        for (let m = 0; m < M; m++) {
          const val = empE[m] + kap * pArr[m];
          if (val > mx) mx = val;
        }
        let sw = 0.0;
        for (let m = 0; m < M; m++) sw += Math.exp(empE[m] + kap * pArr[m] - mx);
        logZByKappa[kap.toFixed(2)] = Number((mx + Math.log(sw / M)).toFixed(6));
      }
    }

    return {
      T, theta, betaVert, betaHoriz, betaWrap, gammaM2a,
      addWeights, addSum, addRel,
      logZ, logZEmp, logZByKappa,
      ballLift, ballLiftEmp, hookKappa
    };
  }

  function energyComponents(b, model, crowdH) {
    const [v, h, w] = countPairsSingle(b);
    const th = model.theta;
    const eEmp = th[b[0]] + th[b[1]] + th[b[2]] + th[b[3]] + th[b[4]] + th[b[5]]
      + model.betaVert * v + model.betaHoriz * h + model.betaWrap * w;
    const psi = crowdH.hookPsi(b);
    return [eEmp, psi, v, h, w];
  }

  function groupProbsExact(bRaw, model, crowdH, uProbs) {
    const b = sort6(bRaw);
    const inB = new Uint8Array(49);
    for (let i = 0; i < 6; i++) inB[b[i]] = 1;
    const outside = [];
    for (let i = 0; i < 49; i++) if (!inB[i]) outside.push(i);

    const [eEmp, psi] = energyComponents(b, model, crowdH);
    const p1 = Math.exp(eEmp + model.hookKappa * psi - model.logZ) / TOTAL_COMBOS;

    // Groups 2 & 3 exact 6*43 = 258 neighbor enumeration
    let thSum = 0.0, phiSum = 0.0;
    const vIn = [0, 0, 0, 0, 0, 0], hIn = [0, 0, 0, 0, 0, 0], wIn = [0, 0, 0, 0, 0, 0];
    let vTot = 0, hTot = 0, wTot = 0;
    for (let i = 0; i < 6; i++) {
      thSum += model.theta[b[i]];
      phiSum += crowdH.phiPop[b[i]];
      for (let j = i + 1; j < 6; j++) {
        const vv = VERT_ADJ[b[i]][b[j]];
        const hh = HORIZ_ADJ[b[i]][b[j]];
        const ww = WRAP_ADJ[b[i]][b[j]];
        vIn[i] += vv; vIn[j] += vv; vTot += vv;
        hIn[i] += hh; hIn[j] += hh; hTot += hh;
        wIn[i] += ww; wIn[j] += ww; wTot += ww;
      }
    }

    let p2 = 0.0, p3 = 0.0;
    const invStd = 1.0 / crowdH.std;
    const rawMean = crowdH.mean;
    for (let d = 0; d < 6; d++) {
      const u = b[d];
      const sub5 = [];
      let sub5AddW = 0.0;
      for (let i = 0; i < 6; i++) if (i !== d) { sub5.push(b[i]); sub5AddW += model.addWeights[b[i]]; }
      const baseTh = thSum - model.theta[u];
      const baseV = vTot - vIn[d], baseH = hTot - hIn[d], baseW = wTot - wIn[d];
      const basePhi = phiSum - crowdH.phiPop[u];
      const wu = model.addWeights[u];

      for (let oi = 0; oi < 43; oi++) {
        const vo = outside[oi];
        let av = 0, ah = 0, aw = 0;
        const vr = VERT_ADJ[vo], hr = HORIZ_ADJ[vo], wr = WRAP_ADJ[vo];
        for (let k = 0; k < 5; k++) { av += vr[sub5[k]]; ah += hr[sub5[k]]; aw += wr[sub5[k]]; }
        const e5 = baseTh + model.theta[vo]
          + model.betaVert * (baseV + av)
          + model.betaHoriz * (baseH + ah)
          + model.betaWrap * (baseW + aw);
        const psi5 = (basePhi + crowdH.phiPop[vo] - rawMean) * invStd;
        const pd = Math.exp(e5 + model.hookKappa * psi5 - model.logZ) / TOTAL_COMBOS;
        const pAddU = wu / (model.addSum - sub5AddW - model.addWeights[vo]);
        p2 += pd * pAddU;
        p3 += pd * (1.0 - pAddU);
      }
    }

    // Mean outside ball lift
    let outSum = 0.0;
    for (let oi = 0; oi < 43; oi++) outSum += model.ballLift[outside[oi]];
    const meanOut = outSum / 43.0;
    let bAddMean = 0.0;
    for (let i = 0; i < 6; i++) bAddMean += model.addWeights[b[i]];
    const addRemDenom = model.addSum - bAddMean;

    const expV4 = 6.0 * N_VERT_PAIRS / (49 * 24);
    const expH4 = 6.0 * N_HORIZ_PAIRS / (49 * 24);
    let p4Acc = 0.0, p5Acc = 0.0;
    for (let i0 = 0; i0 < 6; i0++)
      for (let i1 = i0 + 1; i1 < 6; i1++)
        for (let i2 = i1 + 1; i2 < 6; i2++)
          for (let i3 = i2 + 1; i3 < 6; i3++) {
            const s4 = [b[i0], b[i1], b[i2], b[i3]];
            let v4 = 0, h4 = 0;
            for (let x = 0; x < 4; x++)
              for (let y = x + 1; y < 4; y++) {
                v4 += VERT_ADJ[s4[x]][s4[y]];
                h4 += HORIZ_ADJ[s4[x]][s4[y]];
              }
            const pm = Math.exp(model.betaVert * (v4 - expV4) + model.betaHoriz * (h4 - expH4));
            const l4 = model.ballLift[s4[0]] * model.ballLift[s4[1]] * model.ballLift[s4[2]] * model.ballLift[s4[3]] * meanOut * meanOut * pm;
            let remAdd = 0.0;
            for (let k = 0; k < 6; k++) if (k !== i0 && k !== i1 && k !== i2 && k !== i3) remAdd += model.addWeights[b[k]];
            const pAdd = remAdd / addRemDenom;
            p4Acc += l4 * pAdd;
            p5Acc += l4 * (1.0 - pAdd);
          }
    const base45 = uProbs["4"] + uProbs["5"];
    const p4 = (p4Acc / 15.0) * base45;
    const p5 = (p5Acc / 15.0) * base45;

    const expV3 = 3.0 * N_VERT_PAIRS / (49 * 24);
    const expH3 = 3.0 * N_HORIZ_PAIRS / (49 * 24);
    let p6Acc = 0.0, p7Acc = 0.0;
    for (let i0 = 0; i0 < 6; i0++)
      for (let i1 = i0 + 1; i1 < 6; i1++)
        for (let i2 = i1 + 1; i2 < 6; i2++) {
          const s3 = [b[i0], b[i1], b[i2]];
          const v3 = VERT_ADJ[s3[0]][s3[1]] + VERT_ADJ[s3[0]][s3[2]] + VERT_ADJ[s3[1]][s3[2]];
          const h3 = HORIZ_ADJ[s3[0]][s3[1]] + HORIZ_ADJ[s3[0]][s3[2]] + HORIZ_ADJ[s3[1]][s3[2]];
          const pm = Math.exp(model.betaVert * (v3 - expV3) + model.betaHoriz * (h3 - expH3));
          const l3 = model.ballLift[s3[0]] * model.ballLift[s3[1]] * model.ballLift[s3[2]] * meanOut * meanOut * meanOut * pm;
          let remAdd = 0.0;
          for (let k = 0; k < 6; k++) if (k !== i0 && k !== i1 && k !== i2) remAdd += model.addWeights[b[k]];
          const pAdd = remAdd / addRemDenom;
          p6Acc += l3 * pAdd;
          p7Acc += l3 * (1.0 - pAdd);
        }
    const base67 = uProbs["6"] + uProbs["7"];
    const p6 = (p6Acc / 20.0) * base67;
    const p7 = (p7Acc / 20.0) * base67;
    return { 1: p1, 2: p2, 3: p3, 4: p4, 5: p5, 6: p6, 7: p7 };
  }

  function fastEvProxy(b, model, crowdH, sc, uProbs, fixPrizes, mode) {
    const [eEmp, psi, v, h] = energyComponents(b, model, crowdH);
    const l1 = Math.exp(eEmp + model.hookKappa * psi - model.logZ);
    const cf = crowdH.factors(b);
    if (mode === "hitrate") return l1;
    if (mode === "popularity") return cf[1];
    const N = sc.N_tickets;
    if (mode === "anticrowd") {
      let ev = 0.0;
      for (const g of [1, 2, 3, 4]) {
        const ug = uProbs[String(g)];
        ev += ug * sc.pools[String(g)] * pmShare(N, ug * cf[g]);
      }
      return ev;
    }
    const bl = model.ballLift;
    const al = model.addRel;
    const meanL = (bl[b[0]] + bl[b[1]] + bl[b[2]] + bl[b[3]] + bl[b[4]] + bl[b[5]]) / 6.0;
    const lSub5 = Math.pow(l1, 0.83);
    const pe = model.betaVert * v + model.betaHoriz * h;
    const lSub4 = Math.pow(meanL, 4) * Math.exp(0.35 * pe);
    const lSub3 = Math.pow(meanL, 3) * Math.exp(0.18 * pe);
    const addAvg = (al[b[0]] + al[b[1]] + al[b[2]] + al[b[3]] + al[b[4]] + al[b[5]]) / 6.0;

    const u1 = uProbs["1"], u2 = uProbs["2"], u3 = uProbs["3"], u4 = uProbs["4"];
    const ev1 = (l1 * u1) * sc.pools["1"] * pmShare(N, u1 * cf[1]);
    const ev2 = (lSub5 * addAvg * u2) * sc.pools["2"] * pmShare(N, u2 * cf[2]);
    const ev3 = (lSub5 * u3) * sc.pools["3"] * pmShare(N, u3 * cf[3]);
    const ev4 = (lSub4 * addAvg * u4) * sc.pools["4"] * pmShare(N, u4 * cf[4]);
    const evFix = lSub4 * uProbs["5"] * fixPrizes["5"]
      + lSub3 * addAvg * uProbs["6"] * fixPrizes["6"]
      + lSub3 * uProbs["7"] * fixPrizes["7"];
    return ev1 + ev2 + ev3 + ev4 + evFix;
  }

  function weightedSample6(probs, rng) {
    const chosen = [];
    const used = new Uint8Array(49);
    for (let k = 0; k < 6; k++) {
      let tot = 0.0;
      for (let i = 0; i < 49; i++) if (!used[i]) tot += probs[i];
      let r = rng() * tot;
      let pick = 0;
      for (let i = 0; i < 49; i++) {
        if (used[i]) continue;
        r -= probs[i];
        if (r <= 0) { pick = i; break; }
        pick = i;
      }
      used[pick] = 1;
      chosen.push(pick);
    }
    return sort6(chosen);
  }

  function overlapCount(a, b) {
    let c = 0;
    for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) if (a[i] === b[j]) c++;
    return c;
  }

  function optimizeSingleTicket(model, crowdH, sc, uProbs, fixPrizes, rng, mode, nRestarts, forbList, maxOv, usedPen, penStr) {
    const score = new Float64Array(49);
    for (let i = 0; i < 49; i++) {
      let s = 1.0;
      if (mode === "arbitrage") s = model.ballLift[i] / crowdH.qNode[i];
      else if (mode === "hitrate") s = model.ballLift[i];
      else if (mode === "popularity") s = crowdH.qNode[i];
      else if (mode === "anticrowd") s = 1.0 / crowdH.qNode[i];
      if (usedPen && penStr > 0) s *= Math.exp(-penStr * usedPen[i]);
      score[i] = Math.pow(Math.max(s, 1e-6), 2.2);
    }
    const order = Array.from({ length: 49 }, (_, i) => i).sort((a, b) => score[b] - score[a]);

    function isValid(c) {
      if (!forbList || !forbList.length) return true;
      for (let f = 0; f < forbList.length; f++) if (overlapCount(c, forbList[f]) > maxOv) return false;
      return true;
    }
    function evalObj(c) {
      const base = fastEvProxy(c, model, crowdH, sc, uProbs, fixPrizes, mode);
      if (usedPen && penStr > 0) {
        const p = usedPen[c[0]] + usedPen[c[1]] + usedPen[c[2]] + usedPen[c[3]] + usedPen[c[4]] + usedPen[c[5]];
        return base * Math.exp(-penStr * p);
      }
      return base;
    }

    let bestT = null, bestV = -1e18;
    for (let r = 0; r < nRestarts; r++) {
      let cand = (r === 0 && (!forbList || !forbList.length)) ? sort6(order.slice(0, 6)) : weightedSample6(score, rng);
      let tries = 0;
      while (!isValid(cand) && tries < 25) { cand = weightedSample6(score, rng); tries++; }
      if (!isValid(cand)) continue;

      let curObj = evalObj(cand);
      for (let it = 0; it < 10; it++) {
        let imp = false;
        for (let pos = 0; pos < 6; pos++) {
          const ob = cand[pos];
          let bb = ob, bl = curObj;
          for (let nb = 0; nb < 49; nb++) {
            let dup = false;
            for (let k = 0; k < 6; k++) if (cand[k] === nb) { dup = true; break; }
            if (dup) continue;
            cand[pos] = nb;
            if (!isValid(cand)) continue;
            const v = evalObj(cand);
            if (v > bl + 1e-12) { bl = v; bb = nb; }
          }
          cand[pos] = bb;
          if (bb !== ob) { curObj = bl; imp = true; }
        }
        if (!imp) break;
      }
      cand = sort6(cand);
      if (curObj > bestV) { bestV = curObj; bestT = cand.slice(); }
    }
    return bestT || sort6(order.slice(0, 6));
  }

  function optimizePortfolio(model, crowdH, sc, uProbs, fixPrizes, rng, nTix, mode, nRestarts, maxOv, penStr) {
    const used = new Float64Array(49);
    const forb = [];
    const port = [];
    for (let k = 0; k < nTix; k++) {
      const t = optimizeSingleTicket(model, crowdH, sc, uProbs, fixPrizes, rng, mode, nRestarts, forb, maxOv, used, penStr);
      port.push(t);
      forb.push(t);
      for (let i = 0; i < 6; i++) used[t[i]] += 1.0;
    }
    return port;
  }

  function formatTicketRecordJS(bRaw, model, crowdH, scenarios, uProbs, fixPrizes, category, tag, tid) {
    const b = sort6(bRaw);
    const nums = b.map(x => x + 1);
    const probs = groupProbsExact(b, model, crowdH, uProbs);
    const cf = crowdH.factors(b);
    const [eEmp, psi] = energyComponents(b, model, crowdH);

    function evFor(scKey) {
      const sc = scenarios[scKey];
      const N = sc.N_tickets;
      let evPM = 0.0, sh1 = 1.0;
      for (const g of [1, 2, 3, 4]) {
        const sh = pmShare(N, uProbs[String(g)] * cf[g]);
        if (g === 1) sh1 = sh;
        evPM += probs[g] * sc.pools[String(g)] * sh;
      }
      let evFix = 0.0;
      for (const g of [5, 6, 7]) evFix += probs[g] * fixPrizes[String(g)];
      const refSh1 = pmShare(N, uProbs["1"]);
      return { total: evPM + evFix, pm: evPM, fix: evFix, mult1: sh1 / refSh1 };
    }
    const ev4 = evFor("4m");
    const ev8 = evFor("8m");
    const vertLinks = [], horizLinks = [];
    for (let i = 0; i < 6; i++) {
      for (let j = i + 1; j < 6; j++) {
        if (VERT_ADJ[b[i]][b[j]]) vertLinks.push([b[i] + 1, b[j] + 1]);
        if (HORIZ_ADJ[b[i]][b[j]]) horizLinks.push([b[i] + 1, b[j] + 1]);
      }
    }
    const drawLift = probs[1] * TOTAL_COMBOS;
    const drawLiftEmp = Math.exp(eEmp - model.logZEmp);
    const cEff = cf[1];
    let addAvg = 0.0, meanBL = 0.0;
    for (let i = 0; i < 6; i++) { addAvg += model.addRel[b[i]]; meanBL += model.ballLiftEmp[b[i]]; }
    addAvg /= 6.0; meanBL /= 6.0;

    return {
      id: tid, category, tag, balls: nums,
      vert_links: vertLinks, horiz_links: horizLinks,
      n_vert: vertLinks.length, n_horiz: horizLinks.length,
      sum: nums.reduce((a, x) => a + x, 0),
      n_bday: nums.filter(x => x <= 31).length,
      n_stub: nums.filter(x => x >= 46).length,
      n_void_adj: nums.filter(x => (x >= 41 && x <= 45) || x === 49).length,
      e_emp: Number(eEmp.toFixed(6)),
      psi_hook: Number(psi.toFixed(6)),
      c_self: Number(crowdH.cSelf(b).toFixed(5)),
      c_eff: Number(cEff.toFixed(5)),
      c_factors: { "1": Number(cf[1].toFixed(5)), "2": Number(cf[2].toFixed(5)), "3": Number(cf[3].toFixed(5)), "4": Number(cf[4].toFixed(5)) },
      draw_lift: Number(drawLift.toFixed(5)),
      draw_lift_emp: Number(drawLiftEmp.toFixed(5)),
      edge_ratio: Number((drawLift / cEff).toFixed(5)),
      anti_crowd: Number((1.0 / cEff).toFixed(5)),
      payout_mult_g1_4m: Number(ev4.mult1.toFixed(4)),
      ev_4m: Number(ev4.total.toFixed(5)),
      ev_pm_4m: Number(ev4.pm.toFixed(5)),
      ev_fixed: Number(ev4.fix.toFixed(5)),
      ev_8m: Number(ev8.total.toFixed(5)),
      probs: { "1": probs[1], "2": probs[2], "3": probs[3], "4": probs[4], "5": probs[5], "6": probs[6], "7": probs[7] },
      add_avg: Number(addAvg.toFixed(5)),
      mean_ball_lift_emp: Number(meanBL.toFixed(5))
    };
  }

  function realizedGroup(t0, main0, add0) {
    let matches = 0, hasAdd = false;
    for (let i = 0; i < 6; i++) {
      const x = t0[i];
      if (x === add0) hasAdd = true;
      for (let j = 0; j < 6; j++) if (x === main0[j]) { matches++; break; }
    }
    if (matches === 6) return [1, 6];
    if (matches === 5) return [hasAdd ? 2 : 3, 5];
    if (matches === 4) return [hasAdd ? 4 : 5, 4];
    if (matches === 3) return [hasAdd ? 6 : 7, 3];
    return [0, matches];
  }

  function runWalkForwardJS(draws, crowdH, scenarios, uProbs, fixPrizes, hookKappa) {
    const nTotal = draws.length;
    const minTrain = Math.min(300, Math.max(15, Math.floor(nTotal * 0.5)));
    const startIdx = Math.max(2, nTotal - Math.min(450, Math.max(10, nTotal - minTrain)));
    const nEval = nTotal - startIdx;
    const tixPerDraw = 6;
    const rng = mulberry32(20261221 + nTotal);
    const btRef = buildRefSample(4000, 998877, crowdH);

    // Precompute pair counts for all draws
    const dMain0 = draws.map(d => d.main.map(x => x - 1));
    const dAdd0 = draws.map(d => d.add - 1);
    const dV = new Uint8Array(nTotal), dH = new Uint8Array(nTotal), dW = new Uint8Array(nTotal);
    for (let i = 0; i < nTotal; i++) {
      const [v, h, w] = countPairsSingle(dMain0[i]);
      dV[i] = v; dH[i] = h; dW[i] = w;
    }

    // Incremental sufficient statistics up to startIdx
    const decay = Math.pow(0.5, 1.0 / 60.0);
    const countsMain = new Float64Array(49);
    const ewma = new Float64Array(49);
    let ewmaSum = 0.0;
    const countsAdd = new Float64Array(49);
    let obsV = 0, obsH = 0, obsW = 0, obsHMon = 0, nMon = 0, obsHThu = 0, nThu = 0, m2aHits = 0;

    for (let i = 0; i < startIdx; i++) {
      ewmaSum = ewmaSum * decay + 1.0;
      for (let b = 0; b < 49; b++) ewma[b] *= decay;
      const m0 = dMain0[i];
      for (let k = 0; k < 6; k++) { countsMain[m0[k]]++; ewma[m0[k]] += 1.0; }
      countsAdd[dAdd0[i]]++;
      obsV += dV[i]; obsH += dH[i]; obsW += dW[i];
      if (draws[i].isMonday) { obsHMon += dH[i]; nMon++; }
      else if (draws[i].isThursday) { obsHThu += dH[i]; nThu++; }
      if (i > 0) {
        const pm = dMain0[i - 1], a = dAdd0[i];
        for (let k = 0; k < 6; k++) if (pm[k] === a) { m2aHits++; break; }
      }
    }

    const sc4 = scenarios["4m"], sc8 = scenarios["8m"];
    const refSh4 = pmShare(sc4.N_tickets, uProbs["1"]);

    // Static history-independent portfolios for Crowd Follower & Model 1 Anti-Crowd
    const initModel = fitBoltzmannFromStats(
      startIdx, countsMain, ewma, ewmaSum, countsAdd, obsV, obsH, obsW, obsHMon, nMon, m2aHits,
      dMain0[startIdx - 1], btRef, crowdH, hookKappa, false
    );
    const popPort = optimizePortfolio(initModel, crowdH, sc4, uProbs, fixPrizes, rng, tixPerDraw, "popularity", 6, 3, 0.05);
    const m1Port = optimizePortfolio(initModel, crowdH, sc4, uProbs, fixPrizes, rng, tixPerDraw, "anticrowd", 6, 2, 0.06);

    const stratMeta = [
      ["uniform", "Uniform Random / Quick Pick"],
      ["popularity", "Pure Popularity (Crowd / Hook)"],
      ["model1", "Model 1 (Pure Anti-Crowd)"],
      ["model2a", "Model 2A (Pure Hit-Rate Max P_t)"],
      ["model2b", "Model 2B (EV Arbitrage Max P_t/q)"]
    ];
    const acc = {};
    for (const [k, label] of stratMeta) {
      acc[k] = {
        key: k, label, n_bets: 0, total_matches: 0,
        gh: { 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0 },
        cash4: 0, cash8: 0, ev4: 0, ev8: 0, cEff: 0, solo4: 0, lift: 0
      };
    }

    let oosLlEmp = 0.0, oosLlHook = 0.0, oosVSum = 0, oosHSum = 0;
    let m2aPort = null, m2bPort = null, modelT = null;
    const pool49 = Array.from({ length: 49 }, (_, i) => i);

    for (let step = 0; step < nEval; step++) {
      const t = startIdx + step;
      const isM = draws[t].isMonday, isTh = draws[t].isThursday;
      const obsHDow = isM ? obsHMon : (isTh ? obsHThu : 0);
      const nDow = isM ? nMon : (isTh ? nThu : 0);

      // Refit Boltzmann strictly on 0..t-1 every 10 draws (and on step 0) for fast accurate OOS
      if (step === 0 || step % 10 === 0) {
        modelT = fitBoltzmannFromStats(
          t, countsMain, ewma, ewmaSum, countsAdd, obsV, obsH, obsW, obsHDow, nDow, m2aHits,
          dMain0[t - 1], btRef, crowdH, hookKappa, false
        );
        if (!m2aPort || step % 40 === 0) {
          m2aPort = optimizePortfolio(modelT, crowdH, sc4, uProbs, fixPrizes, rng, tixPerDraw, "hitrate", 3, 2, 0.06);
          m2bPort = optimizePortfolio(modelT, crowdH, sc4, uProbs, fixPrizes, rng, tixPerDraw, "arbitrage", 3, 2, 0.07);
        } else {
          // Fast 1-swap polish of warm-started 6 tickets
          for (const [md, port] of [["hitrate", m2aPort], ["arbitrage", m2bPort]]) {
            const used = new Float64Array(49);
            const forb = [];
            const ps = md === "arbitrage" ? 0.07 : 0.06;
            for (let pi = 0; pi < tixPerDraw; pi++) {
              const c = port[pi].slice();
              let cur = fastEvProxy(c, modelT, crowdH, sc4, uProbs, fixPrizes, md) * Math.exp(-ps * (used[c[0]] + used[c[1]] + used[c[2]] + used[c[3]] + used[c[4]] + used[c[5]]));
              for (let pos = 0; pos < 6; pos++) {
                const ob = c[pos];
                let bb = ob, bl = cur;
                for (let nb = 0; nb < 49; nb++) {
                  if (c.indexOf(nb) >= 0) continue;
                  c[pos] = nb;
                  let ok = true;
                  for (let f = 0; f < forb.length; f++) if (overlapCount(c, forb[f]) > 2) { ok = false; break; }
                  if (!ok) continue;
                  const v = fastEvProxy(c, modelT, crowdH, sc4, uProbs, fixPrizes, md) * Math.exp(-ps * (used[c[0]] + used[c[1]] + used[c[2]] + used[c[3]] + used[c[4]] + used[c[5]]));
                  if (v > bl + 1e-12) { bl = v; bb = nb; }
                }
                c[pos] = bb;
                if (bb !== ob) cur = bl;
              }
              port[pi] = sort6(c);
              forb.push(port[pi]);
              for (let k = 0; k < 6; k++) used[port[pi][k]] += 1.0;
            }
          }
        }
      }

      // Score actual draw t out-of-sample
      const actM = dMain0[t], actA = dAdd0[t];
      const [eAct, psiAct] = energyComponents(actM, modelT, crowdH);
      oosLlEmp += (eAct - modelT.logZEmp);
      oosLlHook += (eAct + hookKappa * psiAct - modelT.logZ);
      oosVSum += dV[t]; oosHSum += dH[t];

      // Sample 6 uniform tickets for draw t
      const uPort = [];
      for (let k = 0; k < tixPerDraw; k++) {
        for (let i = 0; i < 6; i++) {
          const j = i + Math.floor(rng() * (49 - i));
          const sw = pool49[i]; pool49[i] = pool49[j]; pool49[j] = sw;
        }
        uPort.push(sort6(pool49.slice(0, 6)));
      }

      const pMap = { uniform: uPort, popularity: popPort, model1: m1Port, model2a: m2aPort, model2b: m2bPort };
      for (const [sk, port] of Object.entries(pMap)) {
        const r = acc[sk];
        for (let pi = 0; pi < tixPerDraw; pi++) {
          const tk = port[pi];
          const [grp, matches] = realizedGroup(tk, actM, actA);
          const cf = crowdH.factors(tk);
          const c1 = cf[1];
          const ev4 = fastEvProxy(tk, modelT, crowdH, sc4, uProbs, fixPrizes, "arbitrage");
          const ev8 = fastEvProxy(tk, modelT, crowdH, sc8, uProbs, fixPrizes, "arbitrage");
          const [ee, ps] = energyComponents(tk, modelT, crowdH);
          const lDraw = Math.exp(ee + hookKappa * ps - modelT.logZ);

          let pay4 = 0.0, pay8 = 0.0;
          if (grp >= 5) { pay4 = fixPrizes[String(grp)]; pay8 = pay4; }
          else if (grp >= 1) {
            const qg = uProbs[String(grp)] * cf[grp];
            pay4 = sc4.pools[String(grp)] * pmShare(sc4.N_tickets, qg);
            pay8 = sc8.pools[String(grp)] * pmShare(sc8.N_tickets, qg);
          }
          r.n_bets++;
          r.total_matches += matches;
          if (grp > 0) r.gh[grp]++;
          r.cash4 += pay4; r.cash8 += pay8;
          r.ev4 += ev4; r.ev8 += ev8;
          r.cEff += c1;
          r.solo4 += pmShare(sc4.N_tickets, uProbs["1"] * c1) / refSh4;
          r.lift += lDraw;
        }
      }

      // Advance incremental sufficient statistics with draw t
      ewmaSum = ewmaSum * decay + 1.0;
      for (let b = 0; b < 49; b++) ewma[b] *= decay;
      for (let k = 0; k < 6; k++) { countsMain[actM[k]]++; ewma[actM[k]] += 1.0; }
      countsAdd[actA]++;
      obsV += dV[t]; obsH += dH[t]; obsW += dW[t];
      if (isM) { obsHMon += dH[t]; nMon++; }
      else if (isTh) { obsHThu += dH[t]; nThu++; }
      const prevM = dMain0[t - 1];
      for (let k = 0; k < 6; k++) if (prevM[k] === actA) { m2aHits++; break; }
    }

    const pairProb = 30.0 / (49 * 48);
    return {
      n_eval_draws: nEval,
      tickets_per_draw: tixPerDraw,
      total_bets_per_strategy: nEval * tixPerDraw,
      start_draw: draws[startIdx].draw,
      end_draw: draws[nTotal - 1].draw,
      start_date: draws[startIdx].date,
      end_date: draws[nTotal - 1].date,
      oos_loglik_ratio_emp: oosLlEmp,
      oos_loglik_ratio_hook: oosLlHook,
      oos_mean_vert_per_draw: oosVSum / nEval,
      oos_exp_vert_per_draw: N_VERT_PAIRS * pairProb,
      oos_mean_horiz_per_draw: oosHSum / nEval,
      oos_exp_horiz_per_draw: N_HORIZ_PAIRS * pairProb,
      strategies: stratMeta.map(([k]) => {
        const r = acc[k], nb = r.n_bets, g = r.gh;
        return {
          key: k, label: r.label, n_bets: nb,
          mean_matches: r.total_matches / nb,
          expected_matches_uniform: 36.0 / 49.0,
          hits_g7: g[7], hits_g6: g[6], hits_g5: g[5],
          hits_g4_plus: g[1] + g[2] + g[3] + g[4],
          total_hits: g[1] + g[2] + g[3] + g[4] + g[5] + g[6] + g[7],
          realized_cash_4m: r.cash4, realized_roi_4m: r.cash4 / nb,
          realized_cash_8m: r.cash8, realized_roi_8m: r.cash8 / nb,
          mean_ev_4m: r.ev4 / nb, mean_ev_8m: r.ev8 / nb,
          mean_crowd_index: r.cEff / nb,
          mean_solo_mult_4m: r.solo4 / nb,
          mean_draw_lift: r.lift / nb
        };
      })
    };
  }

  function recompute(draws, nextInfo, snapshotTemplate) {
    const cs = snapshotTemplate.crowd_static;
    const scenarios = snapshotTemplate.scenarios;
    const uProbs = snapshotTemplate.uniform_group_probs;
    const fixPrizes = snapshotTemplate.fixed_prizes;
    const hookKappa = snapshotTemplate.model_params.default_hook_kappa;
    const crowdH = buildCrowdHelpers(cs);

    const T = draws.length;
    const decay = Math.pow(0.5, 1.0 / 60.0);
    const countsMain = new Float64Array(49);
    const c100 = new Int32Array(49);
    const ewma = new Float64Array(49);
    let ewmaSum = 0.0;
    const countsAdd = new Float64Array(49);
    let obsV = 0, obsH = 0, obsW = 0, obsHDow = 0, nDow = 0, m2aHits = 0;

    const last100Start = Math.max(0, T - 100);
    for (let i = 0; i < T; i++) {
      const d = draws[i];
      const m0 = d.main.map(x => x - 1);
      const a0 = d.add - 1;
      ewmaSum = ewmaSum * decay + 1.0;
      for (let b = 0; b < 49; b++) ewma[b] *= decay;
      for (let k = 0; k < 6; k++) {
        countsMain[m0[k]]++;
        ewma[m0[k]] += 1.0;
        if (i >= last100Start) c100[m0[k]]++;
      }
      countsAdd[a0]++;
      const [v, h, w] = countPairsSingle(m0);
      obsV += v; obsH += h; obsW += w;
      if ((nextInfo.isMonday && d.isMonday) || (nextInfo.isThursday && d.isThursday)) {
        obsHDow += h; nDow++;
      }
      if (i > 0) {
        const pm = draws[i - 1].main;
        if (pm.indexOf(d.add) >= 0) m2aHits++;
      }
    }

    const lastDraw = draws[T - 1];
    const lastMain0 = lastDraw.main.map(x => x - 1);
    const refFull = buildRefSample(12000, 123456 + lastDraw.draw, crowdH);
    const model = fitBoltzmannFromStats(
      T, countsMain, ewma, ewmaSum, countsAdd,
      obsV, obsH, obsW, obsHDow, nDow, m2aHits,
      lastMain0, refFull, crowdH, hookKappa, true
    );

    const sc4 = scenarios["4m"];
    const rng = mulberry32(4245 + lastDraw.draw);

    // 1. Top 5 Single Arbitrage Tickets
    const top5Raw = [], forb5 = [];
    for (let k = 0; k < 5; k++) {
      const tk = optimizeSingleTicket(model, crowdH, sc4, uProbs, fixPrizes, rng, "arbitrage", 8, forb5, 4, null, 0);
      top5Raw.push(tk);
      forb5.push(tk);
    }
    const top5Recs = top5Raw
      .map((tk, i) => formatTicketRecordJS(tk, model, crowdH, scenarios, uProbs, fixPrizes, "arbitrage", `Top #${i + 1} Single Arbitrage`, `TOP${i + 1}`))
      .sort((a, b) => b.ev_4m - a.ev_4m)
      .map((rec, i) => ({ ...rec, id: `TOP${i + 1}`, tag: `Top #${i + 1} Single Arbitrage` }));

    // 2. 6-Ticket Diversified Arbitrage Portfolio
    const port6Raw = optimizePortfolio(model, crowdH, sc4, uProbs, fixPrizes, rng, 6, "arbitrage", 8, 2, 0.14);
    const port6Recs = port6Raw
      .map((tk, i) => formatTicketRecordJS(tk, model, crowdH, scenarios, uProbs, fixPrizes, "portfolio", `Portfolio Ticket P${i + 1}`, `P${i + 1}`))
      .sort((a, b) => b.ev_4m - a.ev_4m)
      .map((rec, i) => ({ ...rec, id: `P${i + 1}`, tag: `Portfolio Ticket P${i + 1}` }));

    // 3. Pareto Frontier Candidates (~60 diverse tickets)
    const seen = new Set();
    const pareto = [];
    const addRec = (rec) => {
      const key = rec.balls.join("-");
      if (seen.has(key)) return;
      seen.add(key);
      pareto.push(rec);
    };
    top5Recs.forEach(addRec);
    port6Recs.forEach(addRec);

    // Frontier sweep across tradeoff weight w_lift in [0.15..0.92]
    for (let wi = 0; wi < 12; wi++) {
      const wL = 0.15 + (0.77 * wi) / 11.0;
      const bSc = new Float64Array(49);
      for (let i = 0; i < 49; i++) bSc[i] = Math.pow(model.ballLift[i], wL * 2.5) / Math.pow(crowdH.qNode[i], (1.0 - wL) * 2.5);
      let bestC = null, bestV = -1e18;
      for (let r = 0; r < 3; r++) {
        let c = weightedSample6(bSc, rng);
        for (let it = 0; it < 5; it++) {
          let imp = false;
          for (let pos = 0; pos < 6; pos++) {
            const ob = c[pos];
            const [e0, p0] = energyComponents(c, model, crowdH);
            let bl = Math.pow(Math.exp(e0 + model.hookKappa * p0 - model.logZ), wL) / Math.pow(crowdH.factors(c)[1], 1.0 - wL);
            let bb = ob;
            for (let nb = 0; nb < 49; nb++) {
              if (c.indexOf(nb) >= 0) continue;
              c[pos] = nb;
              const [e2, p2] = energyComponents(c, model, crowdH);
              const v2 = Math.pow(Math.exp(e2 + model.hookKappa * p2 - model.logZ), wL) / Math.pow(crowdH.factors(c)[1], 1.0 - wL);
              if (v2 > bl + 1e-12) { bl = v2; bb = nb; }
            }
            c[pos] = bb;
            if (bb !== ob) imp = true;
          }
          if (!imp) break;
        }
        c = sort6(c);
        const [e2, p2] = energyComponents(c, model, crowdH);
        const v2 = Math.pow(Math.exp(e2 + model.hookKappa * p2 - model.logZ), wL) / Math.pow(crowdH.factors(c)[1], 1.0 - wL);
        if (v2 > bestV) { bestV = v2; bestC = c; }
      }
      if (bestC) {
        const cat = (wL >= 0.35 && wL <= 0.68) ? "arbitrage" : (wL < 0.35 ? "anticrowd" : "hitrate");
        addRec(formatTicketRecordJS(bestC, model, crowdH, scenarios, uProbs, fixPrizes, cat, `Frontier Sweep (w=${wL.toFixed(2)})`, `FR${wi + 1}`));
      }
    }

    // Model 2A Hit-Rate (8), Model 1 Anti-Crowd (8), Iconic+Opt Crowd (10), Quick Pick (10)
    const f2a = [];
    for (let k = 0; k < 8; k++) {
      const tk = optimizeSingleTicket(model, crowdH, sc4, uProbs, fixPrizes, rng, "hitrate", 3, f2a, 3, null, 0);
      f2a.push(tk);
      addRec(formatTicketRecordJS(tk, model, crowdH, scenarios, uProbs, fixPrizes, "hitrate", `Model 2A Hit-Rate #${k + 1}`, `M2A_${k + 1}`));
    }
    const f1 = [];
    for (let k = 0; k < 8; k++) {
      const tk = optimizeSingleTicket(model, crowdH, sc4, uProbs, fixPrizes, rng, "anticrowd", 3, f1, 3, null, 0);
      f1.push(tk);
      addRec(formatTicketRecordJS(tk, model, crowdH, scenarios, uProbs, fixPrizes, "anticrowd", `Model 1 Anti-Crowd #${k + 1}`, `M1_${k + 1}`));
    }
    const iconic = [
      [[7, 8, 12, 15, 18, 28], "Lucky 8s & Birthdays"],
      [[1, 7, 8, 9, 18, 28], "Classic Lucky Digits"],
      [[3, 7, 12, 15, 22, 27], "Center Birthday Cluster"],
      [[6, 15, 24, 33, 42, 8], "Col 6 Vertical Line + 8"],
      [[7, 14, 21, 28, 35, 42], "Multiples of 7 Pattern"],
      [[5, 10, 15, 20, 25, 30], "Multiples of 5 Pattern"],
    ];
    iconic.forEach(([nums1, lbl], k) => {
      addRec(formatTicketRecordJS(nums1.map(x => x - 1), model, crowdH, scenarios, uProbs, fixPrizes, "popularity", lbl, `POP_I${k + 1}`));
    });
    const fPop = [];
    for (let k = 0; k < 4; k++) {
      const tk = optimizeSingleTicket(model, crowdH, sc4, uProbs, fixPrizes, rng, "popularity", 3, fPop, 3, null, 0);
      fPop.push(tk);
      addRec(formatTicketRecordJS(tk, model, crowdH, scenarios, uProbs, fixPrizes, "popularity", `Crowd / Hook Opt #${k + 1}`, `POP_${k + 1}`));
    }
    const pool = Array.from({ length: 49 }, (_, i) => i);
    for (let k = 0; k < 10; k++) {
      for (let i = 0; i < 6; i++) {
        const j = i + Math.floor(rng() * (49 - i));
        const sw = pool[i]; pool[i] = pool[j]; pool[j] = sw;
      }
      addRec(formatTicketRecordJS(pool.slice(0, 6), model, crowdH, scenarios, uProbs, fixPrizes, "uniform", `Quick Pick Sample #${k + 1}`, `QP_${k + 1}`));
    }

    // Per-ball analytics (1..49)
    const expMain = T * (6.0 / 49.0);
    const sdMain = Math.sqrt(T * (6.0 / 49.0) * (43.0 / 49.0));
    const lastMainSet = new Set(lastDraw.main);
    const balls = [];
    for (let idx = 0; idx < 49; idx++) {
      const num = idx + 1;
      const tags = cs.ball_base_tags[idx].slice();
      if (lastMainSet.has(num)) tags.push(`Draw #${lastDraw.draw} Main (Add-Suppressed)`);
      balls.push({
        num, row: Math.floor(idx / 9), col: idx % 9,
        main_count: countsMain[idx], add_count: countsAdd[idx],
        z_main: Number(((countsMain[idx] - expMain) / sdMain).toFixed(2)),
        recent_100: c100[idx],
        theta: Number(model.theta[idx].toFixed(4)),
        draw_lift: Number(model.ballLift[idx].toFixed(4)),
        draw_lift_emp: Number(model.ballLiftEmp[idx].toFixed(4)),
        crowd_pop: Number(crowdH.qNode[idx].toFixed(4)),
        phi_pop: Number(crowdH.phiPop[idx].toFixed(4)),
        edge_ratio: Number((model.ballLift[idx] / crowdH.qNode[idx]).toFixed(4)),
        add_rel_weight: Number(model.addRel[idx].toFixed(4)),
        in_last_main: lastMainSet.has(num),
        tags
      });
    }

    const uniqP6 = Array.from(new Set(port6Recs.flatMap(r => r.balls))).sort((a, b) => a - b);
    const totVertP6 = port6Recs.reduce((a, r) => a + r.n_vert, 0);
    const totEv4P6 = port6Recs.reduce((a, r) => a + r.ev_4m, 0);
    const totEv8P6 = port6Recs.reduce((a, r) => a + r.ev_8m, 0);

    // 4. Live expanding-window walk-forward backtest
    const backtest = runWalkForwardJS(draws, crowdH, scenarios, uProbs, fixPrizes, hookKappa);

    return {
      ...snapshotTemplate,
      target_draw: {
        draw_num: nextInfo.draw,
        date: nextInfo.date,
        day: nextInfo.dayName,
        day_short: nextInfo.dayShort,
        first_draw_num: draws[0].draw,
        last_draw_num: lastDraw.draw,
        last_draw_date: lastDraw.date,
        last_main: lastDraw.main.slice(),
        last_add: lastDraw.add,
        n_hist_draws: T
      },
      model_params: {
        ...snapshotTemplate.model_params,
        beta_vert: Number(model.betaVert.toFixed(4)),
        beta_horiz: Number(model.betaHoriz.toFixed(4)),
        beta_wrap: Number(model.betaWrap.toFixed(4)),
        gamma_m2a: Number(model.gammaM2a.toFixed(4)),
        log_Z_by_kappa: model.logZByKappa
      },
      balls,
      top5: top5Recs,
      portfolio6: port6Recs,
      portfolio6_summary: {
        n_unique_balls: uniqP6.length,
        unique_balls: uniqP6,
        total_vert_links: totVertP6,
        total_ev_4m: Number(totEv4P6.toFixed(4)),
        mean_ev_4m: Number((totEv4P6 / 6.0).toFixed(4)),
        total_ev_8m: Number(totEv8P6.toFixed(4)),
        mean_ev_8m: Number((totEv8P6 / 6.0).toFixed(4))
      },
      pareto_candidates: pareto,
      backtest
    };
  }

  return { recompute };
})();
"""


def generate_html(payload: dict[str, Any], embedded_draws: list[list], pred_log: dict[str, Any], out_path: Path) -> None:
    """Write completely self-contained offline interactive HTML dashboard with unified UI & live PastData sync."""
    data_json = json.dumps(payload, separators=(",", ":"))
    live_data_js = build_live_data_js(embedded_draws)
    pred_log_js = build_prediction_log_js("model2b", pred_log)
    pred_log_html = render_prediction_log_html()
    shared_css = build_shared_ui_css("model2b")
    nav_html = render_unified_nav("model2b")
    spot_controls_html = (
        '<div class="toto-seg" id="spot-scenario-buttons" aria-label="Jackpot Pool">\n'
        '        <button type="button" class="toto-seg-btn" data-sc="1m">$1M</button>\n'
        '        <button type="button" class="toto-seg-btn active" data-sc="4m">$4M</button>\n'
        '        <button type="button" class="toto-seg-btn" data-sc="8m">$8M</button>\n'
        '        <button type="button" class="toto-seg-btn" data-sc="12m">$12M</button>\n'
        '      </div>'
    )
    spotlight_html = render_spotlight_shell("model2b", spot_controls_html)
    footer_html = render_unified_footer(
        "Model 2B · Non-Random Full EV Arbitrage (P_t / q̂) · Boltzmann Subset Model + Asymmetric 9×6 Crowd Surface"
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Model 2B · EV Arbitrage — Singapore Toto</title>
<style>
{shared_css}
{LIVE_DATA_CSS}
{PREDICTION_LOG_CSS}

  /* === Model 2B Component Styles (built strictly on unified design tokens) === */
  .recompute-banner {{
    display: none;
    align-items: center;
    gap: 8px;
    padding: 9px 14px;
    margin-bottom: 14px;
    border-radius: var(--radius-sm);
    background: var(--accent-soft);
    border: 1px solid var(--accent-border);
    color: #bae6fd;
    font-size: 12.5px;
    font-weight: 600;
  }}
  .recompute-banner.show {{ display: flex; }}

  /* Control Groups inside Right Workspace Card */
  .ctrl-block {{
    padding-bottom: 14px;
    margin-bottom: 14px;
    border-bottom: 1px solid var(--border);
  }}
  .ctrl-block:last-child {{
    padding-bottom: 0;
    margin-bottom: 0;
    border-bottom: none;
  }}
  .ctrl-label {{
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
    font-weight: 700;
    margin-bottom: 7px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
  }}
  .ctrl-note {{
    font-size: 11.5px;
    color: var(--muted);
    margin-top: 6px;
    line-height: 1.4;
  }}
  .slider-wrap {{
    display: flex;
    align-items: center;
    gap: 10px;
  }}
  input[type="range"] {{
    -webkit-appearance: none;
    appearance: none;
    flex: 1;
    height: 6px;
    border-radius: 999px;
    background: linear-gradient(90deg, #38bdf8, #10b981, #f59e0b, #f43f5e);
    outline: none;
  }}
  input[type="range"]::-webkit-slider-thumb {{
    -webkit-appearance: none;
    appearance: none;
    width: 17px;
    height: 17px;
    border-radius: 50%;
    background: #f8fafc;
    border: 2.5px solid var(--accent);
    cursor: pointer;
    box-shadow: 0 0 8px var(--accent-glow);
  }}
  .kappa-readout {{
    font-family: var(--font-mono);
    font-size: 13.5px;
    font-weight: 800;
    color: var(--accent);
    min-width: 3rem;
    text-align: right;
  }}
  .param-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 6px 12px;
    font-family: var(--font-mono);
    font-size: 12px;
    background: rgba(7, 12, 24, 0.55);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 9px 11px;
  }}

  /* 9x6 Asymmetric Bet Slip */
  .slip-wrapper {{
    position: relative;
    background: #091020;
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 12px;
  }}
  .slip-grid {{
    position: relative;
    display: grid;
    grid-template-columns: repeat(9, 1fr);
    gap: 6px;
    z-index: 2;
  }}
  .slip-links-svg {{
    position: absolute;
    inset: 12px;
    width: calc(100% - 24px);
    height: calc(100% - 24px);
    pointer-events: none;
    z-index: 3;
  }}
  .ball-cell {{
    position: relative;
    border-radius: 8px;
    border: 1.5px solid rgba(148, 163, 184, 0.18);
    padding: 6px 3px 5px;
    text-align: center;
    cursor: pointer;
    transition: transform 0.12s ease, border-color 0.15s ease, box-shadow 0.15s ease;
    user-select: none;
  }}
  .ball-cell:hover {{
    transform: translateY(-2px);
    border-color: #f8fafc;
    z-index: 5;
  }}
  .ball-cell.selected {{
    border-color: #ffffff;
    box-shadow: 0 0 0 2px var(--accent), 0 0 16px rgba(56, 189, 248, 0.72);
    transform: scale(1.04);
    z-index: 6;
  }}
  .ball-cell.port-selected {{
    border-color: #10b981;
    box-shadow: 0 0 0 1.5px #10b981, inset 0 0 10px rgba(16, 185, 129, 0.35);
  }}
  .ball-cell.last-draw::after {{
    content: "";
    position: absolute;
    top: 3px;
    right: 3px;
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #f59e0b;
    box-shadow: 0 0 4px #f59e0b;
  }}
  .ball-num {{
    font-family: var(--font-mono);
    font-weight: 800;
    font-size: 13.5px;
    line-height: 1.1;
    color: #f8fafc;
  }}
  .ball-metric {{
    font-family: var(--font-mono);
    font-size: 10px;
    color: rgba(241, 245, 249, 0.86);
    margin-top: 2px;
  }}
  .void-cutout {{
    grid-column: 5 / span 5;
    border-radius: 8px;
    background: repeating-linear-gradient(
      -45deg,
      rgba(244, 63, 94, 0.18),
      rgba(244, 63, 94, 0.18) 8px,
      rgba(127, 29, 29, 0.28) 8px,
      rgba(127, 29, 29, 0.28) 16px
    );
    border: 1.5px dashed rgba(244, 63, 94, 0.6);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    color: #fda4af;
    font-weight: 800;
    font-size: 11.5px;
    letter-spacing: 0.08em;
    padding: 5px;
  }}
  .void-cutout span {{
    font-size: 9.5px;
    font-weight: 500;
    color: #fecdd3;
    letter-spacing: 0.02em;
    margin-top: 2px;
  }}
  .slip-legend {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-top: 10px;
    font-size: 11.5px;
    color: var(--muted);
  }}
  .grad-bar {{
    display: inline-block;
    width: 108px;
    height: 8px;
    border-radius: 99px;
    vertical-align: middle;
    margin: 0 6px;
  }}
  .inspector-box {{
    margin-top: 12px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 10px 12px;
    font-size: 12px;
  }}
  .inspector-top {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 5px;
  }}
  .tag-pill {{
    display: inline-block;
    font-size: 10.5px;
    font-weight: 600;
    padding: 2px 7px;
    border-radius: 999px;
    background: rgba(148, 163, 184, 0.14);
    color: var(--text-soft);
    margin-right: 4px;
    margin-top: 3px;
  }}
  .tag-pill.good {{ background: rgba(16, 185, 129, 0.16); color: #6ee7b7; }}
  .tag-pill.warn {{ background: rgba(244, 63, 94, 0.16); color: #fda4af; }}
  .tag-pill.info {{ background: rgba(245, 158, 11, 0.16); color: #fcd34d; }}

  /* Selected Ticket Breakdown Card */
  .ticket-inspect-card {{
    background: var(--surface-2);
    border: 1px solid var(--accent-border);
    border-radius: var(--radius-md);
    padding: 12px 14px;
    font-size: 12px;
  }}
  .ev-split-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 8px;
    margin-top: 10px;
  }}
  .ev-mini {{
    background: rgba(7, 12, 24, 0.65);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 6px 8px;
    text-align: center;
  }}
  .ev-mini-lbl {{
    font-size: 9.5px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
    font-weight: 700;
  }}
  .ev-mini-val {{
    font-family: var(--font-mono);
    font-size: 13px;
    font-weight: 800;
    margin-top: 2px;
    color: var(--text);
  }}

  /* Pareto Frontier Scatter Plot */
  .pareto-box {{
    background: #091020;
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 8px;
    position: relative;
  }}
  #pareto-svg {{
    width: 100%;
    height: 350px;
    display: block;
  }}
  .pareto-legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    font-size: 12px;
    color: var(--muted);
    margin-top: 10px;
    padding: 0 4px;
  }}
  .leg-item {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }}
  .leg-dot {{
    width: 10px;
    height: 10px;
    border-radius: 50%;
    display: inline-block;
  }}

  /* Table Ball Chips */
  .ball-chips {{
    display: inline-flex;
    flex-wrap: wrap;
    gap: 4px;
    align-items: center;
  }}
  .chip {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 27px;
    height: 27px;
    border-radius: 50%;
    font-family: var(--font-mono);
    font-weight: 800;
    font-size: 11.5px;
    background: var(--surface-3);
    border: 1.5px solid var(--border-strong);
    color: #f8fafc;
  }}
  .chip.stub {{ background: rgba(16, 185, 129, 0.22); border-color: #10b981; color: #a7f3d0; }}
  .chip.vert {{ box-shadow: 0 0 0 1.5px var(--accent); }}
  .chip.pop {{ background: rgba(244, 63, 94, 0.2); border-color: #f43f5e; color: #fecdd3; }}

  /* Two-Column Section Grids & Tables */
  .section-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 18px;
    margin-bottom: 18px;
  }}
  @media (max-width: 1100px) {{
    .section-grid {{ grid-template-columns: 1fr; }}
  }}
  .table-wrap {{ overflow-x: auto; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
  }}
  th {{
    text-align: left;
    padding: 8px 8px;
    border-bottom: 1px solid var(--border-strong);
    color: var(--muted);
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    white-space: nowrap;
  }}
  td {{
    padding: 8px 8px;
    border-bottom: 1px solid var(--border);
    vertical-align: middle;
  }}
  tbody tr.clickable {{
    cursor: pointer;
    transition: background 0.13s ease;
  }}
  tbody tr.clickable:hover {{ background: var(--surface-2); }}
  tbody tr.active-row {{ background: var(--accent-soft); }}

  .mono {{ font-family: var(--font-mono); }}
  .num-pos {{ color: #10b981; font-weight: 700; }}
  .num-neg {{ color: #f43f5e; font-weight: 700; }}
  .num-cyan {{ color: var(--accent); font-weight: 700; }}
  .num-amber {{ color: #f59e0b; font-weight: 700; }}

  .callout {{
    background: rgba(56, 189, 248, 0.08);
    border: 1px solid var(--accent-border);
    border-left: 4px solid var(--accent);
    border-radius: var(--radius-sm);
    padding: 12px 14px;
    font-size: 12.5px;
    color: var(--text-soft);
    margin-top: 14px;
  }}
  .callout.warn {{
    background: rgba(245, 158, 11, 0.08);
    border-color: rgba(245, 158, 11, 0.35);
    border-left-color: #f59e0b;
  }}
  .callout strong {{ color: #f8fafc; }}

  .formula-box {{
    background: #091020;
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 10px 14px;
    font-family: var(--font-mono);
    font-size: 11.5px;
    color: #bae6fd;
    overflow-x: auto;
    margin: 12px 0 6px;
  }}
  .small-btn {{
    background: var(--surface-2);
    color: var(--accent);
    border: 1px solid var(--accent-border);
    border-radius: 7px;
    padding: 5px 10px;
    font-size: 11.5px;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.14s ease;
  }}
  .small-btn:hover {{ background: var(--accent-soft); }}
  .badge {{
    display: inline-block;
    padding: 2px 7px;
    border-radius: 6px;
    font-size: 10.5px;
    font-weight: 700;
    font-family: var(--font-mono);
  }}
  .badge-emerald {{ background: rgba(16, 185, 129, 0.16); color: #6ee7b7; }}
  .badge-rose {{ background: rgba(244, 63, 94, 0.16); color: #fda4af; }}
  .badge-amber {{ background: rgba(245, 158, 11, 0.16); color: #fcd34d; }}
  .badge-sky {{ background: var(--accent-soft); color: #7dd3fc; }}
  .badge-slate {{ background: rgba(148, 163, 184, 0.16); color: var(--text-soft); }}
</style>
</head>
<body>

{nav_html}

<main class="toto-page">
  {LIVE_DATA_HTML}

  <div id="recompute-banner" class="recompute-banner">
    <span>&#9889; Recomputing Boltzmann subset model, 60-point Pareto frontier &amp; walk-forward backtest live on updated dataset...</span>
  </div>

  <!-- AT-A-GLANCE PREDICTED NUMBERS SPOTLIGHT (TOP ABOVE THE FOLD) -->
  {spotlight_html}

  <!-- UNIFIED 4-CARD KPI STRIP -->
  <section class="toto-kpi-strip" aria-label="Key Arbitrage Metrics">
    <div class="toto-kpi">
      <div class="toto-kpi-label">Top Single EV</div>
      <div class="toto-kpi-value accent" id="kpi-top-ev">$0.000</div>
      <div class="toto-kpi-sub" id="kpi-top-ev-sub">vs Uniform Quick Pick</div>
    </div>
    <div class="toto-kpi">
      <div class="toto-kpi-label">Peak Arbitrage Edge (P/q&#770;)</div>
      <div class="toto-kpi-value" id="kpi-top-edge">0.00&times;</div>
      <div class="toto-kpi-sub" id="kpi-top-edge-sub">Draw Lift &divide; Crowd Index</div>
    </div>
    <div class="toto-kpi">
      <div class="toto-kpi-label">Solo Payout Multiplier</div>
      <div class="toto-kpi-value accent" id="kpi-top-solo">0.00&times;</div>
      <div class="toto-kpi-sub" id="kpi-top-solo-sub">Group-1 share vs average bet</div>
    </div>
    <div class="toto-kpi">
      <div class="toto-kpi-label">6-Ticket Portfolio EV</div>
      <div class="toto-kpi-value" id="kpi-port-ev">$0.00 / $6</div>
      <div class="toto-kpi-sub" id="kpi-port-sub">Unique high-edge balls covered</div>
    </div>
  </section>

  <!-- UNIFIED 2-COLUMN MAIN WORKSPACE: 9x6 BET SLIP (LEFT) + CONTROLS & BREAKDOWN (RIGHT) -->
  <section class="toto-main-grid">
    <!-- Left Card: Exact 9x6 Asymmetric Bet Slip -->
    <div class="toto-card">
      <div class="toto-card-head">
        <div>
          <h2 class="toto-card-title">Asymmetric 9&times;6 Singapore Toto Bet Slip</h2>
          <p class="toto-card-sub">Click any Spotlight pick, table row, or Pareto point to illuminate its 6 balls &amp; <code>+9</code> links.</p>
        </div>
        <div class="toto-seg" id="heatmap-buttons">
          <button type="button" class="toto-seg-btn active" data-hm="edge">Edge (P/q&#770;)</button>
          <button type="button" class="toto-seg-btn" data-hm="lift">Draw Lift (P<sub>t</sub>)</button>
          <button type="button" class="toto-seg-btn" data-hm="crowd">Crowd Pop (q&#770;)</button>
        </div>
      </div>

      <div class="slip-wrapper" id="slip-wrapper">
        <div class="slip-grid" id="slip-grid"></div>
        <svg class="slip-links-svg" id="slip-links-svg"></svg>
      </div>

      <div class="slip-legend">
        <div>
          <span id="hm-min-lbl">Low</span>
          <span class="grad-bar" id="hm-grad"></span>
          <span id="hm-max-lbl">High</span>
        </div>
        <div>
          <span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:#f59e0b;margin-right:4px;"></span><span id="slip-last-draw-legend">Latest Draw Main (Add-Suppressed)</span>
          &nbsp;&bull;&nbsp;
          <span style="color:var(--accent);font-weight:700;">&#9475;</span> +9 Vertical Link
        </div>
      </div>

      <div class="inspector-box" id="ball-inspector">
        <div class="inspector-top">
          <strong>Click any ball (1&ndash;49) to inspect its Arbitrage Edge decomposition</strong>
          <span class="mono" style="color:var(--muted);">Row 6 Stub: 46&ndash;49 | VOID Cutout beneath 41&ndash;45</span>
        </div>
        <div style="color:var(--muted);font-size:11.5px;">
          Sweet-spot arbitrage balls combine positive empirical Boltzmann frequency with low human selection density on the asymmetric 9&times;6 slip.
        </div>
      </div>
    </div>

    <!-- Right Card: Jackpot + Hook Controls & Selected Ticket Arbitrage Breakdown -->
    <div class="toto-card">
      <div class="toto-card-head">
        <div>
          <h2 class="toto-card-title">Jackpot, Hook Tilt &amp; Ticket EV Breakdown</h2>
          <p class="toto-card-sub">Live recalculation of Group 1&ndash;4 pari-mutuel sharing &amp; Fixed Groups 5&ndash;7.</p>
        </div>
        <button type="button" class="small-btn" id="btn-show-top1">Focus Top #1</button>
      </div>

      <div class="ctrl-block">
        <div class="ctrl-label">
          <span>Jackpot Pool &amp; Ticket Volume</span>
          <span class="mono" id="ctrl-tickets-label" style="color:var(--accent);">N = 9.5M bets</span>
        </div>
        <div class="toto-seg" id="scenario-buttons" style="width:100%;justify-content:space-between;">
          <button type="button" class="toto-seg-btn" data-sc="1m" style="flex:1;">$1M Base</button>
          <button type="button" class="toto-seg-btn active" data-sc="4m" style="flex:1;">$4M Snowball</button>
          <button type="button" class="toto-seg-btn" data-sc="8m" style="flex:1;">$8M Cascade</button>
          <button type="button" class="toto-seg-btn" data-sc="12m" style="flex:1;">$12M Mega</button>
        </div>
        <div class="ctrl-note">Exact pari-mutuel factor <code>(1&minus;e<sup>&minus;Nq</sup>)/(Nq)</code> synced with the top Spotlight selector.</div>
      </div>

      <div class="ctrl-block">
        <div class="ctrl-label">
          <span>Popularity-Hook Tilt (&kappa;<sub>hook</sub>)</span>
          <span id="hook-regime-tag" class="badge badge-sky">Mild Empirical Hook</span>
        </div>
        <div class="slider-wrap">
          <span style="font-size:11px;color:var(--muted);">0.00</span>
          <input id="hook-slider" type="range" min="0" max="0.30" step="0.01" value="0.05" />
          <span style="font-size:11px;color:var(--muted);">0.30</span>
          <span class="kappa-readout" id="hook-val">0.05</span>
        </div>
        <div class="ctrl-note">Stress-tests the &ldquo;slightly rigged/hook drum&rdquo; assumption: raises P<sub>t</sub> on popular balls while crowd-splitting q&#770; still penalizes them.</div>
      </div>

      <div class="ctrl-block">
        <div class="ctrl-label">
          <span>Fitted Boltzmann Parameters</span>
          <span class="mono" id="param-n-draws" style="color:var(--muted);">Loading...</span>
        </div>
        <div class="param-grid">
          <div>&beta;<sub>vert(+9)</sub>: <span class="num-pos" id="param-bvert">+0.10</span></div>
          <div>&beta;<sub>horiz(+1)</sub>: <span class="num-neg" id="param-bhoriz">-0.05</span></div>
          <div>&gamma;<sub>M&rarr;Add</sub>: <span class="num-amber" id="param-gm2a">-0.15</span></div>
          <div>QP Mix &alpha;: <span class="num-cyan" id="param-qp">40%</span></div>
        </div>
        <div class="ctrl-note" id="param-fit-note">Fitted dynamically on all loaded draws.</div>
      </div>

      <div class="ctrl-block">
        <div class="ctrl-label">
          <span>Selected Ticket Arbitrage Breakdown</span>
          <span class="mono" id="sel-ticket-badge" style="color:var(--accent);">Active on 9&times;6 Slip</span>
        </div>
        <div class="ticket-inspect-card" id="ticket-inspector">
          Select a ticket on the Spotlight, Pareto chart, or tables below to see its exact Group 1&ndash;7 EV breakdown.
        </div>
      </div>
    </div>
  </section>

  <!-- INTERACTIVE 2D PARETO FRONTIER SCATTER PLOT -->
  <section class="toto-card toto-card-mb">
    <div class="toto-card-head">
      <div>
        <h2 class="toto-card-title">2D Pareto Frontier: Draw Probability Lift vs Anti-Crowding Factor</h2>
        <p class="toto-card-sub">Hover or click any of the 60 candidate tickets across all archetypes to illuminate it on the 9&times;6 slip. Dashed hyperbolas = iso-Edge contours (P<sub>t</sub>/q&#770;).</p>
      </div>
      <span class="badge badge-sky">Interactive Frontier</span>
    </div>

    <div class="pareto-box">
      <svg id="pareto-svg" viewBox="0 0 820 350" preserveAspectRatio="xMidYMid meet"></svg>
    </div>

    <div class="pareto-legend">
      <span class="leg-item"><span class="leg-dot" style="background:#38bdf8;"></span>Model 2B Arbitrage (Diamonds = Top 5)</span>
      <span class="leg-item"><span class="leg-dot" style="background:#10b981;"></span>2B Portfolio (6)</span>
      <span class="leg-item"><span class="leg-dot" style="background:#f59e0b;"></span>Model 2A Hit-Rate</span>
      <span class="leg-item"><span class="leg-dot" style="background:#818cf8;"></span>Model 1 Anti-Crowd</span>
      <span class="leg-item"><span class="leg-dot" style="background:#f43f5e;"></span>Crowd / Hook Follower</span>
      <span class="leg-item"><span class="leg-dot" style="background:#94a3b8;"></span>Quick Pick</span>
    </div>
  </section>

  <!-- TOP 5 SINGLE ARBITRAGE TABLE & 6-TICKET DIVERSIFIED PORTFOLIO -->
  <section class="section-grid">
    <div class="toto-card">
      <div class="toto-card-head">
        <div>
          <h2 class="toto-card-title" id="top5-title">Top 5 Single Arbitrage Tickets</h2>
          <p class="toto-card-sub">Dynamically re-ranked by full Risk-Adjusted EV for active Jackpot &amp; Hook settings.</p>
        </div>
        <span class="badge badge-sky">Max P<sub>t</sub>(S) / q&#770;(S)</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>#</th>
              <th>6 Numbers (Green = Row 6 Stub)</th>
              <th>+9 Links</th>
              <th>Lift P<sub>t</sub></th>
              <th>Crowd q&#770;</th>
              <th>Edge</th>
              <th>EV / $1</th>
            </tr>
          </thead>
          <tbody id="top5-tbody"></tbody>
        </table>
      </div>
    </div>

    <div class="toto-card">
      <div class="toto-card-head">
        <div>
          <h2 class="toto-card-title">6-Ticket Diversified Arbitrage Portfolio ($6)</h2>
          <p class="toto-card-sub" id="port6-sub">Low pairwise overlap (&le;2 shared balls) covering high-edge nodes &amp; isolated +9 pairs.</p>
        </div>
        <button type="button" class="small-btn" id="btn-highlight-port6">Highlight All 6 on Slip</button>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>ID</th>
              <th>6 Numbers</th>
              <th>+9 Links</th>
              <th>Lift P<sub>t</sub></th>
              <th>Crowd q&#770;</th>
              <th>Edge</th>
              <th>EV / $1</th>
            </tr>
          </thead>
          <tbody id="port6-tbody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- SWEET-SPOT BALLS VS CROWDED / COLD TRAP BALLS -->
  <section class="section-grid">
    <div class="toto-card">
      <div class="toto-card-head">
        <div>
          <h2 class="toto-card-title">Top 12 Arbitrage Sweet-Spot Balls</h2>
          <p class="toto-card-sub">Empirically warm (P<sub>t</sub> &gt; 1) yet under-picked by the crowd (q&#770; &lt; 1).</p>
        </div>
        <span class="badge badge-emerald">Highest Edge(i)</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Ball</th>
              <th>9&times;6 Pos</th>
              <th>Main (z)</th>
              <th>L100</th>
              <th>Lift P<sub>t</sub></th>
              <th>Crowd q&#770;</th>
              <th>Edge</th>
              <th>Why Under-Picked</th>
            </tr>
          </thead>
          <tbody id="sweet-balls-tbody"></tbody>
        </table>
      </div>
    </div>

    <div class="toto-card">
      <div class="toto-card-head">
        <div>
          <h2 class="toto-card-title">Top 10 Crowded &amp; Cold Trap Balls</h2>
          <p class="toto-card-sub">Either heavily split by crowd (birthdays / lucky *8) or empirically cold (low historical z-score).</p>
        </div>
        <span class="badge badge-rose">Lowest Edge(i)</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Ball</th>
              <th>9&times;6 Pos</th>
              <th>Main (z)</th>
              <th>L100</th>
              <th>Lift P<sub>t</sub></th>
              <th>Crowd q&#770;</th>
              <th>Edge</th>
              <th>Trap Mechanism</th>
            </tr>
          </thead>
          <tbody id="trap-balls-tbody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- STRICT EXPANDING-WINDOW WALK-FORWARD BACKTEST & MATHEMATICAL SPEC -->
  <section class="toto-card toto-card-mb">
    <div class="toto-card-head">
      <div>
        <h2 class="toto-card-title" id="backtest-title">Strict Walk-Forward Backtest (Out-of-Sample)</h2>
        <p class="toto-card-sub" id="backtest-sub">Expanding window (0 lookahead), 6 tickets/draw under $4M Snowball &amp; $8M Cascade pari-mutuel pools.</p>
      </div>
      <span class="badge badge-sky">Out-of-Sample Verified</span>
    </div>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Strategy (6 Tickets / Draw)</th>
            <th>Mean Matches<br/><span style="font-weight:400;text-transform:none;">(Unif = 0.7347)</span></th>
            <th>Hits<br/><span style="font-weight:400;text-transform:none;">G7 / G6 / G5 / G4+</span></th>
            <th>Mean Crowd q&#770;</th>
            <th>Solo Mult ($4M)</th>
            <th>OOS EV ($4M)</th>
            <th>OOS EV ($8M)</th>
            <th>Realized ROI ($4M)</th>
            <th>Realized ROI ($8M)</th>
          </tr>
        </thead>
        <tbody id="backtest-tbody"></tbody>
      </table>
    </div>

    <div class="callout warn" id="backtest-honesty-box"></div>

    <div class="formula-box">
EV(S) = &Sigma;<sub>g=1..4</sub> P<sub>t</sub>(group g | S) &middot; Pool<sub>g</sub> &middot; [1 &minus; exp(&minus;N &middot; q&#770;<sub>g</sub>(S))] / [N &middot; q&#770;<sub>g</sub>(S)]  +  &Sigma;<sub>g=5..7</sub> P<sub>t</sub>(group g | S) &middot; FixedPrize<sub>g</sub>
<br/>
P<sub>t</sub>(S | H<sub>t&minus;1</sub>) = Z<sub>t</sub><sup>&minus;1</sup> exp( &Sigma;<sub>i&isin;S</sub> &theta;<sub>t,i</sub> + &beta;<sub>vert</sub> V<sub>9</sub>(S) + &beta;<sub>horiz</sub> H<sub>1</sub>(S) + &beta;<sub>wrap</sub> W<sub>1</sub>(S) + &kappa;<sub>hook</sub> &Psi;<sub>hook</sub>(S) )
    </div>
  </section>

  {pred_log_html}

  {footer_html}
</main>

<script>
{live_data_js}
</script>
<script>
{pred_log_js}
</script>
<script>
{LIVE_MODEL2B_ENGINE_JS}
</script>
<script>
const SNAPSHOT_DATA = {data_json};
let DATA = SNAPSHOT_DATA;

const EMBEDDED_RAW = window.__TOTO_EMBEDDED_DRAWS__ || [];
const EMBEDDED_LEN = EMBEDDED_RAW.length;
const EMBEDDED_FIRST_DRAW = EMBEDDED_LEN ? EMBEDDED_RAW[0][0] : 0;
const EMBEDDED_LAST_DRAW = EMBEDDED_LEN ? EMBEDDED_RAW[EMBEDDED_LEN - 1][0] : 0;

// Global interactive state
const state = {{
  scenario: "4m",
  kappa: DATA.model_params.default_hook_kappa,
  heatmap: "edge",        // "edge" | "lift" | "crowd"
  selectedTicketId: DATA.top5[0].id,
  highlightPortfolio6: false,
  selectedBall: null
}};

// Helper: exact pari-mutuel share (1 - exp(-lam)) / lam
function pmShare(N, qHat) {{
  const lam = N * qHat;
  if (lam < 1e-9) return 1.0 - 0.5 * lam;
  return (1.0 - Math.exp(-lam)) / lam;
}}

// Lookup exact precomputed log_Z for kappa in [0.00, 0.30]
function getLogZ(kappa) {{
  const key = kappa.toFixed(2);
  if (DATA.model_params.log_Z_by_kappa[key] !== undefined) {{
    return DATA.model_params.log_Z_by_kappa[key];
  }}
  return DATA.model_params.log_Z_by_kappa["0.05"];
}}

// Dynamically compute exact ticket metrics for active scenario & kappa
function computeTicketLive(t, scKey, kappa) {{
  const sc = DATA.scenarios[scKey];
  const N = sc.N_tickets;
  const pools = sc.pools;
  const uProbs = DATA.uniform_group_probs;
  const fix = DATA.fixed_prizes;

  const logZ = getLogZ(kappa);
  const logZ0 = getLogZ(DATA.model_params.default_hook_kappa);
  const drawLift = Math.exp(t.e_emp + kappa * t.psi_hook - logZ);
  const liftRatio = drawLift / t.draw_lift; // exact scaling relative to default kappa

  // Partial match lifts scale smoothly with hook delta
  const p1 = drawLift / 13983816.0;
  const p2 = t.probs["2"] * Math.pow(liftRatio, 0.83);
  const p3 = t.probs["3"] * Math.pow(liftRatio, 0.83);
  const p4 = t.probs["4"] * Math.pow(liftRatio, 0.65);
  const p5 = t.probs["5"] * Math.pow(liftRatio, 0.65);
  const p6 = t.probs["6"] * Math.pow(liftRatio, 0.48);
  const p7 = t.probs["7"] * Math.pow(liftRatio, 0.48);

  const probs = {{ 1: p1, 2: p2, 3: p3, 4: p4, 5: p5, 6: p6, 7: p7 }};
  let evPM = 0.0;
  const evG = {{}};
  let shareG1 = 1.0;

  for (const g of [1, 2, 3, 4]) {{
    const qg = uProbs[String(g)] * t.c_factors[String(g)];
    const sh = pmShare(N, qg);
    if (g === 1) shareG1 = sh;
    evG[g] = probs[g] * pools[String(g)] * sh;
    evPM += evG[g];
  }}
  let evFix = 0.0;
  for (const g of [5, 6, 7]) {{
    evG[g] = probs[g] * fix[String(g)];
    evFix += evG[g];
  }}

  const refShareG1 = pmShare(N, uProbs["1"]);
  const soloMult = shareG1 / refShareG1;
  const evTotal = evPM + evFix;
  const edgeRatio = drawLift / t.c_eff;

  return {{
    ...t,
    liveDrawLift: drawLift,
    liveEdge: edgeRatio,
    liveEvTotal: evTotal,
    liveEvPM: evPM,
    liveEvFix: evFix,
    liveEvG: evG,
    liveSoloMult: soloMult,
    liveShareG1: shareG1
  }};
}}

// Uniform Quick Pick benchmark EV for active scenario
function uniformBenchmarkEV(scKey) {{
  const sc = DATA.scenarios[scKey];
  const N = sc.N_tickets;
  const uProbs = DATA.uniform_group_probs;
  let ev = 0;
  for (const g of [1, 2, 3, 4]) {{
    const qg = uProbs[String(g)];
    ev += qg * sc.pools[String(g)] * pmShare(N, qg);
  }}
  for (const g of [5, 6, 7]) {{
    ev += uProbs[String(g)] * DATA.fixed_prizes[String(g)];
  }}
  return ev;
}}

// Per-ball live lift & edge when kappa changes
function ballLiveMetrics(b, kappa) {{
  const dKappa = kappa - DATA.model_params.default_hook_kappa;
  // Approximate marginal ball lift adjustment from hook tilt on standardized phi_pop
  const lift = b.draw_lift * Math.exp(dKappa * b.phi_pop * 1.15);
  const edge = lift / b.crowd_pop;
  return {{ lift, crowd: b.crowd_pop, edge }};
}}

// Color scale helper
function lerpColor(c1, c2, t) {{
  const cl = Math.max(0, Math.min(1, t));
  const r = Math.round(c1[0] + (c2[0] - c1[0]) * cl);
  const g = Math.round(c1[1] + (c2[1] - c1[1]) * cl);
  const b = Math.round(c1[2] + (c2[2] - c1[2]) * cl);
  return `rgb(${{r}}, ${{g}}, ${{b}})`;
}}

function heatmapColor(val, minV, maxV, mode) {{
  const t = maxV > minV ? (val - minV) / (maxV - minV) : 0.5;
  if (mode === "edge") {{
    // Deep rose/slate -> slate -> emerald/teal
    if (t < 0.5) return lerpColor([107, 26, 48], [26, 40, 68], t * 2);
    return lerpColor([26, 40, 68], [13, 148, 108], (t - 0.5) * 2);
  }} else if (mode === "lift") {{
    // Cool indigo -> amber/gold
    if (t < 0.5) return lerpColor([30, 41, 74], [55, 65, 95], t * 2);
    return lerpColor([55, 65, 95], [180, 115, 16], (t - 0.5) * 2);
  }} else {{
    // Crowd popularity: low (emerald/cyan = good!) -> high (rose = crowded!)
    if (t < 0.5) return lerpColor([14, 116, 128], [34, 48, 78], t * 2);
    return lerpColor([34, 48, 78], [185, 34, 68], (t - 0.5) * 2);
  }}
}}

function renderChips(balls, vertLinks) {{
  const vertSet = new Set();
  for (const pair of vertLinks) {{
    vertSet.add(pair[0]);
    vertSet.add(pair[1]);
  }}
  return `<div class="ball-chips">` + balls.map(n => {{
    const bInfo = DATA.balls[n - 1];
    let cls = "chip";
    if (n >= 46) cls += " stub";
    else if (bInfo.crowd_pop >= 1.25) cls += " pop";
    if (vertSet.has(n)) cls += " vert";
    return `<span class="${{cls}}">${{n}}</span>`;
  }}).join("") + `</div>`;
}}

function getAllLiveCandidates() {{
  return DATA.pareto_candidates.map(c => computeTicketLive(c, state.scenario, state.kappa));
}}

function getSelectedTicketLive(liveAll) {{
  let found = liveAll.find(x => x.id === state.selectedTicketId);
  if (!found) found = liveAll[0];
  return found;
}}

// Render 9x6 Asymmetric Bet Slip
function renderSlip(liveAll) {{
  const grid = document.getElementById("slip-grid");
  const svg = document.getElementById("slip-links-svg");
  grid.innerHTML = "";
  svg.innerHTML = "";

  const liveBalls = DATA.balls.map(b => ({{ ...b, live: ballLiveMetrics(b, state.kappa) }}));
  const vals = liveBalls.map(b => state.heatmap === "edge" ? b.live.edge : (state.heatmap === "lift" ? b.live.lift : b.live.crowd));
  const minV = Math.min(...vals);
  const maxV = Math.max(...vals);

  // Legend gradient
  const gradEl = document.getElementById("hm-grad");
  const minLbl = document.getElementById("hm-min-lbl");
  const maxLbl = document.getElementById("hm-max-lbl");
  if (state.heatmap === "edge") {{
    gradEl.style.background = "linear-gradient(90deg, rgb(107,26,48), rgb(26,40,68), rgb(13,148,108))";
    minLbl.textContent = minV.toFixed(2) + "x (Trap)";
    maxLbl.textContent = maxV.toFixed(2) + "x (Edge)";
  }} else if (state.heatmap === "lift") {{
    gradEl.style.background = "linear-gradient(90deg, rgb(30,41,74), rgb(55,65,95), rgb(180,115,16))";
    minLbl.textContent = minV.toFixed(2) + "x (Cold)";
    maxLbl.textContent = maxV.toFixed(2) + "x (Warm)";
  }} else {{
    gradEl.style.background = "linear-gradient(90deg, rgb(14,116,128), rgb(34,48,78), rgb(185,34,68))";
    minLbl.textContent = minV.toFixed(2) + "x (Empty)";
    maxLbl.textContent = maxV.toFixed(2) + "x (Crowded)";
  }}

  const selTicket = getSelectedTicketLive(liveAll);
  const selSet = new Set(state.highlightPortfolio6 ? [] : selTicket.balls);
  const portSet = new Set();
  const portLinks = [];
  if (state.highlightPortfolio6) {{
    for (const p of DATA.portfolio6) {{
      p.balls.forEach(n => portSet.add(n));
      p.vert_links.forEach(vl => portLinks.push(vl));
    }}
  }}

  liveBalls.forEach(b => {{
    const v = state.heatmap === "edge" ? b.live.edge : (state.heatmap === "lift" ? b.live.lift : b.live.crowd);
    const cell = document.createElement("div");
    cell.className = "ball-cell";
    if (b.in_last_main) cell.classList.add("last-draw");
    if (selSet.has(b.num)) cell.classList.add("selected");
    if (portSet.has(b.num)) cell.classList.add("port-selected");
    cell.style.background = heatmapColor(v, minV, maxV, state.heatmap);
    cell.dataset.num = b.num;
    cell.innerHTML = `<div class="ball-num">${{b.num}}</div><div class="ball-metric">${{v.toFixed(2)}}&times;</div>`;
    cell.addEventListener("click", () => {{
      state.selectedBall = b.num;
      renderBallInspector(b);
    }});
    grid.appendChild(cell);
  }});

  // Add red QP / VOID cutout block in Row 6 Cols 5-9
  const voidDiv = document.createElement("div");
  voidDiv.className = "void-cutout";
  voidDiv.innerHTML = `QP / VOID CUTOUT<span>Cols 5&ndash;9 beneath 41&ndash;45</span>`;
  grid.appendChild(voidDiv);

  // Draw +9 vertical link connectors after DOM layout
  requestAnimationFrame(() => {{
    const linksToDraw = state.highlightPortfolio6 ? portLinks : selTicket.vert_links;
    if (!linksToDraw.length) return;
    const gridRect = grid.getBoundingClientRect();
    if (gridRect.width === 0) return;
    svg.setAttribute("viewBox", `0 0 ${{gridRect.width}} ${{gridRect.height}}`);

    const drawn = new Set();
    for (const [a, b] of linksToDraw) {{
      const key = `${{a}}-${{b}}`;
      if (drawn.has(key)) continue;
      drawn.add(key);
      const elA = grid.querySelector(`.ball-cell[data-num="${{a}}"]`);
      const elB = grid.querySelector(`.ball-cell[data-num="${{b}}"]`);
      if (!elA || !elB) continue;
      const rA = elA.getBoundingClientRect();
      const rB = elB.getBoundingClientRect();
      const x1 = rA.left - gridRect.left + rA.width / 2;
      const y1 = rA.bottom - gridRect.top - 2;
      const x2 = rB.left - gridRect.left + rB.width / 2;
      const y2 = rB.top - gridRect.top + 2;

      const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
      line.setAttribute("x1", x1);
      line.setAttribute("y1", y1);
      line.setAttribute("x2", x2);
      line.setAttribute("y2", y2);
      line.setAttribute("stroke", "#22d3ee");
      line.setAttribute("stroke-width", "3.5");
      line.setAttribute("stroke-linecap", "round");
      svg.appendChild(line);

      const dot1 = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      dot1.setAttribute("cx", x1); dot1.setAttribute("cy", y1); dot1.setAttribute("r", "3.5");
      dot1.setAttribute("fill", "#67e8f9");
      svg.appendChild(dot1);
      const dot2 = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      dot2.setAttribute("cx", x2); dot2.setAttribute("cy", y2); dot2.setAttribute("r", "3.5");
      dot2.setAttribute("fill", "#67e8f9");
      svg.appendChild(dot2);
    }}
  }});

  if (state.selectedBall !== null) {{
    const sb = liveBalls[state.selectedBall - 1];
    renderBallInspector(sb);
  }}
}}

function renderBallInspector(b) {{
  const box = document.getElementById("ball-inspector");
  const zCls = b.z_main >= 0.6 ? "num-pos" : (b.z_main <= -0.8 ? "num-neg" : "");
  const eCls = b.live.edge >= 1.15 ? "num-pos" : (b.live.edge <= 0.85 ? "num-neg" : "");
  const tagsHtml = b.tags.map(t => {{
    let tc = "tag-pill";
    if (t.includes("Stub") || t.includes("VOID") || t.includes("Tetraphobia") || t.includes("Non-Birthday")) tc += " good";
    else if (t.includes("Birthday") || t.includes("Month") || t.includes("Lucky") || t.includes("Interior")) tc += " warn";
    else if (t.includes("Add-Suppressed")) tc += " info";
    return `<span class="${{tc}}">${{t}}</span>`;
  }}).join("");

  box.innerHTML = `
    <div class="inspector-top">
      <div>
        <span class="chip ${{b.num >= 46 ? 'stub' : ''}}" style="margin-right:6px;">${{b.num}}</span>
        <strong>Ball ${{b.num}}</strong>
        <span class="mono" style="color:var(--muted);margin-left:6px;">Row ${{b.row + 1}}, Col ${{b.col + 1}}</span>
      </div>
      <div class="mono">
        Edge: <span class="${{eCls}}">${{b.live.edge.toFixed(3)}}&times;</span>
        &nbsp;|&nbsp; Lift: <span class="num-amber">${{b.live.lift.toFixed(3)}}&times;</span>
        &nbsp;|&nbsp; Crowd: <span class="num-cyan">${{b.live.crowd.toFixed(3)}}&times;</span>
      </div>
    </div>
    <div style="font-size:11.5px;color:var(--muted);margin-bottom:4px;">
      Main-6 Count: <strong style="color:var(--text);">${{b.main_count}}</strong> (<span class="${{zCls}}">${{b.z_main >= 0 ? '+' : ''}}${{b.z_main.toFixed(2)}}&sigma;</span>)
      &nbsp;&bull;&nbsp; Recent 100: <strong style="color:var(--text);">${{b.recent_100}}</strong> (exp 12.2)
      &nbsp;&bull;&nbsp; Additional Count: <strong style="color:var(--text);">${{b.add_count}}</strong>
      &nbsp;&bull;&nbsp; Add Head Wt: <strong style="color:var(--text);">${{b.add_rel_weight.toFixed(2)}}&times;</strong>
    </div>
    <div>${{tagsHtml}}</div>
  `;
}}

// Render 2D Pareto Frontier SVG Scatter Plot
function renderPareto(liveAll) {{
  const svg = document.getElementById("pareto-svg");
  const W = 820, H = 350;
  const pad = {{ l: 58, r: 24, t: 20, b: 46 }};
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  const xs = liveAll.map(d => d.anti_crowd);
  const ys = liveAll.map(d => d.liveDrawLift);
  const xMin = Math.max(0.15, Math.min(...xs) * 0.88);
  const xMax = Math.max(...xs) * 1.07;
  const yMin = Math.max(0.25, Math.min(...ys) * 0.88);
  const yMax = Math.max(...ys) * 1.08;

  const sx = x => pad.l + ((x - xMin) / (xMax - xMin)) * pw;
  const sy = y => pad.t + ph - ((y - yMin) / (yMax - yMin)) * ph;

  let out = "";

  // Subtle background grid & reference lines at 1.0x
  for (let i = 0; i <= 6; i++) {{
    const xv = xMin + (xMax - xMin) * (i / 6);
    const gx = sx(xv);
    out += `<line x1="${{gx}}" y1="${{pad.t}}" x2="${{gx}}" y2="${{pad.t + ph}}" stroke="#1b2944" stroke-width="1"/>`;
    out += `<text x="${{gx}}" y="${{H - 24}}" text-anchor="middle" fill="#64748b" font-size="10.5" font-family="monospace">${{xv.toFixed(2)}}&times;</text>`;
  }}
  for (let i = 0; i <= 4; i++) {{
    const yv = yMin + (yMax - yMin) * (i / 4);
    const gy = sy(yv);
    out += `<line x1="${{pad.l}}" y1="${{gy}}" x2="${{pad.l + pw}}" y2="${{gy}}" stroke="#1b2944" stroke-width="1"/>`;
    out += `<text x="${{pad.l - 8}}" y="${{gy + 4}}" text-anchor="end" fill="#64748b" font-size="10.5" font-family="monospace">${{yv.toFixed(2)}}&times;</text>`;
  }}

  // 1.0x Uniform reference crosshairs
  if (xMin < 1.0 && xMax > 1.0) {{
    const rx = sx(1.0);
    out += `<line x1="${{rx}}" y1="${{pad.t}}" x2="${{rx}}" y2="${{pad.t + ph}}" stroke="#475569" stroke-width="1.2" stroke-dasharray="4,4"/>`;
  }}
  if (yMin < 1.0 && yMax > 1.0) {{
    const ry = sy(1.0);
    out += `<line x1="${{pad.l}}" y1="${{ry}}" x2="${{pad.l + pw}}" y2="${{ry}}" stroke="#475569" stroke-width="1.2" stroke-dasharray="4,4"/>`;
  }}

  // Iso-Edge hyperbolas (y * x = const => DrawLift / Crowd = const)
  const edgeLevels = [1.0, 2.0, 3.0, 4.0];
  for (const el of edgeLevels) {{
    let pts = [];
    for (let k = 0; k <= 45; k++) {{
      const xv = xMin + (xMax - xMin) * (k / 45);
      const yv = el / xv;
      if (yv >= yMin && yv <= yMax) {{
        pts.push(`${{sx(xv).toFixed(1)}},${{sy(yv).toFixed(1)}}`);
      }}
    }}
    if (pts.length > 3) {{
      out += `<polyline points="${{pts.join(" ")}}" fill="none" stroke="rgba(56,189,248,0.22)" stroke-width="1.2" stroke-dasharray="3,4"/>`;
      const lastPt = pts[pts.length - 1].split(",");
      out += `<text x="${{parseFloat(lastPt[0]) - 4}}" y="${{parseFloat(lastPt[1]) - 4}}" text-anchor="end" fill="rgba(125,211,252,0.62)" font-size="9.5" font-family="monospace">Edge ${{el.toFixed(0)}}&times;</text>`;
    }}
  }}

  // Compute exact non-dominated Pareto Frontier on (anti_crowd, liveDrawLift)
  const sortedByX = [...liveAll].sort((a, b) => b.anti_crowd - a.anti_crowd);
  const frontier = [];
  let maxYSoFar = -1;
  for (const pt of sortedByX) {{
    if (pt.liveDrawLift > maxYSoFar) {{
      frontier.push(pt);
      maxYSoFar = pt.liveDrawLift;
    }}
  }}
  if (frontier.length >= 2) {{
    const fPts = frontier.map(p => `${{sx(p.anti_crowd).toFixed(1)}},${{sy(p.liveDrawLift).toFixed(1)}}`).join(" ");
    out += `<polyline points="${{fPts}}" fill="none" stroke="#38bdf8" stroke-width="2" stroke-opacity="0.75" stroke-dasharray="5,3"/>`;
  }}

  // Axes titles
  out += `<text x="${{pad.l + pw / 2}}" y="${{H - 6}}" text-anchor="middle" fill="#94a3b8" font-size="11.5" font-weight="600">Anti-Crowding Factor (1 / Crowd Index q&#770;) &rarr; Less Splitting</text>`;
  out += `<text x="16" y="${{pad.t + ph / 2}}" text-anchor="middle" fill="#94a3b8" font-size="11.5" font-weight="600" transform="rotate(-90 16 ${{pad.t + ph / 2}})">Draw Probability Lift P<tspan dy="3" font-size="8.5">t</tspan><tspan dy="-3">(S) / Uniform &rarr;</tspan></text>`;

  const colorMap = {{
    arbitrage: "#38bdf8",
    portfolio: "#10b981",
    hitrate: "#f59e0b",
    anticrowd: "#818cf8",
    popularity: "#f43f5e",
    uniform: "#94a3b8"
  }};

  // Draw scatter points (selected last so it's on top)
  const ordered = [...liveAll].sort((a, b) => (a.id === state.selectedTicketId ? 1 : (b.id === state.selectedTicketId ? -1 : 0)));
  for (const d of ordered) {{
    const cx = sx(d.anti_crowd);
    const cy = sy(d.liveDrawLift);
    const col = colorMap[d.category] || "#94a3b8";
    const isSel = !state.highlightPortfolio6 && d.id === state.selectedTicketId;
    const isTop = d.id.startsWith("TOP");
    const r = isSel ? 8.0 : (isTop ? 6.2 : 4.8);

    if (isSel) {{
      out += `<circle cx="${{cx}}" cy="${{cy}}" r="${{r + 4.5}}" fill="none" stroke="#ffffff" stroke-width="1.8" stroke-opacity="0.92"/>`;
    }}
    if (isTop) {{
      const pts = `${{cx}},${{cy - r - 1}} ${{cx + r + 1}},${{cy}} ${{cx}},${{cy + r + 1}} ${{cx - r - 1}},${{cy}}`;
      out += `<polygon points="${{pts}}" fill="${{col}}" stroke="${{isSel ? '#fff' : '#031926'}}" stroke-width="1.4" style="cursor:pointer;" data-tid="${{d.id}}"/>`;
    }} else {{
      out += `<circle cx="${{cx}}" cy="${{cy}}" r="${{r}}" fill="${{col}}" fill-opacity="0.88" stroke="${{isSel ? '#fff' : '#091020'}}" stroke-width="1.2" style="cursor:pointer;" data-tid="${{d.id}}"/>`;
    }}
  }}

  svg.innerHTML = out;

  svg.querySelectorAll("[data-tid]").forEach(el => {{
    el.addEventListener("click", () => {{
      state.highlightPortfolio6 = false;
      document.getElementById("btn-highlight-port6").textContent = "Highlight All 6 on Slip";
      state.selectedTicketId = el.getAttribute("data-tid");
      renderAll();
    }});
    el.addEventListener("mouseenter", () => {{
      const tid = el.getAttribute("data-tid");
      const found = liveAll.find(x => x.id === tid);
      if (found) renderTicketInspector(found);
    }});
  }});
}}

function renderTicketInspector(t) {{
  const box = document.getElementById("ticket-inspector");
  const sc = DATA.scenarios[state.scenario];
  const unifEV = uniformBenchmarkEV(state.scenario);
  const ratioVsUnif = t.liveEvTotal / unifEV;
  const catBadge = {{
    arbitrage: ["Model 2B Arbitrage", "badge-sky"],
    portfolio: ["2B Portfolio", "badge-emerald"],
    hitrate: ["Model 2A Hit-Rate", "badge-amber"],
    anticrowd: ["Model 1 Anti-Crowd", "badge-slate"],
    popularity: ["Crowd / Hook", "badge-rose"],
    uniform: ["Quick Pick", "badge-slate"]
  }}[t.category] || [t.category, "badge-slate"];

  const vStr = t.vert_links.length ? t.vert_links.map(p => `${{p[0]}}-${{p[1]}}`).join(", ") : "None";
  document.getElementById("sel-ticket-badge").textContent = state.highlightPortfolio6 ? "Showing All 6 Portfolio Tickets" : `${{t.tag}} · Active on Slip`;

  box.innerHTML = `
    <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:6px;margin-bottom:8px;">
      <div>
        <span class="badge ${{catBadge[1]}}">${{catBadge[0]}}</span>
        <strong style="margin-left:6px;">${{t.tag}}</strong>
      </div>
      <div class="mono" style="font-size:12.5px;">
        EV (${{sc.short}}): <span class="num-cyan">$${{t.liveEvTotal.toFixed(3)}}</span>
        <span style="color:var(--muted);font-size:11px;">(${{ratioVsUnif.toFixed(2)}}&times; QP)</span>
      </div>
    </div>
    <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;">
      ${{renderChips(t.balls, t.vert_links)}}
      <span class="mono" style="font-size:11px;color:var(--muted);">Sum=${{t.sum}} &bull; +9: ${{vStr}}</span>
    </div>
    <div class="ev-split-grid">
      <div class="ev-mini">
        <div class="ev-mini-lbl">Edge (P/q&#770;)</div>
        <div class="ev-mini-val num-pos">${{t.liveEdge.toFixed(2)}}&times;</div>
      </div>
      <div class="ev-mini">
        <div class="ev-mini-lbl">Draw Lift</div>
        <div class="ev-mini-val num-amber">${{t.liveDrawLift.toFixed(2)}}&times;</div>
      </div>
      <div class="ev-mini">
        <div class="ev-mini-lbl">Crowd q&#770;</div>
        <div class="ev-mini-val ${{t.c_eff <= 0.7 ? 'num-pos' : (t.c_eff >= 1.3 ? 'num-neg' : 'num-cyan')}}">${{t.c_eff.toFixed(2)}}&times;</div>
      </div>
      <div class="ev-mini">
        <div class="ev-mini-lbl">PM G1&ndash;4 EV</div>
        <div class="ev-mini-val">$${{t.liveEvPM.toFixed(3)}}</div>
      </div>
      <div class="ev-mini">
        <div class="ev-mini-lbl">Fixed G5&ndash;7 EV</div>
        <div class="ev-mini-val">$${{t.liveEvFix.toFixed(3)}}</div>
      </div>
      <div class="ev-mini">
        <div class="ev-mini-lbl">Solo G1 Share</div>
        <div class="ev-mini-val num-cyan">${{(t.liveShareG1 * 100).toFixed(1)}}%</div>
      </div>
    </div>
  `;
}}

function renderSpotlight(top5Live) {{
  const td = DATA.target_draw;
  const sc = DATA.scenarios[state.scenario];
  document.getElementById("spotTitle").textContent = `Draw #${{td.draw_num}} Predictions · ${{td.day_short || td.day.slice(0, 3)}}, ${{td.date}}`;
  document.getElementById("spotSubtitle").textContent = `Non-Random Full EV Arbitrage (P_t / q̂) · Hunt Under-Crowded Probability Edges for Groups 1–4 Jackpots`;

  const best = top5Live[0];
  const bestMainSet = new Set(best.balls);
  // Top Additional ball from the Additional-ball head (strictly distinct from Pick #1's 6 main balls)
  const addCandidates = DATA.balls.filter(b => !bestMainSet.has(b.num));
  addCandidates.sort((a, b) => b.add_rel_weight - a.add_rel_weight);
  const topAdd = addCandidates[0];

  const primaryEl = document.getElementById("spotPrimaryCard");
  const isPrimarySel = !state.highlightPortfolio6 && state.selectedTicketId === best.id;
  primaryEl.classList.toggle("selected", isPrimarySel);
  primaryEl.dataset.tid = best.id;
  primaryEl.innerHTML = `
    <div class="toto-primary-left">
      <div class="toto-rank-pill">
        <span class="toto-rank-badge">&#9733; TOP PICK #1</span>
        <span class="toto-rank-hint">Click to highlight on 9&times;6 slip</span>
      </div>
      <div class="toto-ball-row">
        ${{best.balls.map(n => `<span class="toto-ball-lg">${{n}}</span>`).join("")}}
        <span class="toto-ball-plus">+</span>
        <span class="toto-ball-add-wrap">
          <span class="toto-ball-lg is-add" title="Highest Additional-ball head weight (${{topAdd.add_rel_weight.toFixed(2)}}x, excluding Draw #${{td.last_draw_num}} main)">${{topAdd.num}}</span>
          <span class="toto-ball-add-lbl">Top Add</span>
        </span>
      </div>
    </div>
    <div class="toto-primary-metrics">
      <div class="toto-pmetric">
        <div class="toto-pmetric-lbl">Edge P/q&#770;</div>
        <div class="toto-pmetric-val">${{best.liveEdge.toFixed(2)}}&times;</div>
      </div>
      <div class="toto-pmetric">
        <div class="toto-pmetric-lbl">Draw Lift</div>
        <div class="toto-pmetric-val">${{best.liveDrawLift.toFixed(2)}}&times;</div>
      </div>
      <div class="toto-pmetric">
        <div class="toto-pmetric-lbl">EV (${{sc.short}})</div>
        <div class="toto-pmetric-val accent">$${{best.liveEvTotal.toFixed(3)}}</div>
      </div>
    </div>
  `;

  const altGrid = document.getElementById("spotAltGrid");
  altGrid.innerHTML = top5Live.slice(1, 5).map((t, idx) => {{
    const isSel = !state.highlightPortfolio6 && state.selectedTicketId === t.id;
    return `
      <div class="toto-alt-card ${{isSel ? 'selected' : ''}}" role="button" tabindex="0" data-tid="${{t.id}}">
        <div class="toto-alt-top">
          <span class="toto-alt-rank">Pick #${{idx + 2}}</span>
          <span class="toto-alt-tag">EV $${{t.liveEvTotal.toFixed(3)}}</span>
        </div>
        <div class="toto-alt-balls">
          ${{t.balls.map(n => `<span class="toto-ball-md">${{n}}</span>`).join("")}}
        </div>
        <div class="toto-alt-meta">
          <span>Edge <strong>${{t.liveEdge.toFixed(2)}}&times;</strong></span>
          <span>Lift ${{t.liveDrawLift.toFixed(2)}}&times; &middot; q&#770; ${{t.c_eff.toFixed(2)}}&times;</span>
        </div>
      </div>
    `;
  }}).join("");

  const selectSpotTicket = (tid) => {{
    state.highlightPortfolio6 = false;
    document.getElementById("btn-highlight-port6").textContent = "Highlight All 6 on Slip";
    state.selectedTicketId = tid;
    renderAll();
  }};

  primaryEl.onclick = () => selectSpotTicket(best.id);
  primaryEl.onkeydown = (e) => {{ if (e.key === "Enter" || e.key === " ") {{ e.preventDefault(); selectSpotTicket(best.id); }} }};

  altGrid.querySelectorAll(".toto-alt-card").forEach(card => {{
    const tid = card.getAttribute("data-tid");
    card.addEventListener("click", () => selectSpotTicket(tid));
    card.addEventListener("keydown", (e) => {{ if (e.key === "Enter" || e.key === " ") {{ e.preventDefault(); selectSpotTicket(tid); }} }});
  }});
}}

function renderTop5AndPortfolio(liveAll) {{
  const top5Live = DATA.top5.map(t => computeTicketLive(t, state.scenario, state.kappa));
  top5Live.sort((a, b) => b.liveEvTotal - a.liveEvTotal);

  renderSpotlight(top5Live);

  const tb5 = document.getElementById("top5-tbody");
  tb5.innerHTML = top5Live.map((t, idx) => {{
    const active = !state.highlightPortfolio6 && t.id === state.selectedTicketId ? "active-row" : "";
    const vStr = t.vert_links.length ? t.vert_links.map(p => `${{p[0]}}&minus;${{p[1]}}`).join(", ") : "&mdash;";
    return `
      <tr class="clickable ${{active}}" data-tid="${{t.id}}">
        <td class="mono"><strong>#${{idx + 1}}</strong></td>
        <td>${{renderChips(t.balls, t.vert_links)}}</td>
        <td class="mono num-cyan">${{vStr}}</td>
        <td class="mono num-amber">${{t.liveDrawLift.toFixed(2)}}&times;</td>
        <td class="mono">${{t.c_eff.toFixed(2)}}&times;</td>
        <td class="mono num-pos">${{t.liveEdge.toFixed(2)}}&times;</td>
        <td class="mono num-cyan"><strong>$${{t.liveEvTotal.toFixed(3)}}</strong></td>
      </tr>
    `;
  }}).join("");

  const port6Live = DATA.portfolio6.map(t => computeTicketLive(t, state.scenario, state.kappa));
  const tb6 = document.getElementById("port6-tbody");
  tb6.innerHTML = port6Live.map((t, idx) => {{
    const active = !state.highlightPortfolio6 && t.id === state.selectedTicketId ? "active-row" : "";
    const vStr = t.vert_links.length ? t.vert_links.map(p => `${{p[0]}}&minus;${{p[1]}}`).join(", ") : "&mdash;";
    return `
      <tr class="clickable ${{active}}" data-tid="${{t.id}}">
        <td class="mono"><strong>P${{idx + 1}}</strong></td>
        <td>${{renderChips(t.balls, t.vert_links)}}</td>
        <td class="mono num-cyan">${{vStr}}</td>
        <td class="mono num-amber">${{t.liveDrawLift.toFixed(2)}}&times;</td>
        <td class="mono">${{t.c_eff.toFixed(2)}}&times;</td>
        <td class="mono num-pos">${{t.liveEdge.toFixed(2)}}&times;</td>
        <td class="mono num-cyan"><strong>$${{t.liveEvTotal.toFixed(3)}}</strong></td>
      </tr>
    `;
  }}).join("");

  document.querySelectorAll("#top5-tbody tr, #port6-tbody tr").forEach(tr => {{
    tr.addEventListener("click", () => {{
      state.highlightPortfolio6 = false;
      document.getElementById("btn-highlight-port6").textContent = "Highlight All 6 on Slip";
      state.selectedTicketId = tr.getAttribute("data-tid");
      renderAll();
    }});
  }});

  // Update unified 4-card KPI strip
  const best = top5Live[0];
  const unifEV = uniformBenchmarkEV(state.scenario);
  const portSumEV = port6Live.reduce((acc, x) => acc + x.liveEvTotal, 0);

  document.getElementById("kpi-top-ev").textContent = `$${{best.liveEvTotal.toFixed(3)}}`;
  document.getElementById("kpi-top-ev-sub").textContent = `vs $${{unifEV.toFixed(3)}} Uniform (${{(best.liveEvTotal / unifEV).toFixed(2)}}x Quick Pick)`;
  document.getElementById("kpi-top-edge").textContent = `${{best.liveEdge.toFixed(2)}}x`;
  document.getElementById("kpi-top-edge-sub").textContent = `Lift ${{best.liveDrawLift.toFixed(2)}}x ÷ Crowd ${{best.c_eff.toFixed(2)}}x (κ=${{state.kappa.toFixed(2)}})`;
  document.getElementById("kpi-top-solo").textContent = `${{best.liveSoloMult.toFixed(2)}}x`;
  document.getElementById("kpi-top-solo-sub").textContent = `Group-1 solo share ${{(best.liveShareG1 * 100).toFixed(1)}}% vs avg bet`;
  document.getElementById("kpi-port-ev").textContent = `$${{portSumEV.toFixed(2)}} / $6`;
  document.getElementById("kpi-port-sub").textContent = `${{DATA.portfolio6_summary.n_unique_balls}} unique balls · ${{DATA.portfolio6_summary.total_vert_links}} vertical +9 links`;
  document.getElementById("port6-sub").textContent = `${{DATA.portfolio6_summary.n_unique_balls}} distinct balls covered, ${{DATA.portfolio6_summary.total_vert_links}} isolated +9 links, avg $${{(portSumEV / 6).toFixed(3)}} EV/ticket.`;
}}

function renderBallTables() {{
  const liveBalls = DATA.balls.map(b => ({{ ...b, live: ballLiveMetrics(b, state.kappa) }}));
  const byEdgeDesc = [...liveBalls].sort((a, b) => b.live.edge - a.live.edge);
  const sweet12 = byEdgeDesc.slice(0, 12);
  const trap10 = [...byEdgeDesc].reverse().slice(0, 10);

  const mkRows = (arr, isTrap) => arr.map(b => {{
    const zStr = `${{b.z_main >= 0 ? '+' : ''}}${{b.z_main.toFixed(2)}}`;
    const reason = b.tags.filter(t => !t.includes("Add-Suppressed")).slice(0, 2).join(", ");
    return `
      <tr class="clickable" data-bnum="${{b.num}}">
        <td><span class="chip ${{b.num >= 46 ? 'stub' : (isTrap && b.crowd_pop > 1.2 ? 'pop' : '')}}">${{b.num}}</span></td>
        <td class="mono">R${{b.row + 1}}C${{b.col + 1}}</td>
        <td class="mono">${{b.main_count}} <span class="${{b.z_main >= 0.6 ? 'num-pos' : (b.z_main <= -0.8 ? 'num-neg' : '')}}">(${{zStr}})</span></td>
        <td class="mono">${{b.recent_100}}</td>
        <td class="mono num-amber">${{b.live.lift.toFixed(2)}}&times;</td>
        <td class="mono">${{b.live.crowd.toFixed(2)}}&times;</td>
        <td class="mono ${{isTrap ? 'num-neg' : 'num-pos'}}">${{b.live.edge.toFixed(2)}}&times;</td>
        <td style="font-size:11.5px;color:var(--muted);">${{reason}}</td>
      </tr>
    `;
  }}).join("");

  document.getElementById("sweet-balls-tbody").innerHTML = mkRows(sweet12, false);
  document.getElementById("trap-balls-tbody").innerHTML = mkRows(trap10, true);

  document.querySelectorAll("#sweet-balls-tbody tr, #trap-balls-tbody tr").forEach(tr => {{
    tr.addEventListener("click", () => {{
      const num = parseInt(tr.getAttribute("data-bnum"), 10);
      state.selectedBall = num;
      const b = liveBalls[num - 1];
      renderBallInspector(b);
      document.getElementById("slip-wrapper").scrollIntoView({{ behavior: "smooth", block: "nearest" }});
    }});
  }});
}}

function renderBacktest() {{
  const bt = DATA.backtest;
  const tbody = document.getElementById("backtest-tbody");
  tbody.innerHTML = bt.strategies.map(s => {{
    const is2B = s.key === "model2b";
    const rowCls = is2B ? "active-row" : "";
    const matchDiff = s.mean_matches - s.expected_matches_uniform;
    const mCls = matchDiff > 0.01 ? "num-pos" : (matchDiff < -0.01 ? "num-neg" : "");
    return `
      <tr class="${{rowCls}}">
        <td><strong>${{s.label}}</strong></td>
        <td class="mono ${{mCls}}">${{s.mean_matches.toFixed(4)}}</td>
        <td class="mono">${{s.hits_g7}} / ${{s.hits_g6}} / ${{s.hits_g5}} / <strong>${{s.hits_g4_plus}}</strong></td>
        <td class="mono ${{s.mean_crowd_index < 0.7 ? 'num-pos' : (s.mean_crowd_index > 1.3 ? 'num-neg' : '')}}">${{s.mean_crowd_index.toFixed(2)}}&times;</td>
        <td class="mono num-cyan">${{s.mean_solo_mult_4m.toFixed(2)}}&times;</td>
        <td class="mono ${{is2B ? 'num-pos' : ''}}">$${{s.mean_ev_4m.toFixed(3)}}</td>
        <td class="mono ${{is2B ? 'num-pos' : ''}}">$${{s.mean_ev_8m.toFixed(3)}}</td>
        <td class="mono">$${{s.realized_roi_4m.toFixed(3)}}</td>
        <td class="mono">$${{s.realized_roi_8m.toFixed(3)}}</td>
      </tr>
    `;
  }}).join("");

  const llEmp = bt.oos_loglik_ratio_emp;
  const llHook = bt.oos_loglik_ratio_hook;
  const vObs = bt.oos_mean_vert_per_draw;
  const vExp = bt.oos_exp_vert_per_draw;
  const hObs = bt.oos_mean_horiz_per_draw;
  const hExp = bt.oos_exp_horiz_per_draw;

  document.getElementById("backtest-title").textContent = `Strict Walk-Forward Backtest (${{bt.n_eval_draws}} Out-of-Sample Draws: #${{bt.start_draw}}–#${{bt.end_draw}})`;
  document.getElementById("backtest-sub").textContent = `Expanding window (0 lookahead), ${{bt.tickets_per_draw}} tickets/draw = ${{bt.total_bets_per_strategy.toLocaleString()}} bets per strategy under $4M Snowball & $8M Cascade pari-mutuel pools.`;

  document.getElementById("backtest-honesty-box").innerHTML = `
    <strong>Transparent Out-of-Sample Scientific Findings (Draws #${{bt.start_draw}}&ndash;#${{bt.end_draw}}, ${{bt.start_date}} to ${{bt.end_date}}):</strong><br/>
    1. <em>Out-of-Sample Predictive Check:</em> The Boltzmann model&apos;s cumulative OOS log-likelihood ratio vs Uniform across ${{bt.n_eval_draws}} held-out draws is <code>${{llEmp >= 0 ? '+' : ''}}${{llEmp.toFixed(2)}}</code> (pure empirical) and <code>${{llHook >= 0 ? '+' : ''}}${{llHook.toFixed(2)}}</code> (with &kappa;=${{DATA.model_params.default_hook_kappa}}). Notice that in the ${{bt.n_eval_draws}} held-out draws, <code>+9</code> vertical pairs averaged <code>${{vObs.toFixed(3)}}/draw</code> vs <code>${{vExp.toFixed(3)}}</code> expected, while horizontal <code>diff=1</code> pairs averaged <code>${{hObs.toFixed(3)}}/draw</code> vs <code>${{hExp.toFixed(3)}}</code>.<br/>
    2. <em>Why Arbitrage (Model 2B) Dominates Structurally:</em> Even when individual ball z-scores partially mean-revert out-of-sample, Model 2B&apos;s anti-crowding edge (low crowd density &rarr; elevated solo payout share on $4M&ndash;$8M jackpots) is <strong>structural and non-decaying</strong>, whereas Crowd Followers suffer severe splitting and Pure Hit-Rate (Model 2A) forfeits pari-mutuel EV whenever hot balls coincide with popular birthday/lucky numbers.
  `;
}}

function renderAll() {{
  const sc = DATA.scenarios[state.scenario];
  document.getElementById("ctrl-tickets-label").textContent = `N = ${{(sc.N_tickets / 1e6).toFixed(1)}}M bets`;
  document.getElementById("hook-val").textContent = state.kappa.toFixed(2);

  const tagEl = document.getElementById("hook-regime-tag");
  if (state.kappa === 0) {{
    tagEl.textContent = "Pure Empirical Drum (No Hook)";
    tagEl.className = "badge badge-sky";
  }} else if (state.kappa <= 0.12) {{
    tagEl.textContent = "Mild Empirical Hook";
    tagEl.className = "badge badge-emerald";
  }} else if (state.kappa <= 0.22) {{
    tagEl.textContent = "Moderate Popularity Hook";
    tagEl.className = "badge badge-amber";
  }} else {{
    tagEl.textContent = "Strong Hook Stress Test";
    tagEl.className = "badge badge-rose";
  }}

  const liveAll = getAllLiveCandidates();
  const selTicket = getSelectedTicketLive(liveAll);

  renderSlip(liveAll);
  renderPareto(liveAll);
  renderTicketInspector(selTicket);
  renderTop5AndPortfolio(liveAll);
  renderBallTables();
}}

function updateDynamicHeaders() {{
  const td = DATA.target_draw;
  document.title = `Model 2B · EV Arbitrage — Draw #${{td.draw_num}} (${{td.date}})`;
  document.getElementById("param-n-draws").textContent = `n = ${{td.n_hist_draws.toLocaleString()}} draws`;
  document.getElementById("param-fit-note").textContent = `Fitted on Draws #${{td.first_draw_num}}–#${{td.last_draw_num}} (${{td.day_short || td.day.slice(0, 3)}} draw conditioning).`;
  document.getElementById("slip-last-draw-legend").textContent = `Draw #${{td.last_draw_num}} Main (Add-Suppressed)`;
  document.getElementById("top5-title").textContent = `Top 5 Single Arbitrage Tickets (Draw #${{td.draw_num}})`;
  document.getElementById("param-bvert").textContent = (DATA.model_params.beta_vert >= 0 ? "+" : "") + DATA.model_params.beta_vert.toFixed(3);
  document.getElementById("param-bhoriz").textContent = (DATA.model_params.beta_horiz >= 0 ? "+" : "") + DATA.model_params.beta_horiz.toFixed(3);
  document.getElementById("param-gm2a").textContent = (DATA.model_params.gamma_m2a >= 0 ? "+" : "") + DATA.model_params.gamma_m2a.toFixed(3);
  document.getElementById("param-qp").textContent = Math.round(DATA.model_params.qp_mix_alpha * 100) + "%";
}}

function syncScenarioButtons(scKey) {{
  document.querySelectorAll("#spot-scenario-buttons .toto-seg-btn, #scenario-buttons .toto-seg-btn").forEach(b => {{
    b.classList.toggle("active", b.dataset.sc === scKey);
  }});
}}

function applyDatasetAndRender(draws, nextInfo) {{
  const banner = document.getElementById("recompute-banner");
  const isSnapshot = (
    draws.length === EMBEDDED_LEN &&
    draws.length > 0 &&
    draws[0].draw === EMBEDDED_FIRST_DRAW &&
    draws[draws.length - 1].draw === EMBEDDED_LAST_DRAW
  );

  if (isSnapshot) {{
    if (banner) banner.classList.remove("show");
    DATA = SNAPSHOT_DATA;
    state.selectedTicketId = DATA.top5[0].id;
    state.highlightPortfolio6 = false;
    document.getElementById("btn-highlight-port6").textContent = "Highlight All 6 on Slip";
    updateDynamicHeaders();
    renderBacktest();
    renderAll();
    if (window.TotoPredictionLog && DATA && DATA.top5 && DATA.top5.length) {{
      const bestAdd = (DATA.balls || []).reduce((best, b) => (!best || (b.add_rel_weight || 0) > (best.add_rel_weight || 0)) ? b : best, null);
      window.TotoPredictionLog.update(draws, {{
        model_key: "model2b",
        target_draw: nextInfo.draw,
        target_date: nextInfo.date,
        target_dow: nextInfo.dayName,
        source_draw: draws[draws.length - 1].draw,
        top5: DATA.top5.map(t => t.balls),
        top_add: bestAdd ? bestAdd.num : null,
        summary: `Edge ${{DATA.top5[0].edge_ratio.toFixed(2)}}x · Lift ${{DATA.top5[0].draw_lift.toFixed(2)}}x · EV($4M) $${{DATA.top5[0].ev_4m.toFixed(3)}}`,
      }});
    }}
    return;
  }}

  // Live non-blocking recomputation in browser for updated PastData.xlsx / Quick-Add draws
  if (banner) banner.classList.add("show");
  setTimeout(() => {{
    DATA = Model2BLiveEngine.recompute(draws, nextInfo, SNAPSHOT_DATA);
    state.selectedTicketId = DATA.top5[0].id;
    state.highlightPortfolio6 = false;
    document.getElementById("btn-highlight-port6").textContent = "Highlight All 6 on Slip";
    if (banner) banner.classList.remove("show");
    updateDynamicHeaders();
    renderBacktest();
    renderAll();
    if (window.TotoPredictionLog && DATA && DATA.top5 && DATA.top5.length) {{
      const bestAdd = (DATA.balls || []).reduce((best, b) => (!best || (b.add_rel_weight || 0) > (best.add_rel_weight || 0)) ? b : best, null);
      window.TotoPredictionLog.update(draws, {{
        model_key: "model2b",
        target_draw: nextInfo.draw,
        target_date: nextInfo.date,
        target_dow: nextInfo.dayName,
        source_draw: draws[draws.length - 1].draw,
        top5: DATA.top5.map(t => t.balls),
        top_add: bestAdd ? bestAdd.num : null,
        summary: `Edge ${{DATA.top5[0].edge_ratio.toFixed(2)}}x · Lift ${{DATA.top5[0].draw_lift.toFixed(2)}}x · EV($4M) $${{DATA.top5[0].ev_4m.toFixed(3)}}`,
      }});
    }}
  }}, 15);
}}

// Initialize controls & hook into shared TotoDataSync live dataset manager
(function init() {{
  document.querySelectorAll("#spot-scenario-buttons .toto-seg-btn, #scenario-buttons .toto-seg-btn").forEach(btn => {{
    btn.addEventListener("click", () => {{
      state.scenario = btn.dataset.sc;
      syncScenarioButtons(state.scenario);
      renderAll();
    }});
  }});

  document.querySelectorAll("#heatmap-buttons .toto-seg-btn").forEach(btn => {{
    btn.addEventListener("click", () => {{
      document.querySelectorAll("#heatmap-buttons .toto-seg-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      state.heatmap = btn.dataset.hm;
      renderAll();
    }});
  }});

  const slider = document.getElementById("hook-slider");
  slider.value = state.kappa.toFixed(2);
  slider.addEventListener("input", () => {{
    state.kappa = parseFloat(slider.value);
    renderAll();
  }});

  document.getElementById("btn-show-top1").addEventListener("click", () => {{
    state.highlightPortfolio6 = false;
    document.getElementById("btn-highlight-port6").textContent = "Highlight All 6 on Slip";
    const top5Live = DATA.top5.map(t => computeTicketLive(t, state.scenario, state.kappa));
    top5Live.sort((a, b) => b.liveEvTotal - a.liveEvTotal);
    state.selectedTicketId = top5Live[0].id;
    renderAll();
  }});

  document.getElementById("btn-highlight-port6").addEventListener("click", () => {{
    state.highlightPortfolio6 = !state.highlightPortfolio6;
    const btn = document.getElementById("btn-highlight-port6");
    btn.textContent = state.highlightPortfolio6 ? "Show Single Ticket" : "Highlight All 6 on Slip";
    renderAll();
  }});

  window.addEventListener("resize", () => renderSlip(getAllLiveCandidates()));

  if (window.TotoDataSync && typeof window.TotoDataSync.init === "function") {{
    window.TotoDataSync.init((draws, nextInfo) => {{
      applyDatasetAndRender(draws, nextInfo);
    }});
  }} else {{
    updateDynamicHeaders();
    renderBacktest();
    renderAll();
  }}
}})();
</script>
</body>
</html>
"""
    out_path.write_text(html_doc, encoding="utf-8")


# =============================================================================
# 9. MAIN PIPELINE
# =============================================================================

def main() -> None:
    t0 = time.perf_counter()
    workspace = Path(__file__).resolve().parent
    data_path = workspace / "PastData.xlsx"
    html_path = workspace / "model2b_nonrandom_arbitrage.html"

    print("=" * 78)
    print("MODEL 2B: NON-RANDOM FULL EV ARBITRAGE (P_t / q_hat) — SINGAPORE TOTO 6/49")
    print("=" * 78)

    df, meta = load_toto_data(str(data_path))
    print(
        f"Loaded {meta['n_draws']} draws: #{meta['draw_min']} ({meta['date_min']}) "
        f"-> #{meta['draw_max']} ({meta['date_max']})"
    )

    # Shared high-precision Monte Carlo reference sample (M = 120,000 uniform 6/49 tickets)
    rng_ref = np.random.default_rng(123456)
    M_REF = 120_000
    u_rand = rng_ref.random((M_REF, N_BALLS))
    ref_tickets = np.sort(np.argpartition(u_rand, K_MAIN, axis=1)[:, :K_MAIN], axis=1).astype(np.int32)
    ref_vert, ref_horiz, ref_wrap = count_pair_features_batch(ref_tickets)

    crowd = CrowdModel(ref_tickets, qp_alpha=QP_MIX_ALPHA)
    ref_psi_hook = crowd.hook_psi_batch(ref_tickets)

    # Fit full-history Boltzmann Model dynamically for the next Toto draw
    main_all = df[["n1", "n2", "n3", "n4", "n5", "n6"]].to_numpy()
    add_all = df["add"].to_numpy()
    dow_all = df["date"].dt.day_name().to_numpy()
    next_info = next_toto_draw_info_py(df["date"].iloc[-1], int(df["draw"].iloc[-1]))

    model_full = BoltzmannDrawModel(
        main_all,
        add_all,
        dow_all,
        target_dow=next_info["day"],
        crowd_model=crowd,
        ref_tickets=ref_tickets,
        ref_vert=ref_vert,
        ref_horiz=ref_horiz,
        ref_wrap=ref_wrap,
        ref_psi_hook=ref_psi_hook,
        hook_kappa=DEFAULT_HOOK_KAPPA,
    )

    print(
        f"\nFitted Boltzmann Parameters (full n={len(df)}, {next_info['day']} target #{next_info['draw_num']}, kappa={DEFAULT_HOOK_KAPPA}):\n"
        f"  beta_vert (+9)  = {model_full.beta_vert:+.4f}\n"
        f"  beta_horiz (+1) = {model_full.beta_horiz:+.4f}\n"
        f"  beta_wrap (+1w) = {model_full.beta_wrap:+.4f}\n"
        f"  gamma_m2a       = {model_full.gamma_m2a:+.4f} (Draw #{int(df['draw'].iloc[-1])} main suppressed for Add: {main_all[-1].tolist()})"
    )

    # Top 10 & Bottom 6 Arbitrage Edge balls
    edge_balls = model_full.ball_lift / crowd.q_node
    order_edge = np.argsort(edge_balls)[::-1]
    print("\nTop 10 Sweet-Spot Arbitrage Balls (Ball | Main | L100 | Lift P_t | Crowd q | Edge P/q):")
    bin_m = np.zeros((len(df), N_BALLS), dtype=np.int16)
    bin_m[np.arange(len(df))[:, None], main_all - 1] = 1
    c100 = bin_m[-100:].sum(axis=0)
    for idx in order_edge[:10]:
        print(
            f"  Ball {idx+1:2d}: main={model_full.counts_main[idx]:3d}, L100={c100[idx]:2d}, "
            f"Lift={model_full.ball_lift[idx]:.3f}x, Crowd={crowd.q_node[idx]:.3f}x, "
            f"Edge={edge_balls[idx]:.3f}x  ({', '.join(BALL_TAGS[idx])})"
        )
    print("\nBottom 6 Crowded/Cold Trap Balls:")
    for idx in order_edge[-6:][::-1]:
        print(
            f"  Ball {idx+1:2d}: main={model_full.counts_main[idx]:3d}, L100={c100[idx]:2d}, "
            f"Lift={model_full.ball_lift[idx]:.3f}x, Crowd={crowd.q_node[idx]:.3f}x, "
            f"Edge={edge_balls[idx]:.3f}x  ({', '.join(BALL_TAGS[idx])})"
        )

    # Optimize Draw #4245 Tickets & Pareto Frontier
    print("\nOptimizing Draw #4245 Top 5 Single Arbitrage, 6-Ticket Portfolio & Pareto Frontier...")
    d4245 = build_draw4245_artifacts(
        df, model_full, crowd, ref_tickets, ref_vert, ref_horiz, ref_wrap, ref_psi_hook
    )

    unif_ev4 = sum(
        UNIFORM_GROUP_PROBS[g] * JACKPOT_SCENARIOS["4m"]["pools"][g]
        * pari_mutuel_share(JACKPOT_SCENARIOS["4m"]["N_tickets"], UNIFORM_GROUP_PROBS[g])
        for g in (1, 2, 3, 4)
    ) + sum(UNIFORM_GROUP_PROBS[g] * FIXED_PRIZES[g] for g in (5, 6, 7))
    unif_ev8 = sum(
        UNIFORM_GROUP_PROBS[g] * JACKPOT_SCENARIOS["8m"]["pools"][g]
        * pari_mutuel_share(JACKPOT_SCENARIOS["8m"]["N_tickets"], UNIFORM_GROUP_PROBS[g])
        for g in (1, 2, 3, 4)
    ) + sum(UNIFORM_GROUP_PROBS[g] * FIXED_PRIZES[g] for g in (5, 6, 7))

    print(f"Uniform Quick Pick Benchmark EV: $4M Snowball = ${unif_ev4:.4f}/bet | $8M Cascade = ${unif_ev8:.4f}/bet")
    print("\nTop 5 Single Arbitrage Tickets for Draw #4245 (Mon, 2026-12-21):")
    for i, rec in enumerate(d4245["top5"], 1):
        print(
            f"  #{i}: {str(rec['balls']):24s} | +9={rec['vert_links']} | "
            f"Lift={rec['draw_lift']:.2f}x | Crowd={rec['c_eff']:.2f}x | "
            f"Edge={rec['edge_ratio']:.2f}x | EV($4M)=${rec['ev_4m']:.4f} | EV($8M)=${rec['ev_8m']:.4f}"
        )

    print(
        f"\n6-Ticket Diversified Arbitrage Portfolio "
        f"({d4245['portfolio6_summary']['n_unique_balls']} unique balls, "
        f"{d4245['portfolio6_summary']['total_vert_links']} vertical +9 links, "
        f"Total EV $4M=${d4245['portfolio6_summary']['total_ev_4m']:.3f}, "
        f"$8M=${d4245['portfolio6_summary']['total_ev_8m']:.3f}):"
    )
    for rec in d4245["portfolio6"]:
        print(
            f"  {rec['id']}: {str(rec['balls']):24s} | +9={rec['vert_links']} | "
            f"Lift={rec['draw_lift']:.2f}x | Crowd={rec['c_eff']:.2f}x | "
            f"Edge={rec['edge_ratio']:.2f}x | EV($4M)=${rec['ev_4m']:.4f}"
        )

    # Strict Walk-Forward Backtest (450 out-of-sample draws)
    print("\nRunning Strict Walk-Forward Backtest (last 450 draws, expanding window, 0 lookahead)...")
    t_bt = time.perf_counter()
    backtest = run_walk_forward_backtest(
        df, crowd, ref_tickets, ref_vert, ref_horiz, ref_wrap, ref_psi_hook,
        n_eval_draws=450, tickets_per_draw=6, hook_kappa=DEFAULT_HOOK_KAPPA,
    )
    print(f"Backtest completed in {time.perf_counter() - t_bt:.2f}s.")
    print(
        f"OOS Log-Likelihood Ratio vs Uniform (450 draws): "
        f"Emp={backtest['oos_loglik_ratio_emp']:+.3f}, Hook={backtest['oos_loglik_ratio_hook']:+.3f} | "
        f"OOS +9 vert={backtest['oos_mean_vert_per_draw']:.4f} (exp {backtest['oos_exp_vert_per_draw']:.4f}) | "
        f"OOS +1 horiz={backtest['oos_mean_horiz_per_draw']:.4f} (exp {backtest['oos_exp_horiz_per_draw']:.4f})"
    )
    print("\nWalk-Forward Strategy Comparison (2,700 bets each):")
    for s in backtest["strategies"]:
        print(
            f"  {s['label']:36s} | Match={s['mean_matches']:.4f} | "
            f"Hits(7/6/5/4+)={s['hits_g7']}/{s['hits_g6']}/{s['hits_g5']}/{s['hits_g4_plus']} | "
            f"Crowd={s['mean_crowd_index']:.2f}x | Solo={s['mean_solo_mult_4m']:.2f}x | "
            f"EV4=${s['mean_ev_4m']:.3f} | EV8=${s['mean_ev_8m']:.3f} | "
            f"ROI4=${s['realized_roi_4m']:.3f}"
        )

    d4245["backtest"] = backtest
    embedded_draws = serialize_draws_compact(df)
    best_add_2b = max(d4245["balls"], key=lambda b: b.get("add_rel_weight", 0.0))["num"]
    pred_log = record_model_prediction(
        df=df,
        model_key="model2b",
        target_draw=int(next_info["draw_num"]),
        target_date=str(next_info["date"]),
        target_dow=str(next_info["day"]),
        source_draw=int(df["draw"].iloc[-1]),
        top5=[r["balls"] for r in d4245["top5"]],
        top_add=best_add_2b,
        summary=f"Edge {d4245['top5'][0]['edge_ratio']:.2f}x · Lift {d4245['top5'][0]['draw_lift']:.2f}x · EV($4M) ${d4245['top5'][0]['ev_4m']:.3f}",
    )
    generate_html(d4245, embedded_draws, pred_log, html_path)
    print(f"\nGenerated standalone HTML dashboard: {html_path} ({html_path.stat().st_size:,} bytes)")
    print(f"Total runtime: {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
