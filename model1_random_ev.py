"""Model 1 (Assumption 1: Perfectly Random 6/49 Draws)
9x6 Slip-Aware Anti-Popularity EV & Covering Optimizer for Singapore Toto.

Generates:
  - Detailed console summary of calibrated metrics and next-draw picks from PastData.xlsx
  - 100% live-recomputing, unified dark-theme offline dashboard: model1_random_ev.html
    (integrates toto_shared_ui.py + toto_live_data.py for identical look-and-feel across
     all 3 models with At-a-Glance Predicted Numbers Spotlight at the top).
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np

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

# =============================================================================
# 1. EXACT SINGAPORE TOTO 6/49 CONSTANTS & 9x6 ASYMMETRIC BET SLIP GEOMETRY
# =============================================================================

TOTAL_COMBOS = math.comb(49, 6)  # 13,983,816
P_QP = 0.45  # Market share of uniform Quick Pick tickets (45% QP / 55% Manual)
PRIZE_POOL_SHARE = 0.54  # Official 54% prize pool payout of total sales

GROUP_INFO = [
    {"group": 1, "match": "6 Main",       "ways": 1,       "type": "parimutuel", "pool_pct": 0.380, "fixed": None, "m_match": 6},
    {"group": 2, "match": "5 Main + Add", "ways": 6,       "type": "parimutuel", "pool_pct": 0.080, "fixed": None, "m_match": 5},
    {"group": 3, "match": "5 Main",       "ways": 252,     "type": "parimutuel", "pool_pct": 0.055, "fixed": None, "m_match": 5},
    {"group": 4, "match": "4 Main + Add", "ways": 630,     "type": "parimutuel", "pool_pct": 0.030, "fixed": None, "m_match": 4},
    {"group": 5, "match": "4 Main",       "ways": 12915,   "type": "fixed",      "pool_pct": 0.0,   "fixed": 50.0, "m_match": 4},
    {"group": 6, "match": "3 Main + Add", "ways": 17220,   "type": "fixed",      "pool_pct": 0.0,   "fixed": 25.0, "m_match": 3},
    {"group": 7, "match": "3 Main",       "ways": 229600,  "type": "fixed",      "pool_pct": 0.0,   "fixed": 10.0, "m_match": 3},
]

DRAW_SCENARIOS = [
    {
        "id": "normal",
        "name": "Normal Draw",
        "short": "$1M",
        "pill": "$1M Normal",
        "pool1": 1_000_000.0,
        "n_tickets": 2_800_000.0,
        "is_cascade": False,
        "desc": "Standard Monday/Thursday draw with $1M guaranteed Group 1 floor.",
    },
    {
        "id": "snowball",
        "name": "Snowball Draw",
        "short": "$4M",
        "pill": "$4M Snowball",
        "pool1": 4_000_000.0,
        "n_tickets": 7_500_000.0,
        "is_cascade": False,
        "desc": "2nd/3rd consecutive rollover with elevated retail ticket volume.",
    },
    {
        "id": "cascade",
        "name": "Cascade Draw",
        "short": "$8M Cascade",
        "pill": "$8M Cascade",
        "pool1": 8_000_000.0,
        "n_tickets": 14_000_000.0,
        "is_cascade": True,
        "desc": "4th consecutive snowball: unwon Group 1 cascades down into Group 2.",
    },
    {
        "id": "hongbao",
        "name": "Hong Bao Draw",
        "short": "$12M Hong Bao",
        "pill": "$12M Hong Bao",
        "pool1": 12_000_000.0,
        "n_tickets": 24_000_000.0,
        "is_cascade": True,
        "desc": "Annual Lunar New Year megadraw (~24M bets); severe co-winner jackpot splitting.",
    },
]


def coords_9x6(num: int) -> tuple[int, int]:
    """Return 0-indexed (row, col) on the asymmetric 9x6 Singapore Toto bet slip."""
    return (num - 1) // 9, (num - 1) % 9


# =============================================================================
# 2. EXACT 9x6 CROWD POPULARITY SURFACE u_9x6(i)
# =============================================================================

CULTURE_MULT: dict[int, float] = {
    8: 1.30, 18: 1.24, 28: 1.24, 38: 1.24, 48: 1.22,
    7: 1.22, 17: 1.08, 27: 1.08,
    9: 1.18, 19: 1.06, 29: 1.06, 39: 1.05,
    6: 1.10, 16: 1.14, 26: 1.14, 36: 1.14,
    3: 1.06, 33: 1.06,
    4: 0.72, 14: 0.68, 24: 0.72, 34: 0.72, 44: 0.64,
    40: 0.95, 41: 0.95, 42: 0.95, 43: 0.95, 45: 0.95, 46: 0.95, 47: 0.95, 49: 0.95,
}


def compute_popularity_surface() -> dict:
    """Compute exact 9x6 crowd popularity surface u_9x6(i) for i = 1..49."""
    raw_records = []
    for num in range(1, 50):
        r, c = coords_9x6(num)

        if num <= 12:
            f_bday = 1.42
            bday_label = "Month+Day (1-12)"
        elif num <= 31:
            f_bday = 1.20
            bday_label = "Calendar Day (13-31)"
        else:
            f_bday = 0.72
            bday_label = "Non-Birthday (32-49)"

        dist2 = ((r - 2.0) / 1.85) ** 2 + ((c - 4.0) / 3.40) ** 2
        gauss = 0.86 + 0.36 * math.exp(-0.5 * dist2)

        if r == 5:
            zone_mult = 0.76
            if num == 49:
                zone_mult *= 0.93
            zone_label = "Row 6 Stub (46-49)"
        elif r == 4 and c >= 4:
            zone_mult = 0.79
            zone_label = "VOID-Adjacent (41-45)"
        elif r in (1, 2, 3) and 2 <= c <= 6:
            zone_mult = 1.06
            zone_label = "Visual Center (R2-4, C3-7)"
        else:
            zone_mult = 0.93
            zone_label = "Outer Perimeter"

        f_spatial = gauss * zone_mult
        f_culture = CULTURE_MULT.get(num, 1.00)
        if f_culture >= 1.14:
            cult_label = "Auspicious (Lucky)"
        elif f_culture > 1.00:
            cult_label = "Mildly Lucky"
        elif f_culture <= 0.75:
            cult_label = "Tetraphobia (*4)"
        elif f_culture < 1.00:
            cult_label = "40s Mild Discount"
        else:
            cult_label = "Neutral"

        w_raw = f_bday * f_spatial * f_culture
        raw_records.append({
            "num": num,
            "row": r,
            "col": c,
            "f_bday": round(f_bday, 4),
            "f_spatial": round(f_spatial, 4),
            "f_culture": round(f_culture, 4),
            "w_raw": w_raw,
            "bday_label": bday_label,
            "zone_label": zone_label,
            "cult_label": cult_label,
        })

    mean_raw = float(np.mean([rec["w_raw"] for rec in raw_records]))
    u_vec = np.empty(49, dtype=float)
    for rec in raw_records:
        u_val = rec["w_raw"] / mean_raw
        rec["u"] = round(u_val, 6)
        u_vec[rec["num"] - 1] = u_val

    return {"u_vec": u_vec, "mean_raw": mean_raw, "records": raw_records}


# =============================================================================
# 3. COMBINATION PATTERN CROWDING PENALTY phi_pattern(S) & CALIBRATION
# =============================================================================

def longest_ap_length(nums: Sequence[int]) -> int:
    n = len(nums)
    num_set = set(nums)
    best = 2
    for i in range(n):
        for j in range(i + 1, n):
            d = nums[j] - nums[i]
            length = 2
            nxt = nums[j] + d
            while nxt in num_set:
                length += 1
                nxt += d
            if length > best:
                best = length
    return best


def evaluate_pattern_penalty(
    ticket: Sequence[int],
    prev_main: set[int],
    prev_add: int,
) -> tuple[float, list[dict]]:
    """Compute exact 9x6 bet slip combination pattern crowding multiplier phi_pattern(S)."""
    nums = sorted(int(x) for x in ticket)
    rc = [coords_9x6(x) for x in nums]
    num_set = set(nums)

    phi = 1.0
    tags: list[dict] = []

    vert_left = 0
    vert_right = 0
    col_counts = [0] * 9
    row_counts = [0] * 6
    for x, (r, c) in zip(nums, rc):
        col_counts[c] += 1
        row_counts[r] += 1
        if x + 9 in num_set:
            if c < 4:
                vert_left += 1
            else:
                vert_right += 1

    max_col = max(col_counts)
    distinct_cols = sum(1 for cnt in col_counts if cnt > 0)

    if vert_left > 0:
        mult = 1.32 ** vert_left
        phi *= mult
        tags.append({"label": f"Col 1-4 Vertical (+9) ×{vert_left}", "mult": round(mult, 3), "kind": "warn"})
    if vert_right > 0:
        mult = 1.22 ** vert_right
        phi *= mult
        tags.append({"label": f"Col 5-9 Vertical (+9) ×{vert_right}", "mult": round(mult, 3), "kind": "warn"})
    if max_col >= 3:
        mult = 1.35 ** (max_col - 2)
        phi *= mult
        tags.append({"label": f"Same-Column Stack ({max_col} in 1 col)", "mult": round(mult, 3), "kind": "warn"})
    if distinct_cols <= 2:
        phi *= 1.80
        tags.append({"label": f"Ultra-Narrow Columns ({distinct_cols} cols)", "mult": 1.80, "kind": "warn"})

    horiz_adj = 0
    wrap_adj = 0
    max_horiz_run = 1
    cur_run = 1
    for idx in range(5):
        a, b = nums[idx], nums[idx + 1]
        ra, ca = rc[idx]
        rb, cb = rc[idx + 1]
        if ra == rb and cb == ca + 1:
            horiz_adj += 1
            cur_run += 1
            if cur_run > max_horiz_run:
                max_horiz_run = cur_run
        else:
            cur_run = 1
            if b - a == 1 and ra != rb:
                wrap_adj += 1

    if horiz_adj > 0:
        mult = 1.18 ** horiz_adj
        phi *= mult
        tags.append({"label": f"Same-Row Run (+1) ×{horiz_adj}", "mult": round(mult, 3), "kind": "warn"})
    if max_horiz_run >= 3:
        mult = 1.45 ** (max_horiz_run - 2)
        phi *= mult
        tags.append({"label": f"Contiguous Row Streak (len {max_horiz_run})", "mult": round(mult, 3), "kind": "warn"})
    if wrap_adj > 0:
        mult = 0.92 ** wrap_adj
        phi *= mult
        tags.append({"label": f"Row-Wrap Adjacent ×{wrap_adj} (Overlooked)", "mult": round(mult, 3), "kind": "good"})

    max_row = max(row_counts)
    if max_row >= 4:
        mult = 1.28 ** (max_row - 3)
        phi *= mult
        tags.append({"label": f"Heavy Single-Row ({max_row} in 1 row)", "mult": round(mult, 3), "kind": "warn"})

    diag_se = 0
    diag_sw = 0
    diag_chain = 1
    for x, (r, c) in zip(nums, rc):
        if c < 8 and (x + 10) in num_set:
            diag_se += 1
        if c > 0 and (x + 8) in num_set:
            diag_sw += 1
        l_se = 1
        cx, cc = x, c
        while cc < 8 and (cx + 10) in num_set:
            l_se += 1
            cx += 10
            cc += 1
        l_sw = 1
        cx, cc = x, c
        while cc > 0 and (cx + 8) in num_set:
            l_sw += 1
            cx += 8
            cc -= 1
        diag_chain = max(diag_chain, l_se, l_sw)

    diag_total = diag_se + diag_sw
    if diag_total >= 2:
        mult = 1.26 ** (diag_total - 1)
        phi *= mult
        tags.append({"label": f"9×6 Diagonal Links ×{diag_total}", "mult": round(mult, 3), "kind": "warn"})
    if diag_chain >= 3:
        mult = 1.60 ** (diag_chain - 2)
        phi *= mult
        tags.append({"label": f"Diagonal Line (len {diag_chain})", "mult": round(mult, 3), "kind": "warn"})

    l_ap = longest_ap_length(nums)
    ap_map = {3: 1.12, 4: 1.45, 5: 2.40, 6: 6.00}
    if l_ap in ap_map:
        mult = ap_map[l_ap]
        phi *= mult
        tags.append({"label": f"Arithmetic Progression (len {l_ap})", "mult": mult, "kind": "warn"})

    last_digits = [0] * 10
    for x in nums:
        last_digits[x % 10] += 1
    max_ld = max(last_digits)
    if max_ld >= 3:
        mult = 1.25 ** (max_ld - 2)
        phi *= mult
        tags.append({"label": f"Shared Last Digit ×{max_ld}", "mult": round(mult, 3), "kind": "warn"})

    if all(cnt == 1 for cnt in row_counts):
        phi *= 1.24
        tags.append({"label": "Neat 1-Per-Row Spread (6 rows)", "mult": 1.24, "kind": "warn"})
    elif all(cnt >= 1 for cnt in row_counts[:5]):
        phi *= 1.10
        tags.append({"label": "All 5 Main Rows Occupied", "mult": 1.10, "kind": "warn"})

    echo_main = sum(1 for x in nums if x in prev_main)
    echo_add = 1 if prev_add in num_set else 0
    if echo_main == 6:
        phi *= 15.0
        tags.append({"label": "Exact Last-Draw Replay Trap!", "mult": 15.0, "kind": "warn"})
    elif echo_main >= 3:
        mult = (1.08 ** echo_main) * (1.50 ** (echo_main - 2))
        phi *= mult
        tags.append({"label": f"Heavy Last-Draw Echo ({echo_main}/6)", "mult": round(mult, 3), "kind": "warn"})
    elif echo_main >= 1:
        mult = 1.08 ** echo_main
        phi *= mult
        tags.append({"label": f"Last-Draw Echo ({echo_main}/6)", "mult": round(mult, 3), "kind": "warn"})
    if echo_add:
        phi *= 1.05
        tags.append({"label": f"Echoes Last Add ({prev_add})", "mult": 1.05, "kind": "warn"})

    if nums[-1] <= 31:
        phi *= 1.40
        tags.append({"label": "All-Birthday Ticket (≤31)", "mult": 1.40, "kind": "warn"})
    if sum(nums) <= 115:
        phi *= 1.20
        tags.append({"label": f"Low-Sum Crowd Zone (Sum={sum(nums)})", "mult": 1.20, "kind": "warn"})

    if not tags:
        tags.append({"label": "Clean Anti-Pattern Geometry", "mult": 1.0, "kind": "good"})

    return phi, tags


def raw_manual_score(ticket: Sequence[int], u_vec: np.ndarray, prev_main: set[int], prev_add: int) -> tuple[float, float, float, list[dict]]:
    u_prod = 1.0
    for x in ticket:
        u_prod *= float(u_vec[x - 1])
    phi, tags = evaluate_pattern_penalty(ticket, prev_main, prev_add)
    return u_prod * phi, u_prod, phi, tags


def calibrate_z_man(u_vec: np.ndarray, prev_main: set[int], prev_add: int, n_samples: int = 80_000, seed: int = 2026) -> dict:
    """Monte Carlo calibration of Z_man so E_uniform[q_manual(S)] = 1.0 and E_uniform[q_rel(S)] = 1.0."""
    rng = np.random.default_rng(seed)
    rand_u = rng.random((n_samples, 49))
    picks = np.argpartition(rand_u, 6, axis=1)[:, :6] + 1
    picks.sort(axis=1)

    raw_vals = np.empty(n_samples, dtype=float)
    for idx in range(n_samples):
        raw_m, _, _, _ = raw_manual_score(picks[idx], u_vec, prev_main, prev_add)
        raw_vals[idx] = raw_m

    z_man = float(np.mean(raw_vals))
    q_man_samples = raw_vals / z_man
    q_rel_samples = P_QP + (1.0 - P_QP) * q_man_samples

    return {
        "z_man": round(z_man, 6),
        "n_samples": n_samples,
        "q_rel_mean": round(float(np.mean(q_rel_samples)), 4),
        "q_rel_median": round(float(np.median(q_rel_samples)), 4),
        "q_rel_p05": round(float(np.percentile(q_rel_samples, 5)), 4),
        "q_rel_p95": round(float(np.percentile(q_rel_samples, 95)), 4),
        "q_rel_p99": round(float(np.percentile(q_rel_samples, 99)), 4),
    }


def score_ticket(ticket: Sequence[int], u_vec: np.ndarray, z_man: float, prev_main: set[int], prev_add: int) -> dict:
    nums = sorted(int(x) for x in ticket)
    raw_m, u_prod, phi, tags = raw_manual_score(nums, u_vec, prev_main, prev_add)
    q_manual = raw_m / z_man
    q_rel = P_QP + (1.0 - P_QP) * q_manual
    solo_mult = 1.0 / q_rel
    if q_rel <= 0.49:
        grade = "S+"
    elif q_rel <= 0.54:
        grade = "A+"
    elif q_rel <= 0.65:
        grade = "A"
    elif q_rel <= 0.85:
        grade = "B"
    elif q_rel <= 1.15:
        grade = "C"
    elif q_rel <= 2.00:
        grade = "D"
    else:
        grade = "F"
    return {
        "nums": nums,
        "sum": sum(nums),
        "u_mean": float(np.mean([u_vec[x - 1] for x in nums])),
        "u_prod": float(u_prod),
        "phi_pattern": float(phi),
        "q_manual": float(q_manual),
        "q_rel": float(q_rel),
        "solo_mult": float(solo_mult),
        "grade": grade,
        "tags": tags,
    }


# =============================================================================
# 4. PARI-MUTUEL EV SIMULATOR & PYTHON SNAPSHOT VERIFICATION
# =============================================================================

def poisson_split_factor(lam: float) -> float:
    if lam < 1e-9:
        return 1.0 - 0.5 * lam
    return (1.0 - math.exp(-lam)) / lam


def compute_ticket_ev(q_manual: float, pool1: float, n_tickets: float, is_cascade: bool = False) -> dict:
    total_prize_pool = PRIZE_POOL_SHARE * n_tickets
    p_no_g1 = math.exp(-n_tickets / TOTAL_COMBOS) if is_cascade else 0.0
    cascade_to_g2 = pool1 * p_no_g1 if is_cascade else 0.0

    ev_total = 0.0
    ev_g1 = 0.0
    ev_fixed = 0.0
    g1_split = 1.0
    for g in GROUP_INFO:
        prob = g["ways"] / TOTAL_COMBOS
        if g["type"] == "parimutuel":
            q_g = P_QP + (1.0 - P_QP) * (q_manual ** (g["m_match"] / 6.0))
            lam_g = n_tickets * prob * q_g
            split_g = poisson_split_factor(lam_g)
            if g["group"] == 1:
                pool_g = pool1
                g1_split = split_g
            elif g["group"] == 2:
                pool_g = g["pool_pct"] * total_prize_pool + cascade_to_g2
            else:
                pool_g = g["pool_pct"] * total_prize_pool
            ev_g = prob * pool_g * split_g
            if g["group"] == 1:
                ev_g1 = ev_g
        else:
            ev_g = prob * float(g["fixed"])
            ev_fixed += ev_g
        ev_total += ev_g
    return {"ev_total": ev_total, "ev_g1": ev_g1, "ev_fixed": ev_fixed, "g1_split_factor": g1_split}


def generate_top5_python(u_vec: np.ndarray, z_man: float, prev_main: set[int], prev_add: int, pool_size: int = 22, max_overlap: int = 3) -> list[dict]:
    ranked_balls = [int(i + 1) for i in np.argsort(u_vec)]
    candidate_pool = sorted(ranked_balls[:pool_size])
    scored_all = []
    for comb in itertools.combinations(candidate_pool, 6):
        raw_m, _, _, _ = raw_manual_score(comb, u_vec, prev_main, prev_add)
        scored_all.append((raw_m, comb))
    scored_all.sort(key=lambda x: x[0])

    selected: list[dict] = []
    selected_sets: list[set[int]] = []
    for _, comb in scored_all:
        cset = set(comb)
        if all(len(cset & s) <= max_overlap for s in selected_sets):
            sc = score_ticket(comb, u_vec, z_man, prev_main, prev_add)
            sc["rank"] = len(selected) + 1
            selected.append(sc)
            selected_sets.append(cset)
            if len(selected) == 5:
                break
    return selected


# =============================================================================
# 5. UNIFIED LIVE SELF-CONTAINED HTML DASHBOARD GENERATOR
# =============================================================================

def build_html_dashboard(static_config: dict, embedded_draws: list[list], pred_log: dict) -> str:
    """Render 100% offline, dynamically recomputing HTML/CSS/JS dashboard using shared UI system."""
    config_json = json.dumps(static_config, separators=(",", ":"))
    live_js = build_live_data_js(embedded_draws)
    pred_log_js = build_prediction_log_js("model1", pred_log)
    pred_log_html = render_prediction_log_html()
    shared_css = build_shared_ui_css("model1")
    unified_nav = render_unified_nav("model1")

    spot_controls_html = (
        '<div class="toto-seg" id="spotScenarioSeg" role="group" aria-label="Jackpot Tier">'
        '<button type="button" class="toto-seg-btn" data-scen="normal">$1M</button>'
        '<button type="button" class="toto-seg-btn" data-scen="snowball">$4M</button>'
        '<button type="button" class="toto-seg-btn" data-scen="cascade">$8M Cascade</button>'
        '<button type="button" class="toto-seg-btn active" data-scen="hongbao">$12M Hong Bao</button>'
        '</div>'
    )
    spotlight_html = render_spotlight_shell("model1", spot_controls_html)
    footer_html = render_unified_footer(
        "Model 1: 9×6 Slip-Aware Anti-Popularity EV &amp; Covering Optimizer · Live PastData Engine"
    )

    template = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Model 1 · Random EV — Singapore Toto Quantitative Suite</title>
<style>
__SHARED_UI_CSS__
__LIVE_DATA_CSS__
__PRED_LOG_CSS__

/* ============================================================================
   MODEL 1 SPECIFIC DARK-THEME COMPONENTS (9x6 BET SLIP, SCORER, WHEEL, EV)
   ============================================================================ */
.mono { font-family: var(--font-mono); font-variant-numeric: tabular-nums; }

.equal-two {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 18px;
}
.wheel-grid {
  display: grid;
  grid-template-columns: minmax(0, 1.15fr) minmax(0, 0.85fr);
  gap: 18px;
  align-items: start;
}
@media (max-width: 1020px) {
  .equal-two, .wheel-grid { grid-template-columns: 1fr; }
}

/* Action Pill Buttons */
.m1-btn {
  appearance: none;
  border: 1px solid var(--border-strong);
  background: var(--surface-2);
  color: var(--text-soft);
  font-size: 11.5px;
  font-weight: 600;
  padding: 6px 11px;
  border-radius: 7px;
  cursor: pointer;
  transition: all 0.14s ease;
}
.m1-btn:hover { background: var(--surface-3); color: #ffffff; border-color: rgba(148,163,184,0.55); }
.m1-btn.accent {
  background: var(--accent-soft);
  border-color: var(--accent-border);
  color: #6ee7b7;
}
.m1-btn.accent:hover { background: rgba(16,185,129,0.24); color: #ffffff; }
.m1-btn.danger {
  background: rgba(239, 68, 68, 0.14);
  border-color: rgba(248, 113, 113, 0.38);
  color: #fca5a5;
}
.m1-btn.danger:hover { background: rgba(239, 68, 68, 0.24); color: #ffffff; }

/* Exact 9x6 Asymmetric Singapore Toto Bet Slip (Dark Theme) */
.slip-shell {
  background: linear-gradient(180deg, #0b1222 0%, #09101f 100%);
  border: 1.5px solid rgba(244, 63, 94, 0.48);
  border-radius: 12px;
  padding: 14px;
  box-shadow: inset 0 0 0 1px rgba(244, 63, 94, 0.12);
}
.slip-banner {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 10px;
  padding-bottom: 8px;
  border-bottom: 1px solid rgba(244, 63, 94, 0.28);
  gap: 8px;
  flex-wrap: wrap;
}
.slip-logo {
  font-weight: 800;
  font-size: 12.5px;
  letter-spacing: 0.06em;
  color: #fda4af;
}
.slip-tag {
  font-size: 10.5px;
  font-weight: 700;
  color: #fecdd3;
  background: rgba(244, 63, 94, 0.18);
  border: 1px solid rgba(244, 63, 94, 0.32);
  padding: 2px 8px;
  border-radius: 5px;
}
.slip-grid {
  display: grid;
  grid-template-columns: 30px repeat(9, minmax(0, 1fr));
  gap: 5px;
  align-items: stretch;
}
.slip-col-hdr {
  text-align: center;
  font-size: 10px;
  font-weight: 700;
  color: #fda4af;
  padding-bottom: 2px;
}
.slip-row-hdr {
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 10px;
  font-weight: 700;
  color: #fda4af;
}
.slip-cell {
  position: relative;
  border: 1.5px solid rgba(244, 63, 94, 0.34);
  border-radius: 7px;
  padding: 6px 2px 5px;
  text-align: center;
  cursor: pointer;
  user-select: none;
  transition: transform 0.1s ease, box-shadow 0.14s ease, border-color 0.14s ease;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  min-height: 48px;
}
.slip-cell:hover {
  transform: translateY(-1px);
  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.45);
  z-index: 2;
}
.slip-cell .num {
  font-size: 14.5px;
  font-weight: 800;
  line-height: 1.1;
}
.slip-cell .sub {
  font-size: 9.5px;
  font-weight: 700;
  margin-top: 2px;
  opacity: 0.92;
}
.slip-cell.selected {
  border: 2.5px solid #ffffff !important;
  box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.72), 0 6px 14px rgba(0, 0, 0, 0.5) !important;
  transform: scale(1.05);
  z-index: 3;
}
.slip-cell.selected::after {
  content: "";
  position: absolute;
  top: 3px; right: 3px;
  width: 7px; height: 7px;
  border-radius: 50%;
  background: #ffffff;
  box-shadow: 0 0 4px rgba(0,0,0,0.6);
}
.slip-cell.wheel-hl {
  outline: 2px dashed #38bdf8;
  outline-offset: -3px;
}
.slip-cell.last-draw-dot::before {
  content: "★";
  position: absolute;
  top: 1px; left: 3px;
  font-size: 8px;
  color: #facc15;
  text-shadow: 0 1px 2px rgba(0,0,0,0.75);
}
.void-cutout {
  grid-column: 6 / span 5;
  border: 1.5px dashed rgba(244, 63, 94, 0.65);
  border-radius: 8px;
  background: repeating-linear-gradient(
    -45deg,
    rgba(159, 18, 57, 0.22),
    rgba(159, 18, 57, 0.22) 8px,
    rgba(244, 63, 94, 0.10) 8px,
    rgba(244, 63, 94, 0.10) 16px
  );
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 10px;
  padding: 6px 10px;
  color: #fda4af;
  font-weight: 800;
  font-size: 11px;
  letter-spacing: 0.05em;
}
.void-box {
  background: #e11d48;
  color: #ffffff;
  padding: 2px 8px;
  border-radius: 4px;
  font-size: 10.5px;
  letter-spacing: 0.07em;
}
.slip-legend {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 10px;
  font-size: 11px;
  color: var(--muted);
}
.grad-bar { display: inline-flex; align-items: center; gap: 6px; }
.grad-strip {
  width: 104px; height: 9px;
  border-radius: 999px;
  background: linear-gradient(90deg, #059669, #34d399, #fbbf24, #f87171, #dc2626);
  border: 1px solid rgba(255,255,255,0.16);
}
.inspector-bar {
  margin-top: 10px;
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 9px;
  padding: 9px 12px;
  font-size: 12px;
  color: var(--text-soft);
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  align-items: center;
  min-height: 44px;
}

/* Scorer & Mini Metric Cards */
.scorer-inner {
  background: rgba(7, 12, 24, 0.55);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 14px 16px;
}
.ball-row-sm {
  display: flex;
  align-items: center;
  gap: 7px;
  flex-wrap: wrap;
}
.m1-ball {
  width: 34px; height: 34px;
  border-radius: 50%;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-family: var(--font-mono);
  font-weight: 800;
  font-size: 13px;
  color: #f8fafc;
  background: radial-gradient(circle at 32% 28%, #475569 0%, #1e293b 58%, #0f172a 100%);
  border: 1px solid rgba(148,163,184,0.35);
  box-shadow: inset 0 1px 2px rgba(255,255,255,0.22), 0 2px 6px rgba(0,0,0,0.4);
}
.m1-ball.sm { width: 28px; height: 28px; font-size: 11.5px; }
.m1-ball.emerald { background: var(--ball-bg); color: var(--ball-text); border-color: rgba(255,255,255,0.32); }
.m1-ball.red { background: var(--add-ball-bg); color: #ffffff; border-color: rgba(254,205,211,0.4); }
.m1-ball.empty {
  background: rgba(30,41,59,0.5);
  color: var(--muted);
  box-shadow: none;
  border: 1.5px dashed var(--border-strong);
}
.grade-badge {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 50px;
  height: 40px;
  border-radius: 10px;
  font-family: var(--font-mono);
  font-size: 19px;
  font-weight: 900;
}
.grade-S, .grade-A { background: rgba(16,185,129,0.18); color: #34d399; border: 1px solid rgba(52,211,153,0.45); }
.grade-B { background: rgba(56,189,248,0.18); color: #38bdf8; border: 1px solid rgba(56,189,248,0.45); }
.grade-C { background: rgba(245,158,11,0.18); color: #fbbf24; border: 1px solid rgba(251,191,36,0.45); }
.grade-D, .grade-F { background: rgba(239,68,68,0.18); color: #f87171; border: 1px solid rgba(248,113,113,0.45); }

.m1-mini-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 9px;
  margin: 12px 0;
}
.m1-mini {
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 9px;
  padding: 9px 11px;
}
.m1-mini .lbl { font-size: 10.5px; color: var(--muted); font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; }
.m1-mini .val { font-size: 15.5px; font-weight: 800; color: #ffffff; margin-top: 2px; }

.tag-list { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
.m1-chip {
  font-size: 11px;
  font-weight: 700;
  padding: 3px 8px;
  border-radius: 999px;
}
.m1-chip.good { background: rgba(16,185,129,0.16); color: #6ee7b7; border: 1px solid rgba(52,211,153,0.32); }
.m1-chip.warn { background: rgba(239,68,68,0.16); color: #fca5a5; border: 1px solid rgba(248,113,113,0.32); }

/* Dark Data Tables */
.table-wrap { overflow-x: auto; }
table.m1-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12.5px;
}
table.m1-table th {
  text-align: left;
  font-size: 10.5px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--muted);
  padding: 9px 9px;
  border-bottom: 1px solid var(--border-strong);
  white-space: nowrap;
}
table.m1-table td {
  padding: 10px 9px;
  border-bottom: 1px solid var(--border);
  color: var(--text-soft);
  vertical-align: middle;
}
table.m1-table tr.clickable-row { cursor: pointer; transition: background 0.12s ease; }
table.m1-table tr.clickable-row:hover { background: rgba(16, 185, 129, 0.10); }
table.m1-table tr.total-row { background: rgba(22, 34, 56, 0.85); font-weight: 800; color: #ffffff; }

/* EV Simulator Controls & Cards */
.sim-controls {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 14px 18px;
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 12px 15px;
  margin-bottom: 16px;
}
.slider-group {
  display: flex;
  align-items: center;
  gap: 10px;
  flex: 1;
  min-width: 230px;
}
.slider-group input[type="range"] {
  flex: 1;
  accent-color: var(--accent);
  cursor: pointer;
}
.ev-cards {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
  margin-bottom: 16px;
}
@media (max-width: 900px) { .ev-cards { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (max-width: 540px) { .ev-cards { grid-template-columns: 1fr; } }
.ev-card {
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 12px 14px;
  background: var(--surface-2);
}
.ev-card.highlight { background: rgba(16,185,129,0.12); border-color: var(--accent-border); }
.ev-card.bad { background: rgba(239,68,68,0.12); border-color: rgba(248,113,113,0.38); }
.ev-card.blue { background: rgba(56,189,248,0.12); border-color: rgba(56,189,248,0.38); }
.ev-card .title { font-size: 11.5px; font-weight: 700; color: var(--muted); }
.ev-card .big { font-size: 22px; font-weight: 800; color: #ffffff; margin: 3px 0; }
.ev-card .detail { font-size: 11.5px; color: var(--text-soft); }

/* Math Reference Grid */
.math-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
}
@media (max-width: 780px) { .math-grid { grid-template-columns: 1fr; } }
.math-box {
  background: rgba(7, 12, 24, 0.72);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 12px 14px;
}
.math-box .m-title {
  color: var(--accent);
  font-size: 10.5px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  margin-bottom: 5px;
}
.math-box code {
  display: block;
  font-family: var(--font-mono);
  color: #f8fafc;
  font-size: 12px;
  margin-bottom: 5px;
  white-space: pre-wrap;
}
.math-box p { color: var(--muted); font-size: 11.5px; margin: 0; }

.note-banner {
  background: rgba(16, 185, 129, 0.10);
  border: 1px solid var(--accent-border);
  color: #d1fae5;
  border-radius: 10px;
  padding: 11px 14px;
  font-size: 12px;
  margin-top: 12px;
}
</style>
</head>
<body>

__UNIFIED_NAV__

<main class="toto-page">
  __LIVE_DATA_HTML__

  <!-- AT-A-GLANCE PREDICTED NUMBERS SPOTLIGHT (TOP ABOVE THE FOLD) -->
  __SPOTLIGHT_HTML__

  <!-- UNIFIED 4-CARD KPI STRIP -->
  <section class="toto-kpi-strip" id="kpiStrip"></section>

  <!-- UNIFIED MAIN 2-COLUMN WORKSPACE: 9x6 BET SLIP + CUSTOM TICKET SCORER -->
  <section class="toto-main-grid">
    <!-- Left: 9x6 Asymmetric Bet Slip -->
    <div class="toto-card">
      <div class="toto-card-head">
        <div>
          <h2 class="toto-card-title">9×6 Asymmetric Singapore Toto Bet Slip</h2>
          <p class="toto-card-sub" id="slipSubtitle">
            Click any 6 boxes or any spotlight ticket above to inspect its exact crowd split multiplier &amp; EV.
          </p>
        </div>
        <div class="toto-seg" id="overlayToggle">
          <button type="button" class="toto-seg-btn active" data-mode="popularity">Crowd u₉ₓ₆(i)</button>
          <button type="button" class="toto-seg-btn" data-mode="history" id="btnHistOverlay">History</button>
          <button type="button" class="toto-seg-btn" data-mode="clean">Clean</button>
        </div>
      </div>

      <div class="slip-shell">
        <div class="slip-banner">
          <div class="slip-logo">SINGAPORE POOLS · TOTO 6/49</div>
          <div class="slip-tag">COLS 1–4 DEPTH 6 · COLS 5–9 DEPTH 5</div>
        </div>
        <div class="slip-grid" id="betSlipGrid"></div>
        <div class="slip-legend">
          <div class="grad-bar">
            <span>Anti-Pop</span>
            <span class="grad-strip"></span>
            <span>Crowded</span>
          </div>
          <div id="slipLastDrawLegend"></div>
        </div>
      </div>

      <div class="inspector-bar" id="hoverInspector">
        Hover any number on the 9×6 bet slip for its Birthday × Spatial × Cultural decomposition and live draw count.
      </div>
    </div>

    <!-- Right: Custom Ticket Scorer / Selected Ticket Inspector -->
    <div class="toto-card">
      <div class="toto-card-head">
        <div>
          <h2 class="toto-card-title">Selected Ticket Inspector &amp; Live Scorer</h2>
          <p class="toto-card-sub" id="scorerStatus">Select 6 numbers on the 9×6 slip or click a top pick above</p>
        </div>
        <div id="scorerGrade" class="grade-badge grade-S">—</div>
      </div>

      <div class="scorer-inner">
        <div class="ball-row-sm" id="scorerBalls" style="margin-bottom:12px;"></div>

        <div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:12px;">
          <button type="button" class="m1-btn accent" onclick="loadPreset('m1')">Top Pick #1</button>
          <button type="button" class="m1-btn danger" onclick="loadPreset('birthday')">Birthday/Lucky Trap</button>
          <button type="button" class="m1-btn danger" onclick="loadPreset('column')">Col-1 Vertical Trap</button>
          <button type="button" class="m1-btn danger" id="btnEchoPreset" onclick="loadPreset('echo')">Last-Draw Echo</button>
          <button type="button" class="m1-btn" onclick="loadPreset('random')">Random QP</button>
          <button type="button" class="m1-btn" onclick="clearSelection()">Clear</button>
        </div>

        <div class="m1-mini-grid" id="scorerMetrics"></div>

        <div style="font-size:10.5px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:0.05em;">
          9×6 Pattern Crowding Diagnostics (φ_pattern)
        </div>
        <div class="tag-list" id="scorerTags"></div>
      </div>
    </div>
  </section>

  <!-- 6-TICKET COVERING / WHEELING PORTFOLIO -->
  <section class="toto-card toto-card-mb">
    <div class="toto-card-head">
      <div>
        <h2 class="toto-card-title" id="wheelTitle">Optimized 6-Ticket Anti-Popularity Covering Wheel ($6 Portfolio)</h2>
        <p class="toto-card-sub">
          Balanced 2× replication wheel dynamically optimized across the top 18 overlooked numbers (max pairwise overlap ≤ 2). Click any row to light it up on the 9×6 slip.
        </p>
      </div>
      <button type="button" class="m1-btn accent" id="btnToggleWheelPool" onclick="toggleWheelOverlay()">Highlight All 18 Wheel Balls on Slip</button>
    </div>

    <div class="wheel-grid">
      <div class="table-wrap">
        <table class="m1-table">
          <thead>
            <tr>
              <th>Ticket</th>
              <th>6-Number Combination</th>
              <th>Sum</th>
              <th>q_rel</th>
              <th>Solo Mult</th>
              <th id="wheelEvColHdr">EV ($12M)</th>
            </tr>
          </thead>
          <tbody id="wheelTableBody"></tbody>
        </table>
      </div>
      <div class="scorer-inner" id="wheelSummaryBox"></div>
    </div>
  </section>

  <!-- INTERACTIVE PARI-MUTUEL JACKPOT & CASCADE EV CALCULATOR -->
  <section class="toto-card toto-card-mb">
    <div class="toto-card-head">
      <div>
        <h2 class="toto-card-title">Interactive Pari-Mutuel Jackpot &amp; Cascade EV Calculator</h2>
        <p class="toto-card-sub">
          Exact Group 1–7 probabilities with Poisson co-winner sharing <span class="mono">E[Payout₁ | S] = Pool₁ · (1 − e⁻λ) / λ</span> across Normal, Snowball, Cascade, and Hong Bao draws.
        </p>
      </div>
      <div class="toto-seg" id="scenarioButtons"></div>
    </div>

    <div class="sim-controls">
      <div class="slider-group">
        <span style="font-size:12px;font-weight:700;white-space:nowrap;color:var(--text-soft);">Group 1 Pool:</span>
        <input type="range" id="jackpotSlider" min="1" max="16" step="0.5" value="12">
        <span class="mono" id="jackpotValLabel" style="font-weight:800;min-width:60px;text-align:right;color:#ffffff;">$12.0M</span>
      </div>
      <div class="slider-group">
        <span style="font-size:12px;font-weight:700;white-space:nowrap;color:var(--text-soft);">Est. Tickets Sold:</span>
        <input type="range" id="ticketsSlider" min="1.5" max="32" step="0.5" value="24">
        <span class="mono" id="ticketsValLabel" style="font-weight:800;min-width:60px;text-align:right;color:#ffffff;">24.0M</span>
      </div>
      <label style="display:flex;align-items:center;gap:7px;font-size:12px;font-weight:700;cursor:pointer;color:var(--text-soft);">
        <input type="checkbox" id="cascadeToggle" checked style="accent-color:var(--accent);">
        4th-Draw Cascade (G1 → G2)
      </label>
    </div>

    <div class="ev-cards" id="evCompareCards"></div>
    <div id="evBarChartWrap" style="margin-bottom:16px;"></div>

    <div class="table-wrap">
      <table class="m1-table">
        <thead>
          <tr>
            <th>Prize Group</th>
            <th>Match Rule</th>
            <th>Exact Odds</th>
            <th>Pool / Fixed</th>
            <th>λ (Model 1)</th>
            <th>Split Factor (M1 vs QP)</th>
            <th>E[Payout | Win] (M1)</th>
            <th>EV Contrib (M1)</th>
            <th>EV Contrib (QP)</th>
          </tr>
        </thead>
        <tbody id="evGroupTableBody"></tbody>
      </table>
    </div>
  </section>

  <!-- HISTORICAL SANITY VALIDATION & COMPACT MATH REFERENCE -->
  <section class="equal-two toto-card-mb">
    <div class="toto-card">
      <div class="toto-card-head">
        <div>
          <h2 class="toto-card-title" id="historyTitle">Historical Sanity Validation</h2>
          <p class="toto-card-sub" id="historySubtitle">Proving zero loss of win probability across all loaded Singapore Toto draws.</p>
        </div>
      </div>
      <div id="historyChartWrap"></div>
      <div id="historyStatsBox" style="margin-top:12px;"></div>
    </div>

    <div class="toto-card">
      <div class="toto-card-head">
        <div>
          <h2 class="toto-card-title">Model 1 Mathematical Formulation</h2>
          <p class="toto-card-sub">Exact 9×6 behavioral surface, pattern crowding, and Poisson pari-mutuel EV.</p>
        </div>
      </div>
      <div class="math-grid">
        <div class="math-box">
          <div class="m-title">1. 9×6 Crowd Popularity Surface</div>
          <code>u₉ₓ₆(i) ∝ f_bday(i) · f_spatial(r,c) · f_culture(i)</code>
          <p>Normalized so mean u₉ₓ₆ = 1.0 over 1..49. Captures calendar bias (1–31), 5×9 interior visual center, Row 6 stub (46–49) &amp; VOID-adjacent (41–45) neglect, lucky *8/*7/*6, and *4 tetraphobia.</p>
        </div>
        <div class="math-box">
          <div class="m-title">2. Blended Market Crowding q_rel(S)</div>
          <code>q_man(S) = Z⁻¹ · [∏ᵢ∈S u₉ₓ₆(i)] · φ_pattern(S)
q_rel(S) = p_QP · 1 + (1 − p_QP) · q_man(S)</code>
          <p>Calibrated via 80,000 Monte Carlo uniform tickets so E[q_rel(S)] = 1.0 exactly, incorporating p_QP = 45% uniform Quick Picks and live last-draw echo avoidance.</p>
        </div>
        <div class="math-box">
          <div class="m-title">3. Poisson Co-Winner Split</div>
          <code>λ_g(S) = N · p_g · q_g(S)
E[Payout_g | win, S] = Pool_g · (1 − e⁻λ) / λ</code>
          <p>For Group 1 (m=6) and partial-match pari-mutuel Groups 2–4 (m=5,5,4), anti-popularity reduces λ and raises conditional payout share.</p>
        </div>
        <div class="math-box">
          <div class="m-title">4. Covering Wheel Objective</div>
          <code>min  Σ q_rel(T_k)  s.t.  rep(b) = 2 ∀ b ∈ P₁₈,
     max_{a&lt;b} |T_a ∩ T_b| ≤ 2</code>
          <p>Covers 18 least-crowded numbers with balanced 2× frequency across 6 tickets ($6), maximizing unique pairs/triples and prize-hit coverage.</p>
        </div>
      </div>
      <div class="note-banner">
        <strong>Key Game-Theoretic Takeaway:</strong> Under Assumption 1 (perfectly fair draw machine), no ticket can raise the raw Group 1 win probability above <span class="mono">1 / 13,983,816</span>. However, in crowded Snowball, Cascade, and Hong Bao draws, choosing anti-popular combinations outside the birthday/lucky/center trap recovers <strong>+18% to +48% higher EV than Quick Pick</strong> and <strong>2× to 3.7× higher EV than popular human picks</strong>.
      </div>
    </div>
  </section>

  __PRED_LOG_HTML__

  __UNIFIED_FOOTER__
</main>

<script>
__LIVE_DATA_JS__
</script>
<script>
__PRED_LOG_JS__
</script>

<script>
const CONFIG = __CONFIG_JSON__;

const TOTAL_COMBOS = CONFIG.constants.total_combos;
const P_QP = CONFIG.constants.p_qp;
const PRIZE_POOL_SHARE = CONFIG.constants.prize_pool_share;
const Z_MAN = CONFIG.calibration.z_man;

const U_ARR = new Float64Array(50);
const REC_BY_NUM = new Array(50);
const ROW_OF = new Int8Array(50);
const COL_OF = new Int8Array(50);
CONFIG.surface.forEach(r => {
  U_ARR[r.num] = r.u;
  REC_BY_NUM[r.num] = r;
  ROW_OF[r.num] = r.row;
  COL_OF[r.num] = r.col;
});

const HYPERGEOM_P = [
  0.4359649755116915,
  0.4130194504847604,
  0.13237802900152576,
  0.017650403866870102,
  0.000968619724401408,
  0.000018449899512407773,
  7.151123842018516e-8
];
const HYPERGEOM_GROUPED_P = [
  HYPERGEOM_P[0],
  HYPERGEOM_P[1],
  HYPERGEOM_P[2],
  HYPERGEOM_P[3],
  HYPERGEOM_P[4] + HYPERGEOM_P[5] + HYPERGEOM_P[6]
];

let LIVE = {
  draws: [],
  nextInfo: null,
  source: "",
  lastDraw: null,
  prevMainSet: new Set(),
  prevMainMask: new Uint8Array(50),
  prevAdd: 0,
  countsMain: new Int32Array(50),
  countsAdd: new Int32Array(50),
  countsAll7: new Int32Array(50),
  top5: [],
  wheel: null,
  popularBenchmark: null,
  validation: null,
};

let currentOverlay = "popularity";
let selectedNums = [];
let selectedSpotRank = 1; // 1..5 for Top 5 spotlight, 0 for custom/wheel
let showWheelPool = false;
let activeScenarioId = "hongbao";
let evControlsBound = false;

// =========================================================================
// FAST ZERO-ALLOCATION SCORING & OPTIMIZATION ENGINE (EXACT PARITY WITH PY)
// =========================================================================

const _hasBuf = new Uint8Array(50);
const _colBuf = new Int8Array(9);
const _rowBuf = new Int8Array(6);
const _ldBuf = new Int8Array(10);
const _nBuf = new Int8Array(6);

function rawManualFast(a, b, c, d, e, f, prevMask, prevAdd) {
  _nBuf[0] = a; _nBuf[1] = b; _nBuf[2] = c; _nBuf[3] = d; _nBuf[4] = e; _nBuf[5] = f;
  _hasBuf[a] = 1; _hasBuf[b] = 1; _hasBuf[c] = 1; _hasBuf[d] = 1; _hasBuf[e] = 1; _hasBuf[f] = 1;
  _colBuf.fill(0); _rowBuf.fill(0); _ldBuf.fill(0);

  const uProd = U_ARR[a] * U_ARR[b] * U_ARR[c] * U_ARR[d] * U_ARR[e] * U_ARR[f];
  let vertLeft = 0, vertRight = 0, diagSE = 0, diagSW = 0, diagChain = 1;
  let echoMain = 0;

  for (let i = 0; i < 6; i++) {
    const x = _nBuf[i];
    const r = ROW_OF[x], col = COL_OF[x];
    _colBuf[col]++;
    _rowBuf[r]++;
    _ldBuf[x % 10]++;
    if (prevMask[x]) echoMain++;
    if (x + 9 <= 49 && _hasBuf[x + 9]) {
      if (col < 4) vertLeft++; else vertRight++;
    }
    if (col < 8 && x + 10 <= 49 && _hasBuf[x + 10]) diagSE++;
    if (col > 0 && x + 8 <= 49 && _hasBuf[x + 8]) diagSW++;

    let lse = 1, cx = x, cc = col;
    while (cc < 8 && cx + 10 <= 49 && _hasBuf[cx + 10]) { lse++; cx += 10; cc++; }
    if (lse > diagChain) diagChain = lse;
    let lsw = 1; cx = x; cc = col;
    while (cc > 0 && cx + 8 <= 49 && _hasBuf[cx + 8]) { lsw++; cx += 8; cc--; }
    if (lsw > diagChain) diagChain = lsw;
  }

  let phi = 1.0;
  if (vertLeft > 0) phi *= Math.pow(1.32, vertLeft);
  if (vertRight > 0) phi *= Math.pow(1.22, vertRight);

  let maxCol = 0, distCols = 0;
  for (let i = 0; i < 9; i++) {
    if (_colBuf[i] > 0) { distCols++; if (_colBuf[i] > maxCol) maxCol = _colBuf[i]; }
  }
  if (maxCol >= 3) phi *= Math.pow(1.35, maxCol - 2);
  if (distCols <= 2) phi *= 1.80;

  let horizAdj = 0, wrapAdj = 0, maxHRun = 1, curRun = 1;
  for (let i = 0; i < 5; i++) {
    const x0 = _nBuf[i], x1 = _nBuf[i + 1];
    const r0 = ROW_OF[x0], c0 = COL_OF[x0], r1 = ROW_OF[x1], c1 = COL_OF[x1];
    if (r0 === r1 && c1 === c0 + 1) {
      horizAdj++; curRun++;
      if (curRun > maxHRun) maxHRun = curRun;
    } else {
      curRun = 1;
      if (x1 - x0 === 1 && r0 !== r1) wrapAdj++;
    }
  }
  if (horizAdj > 0) phi *= Math.pow(1.18, horizAdj);
  if (maxHRun >= 3) phi *= Math.pow(1.45, maxHRun - 2);
  if (wrapAdj > 0) phi *= Math.pow(0.92, wrapAdj);

  let maxRow = 0;
  for (let i = 0; i < 6; i++) if (_rowBuf[i] > maxRow) maxRow = _rowBuf[i];
  if (maxRow >= 4) phi *= Math.pow(1.28, maxRow - 3);

  const diagTotal = diagSE + diagSW;
  if (diagTotal >= 2) phi *= Math.pow(1.26, diagTotal - 1);
  if (diagChain >= 3) phi *= Math.pow(1.60, diagChain - 2);

  let bestAP = 2;
  for (let i = 0; i < 6; i++) {
    for (let j = i + 1; j < 6; j++) {
      const diff = _nBuf[j] - _nBuf[i];
      let len = 2, nxt = _nBuf[j] + diff;
      while (nxt <= 49 && _hasBuf[nxt]) { len++; nxt += diff; }
      if (len > bestAP) bestAP = len;
    }
  }
  if (bestAP === 3) phi *= 1.12;
  else if (bestAP === 4) phi *= 1.45;
  else if (bestAP === 5) phi *= 2.40;
  else if (bestAP === 6) phi *= 6.00;

  let maxLD = 0;
  for (let i = 0; i < 10; i++) if (_ldBuf[i] > maxLD) maxLD = _ldBuf[i];
  if (maxLD >= 3) phi *= Math.pow(1.25, maxLD - 2);

  if (_rowBuf[0] === 1 && _rowBuf[1] === 1 && _rowBuf[2] === 1 && _rowBuf[3] === 1 && _rowBuf[4] === 1 && _rowBuf[5] === 1) {
    phi *= 1.24;
  } else if (_rowBuf[0] >= 1 && _rowBuf[1] >= 1 && _rowBuf[2] >= 1 && _rowBuf[3] >= 1 && _rowBuf[4] >= 1) {
    phi *= 1.10;
  }

  if (echoMain === 6) phi *= 15.0;
  else if (echoMain >= 3) phi *= Math.pow(1.08, echoMain) * Math.pow(1.50, echoMain - 2);
  else if (echoMain >= 1) phi *= Math.pow(1.08, echoMain);
  if (_hasBuf[prevAdd]) phi *= 1.05;

  if (f <= 31) phi *= 1.40;
  if (a + b + c + d + e + f <= 115) phi *= 1.20;

  _hasBuf[a] = 0; _hasBuf[b] = 0; _hasBuf[c] = 0; _hasBuf[d] = 0; _hasBuf[e] = 0; _hasBuf[f] = 0;
  return uProd * phi;
}

function longestAP(nums) {
  const s = new Set(nums);
  let best = 2;
  for (let i = 0; i < nums.length; i++) {
    for (let j = i + 1; j < nums.length; j++) {
      const d = nums[j] - nums[i];
      let len = 2, nxt = nums[j] + d;
      while (s.has(nxt)) { len++; nxt += d; }
      if (len > best) best = len;
    }
  }
  return best;
}

function scoreTicketJS(ticket) {
  const nums = [...ticket].sort((a, b) => a - b);
  const numSet = new Set(nums);
  const lastDrawNum = LIVE.lastDraw ? LIVE.lastDraw.draw : 0;

  let uProd = 1.0, uSum = 0.0;
  nums.forEach(x => { uProd *= U_ARR[x]; uSum += U_ARR[x]; });

  let phi = 1.0;
  const tags = [];
  let vertLeft = 0, vertRight = 0;
  const colCounts = Array(9).fill(0);
  const rowCounts = Array(6).fill(0);

  nums.forEach(x => {
    const r = ROW_OF[x], c = COL_OF[x];
    colCounts[c]++;
    rowCounts[r]++;
    if (numSet.has(x + 9)) {
      if (c < 4) vertLeft++; else vertRight++;
    }
  });

  const maxCol = Math.max(...colCounts);
  const distinctCols = colCounts.filter(v => v > 0).length;

  if (vertLeft > 0) { const m = Math.pow(1.32, vertLeft); phi *= m; tags.push({label:`Col 1-4 Vertical (+9) ×${vertLeft}`, mult:m.toFixed(2), kind:"warn"}); }
  if (vertRight > 0) { const m = Math.pow(1.22, vertRight); phi *= m; tags.push({label:`Col 5-9 Vertical (+9) ×${vertRight}`, mult:m.toFixed(2), kind:"warn"}); }
  if (maxCol >= 3) { const m = Math.pow(1.35, maxCol - 2); phi *= m; tags.push({label:`Same-Column Stack (${maxCol} in 1 col)`, mult:m.toFixed(2), kind:"warn"}); }
  if (distinctCols <= 2) { phi *= 1.80; tags.push({label:`Ultra-Narrow Columns (${distinctCols} cols)`, mult:"1.80", kind:"warn"}); }

  let horizAdj = 0, wrapAdj = 0, maxHRun = 1, curRun = 1;
  for (let i = 0; i < 5; i++) {
    const a = nums[i], b = nums[i + 1];
    const ra = ROW_OF[a], ca = COL_OF[a], rb = ROW_OF[b], cb = COL_OF[b];
    if (ra === rb && cb === ca + 1) {
      horizAdj++; curRun++;
      if (curRun > maxHRun) maxHRun = curRun;
    } else {
      curRun = 1;
      if (b - a === 1 && ra !== rb) wrapAdj++;
    }
  }
  if (horizAdj > 0) { const m = Math.pow(1.18, horizAdj); phi *= m; tags.push({label:`Same-Row Run (+1) ×${horizAdj}`, mult:m.toFixed(2), kind:"warn"}); }
  if (maxHRun >= 3) { const m = Math.pow(1.45, maxHRun - 2); phi *= m; tags.push({label:`Contiguous Row Streak (len ${maxHRun})`, mult:m.toFixed(2), kind:"warn"}); }
  if (wrapAdj > 0) { const m = Math.pow(0.92, wrapAdj); phi *= m; tags.push({label:`Row-Wrap Adjacent ×${wrapAdj} (Overlooked)`, mult:m.toFixed(2), kind:"good"}); }

  const maxRow = Math.max(...rowCounts);
  if (maxRow >= 4) { const m = Math.pow(1.28, maxRow - 3); phi *= m; tags.push({label:`Heavy Single-Row (${maxRow} in 1 row)`, mult:m.toFixed(2), kind:"warn"}); }

  let diagSE = 0, diagSW = 0, diagChain = 1;
  nums.forEach(x => {
    const c = COL_OF[x];
    if (c < 8 && numSet.has(x + 10)) diagSE++;
    if (c > 0 && numSet.has(x + 8)) diagSW++;
    let lse = 1, cx = x, cc = c;
    while (cc < 8 && numSet.has(cx + 10)) { lse++; cx += 10; cc++; }
    let lsw = 1; cx = x; cc = c;
    while (cc > 0 && numSet.has(cx + 8)) { lsw++; cx += 8; cc--; }
    diagChain = Math.max(diagChain, lse, lsw);
  });
  const diagTotal = diagSE + diagSW;
  if (diagTotal >= 2) { const m = Math.pow(1.26, diagTotal - 1); phi *= m; tags.push({label:`9×6 Diagonal Links ×${diagTotal}`, mult:m.toFixed(2), kind:"warn"}); }
  if (diagChain >= 3) { const m = Math.pow(1.60, diagChain - 2); phi *= m; tags.push({label:`Diagonal Line (len ${diagChain})`, mult:m.toFixed(2), kind:"warn"}); }

  const lap = longestAP(nums);
  const apMap = {3:1.12, 4:1.45, 5:2.40, 6:6.00};
  if (apMap[lap]) { phi *= apMap[lap]; tags.push({label:`Arithmetic Progression (len ${lap})`, mult:apMap[lap].toFixed(2), kind:"warn"}); }

  const ld = Array(10).fill(0);
  nums.forEach(x => ld[x % 10]++);
  const maxLD = Math.max(...ld);
  if (maxLD >= 3) { const m = Math.pow(1.25, maxLD - 2); phi *= m; tags.push({label:`Shared Last Digit ×${maxLD}`, mult:m.toFixed(2), kind:"warn"}); }

  if (rowCounts.every(v => v === 1)) { phi *= 1.24; tags.push({label:"Neat 1-Per-Row Spread (6 rows)", mult:"1.24", kind:"warn"}); }
  else if (rowCounts.slice(0, 5).every(v => v >= 1)) { phi *= 1.10; tags.push({label:"All 5 Main Rows Occupied", mult:"1.10", kind:"warn"}); }

  const echoMain = nums.filter(x => LIVE.prevMainSet.has(x)).length;
  const echoAdd = numSet.has(LIVE.prevAdd) ? 1 : 0;
  if (echoMain === 6) { phi *= 15.0; tags.push({label:`Exact #${lastDrawNum} Replay Trap!`, mult:"15.00", kind:"warn"}); }
  else if (echoMain >= 3) { const m = Math.pow(1.08, echoMain) * Math.pow(1.50, echoMain - 2); phi *= m; tags.push({label:`Heavy #${lastDrawNum} Echo (${echoMain}/6)`, mult:m.toFixed(2), kind:"warn"}); }
  else if (echoMain >= 1) { const m = Math.pow(1.08, echoMain); phi *= m; tags.push({label:`Draw #${lastDrawNum} Echo (${echoMain}/6)`, mult:m.toFixed(2), kind:"warn"}); }
  if (echoAdd) { phi *= 1.05; tags.push({label:`Echoes #${lastDrawNum} Add (${LIVE.prevAdd})`, mult:"1.05", kind:"warn"}); }

  const totalSum = nums.reduce((a, b) => a + b, 0);
  if (nums[5] <= 31) { phi *= 1.40; tags.push({label:"All-Birthday Ticket (≤31)", mult:"1.40", kind:"warn"}); }
  if (totalSum <= 115) { phi *= 1.20; tags.push({label:`Low-Sum Crowd Zone (Sum=${totalSum})`, mult:"1.20", kind:"warn"}); }

  if (tags.length === 0) tags.push({label:"Clean Anti-Pattern Geometry", mult:"1.00", kind:"good"});

  const qManual = (uProd * phi) / Z_MAN;
  const qRel = P_QP + (1.0 - P_QP) * qManual;
  let grade = "F";
  if (qRel <= 0.49) grade = "S+";
  else if (qRel <= 0.54) grade = "A+";
  else if (qRel <= 0.65) grade = "A";
  else if (qRel <= 0.85) grade = "B";
  else if (qRel <= 1.15) grade = "C";
  else if (qRel <= 2.00) grade = "D";

  return { nums, sum:totalSum, u_mean:uSum/6, phi_pattern:phi, q_manual:qManual, q_rel:qRel, solo_mult:1/qRel, grade, tags };
}

function generateTop5Live() {
  const ranked = Array.from({length: 49}, (_, i) => i + 1).sort((a, b) => U_ARR[a] - U_ARR[b]);
  const pool = ranked.slice(0, 22).sort((a, b) => a - b);
  const P = pool.length;
  const prevMask = LIVE.prevMainMask;
  const prevAdd = LIVE.prevAdd;

  const cands = [];
  for (let i0 = 0; i0 < P - 5; i0++) {
    const a = pool[i0];
    for (let i1 = i0 + 1; i1 < P - 4; i1++) {
      const b = pool[i1];
      for (let i2 = i1 + 1; i2 < P - 3; i2++) {
        const c = pool[i2];
        for (let i3 = i2 + 1; i3 < P - 2; i3++) {
          const d = pool[i3];
          for (let i4 = i3 + 1; i4 < P - 1; i4++) {
            const e = pool[i4];
            for (let i5 = i4 + 1; i5 < P; i5++) {
              const f = pool[i5];
              const score = rawManualFast(a, b, c, d, e, f, prevMask, prevAdd);
              if (score < 0.15) {
                cands.push([score, a, b, c, d, e, f]);
              }
            }
          }
        }
      }
    }
  }
  cands.sort((x, y) => x[0] - y[0]);

  const selected = [];
  const selSets = [];
  for (let i = 0; i < cands.length && selected.length < 5; i++) {
    const comb = cands[i].slice(1);
    let ok = true;
    for (let j = 0; j < selSets.length; j++) {
      let ov = 0;
      for (let k = 0; k < 6; k++) if (selSets[j].has(comb[k])) ov++;
      if (ov > 3) { ok = false; break; }
    }
    if (ok) {
      const sc = scoreTicketJS(comb);
      sc.rank = selected.length + 1;
      selected.push(sc);
      selSets.push(new Set(comb));
    }
  }
  return selected;
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return function() {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function popcount32(x) {
  x = x - ((x >>> 1) & 0x55555555);
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  return (((x + (x >>> 4)) & 0x0F0F0F0F) * 0x01010101) >>> 24;
}

function generateWheelLive() {
  const poolSize = 18, nTickets = 6;
  const eff = Array.from({length: 49}, (_, i) => {
    const num = i + 1;
    let w = U_ARR[num];
    if (LIVE.prevMainMask[num]) w *= 1.08;
    if (num === LIVE.prevAdd) w *= 1.04;
    return [w, num];
  }).sort((a, b) => a[0] - b[0]);

  const wheelPool = eff.slice(0, poolSize).map(x => x[1]).sort((a, b) => a - b);
  const idxOfBall = new Int8Array(50).fill(-1);
  wheelPool.forEach((b, idx) => { idxOfBall[b] = idx; });

  const seed = (LIVE.nextInfo ? LIVE.nextInfo.draw : 1) * 2654435761;
  const rng = mulberry32(seed);
  const prevMask = LIVE.prevMainMask;
  const prevAdd = LIVE.prevAdd;

  function evalPort(tickets) {
    const masks = new Int32Array(nTickets);
    let maxOv = 0, ovExcess = 0, ovVar = 0, ovSum = 0;
    for (let i = 0; i < nTickets; i++) {
      let m = 0;
      const t = tickets[i];
      for (let k = 0; k < 6; k++) m |= (1 << idxOfBall[t[k]]);
      masks[i] = m;
    }
    for (let i = 0; i < nTickets; i++) {
      for (let j = i + 1; j < nTickets; j++) {
        const ov = popcount32(masks[i] & masks[j]);
        ovSum += ov;
        if (ov > maxOv) maxOv = ov;
        if (ov > 2) ovExcess += (ov - 2) * (ov - 2);
        const d = ov - 1.2;
        ovVar += d * d;
      }
    }

    const pairSet = new Set();
    const tripleSet = new Set();
    let qSum = 0, qMax = 0;
    for (let i = 0; i < nTickets; i++) {
      const t = [...tickets[i]].sort((a, b) => a - b);
      for (let a = 0; a < 6; a++) {
        for (let b = a + 1; b < 6; b++) {
          pairSet.add((t[a] << 6) | t[b]);
          for (let c = b + 1; c < 6; c++) {
            tripleSet.add((t[a] << 12) | (t[b] << 6) | t[c]);
          }
        }
      }
      const rawM = rawManualFast(t[0], t[1], t[2], t[3], t[4], t[5], prevMask, prevAdd);
      const qr = P_QP + (1.0 - P_QP) * (rawM / Z_MAN);
      qSum += qr;
      if (qr > qMax) qMax = qr;
    }
    const meanQ = qSum / nTickets;
    const loss = 100.0 * ovExcess + 2.0 * ovVar - 0.35 * pairSet.size - 0.12 * tripleSet.size + 35.0 * meanQ + 12.0 * qMax;
    return { loss, maxOv, meanOv: ovSum / 15.0, uniquePairs: pairSet.size, uniqueTriples: tripleSet.size, meanQ };
  }

  let bestTickets = null, bestLoss = 1e18;
  for (let restart = 0; restart < 14; restart++) {
    let cur = null;
    while (!cur) {
      const bag = wheelPool.concat(wheelPool);
      for (let i = bag.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        const tmp = bag[i]; bag[i] = bag[j]; bag[j] = tmp;
      }
      const cand = [];
      let valid = true;
      for (let t = 0; t < nTickets; t++) {
        const sl = bag.slice(t * 6, (t + 1) * 6);
        if (new Set(sl).size !== 6) { valid = false; break; }
        cand.push(sl.sort((a, b) => a - b));
      }
      if (valid) cur = cand;
    }

    let curEval = evalPort(cur);
    for (let step = 0; step < 360; step++) {
      const temp = 0.7 * (1.0 - step / 360.0) + 0.01;
      const t1 = Math.floor(rng() * nTickets), t2 = Math.floor(rng() * nTickets);
      if (t1 === t2) continue;
      const i1 = Math.floor(rng() * 6), i2 = Math.floor(rng() * 6);
      const b1 = cur[t1][i1], b2 = cur[t2][i2];
      if (b1 === b2 || cur[t1].includes(b2) || cur[t2].includes(b1)) continue;
      cur[t1][i1] = b2; cur[t2][i2] = b1;
      const nxtEval = evalPort(cur);
      const delta = nxtEval.loss - curEval.loss;
      if (delta <= 0 || rng() < Math.exp(-delta / temp)) {
        curEval = nxtEval;
      } else {
        cur[t1][i1] = b1; cur[t2][i2] = b2;
      }
    }
    if (curEval.loss < bestLoss) {
      bestLoss = curEval.loss;
      bestTickets = cur.map(t => [...t].sort((a, b) => a - b));
    }
  }

  const scored = bestTickets.map(t => scoreTicketJS(t)).sort((a, b) => a.q_rel - b.q_rel);
  scored.forEach((st, idx) => { st.wheel_id = `W${idx + 1}`; });
  const finalStats = evalPort(scored.map(s => s.nums));

  const tMasks = scored.map(s => {
    let m = 0;
    s.nums.forEach(b => { m |= (1 << idxOfBall[b]); });
    return m;
  });

  function exactCondCov(kHit) {
    let total = 0, hit3 = 0, hit4 = 0;
    function rec(start, left, mask) {
      if (left === 0) {
        total++;
        let best = 0;
        for (let i = 0; i < 6; i++) {
          const ov = popcount32(mask & tMasks[i]);
          if (ov > best) best = ov;
        }
        if (best >= 3) hit3++;
        if (best >= 4) hit4++;
        return;
      }
      for (let i = start; i <= poolSize - left; i++) {
        rec(i + 1, left - 1, mask | (1 << i));
      }
    }
    rec(0, kHit, 0);
    return { total_cases: total, p_hit_3plus: hit3 / total, p_hit_4plus: hit4 / total };
  }

  const condCov = { "4": exactCondCov(4), "5": exactCondCov(5), "6": exactCondCov(6) };

  const rngMC = mulberry32(777123);
  const deck = Int8Array.from({length: 49}, (_, i) => i + 1);
  const ballInTicket = new Uint8Array(50);
  scored.forEach((s, tIdx) => s.nums.forEach(b => { ballInTicket[b] |= (1 << tIdx); }));
  const nMC = 25000;
  let anyHits = 0;
  const hitCnt = new Int8Array(6);
  for (let s = 0; s < nMC; s++) {
    hitCnt.fill(0);
    for (let k = 0; k < 6; k++) {
      const j = k + Math.floor(rngMC() * (49 - k));
      const tmp = deck[k]; deck[k] = deck[j]; deck[j] = tmp;
      const bm = ballInTicket[deck[k]];
      if (bm) {
        for (let t = 0; t < 6; t++) if (bm & (1 << t)) hitCnt[t]++;
      }
    }
    if (hitCnt[0] >= 3 || hitCnt[1] >= 3 || hitCnt[2] >= 3 || hitCnt[3] >= 3 || hitCnt[4] >= 3 || hitCnt[5] >= 3) {
      anyHits++;
    }
  }
  const pSinglePrize = 260624 / TOTAL_COMBOS;
  const p6Indep = 1.0 - Math.pow(1.0 - pSinglePrize, 6);

  return {
    pool: wheelPool,
    pool_size: poolSize,
    n_tickets: nTickets,
    tickets: scored,
    max_overlap: finalStats.maxOv,
    mean_overlap: finalStats.meanOv,
    unique_pairs: finalStats.uniquePairs,
    total_pool_pairs: 153,
    unique_triples: finalStats.uniqueTriples,
    total_pool_triples: 816,
    mean_q_rel: finalStats.meanQ,
    cond_cov: condCov,
    p_any_prize_draw: anyHits / nMC,
    p_6indep_any_prize: p6Indep,
  };
}

function normTwoSidedP(z) {
  const x = Math.abs(z) / Math.SQRT2;
  const t = 1.0 / (1.0 + 0.3275911 * x);
  const poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  return poly * Math.exp(-x * x);
}

function chi2Df4P(c) {
  return (1.0 + 0.5 * c) * Math.exp(-0.5 * c);
}

function validateHistoryLive(draws, top5, wheel) {
  const nDraws = draws.length;
  const allTickets = top5.map(t => t.nums).concat(wheel.tickets.map(t => t.nums));
  const nT = allTickets.length;

  const ballMask = new Int32Array(50);
  allTickets.forEach((nums, ti) => nums.forEach(b => { ballMask[b] |= (1 << ti); }));

  const obsDist = [0, 0, 0, 0, 0];
  let totalMatches = 0, totalPrizes = 0;
  const drawMeans = new Float64Array(nDraws);
  const mCnt = new Int8Array(nT);

  for (let d = 0; d < nDraws; d++) {
    const dr = draws[d];
    mCnt.fill(0);
    for (let k = 0; k < 6; k++) {
      const bm = ballMask[dr.main[k]];
      for (let ti = 0; ti < nT; ti++) if (bm & (1 << ti)) mCnt[ti]++;
    }
    let dSum = 0;
    for (let ti = 0; ti < nT; ti++) {
      const m = mCnt[ti];
      dSum += m;
      totalMatches += m;
      obsDist[m >= 4 ? 4 : m]++;
      if (m >= 3) totalPrizes++;
    }
    drawMeans[d] = dSum / nT;
  }

  const totalTrials = nDraws * nT;
  const expDist = HYPERGEOM_GROUPED_P.map(p => p * totalTrials);
  let chi2 = 0;
  for (let i = 0; i < 5; i++) {
    const diff = obsDist[i] - expDist[i];
    chi2 += (diff * diff) / expDist[i];
  }
  const chi2P = chi2Df4P(chi2);

  const obsMean = totalMatches / totalTrials;
  const expMean = 36.0 / 49.0;
  let ss = 0;
  for (let d = 0; d < nDraws; d++) {
    const diff = drawMeans[d] - obsMean;
    ss += diff * diff;
  }
  const seDraw = Math.sqrt((ss / Math.max(1, nDraws - 1)) / nDraws);
  const zMean = seDraw > 0 ? (obsMean - expMean) / seDraw : 0;
  const pMean = normTwoSidedP(zMean);

  const sortedBalls = Array.from({length: 49}, (_, i) => i + 1).sort((a, b) => U_ARR[a] - U_ARR[b]);
  let anti18Obs = 0, pop18Obs = 0;
  for (let i = 0; i < 18; i++) anti18Obs += LIVE.countsMain[sortedBalls[i]];
  for (let i = 31; i < 49; i++) pop18Obs += LIVE.countsMain[sortedBalls[i]];
  const pool18Exp = nDraws * 6 * 18 / 49;
  const var18Draw = 6 * (18 / 49) * (31 / 49) * (43 / 48);
  const sd18 = Math.sqrt(nDraws * var18Draw);
  const zAnti18 = (anti18Obs - pool18Exp) / sd18;
  const zPop18 = (pop18Obs - pool18Exp) / sd18;

  return {
    n_draws: nDraws,
    n_tickets_tested: nT,
    total_ticket_draws: totalTrials,
    obs_mean_matches: obsMean,
    exp_mean_matches: expMean,
    z_mean_matches: zMean,
    p_mean_matches: pMean,
    match_chi2: chi2,
    match_chi2_p: chi2P,
    obs_match_dist: obsDist,
    exp_match_dist: expDist,
    match_labels: ["0 Matches", "1 Match", "2 Matches", "3 Matches", "4+ Matches"],
    total_prizes_obs: totalPrizes,
    total_prizes_exp: totalTrials * (260624 / TOTAL_COMBOS),
    obs_hit_rate: totalPrizes / totalTrials,
    exp_hit_rate: 260624 / TOTAL_COMBOS,
    anti18_obs: anti18Obs,
    pop18_obs: pop18Obs,
    pool18_exp: pool18Exp,
    z_anti18: zAnti18,
    p_anti18: normTwoSidedP(zAnti18),
    z_pop18: zPop18,
    p_pop18: normTwoSidedP(zPop18),
  };
}

function poissonSplit(lam) {
  if (lam < 1e-9) return 1.0 - 0.5 * lam;
  return (1.0 - Math.exp(-lam)) / lam;
}

function computeEVJS(qManual, pool1, nTickets, isCascade) {
  const totalPrizePool = PRIZE_POOL_SHARE * nTickets;
  const pNoG1 = isCascade ? Math.exp(-nTickets / TOTAL_COMBOS) : 0.0;
  const cascadeG2 = isCascade ? pool1 * pNoG1 : 0.0;

  let evTotal = 0, evG1 = 0, evFixed = 0;
  const groups = CONFIG.group_info.map(g => {
    const prob = g.ways / TOTAL_COMBOS;
    let qg = 1.0, lam = nTickets * prob, split = 1.0, pool = 0, expPay = 0;
    if (g.type === "parimutuel") {
      qg = P_QP + (1.0 - P_QP) * Math.pow(qManual, g.m_match / 6.0);
      lam = nTickets * prob * qg;
      split = poissonSplit(lam);
      if (g.group === 1) pool = pool1;
      else if (g.group === 2) pool = g.pool_pct * totalPrizePool + cascadeG2;
      else pool = g.pool_pct * totalPrizePool;
      expPay = pool * split;
    } else {
      expPay = g.fixed;
    }
    const ev = prob * expPay;
    evTotal += ev;
    if (g.group === 1) evG1 = ev;
    if (g.type === "fixed") evFixed += ev;
    return { ...g, prob, odds: TOTAL_COMBOS / g.ways, qg, lam, split, pool, expPay, ev };
  });
  return { evTotal, evG1, evFixed, g1Split: groups[0].split, g1ExpPay: groups[0].expPay, g1Lam: groups[0].lam, cascadeG2, groups };
}

function getActiveEVParams() {
  const pool1M = parseFloat(document.getElementById("jackpotSlider").value);
  const tixM = parseFloat(document.getElementById("ticketsSlider").value);
  const isCas = document.getElementById("cascadeToggle").checked;
  const scen = CONFIG.scenarios.find(x => x.id === activeScenarioId);
  const label = scen ? scen.short : `$${pool1M.toFixed(1)}M`;
  return { pool1: pool1M * 1e6, nTix: tixM * 1e6, isCas, pool1M, tixM, label };
}

function lerpColorDark(t) {
  // Rich dark-theme heatmap: deep emerald (anti-pop) -> teal -> warm amber -> crimson (crowded)
  const stops = [
    [0.00, [6, 95, 70]],
    [0.32, [16, 185, 129]],
    [0.56, [217, 119, 6]],
    [0.80, [220, 38, 38]],
    [1.00, [153, 27, 27]],
  ];
  const clamped = Math.max(0, Math.min(1, t));
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i], [t1, c1] = stops[i + 1];
    if (clamped <= t1) {
      const a = (clamped - t0) / (t1 - t0);
      const r = Math.round(c0[0] + a * (c1[0] - c0[0]));
      const g = Math.round(c0[1] + a * (c1[1] - c0[1]));
      const b = Math.round(c0[2] + a * (c1[2] - c0[2]));
      return { bg: `rgb(${r},${g},${b})`, fg: (r*0.299 + g*0.587 + b*0.114) > 158 ? "#041c14" : "#f8fafc" };
    }
  }
  return { bg: "#991b1b", fg: "#f8fafc" };
}

// =========================================================================
// LIVE RENDERING PIPELINE (CALLED ON LOAD & ON EVERY DATASET UPDATE)
// =========================================================================

function recomputeAndRender(draws, nextInfo, source) {
  if (!draws || !draws.length) return;
  const firstDraw = draws[0];
  const lastDraw = draws[draws.length - 1];

  LIVE.draws = draws;
  LIVE.nextInfo = nextInfo;
  LIVE.source = source;
  LIVE.lastDraw = lastDraw;
  LIVE.prevMainSet = new Set(lastDraw.main);
  LIVE.prevMainMask.fill(0);
  lastDraw.main.forEach(x => { LIVE.prevMainMask[x] = 1; });
  LIVE.prevAdd = lastDraw.add;

  LIVE.countsMain.fill(0);
  LIVE.countsAdd.fill(0);
  LIVE.countsAll7.fill(0);
  for (let i = 0; i < draws.length; i++) {
    const dr = draws[i];
    for (let k = 0; k < 6; k++) {
      const b = dr.main[k];
      LIVE.countsMain[b]++;
      LIVE.countsAll7[b]++;
    }
    LIVE.countsAdd[dr.add]++;
    LIVE.countsAll7[dr.add]++;
  }

  LIVE.top5 = generateTop5Live();
  LIVE.wheel = generateWheelLive();
  LIVE.popularBenchmark = scoreTicketJS([7, 8, 12, 16, 18, 28]);
  LIVE.validation = validateHistoryLive(draws, LIVE.top5, LIVE.wheel);

  selectedNums = [...LIVE.top5[0].nums];
  selectedSpotRank = 1;

  // Dynamic labels & titles
  document.getElementById("btnHistOverlay").textContent = `History (${draws.length.toLocaleString()})`;
  document.getElementById("slipSubtitle").innerHTML =
    `Click any 6 boxes or any spotlight ticket above to inspect split &amp; EV. Star (<span style="color:#facc15;font-weight:700;">★</span>) marks latest Draw #${lastDraw.draw}.`;
  document.getElementById("slipLastDrawLegend").innerHTML =
    `<strong style="color:#facc15;">★</strong> = #${lastDraw.draw} (${lastDraw.main.join(", ")} + ${lastDraw.add})`;
  document.getElementById("btnEchoPreset").textContent = `#${lastDraw.draw} Echo`;
  document.getElementById("wheelTitle").textContent =
    `Draw #${nextInfo.draw} — Optimized 6-Ticket Anti-Popularity Covering Wheel ($6 Portfolio)`;
  document.getElementById("historyTitle").textContent =
    `Historical Sanity Validation (${draws.length.toLocaleString()} Draws: #${firstDraw.draw}–#${lastDraw.draw})`;
  document.getElementById("historySubtitle").textContent =
    `Proving zero loss of win probability across all ${draws.length.toLocaleString()} draws (${firstDraw.date} to ${lastDraw.date}).`;
  document.getElementById("totoFooterLeft").innerHTML =
    `Model 1: 9×6 Anti-Popularity EV &amp; Covering Optimizer · Live on ${draws.length.toLocaleString()} Draws (#${firstDraw.draw}–#${lastDraw.draw}) · Target: Draw #${nextInfo.draw} (${nextInfo.date})`;

  if (!evControlsBound) { initEVControls(); evControlsBound = true; }
  renderSpotlight();
  renderKPIs();
  renderWheel();
  renderBetSlip();
  renderScorer();
  updateEVSimulator();
  renderHistoricalValidation();
}

function renderSpotlight() {
  if (!LIVE.top5.length || !LIVE.nextInfo) return;
  const nxt = LIVE.nextInfo;
  const evP = getActiveEVParams();
  const t1 = LIVE.top5[0];
  const ev1 = computeEVJS(t1.q_manual, evP.pool1, evP.nTix, evP.isCas);

  document.getElementById("spotTitle").textContent =
    `Draw #${nxt.draw} Predictions · ${nxt.dayShort}, ${nxt.date}`;
  document.getElementById("spotSubtitle").textContent =
    `Perfectly Random 6/49 · Minimize Pari-Mutuel Jackpot Splits on the Asymmetric 9×6 Bet Slip`;

  const primaryEl = document.getElementById("spotPrimaryCard");
  primaryEl.classList.toggle("selected", selectedSpotRank === 1);
  primaryEl.onclick = () => selectSpotlightPick(1);
  primaryEl.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); selectSpotlightPick(1); } };
  primaryEl.innerHTML = `
    <div class="toto-primary-left">
      <div class="toto-rank-pill">
        <span class="toto-rank-badge">★ TOP PICK #1</span>
        <span class="toto-rank-hint">Click to highlight on 9×6 slip</span>
      </div>
      <div class="toto-ball-row">
        ${t1.nums.map(n => `<span class="toto-ball-lg">${String(n).padStart(2, "0")}</span>`).join("")}
      </div>
    </div>
    <div class="toto-primary-metrics">
      <div class="toto-pmetric">
        <div class="toto-pmetric-lbl">Solo Mult</div>
        <div class="toto-pmetric-val">${t1.solo_mult.toFixed(2)}×</div>
      </div>
      <div class="toto-pmetric">
        <div class="toto-pmetric-lbl">Crowd Factor</div>
        <div class="toto-pmetric-val">${t1.q_rel.toFixed(3)}×</div>
      </div>
      <div class="toto-pmetric">
        <div class="toto-pmetric-lbl">EV (${evP.label})</div>
        <div class="toto-pmetric-val accent">$${ev1.evTotal.toFixed(3)}</div>
      </div>
    </div>
  `;

  const altEl = document.getElementById("spotAltGrid");
  altEl.innerHTML = LIVE.top5.slice(1).map(t => {
    const evT = computeEVJS(t.q_manual, evP.pool1, evP.nTix, evP.isCas);
    const isSel = selectedSpotRank === t.rank;
    return `
      <div class="toto-alt-card ${isSel ? 'selected' : ''}" role="button" tabindex="0" onclick="selectSpotlightPick(${t.rank})">
        <div class="toto-alt-top">
          <span class="toto-alt-rank">PICK #${t.rank}</span>
          <span class="toto-alt-tag">Grade ${t.grade}</span>
        </div>
        <div class="toto-alt-balls">
          ${t.nums.map(n => `<span class="toto-ball-md">${String(n).padStart(2, "0")}</span>`).join("")}
        </div>
        <div class="toto-alt-meta">
          <span>Solo <strong class="mono" style="color:#f8fafc;">${t.solo_mult.toFixed(2)}×</strong></span>
          <span>EV <strong class="mono" style="color:var(--accent);">$${evT.evTotal.toFixed(3)}</strong></span>
        </div>
      </div>
    `;
  }).join("");
}

function selectSpotlightPick(rank) {
  const t = LIVE.top5[rank - 1];
  if (!t) return;
  selectedSpotRank = rank;
  selectedNums = [...t.nums];
  renderSpotlight();
  renderBetSlip();
  renderScorer();
  updateEVSimulator();
}

function renderKPIs() {
  const t1 = LIVE.top5[0];
  const evP = getActiveEVParams();
  const evM1 = computeEVJS(t1.q_manual, evP.pool1, evP.nTix, evP.isCas);
  const evQP = computeEVJS(1.0, evP.pool1, evP.nTix, evP.isCas);
  const evPop = computeEVJS(LIVE.popularBenchmark.q_manual, evP.pool1, evP.nTix, evP.isCas);
  const edgeQP = ((evM1.evTotal / evQP.evTotal) - 1) * 100;
  const ratioPop = evM1.evTotal / evPop.evTotal;
  const w = LIVE.wheel;
  const val = LIVE.validation;

  document.getElementById("kpiStrip").innerHTML = `
    <div class="toto-kpi">
      <div class="toto-kpi-label">Top Pick Solo-Payout Mult</div>
      <div class="toto-kpi-value accent">${t1.solo_mult.toFixed(2)}×</div>
      <div class="toto-kpi-sub">q_rel = ${t1.q_rel.toFixed(3)} · q_man = ${t1.q_manual.toFixed(4)} vs 1.00 avg</div>
    </div>
    <div class="toto-kpi">
      <div class="toto-kpi-label">${evP.label} EV Edge vs Quick Pick</div>
      <div class="toto-kpi-value accent">+${edgeQP.toFixed(1)}%</div>
      <div class="toto-kpi-sub">$${evM1.evTotal.toFixed(3)} vs $${evQP.evTotal.toFixed(3)} QP · <strong>${ratioPop.toFixed(2)}×</strong> vs Popular</div>
    </div>
    <div class="toto-kpi">
      <div class="toto-kpi-label">6-Ticket Covering Wheel ($6)</div>
      <div class="toto-kpi-value">${w.pool_size} Balls (2×)</div>
      <div class="toto-kpi-sub">Max overlap ≤ ${w.max_overlap} (avg ${w.mean_overlap.toFixed(2)}) · ${w.unique_pairs}/${w.total_pool_pairs} pairs</div>
    </div>
    <div class="toto-kpi">
      <div class="toto-kpi-label">${val.n_draws.toLocaleString()}-Draw Sanity Check</div>
      <div class="toto-kpi-value accent">p = ${val.match_chi2_p.toFixed(3)}</div>
      <div class="toto-kpi-sub">Obs ${val.obs_mean_matches.toFixed(4)} vs Exp ${val.exp_mean_matches.toFixed(4)} matches · Zero odds loss</div>
    </div>
  `;
}

function renderBetSlip() {
  const grid = document.getElementById("betSlipGrid");
  const uVals = CONFIG.surface.map(r => r.u);
  const uMin = Math.min(...uVals), uMax = Math.max(...uVals);

  let cMin = 1e9, cMax = -1;
  for (let b = 1; b <= 49; b++) {
    const c = LIVE.countsMain[b];
    if (c < cMin) cMin = c;
    if (c > cMax) cMax = c;
  }

  const wheelSet = new Set(LIVE.wheel ? LIVE.wheel.pool : []);
  const selSet = new Set(selectedNums);

  let html = `<div class="slip-col-hdr"></div>`;
  for (let c = 1; c <= 9; c++) html += `<div class="slip-col-hdr">C${c}</div>`;

  for (let r = 0; r < 6; r++) {
    html += `<div class="slip-row-hdr">R${r + 1}</div>`;
    for (let c = 0; c < 9; c++) {
      const num = r * 9 + c + 1;
      if (num <= 49) {
        const rec = REC_BY_NUM[num];
        const cnt = LIVE.countsMain[num];
        let bg = "#111b31", fg = "#f1f5f9", sub = "";
        if (currentOverlay === "popularity") {
          const t = (rec.u - uMin) / (uMax - uMin);
          const col = lerpColorDark(t);
          bg = col.bg; fg = col.fg;
          sub = rec.u.toFixed(2);
        } else if (currentOverlay === "history") {
          const t = (cnt - cMin) / Math.max(1, cMax - cMin);
          const col = lerpColorDark(t);
          bg = col.bg; fg = col.fg;
          sub = `${cnt}×`;
        } else {
          bg = "#131f38"; fg = "#fda4af";
          sub = rec.u <= 0.65 ? "LOW" : (rec.u >= 1.35 ? "HIGH" : "");
        }
        const isSel = selSet.has(num);
        const isWheel = showWheelPool && wheelSet.has(num);
        const isLast = LIVE.prevMainSet.has(num) || num === LIVE.prevAdd;
        const cls = [
          "slip-cell",
          isSel ? "selected" : "",
          isWheel ? "wheel-hl" : "",
          isLast ? "last-draw-dot" : ""
        ].join(" ");
        html += `<div class="${cls}" style="background:${bg};color:${fg};" onclick="toggleBall(${num})" onmouseenter="inspectBall(${num})">
          <div class="num mono">${String(num).padStart(2, "0")}</div>
          <div class="sub mono">${sub}</div>
        </div>`;
      } else if (r === 5 && c === 4) {
        html += `<div class="void-cutout">
          <span class="void-box">QP</span>
          <span class="void-box">VOID</span>
          <span style="font-size:10px;color:#fecdd3;">CUTOUT (41–45)</span>
        </div>`;
      }
    }
  }
  grid.innerHTML = html;
}

function inspectBall(num) {
  const rec = REC_BY_NUM[num];
  const nDraws = LIVE.draws.length;
  const cnt = LIVE.countsMain[num];
  const cntAdd = LIVE.countsAdd[num];
  const cntAll7 = LIVE.countsAll7[num];
  const exp = nDraws * 6 / 49;
  const sd = Math.sqrt(nDraws * (6 / 49) * (43 / 49));
  const z = (cnt - exp) / sd;
  document.getElementById("hoverInspector").innerHTML = `
    <span class="m1-ball sm ${rec.u < 0.72 ? 'emerald' : (rec.u > 1.25 ? 'red' : '')}">${num}</span>
    <div><strong style="color:#ffffff;">R${rec.row + 1}·C${rec.col + 1}</strong> (${rec.zone_label})</div>
    <div><strong style="color:var(--accent);">u₉ₓ₆ = <span class="mono">${rec.u.toFixed(3)}</span></strong></div>
    <div>Bday <span class="mono">${rec.f_bday.toFixed(2)}</span> × Spatial <span class="mono">${rec.f_spatial.toFixed(2)}</span> × Cult <span class="mono">${rec.f_culture.toFixed(2)}</span> (${rec.cult_label})</div>
    <div>Main: <strong class="mono" style="color:#ffffff;">${cnt}</strong> (exp ${exp.toFixed(1)}, z=${z >= 0 ? '+' : ''}${z.toFixed(2)}) · Add <span class="mono">${cntAdd}</span> · All-7 <span class="mono">${cntAll7}</span></div>
  `;
}

function toggleBall(num) {
  const idx = selectedNums.indexOf(num);
  if (idx >= 0) {
    selectedNums.splice(idx, 1);
  } else {
    if (selectedNums.length >= 6) selectedNums.shift();
    selectedNums.push(num);
  }
  selectedNums.sort((a, b) => a - b);
  selectedSpotRank = matchTop5Rank(selectedNums);
  renderSpotlight();
  renderBetSlip();
  renderScorer();
  updateEVSimulator();
}

function matchTop5Rank(nums) {
  if (nums.length !== 6) return 0;
  for (let i = 0; i < LIVE.top5.length; i++) {
    const t = LIVE.top5[i].nums;
    if (t.every((v, k) => v === nums[k])) return i + 1;
  }
  return 0;
}

function selectTicket(nums) {
  selectedNums = [...nums].sort((a, b) => a - b);
  selectedSpotRank = matchTop5Rank(selectedNums);
  renderSpotlight();
  renderBetSlip();
  renderScorer();
  updateEVSimulator();
  window.scrollTo({ top: Math.max(0, document.getElementById("betSlipGrid").getBoundingClientRect().top + window.scrollY - 120), behavior: "smooth" });
}

function clearSelection() {
  selectedNums = [];
  selectedSpotRank = 0;
  renderSpotlight();
  renderBetSlip();
  renderScorer();
  updateEVSimulator();
}

function loadPreset(kind) {
  if (kind === "m1" && LIVE.top5.length) selectedNums = [...LIVE.top5[0].nums];
  else if (kind === "birthday") selectedNums = [7, 8, 12, 16, 18, 28];
  else if (kind === "column") selectedNums = [1, 10, 19, 28, 37, 46];
  else if (kind === "echo" && LIVE.lastDraw) selectedNums = [...LIVE.lastDraw.main];
  else if (kind === "random") {
    const pool = Array.from({length: 49}, (_, i) => i + 1);
    selectedNums = [];
    for (let i = 0; i < 6; i++) {
      const k = Math.floor(Math.random() * pool.length);
      selectedNums.push(pool.splice(k, 1)[0]);
    }
    selectedNums.sort((a, b) => a - b);
  }
  selectedSpotRank = matchTop5Rank(selectedNums);
  renderSpotlight();
  renderBetSlip();
  renderScorer();
  updateEVSimulator();
}

function toggleWheelOverlay() {
  showWheelPool = !showWheelPool;
  const btn = document.getElementById("btnToggleWheelPool");
  btn.textContent = showWheelPool ? "Hide 18-Ball Wheel Outline" : "Highlight All 18 Wheel Balls on Slip";
  renderBetSlip();
}

function renderScorer() {
  const ballsEl = document.getElementById("scorerBalls");
  const statusEl = document.getElementById("scorerStatus");
  const gradeEl = document.getElementById("scorerGrade");
  const metricsEl = document.getElementById("scorerMetrics");
  const tagsEl = document.getElementById("scorerTags");

  let bHtml = "";
  for (let i = 0; i < 6; i++) {
    if (i < selectedNums.length) {
      const n = selectedNums[i];
      const u = U_ARR[n];
      const cls = u < 0.72 ? "emerald" : (u > 1.25 ? "red" : "");
      bHtml += `<span class="m1-ball ${cls}">${String(n).padStart(2, "0")}</span>`;
    } else {
      bHtml += `<span class="m1-ball empty">?</span>`;
    }
  }
  ballsEl.innerHTML = bHtml;

  if (selectedNums.length < 6) {
    statusEl.textContent = `Pick ${6 - selectedNums.length} more number(s) on the 9×6 bet slip to score.`;
    gradeEl.textContent = "—";
    gradeEl.className = "grade-badge grade-C";
    metricsEl.innerHTML = `
      <div class="m1-mini"><div class="lbl">Market Crowding q_rel</div><div class="val mono">—</div></div>
      <div class="m1-mini"><div class="lbl">Solo-Payout Mult</div><div class="val mono">—</div></div>
      <div class="m1-mini"><div class="lbl">Manual q_man · φ</div><div class="val mono">—</div></div>
      <div class="m1-mini"><div class="lbl">Live Tier EV ($1)</div><div class="val mono">—</div></div>
    `;
    tagsEl.innerHTML = `<span class="m1-chip good">Click any 6 boxes on the 9×6 slip</span>`;
    return;
  }

  const sc = scoreTicketJS(selectedNums);
  const evP = getActiveEVParams();
  const evCur = computeEVJS(sc.q_manual, evP.pool1, evP.nTix, evP.isCas);
  const evQP = computeEVJS(1.0, evP.pool1, evP.nTix, evP.isCas);
  const diffPct = ((evCur.evTotal / evQP.evTotal) - 1) * 100;

  statusEl.textContent = `Sum = ${sc.sum} · Mean Ball Popularity u₉ₓ₆ = ${sc.u_mean.toFixed(3)}`;
  gradeEl.textContent = sc.grade;
  gradeEl.className = "grade-badge grade-" + sc.grade[0];

  metricsEl.innerHTML = `
    <div class="m1-mini">
      <div class="lbl">Market Crowding q_rel</div>
      <div class="val mono" style="color:${sc.q_rel < 0.7 ? '#34d399' : (sc.q_rel > 1.3 ? '#f87171' : '#ffffff')};">${sc.q_rel.toFixed(3)}×</div>
    </div>
    <div class="m1-mini">
      <div class="lbl">Solo-Payout Mult (1/q)</div>
      <div class="val mono">${sc.solo_mult.toFixed(2)}×</div>
    </div>
    <div class="m1-mini">
      <div class="lbl">Manual q_man · Pattern φ</div>
      <div class="val mono">${sc.q_manual.toFixed(4)} · ${sc.phi_pattern.toFixed(2)}×</div>
    </div>
    <div class="m1-mini">
      <div class="lbl">${evP.label} EV vs Quick Pick</div>
      <div class="val mono" style="color:${diffPct >= 0 ? '#34d399' : '#f87171'};">$${evCur.evTotal.toFixed(3)} (${diffPct >= 0 ? '+' : ''}${diffPct.toFixed(1)}%)</div>
    </div>
  `;

  tagsEl.innerHTML = sc.tags.map(t => `<span class="m1-chip ${t.kind}">${t.label} (×${t.mult})</span>`).join("");
}

function renderWheel() {
  const w = LIVE.wheel;
  const evP = getActiveEVParams();
  document.getElementById("wheelEvColHdr").textContent = `EV (${evP.label})`;

  const wtbody = document.getElementById("wheelTableBody");
  let portEV = 0;
  wtbody.innerHTML = w.tickets.map(t => {
    const evT = computeEVJS(t.q_manual, evP.pool1, evP.nTix, evP.isCas);
    portEV += evT.evTotal;
    const balls = t.nums.map(n => `<span class="m1-ball sm emerald">${String(n).padStart(2, "0")}</span>`).join(" ");
    return `<tr class="clickable-row" onclick='selectTicket(${JSON.stringify(t.nums)})'>
      <td class="mono" style="font-weight:800;color:var(--accent);">${t.wheel_id}</td>
      <td><div class="ball-row-sm">${balls}</div></td>
      <td class="mono">${t.sum}</td>
      <td class="mono" style="font-weight:700;color:#34d399;">${t.q_rel.toFixed(3)}×</td>
      <td class="mono" style="color:#ffffff;">${t.solo_mult.toFixed(2)}×</td>
      <td class="mono" style="font-weight:800;color:#ffffff;">$${evT.evTotal.toFixed(3)}</td>
    </tr>`;
  }).join("");

  const qp6EV = 6 * computeEVJS(1.0, evP.pool1, evP.nTix, evP.isCas).evTotal;
  const pop6EV = 6 * computeEVJS(LIVE.popularBenchmark.q_manual, evP.pool1, evP.nTix, evP.isCas).evTotal;

  document.getElementById("wheelSummaryBox").innerHTML = `
    <div style="font-size:13px;font-weight:800;color:#f8fafc;margin-bottom:8px;">18-Ball Anti-Popular Wheel Pool (2× Balanced)</div>
    <div class="ball-row-sm" style="margin-bottom:12px;">
      ${w.pool.map(n => `<span class="m1-ball sm emerald">${String(n).padStart(2, "0")}</span>`).join("")}
    </div>
    <div class="m1-mini-grid">
      <div class="m1-mini">
        <div class="lbl">Pairwise Overlap</div>
        <div class="val mono">Max ${w.max_overlap} <span style="font-size:11px;color:var(--muted);">(avg ${w.mean_overlap.toFixed(2)})</span></div>
      </div>
      <div class="m1-mini">
        <div class="lbl">Unique Pairs / Triples</div>
        <div class="val mono">${w.unique_pairs}/${w.total_pool_pairs} · ${w.unique_triples}</div>
      </div>
      <div class="m1-mini">
        <div class="lbl">Any-Prize Hit / Draw</div>
        <div class="val mono">${(w.p_any_prize_draw * 100).toFixed(2)}% <span style="font-size:11px;color:var(--muted);">(6 QP: ${(w.p_6indep_any_prize * 100).toFixed(2)}%)</span></div>
      </div>
      <div class="m1-mini">
        <div class="lbl">$6 Portfolio EV (${evP.label})</div>
        <div class="val mono" style="color:var(--accent);">$${portEV.toFixed(2)} <span style="font-size:11px;color:var(--muted);">(QP $${qp6EV.toFixed(2)} / Pop $${pop6EV.toFixed(2)})</span></div>
      </div>
    </div>
    <div style="font-size:11.5px;color:var(--text-soft);line-height:1.6;">
      <strong style="color:#ffffff;">Conditional Wheel Coverage Guarantees</strong> (if <em>k</em> of 6 drawn numbers fall in our 18-ball pool):<br>
      • <strong>k = 4</strong> in pool → <strong class="mono" style="color:var(--accent);">${(w.cond_cov["4"].p_hit_3plus * 100).toFixed(1)}%</strong> chance of ≥1 Group 5–7+ prize<br>
      • <strong>k = 5</strong> in pool → <strong class="mono" style="color:var(--accent);">${(w.cond_cov["5"].p_hit_3plus * 100).toFixed(1)}%</strong> chance of ≥3-match (<span class="mono">${(w.cond_cov["5"].p_hit_4plus * 100).toFixed(1)}%</span> ≥4-match)<br>
      • <strong>k = 6</strong> in pool → <strong class="mono" style="color:var(--accent);">${(w.cond_cov["6"].p_hit_3plus * 100).toFixed(1)}%</strong> chance of ≥3-match (<span class="mono">${(w.cond_cov["6"].p_hit_4plus * 100).toFixed(1)}%</span> ≥4-match)
    </div>
  `;
}

function applyScenario(scenId) {
  activeScenarioId = scenId;
  const sc = CONFIG.scenarios.find(x => x.id === scenId);
  if (sc) {
    document.getElementById("jackpotSlider").value = sc.pool1 / 1e6;
    document.getElementById("ticketsSlider").value = sc.n_tickets / 1e6;
    document.getElementById("cascadeToggle").checked = sc.is_cascade;
  }
  syncScenarioButtons();
  renderSpotlight();
  renderKPIs();
  renderWheel();
  renderScorer();
  updateEVSimulator();
}

function syncScenarioButtons() {
  document.querySelectorAll("#spotScenarioSeg .toto-seg-btn, #scenarioButtons .toto-seg-btn").forEach(b => {
    b.classList.toggle("active", b.dataset.scen === activeScenarioId);
  });
}

function initEVControls() {
  const wrap = document.getElementById("scenarioButtons");
  wrap.innerHTML = CONFIG.scenarios.map(s => `
    <button type="button" class="toto-seg-btn ${s.id === activeScenarioId ? 'active' : ''}" data-scen="${s.id}">${s.pill}</button>
  `).join("");

  document.querySelectorAll("#spotScenarioSeg .toto-seg-btn, #scenarioButtons .toto-seg-btn").forEach(btn => {
    btn.addEventListener("click", () => applyScenario(btn.dataset.scen));
  });

  ["jackpotSlider", "ticketsSlider", "cascadeToggle"].forEach(id => {
    document.getElementById(id).addEventListener("input", () => {
      activeScenarioId = "";
      syncScenarioButtons();
      renderSpotlight();
      renderKPIs();
      renderWheel();
      renderScorer();
      updateEVSimulator();
    });
  });
}

function updateEVSimulator() {
  if (!LIVE.top5.length) return;
  const evP = getActiveEVParams();

  document.getElementById("jackpotValLabel").textContent = `$${evP.pool1M.toFixed(1)}M`;
  document.getElementById("ticketsValLabel").textContent = `${evP.tixM.toFixed(1)}M`;

  const evPop = computeEVJS(LIVE.popularBenchmark.q_manual, evP.pool1, evP.nTix, evP.isCas);
  const evQP = computeEVJS(1.0, evP.pool1, evP.nTix, evP.isCas);
  const evM1 = computeEVJS(LIVE.top5[0].q_manual, evP.pool1, evP.nTix, evP.isCas);

  let evCustom = null, customLabel = "Selected Ticket";
  if (selectedNums.length === 6) {
    const sc = scoreTicketJS(selectedNums);
    evCustom = computeEVJS(sc.q_manual, evP.pool1, evP.nTix, evP.isCas);
    customLabel = `Selected (${sc.grade}, q=${sc.q_rel.toFixed(2)})`;
  }

  const edgePct = ((evM1.evTotal / evQP.evTotal) - 1) * 100;
  const popRatio = evM1.evTotal / evPop.evTotal;

  document.getElementById("evCompareCards").innerHTML = `
    <div class="ev-card bad">
      <div class="title">Popular Trap (q=${LIVE.popularBenchmark.q_rel.toFixed(2)})</div>
      <div class="big mono" style="color:#f87171;">$${evPop.evTotal.toFixed(3)}</div>
      <div class="detail">G1 Split: <strong>${(evPop.g1Split*100).toFixed(1)}%</strong> · E[G1|win] $${(evPop.g1ExpPay/1e6).toFixed(2)}M</div>
    </div>
    <div class="ev-card">
      <div class="title">Uniform Quick Pick (q=1.00)</div>
      <div class="big mono">$${evQP.evTotal.toFixed(3)}</div>
      <div class="detail">G1 Split: <strong>${(evQP.g1Split*100).toFixed(1)}%</strong> · E[G1|win] $${(evQP.g1ExpPay/1e6).toFixed(2)}M</div>
    </div>
    <div class="ev-card highlight">
      <div class="title">Model 1 Top Pick (q=${LIVE.top5[0].q_rel.toFixed(2)})</div>
      <div class="big mono" style="color:#34d399;">$${evM1.evTotal.toFixed(3)}</div>
      <div class="detail"><strong>+${edgePct.toFixed(1)}% vs QP</strong> · <strong>${popRatio.toFixed(2)}× vs Pop</strong> · Split ${(evM1.g1Split*100).toFixed(1)}%</div>
    </div>
    <div class="ev-card blue">
      <div class="title">${customLabel}</div>
      <div class="big mono" style="color:#38bdf8;">${evCustom ? '$' + evCustom.evTotal.toFixed(3) : '—'}</div>
      <div class="detail">${evCustom ? `G1 Split: <strong>${(evCustom.g1Split*100).toFixed(1)}%</strong> · E[G1|win] $${(evCustom.g1ExpPay/1e6).toFixed(2)}M` : 'Pick 6 numbers on slip'}</div>
    </div>
  `;

  const bars = [
    { name: "Popular Trap", ev: evPop, color: "#ef4444" },
    { name: "Quick Pick", ev: evQP, color: "#64748b" },
    { name: "Model 1 #1", ev: evM1, color: "#10b981" },
  ];
  if (evCustom) bars.push({ name: "Your Ticket", ev: evCustom, color: "#38bdf8" });

  const maxEV = Math.max(1.05, ...bars.map(b => b.ev.evTotal)) * 1.12;
  const rowH = 38, padL = 110, padR = 85, w = 780, h = bars.length * rowH + 36;
  const barW = w - padL - padR;

  let svg = `<svg viewBox="0 0 ${w} ${h}" style="width:100%;height:auto;display:block;background:#0b1222;border:1px solid rgba(148,163,184,0.2);border-radius:10px;">`;
  const x1 = padL + (1.0 / maxEV) * barW;
  svg += `<line x1="${x1}" y1="10" x2="${x1}" y2="${h - 20}" stroke="#e2e8f0" stroke-dasharray="4 3" stroke-width="1.2" opacity="0.4"/>`;
  svg += `<text x="${x1}" y="${h - 6}" text-anchor="middle" font-size="10.5" fill="#94a3b8" font-weight="700">$1.00 Ticket Cost</text>`;

  bars.forEach((b, i) => {
    const y = 14 + i * rowH;
    const totalPx = (b.ev.evTotal / maxEV) * barW;
    const fixPx = (b.ev.evFixed / maxEV) * barW;
    const g1Px = (b.ev.evG1 / maxEV) * barW;
    const midPx = Math.max(0, totalPx - fixPx - g1Px);
    svg += `<text x="${padL - 10}" y="${y + 17}" text-anchor="end" font-size="12" font-weight="700" fill="#cbd5e1">${b.name}</text>`;
    svg += `<rect x="${padL}" y="${y + 3}" width="${fixPx}" height="22" rx="3" fill="#475569"/>`;
    svg += `<rect x="${padL + fixPx}" y="${y + 3}" width="${midPx}" height="22" fill="#f59e0b"/>`;
    svg += `<rect x="${padL + fixPx + midPx}" y="${y + 3}" width="${g1Px}" height="22" rx="3" fill="${b.color}"/>`;
    svg += `<text x="${padL + totalPx + 8}" y="${y + 18}" font-size="12" font-weight="800" fill="#f8fafc">$${b.ev.evTotal.toFixed(3)}</text>`;
  });
  svg += `<rect x="${padL}" y="${h - 15}" width="10" height="8" fill="#475569"/><text x="${padL + 14}" y="${h - 8}" font-size="10" fill="#94a3b8">Fixed G5-G7 ($0.241)</text>`;
  svg += `<rect x="${padL + 135}" y="${h - 15}" width="10" height="8" fill="#f59e0b"/><text x="${padL + 149}" y="${h - 8}" font-size="10" fill="#94a3b8">Pari-Mutuel G2-G4</text>`;
  svg += `<rect x="${padL + 265}" y="${h - 15}" width="10" height="8" fill="#10b981"/><text x="${padL + 279}" y="${h - 8}" font-size="10" fill="#94a3b8">Group 1 Jackpot EV</text>`;
  svg += `</svg>`;
  document.getElementById("evBarChartWrap").innerHTML = svg;

  const gtbody = document.getElementById("evGroupTableBody");
  gtbody.innerHTML = evM1.groups.map((gm, idx) => {
    const gq = evQP.groups[idx];
    const poolStr = gm.type === "fixed" ? `$${gm.fixed.toFixed(0)} Fixed` : `$${(gm.pool / 1e6).toFixed(2)}M Pool`;
    const splitStr = gm.type === "fixed" ? "No Split (100%)" : `${(gm.split*100).toFixed(1)}% vs ${(gq.split*100).toFixed(1)}%`;
    return `<tr>
      <td style="font-weight:800;color:#ffffff;">Group ${gm.group}</td>
      <td>${gm.match}</td>
      <td class="mono">1 in ${Math.round(gm.odds).toLocaleString()}</td>
      <td class="mono">${poolStr}</td>
      <td class="mono">${gm.lam.toFixed(2)}</td>
      <td class="mono">${splitStr}</td>
      <td class="mono" style="font-weight:700;color:#f8fafc;">$${Math.round(gm.expPay).toLocaleString()}</td>
      <td class="mono" style="font-weight:800;color:#34d399;">$${gm.ev.toFixed(4)}</td>
      <td class="mono" style="color:var(--muted);">$${gq.ev.toFixed(4)}</td>
    </tr>`;
  }).join("") + `<tr class="total-row">
    <td colspan="7">Total Expected Value per $1 Ordinary Ticket ${evP.isCas ? '(incl. $' + (evM1.cascadeG2/1e6).toFixed(2) + 'M expected G1→G2 cascade)' : ''}</td>
    <td class="mono" style="color:#34d399;">$${evM1.evTotal.toFixed(4)}</td>
    <td class="mono">$${evQP.evTotal.toFixed(4)}</td>
  </tr>`;
}

function renderHistoricalValidation() {
  const v = LIVE.validation;
  const first = LIVE.draws[0];
  const last = LIVE.lastDraw;
  const obs = v.obs_match_dist, exp = v.exp_match_dist, lbls = v.match_labels;
  const maxVal = Math.max(...obs, ...exp) * 1.18;

  const w = 540, h = 220, padL = 48, padB = 36, padT = 24, padR = 14;
  const chartW = w - padL - padR, chartH = h - padT - padB;
  const grpW = chartW / lbls.length;

  let svg = `<svg viewBox="0 0 ${w} ${h}" style="width:100%;height:auto;display:block;background:#0b1222;border:1px solid rgba(148,163,184,0.2);border-radius:10px;">`;
  lbls.forEach((lbl, i) => {
    const x0 = padL + i * grpW + grpW * 0.14;
    const bw = grpW * 0.32;
    const hObs = (obs[i] / maxVal) * chartH;
    const hExp = (exp[i] / maxVal) * chartH;
    const yObs = padT + chartH - hObs;
    const yExp = padT + chartH - hExp;

    svg += `<rect x="${x0}" y="${yObs}" width="${bw}" height="${hObs}" rx="3" fill="#10b981"/>`;
    svg += `<rect x="${x0 + bw + 3}" y="${yExp}" width="${bw}" height="${hExp}" rx="3" fill="#475569"/>`;
    svg += `<text x="${x0 + bw/2}" y="${yObs - 4}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#6ee7b7">${obs[i]}</text>`;
    svg += `<text x="${x0 + bw + 3 + bw/2}" y="${yExp - 4}" text-anchor="middle" font-size="9.5" fill="#94a3b8">${Math.round(exp[i])}</text>`;
    svg += `<text x="${padL + (i + 0.5) * grpW}" y="${h - 13}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#cbd5e1">${lbl}</text>`;
  });
  svg += `<rect x="${padL}" y="7" width="10" height="8" fill="#10b981"/><text x="${padL+14}" y="14" font-size="10" font-weight="700" fill="#6ee7b7">Model 1 Observed (${v.n_tickets_tested} tickets × ${v.n_draws.toLocaleString()} draws)</text>`;
  svg += `<rect x="${padL+265}" y="7" width="10" height="8" fill="#475569"/><text x="${padL+279}" y="14" font-size="10" fill="#94a3b8">Exact Uniform Hypergeometric</text>`;
  svg += `</svg>`;
  document.getElementById("historyChartWrap").innerHTML = svg;

  document.getElementById("historyStatsBox").innerHTML = `
    <div class="m1-mini-grid">
      <div class="m1-mini">
        <div class="lbl">Match Dist χ² (df=4)</div>
        <div class="val mono">χ² = ${v.match_chi2.toFixed(2)}, p = ${v.match_chi2_p.toFixed(3)}</div>
      </div>
      <div class="m1-mini">
        <div class="lbl">Mean Matches / Ticket</div>
        <div class="val mono">${v.obs_mean_matches.toFixed(4)} <span style="font-size:11px;color:var(--muted);">(exp ${v.exp_mean_matches.toFixed(4)})</span></div>
      </div>
      <div class="m1-mini">
        <div class="lbl">Official Prizes (G1–G7)</div>
        <div class="val mono">${v.total_prizes_obs} <span style="font-size:11px;color:var(--muted);">(exp ${v.total_prizes_exp.toFixed(1)} · ${(v.obs_hit_rate*100).toFixed(2)}%)</span></div>
      </div>
      <div class="m1-mini">
        <div class="lbl">18 Anti-Pop vs Pop Hits</div>
        <div class="val mono">${v.anti18_obs} vs ${v.pop18_obs} <span style="font-size:11px;color:var(--muted);">(exp ${v.pool18_exp.toFixed(0)})</span></div>
      </div>
    </div>
    <div style="font-size:12px;color:var(--muted);">
      Across <strong style="color:#f8fafc;">${v.total_ticket_draws.toLocaleString()}</strong> historical ticket-draws (${v.n_tickets_tested} live tickets over Draws #${first.draw}–#${last.draw}),
      Model 1's match distribution is statistically identical to Uniform Random (<strong style="color:#34d399;">p = ${v.match_chi2_p.toFixed(3)}</strong>).
      Anti-Popular 18-ball pool (z = ${v.z_anti18 >= 0 ? '+' : ''}${v.z_anti18.toFixed(2)}, p = ${v.p_anti18.toFixed(3)}) and Popular pool (z = ${v.z_pop18 >= 0 ? '+' : ''}${v.z_pop18.toFixed(2)}, p = ${v.p_pop18.toFixed(3)}) both draw at the exact fair rate.
    </div>
  `;
}

// Bet slip heatmap overlay switcher
document.getElementById("overlayToggle").querySelectorAll("button").forEach(btn => {
  btn.addEventListener("click", () => {
    currentOverlay = btn.dataset.mode;
    document.getElementById("overlayToggle").querySelectorAll("button").forEach(b => b.classList.toggle("active", b.dataset.mode === currentOverlay));
    renderBetSlip();
  });
});

// Boot via shared TotoDataSync
window.TotoDataSync.init((draws, nextInfo, source) => {
  recomputeAndRender(draws, nextInfo, source);
  if (window.TotoPredictionLog && LIVE && LIVE.top5 && LIVE.top5.length) {
    window.TotoPredictionLog.update(draws, {
      model_key: "model1",
      target_draw: nextInfo.draw,
      target_date: nextInfo.date,
      target_dow: nextInfo.dayName,
      source_draw: draws[draws.length - 1].draw,
      top5: LIVE.top5.map(t => t.nums),
      top_add: null,
      summary: `Solo Mult ${LIVE.top5[0].solo_mult.toFixed(2)}x · Crowd ${LIVE.top5[0].q_rel.toFixed(3)}x`,
    });
  }
});
</script>
</body>
</html>
"""
    return (
        template
        .replace("__SHARED_UI_CSS__", shared_css)
        .replace("__LIVE_DATA_CSS__", LIVE_DATA_CSS)
        .replace("__PRED_LOG_CSS__", PREDICTION_LOG_CSS)
        .replace("__UNIFIED_NAV__", unified_nav)
        .replace("__LIVE_DATA_HTML__", LIVE_DATA_HTML)
        .replace("__SPOTLIGHT_HTML__", spotlight_html)
        .replace("__PRED_LOG_HTML__", pred_log_html)
        .replace("__UNIFIED_FOOTER__", footer_html)
        .replace("__LIVE_DATA_JS__", live_js)
        .replace("__PRED_LOG_JS__", pred_log_js)
        .replace("__CONFIG_JSON__", config_json)
    )


# =============================================================================
# 6. MAIN EXECUTION
# =============================================================================

def main() -> None:
    base_dir = Path(__file__).resolve().parent
    data_path = base_dir / "PastData.xlsx"
    html_path = base_dir / "model1_random_ev.html"

    df, meta = load_toto_data(str(data_path))
    last_row = df.iloc[-1]
    prev_main = {int(last_row[f"n{i}"]) for i in range(1, 7)}
    prev_add = int(last_row["add"])

    surf = compute_popularity_surface()
    u_vec = surf["u_vec"]
    cal = calibrate_z_man(u_vec, prev_main, prev_add, n_samples=80_000, seed=2026)
    z_man = cal["z_man"]

    top5 = generate_top5_python(u_vec, z_man, prev_main, prev_add, pool_size=22, max_overlap=3)
    popular_trap = score_ticket([7, 8, 12, 16, 18, 28], u_vec, z_man, prev_main, prev_add)

    static_config = {
        "constants": {
            "p_qp": P_QP,
            "prize_pool_share": PRIZE_POOL_SHARE,
            "total_combos": TOTAL_COMBOS,
        },
        "calibration": cal,
        "surface": surf["records"],
        "group_info": GROUP_INFO,
        "scenarios": DRAW_SCENARIOS,
    }
    embedded_draws = serialize_draws_compact(df)
    # Record upcoming draw prediction into persistent prediction_log.json
    last_dt = last_row["date"]
    wd = int(last_dt.dayofweek)
    add_days = {0: 3, 1: 2, 2: 1, 3: 4, 4: 3, 5: 2, 6: 1}[wd]
    next_dt = last_dt + __import__("datetime").timedelta(days=add_days)
    pred_log = record_model_prediction(
        df=df,
        model_key="model1",
        target_draw=int(last_row["draw"]) + 1,
        target_date=next_dt.strftime("%Y-%m-%d"),
        target_dow=next_dt.day_name(),
        source_draw=int(last_row["draw"]),
        top5=[t["nums"] for t in top5],
        top_add=None,
        summary=f"Solo Mult {top5[0]['solo_mult']:.2f}x · Crowd {top5[0]['q_rel']:.3f}x",
    )
    html_content = build_html_dashboard(static_config, embedded_draws, pred_log)
    html_path.write_text(html_content, encoding="utf-8")

    print("=" * 78)
    print("MODEL 1 (UNIFIED UI + LIVE): 9x6 ANTI-POPULARITY EV & COVERING OPTIMIZER")
    print("=" * 78)
    print(f"Embedded Snapshot: {meta['n_draws']} draws (#{meta['draw_min']}-#{meta['draw_max']}, {meta['date_min']} to {meta['date_max']})")
    print(f"Last Draw #{int(last_row['draw'])} ({last_row['date'].strftime('%Y-%m-%d')}): {sorted(prev_main)} + Add [{prev_add}]")
    print(f"Monte Carlo Calibration (n={cal['n_samples']:,}): Z_man={z_man:.4f}, E[q_rel]={cal['q_rel_mean']:.4f}")
    print("\n--- PYTHON SNAPSHOT VERIFICATION: TOP 5 PICKS ---")
    for t in top5:
        ev12 = compute_ticket_ev(t["q_manual"], 12_000_000, 24_000_000, True)
        print(
            f"  #{t['rank']}: {str(t['nums']):26s} | u_mean={t['u_mean']:.3f} | phi={t['phi_pattern']:.2f} "
            f"| q_rel={t['q_rel']:.3f} | SoloMult={t['solo_mult']:.2f}x | $12M EV=${ev12['ev_total']:.3f} ({t['grade']})"
        )
    print("\n--- PYTHON SNAPSHOT EV CHECK ($1 TICKET) ---")
    for sc in DRAW_SCENARIOS:
        ev_p = compute_ticket_ev(popular_trap["q_manual"], sc["pool1"], sc["n_tickets"], sc["is_cascade"])["ev_total"]
        ev_q = compute_ticket_ev(1.0, sc["pool1"], sc["n_tickets"], sc["is_cascade"])["ev_total"]
        ev_m = compute_ticket_ev(top5[0]["q_manual"], sc["pool1"], sc["n_tickets"], sc["is_cascade"])["ev_total"]
        print(f"  {sc['pill']:16s} | Pop=${ev_p:.3f} | QP=${ev_q:.3f} | M1=${ev_m:.3f} ({(ev_m/ev_q - 1)*100:+.1f}% vs QP, {ev_m/ev_p:.2f}x vs Pop)")
    print(f"\nGenerated UNIFIED LIVE HTML dashboard: {html_path} ({html_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
