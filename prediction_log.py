"""Persistent Prediction Log for Singapore Toto Quantitative Suite.

Tracks previously predicted draws across all 3 models (Model 1, Model 2A, Model 2B) in
`prediction_log.json`, reconciles settled draws against PastData.xlsx with official
Singapore Toto Group 1-7 scoring, and provides the unified HTML/CSS/JS log widget embedded
in all 3 standalone dashboards.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_LOG_PATH = ROOT_DIR / "prediction_log.json"
VERSION_PATH = ROOT_DIR / "VERSION"


def get_app_version() -> str:
    """Read semantic version string from VERSION file."""
    if VERSION_PATH.exists():
        txt = VERSION_PATH.read_text(encoding="utf-8").strip()
        if txt:
            return txt
    return "1.0.0"


def score_ticket_official(ticket: list[int], actual_main: list[int], actual_add: int) -> dict[str, Any]:
    """Score a 6-number ticket against an actual 6/49 + Additional Singapore Toto draw."""
    t_set = set(int(x) for x in ticket)
    m_set = set(int(x) for x in actual_main)
    matches = len(t_set & m_set)
    add_hit = int(actual_add) in t_set

    if matches == 6:
        group, label, fixed_payout = 1, "Group 1 (Jackpot)", None
    elif matches == 5 and add_hit:
        group, label, fixed_payout = 2, "Group 2", None
    elif matches == 5:
        group, label, fixed_payout = 3, "Group 3", None
    elif matches == 4 and add_hit:
        group, label, fixed_payout = 4, "Group 4", None
    elif matches == 4:
        group, label, fixed_payout = 5, "Group 5 ($50)", 50
    elif matches == 3 and add_hit:
        group, label, fixed_payout = 6, "Group 6 ($25)", 25
    elif matches == 3:
        group, label, fixed_payout = 7, "Group 7 ($10)", 10
    else:
        group, label, fixed_payout = 0, f"{matches}/6" + (" +Add" if add_hit else ""), 0

    return {
        "matches": matches,
        "add_hit": add_hit,
        "group": group,
        "label": label,
        "fixed_payout": fixed_payout,
    }


def load_prediction_log(log_path: Path = DEFAULT_LOG_PATH) -> dict[str, Any]:
    """Load prediction_log.json or initialize an empty log structure."""
    if log_path.exists():
        try:
            data = json.loads(log_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("entries"), list):
                return data
        except Exception:
            pass
    return {
        "schema_version": 1,
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "entries": [],
    }


def reconcile_log_with_df(log_data: dict[str, Any], df: pd.DataFrame) -> dict[str, Any]:
    """Attach actual draw results and official scoring for any logged draw present in PastData.xlsx."""
    actual_by_draw: dict[int, dict[str, Any]] = {}
    for row in df.itertuples(index=False):
        actual_by_draw[int(row.draw)] = {
            "date": pd.Timestamp(row.date).strftime("%Y-%m-%d"),
            "main": [int(row.n1), int(row.n2), int(row.n3), int(row.n4), int(row.n5), int(row.n6)],
            "add": int(row.add),
        }

    for entry in log_data.get("entries", []):
        td = int(entry["target_draw"])
        actual = actual_by_draw.get(td)
        if actual is None:
            entry["status"] = "pending"
            entry["actual"] = None
            continue

        entry["status"] = "settled"
        entry["actual"] = actual
        for mk, mrec in entry.get("models", {}).items():
            scores = [score_ticket_official(t, actual["main"], actual["add"]) for t in mrec.get("top5", [])]
            mrec["scores"] = scores
            best_m = max((s["matches"] for s in scores), default=0)
            best_grp = min((s["group"] for s in scores if s["group"] > 0), default=0)
            mrec["best_matches"] = best_m
            mrec["best_group"] = best_grp
            mrec["prize_hits"] = sum(1 for s in scores if s["group"] > 0)
            if mrec.get("top_add") is not None:
                mrec["top_add_hit"] = int(mrec["top_add"]) == actual["add"]

    # Sort newest draw first
    log_data["entries"].sort(key=lambda e: int(e["target_draw"]), reverse=True)
    log_data["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return log_data


def save_prediction_log(log_data: dict[str, Any], log_path: Path = DEFAULT_LOG_PATH) -> None:
    log_path.write_text(json.dumps(log_data, indent=2) + "\n", encoding="utf-8")


def record_model_prediction(
    df: pd.DataFrame,
    model_key: str,
    target_draw: int,
    target_date: str,
    target_dow: str,
    source_draw: int,
    top5: list[list[int]],
    top_add: int | None = None,
    summary: str = "",
    log_path: Path = DEFAULT_LOG_PATH,
    logged_at: str | None = None,
    app_version: str | None = None,
) -> dict[str, Any]:
    """Record or update a model's prediction for `target_draw` without overwriting settled history."""
    log_data = load_prediction_log(log_path)
    entries = log_data["entries"]
    existing = next((e for e in entries if int(e["target_draw"]) == int(target_draw)), None)

    ver = app_version or get_app_version()
    ts_str = logged_at or datetime.now(timezone.utc).strftime("%Y-%m-%d")

    if existing is None:
        existing = {
            "target_draw": int(target_draw),
            "target_date": str(target_date),
            "target_dow": str(target_dow),
            "source_draw": int(source_draw),
            "logged_at": ts_str,
            "app_version": ver,
            "status": "pending",
            "actual": None,
            "models": {},
        }
        entries.append(existing)
    else:
        # Only update metadata/version if still pending; never overwrite settled historical entries
        if existing.get("status") != "settled":
            existing["target_date"] = str(target_date)
            existing["target_dow"] = str(target_dow)
            existing["source_draw"] = int(source_draw)
            existing["app_version"] = ver

    # Preserve already-settled historical predictions unless missing for this model
    if existing.get("status") != "settled" or model_key not in existing.get("models", {}):
        existing.setdefault("models", {})[model_key] = {
            "top5": [[int(x) for x in sorted(t)] for t in top5[:5]],
            "top_add": int(top_add) if top_add is not None else None,
            "summary": summary,
        }

    reconcile_log_with_df(log_data, df)
    save_prediction_log(log_data, log_path)
    return log_data


# =============================================================================
# UNIFIED EMBEDDED HTML / CSS / JS WIDGET FOR ALL 3 STANDALONE DASHBOARDS
# =============================================================================

PREDICTION_LOG_CSS = r"""
/* === Previously Predicted Draws Log Card === */
.toto-plog-stats {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 10px;
  margin-bottom: 14px;
}
.toto-plog-stat {
  background: rgba(7, 12, 24, 0.55);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  padding: 10px 12px;
}
.toto-plog-stat-lbl {
  font-size: 10.5px;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--muted);
  font-weight: 700;
}
.toto-plog-stat-val {
  font-family: var(--font-mono);
  font-size: 17px;
  font-weight: 800;
  color: #f8fafc;
  margin-top: 2px;
}
.toto-plog-stat-val.accent { color: var(--accent); }
.toto-plog-table-wrap {
  overflow-x: auto;
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  background: rgba(7, 12, 24, 0.45);
}
.toto-plog-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12.5px;
}
.toto-plog-table th {
  text-align: left;
  padding: 10px 12px;
  font-size: 10.5px;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--muted);
  background: rgba(15, 23, 42, 0.92);
  border-bottom: 1px solid var(--border);
  white-space: nowrap;
}
.toto-plog-table td {
  padding: 11px 12px;
  border-bottom: 1px solid rgba(148, 163, 184, 0.12);
  vertical-align: top;
}
.toto-plog-table tr:last-child td { border-bottom: none; }
.toto-plog-draw {
  font-family: var(--font-mono);
  font-weight: 800;
  color: #f8fafc;
  font-size: 13px;
}
.toto-plog-date {
  font-size: 11px;
  color: var(--muted);
  margin-top: 2px;
}
.toto-plog-badge {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 2px 7px;
  border-radius: 999px;
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  margin-top: 5px;
}
.toto-plog-badge.pending {
  background: rgba(56, 189, 248, 0.15);
  color: #7dd3fc;
  border: 1px solid rgba(56, 189, 248, 0.35);
}
.toto-plog-badge.settled {
  background: rgba(16, 185, 129, 0.14);
  color: #6ee7b7;
  border: 1px solid rgba(52, 211, 153, 0.35);
}
.toto-plog-badge.prize {
  background: rgba(245, 158, 11, 0.2);
  color: #fcd34d;
  border: 1px solid rgba(251, 191, 36, 0.45);
}
.toto-plog-balls {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 4px;
}
.toto-pball {
  width: 24px;
  height: 24px;
  border-radius: 50%;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 800;
  color: #e2e8f0;
  background: #1e293b;
  border: 1px solid rgba(148, 163, 184, 0.32);
}
.toto-pball.actual-main {
  background: linear-gradient(135deg, #334155, #1e293b);
  border-color: rgba(148, 163, 184, 0.5);
  color: #ffffff;
}
.toto-pball.actual-add {
  background: radial-gradient(circle at 32% 28%, #fecdd3 0%, #f43f5e 55%, #9f1239 100%);
  border-color: rgba(254, 205, 211, 0.55);
  color: #ffffff;
}
.toto-pball.hit-main {
  background: radial-gradient(circle at 32% 28%, #6ee7b7 0%, #10b981 55%, #047857 100%);
  border-color: rgba(167, 243, 208, 0.7);
  color: #041c14;
  box-shadow: 0 0 8px rgba(16, 185, 129, 0.45);
}
.toto-pball.hit-add {
  background: radial-gradient(circle at 32% 28%, #fde68a 0%, #f59e0b 55%, #b45309 100%);
  border-color: rgba(254, 243, 199, 0.7);
  color: #1f1202;
  box-shadow: 0 0 8px rgba(245, 158, 11, 0.45);
}
.toto-plog-tickets {
  display: flex;
  flex-direction: column;
  gap: 5px;
}
.toto-plog-trow {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
}
.toto-plog-trank {
  font-family: var(--font-mono);
  font-size: 10.5px;
  font-weight: 700;
  color: var(--muted);
  min-width: 22px;
}
.toto-plog-tscore {
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 700;
  padding: 1px 6px;
  border-radius: 5px;
  color: var(--text-soft);
  background: rgba(30, 41, 59, 0.8);
  border: 1px solid var(--border);
}
.toto-plog-tscore.win {
  color: #fcd34d;
  background: rgba(245, 158, 11, 0.16);
  border-color: rgba(251, 191, 36, 0.45);
}
.toto-plog-tscore.warm {
  color: #6ee7b7;
  background: rgba(16, 185, 129, 0.14);
  border-color: rgba(52, 211, 153, 0.35);
}
.toto-plog-mtag {
  display: inline-block;
  font-size: 10px;
  font-weight: 800;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  padding: 2px 7px;
  border-radius: 5px;
  margin-bottom: 5px;
}
.toto-plog-mtag.m1 { background: rgba(16, 185, 129, 0.16); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.35); }
.toto-plog-mtag.m2a { background: rgba(245, 158, 11, 0.16); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.35); }
.toto-plog-mtag.m2b { background: rgba(56, 189, 248, 0.16); color: #38bdf8; border: 1px solid rgba(56, 189, 248, 0.35); }
.toto-plog-compare-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
}
.toto-plog-compare-box {
  background: rgba(15, 23, 42, 0.72);
  border: 1px solid var(--border);
  border-radius: 9px;
  padding: 8px 10px;
}
@media (max-width: 980px) {
  .toto-plog-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .toto-plog-compare-grid { grid-template-columns: 1fr; }
}
"""


def render_prediction_log_html() -> str:
    """Return unified Previously Predicted Draws Log card markup."""
    return (
        '<section id="totoPredLogSection" class="toto-card toto-card-mb" aria-label="Previously Predicted Draws Log">\n'
        '  <div class="toto-card-head">\n'
        '    <div>\n'
        '      <h2 class="toto-card-title">Previously Predicted Draws Log</h2>\n'
        '      <p id="plogSubtitle" class="toto-card-sub">Persistent audit log of pre-draw Top 5 predictions automatically scored against actual Singapore Toto winning draws.</p>\n'
        '    </div>\n'
        '    <div class="toto-seg" id="plogViewSeg" role="group" aria-label="Prediction Log View">\n'
        '      <button type="button" class="toto-seg-btn active" data-view="current">This Model</button>\n'
        '      <button type="button" class="toto-seg-btn" data-view="all">Compare All 3 Models</button>\n'
        '    </div>\n'
        '  </div>\n'
        '  <div id="plogStats" class="toto-plog-stats"></div>\n'
        '  <div class="toto-plog-table-wrap">\n'
        '    <table class="toto-plog-table">\n'
        '      <thead id="plogThead"></thead>\n'
        '      <tbody id="plogTbody"></tbody>\n'
        '    </table>\n'
        '  </div>\n'
        '</section>'
    )


def build_prediction_log_js(active_key: str, log_data: dict[str, Any]) -> str:
    """Return self-contained JS module `window.TotoPredictionLog` with live reconciliation."""
    log_json = json.dumps(log_data, separators=(",", ":"))
    return (
        f"window.__TOTO_EMBEDDED_PRED_LOG__ = {log_json};\n"
        f"window.__TOTO_ACTIVE_MODEL_KEY__ = {json.dumps(active_key)};\n"
        + _PREDICTION_LOG_JS_BODY
    )


_PREDICTION_LOG_JS_BODY = r"""
(function() {
  const PLOG_STORAGE_KEY = "tototracker_predlog_v1";
  const MODEL_LABELS = {
    model1: { name: "Model 1 · Random EV", cls: "m1" },
    model2a: { name: "Model 2A · Hit-Rate", cls: "m2a" },
    model2b: { name: "Model 2B · EV Arbitrage", cls: "m2b" },
  };

  let viewMode = "current";
  let lastDrawsRef = [];
  let lastLivePredRef = null;
  let remoteLogRef = null;

  function scoreTicket(ticket, actualMain, actualAdd) {
    const mSet = new Set(actualMain);
    let matches = 0;
    let addHit = false;
    for (const x of ticket) {
      if (mSet.has(x)) matches++;
      if (x === actualAdd) addHit = true;
    }
    let group = 0, label = `${matches}/6` + (addHit ? " +Add" : "");
    if (matches === 6) { group = 1; label = "Group 1"; }
    else if (matches === 5 && addHit) { group = 2; label = "Group 2"; }
    else if (matches === 5) { group = 3; label = "Group 3"; }
    else if (matches === 4 && addHit) { group = 4; label = "Group 4"; }
    else if (matches === 4) { group = 5; label = "Grp 5 ($50)"; }
    else if (matches === 3 && addHit) { group = 6; label = "Grp 6 ($25)"; }
    else if (matches === 3) { group = 7; label = "Grp 7 ($10)"; }
    return { matches, addHit, group, label };
  }

  function loadLocalEntries() {
    try {
      const raw = localStorage.getItem(PLOG_STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) return parsed;
      }
    } catch (e) {}
    return [];
  }

  function saveLocalEntries(entries) {
    try {
      localStorage.setItem(PLOG_STORAGE_KEY, JSON.stringify(entries.slice(0, 60)));
    } catch (e) {}
  }

  function mergeEntries(baseEntries, extraEntries, livePred) {
    const byDraw = new Map();
    const ingest = (arr) => {
      if (!Array.isArray(arr)) return;
      for (const e of arr) {
        if (!e || !e.target_draw) continue;
        const td = Number(e.target_draw);
        if (!byDraw.has(td)) {
          byDraw.set(td, {
            target_draw: td,
            target_date: e.target_date || "",
            target_dow: e.target_dow || "",
            source_draw: e.source_draw || (td - 1),
            logged_at: e.logged_at || "",
            app_version: e.app_version || "",
            models: Object.assign({}, e.models || {}),
          });
        } else {
          const cur = byDraw.get(td);
          cur.target_date = cur.target_date || e.target_date || "";
          cur.target_dow = cur.target_dow || e.target_dow || "";
          if (e.models) {
            for (const mk of Object.keys(e.models)) {
              if (!cur.models[mk]) cur.models[mk] = e.models[mk];
            }
          }
        }
      }
    };
    ingest(baseEntries);
    ingest(remoteLogRef);
    ingest(extraEntries);

    if (livePred && livePred.target_draw && livePred.model_key && Array.isArray(livePred.top5) && livePred.top5.length) {
      const td = Number(livePred.target_draw);
      if (!byDraw.has(td)) {
        byDraw.set(td, {
          target_draw: td,
          target_date: livePred.target_date || "",
          target_dow: livePred.target_dow || "",
          source_draw: livePred.source_draw || (td - 1),
          logged_at: new Date().toISOString().slice(0, 10),
          app_version: livePred.app_version || "",
          models: {},
        });
      }
      const entry = byDraw.get(td);
      entry.models[livePred.model_key] = {
        top5: livePred.top5.map(t => t.slice().sort((a, b) => a - b)),
        top_add: livePred.top_add != null ? Number(livePred.top_add) : null,
        summary: livePred.summary || "",
      };
    }

    return Array.from(byDraw.values()).sort((a, b) => b.target_draw - a.target_draw);
  }

  function renderBallList(nums, actualMainSet, actualAdd, isActualRow) {
    return `<div class="toto-plog-balls">` + nums.map(n => {
      let cls = "toto-pball";
      if (isActualRow) {
        cls += " actual-main";
      } else if (actualMainSet) {
        if (actualMainSet.has(n)) cls += " hit-main";
        else if (n === actualAdd) cls += " hit-add";
      }
      return `<span class="${cls}">${n}</span>`;
    }).join("") + `</div>`;
  }

  function renderTicketsBlock(mrec, actual) {
    if (!mrec || !Array.isArray(mrec.top5) || !mrec.top5.length) {
      return `<span style="color:var(--muted);font-size:11.5px;">Not logged for this draw</span>`;
    }
    const mSet = actual ? new Set(actual.main) : null;
    const aNum = actual ? actual.add : null;
    const rows = mrec.top5.map((t, idx) => {
      let scoreHtml = "";
      if (actual) {
        const sc = scoreTicket(t, actual.main, actual.add);
        const sCls = sc.group > 0 ? "toto-plog-tscore win" : (sc.matches >= 2 ? "toto-plog-tscore warm" : "toto-plog-tscore");
        scoreHtml = `<span class="${sCls}">${sc.label}</span>`;
      }
      return `<div class="toto-plog-trow">` +
        `<span class="toto-plog-trank">#${idx + 1}</span>` +
        renderBallList(t, mSet, aNum, false) +
        scoreHtml +
        `</div>`;
    }).join("");

    let addNote = "";
    if (mrec.top_add != null) {
      const hit = actual && Number(mrec.top_add) === actual.add;
      const aCls = hit ? "toto-pball hit-add" : "toto-pball actual-add";
      addNote = `<div style="margin-top:6px;display:flex;align-items:center;gap:6px;font-size:11px;color:var(--muted);">` +
        `<span>Top Add Pick:</span><span class="${aCls}">${mrec.top_add}</span>` +
        (hit ? `<span style="color:#fcd34d;font-weight:700;">Exact Add Hit!</span>` : ``) +
        `</div>`;
    }
    const sumNote = mrec.summary ? `<div style="margin-top:4px;font-size:11px;color:var(--muted);">${mrec.summary}</div>` : "";
    return `<div class="toto-plog-tickets">${rows}</div>${addNote}${sumNote}`;
  }

  function renderLog(draws, livePred) {
    const activeKey = window.__TOTO_ACTIVE_MODEL_KEY__ || "model1";
    const statsEl = document.getElementById("plogStats");
    const theadEl = document.getElementById("plogThead");
    const tbodyEl = document.getElementById("plogTbody");
    if (!statsEl || !theadEl || !tbodyEl) return;

    const emb = (window.__TOTO_EMBEDDED_PRED_LOG__ && window.__TOTO_EMBEDDED_PRED_LOG__.entries) || [];
    const localStored = loadLocalEntries();
    const entries = mergeEntries(emb, localStored, livePred);
    if (livePred) saveLocalEntries(entries);

    // Map actual draws from live draws array
    const actualByDraw = new Map();
    for (const d of (draws || [])) {
      actualByDraw.set(Number(d.draw), { date: d.date, main: d.main, add: d.add });
    }

    // Aggregate stats for active model (or across all 3 when comparing)
    let loggedCount = 0, settledCount = 0, prizeHits = 0, totalTickets = 0, totalMatches = 0, bestMatch = 0;
    const keysToCount = viewMode === "all" ? ["model1", "model2a", "model2b"] : [activeKey];

    for (const e of entries) {
      const hasAny = keysToCount.some(k => e.models && e.models[k]);
      if (!hasAny) continue;
      loggedCount++;
      const actual = actualByDraw.get(e.target_draw) || e.actual || null;
      if (actual) {
        settledCount++;
        for (const k of keysToCount) {
          const mrec = e.models && e.models[k];
          if (!mrec || !mrec.top5) continue;
          for (const t of mrec.top5) {
            const sc = scoreTicket(t, actual.main, actual.add);
            totalTickets++;
            totalMatches += sc.matches;
            if (sc.matches > bestMatch) bestMatch = sc.matches;
            if (sc.group > 0) prizeHits++;
          }
        }
      }
    }

    const avgMatches = totalTickets > 0 ? (totalMatches / totalTickets).toFixed(3) : "—";
    statsEl.innerHTML =
      `<div class="toto-plog-stat"><div class="toto-plog-stat-lbl">Logged Draws</div><div class="toto-plog-stat-val">${loggedCount}</div></div>` +
      `<div class="toto-plog-stat"><div class="toto-plog-stat-lbl">Settled / Scored</div><div class="toto-plog-stat-val accent">${settledCount}</div></div>` +
      `<div class="toto-plog-stat"><div class="toto-plog-stat-lbl">Official Prize Hits (Top 5)</div><div class="toto-plog-stat-val">${prizeHits} <span style="font-size:11px;color:var(--muted);font-weight:600;">(Best ${bestMatch}/6)</span></div></div>` +
      `<div class="toto-plog-stat"><div class="toto-plog-stat-lbl">Avg Matches / Ticket</div><div class="toto-plog-stat-val">${avgMatches} <span style="font-size:11px;color:var(--muted);font-weight:600;">vs 0.735 unif</span></div></div>`;

    if (viewMode === "current") {
      theadEl.innerHTML =
        `<tr><th>Target Draw</th><th>Actual Result</th><th>${MODEL_LABELS[activeKey].name} · Predicted Top 5 Tickets</th><th>Outcome</th></tr>`;
      tbodyEl.innerHTML = entries.map(e => {
        const mrec = e.models && e.models[activeKey];
        const actual = actualByDraw.get(e.target_draw) || e.actual || null;
        const statusBadge = actual
          ? `<span class="toto-plog-badge settled">Settled</span>`
          : `<span class="toto-plog-badge pending">Pending</span>`;
        const verBadge = e.app_version ? `<div class="toto-plog-date">v${e.app_version}</div>` : "";
        const actualHtml = actual
          ? `<div style="display:flex;align-items:center;gap:5px;flex-wrap:wrap;">` +
            renderBallList(actual.main, null, null, true) +
            `<span style="color:var(--muted);font-weight:700;">+</span>` +
            `<span class="toto-pball actual-add">${actual.add}</span></div>` +
            `<div class="toto-plog-date">Drawn ${actual.date}</div>`
          : `<span style="color:var(--muted);font-size:12px;">Awaiting draw result</span>`;

        let outcomeHtml = `<span style="color:var(--muted);font-size:12px;">Pending</span>`;
        if (actual && mrec && mrec.top5) {
          const scores = mrec.top5.map(t => scoreTicket(t, actual.main, actual.add));
          const bm = Math.max(...scores.map(s => s.matches));
          const bestWin = scores.filter(s => s.group > 0).sort((a, b) => a.group - b.group)[0];
          const avgM = (scores.reduce((a, s) => a + s.matches, 0) / scores.length).toFixed(2);
          outcomeHtml = bestWin
            ? `<span class="toto-plog-badge prize">★ ${bestWin.label}</span><div class="toto-plog-date">Best ${bm}/6 · Avg ${avgM}</div>`
            : `<div style="font-family:var(--font-mono);font-weight:700;color:#cbd5e1;">Best ${bm}/6</div><div class="toto-plog-date">Avg ${avgM} / ticket</div>`;
        }

        return `<tr>` +
          `<td><div class="toto-plog-draw">#${e.target_draw}</div><div class="toto-plog-date">${e.target_dow ? e.target_dow.slice(0, 3) + " · " : ""}${e.target_date}</div>${statusBadge}${verBadge}</td>` +
          `<td>${actualHtml}</td>` +
          `<td>${renderTicketsBlock(mrec, actual)}</td>` +
          `<td>${outcomeHtml}</td>` +
          `</tr>`;
      }).join("");
    } else {
      theadEl.innerHTML = `<tr><th style="width:130px;">Target Draw</th><th>Actual Result &amp; All 3 Models Side-by-Side</th></tr>`;
      tbodyEl.innerHTML = entries.map(e => {
        const actual = actualByDraw.get(e.target_draw) || e.actual || null;
        const statusBadge = actual
          ? `<span class="toto-plog-badge settled">Settled</span>`
          : `<span class="toto-plog-badge pending">Pending</span>`;
        const actualBar = actual
          ? `<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:10px;padding-bottom:8px;border-bottom:1px solid var(--border);">` +
            `<span style="font-size:11px;font-weight:700;text-transform:uppercase;color:var(--muted);">Actual Winning:</span>` +
            renderBallList(actual.main, null, null, true) +
            `<span style="color:var(--muted);font-weight:700;">+</span>` +
            `<span class="toto-pball actual-add">${actual.add}</span>` +
            `</div>`
          : `<div style="margin-bottom:10px;font-size:12px;color:#7dd3fc;">Awaiting actual result for Draw #${e.target_draw} (${e.target_date})</div>`;

        const cols = ["model1", "model2a", "model2b"].map(mk => {
          const meta = MODEL_LABELS[mk];
          const mrec = e.models && e.models[mk];
          return `<div class="toto-plog-compare-box">` +
            `<span class="toto-plog-mtag ${meta.cls}">${meta.name}</span>` +
            renderTicketsBlock(mrec, actual) +
            `</div>`;
        }).join("");

        return `<tr>` +
          `<td><div class="toto-plog-draw">#${e.target_draw}</div><div class="toto-plog-date">${e.target_dow ? e.target_dow.slice(0, 3) + " · " : ""}${e.target_date}</div>${statusBadge}</td>` +
          `<td>${actualBar}<div class="toto-plog-compare-grid">${cols}</div></td>` +
          `</tr>`;
      }).join("");
    }
  }

  function wireToggle() {
    const seg = document.getElementById("plogViewSeg");
    if (!seg || seg._plogWired) return;
    seg._plogWired = true;
    seg.querySelectorAll("button").forEach(btn => {
      btn.addEventListener("click", () => {
        viewMode = btn.dataset.view || "current";
        seg.querySelectorAll("button").forEach(b => b.classList.toggle("active", b.dataset.view === viewMode));
        renderLog(lastDrawsRef, lastLivePredRef);
      });
    });
  }

  // If served over HTTP (e.g. GitHub Pages), check ./prediction_log.json for newer entries
  if (location.protocol === "http:" || location.protocol === "https:") {
    fetch("./prediction_log.json?t=" + Date.now(), { cache: "no-store" })
      .then(r => (r.ok ? r.json() : null))
      .then(data => {
        if (data && Array.isArray(data.entries)) {
          remoteLogRef = data.entries;
          renderLog(lastDrawsRef, lastLivePredRef);
        }
      })
      .catch(() => {});
  }

  window.TotoPredictionLog = {
    update: function(draws, livePred) {
      lastDrawsRef = draws || [];
      lastLivePredRef = livePred || null;
      wireToggle();
      renderLog(lastDrawsRef, lastLivePredRef);
    },
  };
})();
"""
