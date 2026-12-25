"""Unified UI theme, navigation bar, At-a-Glance Predicted Numbers Spotlight, and layout tokens
shared across all 3 Singapore Toto HTML dashboards so all 3 pages look and feel identical.
"""

from __future__ import annotations

from pathlib import Path

VERSION_FILE = Path(__file__).resolve().parent / "VERSION"


def get_app_version() -> str:
    """Read current SemVer string from VERSION file."""
    if VERSION_FILE.exists():
        val = VERSION_FILE.read_text(encoding="utf-8").strip()
        if val:
            return val
    return "1.0.0"

MODEL_META = {
    "model1": {
        "href": "model1_random_ev.html",
        "nav_label": "Model 1 · Random EV",
        "tag": "MODEL 1 · PERFECTLY RANDOM · PARI-MUTUEL EV",
        "accent": "#10b981",
        "accent_soft": "rgba(16, 185, 129, 0.14)",
        "accent_border": "rgba(16, 185, 129, 0.42)",
        "accent_glow": "rgba(16, 185, 129, 0.28)",
        "ball_bg": "radial-gradient(circle at 32% 28%, #6ee7b7 0%, #10b981 48%, #047857 100%)",
        "ball_text": "#041c14",
    },
    "model2a": {
        "href": "model2a_nonrandom_hitrate.html",
        "nav_label": "Model 2A · Hit-Rate + Hook",
        "tag": "MODEL 2A · NON-RANDOM · HIT-RATE & FIXED PRIZES",
        "accent": "#f59e0b",
        "accent_soft": "rgba(245, 158, 11, 0.14)",
        "accent_border": "rgba(245, 158, 11, 0.42)",
        "accent_glow": "rgba(245, 158, 11, 0.28)",
        "ball_bg": "radial-gradient(circle at 32% 28%, #fde68a 0%, #f59e0b 50%, #b45309 100%)",
        "ball_text": "#1f1202",
    },
    "model2b": {
        "href": "model2b_nonrandom_arbitrage.html",
        "nav_label": "Model 2B · EV Arbitrage",
        "tag": "MODEL 2B · NON-RANDOM · FULL EV ARBITRAGE (P / q)",
        "accent": "#38bdf8",
        "accent_soft": "rgba(56, 189, 248, 0.14)",
        "accent_border": "rgba(56, 189, 248, 0.42)",
        "accent_glow": "rgba(56, 189, 248, 0.28)",
        "ball_bg": "radial-gradient(circle at 32% 28%, #bae6fd 0%, #38bdf8 48%, #0369a1 100%)",
        "ball_text": "#031926",
    },
}


def build_shared_ui_css(active_key: str) -> str:
    """Return unified CSS tokens, nav bar, top Predicted Numbers Spotlight, cards, KPI strip, and footer."""
    m = MODEL_META[active_key]
    return f"""
/* ============================================================================
   UNIFIED SINGAPORE TOTO QUANTITATIVE SUITE — SHARED DESIGN SYSTEM
   ============================================================================ */
:root {{
  --bg: #070c18;
  --bg-grad-1: rgba(30, 58, 138, 0.18);
  --bg-grad-2: rgba(15, 118, 110, 0.12);
  --surface: #0f172a;
  --surface-2: #162238;
  --surface-3: #1e2d48;
  --border: rgba(148, 163, 184, 0.18);
  --border-strong: rgba(148, 163, 184, 0.34);
  --text: #f1f5f9;
  --text-soft: #cbd5e1;
  --muted: #94a3b8;
  --accent: {m['accent']};
  --accent-soft: {m['accent_soft']};
  --accent-border: {m['accent_border']};
  --accent-glow: {m['accent_glow']};
  --ball-bg: {m['ball_bg']};
  --ball-text: {m['ball_text']};
  --add-ball-bg: radial-gradient(circle at 32% 28%, #fecdd3 0%, #f43f5e 52%, #9f1239 100%);
  --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  --max-w: 1380px;
  --radius-lg: 16px;
  --radius-md: 12px;
  --radius-sm: 8px;
}}

*, *::before, *::after {{ box-sizing: border-box; }}

html, body {{
  margin: 0;
  padding: 0;
  background: var(--bg);
  background-image:
    radial-gradient(ellipse 80% 50% at 15% -10%, var(--bg-grad-1), transparent 60%),
    radial-gradient(ellipse 60% 40% at 85% -10%, var(--bg-grad-2), transparent 60%);
  background-attachment: fixed;
  color: var(--text);
  font-family: var(--font-sans);
  font-size: 14px;
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
}}

/* --- Unified Sticky Top Navigation Bar --- */
.toto-topnav {{
  position: sticky;
  top: 0;
  z-index: 90;
  background: rgba(7, 12, 24, 0.90);
  backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
  border-bottom: 1px solid var(--border);
}}
.toto-topnav-inner {{
  max-width: var(--max-w);
  margin: 0 auto;
  padding: 10px 20px;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px 18px;
}}
.toto-brand {{
  display: flex;
  align-items: center;
  gap: 11px;
  text-decoration: none;
  color: var(--text);
}}
.toto-brand-mark {{
  width: 34px;
  height: 34px;
  border-radius: 10px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-family: var(--font-mono);
  font-weight: 800;
  font-size: 12px;
  letter-spacing: -0.02em;
  background: linear-gradient(135deg, #1d4ed8, #0284c7);
  color: #ffffff;
  box-shadow: 0 4px 14px rgba(37, 99, 235, 0.35);
}}
.toto-brand-text {{
  display: flex;
  flex-direction: column;
  line-height: 1.15;
}}
.toto-brand-title {{
  font-weight: 700;
  font-size: 15px;
  letter-spacing: -0.01em;
  color: #f8fafc;
}}
.toto-brand-sub {{
  font-size: 11px;
  color: var(--muted);
}}
.toto-ver-pill {{
  display: inline-block;
  margin-left: 6px;
  padding: 1px 6px;
  border-radius: 999px;
  font-family: var(--font-mono);
  font-size: 10px;
  font-weight: 700;
  color: var(--accent);
  background: var(--accent-soft);
  border: 1px solid var(--accent-border);
  vertical-align: middle;
}}
.toto-nav-tabs {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  background: rgba(15, 23, 42, 0.85);
  padding: 4px;
  border-radius: 11px;
  border: 1px solid var(--border);
}}
.toto-nav-tab {{
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 7px 14px;
  border-radius: 8px;
  text-decoration: none;
  font-size: 12.5px;
  font-weight: 600;
  color: var(--text-soft);
  transition: all 0.16s ease;
  border: 1px solid transparent;
}}
.toto-nav-tab:hover {{
  color: #ffffff;
  background: rgba(30, 41, 59, 0.85);
}}
.toto-nav-tab.active {{
  color: #ffffff;
  background: var(--accent-soft);
  border-color: var(--accent-border);
  box-shadow: 0 0 16px var(--accent-glow);
}}
.toto-tab-dot {{
  width: 8px;
  height: 8px;
  border-radius: 50%;
  flex-shrink: 0;
}}

/* --- Unified Page Container --- */
.toto-page {{
  max-width: var(--max-w);
  margin: 0 auto;
  padding: 16px 20px 44px 20px;
}}

/* Override live data bar width & surface to sit flush in .toto-page */
.toto-data-bar {{
  max-width: 100% !important;
  margin: 0 0 16px 0 !important;
  background: linear-gradient(135deg, rgba(15, 23, 42, 0.96), rgba(22, 34, 56, 0.92)) !important;
  border: 1px solid var(--border-strong) !important;
  border-radius: var(--radius-md) !important;
}}

/* ============================================================================
   AT-A-GLANCE PREDICTED NUMBERS SPOTLIGHT (TOP OF EVERY PAGE)
   ============================================================================ */
.toto-spotlight {{
  position: relative;
  border-radius: var(--radius-lg);
  padding: 20px 22px 20px 22px;
  margin-bottom: 18px;
  background:
    radial-gradient(ellipse 65% 80% at 0% 0%, var(--accent-soft), transparent 65%),
    linear-gradient(160deg, #101b33 0%, #0c1426 100%);
  border: 1px solid var(--accent-border);
  box-shadow: 0 12px 34px rgba(0, 0, 0, 0.38), inset 0 1px 0 rgba(255, 255, 255, 0.06);
}}
.toto-spot-header {{
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  justify-content: space-between;
  gap: 12px 18px;
  margin-bottom: 16px;
}}
.toto-spot-tag {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  background: var(--accent-soft);
  color: var(--accent);
  border: 1px solid var(--accent-border);
  margin-bottom: 6px;
}}
.toto-spot-title {{
  margin: 0;
  font-size: 22px;
  font-weight: 800;
  letter-spacing: -0.02em;
  color: #ffffff;
  line-height: 1.2;
}}
.toto-spot-sub {{
  margin: 4px 0 0 0;
  font-size: 13px;
  color: var(--text-soft);
}}
.toto-spot-controls {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}}

/* Primary Pick #1 Hero Strip */
.toto-primary-pick {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 16px 22px;
  padding: 16px 18px;
  border-radius: var(--radius-md);
  background: rgba(7, 12, 24, 0.65);
  border: 1.5px solid var(--accent-border);
  box-shadow: 0 0 24px var(--accent-glow);
  cursor: pointer;
  transition: transform 0.14s ease, border-color 0.14s ease, box-shadow 0.14s ease;
  margin-bottom: 12px;
}}
.toto-primary-pick:hover {{
  transform: translateY(-1px);
  border-color: var(--accent);
}}
.toto-primary-pick.selected {{
  border-color: var(--accent);
  box-shadow: 0 0 0 2px var(--accent-glow), 0 10px 26px rgba(0, 0, 0, 0.35);
}}
.toto-primary-left {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 14px 18px;
}}
.toto-rank-pill {{
  display: inline-flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 2px;
  min-width: 112px;
}}
.toto-rank-badge {{
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 4px 10px;
  border-radius: 7px;
  font-size: 11px;
  font-weight: 800;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  background: var(--accent);
  color: var(--ball-text);
}}
.toto-rank-hint {{
  font-size: 11px;
  color: var(--muted);
}}

/* Glossy Lottery Balls */
.toto-ball-row {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
}}
.toto-ball-lg {{
  width: 52px;
  height: 52px;
  border-radius: 50%;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-family: var(--font-mono);
  font-size: 20px;
  font-weight: 900;
  color: var(--ball-text);
  background: var(--ball-bg);
  box-shadow:
    inset 0 2px 5px rgba(255, 255, 255, 0.55),
    inset 0 -3px 6px rgba(0, 0, 0, 0.35),
    0 6px 16px rgba(0, 0, 0, 0.45);
  border: 1px solid rgba(255, 255, 255, 0.28);
  user-select: none;
}}
.toto-ball-plus {{
  font-size: 18px;
  font-weight: 800;
  color: var(--muted);
  margin: 0 2px;
}}
.toto-ball-add-wrap {{
  display: inline-flex;
  flex-direction: column;
  align-items: center;
  gap: 2px;
}}
.toto-ball-lg.is-add {{
  background: var(--add-ball-bg);
  color: #ffffff;
  width: 46px;
  height: 46px;
  font-size: 17px;
}}
.toto-ball-add-lbl {{
  font-size: 9.5px;
  font-weight: 700;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: #fda4af;
}}

.toto-primary-metrics {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
}}
.toto-pmetric {{
  background: rgba(15, 23, 42, 0.9);
  border: 1px solid var(--border);
  border-radius: 9px;
  padding: 7px 12px;
  min-width: 96px;
  text-align: right;
}}
.toto-pmetric-lbl {{
  font-size: 10px;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--muted);
  font-weight: 700;
}}
.toto-pmetric-val {{
  font-family: var(--font-mono);
  font-size: 15px;
  font-weight: 800;
  color: #ffffff;
  margin-top: 1px;
}}
.toto-pmetric-val.accent {{
  color: var(--accent);
}}

/* Picks #2 - #5 Quick-Glance Grid */
.toto-alt-grid {{
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 10px;
}}
.toto-alt-card {{
  background: rgba(15, 23, 42, 0.78);
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  padding: 11px 12px;
  cursor: pointer;
  transition: all 0.15s ease;
  display: flex;
  flex-direction: column;
  gap: 8px;
}}
.toto-alt-card:hover {{
  background: rgba(22, 34, 56, 0.95);
  border-color: var(--border-strong);
  transform: translateY(-1px);
}}
.toto-alt-card.selected {{
  background: var(--accent-soft);
  border-color: var(--accent);
  box-shadow: 0 0 0 1px var(--accent-glow);
}}
.toto-alt-top {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
}}
.toto-alt-rank {{
  font-size: 11px;
  font-weight: 800;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  color: var(--accent);
}}
.toto-alt-tag {{
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 700;
  color: var(--text-soft);
}}
.toto-alt-balls {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 5px;
}}
.toto-ball-md {{
  width: 31px;
  height: 31px;
  border-radius: 50%;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-family: var(--font-mono);
  font-size: 12.5px;
  font-weight: 800;
  color: #f8fafc;
  background: radial-gradient(circle at 32% 28%, #334155 0%, #1e293b 58%, #0f172a 100%);
  border: 1px solid rgba(148, 163, 184, 0.35);
  box-shadow: inset 0 1px 2px rgba(255, 255, 255, 0.22), 0 2px 6px rgba(0, 0, 0, 0.35);
}}
.toto-alt-card.selected .toto-ball-md {{
  background: var(--ball-bg);
  color: var(--ball-text);
  border-color: rgba(255, 255, 255, 0.32);
}}
.toto-ball-md.is-add {{
  background: var(--add-ball-bg);
  color: #ffffff;
  border-color: rgba(254, 205, 211, 0.45);
}}
.toto-alt-meta {{
  font-size: 11px;
  color: var(--muted);
  display: flex;
  justify-content: space-between;
  gap: 6px;
}}

/* --- Unified 4-Card KPI Strip --- */
.toto-kpi-strip {{
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
  margin-bottom: 18px;
}}
.toto-kpi {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  padding: 13px 16px;
}}
.toto-kpi-label {{
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--muted);
  font-weight: 700;
}}
.toto-kpi-value {{
  font-family: var(--font-mono);
  font-size: 20px;
  font-weight: 800;
  color: #ffffff;
  margin-top: 4px;
}}
.toto-kpi-value.accent {{ color: var(--accent); }}
.toto-kpi-sub {{
  font-size: 11.5px;
  color: var(--muted);
  margin-top: 3px;
}}

/* --- Unified Main 2-Column Workspace & Section Cards --- */
.toto-main-grid {{
  display: grid;
  grid-template-columns: minmax(0, 1.12fr) minmax(0, 0.88fr);
  gap: 18px;
  margin-bottom: 18px;
  align-items: start;
}}
.toto-card {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: 18px 20px;
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.22);
}}
.toto-card-mb {{
  margin-bottom: 18px;
}}
.toto-card-head {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 14px;
}}
.toto-card-title {{
  margin: 0;
  font-size: 16px;
  font-weight: 700;
  color: #f8fafc;
  letter-spacing: -0.01em;
}}
.toto-card-sub {{
  margin: 3px 0 0 0;
  font-size: 12px;
  color: var(--muted);
}}

/* Unified Segmented Pill Buttons */
.toto-seg {{
  display: inline-flex;
  flex-wrap: wrap;
  gap: 4px;
  padding: 3px;
  border-radius: 9px;
  background: rgba(7, 12, 24, 0.7);
  border: 1px solid var(--border);
}}
.toto-seg-btn {{
  appearance: none;
  border: 1px solid transparent;
  background: transparent;
  color: var(--text-soft);
  padding: 5px 10px;
  border-radius: 6px;
  font-size: 11.5px;
  font-weight: 600;
  cursor: pointer;
  transition: all 0.14s ease;
}}
.toto-seg-btn:hover {{
  color: #ffffff;
  background: rgba(30, 41, 59, 0.75);
}}
.toto-seg-btn.active {{
  color: #ffffff;
  background: var(--accent-soft);
  border-color: var(--accent-border);
}}

/* --- Unified Footer --- */
.toto-footer {{
  margin-top: 26px;
  padding-top: 16px;
  border-top: 1px solid var(--border);
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 10px;
  font-size: 12px;
  color: var(--muted);
}}

@media (max-width: 1100px) {{
  .toto-alt-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .toto-kpi-strip {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .toto-main-grid {{ grid-template-columns: 1fr; }}
}}
@media (max-width: 640px) {{
  .toto-alt-grid {{ grid-template-columns: 1fr; }}
  .toto-kpi-strip {{ grid-template-columns: 1fr; }}
  .toto-ball-lg {{ width: 44px; height: 44px; font-size: 17px; }}
}}
"""


def render_unified_nav(active_key: str) -> str:
    """Return identical sticky top nav bar across all 3 pages."""
    ver = get_app_version()
    tabs_html = []
    for key in ("model1", "model2a", "model2b"):
        m = MODEL_META[key]
        cls = "toto-nav-tab active" if key == active_key else "toto-nav-tab"
        tabs_html.append(
            f'<a class="{cls}" href="{m["href"]}">'
            f'<span class="toto-tab-dot" style="background:{m["accent"]}"></span>'
            f'{m["nav_label"]}</a>'
        )
    return (
        '<nav class="toto-topnav">\n'
        '  <div class="toto-topnav-inner">\n'
        '    <div class="toto-brand">\n'
        '      <div class="toto-brand-mark">6/49</div>\n'
        '      <div class="toto-brand-text">\n'
        f'        <span class="toto-brand-title">Singapore Toto Quantitative Suite <span class="toto-ver-pill">v{ver}</span></span>\n'
        '        <span class="toto-brand-sub">9×6 Asymmetric Slip · Live PastData Engine</span>\n'
        '      </div>\n'
        '    </div>\n'
        '    <div class="toto-nav-tabs">\n'
        f'      {"".join(tabs_html)}\n'
        '    </div>\n'
        '  </div>\n'
        '</nav>'
    )


def render_spotlight_shell(active_key: str, controls_html: str = "") -> str:
    """Return identical At-a-Glance Predicted Numbers Spotlight shell placed at the top of each page."""
    m = MODEL_META[active_key]
    return (
        '<section id="totoSpotlight" class="toto-spotlight" aria-label="Predicted Numbers At A Glance">\n'
        '  <div class="toto-spot-header">\n'
        '    <div>\n'
        f'      <div id="spotModelTag" class="toto-spot-tag">{m["tag"]}</div>\n'
        '      <h1 id="spotTitle" class="toto-spot-title">Predicted Numbers · Loading...</h1>\n'
        '      <p id="spotSubtitle" class="toto-spot-sub">Computing latest draw predictions...</p>\n'
        '    </div>\n'
        f'    <div id="spotControls" class="toto-spot-controls">{controls_html}</div>\n'
        '  </div>\n'
        '  <div id="spotPrimaryCard" class="toto-primary-pick selected" role="button" tabindex="0"></div>\n'
        '  <div id="spotAltGrid" class="toto-alt-grid"></div>\n'
        '</section>'
    )


def render_unified_footer(model_summary: str) -> str:
    """Return unified footer across all 3 pages."""
    ver = get_app_version()
    return (
        '<footer class="toto-footer">\n'
        f'  <div id="totoFooterLeft">{model_summary}</div>\n'
        f'  <div id="totoFooterRight">v{ver} · Singapore Toto 6/49 · 100% Offline Standalone Dashboard · Educational Quantitative Analysis</div>\n'
        '</footer>'
    )
