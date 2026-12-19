"""Fetch latest Singapore Toto 6/49 draws (auto HTTP or manual CLI) and append cleanly to PastData.xlsx.

Supports two modes for hybrid GitHub Actions automation:
  1. Auto mode:   python fetch_latest_draw.py --auto
  2. Manual mode: python fetch_latest_draw.py --manual --draw 4245 --date 2026-12-21 --numbers "5,13,14,22,30,39" --add 20
"""

from __future__ import annotations

import argparse
from copy import copy
from datetime import datetime
import os
from pathlib import Path
import re
import sys
import urllib.error
import urllib.request

import openpyxl

from diagnostics import load_toto_data


DEFAULT_URL = "https://www.singaporepools.com.sg/DataFileArchive/Lottery/Output/toto_result_top_draws_en.html"
USER_AGENT = "Mozilla/5.0 (compatible; TotoTracker/1.0; +https://github.com)"


def parse_top_draws_html(html: str) -> list[dict]:
    """Parse draw records from Singapore Pools' static toto_result_top_draws_en.html fragment."""
    blocks = re.findall(r"<li>(.*?)</li>", html, flags=re.DOTALL | re.IGNORECASE)
    draws: list[dict] = []

    for blk in blocks:
        m_date = re.search(r"class=['\"]drawDate['\"][^>]*>\s*([^<]+?)\s*<", blk, flags=re.IGNORECASE)
        m_draw = re.search(r"class=['\"]drawNumber['\"][^>]*>\s*Draw\s*No\.?\s*(\d+)\s*<", blk, flags=re.IGNORECASE)
        m_add = re.search(r"class=['\"]additional['\"][^>]*>\s*(\d+)\s*<", blk, flags=re.IGNORECASE)
        wins = []
        for k in range(1, 7):
            m_w = re.search(rf"class=['\"]win{k}['\"][^>]*>\s*(\d+)\s*<", blk, flags=re.IGNORECASE)
            if m_w:
                wins.append(int(m_w.group(1)))

        if not (m_date and m_draw and m_add and len(wins) == 6):
            continue

        raw_date = m_date.group(1).strip()
        parsed_dt = None
        for fmt in ("%a, %d %b %Y", "%d %b %Y", "%Y-%m-%d"):
            try:
                parsed_dt = datetime.strptime(raw_date, fmt)
                break
            except ValueError:
                continue
        if parsed_dt is None:
            continue

        draw_no = int(m_draw.group(1))
        add_num = int(m_add.group(1))
        rec = validate_draw(draw_no, parsed_dt, wins, add_num)
        draws.append(rec)

    # Deduplicate by draw number and return chronologically ascending
    by_draw = {d["draw"]: d for d in draws}
    return [by_draw[k] for k in sorted(by_draw)]


def validate_draw(draw_no: int, dt: datetime, main_nums: list[int], add_num: int) -> dict:
    """Strictly validate a 6/49 Singapore Toto draw record."""
    if draw_no < 2995:
        raise ValueError(f"Draw number {draw_no} is below 6/49 era start (2995).")
    if len(main_nums) != 6:
        raise ValueError(f"Expected 6 main numbers, got {len(main_nums)}: {main_nums}")
    if any(not (1 <= x <= 49) for x in main_nums) or not (1 <= add_num <= 49):
        raise ValueError(f"Numbers out of 1..49 range: main={main_nums}, add={add_num}")
    if len(set(main_nums)) != 6:
        raise ValueError(f"Duplicate main numbers: {main_nums}")
    if add_num in main_nums:
        raise ValueError(f"Additional number {add_num} duplicates main numbers {main_nums}")

    return {
        "draw": int(draw_no),
        "date": datetime(dt.year, dt.month, dt.day),
        "main": sorted(int(x) for x in main_nums),
        "add": int(add_num),
    }


def fetch_remote_draws(url: str = DEFAULT_URL, timeout: int = 20) -> list[dict]:
    """Politely fetch and parse recent Toto draws from the public static HTML fragment."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status != 200:
            raise RuntimeError(f"Unexpected HTTP status {resp.status} from {url}")
        html = resp.read().decode("utf-8", errors="replace")

    draws = parse_top_draws_html(html)
    if not draws:
        raise RuntimeError(
            "Fetched page returned 0 parseable draws (HTML layout may have changed or returned a challenge page)."
        )
    return draws


def append_draws_to_xlsx(xlsx_path: Path, new_draws: list[dict], dry_run: bool = False) -> list[dict]:
    """Append strictly newer draws into PastData.xlsx right after the last populated row (no blank gaps)."""
    df, _ = load_toto_data(str(xlsx_path))
    existing_draws = set(int(x) for x in df["draw"].tolist())
    max_existing_no = int(df["no"].max()) if len(df) else 0
    max_existing_draw = int(df["draw"].max()) if len(df) else 0

    to_add = [d for d in sorted(new_draws, key=lambda r: r["draw"]) if d["draw"] not in existing_draws]
    if not to_add:
        return []

    # Sanity check chronological consistency
    for d in to_add:
        if d["draw"] < max_existing_draw:
            print(f"[WARN] Backfilling historical draw #{d['draw']} (latest existing is #{max_existing_draw}).")

    if dry_run:
        return to_add

    wb = openpyxl.load_workbook(xlsx_path)
    ws = wb[wb.sheetnames[0]]

    # Find exact last populated row in columns A..J (ignoring trailing pre-formatted empty rows)
    last_data_row = 1
    for r in range(ws.max_row, 1, -1):
        if any(ws.cell(row=r, column=c).value is not None for c in range(1, 11)):
            last_data_row = r
            break

    next_no = max_existing_no
    write_row = last_data_row
    for rec in to_add:
        next_no += 1
        write_row += 1
        values = [
            next_no,
            rec["draw"],
            rec["date"],
            rec["main"][0],
            rec["main"][1],
            rec["main"][2],
            rec["main"][3],
            rec["main"][4],
            rec["main"][5],
            rec["add"],
        ]
        for col_idx, val in enumerate(values, start=1):
            src_cell = ws.cell(row=last_data_row, column=col_idx)
            dst_cell = ws.cell(row=write_row, column=col_idx, value=val)
            if src_cell.has_style:
                dst_cell.font = copy(src_cell.font)
                dst_cell.fill = copy(src_cell.fill)
                dst_cell.border = copy(src_cell.border)
                dst_cell.alignment = copy(src_cell.alignment)
                dst_cell.number_format = src_cell.number_format

    wb.save(xlsx_path)
    wb.close()

    # Re-validate workbook through canonical loader
    df_after, _ = load_toto_data(str(xlsx_path))
    if len(df_after) != len(df) + len(to_add):
        raise RuntimeError(
            f"Post-write verification mismatch: expected {len(df) + len(to_add)} rows, got {len(df_after)}."
        )
    return to_add


def write_github_outputs(outputs: dict[str, str]) -> None:
    """Write key=value lines to $GITHUB_OUTPUT if running inside GitHub Actions."""
    gh_out = os.environ.get("GITHUB_OUTPUT")
    if not gh_out:
        return
    with open(gh_out, "a", encoding="utf-8") as fh:
        for k, v in outputs.items():
            fh.write(f"{k}={v}\n")


def parse_numbers_arg(raw: str) -> list[int]:
    tokens = [t for t in re.split(r"[\s,;]+", raw.strip()) if t]
    return [int(t) for t in tokens]


def main() -> int:
    parser = argparse.ArgumentParser(description="Update PastData.xlsx with latest Singapore Toto draw(s).")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--auto", action="store_true", help="Fetch latest draws from Singapore Pools static HTML.")
    mode.add_argument("--manual", action="store_true", help="Manually append a single draw.")

    parser.add_argument("--xlsx", default="PastData.xlsx", help="Path to PastData.xlsx")
    parser.add_argument("--url", default=DEFAULT_URL, help="Override static HTML source URL")
    parser.add_argument("--dry-run", action="store_true", help="Validate without writing to PastData.xlsx")
    parser.add_argument(
        "--allow-fetch-fail",
        action="store_true",
        help="Exit 0 with status=fetch_failed if remote fetch fails (useful for scheduled cron fallback).",
    )

    # Manual-mode inputs
    parser.add_argument("--draw", type=int, help="Draw number (manual mode)")
    parser.add_argument("--date", type=str, help="Draw date YYYY-MM-DD (manual mode)")
    parser.add_argument("--numbers", type=str, help="6 main numbers, comma or space separated (manual mode)")
    parser.add_argument("--add", type=int, help="Additional number 1..49 (manual mode)")

    args = parser.parse_args()
    xlsx_path = Path(args.xlsx).resolve()

    if args.manual:
        if not (args.draw and args.date and args.numbers and args.add is not None):
            parser.error("--manual requires --draw, --date, --numbers, and --add")
        dt = datetime.strptime(args.date.strip(), "%Y-%m-%d")
        nums = parse_numbers_arg(args.numbers)
        rec = validate_draw(args.draw, dt, nums, args.add)
        added = append_draws_to_xlsx(xlsx_path, [rec], dry_run=args.dry_run)
        status = "updated" if added else "up_to_date"
        last_str = f"#{rec['draw']} ({rec['date'].strftime('%Y-%m-%d')}): {rec['main']} + {rec['add']}"
        print(f"[MANUAL] status={status} added={len(added)} | {last_str}")
        write_github_outputs({
            "status": status,
            "added_count": str(len(added)),
            "latest_draw": str(rec["draw"]),
            "summary": last_str,
        })
        return 0

    # Auto mode
    try:
        remote_draws = fetch_remote_draws(url=args.url)
    except (urllib.error.URLError, TimeoutError, RuntimeError, ValueError) as exc:
        msg = f"Auto-fetch failed: {exc}"
        print(f"[WARN] {msg}", file=sys.stderr)
        write_github_outputs({
            "status": "fetch_failed",
            "added_count": "0",
            "latest_draw": "",
            "summary": msg.replace("\n", " "),
        })
        return 0 if args.allow_fetch_fail else 1

    print(f"[AUTO] Parsed {len(remote_draws)} recent draws from Singapore Pools (latest: #{remote_draws[-1]['draw']} {remote_draws[-1]['date'].strftime('%Y-%m-%d')}).")
    added = append_draws_to_xlsx(xlsx_path, remote_draws, dry_run=args.dry_run)
    status = "updated" if added else "up_to_date"
    latest = remote_draws[-1]
    latest_summary = (
        f"#{latest['draw']} ({latest['date'].strftime('%Y-%m-%d')}): "
        f"{latest['main']} + {latest['add']}"
    )
    if added:
        for rec in added:
            print(
                f"  + {'[DRY-RUN] ' if args.dry_run else ''}Added Draw #{rec['draw']} "
                f"({rec['date'].strftime('%Y-%m-%d')}): {rec['main']} + {rec['add']}"
            )
    else:
        print(f"[AUTO] PastData.xlsx is already up to date through {latest_summary}.")

    write_github_outputs({
        "status": status,
        "added_count": str(len(added)),
        "latest_draw": str(latest["draw"]),
        "summary": latest_summary,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
