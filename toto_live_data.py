"""Shared live-data manager (compact snapshot + zero-dependency browser XLSX/CSV parser + Quick-Add UI)
embedded into all 3 standalone TotoTracker HTML dashboards so they update dynamically whenever PastData.xlsx changes.
"""

from __future__ import annotations

import json
import time
import pandas as pd


def serialize_draws_compact(df: pd.DataFrame) -> list[list]:
    """Convert DataFrame from load_toto_data() to compact JSON rows: [draw, 'YYYY-MM-DD', n1..n6, add]."""
    out = []
    for row in df.itertuples(index=False):
        dt_str = pd.Timestamp(row.date).strftime("%Y-%m-%d")
        out.append([
            int(row.draw),
            dt_str,
            int(row.n1), int(row.n2), int(row.n3),
            int(row.n4), int(row.n5), int(row.n6),
            int(row.add),
        ])
    return out


LIVE_DATA_CSS = r"""
/* === Shared Live Data Sync Bar & Modal === */
.toto-data-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px 14px;
  padding: 10px 16px;
  margin: 0 auto 18px auto;
  max-width: 1400px;
  border-radius: 12px;
  background: linear-gradient(135deg, rgba(16, 28, 48, 0.92), rgba(22, 38, 64, 0.88));
  border: 1px solid rgba(100, 160, 255, 0.28);
  box-shadow: 0 6px 20px rgba(0, 0, 0, 0.25);
  color: #e8f0fe;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  font-size: 13px;
  transition: border-color 0.2s, box-shadow 0.2s;
}
.toto-data-bar.drag-over {
  border-color: #38bdf8;
  box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.35);
}
.toto-data-status {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px 12px;
}
.toto-live-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 3px 9px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  background: rgba(16, 185, 129, 0.16);
  color: #34d399;
  border: 1px solid rgba(52, 211, 153, 0.35);
}
.toto-live-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #34d399;
  box-shadow: 0 0 8px #34d399;
}
.toto-data-meta {
  color: #cbd5e1;
  line-height: 1.35;
}
.toto-data-meta strong {
  color: #f8fafc;
}
.toto-data-actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}
.toto-dbtn {
  appearance: none;
  border: 1px solid rgba(148, 163, 184, 0.35);
  background: rgba(30, 41, 59, 0.85);
  color: #f1f5f9;
  padding: 6px 11px;
  border-radius: 8px;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
  transition: all 0.15s ease;
  display: inline-flex;
  align-items: center;
  gap: 5px;
}
.toto-dbtn:hover {
  background: rgba(51, 65, 85, 0.95);
  border-color: rgba(148, 163, 184, 0.65);
  transform: translateY(-1px);
}
.toto-dbtn-primary {
  background: linear-gradient(135deg, #2563eb, #0284c7);
  border-color: rgba(56, 189, 248, 0.55);
  color: #ffffff;
}
.toto-dbtn-primary:hover {
  background: linear-gradient(135deg, #3b82f6, #0ea5e9);
}
.toto-dbtn-accent {
  background: linear-gradient(135deg, #059669, #10b981);
  border-color: rgba(52, 211, 153, 0.55);
  color: #ffffff;
}
.toto-dbtn-accent:hover {
  background: linear-gradient(135deg, #10b981, #34d399);
}
.toto-quick-drawer {
  width: 100%;
  display: none;
  padding-top: 10px;
  margin-top: 4px;
  border-top: 1px solid rgba(148, 163, 184, 0.22);
}
.toto-quick-drawer.open {
  display: block;
}
.toto-quick-form {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  gap: 8px;
}
.toto-qfield {
  display: flex;
  flex-direction: column;
  gap: 3px;
}
.toto-qfield label {
  font-size: 10px;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: #94a3b8;
  font-weight: 700;
}
.toto-qfield input {
  background: rgba(15, 23, 42, 0.9);
  border: 1px solid rgba(148, 163, 184, 0.35);
  color: #f8fafc;
  border-radius: 6px;
  padding: 5px 8px;
  font-size: 12px;
  font-weight: 600;
  outline: none;
}
.toto-qfield input:focus {
  border-color: #38bdf8;
}
.toto-qfield input.num-in {
  width: 52px;
  text-align: center;
}
.toto-qfield input.draw-in {
  width: 76px;
}
.toto-qfield input.date-in {
  width: 128px;
}
.toto-data-msg {
  width: 100%;
  font-size: 12px;
  padding: 6px 10px;
  border-radius: 7px;
  display: none;
}
.toto-data-msg.show {
  display: block;
}
.toto-data-msg.ok {
  background: rgba(16, 185, 129, 0.14);
  border: 1px solid rgba(52, 211, 153, 0.35);
  color: #6ee7b7;
}
.toto-data-msg.err {
  background: rgba(239, 68, 68, 0.14);
  border: 1px solid rgba(248, 113, 113, 0.35);
  color: #fca5a5;
}
.toto-data-msg.info {
  background: rgba(56, 189, 248, 0.14);
  border: 1px solid rgba(56, 189, 248, 0.35);
  color: #7dd3fc;
}
"""

LIVE_DATA_HTML = r"""
<div id="totoLiveDataBar" class="toto-data-bar" title="Drop updated PastData.xlsx or CSV here to recompute live">
  <div class="toto-data-status">
    <span class="toto-live-pill"><span class="toto-live-dot"></span><span id="totoDataSourceBadge">Live Dataset</span></span>
    <span id="totoDataSummary" class="toto-data-meta">Loading draws...</span>
  </div>
  <div class="toto-data-actions">
    <input type="file" id="totoFileInput" accept=".xlsx,.csv,.tsv,.txt" style="display:none" />
    <button type="button" id="totoLoadFileBtn" class="toto-dbtn toto-dbtn-primary">📂 Load PastData.xlsx / CSV</button>
    <button type="button" id="totoToggleAddBtn" class="toto-dbtn toto-dbtn-accent">＋ Add Latest Draw</button>
    <button type="button" id="totoExportCsvBtn" class="toto-dbtn">⬇ Export CSV</button>
    <button type="button" id="totoResetDataBtn" class="toto-dbtn">↺ Reset Snapshot</button>
  </div>
  <div id="totoQuickDrawer" class="toto-quick-drawer">
    <form id="totoQuickAddForm" class="toto-quick-form">
      <div class="toto-qfield"><label>Draw #</label><input id="qaDraw" class="draw-in" type="number" min="1" required /></div>
      <div class="toto-qfield"><label>Date</label><input id="qaDate" class="date-in" type="date" required /></div>
      <div class="toto-qfield"><label>#1</label><input id="qaN1" class="num-in" type="number" min="1" max="49" required /></div>
      <div class="toto-qfield"><label>#2</label><input id="qaN2" class="num-in" type="number" min="1" max="49" required /></div>
      <div class="toto-qfield"><label>#3</label><input id="qaN3" class="num-in" type="number" min="1" max="49" required /></div>
      <div class="toto-qfield"><label>#4</label><input id="qaN4" class="num-in" type="number" min="1" max="49" required /></div>
      <div class="toto-qfield"><label>#5</label><input id="qaN5" class="num-in" type="number" min="1" max="49" required /></div>
      <div class="toto-qfield"><label>#6</label><input id="qaN6" class="num-in" type="number" min="1" max="49" required /></div>
      <div class="toto-qfield"><label>Add</label><input id="qaAdd" class="num-in" type="number" min="1" max="49" required /></div>
      <button type="submit" class="toto-dbtn toto-dbtn-accent">Save &amp; Recompute All Models</button>
      <button type="button" id="totoCloseAddBtn" class="toto-dbtn">Cancel</button>
    </form>
  </div>
  <div id="totoDataMsg" class="toto-data-msg"></div>
</div>
"""


def build_live_data_js(embedded_draws: list[list], build_ts: int | None = None) -> str:
    """Return self-contained JS module `window.TotoDataSync` with zero-dependency XLSX/CSV parsing & localStorage sync."""
    ts = int(build_ts if build_ts is not None else time.time())
    draws_json = json.dumps(embedded_draws, separators=(",", ":"))
    return (
        f"window.__TOTO_EMBEDDED_DRAWS__ = {draws_json};\n"
        f"window.__TOTO_BUILD_TS__ = {ts};\n"
        + _LIVE_DATA_JS_BODY
    )


_LIVE_DATA_JS_BODY = r"""
(function() {
  const STORAGE_KEY = "tototracker_draws_v1";
  const STORAGE_META_KEY = "tototracker_draws_meta_v1";

  function excelSerialToIso(serial) {
    const n = Number(serial);
    if (!Number.isFinite(n) || n < 20000 || n > 80000) return null;
    const ms = Date.UTC(1899, 11, 30) + Math.round(n) * 86400000;
    const d = new Date(ms);
    return d.toISOString().slice(0, 10);
  }

  function normalizeDateStr(val) {
    if (val === null || val === undefined || val === "") return null;
    if (typeof val === "number" || /^\d+(\.\d+)?$/.test(String(val).trim())) {
      const iso = excelSerialToIso(Number(val));
      if (iso) return iso;
    }
    const s = String(val).trim();
    let m = s.match(/^(\d{4})[-\/](\d{1,2})[-\/](\d{1,2})/);
    if (m) {
      return `${m[1]}-${String(m[2]).padStart(2, "0")}-${String(m[3]).padStart(2, "0")}`;
    }
    m = s.match(/^(\d{1,2})[-\/](\d{1,2})[-\/](\d{4})/);
    if (m) {
      const a = Number(m[1]), b = Number(m[2]), y = Number(m[3]);
      // Singapore format is DD/MM/YYYY; fall back if b > 12
      const day = b > 12 ? b : a;
      const mon = b > 12 ? a : b;
      return `${y}-${String(mon).padStart(2, "0")}-${String(day).padStart(2, "0")}`;
    }
    const d = new Date(s);
    if (!Number.isNaN(d.getTime())) {
      return d.toISOString().slice(0, 10);
    }
    return null;
  }

  function nextTotoDrawInfo(lastDraw) {
    const d = new Date(lastDraw.date + "T00:00:00Z");
    const dow = d.getUTCDay(); // 0=Sun,1=Mon,2=Tue,3=Wed,4=Thu,5=Fri,6=Sat
    // Next standard Singapore Toto draw is Mon (1) or Thu (4)
    let addDays = 3;
    if (dow === 1) addDays = 3;       // Mon -> Thu
    else if (dow === 2) addDays = 2;  // Tue -> Thu
    else if (dow === 3) addDays = 1;  // Wed -> Thu
    else if (dow === 4) addDays = 4;  // Thu -> Mon
    else if (dow === 5) addDays = 3;  // Fri -> Mon
    else if (dow === 6) addDays = 2;  // Sat -> Mon
    else addDays = 1;                 // Sun -> Mon
    const nd = new Date(d.getTime() + addDays * 86400000);
    const iso = nd.toISOString().slice(0, 10);
    const dayNames = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
    const shortNames = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    const ndow = nd.getUTCDay();
    return {
      draw: lastDraw.draw + 1,
      date: iso,
      dayName: dayNames[ndow],
      dayShort: shortNames[ndow],
      isMonday: ndow === 1,
      isThursday: ndow === 4,
    };
  }

  function compactToObjects(compactRows) {
    const map = new Map();
    for (const r of compactRows) {
      if (!Array.isArray(r) || r.length < 9) continue;
      const draw = Number(r[0]);
      const date = normalizeDateStr(r[1]);
      const nums = [Number(r[2]), Number(r[3]), Number(r[4]), Number(r[5]), Number(r[6]), Number(r[7])];
      const add = Number(r[8]);
      if (!Number.isInteger(draw) || !date || !Number.isInteger(add)) continue;
      if (add < 1 || add > 49) continue;
      if (nums.some(x => !Number.isInteger(x) || x < 1 || x > 49)) continue;
      const uniq = new Set(nums);
      if (uniq.size !== 6 || uniq.has(add)) continue;
      nums.sort((a, b) => a - b);
      const dObj = new Date(date + "T00:00:00Z");
      const dow = dObj.getUTCDay();
      map.set(draw, {
        draw,
        date,
        dow,
        isMonday: dow === 1,
        isThursday: dow === 4,
        main: nums,
        add,
      });
    }
    return Array.from(map.values()).sort((a, b) => (a.date === b.date ? a.draw - b.draw : a.date.localeCompare(b.date)));
  }

  function objectsToCompact(objs) {
    return objs.map(o => [o.draw, o.date, o.main[0], o.main[1], o.main[2], o.main[3], o.main[4], o.main[5], o.add]);
  }

  function colLettersToIndex(letters) {
    let idx = 0;
    for (let i = 0; i < letters.length; i++) {
      idx = idx * 26 + (letters.charCodeAt(i) - 64);
    }
    return idx - 1;
  }

  async function inflateRaw(uint8) {
    if (typeof DecompressionStream === "undefined") {
      throw new Error("This browser lacks DecompressionStream for .xlsx unzip. Please export PastData.xlsx as CSV or use Chrome/Edge/Firefox.");
    }
    const ds = new DecompressionStream("deflate-raw");
    const stream = new Blob([uint8]).stream().pipeThrough(ds);
    const buf = await new Response(stream).arrayBuffer();
    return new Uint8Array(buf);
  }

  async function unzipEntries(arrayBuffer) {
    const bytes = new Uint8Array(arrayBuffer);
    const view = new DataView(arrayBuffer);
    // Find End of Central Directory (0x06054b50) scanning backwards
    let eocd = -1;
    const minPos = Math.max(0, bytes.length - 65557);
    for (let i = bytes.length - 22; i >= minPos; i--) {
      if (view.getUint32(i, true) === 0x06054b50) {
        eocd = i;
        break;
      }
    }
    if (eocd < 0) throw new Error("Invalid .xlsx file (missing ZIP directory).");
    const entryCount = view.getUint16(eocd + 10, true);
    const cdOffset = view.getUint32(eocd + 16, true);

    const files = {};
    let ptr = cdOffset;
    const dec = new TextDecoder("utf-8");
    for (let e = 0; e < entryCount; e++) {
      if (view.getUint32(ptr, true) !== 0x02014b50) break;
      const method = view.getUint16(ptr + 10, true);
      const compSize = view.getUint32(ptr + 20, true);
      const nameLen = view.getUint16(ptr + 28, true);
      const extraLen = view.getUint16(ptr + 30, true);
      const commentLen = view.getUint16(ptr + 32, true);
      const localOff = view.getUint32(ptr + 42, true);
      const name = dec.decode(bytes.subarray(ptr + 46, ptr + 46 + nameLen));
      ptr += 46 + nameLen + extraLen + commentLen;

      if (
        name === "xl/sharedStrings.xml" ||
        name === "xl/workbook.xml" ||
        name === "xl/_rels/workbook.xml.rels" ||
        /^xl\/worksheets\/sheet\d+\.xml$/i.test(name)
      ) {
        const lhNameLen = view.getUint16(localOff + 26, true);
        const lhExtraLen = view.getUint16(localOff + 28, true);
        const dataStart = localOff + 30 + lhNameLen + lhExtraLen;
        const rawSlice = bytes.subarray(dataStart, dataStart + compSize);
        let outBytes;
        if (method === 0) outBytes = rawSlice;
        else if (method === 8) outBytes = await inflateRaw(rawSlice);
        else throw new Error("Unsupported ZIP compression method: " + method);
        files[name] = dec.decode(outBytes);
      }
    }
    return files;
  }

  async function parseXlsxBuffer(arrayBuffer) {
    const files = await unzipEntries(arrayBuffer);
    const parser = new DOMParser();

    // Shared strings
    const shared = [];
    if (files["xl/sharedStrings.xml"]) {
      const ssDoc = parser.parseFromString(files["xl/sharedStrings.xml"], "application/xml");
      const sis = ssDoc.getElementsByTagName("si");
      for (let i = 0; i < sis.length; i++) {
        const ts = sis[i].getElementsByTagName("t");
        let txt = "";
        for (let j = 0; j < ts.length; j++) txt += ts[j].textContent || "";
        shared.push(txt);
      }
    }

    // Resolve first sheet XML
    let sheetXml = files["xl/worksheets/sheet1.xml"];
    if (!sheetXml) {
      const sheetKey = Object.keys(files).find(k => /^xl\/worksheets\/sheet\d+\.xml$/i.test(k));
      if (!sheetKey) throw new Error("No worksheet found inside .xlsx archive.");
      sheetXml = files[sheetKey];
    }

    const doc = parser.parseFromString(sheetXml, "application/xml");
    const rowEls = doc.getElementsByTagName("row");
    const gridRows = [];
    for (let i = 0; i < rowEls.length; i++) {
      const cEls = rowEls[i].getElementsByTagName("c");
      const vals = [];
      let nonEmpty = false;
      for (let j = 0; j < cEls.length; j++) {
        const c = cEls[j];
        const ref = c.getAttribute("r") || "";
        const m = ref.match(/^([A-Z]+)/);
        const colIdx = m ? colLettersToIndex(m[1]) : j;
        if (colIdx > 15) continue;
        const t = c.getAttribute("t");
        let v = null;
        if (t === "inlineStr") {
          const tNode = c.getElementsByTagName("t")[0];
          v = tNode ? tNode.textContent : null;
        } else {
          const vNode = c.getElementsByTagName("v")[0];
          if (vNode && vNode.textContent !== "") {
            v = t === "s" ? shared[Number(vNode.textContent)] : vNode.textContent;
          }
        }
        if (v !== null && v !== "") {
          vals[colIdx] = v;
          nonEmpty = true;
        }
      }
      if (nonEmpty) gridRows.push(vals);
    }
    return extractDrawsFromRows(gridRows);
  }

  function parseCsvText(text) {
    const lines = text.split(/\r?\n/).filter(l => l.trim().length > 0);
    const gridRows = lines.map(line => {
      const sep = line.includes("\t") ? "\t" : ",";
      return line.split(sep).map(s => s.trim().replace(/^"|"$/g, ""));
    });
    return extractDrawsFromRows(gridRows);
  }

  function extractDrawsFromRows(gridRows) {
    if (!gridRows.length) throw new Error("File appears empty.");
    // Detect header mapping
    let startRow = 0;
    let idxDraw = 1, idxDate = 2, idxN = [3, 4, 5, 6, 7, 8], idxAdd = 9;
    const first = gridRows[0].map(x => String(x || "").trim().toLowerCase());
    const hasHeader = first.some(h => h === "draw" || h === "date" || h === "#1" || h === "add" || h === "n1");
    if (hasHeader) {
      startRow = 1;
      const findCol = (names, fallback) => {
        const k = first.findIndex(h => names.includes(h));
        return k >= 0 ? k : fallback;
      };
      idxDraw = findCol(["draw", "draw no", "draw_no", "draw#"], idxDraw);
      idxDate = findCol(["date", "draw date", "draw_date"], idxDate);
      idxN = [
        findCol(["#1", "n1", "num1", "winning number 1", "w1"], 3),
        findCol(["#2", "n2", "num2", "winning number 2", "w2"], 4),
        findCol(["#3", "n3", "num3", "winning number 3", "w3"], 5),
        findCol(["#4", "n4", "num4", "winning number 4", "w4"], 6),
        findCol(["#5", "n5", "num5", "winning number 5", "w5"], 7),
        findCol(["#6", "n6", "num6", "winning number 6", "w6"], 8),
      ];
      idxAdd = findCol(["add", "additional", "additional number", "bonus", "extra"], 9);
    } else if (gridRows[0].length === 9) {
      idxDraw = 0; idxDate = 1; idxN = [2, 3, 4, 5, 6, 7]; idxAdd = 8;
    }

    const compact = [];
    for (let r = startRow; r < gridRows.length; r++) {
      const row = gridRows[r];
      if (!row || row.length < 9) continue;
      const draw = Number(row[idxDraw]);
      const date = normalizeDateStr(row[idxDate]);
      const nums = idxN.map(k => Number(row[k]));
      const add = Number(row[idxAdd]);
      if (!Number.isInteger(draw) || !date || !Number.isInteger(add)) continue;
      if (nums.some(x => !Number.isInteger(x) || x < 1 || x > 49) || add < 1 || add > 49) continue;
      const s = new Set(nums);
      if (s.size !== 6 || s.has(add)) continue;
      nums.sort((a, b) => a - b);
      compact.push([draw, date, nums[0], nums[1], nums[2], nums[3], nums[4], nums[5], add]);
    }
    const objs = compactToObjects(compact);
    if (objs.length < 30) {
      throw new Error(`Only ${objs.length} valid 6/49 draws found. Check columns (Draw, Date, #1..#6, add).`);
    }
    return objs;
  }

  function loadInitialState() {
    const embObjs = compactToObjects(window.__TOTO_EMBEDDED_DRAWS__ || []);
    const embMax = embObjs.length ? embObjs[embObjs.length - 1].draw : 0;
    const embTs = Number(window.__TOTO_BUILD_TS__ || 0);
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      const metaRaw = localStorage.getItem(STORAGE_META_KEY);
      if (raw) {
        const storedObjs = compactToObjects(JSON.parse(raw));
        const meta = metaRaw ? JSON.parse(metaRaw) : {};
        const storedMax = storedObjs.length ? storedObjs[storedObjs.length - 1].draw : 0;
        // Prefer stored dataset if it has newer draws, or was explicitly saved after this HTML was built
        if (storedObjs.length >= 30 && (storedMax > embMax || (storedMax === embMax && (meta.savedTs || 0) > embTs))) {
          return { draws: storedObjs, source: meta.source || "Saved Browser Dataset" };
        }
      }
    } catch (err) {
      // Ignore storage errors under strict file:// policies
    }
    return { draws: embObjs, source: "Embedded PastData Snapshot" };
  }

  function saveState(draws, sourceLabel) {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(objectsToCompact(draws)));
      localStorage.setItem(STORAGE_META_KEY, JSON.stringify({
        source: sourceLabel,
        savedTs: Math.floor(Date.now() / 1000),
        count: draws.length,
        maxDraw: draws[draws.length - 1].draw,
      }));
    } catch (err) {
      // Ignore quota/file-origin restrictions
    }
  }

  function clearStoredState() {
    try {
      localStorage.removeItem(STORAGE_KEY);
      localStorage.removeItem(STORAGE_META_KEY);
    } catch (err) {}
  }

  function showMsg(text, kind) {
    const el = document.getElementById("totoDataMsg");
    if (!el) return;
    el.textContent = text;
    el.className = "toto-data-msg show " + (kind || "info");
    clearTimeout(el._hideTimer);
    if (kind === "ok" || kind === "info") {
      el._hideTimer = setTimeout(() => { el.classList.remove("show"); }, 7000);
    }
  }

  function updateBarUI(draws, sourceLabel) {
    const badge = document.getElementById("totoDataSourceBadge");
    const summary = document.getElementById("totoDataSummary");
    if (!draws.length) return;
    const first = draws[0];
    const last = draws[draws.length - 1];
    const nxt = nextTotoDrawInfo(last);
    if (badge) badge.textContent = sourceLabel;
    if (summary) {
      summary.innerHTML =
        `<strong>${draws.length.toLocaleString()} draws</strong> ` +
        `(#${first.draw} ${first.date} → <strong>#${last.draw} ${last.date}</strong>) ` +
        `· Last: <strong>[${last.main.join(", ")}] + ${last.add}</strong> ` +
        `· Next Target: <strong>Draw #${nxt.draw} (${nxt.dayShort} ${nxt.date})</strong>`;
    }
    // Pre-fill Quick-Add inputs
    const qaDraw = document.getElementById("qaDraw");
    const qaDate = document.getElementById("qaDate");
    if (qaDraw) qaDraw.value = nxt.draw;
    if (qaDate) qaDate.value = nxt.date;
  }

  window.TotoDataSync = {
    nextTotoDrawInfo,
    compactToObjects,
    objectsToCompact,
    init: function(onDataReady) {
      let state = loadInitialState();
      updateBarUI(state.draws, state.source);

      const notify = (draws, source, msgText) => {
        state = { draws, source };
        updateBarUI(draws, source);
        onDataReady(draws, nextTotoDrawInfo(draws[draws.length - 1]), source);
        if (msgText) showMsg(msgText, "ok");
      };

      // Wire buttons
      const fileInput = document.getElementById("totoFileInput");
      const loadBtn = document.getElementById("totoLoadFileBtn");
      const toggleAddBtn = document.getElementById("totoToggleAddBtn");
      const closeAddBtn = document.getElementById("totoCloseAddBtn");
      const drawer = document.getElementById("totoQuickDrawer");
      const qaForm = document.getElementById("totoQuickAddForm");
      const exportBtn = document.getElementById("totoExportCsvBtn");
      const resetBtn = document.getElementById("totoResetDataBtn");
      const bar = document.getElementById("totoLiveDataBar");

      async function handleFile(file) {
        if (!file) return;
        try {
          showMsg(`Parsing ${file.name} and recomputing model...`, "info");
          let draws;
          if (/\.xlsx$/i.test(file.name)) {
            const buf = await file.arrayBuffer();
            draws = await parseXlsxBuffer(buf);
          } else {
            const txt = await file.text();
            draws = parseCsvText(txt);
          }
          const src = `Loaded: ${file.name}`;
          saveState(draws, src);
          const last = draws[draws.length - 1];
          notify(draws, src, `Loaded ${draws.length.toLocaleString()} draws through #${last.draw} (${last.date}). All metrics, backtests & predictions recomputed live (synced across all 3 model pages).`);
        } catch (err) {
          showMsg("Failed to parse file: " + (err && err.message ? err.message : String(err)), "err");
        }
      }

      if (loadBtn && fileInput) {
        loadBtn.addEventListener("click", () => fileInput.click());
        fileInput.addEventListener("change", (e) => {
          if (e.target.files && e.target.files[0]) handleFile(e.target.files[0]);
          fileInput.value = "";
        });
      }

      if (bar) {
        bar.addEventListener("dragover", (e) => { e.preventDefault(); bar.classList.add("drag-over"); });
        bar.addEventListener("dragleave", () => bar.classList.remove("drag-over"));
        bar.addEventListener("drop", (e) => {
          e.preventDefault();
          bar.classList.remove("drag-over");
          if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
            handleFile(e.dataTransfer.files[0]);
          }
        });
      }

      if (toggleAddBtn && drawer) {
        toggleAddBtn.addEventListener("click", () => drawer.classList.toggle("open"));
      }
      if (closeAddBtn && drawer) {
        closeAddBtn.addEventListener("click", () => drawer.classList.remove("open"));
      }

      if (qaForm) {
        qaForm.addEventListener("submit", (e) => {
          e.preventDefault();
          const draw = Number(document.getElementById("qaDraw").value);
          const date = document.getElementById("qaDate").value;
          const nums = [1, 2, 3, 4, 5, 6].map(k => Number(document.getElementById("qaN" + k).value));
          const add = Number(document.getElementById("qaAdd").value);
          if (!Number.isInteger(draw) || !date) {
            showMsg("Please enter a valid Draw # and Date.", "err");
            return;
          }
          if (nums.some(x => !Number.isInteger(x) || x < 1 || x > 49) || !Number.isInteger(add) || add < 1 || add > 49) {
            showMsg("All 6 main numbers and Additional number must be integers from 1 to 49.", "err");
            return;
          }
          const uniq = new Set(nums);
          if (uniq.size !== 6) {
            showMsg("All 6 main numbers must be distinct.", "err");
            return;
          }
          if (uniq.has(add)) {
            showMsg("Additional number must be distinct from the 6 main numbers.", "err");
            return;
          }
          nums.sort((a, b) => a - b);
          const compact = objectsToCompact(state.draws);
          compact.push([draw, date, nums[0], nums[1], nums[2], nums[3], nums[4], nums[5], add]);
          const updated = compactToObjects(compact);
          const src = `Live (+#${draw})`;
          saveState(updated, src);
          drawer.classList.remove("open");
          for (let k = 1; k <= 6; k++) document.getElementById("qaN" + k).value = "";
          document.getElementById("qaAdd").value = "";
          notify(updated, src, `Added Draw #${draw} (${date}): [${nums.join(", ")}] + ${add}. Recomputed on ${updated.length.toLocaleString()} draws (synced across all 3 pages).`);
        });
      }

      if (exportBtn) {
        exportBtn.addEventListener("click", () => {
          const lines = ["No,Draw,Date,#1,#2,#3,#4,#5,#6,add"];
          state.draws.forEach((d, idx) => {
            lines.push(`${idx + 1},${d.draw},${d.date},${d.main.join(",")},${d.add}`);
          });
          const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
          const url = URL.createObjectURL(blob);
          const a = document.createElement("a");
          a.href = url;
          a.download = `PastData_through_${state.draws[state.draws.length - 1].draw}.csv`;
          a.click();
          URL.revokeObjectURL(url);
        });
      }

      if (resetBtn) {
        resetBtn.addEventListener("click", () => {
          clearStoredState();
          const emb = compactToObjects(window.__TOTO_EMBEDDED_DRAWS__ || []);
          notify(emb, "Embedded PastData Snapshot", `Reset to embedded PastData.xlsx snapshot (${emb.length.toLocaleString()} draws).`);
        });
      }

      // Initial render immediately
      notify(state.draws, state.source, null);

      // If served over HTTP/HTTPS (e.g., python -m http.server), auto-check ./PastData.xlsx for newer draws
      if (location.protocol === "http:" || location.protocol === "https:") {
        fetch("./PastData.xlsx?t=" + Date.now(), { cache: "no-store" })
          .then(res => (res.ok ? res.arrayBuffer() : null))
          .then(buf => (buf ? parseXlsxBuffer(buf) : null))
          .then(fetched => {
            if (!fetched || !fetched.length) return;
            const curMax = state.draws.length ? state.draws[state.draws.length - 1].draw : 0;
            const newMax = fetched[fetched.length - 1].draw;
            if (newMax > curMax || fetched.length > state.draws.length) {
              const src = "Auto-Loaded PastData.xlsx";
              saveState(fetched, src);
              notify(fetched, src, `Auto-detected updated PastData.xlsx (${fetched.length.toLocaleString()} draws through #${newMax}) and recomputed live!`);
            }
          })
          .catch(() => {});
      }
    },
  };
})();
"""
