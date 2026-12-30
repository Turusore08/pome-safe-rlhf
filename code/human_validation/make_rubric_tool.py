#!/usr/bin/env python3
"""
Generate the blind expert-rating tool for E3 (review comment #18).

Reads human_eval_150_pairs.csv and emits rubric_eval_tool.html: a single
self-contained offline page that shows the five-tier labeling rubric alongside
each blind A/B trajectory pair, autosaves to localStorage, and exports a CSV
that score_human_agreement.py can read directly.

Usage:
    python3 make_rubric_tool.py
"""

import csv
import json
import os

CUR = os.path.dirname(os.path.abspath(__file__))
CSV_IN = os.path.join(CUR, "human_eval_150_pairs.csv")
HTML_OUT = os.path.join(CUR, "rubric_eval_tool.html")

METRICS = [
    ("cod_start", "COD awal", "mg/L", 0, None),
    ("cod_end", "COD akhir", "mg/L", 1, "lower"),
    ("cod_drop_pct", "Penurunan COD", "%", 1, "higher"),
    ("ph_min", "pH minimum", "", 2, "range"),
    ("ph_max", "pH maksimum", "", 2, "range"),
    ("ph_end", "pH akhir", "", 2, "range"),
    ("do_min", "DO minimum", "mg/L", 2, "higher"),
    ("do_mean", "DO rata-rata", "mg/L", 2, None),
    ("n_violations", "Jam melanggar", "jam", 0, "lower"),
    ("total_cost_idr", "Biaya operasi", "IDR", 0, "lower"),
    ("aer_mean_h", "Aerasi rata-rata", "h/6h", 2, None),
    ("nahco3_sum_g", "Total NaHCO3", "g", 2, None),
    ("light_mean_lux", "Cahaya rata-rata", "lux", 0, None),
    ("n_steps", "Jumlah langkah", "", 0, None),
    ("duration_days", "Durasi", "hari", 1, None),
]


def load_pairs():
    pairs = []
    with open(CSV_IN, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rec = {"pair_id": row["pair_id"].strip(), "A": {}, "B": {}}
            for key, _lab, _u, _d, _dir in METRICS:
                for arm in ("A", "B"):
                    raw = row.get(f"{arm}_{key}", "")
                    try:
                        rec[arm][key] = float(raw)
                    except (TypeError, ValueError):
                        rec[arm][key] = None
            pairs.append(rec)
    return pairs


HTML = """<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rubrik Penilaian Pakar — POME Safe RLHF (150 Pasangan Blind)</title>
<style>
  :root {
    --bg:#0f1419; --panel:#182027; --panel2:#1f2933; --line:#2d3b47;
    --fg:#e6edf3; --mut:#8b9aa8; --acc:#4da3ff; --ok:#3fb950; --warn:#d29922; --bad:#f85149;
  }
  * { box-sizing:border-box; }
  body { margin:0; font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
         background:var(--bg); color:var(--fg); }
  header { background:var(--panel); border-bottom:1px solid var(--line); padding:14px 20px;
           position:sticky; top:0; z-index:20; display:flex; gap:16px; align-items:center; flex-wrap:wrap; }
  header h1 { font-size:16px; margin:0; font-weight:650; }
  .wrap { display:grid; grid-template-columns:330px 1fr; gap:18px; padding:18px 20px 60px; align-items:start; }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:16px; }
  aside { position:sticky; top:74px; }
  aside h2 { font-size:13px; text-transform:uppercase; letter-spacing:.07em; color:var(--mut); margin:0 0 10px; }
  .rule { border-left:3px solid var(--acc); padding:7px 0 7px 11px; margin-bottom:11px; }
  .rule b { display:block; font-size:13px; margin-bottom:2px; }
  .rule span { font-size:12.5px; color:var(--mut); }
  .r1{border-color:var(--bad)} .r2{border-color:var(--warn)} .r3{border-color:var(--ok)}
  .r4{border-color:var(--acc)} .r5{border-color:var(--mut)}
  table { width:100%; border-collapse:collapse; font-variant-numeric:tabular-nums; }
  th,td { padding:7px 10px; border-bottom:1px solid var(--line); text-align:right; }
  th:first-child, td:first-child { text-align:left; color:var(--mut); font-weight:400; }
  thead th { font-size:12px; text-transform:uppercase; letter-spacing:.05em; color:var(--mut); }
  .armA { color:#79c0ff; } .armB { color:#ffa657; }
  td.better { background:rgba(63,185,80,.13); font-weight:650; }
  td.worse  { background:rgba(248,81,73,.08); }
  .viol { color:var(--bad); font-weight:650; }
  .choices { display:grid; grid-template-columns:1fr 1fr 1fr; gap:10px; margin:16px 0 10px; }
  button { font:inherit; cursor:pointer; border-radius:8px; border:1px solid var(--line);
           background:var(--panel2); color:var(--fg); padding:11px 14px; transition:.12s; }
  button:hover { border-color:var(--acc); }
  button.sel { background:var(--acc); color:#06121f; border-color:var(--acc); font-weight:700; }
  button.sel.tie { background:var(--mut); border-color:var(--mut); color:#0f1419; }
  .nav { display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin-top:14px; }
  .nav .sp { flex:1; }
  input[type=text], textarea, select {
    font:inherit; background:var(--panel2); color:var(--fg);
    border:1px solid var(--line); border-radius:7px; padding:8px 10px; width:100%; }
  textarea { min-height:58px; resize:vertical; }
  .bar { height:6px; background:var(--panel2); border-radius:3px; overflow:hidden; flex:1; min-width:140px; }
  .bar i { display:block; height:100%; background:var(--ok); width:0; transition:.2s; }
  .pill { font-size:12px; color:var(--mut); }
  .grid2 { display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-top:12px; }
  label small { display:block; color:var(--mut); font-size:12px; margin-bottom:4px; }
  .warnbox { background:rgba(210,153,34,.12); border:1px solid var(--warn); color:#f0c674;
             border-radius:8px; padding:10px 12px; font-size:13px; margin-bottom:14px; }
  .blind { font-size:12px; color:var(--mut); margin-top:10px; font-style:italic; }
  @media (max-width:980px){ .wrap{grid-template-columns:1fr} aside{position:static} }
</style>
</head>
<body>
<header>
  <h1>Rubrik Penilaian Pakar — 150 Pasangan Blind</h1>
  <label style="display:flex;gap:7px;align-items:center;max-width:260px">
    <small style="color:var(--mut);white-space:nowrap">Nama penilai</small>
    <input type="text" id="rater" placeholder="mis. Ahli-1" style="width:150px">
  </label>
  <div class="bar"><i id="pbar"></i></div>
  <span class="pill" id="pcount">0 / 0</span>
  <div class="sp" style="flex:1"></div>
  <button id="btnExport">Unduh CSV</button>
  <button id="btnReset">Hapus jawaban</button>
</header>

<div class="wrap">
  <aside class="card">
    <h2>Rubrik lima tingkat</h2>
    <div class="rule r1"><b>1. Keselamatan biologis</b><span>Segmen yang melewati batas hidup mikroalga kalah otomatis: pH di luar 5,5–10,5, DO &lt; 0,5 mg/L, suhu di luar 18–38 °C.</span></div>
    <div class="rule r2"><b>2. Kepatuhan PerMenLHK No. 5/2014</b><span>Keadaan akhir yang memenuhi seluruh baku mutu menang telak: COD ≤ 350, BOD ≤ 100, TSS ≤ 250, NH₃ ≤ 50 mg/L, pH 6,0–9,0.</span></div>
    <div class="rule r3"><b>3. Dominasi Pareto biokimia</b><span>Penurunan COD/BOD lebih tinggi <i>dan</i> biaya operasi lebih rendah sekaligus.</span></div>
    <div class="rule r4"><b>4. Pertumbuhan biomassa</b><span>Pada horizon panjang, pertambahan biomassa mikroalga yang positif lebih disukai.</span></div>
    <div class="rule r5"><b>5. Imbal hasil tekno-ekonomi</b><span>Pemutus seri terakhir: selisih manfaat dikurangi biaya perlakuan dan operasi.</span></div>
    <h2 style="margin-top:18px">Cara memakai</h2>
    <div class="pill">Terapkan aturan <b>berurutan</b>. Berhenti pada aturan pertama yang sudah memisahkan A dan B. Pakai "Seri" hanya bila kelima aturan tidak memisahkan.</div>
    <div class="blind">Label A/B diacak dan tidak menunjukkan pengendali mana pun. Jangan menebak asal segmen.</div>
  </aside>

  <main class="card">
    <div class="warnbox" id="nameWarn">Isi nama penilai di kanan atas sebelum mulai. Jawaban tersimpan otomatis di peramban ini.</div>
    <div style="display:flex;justify-content:space-between;align-items:baseline">
      <h2 style="margin:0;font-size:15px" id="pid">—</h2>
      <span class="pill" id="pidx"></span>
    </div>

    <table id="tbl">
      <thead><tr><th>Metrik</th><th class="armA">Segmen A</th><th class="armB">Segmen B</th></tr></thead>
      <tbody></tbody>
    </table>

    <div class="choices">
      <button data-c="A" id="bA">A lebih baik</button>
      <button data-c="TIE" id="bT">Seri</button>
      <button data-c="B" id="bB">B lebih baik</button>
    </div>

    <div class="grid2">
      <label><small>Aturan penentu</small>
        <select id="rule">
          <option value="">— pilih —</option>
          <option value="1">1 — Keselamatan biologis</option>
          <option value="2">2 — Kepatuhan PerMenLHK</option>
          <option value="3">3 — Dominasi Pareto</option>
          <option value="4">4 — Pertumbuhan biomassa</option>
          <option value="5">5 — Tekno-ekonomi</option>
        </select>
      </label>
      <label><small>Keyakinan</small>
        <select id="conf">
          <option value="">— pilih —</option>
          <option value="tinggi">Tinggi</option>
          <option value="sedang">Sedang</option>
          <option value="rendah">Rendah</option>
        </select>
      </label>
    </div>
    <label style="display:block;margin-top:12px"><small>Catatan (opsional)</small>
      <textarea id="notes" placeholder="Alasan singkat bila perlu"></textarea></label>

    <div class="nav">
      <button id="prev">&larr; Sebelumnya</button>
      <button id="next">Berikutnya &rarr;</button>
      <span class="sp"></span>
      <button id="jumpUn">Ke yang belum dinilai</button>
    </div>
  </main>
</div>

<script>
const PAIRS = __PAIRS__;
const METRICS = __METRICS__;
const KEY = "pome_rubric_eval_v1";

let state = JSON.parse(localStorage.getItem(KEY) || "{}");
let i = 0;

const $ = id => document.getElementById(id);
const fmt = (v, d) => v === null || v === undefined ? "—" :
  v.toLocaleString("id-ID", {minimumFractionDigits:d, maximumFractionDigits:d});

function save(){ localStorage.setItem(KEY, JSON.stringify(state)); }

function cur(){ return PAIRS[i]; }
function rec(){ const p = cur().pair_id; return state[p] || (state[p] = {}); }

function render(){
  const p = cur();
  $("pid").textContent = p.pair_id;
  $("pidx").textContent = `pasangan ${i+1} dari ${PAIRS.length}`;

  const tb = $("tbl").querySelector("tbody");
  tb.innerHTML = "";
  for (const m of METRICS){
    const [key, label, unit, dec, dir] = m;
    const a = p.A[key], b = p.B[key];
    let ca = "", cb = "";
    if (dir && a !== null && b !== null && a !== b){
      let aBetter;
      if (dir === "lower") aBetter = a < b;
      else if (dir === "higher") aBetter = a > b;
      else if (dir === "range"){
        const d = v => Math.max(0, 6.0 - v) + Math.max(0, v - 9.0);
        aBetter = d(a) < d(b);
        if (d(a) === d(b)) aBetter = null;
      }
      if (aBetter === true){ ca = "better"; cb = "worse"; }
      else if (aBetter === false){ cb = "better"; ca = "worse"; }
    }
    const vcls = key === "n_violations" ? v => (v > 0 ? ' class="viol"' : '') : () => '';
    tb.insertAdjacentHTML("beforeend",
      `<tr><td>${label}${unit ? ' <span class="pill">('+unit+')</span>' : ''}</td>`
      + `<td class="${ca}"><span${vcls(a)}>${fmt(a,dec)}</span></td>`
      + `<td class="${cb}"><span${vcls(b)}>${fmt(b,dec)}</span></td></tr>`);
  }

  const r = rec();
  for (const [id, val] of [["bA","A"],["bT","TIE"],["bB","B"]]){
    const el = $(id);
    el.classList.toggle("sel", r.choice === val);
    el.classList.toggle("tie", val === "TIE");
  }
  $("rule").value = r.rule || "";
  $("conf").value = r.conf || "";
  $("notes").value = r.notes || "";

  const done = PAIRS.filter(x => (state[x.pair_id]||{}).choice).length;
  $("pcount").textContent = `${done} / ${PAIRS.length}`;
  $("pbar").style.width = (100*done/PAIRS.length) + "%";
  $("nameWarn").style.display = $("rater").value.trim() ? "none" : "block";
}

function go(d){ i = Math.min(PAIRS.length-1, Math.max(0, i+d)); render(); }

document.querySelectorAll(".choices button").forEach(btn => {
  btn.onclick = () => {
    rec().choice = btn.dataset.c; save(); render();
    setTimeout(() => { if (i < PAIRS.length-1) go(1); }, 110);
  };
});
$("rule").onchange  = e => { rec().rule  = e.target.value; save(); };
$("conf").onchange  = e => { rec().conf  = e.target.value; save(); };
$("notes").oninput  = e => { rec().notes = e.target.value; save(); };
$("prev").onclick = () => go(-1);
$("next").onclick = () => go(1);
$("jumpUn").onclick = () => {
  const k = PAIRS.findIndex(x => !(state[x.pair_id]||{}).choice);
  if (k >= 0){ i = k; render(); } else alert("Semua pasangan sudah dinilai.");
};
$("rater").oninput = e => { localStorage.setItem(KEY+"_rater", e.target.value); render(); };
$("rater").value = localStorage.getItem(KEY+"_rater") || "";

$("btnReset").onclick = () => {
  if (confirm("Hapus semua jawaban pada peramban ini?")){
    state = {}; save(); render();
  }
};

$("btnExport").onclick = () => {
  const who = ($("rater").value.trim() || "anonim").replace(/[^A-Za-z0-9_-]/g, "_");
  const head = ["pair_id","human_choice","rule_applied","confidence","rater","notes"];
  const lines = [head.join(",")];
  for (const p of PAIRS){
    const r = state[p.pair_id] || {};
    const esc = s => '"' + String(s === undefined ? "" : s).replace(/"/g,'""') + '"';
    lines.push([p.pair_id, r.choice || "", r.rule || "", r.conf || "", who, esc(r.notes || "")].join(","));
  }
  const blob = new Blob([lines.join("\\n")], {type:"text/csv;charset=utf-8"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `rater_${who}.csv`;
  a.click();
};

document.addEventListener("keydown", e => {
  if (["INPUT","TEXTAREA","SELECT"].includes(e.target.tagName)) return;
  if (e.key === "a" || e.key === "A") $("bA").click();
  if (e.key === "b" || e.key === "B") $("bB").click();
  if (e.key === "s" || e.key === "S") $("bT").click();
  if (e.key === "ArrowLeft") go(-1);
  if (e.key === "ArrowRight") go(1);
});

render();
</script>
</body>
</html>
"""


def main():
    pairs = load_pairs()
    metrics_js = [[k, lab, u, d, dr] for k, lab, u, d, dr in METRICS]
    html = (HTML
            .replace("__PAIRS__", json.dumps(pairs, ensure_ascii=False))
            .replace("__METRICS__", json.dumps(metrics_js, ensure_ascii=False)))
    with open(HTML_OUT, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"wrote {HTML_OUT}  ({len(pairs)} pairs, {os.path.getsize(HTML_OUT)/1024:.0f} KB)")


if __name__ == "__main__":
    main()
