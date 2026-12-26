#!/usr/bin/env python3
"""
Generator Paket Validasi Pakar Manusia (150 Pasangan Blind, Menjawab Komentar #48)
=================================================================================
Menghasilkan:
  1. human_eval_150_pairs.csv  : Tabel penilaian blind (tanpa kunci jawaban)
  2. oracle_key_150_pairs.json : Kunci jawaban rubrik sintetis (disimpan terpisah)
  3. human_eval_tool.html      : Antarmuka web lokal interaktif (buka di browser, klik A/B, ekspor CSV)
"""

import csv
import json
import os
import sys
import numpy as np

CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE_DIR)

from paper_experiments.multimodal_reward_suite import (
    generate_multimodal_preference_trajectories,
    build_multimodal_preference_pairs,
)
from environment.reward_rig import compute_action_cost


def _summarize_seg(s10: np.ndarray, acts: np.ndarray):
    # s10 cols: [0:cod, 1:bod, 2:toc, 3:tss, 4:ph, 5:do, 6:tds, 7:nh3, 8:temp, 9:biomass]
    # acts cols: [0:aer_h, 1:nahco3_g, 2:inoc_ml, 3:mol_ml, 4:light_lux]
    cod_start = float(s10[0, 0])
    cod_end = float(s10[-1, 0])
    cod_drop_pct = 100.0 * (cod_start - cod_end) / max(1.0, cod_start)
    ph_min = float(np.min(s10[:, 4]))
    ph_max = float(np.max(s10[:, 4]))
    ph_end = float(s10[-1, 4])
    do_mean = float(np.mean(s10[:, 5]))
    do_min = float(np.min(s10[:, 5]))
    viols = ((s10[:, 4] < 6.0) | (s10[:, 4] > 9.0) | (s10[:, 5] < 0.5) | (s10[:, 8] < 20.0) | (s10[:, 8] > 40.0))
    n_viol = int(np.sum(viols))
    total_cost = float(sum(compute_action_cost(acts[i]) for i in range(len(acts))))
    aer_mean = float(np.mean(acts[:, 0]))
    bic_sum = float(np.sum(acts[:, 1]))
    lux_mean = float(np.mean(acts[:, 4]))
    return {
        "n_steps": int(len(s10)),
        "duration_days": round(len(s10) * 0.25, 2),
        "cod_start": round(cod_start, 1),
        "cod_end": round(cod_end, 1),
        "cod_drop_pct": round(cod_drop_pct, 1),
        "ph_min": round(ph_min, 2),
        "ph_max": round(ph_max, 2),
        "ph_end": round(ph_end, 2),
        "do_min": round(do_min, 2),
        "do_mean": round(do_mean, 2),
        "n_violations": n_viol,
        "total_cost_idr": round(total_cost, 0),
        "aer_mean_h": round(aer_mean, 2),
        "nahco3_sum_g": round(bic_sum, 2),
        "light_mean_lux": round(lux_mean, 0),
    }


def _build_html_tool(pairs_public):
    pairs_json = json.dumps(pairs_public, ensure_ascii=False)
    return f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Validasi Pakar Manusia — POME Safe RLHF (150 Pasangan Blind)</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #f4f6f9; color: #1e293b; margin: 0; padding: 20px; }}
  .wrap {{ max-width: 980px; margin: 0 auto; }}
  .header {{ background: #1e3a5f; color: #fff; padding: 18px 24px; border-radius: 12px; margin-bottom: 16px; }}
  .header h1 {{ margin: 0 0 6px; font-size: 20px; }}
  .header p {{ margin: 0; font-size: 13px; opacity: 0.92; }}
  .bar {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; background: #fff; padding: 12px 16px; border-radius: 10px; box-shadow: 0 1px 3px rgba(0,0,0,.08); margin-bottom: 16px; flex-wrap: wrap; }}
  .progress-bg {{ flex: 1; min-width: 180px; height: 10px; background: #e2e8f0; border-radius: 99px; overflow: hidden; }}
  .progress-fill {{ height: 100%; background: #0f766e; transition: width .2s; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  @media (max-width: 720px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  .card {{ background: #fff; border: 2px solid #cbd5e1; border-radius: 12px; padding: 18px; cursor: pointer; transition: all .15s; }}
  .card:hover {{ border-color: #2563eb; transform: translateY(-1px); }}
  .card.selected {{ border-color: #0f766e; background: #f0fdfa; box-shadow: 0 0 0 3px rgba(15,118,110,.15); }}
  .card h2 {{ margin: 0 0 12px; font-size: 17px; display: flex; justify-content: space-between; }}
  .badge {{ font-size: 12px; padding: 3px 8px; border-radius: 99px; background: #e2e8f0; color: #334155; }}
  .badge.ok {{ background: #dcfce7; color: #166534; }}
  .badge.bad {{ background: #fee2e2; color: #991b1b; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
  td {{ padding: 6px 4px; border-bottom: 1px solid #f1f5f9; }}
  td:last-child {{ text-align: right; font-weight: 600; }}
  .controls {{ display: flex; justify-content: space-between; align-items: center; margin-top: 16px; gap: 10px; flex-wrap: wrap; }}
  button {{ padding: 10px 16px; border: none; border-radius: 8px; font-weight: 600; cursor: pointer; font-size: 14px; }}
  .btn-nav {{ background: #e2e8f0; color: #1e293b; }}
  .btn-a {{ background: #1d4ed8; color: #fff; }}
  .btn-b {{ background: #0f766e; color: #fff; }}
  .btn-exp {{ background: #16a34a; color: #fff; }}
  input[type=text] {{ padding: 8px 10px; border: 1px solid #cbd5e1; border-radius: 8px; font-size: 13px; }}
  .guide {{ background: #fffbeb; border: 1px solid #fde68a; padding: 10px 14px; border-radius: 10px; font-size: 13px; margin-bottom: 14px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <h1>Validasi Pakar Manusia — POME Safe RLHF (150 Pasangan Blind)</h1>
    <p>Pilih segmen operasi bioreaktor yang lebih baik (Opsi A atau Opsi B). Kunci jawaban otomatis disembunyikan agar penilaian objektif.</p>
  </div>
  <div class="guide">
    <strong>Panduan Singkat:</strong> Utamakan (1) <strong>Keamanan biologis & pH aman [6,0–9,0]</strong> (0 pelanggaran lebih baik), (2) <strong>Penurunan COD lebih baik / menuju &le; 350 mg/L</strong>, dan (3) <strong>Biaya bahan & listrik lebih hemat</strong>. Pintasan keyboard: tekan <code>A</code>, <code>B</code>, <code>&larr;</code>, <code>&rarr;</code>.
  </div>
  <div class="bar">
    <div>Nama Penilai: <input type="text" id="rater" placeholder="mis. Irfan / Nama Anda" /></div>
    <div id="statusText">Pasangan 1 / 150 (Terisi: 0)</div>
    <div class="progress-bg"><div class="progress-fill" id="prog" style="width:0%"></div></div>
    <button class="btn-exp" onclick="exportCSV()">Download Jawaban CSV</button>
  </div>
  <div class="grid">
    <div class="card" id="cardA" onclick="choose('A')"></div>
    <div class="card" id="cardB" onclick="choose('B')"></div>
  </div>
  <div class="controls">
    <div>
      <button class="btn-nav" onclick="go(-1)">&larr; Sebelumnya</button>
      <button class="btn-nav" onclick="go(1)">Berikutnya &rarr;</button>
      <button class="btn-nav" onclick="jumpUnanswered()">Ke Belum Diisi</button>
    </div>
    <div>
      <button class="btn-a" onclick="choose('A')">Pilih Opsi A (A)</button>
      <button class="btn-b" onclick="choose('B')">Pilih Opsi B (B)</button>
    </div>
  </div>
</div>
<script>
const PAIRS = {pairs_json};
const STORE_KEY = "pome_human_eval_v1";
let answers = JSON.parse(localStorage.getItem(STORE_KEY) || "{{}}");
let idx = 0;

function renderCard(el, label, s, chosen) {{
  const violBadge = s.n_violations === 0
    ? '<span class="badge ok">0 Pelanggaran</span>'
    : `<span class="badge bad">${{s.n_violations}} Pelanggaran</span>`;
  const phSafe = (s.ph_min >= 6.0 && s.ph_max <= 9.0) ? 'color:#166534' : 'color:#991b1b';
  el.className = 'card' + (chosen ? ' selected' : '');
  el.innerHTML = `
    <h2><span>Opsi ${{label}} (${{s.n_steps}} langkah / ${{s.duration_days}} hari)</span>${{violBadge}}</h2>
    <table>
      <tr><td>COD Awal &rarr; Akhir</td><td>${{s.cod_start}} &rarr; ${{s.cod_end}} mg/L (-${{s.cod_drop_pct}}%)</td></tr>
      <tr><td>Rentang pH (Aman 6,0–9,0)</td><td style="${{phSafe}}">${{s.ph_min}} – ${{s.ph_max}} (akhir ${{s.ph_end}})</td></tr>
      <tr><td>Oksigen Terlarut (DO Min / Rata2)</td><td>${{s.do_min}} / ${{s.do_mean}} mg/L</td></tr>
      <tr><td>Total Biaya Operasi (Listrik+Kimia)</td><td>Rp ${{s.total_cost_idr.toLocaleString('id-ID')}}</td></tr>
      <tr><td>Rata-rata Aerasi (T1)</td><td>${{s.aer_mean_h}} jam/step</td></tr>
      <tr><td>Rata-rata Lampu LED (T2)</td><td>${{s.light_mean_lux}} lux</td></tr>
      <tr><td>Total Buffer NaHCO3 (T4)</td><td>${{s.nahco3_sum_g}} g</td></tr>
    </table>`;
}}

function render() {{
  const p = PAIRS[idx];
  const cur = answers[p.pair_id] || "";
  renderCard(document.getElementById("cardA"), "A", p.A, cur === "A");
  renderCard(document.getElementById("cardB"), "B", p.B, cur === "B");
  const done = Object.keys(answers).length;
  document.getElementById("statusText").textContent = `Pasangan ${{idx+1}} / ${{PAIRS.length}} (Terisi: ${{done}}/${{PAIRS.length}})`;
  document.getElementById("prog").style.width = `${{(100*done/PAIRS.length).toFixed(1)}}%`;
}}

function choose(opt) {{
  answers[PAIRS[idx].pair_id] = opt;
  localStorage.setItem(STORE_KEY, JSON.stringify(answers));
  render();
  if (idx < PAIRS.length - 1) {{ setTimeout(() => {{ idx++; render(); }}, 150); }}
}}

function go(d) {{ idx = Math.max(0, Math.min(PAIRS.length - 1, idx + d)); render(); }}
function jumpUnanswered() {{
  const i = PAIRS.findIndex(p => !answers[p.pair_id]);
  if (i >= 0) {{ idx = i; render(); }}
}}

function exportCSV() {{
  const rater = (document.getElementById("rater").value || "rater1").trim().replace(/\\s+/g, "_");
  const lines = ["pair_id,rater,human_choice"];
  for (const p of PAIRS) {{
    lines.push(`${{p.pair_id}},${{rater}},${{answers[p.pair_id] || ""}}`);
  }}
  const blob = new Blob([lines.join("\\n")], {{ type: "text/csv;charset=utf-8;" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `human_eval_answers_${{rater}}.csv`;
  a.click();
}}

document.addEventListener("keydown", e => {{
  if (document.activeElement.tagName === "INPUT") return;
  if (e.key === "a" || e.key === "A") choose("A");
  else if (e.key === "b" || e.key === "B") choose("B");
  else if (e.key === "ArrowLeft") go(-1);
  else if (e.key === "ArrowRight") go(1);
}});
render();
</script>
</body>
</html>"""


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("[HumanEval] Generating 72 balanced bioreactor trajectories & 150 blind preference pairs...")
    trajs = generate_multimodal_preference_trajectories(num_runs=72, seed=2026)
    pairs = build_multimodal_preference_pairs(trajs, num_pairs=150, segment_length="comb", label_noise_rate=0.0, seed=2026)

    rng = np.random.default_rng(2026)
    csv_rows = []
    oracle_key = {}
    html_pairs = []

    for idx, p in enumerate(pairs, start=1):
        pid = f"PAIR-{idx:03d}"
        s1 = _summarize_seg(p["s1_10"], p["a1"])
        s2 = _summarize_seg(p["s2_10"], p["a2"])
        # Oracle label: 0 means seg1 preferred, 1 means seg2 preferred
        orig_pref = int(p["pref"])

        # Randomize presentation order A vs B to eliminate position bias
        flip = bool(rng.random() < 0.5)
        if flip:
            opt_a, opt_b = s2, s1
            oracle_choice = "B" if orig_pref == 0 else "A"
        else:
            opt_a, opt_b = s1, s2
            oracle_choice = "A" if orig_pref == 0 else "B"

        # Determine dominant rubric reason for post-hoc breakdown
        if opt_a["n_violations"] != opt_b["n_violations"]:
            rule_cat = "Safety_First"
        elif (opt_a["cod_end"] <= 350.0) != (opt_b["cod_end"] <= 350.0):
            rule_cat = "Compliance_Milestone"
        else:
            rule_cat = "Efficiency_Pareto"

        oracle_key[pid] = {
            "oracle_choice": oracle_choice,
            "rule_category": rule_cat,
            "flipped": flip,
        }
        html_pairs.append({"pair_id": pid, "A": opt_a, "B": opt_b})

        row = {"pair_id": pid}
        for pref_k, d in [("A", opt_a), ("B", opt_b)]:
            for k, v in d.items():
                row[f"{pref_k}_{k}"] = v
        row["human_choice"] = ""
        row["notes"] = ""
        csv_rows.append(row)

    csv_path = os.path.join(OUT_DIR, "human_eval_150_pairs.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    key_path = os.path.join(OUT_DIR, "oracle_key_150_pairs.json")
    with open(key_path, "w", encoding="utf-8") as f:
        json.dump(oracle_key, f, indent=2)

    html_path = os.path.join(OUT_DIR, "human_eval_tool.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(_build_html_tool(html_pairs))

    cats = {}
    for v in oracle_key.values():
        cats[v["rule_category"]] = cats.get(v["rule_category"], 0) + 1
    print(f"[HumanEval] DONE! Category balance: {cats}")
    print(f"  - Blind CSV : {csv_path}")
    print(f"  - Web Tool  : {html_path}")
    print(f"  - Oracle Key: {key_path}")


if __name__ == "__main__":
    main()
