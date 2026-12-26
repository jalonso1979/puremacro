"""Render the synthetic HANK candidate experiment as a single offline HTML file."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd


def write_explorer(decisions: pd.DataFrame, output: Path) -> None:
    """Embed the supplied decisions without re-estimating or interpolating them."""
    keys = "sigma_e rho_e n_a n_e a_max horizon df scale scenario".split()
    cols = keys + "statistic critical_value pvalue statistic_lower statistic_upper radius decision".split()
    if "target_cap" in decisions.columns:
        cols.append("target_cap")
    data = decisions.loc[:, cols]
    if data.empty or data[keys].isna().any().any() or data.duplicated(keys).any():
        raise ValueError("Expected unique, complete HANK candidate keys")
    if not data["decision"].isin(["retain", "reject", "unresolved"]).all():
        raise ValueError("Unexpected HANK decision")
    # Strict JSON also handles failed evaluations. A missing number is
    # rendered as a dash, never as a zero statistic or a zero p-value.
    records = []
    for row in data.itertuples(index=False, name=None):
        records.append({
            k: str(v) if k in ("scenario", "decision")
            else float(v) if pd.notna(v) and math.isfinite(v) else None
            for k, v in zip(cols, row)
        })
    payload = json.dumps(records, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    html = _PAGE.replace("@@DATA@@", payload)
    Path(output).write_text(html, encoding="utf-8")


_PAGE = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light">
<title>PureMacro · HANK identification</title>
<style>
*{box-sizing:border-box}
:root{--ink:#182e31;--green:#006450;--rule:#cdd6d0;--quiet:#4c6264;--paper:#f6f6ef}
body{margin:0;color:var(--ink);background:var(--paper);font:15px/1.45 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1120px,94%);margin:auto;padding:20px 0 42px}
header,.brand,.legend,.counts,.readout,.choice{display:flex;align-items:center}
header,.readout,.choice{justify-content:space-between;gap:.6rem}
header{padding-bottom:13px;border-bottom:1px solid var(--ink)}
.brand{gap:9px;font-size:18px;font-weight:720;letter-spacing:-.04em}
.small,dt,label{font-size:12px;font-weight:650;letter-spacing:.02em;color:var(--quiet)}
.kicker{font-size:11px;letter-spacing:.13em;font-weight:750;text-transform:uppercase}
h1,h2,h3,p,dl,dd{margin:0}
h1{margin:22px 0 6px;font:normal clamp(32px,4vw,52px)/1.06 Georgia,serif;letter-spacing:-.038em}
.lede{color:var(--quiet);font-size:16px;max-width:85ch}
.controls{display:grid;grid-template-columns:1.9fr repeat(3,1fr) auto;gap:14px;align-items:end;margin-top:23px}
select,button{font:inherit;color:inherit;cursor:pointer}
select,#reset{display:block;border:1px solid #acbbb5;border-radius:6px;min-height:42px;background:white;padding:7px 11px;font-size:14px;color:var(--ink)}
select{width:100%;margin-top:5px}
select:disabled{opacity:1;color:#5b6c6d;background:#ebede8;cursor:default}
#reset{background:transparent;font-weight:600}
#reset:hover{background:white}
#hint{min-height:18px;font-size:12px;color:var(--quiet);margin:6px 0 18px}
.legend{gap:17px;flex-wrap:wrap;font-size:13px;margin:0 0 12px}
.legend span{display:inline-flex;gap:5px;align-items:center}
.legend b{display:inline-grid;place-items:center;width:20px;height:20px;border-radius:4px;font-size:14px}
.target{border:2px dotted currentColor}
.charts,.details{display:grid;grid-template-columns:1fr 1fr;gap:18px}
article{background:#fff;border:1px solid var(--rule);border-radius:12px;padding:clamp(12px,2vw,23px)}
article .kicker{color:var(--green)}
h2{font-size:21px;letter-spacing:-.035em;margin:3px 0 2px}
.grid{display:grid;grid-template-columns:45px repeat(7,minmax(0,1fr));gap:5px;text-align:center;align-items:center;margin:15px 0}
.tick{font-size:12px;color:var(--quiet);font-weight:600}
.cell{border:none;border-radius:6px;height:48px;position:relative;display:grid;place-items:center;font-weight:700;font-size:19px}
.retain{background:var(--green);color:white}
.reject{background:#e5ebe9;color:#536864}
.unresolved{background:#ffda92;color:#643700}
.cell[data-target="true"]:after{content:"";position:absolute;right:4px;top:4px;width:7px;height:7px;border-radius:50%;border:2px dotted currentColor}
.cell[aria-pressed="true"]{box-shadow:inset 0 0 0 2px #fff,0 0 0 2px var(--ink)}
.cell:hover{filter:brightness(.93)}
:focus-visible{outline:3px solid #a42857;outline-offset:3px;z-index:1}
.counts{justify-content:space-between;gap:7px;font-size:13px;color:var(--quiet)}
.counts strong{font-size:15px;color:var(--green)}
.readout{margin:19px 0 11px;flex-wrap:wrap}
.readout h3{font:normal 23px Georgia,serif;letter-spacing:-.023em}
#difference{font-size:14px;color:var(--quiet)}
.details section{padding:14px 17px;border-top:2px solid var(--ink);background:#edeFE9}
.choice{font-size:14px;font-weight:650;padding-bottom:10px}
.verdict{border-radius:4px;padding:3px 8px;font-size:13px}
dl{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px 12px}
dd{font-weight:560;font-size:16px;overflow-wrap:anywhere}
.wide{grid-column:span 2}
details{border-block:1px solid var(--rule);margin-top:22px;padding:14px 0}
summary{font-weight:650;cursor:pointer}
details p{max-width:94ch;margin-top:10px;font-size:14px}
footer{color:var(--quiet);font-size:12px;margin-top:12px}
@media(max-width:800px){
.charts{grid-template-columns:1fr;gap:10px}
.controls{grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}
#designLabel{grid-column:span 2}#reset{grid-column:3;grid-row:1}
.cell{height:40px}article{padding:14px}
.details{gap:10px}.details section{padding:11px}
dl{grid-template-columns:1fr 1fr}.choice{align-items:start;flex-direction:column}
.wide{grid-column:1/-1}dd{font-size:14px}
}
@media(max-width:520px){
main{width:94%;padding-top:12px}header .kicker{text-align:right;max-width:160px}
.legend{column-gap:11px;row-gap:5px;font-size:12px}
.grid{grid-template-columns:34px repeat(7,minmax(0,1fr));gap:4px;margin:10px 0}
.cell{height:36px;padding:0;font-size:16px}
.cell[data-target="true"]:after{top:2px;right:2px;width:4px;height:4px;border-width:1px}
.tick{font-size:11px}.counts,.counts strong{font-size:12px}
h2{font-size:18px}.lede{font-size:14px}
select,#reset{font-size:14px;padding:7px 5px}
dl{grid-template-columns:1fr;gap:6px}.choice{font-size:13px;gap:5px}
}
@media print{main{width:100%}*{print-color-adjust:exact}#reset{display:none}.charts,.details{break-inside:avoid}}
</style>
<main>
<header><div class="brand"><svg width="34" height="25" viewBox="0 0 34 25" aria-hidden="true">
<path d="M1 22V3M1 22H33" stroke="#77928a" fill="none"/>
<path d="M3 4Q9 4 13 11T32 18M3 11Q10 9 15 14T32 21" stroke="#006450" stroke-width="2" fill="none"/>
</svg>PureMacro</div><div class="kicker">One-asset HANK · Synthetic study</div></header>
<h1>Which economies fit the consumption response?</h1>
<p class="lede">Compare 21 combinations of skill dispersion and persistence. The second test adds one observation about how consumption varies across households.</p>
<div class="controls">
<label id="designLabel">Comparison<select id="design">
<option value="point">Point test · baseline</option><option value="half">Point test · half SD</option>
<option value="double">Point test · double SD</option><option value="sensitivity">Numerical sensitivity</option>
</select></label>
<label>Asset nodes<select id="assets"><option>120</option><option selected>240</option></select></label>
<label>Skill states<select id="skills"><option>7</option><option selected>11</option></select></label>
<label>Quarters<select id="horizon"><option>12</option><option>40</option><option selected>120</option></select></label>
<button id="reset" type="button">↺ Reset</button>
</div>
<p id="hint"></p>
<div class="legend">
<span><b class="retain">✓</b> Retain</span><span><b class="reject">×</b> Reject</span>
<span><b class="unresolved">?</b> Unresolved</span><span><b class="target">◌</b> Target inputs</span>
</div>
<div class="charts">
<article><div class="kicker">01 &nbsp; / &nbsp; 4 moments</div><h2>Aggregate consumption</h2>
<p class="small">Quarterly responses at 0, 1, 4 and 8</p>
<div class="grid" id="grid4" role="group" aria-label="Four aggregate moments"></div><div class="counts" id="counts4"></div></article>
<article><div class="kicker">02 &nbsp; / &nbsp; 5 moments</div><h2>With household dispersion</h2>
<p class="small">The four responses plus the SD of log consumption</p>
<div class="grid" id="grid5" role="group" aria-label="Four aggregate moments and household dispersion"></div><div class="counts" id="counts5"></div></article>
</div>
<div class="readout"><h3 id="selected"></h3><span id="difference"></span></div>
<div class="details" aria-live="polite" aria-atomic="true">
<section id="detail4"></section><section id="detail5"></section></div>
<details><summary>How to read these tests</summary>
<p><strong>Rows and columns.</strong> Rows give quarterly log-skill persistence ρₑ. Columns give the unconditional standard deviation σₑ. Select a cell or use the arrow keys to inspect the same economy in both tests. The dotted circle marks the inputs used to generate the target.</p>
<p><strong>Experiment.</strong> The baseline synthetic target uses σₑ = 0.50 and ρₑ = 0.966 on 500 asset nodes and 21 skill states over 240 quarters. Each candidate recalibrates the discount factor and labor disutility to keep assets at 5.6 and effective labor at 1. The candidate asset cap is 600. The baseline target uses the same cap. The quarterly monetary shock is −0.0025 × 0.61<sup>t</sup>. The exploratory comparisons change the number of skill states in the candidate grid, the target grid or both.</p>
<p><strong>Decisions.</strong> The point test compares the squared covariance-weighted distance S to a 5% chi-square cutoff with four or five degrees of freedom. Retain means the candidate passes this test. The fifth moment changes both the statistic and the cutoff. These are pointwise tests on the displayed candidates only. There is no interpolation between cells.</p>
<p><strong>Measurement.</strong> Baseline measurement SDs are 0.00004, 0.000035, 0.00002 and 0.00001 for consumption deviations from 1, and 0.015 for the household moment. Correlations between quarterly errors are 0.65 raised to their time separation. The household error is independent. Half and double SD change every measurement SD together. The displayed target is noiseless.</p>
<p><strong>Numerical sensitivity.</strong> The radius is the largest covariance-weighted distance to three separately coarsened solutions with 120 asset nodes, 7 skill states or 40 quarters. This assumption can show how a decision changes, but it cannot certify the remaining numerical error. Retain requires the entire statistic range to lie at or below the cutoff. Reject requires the entire range to exceed it. Ambiguous or failed evaluations remain unresolved.</p>
</details>
<footer>PureMacro · Offline comparison of precomputed model solutions · Synthetic targets and measurement assumptions</footer>
<noscript>Enable JavaScript to compare the precomputed decisions.</noscript>
</main>
<script id="records" type="application/json">@@DATA@@</script>
<script>
"use strict";
const byId = id => document.getElementById(id);
const data = JSON.parse(byId("records").textContent);
const sigma = ["0.35","0.40","0.45","0.50","0.55","0.60","0.65"];
const rho = ["0.980","0.966","0.940"];
const modes = {
  point: [1,"point","Select a cell to inspect both tests. Columns show log-skill SD (σₑ) and rows show persistence (ρₑ)."],
  half: [.5,"point","Half the measurement standard deviations. This comparison uses the main grid only."],
  double: [2,"point","Twice the measurement standard deviations. This comparison uses the main grid only."],
  sensitivity: [1,"sensitivity","The radius measures sensitivity to coarser solutions on the main grid. The remaining numerical error is unknown."]
};
for (const key of ["half","double"]) {
  const scale = modes[key][0];
  if (!data.some(r => r.scenario === "sensitivity" && r.scale === scale)) continue;
  const name = "sensitivity-" + key;
  modes[name] = [scale,"sensitivity",modes[key][2] + " The radius is a sensitivity assumption."];
  byId("design").add(new Option("Sensitivity · " + key + " SD", name));
}
for (const [skills, target] of [[21,21], [11,31], [21,31]]) {
  const name = "compare_" + skills + "_" + target;
  if (!data.some(r => r.scenario === name)) continue;
  const cap = data.find(r => r.scenario === name).target_cap;
  modes[name] = [1,name,"Exploratory point test · " + skills + " skill states for candidates and " +
    target + " for the target (cap " + cap + "). Baseline measurement errors."];
  byId("design").add(new Option("Explore · " + skills + " vs " + target + " states", name));
}
const labels = {retain:"Retain", reject:"Reject", unresolved:"Unresolved"};
const symbols = {retain:"✓", reject:"×", unresolved:"?"};
const controls = ["assets","skills","horizon"].map(byId);
const design = byId("design");
const main = ["240","11","120"];
let saved = main.slice(), selected = 10;

function format(x) {
  if (!Number.isFinite(x)) return "—";
  if (x === 0) return "0";
  return x < .001 || x >= 10000 ? x.toExponential(2) : x.toFixed(3);
}
function detail(df,d) {
  const range = Number.isFinite(d.statistic_lower) && Number.isFinite(d.statistic_upper) ?
    format(d.statistic_lower) + " – " + format(d.statistic_upper) : "—";
  let html = '<div class="choice"><strong>' + df + ' moments</strong><span class="verdict ' +
    d.decision + '">' + labels[d.decision] + '</span></div><dl>';
  const pvalue = d.pvalue !== null && d.pvalue < .001 ? "&lt; 0.001" : format(d.pvalue);
  const row = (name,value,wide=false) => '<div class="' + (wide ? "wide" : "") + '"><dt>' + name + '</dt><dd>' + value + '</dd></div>';
  html += row("Statistic S", format(d.statistic)) + row("5% cutoff", format(d.critical_value)) + row("Point p-value",pvalue);
  if (modes[design.value][1] === "sensitivity") html += row("Radius",format(d.radius)) + row("S range",range,true);
  byId("detail"+df).innerHTML = html + "</dl>";
}
function draw(focusDf) {
  const [scale, scenario, hint] = modes[design.value];
  const [assets, skills, quarters] = controls.map(s => Number(s.value));
  byId("hint").textContent = hint;
  const rows = data.filter(r => r.n_a === assets && r.n_e === skills && r.horizon === quarters &&
    r.a_max === 600 && r.scale === scale && r.scenario === scenario);
  const outcomes = [];
  for (const df of [4,5]) {
    const grid = byId("grid"+df);
    const axis = label => '<span aria-hidden="true" class="tick">' + label + '</span>';
    grid.innerHTML = axis("ρₑ / σₑ") + sigma.map(s => axis(s.slice(1))).join("");
    const counts = {retain:0,reject:0,unresolved:0};
    const decisions = [];
    rho.forEach((p,y) => {
      grid.insertAdjacentHTML("beforeend",axis(p.slice(1)));
      sigma.forEach((s,x) => {
        const idx = y*7+x;
        const d = rows.find(r => r.df===df && r.sigma_e.toFixed(2)===s && r.rho_e.toFixed(3)===p)
          || {decision:"unresolved", pvalue:null};
        const cell = document.createElement("button");
        cell.className = "cell " + d.decision;
        cell.type = "button";
        cell.dataset.sigma = s;
        cell.dataset.rho = p;
        cell.dataset.decision = d.decision;
        cell.dataset.target = String(idx===10);
        cell.tabIndex = idx===selected ? 0 : -1;
        cell.setAttribute("aria-pressed",String(idx===selected));
        cell.title = "σₑ " + s + ", ρₑ " + p + " · " + labels[d.decision] + " · S " + format(d.statistic);
        cell.setAttribute("aria-label",cell.title + (idx===10 ? ", target inputs" : ""));
        cell.textContent = symbols[d.decision];
        cell.onclick = () => {selected=idx; draw(df);};
        cell.onkeydown = event => {
          const next = {ArrowLeft:x>0?idx-1:idx,ArrowRight:x<6?idx+1:idx,
                        ArrowUp:y>0?idx-7:idx,ArrowDown:y<2?idx+7:idx};
          if (!Object.hasOwn(next,event.key)) return;
          event.preventDefault();
          selected=next[event.key];
          draw(df);
        };
        grid.append(cell);
        counts[d.decision]++;
        decisions.push(d.decision);
        if (idx===selected) detail(df,d);
      });
    });
    outcomes.push(decisions);
    byId("counts"+df).innerHTML = "<strong>"+counts.retain+" retained</strong><span>"+counts.reject+
      " rejected</span><span>"+counts.unresolved+" unresolved</span>";
  }
  const changed = outcomes[0].filter((d,i) => d !== outcomes[1][i]).length;
  byId("difference").textContent = "Adding dispersion changes " + changed + " of 21 decisions.";
  byId("selected").textContent = "σₑ = " + sigma[selected%7] + "   ·   ρₑ = " + rho[Math.floor(selected/7)];
  if (focusDf) byId("grid"+focusDf).querySelector('[aria-pressed="true"]').focus({preventScroll:true});
}
function update() {
  byId("skills").querySelector('option[value="21"]')?.remove();
  const locked = design.value !== "point";
  controls.forEach((s,i) => {
    s.disabled = locked;
    s.value = (locked ? main : saved)[i];
  });
  if (design.value.startsWith("compare_21")) {
    byId("skills").add(new Option("21", "21"));
    byId("skills").value = "21";
  }
  draw();
}
design.onchange = update;
controls.forEach(s => s.onchange = () => {saved=controls.map(c=>c.value); draw();});
byId("reset").onclick = () => {design.value="point"; saved=main.slice(); selected=10; update();};
update();
</script>
</html>
"""
