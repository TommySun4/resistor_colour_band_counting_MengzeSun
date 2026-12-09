#!/usr/bin/env python3
"""Run Main, V2, V3 on the same local images and create ONE standalone HTML.

Put this file in the project root and run:
    python build_resistor_comparison.py
    python build_resistor_comparison.py --limit 3
    python build_resistor_comparison.py --v3-mode baseline --v3-rotation off

Generated final file: outputs/resistor_comparison.html
All intermediate model output files are temporary and are automatically deleted.
"""
from __future__ import annotations

import argparse
import base64
import csv
import html
import json
import mimetypes
import os
import subprocess
import sys
import tempfile
import time
import traceback
import webbrowser
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VERSIONS = {"main": "src.main", "v2": "src.v2_main", "v3": "src.v3_main"}
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def image_data(path: Path | None) -> str | None:
    if not path or not path.is_file():
        return None
    kind = mimetypes.guess_type(str(path))[0] or "image/jpeg"
    if kind not in {"image/jpeg", "image/png", "image/webp", "image/bmp"}:
        kind = "image/jpeg"
    return f"data:{kind};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    obj = json.loads(path.read_text(encoding="utf-8"))
    return obj if isinstance(obj, dict) else {}


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def count_as_int(x):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None


def report_from_files(out: Path, seconds: float, code: int, terminal: str) -> dict:
    res = {
        "ok": code == 0,
        "error": "" if code == 0 else terminal[-5500:],
        "runtime_seconds": round(seconds, 3),
        "count": None,
        "bands": None,
        "values": {},
        "colours": {},
        "resistors": [],
        "candidates": [],
        "methods": [],
        "overlay": None,
        "log_tail": terminal[-2500:],
    }
    if code != 0:
        return res
    try:
        data = read_json(out / "results.json")
        csv_rows = read_csv(out / "per_resistor.csv")
        res["count"] = count_as_int(data.get("total_resistors", data.get("resistor_count")))
        res["bands"] = count_as_int(data.get("total_bands", data.get("band_count")))
        res["colours"] = data.get("colour_counts") or {}
        res["values"] = data.get("value_counts") or {}
        if not isinstance(res["colours"], dict):
            res["colours"] = {}
        if not isinstance(res["values"], dict):
            res["values"] = {}
        rows = []
        for item in data.get("resistors", []):
            if not isinstance(item, dict):
                continue
            decoded = item.get("decoded") or {}
            decoded_detail = decoded.get("decoded") if isinstance(decoded, dict) else None
            decoded_detail = decoded_detail if isinstance(decoded_detail, dict) else {}
            bands = item.get("bands") or []
            colours = [str(b.get("colour", b.get("class_name", "?"))) for b in bands if isinstance(b, dict)]
            rows.append({
                "id": item.get("id", ""),
                "value_class": item.get("value_class", ""),
                "confidence": item.get("value_confidence", ""),
                "band_count": item.get("band_count", len(bands)),
                "colours": ", ".join(colours),
                "decoded_ohms": decoded_detail.get("ohms", ""),
                "tolerance": decoded_detail.get("tolerance_percent", ""),
                "agreement": item.get("value_consistency", item.get("value_agreement", item.get("value_agrees", ""))),
                "method": item.get("selected_method", ""),
            })
        if not rows and csv_rows:
            for item in csv_rows:
                rows.append({
                    "id": item.get("id", item.get("resistor_id", "")),
                    "value_class": item.get("value_class", item.get("value", "")),
                    "confidence": item.get("value_confidence", item.get("confidence", "")),
                    "band_count": item.get("band_count", ""),
                    "colours": item.get("colours", item.get("band_order", "")),
                    "decoded_ohms": item.get("decoded_ohms", ""),
                    "tolerance": item.get("tolerance_percent", ""),
                    "agreement": item.get("value_consistency", item.get("value_agreement", item.get("value_agrees", ""))),
                    "method": item.get("selected_method", ""),
                })
        res["resistors"] = rows
        if res["count"] is None:
            res["count"] = len(rows)
        if res["bands"] is None:
            res["bands"] = sum((count_as_int(x.get("band_count")) or 0) for x in rows)
        if not res["values"]:
            res["values"] = dict(Counter(str(x["value_class"]) for x in rows if x["value_class"]))
        if not res["colours"]:
            colour_count = Counter()
            for row in rows:
                for colour in str(row.get("colours") or "").split(","):
                    if colour.strip():
                        colour_count[colour.strip()] += 1
            res["colours"] = dict(colour_count)
        res["candidates"] = read_csv(out / "candidate_comparison.csv")
        res["methods"] = read_csv(out / "method_selection.csv")
        res["overlay"] = image_data(out / "final_detection.jpg")
        if not (out / "results.json").exists() or not res["overlay"]:
            res["ok"] = False
            res["error"] = "Exit code 0, but expected results.json or final_detection.jpg was not generated."
    except Exception as ex:
        res["ok"] = False
        res["error"] = "Unable to parse output: " + str(ex)
    return res


def find_images(folder: Path, recursive: bool) -> list[Path]:
    seq = folder.rglob("*") if recursive else folder.iterdir()
    return sorted((p for p in seq if p.is_file() and p.suffix.lower() in EXTENSIONS), key=lambda p: str(p).lower())


def run_all(args) -> dict:
    image_folder = (ROOT / args.images).resolve()
    model1 = (ROOT / args.resistor_model).resolve()
    model2 = (ROOT / args.band_model).resolve()
    if not image_folder.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_folder}")
    for model in (model1, model2):
        if not model.is_file():
            raise FileNotFoundError(f"Model not found: {model}")
    for ver, module in VERSIONS.items():
        script = ROOT / "src" / (module.rsplit(".", 1)[-1] + ".py")
        if not script.is_file():
            raise FileNotFoundError(f"Missing {ver} entry point: {script}")
    files = find_images(image_folder, recursive=not args.no_recursive)
    if args.limit:
        files = files[:args.limit]
    if not files:
        raise RuntimeError("No supported image files in: " + str(image_folder))

    collected = []
    with tempfile.TemporaryDirectory(prefix="resistor_three_versions_") as temporary:
        scratch = Path(temporary)
        for index, path in enumerate(files, 1):
            relative = path.relative_to(image_folder).as_posix()
            print(f"\n[{index}/{len(files)}] {relative}", flush=True)
            row = {"name": relative, "original": image_data(path), "versions": {}}
            for version, module in VERSIONS.items():
                out = scratch / f"image_{index:05d}" / version
                out.mkdir(parents=True, exist_ok=True)
                cmd = [sys.executable, "-m", module, "--image", str(path),
                       "--resistor-model", str(model1), "--band-model", str(model2),
                       "--output", str(out)]
                if args.device:
                    cmd.extend(["--device", args.device])
                if version == "v3":
                    cmd.extend(["--mode", args.v3_mode, "--rotation", args.v3_rotation])
                    if args.v3_no_global:
                        cmd.append("--no-global")
                started = time.perf_counter()
                try:
                    process = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                                             timeout=args.timeout, check=False)
                    elapsed = time.perf_counter() - started
                    code = process.returncode
                    terminal = (process.stdout or "") + "\n" + (process.stderr or "")
                    version_result = report_from_files(out, elapsed, code, terminal)
                except subprocess.TimeoutExpired:
                    elapsed = time.perf_counter() - started
                    version_result = report_from_files(out, elapsed, 124, "Timed out")
                version_result["command"] = " ".join(cmd[:3] + ["--image", relative, "--output", "<temporary>"])
                row["versions"][version] = version_result
                print(f"  {version.upper():4s} | {'OK' if version_result['ok'] else 'FAILED':6s} | "
                      f"R={version_result['count']} B={version_result['bands']} | {elapsed:.1f}s", flush=True)
            collected.append(row)

    summary = {}
    for version in VERSIONS:
        results = [r["versions"][version] for r in collected]
        good = [r for r in results if r["ok"]]
        summary[version] = {
            "success": len(good),
            "failed": len(results) - len(good),
            "resistors": sum(x["count"] or 0 for x in good),
            "bands": sum(x["bands"] or 0 for x in good),
            "runtime_seconds": round(sum(x["runtime_seconds"] for x in results), 3),
            "colours": dict(sum((Counter(x["colours"]) for x in good), Counter())),
            "values": dict(sum((Counter(x["values"]) for x in good), Counter())),
        }
    return {"generated_at": datetime.now().isoformat(timespec="seconds"),
            "image_root": str(image_folder), "image_count": len(files),
            "settings": {"v3_mode": args.v3_mode, "v3_rotation": args.v3_rotation,
                         "v3_include_global": not args.v3_no_global,
                         "note": "Version-specific defaults are intentionally preserved. Wall time includes model loading."},
            "summary": summary, "images": collected}


HTML_TEMPLATE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Resistor Detection · Main vs V2 vs V3</title>
<style>
[hidden]{display:none!important}*{box-sizing:border-box}body{margin:0;background:#f1f5f4;color:#132825;font:15px system-ui,-apple-system,Segoe UI,sans-serif}main{max-width:1580px;margin:auto;padding:30px 22px}h1,h2,h3,p{margin:0 0 12px}h1{font-size:clamp(26px,4vw,42px)}p{color:#436059;line-height:1.55}.small{font-size:12px;color:#5e746e}.stats,.charts,.views{display:grid;gap:13px}.stats{grid-template-columns:repeat(6,minmax(0,1fr));margin:20px 0}.charts{grid-template-columns:repeat(2,minmax(0,1fr));margin:0 0 20px}.views{grid-template-columns:repeat(4,minmax(0,1fr));margin:14px 0}.panel,.stat,.card{background:#fff;border:1px solid #d4e1dd;border-radius:14px;padding:16px}.stat strong{display:block;font-size:25px;color:#006a55}.stat span{font-size:12px;color:#476961}.bar{display:grid;grid-template-columns:85px 1fr 45px;align-items:center;gap:8px;margin:6px 0}meter{width:100%;height:15px;accent-color:#007f64}input,select,button{font:inherit;padding:9px;border:1px solid #a8bbb6;border-radius:7px;background:white;color:inherit}button{cursor:pointer}button:disabled{opacity:.4;cursor:default}.controls{display:flex;flex-wrap:wrap;gap:9px;margin-bottom:12px}#chooser{width:100%;margin-bottom:12px}figure{margin:0}figcaption{font-weight:650;margin:0 0 8px}figure img{display:block;width:100%;max-height:460px;aspect-ratio:1;object-fit:contain;background:#e9efed;border-radius:8px}.placeholder{display:grid;place-items:center;height:220px;background:#f4f7f6;border-radius:8px;color:#6c807a}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;margin:10px 0 0}th,td{text-align:left;padding:9px;border-bottom:1px solid #d3e0dd;white-space:nowrap}th{color:#38574e;background:#f4f8f6}.version-data{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-top:14px}.pill{display:inline-block;border-radius:18px;padding:4px 9px;background:#e3f3ee;color:#08735d;font-weight:650;font-size:12px}.bad{background:#fee8e8;color:#a63232}.kpis{display:flex;gap:12px;flex-wrap:wrap;margin:8px 0 12px}.kpis span{background:#f1f6f4;border-radius:6px;padding:7px 10px}.err{color:#a63232;white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}details{margin-top:9px}summary{font-weight:650;cursor:pointer}#name{overflow-wrap:anywhere}.footer{margin-top:18px;color:#54736a;font-size:12px}.box{padding:10px;border:1px solid #d3e0dd;border-radius:9px;margin-top:12px}#status{font-weight:550} @media(max-width:1050px){.stats{grid-template-columns:repeat(3,1fr)}.views{grid-template-columns:repeat(2,1fr)}.version-data{grid-template-columns:1fr}}@media(max-width:600px){.stats,.charts,.views{grid-template-columns:1fr}}
</style></head><body><main>
<header><h1>Resistor Colour Band Detection</h1><p>Main vs V2 vs V3 · Same input images · Standalone experiment report</p><p class="small" id="meta"></p></header>
<section id="stats" class="stats"></section>
<section class="panel" style="margin-bottom:18px"><h2>Overall comparison across all images</h2><div class="scroll"><table id="overall"><thead><tr><th>Metric</th><th>Main</th><th>V2</th><th>V3</th></tr></thead><tbody></tbody></table></div><p class="small">All counts are predictions, not ground-truth accuracy. Wall time includes interpreter startup, model loading and pipeline processing; comparisons are not pure inference latency.</p></section>
<section id="charts" class="charts"></section>
<section class="panel"><h2>Image Explorer</h2><div class="controls"><input id="query" type="search" placeholder="Search image filename"><select id="filter"><option value="all">All images</option><option value="different">Versions disagree on counts</option><option value="empty">A version detected no resistor</option><option value="mismatch">Resistance mismatch</option><option value="error">Processing error</option></select><button id="prev">Previous</button><button id="next">Next</button></div><select id="chooser"></select><p id="status" role="status"></p><h3 id="name"></h3><section id="views" class="views"></section><section id="versionData" class="version-data"></section><div class="box"><h3>Per-image version comparison</h3><div class="scroll"><table id="perImage"><thead><tr><th>Metric</th><th>Main</th><th>V2</th><th>V3</th></tr></thead><tbody></tbody></table></div></div></section>
<div class="footer">Generated by build_resistor_comparison.py · Three independent pipeline executions per image · No external images or CSS required.</div></main>
<script id="report-data" type="application/json">__REPORT_JSON__</script>
<script>
'use strict';
const report=JSON.parse(document.getElementById('report-data').textContent);
const $=id=>document.getElementById(id);
const versions=['main','v2','v3'];
const label={main:'Main',v2:'V2',v3:'V3'};
const fmt=(v)=>v===null||v===undefined||v===''?'—':String(v);
const node=(tag,text,cls)=>{const x=document.createElement(tag);if(text!==undefined)x.textContent=String(text);if(cls)x.className=cls;return x;};
function addCell(row,kind,value){row.appendChild(node(kind,fmt(value)));}
function tableRow(parent,title,values){const tr=node('tr');addCell(tr,'td',title);values.forEach(v=>addCell(tr,'td',v));parent.appendChild(tr);}
function sumCounts(name){return versions.map(v=>report.summary[v][name]);}
$('meta').textContent=`${report.image_count} input images · ${report.generated_at} · V3 ${report.settings.v3_mode} · rotation ${report.settings.v3_rotation} · global candidate ${report.settings.v3_include_global?'on':'off'}`;
const stats=[['Images',report.image_count],['Main resistors',report.summary.main.resistors],['V2 resistors',report.summary.v2.resistors],['V3 resistors',report.summary.v3.resistors],['V3 bands',report.summary.v3.bands],['V3 failures',report.summary.v3.failed]];
for(const [name,value] of stats){const d=node('div',undefined,'stat');d.append(node('strong',value),node('span',name));$('stats').append(d)}
const overall=$('overall').tBodies[0];
for(const [labelName,key] of [['Processed successfully','success'],['Errors','failed'],['Detected resistors','resistors'],['Detected bands','bands'],['Wall time (seconds)','runtime_seconds']])tableRow(overall,labelName,sumCounts(key));
function chart(title,field,version){const d=node('div',undefined,'panel');d.append(node('h2',title));const counts=report.summary[version][field]||{};const pairs=Object.entries(counts).sort((a,b)=>Number(b[1])-Number(a[1]));const max=Math.max(1,...pairs.map(x=>Number(x[1])||0));for(const [k,v] of pairs){const row=node('div',undefined,'bar');row.append(node('span',k));const m=node('meter');m.min=0;m.max=max;m.value=Number(v)||0;row.append(m,node('span',v));d.append(row)}if(!pairs.length)d.append(node('p','No predictions reported'));$('charts').append(d)}
chart('Main · predicted resistance classes','values','main');chart('V3 · detected band colours','colours','v3');
let shown=[];
function differs(row){const good=versions.map(v=>row.versions[v]).filter(x=>x.ok);return new Set(good.map(r=>`${r.count}|${r.bands}`)).size>1}
function matches(row,filter){const rr=versions.map(v=>row.versions[v]);if(filter==='different')return differs(row);if(filter==='empty')return rr.some(r=>r.ok&&r.count===0);if(filter==='error')return rr.some(r=>!r.ok);if(filter==='mismatch')return rr.some(r=>r.resistors.some(t=>String(t.agreement).toLowerCase()==='mismatch'));return true}
function filterImages(){const q=$('query').value.trim().toLowerCase();shown=report.images.filter(r=>r.name.toLowerCase().includes(q)&&matches(r,$('filter').value));$('chooser').replaceChildren();shown.forEach((r,i)=>$('chooser').add(new Option(r.name,i)));render()}
function miniTable(rows,columns){if(!rows||!rows.length)return node('p','No detailed records');const wrapper=node('div',undefined,'scroll');const tab=node('table');const head=node('tr');columns.forEach(([lab])=>addCell(head,'th',lab));tab.append(head);const tb=node('tbody');rows.forEach(item=>{const tr=node('tr');columns.forEach(([,key])=>addCell(tr,'td',item[key]));tb.append(tr)});tab.append(tb);wrapper.append(tab);return wrapper}
function render(){const i=$('chooser').selectedIndex,row=shown[i];$('prev').disabled=i<=0;$('next').disabled=i<0||i>=shown.length-1;$('views').replaceChildren();$('versionData').replaceChildren();$('perImage').tBodies[0].replaceChildren();$('name').textContent=row?row.name:'';if(!row){$('status').textContent='No images match the current filter.';return}$('status').textContent=`${i+1} / ${shown.length} · Main ${fmt(row.versions.main.count)}R/${fmt(row.versions.main.bands)}B · V2 ${fmt(row.versions.v2.count)}R/${fmt(row.versions.v2.bands)}B · V3 ${fmt(row.versions.v3.count)}R/${fmt(row.versions.v3.bands)}B`;
const original=node('figure');original.append(node('figcaption','Original image'));if(row.original){const im=node('img');im.src=row.original;original.append(im)}else original.append(node('div','Unavailable','placeholder'));$('views').append(original);
for(const v of versions){const r=row.versions[v],fig=node('figure');fig.append(node('figcaption',label[v]+(r.ok?' · Detection':' · Error')));if(r.overlay){const im=node('img');im.src=r.overlay;im.alt=v+' output';fig.append(im)}else fig.append(node('div',r.ok?'No image':'Failed','placeholder'));$('views').append(fig);const card=node('section',undefined,'card');const head=node('h3',label[v]);const pill=node('span',r.ok?'Completed':'Failed','pill'+(r.ok?'':' bad'));head.append(' ',pill);card.append(head);const metrics=node('div',undefined,'kpis');metrics.append(node('span',`Resistors: ${fmt(r.count)}`),node('span',`Bands: ${fmt(r.bands)}`),node('span',`Wall time: ${r.runtime_seconds}s`));card.append(metrics);if(r.error)card.append(node('pre',r.error,'err'));const det=node('details');det.append(node('summary',`Per-resistor detail (${r.resistors.length})`));det.append(miniTable(r.resistors,[['ID','id'],['Resistor class','value_class'],['Confidence','confidence'],['Band count','band_count'],['Band sequence','colours'],['Decoded Ω','decoded_ohms'],['Agreement','agreement'],['Method','method']]));card.append(det);if(r.candidates.length){const d=node('details');d.append(node('summary',`V3 candidate scores (${r.candidates.length})`));d.append(miniTable(r.candidates,[['Resistor','resistor_id'],['Candidate','candidate'],['Size','size'],['Bands','assigned_bands'],['Score','score'],['Time ms','time_ms'],['Selected','selected']]));card.append(d)}if(r.methods.length){const d=node('details');d.append(node('summary','Selected method by resistor'));d.append(miniTable(r.methods,[['ID','resistor_id'],['Selected','selected'],['Baseline bands','baseline_bands'],['Final bands','final_bands'],['Score','score']]));card.append(d)}const logs=node('details');logs.append(node('summary','Run log / command'));logs.append(node('pre',r.command+'\n'+r.log_tail));card.append(logs);$('versionData').append(card)}
for(const [title,key] of [['Status','ok'],['Resistor count','count'],['Total bands','bands'],['Wall time (s)','runtime_seconds']])tableRow($('perImage').tBodies[0],title,versions.map(v=>key==='ok'?(row.versions[v].ok?'OK':'FAILED'):row.versions[v][key]));
const colours=new Set();versions.forEach(v=>Object.keys(row.versions[v].colours||{}).forEach(c=>colours.add(c)));[...colours].sort().forEach(c=>tableRow($('perImage').tBodies[0],`Colour: ${c}`,versions.map(v=>row.versions[v].colours?.[c]??0)));}
$('query').addEventListener('input',filterImages);$('filter').addEventListener('change',filterImages);$('chooser').addEventListener('change',render);$('prev').addEventListener('click',()=>{$('chooser').selectedIndex--;render()});$('next').addEventListener('click',()=>{$('chooser').selectedIndex++;render()});filterImages();
</script></body></html>'''


def main():
    parser = argparse.ArgumentParser(description="Generate ONE self-contained Main/V2/V3 comparison HTML")
    parser.add_argument("--images", default="data/images", help="Input folder, relative to project root")
    parser.add_argument("--output", default="outputs/resistor_comparison.html", help="Only final output file")
    parser.add_argument("--resistor-model", default="models/resistor_best.pt")
    parser.add_argument("--band-model", default="models/colour_band_best.pt")
    parser.add_argument("--device", default=None, help="Optional cpu / mps / cuda")
    parser.add_argument("--v3-mode", choices=["baseline", "compare", "adaptive"], default="adaptive")
    parser.add_argument("--v3-rotation", choices=["off", "auto"], default="auto")
    parser.add_argument("--v3-no-global", action="store_true")
    parser.add_argument("--no-recursive", action="store_true", help="Only images directly inside data/images")
    parser.add_argument("--limit", type=int, default=0, help="Run first N images for quick debugging")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--open", action="store_true", help="Open final report in browser")
    args = parser.parse_args()
    report = run_all(args)
    json_text = json.dumps(report, ensure_ascii=False, separators=(",", ":"))
    json_text = json_text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    doc = HTML_TEMPLATE.replace("__REPORT_JSON__", json_text)
    final_path = (ROOT / args.output).resolve()
    final_path.parent.mkdir(parents=True, exist_ok=True)
    final_path.write_text(doc, encoding="utf-8")
    print(f"\n✓ Final standalone HTML: {final_path}")
    print(f"✓ Processed {report['image_count']} images × 3 versions")
    print("✓ Temporary images/CSVs/logs were removed; all results are embedded in the HTML")
    if args.open:
        webbrowser.open(final_path.as_uri())


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("ERROR:", exc, file=sys.stderr)
        sys.exit(1)
