"""Create a self-contained HTML report from existing V3 batch predictions."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from mimetypes import guess_type
from pathlib import Path
from base64 import b64encode


PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Resistor Colour Band Detection</title>
<style>
[hidden]{display:none!important}
*{box-sizing:border-box}body{margin:0;background:#f1f5f4;color:#132825;font:16px system-ui,sans-serif}
main{max-width:1180px;margin:auto;padding:32px 20px}h1,h2,h3,p{margin:0 0 12px}
h1{font-size:clamp(28px,5vw,48px)}header p{color:#365952}
.stats,.views,.charts{display:grid;gap:14px;grid-template-columns:repeat(2,minmax(0,1fr))}
.stats{grid-template-columns:repeat(4,minmax(0,1fr));margin:22px 0}
.panel,.stat{background:white;border:1px solid #d3e0dd;border-radius:14px;padding:16px}
.stat strong{display:block;font-size:28px;color:#006a55}.charts{margin-bottom:24px}
.bar{display:grid;grid-template-columns:70px 1fr 42px;align-items:center;gap:8px;margin:6px 0}
meter{width:100%;height:16px;accent-color:#007f64}.controls{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:12px}
input,select,button{font:inherit;padding:8px;border:1px solid #a8bbb6;background:white;
color:inherit;border-radius:7px}button{cursor:pointer}button:disabled{opacity:.4;cursor:default}
#chooser{flex:1;min-width:0;width:100%;margin-bottom:12px}#name{overflow-wrap:anywhere}
figure{margin:0}figcaption{font-weight:bold;margin:0 0 6px}
figure img{display:block;width:100%;aspect-ratio:1;object-fit:contain;background:#e9efed;border-radius:8px}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;margin-top:12px}
th,td{text-align:left;padding:8px;border-bottom:1px solid #d3e0dd;white-space:nowrap}
@media(max-width:630px){.stats,.charts,.views{grid-template-columns:1fr 1fr}.charts,.views{grid-template-columns:1fr}}
</style>
<main>
<header><h1>Resistor Colour Band Detection</h1><p>V3 batch predictions · original and annotated images</p></header>
<section class="stats" id="stats" aria-label="Prediction summary"></section>
<section class="charts" id="charts" aria-label="Prediction distributions"></section>
<section class="panel">
<h2>Image Explorer</h2>
<div class="controls">
<input id="query" type="search" placeholder="Search by filename" aria-label="Search by filename">
<select id="filter" aria-label="Filter images">
<option value="all">All images</option><option value="empty">No resistors detected</option>
<option value="mismatch">Resistance mismatch</option><option value="error">Missing prediction or processing error</option>
</select>
<button id="prev">Previous</button><button id="next">Next</button>
</div>
<select id="chooser" aria-label="Select image"></select>
<p id="status" role="status"></p>
<h3 id="name"></h3>
<div class="views" id="views">
<figure><figcaption>Original</figcaption><img id="original" alt="Original resistor image"></figure>
<figure><figcaption>Detection overlay</figcaption><img id="overlay" alt="Resistor and colour band detection boxes"></figure>
</div>
<div class="scroll"><table id="details">
<thead><tr><th>Resistor</th><th>YOLO resistance class</th><th>Confidence</th><th>Band count</th>
<th>Decoded (Ω)</th><th>Agreement</th></tr></thead><tbody></tbody></table></div>
</section>
</main>
<script type="application/json" id="data">__PAYLOAD__</script>
<script>
const report = JSON.parse(document.getElementById("data").textContent);
const el = id => document.getElementById(id);
function add(parent, tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  parent.append(node);
  return node;
}
for (const [label, value] of report.stats) {
  const card = add(el("stats"), "div", "");
  card.className = "stat";
  add(card, "strong", value);
  add(card, "span", label);
}
for (const [title, counts] of report.charts) {
  const panel = add(el("charts"), "section", "");
  panel.className = "panel";
  add(panel, "h2", title);
  const max = Math.max(1, ...Object.values(counts));
  for (const [label, value] of Object.entries(counts)) {
    const row = add(panel, "div", "");
    row.className = "bar";
    add(row, "span", label);
    const meter = add(row, "meter", "");
    meter.max = max;
    meter.value = value;
    meter.setAttribute("aria-label", label);
    add(row, "span", value);
  }
}
let shown = [];
function filterImages() {
  const query = el("query").value.trim().toLowerCase();
  const mode = el("filter").value;
  shown = report.images.filter(row => row.name.toLowerCase().includes(query) &&
    (mode === "all" || (mode === "empty" && row.ok && row.count === 0) ||
     (mode === "mismatch" && row.resistors.some(r => r.value_consistency === "mismatch")) ||
     (mode === "error" && !row.ok)));
  el("chooser").replaceChildren();
  shown.forEach((row, i) => el("chooser").add(new Option(row.name, i)));
  render();
}
function render() {
  const i = el("chooser").selectedIndex;
  const row = shown[i];
  el("prev").disabled = i <= 0;
  el("next").disabled = i < 0 || i >= shown.length - 1;
  el("name").textContent = row ? row.name : "";
  el("views").hidden = !row;
  el("details").hidden = !row || !row.resistors.length;
  if (!row) {
    el("status").textContent = "No images match the filters";
    return;
  }
  el("status").textContent = (i + 1) + " / " + shown.length + " · " +
    (row.ok ? row.count + " resistors · " + row.bands + " bands" : row.error);
  el("original").src = row.original;
  const overlay = el("overlay");
  overlay.hidden = !row.overlay;
  if (row.overlay) overlay.src = row.overlay;
  else overlay.removeAttribute("src");
  const body = el("details").tBodies[0];
  body.replaceChildren();
  const consistency = {match:"Match", mismatch:"Mismatch", uncertain:"Uncertain"};
  for (const r of row.resistors) {
    const tr = add(body, "tr", "");
    const fields = [r.resistor_id, r.value_class, (100 * Number(r.confidence)).toFixed(1) + "%",
      r.band_count, r.decoded_ohms || "—", consistency[r.value_consistency] || r.value_consistency];
    fields.forEach(value => add(tr, "td", value));
  }
}
el("query").addEventListener("input", filterImages);
el("filter").addEventListener("change", filterImages);
el("chooser").addEventListener("change", render);
el("prev").onclick = () => {el("chooser").selectedIndex--; render();};
el("next").onclick = () => {el("chooser").selectedIndex++; render();};
filterImages();
</script>
</html>"""


def read_csv(filename):
    with filename.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def image_url(path, data=None):
    kind = guess_type(path.name)[0]
    if kind not in {"image/jpeg", "image/png", "image/bmp", "image/webp"}:
        raise ValueError(f"Unsupported browser image format: {path}")
    if data is None:
        data = path.read_bytes()
    return f"data:{kind};base64," + b64encode(data).decode("ascii")


def child_path(parent, filename):
    path = (parent / filename).resolve()
    if not path.is_relative_to(parent):
        raise ValueError(f"Path outside {parent}: {filename}")
    return path


def build_report(dataset, results):
    dataset, results = dataset.resolve(), results.resolve()
    if not dataset.is_dir():
        raise ValueError(f"Image directory does not exist: {dataset}")
    rows_by_file = {}
    for row in read_csv(results / "per_image.csv"):
        member = Path(row["image_id"])
        parts = member.parts[1:] if member.parts and member.parts[0] == dataset.name else member.parts
        path = child_path(dataset, Path(*parts))
        if not path.is_file() or path in rows_by_file:
            raise ValueError(f"Missing or duplicate original image for {row['image_id']}")
        rows_by_file[path] = row

    resistors = defaultdict(list)
    for row in read_csv(results / "per_resistor.csv"):
        resistors[row["image_id"]].append(row)
    class_counts, colour_counts = Counter(), Counter()
    valid = {row["image_id"] for row in rows_by_file.values() if row["status"] == "ok"}
    for row in read_csv(results / "per_band.csv"):
        if row["image_id"] in valid:
            colour_counts[row["colour"]] += 1
    images = []
    for path in sorted(dataset.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        if not path.resolve().is_relative_to(dataset):
            raise ValueError(f"Original image resolves outside dataset: {path}")
        row = rows_by_file.get(path.resolve(), {})
        data = path.read_bytes()
        digest = row.get("sha256")
        if digest and sha256(data).hexdigest() != digest:
            raise ValueError(f"Original image differs from the batch input: {path}")
        ok = row.get("status") == "ok"
        items = resistors[row["image_id"]] if ok else []
        count = int(row["resistors"]) if ok else None
        if ok and count != len(items):
            raise ValueError(f"Resistor count does not match detail CSV: {path}")
        class_counts.update(item["value_class"] for item in items)
        images.append({
            "name": row.get("image_id", path.relative_to(dataset).as_posix()),
            "ok": ok,
            "count": count,
            "bands": int(row["bands"]) if ok else None,
            "resistors": items,
            "original": image_url(path, data),
            "overlay": image_url(child_path(results, row["overlay"])) if ok else "",
            "error": row.get("error") or "No matching prediction record",
        })
    if not images:
        raise ValueError(f"No supported images in {dataset}")
    scored = [image for image in images if image["ok"]]
    return {
        "images": images,
        "stats": [
            ["Images processed", f"{len(scored)} / {len(images)}"],
            ["Predicted resistors", sum(image["count"] for image in scored)],
            ["Predicted bands", sum(image["bands"] for image in scored)],
            ["No resistors detected", sum(image["count"] == 0 for image in scored)],
        ],
        "charts": [["YOLO resistance class", dict(class_counts.most_common())],
                   ["Detected band colours", dict(colour_counts.most_common())]],
    }


def main():
    project = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=project / "data/resistor")
    parser.add_argument("--results", type=Path, default=project / "data/results")
    parser.add_argument("--output", type=Path, default=project / "outputs/resistor_visualization.html")
    args = parser.parse_args()
    try:
        report = build_report(args.dataset, args.results)
        payload = json.dumps(report, ensure_ascii=False).replace("<", "\\u003c")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(PAGE.replace("__PAYLOAD__", payload))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Visualization error: {error}\n")
    print(f"Saved {len(report['images'])} images to {args.output.resolve()}")


if __name__ == "__main__":
    main()
