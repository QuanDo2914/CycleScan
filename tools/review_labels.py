"""Human review of labels: one HTML page, grouped by class, that you check in a browser.

Nothing in data/manifest.csv, the splits or results/ is changed. The page saves your
answers as a CSV (one row per image: label before/after, context before/after); `--import`
copies that CSV to data/label_review_<set>.csv and prints a summary for the report.

Usage (from the repo root):
    python tools/review_labels.py --set test        # writes review_test.html and opens it
    python tools/review_labels.py --set unsure      # train/val images flagged "unsure"
    python tools/review_labels.py --import ~/Downloads/label_review_test.csv
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
import sys
import webbrowser
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.common import CLASSES, ROOT, load_manifest  # noqa: E402

CHOICES = CLASSES + ["ambiguous"]

PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>Label review: {name}</title>
<style>
body{{font-family:-apple-system,system-ui,sans-serif;margin:0;background:#f5f5f4;color:#1c1917}}
header{{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 16px;z-index:9;
display:flex;gap:16px;align-items:center;flex-wrap:wrap}}
h2{{margin:24px 16px 8px}} .grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:10px;padding:0 16px}}
.card{{background:#fff;border:2px solid #e7e5e4;border-radius:8px;padding:6px}} .card.changed{{border-color:#dc2626;background:#fef2f2}}
.card img{{width:100%;height:200px;object-fit:contain;background:#eee;cursor:zoom-in}} select{{width:100%;margin-top:4px;font-size:14px}}
label{{font-size:13px}} button{{font-size:15px;padding:6px 14px}} .n{{color:#78716c;font-size:12px}}
</style></head><body>
<header><b>{name}: {n} images</b><span id="stat"></span>
<span class="n">Check each photo. If the label is wrong, pick the right class (or "ambiguous" if no single part is
clearly primary). Untick "installed" if the part is not on a bike. Progress is kept in this browser.</span>
<button onclick="save()">Download my review (CSV)</button></header>
{sections}
<script>
const ROWS={rows};const KEY="cyclescan_review_{name}";
const st=JSON.parse(localStorage.getItem(KEY)||"{{}}");
function upd(i){{const r=ROWS[i];const c=document.getElementById("c"+i);
 const lab=document.getElementById("l"+i).value, ins=document.getElementById("k"+i).checked;
 st[r.image_path]={{label:lab,installed:ins}};localStorage.setItem(KEY,JSON.stringify(st));
 c.classList.toggle("changed",lab!==r.label||ins!==(r.context==="installed"));stat();}}
function stat(){{let ch=0;ROWS.forEach((r,i)=>{{if(document.getElementById("c"+i).classList.contains("changed"))ch++}});
 document.getElementById("stat").textContent=ch+" changed";}}
ROWS.forEach((r,i)=>{{const s=st[r.image_path];if(s){{document.getElementById("l"+i).value=s.label;
 document.getElementById("k"+i).checked=s.installed;}}upd(i);}});
function q(v){{return '"'+String(v).replace(/"/g,'""')+'"'}}
function save(){{const t=new Date().toISOString();let out="image_path,split,label_before,label_after,context_before,context_after,reviewed_at\\n";
 ROWS.forEach((r,i)=>{{const lab=document.getElementById("l"+i).value,ins=document.getElementById("k"+i).checked;
 out+=[r.image_path,r.split,r.label,lab,r.context,ins?"installed":"isolated",t].map(q).join(",")+"\\n";}});
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([out],{{type:"text/csv"}}));
 a.download="label_review_{name}.csv";a.click();}}
</script></body></html>"""


def card(i: int, r: pd.Series) -> str:
    opts = "".join(f'<option value="{c}"{" selected" if c == r.label else ""}>{c}</option>' for c in CHOICES)
    checked = " checked" if r.context == "installed" else ""
    src = html.escape(r.image_path)
    return (f'<div class="card" id="c{i}"><a href="{src}" target="_blank"><img loading="lazy" src="{src}"></a>'
            f'<select id="l{i}" onchange="upd({i})">{opts}</select>'
            f'<label><input type="checkbox" id="k{i}" onchange="upd({i})"{checked}> installed</label>'
            f'<div class="n">#{i} {html.escape(Path(r.image_path).name)}</div></div>')


def build(which: str) -> Path:
    m = load_manifest()
    if which == "test":
        df = m[m["split"] == "test"]
    else:
        df = m[m["split"].isin(["train", "val"]) & m["notes"].fillna("").str.contains("unsure")]
    df = df.sort_values(["label", "image_path"]).reset_index(drop=True)
    sections, i = [], 0
    for c in CLASSES:
        part = df[df["label"] == c]
        cards = []
        for _, r in part.iterrows():
            cards.append(card(i, r))
            i += 1
        sections.append(f'<h2>{c} ({len(part)})</h2><div class="grid">{"".join(cards)}</div>')
    rows = df[["image_path", "split", "label", "context"]].to_dict("records")
    out = ROOT / f"review_{which}.html"
    out.write_text(PAGE.format(name=which, n=len(df), sections="".join(sections), rows=json.dumps(rows)))
    return out


def import_csv(path: Path) -> None:
    df = pd.read_csv(path)
    which = path.stem.replace("label_review_", "")
    dest = ROOT / "data" / f"label_review_{which}.csv"
    shutil.copy(path, dest)
    lab = df[df.label_before != df.label_after]
    ctx = df[df.context_before != df.context_after]
    print(f"Saved {dest.relative_to(ROOT)}: {len(df)} images reviewed by hand")
    print(f"  label agreed: {len(df) - len(lab)} ({100 * (1 - len(lab) / len(df)):.1f}%), changed: {len(lab)}")
    print(f"  context changed: {len(ctx)}")
    if len(lab):
        print(lab.groupby(["label_before", "label_after"]).size().to_string())
    print("The manifest was NOT changed. Ask Claude before applying any correction.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["test", "unsure"])
    ap.add_argument("--import", dest="imp", type=Path)
    a = ap.parse_args()
    if a.imp:
        import_csv(a.imp.expanduser())
    elif a.set:
        out = build(a.set)
        print(f"Opened {out.name}. When done, press 'Download my review (CSV)', then run:\n"
              f"  python tools/review_labels.py --import ~/Downloads/label_review_{a.set}.csv")
        webbrowser.open(out.as_uri())
    else:
        ap.error("give --set test|unsure or --import <csv>")


if __name__ == "__main__":
    main()
