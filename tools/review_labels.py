"""Human review of labels: one HTML page, grouped by class, that you check in a browser.

Nothing in data/manifest.csv, the splits or results/ is changed. The page saves your
answers as a CSV (one row per image: label before/after, context before/after); `--import`
copies that CSV to data/label_review_<set>.csv and prints a summary for the report.

Usage (from the repo root):
    python tools/review_labels.py --set test        # writes review_test.html and opens it
    python tools/review_labels.py --set unsure      # train/val images flagged "unsure"
    python tools/review_labels.py --set own         # your own photos, before freezing test_own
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
const ROWS={rows};const KEY="cyclescan_review_v2_{name}";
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


def select(m: pd.DataFrame, which: str) -> pd.DataFrame:
    if which == "test":
        df = m[m["split"] == "test"]
    elif which == "own":  # own photos not yet frozen into test_own
        df = m[(m["source"] == "own") & m["label"].isin(CLASSES) & (m["split"].fillna("") == "")]
    else:
        df = m[m["split"].isin(["train", "val"]) & m["notes"].fillna("").str.contains("unsure")]
    return df.sort_values(["label", "image_path"]).reset_index(drop=True)


def page_order(df: pd.DataFrame) -> pd.DataFrame:
    """Rows in the order the cards appear on the page (class by class, in CLASSES order)."""
    return pd.concat([df[df["label"] == c] for c in CLASSES]).reset_index(drop=True)


def build(which: str) -> Path:
    df = page_order(select(load_manifest(), which))
    sections, start = [], 0
    for c in CLASSES:
        part = df[df["label"] == c]
        cards = [card(start + j, r) for j, (_, r) in enumerate(part.iterrows())]
        start += len(part)
        sections.append(f'<h2>{c} ({len(part)})</h2><div class="grid">{"".join(cards)}</div>')
    # ROWS must be in exactly the same order as the cards (card i <-> ROWS[i]).
    rows = df[["image_path", "split", "label", "context"]].to_dict("records")
    out = ROOT / f"review_{which}.html"
    out.write_text(PAGE.format(name=which, n=len(df), sections="".join(sections), rows=json.dumps(rows)))
    return out


def repair_old_order(df: pd.DataFrame, which: str) -> pd.DataFrame | None:
    """Fix CSVs from the first page version, whose ROWS were in alphabetical label order
    while the cards were in CLASSES order: row i of the CSV holds the answer for card i."""
    sel = select(load_manifest(), which)
    if len(df) != len(sel) or not (df["image_path"].to_numpy() == sel["image_path"].to_numpy()).all():
        return None
    cards = page_order(sel)
    if (cards["image_path"].to_numpy() == sel["image_path"].to_numpy()).all():
        return None  # orders agree, nothing to repair
    fixed = pd.DataFrame({
        "image_path": cards["image_path"], "split": cards["split"],
        "label_before": cards["label"], "label_after": df["label_after"].to_numpy(),
        "context_before": cards["context"], "context_after": df["context_after"].to_numpy(),
        "reviewed_at": df["reviewed_at"].to_numpy(),
    })
    return fixed


def import_csv(path: Path) -> None:
    df = pd.read_csv(path)
    which = path.stem.replace("label_review_", "").split(" ")[0]
    dest = ROOT / "data" / f"label_review_{which}.csv"
    fixed = repair_old_order(df, which) if which in ("test", "unsure", "own") else None
    if fixed is not None:
        print("This CSV came from the first version of the page, whose rows were out of order.")
        print("Re-matched every answer to the photo it was given for (row i = card i).")
        df = fixed
    if dest.exists() and which == "own":  # later batches of own photos: keep earlier reviews
        old = pd.read_csv(dest)
        merged = pd.concat([old[~old.image_path.isin(df.image_path)], df], ignore_index=True)
        merged.to_csv(dest, index=False)
        print(f"Kept {len(merged) - len(df)} earlier reviews in {dest.name}")
    elif fixed is not None:
        df.to_csv(dest, index=False)
    else:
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
    ap.add_argument("--set", choices=["test", "unsure", "own"])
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
