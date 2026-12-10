"""CycleScan demo app: upload or snap a photo of a bike part and see what the model thinks it is.

Runs the selected v3 model (fine-tuned ConvNeXt-T, chosen by grouped CV) on CPU, with the
same decode, downscale, eval transform and flip TTA as evaluation. Works offline once
installed: the ImageNet weights are not downloaded, because model.pt holds every weight.

Usage:
    python -m src.app                 # opens http://127.0.0.1:7860 in your browser
    python -m src.app --lan           # also reachable from a phone on the same Wi-Fi
    python -m src.app --run-dir results/<run>   # another cnn_transfer run

Example images come from the training split only (never a test split).
"""

from __future__ import annotations

import argparse
import html
import os
import socket
import sys
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # offline-friendly: no usage pings
import gradio as gr
import numpy as np
import pandas as pd

from src.cnn_transfer import CnnPredictor, downscale
from src import backbones
from src.common import CLASSES, MANIFEST_PATH, ROOT
from src.dataset import open_rgb

DEFAULT_RUN = "results/20261206-175717_cnn_transfer_v3_convnext_tiny"
UNSURE_BELOW = 0.50  # top probability under this -> "Not sure"
SURE_FROM = 0.80     # at or above this -> "Confident"; in between -> "Probably"

NAMES: dict[str, str] = {
    "cassette": "Cassette",
    "rear_derailleur": "Rear derailleur",
    "crankset": "Crankset",
    "brake_caliper": "Brake caliper",
    "brake_rotor": "Brake rotor",
    "pedal": "Pedal",
    "saddle": "Saddle",
    "handlebar": "Handlebar",
}
BLURBS: dict[str, str] = {
    "cassette": "The stack of rear sprockets on the back wheel hub. The chain moves across it to change gears.",
    "rear_derailleur": "The arm with two small pulleys under the cassette that pushes the chain between rear gears.",
    "crankset": "The chainrings and crank arms that the pedals attach to. Your legs drive the bike through it.",
    "brake_caliper": "The brake body that squeezes the pads, either on the rim (rim brake) or on a rotor (disc brake).",
    "brake_rotor": "The metal disc bolted to the wheel hub that disc-brake pads clamp to slow the wheel.",
    "pedal": "Where your foot goes: flat, clipless or cage pedals screwed into the crank arms.",
    "saddle": "The seat, mounted on the seatpost.",
    "handlebar": "The bar you steer with, plus whatever is mounted on it (grips, tape, levers, shifters).",
}
assert set(NAMES) == set(CLASSES) == set(BLURBS)

CSS = """
.gradio-container {max-width: 1180px !important; margin: auto !important;}
footer {display: none !important;}
.html-container:has(.cs-hero), .html-container:has(.cs-card) {padding: 0 !important;}
.cs-hero {padding: 26px 30px; border-radius: 18px; color: #fff;
  background: linear-gradient(120deg, #065f46 0%, #059669 55%, #34d399 100%);
  box-shadow: 0 10px 30px -12px rgba(5, 150, 105, .55);}
.cs-hero h1 {margin: 0; font-size: 2.1rem; font-weight: 800; letter-spacing: -.02em; color: #fff;}
.cs-hero p {margin: 6px 0 14px; font-size: 1.05rem; opacity: .92; color: #fff;}
.cs-chips {display: flex; flex-wrap: wrap; gap: 6px;}
.cs-chip {padding: 3px 11px; border-radius: 999px; font-size: .82rem; font-weight: 600;
  background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.35); color: #fff;}
.cs-hint {text-align: center; font-size: .85rem; color: var(--body-text-color-subdued); margin-top: -4px;}
.cs-card {border: 1px solid var(--border-color-primary); border-radius: 18px; padding: 24px 26px;
  background: var(--block-background-fill); min-height: 380px; box-sizing: border-box;}
.cs-empty {display: flex; flex-direction: column; justify-content: center; height: 100%; min-height: 330px;}
.cs-empty .big {font-size: 2.6rem; line-height: 1;}
.cs-empty h3 {margin: 12px 0 6px; font-size: 1.3rem;}
.cs-empty ul {margin: 8px 0 0; padding-left: 18px; color: var(--body-text-color-subdued); line-height: 1.7;}
.cs-badge {display: inline-flex; align-items: center; gap: 6px; padding: 4px 12px; border-radius: 999px;
  font-size: .8rem; font-weight: 700; letter-spacing: .03em; text-transform: uppercase;}
.cs-sure {background: #d1fae5; color: #065f46;}
.cs-likely {background: #fef3c7; color: #92400e;}
.cs-unsure {background: #fee2e2; color: #991b1b;}
.cs-top {display: flex; align-items: center; justify-content: space-between; gap: 16px; margin: 12px 0 4px;}
.cs-name {font-size: 2.2rem; font-weight: 800; letter-spacing: -.02em; line-height: 1.1;}
.cs-pct {font-size: 2.2rem; font-weight: 800; font-variant-numeric: tabular-nums;}
.cs-blurb {color: var(--body-text-color-subdued); margin: 6px 0 18px; line-height: 1.5;}
.cs-alt {margin: 4px 0 16px; font-size: .95rem;}
.cs-rows {display: flex; flex-direction: column; gap: 9px; margin-top: 4px;}
.cs-row {display: grid; grid-template-columns: 130px 1fr 46px; align-items: center; gap: 10px; font-size: .92rem;}
.cs-row .lbl {white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.cs-row .val {text-align: right; font-variant-numeric: tabular-nums; color: var(--body-text-color-subdued);}
.cs-row.first .lbl, .cs-row.first .val {font-weight: 700; color: var(--body-text-color);}
.cs-track {height: 10px; border-radius: 999px; background: var(--background-fill-secondary); overflow: hidden;}
.cs-fill {height: 100%; border-radius: 999px; background: #a7f3d0; transition: width .5s ease;}
.cs-row.first .cs-fill {background: linear-gradient(90deg, #059669, #34d399);}
.cs-section {font-size: .75rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase;
  color: var(--body-text-color-subdued); margin: 0 0 8px;}
.cs-err {color: #b91c1c;}
@media (max-width: 640px) {
  .cs-hero {padding: 20px;} .cs-hero h1 {font-size: 1.7rem;}
  .cs-name, .cs-pct {font-size: 1.7rem;} .cs-row {grid-template-columns: 105px 1fr 42px;}
}
"""

EMPTY_HTML = """<div class="cs-card"><div class="cs-empty">
<div class="big">📷</div>
<h3>Show me one bike part</h3>
<div>Drop a photo on the left, take one with the camera, or tap an example.</div>
<ul><li>Get close, so one part fills most of the frame</li>
<li>Normal light works best, no heavy shadows</li>
<li>Installed on the bike or on its own are both fine</li></ul>
</div></div>"""


def load_predictor(run_dir: Path) -> CnnPredictor:
    if not (run_dir / "model.pt").exists():
        sys.exit(f"No model.pt in {run_dir}. Train it first (python -m src.cnn_transfer --config ...) "
                 "or pass --run-dir to a run folder that has one.")
    return CnnPredictor(run_dir, download_imagenet=False)


def predict_probs(predictor: CnnPredictor, image_path: str) -> np.ndarray:
    """Class probabilities (in CLASSES order) for one image file, preprocessed like evaluation."""
    im = downscale(open_rgb(image_path), backbones.preload_side(predictor.backbone, predictor.img_size))
    return predictor.predict_preloaded([im])[0]


def result_html(p: np.ndarray) -> str:
    """Result card: verdict badge, top class with its confidence, then a bar for every class."""
    order = p.argsort()[::-1]
    top, second = CLASSES[order[0]], CLASSES[order[1]]
    conf = float(p[order[0]])
    if conf >= SURE_FROM:
        badge, kind = "✓ Confident", "cs-sure"
    elif conf >= UNSURE_BELOW:
        badge, kind = "Probably", "cs-likely"
    else:
        badge, kind = "Not sure", "cs-unsure"
    alt = ""
    if conf < SURE_FROM:
        alt = (f'<div class="cs-alt">Could also be <b>{NAMES[second]}</b> ({p[order[1]]:.0%}). '
               + ("Try a closer photo with one part filling the frame." if conf < UNSURE_BELOW else "")
               + "</div>")
    rows = "".join(
        f'<div class="cs-row{" first" if k == 0 else ""}"><span class="lbl">{NAMES[CLASSES[i]]}</span>'
        f'<div class="cs-track"><div class="cs-fill" style="width:{max(p[i] * 100, 0.6):.1f}%"></div></div>'
        f'<span class="val">{p[i]:.0%}</span></div>'
        for k, i in enumerate(order)
    )
    return (f'<div class="cs-card"><span class="cs-badge {kind}">{badge}</span>'
            f'<div class="cs-top"><span class="cs-name">{html.escape(NAMES[top])}</span>'
            f'<span class="cs-pct">{conf:.0%}</span></div>'
            f'<div class="cs-blurb">{html.escape(BLURBS[top])}</div>{alt}'
            f'<div class="cs-section">All 8 parts</div><div class="cs-rows">{rows}</div></div>')


def classify(predictor: CnnPredictor | None, image_path: str | None) -> str:
    """HTML for the result panel: the empty state, an error, or the prediction card."""
    if not image_path:
        return EMPTY_HTML
    try:
        p = predict_probs(predictor, image_path)
    except (OSError, ValueError) as e:  # unreadable or unsupported format (e.g. HEIC without a plugin)
        return (f'<div class="cs-card"><div class="cs-empty"><div class="big">⚠️</div>'
                f'<h3 class="cs-err">Could not read that image</h3><div>{html.escape(type(e).__name__)}: '
                "try a JPEG or PNG.</div></div></div>")
    return result_html(p)


def training_examples(per_class: int = 1) -> tuple[list[str], list[str], list[str]]:
    """First installed training photo(s) of each class (by path), with their credits.

    Only rows whose split is 'train' are read, so no test image is ever shown.
    Returns (paths, labels, credit lines); empty if the images are not on this machine.
    """
    if not MANIFEST_PATH.exists():
        return [], [], []
    df = pd.read_csv(MANIFEST_PATH, dtype=str, keep_default_na=False)
    df = df[(df["split"] == "train") & (df["context"] == "installed")].sort_values("image_path")
    paths, labels, credits = [], [], []
    for c in CLASSES:
        for _, r in df[df["label"] == c].head(per_class).iterrows():
            f = ROOT / r["image_path"]
            if f.exists():
                paths.append(str(f))
                labels.append(NAMES[c])
                credits.append(f"{NAMES[c]}: [{r['license']}]({r['source']})" if r["source"] else NAMES[c])
    return paths, labels, credits


def build_ui(predictor: CnnPredictor, run_dir: Path) -> gr.Blocks:
    ex_paths, _, ex_credits = training_examples()
    run_name = run_dir.relative_to(ROOT) if run_dir.is_relative_to(ROOT) else run_dir
    chips = "".join(f'<span class="cs-chip">{NAMES[c]}</span>' for c in CLASSES)
    with gr.Blocks(title="CycleScan", analytics_enabled=False) as demo:
        gr.HTML(f'<div class="cs-hero"><h1>🚲 CycleScan</h1>'
                f'<p>Snap a bike part. Get its name in a second.</p><div class="cs-chips">{chips}</div></div>')
        with gr.Row(equal_height=False):
            with gr.Column(scale=6):
                image = gr.Image(type="filepath", sources=["upload", "webcam", "clipboard"],
                                 show_label=False, height=380,
                                 placeholder="Drop a photo here, or click to upload")
                gr.HTML('<div class="cs-hint">Upload · camera · paste. Press ✕ on the photo to try another.</div>')
                if ex_paths:
                    gr.Examples(examples=ex_paths, inputs=image, examples_per_page=len(CLASSES),
                                label="No photo handy? Tap an example")
            with gr.Column(scale=5):
                result = gr.HTML(EMPTY_HTML)
        with gr.Accordion("About the model and its limits", open=False):
            gr.Markdown(
                f"- **Model:** ImageNet-pretrained ConvNeXt-Tiny, last stage fine-tuned on about 900 openly "
                f"licensed web photos (`{run_name}`). Chosen by 5-fold grouped cross-validation "
                "(macro-F1 0.891). Each photo is also scored mirrored and the two results are averaged.\n"
                "- **It always picks one of the 8 parts.** A whole bike, a wheel, a chain or a cat still gets "
                f"a label, so trust it less when it says *Not sure* (under {UNSURE_BELOW:.0%}).\n"
                f"- *Confident* means {SURE_FROM:.0%} or more, *Probably* means {UNSURE_BELOW:.0%} to {SURE_FROM:.0%}.\n"
                "- The examples are training photos, so the model has seen them before.\n"
                "- Everything runs on this computer; photos are not uploaded anywhere."
            )
            if ex_credits:
                gr.Markdown("**Example photo credits:** " + " · ".join(ex_credits))

        image.change(lambda path: classify(predictor, path), inputs=image, outputs=result,
                     show_progress="minimal")
    return demo


def lan_address() -> str | None:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))  # no packet is sent; just picks the outgoing interface
            return s.getsockname()[0]
    except OSError:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", default=DEFAULT_RUN, help="cnn_transfer run folder with model.pt")
    ap.add_argument("--lan", action="store_true", help="listen on the local network (for a phone on the same Wi-Fi)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    run_dir = run_dir if run_dir.is_absolute() else ROOT / run_dir
    print(f"Loading model from {run_dir} ...")
    predictor = load_predictor(run_dir)
    demo = build_ui(predictor, run_dir)
    if args.lan:
        ip = lan_address()
        print(f"\nOn your phone (same Wi-Fi), open:  http://{ip or '<this computer IP>'}:{args.port}\n"
              "Tip: on a phone, tap the photo box and choose 'Take Photo' to use the camera.\n")
    demo.launch(server_name="0.0.0.0" if args.lan else "127.0.0.1", server_port=args.port,
                inbrowser=not args.no_browser, theme=gr.themes.Soft(primary_hue="emerald", font=["system-ui", "sans-serif"],
                                                        font_mono=["ui-monospace", "monospace"]), css=CSS,
                footer_links=[])


if __name__ == "__main__":
    main()
