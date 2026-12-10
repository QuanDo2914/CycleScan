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
import os
import socket
import sys
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # offline-friendly: no usage pings
import gradio as gr
import pandas as pd

from src.cnn_transfer import CnnPredictor, downscale
from src import backbones
from src.common import CLASSES, MANIFEST_PATH, ROOT
from src.dataset import open_rgb

DEFAULT_RUN = "results/20261206-175717_cnn_transfer_v3_convnext_tiny"
UNSURE_BELOW = 0.50  # top probability under this -> say "not sure" and show the top two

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
.gradio-container {max-width: 1100px !important; margin: auto;}
#verdict {font-size: 1.05rem;}
#verdict h2 {margin-bottom: 0.2rem;}
footer {visibility: hidden;}
"""


def load_predictor(run_dir: Path) -> CnnPredictor:
    if not (run_dir / "model.pt").exists():
        sys.exit(f"No model.pt in {run_dir}. Train it first (python -m src.cnn_transfer --config ...) "
                 "or pass --run-dir to a run folder that has one.")
    return CnnPredictor(run_dir, download_imagenet=False)


def classify(predictor: CnnPredictor, image_path: str | None) -> tuple[dict[str, float] | None, str]:
    """(probabilities by display name, markdown verdict) for one image file."""
    if not image_path:
        return None, "Upload a photo or take one with the camera to get a prediction."
    try:
        im = open_rgb(image_path)
    except Exception as e:  # unreadable or unsupported format (e.g. HEIC without a plugin)
        return None, f"Could not open that image ({type(e).__name__}). Try a JPEG or PNG."
    im = downscale(im, backbones.preload_side(predictor.backbone, predictor.img_size))
    p = predictor.predict_preloaded([im])[0]
    probs = {NAMES[c]: float(p[i]) for i, c in enumerate(CLASSES)}
    order = p.argsort()[::-1]
    top, second = CLASSES[order[0]], CLASSES[order[1]]
    if p[order[0]] >= UNSURE_BELOW:
        verdict = (f"## {NAMES[top]}\n**{p[order[0]]:.0%} confident.** {BLURBS[top]}")
    else:
        verdict = (f"## Not sure: {NAMES[top]} or {NAMES[second]}?\n"
                   f"Top guess is only {p[order[0]]:.0%} ({NAMES[top]}), then {p[order[1]]:.0%} "
                   f"({NAMES[second]}). Try a closer photo with one part filling most of the frame.")
    return probs, verdict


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
    with gr.Blocks(title="CycleScan", analytics_enabled=False) as demo:
        gr.Markdown(
            "# 🚲 CycleScan\n"
            "Point it at one bicycle part and it tells you which of 8 components it is: "
            + ", ".join(NAMES[c].lower() for c in CLASSES) + "."
        )
        with gr.Row(equal_height=False):
            with gr.Column(scale=5):
                image = gr.Image(type="filepath", sources=["upload", "webcam", "clipboard"],
                                 label="Your photo", height=420)
                with gr.Row():
                    clear = gr.ClearButton(value="Clear")
                    go = gr.Button("Identify part", variant="primary")
            with gr.Column(scale=4):
                verdict = gr.Markdown("Upload a photo or take one with the camera to get a prediction.",
                                      elem_id="verdict")
                label = gr.Label(num_top_classes=len(CLASSES), label="Confidence for every class", show_heading=False)
        if ex_paths:
            gr.Examples(examples=ex_paths, inputs=image, examples_per_page=len(CLASSES),
                        label="Try an example (training photos, so the model has seen these)")
        with gr.Accordion("How it works and what it can't do", open=False):
            gr.Markdown(
                f"- **Model:** ImageNet-pretrained ConvNeXt-Tiny, last stage fine-tuned on ~900 openly "
                f"licensed web photos (`{run_dir.relative_to(ROOT) if run_dir.is_relative_to(ROOT) else run_dir}`). "
                "Chosen by 5-fold grouped cross-validation (macro-F1 0.891). Each photo is also scored "
                "mirrored and the two results are averaged.\n"
                "- **It always picks one of the 8 parts.** A photo of a whole bike, a wheel, a chain or a cat "
                f"still gets a label, so trust it less when it says it is under {UNSURE_BELOW:.0%} sure.\n"
                "- **Works best** on a close-up where one part fills most of the frame, in normal light.\n"
                "- Runs entirely on this computer; photos are not uploaded anywhere."
            )
            if ex_credits:
                gr.Markdown("**Example photo credits:** " + " · ".join(ex_credits))

        def run(path):
            return classify(predictor, path)

        go.click(run, inputs=image, outputs=[label, verdict])
        image.change(run, inputs=image, outputs=[label, verdict])  # predict as soon as a photo arrives
        clear.add([image, label])
        clear.click(lambda: "Upload a photo or take one with the camera to get a prediction.", outputs=verdict)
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
