"""Grad-CAM heatmaps of the final model (fine-tuned ConvNeXt-T) for error analysis.

Post-hoc analysis of photos that were ALREADY scored once (their predictions are saved);
nothing here changes a model, a threshold or a test result.

Usage:
    python tools/gradcam.py --run-dir results/20261206-175717_cnn_transfer_v3_convnext_tiny \
        --out report/figures/gradcam_own_errors.png  IMG_PATH:TRUE_LABEL ...
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import backbones  # noqa: E402
from src.cnn_transfer import CnnPredictor, preload  # noqa: E402
from src.common import CLASSES  # noqa: E402


def cam(model, layer, x: torch.Tensor, cls: int) -> np.ndarray:
    acts, grads = {}, {}
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    model.zero_grad()
    model(x)[0, cls].backward()
    h1.remove(); h2.remove()
    a, g = acts["a"][0], grads["g"][0]                 # C x h x w
    m = F.relu((g.mean(dim=(1, 2))[:, None, None] * a).sum(0))
    m = F.interpolate(m[None, None], size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
    return (m / (m.max() + 1e-8)).detach().numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("items", nargs="+", help="image_path:true_label")
    a = ap.parse_args()
    pred = CnnPredictor(Path(a.run_dir), download_imagenet=False)
    model = pred.model.eval()
    layer = dict(model.backbone.named_modules())["features.7"]  # last ConvNeXt stage
    side = backbones.preload_side(pred.backbone, pred.img_size)
    rows = []
    for item in a.items:
        path, true = item.rsplit(":", 1)
        im = preload([path], side)[0]
        x = pred.tf(im)[None].requires_grad_(True)
        with torch.no_grad():
            p = torch.softmax(model(x), 1)[0].numpy()
        k = int(p.argmax())
        rows.append((pred.tf.transforms[1](pred.tf.transforms[0](im)), true, k, p,
                     cam(model, layer, x, k), cam(model, layer, x, CLASSES.index(true))))
    fig, axes = plt.subplots(len(rows), 3, figsize=(7.5, 2.55 * len(rows)))
    axes = np.atleast_2d(axes)
    for r, (img, true, k, p, cp, ct) in enumerate(rows):
        axes[r, 0].imshow(img); axes[r, 0].set_title(f"true: {true}", fontsize=8)
        axes[r, 1].imshow(img); axes[r, 1].imshow(cp, cmap="jet", alpha=0.45)
        axes[r, 1].set_title(f"looks for {CLASSES[k]} ({p[k]:.0%}, predicted)", fontsize=8)
        axes[r, 2].imshow(img); axes[r, 2].imshow(ct, cmap="jet", alpha=0.45)
        axes[r, 2].set_title(f"looks for {true} ({p[CLASSES.index(true)]:.0%})", fontsize=8)
        for ax in axes[r]:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)
    print("saved", a.out)


if __name__ == "__main__":
    main()
