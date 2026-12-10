import pandas as pd
import pytest

pytest.importorskip("gradio")
from src import app  # noqa: E402


def test_examples_come_from_train_only(tmp_path, monkeypatch) -> None:
    for name in ["tr.jpg", "va.jpg", "te.jpg", "iso.jpg"]:
        (tmp_path / name).write_bytes(b"x")
    rows = [
        ("tr.jpg", "pedal", "train", "installed"),
        ("va.jpg", "pedal", "val", "installed"),
        ("te.jpg", "saddle", "test", "installed"),
        ("iso.jpg", "saddle", "train", "isolated"),
    ]
    df = pd.DataFrame(rows, columns=["image_path", "label", "split", "context"])
    df["source"], df["license"] = "", ""
    df.to_csv(tmp_path / "manifest.csv", index=False)
    monkeypatch.setattr(app, "MANIFEST_PATH", tmp_path / "manifest.csv")
    monkeypatch.setattr(app, "ROOT", tmp_path)
    paths, labels, _ = app.training_examples()
    assert paths == [str(tmp_path / "tr.jpg")] and labels == ["Pedal"]


def test_classify_without_image() -> None:
    assert app.classify(predictor=None, image_path=None) == app.EMPTY_HTML


def test_result_card_tiers() -> None:
    import numpy as np
    sure = np.array([0.9, 0.05, 0.05, 0, 0, 0, 0, 0])
    unsure = np.array([0.45, 0.40, 0.15, 0, 0, 0, 0, 0])
    assert "Confident" in app.result_html(sure) and "Could also be" not in app.result_html(sure)
    assert "Not sure" in app.result_html(unsure) and "Rear derailleur" in app.result_html(unsure)


def test_every_class_has_a_name() -> None:
    assert list(app.NAMES) == app.CLASSES
