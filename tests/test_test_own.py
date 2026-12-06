import pandas as pd

from src.add_test_own import bikes_already_used, candidates


def frame() -> pd.DataFrame:
    rows = [
        ("own_a", "pedal", "own", "installed", ""),       # candidate
        ("own_a", "ambiguous", "own", "installed", ""),   # not a class
        ("own_a", "saddle", "own", "isolated", ""),       # not installed
        ("web_x", "saddle", "wikimedia", "installed", ""),  # not own
        ("own_b", "saddle", "own", "installed", "train"),   # already split
        ("own_b", "pedal", "own", "installed", ""),       # candidate, but bike used in train
    ]
    return pd.DataFrame(rows, columns=["bike_id", "label", "source", "context", "split"])


def test_candidates() -> None:
    assert candidates(frame()).tolist() == [True, False, False, False, False, True]


def test_bike_in_train_is_refused() -> None:
    df = frame()
    assert bikes_already_used(df, candidates(df)) == ["own_b"]
