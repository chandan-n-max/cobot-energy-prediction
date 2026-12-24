"""Tests for the cobot energy functions.

The first four tests build small made-up data, so they run anywhere.
The last test needs the real data; it runs only when COBOT_DATA_DIR points to a folder that holds
datasets.zip and Experiments.zip. Otherwise it is skipped.
"""

import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cobot_energy import core


def make_ur10_frame(ids):
    """A tiny UR10-style table: one row per reading, 0.01 s apart, with the given movement IDs."""
    n = len(ids)
    df = pd.DataFrame({"t1": np.arange(n) * 0.01, "ID": ids, "V": np.full(n, 48.0), "I": np.full(n, 2.0)})
    for j in range(1, 7):
        df[f"dq{j}"] = 0.5
    return df


def test_id_blocks_splits_on_movement_id():
    ids = [1] * 10 + [2] * 10
    rows = core.id_blocks(make_ur10_frame(ids), "toy.csv")
    assert [r["movement_id"] for r in rows] == [1, 2]
    # 10 readings of 48 V x 2 A = 96 W for 0.09 s from first to last reading
    assert rows[0]["energy_J"] == pytest.approx(96 * 0.09, rel=1e-6)
    assert rows[0]["mean_abs_dq1"] == pytest.approx(0.5)


def test_id_blocks_drops_very_short_runs():
    rows = core.id_blocks(make_ur10_frame([1, 1, 2, 2, 2, 2]), "toy.csv")
    assert [r["movement_id"] for r in rows] == [2]   # the run of 2 readings is dropped


def test_motion_segments_respects_minimum_duration():
    t = np.arange(200) * 0.01
    qd = np.zeros((200, 6))
    qd[10:12, 0] = 1.0        # 2 readings, 0.01 s: too short, dropped
    qd[50:120, 2] = 1.0       # 70 readings, 0.69 s: kept
    power = np.full(200, 100.0)
    rows = core.motion_segments(t, qd, power, "toy")
    assert len(rows) == 1
    assert rows[0]["duration_s"] == pytest.approx(0.69, abs=1e-9)


def test_read_exp34_reads_by_position_not_by_header():
    # 33 header names, but every data row has 34 values, as in the real experiment 3 and 4 files
    header = ";".join(f"h{i}" for i in range(33))
    row = [0.1 * i for i in range(34)]
    row[25] = 1.2   # robot current, position 25
    row[26] = 47.9  # robot voltage, position 26
    row[7] = 0.3    # first joint speed, position 7
    text = header + "\n" + ";".join(str(v) for v in row) + "\n"
    d = core.read_exp34(text.encode())
    assert d["current"][0] == pytest.approx(1.2)
    assert d["voltage"][0] == pytest.approx(47.9)
    assert d["qd"][0, 0] == pytest.approx(0.3)


def test_physics_baseline_never_predicts_negative_coefficients():
    rng = np.random.default_rng(0)
    n = 60
    train = pd.DataFrame({"duration_s": rng.uniform(1, 10, n)})
    for j in range(1, 7):
        train[f"mean_abs_dq{j}"] = rng.uniform(0, 1, n)
    train["energy_J"] = rng.uniform(50, 500, n)
    coef = core.phys_fit(train)
    assert coef.shape == (7,)
    assert (coef >= 0).all()


@pytest.mark.skipif("COBOT_DATA_DIR" not in os.environ, reason="needs the real datasets")
def test_real_data_movement_counts():
    folder = Path(os.environ["COBOT_DATA_DIR"])
    ur10_id, ur10_motion, extra = [], [], []
    for name, raw in core.read_zip_csvs(folder / "datasets.zip", r"UR10_").items():
        df = pd.read_csv(io.BytesIO(raw))
        base = os.path.basename(name)
        if len(df) == 4500:
            ur10_id += core.id_blocks(df, base)
            ur10_motion += core.motion_segments(df["t1"].to_numpy(float), df[core.DQ].abs().to_numpy(float),
                                                (df["V"] * df["I"]).to_numpy(float), base)
        if len(df) == 1500:
            extra += core.id_blocks(df, base)
    exp34 = []
    for name, raw in core.read_zip_csvs(folder / "Experiments.zip", r"exp[34]/").items():
        exp34 += core.movements_exp34(core.read_exp34(raw), os.path.basename(name))
    assert len(ur10_id) == 162
    assert len(ur10_motion) == 229
    assert len(extra) == 15
    assert len(exp34) == 1285
