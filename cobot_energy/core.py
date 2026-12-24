"""Shared functions for the cobot energy project.

The Colab notebook keeps its own copy of these functions, so it runs on its own.
This module is used by the Streamlit demo (app.py) and the tests.
"""

import io
import re
import zipfile

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.linear_model import LinearRegression

# Joint speed columns in the UR10 files and in UR3 experiments 5 and 6
DQ = [f"dq{j}" for j in range(1, 7)]
# The seven inputs to the formula: duration and average speed of each joint
FEATS = ["duration_s"] + [f"mean_abs_dq{j}" for j in range(1, 7)]

MIN_DUR = 0.4            # shortest movement kept, in seconds, for both arms
SPEED_THRESHOLD = 0.01   # a joint counts as moving above this speed (rad/s)

# numpy 2 renamed trapz to trapezoid; this works with either version
trapezoid = getattr(np, "trapezoid", None) or np.trapz


def read_zip_csvs(zip_path, pattern):
    """Return {file name: raw bytes} for CSV files in a zip whose path matches the pattern."""
    found = {}
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if name.lower().endswith(".csv") and "__MACOSX" not in name and re.search(pattern, name):
                found[name] = z.read(name)
    return dict(sorted(found.items()))


def id_blocks(df, file_name):
    """One movement = a run of consecutive rows with the same movement ID (UR10 and UR3 exp5/6)."""
    t = df["t1"].to_numpy(float)
    ids = df["ID"].to_numpy()
    power = df["V"].to_numpy(float) * df["I"].to_numpy(float)   # watts = volts x amps
    dq = df[DQ].abs().to_numpy(float)
    cuts = np.r_[0, np.flatnonzero(np.diff(ids) != 0) + 1, len(ids)]
    rows = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a < 3:
            continue
        s = slice(a, b)
        rows.append(dict(file=file_name, movement_id=int(ids[a]), duration_s=float(t[b - 1] - t[a]),
                         energy_J=float(trapezoid(power[s], t[s])),
                         **{f"mean_abs_dq{j + 1}": float(dq[s, j].mean()) for j in range(6)}))
    return rows


def motion_segments(t, qd, power, file_name):
    """One movement = a run of readings where at least one joint moves faster than SPEED_THRESHOLD.

    Runs shorter than MIN_DUR seconds are dropped. Used for UR10 (0.01 s readings)
    and UR3 experiments 3 and 4 (0.1 s readings).
    """
    idx = np.flatnonzero((qd > SPEED_THRESHOLD).any(axis=1))
    rows = []
    if idx.size == 0:
        return rows
    for b in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
        s = slice(b[0], b[-1] + 1)
        dur = float(t[b[-1]] - t[b[0]])
        if dur < MIN_DUR - 1e-9:
            continue
        rows.append(dict(file=file_name, duration_s=dur,
                         energy_J=float(trapezoid(power[s], t[s])),
                         **{f"mean_abs_dq{j + 1}": float(qd[s, j].mean()) for j in range(6)}))
    return rows


def read_exp34(raw_bytes):
    """Read a UR3 experiment 3 or 4 file by column POSITION.

    The header has 33 names but each row has 34 values, so reading by name shifts every column.
    Field 0 is time, 7 to 12 are joint speeds, 25 is robot current and 26 is robot voltage.
    """
    raw = pd.read_csv(io.BytesIO(raw_bytes), sep=";", header=None, skiprows=1)
    return dict(t=raw[0].to_numpy(float),
                qd=raw[[7, 8, 9, 10, 11, 12]].abs().to_numpy(float),
                current=raw[25].to_numpy(float),
                voltage=raw[26].to_numpy(float))


def movements_exp34(d, file_name):
    """Movements from one experiment 3 or 4 file, with energy = voltage x current over time."""
    return motion_segments(d["t"], d["qd"], d["voltage"] * d["current"], file_name)


def phys_matrix(df):
    """Physics-style inputs: duration, and each joint's speed multiplied by duration (distance moved)."""
    T = df["duration_s"].to_numpy(float)
    travel = np.column_stack([df[f"mean_abs_dq{j}"].to_numpy(float) * T for j in range(1, 7)])
    return np.column_stack([T, travel])


def phys_fit(train):
    """Fit the physics-style baseline with non-negative least squares (no negative coefficients)."""
    X = phys_matrix(train)
    y = train.energy_J.to_numpy(float)
    scale = np.abs(X).max(axis=0)
    scale[scale == 0] = 1
    coef, _ = nnls(X / scale, y)
    return coef / scale


def phys_predict(coef, df):
    return phys_matrix(df) @ coef


def fit_formula(train):
    """The simple formula: linear regression on the seven inputs."""
    return LinearRegression().fit(train[FEATS], train.energy_J)
