"""Streamlit demo: estimate the energy of one robot movement.

Run with:  streamlit run app.py
"""

import json
from pathlib import Path

import numpy as np
import streamlit as st

COEF = json.loads((Path(__file__).parent / "model_coefficients.json").read_text())

st.set_page_config(page_title="Cobot energy estimate", layout="centered")
st.title("Cobot energy estimate")
st.write(
    "Estimate the electrical energy one movement of a Universal Robots arm uses. "
    "Enter how long the movement lasts and how fast each joint moves."
)

arm = st.radio("Robot arm", ["UR3", "UR10"], horizontal=True)
model = COEF[arm]

if arm == "UR10":
    st.warning(
        "The UR10 model was trained on UR10 movements only. Applied to the UR3 it was off by more than "
        "600% in our tests, so do not use it for a UR3."
    )
else:
    st.info(
        f"The UR3 model was trained on {model['n_train']:,} movements from UR3 experiments 3 and 4, "
        "lasting 1.3 to 12 seconds. Results for much longer movements are less reliable."
    )

duration = st.number_input("Movement duration (seconds)", min_value=0.4, max_value=600.0,
                           value=5.0, step=0.1)

st.write("Average speed of each joint while the movement runs (rad/s, ignoring direction):")
cols = st.columns(3)
speeds = []
for j in range(6):
    with cols[j % 3]:
        speeds.append(st.number_input(f"Joint {j + 1}", min_value=0.0, max_value=3.0,
                                      value=0.3, step=0.01, key=f"{arm}-joint-{j}"))

# The formula: intercept + one coefficient per input (duration, then the six joint speeds)
x = np.array([duration] + speeds)
formula = model["formula_intercept"] + float(np.dot(model["formula_coef"], x))

# The physics-style baseline: duration and the distance each joint moves (speed x duration)
phys_x = np.array([duration] + [s * duration for s in speeds])
physics = float(np.dot(model["physics_coef"], phys_x))

st.subheader("Estimated energy")
col1, col2 = st.columns(2)
col1.metric("Formula (linear)", f"{max(formula, 0):,.0f} J",
            help="Can go negative for unusual inputs; shown as 0 here.")
col2.metric("Physics-style baseline", f"{physics:,.0f} J",
            help="Uses non-negative coefficients, so it never goes below 0.")

if formula < 0:
    st.caption("The formula gave a negative value for these inputs, so it is outside what it can handle.")

st.caption(
    f"Training data: {model['n_train']:,} movements, median energy {model['median_energy_J']:,.0f} J. "
    "A joule is one watt for one second. Energy is voltage times current, summed over the movement."
)
