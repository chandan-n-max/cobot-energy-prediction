# Cobot energy prediction

Live demo: https://cobot-energy-prediction.streamlit.app

Can a simple formula predict how much electrical energy a collaborative robot uses for one movement, including movements it has never seen? And does a neural network do better?

I tested this on two Universal Robots arms: the UR10 (phase 1) and the UR3 (phase 2). The short answer: a simple formula works well inside one arm, and it does not carry over to the other arm without a large error.

## Why this matters

Energy per movement is a planning number. A robot cell that runs 20 hours a day has a power bill, a cooling load and a carbon figure, and all of them depend on how the arm moves. Good energy estimates let a planner compare two robot programmes before running either one on the line.

My background is product lifecycle management (PLM), where I worked with Dassault Systèmes tools on product and process data. Energy per operation is the kind of attribute that belongs in a digital twin of a production cell, next to cycle time and cost. This project is a small first check of whether that number can be estimated from motion data alone, without running every movement on the robot.

## Data

- **UR10:** 18 files from the Heredia, Schlette and Kjærgaard dataset (IEEE DataPort, DOI 10.21227/9wnt-8v86, CC BY 4.0). Movements were grouped by movement ID. 162 movements in the main set, plus 15 more from five files recorded every 0.02 seconds, used as an extra test.
- **UR3:** experiments 3 and 4 (12 files, 1,285 movements lasting 1.3 to 12 seconds), experiment 5 (40 movements, 20 to 60 seconds) and experiment 6 (4 movements, 564 seconds each). Source: the Experiments folder of the same dataset family (DOI 10.21227/xz5d-mg81, CC BY 4.0).

Energy per movement is voltage times current, summed over time (joules).

## Method

Each movement is described by seven numbers: its duration, and the average speed of each joint while it moves.

- **Formula:** linear regression on the seven inputs.
- **Physics-style baseline:** duration plus the distance each joint moves, with non-negative coefficients, so it cannot predict negative energy.
- **Neural network:** two hidden layers of 16 units, averaged over 20 random seeds.

Every model is tested on movements it did not train on. Confidence intervals come from resampling the test movements 1,000 times. Both arms use the same movement rule: a movement is a run of readings where some joint is moving, and it must last at least 0.4 seconds.

## Results

Errors are the average error in joules, with the average percentage error in brackets, and a 95% interval for the average.

| Test | Formula | Physics baseline | Neural network (20 seeds) |
|---|---|---|---|
| UR10, unseen motion type (9 rounds) | 211 J (75%), 188 to 234 | 82 J (25%), 71 to 96 | 79 J (28%), seeds 40 to 123 |
| UR10, unseen files (6 rounds) | 31 J (10%), 26 to 38 | 29 J (9%), 24 to 36 | 23 J (7%), seeds 22 to 25 |
| UR10, extra 0.02 s movements (15) | 234 J (41%), 175 to 277 | 155 J (27%), 112 to 191 | 246 J (43%), seeds 6 to 573 |
| UR10, motion-based, unseen files (6 rounds) | 22 J (16%), 19 to 27 | 20 J (9%), 17 to 25 | 22 J (19%), seeds 19 to 25 |
| UR3, unseen file (12 rounds) | 16 J (13%), 15 to 17 | 16 J (13%), 16 to 17 | 19 J (15%), seeds 18 to 21 |
| UR10 formula applied to UR3 (ID-based) | 647 J (618%) | 142 J (121%) | 712 J (681%) |
| UR10 motion-based applied to UR3 | 419 J (394%) | 143 J (122%) | 379 J (357%) |
| Train on UR3 exp 3 and 4, test exp 5 (20 to 60 s) | 196 J (10%), 147 to 245 | 1,309 J (55%) | 843 J (33%) |
| Train on UR3 exp 3, 4 and 5, test exp 6 (564 s) | 7,700 J (22%), 6,239 to 8,822 | 3,604 J (11%), 2,475 to 5,055 | 18,231 J (52%) |

## What the results say

- **Within one arm, the formula is a good first estimate.** On the UR3 it misses by about 13% on unseen files, and it stays good on movements 2 to 5 times longer than the training set (experiment 5).
- **A model trained on one arm does not carry over to the other.** The UR10 formula has a fixed offset of about 321 J per movement. The UR3's median movement uses about 106 J, so the offset alone overshoots by about three times. Matching the movement rule did not fix this.
- **The physics-style baseline helps on hard UR10 tests and fails on long UR3 movements.** On unseen motion types it is much better than the formula (82 J against 211 J). On long movements in experiment 5 it is far worse (1,309 J against 196 J). Its non-negative coefficients keep energy above zero, but they do not make it right for long movements.
- **The neural network is not reliable on these data.** Its results depend heavily on the random seed. Its 20-seed range on the unseen-motion test runs from 40 J to 123 J, and it is the least accurate model on the longest UR3 movements (experiment 6).
- **Single-joint movement is still unsolved.** None of the UR3 data contains sustained single-joint movement. Fewer than 1.1% of readings in any UR3 file show exactly one joint moving.

## Bug found during the work

The UR3 files in experiments 3 and 4 have 34 values per row, but the header lists 33 names. The first loader read columns by name, so every column after the mismatch was shifted by one. That produced false findings: broken timestamps, a constant robot current, a wrong voltage, and a claim that joint 6 moved alone in short bursts. The fix reads columns by position. The UR3 numbers in this README come from the corrected loader.

## Limits

- Two arms only. The UR3 results rest on 1,285 short movements plus 44 longer ones.
- The UR10 and UR3 datasets use different movement labels, so the movement boundaries are not identical. The shared rule (at least 0.4 seconds of motion) is a choice, not a physical fact.
- Energy during the pauses between movements is not included in the UR3 totals.
- The UR3 files are labelled UR3, not UR3e, although the dataset summary describes UR3e. This is not confirmed from the dataset page.
- Single-joint motion was not tested on either arm.

## How to run

**Notebook (Google Colab):** open `Cobot_Energy_Phase1_Phase2_v2.ipynb`, put `datasets.zip` and `Experiments.zip` in a Drive folder named `Cobot_Energy_Consumption`, and run the cells in order. Takes about 10 minutes.

**Demo (Streamlit):**

```
pip install -r requirements.txt
streamlit run app.py
```

Pick an arm, enter a movement duration and the average speed of each joint, and the app shows both estimates. The UR10 option is included to show the transfer problem. Do not use it for a UR3.

**Tests:**

```
pytest
```

The tests on made-up data always run. To also check the movement counts on the real data, set `COBOT_DATA_DIR` to the folder that holds the two zip files.

## Files

- `Cobot_Energy_Phase1_Phase2_v2.ipynb`: the Colab notebook, with both phases and the v2 checks.
- `cobot_energy/core.py`: shared functions for loading data and building movements, used by the demo and the tests.
- `app.py`: the Streamlit demo.
- `model_coefficients.json`: coefficients fitted on the full UR10 and UR3 training sets, used by the demo.
- `tests/test_core.py`: tests for the loaders, the movement rule and the baseline.
- `requirements.txt`, `pytest.ini`: setup.

## Status

Both phases are complete. The next steps are a single-joint dataset, if one can be found, and a short write-up.
