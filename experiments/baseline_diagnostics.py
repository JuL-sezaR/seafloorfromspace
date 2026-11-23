"""
Diagnostics for Baseline 1 on seed 0 (report notes 7.1). Analysis only: nothing here is a model result.

1. Test RMSE of Baseline 1 by distance from each test cell to the nearest train cell.
2. "Oracle" check: the sounding trend built from ALL labels (including test). This is cheating, used only
   to see how much of Baseline 1's error comes from extrapolating the trend into held-out tiles rather than
   from the gravity term.

    python -m experiments.baseline_diagnostics
"""
import numpy as np
from scipy.ndimage import distance_transform_edt

from src.evaluate import by_group, metrics, print_table
from src.linear_baseline import add_gravity, read, sounding_trend
from src.split import ROLE_TEST, ROLE_TRAIN, load_labels, load_roles

depth, labelled, t = load_labels()
depth = depth.astype("float64")
g = read("grav_bp_480m.tif")
role = load_roles(0)
train, test = role == ROLE_TRAIN, role == ROLE_TEST

# 1) honest Baseline 1: error vs distance to the nearest train cell
trend = sounding_trend(depth, role, t)
pred, coef = add_gravity(depth, role, trend, g)
dist = distance_transform_edt(~train, sampling=(0.4787, 0.4787 * np.cos(np.radians(21.5))))  # km, approx.
names = np.array(["16-30 km", "30-60 km", "60-100 km", "> 100 km"])[np.digitize(dist[test], [30, 60, 100])]
print("1) Baseline 1 test error by distance to the nearest TRAIN cell (seed 0):")
print_table(by_group(depth[test], pred[test], names))
print(f"share of test cells farther than 60 km from any train cell: {np.mean(dist[test] > 60):.0%}")

# 2) oracle trend from ALL labels; gravity coefficients still fitted on train cells only
role_all = np.where(labelled, ROLE_TRAIN, -1).astype("int8")
trend_all = sounding_trend(depth, role_all, t)
pred_o, coef_o = add_gravity(depth, role, trend_all, g)
print("\n2) test cells, oracle trend from ALL labels (cheating, diagnostic only):")
print_table({"oracle trend only": metrics(depth[test], trend_all[test]),
             "oracle trend + k * g_bp": metrics(depth[test], pred_o[test])})
print("k with honest trend:", np.round(coef, 2), " k with oracle trend:", np.round(coef_o, 2))

from src.evaluate import save_runs
save_runs("baseline_diagnostics", {}, seed=0,
          by_distance_to_train=by_group(depth[test], pred[test], names),
          share_test_cells_beyond_60km=float(np.mean(dist[test] > 60)),
          oracle={"oracle trend only": metrics(depth[test], trend_all[test]),
                  "oracle trend + k * g_bp": metrics(depth[test], pred_o[test])},
          coefficients={"honest [a, k]": np.asarray(coef).tolist(), "oracle [a, k]": np.asarray(coef_o).tolist()})
