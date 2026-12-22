"""
Review 15 (descriptive, post hoc). Two facts used to explain why geology helps on this margin, over all labelled
cells: (a) correlation between free-air gravity and depth where sediment is thin (< 1 km) and thick (> 4 km);
(b) median depth, sediment thickness and distance to the coast by quartile of crustal age.

    python -m experiments.review15_gravity_sediment_link   # -> results/review15_gravity_sediment_link.json
"""
import json

import numpy as np

from src.dataset import load_cells
from src.evaluate import RESULTS


def main():
    c = {k: load_cells()[k].astype("float64") for k in ("depth", "grav", "sed", "age", "dist_coast")}
    out = {"corr_gravity_depth": {}, "by_age_quartile": []}
    for name, m in (("sediment < 1 km", c["sed"] < 1000), ("sediment > 4 km", c["sed"] > 4000)):
        out["corr_gravity_depth"][name] = {"cells": int(m.sum()), "r": float(np.corrcoef(c["grav"][m], c["depth"][m])[0, 1])}
    ok = np.isfinite(c["age"])
    q = np.quantile(c["age"][ok], [0, 0.25, 0.5, 0.75, 1])
    for lo, hi in zip(q, q[1:]):
        m = ok & (c["age"] >= lo) & (c["age"] <= hi)
        out["by_age_quartile"].append({"age_ma": [float(lo), float(hi)], **{f"median_{k}": float(np.nanmedian(c[k][m]))
                                                                           for k in ("depth", "sed", "dist_coast")}})
    print(json.dumps(out, indent=1))
    (RESULTS / "review15_gravity_sediment_link.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
