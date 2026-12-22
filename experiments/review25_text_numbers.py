"""
Small results quoted only in the text of the report, from stored predictions and the data (no training).

1. Figure 4d (4f since v17): offset of the predictions along the ship track (seed 0, test cells). The mean error is the wrong level, the SD of the
   error around it is the wrong shape.
2. Holdout seeds: pooled RMSE on tiles that were test tiles in the development seeds before, and on tiles never tested before.
3. Labels: median depth difference of neighbouring labelled cells, shares of shallow and deep water in labelled and other sea cells
   (GEBCO).

    .venv/Scripts/python.exe experiments/review25_text_numbers.py     # a few seconds, writes results/review25_text_numbers.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.split import load_labels  # noqa: E402
from src.linear_baseline import read  # noqa: E402

ROW = 4298                          # the row of Figure 4d, in the test tile 28-26 W, 14-16 N


def main():
    depth, _, t = load_labels()
    a = np.load(ROOT / "results/main_preds.npz")
    b = np.load(ROOT / "results/context_vs_pointwise_preds.npz")
    flat = a["s0_flat"]
    assert np.array_equal(flat, b["s0_flat"])
    r, c = np.divmod(flat, depth.shape[1])
    lon, lat = t.c + t.a * (c + 0.5), t.f + t.e * (r + 0.5)
    s = np.flatnonzero((lon >= -28) & (lon < -26) & (lat >= 14) & (lat < 16) & (r == ROW))
    s = s[np.argsort(c[s])]
    run = max(np.split(s, np.flatnonzero(np.diff(c[s]) > 1) + 1), key=len)      # longest run without a gap
    y = depth[r[run], c[run]].astype(float)
    out = {"cells": int(len(run)), "latitude": float(lat[run[0]]), "models": {}}
    for name, p in (("Classical", a["s0_linear"]), ("Ridge", a["s0_ridge"]), ("LightGBM", a["s0_lgbm"]), ("Ridge + MLP", b["s0_pointwise"])):
        e = p[run].astype(float) - y
        out["models"][name] = {"mean error": float(e.mean()), "sd of error": float(e.std(ddof=1)), "share too shallow": float((e > 0).mean())}
        print(f"{name:12s} mean error {e.mean():6.0f} m, SD {e.std(ddof=1):4.0f} m, too shallow on {100 * (e > 0).mean():.1f}% of the cells")
    # 2. tiles of the holdout seeds, split by whether a development seed had tested them
    h = np.load(ROOT / "results/holdout_preds.npz")

    def tile(f):
        rr, cc = np.divmod(f, depth.shape[1])
        return np.floor((t.f + t.e * (rr + 0.5)) / 2).astype(int) * 1000 + np.floor((t.c + t.a * (cc + 0.5)) / 2).astype(int)

    old = np.unique(np.concatenate([np.unique(tile(a[f"s{s}_flat"])) for s in range(10)]))
    out2 = {}
    for name, m in (("Classical", "linear"), ("Ridge", "ridge"), ("LightGBM", "lgbm"), ("Ridge + MLP", "pointwise"), ("Ridge + U-Net", "unet")):
        e = [(h[f"s{s}_{m}"].astype(float) - depth.ravel()[h[f"s{s}_flat"]], np.isin(tile(h[f"s{s}_flat"]), old)) for s in range(10, 15)]
        out2[name] = {k: float(np.sqrt(np.mean(np.concatenate([x[q == v] for x, q in e]) ** 2))) for k, v in (("tested before", True), ("never tested before", False))}
        print(f"{name:14s} RMSE {out2[name]['tested before']:4.0f} m on tiles tested before, {out2[name]['never tested before']:4.0f} m on new tiles")
    lab = labels()
    print(json.dumps(lab, indent=1))
    (ROOT / "results/review25_text_numbers.json").write_text(json.dumps({"figure 4d": out, "holdout tiles": out2, "labels": lab}, indent=1), encoding="utf-8")


def labels():
    depth, lab, _ = load_labels()
    lab = lab.astype(bool)
    g = read("gebco_480m.tif")
    other = np.isfinite(g) & (g < 0) & ~lab
    dx = np.abs(np.diff(depth, axis=1))[lab[:, 1:] & lab[:, :-1]]
    dy = np.abs(np.diff(depth, axis=0))[lab[1:] & lab[:-1]]
    share = lambda f: {"labelled": float(f(depth[lab]).mean()), "other sea cells (GEBCO)": float(f(g[other]).mean())}
    return {"cells": int(lab.sum()), "median difference of neighbours (m)": float(np.median(np.concatenate([dx, dy]))),
            "share shallower than 200 m": share(lambda v: v > -200), "share deeper than 5 km": share(lambda v: v < -5000)}


if __name__ == "__main__":
    main()
