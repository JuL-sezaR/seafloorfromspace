"""
Data of the soundings figure on the project page: the ridge error on one seed-0 test tile as depths are revealed inside
it. The computation is the one behind figures/s4_reveal.gif (demo_build.reveal_states). Needs the grids in data/.

    uv run python site/build_soundings.py     # -> site/data/soundings.js
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from demo_build import GIF_TILE, REVEAL_KS, pack, reveal_states, to_i16  # noqa: E402

SIDE = 231          # picture size: half of the 462 cells of a 2 degree tile

state, order, rr, cc, (r0, r1, c0, c1), _, _ = reveal_states()
row = (rr - r0) * SIDE // (r1 - r0)
col = (cc - c0) * SIDE // (c1 - c0)
cell = row * SIDE + col


def picture(err: np.ndarray) -> np.ndarray:
    """Mean error per picture cell in metres; NaN where no unrevealed sounding falls in it."""
    ok = np.isfinite(err)
    total = np.bincount(cell[ok], err[ok], SIDE * SIDE)
    count = np.bincount(cell[ok], minlength=SIDE * SIDE)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan).reshape(SIDE, SIDE)


arrays, rmse, shown = {}, {}, {}
for p in order:
    states = [state(p, k) for k in REVEAL_KS]
    arrays[p] = to_i16(np.stack([picture(err) for err, _, _ in states]), 0.1)      # units of 10 m
    rmse[p] = [round(m) for _, _, m in states]
    shown[p] = [int(rev.size) for _, rev, _ in states]
    last = states[-1][1]                                                           # in the order of revealing
    arrays[p + "_x"] = to_i16((cc[last] - c0 + 0.5) / (c1 - c0) * 10000)
    arrays[p + "_y"] = to_i16((rr[last] - r0 + 0.5) / (r1 - r0) * 10000)

meta = {"ks": list(REVEAL_KS), "side": SIDE, "rmse": rmse, "shown": shown, "lon": GIF_TILE[0], "lat": GIF_TILE[1]}
out = ROOT / "site/data/soundings.js"
out.write_text(f"window.SEAFLOOR_SOUNDINGS = {{meta: {json.dumps(meta)}, packed: {pack(arrays)}}};\n",
               encoding="utf-8", newline="\n")
print(out, out.stat().st_size, "bytes", {p: (v[0], v[-1]) for p, v in rmse.items()})
