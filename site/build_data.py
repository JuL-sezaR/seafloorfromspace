"""
Data of the two maps on the project page. Nothing is trained: the predictions are read from demo/index.html (made by
demo_build.py), and GEBCO_2026 is cut to the same test tiles of seed 0.

    uv run python site/build_data.py      # -> site/data/map.js, site/data/compare.js
"""
import base64
import json
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from demo_build import NODATA, pack, quant, to_i16  # noqa: E402

page = (ROOT / "demo/index.html").read_text(encoding="utf-8")
line = page[page.index("const DATA = "):page.index("const CHECK")]
DATA = json.loads(re.sub(r"([{ ])(map|map_meta|tiles|tiles_meta): ", r'\1"\2": ', line[len("const DATA = "):].strip().rstrip(";")))


def unpack(spec):
    raw = zlib.decompress(base64.b64decode(spec["data"]))
    return {l["name"]: np.frombuffer(raw, l["dtype"], int(np.prod(l["shape"])), l["offset"]).reshape(l["shape"]) for l in spec["layout"]}


def write(name, meta, arrays):
    out = ROOT / "site/data" / f"{name}.js"
    out.write_text(f"window.SEAFLOOR_{name.upper()} = {{meta: {json.dumps(meta)}, packed: {pack(arrays)}}};\n", encoding="utf-8", newline="\n")
    print(out.name, f"{out.stat().st_size / 1e6:.1f} MB")


m, tiles, info = unpack(DATA["map"]), unpack(DATA["tiles"]), DATA["tiles_meta"]
write("map", DATA["map_meta"], {k: m[k] for k in ("pred", "gebco", "dist", "half", "flags")})

arrays, meta = {}, []
with rasterio.open(ROOT / "data/gebco_480m.tif") as g, rasterio.open(ROOT / "data/depth_480m.tif") as d:
    for k, t in enumerate(info):
        c0 = round((t["lon"] - g.transform.c) / g.transform.a)
        r0 = round((t["lat"] + 2 - g.transform.f) / g.transform.e)
        win = rasterio.windows.Window(c0, r0, t["cols"], t["rows"])
        truth, cls, mlp = (tiles[f"t{k}_{n}"] for n in ("truth", "classical", "mlp"))
        depth = d.read(1, window=win, masked=True).filled(np.nan)
        s = truth != NODATA
        assert np.nanmax(np.abs(depth[s] - truth[s] * 10.0)) <= 5.5, "the window does not match the tile"
        geb = g.read(1, window=win, masked=True).filled(np.nan)
        sea = (cls != NODATA) & (mlp != NODATA) & np.isfinite(geb)
        rms = lambda a, b: float(np.sqrt(np.mean((a * 10.0 - b) ** 2)))  # noqa: E731
        n = s & sea
        row = {"lon": t["lon"], "lat": t["lat"], "rows": t["rows"], "cols": t["cols"],
               "ship": {"n": int(n.sum()), "classical": t["rmse_classical"], "mlp": t["rmse_mlp"]},
               "gebco": {"n": int(sea.sum()), "classical": rms(cls[sea], geb[sea]), "mlp": rms(mlp[sea], geb[sea])}}
        for key in ("classical", "mlp"):      # the stored errors must follow from the stored maps (which are rounded to 10 m)
            assert abs(rms({"classical": cls, "mlp": mlp}[key][n], truth[n] * 10.0) - row["ship"][key]) < 1.0
        meta.append(row)
        arrays |= {f"t{k}_truth": truth, f"t{k}_classical": cls, f"t{k}_mlp": mlp,
                   f"t{k}_gebco": quant(to_i16(np.where(cls != NODATA, geb, np.nan)))}
        print(t["lon"], t["lat"], {a: {b: round(v) for b, v in row[a].items()} for a in ("ship", "gebco")})
total = {a: {b: float(np.sqrt(sum(t[a]["n"] * t[a][b] ** 2 for t in meta) / sum(t[a]["n"] for t in meta))) for b in ("classical", "mlp")} for a in ("ship", "gebco")}
print("all tiles", total)
arrays["overview"] = m["pred"][::8, ::8]
arrays["overview_flags"] = m["flags"][::8, ::8]
write("compare", {"tiles": meta, "all": total, "extent": DATA["map_meta"]["extent"], "overview": list(arrays["overview"].shape)}, arrays)
