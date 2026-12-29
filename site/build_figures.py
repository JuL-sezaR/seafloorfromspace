"""
Numbers of the three charts on the project page, read from the result files. Standard library only, so the
publishing workflow can run it: python3 site/build_figures.py <output folder>
"""
import json
import sys
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parents[1] / "results"


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def distance() -> dict:
    """Figure 2b of the report: test RMSE when training cells within d km of each test cell are removed."""
    res, classical, kriging = load("controlled_leakage"), load("controlled_leakage_classical"), load("review27_kriging_near")
    km = res["d_km"]
    series = {name: [round(mean(res["rmse"][name][f"{d:g}"])) for d in km] for name in ("ridge", "lgbm")}
    series["classical"] = [round(mean(classical["rmse"][f"{d:g}"])) if d <= 32 else None for d in km]
    series["kriging"] = [round(mean(kriging["remove"][str(draw)][f"{d:g}"]["kriging"] for draw in range(8))) for d in km]
    return {"km": km, "rmse": series}


def soundings() -> dict:
    """Ridge plus Gaussian process, mean over all test tiles and seeds 0-9."""
    s4 = load("s4_sparse_soundings")
    ks = [0, 10, 30, 100, 300, 1000]
    out = {p: [round(s4["monotone_k2"][f"Ridge | {p}"]["mean_rmse_by_K"][str(k)]) for k in ks] for p in ("scatter", "track")}
    return {"ks": ks, **out}


def aegean() -> dict:
    """Transfer to the Aegean Sea and the residual fit on local cells (mean over splits and draws)."""
    transfer, few, tracks = load("aegean_transfer"), load("aegean_fewshot"), load("aegean_fewshot_tracks")
    run = lambda key: round(mean(r["rmse"] for r in transfer["runs"][key]))
    fit = "transfer ridge + local residual ridge"
    ns = [100, 1000, 10000]
    return {
        "bars": {"local": run("R ridge (all)"), "lgbm": round(mean(few["rmse"]["transfer LightGBM"]["0"])),
                 "constant": run("R constant (Aegean train mean)"), "ridge": round(mean(few["rmse"]["transfer ridge"]["0"]))},
        "ns": ns,
        "random": [round(mean(few["rmse"][fit][str(n)])) for n in ns],
        "clustered": [round(mean(tracks["rmse"][fit][str(n)])) for n in ns],
    }


def build() -> dict:
    return {"distance": distance(), "soundings": soundings(), "aegean": aegean()}


if __name__ == "__main__":
    data = build()
    a = data["aegean"]
    assert a["bars"]["local"] < a["bars"]["ridge"], "local training should beat transfer"
    assert len(data["distance"]["km"]) == len(data["distance"]["rmse"]["ridge"])
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "site") / "data"
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures.js").write_text(f"window.SEAFLOOR_FIGURES = {json.dumps(data)};\n", encoding="utf-8", newline="\n")
