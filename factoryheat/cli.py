import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .heat import is_water, polygon_mask, quarterly_change, series, to_kelvin, usable
from .nowcast import evaluate


def load_revenue(path):
    """CSV with quarter_end and revenue columns. Returns year-on-year log growth."""
    df = pd.read_csv(path, parse_dates=["quarter_end"]).set_index("quarter_end").sort_index()
    q = df["revenue"].resample("QE").last()
    return np.log(q).diff(4).dropna().rename("revenue_yoy")


def analyse(site, scenes, out, revenue=None, animate=True):
    from .plot import heat_gif, index_chart

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    k, ok, water = to_kelvin(scenes["dn"]), usable(scenes["qa"]), is_water(scenes["qa"])
    mask = polygon_mask(site["polygon"], site["bbox"], k.shape[1:])
    heat = series(scenes["dates"], k, ok, water, mask)
    print(f"{site['name']}: {len(heat)} of {len(k)} scenes clear enough")
    heat.rename_axis("date").to_csv(out / "heat.csv")
    result = None
    if revenue is not None:
        result = evaluate(quarterly_change(heat), revenue)
        print(f"  {result['quarters']} quarters forecast using only earlier quarters")
        print(f"  correlation {result['correlation']:.2f}, skill over past average {result['skill']:.0%}, "
              f"shuffle test p {'< 0.001' if result['p_value'] < 0.001 else '= %.3f' % result['p_value']}")
    index_chart(site["name"], heat, out / "index.png", None if result is None else result["table"])
    if animate:
        heat_gif(site["name"], scenes["dates"], k, ok, water, mask, site["bbox"], out / "heat.gif")
    print(f"  results in {out}/")
    return heat, result


def main(argv=None):
    ap = argparse.ArgumentParser(description="Track factory heat from space.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="run on a simulated site, no download")
    d.add_argument("--unlinked", action="store_true", help="make revenue random: the test should find nothing")
    f = sub.add_parser("fetch", help="download real Landsat scenes (needs the 'live' extra)")
    f.add_argument("site")
    f.add_argument("--start", default="2018-01-01")
    f.add_argument("--end", required=True)
    f.add_argument("--save", default="cache/scenes.npz")
    r = sub.add_parser("analyse")
    r.add_argument("site")
    r.add_argument("--scenes", default="cache/scenes.npz")
    r.add_argument("--revenue", help="CSV with quarter_end,revenue")
    for p in (d, r):
        p.add_argument("--out", default="out")
        p.add_argument("--no-gif", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "demo":
        from .demo import SITE, make

        scenes, _, revenue = make(linked=not a.unlinked)
        analyse(SITE, scenes, a.out, revenue, not a.no_gif)
    elif a.cmd == "fetch":
        from .landsat import fetch, load_site

        Path(a.save).parent.mkdir(parents=True, exist_ok=True)
        fetch(load_site(a.site), a.start, a.end, a.save)
    else:
        from .landsat import load_site

        analyse(load_site(a.site), dict(np.load(a.scenes)), a.out,
                load_revenue(a.revenue) if a.revenue else None, not a.no_gif)


if __name__ == "__main__":
    main()
