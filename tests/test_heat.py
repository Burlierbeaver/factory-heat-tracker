import numpy as np
import pandas as pd
import pytest

from factoryheat import landsat
from factoryheat.demo import SITE, make
from factoryheat.heat import (is_water, polygon_mask, quarterly_change, scene_index, series, to_kelvin, usable)
from factoryheat.nowcast import evaluate


@pytest.fixture(scope="module")
def demo():
    return make(seed=1)


def heat_of(scenes):
    k = to_kelvin(scenes["dn"])
    mask = polygon_mask(SITE["polygon"], SITE["bbox"], k.shape[1:])
    return series(scenes["dates"], k, usable(scenes["qa"]), is_water(scenes["qa"]), mask)


def test_usgs_worked_example():
    assert to_kelvin(44947) == pytest.approx(302.6, abs=0.05)  # example from the USGS FAQ
    assert np.isnan(to_kelvin(0))


def test_quality_bits():
    assert list(usable([1 << 6, 1 << 3, 1 << 4, 1])) == [True, False, False, False]
    assert is_water([1 << 7])[0]


def test_polygon_mask_orientation():
    m = polygon_mask([[0, 0.5], [0.5, 0.5], [0.5, 1], [0, 1]], [0, 0, 1, 1], (10, 10))
    assert m[:5, :5].all() and m.sum() == 25  # north-west corner is the top left


def test_index_ignores_a_hotter_day():
    site = np.zeros((40, 40), bool)
    site[10:20, 10:20] = True
    k = np.full((40, 40), 290.0)
    k[site] += 7
    ok, water = np.ones_like(site), np.zeros_like(site)
    assert scene_index(k, ok, water, site) == pytest.approx(7)
    assert scene_index(k + 15, ok, water, site) == pytest.approx(7)
    assert np.isnan(scene_index(k, ok & ~site, water, site))  # site under cloud


def test_recovers_hidden_activity(demo):
    scenes, activity, _ = demo
    heat = heat_of(scenes)
    truth = np.log(activity.resample("QE").mean()).diff(4).dropna()
    got = quarterly_change(heat)
    assert got.corr(truth) > 0.9


def test_finds_a_real_link_and_not_a_fake_one(demo):
    scenes, _, revenue = demo
    x = quarterly_change(heat_of(scenes))
    assert evaluate(x, revenue, shuffles=300)["p_value"] < 0.05
    rng = np.random.default_rng(0)
    p = [evaluate(x, pd.Series(rng.normal(size=len(revenue)), revenue.index), shuffles=60)["p_value"] for _ in range(60)]
    assert np.mean(np.array(p) < 0.05) < 0.15


def test_forecast_never_sees_the_future(demo):
    scenes, _, revenue = demo
    x = quarterly_change(heat_of(scenes))
    a = evaluate(x, revenue, shuffles=1)["table"].forecast
    late = revenue.copy()
    late.iloc[-3:] += 5
    b = evaluate(x, late, shuffles=1)["table"].forecast
    assert np.allclose(a.iloc[:-2], b.iloc[:-2], equal_nan=True)


def test_search_follows_pages_and_skips_scenes_without_temperature():
    class Reply:
        def __init__(self, d): self.d = d
        def raise_for_status(self): pass
        def json(self): return self.d

    item = lambda i, *a: {"id": i, "assets": dict.fromkeys(a, {"href": "x"})}
    pages = [{"features": [item("a", "lwir11", "qa_pixel"), item("b", "qa_pixel")],
              "links": [{"rel": "next", "href": landsat.STAC, "body": {"token": "2"}}]},
             {"features": [item("c", "lwir11", "qa_pixel")], "links": []}]
    sent = []

    class Http:
        def post(self, url, json, timeout):
            sent.append(json)
            return Reply(pages[len(sent) - 1])

    got = landsat.search([0, 0, 1, 1], "2024-01-01", "2024-02-01", session=Http())
    assert [i["id"] for i in got] == ["a", "c"]
    assert sent[1]["token"] == "2" and sent[1]["collections"] == ["landsat-c2-l2"]


def test_read_lines_up_with_the_grid(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin
    from rasterio.warp import transform

    bbox = [-87.36, 41.61, -87.34, 41.625]
    lon, lat = -87.355, 41.62  # upper left part of the box
    (x,), (y,) = transform("EPSG:4326", "EPSG:32616", [lon], [lat])
    data = np.ones((400, 400), np.uint16)
    data[195:206, 195:206] = 9
    with rasterio.open(tmp_path / "t.tif", "w", driver="GTiff", width=400, height=400, count=1, dtype="uint16",
                       crs="EPSG:32616", transform=from_origin(x - 6015, y + 6015, 30, 30)) as f:
        f.write(data, 1)
    shape = landsat.grid_shape(bbox)
    got = landsat.read(str(tmp_path / "t.tif"), bbox, shape)
    assert got.shape == shape
    r, c = np.argwhere(got == 9).mean(axis=0)
    assert r / shape[0] == pytest.approx((bbox[3] - lat) / (bbox[3] - bbox[1]), abs=0.03)
    assert c / shape[1] == pytest.approx((lon - bbox[0]) / (bbox[2] - bbox[0]), abs=0.03)
