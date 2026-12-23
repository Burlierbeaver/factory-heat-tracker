"""A made-up steelworks with a known activity level, stored like real Landsat data."""
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from .heat import OFFSET, SCALE

SITE = {"name": "Demo steelworks (simulated)", "bbox": [0.0, 0.0, 0.054, 0.036],
        "polygon": [[0.010, 0.012], [0.044, 0.010], [0.046, 0.024], [0.012, 0.027]]}


def make(start="2018-01-01", end="2025-12-31", seed=0, linked=True):
    """Return (scenes, activity by day, year-on-year revenue change by quarter).

    linked=False makes revenue unrelated to activity, to check nothing is found.
    """
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, end)
    t = np.arange(len(days))
    walk = gaussian_filter(rng.standard_normal(len(days)), 110, mode="nearest")
    activity = pd.Series(np.clip(1 + 0.22 * walk / walk.std(), 0.25, None), days)

    shape = (134, 200)
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    land = gaussian_filter(rng.standard_normal(shape), 5)
    land = 1.5 * land / land.std()
    streets = 1.2 * ((xx % 14 < 2) | (yy % 11 < 2))
    water = yy < 26 + 6 * np.sin(xx / 30)
    furnace, roof = np.zeros(shape), np.zeros(shape)
    for _ in range(16):
        cx, cy = rng.uniform(46, 160), rng.uniform(46, 84)
        a, b = rng.uniform(4, 12), rng.uniform(2, 5)
        blob = np.exp(-(((xx - cx) / a) ** 2 + ((yy - cy) / b) ** 2))
        furnace += blob * rng.uniform(6, 20)
        roof += blob * rng.uniform(1, 4)

    dates, dn, qa = [], [], []
    for day in days[rng.integers(0, 8) :: 8]:
        season = np.sin(2 * np.pi * (day.day_of_year - 105) / 365.25)
        air = 285 + 13 * season + rng.normal(0, 3)
        k = air + land + streets + roof * (1 + 0.6 * season) + furnace * activity[day] + rng.normal(0, 0.6, shape)
        k = np.where(water, 281 + 8 * season + rng.normal(0, 0.3, shape), k)
        cover = rng.beta(0.6, 0.9)
        field = gaussian_filter(rng.standard_normal(shape), 14)
        cloud = field > np.quantile(field, 1 - cover)
        k = np.where(cloud, 262 + rng.normal(0, 2, shape), k)
        dates.append(str(day.date()))
        dn.append(np.round((k - OFFSET) / SCALE).astype(np.uint16))
        qa.append(((cloud << 3) | (water << 7) | (~cloud << 6)).astype(np.uint16))
    scenes = {"dates": np.array(dates), "dn": np.array(dn), "qa": np.array(qa)}

    level = activity.resample("QE").mean()
    yoy = np.log(level).diff(4).dropna()
    if not linked:
        yoy = pd.Series(rng.normal(0, yoy.std(), len(yoy)), yoy.index)
    revenue = 0.02 + 0.6 * yoy + rng.normal(0, 0.035, len(yoy))
    return scenes, activity, revenue.rename("revenue_yoy")
