"""Turn thermal scenes into a heat index for one site."""
import numpy as np
import pandas as pd

# Landsat Collection 2 Level-2 surface temperature: kelvin = DN * SCALE + OFFSET, 0 = no data
SCALE, OFFSET = 0.00341802, 149.0
# QA_PIXEL bits: fill, dilated cloud, cirrus, cloud, cloud shadow, snow
BAD_BITS = sum(1 << b for b in (0, 1, 2, 3, 4, 5))
WATER_BIT = 1 << 7


def to_kelvin(dn):
    dn = np.asarray(dn)
    return np.where(dn == 0, np.nan, dn * SCALE + OFFSET)


def usable(qa):
    return (np.asarray(qa).astype(int) & BAD_BITS) == 0


def is_water(qa):
    return (np.asarray(qa).astype(int) & WATER_BIT) != 0


def polygon_mask(polygon, bbox, shape):
    """True for grid cells whose centre is inside a lon/lat polygon."""
    from matplotlib.path import Path

    west, south, east, north = bbox
    h, w = shape
    lon = west + (np.arange(w) + 0.5) * (east - west) / w
    lat = north - (np.arange(h) + 0.5) * (north - south) / h
    pts = np.column_stack([a.ravel() for a in np.meshgrid(lon, lat)])
    return Path(polygon).contains_points(pts).reshape(shape)


def scene_index(kelvin, ok, water, site, min_clear=0.6, min_background=200):
    """How many kelvin the site runs above the land around it. NaN if too cloudy.

    Subtracting same-day surroundings removes weather and most of the season.
    Only heat above the background counts, so cool yards do not cancel furnaces.
    """
    ok = ok & np.isfinite(kelvin)
    inside, around = ok & site, ok & ~site & ~water
    if inside.sum() < min_clear * site.sum() or around.sum() < min_background:
        return np.nan
    return float(np.clip(kelvin[inside] - np.median(kelvin[around]), 0, None).mean())


def series(dates, kelvin, ok, water, site):
    v = [scene_index(*s, site) for s in zip(kelvin, ok, water)]
    return pd.Series(v, pd.DatetimeIndex(dates), name="heat").dropna().sort_index()


def quarterly_change(heat, min_scenes=2):
    """Year-on-year log change in the quarterly median.

    Comparing with the same quarter a year earlier removes the seasonal pattern
    left over from sun on dark roofs.
    """
    g = heat.resample("QE")
    q = g.median().where(g.count() >= min_scenes)
    return np.log(q).diff(4).dropna().rename("heat_yoy")
