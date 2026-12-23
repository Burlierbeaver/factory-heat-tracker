"""Download Landsat 8/9 thermal scenes from Microsoft Planetary Computer (no key needed)."""
import json
import time

import numpy as np

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
TOKEN = "https://planetarycomputer.microsoft.com/api/sas/v1/token/landsat-c2-l2"


def load_site(path):
    with open(path) as f:
        return json.load(f)


def search(bbox, start, end, max_cloud=60, session=None):
    import requests

    http = session or requests
    body = {"collections": ["landsat-c2-l2"], "bbox": list(bbox), "datetime": f"{start}/{end}", "limit": 200,
            "query": {"platform": {"in": ["landsat-8", "landsat-9"]}, "eo:cloud_cover": {"lt": max_cloud}}}
    url, items = STAC, []
    while url:
        r = http.post(url, json=body, timeout=60)
        r.raise_for_status()
        page = r.json()
        items += page["features"]
        nxt = next((l for l in page.get("links", []) if l["rel"] == "next"), None)
        url = nxt["href"] if nxt else None
        if nxt and nxt.get("body"):
            body = {**body, **nxt["body"]}
    # Some scenes have no surface temperature band.
    return [i for i in items if "lwir11" in i["assets"] and "qa_pixel" in i["assets"]]


def grid_shape(bbox, metres=30):
    west, south, east, north = bbox
    lat = np.radians((south + north) / 2)
    return round((north - south) * 111_320 / metres), round((east - west) * 111_320 * np.cos(lat) / metres)


def read(url, bbox, shape):
    """Read one band on a fixed lon/lat grid, so every scene lines up."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_bounds
    from rasterio.vrt import WarpedVRT

    h, w = shape
    with rasterio.open(url) as src, WarpedVRT(
        src, crs="EPSG:4326", transform=from_bounds(*bbox, w, h), width=w, height=h,
        resampling=Resampling.nearest) as vrt:
        return vrt.read(1)


def fetch(site, start, end, path):
    import requests

    bbox = site["bbox"]
    shape = grid_shape(bbox)
    items = search(bbox, start, end)
    print(f"{len(items)} scenes")
    dates, dns, qas, token, born = [], [], [], None, 0
    for n, item in enumerate(sorted(items, key=lambda i: i["properties"]["datetime"]), 1):
        if time.time() - born > 1200:  # tokens expire
            r = requests.get(TOKEN, timeout=60)
            r.raise_for_status()
            token, born = r.json()["token"], time.time()
        try:
            dn, qa = (read(f"{item['assets'][k]['href']}?{token}", bbox, shape) for k in ("lwir11", "qa_pixel"))
        except Exception as e:  # one unreadable file should not end a long download
            print(f"  skipped {item['id']}: {e}")
            continue
        if (dn > 0).mean() > 0.5:
            dates.append(item["properties"]["datetime"][:10])
            dns.append(dn)
            qas.append(qa)
        print(f"  {n}/{len(items)}", end="\r")
    if not dates:
        raise SystemExit("No usable scenes.")
    np.savez_compressed(path, dates=np.array(dates), dn=np.array(dns, np.uint16), qa=np.array(qas, np.uint16))
    print(f"saved {len(dates)} scenes to {path}")
