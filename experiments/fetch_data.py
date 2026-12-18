"""Sec. 6.1 / App. H: download and cache the data used to fit the downstream mechanism.

* Open-Meteo archive API: ERA5 daily mean temperature at the 30 cities, 2015 -> 2026.
* RTE (ODRE open data): daily national electricity consumption, 2015 -> 2025.
Also writes the list of cities (shared with fetch_rain.py).

Output: data/{cities,era5,rte_daily}.csv (skipped if already present).  Runtime: a few minutes.
Run from experiments/:  python fetch_data.py
"""
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
DATA.mkdir(exist_ok=True)

# 30 large French cities: (name, lat, lon, metropolitan population in millions, approx.)
CITIES = [
    ("Paris", 48.857, 2.352, 12.3), ("Lyon", 45.764, 4.836, 2.3), ("Marseille", 43.296, 5.370, 1.9),
    ("Toulouse", 43.605, 1.444, 1.5), ("Lille", 50.629, 3.057, 1.5), ("Bordeaux", 44.838, -0.579, 1.4),
    ("Nice", 43.710, 7.262, 1.0), ("Nantes", 47.218, -1.554, 1.0), ("Strasbourg", 48.573, 7.752, 0.9),
    ("Montpellier", 43.611, 3.877, 0.8), ("Rennes", 48.117, -1.678, 0.8), ("Grenoble", 45.188, 5.725, 0.7),
    ("Rouen", 49.443, 1.099, 0.7), ("Toulon", 43.124, 5.928, 0.6), ("Tours", 47.394, 0.685, 0.5),
    ("Nancy", 48.692, 6.184, 0.5), ("Clermont-Ferrand", 45.778, 3.087, 0.5), ("Orleans", 47.903, 1.909, 0.4),
    ("Caen", 49.183, -0.371, 0.4), ("Dijon", 47.322, 5.041, 0.4), ("Angers", 47.478, -0.563, 0.4),
    ("Metz", 49.120, 6.176, 0.4), ("Reims", 49.258, 4.032, 0.3), ("Brest", 48.390, -4.486, 0.3),
    ("Le Mans", 48.006, 0.199, 0.3), ("Limoges", 45.834, 1.261, 0.3), ("Perpignan", 42.699, 2.895, 0.3),
    ("Besancon", 47.238, 6.024, 0.3), ("Pau", 43.295, -0.371, 0.3), ("Amiens", 49.894, 2.296, 0.3),
]
END = "2026-10-31"


def get_json(url, tries=5):
    """GET a JSON document, retrying with a growing delay (the free API is rate-limited)."""
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.load(r)
        except Exception as e:  # rate limit / transient errors
            wait = 10 * (k + 1)
            print(f"  retry in {wait}s ({e})")
            time.sleep(wait)
    raise RuntimeError(url)


def fetch_era5():
    """ERA5 daily mean 2 m temperature at each city -> data/era5.csv (city, date, t_obs)."""
    out = DATA / "era5.csv"
    if out.exists():
        return
    frames = []
    for name, lat, lon, _ in CITIES:
        print("era5", name)
        q = dict(latitude=lat, longitude=lon, start_date="2015-01-01", end_date=END,
                 daily="temperature_2m_mean", timezone="Europe/Paris", models="era5")
        js = get_json("https://archive-api.open-meteo.com/v1/archive?" + urllib.parse.urlencode(q))
        d = pd.DataFrame(js["daily"]).rename(columns={"time": "date", "temperature_2m_mean": "t_obs"})
        d.insert(0, "city", name)
        frames.append(d)
        time.sleep(1.0)
    pd.concat(frames).to_csv(out, index=False)


def fetch_rte():
    """Half-hourly French consumption (RTE) averaged per local day -> data/rte_daily.csv (date, load_mw)."""
    out = DATA / "rte_daily.csv"
    if out.exists():
        return
    print("rte")
    base = "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/consommation-quotidienne-brute/exports/csv?"
    q = dict(select="date_heure,consommation_brute_electricite_rte", where="date_heure >= '2015-01-01'",
             timezone="Europe/Paris", delimiter=",")
    raw = DATA / "rte_raw.csv"
    urllib.request.urlretrieve(base + urllib.parse.urlencode(q), raw)
    df = pd.read_csv(raw)
    df["date"] = pd.to_datetime(df["date_heure"], utc=True).dt.tz_convert("Europe/Paris").dt.date
    g = df.groupby("date")["consommation_brute_electricite_rte"]
    d = pd.DataFrame({"load_mw": g.mean(), "n": g.count()})
    d = d[d.n >= 40].drop(columns="n").reset_index()  # complete days only (half-hourly data)
    d.to_csv(out, index=False)
    raw.unlink()


if __name__ == "__main__":
    pd.DataFrame(CITIES, columns=["city", "lat", "lon", "pop"]).to_csv(DATA / "cities.csv", index=False)
    fetch_rte()
    fetch_era5()
    print("done")
